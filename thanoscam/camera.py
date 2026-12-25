"""Webcam capture that survives sleep and unplugging."""
import threading
import time

import cv2

VIRTUAL_HINTS = ("virtual", "broadcast", "obs")
BUILTIN_HINTS = ("user facing", "integrated", "front", "built-in")


def list_cameras():
    """DirectShow device names; their order matches OpenCV's DirectShow indices."""
    try:
        import comtypes
        comtypes.CoInitialize()  # needed once in every thread that uses COM; harmless if repeated
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception as e:
        print("pygrabber unavailable:", e)
        return []


def camera_candidates(arg):
    """[(index, name)] to try in order; name is None if unknown. Default: external webcams, then built-in ones, never virtual ones."""
    names = list_cameras()
    if arg is None:
        def rank(name):
            low = name.lower()
            if any(k in low for k in VIRTUAL_HINTS):
                return None
            return 1 if any(k in low for k in BUILTIN_HINTS) else 0
        ranked = sorted((rank(n), i) for i, n in enumerate(names) if rank(n) is not None)
        return [(i, names[i]) for _, i in ranked] or [(0, None)]
    if arg.isdigit():
        i = int(arg)
        return [(i, names[i] if i < len(names) else None)]
    for i, name in enumerate(names):
        if arg.lower() in name.lower():
            return [(i, name)]
    raise LookupError(f"Camera '{arg}' not found. Available: {names}")


def current_index(index, name):
    """Where the camera called name is now (indices shift on replug), or None if it is unplugged."""
    names = list_cameras() if name else []
    if not names or (index < len(names) and names[index] == name):
        return index
    return names.index(name) if name in names else None


def _release(cap):
    try:
        cap.release()
    except Exception:
        pass


class _Reader(threading.Thread):
    """Reads frames as fast as the camera gives them; reopens the device after repeated failures."""

    FAILS_BEFORE_REOPEN = 15
    READ_HANG_SEC = 8.0
    OPEN_HANG_SEC = 20.0      # opening a healthy webcam can take several seconds

    def __init__(self, index, name, width, height, fps):
        super().__init__(daemon=True)
        self.index, self.name = index, name
        self.width, self.height, self.fps = width, height, fps
        self.last_ok = time.monotonic()
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._deadline = None     # when the driver call in progress counts as hung
        self._stopped = False

    def _open(self):
        index = current_index(self.index, self.name)
        if index is None:
            return None
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            # MJPG must be requested last, otherwise DirectShow falls back to YUY2 (10 fps at 720p over USB2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if cap.isOpened():
                return cap
        except Exception:
            _release(cap)
            raise
        _release(cap)
        return None

    def run(self):
        cap, fails = None, 0
        while not self._stopped:
            try:
                if cap is None:
                    self._deadline = time.monotonic() + self.OPEN_HANG_SEC
                    cap, fails = self._open(), 0
                    self._deadline = None
                    if cap is None:
                        time.sleep(1.0)
                        continue
                self._deadline = time.monotonic() + self.READ_HANG_SEC
                ok, frame = cap.read()
                self._deadline = None
            except Exception as e:
                # right after sleep the driver can throw from inside OpenCV: never let that kill the thread
                print("Camera error, retrying:", e)
                self._deadline = None
                if cap is not None:
                    _release(cap)
                cap = None
                time.sleep(1.0)
                continue
            if self._stopped:
                break
            if ok and frame is not None:
                fails = 0
                with self._cond:
                    self._frame = frame
                    self._seq += 1
                    self.last_ok = time.monotonic()
                    self._cond.notify_all()
                continue
            fails += 1
            if fails < self.FAILS_BEFORE_REOPEN:
                time.sleep(0.03)
                continue
            print("Camera lost, reconnecting...")
            _release(cap)
            cap = None
            time.sleep(1.0)
        if cap is not None:
            _release(cap)

    def get(self, after_seq, timeout):
        """Wait for a frame newer than after_seq. Returns (seq, frame), frame is None on timeout."""
        with self._cond:
            if self._seq <= after_seq:
                self._cond.wait(timeout)
            if self._seq <= after_seq:
                return after_seq, None
            return self._seq, self._frame

    @property
    def hung(self):
        deadline = self._deadline
        return deadline is not None and time.monotonic() > deadline

    def stop(self):
        self._stopped = True


class Camera:
    """Fresh webcam frames at a fixed size. Replaces its reader thread if the driver hangs (seen after sleep)."""

    RECONNECTING_SEC = 1.0

    def __init__(self, index, name, width, height, fps, mirror=False):
        self._params = (index, name, width, height, fps)
        self.mirror = mirror
        self.size = None          # (w, h), fixed by the first frame
        self._seq = 0
        self._reader = self._spawn()

    def _spawn(self):
        reader = _Reader(*self._params)
        reader.start()
        return reader

    def read(self, timeout):
        """The next new frame, or None if none arrived within timeout."""
        seq, frame = self._reader.get(self._seq, timeout)
        if frame is None:
            return None
        self._seq = seq
        h, w = frame.shape[:2]
        if self.size is None:
            self.size = (w, h)
        elif (w, h) != self.size:
            frame = cv2.resize(frame, self.size)
        return cv2.flip(frame, 1) if self.mirror else frame

    @property
    def reconnecting(self):
        return time.monotonic() - self._reader.last_ok > self.RECONNECTING_SEC

    def check(self):
        if self._reader.hung:
            print("Camera driver is stuck, restarting the camera reader...")
        elif not self._reader.is_alive():
            print("Camera reader died, restarting it...")
        else:
            return
        self._reader.stop()
        self._reader = self._spawn()
        self._seq = 0

    def close(self):
        self._reader.stop()
        self._reader.join(1.0)
