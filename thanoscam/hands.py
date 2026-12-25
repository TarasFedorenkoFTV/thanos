"""Is a hand about to snap? Used to tell a real finger snap from a keyboard click."""
import threading
import time

import cv2
import numpy as np

WRIST, THUMB_TIP, INDEX_MCP, MIDDLE_MCP, MIDDLE_TIP, PINKY_MCP = 0, 4, 5, 9, 12, 17


def is_snap_pose(points, max_gap):
    """points: 21 hand landmarks as (x, y) pixels. A raised hand with the thumb pressed to the middle finger."""
    def dist(a, b):
        return float(np.hypot(*(points[a] - points[b])))
    # the palm looks shorter when the hand points at the camera, so also measure across the knuckles
    palm = max(dist(WRIST, MIDDLE_MCP), 1.2 * dist(INDEX_MCP, PINKY_MCP), 1e-6)
    raised = points[MIDDLE_MCP][1] < points[WRIST][1]
    return bool(raised and dist(THUMB_TIP, MIDDLE_TIP) < max_gap * palm)


class HandWatcher(threading.Thread):
    """Looks for hands ~10 times a second in the background; the *_recently() checks answer instantly."""

    WORK_SIZE = (640, 360)
    INTERVAL_SEC = 0.1
    WINDOW_SEC = 1.0          # a snap counts if the hand was ready this recently
    MAX_PINCH_GAP = 0.6       # thumb tip to middle fingertip, in palm lengths
    FAILS_BEFORE_RELOAD = 3

    def __init__(self, model_path):
        super().__init__(daemon=True)
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        self._mp = mp
        self._create_model = lambda: vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
        self._model = self._create_model()
        self.last_seen = self.last_pose = float("-inf")
        self._cond = threading.Condition()
        self._pending = None
        self._stopped = False
        self._t0 = time.monotonic()
        self._last_ts = -1

    def submit(self, frame):
        with self._cond:
            self._pending = frame
            self._cond.notify()

    def seen_recently(self):
        return time.monotonic() - self.last_seen < self.WINDOW_SEC

    def pose_recently(self):
        return time.monotonic() - self.last_pose < self.WINDOW_SEC

    def run(self):
        fails = 0
        while True:
            with self._cond:
                while self._pending is None and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                frame, self._pending = self._pending, None
            started = time.monotonic()
            try:
                hands = self._detect(frame)
                fails = 0
            except Exception as e:  # never let one bad frame kill the thread
                hands = []
                fails += 1
                print("Hand detection error:", e)
                if fails % self.FAILS_BEFORE_RELOAD == 0:
                    self._reload_model()
            if hands:
                self.last_seen = time.monotonic()
                if any(is_snap_pose(h, self.MAX_PINCH_GAP) for h in hands):
                    self.last_pose = self.last_seen
            time.sleep(max(0.0, self.INTERVAL_SEC - (time.monotonic() - started)))

    def _reload_model(self):
        print("Reloading the hand model...")
        time.sleep(0.5)
        try:
            self._model = self._create_model()
        except Exception as e:
            print("Model reload failed, will retry:", e)

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify()

    def _detect(self, frame):
        """A list of hands, each a 21x2 array of landmark positions in pixels."""
        rgb = cv2.cvtColor(cv2.resize(frame, self.WORK_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._model.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        size = frame.shape[1], frame.shape[0]
        return [np.array([(p.x, p.y) for p in hand]) * size for hand in result.hand_landmarks]
