"""Wires camera, segmentation, backgrounds, the effect and the outputs together."""
import argparse
import os
import threading
import time
import traceback

import cv2
import numpy as np

from .audio import SnapDetector, list_mics, resolve_mic
from .backgrounds import Backgrounds, RoomPlate, collect_backgrounds
from .camera import Camera, camera_candidates, list_cameras
from .effect import SnapEffect
from .hands import HandWatcher
from .segmentation import Segmenter
from .system import fatal, replace_running_instance, setup_logging

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
MODEL_URLS = {
    "selfie_segmenter_landscape.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                                         "selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/latest/hand_landmarker.task",
}
SEGMENTER_MODEL = os.path.join(MODELS_DIR, "selfie_segmenter_landscape.tflite")
HAND_MODEL = os.path.join(MODELS_DIR, "hand_landmarker.task")
BACKGROUNDS_DIR = os.path.join(ROOT, "backgrounds")
ROOM_PLATE_PATH = os.path.join(ROOT, "background.png")
LOG_PATH = os.path.join(ROOT, "thanos.log")
ENTRY_SCRIPT = os.path.join(ROOT, "thanos.py")

WINDOW = "Thanos"
HOTKEY = "ctrl+alt+t"
WATCHDOG_SEC = 2.0
HELP = "SPACE snap | N/P background | D dust/instant | B real-room plate | R reset | Q quit"


# The same physical keys on the Ukrainian layout, where the window gets cp1251 codes
UKRAINIAN_KEYS = dict(zip("йівиктз", "qsdbrnp"))


def key_char(code):
    """The Latin letter of a pressed key, whatever the layout or Caps Lock; "" if no key."""
    if not 0 <= code <= 0xFF:
        return ""
    char = bytes([code]).decode("cp1251", errors="ignore").lower()
    return UKRAINIAN_KEYS.get(char, char)


def positive(kind):
    def parse(text):
        value = kind(text)
        if not 0 < value < float("inf"):
            raise argparse.ArgumentTypeError(f"must be greater than 0, got {text}")
        return value
    parse.__name__ = kind.__name__
    return parse


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Thanos: snap your fingers, vanish from the camera.")
    ap.add_argument("--camera", help="part of the camera name or an index (see --list-devices); default: external webcam")
    ap.add_argument("--mic", help="part of the microphone name or an index; default: system default")
    ap.add_argument("--list-devices", action="store_true", help="list cameras and microphones, then exit")
    ap.add_argument("--background", help="virtual background: image, video or folder (default: ./backgrounds)")
    ap.add_argument("--real-background", action="store_true", help="start with your real room, not a virtual background")
    ap.add_argument("--mode", choices=["dust", "instant"], default="dust", help="dust = розсіювання як у фільмі")
    ap.add_argument("--dissolve", type=positive(float), default=2.6, help="seconds for the dust dissolve")
    ap.add_argument("--sensitivity", type=positive(float), default=1.0, help="snap sensitivity, >1 = more sensitive")
    ap.add_argument("--no-audio", action="store_true", help="no microphone, keys only")
    ap.add_argument("--any-hand", action="store_true",
                    help="accept mic snaps with any hand in frame, not only thumb-to-middle-finger (more false triggers)")
    ap.add_argument("--no-hand-check", action="store_true",
                    help="accept mic snaps even when no hand is in frame (most false triggers)")
    ap.add_argument("--no-virtualcam", action="store_true", help="preview only, don't open OBS Virtual Camera")
    ap.add_argument("--no-preview", action="store_true", help="no preview window (snap with Ctrl+Alt+T)")
    ap.add_argument("--mirror", action="store_true", help="flip the picture horizontally")
    ap.add_argument("--width", type=positive(int), default=1280)
    ap.add_argument("--height", type=positive(int), default=720)
    ap.add_argument("--fps", type=positive(int), default=30)
    ap.add_argument("--debug-audio", action="store_true")
    return ap.parse_args(argv)


def ensure_models():
    """Download any missing model files (first run, or a fresh checkout)."""
    import urllib.request
    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = os.path.join(MODELS_DIR, name)
        if os.path.exists(path):
            continue
        print("Downloading", name)
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
        except OSError as e:
            fatal(f"Cannot download model {name}: {e}")


def put_text(img, text, y, color=(255, 255, 255), scale=0.6):
    # a shadow, not a thicker outline: OpenCV 5 draws thick text wider, so the two would not line up
    cv2.putText(img, text, (13, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class App:
    def __init__(self, args):
        self.args = args
        self.snap_requested = threading.Event()  # set by the mic thread, the hotkey and the SPACE key

        self.camera, frame = self._open_camera(self._or_die(camera_candidates, args.camera))
        self.frame = frame
        w, h = self.camera.size
        print(f"Resolution: {w}x{h}")

        self.segmenter = Segmenter(SEGMENTER_MODEL)
        self.segmenter.start()
        self.segmenter.submit(frame)
        self.hands = None
        if not args.no_audio and not args.no_hand_check:
            self.hands = HandWatcher(HAND_MODEL)
            self.hands.start()
        self._no_person = np.zeros((h, w), np.float32)
        self._everyone = np.ones((h, w), np.float32)

        self.fx = SnapEffect(w, h, instant=args.mode == "instant", dissolve_sec=args.dissolve)
        self.plate = RoomPlate(ROOM_PLATE_PATH, frame)
        paths = self._or_die(collect_backgrounds, args.background or BACKGROUNDS_DIR, bool(args.background))
        self.backgrounds = Backgrounds(paths, (w, h), self.plate)
        if args.real_background:
            self.backgrounds.select_real()
        print(f"Background: {self.backgrounds.name}  ({len(paths)} virtual, N = next)")

        self.mic = self._open_mic()
        self._bind_hotkey()
        self.vcam = self._open_virtual_camera(w, h)

        self._keys = {
            " ": self.snap_requested.set,
            "s": self.snap_requested.set,
            "d": self._toggle_mode,
            "b": lambda: self.plate.start_capture(time.monotonic()),
            "r": self.fx.reset,
            "n": lambda: print("Background:", self.backgrounds.step(1)),
            "p": lambda: print("Background:", self.backgrounds.step(-1)),
        }
        self._last_tick = self._last_watchdog = time.monotonic()
        self._fps = 0.0
        print("Keys (preview window):", HELP)

    # -------------------------------------------------------------- setup helpers
    def _open_camera(self, candidates):
        """First camera that actually delivers frames: a webcam hung after sleep falls back to the next one."""
        for index, name in candidates:
            print(f"Camera: {name or 'unknown'} (index {index})")
            camera = Camera(index, name, self.args.width, self.args.height, self.args.fps, mirror=self.args.mirror)
            frame = camera.read(timeout=12.0)
            if frame is not None:
                return camera, frame
            camera.close()
            print(f"  no picture from camera {index}")
        names = ", ".join(name or f"camera {index}" for index, name in candidates)
        fatal(f"No picture from the camera ({names}).\n"
              "Replug the webcam, or close apps that use it directly (Teams, Zoom).")

    @staticmethod
    def _or_die(fn, *a):
        try:
            return fn(*a)
        except (LookupError, FileNotFoundError) as e:
            fatal(str(e))

    def _open_mic(self):
        if self.args.no_audio:
            return None
        try:
            self._or_die(resolve_mic, self.args.mic)  # a mistyped name is fatal, a broken mic is not
            mic = SnapDetector(self._on_mic_snap, self.args.mic, self.args.sensitivity, debug=self.args.debug_audio)
            mic.start()
            print("Mic snap detection: ON")
            return mic
        except Exception as e:
            print("Mic unavailable, audio detection disabled:", e)
            return None

    def _on_mic_snap(self):
        """Mic thread. A keyboard click sounds like a snap, so also require a hand ready to snap."""
        if self.hands is None or self._hand_ready():
            self.snap_requested.set()
        elif self.hands.seen_recently():
            print("  ignored: hand is not in a snap pose")
        else:
            print("  ignored: no hand in frame")

    def _hand_ready(self):
        return self.hands.seen_recently() if self.args.any_hand else self.hands.pose_recently()

    def _bind_hotkey(self):
        try:
            import keyboard
            keyboard.add_hotkey(HOTKEY, self.snap_requested.set)
            print(f"Global hotkey: {HOTKEY} = snap")
        except Exception as e:
            print("Global hotkey unavailable:", e)

    def _open_virtual_camera(self, w, h):
        if self.args.no_virtualcam:
            return None
        import pyvirtualcam
        try:
            vcam = pyvirtualcam.Camera(width=w, height=h, fps=self.args.fps, fmt=pyvirtualcam.PixelFormat.BGR,
                                       backend="obs", print_fps=False)
            print(f"Virtual camera: {vcam.device}  -> pick it in Teams")
            return vcam
        except Exception as e:
            print("Virtual camera failed (is OBS running its own virtual cam?):", e)
            if self.args.no_preview:  # nothing would be visible anywhere
                fatal(f"Virtual camera failed: {e}\nInstall OBS Studio, or stop the virtual camera inside OBS.")
            return None

    def _toggle_mode(self):
        self.fx.instant = not self.fx.instant
        print("Mode:", "instant" if self.fx.instant else "dust")

    # -------------------------------------------------------------- main loop
    def run(self):
        try:
            while self._tick():
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def _tick(self):
        frame = self.camera.read(timeout=0.2)
        if frame is not None:  # otherwise the camera is reconnecting: keep showing the last picture
            self.frame = frame
            self.segmenter.submit(frame)
            if self.hands:
                self.hands.submit(frame)
        now = time.monotonic()
        dt = min(now - self._last_tick, 0.1)
        self._last_tick = now
        self._fps = 0.9 * self._fps + 0.1 / max(dt, 1e-3)
        self._watchdogs(now)

        masks = self.segmenter.masks
        tight, loose = masks or (self._no_person, self._no_person)
        if frame is not None:
            self.plate.update(frame, masks and loose, now)
        if masks is None and self.fx.progress > 0:
            loose = self._everyone  # you are hidden and we can't tell where you are: hide the whole frame
        if self.snap_requested.is_set():
            self.snap_requested.clear()
            self.fx.snap(loose)

        behind = self.backgrounds.image()
        if self.backgrounds.is_real:
            shown = self.frame
        else:  # you over the virtual background
            shown = cv2.blendLinear(self.frame, behind, tight, 1.0 - tight)
        out = self.fx.render(shown, behind, loose, dt)

        if self.vcam:
            self.vcam.send(out)
        if self.args.no_preview:
            return True
        cv2.imshow(WINDOW, self._hud(out, now))
        key = key_char(cv2.waitKeyEx(1))
        if key in ("q", "\x1b") or self._window_closed():
            return False
        self._keys.get(key, lambda: None)()
        return True

    @staticmethod
    def _window_closed():
        """The X button destroys the window; without this check the next imshow would just reopen it."""
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def _watchdogs(self, now):
        """Recover from sleep / wake and unplugged devices."""
        if now - self._last_watchdog < WATCHDOG_SEC:
            return
        self._last_watchdog = now
        self.camera.check()
        if self.mic and self.mic.stalled:
            print("Microphone stopped responding, reopening...")
            try:
                self.mic.restart()
            except Exception as e:
                print("Mic reopen failed, will retry:", e)

    def _hud(self, out, now):
        hud = out.copy()
        h = hud.shape[0]
        mode = "instant" if self.fx.instant else "dust"
        put_text(hud, f"THANOS  [{self.fx.state.value}]  mode: {mode}  {self._fps:4.0f} fps", 28, (90, 220, 255), 0.7)
        if self.mic:
            level = int(min(1.0, self.mic.level * 8) * 200)
            cv2.rectangle(hud, (12, 40), (212, 52), (60, 60, 60), -1)
            cv2.rectangle(hud, (12, 40), (12 + level, 52), (80, 200, 80), -1)
            put_text(hud, "mic", 50, (200, 200, 200), 0.45)
        elif not self.args.no_audio:
            put_text(hud, "mic: OFF, snap with SPACE or Ctrl+Alt+T", 50, (60, 60, 255), 0.5)
        if self.hands is None:
            hand = ""
        elif self._hand_ready():
            hand = "   hand: READY"
        else:
            hand = "   hand: seen" if self.hands.seen_recently() else "   hand: no"
        put_text(hud, f"bg: {self.backgrounds.name}{hand}", 76, (200, 200, 200), 0.5)
        if self.vcam is None and not self.args.no_virtualcam:
            put_text(hud, "NO VIRTUAL CAMERA: Teams can't see this. Check OBS, then restart Thanos", 104, (60, 60, 255), 0.6)
        if self.camera.reconnecting:
            put_text(hud, "Camera reconnecting...", h // 2 + 40, (0, 120, 255), 1.0)
        if self.plate.capture_at is not None:
            left = self.plate.capture_at - now
            put_text(hud, f"Step out of frame! {left:0.1f}" if left > 0 else "Capturing the room...", h // 2, (0, 200, 255), 1.2)
        put_text(hud, HELP, h - 14, (200, 200, 200), 0.5)
        return hud

    def close(self):
        steps = [self.segmenter.stop, self.backgrounds.close, self.camera.close, cv2.destroyAllWindows]
        steps += [self.hands.stop] if self.hands else []
        steps += [self.vcam.close] if self.vcam else []
        steps += [self.mic.stop] if self.mic else []
        for step in steps:
            try:
                step()
            except Exception as e:  # one stuck device must not keep the others open
                print("Error while closing:", e)


def list_devices():
    print("Cameras:")
    for i, name in enumerate(list_cameras()):
        print(f"  {i}: {name}")
    print("Microphones:")
    for i, name in list_mics():
        print(f"  {i}: {name}")


def main(argv=None):
    setup_logging(LOG_PATH)
    args = parse_args(argv)
    if args.list_devices:
        list_devices()
        return
    try:
        replace_running_instance(ENTRY_SCRIPT)
        ensure_models()
        App(args).run()
    except Exception as e:
        traceback.print_exc()
        fatal(f"Thanos crashed: {type(e).__name__}: {e}\nStarted from the shortcut, details are in {LOG_PATH}")
