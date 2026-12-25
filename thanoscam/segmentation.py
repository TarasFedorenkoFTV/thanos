"""Person masks from MediaPipe Selfie Segmenter, computed off the main thread."""
import threading
import time

import cv2
import numpy as np

try:
    from cv2.ximgproc import guidedFilter  # opencv-contrib
except ImportError:
    guidedFilter = None


class Segmenter(threading.Thread):
    """submit() frames; read .masks for the latest result.

    masks is (tight, loose), float32 HxW in [0, 1], or None before the first result
    and while the model keeps failing (a frozen old mask would show your real room):
      tight  the person as drawn over a virtual background, without a halo of the room
      loose  a bit bigger, so the dissolve doesn't leave a ghost outline

    The model's coarse mask is snapped to real edges of the picture with a guided filter,
    which keeps the headset and hair and drops dark objects next to you (an office chair).
    """

    MODEL_SIZE = (256, 144)   # the landscape model's input; ~10 ms per frame on CPU
    SMOOTHING = 0.5           # temporal smoothing against flicker
    GUIDE_SCALE = 0.5         # edge refinement runs at half resolution
    GUIDE_RADIUS = 8
    GUIDE_EPS = 1e-3
    FAILS_BEFORE_RELOAD = 3

    def __init__(self, model_path):
        super().__init__(daemon=True)
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        self._mp = mp
        self._create_model = lambda: vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True, output_category_mask=False))
        self._model = self._create_model()
        self.masks = None
        self._cond = threading.Condition()
        self._pending = None
        self._stopped = False
        self._t0 = time.monotonic()
        self._last_ts = -1
        self._smooth = None
        if guidedFilter is None:
            print("opencv-contrib not installed: mask edges will be softer")

    def submit(self, frame):
        with self._cond:
            self._pending = frame
            self._cond.notify()

    def run(self):
        fails = 0
        while True:
            with self._cond:
                while self._pending is None and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                frame, self._pending = self._pending, None
            try:
                self.masks = self._segment(frame)
                fails = 0
            except Exception as e:  # never let one bad frame kill the thread
                fails += 1
                print("Segmentation error:", e)
                if fails % self.FAILS_BEFORE_RELOAD == 0:
                    self.masks = self._smooth = None
                    self._reload_model()

    def _reload_model(self):
        print("Reloading the segmentation model...")
        time.sleep(0.5)
        try:
            self._model = self._create_model()
        except Exception as e:
            print("Model reload failed, will retry:", e)

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify()

    def _segment(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame, self.MODEL_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)  # VIDEO mode needs rising timestamps
        self._last_ts = ts
        result = self._model.segment_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        p = result.confidence_masks[0].numpy_view()
        p = (p[..., 0] if p.ndim == 3 else p).astype(np.float32)
        self._smooth = p if self._smooth is None else self.SMOOTHING * self._smooth + (1 - self.SMOOTHING) * p

        gw, gh = int(w * self.GUIDE_SCALE), int(h * self.GUIDE_SCALE)
        p = cv2.resize(self._smooth, (gw, gh), interpolation=cv2.INTER_LINEAR)
        if guidedFilter is not None:
            p = guidedFilter(cv2.resize(frame, (gw, gh), interpolation=cv2.INTER_AREA), p, self.GUIDE_RADIUS, self.GUIDE_EPS)
        tight = np.clip((p - 0.4) / 0.2, 0.0, 1.0)
        loose = cv2.dilate(np.clip((p - 0.25) / 0.3, 0.0, 1.0), np.ones((5, 5), np.uint8))
        loose = cv2.GaussianBlur(loose, (0, 0), 1.5)
        return (cv2.resize(tight, (w, h), interpolation=cv2.INTER_LINEAR),
                cv2.resize(loose, (w, h), interpolation=cv2.INTER_LINEAR))
