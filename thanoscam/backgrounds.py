"""What stays behind you: virtual images and videos, or your real room."""
import os

import cv2
import numpy as np

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def cover_fit(img, size):
    """Scale to cover size = (w, h) and center-crop, like CSS background-size: cover."""
    w, h = size
    ih, iw = img.shape[:2]
    k = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * k)), max(h, round(ih * k))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])


def collect_backgrounds(path, required=True):
    """Image and video files from a folder (sorted), or a single file."""
    if os.path.isdir(path):
        return [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.lower().endswith(IMAGE_EXT + VIDEO_EXT)]
    if os.path.isfile(path):
        return [path]
    if required:
        raise FileNotFoundError(f"Background '{path}' not found")
    return []


def read_image(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # unlike imread, handles non-ASCII paths


class RoomPlate:
    """Your real room without you: learned where nobody stands, or captured on demand (B key)."""

    LEARN_RATE = 0.04
    CAPTURE_DELAY_SEC = 3.0   # time to step out of frame
    CAPTURE_FRAMES = 15       # median of these is the clean plate

    def __init__(self, path, first_frame):
        self.path = path
        saved = read_image(path) if os.path.exists(path) else None
        usable = saved is not None and saved.shape == first_frame.shape
        self._plate = (saved if usable else first_frame).astype(np.float32)
        self.capture_at = None
        self._frames = []

    def start_capture(self, now):
        self.capture_at = now + self.CAPTURE_DELAY_SEC
        self._frames = []

    def update(self, frame, person_mask, now):
        """person_mask is None while it is unknown: learning then would burn you into the room."""
        if self.capture_at is None:
            if person_mask is None:
                return
            free = cv2.erode((person_mask < 0.05).astype(np.uint8), np.ones((15, 15), np.uint8))
            cv2.accumulateWeighted(frame, self._plate, self.LEARN_RATE, mask=free)
            return
        if now < self.capture_at:
            return
        self._frames.append(frame.copy())
        if len(self._frames) >= self.CAPTURE_FRAMES:
            self._plate = np.median(np.stack(self._frames), axis=0).astype(np.float32)
            cv2.imencode(".png", self._plate.astype(np.uint8))[1].tofile(self.path)
            self.capture_at, self._frames = None, []
            print("Room captured ->", self.path)

    def image(self):
        return cv2.convertScaleAbs(self._plate)


class Backgrounds:
    """Cycles through virtual backgrounds; the last slot is always the real room."""

    REAL = "real room"

    def __init__(self, paths, size, plate):
        self.size = size
        self.plate = plate
        self.items = list(paths) + [self.REAL]
        self._idx = 0
        self._image = None
        self._video = None
        self._load()

    @property
    def is_real(self):
        return self.items[self._idx] == self.REAL

    @property
    def name(self):
        return self.REAL if self.is_real else os.path.basename(self.items[self._idx])

    def select_real(self):
        self._idx = len(self.items) - 1
        self._load()

    def step(self, delta):
        self._idx = (self._idx + delta) % len(self.items)
        self._load()
        return self.name

    def image(self):
        """The current background as uint8 BGR of self.size."""
        if self.is_real:
            return self.plate.image()
        if self._video is not None:
            ok, frame = self._video.read()
            if not ok:  # loop
                self._video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._video.read()
            if ok:
                self._image = cover_fit(frame, self.size)
            elif self._image is None:
                print("Video background has no readable frames:", self.items[self._idx])
                self._image = self._blank()
        return self._image

    def _load(self):
        self.close()
        self._image = None
        if self.is_real:
            return
        path = self.items[self._idx]
        if path.lower().endswith(VIDEO_EXT):
            video = cv2.VideoCapture(path)
            if video.isOpened():
                self._video = video
            else:
                print("Cannot open video background:", path)
        else:
            img = read_image(path)
            if img is not None:
                self._image = cover_fit(img, self.size)
            else:
                print("Cannot read background:", path)
        if self._video is None and self._image is None:
            self._image = self._blank()

    def _blank(self):
        w, h = self.size
        return np.full((h, w, 3), 40, np.uint8)

    def close(self):
        if self._video is not None:
            self._video.release()
            self._video = None
