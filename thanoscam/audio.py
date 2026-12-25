"""Finger-snap detection from the microphone."""
import time

import numpy as np


class SnapDetector:
    """Calls on_snap() for a short, loud, high-pitched click.

    A snap is ~10 ms of sound, mostly above 2.5 kHz, that dies out within one block
    (two if it started right at the end of a block).
    Speech, desk knocks and plosives fail at least one of these tests.
    """

    SAMPLE_RATE = 44100
    BLOCK = 1024              # ~23 ms per callback
    HF_CUTOFF_HZ = 2500.0
    MIN_HF_SHARE = 0.30       # share of the summed spectral amplitude above the cutoff
    OVER_FLOOR = 7.0          # how much louder than the room noise
    MIN_RMS = 0.02
    ONSET_JUMP = 2.5          # rms must jump this much over the previous block
    DECAY = 0.6               # ...and fall below this share of the peak in the next one
    LATE_DECAY = 0.25         # or below this in the block after, for a snap split across two blocks
    REFRACTORY_SEC = 0.8
    STALL_SEC = 3.0

    def __init__(self, on_snap, mic=None, sensitivity=1.0, debug=False):
        self.on_snap = on_snap
        self.mic = mic            # name or index, looked up on every (re)start: indices shift on replug
        self.sensitivity = max(0.2, sensitivity)
        self.debug = debug
        self.level = 0.0          # rms of the last block, for the HUD meter
        self._floor = 0.01        # running room-noise rms
        self._prev_rms = 0.0
        self._last_snap = 0.0
        self._candidate = None    # (peak rms, hf share, is second block) of a likely snap
        self._last_callback = time.monotonic()
        self._stream = None
        self._window = np.hanning(self.BLOCK).astype(np.float32)
        self._hf = np.fft.rfftfreq(self.BLOCK, 1.0 / self.SAMPLE_RATE) > self.HF_CUTOFF_HZ

    def start(self):
        import sounddevice as sd
        self._last_callback = time.monotonic()
        self._stream = sd.InputStream(device=resolve_mic(self.mic), channels=1, samplerate=self.SAMPLE_RATE,
                                      blocksize=self.BLOCK, dtype="float32", callback=self._on_audio)
        self._stream.start()

    def stop(self):
        if self._stream is None:
            return
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass
        self._stream = None

    @property
    def stalled(self):
        """After sleep or unplugging, the stream silently stops calling back."""
        return time.monotonic() - self._last_callback > self.STALL_SEC

    def restart(self):
        import sounddevice as sd
        self.stop()
        try:
            # after sleep PortAudio's cached device list can be stale: re-scan it
            sd._terminate()
            sd._initialize()
        except Exception:
            pass
        self.start()

    def _on_audio(self, indata, frames, t, status):
        now = time.monotonic()
        self._last_callback = now
        x = indata[:, 0]
        rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
        self.level = rms

        # a candidate counts only if the sound died down by the next block
        if self._candidate is not None:
            peak, hf, late = self._candidate
            self._candidate = None
            if rms < peak * (self.LATE_DECAY if late else self.DECAY):
                self._last_snap = now
                print(f"*SNAP*  rms={peak:.3f} hf={hf:.2f}")
                self.on_snap()
            elif not late:
                self._candidate = (max(peak, rms), hf, True)
            elif self.debug:
                print(f"[snap rejected: not short] rms={peak:.3f} -> {rms:.3f}")

        loud = rms > max(self._floor * self.OVER_FLOOR, self.MIN_RMS) / self.sensitivity
        onset = rms > self._prev_rms * self.ONSET_JUMP
        if self._candidate is None and loud and onset and now - self._last_snap > self.REFRACTORY_SEC:
            spec = np.abs(np.fft.rfft(x * self._window))
            hf = float(spec[self._hf].sum() / (spec.sum() + 1e-9))
            if self.debug:
                print(f"[snap?] rms={rms:.3f} floor={self._floor:.3f} hf={hf:.2f}")
            if hf > self.MIN_HF_SHARE:
                self._candidate = (rms, hf, False)
        if not loud:
            self._floor = 0.97 * self._floor + 0.03 * rms
        self._prev_rms = rms


def list_mics():
    import sounddevice as sd
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def resolve_mic(arg):
    """None = system default; otherwise an index or part of the device name."""
    if arg is None:
        return None
    if arg.isdigit():
        return int(arg)
    for i, name in list_mics():
        if arg.lower() in name.lower():
            return i
    raise LookupError(f"Microphone '{arg}' not found. Use --list-devices.")
