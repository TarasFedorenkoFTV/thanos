"""The snap: crumble the person into dust over the background, and bring them back."""
from enum import Enum

import cv2
import numpy as np


class State(Enum):
    VISIBLE = "VISIBLE"
    DISSOLVING = "DISSOLVING..."
    GONE = "GONE"
    RETURNING = "RETURNING..."


class Particles:
    """Dust specks: position, velocity, remaining life, color. Fade out as they age."""

    def __init__(self, size, max_count):
        self.size = size              # speck side in pixels
        self.max_count = max_count
        self.rng = np.random.default_rng()
        self.clear()

    def clear(self):
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.life = np.zeros((0,), np.float32)
        self.max_life = np.zeros((0,), np.float32)
        self.color = np.zeros((0, 3), np.float32)

    def __len__(self):
        return len(self.life)

    def spawn(self, xs, ys, colors, direction, max_new=700):
        n = min(len(xs), self.max_count - len(self))
        if n <= 0:
            return
        pick = self.rng.choice(len(xs), min(n, max_new), replace=False)
        n = len(pick)
        vel = np.stack([(40 + 90 * self.rng.random(n)) * direction,
                        (-30 - 110 * self.rng.random(n)) * direction], 1)
        vel += self.rng.normal(0, 15, (n, 2))
        life = 0.7 + self.rng.random(n)
        self.pos = np.concatenate([self.pos, np.stack([xs[pick], ys[pick]], 1).astype(np.float32)])
        self.vel = np.concatenate([self.vel, vel.astype(np.float32)])
        self.life = np.concatenate([self.life, life.astype(np.float32)])
        self.max_life = np.concatenate([self.max_life, life.astype(np.float32)])
        # dust is a bit lighter and duller than the pixel it came from
        self.color = np.concatenate([self.color, colors[pick].astype(np.float32) * 0.75 + 60.0])

    def step(self, dt):
        if not len(self):
            return
        self.life -= dt
        alive = self.life > 0
        if not alive.all():
            self.pos, self.vel, self.life = self.pos[alive], self.vel[alive], self.life[alive]
            self.max_life, self.color = self.max_life[alive], self.color[alive]
        # turbulence plus a gentle upward drift
        self.vel += self.rng.normal(0, 60, self.vel.shape).astype(np.float32) * dt
        self.vel[:, 1] -= 25 * dt
        self.pos += self.vel * dt

    def draw(self, out):
        """Alpha-blend the specks into out (uint8 BGR) in place."""
        if not len(self):
            return
        h, w = out.shape[:2]
        alpha = (np.clip(self.life / self.max_life, 0, 1) ** 0.7)[:, None]
        x0, y0 = self.pos[:, 0].astype(np.int32), self.pos[:, 1].astype(np.int32)
        for dy in range(self.size):
            for dx in range(self.size):
                x, y = x0 + dx, y0 + dy
                ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                xi, yi, a = x[ok], y[ok], alpha[ok]
                out[yi, xi] = (out[yi, xi] * (1 - a) + self.color[ok] * a).astype(np.uint8)


class SnapEffect:
    """progress goes 0 (here) -> 1 (gone) and back; snap() flips the target it moves to.

    Pixels vanish in the order of a "crumble field": bottom to top of the person, plus noise.
    Pixels that vanish (or come back) this frame spawn dust there.
    """

    DUST_GRID = 3             # one dust speck per 3x3 cell
    EDGE_WIDTH = 0.045        # glowing ash band along the dissolve front, in field units
    ASH_BGR = (185, 190, 205)

    def __init__(self, w, h, instant=False, dissolve_sec=2.6, return_sec=2.0):
        self.w, self.h = w, h
        self.instant = instant
        self.dissolve_sec = dissolve_sec
        self.return_sec = return_sec
        self.progress = 0.0
        self.target = 0.0
        self.particles = Particles(size=3 if w >= 1000 else 2, max_count=14000)
        self._noise = self._make_noise(np.random.default_rng(7))
        self._ash = np.full((h, w, 3), self.ASH_BGR, np.uint8)
        self._field = None
        self._field_grid = None

    @property
    def state(self):
        if self.progress == self.target:
            return State.GONE if self.target else State.VISIBLE
        return State.DISSOLVING if self.target else State.RETURNING

    def snap(self, person_mask):
        if self.progress == 0.0 or self._field is None:
            self._build_field(person_mask)  # fresh crumble order for every vanish
        self.target = 1.0 - self.target

    def reset(self):
        self.progress = self.target = 0.0
        self.particles.clear()

    def render(self, frame, background, person_mask, dt):
        """frame: what the viewer sees with you in it. background: what is behind you. Both uint8 BGR."""
        before = self.progress
        self._advance(dt)
        p = self.progress
        self.particles.step(dt)
        if p != before and not self.instant:
            self._spawn_dust(frame, person_mask, before, p)

        if p == 0.0:
            out = frame.copy() if len(self.particles) else frame
        else:
            if p >= 1.0:
                alpha = person_mask
            else:
                gone = cv2.GaussianBlur((self._field < p).astype(np.float32), (0, 0), 1.2)
                alpha = cv2.multiply(person_mask, gone)
            out = cv2.blendLinear(frame, background, 1.0 - alpha, alpha)
            if p < 1.0:
                edge = ((self._field >= p) & (self._field < p + self.EDGE_WIDTH)).astype(np.float32)
                edge = cv2.multiply(edge, person_mask, scale=0.7)
                out = cv2.blendLinear(out, self._ash, 1.0 - edge, edge)
        self.particles.draw(out)
        return out

    def _advance(self, dt):
        if self.instant:
            self.progress = self.target
        elif self.target > self.progress:
            self.progress = min(self.target, self.progress + dt / self.dissolve_sec)
        elif self.target < self.progress:
            self.progress = max(self.target, self.progress - dt / self.return_sec)

    def _spawn_dust(self, frame, person_mask, p0, p1):
        g = self.DUST_GRID
        lo, hi = min(p0, p1), max(p0, p1)
        f = self._field_grid
        changed = (f >= lo) & (f < hi) & (person_mask[g // 2::g, g // 2::g] > 0.5)
        ys, xs = np.nonzero(changed)
        if len(ys):
            ys, xs = ys * g + g // 2, xs * g + g // 2
            self.particles.spawn(xs.astype(np.float32), ys.astype(np.float32), frame[ys, xs],
                                 direction=1.0 if p1 > p0 else -1.0)

    def _make_noise(self, rng):
        n = rng.random((self.h // 6 + 1, self.w // 6 + 1), dtype=np.float32)
        n = cv2.GaussianBlur(cv2.resize(n, (self.w, self.h), interpolation=cv2.INTER_CUBIC), (0, 0), 2.0)
        return (n - n.min()) / (n.max() - n.min() + 1e-6)

    def _build_field(self, person_mask):
        ys, xs = np.nonzero(person_mask > 0.5)
        if len(ys):
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        else:
            y0, y1, x0, x1 = 0, self.h - 1, 0, self.w - 1
        yy = np.arange(self.h, dtype=np.float32)[:, None]
        xx = np.arange(self.w, dtype=np.float32)[None, :]
        up = np.clip((y1 - yy) / max(y1 - y0, 1), 0, 1)       # 0 at the feet, 1 at the head
        across = np.clip((xx - x0) / max(x1 - x0, 1), 0, 1)   # slight left-to-right sweep
        self._field = (0.6 * (0.85 * up + 0.15 * across) + 0.4 * self._noise).astype(np.float32)
        g = self.DUST_GRID
        self._field_grid = self._field[g // 2::g, g // 2::g]
