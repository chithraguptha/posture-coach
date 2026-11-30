"""Turns noisy per-frame readings into stable good/bad decisions.

- Each check is judged on the median of the last few seconds, so a single bad
  frame or a quick reach for your mug doesn't count.
- Hysteresis: a check turns bad at 100 % of its limit and only turns good again
  below 75 %, so it doesn't flicker around the line.
- While you're moving a lot (reaching, stretching, sitting down) judgments are
  frozen instead of being made on a blurry pose.
"""
from collections import deque
import math


class Judge:
    def __init__(self, window=3.0, enter=1.0, leave=0.75, move_speed=1.5, move_hold=1.5):
        self.window, self.enter, self.leave = window, enter, leave
        self.move_speed, self.move_hold = move_speed, move_hold
        self.hist = {}          # key -> deque[(t, frac)]
        self.bad = {}           # key -> bool
        self.msgs = {}          # key -> message
        self.last_pos = None    # (t, x, y) in face widths
        self.frozen_until = 0.0

    def reset(self):
        self.__init__(self.window, self.enter, self.leave, self.move_speed, self.move_hold)

    def moving(self, now, pos):
        """pos: (x, y) of the shoulder midpoint in face widths. Returns True while frozen.
        Speed is measured against where you were ~0.3 s ago, not the previous frame,
        so landmark jitter between frames isn't mistaken for movement."""
        if pos is not None:
            trail = self.last_pos if isinstance(self.last_pos, deque) else deque()
            trail.append((now, pos[0], pos[1]))
            while len(trail) > 1 and now - trail[1][0] >= 0.3:
                trail.popleft()
            t0, x0, y0 = trail[0]
            dt = now - t0
            if dt >= 0.1 and math.hypot(pos[0] - x0, pos[1] - y0) / dt > self.move_speed:
                self.frozen_until = now + self.move_hold
            self.last_pos = trail
        return now < self.frozen_until

    def update(self, now, checks, pos=None):
        """checks: iterable of (key, frac or None, message). Returns (issues, score, frozen)."""
        frozen = self.moving(now, pos)
        medians = {}
        for key, frac, msg in checks:
            self.msgs[key] = msg
            dq = self.hist.setdefault(key, deque())
            if frac is not None and not frozen:
                dq.append((now, frac))
            while dq and now - dq[0][0] > self.window:
                dq.popleft()
            if not dq:
                if frac is None:
                    self.bad[key] = False
                continue
            vals = sorted(f for _, f in dq)
            med = vals[len(vals) // 2]
            medians[key] = med
            if not frozen:
                if self.bad.get(key):
                    self.bad[key] = med >= self.leave
                else:
                    self.bad[key] = med >= self.enter
        issues = sorted((k for k, b in self.bad.items() if b and k in medians), key=lambda k: -medians[k])
        score = round(100 * sum(max(0.0, 1 - m / 2) for m in medians.values()) / len(medians)) if medians else None
        return [self.msgs[k] for k in issues], score, frozen
