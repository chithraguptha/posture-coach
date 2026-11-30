"""Notices when the camera has moved (laptop lid tilted, laptop pushed aside).

At calibration a small grey snapshot of the background is kept, with the area
around you blanked out. Later frames are compared to it with phase correlation:
if the background has shifted, the calibration no longer matches and the app
asks you to recalibrate instead of raising false alarms.
"""
import os

import cv2
import numpy as np

SIZE = (192, 108)


def _prep(frame, person_box):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    g = cv2.resize(g, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    mask = np.ones_like(g)
    if person_box is not None:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = person_box
        sx, sy = SIZE[0] / w, SIZE[1] / h
        mask[max(0, int(y0 * sy)):int(y1 * sy) + 1, max(0, int(x0 * sx)):int(x1 * sx) + 1] = 0
    fill = g[mask > 0].mean() if mask.any() else g.mean()
    g = np.where(mask > 0, g, fill)
    return g - g.mean(), mask


def person_box(points, w, h, pad=0.25):
    xs = [p.x for p in points if p.v > 0.4]
    ys = [p.y for p in points if p.v > 0.4]
    if not xs:
        return None
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    return (max(0, min(xs) - pad * bw - 40), max(0, min(ys) - pad * bh - 60), min(w, max(xs) + pad * bw + 40), h)


class Drift:
    def __init__(self, path=None, max_shift=0.03):
        self.path, self.max_shift = path, max_shift
        self.ref = None
        self.window = cv2.createHanningWindow(SIZE, cv2.CV_32F)
        if path and os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self.ref = img.astype(np.float32) - img.mean()

    def set_reference(self, frame, box):
        self.ref, _ = _prep(frame, box)
        if self.path:
            r = self.ref - self.ref.min()
            cv2.imwrite(self.path, np.clip(r, 0, 255).astype(np.uint8))

    def shift(self, frame, box):
        """Background shift as a fraction of the frame width (0 = not moved), or None."""
        if self.ref is None:
            return None
        cur, _ = _prep(frame, box)
        (dx, dy), resp = cv2.phaseCorrelate(self.ref, cur, self.window)
        if resp < 0.05:  # nothing in common at all: treat as moved
            return 1.0
        return float(np.hypot(dx / SIZE[0], dy / SIZE[1]))

    def moved(self, frame, box):
        s = self.shift(frame, box)
        return s is not None and s > self.max_shift
