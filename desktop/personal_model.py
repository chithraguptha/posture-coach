"""Learns what *your* good and bad postures look like.

Recording: the app asks you to hold a series of postures (good, slumped, head
forward, ...) for a short while and stores the measurements, relative to your
calibration, in ~/PostureCoach/recordings/.

Training: a small multinomial logistic regression (plain numpy, no extra
dependencies) on 1-second windows. Each class is split in time (first 75 % to
train, last 25 % to test) so the accuracy figures aren't inflated by
neighbouring, nearly identical frames.

Monitoring: the model's probability that you're *not* in good posture becomes
one more check for the Judge, replacing the hand-set limits once the model has
proven itself on the held-out data.
"""
import csv
import glob
import json
import os
import time

import numpy as np

FEATURES = ["slump", "neck", "round", "fwd", "pitch", "down", "dist", "tilt", "head", "lean", "yaw"]

# label, what to do, seconds
PROTOCOL = [
    ("good", "Sit in your good posture and work normally: type, read, look around the screen.", 90),
    ("slump", "Let your back slump the way it does when you're tired.", 40),
    ("head_forward", "Push your head toward the screen, like reading small text.", 40),
    ("look_down", "Look down at your keyboard or phone.", 30),
    ("lean_in", "Lean in toward the screen with your whole body.", 30),
    ("lean_side", "Lean on one armrest or elbow.", 30),
    ("good", "Back to your good posture. Work normally.", 60),
]
SETTLE = 4  # seconds to get into each posture before recording starts

MESSAGES = {
    "slump": "Your back is slumping. Sit tall, hips back in the chair.",
    "head_forward": "Head is pushing forward. Tuck your chin, ears over shoulders.",
    "look_down": "You're bending your neck to look down. Raise the screen or lift your chin.",
    "lean_in": "Leaning in toward the screen. Sit back against the chair.",
    "lean_side": "You're leaning to one side. Sit square in the chair.",
}


def feature_vector(derived, m=None, base=None):
    """derived: output of derive_front (values may be None). Adds the head turn."""
    v = []
    for k in FEATURES:
        if k == "yaw":
            y = (m or {}).get("yaw")
            by = (base or {}).get("yaw")
            v.append(0.0 if y is None or by is None else (y - by) / 30.0)
        else:
            x = derived.get(k)
            v.append(0.0 if x is None else float(x))
    return v


# ---------------------------------------------------------------- recording
class Recorder:
    def __init__(self, protocol=PROTOCOL, settle=SETTLE):
        self.protocol, self.settle = protocol, settle
        self.i, self.seg_start, self.rows = 0, None, []
        self.done = False

    @property
    def current(self):
        return self.protocol[self.i] if not self.done else None

    def progress(self, now):
        if self.done or self.seg_start is None:
            return 0.0, "settle"
        el = now - self.seg_start
        if el < self.settle:
            return el / self.settle, "settle"
        return min(1.0, (el - self.settle) / self.protocol[self.i][2]), "record"

    def feed(self, now, features):
        if self.done:
            return
        if self.seg_start is None:
            self.seg_start = now
        label, _, secs = self.protocol[self.i]
        el = now - self.seg_start
        if el >= self.settle and features is not None:
            self.rows.append([label, round(now, 3), self.i] + [round(x, 5) for x in features])
        if el >= self.settle + secs:
            self.i += 1
            self.seg_start = None
            if self.i >= len(self.protocol):
                self.done = True

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("session-%Y%m%d-%H%M%S.csv"))
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label", "t", "segment"] + FEATURES)
            w.writerows(self.rows)
        return path


def load_recordings(folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "session-*.csv"))):
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append((os.path.basename(path), r["label"], float(r["t"]), int(r["segment"]),
                             [float(r[k]) for k in FEATURES]))
    return rows


# ---------------------------------------------------------------- windows + split
def windows(rows, secs=1.0):
    """Median of each feature over consecutive 1 s windows within one segment."""
    out = []
    groups = {}
    for sess, label, t, seg, x in rows:
        groups.setdefault((sess, seg, label), []).append((t, x))
    for (sess, seg, label), items in groups.items():
        items.sort()
        t0, buf = items[0][0], []
        for t, x in items:
            if t - t0 >= secs and buf:
                out.append((sess, seg, label, t0, np.median(np.array(buf), axis=0)))
                t0, buf = t, []
            buf.append(x)
        if len(buf) >= 3:
            out.append((sess, seg, label, t0, np.median(np.array(buf), axis=0)))
    return out


def time_split(wins, test_frac=0.25):
    train, test = [], []
    by_seg = {}
    for w in wins:
        by_seg.setdefault((w[0], w[1]), []).append(w)
    for items in by_seg.values():
        items.sort(key=lambda w: w[3])
        cut = int(round(len(items) * (1 - test_frac)))
        train += items[:cut]
        test += items[cut:]
    return train, test


# ---------------------------------------------------------------- model
class Model:
    def __init__(self, classes, mean, std, W, b, metrics=None, trained=None):
        self.classes, self.mean, self.std = list(classes), np.asarray(mean), np.asarray(std)
        self.W, self.b = np.asarray(W), np.asarray(b)
        self.metrics, self.trained = metrics or {}, trained

    def proba(self, x):
        z = (np.atleast_2d(np.asarray(x, dtype=float)) - self.mean) / self.std
        logits = z @ self.W + self.b
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def p_bad(self, x):
        """Probability of any posture other than 'good', and the most likely bad class."""
        p = self.proba(x)[0]
        gi = self.classes.index("good")
        bad = [(p[i], c) for i, c in enumerate(self.classes) if c != "good"]
        top = max(bad) if bad else (0.0, None)
        return float(1 - p[gi]), top[1]

    @property
    def trustworthy(self):
        m = self.metrics
        return m.get("bad_recall", 0) >= 0.8 and m.get("good_specificity", 0) >= 0.9 and m.get("test_windows", 0) >= 20

    def to_json(self):
        return dict(classes=self.classes, mean=self.mean.tolist(), std=self.std.tolist(), W=self.W.tolist(),
                    b=self.b.tolist(), metrics=self.metrics, trained=self.trained, features=FEATURES)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=1)

    @classmethod
    def load(cls, path):
        try:
            with open(path) as f:
                d = json.load(f)
            if d.get("features") != FEATURES:
                return None  # trained on an older feature set: retrain
            return cls(d["classes"], d["mean"], d["std"], d["W"], d["b"], d.get("metrics"), d.get("trained"))
        except (OSError, ValueError, KeyError):
            return None


def fit(X, y, classes, l2=1e-2, lr=0.5, epochs=600):
    X = np.asarray(X, dtype=float)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mean) / std
    Y = np.zeros((len(y), len(classes)))
    for i, c in enumerate(y):
        Y[i, classes.index(c)] = 1
    # balance classes so the long 'good' segments don't dominate
    counts = Y.sum(axis=0)
    wts = (Y @ (len(y) / (len(classes) * np.maximum(counts, 1))))[:, None]
    W = np.zeros((Z.shape[1], len(classes))); b = np.zeros(len(classes))
    for _ in range(epochs):
        logits = Z @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * wts / len(y)
        W -= lr * (Z.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return mean, std, W, b


def evaluate(model, X, y):
    if not len(X):
        return {}
    P = model.proba(X)
    pred = [model.classes[i] for i in P.argmax(axis=1)]
    gi = model.classes.index("good")
    is_bad = np.array([c != "good" for c in y])
    flagged = (1 - P[:, gi]) >= 0.5
    per_class = {}
    for c in model.classes:
        tp = sum(1 for a, b in zip(y, pred, strict=True) if a == c and b == c)
        n_true = sum(1 for a in y if a == c)
        n_pred = sum(1 for b in pred if b == c)
        per_class[c] = dict(recall=round(tp / n_true, 3) if n_true else None,
                            precision=round(tp / n_pred, 3) if n_pred else None, n=n_true)
    return dict(
        accuracy=round(float(np.mean([a == b for a, b in zip(y, pred, strict=True)])), 3),
        bad_recall=round(float(flagged[is_bad].mean()), 3) if is_bad.any() else None,          # slouches caught
        good_specificity=round(float((~flagged[~is_bad]).mean()), 3) if (~is_bad).any() else None,  # no false alarm
        test_windows=int(len(y)), per_class=per_class)


def train_from_folder(folder, model_path=None):
    wins = windows(load_recordings(folder))
    if not wins:
        raise ValueError("No recordings yet. Press R in the app to record your postures.")
    labels = sorted({w[2] for w in wins})
    if "good" not in labels or len(labels) < 2:
        raise ValueError("Need recordings of good posture and at least one bad posture.")
    classes = ["good"] + [c for c in labels if c != "good"]
    train, test = time_split(wins)
    mean, std, W, b = fit([w[4] for w in train], [w[2] for w in train], classes)
    model = Model(classes, mean, std, W, b, trained=time.strftime("%Y-%m-%d %H:%M"))
    model.metrics = evaluate(model, [w[4] for w in test], [w[2] for w in test])
    # final model uses all data; the metrics above stay honest (held-out)
    mean, std, W, b = fit([w[4] for w in wins], [w[2] for w in wins], classes)
    model.mean, model.std, model.W, model.b = mean, std, W, b
    if model_path:
        model.save(model_path)
    return model
