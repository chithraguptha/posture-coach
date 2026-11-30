#!/usr/bin/env python3
"""
PostureCoach - a posture trainer for your Mac.

1. Body scan: measures how you sit right now from the front and from both sides.
2. Correction: guides you (side view) into a better posture, with targets that
   tighten week by week, because tight muscles can't be fixed in one day.
3. Monitoring: while you work with the laptop camera in front of you, it compares
   you to your *corrected* posture (not your old habit) and alerts, then locks the
   screen until you sit properly again.

Keys (main window): B body scan  C recalibrate  P pause  M front/side mode
                    +/- sensitivity  L lock on/off  S snooze  Q quit
Everything runs on this Mac. No video is saved or sent anywhere.
"""
import os, sys, time, json, math, csv, ssl, subprocess, urllib.request
from functools import lru_cache

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import headpose
from drift import Drift, person_box
from temporal import Judge
import personal_model as pm
import report

APP_DIR = os.path.expanduser("~/PostureCoach")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/1/pose_landmarker_full.task")
MODEL_PATH = os.path.join(APP_DIR, "pose_landmarker_full.task")
PROFILE_PATH = os.path.join(APP_DIR, "profile.json")
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
LOG_PATH = os.path.join(APP_DIR, "log.csv")
REF_PATH = os.path.join(APP_DIR, "camera_reference.png")
IS_MAC = sys.platform == "darwin"

DEFAULT_CONFIG = dict(
    sensitivity=4,        # 1 relaxed ... 5 strict
    alert_delay=8,        # seconds of bad posture before the first alert
    lock_enabled=True,
    lock_delay=20,        # further seconds of bad posture before the screen locks
    unlock_hold=5,        # seconds of good posture needed to unlock
    max_lock=120,         # safety: the lock always releases after this many seconds
    snooze_min=5, snooze_per_hour=3,
    break_min=45,
    sound=True,
    monitor_mode="front", # "front" (laptop camera) or "side" (camera beside you)
    camera_index=0,
    use_personal_model=True,  # once trained and accurate on held-out data
    dim_before_lock=True,     # fade the screen gradually between the alert and the lock (needs PyObjC)
    max_dim=0.6,
    status_pill=False,        # small always-on-top status window (F)
)
SENS_K = {1: 1.5, 2: 1.2, 3: 1.0, 4: 0.8, 5: 0.65}

# colours (RGB)
BG = (16, 20, 24); CARD = (27, 33, 40); LINE = (48, 56, 64)
INK = (238, 241, 244); MUT = (154, 165, 176)
GOOD = (23, 168, 101); WARN = (232, 163, 23); BAD = (229, 72, 77); WHITE = (255, 255, 255)

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, M_L, M_R = 0, 2, 5, 7, 8, 9, 10
L_SH, R_SH, L_EL, R_EL, L_HIP, R_HIP = 11, 12, 13, 14, 23, 24


def rec_dir():
    return os.path.join(APP_DIR, "recordings")


def model_path():
    return os.path.join(APP_DIR, "personal_model.json")


def report_path():
    return os.path.join(APP_DIR, "report.html")


# ---------------------------------------------------------------- storage
def load_json(path, default):
    try:
        with open(path) as f:
            d = json.load(f)
        if isinstance(default, dict):
            out = dict(default); out.update(d); return out
        return d
    except Exception:
        return default.copy() if isinstance(default, dict) else default


def save_json(path, data):
    os.makedirs(APP_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------- mac helpers
def notify(msg):
    if IS_MAC:
        safe = msg.replace('"', "'")
        subprocess.Popen(["osascript", "-e", f'display notification "{safe}" with title "PostureCoach"'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def beep(cfg, sound="Funk"):
    if cfg["sound"] and IS_MAC:
        subprocess.Popen(["afplay", f"/System/Library/Sounds/{sound}.aiff"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def screen_size():
    try:
        from AppKit import NSScreen
        f = NSScreen.mainScreen().frame()
        return int(f.size.width), int(f.size.height)
    except Exception:
        return 1440, 900


def elevate_lock_window(title, on):
    """With PyObjC: keep the lock window above every app and Space, hide the Dock
    and menu bar and block Cmd+Tab while locked. Without PyObjC it is still a
    full-screen, always-on-top window."""
    try:
        from AppKit import NSApplication
        app = NSApplication.sharedApplication()
        if on:
            for w in app.windows():
                try:
                    if str(w.title()) == title:
                        w.setLevel_(1000)  # screen-saver level
                        w.setCollectionBehavior_((1 << 0) | (1 << 8) | (1 << 4))  # all spaces, fullscreen aux, stationary
                        w.makeKeyAndOrderFront_(None)
                except Exception:
                    pass
            app.activateIgnoringOtherApps_(True)
            try:  # hide dock + menu bar, disable process switching
                app.setPresentationOptions_((1 << 1) | (1 << 3) | (1 << 5))
            except Exception:
                pass
        else:
            app.setPresentationOptions_(0)
    except Exception:
        pass


def tweak_window(title, level=None, alpha=None, click_through=None, frame=None, borderless=False):
    """Adjust one of our OpenCV windows through PyObjC. Returns False when that isn't possible."""
    try:
        from AppKit import NSApplication, NSScreen
        from Foundation import NSMakeRect
    except Exception:
        return False
    try:
        for w in NSApplication.sharedApplication().windows():
            if str(w.title()) != title:
                continue
            if borderless:
                w.setStyleMask_(0)
            if level is not None:
                w.setLevel_(level)
                w.setCollectionBehavior_((1 << 0) | (1 << 8) | (1 << 4))
            if frame == "screen":
                f = NSScreen.mainScreen().frame()
                w.setFrame_display_(f, True)
            elif frame is not None:
                x, y, fw, fh = frame
                sf = NSScreen.mainScreen().frame()
                w.setFrame_display_(NSMakeRect(sf.size.width - fw - x, sf.size.height - fh - y, fw, fh), True)
            if alpha is not None:
                w.setOpaque_(False)
                w.setAlphaValue_(float(alpha))
            if click_through is not None:
                w.setIgnoresMouseEvents_(bool(click_through))
            return True
    except Exception:
        return False
    return False


def open_file(path):
    if IS_MAC:
        subprocess.Popen(["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------- drawing helpers
@lru_cache(maxsize=64)
def font(size, bold=False):
    cands = [("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
             ("/System/Library/Fonts/SFNS.ttf", 0),
             ("/Library/Fonts/Arial.ttf", 0),
             ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0)]
    for path, idx in cands:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=idx)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def wrap(d, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def text_block(d, xy, text, f, fill, width, gap=4):
    x, y = xy
    for line in wrap(d, text, f, width):
        d.text((x, y), line, font=f, fill=fill)
        y += f.size + gap
    return y


# ---------------------------------------------------------------- geometry
class Pt:
    __slots__ = ("x", "y", "z", "v")

    def __init__(self, x, y, z, v):
        self.x, self.y, self.z, self.v = x, y, z, v


def to_points(lms, W, H):
    out = []
    for lm in lms:
        if isinstance(lm, dict):
            x, y, z, v = lm["x"], lm["y"], lm["z"], lm.get("visibility")
        else:
            x, y, z, v = lm.x, lm.y, lm.z, lm.visibility
        out.append(Pt(x * W, y * H, z * W, 1.0 if v is None else v))
    return out


def ang_v(dx, dy):
    """Angle from vertical (pointing up) in degrees; positive = dx direction."""
    return math.degrees(math.atan2(dx, -dy))


def wrap180(a):
    a = ((a + 180) % 360) - 180
    if a > 90: a -= 180
    if a < -90: a += 180
    return a


def front_measure(p, size=None):
    n, le, re, ls, rs = p[NOSE], p[L_EAR], p[R_EAR], p[L_SH], p[R_SH]
    if min(ls.v, rs.v, n.v) < 0.5:
        return None, "Face the camera with your face and both shoulders visible."
    ears = le.v > 0.3 and re.v > 0.3
    ey = ((p[L_EYE].x + p[R_EYE].x) / 2, (p[L_EYE].y + p[R_EYE].y) / 2)
    mo = ((p[M_L].x + p[M_R].x) / 2, (p[M_L].y + p[M_R].y) / 2)
    face = max(math.hypot(le.x - re.x, le.y - re.y) if ears else 0,
               math.hypot(ey[0] - mo[0], ey[1] - mo[1]) / 0.45)
    if face <= 1:
        return None, "Move into the camera view."
    sw = math.hypot(ls.x - rs.x, ls.y - rs.y)
    if sw / face < 1.4:
        return None, "Turn to face the camera straight on."
    smx, smy, smz = (ls.x + rs.x) / 2, (ls.y + rs.y) / 2, (ls.z + rs.z) / 2
    emx, emy = ((le.x + re.x) / 2, (le.y + re.y) / 2) if ears else (n.x, n.y - face * 0.15)
    m = dict(slumpY=smy, face=face,
             neck=(smy - emy) / face, round=sw / face, fwd=(smz - n.z) / face,
             down=(n.y - emy) / face,
             tilt=wrap180(math.degrees(math.atan2(ls.y - rs.y, ls.x - rs.x))),
             head=wrap180(math.degrees(math.atan2(le.y - re.y, le.x - re.x))) if ears else 0.0)
    m["cx"] = smx
    lh, rh = p[L_HIP], p[R_HIP]
    if lh.v > 0.6 and rh.v > 0.6:
        m["lean"] = ang_v(smx - (lh.x + rh.x) / 2, smy - (lh.y + rh.y) / 2)
    if size is not None:
        hp = headpose.estimate(p, *size)
        if hp:
            m.update(hp)
    return m, None


def side_measure(p, need_hip=True):
    lsum = p[L_EAR].v + p[L_SH].v + p[L_HIP].v
    rsum = p[R_EAR].v + p[R_SH].v + p[R_HIP].v
    side = "left" if lsum >= rsum else "right"
    e, s, h = (p[L_EAR], p[L_SH], p[L_HIP]) if side == "left" else (p[R_EAR], p[R_SH], p[R_HIP])
    if s.v < 0.5 or e.v < 0.4:
        return None, "Your ear and shoulder must be visible from the side."
    has_hip = h.v > 0.5
    if need_hip and not has_hip:
        return None, "Move back so your hip is visible too (ear, shoulder and hip)."
    span = abs(p[L_SH].x - p[R_SH].x)
    ref = math.hypot(s.x - h.x, s.y - h.y) if has_hip else abs(e.y - s.y) * 2
    if span > 0.45 * ref:
        return None, "Turn further sideways: your side should face the camera."
    facing = 1 if p[NOSE].x > e.x else -1
    m = dict(side=side, neck=ang_v((e.x - s.x) * facing, e.y - s.y), sx=s.x, sy=s.y, scale=max(1.0, ref))
    if has_hip:
        m["torso"] = ang_v((s.x - h.x) * facing, s.y - h.y)
        m["torsoLen"] = math.hypot(s.x - h.x, s.y - h.y)
    return m, None


def median_dict(samples):
    out = {}
    if not samples:
        return out
    keys = set().union(*[s.keys() for s in samples])
    for k in keys:
        vals = sorted(s[k] for s in samples if isinstance(s.get(k), (int, float)))
        if len(vals) > len(samples) / 2:
            out[k] = vals[len(vals) // 2]
        elif k == "side":
            out[k] = samples[-1].get("side")
    return out


# ---------------------------------------------------------------- checks
FRONT_CHECKS = [
    # key, label, dir (+1 bigger is bad / -1 smaller is bad / 0 either), threshold, unit, message
    ("slump", "Back slumping", +1, 0.22, "", "Your back is slumping: shoulders are sinking. Sit tall, hips back in the chair."),
    ("neck", "Neck length", -1, 0.10, "%", "Head is sinking toward your shoulders. Lengthen your neck, lift your chest."),
    ("round", "Shoulder rounding", -1, 0.06, "%", "Shoulders are rounding forward. Pull shoulder blades back and down."),
    ("fwd", "Head forward", +1, 0.45, "", "Head is pushing forward. Tuck your chin, ears over shoulders."),
    ("pitch", "Head nod down", +1, 12, "°", "You're bending your neck to look down. Raise the screen or lift your chin."),
    ("down", "Looking down", +1, 0.22, "", "You're bending your neck to look down. Raise the screen or lift your chin."),
    ("lean", "Torso lean", 0, 7, "°", "Your upper body is leaning. Sit square in the chair."),
    ("dist", "Screen distance", +1, 0.12, "%", "Leaning in toward the screen. Sit back against the chair."),
    ("tilt", "Shoulder level", 0, 5, "°", "Shoulders are uneven. Stop leaning on one side."),
    ("head", "Head tilt", 0, 8, "°", "Head is tilted to one side."),
]
# Checks that depend on where the head points; skipped while you look at another screen.
HEAD_KEYS = {"neck", "fwd", "down", "pitch", "head"}
TURN_LIMIT = 25.0  # degrees of head turn (vs calibration) treated as "looking elsewhere"


def derive_front(m, b):
    """Differences between a measurement and the calibrated baseline, per check."""
    has_pose = "pitch" in m and "pitch" in b
    d = {"slump": (m["slumpY"] - b["slumpY"]) / b["face"],
         "neck": m["neck"] / b["neck"] - 1 if b.get("neck") else None,
         "round": m["round"] / b["round"] - 1,
         "fwd": m["fwd"] - b["fwd"],
         "pitch": wrap180(m["pitch"] - b["pitch"]) if has_pose else None,
         "down": None if has_pose else m["down"] - b["down"],
         "lean": (m["lean"] - b["lean"]) if ("lean" in m and "lean" in b) else None,
         "dist": m["face"] / b["face"] - 1,
         "tilt": m["tilt"] - b["tilt"],
         "head": wrap180(m["roll"] - b["roll"]) if has_pose else m["head"] - b["head"]}
    turned = has_pose and abs(wrap180(m["yaw"] - b["yaw"])) > TURN_LIMIT
    if turned:
        for k in HEAD_KEYS:
            d[k] = None
    return d, turned


def calibration_noise(samples, base):
    """Robust spread (scaled MAD) of each check across the calibration samples.
    A check is never judged more finely than ~3x your own resting wobble."""
    vals = {}
    for s in samples:
        d, _ = derive_front(s, base)
        for k, v in d.items():
            if v is not None:
                vals.setdefault(k, []).append(v)
    noise = {}
    for k, vs in vals.items():
        if len(vs) >= 5:
            med = float(np.median(vs))
            noise[k] = round(1.4826 * float(np.median([abs(v - med) for v in vs])), 4)
    return noise


def front_checks(m, b, k):
    """Per-frame result: rows for display and (key, frac, message) for the Judge.
    frac is how far past its limit a check is (1.0 = at the limit)."""
    d, turned = derive_front(m, b)
    noise = b.get("noise", {})
    rows, checks, ok_sum, n = [], [], 0.0, 0
    for key, label, dr, thr, unit, msg in FRONT_CHECKS:
        v = d.get(key)
        if v is None:
            if key == "down" and "pitch" in m:
                continue  # replaced by the true head angle
            rows.append((label, "turned" if (turned and key in HEAD_KEYS) else "n/a", None))
            checks.append((key, None, msg))
            continue
        limit = max(thr * k, 3 * noise.get(key, 0.0))
        bad = abs(v) if dr == 0 else dr * v
        frac = max(0.0, bad) / limit
        ok_sum += max(0.0, 1 - frac / 2); n += 1
        shown = f"{v*100:+.0f}%" if unit == "%" else (f"{v:+.0f}°" if unit == "°" else f"{v:+.2f}")
        rows.append((label, shown, frac))
        checks.append((key, frac, msg))
    return rows, checks, round(100 * ok_sum / n) if n else 0


def evaluate_front(m, b, k):
    """Instantaneous verdict for one frame (the app itself smooths with a Judge)."""
    rows, checks, score = front_checks(m, b, k)
    issues = sorted(((f, msg) for _, f, msg in checks if f is not None and f >= 1), reverse=True)
    return rows, [msg for _, msg in issues], score


def side_checks(m, t, k):
    rows, checks, ok_sum, n = [], [], 0.0, 0

    def add(key, label, value, excess, tol, msg, unit="°"):
        nonlocal ok_sum, n
        frac = max(0.0, excess) / (tol * k)
        ok_sum += max(0.0, 1 - frac / 2); n += 1
        rows.append((label, f"{value:.0f}{unit}", frac))
        checks.append((key, frac, msg))

    add("neckA", "Neck angle", m["neck"], m["neck"] - t["neck_target"], 5,
        "Forward head. Tuck your chin and bring your ear over your shoulder.")
    if "torso" in m:
        add("fwdback", "Back: forward", m["torso"], m["torso"] - t["torso_max"], 5,
            "Your back is bending forward. Sit up from the hips, lift your chest.")
        add("backslouch", "Back: slouch back", m["torso"], t["torso_min"] - m["torso"], 7,
            "You're slouching backward. Sit upright with your lower back supported.")
    else:
        rows.append(("Back angle", "hip hidden", None))
        checks += [("fwdback", None, ""), ("backslouch", None, "")]
    return rows, checks, round(100 * ok_sum / n) if n else 0


def evaluate_side(m, t, k):
    rows, checks, score = side_checks(m, t, k)
    issues = sorted(((f, msg) for _, f, msg in checks if f is not None and f >= 1), reverse=True)
    return rows, [msg for _, msg in issues], score


# ---------------------------------------------------------------- assessment
def rate(v, bands):
    for limit, word, col in bands:
        if v <= limit:
            return word, col
    return bands[-1][1], bands[-1][2]


def make_targets(nat, first_scan, now):
    weeks = max(0.0, (now - first_scan) / (7 * 86400))
    nn = nat.get("neck", 15.0)
    neck_target = max(12.0, nn - 5 - 2 * weeks)
    nt = nat.get("torso", 5.0)
    torso_max = 10.0 if nt <= 22 else max(10.0, nt - 12 - 2 * weeks)
    return dict(neck_target=round(neck_target, 1), torso_max=round(torso_max, 1), torso_min=-12.0, weeks=round(weeks, 1))


# ---------------------------------------------------------------- the coach
class Hold:
    def __init__(self, secs):
        self.secs, self.start, self.last, self.samples = secs, None, None, []

    def feed(self, sample, now):
        if sample is not None:
            if self.start is None:
                self.start = now
            self.last = now
            self.samples.append(sample)
        elif self.start is not None and now - (self.last or now) > 1.0:
            self.start, self.samples = None, []

    @property
    def progress(self):
        return 0.0 if self.start is None else min(1.0, (self.last - self.start) / self.secs)


class Coach:
    W, H = 1240, 720
    CAM = (20, 72, 800, 600)  # x, y, w, h

    def __init__(self):
        os.makedirs(APP_DIR, exist_ok=True)
        self.cfg = load_json(CONFIG_PATH, DEFAULT_CONFIG)
        self.profile = load_json(PROFILE_PATH, {})
        self.buttons = {"main": [], "lock": []}
        self.smooth = None
        self.state = "monitor" if self.profile.get("front_base") else "intro"
        self.step = None; self.hold = None; self.msg = ""; self.hint = ""
        self.scan = {}
        self.paused = False
        self.status = ("Starting…", MUT, "")
        self.rows, self.score = [], None
        self.bad_since = None; self.alerted = False
        self.locked = False; self.lock_start = 0; self.good_since = None; self.lock_cooldown = 0
        self.snoozes = []; self.snooze_until = 0
        self.last_seen = time.time(); self.sit_start = time.time(); self.break_sent = False
        self.correct_start = None
        self.today = time.strftime("%Y-%m-%d")
        self.min_acc = dict(good=0.0, total=0.0, alerts=0, locks=0, score_sum=0.0, score_n=0, t=time.time())
        self.day = self._load_today()
        self.last_tick = time.time()
        self.cam_frame = None; self.points = None
        self.judge = Judge()
        self.model = pm.Model.load(model_path())
        self.recorder = None; self.train_result = None
        self.dim_alpha = 0.0
        self.drift = Drift(REF_PATH)
        self.size = None; self.frame = None
        self.moved_since = None; self.last_drift_check = 0.0

    # ---------- logging
    def _load_today(self):
        day = dict(good=0.0, total=0.0, alerts=0, locks=0)
        try:
            with open(LOG_PATH) as f:
                for r in csv.DictReader(f):
                    if r["date"] == self.today:
                        day["good"] += float(r["good_s"]); day["total"] += float(r["total_s"])
                        day["alerts"] += int(r["alerts"]); day["locks"] += int(r["locks"])
        except Exception:
            pass
        return day

    def _flush_log(self, now):
        a = self.min_acc
        if now - a["t"] < 60:
            return
        if a["total"] > 0 or a["alerts"]:
            new = not os.path.exists(LOG_PATH)
            with open(LOG_PATH, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["date", "time", "good_s", "total_s", "alerts", "locks", "avg_score", "mode"])
                w.writerow([time.strftime("%Y-%m-%d"), time.strftime("%H:%M"), round(a["good"], 1), round(a["total"], 1),
                            a["alerts"], a["locks"], round(a["score_sum"] / a["score_n"]) if a["score_n"] else "",
                            self.cfg["monitor_mode"]])
        if time.strftime("%Y-%m-%d") != self.today:
            self.today = time.strftime("%Y-%m-%d"); self.day = dict(good=0.0, total=0.0, alerts=0, locks=0)
        self.min_acc = dict(good=0.0, total=0.0, alerts=0, locks=0, score_sum=0.0, score_n=0, t=now)

    # ---------- actions
    def k(self):
        return SENS_K.get(int(self.cfg["sensitivity"]), 1.0)

    def start_scan(self):
        self.unlock(); self.state = "scan"; self.scan = {}
        self.step = "front"; self.hold = Hold(5); self.smooth = None

    def start_recalibrate(self):
        self.unlock(); self.state = "front_capture"; self.hold = Hold(8); self.smooth = None

    def toggle_mode(self):
        if self.cfg["monitor_mode"] == "front":
            if not self.profile.get("targets"):
                self.status = ("Side mode needs a body scan", WARN, "Run the body scan (B) with the side steps first.")
                return
            self.cfg["monitor_mode"] = "side"
        else:
            self.cfg["monitor_mode"] = "front"
        save_json(CONFIG_PATH, self.cfg); self.smooth = None; self.bad_since = None; self.unlock(); self.judge.reset()

    def snooze(self):
        now = time.time()
        self.snoozes = [t for t in self.snoozes if now - t < 3600]
        if len(self.snoozes) >= self.cfg["snooze_per_hour"]:
            self.status = ("No snoozes left", BAD, "You've used all snoozes this hour. Fix your posture to unlock.")
            return
        self.snoozes.append(now); self.snooze_until = now + self.cfg["snooze_min"] * 60; self.dim_alpha = 0.0
        self.unlock(); self.bad_since = None

    def unlock(self):
        if self.locked:
            self.locked = False; self.good_since = None; self.lock_cooldown = time.time() + 30

    def ease_target(self):
        t = self.profile.get("targets")
        if t:
            t["neck_target"] = round(t["neck_target"] + 3, 1); t["torso_max"] = round(t["torso_max"] + 3, 1)
            save_json(PROFILE_PATH, self.profile); self.correct_start = time.time()

    # ---------- main update, called every processed frame
    def update(self, lms, W, H, now, frame=None):
        dt = min(1.0, now - self.last_tick); self.last_tick = now
        self.size = (W, H); self.frame = frame
        self.points = to_points(lms, W, H) if lms is not None else None
        p = self.points
        if p is None:
            if now - self.last_seen > 5 and self.locked:
                self.unlock()
            if now - self.last_seen > 120:
                self.sit_start = now; self.break_sent = False
            if self.state in ("scan", "correct", "front_capture") and self.hold:
                self.hold.feed(None, now)
            self.status = ("Away", MUT, "No one in view."); self.bad_since = None; self.dim_alpha = 0.0
            self._flush_log(now)
            return
        self.last_seen = now

        if self.state == "intro":
            return
        if self.state == "scan":
            return self._update_scan(p, now)
        if self.state == "report":
            return
        if self.state == "correct":
            return self._update_correct(p, now)
        if self.state == "front_capture":
            return self._update_front_capture(p, now)
        if self.state == "monitor":
            return self._update_monitor(p, now, dt)
        if self.state == "record":
            return self._update_record(p, now)

    def _update_scan(self, p, now):
        if self.step == "front":
            m, err = front_measure(p, self.size)
            self.msg = "Step 1 of 3 · Front"
            self.hint = err or "Sit exactly how you usually work. Don't fix anything. Hold still…"
            self.hold.feed(m, now)
            if self.hold.progress >= 1:
                self.scan["front"] = median_dict(self.hold.samples)
                self.step, self.hold = "side1", Hold(5)
        else:
            m, err = side_measure(p, need_hip=True)
            first = self.step == "side1"
            want = None if first else ("right" if self.scan["side1"]["side"] == "left" else "left")
            if m and want and m["side"] != want:
                m, err = None, f"Now turn the other way: your {want.upper()} side should face the camera."
            self.msg = f"Step {2 if first else 3} of 3 · {'Side' if first else 'Other side'}"
            self.hint = err or "Sit the way you usually do. Hold still…"
            self.hold.feed(m, now)
            if self.hold.progress >= 1:
                self.scan[self.step] = median_dict(self.hold.samples)
                if first:
                    self.step, self.hold = "side2", Hold(5)
                else:
                    self._finish_scan(now)

    def skip_side(self):
        if self.state == "scan" and self.step in ("side1", "side2"):
            self._finish_scan(time.time(), front_only=True)

    def _finish_scan(self, now, front_only=False):
        sides = [self.scan[s] for s in ("side1", "side2") if s in self.scan and not front_only]
        nat = {}
        if sides:
            nat["neck"] = sum(s["neck"] for s in sides) / len(sides)
            ts = [s["torso"] for s in sides if "torso" in s]
            if ts: nat["torso"] = sum(ts) / len(ts)
            if len(sides) == 2:
                nat["neck_asym"] = abs(sides[0]["neck"] - sides[1]["neck"])
        f = self.scan.get("front", {})
        nat["shoulder_tilt"] = abs(f.get("tilt", 0)); nat["head_tilt"] = abs(f.get("head", 0))
        self.profile.setdefault("first_scan", now)
        self.profile["last_scan"] = now
        self.profile.setdefault("history", []).append(dict(t=now, **{k: round(v, 1) for k, v in nat.items()}))
        self.profile["natural"] = nat
        self.profile["targets"] = make_targets(nat, self.profile["first_scan"], now) if sides else None
        save_json(PROFILE_PATH, self.profile)
        self.state = "report"

    def after_report(self):
        if self.profile.get("targets"):
            self.state = "correct"; self.hold = Hold(5); self.correct_start = time.time(); self.smooth = None
        else:
            self.start_recalibrate()

    def _update_correct(self, p, now):
        t = self.profile["targets"]
        m, err = side_measure(p, need_hip=True)
        self.msg = "Get into your target posture (side view)"
        if not m:
            self.hint = err; self.hold.feed(None, now); self.rows = []; return
        m = self._smooth(m)
        fixes = []
        if m["neck"] > t["neck_target"]:
            fixes.append("Tuck your chin and glide your head back until your ear is over your shoulder.")
        if m.get("torso", 0) > t["torso_max"]:
            fixes.append("Sit back: hips all the way to the chair back, then lift your chest up.")
        if m.get("torso", 0) < t["torso_min"]:
            fixes.append("Come off the backrest a little and sit tall.")
        self.rows = [("Neck angle", f"{m['neck']:.0f}° (target ≤{t['neck_target']:.0f}°)", 0 if m["neck"] <= t["neck_target"] else 1.2),
                     ("Back angle", f"{m.get('torso', 0):.0f}° (target {t['torso_min']:.0f} to {t['torso_max']:.0f}°)",
                      0 if t["torso_min"] <= m.get("torso", 0) <= t["torso_max"] else 1.2)]
        if fixes:
            self.hint = " ".join(fixes)
            if now - (self.correct_start or now) > 60:
                self.hint += "  Can't reach it yet? Press E to ease the target by 3°."
            self.hold.feed(None, now); self.hold.start = None; self.hold.samples = []
        else:
            self.hint = "That's it! Remember how this feels. Hold it…"
            self.hold.feed(m, now)
            if self.hold.progress >= 1:
                self.profile["side_corrected"] = median_dict(self.hold.samples)
                save_json(PROFILE_PATH, self.profile)
                self.state, self.hold, self.smooth = "front_capture", Hold(8), None

    def _update_front_capture(self, p, now):
        m, err = front_measure(p, self.size)
        self.msg = "Turn back to face the laptop"
        self.hint = err or ("Keep the corrected posture: ears over shoulders, chest up, hips back. "
                            "Breathe normally and look around your screen as you would while working…"
                            if self.profile.get("side_corrected") else
                            "Sit as tall as you can: hips back, chest up, chin tucked. "
                            "Breathe normally and look around your screen…")
        self.hold.feed(m, now)
        if self.hold.progress >= 1:
            base = median_dict(self.hold.samples)
            base["noise"] = calibration_noise(self.hold.samples, base)
            self.profile["front_base"] = base
            save_json(PROFILE_PATH, self.profile)
            if self.frame is not None and self.size:
                self.drift.set_reference(self.frame, person_box(p, *self.size))
            self.judge.reset(); self.moved_since = None
            self.state = "monitor"; self.smooth = None; self.bad_since = None
            self.cfg["monitor_mode"] = "front"; save_json(CONFIG_PATH, self.cfg)
            beep(self.cfg, "Glass"); notify("Calibrated. I'll watch your posture now.")

    # ---------- personal model
    def start_recording(self, protocol=None, settle=None):
        if not self.profile.get("front_base"):
            self.status = ("Calibrate first", WARN, "Run the body scan before recording postures.")
            return
        self.unlock()
        self.recorder = pm.Recorder(protocol or pm.PROTOCOL, pm.SETTLE if settle is None else settle)
        self.state = "record"; self.status = ("Recording", MUT, "")

    def _update_record(self, p, now):
        r = self.recorder
        m, err = front_measure(p, self.size)
        feats = None
        if m:
            base = self.profile["front_base"]
            feats = pm.feature_vector(derive_front(m, base)[0], m, base)
        r.feed(now, feats)
        self.hint = err or ""
        if r.done:
            r.save(rec_dir())
            self.retrain()
            self.state = "model_report"

    def retrain(self):
        try:
            self.model = pm.train_from_folder(rec_dir(), model_path())
            self.train_result = None
        except ValueError as e:
            self.train_result = str(e)
        self.judge.reset()

    def make_report(self, open_it=True):
        path = report.write_report(LOG_PATH, self.profile, report_path())
        if open_it:
            open_file(path)
        return path

    def render_pill(self):
        """Small status window: coloured dot, status and score."""
        label, col, _ = self.status
        img = Image.new("RGB", (300, 64), BG)
        d = ImageDraw.Draw(img)
        d.ellipse((16, 20, 40, 44), fill=col)
        d.text((54, 18), label, font=font(20, True), fill=INK)
        if self.score is not None and self.state == "monitor":
            s = str(self.score)
            d.text((300 - 16 - d.textlength(s, font=font(20, True)), 18), s, font=font(20, True), fill=MUT)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def model_active(self):
        return bool(self.model and self.cfg.get("use_personal_model") and self.model.trustworthy
                    and self.cfg["monitor_mode"] == "front")

    def _camera_moved(self, p, now):
        if self.frame is None or self.size is None or now - self.last_drift_check < 2.0:
            return self.moved_since is not None and now - self.moved_since > 8
        self.last_drift_check = now
        if self.drift.moved(self.frame, person_box(p, *self.size)):
            self.moved_since = self.moved_since or now
        else:
            self.moved_since = None
        return self.moved_since is not None and now - self.moved_since > 8

    def _smooth(self, m, a=0.3):
        if self.smooth is None or set(self.smooth) != set(m):
            self.smooth = dict(m); return self.smooth
        for key, v in m.items():
            if isinstance(v, (int, float)):
                self.smooth[key] += a * (v - self.smooth[key])
            else:
                self.smooth[key] = v
        return self.smooth

    def _update_monitor(self, p, now, dt):
        if self.paused:
            self.status = ("Paused", MUT, "Press P to resume."); self.dim_alpha = 0.0; return
        mode = self.cfg["monitor_mode"]
        if mode == "front":
            m, err = front_measure(p, self.size)
            if not m:
                self.status = ("Adjust camera", WARN, err); return
            if self._camera_moved(p, now):
                self.status = ("Camera moved", WARN, "The camera or laptop lid has moved since calibration. "
                               "Sit in your good posture and press C to recalibrate.")
                self.bad_since = None
                return
            base = self.profile["front_base"]
            self.rows, checks, inst = front_checks(m, base, self.k())
            pos = (m["cx"] / m["face"], m["slumpY"] / m["face"])
            if self.model_active():
                # the personal model decides; the rule rows stay on screen for information
                p_bad, cls = self.model.p_bad(pm.feature_vector(derive_front(m, base)[0], m, base))
                limit = 0.6 + 0.1 * (self.k() - 1)  # higher sensitivity -> lower probability needed
                frac = p_bad / max(0.3, limit)
                self.rows = [("Personal model", f"{p_bad * 100:.0f}% off", frac)] + self.rows
                checks = [("model", frac, pm.MESSAGES.get(cls, "Fix your posture."))]
        else:
            m, err = side_measure(p, need_hip=False)
            if not m:
                self.status = ("Adjust camera", WARN, err); return
            self.rows, checks, inst = side_checks(m, self.profile["targets"], self.k())
            pos = (m["sx"] / m["scale"], m["sy"] / m["scale"])
        issues, score, frozen = self.judge.update(now, checks, pos)
        self.score = score if score is not None else inst
        if frozen:
            self.status = ("Moving…", MUT, "Waiting for you to settle.")
            return
        bad = bool(issues)
        a = self.min_acc
        a["total"] += dt; a["good"] += 0 if bad else dt; a["score_sum"] += self.score; a["score_n"] += 1
        self.day["total"] += dt; self.day["good"] += 0 if bad else dt

        if bad:
            self.good_since = None
            self.bad_since = self.bad_since or now
            dur = now - self.bad_since
            if dur >= self.cfg["alert_delay"]:
                self.status = ("Fix posture", BAD, issues[0])
                if not self.alerted:
                    self.alerted = True; a["alerts"] += 1; self.day["alerts"] += 1
                    beep(self.cfg); notify(issues[0])
                can_lock = (self.cfg["lock_enabled"] and now > self.snooze_until and now > self.lock_cooldown)
                if self.cfg.get("dim_before_lock") and not self.locked and now > self.snooze_until:
                    ramp = (dur - self.cfg["alert_delay"]) / max(1.0, self.cfg["lock_delay"])
                    cap = self.cfg["max_dim"] if self.cfg["lock_enabled"] else self.cfg["max_dim"] / 2
                    self.dim_alpha = round(min(cap, max(0.0, ramp) * self.cfg["max_dim"]), 3)
                if can_lock and not self.locked and dur >= self.cfg["alert_delay"] + self.cfg["lock_delay"]:
                    self.locked = True; self.lock_start = now; a["locks"] += 1; self.day["locks"] += 1
                    self.dim_alpha = 0.0
                    beep(self.cfg, "Sosumi")
            else:
                self.status = ("Watch it", WARN, issues[0])
        else:
            self.bad_since = None; self.alerted = False; self.dim_alpha = 0.0
            if self.locked:
                self.good_since = self.good_since or now
                if now - self.good_since >= self.cfg["unlock_hold"]:
                    self.unlock(); beep(self.cfg, "Glass")
                self.status = ("Holding…", GOOD, "Keep it there to unlock.")
            else:
                self.status = ("Good posture", GOOD, "Keep it up.")
        if self.locked and now - self.lock_start > self.cfg["max_lock"]:
            self.unlock(); self.status = ("Lock released", WARN, "Safety release after " + str(self.cfg["max_lock"]) + " s. Sit up!")
        if self.cfg["break_min"] and now - self.sit_start > self.cfg["break_min"] * 60 and not self.break_sent:
            self.break_sent = True; beep(self.cfg, "Hero")
            notify(f"You've been sitting {self.cfg['break_min']} min. Stand up, walk, do 10 band pull-aparts.")
        self._flush_log(now)

    # ---------------------------------------------------------------- rendering
    def _draw_skeleton(self, frame, bad=False):
        p = self.points
        if not p:
            return
        col = (77, 72, 229) if bad else (101, 168, 23)  # BGR
        lw = max(2, frame.shape[1] // 300)
        for a, b in [(L_SH, R_SH), (L_SH, L_EL), (R_SH, R_EL), (L_EAR, NOSE), (NOSE, R_EAR), (L_SH, L_HIP),
                     (R_SH, R_HIP), (L_HIP, R_HIP), (L_EAR, L_SH), (R_EAR, R_SH)]:
            if p[a].v > 0.4 and p[b].v > 0.4:
                cv2.line(frame, (int(p[a].x), int(p[a].y)), (int(p[b].x), int(p[b].y)), col, lw, cv2.LINE_AA)
        for i in (NOSE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_HIP, R_HIP):
            if p[i].v > 0.4:
                cv2.circle(frame, (int(p[i].x), int(p[i].y)), lw * 2, col, -1, cv2.LINE_AA)
        fb = self.profile.get("front_base")
        if self.state == "monitor" and self.cfg["monitor_mode"] == "front" and fb:
            y = int(fb["slumpY"])
            for x in range(0, frame.shape[1], 24):
                cv2.line(frame, (x, y), (x + 12, y), (255, 255, 255), 1, cv2.LINE_AA)

    def _cam_image(self, frame, size):
        f = frame.copy()
        self._draw_skeleton(f, bad=self.status[1] == BAD)
        f = cv2.flip(f, 1)
        h, w = f.shape[:2]; tw, th = size
        s = max(tw / w, th / h)
        f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        y0 = (f.shape[0] - th) // 2; x0 = (f.shape[1] - tw) // 2
        f = f[y0:y0 + th, x0:x0 + tw]
        return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))

    def _button(self, d, win, rect, label, action, primary=False):
        x, y, w, h = rect
        d.rounded_rectangle((x, y, x + w, y + h), 9, fill=INK if primary else CARD, outline=LINE)
        f = font(15, True)
        tw = d.textlength(label, font=f)
        d.text((x + (w - tw) / 2, y + (h - 17) / 2), label, font=f, fill=BG if primary else INK)
        self.buttons[win].append(((x, y, x + w, y + h), action))

    def _bar(self, d, x, y, w, frac):
        d.rounded_rectangle((x, y, x + w, y + 9), 4, fill=LINE)
        if frac is None:
            return
        fill = BAD if frac >= 1 else WARN if frac > 0.6 else GOOD
        ww = max(6, int(w * max(0.04, min(1, 1 - frac / 2))))
        d.rounded_rectangle((x, y, x + ww, y + 9), 4, fill=fill)

    def render(self, frame):
        self.buttons["main"] = []
        img = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(img)
        d.text((20, 18), "PostureCoach", font=font(28, True), fill=INK)
        sub = {"intro": "Welcome", "scan": "Body scan", "report": "Your posture report", "correct": "Correction",
               "front_capture": "Calibration", "record": "Recording your postures", "model_report": "Personal model",
               "monitor": f"Monitoring · {self.cfg['monitor_mode']} camera"
               + (" · personal model" if self.model_active() else "")}[self.state]
        d.text((32 + d.textlength("PostureCoach", font=font(28, True)), 29), sub, font=font(16), fill=MUT)
        cx, cy, cw, ch = self.CAM
        if frame is not None:
            img.paste(self._cam_image(frame, (cw, ch)), (cx, cy))
        else:
            d.rectangle((cx, cy, cx + cw, cy + ch), fill=(11, 14, 17))
            d.text((cx + 30, cy + ch // 2), "Waiting for camera…", font=font(20), fill=MUT)
        px, pw = cx + cw + 24, self.W - (cx + cw + 24) - 20
        getattr(self, "_panel_" + self.state)(d, img, px, cy, pw)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _overlay_instruction(self, d, title, hint, progress):
        cx, cy, cw, ch = self.CAM
        d.rectangle((cx, cy + ch - 120, cx + cw, cy + ch), fill=(0, 0, 0))
        d.text((cx + 20, cy + ch - 110), title, font=font(24, True), fill=WHITE)
        text_block(d, (cx + 20, cy + ch - 76), hint or "", font(17), (220, 225, 230), cw - 40)
        d.rectangle((cx, cy + ch - 8, cx + cw, cy + ch), fill=(40, 40, 40))
        d.rectangle((cx, cy + ch - 8, cx + int(cw * progress), cy + ch), fill=GOOD)

    def _panel_intro(self, d, img, x, y, w):
        d.text((x, y), "Let's find out how you sit", font=font(24, True), fill=INK)
        yy = text_block(d, (x, y + 40), "Before measuring anything, I'll scan you from three angles: front, "
                        "left side and right side. Sit the way you normally work. Don't correct yourself yet.", font(16), MUT, w)
        yy = text_block(d, (x, yy + 12), "You'll need to turn your chair sideways for the side views, so the camera "
                        "can see your ear, shoulder and hip. Takes about a minute.", font(16), MUT, w)
        yy = text_block(d, (x, yy + 12), "Then I'll guide you into a better posture and use THAT as your baseline, "
                        "not your current habit.", font(16), INK, w)
        self._button(d, "main", (x, yy + 24, w, 48), "Start body scan (Enter)", "scan", True)

    def _panel_scan(self, d, img, x, y, w):
        d.text((x, y), self.msg, font=font(22, True), fill=INK)
        steps = [("front", "Front: face the camera"), ("side1", "Side: turn one side to the camera"),
                 ("side2", "Other side: turn the other way")]
        yy = y + 46
        for key, label in steps:
            done = key in self.scan
            cur = key == self.step
            col = GOOD if done else (INK if cur else MUT)
            d.text((x, yy), ("✓ " if done else ("→ " if cur else "   ")) + label, font=font(16, cur), fill=col)
            yy += 30
        text_block(d, (x, yy + 10), self.hint, font(16), WARN if self.hold.progress == 0 else INK, w)
        self._button(d, "main", (x, self.H - 130, w, 44), "Can't turn sideways? Skip side views (K)", "skip")
        self._overlay_instruction(d, self.msg, self.hint, self.hold.progress)

    def _panel_report(self, d, img, x, y, w):
        nat, t = self.profile.get("natural", {}), self.profile.get("targets")
        d.text((x, y), "How you sit now", font=font(22, True), fill=INK)
        yy = y + 40
        items = []
        if "neck" in nat:
            word, col = rate(nat["neck"], [(12, "good", GOOD), (20, "mild forward head", WARN), (30, "moderate forward head", BAD), (999, "marked forward head", BAD)])
            items.append(("Head position", f"{nat['neck']:.0f}° forward", "ideal ≤12°", word, col))
        if "torso" in nat:
            v = nat["torso"]
            word, col = ("slouching back", WARN) if v < -12 else rate(v, [(10, "good", GOOD), (18, "leaning forward", WARN), (999, "slumped forward", BAD)])
            items.append(("Upper back", f"{v:.0f}° {'forward' if v >= 0 else 'back'}", "ideal 0–10°", word, col))
        if "neck_asym" in nat:
            word, col = rate(nat["neck_asym"], [(6, "even", GOOD), (999, "uneven sides", WARN)])
            items.append(("Left vs right", f"{nat['neck_asym']:.0f}° apart", "ideal ≤6°", word, col))
        word, col = rate(nat.get("shoulder_tilt", 0), [(3, "level", GOOD), (6, "slightly uneven", WARN), (999, "uneven", BAD)])
        items.append(("Shoulder level", f"{nat.get('shoulder_tilt', 0):.0f}°", "ideal ≤3°", word, col))
        word, col = rate(nat.get("head_tilt", 0), [(4, "straight", GOOD), (999, "tilted", WARN)])
        items.append(("Head tilt", f"{nat.get('head_tilt', 0):.0f}°", "ideal ≤4°", word, col))
        for label, val, ideal, word, col in items:
            d.rounded_rectangle((x, yy, x + w, yy + 58), 10, fill=CARD)
            d.text((x + 12, yy + 8), label, font=font(15, True), fill=INK)
            d.text((x + 12, yy + 32), f"{val}  ·  {ideal}", font=font(14), fill=MUT)
            tw = d.textlength(word, font=font(14, True))
            d.text((x + w - 12 - tw, yy + 9), word, font=font(14, True), fill=col)
            yy += 66
        if t:
            yy = text_block(d, (x, yy + 4), f"Your target for now: head ≤{t['neck_target']:.0f}°, back {t['torso_min']:.0f} to "
                            f"{t['torso_max']:.0f}°. It tightens automatically each week until you reach the ideal.", font(15), INK, w)
        else:
            yy = text_block(d, (x, yy + 4), "Side views were skipped, so head and back angles weren't measured.", font(15), WARN, w)
        self._button(d, "main", (x, self.H - 74, w, 48), "Next: fix my posture (Enter)", "next", True)
        cx, cy, cw, ch = self.CAM
        d.text((cx + 14, cy + 12), "Measured estimates from a camera, not a medical assessment.", font=font(13), fill=WHITE)

    def _panel_correct(self, d, img, x, y, w):
        d.text((x, y), "Find your better posture", font=font(22, True), fill=INK)
        yy = text_block(d, (x, y + 38), "Stay sideways to the camera. Adjust until both bars are green, then hold for 5 seconds.", font(15), MUT, w)
        yy += 12
        for label, val, frac in self.rows:
            d.text((x, yy), label, font=font(15, True), fill=INK); yy += 22
            d.text((x, yy), val, font=font(14), fill=MUT); yy += 22
            self._bar(d, x, yy, w, frac); yy += 26
        self._button(d, "main", (x, self.H - 130, w, 44), "Ease target by 3° (E)", "ease")
        self._overlay_instruction(d, self.msg, self.hint, self.hold.progress)

    def _panel_front_capture(self, d, img, x, y, w):
        d.text((x, y), "Lock in your baseline", font=font(22, True), fill=INK)
        text_block(d, (x, y + 38), "Face the laptop the way you'll work. Keep your corrected posture while I measure it. "
                   "This becomes the posture I hold you to.", font(15), MUT, w)
        self._overlay_instruction(d, self.msg, self.hint, self.hold.progress)

    def _panel_monitor(self, d, img, x, y, w):
        label, col, why = self.status
        d.rounded_rectangle((x, y, x + w, y + 108), 12, fill=CARD, outline=col if col != MUT else LINE, width=2)
        d.text((x + 16, y + 12), label, font=font(30, True), fill=col)
        if self.score is not None and self.state == "monitor":
            s = str(self.score); f = font(30, True)
            d.text((x + w - 16 - d.textlength(s, font=f), y + 12), s, font=f, fill=INK)
        text_block(d, (x + 16, y + 54), why, font(14), MUT, w - 32, gap=2)
        yy = y + 120
        for lab, val, frac in self.rows:
            d.text((x, yy), lab, font=font(14), fill=INK if frac is not None else MUT)
            tw = d.textlength(val, font=font(14, True))
            d.text((x + w - tw, yy), val, font=font(14, True), fill=INK if frac is not None else MUT)
            self._bar(d, x, yy + 19, w, frac); yy += 29
        day = self.day
        good = f"{100 * day['good'] / day['total']:.0f}%" if day["total"] > 30 else "–"
        sit = int((time.time() - self.sit_start) / 60)
        yy += 4
        for i, (big, small) in enumerate([(good, "good today"), (str(day["alerts"]), "alerts"), (f"{sit}m", "sitting")]):
            bx = x + i * (w // 3)
            d.text((bx, yy), big, font=font(22, True), fill=INK)
            d.text((bx, yy + 28), small, font=font(13), fill=MUT)
        bw = (w - 10) // 2; by = self.H - 190; bh = 36
        self._button(d, "main", (x, by, bw, bh), "Resume (P)" if self.paused else "Pause (P)", "pause")
        self._button(d, "main", (x + bw + 10, by, bw, bh), "Recalibrate (C)", "recal")
        self._button(d, "main", (x, by + 44, bw, bh), "Body scan (B)", "scan")
        self._button(d, "main", (x + bw + 10, by + 44, bw, bh), f"Mode: {self.cfg['monitor_mode']} (M)", "mode")
        self._button(d, "main", (x, by + 88, bw, bh), f"Lock: {'on' if self.cfg['lock_enabled'] else 'off'} (L)", "lock")
        self._button(d, "main", (x + bw + 10, by + 88, bw // 2 - 5, bh), "−", "sens-")
        self._button(d, "main", (x + bw + 10 + bw // 2 + 5, by + 88, bw // 2 - 5, bh), "+", "sens+")
        label = "Teach postures (R)" if not self.model else "More postures (R)"
        self._button(d, "main", (x, by + 132, bw, bh), label, "record")
        self._button(d, "main", (x + bw + 10, by + 132, bw, bh), "Progress (D)", "report")
        d.text((x, by + 172), f"Sensitivity {self.cfg['sensitivity']}/5", font=font(12), fill=MUT)
        last = self.profile.get("last_scan")
        if last and time.time() - last > 7 * 86400:
            cx, cy, cw, ch = self.CAM
            note = "It's been a week. Press B to rescan and tighten your targets."
            d.rounded_rectangle((cx + 12, cy + 12, cx + 36 + d.textlength(note, font=font(14, True)), cy + 46), 8, fill=WARN)
            d.text((cx + 24, cy + 19), note, font=font(14, True), fill=BG)

    def _panel_record(self, d, img, x, y, w):
        r = self.recorder
        now = self.last_tick
        if r.done:
            return
        label, what, secs = r.current
        frac, phase = r.progress(now)
        d.text((x, y), f"Posture {r.i + 1} of {len(r.protocol)}", font=font(22, True), fill=INK)
        yy = text_block(d, (x, y + 40), what, font(17), INK, w)
        yy = text_block(d, (x, yy + 10), "Get into position…" if phase == "settle" else
                        f"Recording. Keep it up for {int(secs * (1 - frac)) + 1} s.", font(15), WARN if phase == "settle" else GOOD, w)
        yy += 16
        for i, (lab, _, _) in enumerate(r.protocol):
            col = GOOD if i < r.i else (INK if i == r.i else MUT)
            d.text((x, yy), ("✓ " if i < r.i else "→ " if i == r.i else "   ") + lab.replace("_", " "), font=font(15, i == r.i), fill=col)
            yy += 24
        title = f"{label.replace('_', ' ').capitalize()} · {'get into position' if phase == 'settle' else 'recording'}"
        self._overlay_instruction(d, title, self.hint or what, frac)

    def _panel_model_report(self, d, img, x, y, w):
        d.text((x, y), "Your personal model", font=font(22, True), fill=INK)
        if self.train_result or not self.model:
            text_block(d, (x, y + 40), self.train_result or "Training failed.", font(15), BAD, w)
        else:
            m = self.model.metrics
            yy = y + 42
            for label, val, good in [
                ("Slouches caught", m.get("bad_recall"), 0.8),
                ("Good posture left alone", m.get("good_specificity"), 0.9),
                ("Exact posture named", m.get("accuracy"), 0.7),
            ]:
                v = "–" if val is None else f"{val * 100:.0f}%"
                col = MUT if val is None else (GOOD if val >= good else WARN)
                d.rounded_rectangle((x, yy, x + w, yy + 50), 10, fill=CARD)
                d.text((x + 12, yy + 14), label, font=font(15), fill=INK)
                tw = d.textlength(v, font=font(20, True))
                d.text((x + w - 12 - tw, yy + 12), v, font=font(20, True), fill=col)
                yy += 58
            note = ("Measured on the last quarter of each recording, which the model didn't train on. "
                    + ("It's accurate enough: monitoring now uses it." if self.model.trustworthy else
                       "Not reliable enough yet, so the standard checks stay in charge. Record again (R) to add more data."))
            text_block(d, (x, yy + 6), note, font(14), MUT, w)
        self._button(d, "main", (x, self.H - 74, w, 48), "Back to monitoring (Enter)", "monitor", True)

    def render_lock(self, frame, size):
        self.buttons["lock"] = []
        W, H = size
        img = Image.new("RGB", (W, H), (120, 14, 20))
        d = ImageDraw.Draw(img)
        cam_w = min(560, W // 2); cam_h = cam_w * 3 // 4
        if frame is not None:
            ci = self._cam_image(frame, (cam_w, cam_h))
            img.paste(ci, ((W - cam_w) // 2, int(H * 0.08)))
        y = int(H * 0.08) + cam_h + 30
        title = "Sit up straight"
        f = font(64, True)
        d.text(((W - d.textlength(title, font=f)) / 2, y), title, font=f, fill=WHITE)
        y += 86
        why = self.status[2]
        for line in wrap(d, why, font(24), min(900, W - 80)):
            d.text(((W - d.textlength(line, font=font(24))) / 2, y), line, font=font(24), fill=(255, 225, 225)); y += 32
        y += 20
        bw = min(600, W - 80); bx = (W - bw) // 2
        prog = 0.0
        if self.good_since:
            prog = min(1.0, (time.time() - self.good_since) / self.cfg["unlock_hold"])
        d.rounded_rectangle((bx, y, bx + bw, y + 16), 8, fill=(255, 255, 255, 60) if False else (170, 70, 76))
        d.rounded_rectangle((bx, y, bx + max(16, int(bw * prog)), y + 16), 8, fill=(125, 255, 180))
        y += 30
        msg = f"Hold good posture for {self.cfg['unlock_hold']} s to unlock"
        d.text(((W - d.textlength(msg, font=font(18))) / 2, y), msg, font=font(18), fill=WHITE)
        y += 50
        left = self.cfg["snooze_per_hour"] - len([t for t in self.snoozes if time.time() - t < 3600])
        self._button(d, "lock", ((W - 260) // 2, y, 260, 48), f"Snooze {self.cfg['snooze_min']} min (S) · {left} left", "snooze")
        rem = int(self.cfg["max_lock"] - (time.time() - self.lock_start))
        small = f"Auto-release in {max(0, rem)} s if detection fails."
        d.text(((W - d.textlength(small, font=font(14))) / 2, H - 40), small, font=font(14), fill=(255, 200, 200))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # ---------------------------------------------------------------- input
    def act(self, action):
        if action == "scan": self.start_scan()
        elif action == "next" and self.state == "report": self.after_report()
        elif action == "skip": self.skip_side()
        elif action == "ease": self.ease_target()
        elif action == "pause": self.paused = not self.paused; self.unlock()
        elif action == "recal": self.start_recalibrate()
        elif action == "mode": self.toggle_mode()
        elif action == "lock": self.cfg["lock_enabled"] = not self.cfg["lock_enabled"]; save_json(CONFIG_PATH, self.cfg); self.unlock()
        elif action == "sens+": self.cfg["sensitivity"] = min(5, self.cfg["sensitivity"] + 1); save_json(CONFIG_PATH, self.cfg)
        elif action == "sens-": self.cfg["sensitivity"] = max(1, self.cfg["sensitivity"] - 1); save_json(CONFIG_PATH, self.cfg)
        elif action == "snooze": self.snooze()
        elif action == "record": self.start_recording()
        elif action == "report": self.make_report()
        elif action == "pill": self.cfg["status_pill"] = not self.cfg["status_pill"]; save_json(CONFIG_PATH, self.cfg)
        elif action == "monitor": self.state = "monitor"; self.judge.reset()

    def key(self, k):
        if k in (13, 10):
            if self.state == "intro": self.start_scan()
            elif self.state == "report": self.after_report()
            elif self.state == "model_report": self.act("monitor")
            return
        c = chr(k).lower() if 0 <= k < 256 else ""
        m = {"b": "scan", "c": "recal", "p": "pause", "m": "mode", "l": "lock", "s": "snooze",
             "k": "skip", "e": "ease", "+": "sens+", "=": "sens+", "-": "sens-", "r": "record",
             "d": "report", "f": "pill"}
        if c in m:
            self.act(m[c])

    def click(self, win, x, y):
        for (x0, y0, x1, y1), action in self.buttons.get(win, []):
            if x0 <= x <= x1 and y0 <= y <= y1:
                self.act(action); return


# ---------------------------------------------------------------- model + camera
def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return
    os.makedirs(APP_DIR, exist_ok=True)
    print("Downloading pose model (about 9 MB, first run only)…")
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=60) as r, open(MODEL_PATH + ".part", "wb") as f:
        f.write(r.read())
    os.replace(MODEL_PATH + ".part", MODEL_PATH)


def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
    return mp, vision.PoseLandmarker.create_from_options(opts)


def main():
    if "--report" in sys.argv:
        print(Coach().make_report(open_it=True))
        return
    if "--train" in sys.argv:
        model = pm.train_from_folder(rec_dir(), model_path())
        print(json.dumps(model.metrics, indent=2))
        print("Trustworthy:", model.trustworthy)
        return
    ensure_model()
    mp, landmarker = make_landmarker()
    coach = Coach()
    cap = cv2.VideoCapture(int(coach.cfg["camera_index"]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("Could not open the camera. On macOS: System Settings → Privacy & Security → Camera → allow Terminal.")
        sys.exit(1)

    MAIN, LOCK = "PostureCoach", "PostureCoach Lock"
    cv2.namedWindow(MAIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(MAIN, lambda e, x, y, f, p: coach.click("main", x, y) if e == cv2.EVENT_LBUTTONDOWN else None)
    lock_open = False
    lock_size = screen_size()
    DIM, PILL = "PostureCoach Dim", "PostureCoach Status"
    dim_open = dim_ok = pill_open = False
    dim_img = np.zeros((max(1, lock_size[1] // 4), max(1, lock_size[0] // 4), 3), np.uint8)
    last_detect, frame = 0.0, None
    t0 = time.monotonic()

    while True:
        ok, fr = cap.read()
        if ok:
            frame = fr
        now = time.time()
        if ok and now - last_detect >= 0.1:  # ~10 checks per second is plenty
            last_detect = now
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                              int((time.monotonic() - t0) * 1000))
            lms = res.pose_landmarks[0] if res.pose_landmarks else None
            coach.update(lms, frame.shape[1], frame.shape[0], now, frame)

        cv2.imshow(MAIN, coach.render(frame))

        if coach.locked:
            if not lock_open:
                cv2.namedWindow(LOCK, cv2.WINDOW_NORMAL)
                cv2.setMouseCallback(LOCK, lambda e, x, y, f, p: coach.click("lock", x, y) if e == cv2.EVENT_LBUTTONDOWN else None)
                cv2.imshow(LOCK, coach.render_lock(frame, lock_size))
                cv2.setWindowProperty(LOCK, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                try: cv2.setWindowProperty(LOCK, cv2.WND_PROP_TOPMOST, 1)
                except Exception: pass
                cv2.waitKey(1)
                elevate_lock_window(LOCK, True)
                lock_open = True
            cv2.imshow(LOCK, coach.render_lock(frame, lock_size))
        elif lock_open:
            elevate_lock_window(LOCK, False)
            cv2.destroyWindow(LOCK); cv2.waitKey(1)
            lock_open = False

        # gradual dim before the lock: a click-through black window whose opacity rises
        if coach.dim_alpha > 0 and not coach.locked:
            if not dim_open:
                cv2.namedWindow(DIM, cv2.WINDOW_NORMAL)
                cv2.imshow(DIM, dim_img); cv2.waitKey(1)
                dim_ok = tweak_window(DIM, level=999, frame="screen", borderless=True, click_through=True, alpha=0.0)
                if not dim_ok:  # without PyObjC this would be an opaque window: skip the dim step
                    cv2.destroyWindow(DIM)
                dim_open = True
            if dim_ok:
                cv2.imshow(DIM, dim_img)
                tweak_window(DIM, alpha=coach.dim_alpha)
        elif dim_open:
            if dim_ok:
                cv2.destroyWindow(DIM)
            dim_open = dim_ok = False

        if coach.cfg.get("status_pill"):
            if not pill_open:
                cv2.namedWindow(PILL, cv2.WINDOW_AUTOSIZE)
                cv2.imshow(PILL, coach.render_pill()); cv2.waitKey(1)
                if not tweak_window(PILL, level=3, frame=(20, 40, 300, 64)):
                    try: cv2.setWindowProperty(PILL, cv2.WND_PROP_TOPMOST, 1)
                    except Exception: pass
                pill_open = True
            cv2.imshow(PILL, coach.render_pill())
        elif pill_open:
            cv2.destroyWindow(PILL); pill_open = False

        k = cv2.waitKey(15)
        if k != -1:
            k &= 0xFF
            if chr(k).lower() == "q" and not coach.locked:
                break
            coach.key(k)
        try:
            if cv2.getWindowProperty(MAIN, cv2.WND_PROP_VISIBLE) < 1 and not coach.locked:
                break
        except Exception:
            break

    coach._flush_log(time.time() + 60)
    elevate_lock_window(LOCK, False)
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
