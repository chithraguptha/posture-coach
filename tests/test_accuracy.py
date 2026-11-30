import cv2
import numpy as np
import pytest

import headpose
import posture_coach as pc
from drift import Drift
from poses import H, W, SLIGHT_SLOUCH, front
from temporal import Judge


def pts(lms):
    return pc.to_points(lms, W, H)


def measure(**kw):
    m, err = pc.front_measure(pts(front(**kw)), (W, H))
    assert err is None, err
    return m


# ---------------------------------------------------------------- head pose
@pytest.mark.parametrize("pitch,yaw,roll", [(0, 0, 0), (15, 0, 0), (-10, 0, 0), (0, 30, 0), (0, 0, 10), (12, -15, 6)])
def test_head_pose_recovered(pitch, yaw, roll):
    m = measure(pitch=pitch, yaw=yaw, head_roll=roll)
    assert m["pitch"] == pytest.approx(pitch, abs=1.0)
    assert m["yaw"] == pytest.approx(yaw, abs=1.0)
    assert m["roll"] == pytest.approx(roll, abs=1.0)


def test_head_pose_needs_core_face_points():
    p = pts(front())
    p[headpose.M_L].v = 0.1
    assert headpose.estimate(p, W, H) is None


def test_looking_down_is_flagged_by_true_head_angle():
    base = measure()
    _, issues, _ = pc.evaluate_front(measure(pitch=20), base, pc.SENS_K[3])
    assert any("look down" in i for i in issues)
    _, issues, _ = pc.evaluate_front(measure(pitch=5), base, pc.SENS_K[3])
    assert issues == []


def test_turning_to_another_screen_is_not_a_posture_fault():
    base = measure()
    rows, issues, _ = pc.evaluate_front(measure(yaw=40, pitch=10), base, pc.SENS_K[5])
    assert issues == []
    shown = dict((r[0], r[1]) for r in rows)
    assert shown["Neck length"] == "turned" and shown["Head nod down"] == "turned"


def test_slouch_still_caught_with_head_turned():
    """Shoulder-based checks keep working when the head checks are skipped."""
    base = measure()
    _, issues, _ = pc.evaluate_front(measure(yaw=40, **SLIGHT_SLOUCH), base, pc.SENS_K[4])
    assert any("slump" in i or "rounding" in i for i in issues)


# ---------------------------------------------------------------- calibration noise
def test_noisy_calibration_widens_limits():
    rng = np.random.default_rng(0)
    samples = [measure(dy_sh=float(rng.normal(0, 20))) for _ in range(40)]
    base = pc.median_dict(samples)
    base["noise"] = pc.calibration_noise(samples, base)
    assert base["noise"]["slump"] > 0.03
    calm = pc.median_dict([measure() for _ in range(10)])
    calm["noise"] = pc.calibration_noise([measure() for _ in range(10)], calm)
    probe = measure(dy_sh=30)
    frac_noisy = dict((k, f) for k, f, _ in pc.front_checks(probe, base, 1.0)[1])["slump"]
    frac_calm = dict((k, f) for k, f, _ in pc.front_checks(probe, calm, 1.0)[1])["slump"]
    assert frac_noisy < frac_calm


# ---------------------------------------------------------------- judge
def feed(j, t, frac, secs, pos=(0.0, 0.0)):
    out = None
    for _ in range(int(secs * 10)):
        t += 0.1
        out = j.update(t, [("slump", frac, "slumping")], pos)
    return t, out


def test_brief_spike_is_ignored():
    j = Judge()
    t, _ = feed(j, 0, 0.2, 3)
    t, (issues, _, _) = feed(j, t, 3.0, 0.5)
    assert issues == []
    t, (issues, _, _) = feed(j, t, 0.2, 2)
    assert issues == []


def test_sustained_fault_triggers_and_hysteresis_holds():
    j = Judge()
    t, _ = feed(j, 0, 0.2, 3)
    t, (issues, _, _) = feed(j, t, 1.5, 2.5)
    assert issues == ["slumping"]
    t, (issues, _, _) = feed(j, t, 0.85, 4)   # between leave (0.75) and enter (1.0): stays bad
    assert issues == ["slumping"]
    t, (issues, _, _) = feed(j, t, 0.5, 3)
    assert issues == []


def test_big_movement_freezes_judgement():
    j = Judge()
    t, _ = feed(j, 0, 0.2, 2, pos=(0, 0))
    t += 0.1
    _, _, frozen = j.update(t, [("slump", 3.0, "slumping")], (1.0, 0.5))  # 1.1 face widths in 0.1 s
    assert frozen


# ---------------------------------------------------------------- camera drift
def background(seed=1):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur((rng.random((H, W)) * 255).astype(np.uint8), (31, 31), 0)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    for _ in range(40):
        cv2.rectangle(g, tuple(int(v) for v in rng.integers(0, 1200, 2)), tuple(int(v) for v in rng.integers(0, 1280, 2)),
                      int(rng.integers(0, 255)), 3)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def test_drift_detects_lid_tilt_not_noise():
    f = background()
    d = Drift()
    box = (450, 150, 830, 720)
    d.set_reference(f, box)
    noisy = np.clip(f.astype(int) + np.random.default_rng(2).integers(-15, 15, f.shape), 0, 255).astype(np.uint8)
    assert not d.moved(noisy, box)
    tilted = cv2.warpAffine(f, np.float32([[1, 0, 0], [0, 1, 60]]), (W, H), borderMode=cv2.BORDER_REFLECT)
    assert d.moved(tilted, box)


def test_coach_pauses_alerts_when_camera_moved(runner):
    c = runner.c
    bg = background()
    c.profile["front_base"] = {}
    c.state = "front_capture"; c.hold = pc.Hold(8)
    for _ in range(90):
        runner.t += 0.1
        c.update(front(), W, H, runner.t, bg)
    assert c.state == "monitor"
    tilted = cv2.warpAffine(bg, np.float32([[1, 0, 0], [0, 1, 60]]), (W, H), borderMode=cv2.BORDER_REFLECT)
    for _ in range(120):
        runner.t += 0.1
        c.update(front(**SLIGHT_SLOUCH), W, H, runner.t, tilted)
    assert c.status[0] == "Camera moved" and not c.locked


def test_chin_down_moves_nose_below_the_ears():
    """Physical check, independent of the estimator: nodding down must push the nose
    further below the ear line in the image, and must read as positive pitch."""
    neutral, down = pts(front()), pts(front(pitch=20))
    gap = lambda p: p[headpose.NOSE].y - (p[headpose.L_EAR].y + p[headpose.R_EAR].y) / 2
    assert gap(down) > gap(neutral) + 10
    assert measure(pitch=20)["pitch"] > 15


def test_frame_to_frame_jitter_is_not_movement():
    """At 30-60 checks per second, a couple of pixels of landmark noise between frames
    is a high instantaneous speed; it must not freeze judging."""
    j = Judge()
    rng = np.random.default_rng(3)
    t, frozen_any = 0.0, False
    for _ in range(300):  # 5 s at 60 Hz, ~0.02 face-width jitter
        t += 1 / 60
        _, _, frozen = j.update(t, [("slump", 0.2, "slumping")], tuple(rng.normal(0, 0.02, 2)))
        frozen_any |= frozen
    assert not frozen_any
