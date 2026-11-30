import numpy as np

import posture_coach as pc
from poses import H, W, SLIGHT_SLOUCH, front, side


def full_setup(r):
    c = r.c
    c.key(13)
    assert c.state == "scan"
    r.run(front(), 6)
    assert c.step == "side1"
    r.run(side(28, 16, "left", 1), 6)
    assert c.step == "side2"
    r.run(side(26, 14, "right", -1), 6)
    assert c.state == "report"
    c.key(13)
    assert c.state == "correct"
    r.run(side(12, 4, "left", 1), 8)
    assert c.state == "front_capture"
    r.run(front(), 10)
    assert c.state == "monitor"
    return c


def test_intro_until_scanned(runner):
    assert runner.c.state == "intro"


def test_full_scan_correct_and_calibrate(runner):
    c = full_setup(runner)
    nat, t = c.profile["natural"], c.profile["targets"]
    assert 20 < nat["neck"] < 35 and 13 < nat["torso"] < 17
    assert t["neck_target"] < nat["neck"]
    assert "front_base" in c.profile and "side_corrected" in c.profile


def test_second_side_must_be_opposite(runner):
    c = runner.c
    c.key(13)
    runner.run(front(), 6)
    runner.run(side(25, 10, "left", 1), 6)
    runner.run(side(25, 10, "left", 1), 3)
    assert c.step == "side2"
    assert "RIGHT" in c.hint


def test_correction_waits_until_in_target(runner):
    c = runner.c
    c.key(13)
    runner.run(front(), 6)
    runner.run(side(28, 16, "left", 1), 6)
    runner.run(side(26, 14, "right", -1), 6)
    c.key(13)
    runner.run(side(26, 14, "left", 1), 10)
    assert c.state == "correct"
    assert "chin" in c.hint.lower()


def test_skip_side_views_goes_to_front_calibration(runner):
    c = runner.c
    c.key(13)
    runner.run(front(), 6)
    c.key(ord("k"))
    assert c.state == "report" and c.profile["targets"] is None
    c.key(13)
    assert c.state == "front_capture"


def test_slouch_alerts_then_locks_then_unlocks(runner):
    c = full_setup(runner)
    runner.run(front(), 3)
    assert c.status[0] == "Good posture" and not c.locked
    runner.run(front(**SLIGHT_SLOUCH), 3)
    assert c.status[0] == "Watch it"
    runner.run(front(**SLIGHT_SLOUCH), 8)
    assert c.status[0] == "Fix posture" and c.day["alerts"] == 1
    runner.run(front(**SLIGHT_SLOUCH), 22)
    assert c.locked
    runner.run(front(), 4)
    assert c.locked and c.status[0] == "Holding…"
    runner.run(front(), 5)
    assert not c.locked


def test_lock_releases_when_user_leaves(runner):
    c = full_setup(runner)
    runner.run(front(**SLIGHT_SLOUCH), 35)
    assert c.locked
    runner.run(None, 6)
    assert not c.locked and c.status[0] == "Away"


def test_snooze_limit(runner):
    c = full_setup(runner)
    for _ in range(3):
        c.snooze()
    assert len(c.snoozes) == 3
    c.snooze()
    assert c.status[0] == "No snoozes left"


def test_side_mode_monitoring(runner):
    c = full_setup(runner)
    c.toggle_mode()
    assert c.cfg["monitor_mode"] == "side"
    runner.run(side(12, 4, "left", 1), 3)
    assert c.status[0] == "Good posture"
    runner.run(side(25, 16, "left", 1), 5)
    assert c.status[0] in ("Watch it", "Fix posture")


def test_render_every_screen(runner):
    frame = np.full((H, W, 3), 60, np.uint8)
    c = runner.c
    assert c.render(frame).shape == (pc.Coach.H, pc.Coach.W, 3)
    c.key(13)
    runner.run(front(), 2)
    assert c.render(frame).shape[:2] == (720, 1240)
    full_setup(runner.__class__(pc.Coach()))
    c2 = pc.Coach()
    assert c2.state == "monitor"
    assert c2.render(None).shape[:2] == (720, 1240)
    c2.locked = True
    lock = c2.render_lock(frame, (1440, 900))
    assert lock.shape == (900, 1440, 3)


def test_minute_log_written(runner, isolated_home):
    c = full_setup(runner)
    runner.run(front(), 5)
    c._flush_log(runner.t + 120)
    text = (isolated_home / "log.csv").read_text()
    assert text.startswith("date,time,good_s")
