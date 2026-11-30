import numpy as np
import pytest

import personal_model as pm
import posture_coach as pc
from poses import H, W, SLIGHT_SLOUCH, front
from test_flow import full_setup

POSES = {
    "good": dict(),
    "slump": dict(dy_head=50, dy_sh=40, half_shoulders=188),
    "head_forward": dict(nose_z=-220, dy_head=15, half_shoulders=196),
    "look_down": dict(pitch=22, dy_head=10),
}
PROTOCOL = [("good", "", 40), ("slump", "", 20), ("head_forward", "", 20), ("look_down", "", 20), ("good", "", 20)]


def jittered(label, rng):
    kw = dict(POSES[label])
    kw["dy_sh"] = kw.get("dy_sh", 0) + rng.normal(0, 4)
    kw["dy_head"] = kw.get("dy_head", 0) + rng.normal(0, 4)
    kw["dx"] = rng.normal(0, 6)
    kw["yaw"] = rng.normal(0, 4)
    kw["pitch"] = kw.get("pitch", 0) + rng.normal(0, 2)
    return front(**kw)


def record(runner, protocol=PROTOCOL, seed=0, labels_override=None):
    c = runner.c
    rng = np.random.default_rng(seed)
    c.start_recording(protocol, settle=1)
    assert c.state == "record"
    guard = 0
    while c.state == "record" and guard < 5000:
        label = c.recorder.current[0] if c.recorder.current else "good"
        pose_label = labels_override(rng) if labels_override else label
        runner.t += 0.1
        c.update(jittered(pose_label, rng), W, H, runner.t)
        guard += 1
    return c


def test_recorder_walks_the_protocol():
    r = pm.Recorder([("good", "", 2), ("slump", "", 1)], settle=0.5)
    t = 0.0
    while not r.done:
        t += 0.1
        r.feed(t, [0.0] * len(pm.FEATURES))
    labels = {row[0] for row in r.rows}
    assert labels == {"good", "slump"}
    assert 25 <= len(r.rows) <= 35  # ~3 s of recording at 10 Hz, settle time excluded


def test_training_needs_data(tmp_path):
    with pytest.raises(ValueError, match="No recordings"):
        pm.train_from_folder(str(tmp_path))


def test_record_train_and_use_personal_model(runner, isolated_home):
    full_setup(runner)
    c = record(runner)
    assert c.state == "model_report"
    m = c.model.metrics
    assert m["bad_recall"] >= 0.9 and m["good_specificity"] >= 0.9, m
    assert c.model.trustworthy
    assert (isolated_home / "personal_model.json").exists()
    assert list((isolated_home / "recordings").glob("session-*.csv"))

    c.key(13)
    assert c.state == "monitor" and c.model_active()
    runner.run(front(), 5)
    assert c.status[0] == "Good posture"
    assert c.rows[0][0] == "Personal model"
    runner.run(front(**POSES["slump"]), 14)
    assert c.status[0] == "Fix posture"
    assert "slump" in c.status[2].lower()


def test_unreliable_model_leaves_rules_in_charge(runner):
    full_setup(runner)
    # labels unrelated to the poses: the model can't learn anything
    c = record(runner, seed=1, labels_override=lambda rng: "good")
    assert c.model is not None and not c.model.trustworthy
    c.key(13)
    assert not c.model_active()
    runner.run(front(**SLIGHT_SLOUCH), 12)
    assert c.status[0] == "Fix posture"


def test_model_roundtrip_and_feature_guard(tmp_path):
    X = np.random.default_rng(0).normal(size=(40, len(pm.FEATURES)))
    y = ["good"] * 20 + ["slump"] * 20
    X[20:, 0] += 3
    mean, std, Wt, b = pm.fit(X, y, ["good", "slump"])
    model = pm.Model(["good", "slump"], mean, std, Wt, b, metrics={"x": 1})
    path = tmp_path / "m.json"
    model.save(str(path))
    loaded = pm.Model.load(str(path))
    assert np.allclose(loaded.proba(X[:3]), model.proba(X[:3]))
    import json
    d = json.loads(path.read_text())
    d["features"] = ["old"]
    path.write_text(json.dumps(d))
    assert pm.Model.load(str(path)) is None


def test_record_requires_calibration(runner):
    c = runner.c
    c.start_recording()
    assert c.state == "intro" and c.status[0] == "Calibrate first"


def test_record_screens_render(runner):
    full_setup(runner)
    c = runner.c
    c.start_recording([("good", "Sit well", 2), ("slump", "Slump", 2)], settle=1)
    frame = np.full((H, W, 3), 60, np.uint8)
    runner.run(front(), 1.5)
    assert c.render(frame).shape[:2] == (720, 1240)
    runner.run(front(), 5)
    assert c.state == "model_report"
    assert c.render(frame).shape[:2] == (720, 1240)
    assert pc.Coach.W == 1240
