import pytest

import posture_coach as pc
from poses import H, W, SLIGHT_SLOUCH, front, side


def pts(lms):
    return pc.to_points(lms, W, H)


def test_front_measure_upright():
    m, err = pc.front_measure(pts(front()))
    assert err is None
    assert m["neck"] > 0
    assert abs(m["tilt"]) < 0.5 and abs(m["head"]) < 0.5


def test_front_measure_rejects_side_on_pose():
    m, err = pc.front_measure(pts(side()))
    assert m is None and err


def test_front_head_roll_is_measured():
    m, _ = pc.front_measure(pts(front(head_roll=12)))
    assert m["head"] == pytest.approx(12, abs=1.0)


@pytest.mark.parametrize("neck,torso", [(10, 0), (25, 15), (35, -5)])
@pytest.mark.parametrize("which,facing", [("left", 1), ("right", -1)])
def test_side_angles_recovered(neck, torso, which, facing):
    m, err = pc.side_measure(pts(side(neck, torso, which, facing)))
    assert err is None
    assert m["side"] == which
    assert m["torso"] == pytest.approx(torso, abs=0.5)
    assert m["neck"] == pytest.approx(neck, abs=0.5)


def test_side_requires_hip_when_asked():
    m, err = pc.side_measure(pts(side(hip_visible=False)), need_hip=True)
    assert m is None and "hip" in err.lower()
    m, err = pc.side_measure(pts(side(hip_visible=False)), need_hip=False)
    assert err is None and "torso" not in m


def test_evaluate_front_flags_slight_slouch_only_when_slouching():
    base, _ = pc.front_measure(pts(front()))
    good, _ = pc.front_measure(pts(front()))
    bad, _ = pc.front_measure(pts(front(**SLIGHT_SLOUCH)))
    _, issues_good, score_good = pc.evaluate_front(good, base, pc.SENS_K[4])
    _, issues_bad, score_bad = pc.evaluate_front(bad, base, pc.SENS_K[4])
    assert issues_good == [] and score_good == 100
    assert issues_bad and score_bad < score_good


def test_sensitivity_relaxes_thresholds():
    base, _ = pc.front_measure(pts(front()))
    bad, _ = pc.front_measure(pts(front(**SLIGHT_SLOUCH)))
    strict = pc.evaluate_front(bad, base, pc.SENS_K[5])[1]
    relaxed = pc.evaluate_front(bad, base, pc.SENS_K[1])[1]
    assert len(strict) > len(relaxed)


def test_targets_tighten_weekly_and_never_pass_ideal():
    nat = {"neck": 30.0, "torso": 25.0}
    t0 = pc.make_targets(nat, 0, 0)
    t4 = pc.make_targets(nat, 0, 4 * 7 * 86400)
    t50 = pc.make_targets(nat, 0, 50 * 7 * 86400)
    assert t4["neck_target"] < t0["neck_target"]
    assert t50["neck_target"] == 12.0 and t50["torso_max"] == 10.0


def test_median_dict_ignores_minority_keys():
    out = pc.median_dict([{"a": 1, "b": 5}, {"a": 3}, {"a": 2}])
    assert out == {"a": 2}
