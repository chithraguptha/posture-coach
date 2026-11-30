import csv
import datetime as dt

import numpy as np

import posture_coach as pc
import report
from poses import SLIGHT_SLOUCH, front
from test_flow import full_setup


# ---------------------------------------------------------------- dim ramp
def test_screen_dims_gradually_before_lock(runner):
    c = full_setup(runner)
    runner.run(front(**SLIGHT_SLOUCH), 9)
    assert c.dim_alpha == 0.0  # alert not reached yet: no dim
    runner.run(front(**SLIGHT_SLOUCH), 6)
    a1 = c.dim_alpha
    runner.run(front(**SLIGHT_SLOUCH), 8)
    a2 = c.dim_alpha
    assert 0 < a1 < a2 <= c.cfg["max_dim"]
    runner.run(front(**SLIGHT_SLOUCH), 10)
    assert c.locked and c.dim_alpha == 0.0  # the lock takes over


def test_dim_clears_when_posture_fixed(runner):
    c = full_setup(runner)
    runner.run(front(**SLIGHT_SLOUCH), 16)
    assert c.dim_alpha > 0
    runner.run(front(), 5)
    assert c.dim_alpha == 0.0 and not c.locked


def test_dim_respects_setting_and_lock_off(runner):
    c = full_setup(runner)
    c.cfg["dim_before_lock"] = False
    runner.run(front(**SLIGHT_SLOUCH), 20)
    assert c.dim_alpha == 0.0
    runner.run(front(), 5)
    c.cfg["dim_before_lock"] = True
    c.cfg["lock_enabled"] = False
    runner.run(front(**SLIGHT_SLOUCH), 60)
    assert not c.locked and 0 < c.dim_alpha <= c.cfg["max_dim"] / 2


def test_status_pill_renders(runner):
    c = full_setup(runner)
    runner.run(front(), 3)
    img = c.render_pill()
    assert img.shape == (64, 300, 3)
    c.key(ord("f"))
    assert c.cfg["status_pill"] is True


# ---------------------------------------------------------------- report
def write_log(path, days=14, today=dt.date(2026, 12, 14)):
    rng = np.random.default_rng(0)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "time", "good_s", "total_s", "alerts", "locks", "avg_score", "mode"])
        for i in range(days):
            day = today - dt.timedelta(days=days - 1 - i)
            share = 0.55 + 0.03 * i  # improving over time
            for hr in (10, 11, 15, 16):
                for minute in range(0, 60, 1):
                    s = share - (0.3 if hr == 15 else 0) + rng.normal(0, 0.02)
                    s = min(1, max(0, s))
                    w.writerow([day.isoformat(), f"{hr}:{minute:02d}", round(60 * s, 1), 60, int(s < 0.4), 0, 80, "front"])


def test_summary_numbers(tmp_path):
    log = tmp_path / "log.csv"
    write_log(log)
    s = report.summarize(report.load_log(str(log)), today=dt.date(2026, 12, 14))
    assert s["tracked_days"] == 14
    assert s["week"] > s["prev_week"]  # improving
    assert s["worst"]["hour"] == 15
    assert s["streak"] >= 1
    assert len(s["daily"]) == 30 and s["daily"][0]["good_pct"] is None


def test_report_html_is_self_contained(tmp_path):
    log = tmp_path / "log.csv"
    write_log(log)
    profile = {"history": [{"t": 1_790_000_000, "neck": 28.4, "torso": 15.0, "shoulder_tilt": 2.0}],
               "targets": {"neck_target": 23.0, "torso_min": -12.0, "torso_max": 10.0}}
    out = report.write_report(str(log), profile, str(tmp_path / "r.html"), today=dt.date(2026, 12, 14))
    html = open(out).read()
    assert html.startswith("<!DOCTYPE html>")
    assert "good posture this week" in html and "around 15:00" in html and "28°" in html
    assert "http://" not in html and "https://" not in html  # nothing loaded from the internet


def test_report_with_no_data(tmp_path):
    out = report.write_report(str(tmp_path / "missing.csv"), {}, str(tmp_path / "r.html"))
    html = open(out).read()
    assert "No body scans yet" in html and "Your posture progress" in html


def test_report_key_writes_file(runner, isolated_home):
    c = full_setup(runner)
    runner.run(front(), 5)
    c._flush_log(runner.t + 120)
    c.key(ord("d"))
    assert (isolated_home / "report.html").exists()
    assert pc.report_path().endswith("report.html")
