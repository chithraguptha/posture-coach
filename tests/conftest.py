import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "desktop"))
sys.path.insert(0, os.path.dirname(__file__))

import posture_coach as pc  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "APP_DIR", str(tmp_path))
    monkeypatch.setattr(pc, "PROFILE_PATH", str(tmp_path / "profile.json"))
    monkeypatch.setattr(pc, "CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(pc, "LOG_PATH", str(tmp_path / "log.csv"))
    monkeypatch.setattr(pc, "IS_MAC", False)
    return tmp_path


class Runner:
    """Feeds landmarks to a Coach at 10 Hz of simulated time."""

    def __init__(self, coach):
        import time
        self.c = coach
        self.t = time.time()

    def run(self, lms, secs):
        from poses import W, H
        for _ in range(int(secs * 10)):
            self.t += 0.1
            self.c.update(lms, W, H, self.t)
        return self.c


@pytest.fixture
def runner():
    return Runner(pc.Coach())
