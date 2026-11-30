# PostureCoach

An on-device posture coach that uses your camera to keep you sitting well while you work.
Video is processed on your machine and never stored or uploaded.

## What's in here

| Folder | What it is |
|---|---|
| `desktop/` | Mac app (Python + MediaPipe + OpenCV). Body scan, guided correction, monitoring, full-screen lock. |
| `web/` | Single-page browser version. Open `web/index.html` in Chrome; nothing to install. |

## Desktop app

Double-click `desktop/Start PostureCoach.command`. The first run creates a virtual environment, installs dependencies and downloads the MediaPipe pose model to `~/PostureCoach/`.
Allow Terminal to use the camera when macOS asks.

1. **Body scan**: front, one side, other side, sitting how you normally do. Produces a report of head position, upper-back angle, left/right balance, shoulder level and head tilt.
2. **Correction**: stay sideways and adjust until head and back are inside your targets, then hold 5 s. Targets start realistic and tighten every week.
3. **Baseline**: face the laptop holding the corrected posture; monitoring compares you to that.
4. **Monitoring**: alert after 8 s of bad posture, full-screen lock after 20 s more. Hold good posture 5 s to unlock. 3 snoozes per hour; the lock always releases after 2 minutes and when you leave the camera view.

Keys: `R` record postures · `D` progress · `F` status pill · `B` body scan · `C` recalibrate · `P` pause · `M` front/side camera · `L` lock on/off · `+`/`−` sensitivity · `S` snooze · `Q` quit

Settings live in `~/PostureCoach/config.json`, the per-minute log in `~/PostureCoach/log.csv`.

## How it decides

- **True head angle**: a 3D head model is fitted to the face points, giving real pitch, yaw and roll. Looking down is measured as an angle, and checks that depend on the head are skipped while you're turned toward another screen.
- **Your own noise level**: calibration takes 8 seconds while you breathe and look around normally. No check is judged more finely than about 3× your own resting wobble.
- **Over time, not per frame**: each check uses the median of the last 3 seconds, turns bad at 100 % of its limit and only clears below 75 %. Big movements (reaching, stretching) pause judging for a moment.
- **Camera moved**: a background snapshot is kept at calibration. If the laptop lid or camera shifts, alerts pause and you're asked to recalibrate.

## Nudges and progress

- **Gradual dim**: after the first alert the screen fades darker (a click-through overlay, so you can keep working) until the lock kicks in. Needs PyObjC, which the launcher installs; without it this step is skipped.
- **Status pill** (`F`): a small always-on-top window with your current status and score.
- **Progress dashboard** (`D`, or `python desktop/posture_coach.py --report`): a self-contained page with this week's good-posture share vs last week, a day streak, a daily chart, an hour-by-weekday heatmap of when you slouch, and your body-scan history.

## Personal model

Press `R` while monitoring to teach the app your own postures. It asks you to hold seven postures (good, slumped, head forward, looking down, leaning in, leaning sideways, good again) for about five minutes in total, then trains a small model on them.

The model is tested on the last quarter of each recording, which it never trained on, and only takes over from the standard checks if it catches at least 80 % of bad posture and leaves at least 90 % of good posture alone. Record again any time to add more data; `python desktop/posture_coach.py --train` retrains from all recordings in `~/PostureCoach/recordings/`.

## Limits

Measurements are camera estimates, not a medical assessment. A front camera cannot see the spine directly; for the most accurate back angle use a second camera beside you (`M` for side mode).

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Tests drive the app's logic with synthetic MediaPipe landmarks (`tests/poses.py`), so they run without a camera or the pose model. CI runs lint and tests on Python 3.10 and 3.12 for every pull request.
