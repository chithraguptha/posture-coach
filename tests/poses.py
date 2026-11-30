"""Synthetic MediaPipe-style landmarks for tests (1280x720 frame)."""
import math

W, H = 1280, 720


def _blank():
    return [{"x": 0.5, "y": 0.95, "z": 0.0, "visibility": 0.05} for _ in range(33)]


def _set(L, i, x, y, z=0.0, v=0.99):
    L[i] = {"x": x / W, "y": y / H, "z": z / W, "visibility": v}


def front(dy_head=0, dy_sh=0, half_shoulders=150, nose_z=-100, head_roll=0.0, dx=0):
    """Person facing the camera. Positive dy_* moves points down (slumping)."""
    L = _blank()
    hy, sy = 230 + dy_head, 430 + dy_sh
    r = math.radians(head_roll)

    head_pts = {0: (640, hy, nose_z), 2: (610, hy - 20, 0), 5: (670, hy - 20, 0), 7: (570, hy, 0),
                8: (710, hy, 0), 9: (620, hy + 45, 0), 10: (660, hy + 45, 0)}
    for i, (px, py, z) in head_pts.items():
        ox, oy = px - 640, py - hy
        _set(L, i, 640 + dx + ox * math.cos(r) - oy * math.sin(r), hy + ox * math.sin(r) + oy * math.cos(r), z)
    _set(L, 11, 640 + dx + half_shoulders, sy)
    _set(L, 12, 640 + dx - half_shoulders, sy)
    _set(L, 13, 640 + dx + half_shoulders + 20, sy + 200)
    _set(L, 14, 640 + dx - half_shoulders - 20, sy + 200)
    return L


def side(neck=25.0, torso=15.0, which="left", facing=1, hip_visible=True):
    """Person side-on. neck/torso are degrees forward of vertical."""
    L = _blank()
    hip = (600, 650)
    tl, nl = 300, 110
    sh = (hip[0] + facing * tl * math.sin(math.radians(torso)), hip[1] - tl * math.cos(math.radians(torso)))
    ear = (sh[0] + facing * nl * math.sin(math.radians(neck)), sh[1] - nl * math.cos(math.radians(neck)))
    near, far = 0.99, 0.3
    vl, vr = (near, far) if which == "left" else (far, near)
    _set(L, 0, ear[0] + facing * 60, ear[1] + 5)
    # the near side gets the exact points; the far side is a slightly offset, low-visibility copy
    off_l, off_r = (0, 8) if which == "left" else (8, 0)
    hv = 0.1
    _set(L, 7, ear[0] + off_l, ear[1], v=vl)
    _set(L, 8, ear[0] + off_r, ear[1], v=vr)
    _set(L, 11, sh[0] + off_l, sh[1], v=vl)
    _set(L, 12, sh[0] + off_r, sh[1], v=vr)
    _set(L, 23, hip[0] + off_l, hip[1], v=vl if hip_visible else hv)
    _set(L, 24, hip[0] + off_r, hip[1], v=vr if hip_visible else hv)
    for i in (2, 5):
        _set(L, i, ear[0] + facing * 45, ear[1] - 15)
    for i in (9, 10):
        _set(L, i, ear[0] + facing * 50, ear[1] + 25)
    return L


SLIGHT_SLOUCH = dict(dy_head=40, dy_sh=28, half_shoulders=143, nose_z=-140)
