"""Head orientation (pitch, yaw, roll) from the face points of the pose model.

The pose model gives seven usable face points: nose, both eyes, both ears and
both mouth corners. Fitting a generic 3D head to them with solvePnP gives the
real head rotation, which lets us tell "looking down" from "head pushed
forward" and ignore frames where you've simply turned to another screen.
"""
import math

import cv2
import numpy as np

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, M_L, M_R = 0, 2, 5, 7, 8, 9, 10

# Generic adult head in millimetres, in camera-like axes for a face looking at the camera:
# x toward the image right (the person's left), y down, z away from the camera.
MODEL = {
    NOSE: (0.0, 0.0, 0.0),
    L_EYE: (32.0, -35.0, 30.0),
    R_EYE: (-32.0, -35.0, 30.0),
    L_EAR: (75.0, -5.0, 105.0),
    R_EAR: (-75.0, -5.0, 105.0),
    M_L: (25.0, 35.0, 20.0),
    M_R: (-25.0, 35.0, 20.0),
}
CORE = (NOSE, L_EYE, R_EYE, M_L, M_R)


def camera_matrix(w, h):
    f = float(w)  # typical laptop webcam: focal length ≈ image width
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)


def euler_from_rvec(rvec):
    """Return (pitch, yaw, roll) in degrees. pitch > 0: chin down, yaw > 0: turned
    toward the image right, roll > 0: head tilted clockwise in the image."""
    R, _ = cv2.Rodrigues(rvec)
    # R = Rz(roll) · Ry(yaw) · Rx(pitch). In these axes (y down, z away from the camera) a positive
    # rotation about x moves the ears (behind the nose) up in the image: the chin drops.
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return pitch, yaw, roll


def estimate(points, w, h, min_vis=0.5):
    """points: list of objects with .x .y (pixels) and .v (visibility).
    Returns dict(pitch, yaw, roll) or None if too few face points are visible."""
    ids = [i for i in MODEL if points[i].v >= min_vis]
    if not all(i in ids for i in CORE):
        return None
    obj = np.array([MODEL[i] for i in ids], dtype=np.float64)
    img = np.array([(points[i].x, points[i].y) for i in ids], dtype=np.float64)
    K = camera_matrix(w, h)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_EPNP if len(ids) >= 6 else cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0:
        return None
    pitch, yaw, roll = euler_from_rvec(rvec)
    return {"pitch": pitch, "yaw": yaw, "roll": roll}


def project(pitch, yaw, roll, w, h, distance=600.0, center=None):
    """Inverse of estimate(): image positions of the model points for a given head
    rotation. Used by tests and simulations."""
    p, y, r = (math.radians(v) for v in (pitch, yaw, roll))
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    rvec, _ = cv2.Rodrigues(R)
    cx, cy = center or (0.0, 0.0)
    tvec = np.array([[cx], [cy], [distance]], dtype=np.float64)
    obj = np.array([MODEL[i] for i in MODEL], dtype=np.float64)
    pts, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix(w, h), None)
    return {i: tuple(pt[0]) for i, pt in zip(MODEL, pts, strict=True)}
