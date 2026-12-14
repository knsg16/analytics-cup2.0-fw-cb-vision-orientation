"""Geometry of the score. Pure functions on numbers and arrays, no data loading.

Angles are degrees in the pitch frame (0 = +x, counter-clockwise), like ``cbpose.pose``.

Kazama's four ways to attack a centre-back are read as stages, in this order:

4. ``stay``       stay central and on the last line (do not drift wide, do not drop to receive)
2. ``back``       stand outside the centre-back's field of view, onside
3. ``wrong_foot`` burst away from where his hips point and against his movement
1. ``run``        run in behind
"""

from __future__ import annotations

import numpy as np

#: A player sees what lies within this angle of where his head points (120 deg field of view).
VIEW_HALF_DEG = 60.0
#: The centre-back has to turn his hips by more than this to follow the forward.
TURN_NEEDED_DEG = 90.0
#: "Central": inside the width of the penalty area (m from the pitch axis).
CENTRAL_HALF_WIDTH = 20.16
#: "On the last line": no more than this far (m) in front of the offside line.
LINE_DEPTH = 8.0
#: The forward counts as moving (for the wrong-foot stage) above this speed (m/s).
MOVING_SPEED = 2.0
#: The centre-back has a "movement arrow" above this speed (m/s).
ARROW_SPEED = 1.0
#: The centre-back "glances" at the forward: forward near the centre of his view, ball well off it.
GLANCE_FW_DEG = 30.0
GLANCE_BALL_DEG = 45.0

STAGES = ("stay", "back", "wrong_foot", "run")


def wrap(a):
    """Wrap degrees to [-180, 180)."""
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def bearing(from_xy, to_xy):
    """Direction (deg) from one point to another. Works on (..., 2) arrays."""
    d = np.asarray(to_xy, dtype=float) - np.asarray(from_xy, dtype=float)
    return np.degrees(np.arctan2(d[..., 1], d[..., 0]))


def view_offset(yaw, from_xy, to_xy):
    """How far (0-180 deg) a target lies from where a player faces. NaN when yaw is unknown."""
    return np.abs(wrap(bearing(from_xy, to_xy) - np.asarray(yaw, dtype=float)))


def out_of_view(cb_yaw, cb_xy, fw_xy, half_fov: float = VIEW_HALF_DEG):
    """The forward is outside the centre-back's field of view. NaN when yaw is unknown."""
    off = view_offset(cb_yaw, cb_xy, fw_xy)
    return np.where(np.isnan(off), np.nan, (off > half_fov).astype(float))


def offside_line(defender_x_att):
    """Second-last defender (goalkeeper included), x towards the goal attacked. (N, D) -> (N,). NaN = absent."""
    x = np.where(np.isnan(defender_x_att), -np.inf, np.asarray(defender_x_att, dtype=float))
    return np.sort(x, axis=1)[:, -2]


def offside(fw_x_att, line_x_att, ball_x_att):
    """Offside position: in the opponent half, beyond the second-last defender and beyond the ball."""
    fw = np.asarray(fw_x_att, dtype=float)
    return (fw > 0) & (fw > np.asarray(line_x_att, dtype=float)) & (fw > np.asarray(ball_x_att, dtype=float))


def stay(fw_y, depth):
    """Stage 4 at one instant: central, and on the last line (``depth`` = offside line minus forward, m)."""
    return (np.abs(np.asarray(fw_y, dtype=float)) <= CENTRAL_HALF_WIDTH) & (np.asarray(depth, dtype=float) <= LINE_DEPTH)


def heading(v):
    """Direction (deg) of a velocity vector, NaN for a zero vector."""
    v = np.asarray(v, dtype=float)
    ang = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return np.where(np.hypot(v[..., 0], v[..., 1]) > 1e-9, ang, np.nan)


def turn_needed(cb_hip_yaw, fw_v):
    """Angle (0-180 deg) between the centre-back's hips and the direction the forward is moving."""
    return np.abs(wrap(heading(fw_v) - np.asarray(cb_hip_yaw, dtype=float)))


def arrow_cos(cb_v, fw_v):
    """Cosine between the centre-back's and the forward's movement (-1 = opposite). NaN if either stands still."""
    cb_v, fw_v = np.asarray(cb_v, dtype=float), np.asarray(fw_v, dtype=float)
    n = np.hypot(cb_v[..., 0], cb_v[..., 1]) * np.hypot(fw_v[..., 0], fw_v[..., 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-9, (cb_v * fw_v).sum(-1) / n, np.nan)


def wrong_foot(cb_hip_yaw, cb_v, fw_v):
    """Stage 3: the forward moves where the centre-back's hips do not point, against his movement arrow.

    1 when the forward is moving, the centre-back would have to turn more than ``TURN_NEEDED_DEG`` and,
    if the centre-back is moving himself, he is moving away from the forward's direction.
    0 when the forward stands still or the centre-back is set to follow. NaN when the hips are unknown.
    """
    cb_v, fw_v = np.asarray(cb_v, dtype=float), np.asarray(fw_v, dtype=float)
    hip = np.asarray(cb_hip_yaw, dtype=float)
    fw_speed = np.hypot(fw_v[..., 0], fw_v[..., 1])
    cb_speed = np.hypot(cb_v[..., 0], cb_v[..., 1])
    turn = turn_needed(hip, fw_v)
    cos = arrow_cos(cb_v, fw_v)
    against = (cb_speed < ARROW_SPEED) | (cos < 0)
    flag = (fw_speed >= MOVING_SPEED) & (turn > TURN_NEEDED_DEG) & against
    return np.where(np.isnan(hip) | np.isnan(fw_speed), np.nan, flag.astype(float))


def glance(view_off_fw, view_off_ball):
    """The centre-back is looking at the forward instead of the ball."""
    return (np.asarray(view_off_fw, dtype=float) < GLANCE_FW_DEG) & (np.asarray(view_off_ball, dtype=float) > GLANCE_BALL_DEG)


def ladder(flags):
    """How many stages in a row were reached, starting from the first. ``flags`` is (..., n_stages); NaN = not reached."""
    f = np.nan_to_num(np.asarray(flags, dtype=float)) > 0
    return np.cumprod(f, axis=-1).sum(-1)


SQUARE_DEG = 30.0  # hips within this of the ball: he stands square to it
LOCKED_DEG = 15.0  # head within this of the ball: his eyes are fixed on it


def caught(turn, hip_off_ball, head_off_ball):
    """Is the centre-back's body committed to the ball as the forward goes (1/0, NaN when no pose reading is usable)?

    Any of: his hips must turn more than ``TURN_NEEDED_DEG`` to follow the run, his hips are square to the
    ball, his head is fixed on the ball. Runs that start like this are the ones he follows late.
    """
    turn, hip_off_ball, head_off_ball = (np.asarray(v, dtype=float) for v in (turn, hip_off_ball, head_off_ball))
    hit = (turn > TURN_NEEDED_DEG) | (hip_off_ball <= SQUARE_DEG) | (head_off_ball <= LOCKED_DEG)
    known = ~(np.isnan(turn) & np.isnan(hip_off_ball) & np.isnan(head_off_ball))
    return np.where(known, hit.astype(float), np.nan)
