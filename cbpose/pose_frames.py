"""Per player-frame body-pose features, extracted once per match and cached.

Every metric that needs body pose reads this table instead of re-streaming the 3.3 GB archive.
One row per pose frame (25 fps, optionally subsampled) per player whose joints are present:

- ``head_yaw``, ``shoulder_yaw``, ``hip_yaw`` (deg, pitch frame, gated on joint error and anatomical width).
  Head yaw is dropped when it disagrees with the shoulders by more than 100 deg: a neck cannot turn that far,
  so the ears were most likely swapped by the pose model.
- ``hip_height`` (hip joints above the ankles, m) and ``stance_ratio`` = hip height / leg length
  (1 standing straight, lower = crouched, athletic defending stance).
- ``knee_angle`` (deg, mean of both legs; 180 = straight).
- ``foot_spread`` = horizontal ankle distance / leg length.
- ``reach`` = largest horizontal hip-to-ankle distance / leg length (a lunge or extended tackle).
- ``arm_reach`` = largest horizontal shoulder-to-wrist distance / arm length.
- ``lean`` (deg): torso (mid-hip to neck) away from vertical.

Joint z is only accurate relative to the body, which is all these ratios use.
"""

from __future__ import annotations

import math

import pandas as pd

from cbpose.data import REPO_ROOT
from cbpose.pose import PoseGate, head_yaw, hip_yaw, iter_pose_frames, pose_to_tracking_frame, shoulder_yaw

CACHE_DIR = REPO_ROOT / ".cache" / "pose_frames"
MAX_JOINT_ERR_CM = 15.0
MAX_HEAD_SHOULDER_DEG = 100.0


def _p(J, k):
    j = J.get(k)
    if j is None or j["p90_mae_cm"] > MAX_JOINT_ERR_CM:
        return None
    return j["xyz"]


def _dist(a, b):
    return math.dist(a, b)


def _hdist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle(a, b, c):
    """Angle at b (deg) between b->a and b->c."""
    v1 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    v2 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    n = math.sqrt(sum(x * x for x in v1)) * math.sqrt(sum(x * x for x in v2))
    if n < 1e-9:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(v1, v2)) / n))))


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def body_features(J: dict, gate: PoseGate = PoseGate()) -> dict:
    """Pose features of one player in one frame (NaN where a signal is not usable)."""
    nan = float("nan")
    f = dict(head_yaw=nan, shoulder_yaw=nan, hip_yaw=nan, hip_height=nan, stance_ratio=nan, knee_angle=nan,
             foot_spread=nan, reach=nan, arm_reach=nan, lean=nan)
    hy, sy, py = head_yaw(J, gate), shoulder_yaw(J, gate), hip_yaw(J, gate)
    if sy is not None:
        f["shoulder_yaw"] = sy
    if py is not None:
        f["hip_yaw"] = py
    if hy is not None and (sy is None or abs(_wrap(hy - sy)) <= MAX_HEAD_SHOULDER_DEG):
        f["head_yaw"] = hy

    lh, rh, lk, rk, la, ra = (_p(J, k) for k in ("lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle"))
    legs = [(h, k, a) for h, k, a in ((lh, lk, la), (rh, rk, ra)) if h and k and a]
    if legs:
        lengths = [_dist(h, k) + _dist(k, a) for h, k, a in legs]
        leg_len = sum(lengths) / len(lengths)
        if 0.6 <= leg_len <= 1.3:  # anatomically plausible leg (hip-knee-ankle), else the pose collapsed
            hip_h = sum(h[2] - a[2] for h, _, a in legs) / len(legs)
            f["hip_height"] = hip_h
            f["stance_ratio"] = hip_h / leg_len
            angles = [x for x in (_angle(h, k, a) for h, k, a in legs) if x is not None]
            if angles:
                f["knee_angle"] = sum(angles) / len(angles)
            if la and ra:
                f["foot_spread"] = _hdist(la, ra) / leg_len
            mid = J.get("midHip")
            if mid and mid["p90_mae_cm"] <= MAX_JOINT_ERR_CM:
                f["reach"] = max(_hdist(mid["xyz"], a) for a in (la, ra) if a) / leg_len if (la or ra) else nan
    ls, rs, lw, rw, le, re_ = (_p(J, k) for k in ("lShoulder", "rShoulder", "lWrist", "rWrist", "lElbow", "rElbow"))
    arms = [(s, e, w) for s, e, w in ((ls, le, lw), (rs, re_, rw)) if s and e and w]
    if arms:
        arm_len = sum(_dist(s, e) + _dist(e, w) for s, e, w in arms) / len(arms)
        if 0.35 <= arm_len <= 0.9:
            f["arm_reach"] = max(_hdist(s, w) for s, _, w in arms) / arm_len
    neck, mid = J.get("neck"), J.get("midHip")
    if neck and mid and max(neck["p90_mae_cm"], mid["p90_mae_cm"]) <= MAX_JOINT_ERR_CM:
        v = [neck["xyz"][i] - mid["xyz"][i] for i in range(3)]
        n = math.sqrt(sum(x * x for x in v))
        if n > 0.2:
            f["lean"] = math.degrees(math.acos(max(-1.0, min(1.0, v[2] / n))))
    return f


def extract_match(match_id: int, every: int = 1, player_ids: set[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream one match: (player-frame features for players with pose, frame table with ball and possession)."""
    rows, frames = [], []
    for n, fr in enumerate(iter_pose_frames(match_id)):
        if n % every:
            continue
        b = fr["ball_data"]
        frames.append(dict(pose_frame=fr["frame"], frame=pose_to_tracking_frame(fr["frame"]), period=fr["period"] or 0,
                           ball_x=b["x"], ball_y=b["y"], ball_z=b["z"], possession=fr["possession"]["group"]))
        for p in fr["player_data"]:
            if not p["joints"] or (player_ids is not None and p["player_id"] not in player_ids):
                continue
            feats = body_features(p["joints"])
            rows.append(dict(pose_frame=fr["frame"], player_id=p["player_id"], x=p["x"], y=p["y"], detected=bool(p["is_detected"]), **feats))
    return pd.DataFrame(rows), pd.DataFrame(frames)


def load_pose_frames(match_id: int, every: int = 1, use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cached :func:`extract_match` (``.cache/pose_frames/{match}_every{n}_*.parquet``)."""
    pp = CACHE_DIR / f"{match_id}_every{every}_players.parquet"
    fp = CACHE_DIR / f"{match_id}_every{every}_frames.parquet"
    if use_cache and pp.exists() and fp.exists():
        return pd.read_parquet(pp), pd.read_parquet(fp)
    players, frames = extract_match(match_id, every)
    float_cols = players.select_dtypes("float64").columns
    players[float_cols] = players[float_cols].astype("float32")
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        players.to_parquet(pp, index=False)
        frames.to_parquet(fp, index=False)
    return players, frames
