"""Training table: tracking features x pose labels, one row per (tracking frame, player).

    python -m orient.dataset                 # both pose matches -> .cache/orient/{match}.parquet

**Rows.** Tracking frames (10 fps) where the player is detected by the camera and has a pose label.

**Labels.** ``hip``, ``head``, ``shoulder`` yaw (deg): the circular mean of the pose frames (25 fps) nearest to the
tracking frame (2-3 frames, 0.1 s). Rows where those frames disagree (resultant length < ``MIN_RESULTANT``) are
dropped.

**Frame.** Everything is turned so that the player's team attacks towards +x (a 180 deg rotation for the other
half), and is relative to the player: ``*_x`` / ``*_y`` columns are vector components, so a left-right mirror
flips the sign of every ``*_y`` column and of the label (:func:`mirror`).

**Look-ahead.** The analysis is post-match, so features may use the future. Each column records how many frames
ahead it looks (``LOOKAHEAD``); :func:`feature_columns` keeps only the columns within a horizon, so causal and
bidirectional models are trained from the same table.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from cbpose.data import REPO_ROOT, load_dynamic_events, load_match_meta
from cbpose.pose import POSE_FPS, TRACKING_FPS
from cbpose.pose_frames import load_pose_frames
from cbpose.tracking import load_match_tracking

CACHE_DIR = REPO_ROOT / ".cache" / "orient"
POSE_MATCHES = (1925299, 1996435)
MIN_RESULTANT = 0.8
VEL_LAG = 4  # backward difference over 0.4 s: velocity at t uses t-4 .. t only
VEL_OFFSETS = (-20, -10, -5, -2, 0, 2, 5, 10, 20)
DISP_OFFSETS = (-20, -10, -5, 5, 10, 20)
BALL_OFFSETS = (-10, -5, 5, 10)
N_NEAR = 3
POSS_CAP = 50  # frames
LABELS = ("hip", "head", "shoulder")
ROLE = {"GK": "GK", "LCB": "CB", "RCB": "CB", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
        "LDM": "DM", "RDM": "DM", "DM": "DM", "LM": "M", "RM": "M", "CM": "M", "LCM": "M", "RCM": "M", "AM": "AM",
        "LW": "W", "RW": "W", "CF": "F", "LF": "F", "RF": "F", "ST": "F"}
ROLES = ("GK", "CB", "FB", "DM", "M", "AM", "W", "F", "other")
LOOKAHEAD: dict[str, int] = {}


def wrap(a):
    """Angle(s) in degrees to [-180, 180)."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def pose_labels(match_id: int) -> pd.DataFrame:
    players, _ = load_pose_frames(match_id)
    p = players.loc[players.detected, ["pose_frame", "player_id", *[f"{c}_yaw" for c in LABELS]]].copy()
    p["frame"] = np.floor(p.pose_frame * TRACKING_FPS / POSE_FPS + 0.5).astype(int)
    cols = []
    for c in LABELS:
        a = np.deg2rad(p[f"{c}_yaw"].astype(float))
        p[f"{c}_c"], p[f"{c}_s"] = np.cos(a), np.sin(a)
        cols += [f"{c}_c", f"{c}_s"]
    g = p.groupby(["frame", "player_id"])[cols].mean()
    out = pd.DataFrame(index=g.index)
    for c in LABELS:
        r = np.hypot(g[f"{c}_c"], g[f"{c}_s"])
        out[c] = np.where(r >= MIN_RESULTANT, np.degrees(np.arctan2(g[f"{c}_s"], g[f"{c}_c"])), np.nan)
    return out.dropna(subset=["hip", "head"], how="all").reset_index()


def _at(arr: np.ndarray, period: np.ndarray, t: np.ndarray, k: int, p: np.ndarray | None = None) -> np.ndarray:
    """arr[t + k] (or arr[t + k, p]); NaN outside the match or in another period."""
    T = len(period)
    tk = t + k
    ok = (tk >= 0) & (tk < T)
    tk = np.clip(tk, 0, T - 1)
    ok &= period[tk] == period[t]
    v = arr[tk] if p is None else arr[tk, p]
    v = v.astype(np.float32, copy=True)
    v[~ok] = np.nan
    return v


def _put(feat: dict, name: str, value, lookahead: int = 0):
    feat[name] = np.asarray(value, dtype=np.float32)
    LOOKAHEAD[name] = max(int(lookahead), 0)


def _put_vec(feat: dict, name: str, v: np.ndarray, lookahead: int = 0):
    _put(feat, f"{name}_x", v[..., 0], lookahead)
    _put(feat, f"{name}_y", v[..., 1], lookahead)


def _possession_arrays(events: pd.DataFrame, trk) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per (frame, player): in possession now; frames until his next possession starts; since his last one ended."""
    T, P = trk.xy.shape[:2]
    own = np.zeros((T, P), dtype=bool)
    to_next = np.full((T, P), POSS_CAP, dtype=np.float32)
    since = np.full((T, P), POSS_CAP, dtype=np.float32)
    pos = events[events.event_type == "player_possession"]
    frames = np.arange(T)
    for pid, g in pos.groupby("player_id"):
        if not trk.has_player(pid):
            continue
        j = trk.idx(pid)
        s, e = g.frame_start.to_numpy(int), g.frame_end.to_numpy(int)
        for a, b in zip(s, e):
            own[a: b + 1, j] = True
        order = np.argsort(s)
        s, e = s[order], e[order]
        i = np.searchsorted(s, frames, side="left")
        nxt = np.where(i < len(s), s[np.minimum(i, len(s) - 1)] - frames, POSS_CAP)
        to_next[:, j] = np.clip(nxt, 0, POSS_CAP)
        ends = np.sort(e)
        i = np.searchsorted(ends, frames, side="right") - 1
        last = np.where(i >= 0, frames - ends[np.maximum(i, 0)], POSS_CAP)
        since[:, j] = np.clip(last, 0, POSS_CAP)
    return own, to_next, since


def build_samples(match_id: int, all_rows: bool = False) -> pd.DataFrame:
    """Feature rows for the labelled, detected (frame, player) pairs; with ``all_rows`` for every player on the
    pitch in every frame (detected or extrapolated, labels where the match has pose), for prediction."""
    trk = load_match_tracking(match_id)
    meta = load_match_meta(match_id)
    events = load_dynamic_events(match_id)
    half = meta["pitch_length"] / 2
    if all_rows:
        t, p = np.nonzero((trk.period[:, None] > 0) & np.isfinite(trk.xy[..., 0]))
        lab = pd.DataFrame({"frame": t, "player_id": trk.player_ids[p]})
        if match_id in POSE_MATCHES:
            lab = lab.merge(pose_labels(match_id), on=["frame", "player_id"], how="left")
        for c in LABELS:
            if c not in lab:
                lab[c] = np.nan
    else:
        lab = pose_labels(match_id)
        lab = lab[lab.player_id.map(lambda i: trk.has_player(int(i))) & (lab.frame < trk.n_frames)]
        t = lab.frame.to_numpy(int)
        p = lab.player_id.map(lambda i: trk.idx(int(i))).to_numpy(int)
        keep = trk.detected[t, p] & (trk.period[t] > 0)
        lab, t, p = lab[keep].reset_index(drop=True), t[keep], p[keep]

    period = trk.period
    team = np.array([trk.team_of.get(int(pid), 0) for pid in trk.player_ids])
    s = np.array([trk.attack_dir.get((int(team[j]), int(period[ti])), 1) for ti, j in zip(t, p)], dtype=np.float32)
    S = s[:, None]
    xy, ball = trk.xy.astype(np.float32), trk.ball.astype(np.float32)
    vel = np.full_like(xy, np.nan)
    vel[VEL_LAG:] = (xy[VEL_LAG:] - xy[:-VEL_LAG]) / (VEL_LAG / TRACKING_FPS)
    same = np.zeros(len(period), dtype=bool)
    same[VEL_LAG:] = period[VEL_LAG:] == period[:-VEL_LAG]
    vel[~same] = np.nan
    bvel = np.full((len(period), 2), np.nan, dtype=np.float32)
    bvel[VEL_LAG:] = (ball[VEL_LAG:, :2] - ball[:-VEL_LAG, :2]) / (VEL_LAG / TRACKING_FPS)
    bvel[~same] = np.nan

    me = _at(xy, period, t, 0, p)
    feat: dict[str, np.ndarray] = {}
    _put(feat, "x", me[:, 0] * s)
    _put(feat, "y", me[:, 1] * s)
    for k in VEL_OFFSETS:
        _put_vec(feat, f"v{k:+d}", _at(vel, period, t, k, p) * S, k)
    v0 = _at(vel, period, t, 0, p) * S
    _put(feat, "speed", np.hypot(v0[:, 0], v0[:, 1]))
    _put_vec(feat, "acc", (v0 - _at(vel, period, t, -5, p) * S) / 0.5)
    for k in DISP_OFFSETS:
        _put_vec(feat, f"d{k:+d}", (_at(xy, period, t, k, p) - me) * S, k)

    b0 = _at(ball, period, t, 0)
    rel_b = (b0[:, :2] - me) * S
    _put_vec(feat, "ball", rel_b)
    _put(feat, "ball_dist", np.hypot(rel_b[:, 0], rel_b[:, 1]))
    _put(feat, "ball_z", b0[:, 2])
    _put_vec(feat, "ball_v", _at(bvel, period, t, 0) * S)
    for k in BALL_OFFSETS:
        _put_vec(feat, f"ball{k:+d}", (_at(ball, period, t, k)[:, :2] - me) * S, k)
    xn, yn = me[:, 0] * s, me[:, 1] * s  # normalised: own goal at (-half, 0), opponent goal at (+half, 0)
    _put_vec(feat, "own_goal", np.stack([-half - xn, -yn], 1))
    _put_vec(feat, "opp_goal", np.stack([half - xn, -yn], 1))

    poss = trk.possession_team[t]
    my_team = team[p]
    _put(feat, "possession", np.where(poss == my_team, 1, np.where(poss == 0, 0, -1)))
    own, to_next, since = _possession_arrays(events, trk)
    _put(feat, "on_ball", own[t, p])
    _put(feat, "to_next_poss", to_next[t, p], POSS_CAP)
    _put(feat, "since_poss", since[t, p])

    # nearest team-mates and opponents at t
    allxy = xy[t]  # (N, P, 2)
    allv = vel[t]
    rel = (allxy - me[:, None, :]) * S[:, :, None]
    relv = (allv * S[:, :, None]) - v0[:, None, :]
    dist = np.hypot(rel[..., 0], rel[..., 1])
    dist[np.arange(len(t)), p] = np.nan
    mate = team[None, :] == my_team[:, None]
    for name, mask in (("opp", ~mate), ("mate", mate)):
        d = np.where(mask & np.isfinite(dist), dist, np.inf)
        order = np.argsort(d, axis=1)[:, :N_NEAR]
        for r in range(N_NEAR):
            j = order[:, r]
            ok = np.isfinite(d[np.arange(len(t)), j])
            rr = rel[np.arange(len(t)), j].copy()
            vv = relv[np.arange(len(t)), j].copy()
            rr[~ok], vv[~ok] = np.nan, np.nan
            _put_vec(feat, f"{name}{r}", rr)
            _put_vec(feat, f"{name}{r}_v", vv)
    _put(feat, "n_detected", trk.detected[t].sum(1))
    _put(feat, "near_detected", np.nanmean(np.where(dist < 15, trk.detected[t], np.nan), axis=1))

    df = pd.DataFrame(feat)
    df["role"] = pd.Categorical(
        [ROLE.get(trk.position_of.get(int(trk.player_ids[j]), ""), "other") for j in p], categories=ROLES)
    LOOKAHEAD["role"] = 0
    df.insert(0, "match_id", match_id)
    df.insert(1, "frame", t)
    df.insert(2, "period", period[t])
    df.insert(3, "player_id", trk.player_ids[p])
    df.insert(4, "team_id", my_team)
    for c in LABELS:  # labels turned into the normalised frame
        df[c] = wrap(lab[c].to_numpy() + np.where(s < 0, 180.0, 0.0)).astype(np.float32)
    if all_rows:
        df["detected"] = trk.detected[t, p]
    return df


def load_samples(match_id: int, use_cache: bool = True, all_rows: bool = False) -> pd.DataFrame:
    path = CACHE_DIR / f"{'all_' if all_rows else ''}{match_id}.parquet"
    if use_cache and path.exists():
        return pd.read_parquet(path)
    df = build_samples(match_id, all_rows=all_rows)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


META = {"match_id", "frame", "period", "player_id", "team_id", "detected", *LABELS}


def feature_columns(df: pd.DataFrame, horizon: int | None = None) -> list[str]:
    """Feature columns that look at most ``horizon`` frames ahead (None = no limit)."""
    if not LOOKAHEAD:
        _register_lookahead(df)
    cols = [c for c in df.columns if c not in META]
    return [c for c in cols if horizon is None or LOOKAHEAD.get(c, 0) <= horizon]


def _register_lookahead(df: pd.DataFrame):
    """Rebuild LOOKAHEAD from column names (when the table was read from cache)."""
    for c in df.columns:
        LOOKAHEAD[c] = 0
        for pre in ("v", "d", "ball"):
            rest = c[len(pre):].split("_")[0]
            if c.startswith(pre) and rest[:1] in "+-" and rest[1:].isdigit():
                LOOKAHEAD[c] = max(int(rest), 0)
    LOOKAHEAD["to_next_poss"] = POSS_CAP


def limit_horizon(df: pd.DataFrame, horizon: int | None) -> pd.DataFrame:
    """Features as a model with this look-ahead sees them: ``to_next_poss`` is censored at the horizon."""
    if horizon is None:
        return df
    df = df.copy()
    df["to_next_poss"] = np.minimum(df.to_next_poss, horizon + 1)
    return df


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Left-right mirror (y -> -y): every ``*_y`` column, ``y`` and the labels change sign."""
    m = df.copy()
    for c in m.columns:
        if c == "y" or c.endswith("_y"):
            m[c] = -m[c]
    for c in LABELS:
        if c in m:
            m[c] = wrap(-m[c])
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=int, nargs="*", default=list(POSE_MATCHES))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)
    for m in args.matches:
        df = load_samples(m, use_cache=not args.no_cache)
        print(m, df.shape, "features:", len(feature_columns(df)), "| hip labelled:", df.hip.notna().mean().round(3))


if __name__ == "__main__":
    main()
