"""Ten body-pose metrics for scouting centre-backs, and three evidence studies.

Every metric needs body pose: tracking and events place a defender and label what happened, but they
cannot see where his head points, how his torso and hips are turned, or how low he stands.
The metrics are measured over many frames per match so that they stabilise quickly.

A. Awareness      A1 scans_per_min          head turned off the ball by the neck (not the whole body)
                  A2 blind_monitor_share    opponent kept in view while the stance puts him out of the ball's line
                  A3 retreat_ball_sight     ball kept in view while running back
B. Body shape     B1 half_open_share        chest half-turned to the ball
                  B2 backpedal_share        retreating with the hips facing the play
                  B3 turn_latency_s         time to turn the hips to goal once a retreat starts
C. Stance/duels   C1 ready_stance           stance height with the ball close
                  C2 approach_stance        stance height while a ball carrier runs at him
                  C3 approach_side_on       side-on to a ball carrier running at him
                  C4 jockey_share           facing the carrier while giving ground
Evidence          E1 retreat start body -> ground lost to a nearby runner
                  E4 marked attacker in view -> is he picked out, does it become dangerous (SkillCorner passing options)
                  E5 retreat body and ball sight -> ball in the box or a shot within 5 s
                  E2 body shape when the ball is played beyond him -> goalward speed after 0.5 / 1 s
                  E3 duel stance (vs his own usual) -> SkillCorner engagement outcomes
Cover shadow      lane_coverage: how much of a passing lane the defender's body actually screens
Set plays         set_play_frames: ball-watching and glances at the man while defending corners and free kicks
Questions         blindside_runs: do opponent runs start when the defender is not looking?
Validation        scans land on opponents more often than the mirrored look; duel stance lower than open play
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cbpose.context import MatchContext
from cbpose.data import load_phases_of_play
from cbpose.pose import pose_to_tracking_frame, tracking_to_pose_frame


def wrap(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def angdiff(a, b):
    return np.abs(wrap(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def _segments(df: pd.DataFrame, step: int) -> np.ndarray:
    """Segment id: new whenever the player changes or pose frames are not consecutive."""
    new = (df.player_id.diff() != 0) | (df.pose_frame.diff() != step)
    return new.cumsum().to_numpy()


def _rle(mask: np.ndarray):
    """Run-length encoding of a boolean array: (starts, lengths, values)."""
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return np.array([], int), np.array([], int), np.array([], bool)
    change = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [len(mask)])))
    return starts, lengths, mask[starts]


def _defending(ctx: MatchContext, players, *cols) -> pd.DataFrame:
    p = ctx.pose
    sel = p.player_id.isin(players) & p.defending
    for c in cols:
        sel &= p[c].notna()
    return p[sel]


def _goal_unit(df: pd.DataFrame) -> np.ndarray:
    g = np.column_stack([df.goal_x - df.x, -df.y]).astype(float)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def _opponent_positions(ctx: MatchContext, df: pd.DataFrame, slots: int = 25):
    """(N, slots, 2) outfield opponent positions at each row's tracking frame (NaN padded), and the ids per slot for each team."""
    out = np.full((len(df), slots, 2), np.nan)
    ids = {}
    for team, idx in df.groupby("team_id").indices.items():
        xy, opp = ctx.opponents_xy(int(team), df.frame.to_numpy()[idx])
        out[idx, : min(xy.shape[1], slots)] = xy[:, :slots]
        ids[int(team)] = opp[:slots]
    return out, ids


# ------------------------------------------------------------------ A. awareness


@dataclass(frozen=True)
class ScanConfig:
    away_deg: float = 60.0  # head this far off the ball
    neck_deg: float = 30.0  # ... and turned relative to the shoulders (a look, not a body turn)
    min_away_frames: int = 5  # 0.2 s
    min_watch_frames: int = 5
    smooth_frames: int = 3
    near_ball_m: float = 25.0
    blind_m: float = 10.0  # validation: an opponent this close outside the view (> 90 deg from the head)
    target_m: float = 15.0  # A3: an opponent this close inside the view at the peak of the look
    view_half_deg: float = 60.0


def blind_side_opponent(ctx: MatchContext, d: pd.DataFrame, radius_m: float = 10.0, chunk: int = 200_000) -> np.ndarray:
    """True when an outfield opponent within ``radius_m`` is more than 90 deg from where the head points (in the frame just before)."""
    out = np.zeros(len(d), bool)
    head = d.head_yaw.to_numpy()
    for s in range(0, len(d), chunk):
        part = d.iloc[s : s + chunk]
        xy, _ = _opponent_positions(ctx, part)
        rel = xy - part[["x", "y"]].to_numpy()[:, None, :]
        dist = np.linalg.norm(rel, axis=2)
        bearing = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]))
        behind = (dist < radius_m) & (angdiff(head[s : s + chunk, None], bearing) > 90)
        out[s : s + chunk] = behind.any(axis=1)
    return out


def scan_events(ctx: MatchContext, players, cfg: ScanConfig = ScanConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A1 / A3. (scans, usable head time per player / period / ball distance band)."""
    d = _defending(ctx, players, "head_yaw", "shoulder_yaw", "dir_ball")
    d = d[d.dist_ball > 3].copy()
    d["seg"] = _segments(d, ctx.every)
    d["off_ball"] = angdiff(d.head_yaw, d.dir_ball)
    d["neck"] = angdiff(d.head_yaw, d.shoulder_yaw)
    for c in ("off_ball", "neck"):
        d[c] = d.groupby("seg")[c].transform(lambda s: s.rolling(cfg.smooth_frames, center=True, min_periods=1).median())
    d["near"] = d.dist_ball < cfg.near_ball_m
    d["blind_opponent"] = blind_side_opponent(ctx, d, cfg.blind_m)
    looking = ((d.off_ball > cfg.away_deg) & (d.neck > cfg.neck_deg)).to_numpy()
    peaks = []
    positions = d.index.to_numpy()
    for _, idx in d.groupby("seg", sort=False).indices.items():
        starts, lengths, vals = _rle(looking[idx])
        for i in range(1, len(starts)):
            if vals[i] and lengths[i] >= cfg.min_away_frames and not vals[i - 1] and lengths[i - 1] >= cfg.min_watch_frames:
                seg_rows = idx[starts[i] : starts[i] + lengths[i]]
                peak = seg_rows[np.argmax(d.off_ball.to_numpy()[seg_rows])]
                peaks.append((positions[idx[starts[i]]], positions[peak], lengths[i]))
    if not peaks:
        return pd.DataFrame(), pd.DataFrame()
    start_rows = d.loc[[p[0] for p in peaks]]
    peak_rows = d.loc[[p[1] for p in peaks]]
    opp_xy, _ = _opponent_positions(ctx, peak_rows)
    rel = opp_xy - peak_rows[["x", "y"]].to_numpy()[:, None, :]
    dist = np.linalg.norm(rel, axis=2)
    bearing = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]))
    head = peak_rows.head_yaw.to_numpy()[:, None]
    mirror = 2 * peak_rows.dir_ball.to_numpy()[:, None] - head  # the same look on the other side of the ball
    close = dist < cfg.target_m
    seen = close & (angdiff(head, bearing) <= cfg.view_half_deg)
    seen_mirror = close & (angdiff(mirror, bearing) <= cfg.view_half_deg)
    scans = pd.DataFrame(dict(
        match_id=ctx.match_id, player_id=start_rows.player_id.to_numpy(), pose_frame=start_rows.pose_frame.to_numpy(),
        frame=start_rows.frame.to_numpy(), period=start_rows.period.to_numpy(), near=start_rows.near.to_numpy(),
        blind_opponent=start_rows.blind_opponent.to_numpy(),
        duration_s=np.array([p[2] for p in peaks]) / ctx.fps, peak_off_ball_deg=peak_rows.off_ball.to_numpy(),
        opponent_in_view=seen.any(axis=1), opponent_in_mirrored_view=seen_mirror.any(axis=1),
    ))
    d["neck_raw"] = angdiff(d.head_yaw, d.shoulder_yaw)
    d["watch"] = angdiff(d.head_yaw, d.dir_ball) <= cfg.view_half_deg
    exposure = d.groupby(["player_id", "period", "near", "blind_opponent"]).agg(
        frames=("watch", "size"), neck_sum=("neck_raw", "sum"), watch_frames=("watch", "sum")).reset_index()
    exposure["minutes"] = exposure.frames / ctx.fps / 60
    exposure["match_id"] = ctx.match_id
    return scans, exposure


def marking_view_frames(ctx: MatchContext, players, max_distance_m: float = 5.0, half_angle_deg: float = 60.0) -> pd.DataFrame:
    """A2. Defending frames with an opponent within range: stance angle, is he in view (pose) vs expected from ball-watching (proxy)."""
    d = _defending(ctx, players, "head_yaw", "dir_ball")
    opp_xy, opp_ids = _opponent_positions(ctx, d)
    rel = opp_xy - d[["x", "y"]].to_numpy()[:, None, :]
    dist = np.linalg.norm(rel, axis=2)
    dist = np.where(np.isnan(dist), np.inf, dist)
    k = dist.argmin(axis=1)
    rows = np.arange(len(d))
    dmin = dist[rows, k]
    m = dmin < max_distance_m
    att = rel[rows, k][m]
    dm = d[m]
    att_dir = np.degrees(np.arctan2(att[:, 1], att[:, 0]))
    teams, ks = dm.team_id.to_numpy(), k[m]
    opponent = np.array([opp_ids[int(t)][j] if j < len(opp_ids[int(t)]) else -1 for t, j in zip(teams, ks)])
    return pd.DataFrame(dict(opponent_id=opponent,
        match_id=ctx.match_id, player_id=dm.player_id.to_numpy(), pose_frame=dm.pose_frame.to_numpy(), frame=dm.frame.to_numpy(),
        period=dm.period.to_numpy(), distance_m=dmin[m], stance_angle_deg=angdiff(dm.dir_ball, att_dir),
        in_view=angdiff(dm.head_yaw, att_dir) <= half_angle_deg, proxy_in_view=angdiff(dm.dir_ball, att_dir) <= half_angle_deg,
    ))


# ------------------------------------------------------------------ B. body shape


def body_shape_frames(ctx: MatchContext, players, ball_range_m=(5.0, 40.0), moving_speed: float = 1.5) -> pd.DataFrame:
    """B1. Chest vs ball: square (< 30), half-open (30-75), turned (> 75). Proxy: direction of movement as the facing."""
    d = _defending(ctx, players, "shoulder_yaw", "dir_ball")
    d = d[d.dist_ball.between(*ball_range_m)]
    theta = angdiff(d.shoulder_yaw, d.dir_ball)
    moving = d.speed.to_numpy() >= moving_speed
    theta_mv = angdiff(np.degrees(np.arctan2(d.vy, d.vx)), d.dir_ball)
    return pd.DataFrame(dict(
        match_id=ctx.match_id, player_id=d.player_id.to_numpy(), pose_frame=d.pose_frame.to_numpy(), frame=d.frame.to_numpy(),
        period=d.period.to_numpy(), theta=theta, half_open=(theta >= 30) & (theta <= 75), square=theta < 30, moving=moving,
        proxy_half_open=np.where(moving, (theta_mv >= 30) & (theta_mv <= 75), np.nan),
    ))


def retreat_frames(ctx: MatchContext, players, min_speed: float = 2.5, toward_goal: float = 0.7) -> pd.DataFrame:
    """B2 / B5. Retreating towards goal: hips with the movement (forward), sideways, or facing the play (backpedalling); ball in view."""
    d = _defending(ctx, players, "hip_yaw", "goal_x")
    d = d[d.speed >= min_speed]
    g = _goal_unit(d)
    d = d[((d.vx * g[:, 0] + d.vy * g[:, 1]) / d.speed).to_numpy() >= toward_goal]
    a = angdiff(d.hip_yaw, np.degrees(np.arctan2(d.vy, d.vx)))
    head_ok = d.head_yaw.notna().to_numpy()
    ball = np.where(head_ok, angdiff(d.head_yaw, d.dir_ball) <= 60, np.nan)
    return pd.DataFrame(dict(
        match_id=ctx.match_id, player_id=d.player_id.to_numpy(), pose_frame=d.pose_frame.to_numpy(), frame=d.frame.to_numpy(),
        period=d.period.to_numpy(), speed=d.speed.to_numpy(), backpedal=a > 120, sideways=(a >= 60) & (a <= 120), forward=a < 60,
        ball_in_view=ball, dist_ball=d.dist_ball.to_numpy(),
    ))


@dataclass(frozen=True)
class RetreatConfig:
    speed_on: float = 2.5  # goalward speed that starts a retreat
    quiet_frames: int = 10  # ... after 0.4 s below it
    speed_quiet: float = 1.5  # ... and near-standing within the last second
    horizon_s: float = 1.5
    facing_deg: float = 60.0
    sustain: int = 5
    min_hip_coverage: float = 0.6
    runner_m: float = 15.0  # E1: nearest opponent within this distance ...
    runner_speed: float = 3.0  # ... moving goalward at least this fast


def retreat_onset_events(ctx: MatchContext, players, cfg: RetreatConfig = RetreatConfig()) -> pd.DataFrame:
    """B3 and E1. Every start of a retreat: body at the start, time to turn the hips to goal, ground lost to a nearby runner."""
    d = _defending(ctx, players, "goal_x").copy()
    g = _goal_unit(d)
    d["goalward"] = (d.vx * g[:, 0] + d.vy * g[:, 1]).to_numpy()
    d["seg"] = _segments(d, ctx.every)
    H = int(cfg.horizon_s * ctx.fps)
    gw, hip, dgoal = d.goalward.to_numpy(), d.hip_yaw.to_numpy(), d.dir_goal.to_numpy()
    onsets = []
    for _, idx in d.groupby("seg", sort=False).indices.items():
        v = gw[idx]
        for i in range(cfg.quiet_frames, len(idx) - 1):
            if v[i] >= cfg.speed_on and (v[i - cfg.quiet_frames : i] < cfg.speed_on).all() and v[max(0, i - 25) : i].min() < cfg.speed_quiet:
                w = idx[i : i + H + 1]
                if len(w) < H // 2:
                    continue
                h = hip[w]
                ok = np.isfinite(h)
                if ok.mean() < cfg.min_hip_coverage:
                    continue
                facing = ok & (angdiff(h, dgoal[w]) <= cfg.facing_deg)
                starts, lengths, vals = _rle(facing)
                hit = [st for st, ln, vl in zip(starts, lengths, vals) if vl and ln >= cfg.sustain]
                a0 = angdiff(h[:5][np.isfinite(h[:5])], dgoal[w][:5][np.isfinite(h[:5])])
                start_body = np.nan if len(a0) == 0 else ("turned" if np.median(a0) <= 60 else "backpedal" if np.median(a0) > 120 else "side")
                onsets.append((idx[i], hit[0] / ctx.fps if hit else np.nan, bool(hit), start_body))
    if not onsets:
        return pd.DataFrame()
    rows = d.iloc[[o[0] for o in onsets]]
    ev = pd.DataFrame(dict(
        match_id=ctx.match_id, player_id=rows.player_id.to_numpy(), pose_frame=rows.pose_frame.to_numpy(), frame=rows.frame.to_numpy(),
        period=rows.period.to_numpy(), turn_latency_s=[o[1] for o in onsets], turned_within_horizon=[o[2] for o in onsets],
        start_body=[o[3] for o in onsets], defender_goalward_speed=rows.goalward.to_numpy(),
        # the body at the moment he starts dropping, as numbers (for the incremental-value model)
        hip_to_goal_deg=angdiff(rows.hip_yaw, rows.dir_goal), chest_to_ball_deg=angdiff(rows.shoulder_yaw, rows.dir_ball),
        head_off_ball_deg=angdiff(rows.head_yaw, rows.dir_ball), stance_ratio=rows.stance_ratio.to_numpy(),
        ball_distance_m=rows.dist_ball.to_numpy(), defender_speed=rows.speed.to_numpy(),
    ))

    # E1: nearest opponent running goalward: ground he gains on the defender over the next 1.5 s (along the goal direction)
    opp_xy, opp_ids = _opponent_positions(ctx, rows)
    rel = opp_xy - rows[["x", "y"]].to_numpy()[:, None, :]
    dist = np.linalg.norm(rel, axis=2)
    dist = np.where(np.isnan(dist), np.inf, dist)
    f0 = rows.frame.to_numpy()
    f1 = np.clip(f0 + int(cfg.horizon_s * 10), 0, ctx.trk.n_frames - 1)
    gu = _goal_unit(rows)
    vel = ctx.trk.velocity()
    gains, runners, rdist, rspeed = [], [], [], []
    for j, r in enumerate(rows.itertuples()):
        ids = opp_ids[int(r.team_id)]
        best, best_k = None, None
        for k in np.argsort(dist[j]):
            if k >= len(ids) or dist[j, k] >= cfg.runner_m:
                break
            oi = ctx.trk.idx(ids[k])
            if vel[f0[j], oi] @ gu[j] >= cfg.runner_speed:
                best, best_k = oi, k
                break
        if best is None:
            gains.append(np.nan)
            runners.append(-1)
            rdist.append(np.nan)
            rspeed.append(np.nan)
            continue
        rdist.append(float(dist[j, best_k]))
        rspeed.append(float(vel[f0[j], best] @ gu[j]))
        di = ctx.trk.idx(int(r.player_id))
        att_move = (ctx.trk.xy[f1[j], best] - ctx.trk.xy[f0[j], best]) @ gu[j]
        def_move = (ctx.trk.xy[f1[j], di] - ctx.trk.xy[f0[j], di]) @ gu[j]
        gains.append(float(att_move - def_move))
        runners.append(int(ctx.trk.player_ids[best]))
    # how fast he gets going once he has to recover: goalward acceleration over the first second, and his peak speed in it
    acc, peak = [], []
    for j, (fr, pid) in enumerate(zip(rows.frame.to_numpy(), rows.player_id.to_numpy())):
        w = slice(int(fr), min(int(fr) + 10, ctx.trk.n_frames))
        di = ctx.trk.idx(int(pid))
        sp = vel[w, di] @ gu[j]
        acc.append(float((sp[-1] - sp[0]) / (len(sp) / 10)) if len(sp) > 1 else np.nan)
        peak.append(float(np.nanmax(np.linalg.norm(vel[w, di], axis=1))) if len(sp) else np.nan)
    ev["first_step_accel"] = acc
    ev["peak_speed_1s"] = peak
    ev["runner_id"] = runners
    ev["runner_gain_m"] = gains
    ev["runner_distance_m"] = rdist
    ev["runner_goalward_speed"] = rspeed
    return ev


def ready_stance_frames(ctx: MatchContext, players, ball_m: float = 15.0, max_speed: float = 3.0) -> pd.DataFrame:
    """B4. Stance height (hip height / leg length) while defending with the ball close and not sprinting."""
    d = _defending(ctx, players, "stance_ratio")
    d = d[(d.dist_ball < ball_m) & (d.speed < max_speed)]
    return pd.DataFrame(dict(match_id=ctx.match_id, player_id=d.player_id.to_numpy(), period=d.period.to_numpy(), frame=d.frame.to_numpy(),
                             pose_frame=d.pose_frame.to_numpy(), stance=d.stance_ratio.to_numpy(), dist_ball=d.dist_ball.to_numpy(),
                             foot_spread=d.foot_spread.to_numpy(), lean=d.lean.to_numpy()))


# ------------------------------------------------------------------ C. duels


def engagement_events(ctx: MatchContext, players, min_frames: int = 3) -> pd.DataFrame:
    """C1 / E3. Stance during each on-ball engagement (SkillCorner Dynamic Events) with SkillCorner's outcome labels."""
    obe = ctx.events[(ctx.events.event_type == "on_ball_engagement") & ctx.events.player_id.isin(players)]
    pose = ctx.pose.set_index(["player_id", "pose_frame"])[["stance_ratio", "knee_angle"]]
    rows = []
    for r in obe.itertuples():
        pfs = np.arange(tracking_to_pose_frame(int(r.frame_start)), tracking_to_pose_frame(int(r.frame_end)) + 1)
        s = pose.reindex(pd.MultiIndex.from_arrays([np.full(len(pfs), int(r.player_id)), pfs])).stance_ratio.dropna()
        if len(s) < min_frames:
            continue
        rows.append(dict(match_id=ctx.match_id, player_id=int(r.player_id), event_id=r.event_id, subtype=r.event_subtype, period=int(r.period),
                         frame_start=int(r.frame_start), frame_end=int(r.frame_end), stance=float(s.median()), pose_frames=len(s),
                         regain=r.end_type in ("direct_regain", "indirect_regain"), disruption=r.end_type in ("direct_disruption", "indirect_disruption"),
                         beaten_by_possession=bool(r.beaten_by_possession == True), force_backward=bool(r.force_backward == True),  # noqa: E712
                         reduce_danger=bool(r.reduce_possession_danger == True)))  # noqa: E712
    return pd.DataFrame(rows)


def open_play_stance(ctx: MatchContext, players, engagements: pd.DataFrame, max_speed: float = 2.0) -> pd.DataFrame:
    """C1 baseline: median stance while defending at low speed outside own engagements, per player and period."""
    d = _defending(ctx, players, "stance_ratio")
    d = d[d.speed < max_speed]
    if len(engagements):
        busy = np.zeros(len(d), bool)
        f = d.frame.to_numpy()
        pid = d.player_id.to_numpy()
        for e in engagements.itertuples():
            busy |= (pid == e.player_id) & (f >= e.frame_start) & (f <= e.frame_end)
        d = d[~busy]
    return d.groupby(["player_id", "period"]).stance_ratio.median().rename("open_play_stance").reset_index().assign(match_id=ctx.match_id)


@dataclass(frozen=True)
class ApproachConfig:
    max_distance_m: float = 8.0
    min_closing_mps: float = 1.0
    side_on_deg: tuple[float, float] = (30.0, 75.0)
    giving_ground_mps: float = 1.5
    facing_deg: float = 60.0


def approach_frames(ctx: MatchContext, players, cfg: ApproachConfig = ApproachConfig()) -> pd.DataFrame:
    """C2 / C3. A ball carrier (SkillCorner player possession) closing in on the defender within range."""
    pp = ctx.events[ctx.events.event_type == "player_possession"]
    T = ctx.trk.n_frames
    carrier = np.full(T, -1, dtype=np.int64)
    for r in pp.itertuples():
        carrier[int(r.frame_start) : min(int(r.frame_end), T - 1) + 1] = int(r.player_id)
    d = _defending(ctx, players, "hip_yaw")
    f = d.frame.to_numpy().clip(0, T - 1)
    c = carrier[f]
    has = c >= 0
    c_team = np.array([ctx.trk.team_of.get(int(x), -1) if x >= 0 else -1 for x in c])
    has &= c_team != d.team_id.to_numpy()
    d, f, c = d[has], f[has], c[has]
    ci = np.array([ctx.trk.idx(int(x)) for x in c])
    cxy = ctx.trk.xy[f, ci]
    vel = ctx.trk.velocity()
    cv = vel[f, ci]
    dxy = d[["x", "y"]].to_numpy()
    dv = d[["vx", "vy"]].to_numpy()
    rel = cxy - dxy
    dist = np.linalg.norm(rel, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = rel / dist[:, None]
        closing = -np.sum((cv - dv) * unit, axis=1)
        away = -np.sum(dv * unit, axis=1)
    m = (dist < cfg.max_distance_m) & (closing >= cfg.min_closing_mps)
    d, rel, dist, unit, away, dv = d[m], rel[m], dist[m], unit[m], away[m], dv[m]
    dir_c = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    hip_rel = angdiff(d.hip_yaw, dir_c)
    speed = np.linalg.norm(dv, axis=1)
    move_rel = angdiff(np.degrees(np.arctan2(dv[:, 1], dv[:, 0])), dir_c)
    giving = away >= cfg.giving_ground_mps
    return pd.DataFrame(dict(
        match_id=ctx.match_id, player_id=d.player_id.to_numpy(), pose_frame=d.pose_frame.to_numpy(), frame=d.frame.to_numpy(),
        period=d.period.to_numpy(), carrier_id=c[m], distance_m=dist, hip_to_carrier_deg=hip_rel, stance=d.stance_ratio.to_numpy(),
        foot_spread=d.foot_spread.to_numpy(),
        side_on=(hip_rel >= cfg.side_on_deg[0]) & (hip_rel <= cfg.side_on_deg[1]),
        proxy_side_on=np.where(speed >= 1.5, (move_rel >= cfg.side_on_deg[0]) & (move_rel <= cfg.side_on_deg[1]), np.nan),
        giving_ground=giving, jockey=giving & (hip_rel <= cfg.facing_deg), turned_away=giving & (hip_rel > 120),
    ))


# ------------------------------------------------------------------ E2. ball played beyond


@dataclass(frozen=True)
class BeyondConfig:
    min_ball_speed: float = 8.0  # m/s towards the defending team's goal
    min_frames: int = 5
    beyond_within_s: float = 1.5
    max_lateral_m: float = 20.0


def ball_beyond_events(ctx: MatchContext, players, cfg: BeyondConfig = BeyondConfig()) -> pd.DataFrame:
    """E2. The ball is played towards the defender's goal and past his depth: his body at that moment, and his goalward speed after."""
    fr = ctx.frames.sort_values("pose_frame").reset_index(drop=True)
    bx = fr.ball_x.astype(float).interpolate(limit=5).to_numpy()
    by = fr.ball_y.astype(float).interpolate(limit=5).to_numpy()
    bvx = pd.Series(np.gradient(bx) * ctx.fps).rolling(5, center=True, min_periods=1).mean().to_numpy()
    pose = ctx.pose.set_index(["player_id", "pose_frame"])
    vel = ctx.trk.velocity()
    rows = []
    half = ctx.meta["pitch_length"] / 2
    for team in (ctx.trk.home_team_id, ctx.trk.away_team_id):
        opp = ctx.trk.opponent(team)
        defenders = [p for p in players if ctx.trk.team_of.get(p) == team]
        if not defenders:
            continue
        for period in (1, 2):
            direction = ctx.trk.attack_dir.get((opp, period))
            if direction is None:
                continue
            sel = (fr.period == period) & (fr.possession_team == opp)
            fast = sel.to_numpy() & (bvx * direction >= cfg.min_ball_speed)
            starts, lengths, vals = _rle(fast)
            for st, ln, vl in zip(starts, lengths, vals):
                if not vl or ln < cfg.min_frames:
                    continue
                t0 = st
                t1 = min(st + int(cfg.beyond_within_s * ctx.fps), len(fr) - 1)
                pf0 = int(fr.pose_frame[t0])
                for p in defenders:
                    if (p, pf0) not in pose.index:
                        continue
                    r = pose.loc[(p, pf0)]
                    if not np.isfinite(r.hip_yaw) or not np.isfinite(r.shoulder_yaw):
                        continue
                    depth = r.x * direction
                    if not (bx[t0] * direction < depth < bx[t1] * direction):  # ball starts in front, ends beyond him
                        continue
                    if abs(by[t1] - r.y) > cfg.max_lateral_m:
                        continue
                    goal_dir = np.degrees(np.arctan2(-r.y, half * direction - r.x))
                    hip_goal = float(angdiff(r.hip_yaw, goal_dir))
                    di = ctx.trk.idx(p)
                    f0 = int(r.frame)
                    speeds = {}
                    for lag in (5, 10):
                        fl = min(f0 + lag, ctx.trk.n_frames - 1)
                        g = np.array([half * direction - ctx.trk.xy[fl, di, 0], -ctx.trk.xy[fl, di, 1]])
                        speeds[lag] = float(vel[fl, di] @ (g / np.linalg.norm(g)))
                    g0 = np.array([half * direction - r.x, -r.y])
                    rows.append(dict(match_id=ctx.match_id, player_id=p, pose_frame=pf0, frame=f0, period=period,
                                     hip_to_goal_deg=hip_goal, body=("turned" if hip_goal <= 60 else "facing play" if hip_goal > 120 else "half-turned"),
                                     chest_to_ball_deg=float(angdiff(r.shoulder_yaw, r.dir_ball)), goalward_speed_0=float(vel[f0, di] @ (g0 / np.linalg.norm(g0))),
                                     goalward_speed_05=speeds[5], goalward_speed_10=speeds[10]))
    return pd.DataFrame(rows).drop_duplicates(["player_id", "pose_frame"])

# ------------------------------------------------------------------ E4 / E5. outcomes


@dataclass(frozen=True)
class OptionConfig:
    max_distance_m: float = 5.0  # the defender is marking this attacker
    half_angle_deg: float = 60.0


def marking_passing_options(ctx: MatchContext, players, cfg: OptionConfig = OptionConfig()) -> pd.DataFrame:
    """E4. SkillCorner passing options for an attacker marked by one of ``players``: was he in the marker's view,
    and what happened (targeted, received, dangerous, led to a shot, xThreat)."""
    po = ctx.events[ctx.events.event_type == "passing_option"].copy()
    if not len(po):
        return pd.DataFrame()
    po["frame"] = po.peak_passing_option_frame.fillna(po.frame_start).astype(int).clip(0, ctx.trk.n_frames - 1)
    pose = ctx.pose.set_index(["player_id", "pose_frame"])[["x", "y", "head_yaw", "dir_ball"]]
    rows = []
    for team, g in po.groupby("team_id"):
        defenders = [p for p in players if ctx.trk.team_of.get(p) == ctx.trk.opponent(int(team))]
        if not defenders:
            continue
        idx = [ctx.trk.idx(p) for p in defenders]
        for r in g.itertuples():
            if not ctx.trk.has_player(int(r.player_id)):
                continue
            att = ctx.trk.xy[r.frame, ctx.trk.idx(int(r.player_id))]
            d = np.linalg.norm(ctx.trk.xy[r.frame][idx] - att, axis=1)
            d = np.where(np.isnan(d), np.inf, d)
            k = int(np.argmin(d))
            if d[k] >= cfg.max_distance_m:
                continue
            key = (defenders[k], tracking_to_pose_frame(int(r.frame)))
            if key not in pose.index:
                continue
            pr = pose.loc[key]
            bearing = np.degrees(np.arctan2(att[1] - pr.y, att[0] - pr.x))
            rows.append(dict(match_id=ctx.match_id, player_id=defenders[k], attacker_id=int(r.player_id), event_id=r.event_id,
                             frame=int(r.frame), period=int(r.period), distance_m=float(d[k]),
                             stance_angle_deg=float(angdiff(pr.dir_ball, bearing)) if np.isfinite(pr.dir_ball) else np.nan,
                             in_view=bool(angdiff(pr.head_yaw, bearing) <= cfg.half_angle_deg) if np.isfinite(pr.head_yaw) else None,
                             proxy_in_view=bool(angdiff(pr.dir_ball, bearing) <= cfg.half_angle_deg) if np.isfinite(pr.dir_ball) else None,
                             targeted=bool(r.targeted), received=bool(r.received), dangerous=bool(r.dangerous),
                             lead_to_shot=bool(r.lead_to_shot), xthreat=float(r.xthreat) if np.isfinite(r.xthreat) else np.nan,
                             xpass_completion=float(r.xpass_completion) if np.isfinite(r.xpass_completion) else np.nan))
    return pd.DataFrame(rows)


def retreat_danger(ctx: MatchContext, onsets: pd.DataFrame, horizon_s: float = 5.0) -> pd.DataFrame:
    """E5. What the opponent gets in the ``horizon_s`` after a retreat starts: the ball inside the defender's
    penalty area, and a shot (SkillCorner possession end). Also the share of the retreat with the ball in the defender's view."""
    if not len(onsets):
        return onsets
    pp = ctx.events[ctx.events.event_type == "player_possession"]
    shots = {}
    for r in pp[pp.end_type == "shot"].itertuples():
        shots.setdefault(int(r.team_id), []).append(int(r.frame_end))
    half, width = ctx.meta["pitch_length"] / 2, 20.16
    ball = ctx.trk.ball[:, :2]
    out = onsets.copy()
    box, shot = [], []
    H = int(horizon_s * 10)
    for r in out.itertuples():
        team = int(ctx.trk.team_of[int(r.player_id)])
        direction = ctx.trk.attack_dir.get((ctx.trk.opponent(team), int(r.period)), 0)
        f0 = int(r.frame)
        w = ball[f0 : min(f0 + H, ctx.trk.n_frames)]
        inside = np.isfinite(w[:, 0]) & (w[:, 0] * direction > (half - 16.5)) & (np.abs(w[:, 1]) < width)
        box.append(bool(inside.any()))
        opp_shots = shots.get(ctx.trk.opponent(team), [])
        shot.append(any(f0 <= f <= f0 + H for f in opp_shots))
    out["box_entry_5s"] = box
    out["shot_5s"] = shot

    # A3 during the retreat itself: share of the window where the ball is inside the defender's view
    pose = ctx.pose.set_index(["player_id", "pose_frame"])[["head_yaw", "dir_ball"]]
    shares = []
    for r in out.itertuples():
        pf = np.arange(int(r.pose_frame), int(r.pose_frame) + int(horizon_s * ctx.fps))
        w = pose.reindex(pd.MultiIndex.from_arrays([np.full(len(pf), int(r.player_id)), pf])).dropna()
        shares.append(float((angdiff(w.head_yaw, w.dir_ball) <= 60).mean()) if len(w) >= 10 else np.nan)
    out["ball_sight_share"] = shares
    return out

@dataclass(frozen=True)
class RunConfig:
    max_distance_m: float = 25.0  # the nearest defender this close counts as the one the run attacks
    half_angle_deg: float = 60.0
    baseline_from_s: float = 4.0  # his own in-view share over [-4 s, -1 s] before the run starts
    baseline_to_s: float = 1.0
    step_frames: int = 5  # sample the baseline every 0.2 s


def blindside_runs(ctx: MatchContext, players, cfg: RunConfig = RunConfig()) -> pd.DataFrame:
    """Q2. SkillCorner off-ball runs seen from the defender they attack: was the runner inside his view when the
    run started, how that compares with his own view of the same runner in the seconds before, and what the run produced."""
    obr = ctx.events[ctx.events.event_type == "off_ball_run"]
    if not len(obr):
        return pd.DataFrame()
    pose = ctx.pose.set_index(["player_id", "pose_frame"])[["x", "y", "head_yaw", "dir_ball", "goal_x"]]
    vel = ctx.trk.velocity()
    rows = []
    for team, g in obr.groupby("team_id"):
        defs = [p for p in players if ctx.trk.team_of.get(p) == ctx.trk.opponent(int(team))]
        if not defs:
            continue
        idx = [ctx.trk.idx(p) for p in defs]
        for r in g.itertuples():
            if not ctx.trk.has_player(int(r.player_id)):
                continue
            f0 = int(np.clip(r.frame_start, 0, ctx.trk.n_frames - 1))
            runner = ctx.trk.idx(int(r.player_id))
            run_xy = ctx.trk.xy[f0, runner]
            d = np.linalg.norm(ctx.trk.xy[f0][idx] - run_xy, axis=1)
            d = np.where(np.isnan(d), np.inf, d)
            k = int(np.argmin(d))
            if d[k] >= cfg.max_distance_m:
                continue
            defender = defs[k]
            key = (defender, tracking_to_pose_frame(f0))
            if key not in pose.index:
                continue
            p0 = pose.loc[key]
            if not np.isfinite(p0.head_yaw):
                continue
            bearing = np.degrees(np.arctan2(run_xy[1] - p0.y, run_xy[0] - p0.x))
            # his own baseline: the same runner, the seconds before the run started
            seen, watched = [], []
            for pf in range(tracking_to_pose_frame(f0) - int(cfg.baseline_from_s * ctx.fps),
                            tracking_to_pose_frame(f0) - int(cfg.baseline_to_s * ctx.fps), cfg.step_frames):
                if (defender, pf) not in pose.index:
                    continue
                q = pose.loc[(defender, pf)]
                ft = pose_to_tracking_frame(pf)
                if not np.isfinite(q.head_yaw) or not 0 <= ft < ctx.trk.n_frames:
                    continue
                rxy = ctx.trk.xy[ft, runner]
                if not np.isfinite(rxy[0]):
                    continue
                b = np.degrees(np.arctan2(rxy[1] - q.y, rxy[0] - q.x))
                seen.append(float(angdiff(q.head_yaw, b)) <= cfg.half_angle_deg)
                watched.append(float(angdiff(q.dir_ball, b)) <= cfg.half_angle_deg if np.isfinite(q.dir_ball) else np.nan)
            rows.append(dict(match_id=ctx.match_id, event_id=r.event_id, subtype=r.event_subtype, period=int(r.period), frame=f0,
                             runner_id=int(r.player_id), player_id=defender, distance_m=float(d[k]),
                             in_view=bool(angdiff(p0.head_yaw, bearing) <= cfg.half_angle_deg),
                             proxy_in_view=bool(angdiff(p0.dir_ball, bearing) <= cfg.half_angle_deg) if np.isfinite(p0.dir_ball) else None,
                             angle_off_head=float(angdiff(p0.head_yaw, bearing)),
                             stance_angle_deg=float(angdiff(p0.dir_ball, bearing)) if np.isfinite(p0.dir_ball) else np.nan,
                             runner_depth_m=float(np.sign(p0.goal_x) * (run_xy[0] - p0.x)) if np.isfinite(p0.goal_x) else np.nan,
                             baseline_in_view=float(np.mean(seen)) if seen else np.nan, baseline_frames=len(seen),
                             runner_speed=float(np.linalg.norm(vel[f0, runner])),
                             targeted=bool(r.targeted == True), received=bool(r.received == True),  # noqa: E712
                             dangerous=bool(r.dangerous == True), lead_to_shot=bool(r.lead_to_shot == True),  # noqa: E712
                             xthreat=float(r.xthreat) if np.isfinite(r.xthreat) else np.nan,
                             line_gain=float(r.delta_to_last_defensive_line_gain) if np.isfinite(r.delta_to_last_defensive_line_gain) else np.nan))
    return pd.DataFrame(rows)

@dataclass(frozen=True)
class SetPlayConfig:
    view_half_deg: float = 60.0
    check_deg: float = 60.0  # head this far off the ball ...
    neck_deg: float = 25.0  # ... with the neck turned against the shoulders
    min_check_frames: int = 3  # 0.12 s at 25 fps: a glance, shorter than an open-play scan
    near_box_m: float = 25.0  # of his own goal


def set_play_frames(ctx: MatchContext, players, cfg: SetPlayConfig = SetPlayConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Defending set plays: does he watch the ball, and how often does he glance away to find his man?

    Body pose is the only way to see this: tracking puts every defender in the box and says nothing about where
    they look. Returns (per-frame rows, one row per defender per set play)."""
    ph = load_phases_of_play(ctx.match_id)
    sp = ph[ph.team_out_of_possession_phase_type == "defending_set_play"]
    if not len(sp):
        return pd.DataFrame(), pd.DataFrame()
    pose = ctx.pose
    half = ctx.meta["pitch_length"] / 2
    rows, per_play = [], []
    for play_no, r in enumerate(sp.itertuples(), start=1):
        a, b = int(r.frame_start), min(int(r.frame_end), ctx.trk.n_frames - 1)
        team = ctx.trk.opponent(int(r.team_in_possession_id))
        g = pose[(pose.frame >= a) & (pose.frame <= b) & (pose.team_id == team) & pose.player_id.isin(players)].copy()
        g = g[g.head_yaw.notna() & (np.hypot(g.goal_x - g.x, g.y) < cfg.near_box_m)]
        if not len(g):
            continue
        g["off_ball"] = angdiff(g.head_yaw, g.dir_ball)
        g["neck"] = angdiff(g.head_yaw, g.shoulder_yaw)
        g["watching_ball"] = g.off_ball <= cfg.view_half_deg
        g["glance"] = (g.off_ball > cfg.check_deg) & (g.neck > cfg.neck_deg)
        g["play_no"] = play_no
        for pid, gp in g.groupby("player_id"):
            gp = gp.sort_values("pose_frame")
            starts, lengths, vals = _rle(gp.glance.to_numpy())
            checks = sum(1 for st, ln, vl in zip(starts, lengths, vals) if vl and ln >= cfg.min_check_frames)
            per_play.append(dict(match_id=ctx.match_id, play_no=play_no, period=int(r.period), player_id=int(pid),
                                 frames=len(gp), seconds=len(gp) / ctx.fps, ball_watch_share=float(gp.watching_ball.mean()),
                                 checks=checks, checks_per_min=checks / (len(gp) / ctx.fps / 60),
                                 median_stance=float(gp.stance_ratio.median()),
                                 lead_to_shot=bool(getattr(r, "team_possession_lead_to_shot", False) == True)))  # noqa: E712
        rows.append(g[["match_id", "play_no", "player_id", "pose_frame", "frame", "period", "off_ball", "neck",
                       "watching_ball", "glance", "stance_ratio", "x", "y"]] if "match_id" in g else g.assign(match_id=ctx.match_id))
    frames = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(frames) and "match_id" not in frames:
        frames["match_id"] = ctx.match_id
    return frames, pd.DataFrame(per_play)



@dataclass(frozen=True)
class LaneConfig:
    corridor_m: float = 2.0  # how close to the ball-to-receiver line counts as standing in it
    min_lane_m: float = 6.0
    edge: float = 0.1  # ignore defenders sitting on the carrier or on the receiver
    shoulder_width_m: float = 0.45  # a body seen from the front
    body_depth_m: float = 0.25  # the same body seen edge-on


def lane_coverage(ctx: MatchContext, players, cfg: LaneConfig = LaneConfig()) -> pd.DataFrame:
    """Q31 (cover shadow). For every SkillCorner passing option, the defenders standing in that passing lane and how
    much of it their body actually blocks.

    Standing in the lane is geometry, which tracking already has. How wide the body is across the lane is not:
    square to the lane a defender screens ~45 cm, edge-on ~25 cm. Rows are defender x passing option."""
    po = ctx.events[ctx.events.event_type == "passing_option"].copy()
    if not len(po):
        return pd.DataFrame()
    po["frame"] = po.peak_passing_option_frame.fillna(po.frame_start).astype(int).clip(0, ctx.trk.n_frames - 1)
    pose = ctx.pose.set_index(["player_id", "pose_frame"])[["x", "y", "shoulder_yaw", "head_yaw", "hip_yaw"]]
    rows = []
    for team, g in po.groupby("team_id"):
        defs = [p for p in players if ctx.trk.team_of.get(p) == ctx.trk.opponent(int(team))]
        if not defs:
            continue
        idx = [ctx.trk.idx(p) for p in defs]
        for r in g.itertuples():
            if not (ctx.trk.has_player(int(r.player_id)) and ctx.trk.has_player(int(r.player_in_possession_id))):
                continue
            f = int(r.frame)
            a = ctx.trk.xy[f, ctx.trk.idx(int(r.player_in_possession_id))]  # carrier
            b = ctx.trk.xy[f, ctx.trk.idx(int(r.player_id))]  # option
            lane = b - a
            length = float(np.linalg.norm(lane))
            if not np.isfinite(length) or length < cfg.min_lane_m:
                continue
            unit = lane / length
            rel = ctx.trk.xy[f][idx] - a
            t = rel @ unit
            perp = np.abs(rel[:, 0] * unit[1] - rel[:, 1] * unit[0])
            inside = (perp < cfg.corridor_m) & (t > cfg.edge * length) & (t < (1 - cfg.edge) * length)
            for k in np.flatnonzero(inside & np.isfinite(perp)):
                defender = defs[k]
                key = (defender, tracking_to_pose_frame(f))
                if key not in pose.index:
                    continue
                q = pose.loc[key]
                lane_dir = np.degrees(np.arctan2(unit[1], unit[0]))
                theta = np.nan if not np.isfinite(q.shoulder_yaw) else float(angdiff(q.shoulder_yaw, lane_dir))
                width = np.nan if not np.isfinite(theta) else float(
                    cfg.body_depth_m * abs(np.cos(np.radians(theta))) + cfg.shoulder_width_m * abs(np.sin(np.radians(theta))))
                rows.append(dict(match_id=ctx.match_id, event_id=r.event_id, frame=f, period=int(r.period), player_id=defender,
                                 position=ctx.trk.position_of.get(defender),
                                 carrier_id=int(r.player_in_possession_id), option_id=int(r.player_id), lane_m=length,
                                 along_lane_m=float(t[k]), perp_m=float(perp[k]), body_to_lane_deg=theta, blocked_width_m=width,
                                 head_to_lane_deg=np.nan if not np.isfinite(q.head_yaw) else float(angdiff(q.head_yaw, lane_dir)),
                                 targeted=bool(r.targeted == True), received=bool(r.received == True),  # noqa: E712
                                 dangerous=bool(r.dangerous == True), xthreat=float(r.xthreat) if np.isfinite(r.xthreat) else np.nan,
                                 xpass_completion=float(r.xpass_completion) if np.isfinite(r.xpass_completion) else np.nan))
    return pd.DataFrame(rows)
