"""Every attacking instant, not only passes: one row per forward per frame while his team has the ball
in the opponent half (5 fps, the frames where tracking and pose coincide exactly).

Each row pairs the forward with the nearest opposing centre-back and says where he stands (central, on the
last line, offside), whether that centre-back can see him (120 deg view from the head), and how both move.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from cbattack import score
from cbpose.context import MatchContext
from cbpose.data import REPO_ROOT, load_dynamic_events, load_match_meta
from cbpose.tracking import load_match_tracking
from cbpose.tracking import ATTACKER_POSITIONS, CB_POSITIONS

STEP = 2  # tracking frames between rows; even tracking frames are pose frames without interpolation
PAIR_RADIUS = 10.0  # m: closer than this, the forward and the centre-back are "a pair"
WATCH_RADIUS = 15.0  # m: centre-backs this close could be watching him


# Head and hip direction estimated from tracking alone (the ``orient`` package), one parquet per match with
# frame, player_id, detected, head_yaw, hip_yaw. Used for the matches without body pose.
ORIENT_DIR = Path(os.environ.get("ORIENT_PRED_DIR", REPO_ROOT / "outputs" / "orient" / "predictions"))


def estimated_context(match_id: int) -> MatchContext:
    """A match without body pose: tracking and events only. ``yaw_arrays`` then reads the estimated directions."""
    ev, meta = load_dynamic_events(match_id), load_match_meta(match_id)
    names = {pl["id"]: pl["short_name"] for pl in meta["players"]}
    return MatchContext(match_id=match_id, trk=load_match_tracking(match_id, events=ev), events=ev, meta=meta, names=names,
                        frames=None, pose=None, every=1)


@lru_cache(maxsize=1)
def _estimates(match_id: int) -> pd.DataFrame:
    path = ORIENT_DIR / f"{match_id}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no estimated orientation for match {match_id}: {path} (set ORIENT_PRED_DIR)")
    d = pd.read_parquet(path, columns=["frame", "player_id", "detected", "head_yaw", "hip_yaw"])
    return d[d.detected]  # the estimator was trained on players the camera really saw


def _estimated_yaws(ctx: MatchContext, ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = ctx.trk.n_frames
    view, hip = (np.full((n, len(ids)), np.nan) for _ in range(2))
    d = _estimates(int(ctx.match_id))
    col = {pid: j for j, pid in enumerate(ids)}
    d = d[d.player_id.isin(ids) & (d.frame < n)]
    f, c = d.frame.to_numpy(), d.player_id.map(col).to_numpy()
    view[f, c], hip[f, c] = d.head_yaw.to_numpy(dtype=float), d.hip_yaw.to_numpy(dtype=float)
    return view, hip, hip.copy()


def yaw_arrays(ctx: MatchContext, ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(view yaw, hip yaw, body yaw), each (n tracking frames, len(ids)), NaN where pose is missing.

    View = head, or shoulders when the head is not usable. Body = shoulders, or hips.
    A context without pose (``estimated_context``) gives the directions estimated from tracking instead.
    """
    if ctx.pose is None:
        return _estimated_yaws(ctx, ids)
    n = ctx.trk.n_frames
    view, hip, body = (np.full((n, len(ids)), np.nan) for _ in range(3))
    p = ctx.pose[ctx.pose.player_id.isin(ids) & (ctx.pose.pose_frame % 5 == 0)]
    col = {pid: j for j, pid in enumerate(ids)}
    for pid, g in p.groupby("player_id"):
        f = g.pose_frame.to_numpy() * 2 // 5
        ok = f < n
        head, sh, hp = (g[c].to_numpy(dtype=float) for c in ("head_yaw", "shoulder_yaw", "hip_yaw"))
        view[f[ok], col[pid]] = np.where(np.isnan(head), sh, head)[ok]
        hip[f[ok], col[pid]] = hp[ok]
        body[f[ok], col[pid]] = np.where(np.isnan(sh), hp, sh)[ok]
    return view, hip, body


def pass_lanes(ctx: MatchContext) -> dict[int, np.ndarray]:
    """Per player, per tracking frame: SkillCorner's pass completion chance while it rates him a strong passing option, else NaN.

    A value means a pass to him was realistic at that instant (receiver model score above 0.6), whether or not it was played.
    """
    po = ctx.events[ctx.events.event_type == "passing_option"]
    n, out = ctx.trk.n_frames, {}
    for e in po.itertuples():
        arr = out.setdefault(int(e.player_id), np.full(n, np.nan))
        a, b = max(int(e.frame_start), 0), min(int(e.frame_end), n - 1) + 1
        chance = e.xpass_completion if pd.notna(e.xpass_completion) else 0.0
        arr[a:b] = np.fmax(arr[a:b], chance)
    return out


def attacking_frames(trk, team: int) -> tuple[np.ndarray, np.ndarray]:
    """Attacking direction per frame, and the sampled frames where ``team`` has the ball in the opponent half."""
    att_by_period = np.array([0] + [trk.attack_dir.get((team, p), 0) for p in (1, 2)])
    att_all = att_by_period[np.clip(trk.period, 0, 2)]
    F = np.flatnonzero((trk.possession_team == team) & (att_all != 0) & (np.arange(trk.n_frames) % STEP == 0)
                       & (att_all * trk.ball[:, 0] > 0))
    return att_all, F


def defending_frames(ctx: MatchContext) -> pd.DataFrame:
    """Per centre-back: the sampled frames he spent on the pitch while the opponent had the ball in his half."""
    trk, rows = ctx.trk, []
    for team in (trk.home_team_id, trk.away_team_id):
        _, F = attacking_frames(trk, team)
        for cb in trk.players(team_id=trk.opponent(team), positions=CB_POSITIONS):
            on = int((~np.isnan(trk.xy[F, trk.idx(cb), 0])).sum())
            if on:
                rows.append(dict(match_id=ctx.match_id, cb_id=cb, position=trk.position_of.get(cb), frames=on))
    return pd.DataFrame(rows, columns=["match_id", "cb_id", "position", "frames"])


def match_frames(ctx: MatchContext) -> pd.DataFrame:
    trk, vel = ctx.trk, ctx.trk.velocity()
    n, half_length = trk.n_frames, ctx.meta["pitch_length"] / 2
    lanes = pass_lanes(ctx)
    out = []
    for team in (trk.home_team_id, trk.away_team_id):
        opp = trk.opponent(team)
        att_all, F = attacking_frames(trk, team)
        cb_ids = trk.players(team_id=opp, positions=CB_POSITIONS)
        if not len(F) or not cb_ids:
            continue
        a = att_all[F].astype(float)
        ball = trk.ball[F, :2]
        line = score.offside_line(trk.xy[F][:, [trk.idx(p) for p in trk.players(team_id=opp)], 0] * a[:, None])
        ci = np.array([trk.idx(c) for c in cb_ids])
        cb_xy_all = trk.xy[F][:, ci]
        view_all, hip_all, _ = yaw_arrays(ctx, cb_ids)
        outfield = [p for p in trk.players(team_id=opp) if trk.position_of.get(p) != "GK"]
        out_xy = trk.xy[F][:, [trk.idx(p) for p in outfield]]
        out_x = np.where(np.isnan(out_xy[..., 0]), -np.inf, out_xy[..., 0] * a[:, None])
        cb_col = np.array([outfield.index(c) for c in cb_ids])
        fws = trk.players(team_id=team, positions=ATTACKER_POSITIONS)
        fw_view_all = yaw_arrays(ctx, fws)[0]
        rows = np.arange(len(F))
        for j, fw in enumerate(fws):
            fi = trk.idx(fw)
            xy = trk.xy[F, fi]
            d = np.hypot(cb_xy_all[..., 0] - xy[:, None, 0], cb_xy_all[..., 1] - xy[:, None, 1])
            d = np.where(np.isnan(d), np.inf, d)
            k = d.argmin(axis=1)
            ok = np.isfinite(d[rows, k])
            cb_xy, cb_view, cb_hip = cb_xy_all[rows, k], view_all[F][rows, k], hip_all[F][rows, k]
            fw_v, cb_v = vel[F, fi], vel[F, ci[k]]
            fw_x = a * xy[:, 0]
            # every centre-back close enough to watch him: does any of them have him in view?
            sees = (score.view_offset(view_all[F], cb_xy_all, xy[:, None]) <= score.VIEW_HALF_DEG) & (d <= WATCH_RADIUS)
            watched = (~np.isnan(view_all[F]) & (d <= WATCH_RADIUS)).any(axis=1)
            # how far this centre-back sits behind every other outfield defender (he plays the forward onside)
            others = out_x.copy()
            others[rows, cb_col[k]] = -np.inf
            cb_behind = a * cb_xy[:, 0] - others.max(axis=1)
            to_cb = cb_xy - xy
            to_cb = to_cb / np.maximum(np.hypot(*to_cb.T), 1e-9)[:, None]
            space = np.hypot(out_xy[..., 0] - xy[:, None, 0], out_xy[..., 1] - xy[:, None, 1])
            fw_off_ball = score.view_offset(fw_view_all[F, j], xy, ball)
            off_fw, off_ball = score.view_offset(cb_view, cb_xy, xy), score.view_offset(cb_view, cb_xy, ball)
            df = pd.DataFrame(dict(
                match_id=ctx.match_id, frame=F, period=trk.period[F], team_id=team, fw_id=fw, cb_id=np.array(cb_ids)[k],
                pair_dist=d[rows, k], fw_x_att=fw_x, fw_y=xy[:, 1], ball_x_att=a * ball[:, 0],
                ball_dist=np.hypot(*(ball - xy).T), fw_goal_dist=np.hypot(half_length - fw_x, xy[:, 1]),
                line_x=line, depth=line - fw_x, offside=score.offside(fw_x, line, a * ball[:, 0]),
                stay=score.stay(xy[:, 1], line - fw_x),
                view_off_fw=off_fw, view_off_ball=off_ball,
                split=np.abs(score.wrap(score.bearing(cb_xy, xy) - score.bearing(cb_xy, ball))),
                out_view=score.out_of_view(cb_view, cb_xy, xy),
                # what tracking alone would say, assuming the centre-back looks at the ball
                out_view_no_pose=score.out_of_view(score.bearing(cb_xy, ball), cb_xy, xy),
                glance=score.glance(off_fw, off_ball),
                xpass=lanes.get(int(fw), np.full(n, np.nan))[F],
                seen_by_any=np.where(watched, sees.any(axis=1), np.nan), cb_behind=cb_behind,
                hip_off_fw=score.view_offset(cb_hip, cb_xy, xy), toward_cb=(fw_v * to_cb).sum(axis=1),
                space=np.nanmin(np.where(np.isnan(space), np.inf, space), axis=1),
                fw_off_ball=fw_off_ball, fw_scan=np.where(np.isnan(fw_off_ball), np.nan, fw_off_ball > score.VIEW_HALF_DEG),
                fw_vx_att=a * fw_v[:, 0], cb_hip=cb_hip, fw_vx=fw_v[:, 0], fw_vy=fw_v[:, 1], cb_vx=cb_v[:, 0], cb_vy=cb_v[:, 1],
                fw_speed=np.hypot(*fw_v.T), cb_speed=np.hypot(*cb_v.T),
                fw_detected=trk.detected[F, fi], cb_detected=trk.detected[F, ci[k]],
            ))
            out.append(df[ok])
    fr = pd.concat(out, ignore_index=True)
    fr["near"] = fr.pair_dist <= PAIR_RADIUS
    fr["back"] = np.where(fr.out_view.isna(), np.nan, (fr.out_view == 1) & ~fr.offside)
    fr["back_no_pose"] = ((fr.out_view_no_pose == 1) & ~fr.offside).astype(float)
    fr["lane"] = fr.xpass.notna()
    fr["back_open"] = np.where(fr.back.isna(), np.nan, (fr.back == 1) & fr.lane)
    return fr.sort_values(["fw_id", "frame"], ignore_index=True)


def onsets(fr: pd.DataFrame, flag: pd.Series, same_cb: bool = True) -> pd.Series:
    """True on the first frame of each spell of ``flag`` (same forward, consecutive frames, same centre-back if asked)."""
    prev_same = (fr.fw_id == fr.fw_id.shift()) & (fr.frame - fr.frame.shift() == STEP)
    if same_cb:
        prev_same &= fr.cb_id == fr.cb_id.shift()
    flag = flag.fillna(False).astype(bool)
    return flag & ~(prev_same & flag.shift(fill_value=False))


def new_glances(fr: pd.DataFrame) -> pd.Series:
    """True on the first frame of each glance of the centre-back at the forward."""
    return onsets(fr, fr.glance)
