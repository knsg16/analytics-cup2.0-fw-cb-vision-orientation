"""Things a forward does at one instant: a cut next to a centre-back, and a run in behind.

The run in behind is the unit of the profile: where it started (central, on the last line), whether the
centre-back could see him, how he got out of view (standing there, or a cut that wrong-footed the
centre-back), and whether it broke the last line - by a pass he received, or by an option nobody played.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cbattack import score
from cbattack.frames import pass_lanes
from cbpose.context import MatchContext
from cbpose.tracking import FPS

CUT_RADIUS = 8.0  # m: a cut only counts this close to the centre-back
CUT_LAG = 6  # tracking frames (0.6 s) over which the change of velocity is taken
CUT_DV = 2.0  # m/s: minimum change of velocity (a start or a change of direction)
CUT_SPEED = 2.5  # m/s: minimum speed after the change
CUT_GAP = 15  # tracking frames: cuts closer than this are one cut
CHARGE_SPEED = 1.5  # m/s towards the centre-back before the cut: "he ran at him"
CHARGE_RADIUS = 6.0  # m: ... from close range
SET_SPEED = 1.5  # m/s: below this the centre-back is planted
FOLLOW_SPEED = 2.0  # m/s in the forward's new direction: the centre-back has reacted
MAX_DELAY = 20  # tracking frames (2 s): reaction delays are capped here
LANE_WINDOW = 10  # tracking frames (1 s) after the onset in which a realistic pass to him must exist


def reaction_delay(cb_v: np.ndarray, direction_deg: float) -> float:
    """Seconds until the centre-back moves at ``FOLLOW_SPEED`` in the forward's new direction (capped at 2 s).

    ``cb_v`` is his velocity from the onset on, one row per tracking frame.
    """
    u = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))])
    along = cb_v[:MAX_DELAY + 1] @ u
    hit = np.flatnonzero(along >= FOLLOW_SPEED)
    return float(hit[0] / FPS) if len(hit) else MAX_DELAY / FPS


def cuts(ctx: MatchContext, fr: pd.DataFrame) -> pd.DataFrame:
    """Starts and changes of direction of a forward within ``CUT_RADIUS`` of his centre-back.

    At the onset: was he running at the centre-back (``charge``), was the centre-back planted (``cb_set``),
    square to him or half-turned (``hip_off_fw``), and does the new direction go against his hips and his
    movement (``wrong``)? Afterwards: ``cb_delay`` (s until the centre-back follows) and ``separation_1s``
    (m further from him one second later). ``first_step`` is the forward's speed 0.6 s after the onset.
    ``lane``: SkillCorner rates him a strong passing option at some point in the second after the onset.
    """
    trk, vel, lanes = ctx.trk, ctx.trk.velocity(), pass_lanes(ctx)
    rows = []
    for fw, g in fr[fr.pair_dist <= CUT_RADIUS].groupby("fw_id"):
        fi, lane = trk.idx(fw), lanes.get(int(fw))
        f = g.frame.to_numpy()
        f1 = np.clip(f + CUT_LAG, 0, trk.n_frames - 1)
        v0, v1 = vel[f, fi], vel[f1, fi]
        hit = (np.hypot(*(v1 - v0).T) >= CUT_DV) & (np.hypot(*v1.T) >= CUT_SPEED)
        last = -10**9
        for i in np.flatnonzero(hit):
            fresh = f[i] - last > CUT_GAP
            last = f[i]
            if not fresh:
                continue
            r = g.iloc[i]
            ci = trk.idx(int(r.cb_id))
            new_dir = float(score.heading(v1[i]))
            cb_v = np.array([r.cb_vx, r.cb_vy])
            f2 = min(f[i] + FPS, trk.n_frames - 1)
            rows.append(dict(
                match_id=ctx.match_id, frame=int(f[i]), period=int(r.period), team_id=int(r.team_id), fw_id=int(fw), cb_id=int(r.cb_id),
                pair_dist=float(r.pair_dist), first_step=float(np.hypot(*v1[i])), speed_before=float(np.hypot(*v0[i])),
                charge=bool(r.toward_cb >= CHARGE_SPEED and r.pair_dist <= CHARGE_RADIUS),
                cb_speed=float(r.cb_speed), cb_set=bool(r.cb_speed < SET_SPEED), hip_off_fw=r.hip_off_fw,
                turn_needed=float(score.turn_needed(r.cb_hip, v1[i])), wrong=float(score.wrong_foot(r.cb_hip, cb_v, v1[i])),
                out_view=r.out_view, offside=bool(r.offside), stay=bool(r.stay),
                fw_detected=bool(r.fw_detected), cb_detected=bool(r.cb_detected),
                lane=bool(lane is not None and not np.isnan(lane[f[i]:f[i] + LANE_WINDOW + 1]).all()),
                cb_delay=reaction_delay(vel[f[i]:f[i] + MAX_DELAY + 1, ci], new_dir),
                separation_1s=float(np.hypot(*(trk.xy[f2, fi] - trk.xy[f2, ci])) - r.pair_dist),
            ))
    return pd.DataFrame(rows)


RUN_SPEED = 3.5  # m/s towards goal (12.6 km/h): he is running in behind
RUN_DEPTH = 6.0  # m in front of the offside line at most while he runs
RUN_MIN_FRAMES = 3  # rows of the frame table (0.6 s)
RUN_MIN_GAIN = 3.0  # m gained towards goal
RUN_REACH = 2.0  # m: he must get at least this close to the offside line
RUN_GAP = 10  # tracking frames: spells closer than this are one run
SETUP_FRAMES = 20  # tracking frames (2 s) before the run in which the set-up is read
STOOD_SHARE = 0.6  # share of the set-up he was already out of view: "he stood in the back"
CUT_BEFORE = 15  # tracking frames: a cut this shortly before the run is how he got away
RETRY_FRAMES = 600  # tracking frames (60 s): another run this soon counts as "going again"
GO_FRAMES = 6  # tracking frames after the start at which the direction of the run is read
GAIN_FRAMES = 15  # tracking frames (1.5 s) over which the ground gained on the centre-back is taken
LOOKED_AWAY_FRAMES = 10  # tracking frames (1 s): he had the forward in view this shortly before the run


def _spells(frame: np.ndarray, flag: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) row positions of the runs of consecutive frames where ``flag`` holds, merged over short gaps."""
    out: list[tuple[int, int]] = []
    start = None
    for i in range(len(frame)):
        if flag[i] and start is None:
            start = i
        last_of_spell = start is not None and (i + 1 == len(frame) or not flag[i + 1] or frame[i + 1] - frame[i] != 2)
        if last_of_spell:
            if out and frame[start] - frame[out[-1][1]] <= RUN_GAP:
                out[-1] = (out[-1][0], i)
            else:
                out.append((start, i))
            start = None
    return out


def line_break_outcome(options: pd.DataFrame, first: int, last: int) -> tuple[str, bool]:
    """Outcome of one run from the forward's passing options overlapping [first, last] (tracking frames).

    "A" a pass that breaks the last line reached him; "B" breaking the last line was on (SkillCorner rates him
    a line-breaking option) but the pass did not come or did not arrive; "C" neither. Second value: was he passed to.
    """
    o = options[(options.frame_start <= last) & (options.frame_end >= first)]
    passed = bool(o.targeted.eq(True).any())
    o = o[o.last_line_break.eq(True)]
    if not len(o):
        return "C", passed
    return ("A" if bool((o.targeted.eq(True) & o.received.eq(True)).any()) else "B"), passed


def attempts(ctx: MatchContext, fr: pd.DataFrame, cut_table: pd.DataFrame) -> pd.DataFrame:
    """Runs in behind found in tracking: goalward at speed, close to or beyond the offside line, in the opponent half.

    Pose readings of the centre-back at the start: ``cb_turn`` (deg his hips must turn to follow the run),
    ``cb_must_turn`` (more than 90 deg: the one reading that survives when the directions are estimated from tracking),
    ``cb_hip_off_ball`` and ``cb_head_off_ball`` (deg from his hips / head to the ball), ``cb_caught`` (his body
    is committed to the ball, see ``score.caught``) and ``as_looked_away`` (the forward was in his view at most
    1 s before and is not any more). What he then does, from tracking: ``gain_on_cb`` (m the forward gains on him
    towards goal in 1.5 s) and ``cb_delay`` (s until he moves in the direction of the run).
    """
    trk, vel = ctx.trk, ctx.trk.velocity()
    ev = ctx.events
    po = ev[ev.event_type == "passing_option"]
    options = {int(pid): g for pid, g in po.groupby("player_id")}
    empty = po.iloc[:0]
    sc = ev[(ev.event_type == "off_ball_run") & ((ev.event_subtype == "behind") | ev.intended_run_behind.eq(True))]
    sc_runs = {int(pid): g[["frame_start", "frame_end"]].to_numpy() for pid, g in sc.groupby("player_id")}
    good_cut = cut_table[cut_table.cb_set | (cut_table.wrong == 1)] if len(cut_table) else cut_table
    cut_at = {int(pid): np.sort(g.frame.to_numpy()) for pid, g in good_cut.groupby("fw_id")} if len(good_cut) else {}
    rows = []
    for fw, g in fr.groupby("fw_id"):
        g = g.reset_index(drop=True)
        frame = g.frame.to_numpy()
        flag = ((g.fw_vx_att >= RUN_SPEED) & (g.depth <= RUN_DEPTH) & (g.fw_x_att > 0)).to_numpy()
        for a, b in _spells(frame, flag):
            run = g.iloc[a:b + 1]
            if b - a + 1 < RUN_MIN_FRAMES or run.fw_x_att.iloc[-1] - run.fw_x_att.iloc[0] < RUN_MIN_GAIN or run.depth.min() > RUN_REACH:
                continue
            r = g.iloc[a]
            f0, f1 = int(frame[a]), int(frame[b])
            setup = g[(g.frame >= f0 - SETUP_FRAMES) & (g.frame < f0)]
            out_before = float(setup.out_view.mean()) if len(setup) else np.nan
            cuts_before = cut_at.get(int(fw), np.array([]))
            via_cut = bool(((cuts_before >= f0 - CUT_BEFORE) & (cuts_before <= f0)).any())
            outcome, passed = line_break_outcome(options.get(int(fw), empty), f0 - 5, f1 + 10)
            lanes = options.get(int(fw), empty)
            fi, ci, att = trk.idx(int(fw)), trk.idx(int(r.cb_id)), trk.attack_dir[(int(r.team_id), int(r.period))]
            run_v = vel[min(f0 + GO_FRAMES, trk.n_frames - 1), fi]
            f2 = min(f0 + GAIN_FRAMES, trk.n_frames - 1)
            lead = att * (trk.xy[[f0, f2], fi, 0] - trk.xy[[f0, f2], ci, 0])
            turn = float(score.turn_needed(r.cb_hip, run_v))
            hip_off_ball = float(score.view_offset(r.cb_hip, trk.xy[f0, ci], trk.ball[f0, :2]))
            seen_before = setup[(setup.cb_id == r.cb_id) & (setup.out_view == 0) & (setup.frame >= f0 - LOOKED_AWAY_FRAMES)]
            rows.append(dict(
                match_id=ctx.match_id, frame=f0, frame_end=f1, period=int(r.period), team_id=int(r.team_id), fw_id=int(fw), cb_id=int(r.cb_id),
                pair_dist=float(r.pair_dist), near=bool(r.near), central_line=bool(r.stay), fw_y=float(r.fw_y), depth=float(r.depth),
                out_view=r.out_view, out_view_no_pose=r.out_view_no_pose, view_off_fw=r.view_off_fw, out_share_before=out_before,
                how=("cut" if via_cut else "stood" if out_before >= STOOD_SHARE else "moved") if r.out_view == 1 else "seen" if r.out_view == 0 else "unknown",
                offside_start=bool(r.offside), offside_during=bool(run.offside.any()),
                top_speed=float(run.fw_speed.max()), gain=float(run.fw_x_att.iloc[-1] - run.fw_x_att.iloc[0]),
                option=bool(((lanes.frame_start <= f1 + 10) & (lanes.frame_end >= f0 - 5)).any()), outcome=outcome, passed=passed,
                skillcorner_run=bool(any(s <= f1 and e >= f0 for s, e in sc_runs.get(int(fw), []))),
                fw_detected=bool(r.fw_detected), cb_detected=bool(r.cb_detected),
                cb_turn=turn, cb_must_turn=np.nan if np.isnan(turn) else float(turn > score.TURN_NEEDED_DEG), cb_hip_off_ball=hip_off_ball, cb_head_off_ball=float(r.view_off_ball),
                cb_caught=float(score.caught(turn, hip_off_ball, r.view_off_ball)),
                as_looked_away=np.nan if pd.isna(r.out_view) else float(r.out_view == 1 and len(seen_before) > 0),
                gain_on_cb=float(lead[1] - lead[0]), cb_delay=reaction_delay(vel[f0:f0 + MAX_DELAY + 1, ci], float(score.heading(run_v))),
            ))
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["fw_id", "frame"], ignore_index=True)
        nxt = out.groupby(["fw_id", "period"]).frame.shift(-1) - out.frame_end
        out["again_within_60s"] = nxt.le(RETRY_FRAMES)
    return out
