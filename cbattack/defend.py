"""The same runs in behind, read from the centre-back: was his back taken, and did he stop the danger himself?

    python -m cbattack.defend              # after python -m cbattack --estimated -> outputs/attack20/
    python -m cbattack.defend --dir attack # the two pose matches

Every run next to a centre-back (he is the nearest one, within 10 m) gets two readings.

Body pose:    ``back``      the run started outside his 120 deg field of view
SkillCorner:  ``dangerous`` the run is recorded as a run in behind and rated dangerous (xThreat of 2% or more)
              ``played``    a pass was played to the runner
              ``prevented`` the centre-back himself stopped it: he took the pass meant for the runner, or the
                            runner received it and the centre-back's engagement won the ball, disrupted him,
                            or stopped / reduced the danger

How he stopped it (``how``), from tracking and the engagement events:

``speed``     the forward got ahead of him, he ran at 20 km/h or more and took the pass
``alongside`` the forward never got ahead of him, and he took the pass
``position``  the forward got ahead, he did not run fast: he stood in the passing lane
``duel``      the forward received the ball and he won it or stopped the danger

Written next to the runs: defend_runs.parquet, defend_two_axis.csv, defend_how.csv, defend_by_centre_back.csv.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from cbattack.profile import FRAME_S, MIN_ATTACK_MIN
from cbpose.data import REPO_ROOT, load_dynamic_events, load_match_meta
from cbpose.tracking import load_match_tracking

AHEAD_M = 0.5  # m gained on the centre-back in 1.5 s: the forward got ahead of him
FAST_MS = 20 / 3.6  # m/s: the centre-back ran fast (SkillCorner's high-speed running starts at 20 km/h)
AFTER_FRAMES = 60  # tracking frames (6 s) after the run in which his engagement or the next possession counts
SPEED_FRAMES = 30  # tracking frames after the run over which his top speed is taken
STOPPED = ("direct_regain", "direct_disruption", "indirect_regain", "indirect_disruption")
HOW = ("speed", "alongside", "position", "duel")


def how_prevented(received, ahead, fast):
    """How the centre-back stopped a run he prevented (see the module docstring)."""
    received, ahead, fast = (np.asarray(v, dtype=bool) for v in (received, ahead, fast))
    return np.where(received, "duel", np.where(~ahead, "alongside", np.where(fast, "speed", "position")))


def read_match(match_id: int, runs: pd.DataFrame) -> pd.DataFrame:
    """SkillCorner's record of each run of one match, and the centre-back's top speed while it lasts."""
    ev = load_dynamic_events(match_id)
    behind = ev[(ev.event_type == "off_ball_run") & (ev.event_subtype == "behind")]
    engage = ev[ev.event_type == "on_ball_engagement"]
    poss = ev[ev.event_type == "player_possession"].sort_values("frame_start")
    trk = load_match_tracking(match_id)
    vel = trk.velocity()
    rows = []
    for x in runs.itertuples():
        f0, f1, fw, cb = int(x.frame), int(x.frame_end), int(x.fw_id), int(x.cb_id)
        s = behind[(behind.player_id == fw) & (behind.frame_start <= f1) & (behind.frame_end >= f0)]
        targeted, received = bool(s.targeted.eq(True).any()), bool(s.received.eq(True).any())
        e = engage[(engage.player_id == cb) & (engage.player_in_possession_id == fw) & engage.frame_start.between(f0, f1 + AFTER_FRAMES)]
        won = bool((e.stop_possession_danger.eq(True) | e.reduce_possession_danger.eq(True) | e.end_type.isin(STOPPED)).any())
        end = s.frame_end.max() if len(s) else f1
        nxt = poss[(poss.frame_start > end) & (poss.frame_start <= end + AFTER_FRAMES)].head(1)
        took_pass = bool(targeted and not received and len(nxt) and int(nxt.player_id.iloc[0]) == cb)
        v = vel[f0:min(f1 + SPEED_FRAMES, trk.n_frames), trk.idx(cb)]
        rows.append(dict(
            recorded=len(s) > 0, dangerous=bool(s.dangerous.eq(True).any()), played=targeted or received, received=received,
            shot=bool(s.lead_to_shot.eq(True).any()), goal=bool(s.lead_to_goal.eq(True).any()),
            prevented=took_pass or (received and won), cb_top_speed=float(np.nanmax(np.hypot(v[:, 0], v[:, 1]))) if len(v) else np.nan))
    return pd.DataFrame(rows, index=runs.index)


def readings(runs: pd.DataFrame) -> pd.DataFrame:
    """Runs next to a centre-back with both readings and, where he prevented the danger, how."""
    r = runs[runs.near].copy()
    r = r.join(pd.concat([read_match(int(m), g) for m, g in r.groupby("match_id")]))
    r["back"] = np.where(r.out_view.isna(), np.nan, r.out_view == 1)
    r["ahead"] = r.gain_on_cb > AHEAD_M
    r["fast"] = r.cb_top_speed >= FAST_MS
    r["how"] = np.where(r.prevented, how_prevented(r.received, r.ahead, r.fast), None)
    return r


def two_axis(r: pd.DataFrame) -> pd.DataFrame:
    """Dangerous runs: what came of them (SkillCorner) by whether the centre-back's back was taken (pose)."""
    d = r[r.dangerous].copy()
    d["result"] = np.select([d.prevented, d.played], ["prevented by him", "played, not prevented"], "no pass")
    d["view"] = np.select([d.back == 1, d.back == 0], ["back taken", "in view"], "unknown")
    return pd.crosstab(d.result, d["view"]).reindex(["prevented by him", "played, not prevented", "no pass"]).reset_index()


def how_table(r: pd.DataFrame) -> pd.DataFrame:
    d = r[r.dangerous & r.prevented & r.back.notna()]
    out = pd.crosstab(d.how, d.back.map({1.0: "back taken", 0.0: "in view"})).reindex(list(HOW), fill_value=0)
    return out.reindex(columns=["back taken", "in view"], fill_value=0).reset_index()


def by_centre_back(r: pd.DataFrame, defending: pd.DataFrame, names: dict, min_minutes: float = MIN_ATTACK_MIN) -> pd.DataFrame:
    """Per centre-back: dangerous runs that started on his back, those a pass was played to, those he stopped and how."""
    d = r[r.dangerous & (r.back == 1)]
    count = lambda flag: flag.groupby(d.cb_id).sum()
    p = pd.DataFrame(dict(defend_min=defending.groupby("cb_id").frames.sum() * FRAME_S / 60, back_taken=r[r.back == 1].groupby("cb_id").size(),
                          dangerous=d.groupby("cb_id").size(), played=count(d.played), prevented=count(d.prevented),
                          **{h: count(d.how == h) for h in HOW}, shot=count(d.shot)))
    p = p[p.defend_min >= min_minutes].fillna(0)
    cols = [c for c in p.columns if c != "defend_min"]
    p[cols] = p[cols].astype(int)
    p.index.name = "cb_id"
    p.insert(0, "cb", p.index.map(names))
    return p.sort_values(["prevented", "played", "dangerous"], ascending=False).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="attack20", help="folder under outputs/ written by python -m cbattack")
    args = ap.parse_args()
    out = REPO_ROOT / "outputs" / args.dir
    runs, defending = pd.read_parquet(out / "runs.parquet"), pd.read_parquet(out / "defending.parquet")
    names = {p["id"]: p["short_name"] for m in runs.match_id.unique() for p in load_match_meta(int(m))["players"]}
    keep = defending.groupby("cb_id").frames.sum() * FRAME_S / 60 >= MIN_ATTACK_MIN
    r = readings(runs[runs.cb_id.isin(keep[keep].index)])
    r.to_parquet(out / "defend_runs.parquet", index=False)
    for name, t in (("defend_two_axis", two_axis(r)), ("defend_how", how_table(r)), ("defend_by_centre_back", by_centre_back(r, defending, names))):
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"## {name}\n\n{t.to_markdown(index=False, floatfmt='.1f')}\n")


if __name__ == "__main__":
    main()
