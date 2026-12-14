"""Run-in-behind profile: build every table and the summary.

    python -m cbattack                 # both pose matches -> outputs/attack/
    python -m cbattack --estimated     # all 20 matches, head and hip direction estimated from tracking -> outputs/attack20/
"""

from __future__ import annotations

import argparse

import pandas as pd

from cbattack import score
from cbattack.events import attempts, cuts
from cbattack.frames import defending_frames, estimated_context, match_frames, new_glances
from cbattack.profile import FRAME_S, MIN_ATTACK_MIN, cb_profile, profile
from cbpose.context import build_context
from cbpose.data import REPO_ROOT, match_ids
from cbpose.pose import POSE_FILES

OUT = REPO_ROOT / "outputs" / "attack"
CENTRE_FORWARDS = frozenset({"CF", "LF", "RF"})


def outcome_table(d: pd.DataFrame, by) -> pd.DataFrame:
    """Per group of runs: how many, and the share that broke the line (A), could have (B), did not (C), went again."""
    g = d.groupby(by, observed=True)
    out = pd.DataFrame(dict(n=g.size(), A_broke=g.outcome.apply(lambda s: (s == "A").mean()),
                            B_could_break=g.outcome.apply(lambda s: (s == "B").mean()),
                            C_no_break=g.outcome.apply(lambda s: (s == "C").mean()),
                            any_pass_option=g.option.mean(), offside_during=g.offside_during.mean(),
                            again_within_60s=g.again_within_60s.mean()))
    return out.reset_index()


def reaction_table(r: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Runs next to a centre-back, split by a pose reading at the start: what he then does in tracking."""
    d = r[r.near & r[flag].notna()]
    g = d.groupby(d[flag].astype(int).rename(flag))
    return pd.DataFrame(dict(n=g.size(), gain_on_cb_m=g.gain_on_cb.mean(), cb_delay_s=g.cb_delay.mean(),
                             could_or_did_break=g.outcome.apply(lambda s: (s != "C").mean()))).reset_index()


def view_agreement(fr: pd.DataFrame) -> pd.DataFrame:
    """Out of view from the head (pose) vs assuming the centre-back looks at the ball, paired frames."""
    d = fr[fr.near & fr.out_view.notna()]
    pose, guess = d.out_view == 1, d.out_view_no_pose == 1
    return pd.DataFrame([
        dict(item="paired frames with a head direction", value=len(d)),
        dict(item="out of view (pose)", value=pose.mean()), dict(item="out of view (no pose)", value=guess.mean()),
        dict(item="same verdict", value=(pose == guess).mean()),
        dict(item="centre-back's head within 30 deg of the ball", value=(d.view_off_ball <= 30).mean()),
        dict(item="central and on the last line", value=d.stay.mean()),
        dict(item="central, on the last line and out of view", value=(d.stay & (d.back == 1)).mean())])


def dilemma(fr: pd.DataFrame) -> pd.DataFrame:
    """What the centre-back does as the forward moves from "both in view" to "cannot see both"."""
    d = fr[fr.near & fr.out_view.notna()].copy()
    d["new_glance"] = new_glances(d)
    d["situation"] = pd.cut(d.split, [0, 60, 120, 180], include_lowest=True,
                            labels=["close together (<60)", "wide apart (60-120)", "cannot see both (>120)"])
    g = d.groupby("situation", observed=True)
    minutes = g.size() * FRAME_S / 60
    return pd.DataFrame(dict(minutes=minutes, fw_out_of_view=g.out_view.mean(), glances_per_min=g.new_glance.sum() / minutes,
                             time_looking_at_fw=g.glance.mean())).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", type=int, nargs="*")
    ap.add_argument("--estimated", action="store_true",
                    help="use head and hip direction estimated from tracking (ORIENT_PRED_DIR) instead of pose; default: all matches")
    ap.add_argument("--min-minutes", type=float, help="attacking minutes a forward needs to enter the profile "
                    f"(default {MIN_ATTACK_MIN:g} with --estimated, 5 for the two pose matches)")
    args = ap.parse_args()
    matches = args.match or (match_ids() if args.estimated else list(POSE_FILES))
    OUT = REPO_ROOT / "outputs" / ("attack20" if args.estimated else "attack")
    OUT.mkdir(parents=True, exist_ok=True)
    tables, names, positions, ctxs, defending = {k: [] for k in ("frames", "cuts", "runs")}, {}, {}, {}, []
    for mid in matches:
        ctx = estimated_context(mid) if args.estimated else build_context(mid)
        if not args.estimated:
            ctxs[mid] = ctx
        print(f"match {mid}", flush=True)
        names.update(ctx.names)
        positions.update(ctx.trk.position_of)
        fr = match_frames(ctx)
        defending.append(defending_frames(ctx))
        c = cuts(ctx, fr)
        for k, df in zip(tables, (fr, c, attempts(ctx, fr, c))):
            tables[k].append(df)
    fr, c, r = (pd.concat(v, ignore_index=True) for v in tables.values())
    defending = pd.concat(defending, ignore_index=True)
    for k, df in zip((*tables, "defending"), (fr, c, r, defending)):
        df.to_parquet(OUT / f"{k}.parquet", index=False)
    minutes = args.min_minutes if args.min_minutes is not None else (MIN_ATTACK_MIN if args.estimated else 5.0)
    prof = profile(fr, r, names, positions, only=CENTRE_FORWARDS, min_minutes=minutes)

    j = r[r.out_view.notna()].assign(start_out_of_view=lambda d: d.out_view.astype(int),
                                     prepared=lambda d: d.central_line & (d.out_view == 1))
    parts = {
        "coverage": pd.DataFrame([
            dict(item="attacking frames x forwards", n=len(fr)), dict(item="... paired with a centre-back and his head direction", n=int((fr.near & fr.out_view.notna()).sum())),
            dict(item="runs in behind (tracking)", n=len(r)), dict(item="... also a SkillCorner run in behind", n=int(r.skillcorner_run.sum())),
            dict(item="... centre-back's head direction known at the start", n=len(j)),
            dict(item="... from central, on the last line", n=int(r.central_line.sum())), dict(item="... from out of his view", n=int((r.out_view == 1).sum())),
            dict(item="... both (prepared)", n=int(j.prepared.sum())),
            dict(item="A: broke the last line (pass received)", n=int((r.outcome == "A").sum())),
            dict(item="B: could break it (option on, pass did not come or arrive)", n=int((r.outcome == "B").sum())),
            dict(item="C: no break", n=int((r.outcome == "C").sum())),
            dict(item="cuts that caught the centre-back planted or wrong-footed", n=int((c.cb_set | (c.wrong == 1)).sum()))]),
        "premise_view": view_agreement(fr),
        "premise_cb_dilemma": dilemma(fr),
        "runs_all": outcome_table(r.assign(all="all runs"), "all"),
        "runs_by_position": outcome_table(r, "central_line"),
        "runs_by_view": outcome_table(j, "start_out_of_view"),
        "runs_by_view_no_pose": outcome_table(r, r.out_view_no_pose.astype(int).rename("start_out_of_view_no_pose")),
        "runs_by_prepared": outcome_table(j, "prepared"),
        "runs_by_how": outcome_table(r, "how"),
        "pose_cb_caught": reaction_table(r, "cb_caught"),
        "pose_cb_must_turn": reaction_table(r, "cb_must_turn"),
        "pose_as_looked_away": reaction_table(r, "as_looked_away"),
        "pose_out_of_view": reaction_table(r, "out_view"),
        "profile_by_centre_forward": prof,
        "profile_by_forward_all_positions": profile(fr, r, names, positions, min_minutes=minutes),
        "profile_by_centre_back": cb_profile(defending, r, names, min_minutes=minutes),
    }
    with open(OUT / "summary.md", "w") as fh:
        for name, df in parts.items():
            df.to_csv(OUT / f"{name}.csv", index=False)
            fh.write(f"## {name}\n\n{df.to_markdown(index=False, floatfmt='.2f')}\n\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
