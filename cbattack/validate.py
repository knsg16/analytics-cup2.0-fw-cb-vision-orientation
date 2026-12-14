"""Do the readings survive when head and hip direction are estimated from tracking?

    python -m cbattack.validate        # after python -m cbattack and the fold-A orientation model

The fold-A orientation model never saw the second half of match 1996435. For every run in behind next to a
centre-back in that half, the two verdicts at the start of the run are made twice - from the measured pose and
from the estimated directions - and compared:

``out of view``   the forward is outside the centre-back's 120 deg field of view
``must turn``     the centre-back's hips must turn more than 90 deg to follow the run

The field of view is also checked on every attacking frame of that half, against the simplest stand-in for
pose: "the centre-back looks at the ball".

Written to outputs/attack/validation_runs.csv and validation_view.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cbattack import score
from cbattack.events import GO_FRAMES
from cbattack.frames import ORIENT_DIR
from cbpose.data import REPO_ROOT
from cbpose.tracking import load_match_tracking

MATCH, HELD_OUT_PERIOD = 1996435, 2
OUT = REPO_ROOT / "outputs" / "attack"
FOLD_A = ORIENT_DIR.with_name("predictions_A")


def readings() -> pd.DataFrame:
    """One row per held-out run next to a centre-back: both verdicts, measured (``m_``) and estimated (``e_``)."""
    runs = pd.read_parquet(OUT / "runs.parquet")
    runs = runs[(runs.match_id == MATCH) & (runs.period == HELD_OUT_PERIOD) & runs.near]
    est = pd.read_parquet(FOLD_A / f"{MATCH}.parquet", columns=["frame", "player_id", "detected", "head_yaw", "hip_yaw"])
    est = est[est.detected].set_index(["frame", "player_id"]).sort_index()
    trk = load_match_tracking(MATCH)
    vel = trk.velocity()
    rows = []
    for r in runs.itertuples():
        f0, fw, cb = int(r.frame), int(r.fw_id), int(r.cb_id)
        if (f0, cb) not in est.index:
            continue
        e = est.loc[(f0, cb)]
        run_v = vel[min(f0 + GO_FRAMES, trk.n_frames - 1), trk.idx(fw)]
        rows.append(dict(
            frame=f0, fw_id=fw, cb_id=cb,
            m_out=r.out_view, e_out=float(score.out_of_view(e.head_yaw, trk.xy[f0, trk.idx(cb)], trk.xy[f0, trk.idx(fw)])),
            m_turn=r.cb_must_turn, e_turn=float(score.turn_needed(e.hip_yaw, run_v) > score.TURN_NEEDED_DEG)))
    return pd.DataFrame(rows)


def agreement(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, m, e in (("out of view", "m_out", "e_out"), ("must turn", "m_turn", "e_turn")):
        k = d[d[m].notna() & d[e].notna()]
        yes = k[m] == 1
        out.append(dict(verdict=name, runs=len(k), agree=int((k[m] == k[e]).sum()), measured_yes=int(yes.sum()),
                        of_which_estimated_yes=int((yes & (k[e] == 1)).sum()), measured_no=int((~yes).sum()),
                        of_which_estimated_no=int((~yes & (k[e] == 0)).sum())))
    return pd.DataFrame(out)


def view_frames() -> pd.DataFrame:
    """Out of view or not, on every held-out attacking frame of a forward next to a centre-back on camera:
    measured (``m``), estimated (``e``) and assuming the centre-back looks at the ball (``b``)."""
    fr = pd.read_parquet(OUT / "frames.parquet")
    fr = fr[(fr.match_id == MATCH) & (fr.period == HELD_OUT_PERIOD) & fr.near & fr.out_view.notna() & fr.cb_detected]
    est = pd.read_parquet(FOLD_A / f"{MATCH}.parquet", columns=["frame", "player_id", "detected", "head_yaw"])
    d = fr.merge(est[est.detected].rename(columns={"player_id": "cb_id"}), on=["frame", "cb_id"])
    trk = load_match_tracking(MATCH)
    f = d.frame.to_numpy()
    cb_xy, fw_xy = (trk.xy[f, [trk.idx(int(p)) for p in d[c]]] for c in ("cb_id", "fw_id"))
    return d.assign(m=d.out_view == 1, e=score.out_of_view(d.head_yaw.to_numpy(), cb_xy, fw_xy) == 1, b=d.out_view_no_pose == 1)


def view_table(d: pd.DataFrame, min_frames: int = 100) -> pd.DataFrame:
    """Agreement with the measured verdict, overall and where it matters: when the centre-back really looks at the forward."""
    glance = d[d.glance == True]  # noqa: E712
    per = d.groupby("fw_id").agg(n=("m", "size"), m=("m", "mean"), e=("e", "mean"), b=("b", "mean"))
    per = per[per.n >= min_frames]
    differ = d[d.e != d.b]
    return pd.DataFrame([
        dict(item="frames", estimated=len(d), looks_at_ball=len(d)),
        dict(item="same verdict as measured", estimated=(d.m == d.e).mean(), looks_at_ball=(d.m == d.b).mean()),
        dict(item="right where the two disagree", estimated=(differ.m == differ.e).mean(), looks_at_ball=(differ.m == differ.b).mean()),
        dict(item="frames where he really looks at the forward", estimated=len(glance), looks_at_ball=len(glance)),
        dict(item="... called in view", estimated=(~glance.e).mean(), looks_at_ball=(~glance.b).mean()),
        dict(item="forwards compared", estimated=len(per), looks_at_ball=len(per)),
        dict(item="rank agreement of the share out of view (Spearman)", estimated=per.m.corr(per.e, method="spearman"),
             looks_at_ball=per.m.corr(per.b, method="spearman")),
    ])


def main() -> None:
    for name, t in (("validation_runs", agreement(readings())), ("validation_view", view_table(view_frames()))):
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(f"## {name}\n\n{t.to_markdown(index=False, floatfmt='.3f')}\n")


if __name__ == "__main__":
    main()
