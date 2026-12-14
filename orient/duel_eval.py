"""Fixed evaluation for the hard cases: defending, 1v1 engagements, and side / back steps within them.

Movement class (from the *measured* hip, as cbpose B2): angle between hip and velocity < 60 forward, 60-120 side,
> 120 back; frames slower than ``VMIN`` are "slow". 1v1 = frames inside one of the player's SkillCorner
``on_ball_engagement`` events.

    python -m orient.duel_eval --fold A --pred outputs/orient/stage2/A_..._test_predictions.parquet [--dist ...npz]
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from cbpose.data import load_dynamic_events
from orient.dataset import load_samples, wrap
from orient.evaluate import angular_error, summary

VMIN = 1.0
CLASSES = ("forward", "side", "back")


def velocity_dir(df: pd.DataFrame) -> np.ndarray:
    return np.degrees(np.arctan2(df["v+0_y"].to_numpy(float), df["v+0_x"].to_numpy(float)))


def motion_class(hip, vdir, speed, vmin: float = VMIN) -> np.ndarray:
    hip = np.asarray(hip, float)
    a = np.abs(wrap(hip - vdir))
    c = np.where(a > 120, "back", np.where(a >= 60, "side", "forward")).astype(object)
    c[(np.asarray(speed) < vmin) | ~np.isfinite(hip)] = "slow"
    return c


@lru_cache(maxsize=None)
def _engagements(match_id: int) -> frozenset:
    ev = load_dynamic_events(match_id)
    ev = ev[ev.event_type == "on_ball_engagement"]
    return frozenset((int(r.player_id), f) for r in ev.itertuples() for f in range(int(r.frame_start), int(r.frame_end) + 1))


def duel_mask(df: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(df), bool)
    for m in df.match_id.unique():
        sel = (df.match_id == m).to_numpy()
        key = _engagements(int(m))
        out[sel] = [(int(p), int(f)) in key for p, f in zip(df.player_id[sel], df.frame[sel])]
    return out


def scopes(df: pd.DataFrame) -> dict[str, np.ndarray]:
    defend = (df.possession == -1).to_numpy()
    duel = duel_mask(df)
    c = motion_class(df.hip, velocity_dir(df), df.speed.to_numpy())
    out = {"all": np.ones(len(df), bool), "defending": defend, "duel": duel}
    out.update({f"duel:{k}": duel & (c == k) for k in CLASSES})
    out.update({f"defending:{k}": defend & (c == k) for k in ("side", "back")})
    return out


def evaluate(df: pd.DataFrame, hip_pred, head_pred=None, dists: dict | None = None) -> dict:
    """Flat dict of metrics (medians, within-45, 90% coverage, side / back recall and precision)."""
    from orient.seqnet import calibration  # torch only when needed

    res = {}
    sc = scopes(df)
    preds = {"hip": np.asarray(hip_pred, float)}
    if head_pred is not None:
        preds["head"] = np.asarray(head_pred, float)
    for k, p in preds.items():
        true = df[k].to_numpy(float)
        e = angular_error(p, true)
        for name, m in sc.items():
            sm = summary(e[m])
            res[f"{name}/{k}_median"] = sm["median"]
            res[f"{name}/{k}_within45"] = sm["within45"]
            res[f"{name}/n"] = int(m.sum())
            if dists is not None and k in dists and m.sum():
                res[f"{name}/{k}_cover90"] = calibration(dists[k][m], wrap(true[m]), levels=(0.9,))["cover90"]
    vdir, sp = velocity_dir(df), df.speed.to_numpy()
    ct, cp = motion_class(df.hip, vdir, sp), motion_class(preds["hip"], vdir, sp)
    for name in ("duel", "defending"):
        m = sc[name] & (ct != "slow")
        res[f"{name}/class_agree"] = float((ct[m] == cp[m]).mean())
        for k in ("side", "back"):
            res[f"{name}/{k}_recall"] = float((cp[m & (ct == k)] == k).mean())
            res[f"{name}/{k}_precision"] = float((ct[m & (cp == k)] == k).mean()) if (m & (cp == k)).any() else np.nan
    return res


HEADLINE = ["all/hip_median", "all/head_median", "defending/hip_median", "duel/hip_median",
            "duel:forward/hip_median", "duel:side/hip_median", "duel:back/hip_median",
            "duel:side/head_median", "duel:back/head_median", "duel:side/hip_cover90", "duel:back/hip_cover90",
            "duel/side_recall", "duel/side_precision", "duel/back_recall", "duel/back_precision",
            "defending/back_recall", "defending/back_precision"]


def headline(res: dict) -> dict:
    return {k: res[k] for k in HEADLINE if k in res}


def main(argv=None):
    from orient.split import FOLDS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--pred", required=True, help="parquet with match_id, frame, player_id and prediction columns")
    ap.add_argument("--hip-col", default="hip_pred")
    ap.add_argument("--head-col", default="head_pred")
    ap.add_argument("--dist", default=None, help="npz with hip / head distributions aligned to --pred")
    a = ap.parse_args(argv)
    pr = pd.read_parquet(a.pred)
    mids = sorted({m for m, _ in FOLDS[a.fold]})
    s = pd.concat([load_samples(m) for m in mids]).set_index(["match_id", "frame", "player_id"])
    df = s.loc[list(zip(pr.match_id, pr.frame, pr.player_id))].reset_index()
    dists = dict(np.load(a.dist)) if a.dist else None
    res = evaluate(df, pr[a.hip_col], pr[a.head_col] if a.head_col in pr else None, dists)
    for k, v in headline(res).items():
        print(f"{k:28s} {v:.3f}")


if __name__ == "__main__":
    main()
