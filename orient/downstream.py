"""Do the pose metrics survive when measured orientation is replaced by predicted orientation?

    python -m orient.downstream --fold A --pred outputs/orient/stage1/A_test_predictions.parquet --model gbm:h0:motion

On the held-out half of a fold, the cbpose metrics are computed twice from the same player-frames: once from the
measured head / shoulder / hip yaw, once from the predicted ones. Predictions (10 fps) are interpolated to the pose
frames (25 fps) on the circle; the shoulders take the hip prediction (they are not predicted separately).

Reported per metric: Spearman rho between players (measured vs predicted, players with enough sample on both),
and for the frame-level flags behind the metrics, the agreement rate and the share flagged by each.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cbpose.context import DEFENDER_POSITIONS, build_context
from cbpose.metrics import body_shape_frames, marking_view_frames, retreat_frames, retreat_onset_events, scan_events
from cbpose.scout import METRIC, aggregate
from orient.dataset import wrap
from orient.split import FOLDS

ORIENTATION_METRICS = ["scans_per_min", "blind_monitor_share", "retreat_ball_sight", "half_open_share", "backpedal_share",
                       "turn_latency_s", "ball_watch_share", "neck_turn_deg", "sideways_retreat_share"]
FLAGS = {"marking_view": ["in_view"], "body_shape": ["half_open"], "retreats": ["backpedal", "ball_in_view"]}


def raw_angles(pred: pd.DataFrame, trk, col: str) -> np.ndarray:
    """Predictions are in the normalised frame (own team attacking +x); turn them back to the pitch frame."""
    team = pred.player_id.map(trk.team_of).to_numpy()
    per = trk.period[pred.frame.to_numpy()]
    s = np.array([trk.attack_dir.get((int(t), int(p)), 1) for t, p in zip(team, per)])
    return wrap(pred[col].to_numpy() + np.where(s < 0, 180.0, 0.0))


def to_pose_frames(pose: pd.DataFrame, pred: pd.DataFrame, angle: np.ndarray) -> np.ndarray:
    """Circular interpolation of a 10 fps per-player angle to the pose rows' times (NaN outside the predicted span)."""
    out = np.full(len(pose), np.nan)
    a = np.deg2rad(angle)
    pr = pred.assign(c=np.cos(a), s=np.sin(a))
    for pid, g in pose.groupby("player_id"):
        q = pr[pr.player_id == pid].sort_values("frame")
        if len(q) < 2:
            continue
        t = g.pose_frame.to_numpy() / 2.5  # tracking-frame time of each pose frame
        f = q.frame.to_numpy()
        c = np.interp(t, f, q.c.to_numpy())
        s = np.interp(t, f, q.s.to_numpy())
        # only within 0.3 s of a predicted frame (no bridging over gaps)
        near = np.abs(f[np.clip(np.searchsorted(f, t), 0, len(f) - 1)] - t) <= 3
        near |= np.abs(f[np.clip(np.searchsorted(f, t) - 1, 0, len(f) - 1)] - t) <= 3
        out[g.index.to_numpy()] = np.where(near, np.degrees(np.arctan2(s, c)), np.nan)
    return out


def tables(ctx, players) -> dict[str, pd.DataFrame]:
    out = {}
    out["scans"], out["scan_exposure"] = scan_events(ctx, players)
    out["marking_view"] = marking_view_frames(ctx, players)
    out["body_shape"] = body_shape_frames(ctx, players)
    out["retreats"] = retreat_frames(ctx, players)
    out["retreat_onsets"] = retreat_onset_events(ctx, players)
    empty = pd.DataFrame(columns=["player_id", "stance", "foot_spread", "lean", "event_id", "open_play_stance", "side_on",
                                  "proxy_side_on", "giving_ground", "jockey", "turned_away"])
    for k in ("ready_stance", "engagements", "stance_baseline", "approach"):
        out[k] = empty
    return out


def compare(fold: str, pred_path: Path, model: str, players_from: str = "defenders") -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_all = pd.read_parquet(pred_path)
    if f"hip_{model}" not in pred_all:  # stage 2 files: hip_pred / head_pred
        pred_all = pred_all.rename(columns={"hip_pred": f"hip_{model}", "head_pred": f"head_{model}"})
    rows, flag_rows = [], []
    for match_id, period in FOLDS[fold]:
        ctx = build_context(match_id)
        pose = ctx.pose[ctx.pose.period == period].reset_index(drop=True)
        pred = pred_all[(pred_all.match_id == match_id)].copy()
        pred = pred[ctx.trk.period[pred.frame.to_numpy()] == period]
        hip = to_pose_frames(pose, pred, raw_angles(pred, ctx.trk, f"hip_{model}"))
        head = to_pose_frames(pose, pred, raw_angles(pred, ctx.trk, f"head_{model}"))
        ok = np.isfinite(hip) & np.isfinite(head) & pose.hip_yaw.notna() & pose.head_yaw.notna() & pose.shoulder_yaw.notna()
        measured = pose[ok].reset_index(drop=True)
        predicted = measured.copy()
        predicted["hip_yaw"], predicted["head_yaw"], predicted["shoulder_yaw"] = hip[ok], head[ok], hip[ok]
        if players_from == "defenders":
            players = [int(p) for p in ctx.trk.player_ids if ctx.trk.position_of.get(int(p)) in DEFENDER_POSITIONS]
        else:
            players = [int(p) for p in ctx.trk.player_ids if ctx.trk.position_of.get(int(p)) not in ("GK", "SUB", None)]
        res = {}
        for name, p in (("measured", measured), ("predicted", predicted)):
            ctx.pose = p
            res[name] = tables(ctx, players)
        for key, cols in FLAGS.items():
            a, b = res["measured"][key], res["predicted"][key]
            if not len(a) or not len(b):
                continue
            m = a.merge(b, on=["player_id", "pose_frame"], suffixes=("_m", "_p"))
            for c in cols:
                x, y = m[f"{c}_m"], m[f"{c}_p"]
                v = x.notna() & y.notna()
                flag_rows.append(dict(match_id=match_id, table=key, flag=c, n=int(v.sum()),
                                      agree=float((x[v].astype(bool) == y[v].astype(bool)).mean()),
                                      share_measured=float(x[v].astype(float).mean()),
                                      share_predicted=float(y[v].astype(float).mean())))
        am = aggregate(res["measured"], ["player_id"])
        ap = aggregate(res["predicted"], ["player_id"])
        for k in ORIENTATION_METRICS:
            if k not in am or k not in ap:
                continue
            meta = METRIC.get(k)
            sample = meta.sample if meta else "head_minutes"
            min_s = (meta.min_sample if meta else 5.0) / 2  # half a match
            j = pd.concat([am[k].rename("m"), ap[k].rename("p"), am.get(sample, pd.Series(dtype=float)).rename("s")], axis=1)
            j = j[(j.s >= min_s)].dropna(subset=["m", "p"])
            rho = spearmanr(j.m, j.p).statistic if len(j) >= 4 else np.nan
            rows.append(dict(match_id=match_id, metric=k, n_players=len(j), rho=rho,
                             mean_measured=j.m.mean(), mean_predicted=j.p.mean()))
    return pd.DataFrame(rows), pd.DataFrame(flag_rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="A")
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--model", default="gbm:h0:motion")
    ap.add_argument("--players", choices=["defenders", "outfield"], default="outfield")
    ap.add_argument("--out", type=Path, default=Path("outputs/orient/downstream"))
    args = ap.parse_args(argv)
    pred = args.pred or Path(f"outputs/orient/stage1/{args.fold}_test_predictions.parquet")
    metrics, flags = compare(args.fold, pred, args.model, args.players)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.fold}_{args.model.replace(':', '-')}_{args.players}"
    metrics.to_csv(args.out / f"{tag}_metrics.csv", index=False)
    flags.to_csv(args.out / f"{tag}_flags.csv", index=False)
    print(metrics.round(3).to_string(index=False))
    print()
    print(flags.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
