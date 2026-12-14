"""Hip and head orientation for every player in every frame of every match.

Two estimates are written, because they fail in different ways (see ``orient/duel_eval.py``):

- ``hip_yaw`` / ``head_yaw``: LightGBM and OrientNet (seed mean) averaged on the circle. Best overall, but tends to
  say "facing where he runs" during side / back steps. Use for vision ("was it seen").
- ``hip_yaw_w2`` / ``head_yaw_w2``: OrientNet trained with frames whose hip deviates from the velocity weighted x3.
  About 0.4 deg worse overall, about 7 deg better in 1v1 side steps. Use for movement-style metrics
  (backpedal / sideways shares).

Angles are degrees in the pitch frame (``atan2`` convention, as the pose yaws). ``*_hdr90`` is the width (deg) of the
90% highest-density set of the calibrated OrientNet distribution: small = confident. ``{match_id}_dist.npz`` holds
those distributions (hip, head; 36 bins, pitch frame, row-aligned) for ``orient.view.p_in_view``.

``mark_*``: the nearest opponent (the marking proxy of cbpose ``marking_view_frames``; use with ``mark_dist`` < 5 m
while defending). ``*_p120`` / ``*_p180`` = probability that the ball / that opponent was inside a 120 / 180 deg
field around the head. ``detected`` is False where
SkillCorner extrapolated the player (outside the broadcast view); the models were trained on detected players only.

    python -m orient.predict fit-gbm --fold full            # LightGBM models -> outputs/orient/models/
    python -m orient.seqnet --fold full --past 10 --ref motion [--seed 0|1|2] [--wdev 2]
    python -m orient.predict apply --fold full              # -> outputs/orient/predictions/{match_id}.parquet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cbpose.data import match_ids
from cbpose.tracking import load_match_tracking
from orient.dataset import POSE_MATCHES, load_samples, wrap
from orient.downstream import raw_angles
from orient.gbm import AngleGBM
from orient.split import assign

MODELS = Path("outputs/orient/models")
STAGE2 = Path("outputs/orient/stage2")
OUT = Path("outputs/orient/predictions")
NN_MAIN = "h0_p10_motion_d128x2_e6_s{seed}"
NN_SEEDS = (0, 1, 2)
NN_DUEL = "h0_p10_motion_w2_d128x2_e6_s0"
TARGETS = ("hip", "head")


def circmean(*angles) -> np.ndarray:
    a = np.deg2rad(np.stack(angles))
    return np.degrees(np.arctan2(np.sin(a).sum(0), np.cos(a).sum(0)))


def hdr_width(dist: np.ndarray, level: float = 0.9) -> np.ndarray:
    """Width (deg) of the highest-density set holding ``level`` of the mass (fraction of the last bin included)."""
    from orient.seqnet import BIN_DEG

    p = np.sort(dist.astype(np.float32), axis=1)[:, ::-1]
    p = p / p.sum(1, keepdims=True)
    cum = p.cumsum(1)
    k = (cum < level).sum(1)  # full bins before the one that crosses the level
    before = np.where(k > 0, cum[np.arange(len(p)), np.maximum(k - 1, 0)], 0.0)
    frac = (level - before) / np.maximum(p[np.arange(len(p)), np.minimum(k, p.shape[1] - 1)], 1e-9)
    return (k + np.clip(frac, 0, 1)) * BIN_DEG


# ------------------------------------------------------------------------------------------------- models

def fit_gbm(fold: str) -> None:
    df = pd.concat([load_samples(m) for m in POSE_MATCHES], ignore_index=True)
    part = assign(df, fold)
    MODELS.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        t0 = time.time()
        g = AngleGBM(target=target, horizon=0, ref="motion").fit(df[part == "train"], df[part == "val"])
        g.save(MODELS / f"gbm_{fold}_{target}")
        print(f"[{fold}] gbm {target}: iters {g.best_iter} ({time.time() - t0:.0f}s)", flush=True)


def load_nn(path: Path, dev):
    from orient.seqnet import Config, OrientNet

    ck = torch.load(path, map_location=dev)
    cfg = Config(**ck["config"])
    model = OrientNet(d_model=cfg.d_model, layers=cfg.layers, dropout=cfg.dropout, recency=cfg.recency,
                      aux=cfg.aux > 0).to(dev)
    model.load_state_dict(ck["state"])
    temps = ck.get("temps")
    if temps is None:
        print(f"  {path.name}: no stored temperatures, using 1", flush=True)
        temps = {k: 1.0 for k in TARGETS}
    return model, cfg, temps


def _nn_predict(path: Path, df: pd.DataFrame, mts: dict, dev) -> tuple[dict, dict]:
    """Angles (normalised frame) and calibrated distributions."""
    from orient.seqnet import predict, temper

    model, cfg, temps = load_nn(path, dev)
    out = predict(model, mts, df, cfg)
    ang = {k: out[f"{k}_pred"].to_numpy() for k in TARGETS}
    dist = {k: temper(out.attrs[f"{k}_dist"], temps[k]) for k in TARGETS}
    return ang, dist


# ------------------------------------------------------------------------------------------------- apply

def _flip(res: pd.DataFrame, trk) -> np.ndarray:
    """True where the player's team attacks -x (normalised frame = pitch frame turned by 180 deg)."""
    team = res.player_id.map(trk.team_of).to_numpy()
    per = trk.period[res.frame.to_numpy()]
    return np.array([trk.attack_dir.get((int(t), int(p)), 1) < 0 for t, p in zip(team, per)])


def apply(match_id: int, fold: str, dev, out_dir: Path = OUT) -> pd.DataFrame:
    from orient.seqnet import match_tensors
    from orient.view import p_in_view, roll_half_turn

    t0 = time.time()
    df = load_samples(match_id, all_rows=True)
    trk = load_match_tracking(match_id)
    mts = {match_id: match_tensors(match_id, dev)}

    gbm = {k: AngleGBM.load(MODELS / f"gbm_{fold}_{k}").predict(df)[0] for k in TARGETS}
    nn_ang, nn_dist = [], []
    for s in NN_SEEDS:
        path = STAGE2 / f"orientnet_{fold}_{NN_MAIN.format(seed=s)}.pt"
        if path.exists():
            a, d = _nn_predict(path, df, mts, dev)
            nn_ang.append(a)
            nn_dist.append(d)
    if not nn_ang:
        raise FileNotFoundError(f"no OrientNet checkpoints for fold {fold}")
    duel_ang, duel_dist = _nn_predict(STAGE2 / f"orientnet_{fold}_{NN_DUEL}.pt", df, mts, dev)

    res = df[["match_id", "period", "frame", "player_id", "team_id", "detected", "speed", "possession"]].copy()
    res["role"] = df.role.astype(str)
    for k in TARGETS:
        nn = circmean(*[a[k] for a in nn_ang])
        norm = {"": circmean(gbm[k], nn), "_w2": duel_ang[k]}
        for suffix, ang in norm.items():
            res[f"{k}_yaw{suffix}"] = raw_angles(res.assign(a=ang), trk, "a").astype(np.float32)
        res[f"{k}_hdr90"] = hdr_width(np.mean([d[k] for d in nn_dist], 0)).astype(np.float32)
        res[f"{k}_hdr90_w2"] = hdr_width(duel_dist[k]).astype(np.float32)
        if df[k].notna().any():  # pose matches: measured angle in the pitch frame, for checks
            res[f"{k}_true"] = raw_angles(res.assign(a=df[k].to_numpy()), trk, "a").astype(np.float32)
    # field-of-view probabilities, in the normalised frame (targets and distributions share it)
    head_dist = np.mean([d["head"] for d in nn_dist], 0)
    targets = {"ball": (df.ball_x, df.ball_y), "mark": (df.opp0_x, df.opp0_y)}
    res["mark_dist"] = np.hypot(df.opp0_x, df.opp0_y).astype(np.float32)
    for name, (tx, ty) in targets.items():
        tdir = np.degrees(np.arctan2(ty.to_numpy(float), tx.to_numpy(float)))
        for field, half in (("p120", 60.0), ("p180", 90.0)):
            res[f"{name}_{field}"] = p_in_view(head_dist, tdir, half).astype(np.float32)
    flip = _flip(res, trk)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out_dir / f"{match_id}.parquet", index=False)
    np.savez_compressed(out_dir / f"{match_id}_dist.npz",
                        **{k: roll_half_turn(np.mean([d[k] for d in nn_dist], 0), flip).astype(np.float16) for k in TARGETS})
    msg = f"{match_id}: {len(res):,} rows, detected {res.detected.mean():.2f} ({time.time() - t0:.0f}s)"
    if "hip_true" in res:
        for per in (1, 2):
            m = (res.period == per) & res.hip_true.notna()
            e = np.abs(wrap(res.hip_yaw[m] - res.hip_true[m]))
            msg += f" | period {per} hip median {np.median(e):.2f}"
    print(msg, flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fit-gbm", "apply"])
    ap.add_argument("--fold", default="full")
    ap.add_argument("--matches", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=None, help="output directory (default outputs/orient/predictions[_{fold}])")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if a.command == "fit-gbm":
        fit_gbm(a.fold)
        return
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(a.out) if a.out else (OUT if a.fold == "full" else OUT.with_name(f"predictions_{a.fold}"))
    for m in a.matches or match_ids():
        apply(int(m), a.fold, dev, out)


if __name__ == "__main__":
    main()
