"""Stage 2: a sequence x set network over the tracking window around each labelled frame.

    python -m orient.seqnet --fold A --horizon 20          # needs torch (pip install -e .[nn]) and ideally a GPU

**Input.** For the target player at frame t: frames t-``past`` .. t+``horizon`` (10 fps), and at every frame the
target, his ``N_MATES`` nearest team-mates, ``N_OPPS`` nearest opponents (chosen at t) and the ball. Per entity and
frame: position relative to the target at t, absolute position, velocity (backward difference, as in the
features), detected flag and the entity's kind. All in the normalised frame (own team attacking +x).

**Options** (:class:`Config`): ``past`` frames of context; ``ref="motion"`` turns every relative vector into the
frame of the target's movement direction at t (ball direction when slow) and predicts the angle relative to it;
``seq2seq`` trains on every labelled frame of the target in the window, not only on t; ``recency`` adds an attention
bias -slope_h x |i - j| frames to the time transformer (ALiBi, one learnt slope per head), so nearer frames weigh
more unless the data say otherwise.

**Network.** A shared MLP embeds each entity, attention with the target as query pools the others at each frame,
and a transformer over time reads the window; the output at t feeds two heads:

- hip: ``N_BINS`` logits over directions, trained against a wrapped Gaussian of width ``LABEL_SIGMA`` around the
  pose label;
- head offset delta = head - hip: ``N_BINS`` logits given the hip distribution. The head distribution is the
  circular convolution of the two, also trained against the head label.

Frames beyond the horizon are never gathered, so the same code gives causal (horizon 0) and bidirectional models.
"""

from __future__ import annotations

import argparse
import time
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from cbpose.data import load_match_meta
from cbpose.pose import TRACKING_FPS
from cbpose.tracking import load_match_tracking
from orient.dataset import POSE_MATCHES, load_samples, wrap
from orient.evaluate import angular_error, summary
from orient.split import assign

# the fused inference path of nn.MultiheadAttention returns NaN for some rows with per-head float masks
torch.backends.mha.set_fastpath_enabled(False)

N_MATES, N_OPPS = 10, 11
N_BINS = 36
LABEL_SIGMA = 10.0  # deg
VEL_LAG = 4
N_FEAT = 14
REF_MIN_SPEED = 1.0
BIN_DEG = 360.0 / N_BINS
CENTRES = torch.arange(N_BINS) * BIN_DEG - 180.0 + BIN_DEG / 2  # hip / head bins
DELTA_CENTRES = torch.arange(N_BINS) * BIN_DEG - 180.0  # offset bins: one centred on 0


# ---------------------------------------------------------------------------------------------------- config

@dataclass(frozen=True)
class Config:
    horizon: int = 0
    past: int = 20
    ref: str = "none"  # "none" | "motion"
    seq2seq: bool = False
    epochs: int = 6
    batch: int = 512
    lr: float = 1e-3
    d_model: int = 128
    layers: int = 2
    dropout: float = 0.1
    seed: int = 0
    recency: bool = False  # attention bias -slope_h * |i - j| (ALiBi), slopes learnt per head
    wdev: float = 0.0  # extra loss weight for frames whose measured hip deviates >= 60 deg from the velocity
    aux: float = 0.0  # weight of the forward / side / back classification head (> 0 also feeds it to the hip head)

    def tag(self) -> str:
        return (f"h{self.horizon}_p{self.past}_{self.ref}{'_s2s' if self.seq2seq else ''}{'_rec' if self.recency else ''}"
                f"{f'_w{self.wdev:g}' if self.wdev else ''}{f'_aux{self.aux:g}' if self.aux else ''}"
                f"_d{self.d_model}x{self.layers}_e{self.epochs}_s{self.seed}")


# ----------------------------------------------------------------------------------------------- match tensors

@dataclass
class MatchTensors:
    xy: torch.Tensor  # (T, P, 2) raw pitch coordinates, NaN when absent
    vel: torch.Tensor  # (T, P, 2)
    det: torch.Tensor  # (T, P) float
    ball: torch.Tensor  # (T, 3)
    bvel: torch.Tensor  # (T, 2)
    period: torch.Tensor  # (T,)
    team: torch.Tensor  # (P,) team id
    sign: dict  # (team_id, period) -> +1 / -1
    half: float
    index: dict  # player_id -> column
    labels: torch.Tensor | None = None  # (T, P, 2) hip, head in the normalised frame; training rows only


def match_tensors(match_id: int, device) -> MatchTensors:
    trk = load_match_tracking(match_id)
    xy = torch.tensor(trk.xy, dtype=torch.float32)
    ball = torch.tensor(trk.ball, dtype=torch.float32)
    period = torch.tensor(trk.period, dtype=torch.long)
    same = torch.zeros(len(period), dtype=torch.bool)
    same[VEL_LAG:] = period[VEL_LAG:] == period[:-VEL_LAG]
    vel = torch.full_like(xy, float("nan"))
    vel[VEL_LAG:] = (xy[VEL_LAG:] - xy[:-VEL_LAG]) / (VEL_LAG / TRACKING_FPS)
    vel[~same] = float("nan")
    bvel = torch.full((len(period), 2), float("nan"))
    bvel[VEL_LAG:] = (ball[VEL_LAG:, :2] - ball[:-VEL_LAG, :2]) / (VEL_LAG / TRACKING_FPS)
    bvel[~same] = float("nan")
    team = torch.tensor([trk.team_of.get(int(p), 0) for p in trk.player_ids], dtype=torch.long)
    return MatchTensors(xy.to(device), vel.to(device), torch.tensor(trk.detected, dtype=torch.float32).to(device),
                        ball.to(device), bvel.to(device), period.to(device), team.to(device), trk.attack_dir,
                        load_match_meta(match_id)["pitch_length"] / 2, trk._index)


def attach_labels(mt: MatchTensors, rows: pd.DataFrame):
    """Dense (T, P, 2) label tensor from the given (training) rows only."""
    T, P = mt.xy.shape[:2]
    lab = torch.full((T, P, 2), float("nan"))
    cols = torch.tensor(rows.player_id.map(lambda i: mt.index[int(i)]).to_numpy())
    t = torch.tensor(rows.frame.to_numpy())
    lab[t, cols, 0] = torch.tensor(rows.hip.to_numpy(np.float32))
    lab[t, cols, 1] = torch.tensor(rows["head"].to_numpy(np.float32))
    mt.labels = lab.to(mt.xy.device)


def _rot(v: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Turn (..., 2) vectors by -ref (c, s broadcast over the leading batch dim)."""
    x, y = v[..., 0], v[..., 1]
    return torch.stack([c * x + s * y, -s * x + c * y], -1)


def window(mt: MatchTensors, t: torch.Tensor, p: torch.Tensor, cfg: Config):
    """Input (B, W, E, N_FEAT), validity (B, W, E), reference angle (B,) deg, and the target's labels (B, W, 2)."""
    B, dev = len(t), t.device
    T, P = mt.xy.shape[:2]
    offs = torch.arange(-cfg.past, cfg.horizon + 1, device=dev)
    W = len(offs)
    my_team = mt.team[p]
    per = mt.period[t]
    s = torch.ones(B, device=dev)
    for (team, prd), v in mt.sign.items():
        s = torch.where((my_team == team) & (per == prd), torch.tensor(float(v), device=dev), s)
    me = mt.xy[t, p]  # (B, 2)
    d = torch.linalg.norm(mt.xy[t] - me[:, None, :], dim=-1)
    d = torch.nan_to_num(d, nan=1e9)
    d[torch.arange(B, device=dev), p] = 1e9
    mate = mt.team[None, :] == my_team[:, None]
    k_m, k_o = min(N_MATES, P), min(N_OPPS, P)
    mates = torch.where(mate, d, torch.full_like(d, 1e9)).topk(k_m, largest=False)
    opps = torch.where(~mate, d, torch.full_like(d, 1e9)).topk(k_o, largest=False)
    ents = torch.cat([p[:, None], mates.indices, opps.indices], 1)
    present = torch.cat([torch.ones(B, 1, device=dev, dtype=torch.bool), mates.values < 1e8, opps.values < 1e8], 1)
    E_p = ents.shape[1]
    raw_f = t[:, None] + offs[None, :]
    frames = raw_f.clamp(0, T - 1)
    in_period = (mt.period[frames] == per[:, None]) & (raw_f >= 0) & (raw_f < T)
    f3, e3 = frames[:, :, None].expand(B, W, E_p), ents[:, None, :].expand(B, W, E_p)
    S4 = s[:, None, None, None]
    pos = mt.xy[f3, e3] * S4
    vel = mt.vel[f3, e3] * S4
    det = mt.det[f3, e3]
    me_n = (me * s[:, None])[:, None, None, :]
    bpos = mt.ball[frames]
    bxy = bpos[..., :2] * s[:, None, None]
    bv = mt.bvel[frames] * s[:, None, None]

    # reference direction at t
    if cfg.ref == "motion":
        v0 = mt.vel[t, p] * s[:, None]
        b0 = mt.ball[t, :2] * s[:, None] - me * s[:, None]
        vang = torch.rad2deg(torch.atan2(v0[:, 1], v0[:, 0]))
        bang = torch.nan_to_num(torch.rad2deg(torch.atan2(b0[:, 1], b0[:, 0])), nan=0.0)
        fast = torch.linalg.norm(torch.nan_to_num(v0, nan=0.0), dim=-1) >= REF_MIN_SPEED
        r = torch.where(fast, torch.nan_to_num(vang, nan=0.0), bang)
    else:
        r = torch.zeros(B, device=dev)
    rr = torch.deg2rad(r)
    c4, s4 = torch.cos(rr)[:, None, None], torch.sin(rr)[:, None, None]
    rel = _rot(pos - me_n, c4, s4)
    vel_r = _rot(vel, c4, s4)
    brel = _rot(bxy[:, :, None, :] - me_n, c4, s4)
    bv_r = _rot(bv[:, :, None, :], c4, s4)
    refc = torch.stack([torch.cos(rr), torch.sin(rr)], -1)[:, None, None, :]

    kind = torch.zeros(B, W, E_p, 4, device=dev)
    kind[:, :, 0, 0] = 1
    kind[:, :, 1:1 + k_m, 1] = 1
    kind[:, :, 1 + k_m:, 2] = 1
    scale = torch.tensor([mt.half, 34.0], device=dev)
    pl = torch.cat([rel / 20.0, pos / scale, vel_r / 5.0, det[..., None], kind, torch.zeros(B, W, E_p, 1, device=dev),
                    refc.expand(B, W, E_p, 2)], -1)
    bkind = torch.zeros(B, W, 1, 4, device=dev)
    bkind[..., 3] = 1
    bl = torch.cat([brel / 20.0, bxy[:, :, None, :] / scale, bv_r / 10.0, torch.ones(B, W, 1, 1, device=dev), bkind,
                    bpos[:, :, None, 2:3] / 3.0, refc.expand(B, W, 1, 2)], -1)
    x = torch.cat([pl, bl], 2)
    valid = torch.isfinite(x[..., :2]).all(-1) & torch.cat(
        [present[:, None, :].expand(B, W, E_p), torch.ones(B, W, 1, device=dev, dtype=torch.bool)], 2)
    valid &= in_period[:, :, None]
    x = torch.nan_to_num(x, nan=0.0) * valid[..., None]
    lab = None
    if mt.labels is not None:
        lab = mt.labels[frames, p[:, None].expand(B, W)]  # (B, W, 2)
        lab = torch.where(in_period[..., None], lab, torch.full_like(lab, float("nan")))
    return x, valid, r, lab


MIRROR_IDX = [1, 3, 5, 13]  # y components and sin(ref)


# ----------------------------------------------------------------------------------------------------- network

class OrientNet(nn.Module):
    def __init__(self, d_ent: int = 64, d_model: int = 128, heads: int = 4, layers: int = 2, dropout: float = 0.1,
                 max_w: int = 128, recency: bool = False, aux: bool = False):
        super().__init__()
        self.heads, self.recency, self.aux = heads, recency, aux
        # initial slopes 1/2, 1/4, ... per frame (ALiBi), kept positive through softplus
        init = torch.tensor([2.0 ** -(i + 1) for i in range(heads)])
        self.slope_raw = nn.Parameter(torch.log(torch.expm1(init))) if recency else None
        self.ent = nn.Sequential(nn.Linear(N_FEAT, d_ent), nn.GELU(), nn.Linear(d_ent, d_ent))
        self.pool = nn.MultiheadAttention(d_ent, heads, batch_first=True)
        self.frame = nn.Linear(2 * d_ent, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_w, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=dropout, batch_first=True, norm_first=True)
        self.time = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        # optional movement-class head (forward / side / back); its probabilities condition the hip head
        self.cls = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3)) if aux else None
        self.hip = nn.Sequential(nn.Linear(d_model + (3 if aux else 0), d_model), nn.GELU(), nn.Linear(d_model, N_BINS))
        self.delta = nn.Sequential(nn.Linear(d_model + N_BINS, d_model), nn.GELU(), nn.Linear(d_model, N_BINS))

    def forward(self, x: torch.Tensor, valid: torch.Tensor, with_cls: bool = False):
        """Logits for every frame of the window: hip (B, W, N_BINS), head offset (B, W, N_BINS) [, class (B, W, 3)]."""
        B, W, E, _ = x.shape
        h = self.ent(x.reshape(B * W, E, -1))
        mask = ~valid.reshape(B * W, E)
        mask[:, 0] = False  # the target is always attendable (zeros when absent)
        pooled, _ = self.pool(h[:, :1], h, h, key_padding_mask=mask)
        f = self.frame(torch.cat([h[:, 0], pooled[:, 0]], -1)).reshape(B, W, -1) + self.pos[:, :W]
        if self.recency:
            idx = torch.arange(W, device=x.device, dtype=torch.float32)
            dist = (idx[:, None] - idx[None, :]).abs()  # (W, W)
            bias = -F.softplus(self.slope_raw)[:, None, None] * dist  # (heads, W, W)
            pad = torch.zeros(B, 1, 1, W, device=x.device).masked_fill(~valid[:, :, 0][:, None, None, :], float("-inf"))
            mask = (bias[None] + pad).reshape(B * self.heads, W, W)
            z = self.time(f, mask=mask)
        else:
            z = self.time(f, src_key_padding_mask=~valid[:, :, 0])
        cl = self.cls(z) if self.aux else None
        hl = self.hip(torch.cat([z, cl.softmax(-1)], -1) if self.aux else z)
        dl = self.delta(torch.cat([z, hl.softmax(-1)], -1))
        return (hl, dl, cl) if with_cls else (hl, dl)


def soft_labels(deg: torch.Tensor, centres: torch.Tensor = CENTRES) -> torch.Tensor:
    d = torch.remainder(centres.to(deg.device) - deg[..., None] + 180.0, 360.0) - 180.0
    w = torch.exp(-0.5 * (d / LABEL_SIGMA) ** 2)
    return w / w.sum(-1, keepdim=True)


def circconv(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Distribution of hip + delta: p over CENTRES, q over DELTA_CENTRES, result over CENTRES.

    CENTRES[i] + DELTA_CENTRES[j] = CENTRES[i + j - N_BINS / 2] (mod 360), so the circular convolution is rolled
    by half the bins.
    """
    out = torch.fft.irfft(torch.fft.rfft(p, dim=-1) * torch.fft.rfft(q, dim=-1), n=N_BINS, dim=-1)
    return torch.roll(out, shifts=-(N_BINS // 2), dims=-1).clamp_min(1e-8)


def expected_angle(p: torch.Tensor) -> torch.Tensor:
    r = torch.deg2rad(CENTRES.to(p.device))
    return torch.rad2deg(torch.atan2((p * torch.sin(r)).sum(-1), (p * torch.cos(r)).sum(-1)))


def _wrapt(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + 180.0, 360.0) - 180.0


# ---------------------------------------------------------------------------------------------------- training

def _targets(df: pd.DataFrame, mts: dict) -> dict:
    out = {}
    for m, g in df.groupby("match_id"):
        mt = mts[m]
        cols = g.player_id.map(lambda i: mt.index[int(i)]).to_numpy()
        out[m] = dict(row=g.index.to_numpy(), t=torch.tensor(g.frame.to_numpy()), p=torch.tensor(cols),
                      hip=torch.tensor(g.hip.to_numpy(np.float32)), head=torch.tensor(g["head"].to_numpy(np.float32)),
                      w=torch.tensor(g["_w"].to_numpy(np.float32) if "_w" in g else np.ones(len(g), np.float32)),
                      cls=torch.tensor(g["_cls"].to_numpy(np.int64) if "_cls" in g else np.full(len(g), -1)))
    return out


def _batches(tg: dict, batch: int, rng: np.random.Generator):
    perms = {m: torch.tensor(rng.permutation(len(d["t"]))) for m, d in tg.items()}
    keys = [(m, i) for m, d in tg.items() for i in range(0, len(d["t"]), batch)]
    rng.shuffle(keys)
    for m, i in keys:
        idx = perms[m][i: i + batch]
        d = tg[m]
        yield m, {k: d[k][idx] for k in ("t", "p", "hip", "head", "w", "cls")}


def _loss(hl, dl, hip, head, w=None):
    """hl, dl: (..., N_BINS) logits; hip, head: (...) relative labels, NaN = no label; w: (...) sample weights."""
    ok_h, ok_d = torch.isfinite(hip), torch.isfinite(head) & torch.isfinite(hip)
    w = torch.ones_like(hip) if w is None else w

    def wmean(v, ok):
        return (w[ok] * v).sum() / w[ok].sum()

    loss = torch.zeros((), device=hl.device)
    if ok_h.any():
        loss = loss - wmean((soft_labels(hip[ok_h]) * hl[ok_h].log_softmax(-1)).sum(-1), ok_h)
    if ok_d.any():
        delta = _wrapt(head[ok_d] - hip[ok_d])
        loss = loss - wmean((soft_labels(delta, DELTA_CENTRES) * dl[ok_d].log_softmax(-1)).sum(-1), ok_d)
        ph = circconv(hl[ok_d].softmax(-1), dl[ok_d].softmax(-1))
        loss = loss - 0.5 * wmean((soft_labels(head[ok_d]) * ph.log()).sum(-1), ok_d)
    return loss


def _step_loss(model, mt, t, p, hip, head, cfg: Config, mirror: bool, w=None, cls=None):
    x, valid, r, lab = window(mt, t, p, cfg)
    if cfg.seq2seq and lab is not None:
        hip_w, head_w = lab[..., 0], lab[..., 1]
    else:
        hip_w = torch.full(valid.shape[:2], float("nan"), device=x.device)
        head_w = hip_w.clone()
        hip_w[:, cfg.past], head_w[:, cfg.past] = hip, head
    hip_w, head_w = _wrapt(hip_w - r[:, None]), _wrapt(head_w - r[:, None])
    if mirror:
        x = x.clone()
        x[..., MIRROR_IDX] *= -1
        hip_w, head_w = -hip_w, -head_w
    hl, dl, cl = model(x, valid, with_cls=True)
    ww = None if w is None else w[:, None].expand_as(hip_w)
    loss = _loss(hl, dl, hip_w, head_w, ww)
    if cfg.aux and cls is not None and (cls >= 0).any():
        ok = cls >= 0  # class of the target frame (mirror-invariant)
        loss = loss + cfg.aux * F.cross_entropy(cl[:, cfg.past][ok], cls[ok])
    return loss


@torch.no_grad()
def predict(model, mts: dict, df: pd.DataFrame, cfg: Config, batch: int = 2048) -> pd.DataFrame:
    """Angles (deg, normalised frame), confidences and the full hip / head distributions for the rows of ``df``."""
    model.eval()
    tg = _targets(df, mts)
    rows, dists = [], []
    for m, d in tg.items():
        mt = mts[m]
        dev = mt.xy.device
        for i in range(0, len(d["t"]), batch):
            t, p = d["t"][i: i + batch].to(dev), d["p"][i: i + batch].to(dev)
            x, valid, r, _ = window(mt, t, p, cfg)
            hl, dl = model(x, valid)
            ph, pdl = hl[:, cfg.past].softmax(-1), dl[:, cfg.past].softmax(-1)
            phead = circconv(ph, pdl)
            # back from the reference frame: shift the distributions by r (nearest bin) for storage
            shift = torch.round(r / BIN_DEG).long()
            idx = (torch.arange(N_BINS, device=dev)[None, :] - shift[:, None]) % N_BINS
            ph_abs, phead_abs = ph.gather(1, idx), phead.gather(1, idx)
            rows.append(pd.DataFrame({
                "row": d["row"][i: i + batch], "match_id": m, "frame": t.cpu().numpy(),
                "hip_pred": _wrapt(expected_angle(ph) + r).cpu().numpy(),
                "head_pred": _wrapt(expected_angle(phead) + r).cpu().numpy(),
                "hip_conf": ph.max(-1).values.cpu().numpy(),
                "head_conf": phead.max(-1).values.cpu().numpy(),
            }))
            dists.append((d["row"][i: i + batch], ph_abs.cpu().numpy().astype(np.float16), phead_abs.cpu().numpy().astype(np.float16)))
    out = pd.concat(rows).set_index("row").reindex(df.index)
    out["player_id"] = df.player_id
    order = np.concatenate([r for r, _, _ in dists])
    pos = pd.Series(np.arange(len(order)), index=order).reindex(df.index).to_numpy()
    out.attrs["hip_dist"] = np.concatenate([h for _, h, _ in dists])[pos]
    out.attrs["head_dist"] = np.concatenate([h for _, _, h in dists])[pos]
    return out


def calibration(dist: np.ndarray, true_deg: np.ndarray, levels=(0.5, 0.9)) -> dict:
    """Coverage of the highest-density sets holding ``level`` of the predicted mass (expected value when the set
    is completed with a fraction of its last bin, so a calibrated model gives ``level``)."""
    ok = np.isfinite(true_deg)
    dist, true_deg = dist[ok].astype(np.float32), true_deg[ok]
    dist = dist / dist.sum(1, keepdims=True)
    n = len(true_deg)
    b = np.clip(((true_deg + 180.0) // BIN_DEG).astype(int), 0, N_BINS - 1)
    order = np.argsort(-dist, axis=1)
    cum = np.take_along_axis(dist, order, 1).cumsum(1)
    rank = np.argsort(order, axis=1)[np.arange(n), b]
    mass_bin = dist[np.arange(n), b]
    before = cum[np.arange(n), rank] - mass_bin
    return {f"cover{int(lv * 100)}": float(np.clip((lv - before) / np.maximum(mass_bin, 1e-9), 0, 1).mean())
            for lv in levels}


def temper(dist: np.ndarray, T: float) -> np.ndarray:
    """Sharpen (T < 1) or flatten (T > 1) binned distributions: p ** (1 / T), renormalised."""
    q = np.clip(dist.astype(np.float32), 1e-12, None) ** (1.0 / T)
    return q / q.sum(1, keepdims=True)


def fit_temperature(dist: np.ndarray, true_deg: np.ndarray, grid=np.round(np.arange(0.3, 2.01, 0.05), 2)) -> float:
    """Temperature minimising the validation negative log-likelihood of the true bin."""
    ok = np.isfinite(true_deg)
    dist, true_deg = dist[ok], true_deg[ok]
    b = np.clip(((true_deg + 180.0) // BIN_DEG).astype(int), 0, N_BINS - 1)
    nll = [-np.log(temper(dist, T)[np.arange(len(b)), b]).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def _extra_targets(df: pd.DataFrame, cfg: Config) -> dict:
    """Per-row loss weight (_w) and movement class (_cls: 0 forward, 1 side, 2 back, -1 slow / unlabelled)."""
    from orient.duel_eval import motion_class, velocity_dir

    c = motion_class(df.hip, velocity_dir(df), df.speed.to_numpy())
    cls = np.select([c == "forward", c == "side", c == "back"], [0, 1, 2], -1)
    return {"_w": 1.0 + cfg.wdev * (cls >= 1), "_cls": cls}


def train(fold: str, cfg: Config, every: int = 1, device: str | None = None,
          out: Path = Path("outputs/orient/stage2")):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    df = pd.concat([load_samples(m) for m in POSE_MATCHES], ignore_index=True)
    part = assign(df, fold)
    mts = {m: match_tensors(m, dev) for m in POSE_MATCHES}
    for m in POSE_MATCHES:
        attach_labels(mts[m], df[(part == "train") & (df.match_id == m)])
    tr = df[(part == "train") & (df.frame % every == 0)]
    va = df[(part == "val") & (df.frame % 5 == 0)]
    te = df[part == "test"]
    tr = tr.assign(**_extra_targets(tr, cfg))
    model = OrientNet(d_model=cfg.d_model, layers=cfg.layers, dropout=cfg.dropout, recency=cfg.recency,
                      aux=cfg.aux > 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    tg = _targets(tr, mts)
    steps = sum((len(d["t"]) + cfg.batch - 1) // cfg.batch for d in tg.values()) * cfg.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    best, best_state = np.inf, None
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{fold}] {cfg}", flush=True)
    for ep in range(cfg.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for m, b in _batches(tg, cfg.batch, rng):
            b = {k: v.to(dev) for k, v in b.items()}
            loss = _step_loss(model, mts[m], b["t"], b["p"], b["hip"], b["head"], cfg, mirror=bool(rng.random() < 0.5),
                              w=b["w"], cls=b["cls"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        pv = predict(model, mts, va, cfg)
        vh = summary(angular_error(pv.hip_pred, va.hip))["median"]
        vd = summary(angular_error(pv.head_pred, va["head"]))["median"]
        slopes = (f"  slopes {[round(float(v), 3) for v in F.softplus(model.slope_raw)]}" if cfg.recency else "")
        print(f"epoch {ep}: loss {tot / n:.3f}  val median hip {vh:.2f}  head {vd:.2f}  ({time.time() - t0:.0f}s){slopes}", flush=True)
        if vh + vd < best:
            best, best_state = vh + vd, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    tag = f"{fold}_{cfg.tag()}"
    # post-hoc temperature per target, fitted on the validation block (all its frames)
    va_all = df[part == "val"]
    pv = predict(model, mts, va_all, cfg)
    temps = {k: fit_temperature(pv.attrs[f"{k}_dist"], wrap(va_all[k].to_numpy())) for k in ("hip", "head")}
    print(f"temperatures {temps}", flush=True)
    torch.save({"config": asdict(cfg), "state": model.state_dict(), "temps": temps}, out / f"orientnet_{tag}.pt")
    if not len(te):
        return model, None
    pt = predict(model, mts, te, cfg)
    pt["hip"], pt["head"] = te.hip.to_numpy(), te["head"].to_numpy()
    raw = {k: pt.attrs.pop(f"{k}_dist") for k in ("hip", "head")}
    dists = {k: temper(raw[k], temps[k]).astype(np.float16) for k in raw}
    for k in raw:
        pt[f"{k}_conf"] = dists[k].astype(np.float32).max(1)
    pt.to_parquet(out / f"{tag}_test_predictions.parquet", index=False)
    np.savez_compressed(out / f"{tag}_test_distributions.npz", **dists)
    res = dict(fold=fold, **asdict(cfg))
    for k in ("hip", "head"):
        sm = summary(angular_error(pt[f"{k}_pred"], pt[k]))
        true = wrap(pt[k].to_numpy())
        cal = calibration(dists[k], true)
        raw_cal = {f"raw_{a}": b for a, b in calibration(raw[k], true).items()}
        res.update({f"{k}_{a}": b for a, b in {**sm, **cal, **raw_cal}.items() if a != "n"})
        res[f"{k}_T"] = temps[k]
    from orient.duel_eval import evaluate, headline
    res.update(headline(evaluate(te.reset_index(drop=True), pt.hip_pred.to_numpy(), pt.head_pred.to_numpy(), dists)))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    with open(out / "results.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")
    return model, pt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="A")
    ap.add_argument("--horizon", type=int, default=0)
    ap.add_argument("--past", type=int, default=20)
    ap.add_argument("--ref", choices=["none", "motion"], default="none")
    ap.add_argument("--seq2seq", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recency", action="store_true")
    ap.add_argument("--wdev", type=float, default=0.0)
    ap.add_argument("--aux", type=float, default=0.0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    cfg = Config(a.horizon, a.past, a.ref, a.seq2seq, a.epochs, a.batch, a.lr, a.d_model, a.layers, a.dropout, a.seed,
                 a.recency, a.wdev, a.aux)
    train(a.fold, cfg, a.every, a.device)


if __name__ == "__main__":
    main()
