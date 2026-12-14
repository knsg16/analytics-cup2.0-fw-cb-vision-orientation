"""Probability that a target (the ball, the marked opponent, any point) was inside a player's field of view.

The head distribution (36 bins of 10 deg, pitch frame, calibrated) is summed over the bins whose centre lies within
``half_angle`` of the target direction. On the two pose matches this probability is calibrated (predicted 0.2 ->
about 0.2 seen), and player shares of "marked opponent in view" computed from it rank players with Spearman rho
0.90-0.94 against the measured pose (180 deg field, blind-side frames).

    from orient.view import load_predictions, p_in_view
    pred, dist = load_predictions(2017461)
    p = p_in_view(dist["head"], target_deg, half_angle=90)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from orient.dataset import wrap

PRED_DIR = Path("outputs/orient/predictions")
N_BINS = 36
CENTRES = -180.0 + (np.arange(N_BINS) + 0.5) * (360.0 / N_BINS)
FIELDS = {"focus": 30.0, "useful": 60.0, "peripheral": 90.0}  # half angles: 60 / 120 / 180 deg fields


def p_in_view(dist: np.ndarray, target_deg, half_angle: float = 90.0) -> np.ndarray:
    """dist (N, 36) over CENTRES; target_deg (N,) direction from the player to the target. NaN target -> NaN."""
    target = np.asarray(target_deg, dtype=np.float64)
    d = dist.astype(np.float32)
    d = d / d.sum(1, keepdims=True)
    inside = np.abs(wrap(CENTRES[None, :] - np.nan_to_num(target)[:, None])) <= half_angle
    p = (d * inside).sum(1)
    return np.where(np.isfinite(target), p, np.nan)


def roll_half_turn(dist: np.ndarray, flip: np.ndarray) -> np.ndarray:
    """Turn distributions by 180 deg where ``flip`` (normalised frame -> pitch frame for teams attacking -x)."""
    out = dist.copy()
    out[flip] = np.roll(dist[flip], N_BINS // 2, axis=1)
    return out


def load_predictions(match_id: int, pred_dir: Path = PRED_DIR) -> tuple[pd.DataFrame, dict]:
    """The prediction table and its row-aligned head / hip distributions (pitch frame)."""
    pred = pd.read_parquet(pred_dir / f"{match_id}.parquet")
    dist = dict(np.load(pred_dir / f"{match_id}_dist.npz"))
    assert all(len(v) == len(pred) for v in dist.values())
    return pred, dist
