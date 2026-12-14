"""Angular errors, overall and by situation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orient.dataset import wrap

SPEED_BANDS = [0, 1, 2, 3, 5, np.inf]
SPEED_LABELS = ["<1", "1-2", "2-3", "3-5", ">5"]


def angular_error(pred, true) -> np.ndarray:
    return np.abs(wrap(np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)))


def summary(err) -> dict:
    e = np.asarray(err, dtype=float)
    e = e[np.isfinite(e)]
    if not len(e):
        return dict(n=0, median=np.nan, mean=np.nan, within30=np.nan, within45=np.nan)
    return dict(n=len(e), median=float(np.median(e)), mean=float(e.mean()),
                within30=float((e < 30).mean()), within45=float((e < 45).mean()))


def situations(df: pd.DataFrame) -> pd.DataFrame:
    """Columns to break errors down by."""
    return pd.DataFrame({
        "speed": pd.cut(df.speed, SPEED_BANDS, labels=SPEED_LABELS, right=False).astype(str),
        "role": df.role.astype(str),
        "possession": df.possession.map({1: "in", 0: "none", -1: "out"}),
        "on_ball": np.where(df.on_ball > 0, "on_ball", "off_ball"),
        "ball_dist": pd.cut(df.ball_dist, [0, 5, 15, 30, np.inf], labels=["<5", "5-15", "15-30", ">30"]).astype(str),
    }, index=df.index)


def breakdown(df: pd.DataFrame, errors: dict[str, np.ndarray], by: str) -> pd.DataFrame:
    """Median error per model (columns) for each level of one situation (rows)."""
    s = situations(df)[by]
    out = {name: pd.Series(e, index=df.index).groupby(s).median() for name, e in errors.items()}
    t = pd.DataFrame(out)
    t.insert(0, "share", s.value_counts(normalize=True).reindex(t.index))
    return t
