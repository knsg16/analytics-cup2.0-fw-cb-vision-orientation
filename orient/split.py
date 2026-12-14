"""Train / validation / test splits by whole halves, never by random frames.

Folds ``A`` and ``B`` hold out the second half of one pose match (train on the other 1.5 matches); ``L1`` and
``L2`` hold out a whole match (train on the other one) to check how the model carries to unseen teams.
Validation = the last ``VAL_MIN`` minutes of each training first half, with a ``GAP_S`` gap before it so that
look-ahead features never reach across. Halves are separated by half-time, and features never cross a period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cbpose.pose import TRACKING_FPS

FOLDS = {
    "A": [(1996435, 2)],
    "B": [(1925299, 2)],
    "L1": [(1996435, 1), (1996435, 2)],
    "L2": [(1925299, 1), (1925299, 2)],
    "full": [],  # no test: final models for the other matches (validation still held out for stopping / temperature)
}
VAL_MIN = 15
GAP_S = 30


def assign(df: pd.DataFrame, fold: str) -> pd.Series:
    """'train' / 'val' / 'test' / 'gap' for every row of a multi-match sample table."""
    test = pd.Series(False, index=df.index)
    for m, per in FOLDS[fold]:
        test |= (df.match_id == m) & (df.period == per)
    part = pd.Series("train", index=df.index)
    part[test] = "test"
    for m in df.match_id.unique():
        first = (df.match_id == m) & (df.period == 1) & ~test
        if not first.any():
            continue
        end = df.loc[first, "frame"].max()
        val_start = end - VAL_MIN * 60 * TRACKING_FPS
        part[first & (df.frame > val_start)] = "val"
        part[first & (df.frame > val_start - GAP_S * TRACKING_FPS) & (df.frame <= val_start)] = "gap"
    return part


def describe(df: pd.DataFrame, part: pd.Series) -> pd.DataFrame:
    return df.groupby([df.match_id, df.period, part.rename("part")]).size().unstack(fill_value=0)


if __name__ == "__main__":
    from orient.dataset import POSE_MATCHES, load_samples
    d = pd.concat([load_samples(m) for m in POSE_MATCHES], ignore_index=True)
    for f in FOLDS:
        print(f, "\n", describe(d, assign(d, f)), "\n")
    _ = np  # keep numpy import for callers that extend splits
