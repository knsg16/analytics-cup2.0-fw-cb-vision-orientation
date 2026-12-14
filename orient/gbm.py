"""Stage 1: LightGBM on hand-made features, predicting (cos, sin) of the orientation.

The angle is predicted relative to a reference direction ``ref``, and every feature vector is turned into that
frame first, so that the trees do not have to learn rotations:

- ``none``: the normalised pitch frame (own team attacking +x).
- ``motion``: the player's movement direction when faster than ``REF_MIN_SPEED``, otherwise the ball direction.
- ``ball``: the ball direction.

The reference's own direction is kept as two extra features (``ref_c``, ``ref_s``), so nothing is lost.
Training rows are thinned to every ``TRAIN_EVERY``-th frame (neighbouring frames are near copies) and doubled by a
left-right mirror.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from orient.dataset import feature_columns, limit_horizon, mirror, wrap

REF_MIN_SPEED = 1.0
TRAIN_EVERY = 3
VAL_EVERY = 5
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0,
              num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), verbose=-1, seed=0)


def reference(df: pd.DataFrame, ref: str) -> np.ndarray:
    ball = np.degrees(np.arctan2(df.ball_y, df.ball_x))
    ball = np.where(np.isfinite(ball), ball, 0.0)
    if ref == "none":
        return np.zeros(len(df))
    if ref == "ball":
        return ball
    if ref == "motion":
        v = np.degrees(np.arctan2(df["v+0_y"], df["v+0_x"]))
        return np.where((df.speed >= REF_MIN_SPEED) & np.isfinite(v), v, ball)
    raise ValueError(ref)


def _rotate(X: pd.DataFrame, ref_deg: np.ndarray) -> pd.DataFrame:
    r = np.deg2rad(ref_deg)
    c, s = np.cos(r), np.sin(r)
    X = X.copy()
    for cx in [c for c in X.columns if c.endswith("_x")]:
        cy = cx[:-2] + "_y"
        if cy in X:
            x, y = X[cx].to_numpy(), X[cy].to_numpy()
            X[cx], X[cy] = c * x + s * y, -s * x + c * y
    return X


def design(df: pd.DataFrame, horizon: int | None, ref: str) -> tuple[pd.DataFrame, np.ndarray]:
    d = limit_horizon(df, horizon)
    r = reference(d, ref)
    X = _rotate(d[feature_columns(d, horizon)], r)
    if ref != "none":
        X["ref_c"], X["ref_s"] = np.cos(np.deg2rad(r)), np.sin(np.deg2rad(r))
    return X, r


@dataclass
class AngleGBM:
    target: str = "hip"
    horizon: int | None = None
    ref: str = "motion"
    params: dict = field(default_factory=lambda: dict(PARAMS))
    models: dict = field(default_factory=dict)
    best_iter: dict = field(default_factory=dict)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, rounds: int = 3000, patience: int = 50):
        tr = train[(train.frame % TRAIN_EVERY == 0) & train[self.target].notna()]
        tr = pd.concat([tr, mirror(tr)], ignore_index=True)
        va = val[(val.frame % VAL_EVERY == 0) & val[self.target].notna()]
        Xtr, rtr = design(tr, self.horizon, self.ref)
        Xva, rva = design(va, self.horizon, self.ref)
        ytr = np.deg2rad(wrap(tr[self.target].to_numpy() - rtr))
        yva = np.deg2rad(wrap(va[self.target].to_numpy() - rva))
        for name, f in (("c", np.cos), ("s", np.sin)):
            dtr = lgb.Dataset(Xtr, f(ytr), categorical_feature=["role"], free_raw_data=False)
            dva = lgb.Dataset(Xva, f(yva), reference=dtr, categorical_feature=["role"])
            m = lgb.train(self.params, dtr, rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(patience, verbose=False)])
            self.models[name], self.best_iter[name] = m, m.best_iteration
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Angle (deg, normalised frame) and confidence (length of the predicted (cos, sin) vector)."""
        X, r = design(df, self.horizon, self.ref)
        c = self.models["c"].predict(X, num_iteration=self.best_iter["c"])
        s = self.models["s"].predict(X, num_iteration=self.best_iter["s"])
        return wrap(np.degrees(np.arctan2(s, c)) + r), np.hypot(c, s)

    def save(self, path) -> None:
        """Two LightGBM text files (``{path}.c.txt``, ``{path}.s.txt``) plus a JSON with the settings."""
        import json
        for k, m in self.models.items():
            m.save_model(f"{path}.{k}.txt", num_iteration=self.best_iter[k])
        with open(f"{path}.json", "w") as fh:
            json.dump(dict(target=self.target, horizon=self.horizon, ref=self.ref), fh)

    @classmethod
    def load(cls, path) -> "AngleGBM":
        import json
        with open(f"{path}.json") as fh:
            g = cls(**json.load(fh))
        for k in ("c", "s"):
            g.models[k] = lgb.Booster(model_file=f"{path}.{k}.txt")
            g.best_iter[k] = None  # saved with only the best iterations
        return g

    def importance(self, top: int = 20) -> pd.Series:
        imp = sum(pd.Series(m.feature_importance("gain"), index=m.feature_name()) for m in self.models.values())
        return (imp / imp.sum()).sort_values(ascending=False).head(top)
