"""Stage 0: orientation without learning, the bar a model has to clear.

- ``velocity``: direction of movement; below ``MIN_SPEED`` the last direction he moved in (per player, same half).
- ``ball``: direction of the ball.
- ``opp_goal``: direction of the opponent goal.
- ``switch``: movement when fast, ball when slow; the speed threshold is chosen on training rows.
- head ``hip_to_ball``: the hip estimate turned towards the ball by at most ``HEAD_TURN`` degrees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from orient.dataset import wrap

MIN_SPEED = 1.5
HEAD_TURN = 60.0
SWITCH_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def _deg(x, y):
    return np.degrees(np.arctan2(y, x))


def velocity(df: pd.DataFrame, min_speed: float = MIN_SPEED) -> np.ndarray:
    a = pd.Series(np.where(df.speed >= min_speed, _deg(df["v+0_x"], df["v+0_y"]), np.nan), index=df.index)
    key = [df.match_id, df.player_id, df.period]
    order = df.sort_values(["match_id", "player_id", "period", "frame"]).index
    held = a.loc[order].groupby([k.loc[order] for k in key]).ffill()
    out = held.reindex(df.index)
    return out.fillna(pd.Series(ball(df), index=df.index)).to_numpy()


def ball(df: pd.DataFrame) -> np.ndarray:
    return _deg(df.ball_x, df.ball_y)


def opp_goal(df: pd.DataFrame) -> np.ndarray:
    return _deg(df.opp_goal_x, df.opp_goal_y)


def switch(df: pd.DataFrame, threshold: float) -> np.ndarray:
    v = _deg(df["v+0_x"], df["v+0_y"])
    return np.where(df.speed >= threshold, v, ball(df))


def fit_switch(train: pd.DataFrame, target: str = "hip") -> float:
    errs = {t: np.nanmedian(np.abs(wrap(switch(train, t) - train[target]))) for t in SWITCH_GRID}
    return min(errs, key=errs.get)


def hip_to_ball(df: pd.DataFrame, hip: np.ndarray, max_turn: float = HEAD_TURN) -> np.ndarray:
    d = wrap(ball(df) - hip)
    return wrap(hip + np.clip(d, -max_turn, max_turn))


def all_baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Predictions on ``test`` for the hip and the head, keyed by baseline name."""
    th = fit_switch(train, "hip")
    hip = {"velocity": velocity(test), "ball": ball(test), "opp_goal": opp_goal(test), f"switch@{th}": switch(test, th)}
    best_hip = hip[f"switch@{th}"]
    head = {"ball": ball(test), "hip=switch": best_hip, "hip_to_ball": hip_to_ball(test, best_hip),
            "velocity": hip["velocity"]}
    return {"hip": hip, "head": head}
