"""Run-in-behind profile: per forward, how many runs in behind he made and what each looked like.

No single score and no ranking - the counts are the result:

``runs``            runs in behind
``central_line``    ... that started central, on the opponent's last line
``out_of_view``     ... that started outside the nearest centre-back's 120 deg field of view (his head)
``cb_must_turn``    ... that started while that centre-back's hips had to turn more than 90 deg to follow
``A`` / ``B``       ... that broke the last line (pass received) / where the break was on but the pass did not
                    come or did not arrive

The table is ordered by ``out_of_view_per10``: runs from outside the centre-back's view per 10 minutes of
attacking time (his team on the ball in the opponent half), the column body pose adds.
"""

from __future__ import annotations

import pandas as pd

from cbattack.frames import STEP

FRAME_S = STEP / 10
MIN_ATTACK_MIN = 15.0  # forwards with less attacking time are left out: a few minutes say little


def profile(fr: pd.DataFrame, runs: pd.DataFrame, names: dict, positions: dict, only: frozenset[str] | None = None,
            min_minutes: float = MIN_ATTACK_MIN) -> pd.DataFrame:
    """One row per forward with at least ``min_minutes`` of attacking time. ``only`` keeps some positions."""
    count = lambda flag: flag.groupby(runs.fw_id).sum()
    p = pd.DataFrame(dict(
        matches=fr.groupby("fw_id").match_id.nunique(), attack_min=fr.groupby("fw_id").size() * FRAME_S / 60,
        on_last_line=fr.groupby("fw_id").stay.mean(),
        runs=runs.groupby("fw_id").size(), central_line=count(runs.central_line), out_of_view=count(runs.out_view == 1),
        both=count(runs.central_line & (runs.out_view == 1)), cb_must_turn=count(runs.near & (runs.cb_must_turn == 1)),
        A=count(runs.outcome == "A"), B=count(runs.outcome == "B"), C=count(runs.outcome == "C"),
    ))
    counts = ["runs", "central_line", "out_of_view", "both", "cb_must_turn", "A", "B", "C"]
    p[counts] = p[counts].fillna(0).astype(int)
    p["runs_per10"] = p.runs / p.attack_min * 10
    p["out_of_view_per10"] = p.out_of_view / p.attack_min * 10
    keep = p.attack_min >= min_minutes
    if only is not None:
        keep &= p.index.map(positions).isin(only)
    p = p[keep].copy()
    p.index.name = "fw_id"
    p.insert(0, "position", p.index.map(positions))
    p.insert(0, "fw", p.index.map(names))
    return p.sort_values(["out_of_view_per10", "runs_per10"], ascending=False).reset_index()


def cb_profile(defending: pd.DataFrame, runs: pd.DataFrame, names: dict, min_minutes: float = MIN_ATTACK_MIN) -> pd.DataFrame:
    """The same runs seen from the centre-back: one row per centre-back with at least ``min_minutes`` of
    defending time (on the pitch while the opponent has the ball in his half).

    ``runs_faced``     runs in behind that started next to him (he was the nearest centre-back, within 10 m)
    ``out_of_view``    ... that started outside his 120 deg field of view
    ``cb_must_turn``   ... that started while his hips had to turn more than 90 deg to follow
    ``A`` / ``B``      ... that broke the last line / where the break was on but the pass did not come or arrive
    """
    r = runs[runs.near]
    count = lambda flag: flag.groupby(r.cb_id).sum()
    p = pd.DataFrame(dict(
        matches=defending.groupby("cb_id").match_id.nunique(), defend_min=defending.groupby("cb_id").frames.sum() * FRAME_S / 60,
        runs_faced=r.groupby("cb_id").size(), out_of_view=count(r.out_view == 1), cb_must_turn=count(r.cb_must_turn == 1),
        A=count(r.outcome == "A"), B=count(r.outcome == "B"),
    ))
    counts = ["runs_faced", "out_of_view", "cb_must_turn", "A", "B"]
    p[counts] = p[counts].fillna(0).astype(int)
    p["runs_faced_per10"] = p.runs_faced / p.defend_min * 10
    p["out_of_view_per10"] = p.out_of_view / p.defend_min * 10
    p = p[p.defend_min >= min_minutes].copy()
    p.index.name = "cb_id"
    p.insert(0, "position", p.index.map(defending.groupby("cb_id").position.agg(lambda s: s.mode().iat[0])))
    p.insert(0, "cb", p.index.map(names))
    return p.sort_values(["out_of_view_per10", "runs_faced_per10"], ascending=False).reset_index()
