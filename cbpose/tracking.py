"""Dense per-match tracking arrays for geometry work.

kloppy is the general-purpose loader. Here we need (frames x players) numpy arrays
that keep SkillCorner's ``is_detected`` flag and the possession group, which the
kloppy DataFrame drops, so the raw JSONL is parsed directly and cached as ``.npz``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cbpose.data import REPO_ROOT, iter_lines, load_dynamic_events, load_match_meta

FPS = 10
CB_POSITIONS = frozenset({"LCB", "RCB", "CB"})
ATTACKER_POSITIONS = frozenset({"CF", "LF", "RF", "LW", "RW", "AM"})
CACHE_DIR = REPO_ROOT / ".cache" / "tracking"


@dataclass
class MatchTracking:
    match_id: int
    period: np.ndarray  # (T,) 1/2, 0 before kick-off
    ball: np.ndarray  # (T, 3) NaN when missing
    possession_team: np.ndarray  # (T,) team id, 0 when nobody has possession
    player_ids: np.ndarray  # (P,)
    xy: np.ndarray  # (T, P, 2) NaN when the player is absent from the frame
    detected: np.ndarray  # (T, P) bool
    team_of: dict[int, int]
    position_of: dict[int, str]
    home_team_id: int
    away_team_id: int
    attack_dir: dict[tuple[int, int], int]  # (team_id, period) -> +1 attacks towards +x, -1 towards -x
    _index: dict[int, int] = field(init=False, repr=False)

    def __post_init__(self):
        self._index = {int(pid): i for i, pid in enumerate(self.player_ids)}

    @property
    def n_frames(self) -> int:
        return self.xy.shape[0]

    def idx(self, player_id: int) -> int:
        return self._index[int(player_id)]

    def has_player(self, player_id: int) -> bool:
        return int(player_id) in self._index

    def players(self, team_id: int | None = None, positions=None) -> list[int]:
        return [
            int(pid)
            for pid in self.player_ids
            if (team_id is None or self.team_of.get(int(pid)) == team_id)
            and (positions is None or self.position_of.get(int(pid)) in positions)
        ]

    def opponent(self, team_id: int) -> int:
        return self.away_team_id if team_id == self.home_team_id else self.home_team_id

    def velocity(self, window: int = 5) -> np.ndarray:
        """(T, P, 2) velocity in m/s from a centred rolling mean of positions."""
        if getattr(self, "_velocity", None) is None or self._velocity[0] != window:
            T, P, _ = self.xy.shape
            flat = pd.DataFrame(self.xy.reshape(T, P * 2))
            smooth = flat.rolling(window, center=True, min_periods=1).mean().to_numpy().reshape(T, P, 2)
            self._velocity = (window, np.gradient(smooth, axis=0) * FPS)
        return self._velocity[1]


def _parse_tracking(match_id: int) -> dict[str, np.ndarray]:
    records = [json.loads(line) for line in iter_lines(f"matches/{match_id}/{match_id}_tracking_extrapolated.jsonl", lfs=True)]
    T = max(r["frame"] for r in records) + 1
    pids = sorted({p["player_id"] for r in records for p in r["player_data"]})
    col = {pid: i for i, pid in enumerate(pids)}
    xy = np.full((T, len(pids), 2), np.nan, dtype=np.float32)
    det = np.zeros((T, len(pids)), dtype=bool)
    ball = np.full((T, 3), np.nan, dtype=np.float32)
    period = np.zeros(T, dtype=np.int8)
    group = np.zeros(T, dtype=np.int8)  # 1 home, 2 away
    for r in records:
        f = r["frame"]
        period[f] = r["period"] or 0
        b = r["ball_data"]
        if b["x"] is not None:
            ball[f] = (b["x"], b["y"], b["z"] if b["z"] is not None else np.nan)
        g = r["possession"]["group"]
        group[f] = 1 if g == "home team" else 2 if g == "away team" else 0
        for p in r["player_data"]:
            j = col[p["player_id"]]
            xy[f, j] = (p["x"], p["y"])
            det[f, j] = bool(p["is_detected"])
    return dict(xy=xy, detected=det, ball=ball, period=period, group=group, player_ids=np.array(pids, dtype=np.int64))


def load_match_tracking(match_id: int, use_cache: bool = True, events: pd.DataFrame | None = None) -> MatchTracking:
    """Load one match as dense arrays. Positions come from Dynamic Events (most frequent per player)."""
    cache = CACHE_DIR / f"{match_id}.npz"
    if use_cache and cache.exists():
        arr = dict(np.load(cache))
    else:
        arr = _parse_tracking(match_id)
        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **arr)

    meta = load_match_meta(match_id)
    events = load_dynamic_events(match_id) if events is None else events
    home, away = meta["home_team"]["id"], meta["away_team"]["id"]
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    position_of = {p["id"]: p["player_role"]["acronym"] for p in meta["players"] if p.get("player_role")}
    position_of.update(events.groupby("player_id").player_position.agg(lambda s: s.mode().iloc[0]).to_dict())

    attack_dir: dict[tuple[int, int], int] = {}
    sides = events.groupby(["team_id", "period"]).attacking_side.agg(lambda s: s.mode().iloc[0])
    for (team, per), side in sides.items():
        attack_dir[(int(team), int(per))] = 1 if side == "left_to_right" else -1
    for per in (1, 2):
        for team in (home, away):
            other = away if team == home else home
            if (team, per) not in attack_dir and (other, per) in attack_dir:
                attack_dir[(team, per)] = -attack_dir[(other, per)]

    group = arr["group"]
    possession_team = np.where(group == 1, home, np.where(group == 2, away, 0)).astype(np.int64)
    return MatchTracking(
        match_id=match_id,
        period=arr["period"].astype(int),
        ball=arr["ball"].astype(float),
        possession_team=possession_team,
        player_ids=arr["player_ids"],
        xy=arr["xy"].astype(float),
        detected=arr["detected"],
        team_of=team_of,
        position_of=position_of,
        home_team_id=home,
        away_team_id=away,
        attack_dir=attack_dir,
    )
