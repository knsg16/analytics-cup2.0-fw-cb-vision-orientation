"""Per-match context: body-pose features (25 fps) joined with tracking, events and match state.

Every row of ``MatchContext.pose`` is one player in one pose frame with joints, plus:
team, event position, whether his team is defending, velocity (from the 10 fps tracking),
direction and distance to the ball, and direction to his own goal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cbpose.data import load_dynamic_events, load_match_meta
from cbpose.pose_frames import load_pose_frames
from cbpose.tracking import MatchTracking, load_match_tracking

DEFENDER_POSITIONS = frozenset({"LCB", "RCB", "CB", "LB", "RB", "LWB", "RWB", "DM", "LDM", "RDM"})
CB_POSITIONS = frozenset({"LCB", "RCB", "CB"})
POSE_FPS = 25


@dataclass
class MatchContext:
    match_id: int
    trk: MatchTracking
    events: pd.DataFrame
    meta: dict
    names: dict
    frames: pd.DataFrame  # pose_frame, frame, period, ball_x, ball_y, possession_team
    pose: pd.DataFrame  # player-frame pose features with context columns
    every: int

    @property
    def fps(self) -> float:
        return POSE_FPS / self.every

    def opponents_xy(self, team_id: int, frames: np.ndarray, exclude_gk: bool = True) -> tuple[np.ndarray, list[int]]:
        """(N, P, 2) tracking positions of the opponents of ``team_id`` at tracking frames, and their ids."""
        ids = [p for p in self.trk.players(team_id=self.trk.opponent(team_id)) if not (exclude_gk and self.trk.position_of.get(p) == "GK")]
        idx = [self.trk.idx(p) for p in ids]
        f = np.clip(frames, 0, self.trk.n_frames - 1)
        return self.trk.xy[f][:, idx], ids


def build_context(match_id: int, every: int = 1) -> MatchContext:
    ev = load_dynamic_events(match_id)
    meta = load_match_meta(match_id)
    trk = load_match_tracking(match_id, events=ev)
    players, frames = load_pose_frames(match_id, every=every)
    home, away = trk.home_team_id, trk.away_team_id
    half_length = meta["pitch_length"] / 2

    frames = frames.copy()
    frames["possession_team"] = frames.possession.map({"home team": home, "away team": away}).fillna(0).astype(int)
    p = players.merge(frames[["pose_frame", "frame", "period", "ball_x", "ball_y", "possession_team"]], on="pose_frame", how="left")
    p = p[p.player_id.map(lambda i: trk.has_player(int(i)))].copy()
    p["team_id"] = p.player_id.map(trk.team_of).astype(int)
    p["position"] = p.player_id.map(trk.position_of)
    p["defending"] = (p.possession_team != 0) & (p.possession_team != p.team_id)

    f = p.frame.clip(0, trk.n_frames - 1).to_numpy()
    col = p.player_id.map(trk._index).to_numpy()
    vel = trk.velocity()
    p["vx"] = vel[f, col, 0].astype("float32")
    p["vy"] = vel[f, col, 1].astype("float32")
    p["speed"] = np.hypot(p.vx, p.vy).astype("float32")

    # a team's own goal lies in the direction its opponent attacks
    opp = np.where(p.team_id == home, away, home)
    dirs = {k: v for k, v in trk.attack_dir.items()}
    attack = np.array([dirs.get((int(o), int(per)), 0) for o, per in zip(opp, p.period)])
    p["goal_x"] = (half_length * attack).astype("float32")
    p["dir_ball"] = np.degrees(np.arctan2(p.ball_y - p.y, p.ball_x - p.x)).astype("float32")
    p["dist_ball"] = np.hypot(p.ball_x - p.x, p.ball_y - p.y).astype("float32")
    p["dir_goal"] = np.degrees(np.arctan2(-p.y, p.goal_x - p.x)).astype("float32")
    p.loc[attack == 0, ["goal_x", "dir_goal"]] = np.nan

    names = {pl["id"]: pl["short_name"] for pl in meta["players"]}
    return MatchContext(match_id=match_id, trk=trk, events=ev, meta=meta, names=names, frames=frames,
                        pose=p.sort_values(["player_id", "pose_frame"], ignore_index=True), every=every)
