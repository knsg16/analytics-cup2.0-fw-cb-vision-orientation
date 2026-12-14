from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cbpose.metrics import _rle, angdiff, body_shape_frames, ready_stance_frames, retreat_frames
from cbpose.scout import matches_needed


def test_angdiff_wraps():
    assert angdiff(170, -170) == pytest.approx(20)
    assert angdiff(0, 180) == pytest.approx(180)


def test_rle():
    starts, lengths, vals = _rle(np.array([1, 1, 0, 0, 0, 1], bool))
    assert starts.tolist() == [0, 2, 5] and lengths.tolist() == [2, 3, 1] and vals.tolist() == [True, False, True]


def test_matches_needed_spearman_brown():
    # one half at 0.7 already reaches 0.7 -> half a match
    assert matches_needed(0.7) == pytest.approx(0.5)
    assert matches_needed(0.35) > 1
    assert matches_needed(-0.1) == np.inf


def _ctx(rows):
    base = dict(player_id=1, defending=True, period=1, frame=0, x=0.0, y=0.0, goal_x=-52.5, dir_goal=180.0, dist_ball=10.0, dir_ball=0.0,
                head_yaw=0.0, shoulder_yaw=0.0, hip_yaw=0.0, stance_ratio=0.9, foot_spread=0.5, lean=5.0)
    pose = pd.DataFrame([{**base, "pose_frame": i, **r} for i, r in enumerate(rows)])
    return SimpleNamespace(pose=pose, match_id=0, every=1, fps=25.0)


def test_backpedal_vs_turned_run():
    # running towards own goal (-x) at 4 m/s: hips facing the ball (+x) is a backpedal, hips facing -x is a forward run
    ctx = _ctx([dict(vx=-4.0, vy=0.0, speed=4.0, hip_yaw=0.0), dict(vx=-4.0, vy=0.0, speed=4.0, hip_yaw=180.0),
                dict(vx=4.0, vy=0.0, speed=4.0, hip_yaw=0.0)])
    r = retreat_frames(ctx, [1])
    assert len(r) == 2  # the forward-moving frame is not a retreat
    assert r.backpedal.tolist() == [True, False] and r.forward.tolist() == [False, True]
    assert r.ball_in_view.tolist() == [1.0, 1.0]


def test_half_open_body():
    ctx = _ctx([dict(vx=0.0, vy=0.0, speed=0.0, shoulder_yaw=a) for a in (0.0, 45.0, 90.0)])
    b = body_shape_frames(ctx, [1])
    assert b.square.tolist() == [True, False, False] and b.half_open.tolist() == [False, True, False]


def test_ready_stance_needs_ball_close_and_low_speed():
    ctx = _ctx([dict(vx=0.0, vy=0.0, speed=1.0), dict(vx=0.0, vy=0.0, speed=5.0), dict(vx=0.0, vy=0.0, speed=1.0, dist_ball=30.0)])
    assert len(ready_stance_frames(ctx, [1])) == 1


def test_tiers_follow_one_match_reliability():
    from cbpose.scout import tier_of
    assert tier_of(0.85) == "core" and tier_of(0.6) == "developing" and tier_of(0.2) == "experimental" and tier_of(float("nan")) == "experimental"
