import pytest

from cbpose.pose import facing_deg, ground_offset, pose_to_tracking_frame, tracking_to_pose_frame


def _pair(lx, ly, rx, ry, err=5.0):
    return {"lShoulder": {"xyz": [lx, ly, 0.0], "p90_mae_cm": err}, "rShoulder": {"xyz": [rx, ry, 0.0], "p90_mae_cm": err}}


def test_facing_matches_official_convention():
    # left shoulder at +y, right at -y -> chest faces +x (0 deg), as in pose_orientation.py
    assert facing_deg(_pair(0, 0.2, 0, -0.2), "lShoulder", "rShoulder", (0.15, 0.6), 15) == pytest.approx(0)
    assert facing_deg(_pair(-0.2, 0, 0.2, 0), "lShoulder", "rShoulder", (0.15, 0.6), 15) == pytest.approx(90)


def test_facing_gates():
    assert facing_deg(_pair(0, 0.01, 0, -0.01), "lShoulder", "rShoulder", (0.15, 0.6), 15) is None  # too narrow
    assert facing_deg(_pair(0, 0.2, 0, -0.2, err=40), "lShoulder", "rShoulder", (0.15, 0.6), 15) is None  # too noisy
    assert facing_deg(None, "lShoulder", "rShoulder", (0.15, 0.6), 15) is None


def test_grounding_uses_lowest_foot():
    joints = {"neck": {"xyz": [0, 0, 0.5]}, "lAnkle": {"xyz": [0, 0, -0.85]}, "rHeel": {"xyz": [0, 0, -0.9]}}
    assert ground_offset(joints) == pytest.approx(0.9)


def test_frame_conversion_round_trip():
    for f in (0, 1, 2, 49795, 49918):
        assert pose_to_tracking_frame(tracking_to_pose_frame(f)) == f
