import math

import pytest

from cbpose.pose_frames import body_features


def j(x, y, z, err=5.0):
    return {"xyz": [x, y, z], "p90_mae_cm": err}


def standing(bend_deg=0.0):
    """A player facing +x (left side at +y). Thigh 0.45 m and shank 0.42 m keep their length; bending pushes the
    knees forward by ``bend_deg`` on both segments, which lowers the hips."""
    a = math.radians(bend_deg)
    knee_x, knee_z = 0.42 * math.sin(a), 0.08 + 0.42 * math.cos(a)
    hip_z = knee_z + 0.45 * math.cos(a)
    return {
        "lEar": j(0.0, 0.08, 1.65), "rEar": j(0.0, -0.08, 1.65), "nose": j(0.1, 0.0, 1.62),
        "lShoulder": j(0.0, 0.2, 1.45), "rShoulder": j(0.0, -0.2, 1.45),
        "lElbow": j(0.0, 0.22, 1.15), "rElbow": j(0.0, -0.22, 1.15),
        "lWrist": j(0.0, 0.23, 0.9), "rWrist": j(0.0, -0.23, 0.9),
        "neck": j(0.0, 0.0, 1.5), "midHip": j(knee_x - 0.45 * math.sin(a), 0.0, hip_z),
        "lHip": j(knee_x - 0.45 * math.sin(a), 0.1, hip_z), "rHip": j(knee_x - 0.45 * math.sin(a), -0.1, hip_z),
        "lKnee": j(knee_x, 0.12, knee_z), "rKnee": j(knee_x, -0.12, knee_z),
        "lAnkle": j(0.0, 0.14, 0.08), "rAnkle": j(0.0, -0.14, 0.08),
    }


def test_orientation_and_standing_posture():
    f = body_features(standing())
    assert f["head_yaw"] == pytest.approx(0.0, abs=1)
    assert f["shoulder_yaw"] == pytest.approx(0.0, abs=1)
    assert f["hip_yaw"] == pytest.approx(0.0, abs=1)
    assert f["knee_angle"] > 170
    assert f["stance_ratio"] > 0.9
    assert f["lean"] < 5


def test_crouch_lowers_stance_and_bends_knees():
    upright, low = body_features(standing()), body_features(standing(bend_deg=35))
    assert low["stance_ratio"] < upright["stance_ratio"] - 0.15
    assert low["knee_angle"] < upright["knee_angle"] - 20


def test_head_flipped_against_shoulders_is_rejected():
    J = standing()
    J["lEar"], J["rEar"] = J["rEar"], J["lEar"]  # ears swapped -> head yaw 180 deg off the shoulders
    f = body_features(J)
    assert math.isnan(f["head_yaw"]) and f["shoulder_yaw"] == pytest.approx(0.0, abs=1)


def test_noisy_or_missing_joints_give_nan():
    J = standing()
    for k in ("lKnee", "rKnee"):
        J[k]["p90_mae_cm"] = 40.0
    f = body_features(J)
    assert math.isnan(f["stance_ratio"]) and math.isnan(f["knee_angle"])
