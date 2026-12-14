import numpy as np
import pandas as pd
import pytest

from orient.dataset import LOOKAHEAD, feature_columns, limit_horizon, load_samples, mirror, wrap
from orient.evaluate import angular_error
from orient.gbm import _rotate
from orient.split import assign


def test_wrap_and_angular_error():
    assert wrap(190) == pytest.approx(-170)
    assert angular_error([179], [-179])[0] == pytest.approx(2)


def test_mirror_flips_y_components_and_labels_only():
    df = pd.DataFrame({"x": [1.0], "y": [2.0], "v+0_x": [3.0], "v+0_y": [4.0], "speed": [5.0], "hip": [30.0]})
    m = mirror(df)
    assert m.loc[0, ["x", "v+0_x", "speed"]].tolist() == [1.0, 3.0, 5.0]
    assert m.loc[0, ["y", "v+0_y"]].tolist() == [-2.0, -4.0]
    assert m.loc[0, "hip"] == pytest.approx(-30.0)


def test_rotation_into_reference_frame():
    X = pd.DataFrame({"v+0_x": [0.0], "v+0_y": [1.0]})
    r = _rotate(X, np.array([90.0]))
    assert r.loc[0, "v+0_x"] == pytest.approx(1.0) and r.loc[0, "v+0_y"] == pytest.approx(0.0, abs=1e-9)


@pytest.fixture(scope="module")
def samples():
    return load_samples(1925299)


def test_samples_face_where_they_run_when_running(samples):
    fast = samples[samples.speed > 4]
    v = np.degrees(np.arctan2(fast["v+0_y"], fast["v+0_x"]))
    assert np.nanmedian(angular_error(v, fast.hip)) < 20


def test_horizon_drops_future_columns(samples):
    causal = feature_columns(samples, 0)
    assert all(LOOKAHEAD[c] == 0 for c in causal)
    assert "v+0_x" in causal and "v+5_x" not in causal and "to_next_poss" not in causal
    assert "v+5_x" in feature_columns(samples, 5)
    assert limit_horizon(samples, 5).to_next_poss.max() <= 6


def test_folds_hold_out_whole_halves(samples):
    df = pd.concat([samples, samples.assign(match_id=1996435)], ignore_index=True)
    part = assign(df, "A")
    assert (part[(df.match_id == 1996435) & (df.period == 2)] == "test").all()
    assert not (part[df.match_id == 1925299] == "test").any()
    val = df[part == "val"]
    assert (val.period == 1).all() and len(val) > 0


def test_motion_class_matches_b2_thresholds():
    from orient.duel_eval import motion_class
    hip = np.array([10.0, 90.0, 170.0, -100.0, 0.0, np.nan])
    c = motion_class(hip, np.zeros(6), np.array([2, 2, 2, 2, 0.5, 2]))
    assert list(c) == ["forward", "side", "back", "side", "slow", "slow"]


def test_view_bins_match_network():
    pytest.importorskip("torch")
    from orient.seqnet import CENTRES as NET_CENTRES
    from orient.view import CENTRES
    assert np.allclose(CENTRES, NET_CENTRES.numpy())


def test_view_probability_and_frames():
    from orient.view import p_in_view, roll_half_turn
    d = np.zeros((2, 36))
    d[:, 18] = 1.0  # all mass on the bin centred at +5 deg
    p = p_in_view(d, np.array([60.0, 100.0]), half_angle=60)
    assert list(p) == [1.0, 0.0]
    r = roll_half_turn(d, np.array([True, False]))
    assert r[0].argmax() == 0 and r[1].argmax() == 18  # +5 deg turned by 180 -> -175 deg
    assert np.isnan(p_in_view(d[:1], np.array([np.nan]))[0])
