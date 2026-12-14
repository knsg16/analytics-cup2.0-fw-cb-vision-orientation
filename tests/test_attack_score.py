import numpy as np
import pandas as pd
import pytest

from cbattack import score

CB = (0.0, 0.0)


def test_view_offset_and_wrap():
    assert score.view_offset(0.0, CB, (5.0, 0.0)) == pytest.approx(0.0)
    assert score.view_offset(170.0, CB, (-5.0, -1.0)) == pytest.approx(21.3, abs=0.1)  # across the +-180 seam
    assert np.isnan(score.view_offset(np.nan, CB, (5.0, 0.0)))


def test_field_of_view_is_120_degrees():
    # centre-back looks along +x: he sees 60 deg either side
    assert score.out_of_view(0.0, CB, (3.0, 1.0)) == 0
    assert score.out_of_view(0.0, CB, (1.0, 1.5)) == 0  # 56 deg
    assert score.out_of_view(0.0, CB, (1.0, 2.0)) == 1  # 63 deg: level with him but out of view
    assert score.out_of_view(0.0, CB, (-2.0, 1.0)) == 1
    assert score.out_of_view(150.0, CB, (-2.0, 1.0)) == 0  # he turned his head
    assert np.isnan(score.out_of_view(np.nan, CB, (-2.0, 1.0)))


def test_offside_line_is_the_second_last_defender():
    x = np.array([[50.0, 30.0, 28.0, np.nan], [20.0, 45.0, 44.0, 10.0]])  # keeper first in row 0, off his line in row 1
    assert score.offside_line(x).tolist() == [30.0, 44.0]


def test_offside_needs_to_be_beyond_line_and_ball_in_the_opponent_half():
    assert score.offside(32.0, 30.0, 10.0)
    assert not score.offside(29.0, 30.0, 10.0)  # level or in front of the line
    assert not score.offside(32.0, 30.0, 35.0)  # behind the ball
    assert not score.offside(-1.0, -5.0, -10.0)  # own half


def test_stay_is_central_and_on_the_line():
    assert score.stay(5.0, 3.0)
    assert not score.stay(28.0, 3.0)  # drifted wide
    assert not score.stay(5.0, 15.0)  # dropped off to receive
    assert score.stay(5.0, -1.0)  # beyond the line still counts as "on it"; offside is flagged separately


def test_wrong_foot_needs_a_moving_forward_and_hips_pointing_away():
    hips, still = 0.0, (0.0, 0.0)
    assert score.wrong_foot(hips, still, (-4.0, 0.0)) == 1  # forward runs behind a set centre-back
    assert score.wrong_foot(hips, still, (4.0, 0.0)) == 0  # runs where the hips point
    assert score.wrong_foot(hips, still, (-1.0, 0.0)) == 0  # forward barely moves
    assert score.wrong_foot(hips, (2.0, 0.0), (-4.0, 0.0)) == 1  # centre-back's arrow goes the other way
    assert score.wrong_foot(hips, (-2.0, 0.0), (-4.0, 0.0)) == 0  # centre-back already moving with him
    assert np.isnan(score.wrong_foot(np.nan, still, (-4.0, 0.0)))


def test_glance_is_looking_at_the_forward_not_the_ball():
    assert score.glance(10.0, 80.0)
    assert not score.glance(10.0, 20.0)  # both in front of him
    assert not score.glance(70.0, 80.0)


def test_ladder_counts_stages_in_order():
    flags = np.array([[1, 1, 0, 1], [0, 1, 1, 1], [1, 1, 1, 1], [1, np.nan, 1, 0]])
    assert score.ladder(flags).tolist() == [2, 0, 4, 1]


def test_new_glances_counts_each_glance_once():
    from cbattack.frames import new_glances

    fr = pd.DataFrame(dict(fw_id=1, cb_id=[7, 7, 7, 7, 8, 8], frame=[0, 2, 4, 10, 12, 14],
                           glance=[True, True, False, True, True, True]))
    # frames 0-2 one glance; 10 a new one (gap); 12 a new one (different centre-back); 14 continues it
    assert new_glances(fr).tolist() == [True, False, False, True, True, False]


def test_reaction_delay_is_time_until_the_centre_back_follows():
    from cbattack.events import reaction_delay

    still, chasing = [0.0, 0.0], [3.0, 0.0]
    assert reaction_delay(np.array([still] * 5 + [chasing] * 5), 0.0) == pytest.approx(0.5)
    assert reaction_delay(np.array([chasing] * 5), 0.0) == 0.0  # already going with him
    assert reaction_delay(np.array([chasing] * 30), 180.0) == 2.0  # going the wrong way throughout: capped


def test_runs_are_spells_of_consecutive_frames_merged_over_short_gaps():
    from cbattack.events import _spells

    frame = np.array([0, 2, 4, 6, 8, 10, 40, 42, 44])
    flag = np.array([True, True, False, True, True, False, True, True, True])
    # 0-2 and 6-8 are 4 frames apart: one run; 40-44 is a new one
    assert _spells(frame, flag) == [(0, 4), (6, 8)]
    assert _spells(np.array([0, 2, 30]), np.array([True, True, True])) == [(0, 1), (2, 2)]  # a jump in frames splits


def test_line_break_outcome_separates_received_possible_and_none():
    from cbattack.events import line_break_outcome

    po = pd.DataFrame(dict(frame_start=[10, 50, 90], frame_end=[20, 60, 99], last_line_break=[True, True, False],
                           targeted=[True, False, True], received=[True, False, True]))
    assert line_break_outcome(po, 5, 25) == ("A", True)  # the line-breaking pass reached him
    assert line_break_outcome(po, 45, 65) == ("B", False)  # it was on, nobody played it
    assert line_break_outcome(po, 85, 99) == ("C", True)  # he got the ball, but no line was broken
    assert line_break_outcome(po, 30, 40) == ("C", False)


def test_profile_counts_runs_and_orders_by_runs_from_outside_the_view():
    from cbattack.profile import profile

    fr = pd.DataFrame(dict(fw_id=[1] * 6000 + [2] * 6000 + [3] * 300, match_id=1, stay=True))  # 5 fps: 20, 20 and 1 attacking minutes
    runs = pd.DataFrame(dict(
        fw_id=[1, 1, 1, 2, 2, 3], central_line=[True, True, False, True, True, True], out_view=[1, 0, np.nan, 1, 1, 1],
        near=True, cb_must_turn=[1, 0, 0, 0, np.nan, 1], outcome=["A", "B", "C", "C", "C", "C"]))
    p = profile(fr, runs, {1: "a", 2: "b", 3: "c"}, {1: "CF", 2: "CF", 3: "CF"}, only=frozenset({"CF"}))
    assert p.fw.tolist() == ["b", "a"]  # ordered by runs from outside the view per 10 min; the 1-minute forward is left out
    a = p[p.fw == "a"].iloc[0]
    assert (a.runs, a.central_line, a.out_of_view, a.cb_must_turn, a.A, a.B, a.C) == (3, 2, 1, 1, 1, 1, 1)
    assert p[p.fw == "b"].iloc[0].out_of_view_per10 == pytest.approx(1.0)


def test_pass_lanes_mark_the_frames_he_is_a_strong_option():
    from types import SimpleNamespace

    from cbattack.frames import pass_lanes

    ev = pd.DataFrame(dict(event_type=["passing_option", "passing_option", "player_possession"], player_id=[9, 9, 9],
                           frame_start=[2, 4, 0], frame_end=[5, 6, 9], xpass_completion=[0.4, 0.7, np.nan]))
    lane = pass_lanes(SimpleNamespace(events=ev, trk=SimpleNamespace(n_frames=10)))[9]
    assert np.isnan(lane[[0, 1, 7, 8, 9]]).all()
    assert lane[2:7].tolist() == [0.4, 0.4, 0.7, 0.7, 0.7]  # overlapping options keep the better chance


def test_caught_reads_a_centre_back_committed_to_the_ball():
    nan = np.nan
    # hips must turn > 90 | hips square to the ball (<= 30) | head fixed on the ball (<= 15); NaN only if nothing is known
    got = score.caught([120, 40, 40, 40, nan, nan], [80, 20, 80, 80, nan, nan], [50, 50, 10, 50, 10, nan])
    assert got[:5].tolist() == [1, 1, 1, 0, 1] and np.isnan(got[5])


def test_cb_profile_counts_the_runs_a_centre_back_faced():
    from cbattack.profile import cb_profile

    defending = pd.DataFrame(dict(match_id=[1, 2, 1], cb_id=[7, 7, 8], position=["LCB", "LCB", "RCB"], frames=[6000, 3000, 600]))
    runs = pd.DataFrame(dict(cb_id=[7, 7, 7, 8, 7], near=[True, True, True, True, False], out_view=[1.0, 0.0, np.nan, 1.0, 1.0],
                             cb_must_turn=[1.0, 0.0, 0.0, 1.0, 1.0], outcome=["A", "B", "C", "B", "B"]))
    p = cb_profile(defending, runs, {7: "x", 8: "y"}, min_minutes=5)
    assert (p.cb.tolist(), p.position.tolist()) == (["x"], ["LCB"])  # the other one defended too little
    row = p.iloc[0]
    assert (row.matches, row.runs_faced, row.out_of_view, row.cb_must_turn, row.A, row.B) == (2, 3, 1, 1, 1, 1)  # the far run is not his
    assert row.runs_faced_per10 == pytest.approx(3 / row.defend_min * 10)


def test_how_a_centre_back_prevented_the_danger():
    from cbattack.defend import how_prevented

    #                        received, forward got ahead, centre-back ran fast
    assert how_prevented([True, False, False, False, False], [True, False, False, True, True], [True, True, False, True, False]).tolist() == [
        "duel", "alongside", "alongside", "speed", "position"]
