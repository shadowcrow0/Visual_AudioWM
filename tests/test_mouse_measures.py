"""mouse_measures.measures on trajectories whose answer is known by construction."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mouse_measures as M  # noqa: E402

D = 10.0 / math.sqrt(2)
T = {"UR": (D, D), "UL": (-D, D), "BL": (-D, -D), "BR": (D, -D)}                 # the lab's POS (GRTv3_ada_EN.py:2029)


def straight(to, wait=0.4, dur=0.6, hz=100.0):
    """Stand at the centre for `wait`, then go to `to` at constant speed in `dur`. Sampled every 1/hz s."""
    t = np.arange(0, wait + dur + 1e-9, 1.0 / hz)
    f = np.clip((t - wait) / dur, 0, 1)
    return f * to[0], f * to[1], t


def test_straight_movement_after_a_wait():
    x, y, t = straight(T["UR"])
    m = M.measures(x, y, t, T, "UR")
    assert m["rt"] == pytest.approx(1.0) and m["init_time"] == pytest.approx(0.4 + 0.6 * M.INIT_DIST / 10.0, abs=0.012)
    assert m["pause_time"] == 0 and m["n_pauses"] == 0 and m["hesitation"] == pytest.approx(m["init_time"])
    assert m["path_len"] == pytest.approx(10.0) and m["straight_len"] == pytest.approx(10.0)
    assert m["MAD"] == pytest.approx(0, abs=1e-9) and m["AD"] == pytest.approx(0, abs=1e-9) and m["AUC"] == pytest.approx(0, abs=1e-9)
    assert (m["x_flips"], m["y_flips"]) == (0, 0) and m["init_slot"] == "UR" and m["changed_mind"] == 0
    assert m["init_angle"] == pytest.approx(45.0) and m["vel_max"] == pytest.approx(10.0 / 0.6, rel=0.02)
    assert m["closest_UR"] == pytest.approx(0, abs=1e-9) and m["closest_BL"] == pytest.approx(10.0) and m["mt_hz"] == pytest.approx(100.0)


def test_a_stop_on_the_way_is_a_pause_and_adds_to_hesitation():
    # 0.3 s wait, 0.3 s to the half-way point, 0.25 s standing still, 0.3 s to the end
    t = np.arange(0, 1.15 + 1e-9, 0.01)
    f = np.interp(t, [0, 0.3, 0.6, 0.85, 1.15], [0, 0, 0.5, 0.5, 1.0])
    m = M.measures(f * T["UL"][0], f * T["UL"][1], t, T, "UL")
    assert m["n_pauses"] == 1 and m["pause_time"] == pytest.approx(0.25, abs=0.03)
    assert m["hesitation"] == pytest.approx(m["init_time"] + m["pause_time"]) and m["init_time"] == pytest.approx(0.3, abs=0.03)
    assert m["move_time"] == pytest.approx(1.15 - m["init_time"]) and m["MAD"] == pytest.approx(0, abs=1e-9)


def test_event_samples_and_frame_samples_of_the_same_movement_agree():
    """A browser reports a position only when the mouse moves; the lab samples every frame. Same movement, same measures."""
    t = np.arange(0, 1.15 + 1e-9, 0.01)
    f = np.interp(t, [0, 0.3, 0.6, 0.85, 1.15], [0, 0, 0.5, 0.5, 1.0])
    x, y = f * T["BR"][0], f * T["BR"][1]
    keep = np.r_[True, (np.diff(x) != 0) | (np.diff(y) != 0)]          # drop the samples at which nothing moved
    keep[-1] = True
    a, b = M.measures(x, y, t, T, "BR"), M.measures(x[keep], y[keep], t[keep], T, "BR")
    assert keep.sum() < len(t) - 40
    for k in ("rt", "init_time", "pause_time", "hesitation", "path_len", "MAD", "vel_max"):
        assert a[k] == pytest.approx(b[k], abs=0.011), k
    assert a["n_pauses"] == b["n_pauses"] == 1


def test_a_detour_towards_another_option_is_curvature_and_a_change_of_mind():
    # heads to UR for 4 deg, then turns and ends on UL
    pts = np.array([[0, 0], [4 / math.sqrt(2), 4 / math.sqrt(2)], T["UL"]])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    t = np.arange(0, 1.0 + 1e-9, 0.01)
    s = np.interp(t, [0, 0.2, 1.0], [0, 0, seg[-1]])
    x, y = np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])
    m = M.measures(x, y, t, T, "UL")
    assert m["init_slot"] == "UR" and m["changed_mind"] == 1 and m["x_flips"] == 1 and m["y_flips"] == 0
    assert m["MAD"] == pytest.approx(4.0, abs=0.05) and m["MAD_side"] == -1            # the detour lies to the right of the way to UL
    assert m["AUC"] == pytest.approx(0.5 * 10.0 * 4.0, rel=0.02)                       # triangle: base 10 (centre -> UL), height 4
    assert m["closest_UR"] == pytest.approx(6.0, abs=0.05) and m["path_len"] > m["straight_len"]


def test_wiggles_below_the_threshold_are_not_flips():
    t = np.arange(0, 1.0 + 1e-9, 0.01)
    x = np.linspace(0, D, len(t)) + 0.05 * np.sin(40 * t)
    assert M.measures(x, np.linspace(0, D, len(t)), t, T, "UR")["x_flips"] == 0


def test_a_cursor_that_never_moves():
    m = M.measures([0, 0, 0], [0, 0, 0], [0, 1.0, 2.0], T, None)
    assert m["init_time"] is None and m["hesitation"] == 2.0 and m["rt"] == 2.0 and m["MAD"] is None and m["changed_mind"] is None
    assert M.measures([], [], [], T)["mt_n"] == 0
    assert set(M.columns(T)) == set(m)
    with pytest.raises(ValueError):
        M.measures([0, 1], [0, 1], [1.0, 0.5], T)


def test_whole_trajectory_preparation():
    """resample, time_normalise, to_target_frame, side_of: the steps before an analysis of whole trajectories."""
    # the detour trajectory of the test above: heads to UR for 4 deg, then to UL
    pts = np.array([[0, 0], [4 / math.sqrt(2), 4 / math.sqrt(2)], T["UL"]])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    t = np.arange(0, 1.0 + 1e-9, 0.01)
    s = np.interp(t, [0, 0.2, 1.0], [0, 0, seg[-1]])
    x, y = np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])
    along, perp = M.to_target_frame(x, y, T["UL"])
    assert along[0] == perp[0] == 0 and along[-1] == pytest.approx(10.0) and perp[-1] == pytest.approx(0, abs=1e-9)
    assert np.abs(perp).max() == pytest.approx(M.measures(x, y, t, T, "UL")["MAD"]) and perp.min() == pytest.approx(-4.0, abs=0.05)
    side = M.side_of(T, "UL")                                              # going from the centre to UL: BL on the left, UR on the right
    assert side == {"UR": -1, "BL": 1, "BR": 0} and np.sign(perp[np.abs(perp).argmax()]) == side["UR"]      # the detour went towards UR
    assert M.side_of(T, "UR") == {"UL": 1, "BR": -1, "BL": 0}
    # event samples (only when the pointer moved) put back on a 60 Hz grid equal the frame-by-frame recording
    keep = np.r_[True, (np.diff(x) != 0) | (np.diff(y) != 0)]
    keep[-1] = True
    xr, yr, tr = M.resample(x[keep], y[keep], t[keep], hz=100.0)
    assert len(tr) == len(t) and np.allclose(xr, x) and np.allclose(yr, y)
    x60, y60, t60 = M.resample(x, y, t)
    assert len(t60) == 61 and t60[1] == pytest.approx(1 / 60) and x60[0] == 0 and (x60[-1], y60[-1]) == (pytest.approx(T["UL"][0]), pytest.approx(T["UL"][1]))
    xn, yn = M.time_normalise(x, y, t)
    assert len(xn) == 101 and (xn[0], yn[0]) == (0, 0) and xn[-1] == pytest.approx(T["UL"][0])
    with pytest.raises(ValueError):
        M.to_target_frame([0, 1], [0, 1], (0, 0))
