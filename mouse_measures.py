"""Trial-level measures of ONE mouse trajectory: from the moment the options appear to the click on an option.

Used by GRTv3_ada_EN.py (the lab program computes them after every trial) and by
online/pavlovia_to_grt_calib_csv.py (the online page records only the raw samples). One implementation, so that the
lab and the online numbers mean the same thing. numpy only: no PsychoPy, no scipy.

    m = measures(x, y, t, targets={"UR": (7.07, 7.07), ...}, chosen="UL")

Input: x, y in DEGREES of visual angle (y upwards, (0, 0) = screen centre = the start button), t in SECONDS counted
from the onset of the options, one entry per recorded sample, t not decreasing. The first sample is the cursor's
position when the options appear, the last one its position at the click (or at the answer limit).

How a sample list is read: the cursor STAYS where a sample put it until the next sample (a browser reports a position
only when the mouse moves; a per-frame recording repeats the position). Everything that needs time (pauses, speed) is
therefore computed on a 10 ms grid filled by "last sample so far", which makes the two kinds of recording comparable.

What is returned (None where it cannot be computed, e.g. the cursor never moved):

  timing        rt              last sample's time: onset of the options -> click                                (s)
                init_time       onset -> the first sample farther than INIT_DIST from the starting position      (s)
                                = how long the participant waited before starting to move
                move_time       rt - init_time                                                                    (s)
                pause_time      total time AFTER init_time in which the cursor stood still: moved less than
                                PAUSE_DIST within PAUSE_WIN                                                       (s)
                n_pauses        number of separate such stretches
                hesitation      init_time + pause_time: all the time spent not moving                            (s)
  shape         path_len        length of the path                                                               (deg)
                straight_len    distance from the first to the last sample                                       (deg)
                MAD             largest perpendicular distance from the straight line first -> last sample       (deg)
                MAD_time        when it was reached                                                              (s)
                MAD_side        +1 = that point lies to the left of the direction of travel, -1 = to the right
                AD              mean perpendicular distance over 101 equally spaced time points                  (deg)
                AUC             area between the path and that straight line (unsigned sum of both sides)        (deg^2)
                x_flips, y_flips  changes of direction along x / along y that are larger than FLIP_DIST
  speed         vel_max         highest speed on the 10 ms grid, smoothed over 50 ms                             (deg/s)
                vel_max_time    when                                                                              (s)
  options       init_angle      direction of travel when the cursor is first HEAD_DIST away from the start
                                (degrees, 0 = right, 90 = up)
                init_slot       the option whose direction is closest to init_angle: where the hand first headed
                changed_mind    1 if init_slot is not the chosen option, 0 if it is (None without a choice)
                closest_<slot>  smallest distance ever reached to the centre of each option                      (deg)
  recording     mt_n            number of samples
                mt_hz           median sampling rate while moving (1 / median interval between samples)          (Hz)

MAD, AD and AUC follow the usual mouse-tracking definitions (Freeman & Ambady 2010; Kieslich et al. 2019, the mousetrap
R package: deviation from the idealised straight path from the first to the last point). init_time corresponds to
mousetrap's initiation_time with a distance threshold; pause_time is NOT mousetrap's idle_time (which includes the time
before initiation): here the two parts are kept apart and `hesitation` is their sum. The thresholds below are choices
made for this experiment (2026-12-17, DECISIONS 39), not standards.

For analyses of WHOLE trajectories rather than one number per trial: resample() (a regular time grid), time_normalise()
(101 points) and to_target_frame() / side_of() (every trial turned so that its option lies straight ahead, deviation to
the left positive). These are the preparation steps of Frame, Houpt & Johnson (2021), "Functional analysis of
trajectories from multiple devices during a preferential choice task"; the functional ANOVA itself is not here.
"""
import math

import numpy as np

INIT_DIST = 0.30        # deg from the starting position: beyond this the movement has started
PAUSE_WIN = 0.10        # s
PAUSE_DIST = 0.05       # deg: less net movement than this within PAUSE_WIN = standing still
FLIP_DIST = 0.30        # deg: a reversal along one axis counts only if it is larger than this
HEAD_DIST = 2.0         # deg from the start: where the initial direction is read
GRID = 0.01             # s
N_NORM = 101            # time-normalised points (Spivey, Grosjean & Knoblich 2005)

KEYS = ["rt", "init_time", "move_time", "pause_time", "n_pauses", "hesitation", "path_len", "straight_len", "MAD", "MAD_time", "MAD_side",
        "AD", "AUC", "x_flips", "y_flips", "vel_max", "vel_max_time", "init_angle", "init_slot", "changed_mind", "mt_n", "mt_hz"]


def _hold(t, v, grid):
    """v at the grid times, each grid time taking the last sample at or before it."""
    idx = np.searchsorted(t, grid, side="right") - 1
    return v[np.clip(idx, 0, len(v) - 1)]


def _flips(v, thr):
    """Reversals of direction along one axis, ignoring wiggles smaller than thr: a reversal is counted when the value
    has come back by more than thr from the extreme reached in the current direction."""
    n, direction, extreme = 0, 0, v[0]
    for a in v[1:]:
        if direction == 0:
            if abs(a - extreme) > thr:
                direction, extreme = (1 if a > extreme else -1), a
        elif (a - extreme) * direction > 0:
            extreme = a
        elif abs(a - extreme) > thr:
            n, direction, extreme = n + 1, -direction, a
    return n


def measures(x, y, t, targets, chosen=None):
    x, y, t = (np.asarray(v, dtype=float) for v in (x, y, t))
    out = {k: None for k in KEYS}
    out.update({f"closest_{s}": None for s in targets})
    out["mt_n"] = int(len(t))
    if len(t) == 0:
        return out
    if len(x) != len(t) or len(y) != len(t) or np.any(np.diff(t) < 0):
        raise ValueError("x, y, t must have the same length and t must not decrease")
    p = np.column_stack([x, y])
    start, end, rt = p[0], p[-1], float(t[-1])
    out["rt"] = rt
    for s, c in targets.items():
        out[f"closest_{s}"] = float(np.min(np.hypot(*(p - np.asarray(c, float)).T)))
    dist0 = np.hypot(*(p - start).T)
    moved = np.flatnonzero(dist0 > INIT_DIST)
    seg = np.hypot(*np.diff(p, axis=0).T) if len(t) > 1 else np.zeros(0)
    out["path_len"] = float(seg.sum())
    out["straight_len"] = float(np.hypot(*(end - start)))
    if len(moved) == 0:                                      # the cursor never left the start: all of rt is hesitation
        out.update(pause_time=0.0, n_pauses=0, hesitation=rt, x_flips=0, y_flips=0)
        return out
    init = float(t[moved[0]])
    out.update(init_time=init, move_time=rt - init)
    dt = np.diff(t)[seg > 0]
    out["mt_hz"] = float(1.0 / np.median(dt)) if len(dt) and np.median(dt) > 0 else None

    # ---- pauses and speed on the 10 ms grid ----
    grid = np.arange(0.0, rt + GRID / 2, GRID)
    g = np.column_stack([_hold(t, x, grid), _hold(t, y, grid)])
    w = int(round(PAUSE_WIN / GRID))
    still = np.zeros(len(grid), bool)
    if len(grid) > w:
        net = np.hypot(*(g[w:] - g[:-w]).T)
        for i in np.flatnonzero(net < PAUSE_DIST):
            still[i:i + w + 1] = True
    still &= grid >= init                                    # the wait before the first movement is init_time, not a pause
    out["pause_time"] = float(still.sum() * GRID)
    out["n_pauses"] = int(np.sum(still[1:] & ~still[:-1]) + (1 if still[0] else 0))
    out["hesitation"] = init + out["pause_time"]
    k = int(round(0.05 / GRID))
    if len(grid) > k:
        speed = np.hypot(*(g[k:] - g[:-k]).T) / (k * GRID)
        out["vel_max"] = float(speed.max())
        out["vel_max_time"] = float(grid[int(speed.argmax())] + k * GRID / 2)

    # ---- deviation from the straight line first -> last sample ----
    L = out["straight_len"]
    if L > 1e-9:
        u = (end - start) / L
        perp = (p[:, 0] - start[0]) * (-u[1]) + (p[:, 1] - start[1]) * u[0]          # > 0: left of the direction of travel
        along = (p - start) @ u
        i = int(np.argmax(np.abs(perp)))
        out.update(MAD=float(abs(perp[i])), MAD_time=float(t[i]), MAD_side=int(np.sign(perp[i])) if abs(perp[i]) > 1e-12 else 0)
        tn = np.linspace(t[0], rt, N_NORM)
        out["AD"] = float(np.mean(np.abs(np.interp(tn, t, perp)))) if rt > t[0] else 0.0
        out["AUC"] = float(np.sum(np.abs((perp[1:] + perp[:-1]) / 2.0 * np.diff(along))))
    out["x_flips"], out["y_flips"] = _flips(x, FLIP_DIST), _flips(y, FLIP_DIST)

    # ---- where the hand first headed ----
    far = np.flatnonzero(dist0 >= min(HEAD_DIST, dist0.max()))
    v = p[far[0]] - start
    ang = math.degrees(math.atan2(v[1], v[0])) % 360.0
    out["init_angle"] = float(ang)

    def gap(c):
        a = math.degrees(math.atan2(c[1] - start[1], c[0] - start[0])) % 360.0
        return min(abs(a - ang), 360.0 - abs(a - ang))
    out["init_slot"] = min(targets, key=lambda s: gap(targets[s]))
    if chosen is not None:
        out["changed_mind"] = int(out["init_slot"] != chosen)
    return out


def resample(x, y, t, hz=60.0, t_end=None):
    """The trajectory on a regular time grid (0, 1/hz, 2/hz, ... up to the last sample, or to t_end), each grid time
    taking the last sample at or before it: what a fixed-rate recording would have stored. Makes the online recording
    (one sample per pointer event, uneven in time) the same kind of series as the lab's (one sample per frame), which
    is what an analysis of whole trajectories over real time needs, e.g. the functional ANOVA of Frame, Houpt &
    Johnson (2021), whose data were positions at 60 Hz. Returns (x, y, t) as arrays."""
    x, y, t = (np.asarray(v, dtype=float) for v in (x, y, t))
    end = float(t[-1]) if t_end is None else float(t_end)
    grid = np.arange(0.0, end + 0.5 / hz, 1.0 / hz)
    return _hold(t, x, grid), _hold(t, y, grid), grid


def time_normalise(x, y, t, n=N_NORM):
    """The trajectory at n equally spaced moments between its first and its last sample, positions interpolated linearly
    (Spivey, Grosjean & Knoblich 2005; 101 points by convention). For averaging trajectories of different durations;
    it throws the durations away, so use resample() when time itself matters. Returns (x, y) as arrays."""
    x, y, t = (np.asarray(v, dtype=float) for v in (x, y, t))
    tn = np.linspace(t[0], t[-1], n)
    return np.interp(tn, t, x), np.interp(tn, t, y)


def to_target_frame(x, y, target, start=None):
    """The trajectory re-expressed relative to ONE option, so that trials towards different corners can be compared and
    averaged (the "shift the origin, mirror, rotate" preparation of Frame, Houpt & Johnson 2021, for four corners
    instead of two): the origin is moved to the starting position (the first sample unless `start` is given) and the
    axes are turned so that
        along = distance covered in the direction of `target`'s centre        (deg; it ends near the target's distance)
        perp  = deviation from the straight path to it, > 0 to the LEFT of that direction, < 0 to the right     (deg)
    `perp` over time is the function their functional ANOVA analyses; its largest absolute value is the usual MAD when
    `target` is the chosen option. Which competitor lies to the left and which to the right depends on the corner:
    seen from the centre, going to UR the option on the left is UL and on the right BR (and so on round the square),
    see side_of(). Returns (along, perp) as arrays."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sx, sy = (x[0], y[0]) if start is None else start
    dx, dy = target[0] - sx, target[1] - sy
    L = math.hypot(dx, dy)
    if L < 1e-12:
        raise ValueError("the target is at the starting position")
    ux, uy = dx / L, dy / L
    return (x - sx) * ux + (y - sy) * uy, (x - sx) * (-uy) + (y - sy) * ux


def side_of(targets, chosen, start=(0.0, 0.0)):
    """For every other option: on which side of the straight path start -> `chosen` its centre lies (+1 left, -1 right,
    0 straight behind or ahead). With it the sign of `perp` from to_target_frame() can be read as "towards option X"."""
    out = {}
    for s_, c in targets.items():
        if s_ == chosen:
            continue
        _, perp = to_target_frame([start[0], c[0]], [start[1], c[1]], targets[chosen], start)
        out[s_] = 0 if abs(perp[1]) < 1e-9 else int(np.sign(perp[1]))
    return out


def columns(targets):
    """The names measures() returns, in a fixed order (for a data file's header)."""
    return KEYS + [f"closest_{s}" for s in targets]


# ---- the answer procedure of the lab program, frame by frame (DECISIONS 40) ----
# GRTv3_ada_EN.py polls the mouse once per screen refresh. The two classes below hold the logic of that polling, so
# that it can be tested without PsychoPy; the online page has the same rules written for browser events
# (online/grt_calib/experiment.js: startHold, maybeCue, clickOption).

class HoldTracker:
    """The press on the start circle, before the options appear.

    update(x, y, down, cue_on, t=None) is called once per frame with the pointer (deg), whether the left button is down,
    and whether the cue item is on the screen. It returns True while the button is HELD ON THE CIRCLE: the press began
    on the circle, the button has not been let go since, and the pointer is on the circle now.

      press_t   time of the first press that began on the circle (the caller's t; None = never)
      ignored   presses that began off the circle (they start nothing)
      broken    times the hold was lost while the cue item was on: the button let go, or the pointer moved off the circle
    """

    def __init__(self, radius):
        self.radius = float(radius)
        self.held, self.out, self.prev_down = False, False, False
        self.press_t, self.ignored, self.broken = None, 0, 0

    def update(self, x, y, down, cue_on, t=None):
        on = math.hypot(x, y) <= self.radius
        if down and not self.prev_down:                  # a new press
            if on:
                self.held = True
                if self.press_t is None:
                    self.press_t = t
            else:
                self.ignored += 1
        if not down:
            if self.held and cue_on:
                self.broken += 1                         # let go while the cue item is on
            self.held = False
        if self.held and not on and not self.out and cue_on:
            self.broken += 1                             # left the circle while the cue item is on
        self.out = not on
        self.prev_down = bool(down)
        return self.ready

    @property
    def ready(self):
        return self.held and not self.out

    @property
    def ok(self):
        """At the options' onset: on the circle, button down, and never lost while the cue item was on."""
        return self.ready and self.broken == 0


class DragAnswer:
    """From the options' onset: the button is still down, the pointer is dragged onto an option, the button is let go
    there, and the option is clicked once to confirm. The CLICK is the answer.

    update(x, y, t, down) is called once per frame; it returns the option's name on the frame of the confirming click,
    else None. `held` says whether the button was held on the start circle when the options appeared: only then is the
    first release the end of a drag.

      release_t, release_slot   when and on which option (None = on none) the held button was first let go
      releases                  how many times a held button was let go before the answer
      clicks_outside            new presses that were on no option (not answers)
    """

    def __init__(self, targets, hit_w, hit_h, held=True, down=None):
        self.targets, self.w, self.h = dict(targets), float(hit_w), float(hit_h)
        self.held = bool(held)
        self.prev_down = bool(held) if down is None else bool(down)   # a button that is down at the onset is not a new press
        self.release_t, self.release_slot, self.releases, self.clicks_outside, self.answer = None, None, 0, 0, None

    def slot_at(self, x, y):
        for name, (cx, cy) in self.targets.items():
            if abs(x - cx) <= self.w / 2 and abs(y - cy) <= self.h / 2:
                return name
        return None

    def update(self, x, y, t, down):
        if self.answer is not None:
            return self.answer
        if self.prev_down and not down and self.held:    # the held button is let go: the drag ends here
            self.releases += 1
            if self.release_t is None:
                self.release_t, self.release_slot = t, self.slot_at(x, y)
            self.held = False
        if down and not self.prev_down:                  # a new press
            slot = self.slot_at(x, y)
            if slot is None:
                self.clicks_outside += 1
            else:
                self.answer = slot
        self.prev_down = bool(down)
        return self.answer

    def drag_ok(self, hold_ok):
        """Held from the circle until the pointer was on an option."""
        return bool(hold_ok and self.release_t is not None and self.release_slot is not None)


def measures_to_release(x, y, t, targets, chosen=None, release_t=None, release_slot=None):
    """measures() on the MOVEMENT only. With the drag procedure the button is let go on the option and the option is
    then clicked to confirm; the stretch between the two is standing on the option, not part of the way there. So when
    the button was let go on an option and an answer was given, the measures run to the release.

    Returns (measures, mt_end, mt_confirm_time):  mt_end = "release" (then mt_confirm_time = release -> click, s),
    "click" (an answer without a release on an option: measures to the last sample) or "limit" (no answer)."""
    if release_t is not None and release_slot is not None and chosen is not None:
        n_keep = sum(1 for v in t if v <= float(release_t) + 1e-9)
        return measures(x[:n_keep], y[:n_keep], t[:n_keep], targets, chosen), "release", float(t[-1]) - float(release_t)
    return measures(x, y, t, targets, chosen), ("click" if chosen is not None else "limit"), None
