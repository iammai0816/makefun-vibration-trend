#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON line with `timestamps`
and `values`, elapsed days) from MAKEFUN_INPUT_DIR and writes a JSON line
with `label` and `onset_time` to MAKEFUN_OUTPUT_DIR, same stem.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python 3 standard library, deterministic
(no randomness, no wall clock, no network), one pass per case.

Method, in brief:
  1. Separate inactive "floor" readings (very low values logged while the
     machine is off) from active readings with a deterministic 2-means split
     on log values, guarded by absolute level and time-pattern tests.
  2. Drop isolated sensor glitches (single readings far from a rolling
     median) from level estimation; they still count as active readings.
  3. Apply the insufficient-data rules (fewer than 15 active readings, or
     active span under 14 days).
  4. Fit piecewise models on log values with prefix sums (constant;
     flat-then-linear; flat-then-flat) and pick the best changepoint.
  5. Classify by what the level does after the changepoint: keeps rising
     (sustained_rise), reaches a plateau (step_stable), peaks then recovers
     (spike_recovery), or nothing persistent (no_change / transient).
  6. A departure confined to the last few readings is insufficient_data
     (rule C); a confirmed change needs >= 7 post-onset readings spanning
     >= 14 days.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (calibrated on the kit's 8 public examples) -------------------
FLOOR_CENTER_MAX = 0.15    # a log-cluster centred below this is floor, not a level
FLOOR_MAX_SMALL = 0.25     # a low cluster whose max is below this may be floor
CLUSTER_GAP_MIN = 0.9      # log separation needed to call two clusters apart
GLITCH_DEV = 0.9           # log distance from rolling median to be a glitch
GLITCH_NEIGHBOUR = 0.45    # neighbours must be this close to their medians
SIGMA_FLOOR = 0.03         # minimum robust noise scale (log units)
CHANGE_FLOOR = 0.12        # minimum level change to call a change (log units)
CHANGE_SIGMA = 3.5         # ... or this many robust sigmas (t-like)
SPIKE_PEAK_LOG = 0.47      # peak must exceed baseline by this (log, ~1.6x)
SPIKE_RECOVER_FRAC = 0.6   # log fraction of the peak excursion recovered
BIC_MARGIN = 10.0          # BIC improvement needed to accept a changepoint


# --- small numeric helpers ---------------------------------------------------

def _median(xs):
    return median(xs)


def _log(v):
    return math.log(v)


# --- floor / active separation ----------------------------------------------

def _kmeans2(vals):
    """Deterministic 2-means on 1-D values. Returns (c_lo, c_hi, split).

    Multi-start (several quantile/min-max inits, keep the lowest total
    within-cluster SSE): a single glitch must not anchor a centre, and a
    floor that dominates the series must still be found."""
    s = sorted(vals)
    n = len(s)
    lo = s[0]
    hi = s[-1]
    if hi - lo < 1e-12:
        return lo, hi, lo
    # Fit the centres on a strided subsample (1-D 2-means needs only a
    # representative slice); the split is applied to the full set by the
    # caller. Keeps the 30k-reading case inside the per-case time cap.
    if n > 2000:
        step = n // 2000
        fit = vals[::step]
    else:
        fit = vals

    def run(c_lo, c_hi):
        for _ in range(60):
            s_lo = 0.0
            n_lo = 0
            s_hi = 0.0
            n_hi = 0
            for v in fit:
                if abs(v - c_lo) <= abs(v - c_hi):
                    s_lo += v
                    n_lo += 1
                else:
                    s_hi += v
                    n_hi += 1
            if n_lo == 0 or n_hi == 0:
                return None
            n_lo_c = s_lo / n_lo
            n_hi_c = s_hi / n_hi
            if abs(n_lo_c - c_lo) < 1e-12 and abs(n_hi_c - c_hi) < 1e-12:
                c_lo, c_hi = n_lo_c, n_hi_c
                break
            c_lo, c_hi = n_lo_c, n_hi_c
        sse = 0.0
        for v in fit:
            d = min(abs(v - c_lo), abs(v - c_hi))
            sse += d * d
        return (sse, c_lo, c_hi)

    inits = [
        (lo, hi),
        (s[max(0, (n - 1) // 10)], s[min(n - 1, (9 * (n - 1)) // 10)]),
        (s[max(0, (n - 1) // 4)], s[min(n - 1, (3 * (n - 1)) // 4)]),
        (s[max(0, (n - 1) // 20)], s[min(n - 1, (n - 1) // 2)]),
        (s[min(n - 1, (n - 1) // 2)], s[min(n - 1, (19 * (n - 1)) // 20)]),
    ]
    best = None
    for a, b in inits:
        if a >= b:
            continue
        r = run(a, b)
        if r is not None and (best is None or r[0] < best[0]):
            best = r
    if best is None:
        return lo, hi, lo
    _sse, c_lo, c_hi = best
    return c_lo, c_hi, (c_lo + c_hi) / 2.0


def _find_floor(ts, ys):
    """Boolean mask over the given points: True where the reading is a low
    inactive (floor) reading.  Recursive: a leading low block that is a
    genuine pre-change baseline is searched again for a floor inside it."""
    n = len(ys)
    mask = [False] * n
    if n < 8:
        return mask
    c_lo, c_hi, split = _kmeans2(ys)
    if c_hi - c_lo < CLUSTER_GAP_MIN:
        return mask
    low = [i for i in range(n) if ys[i] < split]
    high = [i for i in range(n) if ys[i] >= split]
    if not low or not high:
        return mask
    centre_lo = math.exp(c_lo)
    max_lo = math.exp(max(ys[i] for i in low))
    first_high_t = min(ts[i] for i in high)
    recur = any(ts[i] > first_high_t + 1.0 for i in low)
    leading = max(ts[i] for i in low) <= min(ts[i] for i in high) + 1.0
    if centre_lo < FLOOR_CENTER_MAX:
        for i in low:
            mask[i] = True
        return mask
    if max_lo < FLOOR_MAX_SMALL and recur:
        for i in low:
            mask[i] = True
        return mask
    if leading:
        # A genuine pre-change baseline: look for a floor inside it.
        sub_ts = [ts[i] for i in low]
        sub_ys = [ys[i] for i in low]
        sub = _find_floor(sub_ts, sub_ys)
        for k, i in enumerate(low):
            if sub[k]:
                mask[i] = True
        return mask
    # Interleaved low cluster that is neither tiny nor small: it is a
    # genuine baseline/operating level (or a rise split), not a floor.
    # Calling it floor would delete the whole pre-change baseline, so
    # leave it active; isolated low readings are still caught later by
    # the glitch mask.
    return mask


# --- glitches ----------------------------------------------------------------

def _rolling_median(vals, half=3):
    out = []
    n = len(vals)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out.append(_median(vals[a:b]))
    return out


def _glitch_mask(ys):
    """True where a reading is an isolated glitch (far from its rolling
    median while its neighbours are not)."""
    n = len(ys)
    if n < 3:
        return [False] * n
    rm = _rolling_median(ys, 3)
    dev = [abs(ys[i] - rm[i]) for i in range(n)]
    mask = [False] * n
    for i in range(n):
        if dev[i] <= GLITCH_DEV:
            continue
        ok = True
        for j in (i - 1, i + 1):
            if 0 <= j < n and dev[j] > GLITCH_NEIGHBOUR:
                ok = False
                break
        if ok:
            mask[i] = True
    return mask


def _robust_sigma(ys):
    """MAD of residuals from a 5-wide rolling median, scaled; floored."""
    if len(ys) < 5:
        return SIGMA_FLOOR
    rm = _rolling_median(ys, 2)
    res = sorted(abs(ys[i] - rm[i]) for i in range(len(ys)))
    mad = _median(res)
    return max(SIGMA_FLOOR, 1.4826 * mad)


# --- piecewise fits (prefix sums: O(n) for every changepoint) ---------------

def _prefix(ts, ys):
    n = len(ts)
    p1 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        t = ts[i]
        y = ys[i]
        p1[i + 1] = p1[i] + 1.0
        pt[i + 1] = pt[i] + t
        ptt[i + 1] = ptt[i] + t * t
        py[i + 1] = py[i] + y
        pty[i + 1] = pty[i] + t * y
        pyy[i + 1] = pyy[i] + y * y
    return p1, pt, ptt, py, pty, pyy


def _seg(p, a, b):
    """Sums over [a, b)."""
    p1, pt, ptt, py, pty, pyy = p
    return (
        p1[b] - p1[a],
        pt[b] - pt[a],
        ptt[b] - ptt[a],
        py[b] - py[a],
        pty[b] - pty[a],
        pyy[b] - pyy[a],
    )


def _const_sse(s):
    n2, _t, _tt, sy, _ty, syy = s
    if n2 <= 0:
        return 0.0
    v = syy - sy * sy / n2
    return v if v > 0.0 else 0.0


def _lin_sse(s):
    n2, st, stt, sy, sty, syy = s
    if n2 < 2:
        return _const_sse(s)
    den = n2 * stt - st * st
    if abs(den) < 1e-12:
        return _const_sse(s)
    b = (n2 * sty - st * sy) / den
    a = (sy - b * st) / n2
    v = syy - a * sy - b * sty
    return v if v > 0.0 else 0.0


def _fit_models(ts, ys):
    """Best anchored flat-then-linear (rise) and flat-then-flat (step)
    changepoints.

    The rise model anchors its post line at the pre-segment level at the
    changepoint, so the rise must start there: a free-intercept line would
    let the break sit anywhere inside a flat stretch.  Returns
    (sse_const, best_rise, best_step) where each best is
    (sse, j, pre_level, post_level) or None when no split is admissible.
    """
    n = len(ts)
    p = _prefix(ts, ys)
    sse_a = _const_sse(_seg(p, 0, n))
    best_rise = None
    best_step = None
    for j in range(6, n - 6):
        pre = _seg(p, 0, j)
        post = _seg(p, j, n)
        sse_pre = _const_sse(pre)
        pre_level = pre[3] / pre[0] if pre[0] > 0 else 0.0
        # Anchored line: post(t) = pre_level + s * (t - t_j), s >= 0.
        n_post, st, stt, sy, sty, syy = post
        t_j = ts[j]
        su = st - n_post * t_j
        suu = stt - 2.0 * t_j * st + n_post * t_j * t_j
        suy = sty - t_j * sy
        # sum (y - pre_level)^2 over post
        s_res = syy - 2.0 * pre_level * sy + n_post * pre_level * pre_level
        # sum u*(y - pre_level)
        su_res = suy - pre_level * su
        if suu > 1e-12 and su_res > 0.0:
            s_slope = su_res / suu
            sse_post_rise = s_res - su_res * su_res / suu
        else:
            s_slope = 0.0
            sse_post_rise = s_res
        if sse_post_rise < 0.0:
            sse_post_rise = 0.0
        sse_r = sse_pre + sse_post_rise
        if best_rise is None or sse_r < best_rise[0]:
            post_level = sy / n_post if n_post > 0 else 0.0
            best_rise = (sse_r, j, pre_level, post_level)
        sse_s = sse_pre + _const_sse(post)
        if best_step is None or sse_s < best_step[0]:
            n_post = post[0]
            post_level = post[3] / n_post if n_post > 0 else 0.0
            best_step = (
                sse_s,
                j,
                pre_level,
                post_level,
            )
    return sse_a, best_rise, best_step


def _bic(n, sse, k):
    if sse <= 0.0:
        return -1e18
    return n * math.log(sse / n) + k * math.log(n)


# --- spike analysis ----------------------------------------------------------

def _detect_spike(tc, yc, base, sigma):
    """Find a single sustained elevation that peaks and recovers.

    Returns (onset_time, peak_level) or None.  base is the log baseline.
    """
    n = len(tc)
    if n < 10:
        return None
    thr = base + max(3.0 * sigma, 0.15)
    elev = [yc[i] > thr for i in range(n)]
    # Maximal runs of consecutive elevated readings, merging runs
    # separated by at most two non-elevated readings (a single dipping
    # reading inside one event must not split it in two).
    runs = []
    i = 0
    while i < n:
        if not elev[i]:
            i += 1
            continue
        j = i
        while True:
            while j + 1 < n and elev[j + 1]:
                j += 1
            # Look ahead: a short dip followed by more elevation is the
            # same event.
            k = j + 1
            while k < n and not elev[k] and k - j <= 2:
                k += 1
            if k < n and elev[k] and k - j <= 2:
                j = k
                continue
            break
        runs.append((i, j))
        i = j + 1
    if not runs:
        return None
    # The main run: longest, breaking ties by peak.
    best = None
    for i, j in runs:
        peak = max(yc[i : j + 1])
        key = (j - i, peak)
        if best is None or key > best[0]:
            best = (key, i, j, peak)
    _key, i, j, peak = best
    count = j - i + 1
    span = tc[j] - tc[i]
    if count < 5 or span < 2.0:
        return None
    if peak - base < SPIKE_PEAK_LOG:
        return None
    # Recovery: the level after the run must come most of the way back.
    tail = yc[j + 1 :]
    if len(tail) < 4:
        return None
    end_level = _median(tail[-max(4, len(tail) // 4) :])
    if peak - base <= 0.0:
        return None
    recovered = (peak - end_level) / (peak - base)
    if recovered < SPIKE_RECOVER_FRAC:
        return None
    # The run must start from the baseline: a transient sitting on top of
    # an already-elevated level (e.g. just after a step) is not a spike.
    pre_run = yc[max(0, i - 5) : i] if i > 0 else []
    if pre_run:
        pre_level = _median(pre_run)
        if pre_level - base > max(0.15, 2.0 * sigma):
            return None
    # One dominant elevation: no other run reaches most of the excursion.
    # (A recurring operating level sits well below a real spike's peak.)
    for a, b in runs:
        if (a, b) == (i, j):
            continue
        if b - a + 1 < 3:
            continue
        if max(yc[a : b + 1]) >= base + 0.7 * (peak - base):
            return None
    return (tc[i], peak)


# --- onset refinement for a gradual rise -------------------------------------

def _rise_onset(tc, yc, j_fit, sigma):
    """Onset of a gradual rise.

    The baseline may alternate between operating levels; the rise departs
    from the highest one.  Take the pre-change upper envelope as the max
    of a wide rolling median over the fit's pre segment, find where the
    (narrow) smoothed level first stays clearly above that envelope, fit
    a line to the early rising region, and extrapolate it back to the
    envelope.  The regression is sharp for slow rises, where a plain
    "last return to the envelope" lags by days.  Falls back to the last
    return when the regression is unreliable.
    """
    n = len(tc)
    if j_fit < 3 or n < 12:
        return None
    wide = _rolling_median(yc, 5)
    narrow = _rolling_median(yc, 3)
    b_high = max(wide[:j_fit])
    thr = b_high + max(0.06, 2.0 * sigma)
    # Fallback: last time the smoothed level sat at/below the envelope
    # before staying above it.
    last_ret = None
    for k in range(n - 6, -1, -1):
        if narrow[k] <= thr:
            above = sum(
                1 for m in range(k + 1, min(n, k + 6)) if narrow[m] > thr
            )
            if above >= 4:
                last_ret = (tc[k] + tc[k + 1]) / 2.0
                break
    # Regression: first index at/after the fit's break where the smoothed
    # level is clearly above the envelope.
    idx = [i for i in range(j_fit, n) if narrow[i] > b_high + 0.15]
    if len(idx) < 5:
        return last_ret
    a = idx[0]
    b = min(n, a + 25)
    xs = tc[a:b]
    ys = narrow[a:b]
    m = len(xs)
    mx = sum(xs) / m
    my = sum(ys) / m
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return last_ret
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    inter = my - slope * mx
    # Guards: a real rise is steep enough and climbs over the window.
    if slope < 0.015:
        return last_ret
    if ys[-1] - ys[0] < 0.25:
        return last_ret
    onset = (b_high - inter) / slope
    # Do not extrapolate absurdly far back from the rising region.
    if onset < tc[a] - 20.0 or onset > tc[a] + 5.0:
        return last_ret
    if onset < tc[0]:
        return last_ret
    return onset


# --- main classification -----------------------------------------------------

def classify(ts, vs):
    n = len(ts)
    ys = [_log(v) for v in vs]

    # 1. Floor / active split.
    floor = _find_floor(ts, ys)
    act = [i for i in range(n) if not floor[i]]
    # Rule A: fewer than 15 active readings.
    if len(act) < 15:
        return ("insufficient_data", None)
    ta = [ts[i] for i in act]
    ya = [ys[i] for i in act]
    # Rule B: active span under 14 days.
    if ta[-1] - ta[0] < 14.0:
        return ("insufficient_data", None)

    # 2. Glitches out of level estimation (they still count as active).
    gl = _glitch_mask(ya)
    tc = [t for t, g in zip(ta, gl) if not g]
    yc = [y for y, g in zip(ya, gl) if not g]
    if len(tc) < 10:
        return ("insufficient_data", None)
    sigma = _robust_sigma(yc)

    # Baseline from the start of the series: median of the first readings
    # (robust to a restart transient sitting in the first readings, and to
    # a couple of post-onset readings if the change starts early).
    head = yc[:12] if len(yc) >= 12 else yc
    base = _median(head)

    # 3. Piecewise fits.
    sse_a, best_rise, best_step = _fit_models(tc, yc)
    n_c = len(tc)
    change_thr = max(CHANGE_FLOOR, CHANGE_SIGMA * sigma)

    # 4. Spike check (independent of the persistent-change fit).
    spike = _detect_spike(tc, yc, base, sigma)

    # 5. Persistent change from the fits.
    persistent = None  # (kind, j, onset, pre_level, post_level)
    for kind, best, kpar in (("rise", best_rise, 4), ("step", best_step, 3)):
        if best is None:
            continue
        sse, j, pre_level, post_level = best
        level_change = post_level - pre_level
        if level_change < change_thr:
            continue
        if _bic(n_c, sse, kpar) > _bic(n_c, sse_a, 1) - BIC_MARGIN:
            continue
        if persistent is None or sse < persistent[0]:
            persistent = (sse, kind, j, pre_level, post_level)

    # 6. Decide the label.
    label = None
    onset = None
    if persistent is not None:
        _sse, kind, j, pre_level, post_level = persistent
        # A peak that mostly recovers is a spike, even when the fit also
        # sees a persistent change (the post median stays above baseline
        # while the elevation lasts).  Use the pre-segment median as the
        # spike baseline: the fit's mean is dragged down by low readings.
        pre_med = _median(yc[:j]) if j > 0 else pre_level
        sp = _detect_spike(tc, yc, pre_med, sigma)
        if sp is not None:
            label = "spike_recovery"
            onset = sp[0]
        else:
            if kind == "rise":
                # Still rising at the end? Compare the post-onset halves.
                post = yc[j:]
                half = max(3, len(post) // 2)
                first_med = _median(post[:half])
                second_med = _median(post[half:])
                if second_med - first_med > max(0.15, 2.0 * sigma):
                    label = "sustained_rise"
                else:
                    label = "step_stable"
            else:
                label = "step_stable"
            # Onset: the midpoint of the bracket around the changepoint;
            # for a gradual rise, refine via the upper envelope, since the
            # fit's break can sit on an operating-level shift instead.
            lo = tc[j - 1] if j > 0 else tc[0]
            hi = tc[j] if j < n_c else tc[-1]
            onset = (lo + hi) / 2.0
            if label == "sustained_rise":
                refined = _rise_onset(tc, yc, j, sigma)
                if refined is not None:
                    onset = refined
    elif spike is not None:
        label = "spike_recovery"
        onset = spike[0]
    else:
        # No persistent change and no spike. A clear elevation confined to
        # the last few readings is rule C: insufficient_data.
        tail_hit = _tail_rule_c(tc, yc, base, sigma)
        if tail_hit:
            return ("insufficient_data", None)
        return ("no_change", None)

    # 7. Confirmation: a confirmed change needs >= 7 active readings at or
    # after onset spanning >= 14 days, and >= 6 strictly before onset
    # spanning >= 10 days. Otherwise the case is not judgeable.
    pre_n = sum(1 for t in ta if t < onset)
    pre_span = 0.0
    if pre_n >= 2:
        pre_ts = [t for t in ta if t < onset]
        pre_span = pre_ts[-1] - pre_ts[0]
    post_ts = [t for t in ta if t >= onset]
    post_n = len(post_ts)
    post_span = post_ts[-1] - post_ts[0] if post_n >= 2 else 0.0
    if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
        return ("insufficient_data", None)

    if onset < ts[0]:
        onset = ts[0]
    if onset > ts[-1]:
        onset = ts[-1]
    return (label, round(float(onset), 4))


def _tail_rule_c(tc, yc, base, sigma):
    """True when the last 2-5 readings are a clear, non-decaying elevation
    too short to confirm (rule C), and not a restart transient."""
    n = len(tc)
    thr = base + max(0.25, 4.0 * sigma)
    for k in (2, 3, 4, 5):
        if k >= n:
            continue
        tail = yc[n - k :]
        if _median(tail) <= thr:
            continue
        # Nearly all of the tail must be elevated: a single glitch at the
        # very end must not trigger rule C (for k == 2, both readings).
        above = sum(1 for y in tail if y > thr)
        if k == 2:
            if above < 2:
                continue
        elif above < k - 1:
            continue
        if tail[-1] < _median(tail):
            continue  # decaying: a transient, not a departure
        # A restart transient follows a gap or inactive stretch; a rule-C
        # tail does not. Require dense readings just before the tail.
        if n - k - 1 >= 0 and tc[n - k] - tc[n - k - 1] > 7.0:
            continue
        # The tail must be a departure from the level just before it, and
        # that level must itself be the baseline (not the high operating
        # level, and not a rise already under way).
        pre_tail = yc[max(0, n - k - 5) : n - k] if n - k > 0 else []
        if pre_tail:
            if _median(tail) - _median(pre_tail) < max(0.2, 2.0 * sigma):
                continue
            if _median(pre_tail) - base > max(0.25, 3.0 * sigma):
                continue
        mid = (tc[n - k - 1] + tc[n - k]) / 2.0 if n - k - 1 >= 0 else tc[0]
        if tc[-1] - mid < 7.0:
            return True
    return False


# --- io ----------------------------------------------------------------------

def _process(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
    except Exception:
        label, onset = "no_change", None
        _write(out_path, label, onset)
        return
    if len(ts) != len(vs) or len(ts) < 4:
        _write(out_path, "no_change", None)
        return
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "no_change", None
    if label not in LABELS:
        label, onset = "no_change", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            label, onset = "no_change", None
    else:
        onset = None
    _write(out_path, label, onset)


def _write(out_path, label, onset):
    line = json.dumps({"label": label, "onset_time": onset})
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    for name in names:
        stem = name[: -len(".in")]
        _process(
            os.path.join(in_dir, name),
            os.path.join(out_dir, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
