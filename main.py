import json
import math
import os


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n >> 1
    return s[m] if (n & 1) else 0.5 * (s[m - 1] + s[m])


def quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def mad(vals, med=None):
    if len(vals) < 2:
        return 0.0
    if med is None:
        med = median(vals)
    return 1.4826 * median([abs(v - med) for v in vals])


def find_inactive_floor(ts, vs):
    """Return boolean mask `is_active` excluding low inactive floor readings."""
    n = len(vs)
    if n < 4:
        return [True] * n

    sv = sorted(vs)
    # Candidate split thresholds at large multiplicative gaps in the lower half/two-thirds
    best_thresh = None
    best_score = -1.0

    # Check consecutive sorted values for a sharp separation
    for i in range(n - 2):
        lo_v = sv[i]
        hi_v = sv[i + 1]
        if lo_v <= 0.0 or hi_v <= lo_v * 1.35:
            continue
        low_count = i + 1
        high_count = n - low_count
        if high_count < 3:
            continue
        med_low = sv[i >> 1]
        med_high = sv[i + 1 + (high_count >> 1)]
        if lo_v > 0.42 * med_high:
            continue
        ratio = med_high / max(med_low, 1e-12)
        if ratio < 3.0:
            continue
        gap = hi_v / lo_v
        score = gap * math.log(ratio)
        if score > best_score:
            # Verify whether the lower cluster behaves like an inactive floor:
            # either interleaved with upper values, or a tiny/flat sensor floor.
            low_spread = sv[int(0.9 * i)] - sv[int(0.1 * i)]
            is_low = [v <= lo_v + 1e-12 for v in vs]
            transitions = 0
            for j in range(1, n):
                if is_low[j] != is_low[j - 1]:
                    transitions += 1
            interleaved = (
                low_count >= 3
                and transitions >= 3
                and low_spread <= 0.30 * (med_high - med_low)
                and (med_low <= 0.25 or ratio >= 6.0)
            )
            flat_floor = (
                low_count >= 3
                and low_spread <= 0.15 * (med_high - med_low)
                and (med_low <= 0.20 or ratio >= 7.0)
            )
            isolated_floor = (
                low_count <= 2
                and med_low <= 0.12
                and ratio >= 15.0
                and (is_low[0] or is_low[-1])
            )
            if interleaved or flat_floor or isolated_floor:
                best_score = score
                best_thresh = 0.5 * (lo_v + hi_v)

    if best_thresh is None:
        return [True] * n
    return [v > best_thresh for v in vs]


def detect_glitches(ts, vs):
    """Return boolean mask `keep` (False for isolated sensor glitches)."""
    n = len(vs)
    keep = [True] * n
    if n < 5:
        return keep

    lvs = [math.log(max(v, 1e-9)) for v in vs]
    # Global robust difference scale on adjacent readings
    diffs = sorted(abs(lvs[i] - lvs[i - 1]) for i in range(1, n))
    step_scale = max(0.05, 1.4826 * diffs[len(diffs) // 2])

    # Local window median (excluding self) using index radius; fast pre-filter skips smooth points
    r = 4
    for i in range(n):
        li = lvs[i]
        if 0 < i < n - 1:
            if abs(li - lvs[i - 1]) <= 0.42 and abs(li - lvs[i + 1]) <= 0.42:
                continue
        elif i == 0 and abs(li - lvs[1]) <= 0.42:
            continue
        elif i == n - 1 and abs(li - lvs[n - 2]) <= 0.42:
            continue

        left = [lvs[j] for j in range(max(0, i - r), i)]
        right = [lvs[j] for j in range(i + 1, min(n, i + r + 1))]
        if left and right:
            ml = median(left)
            mr = median(right)
            side_diff = abs(ml - mr)
            mid = 0.5 * (ml + mr)
            dev = abs(li - mid)
            mad_l = mad(left, ml) if len(left) >= 2 else step_scale
            mad_r = mad(right, mr) if len(right) >= 2 else step_scale
            loc_mad = max(0.06, 0.5 * (mad_l + mad_r), step_scale)
            if (
                (li > max(ml, mr) + max(0.70, 4.5 * loc_mad)
                 or li < min(ml, mr) - max(0.70, 4.5 * loc_mad))
                and dev > 2.0 * side_diff + 0.55
            ):
                keep[i] = False
        elif i == n - 1 and len(left) >= 4:
            ml = median(left)
            loc_mad = max(0.06, mad(left, ml), step_scale)
            if abs(li - ml) > max(0.9, 5.5 * loc_mad):
                keep[i] = False
        elif i == 0 and len(right) >= 4:
            mr = median(right)
            loc_mad = max(0.06, mad(right, mr), step_scale)
            if abs(li - mr) > max(0.9, 5.5 * loc_mad):
                keep[i] = False

    return keep


def bin_series(ts, vs, bin_width=1.0):
    """Aggregate clean active points into time bins of width `bin_width` days."""
    bins = []
    n = len(ts)
    i = 0
    t0 = ts[0]
    while i < n:
        b_idx = int((ts[i] - t0) / bin_width)
        b_end_t = t0 + (b_idx + 1) * bin_width
        vals = []
        times = []
        while i < n and ts[i] < b_end_t:
            times.append(ts[i])
            vals.append(vs[i])
            i += 1
        bins.append((median(times), median(vals), len(vals)))
    return bins


def theil_sen_slope(xs, ys):
    """O(M^2) for small M (<= 200), subsampled to <= 120 points for speed."""
    m = len(xs)
    if m < 2:
        return 0.0
    if m > 120:
        step = m / 120.0
        idx = [int(k * step) for k in range(120)]
        xs = [xs[j] for j in idx]
        ys = [ys[j] for j in idx]
        m = len(xs)
    slopes = []
    for i in range(m):
        xi = xs[i]
        yi = ys[i]
        for j in range(i + 1, m):
            dx = xs[j] - xi
            if dx > 1e-9:
                slopes.append((ys[j] - yi) / dx)
    return median(slopes) if slopes else 0.0


def count_active_range(ts, t_start, t_end):
    """Count points in [t_start, t_end] via binary search or linear scan."""
    import bisect
    lo = bisect.bisect_left(ts, t_start)
    hi = bisect.bisect_right(ts, t_end)
    return lo, hi


def is_restart_transient_segment(ts_clean, vs_clean, gap_before, b0, sigma0):
    """Check if a short elevated segment right after an inactive gap is a restart transient."""
    if gap_before < 1.2 or len(vs_clean) == 0:
        return False
    # Restart transients decay downward or stay modest right after restart
    if len(vs_clean) == 1:
        return True
    span = ts_clean[-1] - ts_clean[0]
    if span <= 4.0 and vs_clean[-1] <= vs_clean[0] * 1.05:
        return True
    if len(vs_clean) >= 3 and vs_clean[-1] < 0.7 * max(vs_clean) + 0.3 * b0:
        return True
    return False


def classify_series(ts, vs):
    n = len(ts)
    if n < 15:
        return "insufficient_data", None

    active_mask = find_inactive_floor(ts, vs)
    ts_act = [ts[i] for i in range(n) if active_mask[i]]
    vs_act = [vs[i] for i in range(n) if active_mask[i]]

    # Rule A & Rule B (count active glitches; keep active glitch timestamps)
    if len(ts_act) < 15:
        return "insufficient_data", None
    if ts_act[-1] - ts_act[0] < 14.0:
        return "insufficient_data", None

    # Identify active glitches
    clean_mask = detect_glitches(ts_act, vs_act)
    ts_c = [ts_act[i] for i in range(len(ts_act)) if clean_mask[i]]
    vs_c = [vs_act[i] for i in range(len(ts_act)) if clean_mask[i]]

    if len(ts_c) < 12 or ts_c[-1] - ts_c[0] < 14.0:
        return "insufficient_data", None

    # Bin clean active series into ~1-day buckets for fast, density-invariant analysis
    bins = bin_series(ts_c, vs_c, bin_width=1.0)
    bt = [b[0] for b in bins]
    bv = [b[1] for b in bins]
    nb = len(bins)

    if nb < 4:
        return "no_change", None

    # Global robust difference scale from adjacent bin differences
    bdiffs = sorted(abs(bv[i] - bv[i - 1]) for i in range(1, nb))
    med_bdiff = bdiffs[len(bdiffs) // 2] if bdiffs else 0.0

    # Helper: check if an earlier confirmed change exists by scanning candidate onset bins
    import bisect

    best_change = None  # (score, idx_bin, t_onset_approx)
    # Precompute 3-bin rolling median once in O(nb) for spike detection
    roll3 = [median(bv[j : min(nb, j + 3)]) for j in range(nb)]
    all_med = median(bv)
    err_null = sum(abs(v - all_med) for v in bv)

    # Build candidate bin indices (all bins when nb <= 220; ~140 grid + peak bins for very long spans)
    if nb <= 220:
        cand_ks = list(range(2, nb - 2))
    else:
        step_k = max(1, (nb - 4) // 130)
        cand_set = set(range(2, nb - 2, step_k))
        top_idx = sorted(range(2, nb - 2), key=lambda idx: roll3[idx], reverse=True)[:15]
        for idx in top_idx:
            for d in (-2, -1, 0, 1):
                if 2 <= idx + d < nb - 2:
                    cand_set.add(idx + d)
        cand_ks = sorted(cand_set)

    # Prefix sums of bv for fast O(1) mean/SSE coarse scoring when nb is huge
    bpv = [0.0] * (nb + 1)
    bpv2 = [0.0] * (nb + 1)
    for j in range(nb):
        vj = bv[j]
        bpv[j + 1] = bpv[j] + vj
        bpv2[j + 1] = bpv2[j] + vj * vj

    def sample_arr(arr, max_len=180):
        m = len(arr)
        if m <= max_len:
            return arr
        step = m / max_len
        return [arr[int(j * step)] for j in range(max_len)]

    # Search candidate onset bin k where before [0..k-1] has >=6 active pts & >=10d span
    # and after [k..nb-1] has >=7 active pts & >=14d span
    for k in cand_ks:
        t_cand = bt[k]
        t_split = 0.5 * (bt[k - 1] + bt[k])
        i_split = bisect.bisect_left(ts_act, t_split)
        if i_split < 6:
            continue
        if ts_act[i_split - 1] - ts_act[0] < 10.0 - 1e-9:
            continue
        n_post = len(ts_act) - i_split
        if n_post < 7:
            continue
        if ts_act[-1] - ts_act[i_split] < 14.0 - 1e-9:
            continue

        pre_vals = sample_arr(bv[:k])
        post_vals = sample_arr(bv[k:])
        s_pre = sorted(pre_vals)
        s_post = sorted(post_vals)
        b0 = s_pre[len(s_pre) >> 1]
        b1 = s_post[len(s_post) >> 1]
        m0 = max(mad(pre_vals, b0), 1.4826 * med_bdiff, 0.02 * abs(b0), 1e-6)
        m1 = max(mad(post_vals, b1), 1.4826 * med_bdiff, 0.02 * abs(b1), 1e-6)

        peak_post = max(roll3[k:])
        early_post = median(bv[k : min(nb, k + 3)])

        shift_snr = (b1 - b0) / math.hypot(m0 / math.sqrt(min(k, 12)), m1 / math.sqrt(min(nb - k, 12)))
        rel_shift = (b1 - b0) / max(b0, 1e-9)
        peak_snr = (peak_post - b0) / m0

        pre_p90 = quantile(s_pre, 0.90)
        pre_p20 = quantile(s_pre, 0.20)
        post_p20 = quantile(s_post, 0.20)
        regime_masked = False
        if len(s_pre) >= 4 and not (rel_shift > 0.45 and post_p20 > pre_p20 * 1.25):
            ref_level = max(b1, early_post)
            high_pre_frac = sum(1 for v in pre_vals if v >= ref_level - max(1.5 * m1, 0.12 * ref_level)) / len(pre_vals)
            mid_lvl = 0.5 * (pre_p20 + pre_p90)
            pre_switches = sum(
                1 for j in range(1, len(pre_vals))
                if (pre_vals[j] > mid_lvl) != (pre_vals[j - 1] > mid_lvl)
            )
            post_switches = sum(
                1 for j in range(1, len(post_vals))
                if (post_vals[j] > mid_lvl) != (post_vals[j - 1] > mid_lvl)
            )
            if (high_pre_frac >= 0.22 and ref_level <= pre_p90 * 1.12) or (
                (pre_switches >= 2 or (pre_switches >= 1 and post_switches >= 2))
                and ref_level <= pre_p90 * 1.12
                and post_p20 <= pre_p20 * 1.25
            ):
                regime_masked = True

        is_step_or_rise = (
            not regime_masked
            and rel_shift >= 0.16
            and shift_snr >= 4.0
            and early_post > b0 + 1.5 * m0
        )
        is_spike = (
            not regime_masked
            and peak_post > b0 + max(0.25 * b0, 3.5 * m0)
            and early_post > b0 + max(0.20 * b0, 2.5 * m0)
            and peak_snr >= 4.0
        )
        if not (is_step_or_rise or is_spike):
            continue

        if nb <= 220:
            err_split = sum(abs(v - b0) for v in pre_vals) + sum(abs(v - b1) for v in post_vals)
            base_gain = err_null - err_split
        else:
            # Fast O(1) variance reduction score for very long series
            m_tot = bpv[nb] / nb
            sse_null = bpv2[nb] - nb * m_tot * m_tot
            m_l = bpv[k] / k
            m_r = (bpv[nb] - bpv[k]) / (nb - k)
            sse_split = (bpv2[k] - k * m_l * m_l) + ((bpv2[nb] - bpv2[k]) - (nb - k) * m_r * m_r)
            base_gain = math.sqrt(max(0.0, sse_null - sse_split))
        spike_gain = (early_post - b0) + 0.5 * (peak_post - b0) if is_spike else 0.0
        gain = max(base_gain, spike_gain)
        if best_change is None or gain > best_change[0]:
            best_change = (gain, k, t_split)

    # Check Rule C / ambiguous late departure if no confirmed change OR even before?
    # RULES.txt: "Classify any earlier confirmed change as such."
    if best_change is None:
        # Check for Rule C: clear upward departure only at the very end
        # Compare last 2..6 clean active points against prior baseline
        for tail_k in range(6, 1, -1):
            if tail_k >= len(ts_c) - 6:
                continue
            pre_v = vs_c[:-tail_k]
            tail_v = vs_c[-tail_k:]
            b0 = median(pre_v)
            m0 = max(mad(pre_v, b0), 0.03 * b0, 1e-6)
            # Every point in tail_v should be clearly elevated above b0
            thresh = b0 + max(0.22 * b0, 2.8 * m0)
            if min(tail_v) <= thresh:
                continue
            # Also confirm pre_v[-1] was NOT already elevated
            if pre_v[-1] > thresh:
                continue
            t_first_elev = ts_c[-tail_k]
            t_last_pre = ts_c[-tail_k - 1]
            # Use full active timestamps before removing glitches for time calc
            i_tail_act = bisect.bisect_left(ts_act, t_first_elev)
            t_first_elev_act = ts_act[i_tail_act]
            t_last_pre_act = ts_act[max(0, i_tail_act - 1)]
            mid_t = 0.5 * (t_last_pre_act + t_first_elev_act)
            tail_span = ts_act[-1] - mid_t

            # Check exclusions: restart transient or return to earlier high regime
            gap_before = t_first_elev_act - t_last_pre_act
            if is_restart_transient_segment(ts_c[-tail_k:], tail_v, gap_before, b0, m0):
                return "no_change", None
            pre_p90 = quantile(sorted(pre_v), 0.90)
            if median(tail_v) <= pre_p90 * 1.12 and sum(1 for v in pre_v if v >= median(tail_v) * 0.88) >= 4:
                return "no_change", None

            if (2 <= tail_k <= 5 and tail_span < 7.0) or tail_k == 6 or tail_span < 14.0:
                return "insufficient_data", None

        return "no_change", None

    _, k_best, t_approx = best_change

    # Refine k_best earlier to true onset if a gradual rise or ramp caused median split to land mid-rise.
    # Coarse forward scan (<= 120 steps) then fine local search to stay O(nb) on multi-year spans.
    onset_bin = k_best
    step_on = max(1, (k_best - 1) // 120)
    k_hit = None
    for k in range(2, k_best + 1, step_on):
        t_split = 0.5 * (bt[k - 1] + bt[k])
        i_split = bisect.bisect_left(ts_act, t_split)
        if i_split < 6 or ts_act[i_split - 1] - ts_act[0] < 10.0 - 1e-9:
            continue
        if len(ts_act) - i_split < 7 or ts_act[-1] - ts_act[i_split] < 14.0 - 1e-9:
            continue
        pre_k = sample_arr(bv[:k])
        b0_k = median(pre_k)
        m0_k = max(mad(pre_k, b0_k), 1.4826 * med_bdiff, 0.03 * b0_k, 1e-6)
        next3 = bv[k : min(nb, k + 3)]
        if min(next3) > b0_k + max(0.14 * b0_k, 2.2 * m0_k) and median(next3) > b0_k + max(0.18 * b0_k, 3.0 * m0_k):
            k_hit = k
            break

    if k_hit is not None:
        fine_start = max(2, k_hit - step_on)
        b0_ref = median(sample_arr(bv[:fine_start])) if fine_start >= 2 else bv[0]
        m0_ref = max(mad(sample_arr(bv[:fine_start]), b0_ref) if fine_start >= 2 else 0.0, 1.4826 * med_bdiff, 0.03 * b0_ref, 1e-6)
        onset_bin = k_hit
        for k in range(fine_start, k_hit + 1):
            t_split = 0.5 * (bt[k - 1] + bt[k])
            i_split = bisect.bisect_left(ts_act, t_split)
            if i_split < 6 or ts_act[i_split - 1] - ts_act[0] < 10.0 - 1e-9:
                continue
            if len(ts_act) - i_split < 7 or ts_act[-1] - ts_act[i_split] < 14.0 - 1e-9:
                continue
            next3 = bv[k : min(nb, k + 3)]
            if min(next3) > b0_ref + max(0.14 * b0_ref, 2.2 * m0_ref) and median(next3) > b0_ref + max(0.18 * b0_ref, 3.0 * m0_ref):
                onset_bin = k
                break

    t_onset_approx = 0.5 * (bt[onset_bin - 1] + bt[onset_bin])

    # Classify post-onset shape FIRST on bins from onset_bin..nb-1,
    # then refine onset_time using the shape-appropriate O(M) prefix-sum local model.
    post_t = bt[onset_bin:]
    post_v = bv[onset_bin:]
    pre_v = bv[:onset_bin]
    b0 = median(pre_v)
    m0 = max(mad(pre_v, b0), 1.4826 * med_bdiff, 0.025 * b0, 1e-6)

    np_ = len(post_v)
    roll = [median(post_v[j : min(np_, j + 2)]) for j in range(np_)]
    pk_idx = max(range(np_), key=lambda j: roll[j])
    pk_val = roll[pk_idx]
    tail_start = max(pk_idx + 1, int(0.65 * np_))
    if tail_start < np_ and pk_val > b0 + max(0.20 * b0, 3.0 * m0):
        tail_med = median(post_v[tail_start:])
        rec_frac = (pk_val - tail_med) / max(pk_val - b0, 1e-9)
        if rec_frac >= 0.62 and tail_med < b0 + 0.38 * (pk_val - b0):
            label = "spike_recovery"
        else:
            label = None
    else:
        label = None

    if label is None:
        post_span = post_t[-1] - post_t[0]
        ramp_cutoff_t = post_t[0] + min(6.0, 0.30 * post_span)
        late_idx = [j for j in range(np_) if post_t[j] >= ramp_cutoff_t]
        if len(late_idx) < 4:
            late_idx = list(range(max(0, np_ // 3), np_))
        late_t = [post_t[j] for j in late_idx]
        late_v = [post_v[j] for j in late_idx]

        slope_late = theil_sen_slope(late_t, late_v)
        late_span = late_t[-1] - late_t[0]
        late_gain = slope_late * late_span
        late_res = [late_v[j] - slope_late * late_t[j] for j in range(len(late_t))]
        res_mad = mad(late_res)
        late_noise = max(res_mad, 1.4826 * med_bdiff, 0.03 * median(late_v), 1e-6)

        q1 = median(post_v[: max(1, np_ // 3)])
        q2 = median(post_v[max(1, np_ // 3) : max(2, (2 * np_) // 3)])
        q3 = median(post_v[max(2, (2 * np_) // 3) :])
        overall_gain = q3 - b0

        if (
            late_gain > max(0.18 * overall_gain, 3.0 * late_noise, 0.12 * median(late_v))
            and q3 > q1 + max(2.0 * late_noise, 0.10 * q1)
            and q3 >= q2 - 0.5 * late_noise
        ):
            label = "sustained_rise"
        else:
            label = "step_stable"

    # O(M) prefix-sum local onset refinement tailored to the classified shape
    pre_win = 12.0 if label == "sustained_rise" else 20.0
    post_win = 8.0 if label == "spike_recovery" else (24.0 if label == "step_stable" else 16.0)
    loc_lo = max(0, bisect.bisect_left(ts_c, t_onset_approx - pre_win))
    loc_hi = min(len(ts_c), bisect.bisect_right(ts_c, t_onset_approx + post_win))
    search_lo = max(6, bisect.bisect_left(ts_c, t_onset_approx - (12.0 if label == "step_stable" else 9.0)))
    search_hi = min(len(ts_c) - 6, bisect.bisect_right(ts_c, t_onset_approx + 8.0))

    best_sse = float("inf")
    t_onset = t_onset_approx
    m_loc = loc_hi - loc_lo
    if m_loc >= 10:
        lt = ts_c[loc_lo:loc_hi]
        lv = vs_c[loc_lo:loc_hi]
        t_ref = lt[0]
        pv = [0.0] * (m_loc + 1)
        pv2 = [0.0] * (m_loc + 1)
        pt = [0.0] * (m_loc + 1)
        pt2 = [0.0] * (m_loc + 1)
        pt3 = [0.0] * (m_loc + 1)
        pt4 = [0.0] * (m_loc + 1)
        ptv = [0.0] * (m_loc + 1)
        pt2v = [0.0] * (m_loc + 1)
        for j in range(m_loc):
            tj = lt[j] - t_ref
            tj2 = tj * tj
            vj = lv[j]
            pv[j + 1] = pv[j] + vj
            pv2[j + 1] = pv2[j] + vj * vj
            pt[j + 1] = pt[j] + tj
            pt2[j + 1] = pt2[j] + tj2
            pt3[j + 1] = pt3[j] + tj2 * tj
            pt4[j + 1] = pt4[j] + tj2 * tj2
            ptv[j + 1] = ptv[j] + tj * vj
            pt2v[j + 1] = pt2v[j] + tj2 * vj

        tot_v, tot_v2 = pv[m_loc], pv2[m_loc]
        tot_t, tot_t2 = pt[m_loc], pt2[m_loc]
        tot_t3, tot_t4 = pt3[m_loc], pt4[m_loc]
        tot_tv, tot_t2v = ptv[m_loc], pt2v[m_loc]
        ramp_lens = (0.0, 2.0, 4.0, 7.0, 10.0, 14.0, 18.0)

        for i in range(search_lo, search_hi + 1):
            if ts_c[i - 1] - ts_c[0] < 10.0 - 1e-9:
                continue
            if ts_c[-1] - ts_c[i] < 14.0 - 1e-9:
                continue
            p = i - loc_lo
            n_post = m_loc - p
            if p < 3 or n_post < 3:
                continue
            t_cand = 0.5 * (ts_c[i - 1] + ts_c[i])
            tc = t_cand - t_ref
            sv_pre = pv[p]
            b_pre = sv_pre / p
            sse_pre = max(0.0, pv2[p] - sv_pre * b_pre)

            sv_post = tot_v - sv_pre
            sv2_post = tot_v2 - pv2[p]
            if label == "spike_recovery":
                b_post = sv_post / n_post
                sse = sse_pre + max(0.0, sv2_post - sv_post * b_post)
            elif label == "step_stable":
                # Evaluate abrupt step (r_len=0) and finite ramps (flat -> ramp -> flat)
                b_post0 = sv_post / n_post
                sse_step = sse_pre + max(0.0, sv2_post - sv_post * b_post0)
                sse = sse_step
                # Estimate baseline step noise floor for tiny complexity penalty on ramps
                sig2 = max(1e-8, (sse_step / m_loc))
                pen = 2.5 * sig2 * math.log(m_loc)
                for r_len in ramp_lens[1:]:
                    q = bisect.bisect_left(lt, tc + t_ref + r_len)
                    if q <= p + 1 or q >= m_loc - 3:
                        continue
                    n_plat = m_loc - q
                    sv_plat = tot_v - pv[q]
                    b_post = sv_plat / n_plat
                    if b_post <= b_pre:
                        continue
                    sse_plat = max(0.0, (tot_v2 - pv2[q]) - sv_plat * b_post)
                    # Linear ramp from (tc, b_pre) to (tc + r_len, b_post) on [p..q)
                    beta = (b_post - b_pre) / r_len
                    alpha = b_pre - beta * tc
                    n_mid = q - p
                    mv = pv[q] - sv_pre
                    mv2 = pv2[q] - pv2[p]
                    mt = pt[q] - pt[p]
                    mt2 = pt2[q] - pt2[p]
                    mtv = ptv[q] - ptv[p]
                    sse_mid = max(
                        0.0,
                        mv2 + n_mid * alpha * alpha + beta * beta * mt2
                        - 2.0 * alpha * mv - 2.0 * beta * mtv + 2.0 * alpha * beta * mt,
                    )
                    sse_r = sse_pre + sse_mid + sse_plat + pen
                    if sse_r < sse:
                        sse = sse_r
            else:
                # Require immediate post points to begin rising above local pre-mean
                k_chk = min(4, n_post)
                imm_post = sum(lv[p : p + k_chk]) / k_chk
                pre_std = math.sqrt(sse_pre / p)
                if imm_post <= b_pre + max(0.05 * b_pre, 0.7 * pre_std):
                    continue
                st = tot_t - pt[p]
                st2 = tot_t2 - pt2[p]
                st3 = tot_t3 - pt3[p]
                st4 = tot_t4 - pt4[p]
                stv = tot_tv - ptv[p]
                st2v = tot_t2v - pt2v[p]
                sse_post_bpre = max(0.0, sv2_post - 2.0 * b_pre * sv_post + n_post * b_pre * b_pre)

                suw = stv - b_pre * st - tc * sv_post + n_post * tc * b_pre
                su2 = st2 - 2.0 * tc * st + n_post * tc * tc
                sse_lin = (
                    sse_pre + max(0.0, sse_post_bpre - (suw * suw) / su2)
                    if su2 > 1e-9 and suw > 0.0
                    else sse_pre + sse_post_bpre
                )

                tc2 = tc * tc
                su2w = (st2v - 2.0 * tc * stv + tc2 * sv_post) - b_pre * su2
                su4 = st4 - 4.0 * tc * st3 + 6.0 * tc2 * st2 - 4.0 * tc2 * tc * st + n_post * tc2 * tc2
                sse_quad = (
                    sse_pre + max(0.0, sse_post_bpre - (su2w * su2w) / su4)
                    if su4 > 1e-9 and su2w > 0.0
                    else sse_pre + sse_post_bpre
                )
                sse = min(sse_lin, sse_quad)

            if sse < best_sse:
                best_sse = sse
                t_onset = t_cand

    return label, t_onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)

    for fname in sorted(os.listdir(in_dir)):
        if not fname.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, fname)
        if not os.path.isfile(in_path):
            continue
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset_time = classify_series(data["timestamps"], data["values"])
        if onset_time is not None:
            onset_time = max(data["timestamps"][0], min(data["timestamps"][-1], float(onset_time)))
        stem = fname[:-3]
        out_path = os.path.join(out_dir, f"{stem}.out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset_time}) + "\n")


if __name__ == "__main__":
    main()
