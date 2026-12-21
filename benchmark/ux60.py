"""UX-60: User-Centric 60-Minute Rainfall Curve Benchmark (6 Un-Gameable Pillars).

Evaluates a 60-minute rainfall forecast curve (6 x 10-min bins on wall-clock
(t_wall, t_wall+60m]) strictly from an end-user's perspective:

  Pillar 1 (25 pts) — Trend Direction & Within-Hour Curve Shape
  Pillar 2 (20 pts) — Onset, Cessation & Peak Timing (±10 min)
  Pillar 3 (20 pts) — Honesty (Anti-Phantom Peaks, Dry-Hour FA, Severe Tier Error)
  Pillar 4 (15 pts) — Heavy-Rain Peak Capture (Low Miss Rate on >=6 & >=12 mm/hr)
  Pillar 5 (10 pts) — Frame-to-Frame Temporal Stability (Anti-Flip-Flop)
  Pillar 6 (10 pts) — Core 1-Hour Volume Anchor (Correlation r & CSI@5mm)

All event subsets are conditioned strictly on ground-truth observations (or
user-visible alerts) and gated against trivial constant/zero/always-wet gaming.
"""
from __future__ import annotations

import numpy as np


def _tier(arr: np.ndarray) -> np.ndarray:
    """Map rainfall intensity (mm/hr) to 4 human-perceived umbrella tiers:
    0: dry (<0.5), 1: light [0.5, 3.0), 2: moderate [3.0, 12.0), 3: heavy (>=12.0).
    """
    t = np.zeros(arr.shape, dtype=np.int8)
    t = np.where(arr >= 0.5, 1, t)
    t = np.where(arr >= 3.0, 2, t)
    t = np.where(arr >= 12.0, 3, t)
    return t


def _first_true_idx(mask_6: np.ndarray) -> np.ndarray:
    any_t = mask_6.any(axis=1)
    idx = np.argmax(mask_6, axis=1)
    return np.where(any_t, idx, -1)


def _cessation_idx(arr_6: np.ndarray, dry_thr: float) -> np.ndarray:
    is_dry = arr_6 < dry_thr
    suf_dry = np.cumprod(is_dry[:, ::-1], axis=1)[:, ::-1].astype(bool)
    return _first_true_idx(suf_dry)


def evaluate_ux60(
    pred_6: np.ndarray,
    obs_6: np.ndarray,
    obs_prev10: np.ndarray,
    obs_1h: np.ndarray | None = None,
    valid_slice: slice | None = None,
    advected_mask: np.ndarray | None = None,
) -> dict:
    """Compute the full UX-60 metric suite on wall-clock aligned (A, 6, S) arrays.

    Args:
        pred_6:        (A, 6, S) forecast mm/hr for (t_wall, t_wall+60m] in 6 x 10-min bins.
        obs_6:         (A, 6, S) observed rain gauge mm/hr for the exact same 6 bins.
        obs_prev10:    (A, S)    observed rain gauge mm/hr for (t_wall-10m, t_wall] (GT state only).
        obs_1h:        (A, S)    optional observed 1-hour total (mm); defaults to obs_6.mean(axis=1).
        valid_slice:   optional slice along axis=0 (e.g. excluding warm-up anchors).
        advected_mask: optional (A, S) bool mask separating Advected Rainbands vs Local Initiation.
    """
    sl = valid_slice if valid_slice is not None else slice(None)
    P = np.asarray(pred_6[sl], dtype=np.float64)
    O = np.asarray(obs_6[sl], dtype=np.float64)
    G_now = np.asarray(obs_prev10[sl], dtype=np.float64)
    O1 = np.asarray(obs_1h[sl], dtype=np.float64) if obs_1h is not None else O.mean(axis=1)

    A, _, _ = P.shape
    ok6 = np.all(np.isfinite(P), axis=1) & np.all(np.isfinite(O), axis=1)

    Pf = np.maximum(P.transpose(0, 2, 1)[ok6], 0.0)
    Of = np.maximum(O.transpose(0, 2, 1)[ok6], 0.0)
    P1f = Pf.mean(axis=1)
    O1f = np.where(np.isfinite(O1[ok6]), O1[ok6], Of.mean(axis=1))
    Gn = G_now[ok6]
    N = int(Pf.shape[0])

    # 1. Trend Direction & Within-Hour Curve Shape
    o_h1, o_h2 = Of[:, :3].mean(axis=1), Of[:, 3:].mean(axis=1)
    p_h1, p_h2 = Pf[:, :3].mean(axis=1), Pf[:, 3:].mean(axis=1)
    o_diff = o_h2 - o_h1
    p_diff = p_h2 - p_h1

    evol = np.abs(o_diff) >= 1.5
    n_evol = int(evol.sum())
    if n_evol > 0:
        o_dir = np.where(o_diff[evol] > 0, 1, -1)
        p_dir = np.where(p_diff[evol] >= 0.5, 1, np.where(p_diff[evol] <= -0.5, -1, 0))
        trend_match_pct = float((p_dir == o_dir).mean() * 100.0)
        trend_opp_pct = float((p_dir == -o_dir).mean() * 100.0)
        trend_flat_pct = float((p_dir == 0).mean() * 100.0)
    else:
        trend_match_pct = trend_opp_pct = trend_flat_pct = 0.0

    steady_wet = (O1f >= 2.0) & (np.abs(o_diff) < 1.0)
    false_trend_pct = (
        float((np.abs(p_diff[steady_wet]) >= 3.0).mean() * 100.0) if steady_wet.any() else 0.0
    )

    o_max = Of.max(axis=1)
    o_min = Of.min(axis=1)
    p_max = Pf.max(axis=1)
    dyn = (o_max - o_min) >= 3.0
    n_dyn = int(dyn.sum())
    if n_dyn > 0:
        Pd, Od = Pf[dyn], Of[dyn]
        pc = Pd - Pd.mean(axis=1, keepdims=True)
        oc = Od - Od.mean(axis=1, keepdims=True)
        p_std = np.sqrt((pc ** 2).sum(axis=1))
        o_std = np.sqrt((oc ** 2).sum(axis=1))
        r_dyn = np.where(p_std > 1e-5, (pc * oc).sum(axis=1) / np.maximum(p_std * o_std, 1e-8), 0.0)
        shape_r_mean = float(r_dyn.mean())
        shape_r_med = float(np.median(r_dyn))
        shape_pos_pct = float((r_dyn >= 0.30).mean() * 100.0)
        shape_anti_pct = float((r_dyn < 0.0).mean() * 100.0)

        mae_exact_dyn = float(np.abs(Pd - Od).mean())
        P_pad = np.pad(Pd, ((0, 0), (1, 1)), mode="edge")
        mae_m1 = np.abs(P_pad[:, :-2] - Od).mean(axis=1)
        mae_0 = np.abs(Pd - Od).mean(axis=1)
        mae_p1 = np.abs(P_pad[:, 2:] - Od).mean(axis=1)
        mae_shift10_dyn = float(np.minimum(mae_0, np.minimum(mae_m1, mae_p1)).mean())
    else:
        shape_r_mean = shape_r_med = shape_pos_pct = shape_anti_pct = 0.0
        mae_exact_dyn = mae_shift10_dyn = 0.0

    # 2. Onset & Cessation UX
    ok_gn = np.isfinite(Gn)
    is_onset = ok_gn & (Gn < 0.5) & (o_max >= 3.0) & (O1f >= 0.8)
    n_onset = int(is_onset.sum())
    if n_onset > 0:
        t_on_o = _first_true_idx(Of[is_onset] >= 3.0) * 10.0
        t_on_p = _first_true_idx(Pf[is_onset] >= 1.5) * 10.0
        caught_on = t_on_p >= 0
        onset_recall_pct = float(caught_on.mean() * 100.0)
        onset_missed_pct = 100.0 - onset_recall_pct
        onset_dt_mae = float(np.abs(t_on_p[caught_on] - t_on_o[caught_on]).mean()) if caught_on.any() else 60.0
        onset_hit10m_pct = float((caught_on & (np.abs(t_on_p - t_on_o) <= 10.0)).mean() * 100.0)
    else:
        onset_recall_pct = onset_hit10m_pct = 0.0
        onset_missed_pct = 100.0
        onset_dt_mae = 60.0

    t_stop_o_all = _cessation_idx(Of, 0.5)
    is_cess = ok_gn & (Gn >= 3.0) & (t_stop_o_all >= 0)
    n_cess = int(is_cess.sum())
    if n_cess > 0:
        t_st_o = t_stop_o_all[is_cess] * 10.0
        t_st_p = _cessation_idx(Pf[is_cess], 1.0) * 10.0
        caught_cs = t_st_p >= 0
        cess_recall_pct = float(caught_cs.mean() * 100.0)
        cess_dt_mae = float(np.abs(t_st_p[caught_cs] - t_st_o[caught_cs]).mean()) if caught_cs.any() else 60.0
        cess_hit10m_pct = float((caught_cs & (np.abs(t_st_p - t_st_o) <= 10.0)).mean() * 100.0)
    else:
        cess_recall_pct = cess_hit10m_pct = 0.0
        cess_dt_mae = 60.0

    # 3. Phantom Peaks & Peak Alignment
    O_pad = np.pad(Of, ((0, 0), (1, 1)), mode="edge")
    O_nbr10 = np.maximum.reduce([O_pad[:, :-2], O_pad[:, 1:-1], O_pad[:, 2:]])
    pred_ge4 = Pf >= 4.0
    n_pred_ge4 = int(pred_ge4.sum())
    if n_pred_ge4 > 0:
        phantom_exact_pct = float((pred_ge4 & (Of < 0.1)).sum() / n_pred_ge4 * 100.0)
        phantom_strict10m_pct = float((pred_ge4 & (O_nbr10 < 0.1)).sum() / n_pred_ge4 * 100.0)
        alert_hit3_nbr10_pct = float((pred_ge4 & (O_nbr10 >= 3.0)).sum() / n_pred_ge4 * 100.0)
    else:
        phantom_exact_pct = phantom_strict10m_pct = 100.0
        alert_hit3_nbr10_pct = 0.0

    dry_hr = (O1f < 0.1) & (o_max < 0.1)
    dry_hour_fa_pct = float((p_max[dry_hr] >= 2.5).mean() * 100.0) if dry_hr.any() else 0.0

    pk6 = o_max >= 6.0
    n_pk6 = int(pk6.sum())
    if n_pk6 > 0:
        caught_pk6 = p_max[pk6] >= 2.5
        missed_peak6_pct = float((~caught_pk6).mean() * 100.0)
        dt_pk6 = np.abs(np.argmax(Pf[pk6], axis=1) - np.argmax(Of[pk6], axis=1)) * 10.0
        non_flat_pk6 = (p_max[pk6] - Pf[pk6].min(axis=1)) >= 0.5
        peak_hit10m_pct = float((caught_pk6 & non_flat_pk6 & (dt_pk6 <= 10.0)).mean() * 100.0)
        valid_dt = caught_pk6 & non_flat_pk6
        peak_dt_mae = float(dt_pk6[valid_dt].mean()) if valid_dt.any() else 60.0
        peak_mag_ratio = float(np.median(p_max[pk6] / np.maximum(o_max[pk6], 1e-6)))
    else:
        missed_peak6_pct = 100.0
        peak_hit10m_pct = 0.0
        peak_dt_mae = 60.0
        peak_mag_ratio = 0.0

    pk12 = o_max >= 12.0
    n_pk12 = int(pk12.sum())
    missed_peak12_pct = float((p_max[pk12] < 4.0).mean() * 100.0) if n_pk12 > 0 else 0.0

    # 4. 4-Tier Umbrella Accuracy on Active Bins
    tp = _tier(Pf)
    to = _tier(Of)
    act_bin = (Pf >= 0.5) | (Of >= 0.5)
    if act_bin.any():
        tdiff = np.abs(tp[act_bin] - to[act_bin])
        tier_exact_pct = float((tdiff == 0).mean() * 100.0)
        tier_severe_err_pct = float((tdiff >= 2).mean() * 100.0)
    else:
        tier_exact_pct = 100.0
        tier_severe_err_pct = 0.0

    # 5. Frame-to-Frame Temporal Consistency (Anti-Flicker)
    if A >= 2:
        p_cur = np.maximum(P[1:, :5, :], 0.0)
        p_prv = np.maximum(P[:-1, 1:6, :], 0.0)
        ok_f = np.isfinite(p_cur) & np.isfinite(p_prv)
        act_f = ok_f & ((p_cur >= 1.0) | (p_prv >= 1.0))
        if act_f.any():
            df = np.abs(p_cur[act_f] - p_prv[act_f])
            flicker_mae = float(df.mean())
            flicker_p90 = float(np.percentile(df, 90))
            flip = (
                (df >= 3.0)
                | ((p_cur[act_f] < 0.8) & (p_prv[act_f] >= 3.5))
                | ((p_prv[act_f] < 0.8) & (p_cur[act_f] >= 3.5))
            )
            flipflop_pct = float(flip.mean() * 100.0)
        else:
            flicker_mae = flicker_p90 = 0.0
            flipflop_pct = 100.0 if n_pk6 > 0 else 0.0
    else:
        flicker_mae = flicker_p90 = flipflop_pct = 0.0

    # 6. Core Volume Reference
    mae_1h = float(np.abs(P1f - O1f).mean())
    bias_1h = float(P1f.sum() / max(O1f.sum(), 1e-6))
    r_1h = float(np.corrcoef(P1f, O1f)[0, 1]) if (P1f.std() > 1e-6 and O1f.std() > 1e-6) else 0.0
    mae_0_20m = float(np.abs(Pf[:, :2].mean(axis=1) - Of[:, :2].mean(axis=1)).mean())

    def _csi(p: np.ndarray, o: np.ndarray, th: float) -> float:
        h = int(((p >= th) & (o >= th)).sum())
        d = int(((p >= th) | (o >= th)).sum())
        return float(h / max(d, 1))

    csi1_1h = _csi(P1f, O1f, 1.0)
    csi5_1h = _csi(P1f, O1f, 5.0)
    csi3_10m = _csi(Pf.ravel(), Of.ravel(), 3.0)

    # Composite UX-60 Score (0 - 100)
    s_trend = 12.0 * (trend_match_pct / 100.0) * max(0.0, 1.0 - 0.5 * (trend_opp_pct / 100.0))
    s_shape_pos = 8.0 * np.clip(shape_pos_pct / 80.0, 0.0, 1.0)
    s_shape_r = 5.0 * np.clip((shape_r_mean + 0.05) / 0.65, 0.0, 1.0)
    p1_score = float(s_trend + s_shape_pos + s_shape_r)

    dry_prec_gate = float(np.clip(1.0 - dry_hour_fa_pct / 30.0, 0.0, 1.0))
    activity_gate = float(np.clip(1.0 - missed_peak6_pct / 100.0, 0.0, 1.0)) if n_pk6 > 0 else 1.0
    p2_score = float(
        8.0 * np.clip(onset_hit10m_pct / 75.0, 0.0, 1.0) * dry_prec_gate
        + 6.0 * np.clip(cess_hit10m_pct / 75.0, 0.0, 1.0) * activity_gate
        + 6.0 * np.clip(peak_hit10m_pct / 80.0, 0.0, 1.0) * dry_prec_gate
    )
    p3_score = float(
        8.0 * np.clip(1.0 - phantom_strict10m_pct / 45.0, 0.0, 1.0) * activity_gate
        + 6.0 * np.clip(1.0 - dry_hour_fa_pct / 12.0, 0.0, 1.0) * activity_gate
        + 6.0 * np.clip(1.0 - tier_severe_err_pct / 55.0, 0.0, 1.0) * activity_gate
    )
    p4_score = float((
        8.0 * np.clip(1.0 - missed_peak6_pct / 100.0, 0.0, 1.0)
        + 7.0 * np.clip(1.0 - missed_peak12_pct / 100.0, 0.0, 1.0)
    ) * dry_prec_gate)
    p5_score = float(10.0 * np.clip(1.0 - flipflop_pct / 45.0, 0.0, 1.0) * activity_gate * dry_prec_gate)
    p6_score = float(5.0 * np.clip(r_1h, 0.0, 1.0) + 5.0 * np.clip(csi5_1h / 0.75, 0.0, 1.0))

    ux60_total = round(p1_score + p2_score + p3_score + p4_score + p5_score + p6_score, 2)

    sub_boards = None
    if advected_mask is not None:
        adv_f = np.asarray(advected_mask[sl], dtype=bool)[ok6]
        sub_boards = {}
        for sb_name, sb_m in (("advected", adv_f), ("local_init", ~adv_f)):
            e_m = evol & sb_m
            d_m = dyn & sb_m
            pk_m = pk6 & sb_m
            if e_m.any():
                od = np.where(o_diff[e_m] > 0, 1, -1)
                pd = np.where(p_diff[e_m] >= 0.5, 1, np.where(p_diff[e_m] <= -0.5, -1, 0))
                tm = float((pd == od).mean() * 100.0)
                to_ = float((pd == -od).mean() * 100.0)
            else:
                tm = to_ = 0.0
            if d_m.any():
                Pd_s, Od_s = Pf[d_m], Of[d_m]
                pc_s = Pd_s - Pd_s.mean(axis=1, keepdims=True)
                oc_s = Od_s - Od_s.mean(axis=1, keepdims=True)
                ps_s = np.sqrt((pc_s ** 2).sum(axis=1))
                os_s = np.sqrt((oc_s ** 2).sum(axis=1))
                rs_s = np.where(ps_s > 1e-5, (pc_s * oc_s).sum(axis=1) / np.maximum(ps_s * os_s, 1e-8), 0.0)
                sr_m = float(rs_s.mean())
                sa_m = float((rs_s < 0.0).mean() * 100.0)
            else:
                sr_m = sa_m = 0.0
            if pk_m.any():
                c_pk = p_max[pk_m] >= 2.5
                nf_pk = (p_max[pk_m] - Pf[pk_m].min(axis=1)) >= 0.5
                dt_pk = np.abs(np.argmax(Pf[pk_m], axis=1) - np.argmax(Of[pk_m], axis=1)) * 10.0
                pk_h10 = float((c_pk & nf_pk & (dt_pk <= 10.0)).mean() * 100.0)
                pk_rat = float(np.median(p_max[pk_m] / np.maximum(o_max[pk_m], 1e-6)))
                ms6 = float((~c_pk).mean() * 100.0)
            else:
                pk_h10 = pk_rat = 0.0
                ms6 = 100.0
            sub_boards[sb_name] = {
                "n_dyn": int(d_m.sum()),
                "n_evol": int(e_m.sum()),
                "n_pk6": int(pk_m.sum()),
                "trend_match_pct": round(tm, 1),
                "trend_opp_pct": round(to_, 1),
                "shape_r_mean": round(sr_m, 3),
                "shape_anti_pct": round(sa_m, 1),
                "peak_hit10m_pct": round(pk_h10, 1),
                "peak_mag_ratio": round(pk_rat, 2),
                "missed_peak6_pct": round(ms6, 1),
            }

    out_d = {
        "n_hours": N,
        "counts": {
            "evol": n_evol,
            "dyn": n_dyn,
            "onset": n_onset,
            "cess": n_cess,
            "pk6": n_pk6,
            "pk12": n_pk12,
            "pred_ge4": n_pred_ge4,
        },
        "ux60_score": ux60_total,
        "pillars": {
            "1_trend_shape_25": round(p1_score, 2),
            "2_onset_cess_peak_20": round(p2_score, 2),
            "3_honesty_tier_20": round(p3_score, 2),
            "4_capture_heavy_15": round(p4_score, 2),
            "5_stability_10": round(p5_score, 2),
            "6_volume_anchor_10": round(p6_score, 2),
        },
        "trend_shape": {
            "trend_match_pct": round(trend_match_pct, 1),
            "trend_opp_pct": round(trend_opp_pct, 1),
            "trend_flat_pct": round(trend_flat_pct, 1),
            "false_trend_pct": round(false_trend_pct, 1),
            "shape_r_mean": round(shape_r_mean, 3),
            "shape_r_med": round(shape_r_med, 3),
            "shape_pos30_pct": round(shape_pos_pct, 1),
            "shape_anti_pct": round(shape_anti_pct, 1),
            "mae_exact_dyn": round(mae_exact_dyn, 2),
            "mae_shift10_dyn": round(mae_shift10_dyn, 2),
        },
        "onset_cess": {
            "onset_recall_pct": round(onset_recall_pct, 1),
            "onset_missed_pct": round(onset_missed_pct, 1),
            "onset_dt_mae_min": round(onset_dt_mae, 1),
            "onset_hit10m_pct": round(onset_hit10m_pct, 1),
            "cess_recall_pct": round(cess_recall_pct, 1),
            "cess_dt_mae_min": round(cess_dt_mae, 1),
            "cess_hit10m_pct": round(cess_hit10m_pct, 1),
        },
        "peaks_phantom": {
            "phantom_exact_pct": round(phantom_exact_pct, 1),
            "phantom_strict10m_pct": round(phantom_strict10m_pct, 1),
            "alert_hit3_nbr10_pct": round(alert_hit3_nbr10_pct, 1),
            "dry_hour_fa_pct": round(dry_hour_fa_pct, 2),
            "missed_peak6_pct": round(missed_peak6_pct, 1),
            "missed_peak12_pct": round(missed_peak12_pct, 1),
            "peak_hit10m_pct": round(peak_hit10m_pct, 1),
            "peak_dt_mae_min": round(peak_dt_mae, 1),
            "peak_mag_ratio": round(peak_mag_ratio, 2),
        },
        "tiers": {
            "tier_exact_pct": round(tier_exact_pct, 1),
            "tier_severe_err_pct": round(tier_severe_err_pct, 1),
        },
        "stability": {
            "flicker_mae_mmhr": round(flicker_mae, 2),
            "flicker_p90_mmhr": round(flicker_p90, 2),
            "flipflop_pct": round(flipflop_pct, 1),
        },
        "core_ref": {
            "mae_1h": round(mae_1h, 4),
            "mae_0_20m": round(mae_0_20m, 4),
            "bias_1h": round(bias_1h, 3),
            "r_1h": round(r_1h, 4),
            "csi1_1h": round(csi1_1h, 4),
            "csi5_1h": round(csi5_1h, 4),
            "csi3_10m": round(csi3_10m, 4),
        },
    }
    if sub_boards is not None:
        out_d["sub_boards"] = sub_boards
    return out_d
