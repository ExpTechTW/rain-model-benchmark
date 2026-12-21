"""Curve-IoU: 1D Continuous Visual Overlap Benchmark for 0-60 Min Sliding-Window Nowcasts.

Measures how faithfully a predicted rainfall curve covers the ground-truth observation
curve on every sliding instant in perceptual log-bar height space:

    h(R) = clip(ln(1 + 1.2 * max(R, 0)) / ln(1 + 36.0), 0, 1)

For every active 60-minute window:
  - Overlap (Intersection) : sum(min(P, O))
  - Missing (Under-fill)   : sum(max(O - P, 0))   -> penalized
  - Excess  (Overshoot)    : sum(max(P - O, 0))   -> penalized
  - Curve-IoU              : Intersection / (Intersection + Missing + Excess)
  - Exact identity         : Curve-IoU + Under-fill% + Overshoot% == 100%

Anti-distortion safeguards:
  1. Dry-window separation: Active Curve-IoU excludes strictly dry-dry windows so dry
     hours cannot inflate the overlap score; pure misses and dry false alarms BOTH
     receive 0% inside Active Curve-IoU. Dry-Exact% is reported separately.
  2. Real-rain subsets (`obs_1h >= 1 mm` and `obs_1h >= 3 mm`) isolate actual rain
     tracking from 0.5 mm tipping-bucket light-drizzle noise.
  3. Segmented IoU (0-20m / 20-40m / 40-60m), Front-Weighted IoU (50/30/20%), and
     Shift-Tolerance IoU (±5m for 1-min track; ±10m for 10-min track) separate shape
     skill from minor advection timing offsets.
"""
from __future__ import annotations

import numpy as np

APPLE_C = 1.2
APPLE_R_MAX = 30.0
APPLE_DENOM = float(np.log1p(APPLE_C * APPLE_R_MAX))


def rate_to_visual_h(r: np.ndarray) -> np.ndarray:
    """Map rainfall rate (mm/hr) to perceptual bar height in [0, 1].

    Reference checkpoints:
      0.25 mm/hr -> 0.07  (trace / light onset)
      1.0  mm/hr -> 0.22  (light rain)
      2.5  mm/hr -> 0.38  (light / moderate boundary)
      7.6  mm/hr -> 0.64  (moderate / heavy boundary)
      15.0 mm/hr -> 0.82  (heavy rain)
      30+  mm/hr -> 1.00  (very heavy / extreme)
    """
    return np.clip(
        np.log1p(APPLE_C * np.maximum(np.asarray(r, dtype=np.float32), 0.0)) / APPLE_DENOM,
        0.0,
        1.0,
    )


def single_window_curve_iou(
    pred_r: np.ndarray,
    obs_r: np.ndarray,
    dry_rate_th: float = 0.25,
    eps_area: float = 1e-3,
) -> dict:
    """Compute visual Curve-IoU, Under-fill%, Overshoot%, and state for one 60m window."""
    p_r = np.maximum(np.asarray(pred_r, dtype=np.float32), 0.0)
    o_r = np.maximum(np.asarray(obs_r, dtype=np.float32), 0.0)
    ok = np.isfinite(p_r) & np.isfinite(o_r)
    if not ok.any():
        return {"state": "invalid", "iou": float("nan"), "under": float("nan"), "over": float("nan")}

    p = rate_to_visual_h(p_r[ok])
    o = rate_to_visual_h(o_r[ok])
    p_vis = np.where(p_r[ok] < dry_rate_th, 0.0, p)
    o_vis = np.where(o_r[ok] < dry_rate_th, 0.0, o)

    s_p = float(p_vis.sum())
    s_o = float(o_vis.sum())
    if s_p <= eps_area and s_o <= eps_area:
        return {"state": "dry_exact", "iou": 100.0, "under": 0.0, "over": 0.0}

    inter = float(np.minimum(p_vis, o_vis).sum())
    under = float(np.maximum(o_vis - p_vis, 0.0).sum())
    over = float(np.maximum(p_vis - o_vis, 0.0).sum())
    union = inter + under + over
    state = "dry_fa" if s_o <= eps_area else ("miss" if s_p <= eps_area else "active")
    return {
        "state": state,
        "iou": inter / union * 100.0,
        "under": under / union * 100.0,
        "over": over / union * 100.0,
    }


def evaluate_curve_iou_batch(
    pred_r: np.ndarray,
    obs_r: np.ndarray,
    max_shift: int = 5,
    dry_rate_th: float = 0.25,
    station_ids: np.ndarray | None = None,
) -> dict:
    """Vectorized Curve-IoU evaluation across N sliding windows.

    Args:
        pred_r: (N, T) predicted rainfall rates in mm/hr (T=6 for 10-min, T=60 for 1-min).
        obs_r:  (N, T) observed rainfall rates in mm/hr.
        max_shift: Shift tolerance in bins (1 for 10-min = ±10m; 5 for 1-min = ±5m).
        dry_rate_th: Sub-trace threshold (mm/hr) treated as dry on the visual chart.
        station_ids: Optional (N,) station index array for macro per-station averaging.
    """
    P_raw = np.asarray(pred_r, dtype=np.float32)
    O_raw = np.asarray(obs_r, dtype=np.float32)
    if P_raw.shape != O_raw.shape or P_raw.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays (N, T), got {P_raw.shape} vs {O_raw.shape}")
    _, T = P_raw.shape

    ok = np.isfinite(P_raw).all(axis=1) & np.isfinite(O_raw).all(axis=1)
    P_r = np.maximum(P_raw[ok], 0.0)
    O_r = np.maximum(O_raw[ok], 0.0)
    st_ok = station_ids[ok] if station_ids is not None else None

    P = np.where(P_r < dry_rate_th, 0.0, rate_to_visual_h(P_r))
    O = np.where(O_r < dry_rate_th, 0.0, rate_to_visual_h(O_r))

    s_p = P.sum(axis=1)
    s_o = O.sum(axis=1)
    eps = 1e-3

    obs_dry = s_o <= eps
    pred_dry = s_p <= eps
    active = ~(obs_dry & pred_dry)
    obs_wet = ~obs_dry

    inter = np.minimum(P, O).sum(axis=1)
    under = np.maximum(O - P, 0.0).sum(axis=1)
    over = np.maximum(P - O, 0.0).sum(axis=1)
    union = np.maximum(inter + under + over, 1e-8)

    iou_all = (inter / union) * 100.0
    under_all = (under / union) * 100.0
    over_all = (over / union) * 100.0

    # Segmented 0-20m / 20-40m / 40-60m Curve-IoU
    t1, t2 = T // 3, (2 * T) // 3
    seg_res = {}
    seg_ious_for_fw = []
    for seg_name, sl in [("0_20m", slice(0, t1)), ("20_40m", slice(t1, t2)), ("40_60m", slice(t2, T))]:
        ps, os_ = P[:, sl], O[:, sl]
        act_s = (ps.sum(axis=1) > eps) | (os_.sum(axis=1) > eps)
        u_s = np.maximum(np.maximum(ps, os_).sum(axis=1), 1e-8)
        i_s = np.minimum(ps, os_).sum(axis=1)
        vals = (i_s[act_s] / u_s[act_s]) * 100.0 if act_s.any() else np.array([0.0])
        seg_res[seg_name] = round(float(vals.mean()), 2)
        seg_ious_for_fw.append(float(vals.mean()))
    front_weighted_iou = round(
        0.50 * seg_ious_for_fw[0] + 0.30 * seg_ious_for_fw[1] + 0.20 * seg_ious_for_fw[2], 2
    )

    # Shift-Tolerance Curve-IoU on constant interior slice
    if max_shift > 0 and T > 2 * max_shift:
        o_in = O[:, max_shift:T - max_shift]
        best_shift_iou = np.zeros(P.shape[0], dtype=np.float32)
        for d in range(-max_shift, max_shift + 1):
            p_sh = P[:, max_shift + d:T - max_shift + d]
            in_d = np.minimum(p_sh, o_in).sum(axis=1)
            un_d = np.maximum(p_sh, o_in).sum(axis=1)
            iou_d = np.where(un_d > eps, (in_d / np.maximum(un_d, 1e-8)) * 100.0, 100.0)
            best_shift_iou = np.maximum(best_shift_iou, iou_d)
        act_in = (o_in.sum(axis=1) > eps) | (P[:, max_shift:T - max_shift].sum(axis=1) > eps)
        soft_iou = round(float(best_shift_iou[act_in].mean()), 2) if act_in.any() else 0.0
        in_0 = np.minimum(P[:, max_shift:T - max_shift], o_in).sum(axis=1)
        un_0 = np.maximum(P[:, max_shift:T - max_shift], o_in).sum(axis=1)
        strict_in = float((in_0[act_in] / np.maximum(un_0[act_in], 1e-8)).mean() * 100.0) if act_in.any() else 0.0
        shift_gain = round(soft_iou - strict_in, 2)
    else:
        soft_iou = round(float(iou_all[active].mean()), 2) if active.any() else 0.0
        shift_gain = 0.0

    # Real-rain subsets (separates measurable rain tracking from 0.5mm bucket light-rain noise)
    o_1h_mean = O_r.mean(axis=1)
    wet1 = o_1h_mean >= 1.0
    wet3 = o_1h_mean >= 3.0
    wet1_iou = round(float(iou_all[wet1].mean()), 2) if wet1.any() else 0.0
    wet3_iou = round(float(iou_all[wet3].mean()), 2) if wet3.any() else 0.0

    macro_st_iou = None
    if st_ok is not None:
        st_means = []
        for s_id in np.unique(st_ok):
            m = (st_ok == s_id) & active
            if m.sum() >= 3:
                st_means.append(float(iou_all[m].mean()))
        if st_means:
            macro_st_iou = round(float(np.mean(st_means)), 2)

    lin_mae_active = round(float(np.mean(np.abs(P_r[active] - O_r[active]))), 2) if active.any() else 0.0

    act_ious = iou_all[active]
    wet_ious = iou_all[obs_wet]
    return {
        "n_total": int(P.shape[0]),
        "n_active": int(active.sum()),
        "n_obs_wet": int(obs_wet.sum()),
        "n_obs_dry": int(obs_dry.sum()),
        "active_iou_mean": round(float(act_ious.mean()), 2) if active.any() else 0.0,
        "active_iou_median": round(float(np.median(act_ious)), 2) if active.any() else 0.0,
        "active_iou_p25": round(float(np.percentile(act_ious, 25)), 2) if active.any() else 0.0,
        "obs_wet_iou_mean": round(float(wet_ious.mean()), 2) if obs_wet.any() else 0.0,
        "wet1_iou_mean": wet1_iou,
        "wet3_iou_mean": wet3_iou,
        "underfill_pct": round(float(under_all[active].mean()), 2) if active.any() else 0.0,
        "overshoot_pct": round(float(over_all[active].mean()), 2) if active.any() else 0.0,
        "dry_exact_pct": round(float((pred_dry[obs_dry]).mean() * 100.0), 1) if obs_dry.any() else 100.0,
        "dry_fa_pct": round(float((~pred_dry[obs_dry]).mean() * 100.0), 1) if obs_dry.any() else 0.0,
        "seg_iou": seg_res,
        "front_weighted_iou": front_weighted_iou,
        "soft_shift_iou": soft_iou,
        "shift_timing_gap": shift_gain,
        "macro_station_iou": macro_st_iou,
        "active_lin_mae_mmh": lin_mae_active,
    }
