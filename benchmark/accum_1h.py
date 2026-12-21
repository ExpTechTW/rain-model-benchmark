"""1-Hour Accumulation (CWA-Comparable), Heavy-Rain Alert CSI, and 1-Min Auxiliary Metrics.

Provides:
  1. `evaluate_1h_accum`: Same-period 1-hour accumulated rainfall verification
     (Frequency-Matched CSI @1/5/10mm, Fixed CSI/POD/Precision, Pre-Rain Onset Hit Rate,
     Dry-Hour FA@1mm, MAE, RMSE, Wet-MAE, Bias) — enables apples-to-apples comparison
     against CWA Official 1-hour QPF.
  2. `evaluate_heavy_rain_alerts`: Fixed-threshold CSI/POD/Precision/Bias at +10m, +30m,
     and +60m for >=10, >=20, >=40 mm/hr (JMA-style heavy-rain alert verification).
  3. `evaluate_apple_1m_aux`: Auxiliary 1-minute perceptual metrics (1h gauge MAE,
     4-tier exact match, and 25-60m tail moderate/heavy capture).
"""
from __future__ import annotations

import numpy as np


def _binary_metrics(pred_b: np.ndarray, obs_b: np.ndarray) -> dict:
    pb = np.asarray(pred_b, dtype=bool)
    ob = np.asarray(obs_b, dtype=bool)
    h = int((pb & ob).sum())
    m = int((~pb & ob).sum())
    f = int((pb & ~ob).sum())
    csi = h / max(h + m + f, 1) * 100.0
    pod = h / max(h + m, 1) * 100.0
    prec = h / max(h + f, 1) * 100.0
    bias = (h + f) / max(h + m, 1)
    return {
        "csi": round(float(csi), 1),
        "pod": round(float(pod), 1),
        "prec": round(float(prec), 1),
        "bias": round(float(bias), 2),
        "n_obs": int(h + m),
        "n_pred": int(h + f),
    }


def evaluate_1h_accum(
    pred_1h: np.ndarray,
    obs_1h: np.ndarray,
    obs_6: np.ndarray | None = None,
) -> dict:
    """Evaluate 1-hour accumulated rainfall (mm) on flattened or (A, S) arrays.

    Args:
        pred_1h: Predicted 1-hour total rainfall (mm), shape (A, S) or (N,).
        obs_1h:  Observed 1-hour total rainfall (mm), same shape as pred_1h.
        obs_6:   Optional (A, 6, S) or (N, 6) observed 10-min rates (mm/hr) used for
                 Pre-Rain Onset (first 30m < 0.1 mm -> second 30m >= 1.0 mm).
    """
    p1 = np.asarray(pred_1h, dtype=np.float64).reshape(-1)
    o1 = np.asarray(obs_1h, dtype=np.float64).reshape(-1)
    if p1.shape != o1.shape:
        raise ValueError(f"pred_1h and obs_1h shape mismatch: {p1.shape} vs {o1.shape}")

    ok = np.isfinite(p1) & np.isfinite(o1)
    p = np.maximum(p1[ok], 0.0)
    o = np.maximum(o1[ok], 0.0)

    def _fm_csi(th: float) -> float:
        ov = o >= th
        k = int(ov.sum())
        if k == 0:
            return float("nan")
        t_fm = np.partition(p, p.size - k)[p.size - k] if k < p.size else -1.0
        pv = p >= t_fm
        h = int((pv & ov).sum())
        d = int((pv | ov).sum())
        return round(float(h / max(d, 1) * 100.0), 1)

    def _nat(th: float) -> dict:
        return _binary_metrics(p >= th, o >= th)

    pre_rain_hit = float("nan")
    n_prerain = 0
    if obs_6 is not None:
        o6_arr = np.asarray(obs_6, dtype=np.float64)
        if o6_arr.ndim == 3:
            o6_arr = o6_arr.transpose(0, 2, 1).reshape(-1, 6)
        ok6 = ok & np.isfinite(o6_arr).all(axis=1)
        f30 = np.where(ok6, o6_arr[:, :3].sum(axis=1) / 6.0, np.nan)
        s30 = np.where(ok6, o6_arr[:, 3:6].sum(axis=1) / 6.0, np.nan)
        on_m = ok6 & (f30 < 0.1) & (s30 >= 1.0)
        n_prerain = int(on_m.sum())
        if n_prerain > 0:
            pre_rain_hit = round(float((p1[on_m] >= 1.0).mean() * 100.0), 1)

    dry_m = o < 0.1
    dry_fa1 = round(float((p[dry_m] >= 1.0).mean() * 100.0), 2) if dry_m.any() else 0.0
    wet_m = o >= 1.0
    mae = round(float(np.mean(np.abs(p - o))), 3)
    rmse = round(float(np.sqrt(np.mean((p - o) ** 2))), 3)
    wet_mae = round(float(np.mean(np.abs(p[wet_m] - o[wet_m]))), 3) if wet_m.any() else float("nan")
    bias = round(float(p.sum() / max(o.sum(), 1e-6)), 3)

    n1 = _nat(1.0)
    n5 = _nat(5.0)
    n10 = _nat(10.0)
    return {
        "n_valid": int(ok.sum()),
        "wet_ge1mm_pct": round(float(wet_m.mean() * 100.0), 2),
        "fm_csi": {"ge1": _fm_csi(1.0), "ge5": _fm_csi(5.0), "ge10": _fm_csi(10.0)},
        "fixed": {"ge1": n1, "ge5": n5, "ge10": n10},
        "pre_rain_onset_hit_pct": pre_rain_hit,
        "n_pre_rain_events": n_prerain,
        "dry_fa_ge1mm_pct": dry_fa1,
        "mae_mm": mae,
        "rmse_mm": rmse,
        "wet_mae_mm": wet_mae,
        "bias": bias,
    }


def evaluate_heavy_rain_alerts(
    obs_6: np.ndarray,
    pred_6: np.ndarray | None = None,
    alert_masks: dict[str, np.ndarray] | None = None,
    leads: tuple[tuple[int, str], ...] = ((0, "+10m"), (2, "+30m"), (5, "+60m")),
    thresholds: tuple[float, ...] = (10.0, 20.0, 40.0),
) -> dict:
    """Evaluate fixed-threshold heavy-rain alert CSI/POD/Precision at specified lead bins.

    Either supply `alert_masks` mapping `">=10"`, `">=20"`, `">=40"` to boolean (A, 6, S)
    decision masks (calibrated strictly on separate DEV data!), or supply `pred_6`
    (mm/hr) to threshold directly at `pred_6 >= threshold`.
    """
    O = np.asarray(obs_6, dtype=np.float64)
    if alert_masks is None and pred_6 is None:
        raise ValueError("Must supply either pred_6 or alert_masks.")

    out = {}
    for li, label in leads:
        o_l = O[:, li, :]
        ok = np.isfinite(o_l)
        out[label] = {}
        for th in thresholds:
            tk = f">={int(th)}"
            if alert_masks is not None and tk in alert_masks:
                pb = np.asarray(alert_masks[tk][:, li, :], dtype=bool)[ok]
            else:
                P = np.asarray(pred_6, dtype=np.float64)
                p_l = P[:, li, :]
                ok_p = ok & np.isfinite(p_l)
                out[label][tk] = _binary_metrics(p_l[ok_p] >= th, o_l[ok_p] >= th)
                continue
            out[label][tk] = _binary_metrics(pb, o_l[ok] >= th)
    return out


def evaluate_apple_1m_aux(pred_60: np.ndarray, obs_60_gauge: np.ndarray) -> dict:
    """Auxiliary perceptual metrics for 1-minute 60m rolling tracks (vs ground rain gauges)."""
    P = np.maximum(np.asarray(pred_60, dtype=np.float64), 0.0)
    O = np.maximum(np.asarray(obs_60_gauge, dtype=np.float64), 0.0)
    ok = np.isfinite(P).all(axis=1) & np.isfinite(O).all(axis=1)
    P, O = P[ok], O[ok]

    def _apple_tier(r: np.ndarray) -> np.ndarray:
        return np.where(r < 0.25, 0, np.where(r < 2.5, 1, np.where(r < 7.6, 2, 3)))

    mae60 = round(float(np.mean(np.abs(P.mean(axis=1) - O.mean(axis=1)))), 2)
    tp = _apple_tier(P)
    to = _apple_tier(O)
    act = (O >= 0.25) | (P >= 0.25)
    tier4_exact = round(float((tp[act] == to[act]).mean() * 100.0), 1) if act.any() else 100.0

    # 25-60 min tail moderate/heavy capture (obs >= 2.5 mm/hr -> pred >= 1.5 mm/hr)
    P_tail, O_tail = P[:, 25:], O[:, 25:]
    mh = O_tail >= 2.5
    tail_mh_hit = round(float((P_tail[mh] >= 1.5).mean() * 100.0), 1) if mh.any() else 0.0

    return {
        "mae60_gauge_mmhr": mae60,
        "tier4_exact_pct": tier4_exact,
        "tail_25_60m_modheavy_hit_pct": tail_mh_hit,
    }
