"""Automated Integrity & Anti-Leakage Diagnostic Auditor for Benchmark Submissions.

Checks every submission automatically for:
  1. Array shape, finite-value integrity, and physical range [0, 300] mm/hr.
  2. Trivial collapse / anti-gaming patterns (all-zero, constant-flat, always-heavy).
  3. Suspicious future-information leakage heuristics:
     - Abnormally high correlation on Local Convective Initiation (hours with NO radar
       echo at issue time) at +50..+60m far lead compared against the future-radar ceiling.
     - Near-exact copying of future ground-truth arrays.
  4. Suspicious Leave-Self-Out / operational-latency violation heuristic:
     - Abnormally high correlation between +0..+10m forecast and the hidden self-station
       current-10m rain gauge (`prev10`), which is BOTH unavailable under +10m operational
       latency AND forbidden under Leave-Self-Out AnyPoint rules.

IMPORTANT: Automated heuristics catch accidental bugs and blatant leaks, NOT all forms
of subtle overfitting or train/test contamination. True leaderboard verification still
requires honoring the blind-test protocol (frozen model + multi-day buffer / unseen event).
"""
from __future__ import annotations

import numpy as np


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return 0.0
    x, y = a[ok].astype(np.float64), b[ok].astype(np.float64)
    sx, sy = x.std(), y.std()
    if sx < 1e-8 or sy < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def audit_full_island_submission(
    pred_6: np.ndarray,
    obs_6: np.ndarray,
    prev10: np.ndarray,
    oracle_radar6: np.ndarray,
    advected_mask: np.ndarray,
    regime_name: str,
) -> dict:
    """Run automated integrity & causality diagnostics on one full-island regime (A_eval, 6, S)."""
    P = np.asarray(pred_6, dtype=np.float64)
    O = np.asarray(obs_6, dtype=np.float64)
    G_prev = np.asarray(prev10, dtype=np.float64)
    ORA = np.asarray(oracle_radar6, dtype=np.float64)
    ADV = np.asarray(advected_mask, dtype=bool)

    errors: list[str] = []
    warnings: list[str] = []

    if P.shape != O.shape:
        errors.append(f"[{regime_name}] Shape mismatch: expected {O.shape}, got {P.shape}.")
        return {"passed": False, "status": "FAIL_SHAPE", "errors": errors, "warnings": warnings, "diagnostics": {}}

    n_total = int(P.size)
    n_nonfinite = int((~np.isfinite(P)).sum())
    if n_nonfinite > 0:
        pct = 100.0 * n_nonfinite / max(n_total, 1)
        if pct > 5.0:
            errors.append(f"[{regime_name}] Excessive NaN/Inf values: {n_nonfinite} ({pct:.2f}%).")
        else:
            warnings.append(f"[{regime_name}] Contains {n_nonfinite} ({pct:.2f}%) NaN/Inf entries (excluded from eval).")

    fin = np.isfinite(P)
    p_min = float(P[fin].min()) if fin.any() else 0.0
    p_max = float(P[fin].max()) if fin.any() else 0.0
    if p_min < -1e-4:
        warnings.append(f"[{regime_name}] Contains negative rates (min={p_min:.3f} mm/hr); clipped to 0 in eval.")
    if p_max > 350.0:
        warnings.append(f"[{regime_name}] Contains extreme unphysical rates (max={p_max:.1f} mm/hr).")

    # Collapse / anti-gaming checks
    P_clean = np.maximum(np.where(fin, P, 0.0), 0.0)
    frac_zero = float((P_clean < 0.05).mean())
    frac_heavy = float((P_clean >= 10.0).mean())
    within_hr_std = float(P_clean.std(axis=1).mean())
    if frac_zero > 0.999:
        warnings.append(f"[{regime_name}] Near-constant zero prediction ({frac_zero*100:.2f}% < 0.05 mm/hr).")
    if frac_heavy > 0.50:
        warnings.append(f"[{regime_name}] Always-heavy prediction ({frac_heavy*100:.1f}% >= 10 mm/hr).")
    if within_hr_std < 1e-4 and frac_zero <= 0.999:
        warnings.append(f"[{regime_name}] Flat constant curve within 60m (within-hour std={within_hr_std:.5f}); "
                        "cannot capture onset/cessation/trend.")

    # Future-leakage heuristic #1: Far-lead (+50..+60m) exact copy or supernatural local-initiation skill
    ok_far = np.isfinite(P[:, 5, :]) & np.isfinite(O[:, 5, :])
    r_far_all = _safe_corr(P[:, 5, :], O[:, 5, :])
    r_far_ora = _safe_corr(ORA[:, 5, :], O[:, 5, :])
    mae_far_all = float(np.mean(np.abs(P[:, 5, :][ok_far] - O[:, 5, :][ok_far]))) if ok_far.any() else 0.0

    # Local Convective Initiation subset (NO radar echo existed at issue time!)
    local_wet = (~ADV) & ok_far & (O[:, 5, :] >= 3.0)
    r_far_local = _safe_corr(P[:, 5, :][~ADV], O[:, 5, :][~ADV])
    if local_wet.sum() >= 30:
        mae_p_loc = float(np.mean(np.abs(P[:, 5, :][local_wet] - O[:, 5, :][local_wet])))
        mae_o_loc = float(np.mean(np.abs(ORA[:, 5, :][local_wet] - O[:, 5, :][local_wet])))
    else:
        mae_p_loc, mae_o_loc = float("nan"), float("nan")

    if r_far_all > 0.95 and mae_far_all < 0.25:
        errors.append(
            f"[{regime_name}] HIGH_LEAKAGE_RISK: +50..+60m forecast is nearly identical to future ground truth "
            f"(r={r_far_all:.3f}, MAE={mae_far_all:.3f}). Check timestamp alignment!"
        )
    elif r_far_local > 0.72 and r_far_all > max(r_far_ora + 0.20, 0.75):
        warnings.append(
            f"[{regime_name}] SUSPICIOUS_FUTURE_LEAKAGE: +50..+60m correlation on un-echoed local initiation "
            f"is abnormally high (r_local={r_far_local:.3f}, r_all={r_far_all:.3f} vs future-radar {r_far_ora:.3f}). "
            "Verify strict t_wall cutoff and zero train/test date overlap."
        )

    # Self-gauge / latency-leakage heuristic #2: +0..+10m vs hidden current self-gauge prev10
    r_lead0_prev10 = _safe_corr(P[:, 0, :], G_prev)
    r_lead0_obs0 = _safe_corr(P[:, 0, :], O[:, 0, :])
    r_ora0_obs0 = _safe_corr(ORA[:, 0, :], O[:, 0, :])
    if r_lead0_prev10 > 0.92:
        warnings.append(
            f"[{regime_name}] SELF_GAUGE_OR_LATENCY_LEAK_WARNING: Lead-0 forecast correlates suspiciously "
            f"strongly with hidden current self-gauge prev10 (r={r_lead0_prev10:.3f}). Verify Leave-Self-Out "
            "masking and +10m operational gauge/radar latency!"
        )
    if r_lead0_obs0 > 0.96 and r_lead0_obs0 > r_ora0_obs0 + 0.15:
        errors.append(
            f"[{regime_name}] HIGH_LEAKAGE_RISK: Lead-0 forecast matches future ground truth far beyond "
            f"future-radar physical ceiling (r={r_lead0_obs0:.3f} vs future-radar {r_ora0_obs0:.3f})."
        )

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return {
        "passed": len(errors) == 0,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "diagnostics": {
            "n_nonfinite": n_nonfinite,
            "min_mmhr": round(p_min, 3),
            "max_mmhr": round(p_max, 2),
            "frac_zero_pct": round(frac_zero * 100.0, 2),
            "within_hour_mean_std": round(within_hr_std, 3),
            "r_lead0_vs_hidden_prev10": round(r_lead0_prev10, 3),
            "r_lead5_vs_obs": round(r_far_all, 3),
            "r_lead5_future_radar_ref": round(r_far_ora, 3),
            "r_lead5_local_init": round(r_far_local, 3),
            "mae_lead5_local_init_wet": round(mae_p_loc, 2) if np.isfinite(mae_p_loc) else None,
            "mae_lead5_local_init_oracle_ref": round(mae_o_loc, 2) if np.isfinite(mae_o_loc) else None,
        },
    }


def audit_1min_submission(pred_60: np.ndarray, obs_60_gauge: np.ndarray, obs_60_2m: np.ndarray) -> dict:
    """Run automated integrity & causality diagnostics on Track B (726, 60) 1-minute submission."""
    P = np.asarray(pred_60, dtype=np.float64)
    OG = np.asarray(obs_60_gauge, dtype=np.float64)
    O2 = np.asarray(obs_60_2m, dtype=np.float64)

    errors: list[str] = []
    warnings: list[str] = []

    if P.shape != OG.shape:
        errors.append(f"[TrackB_1min] Shape mismatch: expected {OG.shape}, got {P.shape}.")
        return {"passed": False, "status": "FAIL_SHAPE", "errors": errors, "warnings": warnings, "diagnostics": {}}

    n_nonfinite = int((~np.isfinite(P)).sum())
    if n_nonfinite > 0:
        errors.append(f"[TrackB_1min] Contains {n_nonfinite} NaN/Inf values.")

    fin = np.isfinite(P)
    p_min = float(P[fin].min()) if fin.any() else 0.0
    p_max = float(P[fin].max()) if fin.any() else 0.0
    if p_min < -1e-4:
        warnings.append(f"[TrackB_1min] Negative rates detected (min={p_min:.3f}); clipped to 0 in eval.")

    # Check if 45-60m far minutes magically copy future gauge or future 2m radar
    r_tail_g = _safe_corr(P[:, 45:], OG[:, 45:])
    r_tail_2m = _safe_corr(P[:, 45:], O2[:, 45:])
    if r_tail_g > 0.94 or r_tail_2m > 0.94:
        errors.append(
            f"[TrackB_1min] HIGH_LEAKAGE_RISK: +45..+60m predictions match future truth too closely "
            f"(r_gauge={r_tail_g:.3f}, r_2m={r_tail_2m:.3f}). Check timestamp offset!"
        )

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return {
        "passed": len(errors) == 0,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "diagnostics": {
            "n_nonfinite": n_nonfinite,
            "min_mmhr": round(p_min, 3),
            "max_mmhr": round(p_max, 2),
            "r_45_60m_vs_gauge": round(r_tail_g, 3),
            "r_45_60m_vs_2m_radar": round(r_tail_2m, 3),
        },
    }
