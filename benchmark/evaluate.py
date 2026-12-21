"""Unified Command-Line Evaluator for Taiwan 0-60 Min Rainfall Nowcasting Benchmark.

Usage examples:
  # 1. Print official reference leaderboard (Current Best vs CWA vs JMA vs Oracle Ceiling)
  python -m benchmark.evaluate --list-reference

  # 2. Evaluate a developer's Full-Island 3-Season submission (Tracks A, C, D)
  python -m benchmark.evaluate --track full_island --pred outputs/my_model_3season.npz --name "MyModel"

  # 3. Evaluate a developer's 1-Minute Real-Latency submission (Track B, 6 stations x 726 windows)
  python -m benchmark.evaluate --track 1min --pred outputs/my_model_1min.npz --name "MyModel-1m"

  # 4. Evaluate built-in open baselines directly (Radar Persistence / CWA Official 1h QPF)
  python -m benchmark.evaluate --track full_island --builtin radar_persist
  python -m benchmark.evaluate --track full_island --builtin cwa_qpf_lag20
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark.accum_1h import (
    evaluate_1h_accum,
    evaluate_apple_1m_aux,
    evaluate_heavy_rain_alerts,
)
from benchmark.causality_audit import audit_1min_submission, audit_full_island_submission
from benchmark.curve_iou import evaluate_curve_iou_batch
from benchmark.ux60 import evaluate_ux60

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
LEADERBOARD_PATH = REPO_ROOT / "results" / "leaderboard.json"
REGIMES = ("Dec20_Winter", "Jul27_Thunderstorm", "Aug09_Monsoon")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slice_pred(arr: np.ndarray, total_a: int, ev_start: int, ev_stop: int, name: str) -> np.ndarray:
    """Accept either full (A_total, 6, S) or pre-sliced (A_eval, 6, S) arrays."""
    ev_n = ev_stop - ev_start
    if arr.shape[0] == total_a:
        return arr[ev_start:ev_stop]
    if arr.shape[0] == ev_n:
        return arr
    raise ValueError(
        f"[{name}] Axis-0 length must be {total_a} (all anchors incl. warm-up) "
        f"or {ev_n} (eval slice only), got {arr.shape[0]}."
    )


def evaluate_full_island(
    pred_npz_path: Path | None,
    builtin: str | None,
    model_name: str,
    gt_path: Path = DATA_DIR / "gt_full_island_3season.npz",
) -> dict:
    gt = np.load(gt_path)
    sub = np.load(pred_npz_path) if pred_npz_path is not None else None

    results: dict = {
        "track": "full_island",
        "model_name": model_name,
        "gt_sha256": _sha256(gt_path),
        "pred_sha256": _sha256(pred_npz_path) if pred_npz_path is not None else f"builtin:{builtin}",
        "regimes": {},
    }

    for reg in REGIMES:
        ev0 = int(gt[f"{reg}__eval_start"])
        ev1 = int(gt[f"{reg}__eval_stop"])
        sl = slice(ev0, ev1)
        obs6_full = gt[f"{reg}__obs6"]
        total_a = obs6_full.shape[0]
        obs6 = obs6_full[sl].astype(np.float32)
        obs1 = gt[f"{reg}__obs1"][sl].astype(np.float32)
        prev10 = gt[f"{reg}__prev10"][sl].astype(np.float32)
        adv_m = gt[f"{reg}__advected_mask"][sl].astype(bool)
        ora6 = gt[f"{reg}__oracle_radar6"][sl].astype(np.float32)

        if builtin == "radar_persist":
            pred6 = gt[f"{reg}__radar_persist6"][sl].astype(np.float32)
            alert_masks = None
        elif builtin == "oracle_radar":
            pred6 = ora6
            alert_masks = None
        elif builtin in ("cwa_qpf_lag20", "cwa_qpf_lag10"):
            if reg != "Dec20_Winter":
                continue
            q = gt[f"{reg}__{builtin}"][sl].astype(np.float32)
            pred6 = np.repeat(q[:, None, :], 6, axis=1)
            alert_masks = None
        else:
            assert sub is not None
            key_candidates = [f"{reg}__pred6", reg]
            found_k = next((k for k in key_candidates if k in sub.files), None)
            if found_k is None:
                continue
            pred6 = _slice_pred(sub[found_k].astype(np.float32), total_a, ev0, ev1, f"{reg}:{found_k}")
            alert_masks = {}
            for th in (10, 20, 40):
                ak = f"{reg}__alert_ge{th}"
                if ak in sub.files:
                    alert_masks[f">={th}"] = _slice_pred(
                        sub[ak].astype(bool), total_a, ev0, ev1, f"{reg}:{ak}"
                    )
            if not alert_masks:
                alert_masks = None

        A, _, S = obs6.shape
        st_ids = np.tile(np.arange(S, dtype=np.int32), A)
        p_flat = pred6.transpose(0, 2, 1).reshape(A * S, 6)
        o_flat = obs6.transpose(0, 2, 1).reshape(A * S, 6)

        audit = audit_full_island_submission(pred6, obs6, prev10, ora6, adv_m, reg)
        ciou = evaluate_curve_iou_batch(p_flat, o_flat, max_shift=1, station_ids=st_ids)
        ux = evaluate_ux60(pred6, obs6, prev10, obs1, advected_mask=adv_m)
        acc1h = evaluate_1h_accum(pred6.mean(axis=1), obs1, obs6)
        heavy = evaluate_heavy_rain_alerts(obs6, pred_6=pred6, alert_masks=alert_masks)

        results["regimes"][reg] = {
            "causality_audit": audit,
            "curve_iou": ciou,
            "ux60": ux,
            "accum_1h": acc1h,
            "heavy_rain_alerts": heavy,
            "alert_mode": "dedicated_dev_calibrated_masks" if alert_masks is not None else "direct_intensity_threshold",
        }

    return results


def evaluate_1min_track(
    pred_npz_path: Path | None,
    builtin: str | None,
    model_name: str,
    gt_path: Path = DATA_DIR / "gt_1min_dec20_6st.npz",
) -> dict:
    gt = np.load(gt_path)
    obs_g = gt["obs60_gauge"].astype(np.float32)
    obs_2m = gt["obs60_2m_radar"].astype(np.float32)
    st_idx = gt["window_station_idx"].astype(np.int32)

    if builtin == "oracle_2m_radar":
        pred60 = obs_2m.copy()
    else:
        assert pred_npz_path is not None
        sub = np.load(pred_npz_path)
        key = "pred60" if "pred60" in sub.files else sub.files[0]
        pred60 = sub[key].astype(np.float32)

    audit = audit_1min_submission(pred60, obs_g, obs_2m)
    ciou_g = evaluate_curve_iou_batch(pred60, obs_g, max_shift=5, station_ids=st_idx)
    ciou_2m = evaluate_curve_iou_batch(pred60, obs_2m, max_shift=5, station_ids=st_idx)
    aux_g = evaluate_apple_1m_aux(pred60, obs_g)

    return {
        "track": "1min",
        "model_name": model_name,
        "gt_sha256": _sha256(gt_path),
        "pred_sha256": _sha256(pred_npz_path) if pred_npz_path is not None else f"builtin:{builtin}",
        "causality_audit": audit,
        "vs_white_gauge": {**ciou_g, **aux_g},
        "vs_2m_radar": ciou_2m,
    }


def _print_full_island_report(res: dict) -> None:
    lb = json.loads(LEADERBOARD_PATH.read_text()) if LEADERBOARD_PATH.exists() else None
    print(f"\n=== Taiwan 0-60m Rainfall Nowcast Benchmark — Full-Island Report ({res['model_name']}) ===")
    for reg, d in res["regimes"].items():
        aud = d["causality_audit"]
        c = d["curve_iou"]
        u = d["ux60"]
        a = d["accum_1h"]
        h = d["heavy_rain_alerts"]
        print(f"\n[{reg}]  Causality Audit: {aud['status']}")
        for e in aud["errors"]:
            print(f"  ERROR: {e}")
        for w in aud["warnings"]:
            print(f"  WARN : {w}")
        print(
            f"  Curve-IoU : Active={c['active_iou_mean']:5.1f}% (Med={c['active_iou_median']:4.1f}% "
            f"Under={c['underfill_pct']:4.1f}% Over={c['overshoot_pct']:4.1f}%) | "
            f"Wet>=1mm={c['wet1_iou_mean']:5.1f}% Wet>=3mm={c['wet3_iou_mean']:5.1f}% | "
            f"±10m={c['soft_shift_iou']:5.1f}% DryExact={c['dry_exact_pct']:4.1f}%"
        )
        print(
            f"  UX-60     : Score={u['ux60_score']:5.2f} | Trend={u['trend_shape']['trend_match_pct']:4.1f}% "
            f"On10={u['onset_cess']['onset_hit10m_pct']:4.1f}% Ces10={u['onset_cess']['cess_hit10m_pct']:4.1f}% | "
            f"DryFA={u['peaks_phantom']['dry_hour_fa_pct']:4.2f}% Flip={u['stability']['flipflop_pct']:4.1f}%"
        )
        print(
            f"  1h Accum  : FM-CSI(1/5/10)={a['fm_csi']['ge1']}/{a['fm_csi']['ge5']}/{a['fm_csi']['ge10']}% | "
            f"Fixed>=1 CSI={a['fixed']['ge1']['csi']}% (POD={a['fixed']['ge1']['pod']}% Prec={a['fixed']['ge1']['prec']}%) | "
            f"PreRain={a['pre_rain_onset_hit_pct']}% | DryFA1={a['dry_fa_ge1mm_pct']}% | "
            f"MAE={a['mae_mm']:.3f} RMSE={a['rmse_mm']:.3f} WetMAE={a['wet_mae_mm']:.3f} Bias={a['bias']:.3f}"
        )
        print(
            f"  Heavy CSI : +10m(>=20/40)={h['+10m']['>=20']['csi']:.1f}/{h['+10m']['>=40']['csi']:.1f}% | "
            f"+30m(>=10/20/40)={h['+30m']['>=10']['csi']:.1f}/{h['+30m']['>=20']['csi']:.1f}/{h['+30m']['>=40']['csi']:.1f}% "
            f"({d['alert_mode']})"
        )
        if lb and reg in lb.get("track_a_full_island", {}):
            ref_b = lb["track_a_full_island"][reg].get("exptech_current_best")
            if ref_b:
                print(
                    f"  [Ref Best]: ActiveIoU={ref_b['active_iou_mean']:.1f}% Wet1={ref_b['wet1_iou_mean']:.1f}% "
                    f"UX60={ref_b['ux60_score']:.2f} 1hMAE={ref_b['mae_1h']:.3f} "
                    f"FM1/5/10={ref_b['fm_csi_1']}/{ref_b['fm_csi_5']}/{ref_b['fm_csi_10']}%"
                )


def _print_1min_report(res: dict) -> None:
    aud = res["causality_audit"]
    vg = res["vs_white_gauge"]
    v2 = res["vs_2m_radar"]
    print(f"\n=== Taiwan 0-60m Rainfall Nowcast Benchmark — Track B 1-Min Real-Latency ({res['model_name']}) ===")
    print(f"  Causality Audit: {aud['status']}")
    for e in aud["errors"]:
        print(f"  ERROR: {e}")
    for w in aud["warnings"]:
        print(f"  WARN : {w}")
    print(
        f"  vs White Gauge (726 win): ActiveIoU={vg['active_iou_mean']:5.1f}% (Med={vg['active_iou_median']:4.1f}% "
        f"U={vg['underfill_pct']:4.1f}% O={vg['overshoot_pct']:4.1f}%) | "
        f"0-20/20-40/40-60={vg['seg_iou']['0_20m']:.1f}/{vg['seg_iou']['20_40m']:.1f}/{vg['seg_iou']['40_60m']:.1f}% | "
        f"±5m={vg['soft_shift_iou']:.1f}% DryEx={vg['dry_exact_pct']:.1f}% | "
        f"1hMAE={vg['mae60_gauge_mmhr']:.2f} T4={vg['tier4_exact_pct']:.1f}% TailMH={vg['tail_25_60m_modheavy_hit_pct']:.1f}%"
    )
    print(
        f"  vs 2m Radar    (726 win): ActiveIoU={v2['active_iou_mean']:5.1f}% (Med={v2['active_iou_median']:4.1f}%) | "
        f"0-20/20-40/40-60={v2['seg_iou']['0_20m']:.1f}/{v2['seg_iou']['20_40m']:.1f}/{v2['seg_iou']['40_60m']:.1f}% | "
        f"±5m={v2['soft_shift_iou']:.1f}%"
    )


def print_reference_leaderboard() -> None:
    lb = json.loads(LEADERBOARD_PATH.read_text())
    print("\n=== Official Reference Leaderboard (Taiwan 0-60 Min Rainfall Nowcasting Benchmark) ===")
    for reg in REGIMES:
        print(f"\n[{reg}]")
        for k, row in lb["track_a_full_island"][reg].items():
            print(
                f"  {row['label']:34s} | ActIoU={row['active_iou_mean']:5.1f}% Wet1={row['wet1_iou_mean']:5.1f}% "
                f"UX60={row['ux60_score']:5.2f} | FM1/5/10={row['fm_csi_1']:4.1f}/{row['fm_csi_5']:4.1f}/{row['fm_csi_10']:4.1f}% "
                f"| MAE={row['mae_1h']:.3f}"
            )
    print("\n[Track B: 1-Min Real-Latency (Dec20, 6 Stations, 726 Windows, vs White Gauge)]")
    for k, row in lb["track_b_1min_real_latency"]["vs_white_gauge"].items():
        print(
            f"  {row['label']:34s} | ActIoU={row['active_iou_mean']:5.1f}% (Med={row['active_iou_median']:4.1f}%) "
            f"| 0-20/20-40/40-60={row['seg_0_20m']:.1f}/{row['seg_20_40m']:.1f}/{row['seg_40_60m']:.1f}% | ±5m={row['soft_5m_iou']:.1f}%"
        )
    print("\n[Track D: Heavy-Rain Alert +30m Fixed CSI (JMA HRPN Published Ref Included With Cross-Region Caveat)]")
    for reg, row in lb["track_d_heavy_rain_alerts"].items():
        print(f"  {reg:24s} | +30m >=10mm/h={row['+30m']['>=10']} | >=20mm/h={row['+30m']['>=20']} | >=40mm/h={row['+30m']['>=40']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Taiwan 0-60m Rainfall Nowcast Benchmark Evaluator")
    parser.add_argument("--list-reference", action="store_true", help="Print official reference leaderboard and exit.")
    parser.add_argument("--track", choices=["full_island", "1min"], default="full_island")
    parser.add_argument("--pred", type=Path, default=None, help="Path to submission .npz file.")
    parser.add_argument(
        "--builtin",
        choices=["radar_persist", "cwa_qpf_lag20", "cwa_qpf_lag10", "oracle_radar", "oracle_2m_radar"],
        default=None,
        help="Evaluate a built-in open reference baseline instead of --pred.",
    )
    parser.add_argument("--name", type=str, default=None, help="Display name of your model.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save full JSON report.")
    args = parser.parse_args()

    if args.list_reference:
        print_reference_leaderboard()
        return

    if args.pred is None and args.builtin is None:
        parser.error("Provide either --pred <path.npz>, --builtin <name>, or --list-reference.")

    m_name = args.name or (args.builtin if args.builtin else args.pred.stem)
    if args.track == "full_island":
        res = evaluate_full_island(args.pred, args.builtin, m_name)
        _print_full_island_report(res)
    else:
        res = evaluate_1min_track(args.pred, args.builtin, m_name)
        _print_1min_report(res)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\nSaved full JSON report -> {args.out_json}")


if __name__ == "__main__":
    main()
