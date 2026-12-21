"""Minimal Open Reference Baseline & Developer Template (Strictly Causal Radar Persistence).

Demonstrates the complete end-to-end developer workflow using ONLY the bundled public CWA
causal input pack (`data/inputs_public_cwa_3season.npz`):
  1. Loads causal past 10-minute composite radar frames (strictly <= t_q = t_wall - 10m).
  2. Samples station pixels and converts dBZ -> mm/hr using standard Marshall-Palmer Z-R.
  3. Demonstrates how to apply strict 5-fold spatial Leave-Self-Out masking if using gauges.
  4. Saves a valid benchmark submission `.npz` ready for `python -m benchmark.evaluate`!

Run:
    python baselines/run_persistence_baseline.py --out outputs/persistence_sub.npz
    python -m benchmark.evaluate --track full_island --pred outputs/persistence_sub.npz --name "RadarPersistence"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_PACK = REPO_ROOT / "data" / "inputs_public_cwa_3season.npz"
REGIMES = ("Dec20_Winter", "Jul27_Thunderstorm", "Aug09_Monsoon")


def dbz_to_mmhr(dbz: np.ndarray) -> np.ndarray:
    """Standard Marshall-Palmer Z-R conversion: Z = 200 * R^1.6."""
    return np.where(dbz > 1.0, np.power(10.0, (dbz - 23.0103) / 16.0), 0.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a strictly causal radar-persistence submission.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "persistence_submission.npz")
    args = parser.parse_args()

    inp = np.load(INPUT_PACK)
    sx = inp["station_grid_x"]  # (1308,)
    sy = inp["station_grid_y"]  # (1308,)
    # NOTE: If your model uses `gpast_mmhr`, ALWAYS enforce Leave-Self-Out AnyPoint using `station_lso_fold5`
    # so station s NEVER sees its own past rain gauge when predicting at station s!
    _fold5 = inp["station_lso_fold5"]  # (1308,)

    out_arrays: dict[str, np.ndarray] = {}
    for reg in REGIMES:
        radar_u8 = inp[f"{reg}__radar_u8"]     # (U, 384, 256) uint8; dBZ = radar_u8 / 3.0
        radar_idx = inp[f"{reg}__radar_idx"]   # (A, 6) indices for [t_q-50m .. t_q]

        # Most recent causal radar frame available at t_wall is index 5 (t_q = t_wall - 10 min)
        latest_frames_dbz = radar_u8[radar_idx[:, 5]].astype(np.float32) / 3.0  # (A, 384, 256)
        r_station_now = dbz_to_mmhr(latest_frames_dbz[:, sy, sx])               # (A, 1308)

        # Persistence forecast: repeat latest causal intensity across all 6 x 10-min future bins
        pred6 = np.repeat(r_station_now[:, None, :], 6, axis=1).astype(np.float32)  # (A, 6, 1308)
        out_arrays[f"{reg}__pred6"] = pred6
        print(f"Prepared {reg}: pred6 shape={pred6.shape}, mean={pred6.mean():.3f} mm/hr")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out_arrays)
    print(f"Saved causal persistence submission -> {args.out}")


if __name__ == "__main__":
    main()
