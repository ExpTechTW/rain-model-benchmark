"""Automated Unit & End-to-End Integration Tests for rain-model-benchmark."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark.accum_1h import evaluate_1h_accum, evaluate_heavy_rain_alerts
from benchmark.causality_audit import audit_1min_submission, audit_full_island_submission
from benchmark.curve_iou import evaluate_curve_iou_batch, rate_to_visual_h, single_window_curve_iou
from benchmark.evaluate import DATA_DIR, evaluate_1min_track, evaluate_full_island
from benchmark.ux60 import evaluate_ux60
from benchmark.visualize import render_full_island_snapshot


class TestCurveIoU(unittest.TestCase):
    def test_exact_identity_and_dry_separation(self) -> None:
        pred = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # dry exact
            [0.0, 3.0, 6.0, 9.0, 3.0, 0.0],     # perfect wet match
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # pure miss -> 0%
            [6.0, 6.0, 0.0, 0.0, 0.0, 0.0],     # pure dry FA -> 0%
            [2.0, 4.0, 8.0, 4.0, 2.0, 0.0],     # partial overlap
        ], dtype=np.float32)
        obs = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 6.0, 9.0, 3.0, 0.0],
            [0.0, 3.0, 6.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 6.0, 9.0, 3.0, 0.0],
        ], dtype=np.float32)
        res = evaluate_curve_iou_batch(pred, obs, max_shift=1)
        self.assertEqual(res["n_obs_dry"], 2)
        self.assertEqual(res["n_active"], 4)
        self.assertAlmostEqual(res["dry_exact_pct"], 50.0, places=1)
        # Curve-IoU + Under + Over == 100%
        total = res["active_iou_mean"] + res["underfill_pct"] + res["overshoot_pct"]
        self.assertAlmostEqual(total, 100.0, places=1)

        s0 = single_window_curve_iou(pred[0], obs[0])
        self.assertEqual(s0["state"], "dry_exact")
        self.assertEqual(s0["iou"], 100.0)
        s1 = single_window_curve_iou(pred[1], obs[1])
        self.assertEqual(s1["state"], "active")
        self.assertAlmostEqual(s1["iou"], 100.0, places=3)

    def test_visual_height_monotone_bounds(self) -> None:
        r = np.array([-5.0, 0.0, 1.0, 2.5, 7.6, 30.0, 150.0], dtype=np.float32)
        h = rate_to_visual_h(r)
        self.assertEqual(float(h[0]), 0.0)
        self.assertEqual(float(h[1]), 0.0)
        self.assertAlmostEqual(float(h[-2]), 1.0, places=5)
        self.assertAlmostEqual(float(h[-1]), 1.0, places=5)
        self.assertTrue(np.all(np.diff(h) >= 0.0))


class TestUX60AntiGaming(unittest.TestCase):
    def test_oracle_beats_shifted_beats_cheaters(self) -> None:
        A, S = 20, 120
        T = A + 8
        series = np.zeros((T, S), np.float64)
        wave = np.array([0.0, 0.0, 3.0, 9.0, 18.0, 12.0, 6.0, 3.0, 0.0, 0.0, 0.0, 0.0])
        for s in range(S):
            if s % 2 == 0:
                t0 = (s // 2) % (T - len(wave) + 1)
                series[t0:t0 + len(wave), s] = wave
        O = np.stack([series[a + 1:a + 7] for a in range(A)], axis=0)
        G_now = series[:A]

        r_ora = evaluate_ux60(O, O, G_now)
        r_shf = evaluate_ux60(np.pad(O[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode="edge"), O, G_now)
        r_flt = evaluate_ux60(np.repeat(O.mean(axis=1, keepdims=True), 6, axis=1), O, G_now)
        r_rev = evaluate_ux60(O[:, ::-1, :], O, G_now)
        r_zer = evaluate_ux60(np.zeros_like(O), O, G_now)
        r_hvy = evaluate_ux60(np.full_like(O, 15.0), O, G_now)

        self.assertGreater(r_ora["ux60_score"], 95.0)
        self.assertGreater(r_shf["ux60_score"], r_flt["ux60_score"] + 15.0)
        self.assertLess(r_flt["pillars"]["1_trend_shape_25"], 1.0)
        self.assertLess(r_flt["ux60_score"], 50.0)
        self.assertLess(r_rev["ux60_score"], 50.0)
        self.assertLess(r_zer["ux60_score"], 5.0)
        self.assertLess(r_hvy["ux60_score"], 5.0)


class TestCausalityAuditAndEndToEnd(unittest.TestCase):
    def test_causality_audit_catches_future_copy(self) -> None:
        gt = np.load(DATA_DIR / "gt_full_island_3season.npz")
        ev0, ev1 = int(gt["Dec20_Winter__eval_start"]), int(gt["Dec20_Winter__eval_stop"])
        obs6 = gt["Dec20_Winter__obs6"][ev0:ev1]
        prev10 = gt["Dec20_Winter__prev10"][ev0:ev1]
        ora6 = gt["Dec20_Winter__oracle_radar6"][ev0:ev1]
        adv_m = gt["Dec20_Winter__advected_mask"][ev0:ev1]
        pers6 = gt["Dec20_Winter__radar_persist6"][ev0:ev1]

        # Clean causal persistence should pass without errors
        a_clean = audit_full_island_submission(pers6, obs6, prev10, ora6, adv_m, "Dec20_Winter")
        self.assertTrue(a_clean["passed"])

        # Copying ground truth obs6 MUST fail with HIGH_LEAKAGE_RISK!
        a_leak = audit_full_island_submission(obs6, obs6, prev10, ora6, adv_m, "Dec20_Winter")
        self.assertFalse(a_leak["passed"])
        self.assertTrue(any("HIGH_LEAKAGE_RISK" in e for e in a_leak["errors"]))

        # Copying hidden self-gauge prev10 MUST trigger self-gauge warning!
        p_self = np.repeat(np.nan_to_num(prev10, nan=0.0)[:, None, :], 6, axis=1)
        a_self = audit_full_island_submission(p_self, obs6, prev10, ora6, adv_m, "Dec20_Winter")
        self.assertTrue(any("SELF_GAUGE" in w for w in a_self["warnings"]))

    def test_builtin_evaluators_and_1min_track(self) -> None:
        r_cwa = evaluate_full_island(None, "cwa_qpf_lag20", "CWA_Lag20")
        self.assertIn("Dec20_Winter", r_cwa["regimes"])
        acc = r_cwa["regimes"]["Dec20_Winter"]["accum_1h"]
        self.assertAlmostEqual(acc["mae_mm"], 0.733, places=2)
        self.assertAlmostEqual(acc["fm_csi"]["ge1"], 36.8, places=0)

        r_pers = evaluate_full_island(None, "radar_persist", "Persistence")
        self.assertEqual(set(r_pers["regimes"].keys()), {"Dec20_Winter", "Jul27_Thunderstorm", "Aug09_Monsoon"})

        r_1m = evaluate_1min_track(None, "oracle_2m_radar", "Oracle2m")
        self.assertAlmostEqual(r_1m["vs_white_gauge"]["active_iou_mean"], 32.55, places=1)
        # Note: oracle_2m_radar intentionally copies 2m radar, so 1min audit flags it!
        self.assertFalse(r_1m["causality_audit"]["passed"])

    def test_visualize_snapshot_png(self) -> None:
        gt = np.load(DATA_DIR / "gt_full_island_3season.npz")
        p6 = gt["Dec20_Winter__radar_persist6"]
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "test_snap.png"
            render_full_island_snapshot(p6, "Dec20_Winter", out_png, model_name="TestPersist")
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 10_000)

    def test_accum_and_heavy_alerts(self) -> None:
        o6 = np.zeros((10, 6, 5), dtype=np.float32)
        o6[:, 2, 0] = 25.0
        p6 = o6.copy()
        h = evaluate_heavy_rain_alerts(o6, pred_6=p6)
        self.assertEqual(h["+30m"][">=20"]["csi"], 100.0)
        a = evaluate_1h_accum(p6.mean(axis=1), o6.mean(axis=1), o6)
        self.assertEqual(a["mae_mm"], 0.0)

    def test_open_data_manifest_checksums_and_causality(self) -> None:
        import hashlib
        import json

        man = json.loads((DATA_DIR / "manifest.json").read_text())
        for fname, expected in man["files_sha256"].items():
            fp = DATA_DIR / fname
            self.assertTrue(fp.exists(), f"Missing data file {fname}")
            actual = hashlib.sha256(fp.read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"SHA256 mismatch for {fname}")

        # Verify DEM grid aligns identically with 10m radar input grid
        dem = np.load(DATA_DIR / "terrain_taiwan_dem.npz")
        inp = np.load(DATA_DIR / "inputs_public_cwa_3season.npz")
        self.assertEqual(dem["elev_m"].shape, (384, 256))
        self.assertAlmostEqual(float(dem["grid_lon0"]), float(inp["grid_lon0"]), places=6)
        self.assertAlmostEqual(float(dem["grid_lat0"]), float(inp["grid_lat0"]), places=6)

        # Verify Dec20 surface weather has ZERO post-cutoff timestamps (> max_twall - 600s)
        wx = np.load(DATA_DIR / "inputs_dec20_surface_weather.npz")
        max_twall = int(inp["Dec20_Winter__ts_wall"].max())
        self.assertTrue(np.all(wx["ts_epoch"] <= max_twall - 600))


if __name__ == "__main__":
    unittest.main()
