"""Apple-Weather-Style 60-Minute Comparison Plotter (PNG Snapshot & Sliding GIF).

Allows ANY developer to visually inspect their benchmark submission alongside the
observed rain gauge staircase ("white staircase") with live Curve-IoU overlap badges.

Usage examples:
  # Render a 6-station snapshot PNG from a Full-Island submission
  python -m benchmark.visualize --mode full_island --regime Dec20_Winter \
      --pred outputs/my_model.npz --out outputs/dec20_compare.png

  # Render a sliding 60-minute animated GIF from a Track B 1-min submission
  python -m benchmark.visualize --mode 1min --pred outputs/my_model_1min.npz \
      --out outputs/track_b_sliding.gif
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from benchmark.curve_iou import rate_to_visual_h, single_window_curve_iou

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
TZ8 = dt.timezone(dt.timedelta(hours=8))

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang TC", "Noto Sans CJK TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_full_island_snapshot(
    pred6: np.ndarray,
    regime: str,
    out_path: Path,
    model_name: str = "Submitted Model",
    station_ids: list[str] | None = None,
    anchor_idx: int | None = None,
    gt_path: Path = DATA_DIR / "gt_full_island_3season.npz",
    stations_path: Path = DATA_DIR / "stations.json",
) -> Path:
    """Render a 2x3 dark-theme Apple-Weather-style 60m comparison snapshot PNG."""
    gt = np.load(gt_path)
    st_doc = json.loads(stations_path.read_text())
    st_list = st_doc["stations"]
    id_to_info = {s["id"]: s for s in st_list}

    ev0 = int(gt[f"{regime}__eval_start"])
    ev1 = int(gt[f"{regime}__eval_stop"])
    obs6 = gt[f"{regime}__obs6"][ev0:ev1].astype(np.float32)
    ts_wall = gt[f"{regime}__ts_wall"][ev0:ev1]
    if pred6.shape[0] == gt[f"{regime}__obs6"].shape[0]:
        pred6 = pred6[ev0:ev1]

    A = obs6.shape[0]
    ai = A // 2 if anchor_idx is None else int(np.clip(anchor_idx, 0, A - 1))
    t_str = dt.datetime.fromtimestamp(int(ts_wall[ai]), TZ8).strftime("%Y-%m-%d %H:%M CST")

    # Select 6 active stations if user did not specify
    if station_ids:
        chosen = [id_to_info[sid] for sid in station_ids if sid in id_to_info][:6]
    else:
        o_sum = np.nan_to_num(obs6[ai], nan=0.0).mean(axis=0)
        top_idx = np.argsort(o_sum)[::-1]
        # Pick 6 well-spread wet stations (diverse intensities)
        wet_idx = [int(i) for i in top_idx if o_sum[i] >= 0.5]
        if len(wet_idx) >= 6:
            picks = [wet_idx[int(k * (len(wet_idx) - 1) / 5)] for k in range(6)]
        else:
            picks = [int(i) for i in top_idx[:6]]
        chosen = [st_list[i] for i in picks]

    fig = plt.figure(figsize=(14.0, 7.6), dpi=150, facecolor="#0B1120")
    fig.text(
        0.03, 0.955,
        f"Taiwan 0-60m Rainfall Nowcast Visual Audit — {regime} ({t_str})",
        fontsize=12.5, fontweight="bold", color="#F8FAFC", ha="left", va="center",
    )
    fig.text(
        0.03, 0.922,
        f"Bright Blue Bars: {model_name}   |   White Staircase: Observed Rain Gauge (0.5mm Tipping Bucket)   |   Badge: Curve-IoU",
        fontsize=8.5, color="#94A3B8", ha="left", va="center",
    )

    x6 = np.arange(1, 7)
    h_mod = float(rate_to_visual_h(np.array([2.5]))[0])
    h_hvy = float(rate_to_visual_h(np.array([7.6]))[0])

    for k, info in enumerate(chosen):
        si = info["index"]
        ri, ci = k // 3, k % 3
        ax = fig.add_axes([0.045 + ci * 0.32, 0.50 - ri * 0.43, 0.285, 0.35])
        ax.set_facecolor("#16233B")

        p = np.maximum(np.nan_to_num(pred6[ai, :, si], nan=0.0), 0.0)
        o = np.maximum(np.nan_to_num(obs6[ai, :, si], nan=0.0), 0.0)
        res_iou = single_window_curve_iou(p, o)

        ax.bar(x6, rate_to_visual_h(p), width=0.58, color="#38BDF8", alpha=0.88, label=model_name)
        ax.step(x6, rate_to_visual_h(o), where="mid", color="#F8FAFC", lw=2.0, label="Observed Gauge")
        ax.axhline(h_mod, color="#64748B", ls=":", lw=0.75)
        ax.axhline(h_hvy, color="#64748B", ls=":", lw=0.75)
        ax.set_xlim(0.4, 6.6)
        ax.set_ylim(0, 1.16)
        ax.set_xticks(x6)
        ax.set_xticklabels(["10m", "20m", "30m", "40m", "50m", "60m"], fontsize=7.6, color="#CBD5E1")
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#475569")

        nm = info["name"] or info["id"]
        loc = f"{info['county']}{nm} ({info['id']})" if info["county"] else info["id"]
        ax.set_title(loc, fontsize=9.0, fontweight="bold", color="#F8FAFC", pad=14)
        badge = (
            "Dry Exact 100%"
            if res_iou["state"] == "dry_exact"
            else f"Curve-IoU {res_iou['iou']:.0f}%  (Under {res_iou['under']:.0f}% | Over {res_iou['over']:.0f}%)"
        )
        col = "#86EFAC" if res_iou["iou"] >= 50.0 else ("#FDE68A" if res_iou["iou"] >= 25.0 else "#FCA5A5")
        ax.text(0.0, 1.02, badge, transform=ax.transAxes, fontsize=7.4, color=col, fontweight="bold")
        ax.text(
            0.98, 0.90,
            f"1h Pred {p.mean():.1f} | Obs {o.mean():.1f} mm",
            transform=ax.transAxes, ha="right", fontsize=7.2, color="#CBD5E1",
        )
        if k == 0:
            ax.legend(
                loc="upper left", fontsize=7.0, frameon=True,
                facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0",
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def render_1min_sliding_gif(
    pred60: np.ndarray,
    out_path: Path,
    model_name: str = "Submitted 1m Model",
    stride: int = 3,
    fps: int = 4,
    gt_path: Path = DATA_DIR / "gt_1min_dec20_6st.npz",
) -> Path:
    """Render a 2x3 animated sliding-window GIF across Track B's 6 stations."""
    gt = np.load(gt_path)
    obs_g = gt["obs60_gauge"].astype(np.float32)
    obs_2m = gt["obs60_2m_radar"].astype(np.float32)
    st_idx = gt["window_station_idx"].astype(np.int32)
    ts_wall = gt["ts_wall"].astype(np.int64)
    st_ids = gt["station_ids"].tolist()
    st_labels = gt["station_labels"].tolist()

    # Align common timestamps across all 6 stations
    per_st = {i: np.where(st_idx == i)[0] for i in range(len(st_ids))}
    n_steps = min(len(v) for v in per_st.values())
    frames_pil: list[Image.Image] = []
    x60 = np.arange(1, 61)
    h_mod = float(rate_to_visual_h(np.array([2.5]))[0])
    h_hvy = float(rate_to_visual_h(np.array([7.6]))[0])

    for step in range(0, n_steps, max(1, stride)):
        fig = plt.figure(figsize=(13.6, 7.2), dpi=110, facecolor="#0B1120")
        t_cur = int(ts_wall[per_st[0][step]])
        t_str = dt.datetime.fromtimestamp(t_cur, TZ8).strftime("%Y-%m-%d %H:%M CST")
        fig.text(
            0.03, 0.955,
            f"Track B 1-Min Real-Latency Sliding Audit — {model_name}   |   Now: {t_str}",
            fontsize=11.8, fontweight="bold", color="#F8FAFC", ha="left", va="center",
        )
        fig.text(
            0.03, 0.922,
            "Blue Bars: Forecast   |   White Staircase: Rain Gauge   |   Gray Shadow: 2m Continuous Radar Truth",
            fontsize=8.2, color="#94A3B8", ha="left", va="center",
        )

        for si in range(6):
            wi = per_st[si][step]
            ri, ci = si // 3, si % 3
            ax = fig.add_axes([0.045 + ci * 0.32, 0.49 - ri * 0.43, 0.285, 0.35])
            ax.set_facecolor("#16233B")
            p = np.maximum(pred60[wi], 0.0)
            og = np.maximum(obs_g[wi], 0.0)
            o2 = np.maximum(obs_2m[wi], 0.0)
            r_iou = single_window_curve_iou(p, og)

            ax.bar(x60, rate_to_visual_h(o2), width=0.95, color="#94A3B8", alpha=0.22)
            ax.bar(x60, rate_to_visual_h(p), width=0.65, color="#38BDF8", alpha=0.88)
            ax.step(x60, rate_to_visual_h(og), where="mid", color="#F8FAFC", lw=1.7)
            ax.axhline(h_mod, color="#64748B", ls=":", lw=0.7)
            ax.axhline(h_hvy, color="#64748B", ls=":", lw=0.7)
            ax.set_xlim(0.5, 60.5)
            ax.set_ylim(0, 1.15)
            ax.set_xticks([1, 20, 40, 60])
            ax.set_xticklabels(["Now", "20m", "40m", "60m"], fontsize=7.5, color="#CBD5E1")
            ax.set_yticks([])
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#475569")
            ax.set_title(f"{st_labels[si]} ({st_ids[si]})", fontsize=8.8, fontweight="bold", color="#F8FAFC", pad=13)
            b_txt = "Dry Exact" if r_iou["state"] == "dry_exact" else f"IoU {r_iou['iou']:.0f}%"
            ax.text(0.0, 1.02, b_txt, transform=ax.transAxes, fontsize=7.5, color="#86EFAC", fontweight="bold")

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames_pil.append(Image.fromarray(rgba[:, :, :3]))
        plt.close(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_pil[0].save(
        out_path,
        save_all=True,
        append_images=frames_pil[1:],
        duration=int(1000 / max(1, fps)),
        loop=0,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize rainfall nowcast benchmark submissions")
    parser.add_argument("--mode", choices=["full_island", "1min"], default="full_island")
    parser.add_argument("--regime", choices=["Dec20_Winter", "Jul27_Thunderstorm", "Aug09_Monsoon"], default="Dec20_Winter")
    parser.add_argument("--pred", type=Path, default=None, help="Path to submission .npz (omit to plot radar persistence)")
    parser.add_argument("--name", type=str, default=None, help="Model display label")
    parser.add_argument("--anchor", type=int, default=None, help="Evaluation anchor index (full_island mode)")
    parser.add_argument("--stations", type=str, default=None, help="Comma-separated station IDs (up to 6)")
    parser.add_argument("--stride", type=int, default=3, help="Frame stride for 1min GIF")
    parser.add_argument("--out", type=Path, required=True, help="Output .png or .gif path")
    args = parser.parse_args()

    if args.mode == "full_island":
        if args.pred is not None:
            sub = np.load(args.pred)
            k = f"{args.regime}__pred6" if f"{args.regime}__pred6" in sub.files else args.regime
            p6 = sub[k].astype(np.float32)
            label = args.name or args.pred.stem
        else:
            gt = np.load(DATA_DIR / "gt_full_island_3season.npz")
            p6 = gt[f"{args.regime}__radar_persist6"].astype(np.float32)
            label = args.name or "Causal Radar Persistence"
        sids = [s.strip() for s in args.stations.split(",")] if args.stations else None
        out = render_full_island_snapshot(p6, args.regime, args.out, model_name=label, station_ids=sids, anchor_idx=args.anchor)
        print(f"Rendered snapshot -> {out}")
    else:
        if args.pred is None:
            parser.error("--pred is required for 1min GIF mode.")
        sub = np.load(args.pred)
        k = "pred60" if "pred60" in sub.files else sub.files[0]
        p60 = sub[k].astype(np.float32)
        label = args.name or args.pred.stem
        out = render_1min_sliding_gif(p60, args.out, model_name=label, stride=args.stride)
        print(f"Rendered sliding GIF -> {out}")


if __name__ == "__main__":
    main()
