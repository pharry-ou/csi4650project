#!/usr/bin/env python3
"""
CSI 4650: Optimization of Image Blurring
Reference Library Benchmark (OpenCV) + Correctness Check + Roofline & Optimization Plots

Usage:
    python analysis/analyze_and_plot.py --gpu-peak-gflops 15000 --gpu-bw-gbs 360

Note on units (per CSI 4650 Course Project Guide):
- Pass vendor GPU memory bandwidth in decimal GB/s (--gpu-bw-gbs).
- This script converts GB/s -> GiB/s via (1000/1024)^3 ~= 0.93132257
  so all plots and tables use consistent base-1024 GiB/s.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

GIB_BYTES = 1024.0 ** 3
GB_TO_GIB = (1000.0 / 1024.0) ** 3
BYTES_PER_PIXEL = 16.0  # RGBA32F


def default_sigma(ksize: int) -> float:
    return 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8


def load_raw_rgbaf(path: Path, w: int, h: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float32)
    return data.reshape((h, w, 4))


def compute_error(a: np.ndarray, b: np.ndarray):
    diff = np.abs(a - b)
    max_err = float(np.max(diff))
    l1_mean = float(np.mean(diff))
    mse = float(np.mean(diff * diff))
    psnr = 999.0 if mse < 1e-14 else float(10.0 * math.log10(1.0 / mse))
    return max_err, l1_mean, psnr


def benchmark_opencv(bench_dir: Path, rows: list):
    """Run cv2.GaussianBlur and cv2.boxFilter on the exact raw test images exported by Godot."""
    if not HAS_CV2:
        print("[WARN] opencv-python not installed; skipping OpenCV reference baseline.")
        return []

    seen_configs = sorted({(int(r["width"]), int(r["height"]), int(r["ksize"])) for r in rows})
    cv_rows = []

    baselines = {}
    for r in rows:
        key = (int(r["width"]), int(r["height"]), int(r["ksize"]))
        if r["impl_name"] == "cpu_naive_2d":
            baselines[key] = float(r["avg_ms"])
        elif key not in baselines and r["impl_name"] == "cpu_separable_1d":
            baselines[key] = float(r["avg_ms"])

    for (w, h, k) in seen_configs:
        raw_in = bench_dir / f"test_image_{w}x{h}.raw"
        if not raw_in.exists():
            continue

        img = load_raw_rgbaf(raw_in, w, h)
        sigma = default_sigma(k)
        pixels = float(w * h)
        runs = 20 if w <= 1920 else 8

        # 1. OpenCV GaussianBlur
        for _ in range(3):
            out_gauss = cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)

        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            out_gauss = cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = float(np.mean(times_ms))
        min_ms = float(np.min(times_ms))
        sec = max(avg_ms / 1000.0, 1e-9)
        total_flops = pixels * 16.0 * k
        alg_bytes = pixels * 4.0 * BYTES_PER_PIXEL

        gpu_raw = bench_dir / f"gpu_tiled_{w}x{h}_k{k}.raw"
        max_err, l1_mean, psnr = 0.0, 0.0, 999.0
        if gpu_raw.exists():
            gpu_img = load_raw_rgbaf(gpu_raw, w, h)
            max_err, l1_mean, psnr = compute_error(gpu_img, out_gauss)
            print(f"  [Verify] Godot GPU Tiled vs OpenCV ({w}x{h}, K={k}): max_abs_err={max_err:.3e}, L1={l1_mean:.3e}, PSNR={psnr:.1f} dB")

        b_ms = baselines.get((w, h, k), avg_ms)
        cv_rows.append({
            "impl_name": "opencv_gaussian_cpu",
            "device": "CPU_LIB",
            "width": w,
            "height": h,
            "ksize": k,
            "eff_radius": k // 2,
            "sigma": sigma,
            "threads": cv2.getNumberOfCPUs(),
            "runs": runs,
            "avg_ms": avg_ms,
            "min_ms": min_ms,
            "mpix_per_sec": (pixels / 1e6) / sec,
            "total_flops": total_flops,
            "gflop_per_sec": (total_flops / 1e9) / sec,
            "alg_bytes": alg_bytes,
            "eff_bw_gib_s": (alg_bytes / GIB_BYTES) / sec,
            "arith_intensity": total_flops / alg_bytes,
            "speedup_vs_baseline": b_ms / avg_ms,
            "max_abs_err": max_err,
            "l1_mean_err": l1_mean,
            "psnr_db": psnr,
        })

        # 2. OpenCV boxFilter
        for _ in range(3):
            _ = cv2.boxFilter(img, -1, (k, k), normalize=True, borderType=cv2.BORDER_REPLICATE)
        times_box = []
        for _ in range(runs):
            t0 = time.perf_counter()
            out_box = cv2.boxFilter(img, -1, (k, k), normalize=True, borderType=cv2.BORDER_REPLICATE)
            times_box.append((time.perf_counter() - t0) * 1000.0)

        avg_b = float(np.mean(times_box))
        min_b = float(np.min(times_box))
        sec_b = max(avg_b / 1000.0, 1e-9)
        box_flops = pixels * 8.0 * k
        err_b, l1_b, psnr_b = compute_error(out_box, out_gauss)

        cv_rows.append({
            "impl_name": "opencv_box_cpu",
            "device": "CPU_LIB",
            "width": w,
            "height": h,
            "ksize": k,
            "eff_radius": k // 2,
            "sigma": sigma,
            "threads": cv2.getNumberOfCPUs(),
            "runs": runs,
            "avg_ms": avg_b,
            "min_ms": min_b,
            "mpix_per_sec": (pixels / 1e6) / sec_b,
            "total_flops": box_flops,
            "gflop_per_sec": (box_flops / 1e9) / sec_b,
            "alg_bytes": alg_bytes,
            "eff_bw_gib_s": (alg_bytes / GIB_BYTES) / sec_b,
            "arith_intensity": box_flops / alg_bytes,
            "speedup_vs_baseline": b_ms / avg_b,
            "max_abs_err": err_b,
            "l1_mean_err": l1_b,
            "psnr_db": psnr_b,
        })

    return cv_rows


def plot_optimization_path(all_rows: list, plot_dir: Path):
    """Plot 1: Step-by-step Optimization Path (Runtime log-scale + Speedup)."""
    candidates = [r for r in all_rows if int(r["width"]) == 512 and int(r["ksize"]) == 15]
    title_cfg = "512x512, K=15"
    if not candidates:
        w0 = int(all_rows[0]["width"])
        k0 = int(all_rows[0]["ksize"])
        candidates = [r for r in all_rows if int(r["width"]) == w0 and int(r["ksize"]) == k0]
        title_cfg = f"{w0}x{int(all_rows[0]['height'])}, K={k0}"

    mt_rows = [r for r in candidates if r["impl_name"].startswith("cpu_separable_mt_")]
    best_mt = max(mt_rows, key=lambda r: int(r["threads"])) if mt_rows else None

    order = [
        ("cpu_naive_2d", "1. CPU Naive 2D"),
        ("cpu_separable_1d", "2. CPU Sep 1D (1T)"),
    ]
    if best_mt:
        order.append((best_mt["impl_name"], f"3. CPU Sep MT ({best_mt['threads']}T)"))
    order.extend([
        ("opencv_gaussian_cpu", "Ref: OpenCV CPU"),
        ("gpu_naive_2d", "4. GPU Naive 2D"),
        ("gpu_separable_1d", "5. GPU Sep 1D"),
        ("gpu_tiled_separable", "6. GPU Tiled Sep"),
        ("gpu_box_tiled_1pass", "7a. GPU Box (1-Pass)"),
        ("gpu_box_tiled_3pass", "7b. GPU Box (3-Pass)"),
    ])

    by_name = {r["impl_name"]: r for r in candidates}
    labels, times, colors = [], [], []
    palette = {
        "CPU": "#4C78A8",
        "CPU_LIB": "#F58518",
        "GPU": "#54A24B",
    }

    for key, label in order:
        if key in by_name:
            r = by_name[key]
            labels.append(label)
            times.append(float(r["avg_ms"]))
            colors.append(palette.get(r["device"], "#888888"))

    if not labels:
        return

    base_ms = times[0]
    speedups = [base_ms / t for t in times]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    y_pos = np.arange(len(labels))
    bars1 = ax1.barh(y_pos, times, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlabel("Average Runtime (ms, log scale — lower is better)")
    ax1.set_title(f"Optimization Path: Runtime ({title_cfg})")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, t in zip(bars1, times):
        ax1.text(t * 1.12, bar.get_y() + bar.get_height() / 2, f"{t:.3f} ms", va="center", fontsize=8)
    ax1.set_xlim(right=max(times) * 4.5)

    bars2 = ax2.barh(y_pos, speedups, color=colors, edgecolor="#222222", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlabel("Speedup vs. Step 1 Baseline (log scale — higher is better)")
    ax2.set_title(f"Optimization Path: Speedup ({title_cfg})")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, s in zip(bars2, speedups):
        ax2.text(s * 1.12, bar.get_y() + bar.get_height() / 2, f"{s:.1f}x", va="center", fontsize=8)
    ax2.set_xlim(right=max(speedups) * 4.5)

    plt.tight_layout()
    plt.savefig(plot_dir / "01_optimization_path.png")
    plt.close(fig)


def plot_roofline(all_rows: list, plot_dir: Path, gpu_peak_gflops: float, gpu_bw_gbs: float, gpu_name: str):
    """Plot 2: GPU Roofline Model (with base-1024 GiB/s bandwidth reported)."""
    gpu_bw_gib_s = gpu_bw_gbs * GB_TO_GIB
    ridge_x = gpu_peak_gflops / gpu_bw_gbs

    gpu_rows = [r for r in all_rows if r["device"] == "GPU"]
    if not gpu_rows:
        return
    max_w = max(int(r["width"]) for r in gpu_rows)
    target_rows = [r for r in gpu_rows if int(r["width"]) == max_w]
    h_val = int(target_rows[0]["height"])

    fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=150)

    x_vals = np.logspace(-1, 3, 400)
    roof_y = np.minimum(gpu_peak_gflops, x_vals * gpu_bw_gbs)
    ax.loglog(x_vals, roof_y, color="#222222", linewidth=2.2,
              label=f"Roofline Ceiling (Peak={gpu_peak_gflops:.0f} GFLOP/s, BW={gpu_bw_gib_s:.1f} GiB/s [{gpu_bw_gbs:.0f} GB/s])")
    ax.axvline(ridge_x, color="#888888", linestyle=":", linewidth=1.2, label=f"Ridge Point (I = {ridge_x:.1f} FLOP/B)")

    markers = {
        "gpu_naive_2d": ("s", "#E45756", "GPU Naive 2D"),
        "gpu_separable_1d": ("o", "#4C78A8", "GPU Separable 1D"),
        "gpu_tiled_separable": ("^", "#54A24B", "GPU Tiled Shared-Mem"),
        "gpu_box_tiled_1pass": ("D", "#F58518", "GPU Box 1-Pass"),
        "gpu_box_tiled_3pass": ("v", "#B279A2", "GPU Box 3-Pass"),
    }

    for impl_id, (mk, col, lbl) in markers.items():
        pts = sorted([r for r in target_rows if r["impl_name"] == impl_id], key=lambda x: int(x["ksize"]))
        if not pts:
            continue
        xs = [float(p["arith_intensity"]) for p in pts]
        ys = [float(p["gflop_per_sec"]) for p in pts]
        ax.loglog(xs, ys, marker=mk, color=col, markersize=8, linewidth=1.4, label=lbl)
        for p, x, y in zip(pts, xs, ys):
            ax.annotate(f"K={p['ksize']}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8, color=col)

    ax.set_xlabel("Arithmetic Intensity I (FLOP / Byte)")
    ax.set_ylabel("Attained Performance (GFLOP/s)")
    ax.set_title(f"GPU Roofline Model — {gpu_name} ({max_w}x{h_val})")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0.2, 500)
    ax.set_ylim(1, gpu_peak_gflops * 2.5)

    plt.tight_layout()
    plt.savefig(plot_dir / "02_roofline_gpu.png")
    plt.close(fig)


def plot_cpu_strong_scaling(all_rows: list, plot_dir: Path):
    """Plot 3: CPU Thread Strong Scaling over p threads."""
    mt_rows = [r for r in all_rows if r["impl_name"].startswith("cpu_separable_mt_")]
    if not mt_rows:
        return

    configs = sorted({(int(r["width"]), int(r["height"]), int(r["ksize"])) for r in mt_rows})
    chosen = max(configs, key=lambda c: (c[0] * c[1], c[2]))
    w, h, k = chosen

    single = [r for r in all_rows if r["impl_name"] == "cpu_separable_1d"
              and int(r["width"]) == w and int(r["height"]) == h and int(r["ksize"]) == k]
    if not single:
        return
    t1 = float(single[0]["avg_ms"])

    pts = [(1, 1.0, t1)]
    for r in mt_rows:
        if int(r["width"]) == w and int(r["height"]) == h and int(r["ksize"]) == k:
            p = int(r["threads"])
            tp = float(r["avg_ms"])
            pts.append((p, t1 / tp, tp))
    pts.sort(key=lambda x: x[0])

    ps = [x[0] for x in pts]
    sp = [x[1] for x in pts]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.plot(ps, ps, linestyle="--", color="#888888", label="Ideal Linear Scaling (S = p)")
    ax.plot(ps, sp, marker="o", linewidth=2.0, color="#4C78A8", label="Measured CPU Separable 1D")
    for p, s, tp in pts:
        eff = (s / p) * 100.0
        ax.annotate(f"{s:.2f}x ({eff:.0f}%)", (p, s), textcoords="offset points", xytext=(6, -12), fontsize=8)

    ax.set_xlabel("Thread Count (p)")
    ax.set_ylabel("Speedup S(p) = T(1) / T(p)")
    ax.set_title(f"CPU Strong Scaling — Separable Gaussian ({w}x{h}, K={k})")
    ax.set_xticks(ps)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(plot_dir / "03_cpu_strong_scaling.png")
    plt.close(fig)


def plot_kernel_size_scaling(all_rows: list, plot_dir: Path):
    """Plot 4: GPU Runtime & Effective Bandwidth (GiB/s) vs Kernel Size K."""
    gpu_rows = [r for r in all_rows if r["device"] == "GPU"]
    if not gpu_rows:
        return

    max_w = max(int(r["width"]) for r in gpu_rows)
    target = [r for r in gpu_rows if int(r["width"]) == max_w]
    h_val = int(target[0]["height"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=150)
    styles = [
        ("gpu_naive_2d", "s", "#E45756", "GPU Naive 2D — O(K^2)"),
        ("gpu_separable_1d", "o", "#4C78A8", "GPU Separable 1D — O(2K)"),
        ("gpu_tiled_separable", "^", "#54A24B", "GPU Tiled Shared-Mem — O(2K)"),
        ("gpu_box_tiled_1pass", "D", "#F58518", "GPU Box 1-Pass"),
        ("gpu_box_tiled_3pass", "v", "#B279A2", "GPU Box 3-Pass (Gauss Approx)"),
    ]

    for impl_id, mk, col, lbl in styles:
        pts = sorted([r for r in target if r["impl_name"] == impl_id], key=lambda x: int(x["ksize"]))
        if not pts:
            continue
        ks = [int(p["ksize"]) for p in pts]
        ms = [float(p["avg_ms"]) for p in pts]
        bw = [float(p["eff_bw_gib_s"]) for p in pts]
        ax1.plot(ks, ms, marker=mk, color=col, linewidth=1.8, label=lbl)
        ax2.plot(ks, bw, marker=mk, color=col, linewidth=1.8, label=lbl)

    ax1.set_yscale("log")
    ax1.set_xlabel("Kernel Diameter K (pixels)")
    ax1.set_ylabel("Average Runtime (ms, log scale)")
    ax1.set_title(f"Runtime vs. Kernel Size ({max_w}x{h_val})")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Kernel Diameter K (pixels)")
    ax2.set_ylabel("Effective Memory Throughput (GiB/s, base-1024)")
    ax2.set_title(f"Effective Bandwidth vs. Kernel Size ({max_w}x{h_val})")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(plot_dir / "04_kernel_size_scaling.png")
    plt.close(fig)


def print_markdown_summary(all_rows: list):
    print("\n=== Markdown Summary Table (Paste into Report Evaluation) ===")
    print("| Resolution | K | Implementation | Avg (ms) | Eff. BW (GiB/s) | GFLOP/s | I (FLOP/B) | Max Abs Err | PSNR (dB) |")
    print("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in all_rows:
        print(
            f"| {r['width']}x{r['height']} | {r['ksize']} | `{r['impl_name']}` "
            f"| {float(r['avg_ms']):.3f} | {float(r['eff_bw_gib_s']):.2f} "
            f"| {float(r['gflop_per_sec']):.1f} | {float(r['arith_intensity']):.2f} "
            f"| {float(r['max_abs_err']):.2e} | {float(r['psnr_db']):.1f} |"
        )


def main():
    parser = argparse.ArgumentParser(description="CSI 4650 Blur Benchmark Analyzer & Roofline Plotter")
    parser.add_argument("--benchmarks-dir", type=str, default="benchmarks", help="Directory containing results.csv")
    parser.add_argument("--gpu-peak-gflops", type=float, default=15000.0,
                        help="GPU theoretical FP32 peak in GFLOP/s (e.g., RTX 3060 ~ 12740, RTX 4070 ~ 29150, M2 Pro ~ 6800)")
    parser.add_argument("--gpu-bw-gbs", type=float, default=360.0,
                        help="GPU vendor memory bandwidth in decimal GB/s (auto-converted to GiB/s)")
    args = parser.parse_args()

    bench_dir = Path(args.benchmarks_dir)
    csv_path = bench_dir / "results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path}. Run the Godot benchmark scene first!")

    with open(csv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    meta_path = bench_dir / "hardware_meta.json"
    gpu_name = "GPU"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        gpu_name = meta.get("gpu_name", "GPU")

    print(f"Loaded {len(rows)} rows from {csv_path} (GPU: {gpu_name})")
    print(f"Configured GPU Roofline: Peak={args.gpu_peak_gflops:.1f} GFLOP/s, "
          f"Spec BW={args.gpu_bw_gbs:.1f} GB/s = {args.gpu_bw_gbs * GB_TO_GIB:.2f} GiB/s")

    cv_rows = benchmark_opencv(bench_dir, rows)
    all_rows = rows + cv_rows

    if all_rows:
        out_csv = bench_dir / "results_with_opencv.csv"
        fieldnames = list(all_rows[0].keys())
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Saved combined results to {out_csv}")

    plot_dir = bench_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    plot_optimization_path(all_rows, plot_dir)
    plot_roofline(all_rows, plot_dir, args.gpu_peak_gflops, args.gpu_bw_gbs, gpu_name)
    plot_cpu_strong_scaling(all_rows, plot_dir)
    plot_kernel_size_scaling(all_rows, plot_dir)

    print(f"Generated plots in {plot_dir}:")
    for p in sorted(plot_dir.glob("*.png")):
        print(f"  - {p}")

    print_markdown_summary(all_rows)


if __name__ == "__main__":
    main()
