# CSI 4650: Optimization of Image Blurring (Godot 4 Compute Harness)

Authors: Patrick Harry, Spencer Lustila

## Project Structure

- `project.godot` — Godot 4.x project configured with **Forward+** (`RenderingDevice` Vulkan/Metal/D3D12).
- `scenes/main.tscn` — Main benchmark and live-preview scene.
- `scripts/image_generator.gd` — Deterministic `RGBA32F` test image generator, OpenCV-compatible Gaussian kernels, and correctness/PSNR metrics.
- `scripts/cpu_blur.gd` — CPU implementations:
  1. `cpu_naive_2d` (Single-threaded 2D Gaussian, O(N * K^2), ground-truth reference)
  2. `cpu_separable_1d` (Single-threaded Separable 1D Gaussian, O(2 * N * K))
  3. `cpu_separable_mt_<p>t` (Multi-threaded Separable 1D Gaussian with explicit p-thread strong scaling)
- `scripts/gpu_blur.gd` — `RenderingDevice` local compute runner for Steps 4–7.
- `shaders/` — GLSL 450 compute shaders:
  - `gaussian_naive_2d.glsl` — Step 4: GPU Naive 2D Gaussian (`16x16` workgroup)
  - `gaussian_sep.glsl` — Step 5: GPU Separable 1D Gaussian (`16x16` workgroup, H/V passes)
  - `gaussian_tiled_h.glsl` & `gaussian_tiled_v.glsl` — Step 6: GPU Shared-Memory Tiled Separable Gaussian (`256x1` H + `16x16` V with halo loading)
  - `box_tiled_h.glsl` & `box_tiled_v.glsl` — Step 7: GPU Shared-Memory Tiled Box Blur (1-pass uniform & 3-pass Gaussian approximation)
- `analysis/analyze_and_plot.py` — Runs OpenCV (`cv2.GaussianBlur` and `cv2.boxFilter`) on the exact exported raw float32 images, cross-verifies Godot GPU error against OpenCV, and generates all 4 plots (Optimization Path, GPU Roofline in base-1024 GiB/s, CPU Strong Scaling, and Kernel-Size Scaling).

## How to Run (Build & Benchmark Steps)

1. **Open in Godot 4.x:** Launch Godot 4 (4.3+ recommended), click **Import**, and select `project.godot`.
2. **Run the Scene (`F5`):**
   - Use the left panel to preview shaders live at `512x512`, `1920x1080`, or `3840x2160` and kernel sizes `K = 5, 15, 31`.
   - Click **Run FULL Project Benchmark Suite**.
   - Results are written directly to `benchmarks/results.csv`, `benchmarks/hardware_meta.json`, and raw `RGBA32F` test/output buffers in `benchmarks/`.
3. **Run OpenCV Reference & Generate Plots:**
   ```bash
   pip install -r analysis/requirements.txt
   python analysis/analyze_and_plot.py --gpu-peak-gflops <YOUR_GPU_FP32_GFLOPS> --gpu-bw-gbs <YOUR_GPU_SPEC_GBS>
   ```
   *(Example: for an RTX 3060, `--gpu-peak-gflops 12740 --gpu-bw-gbs 360`; for an Apple M2 Pro, `--gpu-peak-gflops 6800 --gpu-bw-gbs 200`.)*
4. **Collect Outputs:**
   - Combined CSV: `benchmarks/results_with_opencv.csv`
   - Plots: `benchmarks/plots/01_optimization_path.png` through `04_kernel_size_scaling.png`
