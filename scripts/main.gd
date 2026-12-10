extends Control

## CSI 4650 - Optimization of Image Blurring
## Interactive Preview + Full Benchmark Harness + CSV/Raw Exporter

const GIB_BYTES: float = 1073741824.0 # 1024^3 (strict base-1024 per course guide)
const BYTES_PER_PIXEL: float = 16.0   # RGBA32F = 4 * 4 bytes

var gpu := GPUBlurRunner.new()
var current_image: Image = null
var current_preview_image: Image = null
var is_running_benchmark: bool = false

var res_option: OptionButton
var ksize_option: OptionButton
var mode_option: OptionButton
var show_orig_check: CheckButton
var force_cpu_naive_check: CheckButton
var btn_preview: Button
var btn_quick_bench: Button
var btn_full_bench: Button
var stats_label: Label
var log_box: RichTextLabel
var preview_rect: TextureRect

const RESOLUTIONS := [
	{"label": "512 x 512 (0.26 MP)", "w": 512, "h": 512},
	{"label": "1920 x 1080 (1080p, 2.07 MP)", "w": 1920, "h": 1080},
	{"label": "3840 x 2160 (4K UHD, 8.29 MP)", "w": 3840, "h": 2160},
]

const KERNEL_SIZES := [5, 15, 31]

const PREVIEW_MODES := [
	{"label": "GPU Naive 2D Gaussian", "mode": GPUBlurRunner.Mode.NAIVE_2D},
	{"label": "GPU Separable 1D Gaussian", "mode": GPUBlurRunner.Mode.SEPARABLE_1D},
	{"label": "GPU Tiled Shared-Mem Gaussian", "mode": GPUBlurRunner.Mode.TILED_SEPARABLE},
	{"label": "GPU Tiled Box Blur (1-Pass)", "mode": GPUBlurRunner.Mode.BOX_TILED_1PASS},
	{"label": "GPU Tiled Box Blur (3-Pass Approx)", "mode": GPUBlurRunner.Mode.BOX_TILED_3PASS},
]


func _ready() -> void:
	_build_ui()
	var ok := gpu.initialize()
	if ok:
		_log("[color=lime]GPU Ready:[/color] %s | CPU Logical Cores: %d" % [gpu.get_device_name(), OS.get_processor_count()])
		_refresh_preview()
	else:
		_log("[color=red]GPU Init Failed:[/color] " + gpu.init_error)


func _exit_tree() -> void:
	gpu.cleanup()


func _build_ui() -> void:
	var bg := ColorRect.new()
	bg.color = Color(0.09, 0.10, 0.12)
	bg.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(bg)

	var margin := MarginContainer.new()
	margin.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	margin.add_theme_constant_override("margin_left", 16)
	margin.add_theme_constant_override("margin_right", 16)
	margin.add_theme_constant_override("margin_top", 16)
	margin.add_theme_constant_override("margin_bottom", 16)
	add_child(margin)

	var hsplit := HSplitContainer.new()
	hsplit.split_offset = 460
	margin.add_child(hsplit)

	var left_vbox := VBoxContainer.new()
	left_vbox.add_theme_constant_override("separation", 10)
	left_vbox.custom_minimum_size = Vector2(440, 0)
	hsplit.add_child(left_vbox)

	var title := Label.new()
	title.text = "CSI 4650: Image Blur Optimization Harness"
	title.add_theme_font_size_override("font_size", 20)
	left_vbox.add_child(title)

	var subtitle := Label.new()
	subtitle.text = "Godot 4 RenderingDevice (Vulkan/Metal) + Multi-Threaded CPU"
	subtitle.modulate = Color(0.75, 0.80, 0.88)
	left_vbox.add_child(subtitle)

	left_vbox.add_child(HSeparator.new())

	var res_row := HBoxContainer.new()
	var res_lbl := Label.new()
	res_lbl.text = "Preview Resolution:"
	res_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	res_row.add_child(res_lbl)
	res_option = OptionButton.new()
	for r in RESOLUTIONS:
		res_option.add_item(r["label"])
	res_option.selected = 0
	res_option.item_selected.connect(func(_i): _refresh_preview())
	res_row.add_child(res_option)
	left_vbox.add_child(res_row)

	var k_row := HBoxContainer.new()
	var k_lbl := Label.new()
	k_lbl.text = "Kernel Size (K x K):"
	k_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	k_row.add_child(k_lbl)
	ksize_option = OptionButton.new()
	for k in KERNEL_SIZES:
		ksize_option.add_item("%d x %d (R=%d)" % [k, k, k / 2])
	ksize_option.selected = 1
	ksize_option.item_selected.connect(func(_i): _refresh_preview())
	k_row.add_child(ksize_option)
	left_vbox.add_child(k_row)

	var m_row := HBoxContainer.new()
	var m_lbl := Label.new()
	m_lbl.text = "Preview Shader:"
	m_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	m_row.add_child(m_lbl)
	mode_option = OptionButton.new()
	for pm in PREVIEW_MODES:
		mode_option.add_item(pm["label"])
	mode_option.selected = 2
	mode_option.item_selected.connect(func(_i): _refresh_preview())
	m_row.add_child(mode_option)
	left_vbox.add_child(m_row)

	show_orig_check = CheckButton.new()
	show_orig_check.text = "Show Unblurred Original"
	show_orig_check.toggled.connect(func(_b): _update_displayed_texture())
	left_vbox.add_child(show_orig_check)

	btn_preview = Button.new()
	btn_preview.text = "Re-Run Single GPU Preview Pass"
	btn_preview.pressed.connect(_refresh_preview)
	left_vbox.add_child(btn_preview)

	left_vbox.add_child(HSeparator.new())

	force_cpu_naive_check = CheckButton.new()
	force_cpu_naive_check.text = "Include Slow CPU Naive 2D on 1080p (K=5 only)"
	force_cpu_naive_check.button_pressed = false
	left_vbox.add_child(force_cpu_naive_check)

	btn_quick_bench = Button.new()
	btn_quick_bench.text = "Run Quick Benchmark (512x512, K=5 & 15)"
	btn_quick_bench.pressed.connect(func(): _run_benchmark_suite(false))
	left_vbox.add_child(btn_quick_bench)

	btn_full_bench = Button.new()
	btn_full_bench.text = "Run FULL Project Benchmark Suite (Exports CSV + Raw)"
	btn_full_bench.pressed.connect(func(): _run_benchmark_suite(true))
	left_vbox.add_child(btn_full_bench)

	stats_label = Label.new()
	stats_label.text = "Ready."
	stats_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	stats_label.modulate = Color(0.55, 0.90, 1.0)
	left_vbox.add_child(stats_label)

	log_box = RichTextLabel.new()
	log_box.bbcode_enabled = true
	log_box.scroll_following = true
	log_box.size_flags_vertical = Control.SIZE_EXPAND_FILL
	left_vbox.add_child(log_box)

	var right_panel := PanelContainer.new()
	right_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	right_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	hsplit.add_child(right_panel)

	preview_rect = TextureRect.new()
	preview_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	preview_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	preview_rect.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	preview_rect.size_flags_vertical = Control.SIZE_EXPAND_FILL
	right_panel.add_child(preview_rect)


func _log(msg: String) -> void:
	log_box.append_text(msg + "\n")
	print(msg)


func _get_output_dir() -> String:
	var dir_path: String = ProjectSettings.globalize_path("res://benchmarks")
	if DirAccess.make_dir_recursive_absolute(dir_path) != OK:
		dir_path = ProjectSettings.globalize_path("user://benchmarks")
		DirAccess.make_dir_recursive_absolute(dir_path)
	return dir_path


func _refresh_preview() -> void:
	if is_running_benchmark or not gpu.is_ready:
		return

	var res: Dictionary = RESOLUTIONS[res_option.selected]
	var w: int = res["w"]
	var h: int = res["h"]
	var ksize: int = KERNEL_SIZES[ksize_option.selected]
	var radius: int = ksize / 2
	var sigma: float = BlurImageUtils.default_sigma(ksize)
	var mode_info: Dictionary = PREVIEW_MODES[mode_option.selected]
	var mode: GPUBlurRunner.Mode = mode_info["mode"]

	if current_image == null or current_image.get_width() != w or current_image.get_height() != h:
		current_image = BlurImageUtils.generate_test_image(w, h)

	gpu.upload_image(current_image)
	gpu.upload_weights(ksize, sigma)

	var iters: int = 5 if (mode == GPUBlurRunner.Mode.NAIVE_2D and w >= 1920) else 20
	var bsize: int = 1 if (mode == GPUBlurRunner.Mode.NAIVE_2D and w >= 1920) else 5
	var result := gpu.benchmark_mode(mode, radius, 2, iters, bsize, true)

	current_preview_image = Image.create_from_data(w, h, false, Image.FORMAT_RGBAF, result["bytes"])
	_update_displayed_texture()

	var m := _compute_perf_metrics(mode_info["label"], w, h, ksize, result["effective_radius"], result["avg_ms"])
	stats_label.text = "%s | %dx%d K=%d | %.3f ms | %.2f GiB/s | %.1f GFLOP/s | I=%.2f FLOP/B" % [
		mode_info["label"], w, h, ksize, result["avg_ms"], m["eff_bw_gib_s"], m["gflop_s"], m["arith_intensity"]
	]


func _update_displayed_texture() -> void:
	var img_to_show: Image = current_image if show_orig_check.button_pressed else current_preview_image
	if img_to_show != null:
		preview_rect.texture = ImageTexture.create_from_image(img_to_show)


func _compute_perf_metrics(impl_tag: String, w: int, h: int, ksize: int, eff_radius: int, avg_ms: float) -> Dictionary:
	var pixels: float = float(w) * float(h)
	var sec: float = maxf(avg_ms / 1000.0, 1e-9)
	var mpix_s: float = (pixels / 1e6) / sec

	var total_flops: float = 0.0
	var alg_bytes: float = 0.0

	if "Naive 2D" in impl_tag or impl_tag.ends_with("naive_2d"):
		total_flops = pixels * 8.0 * float(ksize * ksize)
		alg_bytes = pixels * 2.0 * BYTES_PER_PIXEL
	elif "Box Blur (3-Pass" in impl_tag or impl_tag.ends_with("box_tiled_3pass"):
		var k_box: float = float(2 * eff_radius + 1)
		total_flops = pixels * 6.0 * 4.0 * k_box
		alg_bytes = pixels * 12.0 * BYTES_PER_PIXEL
	elif "Box Blur (1-Pass" in impl_tag or impl_tag.ends_with("box_tiled_1pass"):
		total_flops = pixels * 2.0 * 4.0 * float(ksize)
		alg_bytes = pixels * 4.0 * BYTES_PER_PIXEL
	else:
		total_flops = pixels * 16.0 * float(ksize)
		alg_bytes = pixels * 4.0 * BYTES_PER_PIXEL

	var gflop_s: float = (total_flops / 1e9) / sec
	var eff_bw_gib_s: float = (alg_bytes / GIB_BYTES) / sec
	var arith_intensity: float = total_flops / alg_bytes

	return {
		"mpix_s": mpix_s,
		"total_flops": total_flops,
		"gflop_s": gflop_s,
		"alg_bytes": alg_bytes,
		"eff_bw_gib_s": eff_bw_gib_s,
		"arith_intensity": arith_intensity,
	}


func _set_buttons_disabled(disabled: bool) -> void:
	btn_preview.disabled = disabled
	btn_quick_bench.disabled = disabled
	btn_full_bench.disabled = disabled
	res_option.disabled = disabled
	ksize_option.disabled = disabled
	mode_option.disabled = disabled


func _build_thread_counts() -> Array[int]:
	var max_cores: int = maxi(1, OS.get_processor_count())
	var counts: Array[int] = [1]
	var p: int = 2
	while p <= mini(max_cores, 16):
		counts.append(p)
		p *= 2
	if max_cores <= 16 and not counts.has(max_cores):
		counts.append(max_cores)
	return counts


func _run_benchmark_suite(full_suite: bool) -> void:
	if is_running_benchmark or not gpu.is_ready:
		return

	is_running_benchmark = true
	_set_buttons_disabled(true)
	log_box.clear()

	var out_dir: String = _get_output_dir()
	var rows: Array[Dictionary] = []

	var res_list: Array[Dictionary] = []
	var k_list: Array[int] = []
	if full_suite:
		res_list = [
			{"w": 512, "h": 512},
			{"w": 1920, "h": 1080},
			{"w": 3840, "h": 2160},
		]
		k_list = [5, 15, 31]
	else:
		res_list = [{"w": 512, "h": 512}]
		k_list = [5, 15]

	var thread_counts := _build_thread_counts()
	_log("[b]Starting %s Benchmark Suite[/b]" % ("FULL" if full_suite else "QUICK"))
	_log("GPU: %s | CPU Cores: %d | Thread sweep: %s" % [gpu.get_device_name(), OS.get_processor_count(), str(thread_counts)])
	_log("Output directory: %s\n" % out_dir)
	await get_tree().process_frame

	for res in res_list:
		var w: int = res["w"]
		var h: int = res["h"]
		_log("[color=yellow]=== Resolution %dx%d ===[/color]" % [w, h])
		var img := BlurImageUtils.generate_test_image(w, h)
		var src_bytes: PackedByteArray = img.get_data()
		var src_floats: PackedFloat32Array = src_bytes.to_float32_array()

		var raw_in_path := out_dir.path_join("test_image_%dx%d.raw" % [w, h])
		BlurImageUtils.save_raw_bytes(raw_in_path, src_bytes)
		gpu.upload_image(img)
		await get_tree().process_frame

		for ksize in k_list:
			var radius: int = ksize / 2
			var sigma: float = BlurImageUtils.default_sigma(ksize)
			var w1 := BlurImageUtils.make_gaussian_1d(ksize, sigma)
			var w2 := BlurImageUtils.make_gaussian_2d(ksize, sigma)
			gpu.upload_weights(ksize, sigma)

			_log("[color=cyan]-- Kernel K=%d (R=%d, sigma=%.4f) --[/color]" % [ksize, radius, sigma])
			await get_tree().process_frame

			var ref_bytes := PackedByteArray()
			var baseline_ms: float = -1.0

			# STEP 1: CPU Naive 2D
			var run_cpu_naive: bool = (w <= 512 and ksize <= 15) or (w <= 512 and full_suite and ksize <= 31) or (force_cpu_naive_check.button_pressed and w == 1920 and ksize == 5)
			if run_cpu_naive:
				var runs_naive: int = 2 if (w <= 512 and ksize <= 5) else 1
				var total_ms: float = 0.0
				var min_ms: float = 1e18
				var out_f := PackedFloat32Array()
				for _r in range(runs_naive):
					var t0 := Time.get_ticks_usec()
					out_f = CPUBlur.gaussian_naive_2d(src_floats, w, h, w2, radius)
					var dt_ms := float(Time.get_ticks_usec() - t0) / 1000.0
					total_ms += dt_ms
					min_ms = minf(min_ms, dt_ms)
				var avg_ms: float = total_ms / float(runs_naive)
				ref_bytes = out_f.to_byte_array()
				baseline_ms = avg_ms
				rows.append(_make_row("cpu_naive_2d", "CPU", w, h, ksize, radius, sigma, 1, runs_naive, avg_ms, min_ms, baseline_ms, ref_bytes, ref_bytes))
				_log("  [1] cpu_naive_2d         : %9.2f ms (Reference)" % avg_ms)
				await get_tree().process_frame

			# STEP 2: CPU Separable 1D
			var run_cpu_sep: bool = (w <= 1920) or (w == 3840 and ksize == 5)
			if run_cpu_sep:
				var runs_sep: int = 3 if w <= 512 else 1
				var total_ms: float = 0.0
				var min_ms: float = 1e18
				var out_f := PackedFloat32Array()
				for _r in range(runs_sep):
					var t0 := Time.get_ticks_usec()
					out_f = CPUBlur.gaussian_separable_single(src_floats, w, h, w1, radius)
					var dt_ms := float(Time.get_ticks_usec() - t0) / 1000.0
					total_ms += dt_ms
					min_ms = minf(min_ms, dt_ms)
				var avg_ms: float = total_ms / float(runs_sep)
				var out_b := out_f.to_byte_array()
				if ref_bytes.is_empty():
					ref_bytes = out_b
				if baseline_ms < 0.0:
					baseline_ms = avg_ms
				var row := _make_row("cpu_separable_1d", "CPU", w, h, ksize, radius, sigma, 1, runs_sep, avg_ms, min_ms, baseline_ms, out_b, ref_bytes)
				rows.append(row)
				_log("  [2] cpu_separable_1d     : %9.2f ms | max_err=%s" % [avg_ms, String.num_scientific(row["max_abs_err"])])
				await get_tree().process_frame

			# STEP 3: CPU Multi-Threaded Strong Scaling Sweep
			var run_mt_sweep: bool = (w == 512) or (w == 1920 and ksize == 15)
			if run_mt_sweep:
				for p in thread_counts:
					if p == 1:
						continue
					var runs_mt: int = 3 if w <= 512 else 2
					var total_ms: float = 0.0
					var min_ms: float = 1e18
					var out_f := PackedFloat32Array()
					for _r in range(runs_mt):
						var t0 := Time.get_ticks_usec()
						out_f = CPUBlur.gaussian_separable_multithreaded(src_floats, w, h, w1, radius, p)
						var dt_ms := float(Time.get_ticks_usec() - t0) / 1000.0
						total_ms += dt_ms
						min_ms = minf(min_ms, dt_ms)
					var avg_ms: float = total_ms / float(runs_mt)
					var out_b := out_f.to_byte_array()
					var impl_id := "cpu_separable_mt_%dt" % p
					var row := _make_row(impl_id, "CPU", w, h, ksize, radius, sigma, p, runs_mt, avg_ms, min_ms, baseline_ms, out_b, ref_bytes)
					rows.append(row)
					_log("  [3] %-20s : %9.2f ms | max_err=%s" % [impl_id, avg_ms, String.num_scientific(row["max_abs_err"])])
					await get_tree().process_frame

			# STEPS 4-7: GPU Compute Shaders
			var gpu_steps := [
				{"id": "gpu_naive_2d", "mode": GPUBlurRunner.Mode.NAIVE_2D},
				{"id": "gpu_separable_1d", "mode": GPUBlurRunner.Mode.SEPARABLE_1D},
				{"id": "gpu_tiled_separable", "mode": GPUBlurRunner.Mode.TILED_SEPARABLE},
				{"id": "gpu_box_tiled_1pass", "mode": GPUBlurRunner.Mode.BOX_TILED_1PASS},
				{"id": "gpu_box_tiled_3pass", "mode": GPUBlurRunner.Mode.BOX_TILED_3PASS},
			]

			for step in gpu_steps:
				var mode: GPUBlurRunner.Mode = step["mode"]
				var impl_id: String = step["id"]

				var timed_runs: int = 40
				var batch_size: int = 8
				if mode == GPUBlurRunner.Mode.NAIVE_2D:
					if w >= 3840 and ksize >= 31:
						timed_runs = 4
						batch_size = 1
					elif w >= 1920 and ksize >= 15:
						timed_runs = 10
						batch_size = 2
					else:
						timed_runs = 20
						batch_size = 4

				var gres := gpu.benchmark_mode(mode, radius, 3, timed_runs, batch_size, true)
				var out_b: PackedByteArray = gres["bytes"]

				if ref_bytes.is_empty() and mode == GPUBlurRunner.Mode.SEPARABLE_1D:
					ref_bytes = out_b
				if baseline_ms < 0.0 and mode == GPUBlurRunner.Mode.NAIVE_2D:
					baseline_ms = gres["avg_ms"]

				if mode == GPUBlurRunner.Mode.TILED_SEPARABLE:
					var gpu_out_path := out_dir.path_join("gpu_tiled_%dx%d_k%d.raw" % [w, h, ksize])
					BlurImageUtils.save_raw_bytes(gpu_out_path, out_b)

				var row := _make_row(
					impl_id, "GPU", w, h, ksize, gres["effective_radius"], sigma, 0,
					gres["runs"], gres["avg_ms"], gres["min_ms"], baseline_ms, out_b, ref_bytes
				)
				rows.append(row)
				_log("  [G] %-20s : %9.3f ms | %6.2f GiB/s | %7.1f GFLOP/s | err=%s | PSNR=%.1f dB" % [
					impl_id, row["avg_ms"], row["eff_bw_gib_s"], row["gflop_per_sec"], String.num_scientific(row["max_abs_err"]), row["psnr_db"]
				])
				await get_tree().process_frame

	var csv_path := out_dir.path_join("results.csv")
	_write_csv(csv_path, rows)

	var meta := {
		"gpu_name": gpu.get_device_name(),
		"cpu_logical_cores": OS.get_processor_count(),
		"os_name": OS.get_name(),
		"godot_version": Engine.get_version_info().get("string", "4.x"),
	}
	var mf := FileAccess.open(out_dir.path_join("hardware_meta.json"), FileAccess.WRITE)
	if mf != null:
		mf.store_string(JSON.stringify(meta, "  "))
		mf.close()

	_log("\n[color=lime][b]DONE![/b][/color] Exported %d benchmark rows to:\n%s" % [rows.size(), csv_path])
	_log("Next step: run [b]python analysis/analyze_and_plot.py[/b] from the project folder.")
	stats_label.text = "Benchmark complete! CSV saved to benchmarks/results.csv"

	is_running_benchmark = false
	_set_buttons_disabled(false)


func _make_row(
	impl_name: String,
	device: String,
	w: int,
	h: int,
	ksize: int,
	eff_radius: int,
	sigma: float,
	threads: int,
	runs: int,
	avg_ms: float,
	min_ms: float,
	baseline_ms: float,
	out_bytes: PackedByteArray,
	ref_bytes: PackedByteArray
) -> Dictionary:
	var perf := _compute_perf_metrics(impl_name, w, h, ksize, eff_radius, avg_ms)
	var err := BlurImageUtils.compute_error_metrics(out_bytes, ref_bytes) if not ref_bytes.is_empty() else {"max_abs_err": 0.0, "l1_mean_err": 0.0, "psnr_db": 999.0}
	var speedup: float = (baseline_ms / avg_ms) if (baseline_ms > 0.0 and avg_ms > 0.0) else 1.0

	return {
		"impl_name": impl_name,
		"device": device,
		"width": w,
		"height": h,
		"ksize": ksize,
		"eff_radius": eff_radius,
		"sigma": sigma,
		"threads": threads,
		"runs": runs,
		"avg_ms": avg_ms,
		"min_ms": min_ms,
		"mpix_per_sec": perf["mpix_s"],
		"total_flops": perf["total_flops"],
		"gflop_per_sec": perf["gflop_s"],
		"alg_bytes": perf["alg_bytes"],
		"eff_bw_gib_s": perf["eff_bw_gib_s"],
		"arith_intensity": perf["arith_intensity"],
		"speedup_vs_baseline": speedup,
		"max_abs_err": err["max_abs_err"],
		"l1_mean_err": err["l1_mean_err"],
		"psnr_db": err["psnr_db"],
	}


func _write_csv(path: String, rows: Array[Dictionary]) -> void:
	var cols := [
		"impl_name", "device", "width", "height", "ksize", "eff_radius", "sigma",
		"threads", "runs", "avg_ms", "min_ms", "mpix_per_sec", "total_flops",
		"gflop_per_sec", "alg_bytes", "eff_bw_gib_s", "arith_intensity",
		"speedup_vs_baseline", "max_abs_err", "l1_mean_err", "psnr_db"
	]
	var f := FileAccess.open(path, FileAccess.WRITE)
	if f == null:
		push_error("Could not open CSV for writing: " + path)
		return
	f.store_line(",".join(cols))
	for row in rows:
		var vals: PackedStringArray = []
		for c in cols:
			var v = row[c]
			if v is float:
				vals.append(String.num_scientific(v))
			else:
				vals.append(str(v))
		f.store_line(",".join(vals))
	f.close()
