class_name GPUBlurRunner
extends RefCounted

## Manages a dedicated local RenderingDevice and all GPU compute pipelines
## for benchmarking Steps 4-7 with accurate kernel timing and readback.

enum Mode {
	NAIVE_2D,
	SEPARABLE_1D,
	TILED_SEPARABLE,
	BOX_TILED_1PASS,
	BOX_TILED_3PASS,
}

var rd: RenderingDevice = null
var is_ready: bool = false
var init_error: String = ""

var _shaders: Dictionary = {}
var _pipelines: Dictionary = {}

var _width: int = 0
var _height: int = 0
var _src_tex: RID = RID()
var _tmp_tex: RID = RID()
var _dst_tex: RID = RID()

var _ksize: int = 0
var _sigma: float = 0.0
var _w1_buf: RID = RID()
var _w2_buf: RID = RID()


func initialize() -> bool:
	rd = RenderingServer.create_local_rendering_device()
	if rd == null:
		init_error = "RenderingServer.create_local_rendering_device() returned null. Ensure renderer is set to Forward+ or Mobile (Vulkan/Metal/D3D12)."
		push_error(init_error)
		return false

	var shader_paths := {
		"naive_2d": "res://shaders/gaussian_naive_2d.glsl",
		"sep": "res://shaders/gaussian_sep.glsl",
		"tiled_h": "res://shaders/gaussian_tiled_h.glsl",
		"tiled_v": "res://shaders/gaussian_tiled_v.glsl",
		"box_h": "res://shaders/box_tiled_h.glsl",
		"box_v": "res://shaders/box_tiled_v.glsl",
	}

	for key in shader_paths.keys():
		var path: String = shader_paths[key]
		var sf: RDShaderFile = load(path)
		if sf == null:
			init_error = "Failed to load compute shader: " + path
			push_error(init_error)
			return false
		var spirv: RDShaderSPIRV = sf.get_spirv()
		if spirv == null or spirv.compile_error_compute != "":
			init_error = "Shader compile error in %s: %s" % [path, spirv.compile_error_compute if spirv else "null SPIRV"]
			push_error(init_error)
			return false
		var sh: RID = rd.shader_create_from_spirv(spirv)
		var pipe: RID = rd.compute_pipeline_create(sh)
		_shaders[key] = sh
		_pipelines[key] = pipe

	is_ready = true
	return true


func get_device_name() -> String:
	if rd == null:
		return "Unavailable"
	return rd.get_device_name()


func upload_image(img: Image) -> void:
	if not is_ready:
		return
	if img.get_format() != Image.FORMAT_RGBAF:
		img = img.duplicate()
		img.convert(Image.FORMAT_RGBAF)

	var w: int = img.get_width()
	var h: int = img.get_height()
	var raw: PackedByteArray = img.get_data()

	if w != _width or h != _height or not _src_tex.is_valid():
		_free_textures()
		_width = w
		_height = h

		var fmt := RDTextureFormat.new()
		fmt.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
		fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D
		fmt.width = w
		fmt.height = h
		fmt.depth = 1
		fmt.array_layers = 1
		fmt.mipmaps = 1
		fmt.usage_bits = (
			RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
			| RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT
			| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
		)
		var view := RDTextureView.new()
		_src_tex = rd.texture_create(fmt, view, [raw])
		_tmp_tex = rd.texture_create(fmt, view, [])
		_dst_tex = rd.texture_create(fmt, view, [])
	else:
		rd.texture_update(_src_tex, 0, raw)


func upload_weights(ksize: int, sigma: float) -> void:
	if not is_ready:
		return
	if ksize == _ksize and is_equal_approx(sigma, _sigma) and _w1_buf.is_valid():
		return

	_free_weight_buffers()
	_ksize = ksize
	_sigma = sigma

	var w1_bytes := BlurImageUtils.make_gaussian_1d(ksize, sigma).to_byte_array()
	var w2_bytes := BlurImageUtils.make_gaussian_2d(ksize, sigma).to_byte_array()
	_w1_buf = rd.storage_buffer_create(w1_bytes.size(), w1_bytes)
	_w2_buf = rd.storage_buffer_create(w2_bytes.size(), w2_bytes)


func _make_uniform_set(shader_key: String, in_tex: RID, out_tex: RID, weight_buf: RID = RID()) -> RID:
	var uniforms: Array[RDUniform] = []

	var u0 := RDUniform.new()
	u0.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u0.binding = 0
	u0.add_id(in_tex)
	uniforms.append(u0)

	var u1 := RDUniform.new()
	u1.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u1.binding = 1
	u1.add_id(out_tex)
	uniforms.append(u1)

	if weight_buf.is_valid():
		var u2 := RDUniform.new()
		u2.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
		u2.binding = 2
		u2.add_id(weight_buf)
		uniforms.append(u2)

	return rd.uniform_set_create(uniforms, _shaders[shader_key], 0)


func _dispatch_single(pipeline_key: String, uniform_set: RID, radius: int, dir: int, gx: int, gy: int) -> void:
	var pc := PackedInt32Array([_width, _height, radius, dir]).to_byte_array()
	var cl: int = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(cl, _pipelines[pipeline_key])
	rd.compute_list_bind_uniform_set(cl, uniform_set, 0)
	rd.compute_list_set_push_constant(cl, pc, pc.size())
	rd.compute_list_dispatch(cl, gx, gy, 1)
	rd.compute_list_end()


func benchmark_mode(
	mode: Mode,
	radius: int,
	warmup_runs: int = 3,
	timed_runs: int = 30,
	batch_size: int = 5,
	readback: bool = true
) -> Dictionary:
	if not is_ready or not _src_tex.is_valid():
		return {}

	var gx16: int = (_width + 15) / 16
	var gy16: int = (_height + 15) / 16
	var gx256: int = (_width + 255) / 256

	var temp_usets: Array[RID] = []
	var u_a: RID = RID()
	var u_b: RID = RID()
	var u_c: RID = RID()
	var u_d: RID = RID()

	var effective_r: int = radius

	match mode:
		Mode.NAIVE_2D:
			u_a = _make_uniform_set("naive_2d", _src_tex, _dst_tex, _w2_buf)
			temp_usets.append(u_a)
		Mode.SEPARABLE_1D:
			u_a = _make_uniform_set("sep", _src_tex, _tmp_tex, _w1_buf)
			u_b = _make_uniform_set("sep", _tmp_tex, _dst_tex, _w1_buf)
			temp_usets.append_array([u_a, u_b])
		Mode.TILED_SEPARABLE:
			u_a = _make_uniform_set("tiled_h", _src_tex, _tmp_tex, _w1_buf)
			u_b = _make_uniform_set("tiled_v", _tmp_tex, _dst_tex, _w1_buf)
			temp_usets.append_array([u_a, u_b])
		Mode.BOX_TILED_1PASS:
			u_a = _make_uniform_set("box_h", _src_tex, _tmp_tex)
			u_b = _make_uniform_set("box_v", _tmp_tex, _dst_tex)
			temp_usets.append_array([u_a, u_b])
		Mode.BOX_TILED_3PASS:
			effective_r = BlurImageUtils.box3_radius_for_sigma(_sigma)
			u_a = _make_uniform_set("box_h", _src_tex, _tmp_tex)
			u_b = _make_uniform_set("box_v", _tmp_tex, _dst_tex)
			u_c = _make_uniform_set("box_h", _dst_tex, _tmp_tex)
			u_d = _make_uniform_set("box_v", _tmp_tex, _dst_tex)
			temp_usets.append_array([u_a, u_b, u_c, u_d])

	var record_once := func() -> void:
		match mode:
			Mode.NAIVE_2D:
				_dispatch_single("naive_2d", u_a, effective_r, 0, gx16, gy16)
			Mode.SEPARABLE_1D:
				_dispatch_single("sep", u_a, effective_r, 0, gx16, gy16)
				_dispatch_single("sep", u_b, effective_r, 1, gx16, gy16)
			Mode.TILED_SEPARABLE:
				_dispatch_single("tiled_h", u_a, effective_r, 0, gx256, _height)
				_dispatch_single("tiled_v", u_b, effective_r, 1, gx16, gy16)
			Mode.BOX_TILED_1PASS:
				_dispatch_single("box_h", u_a, effective_r, 0, gx256, _height)
				_dispatch_single("box_v", u_b, effective_r, 1, gx16, gy16)
			Mode.BOX_TILED_3PASS:
				_dispatch_single("box_h", u_a, effective_r, 0, gx256, _height)
				_dispatch_single("box_v", u_b, effective_r, 1, gx16, gy16)
				_dispatch_single("box_h", u_c, effective_r, 0, gx256, _height)
				_dispatch_single("box_v", u_d, effective_r, 1, gx16, gy16)
				_dispatch_single("box_h", u_c, effective_r, 0, gx256, _height)
				_dispatch_single("box_v", u_d, effective_r, 1, gx16, gy16)

	for _i in range(warmup_runs):
		record_once.call()
	rd.submit()
	rd.sync()

	var bsize: int = clampi(batch_size, 1, timed_runs)
	var remaining: int = timed_runs
	var total_usec: int = 0
	var min_run_ms: float = 1e18

	while remaining > 0:
		var count: int = mini(bsize, remaining)
		var t0: int = Time.get_ticks_usec()
		for _i in range(count):
			record_once.call()
		rd.submit()
		rd.sync()
		var dt_usec: int = Time.get_ticks_usec() - t0
		total_usec += dt_usec
		var per_run_ms: float = (float(dt_usec) / 1000.0) / float(count)
		if per_run_ms < min_run_ms:
			min_run_ms = per_run_ms
		remaining -= count

	var avg_ms: float = (float(total_usec) / 1000.0) / float(timed_runs)
	var out_bytes := PackedByteArray()
	if readback:
		out_bytes = rd.texture_get_data(_dst_tex, 0)

	for u in temp_usets:
		if u.is_valid():
			rd.free_rid(u)

	return {
		"avg_ms": avg_ms,
		"min_ms": min_run_ms,
		"runs": timed_runs,
		"effective_radius": effective_r,
		"bytes": out_bytes,
	}


func _free_textures() -> void:
	if rd == null:
		return
	for tex in [_src_tex, _tmp_tex, _dst_tex]:
		if tex.is_valid():
			rd.free_rid(tex)
	_src_tex = RID()
	_tmp_tex = RID()
	_dst_tex = RID()


func _free_weight_buffers() -> void:
	if rd == null:
		return
	for buf in [_w1_buf, _w2_buf]:
		if buf.is_valid():
			rd.free_rid(buf)
	_w1_buf = RID()
	_w2_buf = RID()


func cleanup() -> void:
	if rd == null:
		return
	_free_textures()
	_free_weight_buffers()
	for pipe in _pipelines.values():
		if pipe.is_valid():
			rd.free_rid(pipe)
	for sh in _shaders.values():
		if sh.is_valid():
			rd.free_rid(sh)
	_pipelines.clear()
	_shaders.clear()
	rd.free()
	rd = null
	is_ready = false
