class_name CPUBlur
extends RefCounted

## Step 1: Naive single-threaded 2D Gaussian Blur in GDScript.
## Complexity: O(W * H * K^2). Serves as ground-truth reference implementation.
static func gaussian_naive_2d(
	src: PackedFloat32Array,
	width: int,
	height: int,
	weights_2d: PackedFloat32Array,
	radius: int
) -> PackedFloat32Array:
	var dst := PackedFloat32Array()
	dst.resize(width * height * 4)

	var ksize: int = 2 * radius + 1
	var max_x: int = width - 1
	var max_y: int = height - 1

	for y in range(height):
		var dst_row: int = y * width * 4
		for x in range(width):
			var r_acc: float = 0.0
			var g_acc: float = 0.0
			var b_acc: float = 0.0
			var a_acc: float = 0.0

			for dy in range(-radius, radius + 1):
				var sy: int = clampi(y + dy, 0, max_y)
				var src_row: int = sy * width * 4
				var w_row: int = (dy + radius) * ksize
				for dx in range(-radius, radius + 1):
					var sx: int = clampi(x + dx, 0, max_x)
					var w: float = weights_2d[w_row + (dx + radius)]
					var idx: int = src_row + sx * 4
					r_acc += src[idx] * w
					g_acc += src[idx + 1] * w
					b_acc += src[idx + 2] * w
					a_acc += src[idx + 3] * w

			var out_idx: int = dst_row + x * 4
			dst[out_idx] = r_acc
			dst[out_idx + 1] = g_acc
			dst[out_idx + 2] = b_acc
			dst[out_idx + 3] = a_acc

	return dst


## Horizontal 1D pass over a contiguous row range [row_start, row_end).
static func _sep_horizontal_range(
	src: PackedFloat32Array,
	width: int,
	row_start: int,
	row_end: int,
	weights_1d: PackedFloat32Array,
	radius: int
) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize((row_end - row_start) * width * 4)
	var max_x: int = width - 1

	for y in range(row_start, row_end):
		var src_row: int = y * width * 4
		var dst_row: int = (y - row_start) * width * 4
		for x in range(width):
			var r_acc: float = 0.0
			var g_acc: float = 0.0
			var b_acc: float = 0.0
			var a_acc: float = 0.0

			for k in range(-radius, radius + 1):
				var sx: int = clampi(x + k, 0, max_x)
				var w: float = weights_1d[k + radius]
				var idx: int = src_row + sx * 4
				r_acc += src[idx] * w
				g_acc += src[idx + 1] * w
				b_acc += src[idx + 2] * w
				a_acc += src[idx + 3] * w

			var out_idx: int = dst_row + x * 4
			out[out_idx] = r_acc
			out[out_idx + 1] = g_acc
			out[out_idx + 2] = b_acc
			out[out_idx + 3] = a_acc

	return out


## Vertical 1D pass over a contiguous row range [row_start, row_end).
static func _sep_vertical_range(
	src: PackedFloat32Array,
	width: int,
	height: int,
	row_start: int,
	row_end: int,
	weights_1d: PackedFloat32Array,
	radius: int
) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize((row_end - row_start) * width * 4)
	var max_y: int = height - 1
	var row_stride: int = width * 4

	for y in range(row_start, row_end):
		var dst_row: int = (y - row_start) * row_stride
		for x in range(width):
			var r_acc: float = 0.0
			var g_acc: float = 0.0
			var b_acc: float = 0.0
			var a_acc: float = 0.0
			var x_off: int = x * 4

			for k in range(-radius, radius + 1):
				var sy: int = clampi(y + k, 0, max_y)
				var w: float = weights_1d[k + radius]
				var idx: int = sy * row_stride + x_off
				r_acc += src[idx] * w
				g_acc += src[idx + 1] * w
				b_acc += src[idx + 2] * w
				a_acc += src[idx + 3] * w

			var out_idx: int = dst_row + x_off
			out[out_idx] = r_acc
			out[out_idx + 1] = g_acc
			out[out_idx + 2] = b_acc
			out[out_idx + 3] = a_acc

	return out


## Step 2: Single-threaded Separable 1D Gaussian Blur (Horizontal then Vertical).
## Complexity: O(W * H * 2K).
static func gaussian_separable_single(
	src: PackedFloat32Array,
	width: int,
	height: int,
	weights_1d: PackedFloat32Array,
	radius: int
) -> PackedFloat32Array:
	var tmp := _sep_horizontal_range(src, width, 0, height, weights_1d, radius)
	return _sep_vertical_range(tmp, width, height, 0, height, weights_1d, radius)


## Step 3: Multi-threaded Separable 1D Gaussian Blur across exactly `num_threads` OS threads.
## Each thread allocates its own disjoint row chunk to avoid PackedFloat32Array CoW races.
static func gaussian_separable_multithreaded(
	src: PackedFloat32Array,
	width: int,
	height: int,
	weights_1d: PackedFloat32Array,
	radius: int,
	num_threads: int
) -> PackedFloat32Array:
	var p: int = clampi(num_threads, 1, maxi(1, height))
	if p == 1:
		return gaussian_separable_single(src, width, height, weights_1d, radius)

	var threads_h: Array[Thread] = []
	threads_h.resize(p)
	for t in range(p):
		var r0: int = (t * height) / p
		var r1: int = ((t + 1) * height) / p
		var th := Thread.new()
		th.start(_sep_horizontal_range.bind(src, width, r0, r1, weights_1d, radius))
		threads_h[t] = th

	var tmp := PackedFloat32Array()
	for t in range(p):
		var chunk: PackedFloat32Array = threads_h[t].wait_to_finish()
		tmp.append_array(chunk)

	var threads_v: Array[Thread] = []
	threads_v.resize(p)
	for t in range(p):
		var r0: int = (t * height) / p
		var r1: int = ((t + 1) * height) / p
		var th := Thread.new()
		th.start(_sep_vertical_range.bind(tmp, width, height, r0, r1, weights_1d, radius))
		threads_v[t] = th

	var dst := PackedFloat32Array()
	for t in range(p):
		var chunk: PackedFloat32Array = threads_v[t].wait_to_finish()
		dst.append_array(chunk)

	return dst
