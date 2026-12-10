class_name BlurImageUtils
extends RefCounted

## OpenCV-compatible default sigma formula for odd kernel size K:
## sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
static func default_sigma(ksize: int) -> float:
	return 0.3 * ((float(ksize) - 1.0) * 0.5 - 1.0) + 0.8


## Build normalized 1D Gaussian kernel of length K = 2*radius + 1.
static func make_gaussian_1d(ksize: int, sigma: float) -> PackedFloat32Array:
	var r: int = ksize / 2
	var w := PackedFloat32Array()
	w.resize(ksize)
	var inv_2sig2: float = 1.0 / (2.0 * sigma * sigma)
	var sum_w: float = 0.0
	for i in range(-r, r + 1):
		var val: float = exp(-float(i * i) * inv_2sig2)
		w[i + r] = val
		sum_w += val
	for idx in range(ksize):
		w[idx] /= sum_w
	return w


## Build normalized 2D Gaussian kernel (outer product of 1D kernel) of size K*K.
static func make_gaussian_2d(ksize: int, sigma: float) -> PackedFloat32Array:
	var w1 := make_gaussian_1d(ksize, sigma)
	var w2 := PackedFloat32Array()
	w2.resize(ksize * ksize)
	for y in range(ksize):
		var wy: float = w1[y]
		var row: int = y * ksize
		for x in range(ksize):
			w2[row + x] = wy * w1[x]
	return w2


## Box radius for 3-pass Box Blur approximating a Gaussian of std-dev sigma.
## Variance of 3 box passes of width W is 3*(W^2 - 1)/12 = (W^2 - 1)/4 ~= sigma^2.
static func box3_radius_for_sigma(sigma: float) -> int:
	var ideal_w: float = sqrt(4.0 * sigma * sigma + 1.0)
	var r: int = int(round((ideal_w - 1.0) * 0.5))
	return clampi(r, 1, 32)


## Generate a deterministic, high-contrast RGBA32F test image with sharp edges,
## checkerboard tiles, concentric rings, and smooth gradients.
static func generate_test_image(width: int, height: int) -> Image:
	var floats := PackedFloat32Array()
	floats.resize(width * height * 4)

	var inv_w: float = 1.0 / float(maxi(width - 1, 1))
	var inv_h: float = 1.0 / float(maxi(height - 1, 1))
	var cell: int = maxi(16, mini(width, height) / 16)

	for y in range(height):
		var v: float = float(y) * inv_h
		var cy: float = v - 0.5
		var row_base: int = y * width * 4
		var checker_y: int = (y / cell) & 1

		for x in range(width):
			var u: float = float(x) * inv_w
			var cx: float = u - 0.5
			var dist: float = sqrt(cx * cx + cy * cy)

			var checker: float = float(((x / cell) & 1) ^ checker_y)
			var rings: float = 0.5 + 0.5 * sin(dist * 60.0)
			var stripes: float = 1.0 if (sin(u * 50.0 + v * 20.0) > 0.0) else 0.0

			var r_val: float = clampf(0.45 * u + 0.35 * checker + 0.20 * rings, 0.0, 1.0)
			var g_val: float = clampf(0.40 * v + 0.35 * rings + 0.25 * stripes, 0.0, 1.0)
			var b_val: float = clampf(0.50 * (1.0 - u) + 0.30 * (1.0 - checker) + 0.20 * stripes, 0.0, 1.0)

			if absf(cx) < 0.12 and absf(cy) < 0.12:
				if absf(cx) > 0.095 or absf(cy) > 0.095:
					r_val = 1.0
					g_val = 0.92
					b_val = 0.15

			var idx: int = row_base + x * 4
			floats[idx] = r_val
			floats[idx + 1] = g_val
			floats[idx + 2] = b_val
			floats[idx + 3] = 1.0

	return Image.create_from_data(width, height, false, Image.FORMAT_RGBAF, floats.to_byte_array())


## Compute error metrics between candidate RGBA32F bytes and reference RGBA32F bytes.
static func compute_error_metrics(candidate_bytes: PackedByteArray, ref_bytes: PackedByteArray) -> Dictionary:
	if candidate_bytes.size() != ref_bytes.size() or candidate_bytes.is_empty():
		return {"max_abs_err": -1.0, "l1_mean_err": -1.0, "rmse": -1.0, "psnr_db": -1.0}

	var a := candidate_bytes.to_float32_array()
	var b := ref_bytes.to_float32_array()
	var n: int = a.size()

	var max_err: float = 0.0
	var sum_abs: float = 0.0
	var sum_sq: float = 0.0

	for i in range(n):
		var d: float = absf(a[i] - b[i])
		if d > max_err:
			max_err = d
		sum_abs += d
		sum_sq += d * d

	var l1_mean: float = sum_abs / float(n)
	var mse: float = sum_sq / float(n)
	var rmse: float = sqrt(mse)
	var psnr: float = 999.0 if mse < 1e-14 else (10.0 * log(1.0 / mse) / log(10.0))

	return {
		"max_abs_err": max_err,
		"l1_mean_err": l1_mean,
		"rmse": rmse,
		"psnr_db": psnr,
	}


## Save raw RGBA32F bytes to disk for cross-verification in Python/OpenCV.
static func save_raw_bytes(path: String, data: PackedByteArray) -> bool:
	var f := FileAccess.open(path, FileAccess.WRITE)
	if f == null:
		push_error("Failed to open for writing: " + path)
		return false
	f.store_buffer(data)
	f.close()
	return true
