#[compute]
#version 450

const int TILE_X = 256;
const int MAX_RADIUS = 32;

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(rgba32f, set = 0, binding = 0) uniform restrict readonly image2D src_image;
layout(rgba32f, set = 0, binding = 1) uniform restrict writeonly image2D dst_image;
layout(set = 0, binding = 2, std430) restrict readonly buffer KernelWeights {
    float weights[];
} kernel_buf;

layout(push_constant, std430) uniform Params {
    int width;
    int height;
    int radius;
    int dir;
} params;

shared vec4 tile[TILE_X + 2 * MAX_RADIUS];

void main() {
    int r = min(params.radius, MAX_RADIUS);
    int tx = int(gl_LocalInvocationID.x);
    int base_x = int(gl_WorkGroupID.x) * TILE_X;
    int gx = base_x + tx;
    int gy = int(gl_GlobalInvocationID.y);
    int cy = clamp(gy, 0, params.height - 1);

    int total_cols = TILE_X + 2 * r;
    for (int sx = tx; sx < total_cols; sx += TILE_X) {
        int load_x = clamp(base_x + sx - r, 0, params.width - 1);
        tile[sx] = imageLoad(src_image, ivec2(load_x, cy));
    }

    barrier();

    if (gx < params.width && gy < params.height) {
        vec4 acc = vec4(0.0);
        int center = tx + r;
        for (int k = -r; k <= r; k++) {
            acc += tile[center + k] * kernel_buf.weights[k + r];
        }
        imageStore(dst_image, ivec2(gx, gy), acc);
    }
}
