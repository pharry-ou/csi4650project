#[compute]
#version 450

const int TILE_X = 16;
const int TILE_Y = 16;
const int MAX_RADIUS = 32;

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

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

shared vec4 tile[TILE_Y + 2 * MAX_RADIUS][TILE_X];

void main() {
    int r = min(params.radius, MAX_RADIUS);
    int tx = int(gl_LocalInvocationID.x);
    int ty = int(gl_LocalInvocationID.y);
    int base_x = int(gl_WorkGroupID.x) * TILE_X;
    int base_y = int(gl_WorkGroupID.y) * TILE_Y;
    int gx = base_x + tx;
    int gy = base_y + ty;
    int cx = clamp(gx, 0, params.width - 1);

    int total_rows = TILE_Y + 2 * r;
    for (int sy = ty; sy < total_rows; sy += TILE_Y) {
        int load_y = clamp(base_y + sy - r, 0, params.height - 1);
        tile[sy][tx] = imageLoad(src_image, ivec2(cx, load_y));
    }

    barrier();

    if (gx < params.width && gy < params.height) {
        vec4 acc = vec4(0.0);
        int center = ty + r;
        for (int k = -r; k <= r; k++) {
            acc += tile[center + k][tx] * kernel_buf.weights[k + r];
        }
        imageStore(dst_image, ivec2(gx, gy), acc);
    }
}
