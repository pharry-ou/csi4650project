#[compute]
#version 450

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

void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (pos.x >= params.width || pos.y >= params.height) {
        return;
    }

    int r = params.radius;
    int ksize = 2 * r + 1;
    ivec2 max_coord = ivec2(params.width - 1, params.height - 1);

    vec4 acc = vec4(0.0);
    for (int dy = -r; dy <= r; dy++) {
        int row_offset = (dy + r) * ksize;
        for (int dx = -r; dx <= r; dx++) {
            ivec2 sp = clamp(pos + ivec2(dx, dy), ivec2(0), max_coord);
            float w = kernel_buf.weights[row_offset + (dx + r)];
            acc += imageLoad(src_image, sp) * w;
        }
    }

    imageStore(dst_image, pos, acc);
}
