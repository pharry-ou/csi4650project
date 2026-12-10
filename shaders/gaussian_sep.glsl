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
    int dir; // 0 = horizontal, 1 = vertical
} params;

void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (pos.x >= params.width || pos.y >= params.height) {
        return;
    }

    int r = params.radius;
    ivec2 step_dir = (params.dir == 0) ? ivec2(1, 0) : ivec2(0, 1);
    ivec2 max_coord = ivec2(params.width - 1, params.height - 1);

    vec4 acc = vec4(0.0);
    for (int k = -r; k <= r; k++) {
        ivec2 sp = clamp(pos + step_dir * k, ivec2(0), max_coord);
        float w = kernel_buf.weights[k + r];
        acc += imageLoad(src_image, sp) * w;
    }

    imageStore(dst_image, pos, acc);
}
