// Quantized matvec with 32-bit loads: the weights as uint[], x as vec4[] (every x index is a multiple
// of 4). One workgroup = one subgroup of 32 lanes = one row. Shaders define BLOCK_BYTES, BLOCK_VALS
// and `float partial(uint base, uint lane, uint nb)`, then include mv_main.glsl.
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32) in;
layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer X { vec4 x4[]; };
layout(std430, binding = 2) writeonly buffer Y { float y[]; };
#ifdef IDS
// Expert-indexed variant: workgroup (row, slot) multiplies row `row` of expert ids[slot] of the stacked
// weights by x[slot / xdiv] and writes y[slot][row].
layout(std430, binding = 3) readonly buffer I { uint ids[]; };
layout(push_constant) uniform P { uint rows; uint cols; uint xdiv; } p;
#else
layout(push_constant) uniform P { uint rows; uint cols; } p;
#endif
// token of this workgroup (gl_WorkGroupID.y): x and y are n x cols and n x rows
uint XB = 0u, XB4 = 0u;

// 32 bits at any byte offset.
uint ldw(uint off) {
    const uint a = w[off >> 2], s = (off & 3u) * 8u;
    return s == 0u ? a : (a >> s) | (w[(off >> 2) + 1u] << (32u - s));
}
float f16at(uint off) { return unpackHalf2x16(ldw(off) & 0xFFFFu).x; }
uint u8at(uint off) { return (w[off >> 2] >> ((off & 3u) * 8u)) & 255u; }
// the four bytes of a word as floats
vec4 bytes4(uint v) { return vec4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)); }
vec4 lo4(uint v) { return vec4(float(v & 15u), float((v >> 8) & 15u), float((v >> 16) & 15u), float((v >> 24) & 15u)); }
vec4 hi4(uint v) { return vec4(float((v >> 4) & 15u), float((v >> 12) & 15u), float((v >> 20) & 15u), float((v >> 28) & 15u)); }
// signed bytes
vec4 sbytes4(uint v) { return vec4(float(bitfieldExtract(int(v), 0, 8)), float(bitfieldExtract(int(v), 8, 8)),
                                   float(bitfieldExtract(int(v), 16, 8)), float(bitfieldExtract(int(v), 24, 8))); }
