// Shared by the quantized matvec shaders: y[r] = sum_c W[r][c] * x[c], W in GGUF blocks (original
// layout, row-major). One workgroup = one subgroup of 32 lanes = one row; each shader defines
// BLOCK_BYTES, BLOCK_VALS and `float partial(uint base, uint lane, uint nb)` (this lane's share of
// the row), then includes mv_main.glsl.
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(local_size_x = 32) in;
layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer X { float x[]; };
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

// Byte-addressed reads through 32-bit loads (scattered 8-bit loads are slow on Intel).
uint ldw(uint o) {
    const uint a = w[o >> 2], s = (o & 3u) * 8u;
    return s == 0u ? a : (a >> s) | (w[(o >> 2) + 1u] << (32u - s));
}
uint u8(uint o) { return (w[o >> 2] >> ((o & 3u) * 8u)) & 255u; }
int i8(uint o) { return bitfieldExtract(int(w[o >> 2]), int((o & 3u) * 8u), 8); }
uint u16(uint o) { return ldw(o) & 0xFFFFu; }
float f16(uint o) { return unpackHalf2x16(u16(o)).x; }
