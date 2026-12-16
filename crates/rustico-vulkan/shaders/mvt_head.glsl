// Matvec of the IQ formats: like mv_head.glsl plus the lookup tables (binding 3, see src/tables.rs).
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
layout(std430, binding = 3) readonly buffer T { uint tab[]; };
#ifdef IDS
// Expert-indexed variant: workgroup (row, slot) multiplies row `row` of expert ids[slot] of the stacked
// weights by x[slot / xdiv] and writes y[slot][row].
layout(std430, binding = 4) readonly buffer I { uint ids[]; };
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
uint u32(uint o) { return ldw(o); }
float f16(uint o) { return unpackHalf2x16(u16(o)).x; }

const uint T_KSIGNS = 0u, T_IQ2XXS = 32u, T_IQ2XS = 544u, T_IQ2S = 1568u, T_IQ3XXS = 3616u, T_IQ3S = 3872u, T_IQ1S = 4384u;
uint ksigns(uint i) { return (tab[T_KSIGNS + (i >> 2)] >> ((i & 3u) * 8u)) & 255u; }
uint byteof(uint word, uint j) { return (word >> (8u * j)) & 255u; }
// sum_j (+-1 by bit j of signs) * byte j of the 8-byte grid (lo, hi) * x[XB + xi + j]
float dot8(uint lo, uint hi, uint signs, uint xi) {
    float s = 0.0;
    for (uint j = 0u; j < 4u; j++) {
        s += ((signs >> j) & 1u) != 0u ? -float(byteof(lo, j)) * x[XB + xi + j] : float(byteof(lo, j)) * x[XB + xi + j];
        s += ((signs >> (j + 4u)) & 1u) != 0u ? -float(byteof(hi, j)) * x[XB + xi + j + 4u] : float(byteof(hi, j)) * x[XB + xi + j + 4u];
    }
    return s;
}
// the same for a 4-byte grid and signs bits j0..j0+3
float dot4s(uint g, uint signs, uint j0, uint xi) {
    float s = 0.0;
    for (uint j = 0u; j < 4u; j++)
        s += ((signs >> (j0 + j)) & 1u) != 0u ? -float(byteof(g, j)) * x[XB + xi + j] : float(byteof(g, j)) * x[XB + xi + j];
    return s;
}
// sum_j (int8 byte j of the grid + delta) * x[XB + xi + j]
float dot8i(uint lo, uint hi, float delta, uint xi) {
    float s = 0.0;
    for (uint j = 0u; j < 4u; j++) {
        s += (float(bitfieldExtract(int(lo), int(8u * j), 8)) + delta) * x[XB + xi + j];
        s += (float(bitfieldExtract(int(hi), int(8u * j), 8)) + delta) * x[XB + xi + j + 4u];
    }
    return s;
}
