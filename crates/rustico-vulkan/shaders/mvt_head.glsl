// Matvec of the IQ formats: like mv_head.glsl plus the lookup tables (binding 3, see src/tables.rs).
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(local_size_x = 32) in;
layout(std430, binding = 0) readonly buffer W { uint8_t w[]; };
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

uint u8(uint o) { return uint(w[o]); }
uint u16(uint o) { return uint(w[o]) | (uint(w[o + 1u]) << 8); }
uint u32(uint o) { return u16(o) | (u16(o + 2u) << 16); }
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
