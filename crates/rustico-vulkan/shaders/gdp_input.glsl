layout(std430, binding = 0) readonly buffer Q { float q[]; };
layout(std430, binding = 1) readonly buffer K { float k[]; };
layout(std430, binding = 2) readonly buffer V { float val[]; };
// the input of channel `ch` at token `t`
float inp(uint t, uint ch) {
    if (ch < NQ) return q[t * NQ + ch];
    if (ch < NQ + NK) return k[t * NK + (ch - NQ)];
    return val[t * NV + (ch - NQ - NK)];
}
