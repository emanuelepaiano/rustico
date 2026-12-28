// NemoChonk's GDP layer (rustico-cpu reference `nemochonk::gdp_token`), for `tokens` tokens.
// The scratch holds the mixed channels (tokens x channels), then the gated output.
layout(push_constant) uniform P {
    uint groups; uint n; uint v; uint steps; uint kernel; uint tokens; float decay_min; float eps;
} p;
#define NQ (p.groups * p.n)
#define NK (p.groups * p.steps * p.n)
#define NV (p.groups * p.steps * p.v)
#define CHANNELS (NQ + NK + NV)
