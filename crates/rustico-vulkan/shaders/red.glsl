// Block reductions over a workgroup of 256 threads; every lane of every subgroup gets the total.
// Needs at least 256 / subgroup_size lanes per subgroup to hold the partials (subgroup >= 16).
#extension GL_KHR_shader_subgroup_arithmetic : require
shared float red_scratch[32];
float block_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (gl_SubgroupInvocationID == 0u) red_scratch[gl_SubgroupID] = v;
    barrier();
    v = gl_SubgroupInvocationID < gl_NumSubgroups ? red_scratch[gl_SubgroupInvocationID] : 0.0;
    return subgroupAdd(v);
}
float block_max(float v) {
    v = subgroupMax(v);
    barrier();
    if (gl_SubgroupInvocationID == 0u) red_scratch[gl_SubgroupID] = v;
    barrier();
    v = gl_SubgroupInvocationID < gl_NumSubgroups ? red_scratch[gl_SubgroupInvocationID] : -1.0 / 0.0;
    return subgroupMax(v);
}
