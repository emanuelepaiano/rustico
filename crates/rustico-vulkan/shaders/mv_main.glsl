void main() {
    const uint row = gl_WorkGroupID.x;
    if (row >= p.rows) return;
    const uint nb = p.cols / BLOCK_VALS;
#ifdef IDS
    XB = (gl_WorkGroupID.y / p.xdiv) * p.cols;
    const uint wbase = ids[gl_WorkGroupID.y] * p.rows * nb * BLOCK_BYTES;
#else
    XB = gl_WorkGroupID.y * p.cols;
    const uint wbase = 0u;
#endif
    XB4 = XB >> 2;
    float acc = partial(wbase + row * nb * BLOCK_BYTES, gl_LocalInvocationID.x, nb);
    acc = subgroupAdd(acc);
    if (gl_LocalInvocationID.x == 0u) y[gl_WorkGroupID.y * p.rows + row] = acc;
}
