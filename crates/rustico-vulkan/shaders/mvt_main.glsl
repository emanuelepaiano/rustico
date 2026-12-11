void main() {
    const uint row = gl_WorkGroupID.x;
    if (row >= p.rows) return;
    const uint nb = p.cols / BLOCK_VALS;
    float acc = partial(row * nb * BLOCK_BYTES, gl_LocalInvocationID.x, nb);
    acc = subgroupAdd(acc);
    if (gl_LocalInvocationID.x == 0u) y[row] = acc;
}
