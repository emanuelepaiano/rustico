// dequant_ref: writes golden fixtures for rustico-quant using ggml's own dequantization
// (type_traits->to_float). Blocks are pseudo-random bytes (fixed seed), so every bit pattern of
// scales, grid indices and signs gets exercised. Usage: dequant_ref <out_dir>
// Fixture format: "RXD1", u32 ggml type, u32 n_blocks, raw blocks, n_blocks*block_size f32.
#include "ggml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint8_t next_byte(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint8_t) (rng >> 24);
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <out_dir>\n", argv[0]); return 1; }
    const enum ggml_type types[] = {
        GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
        // Appended last: the RNG stream of the fixtures above must not move.
        GGML_TYPE_MXFP4,
    };
    const int n_blocks = 8;
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        const enum ggml_type ty = types[t];
        const struct ggml_type_traits * tr = ggml_get_type_traits(ty);
        if (!tr->to_float) { printf("%-8s no to_float in ggml, skipped\n", tr->type_name); continue; }
        const size_t bs = (size_t) tr->blck_size, ts = tr->type_size;
        // F16/BF16 have 1-element blocks: use more of them.
        const size_t nb = bs == 1 ? 256 : (size_t) n_blocks;
        uint8_t * src = malloc(nb * ts);
        float * dst = malloc(nb * bs * sizeof(float));
        for (size_t i = 0; i < nb * ts; i++) src[i] = next_byte();
        tr->to_float(src, dst, (int64_t) (nb * bs));

        char path[4096];
        snprintf(path, sizeof(path), "%s/%s.bin", argv[1], tr->type_name);
        FILE * f = fopen(path, "wb");
        if (!f) { perror(path); return 1; }
        const uint32_t hdr[2] = { (uint32_t) ty, (uint32_t) nb };
        fwrite("RXD1", 1, 4, f);
        fwrite(hdr, sizeof(hdr), 1, f);
        fwrite(src, 1, nb * ts, f);
        fwrite(dst, sizeof(float), nb * bs, f);
        fclose(f);
        printf("%-8s %zu blocks -> %s\n", tr->type_name, nb, path);
        free(src); free(dst);
    }
    return 0;
}
