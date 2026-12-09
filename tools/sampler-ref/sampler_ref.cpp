// Reference token draws from llama.cpp's sampler chain, for rustico-engine's golden sampler test.
// Reads an RXA1 logits dump (act_dump's `logits#0.bin`), runs the chain common/sampling.cpp
// builds for each parameter set below, and writes the parameters and drawn tokens as text.
#include "llama.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

struct Cfg {
    float temp; int32_t top_k; float top_p; float min_p; size_t min_keep; uint32_t seed;
};

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <logits.bin> <out.txt>\n", argv[0]);
        return 1;
    }
    FILE * f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    char magic[4]; uint32_t nd; int64_t ne[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "RXA1", 4) != 0 || fread(&nd, 4, 1, f) != 1 ||
        fread(ne, 8, 4, f) != 4) { fprintf(stderr, "bad header\n"); return 1; }
    const int64_t n_vocab = ne[0], n_rows = ne[1];
    std::vector<float> logits(n_vocab * n_rows);
    if (fread(logits.data(), 4, logits.size(), f) != logits.size()) { fprintf(stderr, "short\n"); return 1; }
    fclose(f);

    const Cfg cfgs[] = {
        {0.80f, 40, 0.95f, 0.05f, 0, 42},    // llama.cpp defaults
        {1.00f, 0, 1.00f, 0.00f, 0, 1234},   // whole vocabulary
        {1.50f, 0, 0.90f, 0.00f, 0, 7},      // top-p on unsorted candidates
        {0.70f, 0, 1.00f, 0.10f, 0, 99},     // min-p on unsorted candidates
        {1.20f, 100, 0.80f, 0.02f, 5, 3},    // everything, min_keep
        {2.00f, 0, 0.99f, 0.00f, 300, 11},   // top-p past the 256 prefix
        {0.00f, 40, 0.95f, 0.05f, 0, 5},     // greedy
        {-1.0f, 0, 1.00f, 0.00f, 0, 6},      // negative temperature
    };
    const int reps = 25;

    FILE * o = fopen(argv[2], "w");
    std::vector<llama_token_data> cand(n_vocab);
    for (const Cfg & c : cfgs) {
        llama_sampler * ch = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(ch, llama_sampler_init_top_k(c.top_k));
        llama_sampler_chain_add(ch, llama_sampler_init_top_p(c.top_p, c.min_keep));
        llama_sampler_chain_add(ch, llama_sampler_init_min_p(c.min_p, c.min_keep));
        llama_sampler_chain_add(ch, llama_sampler_init_temp_ext(c.temp, 0.0f, 1.0f));
        llama_sampler_chain_add(ch, c.temp == 0.0f ? llama_sampler_init_greedy() : llama_sampler_init_dist(c.seed));
        fprintf(o, "cfg %g %d %g %g %zu %u\n", c.temp, c.top_k, c.top_p, c.min_p, c.min_keep, c.seed);
        for (int r = 0; r < reps; ++r) {
            for (int64_t t = 0; t < n_rows; ++t) {
                for (int64_t i = 0; i < n_vocab; ++i) cand[i] = { (llama_token) i, logits[t * n_vocab + i], 0.0f };
                llama_token_data_array arr = { cand.data(), (size_t) n_vocab, -1, false };
                llama_sampler_apply(ch, &arr);
                fprintf(o, "%d ", arr.data[arr.selected].id);
            }
        }
        fprintf(o, "\n");
        llama_sampler_free(ch);
    }
    fclose(o);
    return 0;
}
