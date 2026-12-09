// Logits of every prompt token from llama.cpp, for rustico's golden harness (tests/golden/logits).
//
// usage: logit_dump <model.gguf> <prompt.txt> <out.bin> cpu|cuda
//   cpu : CPU only, f32 KV cache, no flash attention (the configuration the reference matches)
//   cuda: all layers on the GPU except the routed experts, default KV cache and attention:
//         a second correct implementation, to measure the natural spread between two of them
//
// Output "RXL1": n_tok u32, n_vocab u32, tokens i32[n_tok], logits f32[n_tok][n_vocab].
// The prompt is tokenized with special tokens parsed (chat markup) and BOS as the model asks.
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <model.gguf> <prompt.txt> <out.bin> cpu|cuda\n", argv[0]);
        return 1;
    }
    const bool cuda = strcmp(argv[4], "cuda") == 0;
    if (!cuda && strcmp(argv[4], "cpu") != 0) { fprintf(stderr, "mode must be cpu or cuda\n"); return 1; }

    std::string prompt;
    {
        FILE * pf = fopen(argv[2], "rb");
        if (!pf) { perror(argv[2]); return 1; }
        char tmp[4096];
        size_t r;
        while ((r = fread(tmp, 1, sizeof(tmp), pf)) > 0) prompt.append(tmp, r);
        fclose(pf);
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model_tensor_buft_override ov[2] = {
        { "exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    if (cuda) {
        mp.n_gpu_layers = 999;
        mp.tensor_buft_overrides = ov;
    } else {
        mp.n_gpu_layers = 0;
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks(prompt.size() + 8);
    const int n = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), true, true);
    if (n <= 0) return 1;
    toks.resize(n);

    auto cp = llama_context_default_params();
    const uint32_t n_ctx = ((uint32_t) n + 255) / 256 * 256;
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ctx;
    cp.n_threads = cp.n_threads_batch = 16;
    if (!cuda) {
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.offload_kqv = false;
        cp.op_offload = false;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = true;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }

    FILE * f = fopen(argv[3], "wb");
    if (!f) { perror(argv[3]); return 1; }
    const uint32_t hdr[2] = { (uint32_t) n, (uint32_t) n_vocab };
    fwrite("RXL1", 1, 4, f);
    fwrite(hdr, 4, 2, f);
    fwrite(toks.data(), sizeof(int32_t), n, f);
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, f);
    fclose(f);
    fprintf(stderr, "%s: %d tokens -> %s (%s)\n", argv[2], n, argv[3], argv[4]);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
