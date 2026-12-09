// expert_trace: records the experts selected by the MoE router for every token and layer,
// using llama.cpp as reference implementation (eval callback on the `ffn_moe_topk-<il>` tensors).
// Measurement tool for M0 (expert access distribution); not part of rustico.
//
// Output (little-endian): magic "RXT1", u32 n_layer, u32 k, u32 n_expert, u64 n_tokens,
// then n_tokens × n_layer × k i32 expert ids (token-major).
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct Trace {
    int n_layer = 0;            // layers traced (main model, without MTP)
    int k = 0;                  // experts per token
    size_t base = 0;            // first token of the current ubatch
    std::vector<int32_t> ids;   // [token][layer][k]
    std::vector<int32_t> tmp;
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto * tr = (Trace *) ud;
    const char * pfx = "ffn_moe_topk-";
    if (strncmp(t->name, pfx, strlen(pfx)) != 0) {
        return !ask; // ask: not interested; otherwise continue
    }
    if (ask) {
        return true;
    }
    const int il = atoi(t->name + strlen(pfx));
    if (il >= tr->n_layer) {
        return true; // MTP layer, if ever evaluated
    }
    const int k = (int) t->ne[0];
    const size_t n = (size_t) t->ne[1];
    if (tr->k == 0) {
        tr->k = k;
    }
    if (t->type != GGML_TYPE_I32 || k != tr->k || t->nb[0] != sizeof(int32_t) || t->ne[2] != 1) {
        fprintf(stderr, "unexpected topk tensor %s type=%s ne=[%lld,%lld,%lld] nb=[%zu,%zu] contiguous=%d\n",
                t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                t->nb[0], t->nb[1], (int) ggml_is_contiguous(t));
        exit(1);
    }
    // Usually a strided view (first k columns of the argsort over all experts): read whole span.
    const size_t span = ggml_nbytes(t);
    tr->tmp.resize(span / sizeof(int32_t) + 1);
    ggml_backend_tensor_get(t, tr->tmp.data(), 0, span);
    const size_t row = t->nb[1] / sizeof(int32_t);
    if (tr->ids.size() < (tr->base + n) * tr->n_layer * k) {
        tr->ids.resize((tr->base + n) * tr->n_layer * k, -1);
    }
    for (size_t i = 0; i < n; i++) {
        memcpy(&tr->ids[((tr->base + i) * tr->n_layer + il) * k], &tr->tmp[i * row], k * sizeof(int32_t));
    }
    if (il == tr->n_layer - 1) {
        tr->base += n;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf corpus.txt out.bin [max_tokens=100000] [chunk=1024]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const size_t max_tokens = argc > 4 ? strtoull(argv[4], nullptr, 10) : 100000;
    const int chunk = argc > 5 ? atoi(argv[5]) : 1024;

    std::ifstream f(argv[2]);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    llama_backend_init();
    llama_log_set([](ggml_log_level lvl, const char * msg, void *) { if (lvl >= GGML_LOG_LEVEL_WARN) fputs(msg, stderr); }, nullptr);

    // Routed experts on CPU (as in the real offload setup), everything else on GPU.
    llama_model_tensor_buft_override ov[2] = {
        { "\\.ffn_(up|down|gate)_exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.tensor_buft_overrides = ov;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        return 1;
    }

    Trace tr;
    // Trace the main layers only: block_count from the GGUF minus the MTP (nextn) layers.
    {
        char arch[64] = {0}, key[128], val[32] = {0};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        snprintf(key, sizeof(key), "%s.block_count", arch);
        llama_model_meta_val_str(model, key, val, sizeof(val));
        tr.n_layer = atoi(val) - llama_model_n_layer_nextn(model);
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = chunk;
    cp.n_batch = chunk;
    cp.n_ubatch = 512;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &tr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n = -llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, false, true);
    std::vector<llama_token> toks(n);
    llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), n, false, true);
    if ((size_t) n > max_tokens) {
        toks.resize(max_tokens);
    }
    fprintf(stderr, "corpus: %zu bytes, %d tokens, tracing %zu, %d layers\n", text.size(), n, toks.size(), tr.n_layer);

    for (size_t off = 0; off < toks.size(); off += chunk) {
        const int len = (int) std::min<size_t>(chunk, toks.size() - off);
        llama_memory_clear(llama_get_memory(ctx), true);
        // Request outputs for every token: otherwise llama.cpp prunes the non-output rows before
        // the last layer and its router would only see one token per batch.
        llama_batch b = llama_batch_init(len, 0, 1);
        for (int i = 0; i < len; i++) {
            b.token[i] = toks[off + i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = len;
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (rc != 0) {
            fprintf(stderr, "decode failed at %zu\n", off);
            return 1;
        }
        fprintf(stderr, "\r%zu / %zu", off + len, toks.size());
    }
    fprintf(stderr, "\n");
    if (tr.base != toks.size()) {
        fprintf(stderr, "traced %zu tokens, expected %zu\n", tr.base, toks.size());
        return 1;
    }

    FILE * out = fopen(argv[3], "wb");
    char arch[64] = {0}, key[128], val[32] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    snprintf(key, sizeof(key), "%s.expert_count", arch);
    llama_model_meta_val_str(model, key, val, sizeof(val));
    const uint32_t hdr[3] = { (uint32_t) tr.n_layer, (uint32_t) tr.k, (uint32_t) atoi(val) };
    const uint64_t nt = tr.base;
    fwrite("RXT1", 1, 4, out);
    fwrite(hdr, sizeof(hdr), 1, out);
    fwrite(&nt, sizeof(nt), 1, out);
    fwrite(tr.ids.data(), sizeof(int32_t), tr.ids.size(), out);
    fclose(out);
    fprintf(stderr, "wrote %s\n", argv[3]);

    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
