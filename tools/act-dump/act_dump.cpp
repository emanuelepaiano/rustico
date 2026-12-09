// act_dump: runs one prompt through llama.cpp on the CPU and dumps selected intermediate
// tensors (the names given to cb() in src/models/*.cpp, e.g. "Qcur_normed-3") for rustico's
// block-level golden tests.
// Usage: act_dump <model.gguf> <out_dir> <prompt> <name> [<name> ...]
// A name matches a tensor whose name equals it; repeated names (e.g. hc_mixed for the attention
// and the FFN mixer of one layer) are numbered in evaluation order: <name>#<k>.bin.
// File format: "RXA1", u32 n_dims (=4), i64 ne[4], f32 data (ne[0] fastest).
// tokens.bin: "RXT1", u32 n, i32 tokens[n].
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

struct state {
    std::string dir;
    std::set<std::string> want;
    std::map<std::string, int> seen;
    std::vector<float> buf;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (state *) ud;
    const std::string name = ggml_get_name(t);
    if (!st->want.count(name)) return !ask ? true : false;
    if (ask) return true;
    const int k = st->seen[name]++;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        fprintf(stderr, "skip %s#%d: type %s contiguous %d\n", name.c_str(), k, ggml_type_name(t->type), ggml_is_contiguous(t));
        return true;
    }
    st->buf.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, st->buf.data(), 0, ggml_nbytes(t));
    const std::string path = st->dir + "/" + name + "#" + std::to_string(k) + ".bin";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { perror(path.c_str()); return false; }
    const uint32_t nd = 4;
    fwrite("RXA1", 1, 4, f);
    fwrite(&nd, 4, 1, f);
    fwrite(t->ne, sizeof(int64_t), 4, f);
    fwrite(st->buf.data(), sizeof(float), st->buf.size(), f);
    fclose(f);
    fprintf(stderr, "dump %s#%d [%lld %lld %lld %lld]\n", name.c_str(), k,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <out_dir> <prompt> <name> [<name> ...]\n", argv[0]);
        return 1;
    }
    state st;
    st.dir = argv[2];
    for (int i = 4; i < argc; i++) st.want.insert(argv[i]);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::string prompt = argv[3];
    std::vector<llama_token> toks(prompt.size() + 8);
    const int n = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), true, true);
    if (n < 0) return 1;
    toks.resize(n);

    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 16;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }

    FILE * f = fopen((st.dir + "/tokens.bin").c_str(), "wb");
    const uint32_t nt = n;
    fwrite("RXT1", 1, 4, f);
    fwrite(&nt, 4, 1, f);
    fwrite(toks.data(), sizeof(int32_t), n, f);
    fclose(f);

    // final logits as one more tensor
    st.buf.assign(llama_get_logits(ctx), llama_get_logits(ctx) + (size_t) n * llama_vocab_n_tokens(vocab));
    f = fopen((st.dir + "/logits#0.bin").c_str(), "wb");
    const uint32_t nd = 4;
    const int64_t ne[4] = { llama_vocab_n_tokens(vocab), n, 1, 1 };
    fwrite("RXA1", 1, 4, f);
    fwrite(&nd, 4, 1, f);
    fwrite(ne, sizeof(int64_t), 4, f);
    fwrite(st.buf.data(), sizeof(float), st.buf.size(), f);
    fclose(f);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
