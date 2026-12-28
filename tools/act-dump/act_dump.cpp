// act_dump: runs one prompt through llama.cpp on the CPU and dumps selected intermediate
// tensors (the names given to cb() in src/models/*.cpp, e.g. "Qcur_normed-3") for rustico's
// block-level golden tests.
// Usage: act_dump <model.gguf> <out_dir> <prompt> <name> [<name> ...]
// A name matches a tensor whose name equals it; repeated names (e.g. hc_mixed for the attention
// and the FFN mixer of one layer) are numbered in evaluation order: <name>#<k>.bin.
// File format: "RXA1", u32 n_dims (=4), i64 ne[4], f32 data (ne[0] fastest); I32 tensors are
// converted to f32. A prompt "@file" is read from that file. The KV cache is f32 and flash
// attention is off, so the reference can be compared without f16 rounding. Logits are written
// for every token of prompts up to 256 tokens, else for the last one only.
// A prompt "ids:1,2,3" gives the token ids themselves.
// tokens.bin: "RXT1", u32 n, i32 tokens[n].
#include "llama.h"
#include <sys/stat.h>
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
    if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) || !ggml_is_contiguous(t)) {
        fprintf(stderr, "skip %s#%d: type %s contiguous %d\n", name.c_str(), k, ggml_type_name(t->type), ggml_is_contiguous(t));
        return true;
    }
    st->buf.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, st->buf.data(), 0, ggml_nbytes(t));
    if (t->type == GGML_TYPE_I32) {
        // I32 values (indices) are stored as f32, exact below 2^24
        for (auto & v : st->buf) {
            int32_t i;
            memcpy(&i, &v, 4);
            v = (float) i;
        }
    }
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

static void write_tensor(const std::string & path, const std::vector<float> & v, int64_t ne0, int64_t ne1) {
    FILE * f = fopen(path.c_str(), "wb");
    const uint32_t nd = 4;
    const int64_t ne[4] = { ne0, ne1, 1, 1 };
    fwrite("RXA1", 1, 4, f);
    fwrite(&nd, 4, 1, f);
    fwrite(ne, sizeof(int64_t), 4, f);
    fwrite(v.data(), sizeof(float), v.size(), f);
    fclose(f);
    fprintf(stderr, "dump %s [%lld %lld 1 1]\n", path.c_str(), (long long) ne0, (long long) ne1);
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <out_dir> <prompt> <name> ... [--mtp <name> ...]\n", argv[0]);
        return 1;
    }
    state st;
    st.dir = argv[2];
    std::set<std::string> want_mtp;
    bool mtp = false;
    for (int i = 4; i < argc; i++) {
        if (std::string(argv[i]) == "--mtp") { mtp = true; continue; }
        (mtp ? want_mtp : st.want).insert(argv[i]);
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = mtp;
    // repacked copies of the weights do not fit in RAM for models close to its size
    if (getenv("ACT_DUMP_NO_REPACK")) mp.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::string prompt = argv[3];
    if (!prompt.empty() && prompt[0] == '@') {
        FILE * pf = fopen(prompt.c_str() + 1, "rb");
        if (!pf) { perror(prompt.c_str() + 1); return 1; }
        prompt.clear();
        char tmp[4096];
        size_t r;
        while ((r = fread(tmp, 1, sizeof(tmp), pf)) > 0) prompt.append(tmp, r);
        fclose(pf);
    }
    std::vector<llama_token> toks;
    int n = 0;
    if (prompt.rfind("ids:", 0) == 0) {
        // token ids as given, for models without a vocabulary
        for (size_t at = 4; at < prompt.size();) {
            toks.push_back(std::stoi(prompt.substr(at)));
            const size_t comma = prompt.find(',', at);
            at = comma == std::string::npos ? prompt.size() : comma + 1;
        }
        n = (int) toks.size();
    } else {
        toks.resize(prompt.size() + 8);
        n = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), true, true);
        if (n < 0) return 1;
        toks.resize(n);
    }

    auto cp = llama_context_default_params();
    // one ubatch for the whole prompt, so every dumped tensor covers all tokens
    const uint32_t n_ctx = ((uint32_t) n + 255) / 256 * 256;
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ctx;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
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
        batch.logits[i] = n <= 256 || i == n - 1;
    }
    batch.n_tokens = n;
    if (mtp) llama_set_embeddings_nextn(ctx, true, false);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }

    FILE * f = fopen((st.dir + "/tokens.bin").c_str(), "wb");
    const uint32_t nt = n;
    fwrite("RXT1", 1, 4, f);
    fwrite(&nt, 4, 1, f);
    fwrite(toks.data(), sizeof(int32_t), n, f);
    fclose(f);

    // final logits as one more tensor
    const int n_out = n <= 256 ? n : 1;
    st.buf.assign(llama_get_logits(ctx), llama_get_logits(ctx) + (size_t) n_out * llama_vocab_n_tokens(vocab));
    f = fopen((st.dir + "/logits#0.bin").c_str(), "wb");
    const uint32_t nd = 4;
    const int64_t ne[4] = { llama_vocab_n_tokens(vocab), n_out, 1, 1 };
    fwrite("RXA1", 1, 4, f);
    fwrite(&nd, 4, 1, f);
    fwrite(ne, sizeof(int64_t), 4, f);
    fwrite(st.buf.data(), sizeof(float), st.buf.size(), f);
    fclose(f);

    if (mtp) {
        // MTP draft context, driven as common/speculative.cpp does: token k is paired with the
        // target's h_nextn of position k - 1, the first token with zeros.
        const int n_h = llama_model_n_embd_out(model);
        std::vector<float> h(llama_get_embeddings_nextn(ctx), llama_get_embeddings_nextn(ctx) + (size_t) n * n_h);
        write_tensor(st.dir + "/h_nextn#0.bin", h, n_h, n);
        std::vector<float> zeros(n_h, 0.0f);

        st.dir += "/mtp";
        mkdir(st.dir.c_str(), 0755);
        st.want = want_mtp;
        st.seen.clear();
        auto cpd = cp;
        cpd.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cpd.ctx_other = ctx;
        cpd.n_rs_seq = 0;
        llama_context * dft = llama_init_from_model(model, cpd);
        if (!dft) { fprintf(stderr, "MTP context failed\n"); return 1; }
        llama_batch_ext * b = llama_batch_ext_init(dft);
        for (int k = 0; k < n; k++) {
            const int32_t idx = llama_batch_ext_add_token(b, 0, toks[k]);
            const llama_pos pos = k;
            llama_batch_ext_set_pos(b, idx, &pos);
            const float * row = k == 0 ? zeros.data() : h.data() + (size_t) (k - 1) * n_h;
            llama_batch_ext_set_embd_state(b, idx, { row, 1, (size_t) n_h });
            llama_batch_ext_set_output_logits(b, idx, n <= 256 || k == n - 1);
        }
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "MTP decode failed\n"); return 1; }
        st.buf.assign(llama_get_logits(dft), llama_get_logits(dft) + (size_t) n_out * llama_vocab_n_tokens(vocab));
        write_tensor(st.dir + "/logits#0.bin", st.buf, llama_vocab_n_tokens(vocab), n_out);
        llama_batch_ext_free(b);
        llama_free(dft);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
