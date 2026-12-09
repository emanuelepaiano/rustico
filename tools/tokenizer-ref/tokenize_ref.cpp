// tokenize_ref: tokenizes a corpus with llama.cpp to produce golden fixtures for rustico-tokenizer.
// Usage: tokenize_ref <model.gguf> <corpus.bin> <expected.txt> <attrs.txt>
// corpus.bin: repeated [u32 length][utf-8 bytes]. expected.txt: one line per record,
// "<ids parse_special=false>\t<ids parse_special=true>" (space separated, add_special=false).
// attrs.txt: "<id> <llama_token_attr>" for every token whose attributes are not plain NORMAL.
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static std::string ids(const llama_vocab * v, const std::string & s, bool special) {
    std::vector<llama_token> t(s.size() + 8);
    int n = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, special);
    if (n < 0) {
        t.resize(-n);
        n = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, special);
    }
    std::string out;
    for (int i = 0; i < n; i++) {
        if (i) out += ' ';
        out += std::to_string(t[i]);
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <model.gguf> <corpus.bin> <expected.txt> <attrs.txt>\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3]);
    size_t n = 0;
    uint32_t len;
    while (in.read((char *) &len, 4)) {
        std::string s(len, '\0');
        in.read(s.data(), len);
        out << ids(vocab, s, false) << '\t' << ids(vocab, s, true) << '\n';
        n++;
    }
    std::ofstream at(argv[4]);
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        const int a = llama_vocab_get_attr(vocab, i);
        if (a != LLAMA_TOKEN_ATTR_NORMAL) at << i << ' ' << a << '\n';
    }
    fprintf(stderr, "%zu records\n", n);
    llama_model_free(model);
    return 0;
}
