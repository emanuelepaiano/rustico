// render_ref: renders a chat template with llama.cpp's Jinja engine (common/jinja), with no
// chat-format post-processing, to produce golden fixtures for rustico's chat template.
// Usage: render_ref <template.jinja> <cases.jsonl> <expected.jsonl>
// Each case is a JSON object of template variables (messages, tools, add_generation_prompt, ...);
// each output line is {"ok": "<rendered>"} or {"err": "<message>"}.
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"

#include "json.h"
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <sstream>

using json = nlohmann::ordered_json; // output only

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <template.jinja> <cases.jsonl> <expected.jsonl>\n";
        return 1;
    }
    std::stringstream ss;
    ss << std::ifstream(argv[1]).rdbuf();
    jinja::lexer lexer;
    auto lexed = lexer.tokenize(ss.str());
    jinja::program prog = jinja::parse_from_tokens(lexed);

    std::ifstream cases(argv[2]);
    std::ofstream out(argv[3]);
    std::string line;
    size_t n = 0, n_err = 0;
    while (std::getline(cases, line)) {
        common_json vars = common_json::parse(line);
        json res;
        try {
            jinja::context ctx(lexed.source);
            jinja::global_from_json(ctx, vars, 0u);
            ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(""));
            ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>("<|im_end|>"));
            jinja::runtime runtime(ctx);
            res["ok"] = jinja::runtime::gather_string_parts(runtime.execute(prog))->as_string().str();
        } catch (const std::exception & e) {
            res["err"] = e.what();
            n_err++;
        }
        out << res.dump() << '\n';
        n++;
    }
    std::cerr << n << " cases, " << n_err << " errors\n";
    return 0;
}
