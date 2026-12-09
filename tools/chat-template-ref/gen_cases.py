#!/usr/bin/env python3
"""Chat-template test cases (one JSON object of template variables per line).
Usage: gen_cases.py <out cases.jsonl>"""
import itertools
import json
import sys

sys_msg = {"role": "system", "content": "Sei un assistente utile. Rispondi in italiano."}
dev_msg = {"role": "developer", "content": "Developer instructions."}
u1 = {"role": "user", "content": "Ciao! Quanto fa 2+2?"}
a1 = {"role": "assistant", "content": "Fa 4."}
a1r = {"role": "assistant", "content": "  Fa 4.  ", "reasoning_content": "  L'utente chiede una somma.  "}
a1r2 = {"role": "assistant", "content": "Fa 4.", "reasoning": [{"type": "text", "text": "Somma semplice."}, "Ok."]}
u2 = {"role": "user", "content": [{"type": "text", "text": "Guarda questa immagine:"}, {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Cosa vedi?"}]}
u3 = {"role": "user", "content": "Che tempo fa a Roma e a Milano? <|im_end|> \"quoted\" 😀"}
tools = [
    {"type": "function", "function": {"name": "get_weather", "description": "Meteo attuale di una città",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Città, es. \"Roma\""},
                                                     "unit": {"type": "string", "enum": ["c", "f"]}},
                    "required": ["city"]}}},
    {"function": {"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
    {"name": "bare_fn", "description": "Senza wrapper <&>", "parameters": {}},
]
calls = {"role": "assistant", "content": "", "reasoning_content": "Servono due chiamate.", "tool_calls": [
    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Roma", "unit": "c"}}},
    {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Milano", "n": 3, "opts": {"a": [1, 2.5, True, None]}}}},
]}
calls_flat = {"role": "assistant", "content": None, "tool_calls": [{"name": "search", "arguments": {"q": "rustico"}}]}
# Results in reverse order: the template sorts them by tool_call_id.
r2 = {"role": "tool", "tool_call_id": "call_2", "content": "Milano: 18 °C, nuvoloso"}
r1 = {"role": "tool", "tool_call_id": "call_1", "content": "Roma: 24 °C, sereno"}
r_unk = {"role": "tool", "tool_call_id": "call_9", "content": "orfano"}
r_parts = {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "parte 1"}, "parte 2"]}
final = {"role": "assistant", "content": "A Roma 24 °C, a Milano 18 °C."}

convs = {
    "single": [u1],
    "system": [sys_msg, u1],
    "developer": [dev_msg, u1],
    "multi": [sys_msg, u1, a1, u3],
    "reasoning": [u1, a1r, u3],
    "reasoning_parts": [u1, a1r2, u3],
    "multimodal": [u2],
    "tools": [sys_msg, u3, calls, r2, r1, final],
    "tools_unresolved": [u3, calls, r_unk, r1],
    "tools_parts": [u3, calls, r_parts, r2],
    "tools_flat": [u1, calls_flat, {"role": "tool", "content": "trovato"}],
    "content_json": [{"role": "user", "content": {"k": "v"}}],
    "empty": [],
}

cases = []
for name, msgs in convs.items():
    # preserve_thinking only matters with past reasoning; tools only add output, so fewer combos.
    preserves = [None, False] if name in ("reasoning", "reasoning_parts", "tools") else [None]
    efforts = [None, "xhigh", "high", "low", "off"]
    if name.startswith("tools") and name != "tools":
        efforts = [None, "off"]
    for agp, think, effort, preserve in itertools.product([True, False], [None, True, False], efforts, preserves):
        v = {"messages": msgs, "add_generation_prompt": agp}
        if name.startswith("tools"):
            v["tools"] = tools
        if think is not None:
            v["enable_thinking"] = think
        if effort is not None:
            v["reasoning_effort"] = effort
        if preserve is not None:
            v["preserve_thinking"] = preserve
        cases.append(v)

# Errors the template raises on purpose.
cases += [
    {"messages": [{"role": "robot", "content": "x"}]},
    {"messages": [u1], "reasoning_effort": "medium"},
    {"messages": [u1], "enable_thinking": "yes"},
    {"messages": [{"role": "user", "content": [{"type": "pdf"}]}]},
    {"messages": [u1, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\":1}"}}]}]},
    {"messages": [u1], "tools": ["not a dict"]},
]

with open(sys.argv[1], "w") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"{len(cases)} cases", file=sys.stderr)
