#!/usr/bin/env bash
# Dumps the activations used by crates/rustico-cpu/tests/golden_blocks.rs into $RUSTICO_ACT
# (default ~/.cache/rustico/act): p1 = 12-token prompt, p2 = ~2600-token prompt (first 9500
# characters of APP.md, long enough for the sparse-attention selection to drop blocks), p3 = short
# prompt with Engram EOS tokens (n-gram window reset). CPU only.
set -euo pipefail
cd "$(dirname "$0")"
[ -x act_dump ] || ./build.sh
M=${RUSTICO_MODELS:?set RUSTICO_MODELS}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
A=${RUSTICO_ACT:-$HOME/.cache/rustico/act}
QSA="hc_mixed-3 Qcur_full-3 Qcur_normed-3 Qcur-3 Kcur-3 Kcur_normed-3 Vcur-3 indexer_k_raw-3 indexer_pool_k_new-3
     indexer_k-3 indexer_q-3 indexer_score-3 indexer_top_k-3 kqv_out-3 attn_pregate-3 attn_output-3"
MOE=""
for l in 0 3; do
    MOE="$MOE ffn_moe_logits-$l ffn_moe_probs-$l ffn_moe_argsort-$l ffn_moe_weights_norm-$l ffn_moe_gate-$l ffn_moe_up-$l"
    MOE="$MOE ffn_moe_swiglu-$l ffn_moe_down-$l ffn_moe_weighted-$l ffn_moe_out-$l ffn_shexp_gated-$l"
done
MTP="mtp_tok_embd-40 mtp_hnorm-40 mtp_enorm-40 mtp_eh_proj-40 hc_norm-40 hc_gate-40 hc_mixed-40 hc_combine-40
     Qcur_full-40 Qcur-40 Kcur-40 Vcur-40 attn_pregate-40 attn_output-40 ffn_moe_argsort-40 ffn_out-40 h_nextn-40 result_norm"
LLAST=$(for l in $(seq 0 39); do printf "l_last-%d " $l; done)
PLE="ple_embd ple_gate-1 ple_gated_value-1 ple_conv_out-1 hc_norm-1"
mkdir -p "$A/p1" "$A/p2" "$A/p3"
CUDA_VISIBLE_DEVICES= ./act_dump "$M" "$A/p1" "La capitale d'Italia è Roma. The quick brown fox" \
    model.input_embed hc_init hc_norm-0 hc_gate-0 hc_mixed-0 \
    linear_attn_qkvz-0 beta_alpha-0 beta_sigmoid-0 a_softplus-0 gate-0 conv_output_raw-0 conv_output_silu-0 \
    q_conv_predelta-0 k_conv_predelta-0 v_conv_predelta-0 attn_output-0 new_state-0 final_output-0 linear_attn_out-0 \
    ffn_shexp-0 shared_expert_gate-0 ffn_shexp_gated-0 ffn_moe_out-0 ffn_out-0 $QSA \
    hc_inject-0 hc_combine-0 hc_norm-3 hc_gate-3 hc_inject-3 hc_combine-3 ffn_out-3 \
    $LLAST hc_norm hc_gate result_norm $PLE $MOE --mtp $MTP \
    2>&1 | grep -E "^(dump|skip)"
head -c 9500 ../../APP.md > "$A/p2/prompt.txt"
CUDA_VISIBLE_DEVICES= ./act_dump "$M" "$A/p2" "@$A/p2/prompt.txt" $QSA ple_embd ffn_moe_logits-3 ffn_moe_argsort-3 2>&1 | grep -E "^(dump|skip)"
CUDA_VISIBLE_DEVICES= ./act_dump "$M" "$A/p3" "Ciao<|endoftext|>mondo, come va? Bene<|endoftext|><|endoftext|>grazie" \
    l_last-0 $PLE 2>&1 | grep -E "^(dump|skip)"
