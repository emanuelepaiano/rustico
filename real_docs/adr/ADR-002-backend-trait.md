# ADR-002 — `Backend` trait: common weight views, block-level ops, graph in `rustico-model`

*[Italiano](ADR-002-backend-trait.it.md) · English*

- Status: accepted (2026-12-09), to be revisited once the CUDA backend (M3) and the hybrid (M4) exist
- References: APP.md §4.1–4.2, MILESTONES M3, ADR-001

## Context

In M2 the model exists only as a CPU reference (`rustico_cpu::reference`): weight structures,
tensor names, shape checks and computation live together, per block. M3 introduces the
`Backend` trait and a production graph in `rustico-model` that must run identically on CPU and on CUDA (and in
M4 on both together: cold experts on the CPU, the rest on the GPU).

Three things must be separated, each in a single place:
1. **where the weights are** (GGUF names, shapes, checks): knowledge of the architecture;
2. **how a block is computed**: different per backend (f32 reference, AVX2 kernels, fused CUDA kernels);
3. **in what order the blocks are composed** (the graph): the same for all backends.

## Decision

1. **`rustico-backend` defines the block contracts**, with no computation:
   - `QTensor<'m>`: a view of a GGUF tensor (type, shape, bytes taken from the mmap, zero-copy);
   - `blocks`: the dimensions of every block (`HcDims`, `DeltaNetDims`, `QsaDims` with `Rope`,
     `MoeDims`, `EngramParams`, `MtpDims`) and the **weight views** per block (`HcMixViews`,
     `DeltaNetViews`, `QsaViews`, `MoeViews`, `EngramViews`, `MtpViews`), made of `QTensor`s;
   - the `Backend` trait: activation buffers, per-sequence states and
     **block-level ops** (`hc_mix`, `hc_combine`, `delta_net`, `sparse_attention`, `moe_ffn`,
     `engram`, plus `embed`, `rms_norm`, `matmul`), with batches of `n` tokens. Each backend
     "prepares" the views in its own format (`prepare_*`: dequantizes small vectors, loads into
     VRAM, reorders if needed) with associated types; the ops receive the prepared weights.
2. **`rustico-model` knows where the weights are**: `qwen4exp::load_*` builds the views by name from the
   `GgufModel` and checks the shapes against `ModelConfig`; `Dims::from_config` derives the dimensions.
   Later, the generic production graph over `B: Backend` will live there.
3. **The CPU reference uses the same views and dimensions** (`from_views` in place of `from_model`):
   names and shapes are no longer duplicated, and the CPU backend (next sub-item) will be the reference
   itself behind the trait, so it is comparable bit for bit with the M2 graph.
4. Weights with a lifetime `'m` (borrowed from the `GgufModel` mmap): generic associated types
   (`type Weight<'m>`), no `unsafe` or `Arc` to keep the mmap alive.
5. Streams, events and pinned memory from APP.md §4.2 enter the trait with the CUDA backend, when
   there is a real use to design them from.

## Consequences

- Block-level ops leave the CUDA backend free to fuse (MILESTONES M3:
  "fused hyper-connection + RMSNorm + residual kernels") without changing the graph.
- A new architecture adds views and ops in `rustico-backend`: acceptable, since the ops are specific anyway
  (DeltaNet, sparse attention).
- `rustico-cpu` and `rustico-model` depend on `rustico-backend`; `rustico-cpu` already depends on
  `rustico-model` (D-016) for the loaders: no cycle, because `rustico-model` does not depend on
  `rustico-cpu`.

## Rejected alternatives

- **Elementary ops** (matmul, norm, rope, softmax…) composed in the graph: hundreds of kernel launches
  per token on the GPU and no fusion; contradicts APP.md §4.2 ("layer-friendly ops").
- **The backend loads weights by name**: would duplicate the GGUF names in every backend.
- **Weight structures generic over `W`, filled with backend tensors**: forces every backend to
  expose a uniform tensor type and moves preparation (vector dequantization, upload) into the graph.

## Implementation notes (2026-12-09)

- Trait ops: `embed`, `matmul`, `rms_norm`, `hc_init`, `hc_mix` (with optional `inject`),
  `hc_combine`, `delta_net`, `sparse_attention`, `moe_ffn`, `engram`; `n × width` buffers,
  token after token; stateful ops advance the sequence by `n` consecutive positions.
- `CpuBackend` (`rustico_cpu::CpuBackend`) delegates to the reference token by token: it is the
  correctness baseline, not the fast CPU backend (which arrives with MoE offload in M4).
- The graph (`rustico_model::qwen4exp::Model<'m, B>`) owns the backend and the prepared weights;
  `State<B>` is a sequence, `Workspace<B>` the buffers for batches of up to `max_batch` tokens.
  `forward(state, workspace, tokens, Logits::{None, Last, All}, out)`: for `Last` the last row of the
  residual goes through `copy_rows` (an op added to the trait) so that the final mixer and `output` run on a
  single token.
