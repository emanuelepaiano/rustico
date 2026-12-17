//! The DFlash 2 block drafter for `run` and `serve` (`--spec dflash2 --drafter <gguf>`).

use std::path::Path;

use anyhow::{Context, Result};
use rustico_cpu::reference::dflash::DFlash;
use rustico_engine::scheduler::SchedulerStats;
use rustico_gguf::GgufModel;
use rustico_model::qwen4exp::Dims;

/// Opens the drafter's GGUF (arch `dflash2`, from `rustico convert-dflash`).
pub fn open(path: &Path) -> Result<GgufModel> {
    GgufModel::open(path).with_context(|| format!("drafter {}", path.display()))
}

/// The drafter's weights (CPU f32 reference), checked against the target's dimensions.
pub fn build<'a>(m: &'a GgufModel, dims: &Dims) -> Result<DFlash<'a>> {
    let v = rustico_model::dflash::load(m).context("drafter")?;
    let c = &v.config;
    c.check_target(dims.n_embd, dims.n_vocab, dims.layers.len())
        .map_err(anyhow::Error::msg)?;
    eprintln!(
        "drafter: DFlash 2, {} layers, block {}, features of target layers {:?}, window {}{}",
        c.layers,
        c.block,
        c.target_layers,
        c.window,
        if c.causal { ", causal" } else { "" }
    );
    DFlash::new(&v).map_err(|e| anyhow::anyhow!("drafter: {e}"))
}

/// The speculation counters of a run, on stderr.
pub fn report(s: &SchedulerStats) {
    if s.spec_verifies == 0 {
        return;
    }
    eprintln!(
        "speculation: {} verification passes, {} tokens drafted, {} accepted ({:.1}%), \
         {:.2} tokens per pass (accepted + 1), {} rollbacks",
        s.spec_verifies,
        s.spec_drafted,
        s.spec_accepted,
        100.0 * s.spec_accepted as f64 / s.spec_drafted.max(1) as f64,
        (s.spec_accepted + s.spec_verifies) as f64 / s.spec_verifies as f64,
        s.spec_rollbacks
    );
    let kept = &s.spec_kept;
    let total: u64 = kept.iter().sum();
    let by_pos: Vec<String> = (1..kept.len())
        .take_while(|&d| kept[d..].iter().any(|&n| n > 0))
        .map(|d| {
            format!(
                "{:.0}%",
                100.0 * kept[d..].iter().sum::<u64>() as f64 / total.max(1) as f64
            )
        })
        .collect();
    eprintln!(
        "kept at draft position 1, 2, …: {} (passes by tokens kept: {:?})",
        by_pos.join(" / "),
        &kept[..by_pos.len() + 1]
    );
    eprintln!(
        "speculation time: {:.2} s drafting ({:.1} ms per pass), {:.2} s verifying ({:.1} ms per \
         pass), {:.2} s rolling back",
        s.spec_draft_time.as_secs_f64(),
        1e3 * s.spec_draft_time.as_secs_f64() / s.spec_verifies as f64,
        s.spec_verify_time.as_secs_f64(),
        1e3 * s.spec_verify_time.as_secs_f64() / s.spec_verifies as f64,
        s.spec_rollback_time.as_secs_f64(),
    );
}
