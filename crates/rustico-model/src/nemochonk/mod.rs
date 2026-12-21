//! NemoChonk (`nemochonk`): GDP linear attention, sparse attention, latent-space MoE and a
//! three-stream wide residual. Plan: `docs/piano-nemochonk.md`.

mod config;

pub use config::{Ffn, Mixer, NcLayer, NemoChonkConfig};

#[cfg(test)]
mod tests;
