//! Model graphs (qwen4exp, ...) built from composable blocks.

pub mod config;
pub mod qwen4exp;

pub use config::{ConfigError, LayerKind, ModelConfig};

#[cfg(test)]
mod tests;
