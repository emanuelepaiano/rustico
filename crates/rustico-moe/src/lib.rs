//! MoE router, expert placement, VRAM expert cache and CPU/GPU split.

pub mod plan;

pub use plan::{Place, Plan, PlanError, PlanOptions, parse_size, plan};
