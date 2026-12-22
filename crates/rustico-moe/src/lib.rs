//! MoE router, expert placement, VRAM expert cache and CPU/GPU split.

pub mod cache;
pub mod nemochonk;
pub mod plan;
pub mod threshold;

pub use cache::{Admission, CachePolicy, CacheStats};
pub use plan::{Place, Plan, PlanError, PlanOptions, parse_budget, parse_size, plan};
pub use threshold::prefill_gpu_threshold;
