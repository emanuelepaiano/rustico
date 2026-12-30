//! MoE router, expert placement, VRAM expert cache and CPU/GPU split.

pub mod cache;
pub mod nemochonk;
pub mod plan;
pub mod threshold;

pub use cache::{Admission, CachePolicy, CacheStats};
pub use plan::{
    PASS_BYTES_PER_ROW, PASS_MARGIN, Place, Plan, PlanError, PlanOptions, parse_budget, parse_size,
    pass_scratch, plan,
};
pub use threshold::prefill_gpu_threshold;
