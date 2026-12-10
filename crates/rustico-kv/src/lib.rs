//! Paged KV cache, recurrent (DeltaNet) states, tiered prefix cache.
//!
//! [`disk`] is the L2 tier: one validated file per block.
//! [`prefix`] is the L1 (RAM) tier of the prefix cache: a hash chain over blocks of tokens with
//! LRU eviction under a byte budget. It knows nothing of the model: the payload of a block (its
//! KV rows) and the optional recurrent-state checkpoint are opaque values with a size.

pub mod disk;
pub mod engram_stats;
pub mod prefix;
