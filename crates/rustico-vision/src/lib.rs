//! Vision input of Qwen4 (M15): the `mmproj` GGUF (hyper-parameters, tensors) and the image
//! preprocessing. The encoder itself comes after.
//!
//! The preprocessing is a port of llama.cpp's `tools/mtmd` for the `qwen3vl_merger` projector
//! (`mtmd-image.cpp`, MIT): smart-resize to a multiple of `patch · merge`, Pillow-compatible
//! bicubic resampling in 8-bit fixed point, then `(x / 255 − mean) / std`, planar `CHW`.

mod config;
mod encoder;
mod preprocess;
mod synthetic;

pub use config::{ConfigError, VisionConfig};
pub use encoder::{
    EncoderError, InputPrep, TowerInput, VisionEncoder, interpolated_positions, rope_table,
    token_coords,
};
pub use preprocess::{
    PreprocessError, PreprocessedImage, Preprocessor, Rgb8, decode, resize_bicubic,
};
pub use synthetic::synthetic;
