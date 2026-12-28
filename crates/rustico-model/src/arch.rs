//! Unified model architecture taxonomy (`general.architecture`, M20 P4.0).
//!
//! Used by model loaders, memory planners, and `rustico inspect`/`config check` for static
//! zero-overhead dispatch without altering the hot path of any existing backend.

use rustico_gguf::GgufHeader;

/// Supported GGUF model architectures (`general.architecture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    /// Qwen4 hybrid MoE (DeltaNet + QSA + Engram + MTP).
    Qwen4Exp,
    /// Mistral 5 Nano / NemoChonk (GDP + latent MXFP4 MoE + MQA).
    NemoChonk,
    /// OpenBMB MiniCPM / MiniCPM4 / MiniCPM4.1 (dense GQA + μP scaling + LongRoPE).
    MiniCpm,
    /// Dense Llama family (Llama 2/3/3.2, TinyLlama, Mistral dense).
    Llama,
    /// Dense Qwen2 / Qwen2.5 (GQA + QKV bias + NeoX RoPE).
    Qwen2,
    /// Dense Qwen3 (GQA + QK-norm + NeoX RoPE).
    Qwen3,
    /// Qwen3 MoE / Qwen3-Next (GQA + QK-norm + softmax top-k MoE).
    Qwen3Moe,
    /// Qwen3.5 / Qwen3.6 MoE (3:1 Gated DeltaNet + gated GQA + MoE with gated shared expert).
    Qwen35Moe,
    /// DeepSeek-V2 / V3 / R1 & GLM-4.5-Air (MLA + decoupled RoPE + sigmoid MoE).
    DeepSeek2,
    /// Mixtral / GPT-OSS (GQA + sliding window + softmax top-k MoE).
    Mixtral,
    /// Liquid AI LFM2 / LFM2.5 dense (ShortConv + GQA hybrid).
    Lfm2,
    /// Liquid AI LFM2 / LFM2.5 MoE (ShortConv + GQA + MoE hybrid).
    Lfm2Moe,
    /// Thinking Machines Lab Inkling 2 (attention residuals + shortconv + rel-bias + SiTU MoE).
    Inkling2,
    /// Thinking Machines Lab Inkling 2 Looped (recurrent depth passes over core layers).
    Inkling2Loop,
}

impl Arch {
    /// Parses `general.architecture` from a GGUF string.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "qwen4exp" => Some(Self::Qwen4Exp),
            "nemochonk" => Some(Self::NemoChonk),
            "minicpm" => Some(Self::MiniCpm),
            "llama" => Some(Self::Llama),
            "qwen2" => Some(Self::Qwen2),
            "qwen3" => Some(Self::Qwen3),
            "qwen3moe" | "qwen3next" => Some(Self::Qwen3Moe),
            "qwen35moe" => Some(Self::Qwen35Moe),
            "deepseek2" => Some(Self::DeepSeek2),
            "mixtral" | "gpt-oss" => Some(Self::Mixtral),
            "lfm2" => Some(Self::Lfm2),
            "lfm2moe" => Some(Self::Lfm2Moe),
            "inkling2" => Some(Self::Inkling2),
            "inkling2_loop" => Some(Self::Inkling2Loop),
            _ => None,
        }
    }

    /// Reads `general.architecture` from a GGUF header.
    pub fn from_header(h: &GgufHeader) -> Option<Self> {
        h.architecture().and_then(Self::parse)
    }

    /// Canonical GGUF architecture prefix.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4Exp => "qwen4exp",
            Self::NemoChonk => "nemochonk",
            Self::MiniCpm => "minicpm",
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen35Moe => "qwen35moe",
            Self::DeepSeek2 => "deepseek2",
            Self::Mixtral => "mixtral",
            Self::Lfm2 => "lfm2",
            Self::Lfm2Moe => "lfm2moe",
            Self::Inkling2 => "inkling2",
            Self::Inkling2Loop => "inkling2_loop",
        }
    }

    /// Dense transformer architectures handled by the fast dense CPU engine (`P4.4`).
    pub fn is_dense(self) -> bool {
        matches!(
            self,
            Self::MiniCpm | Self::Llama | Self::Qwen2 | Self::Qwen3
        )
    }

    /// General MoE architectures handled by the M20 P4.1–P4.3 MoE engine.
    pub fn is_general_moe(self) -> bool {
        matches!(self, Self::Qwen3Moe | Self::DeepSeek2 | Self::Mixtral)
    }

    /// Qwen3.5 / Qwen3.6 hybrid DeltaNet + GQA MoE architecture.
    pub fn is_qwen35moe(self) -> bool {
        matches!(self, Self::Qwen35Moe)
    }

    /// Liquid AI LFM2 / LFM2.5 hybrid ShortConv + GQA architectures.
    pub fn is_lfm2(self) -> bool {
        matches!(self, Self::Lfm2 | Self::Lfm2Moe)
    }

    /// Thinking Machines Lab Inkling 2 / Inkling 2 Loop architectures.
    pub fn is_inkling2(self) -> bool {
        matches!(self, Self::Inkling2 | Self::Inkling2Loop)
    }

    /// Any architecture handled by the universal GPU/CPU `<B: Backend>` engine.
    pub fn is_universal(self) -> bool {
        !matches!(self, Self::Qwen4Exp | Self::NemoChonk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_supported_architecture() {
        for (name, want) in [
            ("qwen4exp", Arch::Qwen4Exp),
            ("nemochonk", Arch::NemoChonk),
            ("minicpm", Arch::MiniCpm),
            ("llama", Arch::Llama),
            ("qwen2", Arch::Qwen2),
            ("qwen3", Arch::Qwen3),
            ("qwen3moe", Arch::Qwen3Moe),
            ("qwen3next", Arch::Qwen3Moe),
            ("qwen35moe", Arch::Qwen35Moe),
            ("deepseek2", Arch::DeepSeek2),
            ("mixtral", Arch::Mixtral),
            ("gpt-oss", Arch::Mixtral),
            ("lfm2", Arch::Lfm2),
            ("lfm2moe", Arch::Lfm2Moe),
            ("inkling2", Arch::Inkling2),
            ("inkling2_loop", Arch::Inkling2Loop),
        ] {
            assert_eq!(Arch::parse(name), Some(want));
        }
        assert_eq!(Arch::parse("unknown_arch"), None);
        assert!(Arch::Qwen2.is_dense());
        assert!(Arch::Qwen3.is_dense());
        assert!(Arch::Qwen3Moe.is_general_moe());
        assert!(Arch::DeepSeek2.is_general_moe());
        assert!(Arch::Mixtral.is_general_moe());
        assert!(Arch::Lfm2.is_lfm2());
        assert!(Arch::Lfm2Moe.is_lfm2());
        assert!(Arch::Inkling2.is_inkling2());
        assert!(Arch::Inkling2Loop.is_inkling2());
        assert!(Arch::Lfm2.is_universal());
        assert!(!Arch::Qwen4Exp.is_universal());
        assert!(!Arch::NemoChonk.is_universal());
    }
}
