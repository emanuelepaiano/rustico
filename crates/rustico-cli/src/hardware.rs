//! Hardware profiles for `rustico serve --hardware …`: starting values for the flags that depend
//! on the machine (VRAM and RAM budgets, context, K/V cache type and place, prefix cache).
//!
//! `auto` (the default) picks a tier from the device's VRAM; `max` keeps that tier but pushes
//! every resource further (no budget, longer context, more sequences, bigger caches). Flags the
//! user typed, and flags `--profile` (the usage) already set, are never overridden. The values
//! are reasoned starting points, not the output of a tuning run: only the `laptop` tier comes
//! from measurements on the reference machine (`docs/bench/`).

use std::path::Path;

use crate::profile::Change;

const GIB: u64 = 1 << 30;

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Hardware {
    /// Pick the tier from the device's VRAM.
    #[default]
    Auto,
    /// VRAM up to 8 GiB: the experts live in RAM, the GPU is their cache.
    Laptop,
    /// 8 to 16 GiB: the model fits almost entirely in VRAM.
    Desktop,
    /// 16 GiB and more: model and K/V cache fit in VRAM.
    Workstation,
    /// The detected tier with no budget limits, long context, several sequences, big caches.
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Laptop,
    Desktop,
    Workstation,
}

impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Laptop => "laptop",
            Self::Desktop => "desktop",
            Self::Workstation => "workstation",
        }
    }

    /// Tier of a device with `vram` bytes; `None` (VRAM unknown) is the middle tier.
    pub fn of_vram(vram: Option<u64>) -> Self {
        match vram {
            Some(v) if v <= 8 * GIB + (GIB / 2) => Self::Laptop,
            Some(v) if v < 16 * GIB => Self::Desktop,
            Some(_) => Self::Workstation,
            None => Self::Desktop,
        }
    }
}

/// What a tier sets (before the RAM caps).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preset {
    pub ctx: usize,
    pub parallel: usize,
    pub cache_k: &'static str,
    pub cache_v: &'static str,
    pub kv_offload: &'static str,
    /// Prefix cache in RAM, GiB.
    pub prefix_gib: f64,
}

pub fn preset(t: Tier, max: bool) -> Preset {
    let kv_offload = if t == Tier::Workstation {
        "vram"
    } else {
        "auto"
    };
    let (cache_k, cache_v) = match t {
        Tier::Laptop => ("q8_0", "q4_0"),
        _ => ("q8_0", "q8_0"),
    };
    let (ctx, parallel, prefix_gib) = match (t, max) {
        (Tier::Laptop, false) => (32768, 1, 1.0),
        (Tier::Desktop, false) => (65536, 1, 2.0),
        (Tier::Workstation, false) => (131072, 1, 4.0),
        (Tier::Laptop, true) => (65536, 2, 8.0),
        (Tier::Desktop, true) => (131072, 2, 12.0),
        (Tier::Workstation, true) => (262144, 4, 16.0),
    };
    Preset {
        ctx,
        parallel,
        cache_k,
        cache_v,
        kv_offload,
        prefix_gib,
    }
}

/// Share of the available RAM the plan may keep resident (normal tiers).
const RAM_BUDGET_SHARE: f64 = 0.90;
/// Biggest share of the available RAM the prefix cache may take (normal tiers / `max`).
const PREFIX_SHARE: f64 = 0.125;
const PREFIX_SHARE_MAX: f64 = 0.25;

/// The flags `hw` sets for a device of `vram` bytes, skipping those for which `user_set(flag)`
/// is true. Returns the tier used with them.
pub fn plan(
    hw: Hardware,
    vram: Option<u64>,
    user_set: &dyn Fn(&str) -> bool,
    mem_available: u64,
    cache_dir: &Path,
) -> (Tier, Vec<Change>) {
    let tier = match hw {
        Hardware::Laptop => Tier::Laptop,
        Hardware::Desktop => Tier::Desktop,
        Hardware::Workstation => Tier::Workstation,
        Hardware::Auto | Hardware::Max => Tier::of_vram(vram),
    };
    let max = hw == Hardware::Max;
    let s = preset(tier, max);
    let share = if max { PREFIX_SHARE_MAX } else { PREFIX_SHARE };
    let cap_gib = mem_available as f64 * share / GIB as f64;
    let ram_gib = s.prefix_gib.min(cap_gib);
    // Below 256 MiB a prefix block (~63 MB of recurrent states plus KV rows) is not worth it.
    let prefix = if ram_gib < 0.25 {
        "0".to_string()
    } else {
        format!("{}M", (ram_gib * 1024.0) as u64)
    };
    let mut out = Vec::new();
    let mut set = |flag: &'static str, value: String| {
        if !user_set(flag) {
            out.push(Change { flag, value });
        }
    };
    if max {
        set("vram-budget", "auto".into());
        set("ram-budget", "auto".into());
        set("max-queue", "256".into());
    } else {
        set(
            "ram-budget",
            format!(
                "{}M",
                (mem_available as f64 * RAM_BUDGET_SHARE / (1 << 20) as f64) as u64
            ),
        );
    }
    set("ctx", s.ctx.to_string());
    set("parallel", s.parallel.to_string());
    set("cache-type-k", s.cache_k.into());
    set("cache-type-v", s.cache_v.into());
    set("kv-offload", s.kv_offload.into());
    set("prefix-cache-ram", prefix.clone());
    if max {
        // The disk tier needs the RAM tier.
        if prefix != "0" {
            set("kv-disk-cache", cache_dir.join("kv").display().to_string());
        }
        set(
            "expert-stats",
            cache_dir.join("experts.bin").display().to_string(),
        );
    }
    (tier, out)
}

/// Which device the model runs on, as the command line says.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub cpu: bool,
    pub vulkan: Option<usize>,
    pub sycl: Option<usize>,
}

/// Plans `hw` for the device of `t`, skipping the flags typed on the command line (`m`) and those
/// in `done`; prints the tier and returns the flags to set.
pub fn changes_for(
    hw: Hardware,
    t: Target,
    m: &clap::ArgMatches,
    done: &[&'static str],
    dir: &Path,
) -> Vec<Change> {
    let typed = |f: &str| {
        done.contains(&f)
            || m.value_source(&f.replace('-', "_"))
                .is_some_and(|s| s == clap::parser::ValueSource::CommandLine)
    };
    let vram = crate::gpu::device_memory(t.cpu, t.vulkan, t.sycl).map(|(total, _)| total);
    let (tier, changes) = plan(hw, vram, &typed, crate::profile::mem_available(), dir);
    let how = match (hw, vram) {
        (Hardware::Auto | Hardware::Max, Some(v)) => {
            format!("detected from {:.1} GiB of VRAM", v as f64 / GIB as f64)
        }
        (Hardware::Auto | Hardware::Max, None) => "VRAM unknown, middle tier".to_string(),
        _ => "as requested".to_string(),
    };
    let mode = if hw == Hardware::Max { " (max)" } else { "" };
    eprintln!("hardware {}{mode}: {how}", tier.name());
    changes
}

/// The table printed by `rustico profiles`.
pub fn table() -> String {
    let mut o = String::from(
        "hardware     VRAM      ctx     seq  K/V cache    K/V place  prefix RAM  (max: ctx/seq/prefix)\n",
    );
    for (t, vram) in [
        (Tier::Laptop, "≤ 8 GiB"),
        (Tier::Desktop, "8–16 GiB"),
        (Tier::Workstation, "≥ 16 GiB"),
    ] {
        let (n, m) = (preset(t, false), preset(t, true));
        o += &format!(
            "{:<12} {:<9} {:<7} {:<4} {:<12} {:<10} {:<11} {}/{}/{}G\n",
            t.name(),
            vram,
            n.ctx,
            n.parallel,
            format!("{}/{}", n.cache_k, n.cache_v),
            n.kv_offload,
            format!("{}G", n.prefix_gib),
            m.ctx,
            m.parallel,
            m.prefix_gib
        );
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn val<'a>(c: &'a [Change], f: &str) -> Option<&'a str> {
        c.iter().find(|c| c.flag == f).map(|c| c.value.as_str())
    }

    fn run(hw: Hardware, vram: Option<u64>, user: &[&str], mem: u64) -> (Tier, Vec<Change>) {
        plan(hw, vram, &|f| user.contains(&f), mem, Path::new("/c"))
    }

    #[test]
    fn the_tier_follows_the_vram() {
        assert_eq!(Tier::of_vram(Some(6 * GIB)), Tier::Laptop);
        assert_eq!(Tier::of_vram(Some(12 * GIB)), Tier::Desktop);
        assert_eq!(Tier::of_vram(Some(24 * GIB)), Tier::Workstation);
        assert_eq!(Tier::of_vram(None), Tier::Desktop);
    }

    #[test]
    fn auto_on_the_reference_laptop() {
        let (t, c) = run(Hardware::Auto, Some(6 * GIB), &[], 32 * GIB);
        assert_eq!(t, Tier::Laptop);
        assert_eq!(val(&c, "ctx"), Some("32768"));
        assert_eq!(val(&c, "cache-type-v"), Some("q4_0"));
        assert_eq!(val(&c, "kv-offload"), Some("auto"));
        assert_eq!(val(&c, "ram-budget"), Some("29491M"));
        // 1/8 of 32 GiB is 4 GiB, so the 1 GiB preset stands
        assert_eq!(val(&c, "prefix-cache-ram"), Some("1024M"));
        assert_eq!(val(&c, "kv-disk-cache"), None);
    }

    #[test]
    fn an_explicit_tier_ignores_the_device() {
        let (t, c) = run(Hardware::Workstation, Some(6 * GIB), &[], 64 * GIB);
        assert_eq!(t, Tier::Workstation);
        assert_eq!(val(&c, "ctx"), Some("131072"));
        assert_eq!(val(&c, "kv-offload"), Some("vram"));
    }

    #[test]
    fn max_removes_the_budgets_and_grows_everything() {
        let (t, c) = run(Hardware::Max, Some(24 * GIB), &[], 64 * GIB);
        assert_eq!(t, Tier::Workstation);
        assert_eq!(val(&c, "vram-budget"), Some("auto"));
        assert_eq!(val(&c, "ram-budget"), Some("auto"));
        assert_eq!(val(&c, "ctx"), Some("262144"));
        assert_eq!(val(&c, "parallel"), Some("4"));
        assert_eq!(val(&c, "prefix-cache-ram"), Some("16384M"));
        assert_eq!(val(&c, "kv-disk-cache"), Some("/c/kv"));
        assert_eq!(val(&c, "expert-stats"), Some("/c/experts.bin"));
        let (n, _) = (preset(t, false), ());
        assert!(preset(t, true).ctx > n.ctx);
    }

    #[test]
    fn flags_typed_by_the_user_are_never_overridden() {
        let (_, c) = run(
            Hardware::Max,
            Some(6 * GIB),
            &["ctx", "ram-budget"],
            32 * GIB,
        );
        assert_eq!(val(&c, "ctx"), None);
        assert_eq!(val(&c, "ram-budget"), None);
        assert!(val(&c, "parallel").is_some());
    }

    #[test]
    fn the_prefix_cache_is_capped_by_the_available_ram() {
        let (_, c) = run(Hardware::Max, Some(24 * GIB), &[], 16 * GIB);
        assert_eq!(val(&c, "prefix-cache-ram"), Some("4096M"));
        let (_, c) = run(Hardware::Max, Some(24 * GIB), &[], GIB / 2);
        assert_eq!(val(&c, "prefix-cache-ram"), Some("0"));
        assert_eq!(val(&c, "kv-disk-cache"), None);
    }

    #[test]
    fn every_tier_leaves_room_per_sequence() {
        for t in [Tier::Laptop, Tier::Desktop, Tier::Workstation] {
            for max in [false, true] {
                let s = preset(t, max);
                assert!(s.ctx / s.parallel >= 16384, "{} {max}", t.name());
            }
        }
        assert!(table().contains("workstation"));
    }
}
