//! Usage profiles for `rustico serve --profile …`: starting points for the flags that depend on
//! what the server is used for (context length, parallel sequences, prefix caches).
//!
//! A profile never overrides a flag the user typed. The values are reasoned starting points from
//! the reference machine's measurements (`docs/bench/`), not the output of a tuning run; the
//! RAM caches are capped by the memory the machine has available.

use std::path::{Path, PathBuf};

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// Short prompts, growing history, low latency.
    Chat,
    /// Long contexts (files of a repository) and repeated prefixes.
    Coding,
    /// A fixed long system prompt with tool definitions, many sequential calls, some in parallel.
    Agent,
    /// Many independent requests: total throughput.
    Batch,
}

pub const ALL: [Profile; 4] = [
    Profile::Chat,
    Profile::Coding,
    Profile::Agent,
    Profile::Batch,
];

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Coding => "coding",
            Self::Agent => "agent",
            Self::Batch => "batch",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Self::Chat => "short prompts, history that grows, first-token latency",
            Self::Coding => "long contexts, repeated prefixes (repository files)",
            Self::Agent => "fixed long system prompt + tools, many calls, some in parallel",
            Self::Batch => "many independent requests, total throughput",
        }
    }
}

/// The values of a profile (before the RAM cap).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preset {
    pub ctx: usize,
    pub parallel: usize,
    /// Prefix cache in RAM (L1), GiB.
    pub prefix_ram_gib: f64,
    /// Write the prefix cache through to disk (survives restarts).
    pub disk_cache: bool,
    pub max_queue: usize,
}

pub fn preset(p: Profile) -> Preset {
    match p {
        Profile::Chat => Preset {
            ctx: 16384,
            parallel: 1,
            prefix_ram_gib: 1.0,
            disk_cache: false,
            max_queue: 64,
        },
        Profile::Coding => Preset {
            ctx: 32768,
            parallel: 1,
            prefix_ram_gib: 4.0,
            disk_cache: true,
            max_queue: 64,
        },
        Profile::Agent => Preset {
            ctx: 32768,
            parallel: 2,
            prefix_ram_gib: 4.0,
            disk_cache: true,
            max_queue: 128,
        },
        Profile::Batch => Preset {
            ctx: 16384,
            parallel: 4,
            prefix_ram_gib: 1.0,
            disk_cache: false,
            max_queue: 256,
        },
    }
}

/// One flag the profile sets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub flag: &'static str,
    pub value: String,
}

/// Biggest share of the available RAM the prefix cache may take.
const RAM_SHARE: f64 = 0.125;

/// The flags `p` sets, skipping those for which `user_set(flag)` is true. `mem_available` is in
/// bytes; `cache_dir` is where the disk tier and the expert statistics live.
pub fn plan(
    p: Profile,
    user_set: &dyn Fn(&str) -> bool,
    mem_available: u64,
    cache_dir: &Path,
) -> Vec<Change> {
    let s = preset(p);
    let cap_gib = mem_available as f64 * RAM_SHARE / (1u64 << 30) as f64;
    let ram_gib = s.prefix_ram_gib.min(cap_gib);
    // Below 256 MiB a prefix block (~63 MB of recurrent states plus KV rows) is not worth it.
    let ram = if ram_gib < 0.25 {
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
    set("ctx", s.ctx.to_string());
    set("parallel", s.parallel.to_string());
    set("prefix-cache-ram", ram.clone());
    set("max-queue", s.max_queue.to_string());
    // The disk tier needs the RAM tier.
    if s.disk_cache && ram != "0" {
        set("kv-disk-cache", cache_dir.join("kv").display().to_string());
    }
    set(
        "expert-stats",
        cache_dir.join("experts.bin").display().to_string(),
    );
    out
}

/// `$RUSTICO_CACHE`, else `$XDG_CACHE_HOME/rustico`, else `~/.cache/rustico`.
pub fn cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("RUSTICO_CACHE") {
        return d.into();
    }
    if let Some(d) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(d).join("rustico");
    }
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join(".cache/rustico")
}

/// `MemAvailable` from /proc/meminfo, in bytes (8 GiB if it cannot be read).
pub fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("MemAvailable:"))
                .and_then(|r| r.split_whitespace().next()?.parse::<u64>().ok())
        })
        .map_or(8 << 30, |kb| kb << 10)
}

/// The table printed by `rustico profiles`.
pub fn table() -> String {
    let mut o = String::from("profile  ctx    parallel  prefix RAM  disk tier  use\n");
    for p in ALL {
        let s = preset(p);
        o += &format!(
            "{:<8} {:<6} {:<9} {:<11} {:<10} {}\n",
            p.name(),
            s.ctx,
            s.parallel,
            format!("{}G", s.prefix_ram_gib),
            if s.disk_cache { "yes" } else { "no" },
            p.about()
        );
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn flags(c: &[Change]) -> Vec<&str> {
        c.iter().map(|c| c.flag).collect()
    }

    fn val<'a>(c: &'a [Change], f: &str) -> Option<&'a str> {
        c.iter().find(|c| c.flag == f).map(|c| c.value.as_str())
    }

    #[test]
    fn coding_wants_long_contexts_and_big_persistent_prefix_caches() {
        let c = plan(Profile::Coding, &|_| false, 32 * GIB, Path::new("/c"));
        assert_eq!(val(&c, "ctx"), Some("32768"));
        assert_eq!(val(&c, "parallel"), Some("1"));
        assert_eq!(val(&c, "prefix-cache-ram"), Some("4096M"));
        assert_eq!(val(&c, "kv-disk-cache"), Some("/c/kv"));
        assert_eq!(val(&c, "expert-stats"), Some("/c/experts.bin"));
    }

    #[test]
    fn chat_has_no_disk_tier_and_agents_run_two_sequences() {
        let chat = plan(Profile::Chat, &|_| false, 32 * GIB, Path::new("/c"));
        assert_eq!(val(&chat, "kv-disk-cache"), None);
        assert_eq!(val(&chat, "ctx"), Some("16384"));
        let agent = plan(Profile::Agent, &|_| false, 32 * GIB, Path::new("/c"));
        assert_eq!(val(&agent, "parallel"), Some("2"));
        assert_eq!(val(&agent, "kv-disk-cache"), Some("/c/kv"));
    }

    #[test]
    fn flags_typed_by_the_user_are_never_overridden() {
        let c = plan(
            Profile::Coding,
            &|f| f == "ctx" || f == "kv-disk-cache",
            32 * GIB,
            Path::new("/c"),
        );
        assert!(!flags(&c).contains(&"ctx") && !flags(&c).contains(&"kv-disk-cache"));
        assert!(flags(&c).contains(&"parallel"));
    }

    #[test]
    fn ram_caches_are_capped_by_the_available_memory() {
        // 16 GiB available → at most 2 GiB (1/8) for the prefix cache.
        let c = plan(Profile::Coding, &|_| false, 16 * GIB, Path::new("/c"));
        assert_eq!(val(&c, "prefix-cache-ram"), Some("2048M"));
        // Almost nothing available: no prefix cache, and so no disk tier either.
        let c = plan(Profile::Coding, &|_| false, GIB, Path::new("/c"));
        assert_eq!(val(&c, "prefix-cache-ram"), Some("0"));
        assert_eq!(val(&c, "kv-disk-cache"), None);
    }

    #[test]
    fn every_profile_fits_the_reference_contexts() {
        for p in ALL {
            let s = preset(p);
            assert!(
                s.ctx / s.parallel >= 4096,
                "{} leaves {} positions per slot",
                p.name(),
                s.ctx / s.parallel
            );
        }
        assert!(table().contains("coding"));
    }
}
