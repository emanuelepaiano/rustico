//! Thermal and clock state of the machine, for the dashboard: throttling falsifies every
//! measurement on a laptop (D-029), so it is shown next to the throughput.
//!
//! A background thread samples every 2 s (reads of `/sys` and one `nvidia-smi` call, which takes
//! tens of milliseconds and must not run in a request); [`sample`] returns the last result. The
//! thread starts at the first call and runs for the life of the process.

use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};

static LAST: OnceLock<Mutex<Value>> = OnceLock::new();

/// The latest sample: `{"cpu": {...}, "gpu": {...} | null}`.
pub fn sample() -> Value {
    let cell = LAST.get_or_init(|| {
        let first = read();
        let cell = Mutex::new(first);
        let _ = std::thread::Builder::new()
            .name("hw-sampler".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(2));
                    let v = read();
                    if let Some(c) = LAST.get() {
                        *c.lock().unwrap_or_else(|e| e.into_inner()) = v;
                    }
                }
            });
        cell
    });
    cell.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn read() -> Value {
    json!({"cpu": cpu(), "gpu": gpu()})
}

fn num(path: &str) -> Option<f64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Mean and maximum frequency over the cores (MHz) against their limit, and the hottest
/// package sensor (°C).
fn cpu() -> Value {
    let (mut sum, mut n, mut peak, mut limit) = (0.0, 0, 0.0f64, 0.0f64);
    if let Ok(dir) = std::fs::read_dir("/sys/devices/system/cpu") {
        for e in dir.flatten() {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("cpu") || !name[3..].bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let p = e.path().join("cpufreq");
            let (Some(cur), Some(max)) = (
                num(&p.join("scaling_cur_freq").to_string_lossy()),
                num(&p.join("cpuinfo_max_freq").to_string_lossy()),
            ) else {
                continue;
            };
            sum += cur;
            n += 1;
            peak = peak.max(cur);
            limit = limit.max(max);
        }
    }
    let mut temp: Option<f64> = None;
    if let Ok(dir) = std::fs::read_dir("/sys/class/thermal") {
        for e in dir.flatten() {
            let p = e.path();
            let ty = std::fs::read_to_string(p.join("type")).unwrap_or_default();
            if matches!(ty.trim(), "x86_pkg_temp" | "TCPU" | "coretemp" | "k10temp") {
                if let Some(t) = num(&p.join("temp").to_string_lossy()) {
                    temp = Some(temp.map_or(t / 1000.0, |o: f64| o.max(t / 1000.0)));
                }
            }
        }
    }
    json!({
        "mhz_mean": (n > 0).then(|| sum / n as f64 / 1000.0),
        "mhz_peak": (n > 0).then(|| peak / 1000.0),
        "mhz_limit": (n > 0).then(|| limit / 1000.0),
        "temp_c": temp,
    })
}

/// Reasons of `nvidia-smi`'s `clocks_throttle_reasons.active` bitmask.
fn reasons(mask: u64) -> Vec<&'static str> {
    [
        (0x4, "power cap"),
        (0x8, "hardware slowdown"),
        (0x20, "thermal slowdown"),
        (0x40, "hardware thermal"),
        (0x80, "power brake"),
    ]
    .iter()
    .filter(|(b, _)| mask & b != 0)
    .map(|&(_, n)| n)
    .collect()
}

fn gpu() -> Value {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,temperature.gpu,clocks.sm,clocks.max.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let Ok(out) = out else { return Value::Null };
    if !out.status.success() {
        return Value::Null;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let f: Vec<&str> = text
        .lines()
        .next()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .collect();
    if f.len() < 7 {
        return Value::Null;
    }
    let n = |i: usize| f[i].parse::<f64>().ok();
    let mask = u64::from_str_radix(f[6].trim_start_matches("0x"), 16).unwrap_or(0);
    json!({
        "name": f[0], "temp_c": n(1), "mhz": n(2), "mhz_max": n(3), "power_w": n(4),
        "util_pct": n(5), "throttle": reasons(mask),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_bits_are_named() {
        assert!(reasons(0).is_empty());
        assert_eq!(reasons(0x1 | 0x20), ["thermal slowdown"]);
        assert_eq!(reasons(0x4 | 0x40), ["power cap", "hardware thermal"]);
    }

    #[test]
    fn a_sample_has_both_parts() {
        let v = sample();
        assert!(v.get("cpu").is_some() && v.get("gpu").is_some());
    }
}
