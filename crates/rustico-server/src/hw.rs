//! Thermal and clock state of the machine, for the dashboard: throttling falsifies every
//! measurement on a laptop (D-029), so it is shown next to the throughput.
//!
//! A background thread samples every 2 s (reads of `/sys` and one `nvidia-smi` call, which takes
//! tens of milliseconds and must not run in a request); [`sample`] returns the last result. The
//! thread starts at the first call and runs for the life of the process.
//!
//! GPUs: NVIDIA through `nvidia-smi`, Intel Arc/Battlemage through the `xe` driver's sysfs
//! (hwmon temperatures, fan and card energy; `gt0/freq0` clocks and throttle reasons; `gtidle`
//! residency for the utilization). Every GPU of the machine is listed, whichever one the engine
//! runs on: the dashboard marks the one in use.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

static LAST: OnceLock<Mutex<Value>> = OnceLock::new();

/// The latest sample: `{"cpu": {...}, "gpus": [{"vendor", "name", ...}]}`.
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
    let mut gpus = nvidia();
    gpus.extend(xe());
    json!({"cpu": cpu(), "gpus": gpus})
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
        "mhz_mean": (n > 0).then_some(sum / n as f64 / 1000.0),
        "mhz_peak": (n > 0).then_some(peak / 1000.0),
        "mhz_limit": (n > 0).then_some(limit / 1000.0),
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

fn nvidia() -> Vec<Value> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,temperature.gpu,clocks.sm,clocks.max.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let Ok(out) = out else { return Vec::new() };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            if f.len() < 7 {
                return None;
            }
            let n = |i: usize| f[i].parse::<f64>().ok();
            let mask = u64::from_str_radix(f[6].trim_start_matches("0x"), 16).unwrap_or(0);
            Some(json!({
                "vendor": "nvidia", "name": f[0], "temp_c": n(1), "mhz": n(2), "mhz_max": n(3),
                "power_w": n(4), "util_pct": n(5), "throttle": reasons(mask),
            }))
        })
        .collect()
}

/// Names the `throttle/reason_*` files of the `xe` driver.
const XE_REASONS: [(&str, &str); 8] = [
    ("pl1", "power cap (PL1)"),
    ("pl2", "power cap (PL2)"),
    ("pl4", "current limit (PL4)"),
    ("thermal", "thermal"),
    ("prochot", "PROCHOT"),
    ("ratl", "RATL"),
    ("vr_tdc", "VR current (TDC)"),
    ("vr_thermalert", "VR thermal alert"),
];

/// Previous (time, card energy in µJ, idle residency in ms) per card, for the power and the
/// utilization, which the driver only gives as counters.
type XePrev = HashMap<PathBuf, (Instant, f64, f64)>;
static XE_PREV: OnceLock<Mutex<XePrev>> = OnceLock::new();

fn read_str(p: &Path) -> Option<String> {
    Some(std::fs::read_to_string(p).ok()?.trim().to_string())
}

fn read_num(p: &Path) -> Option<f64> {
    read_str(p)?.parse().ok()
}

/// The marketing name from `lspci` (one call per sample is too much: the result is cached).
fn pci_name(slot: &str) -> Option<String> {
    static NAMES: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
    let m = NAMES.get_or_init(Default::default);
    let mut m = m.lock().unwrap_or_else(|e| e.into_inner());
    m.entry(slot.to_string())
        .or_insert_with(|| {
            let out = Command::new("lspci")
                .args(["-mm", "-s", slot.trim_start_matches("0000:")])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .ok()?;
            // 07:00.0 "VGA compatible controller" "Intel Corporation" "Battlemage G21 [Arc Pro B60]" ...
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            let q: Vec<&str> = text.split('"').collect();
            let model = q.get(5)?.trim();
            let model = model
                .split_once('[')
                .map_or(model, |(_, r)| r.trim_end_matches(']'));
            Some(format!("Intel {model}"))
        })
        .clone()
}

/// Every Intel GPU on the `xe` driver.
fn xe() -> Vec<Value> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/class/drm") else {
        return out;
    };
    for e in dir.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || !name[4..].bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let dev = e.path().join("device");
        let Ok(real) = std::fs::canonicalize(&dev) else {
            continue;
        };
        let driver = std::fs::read_link(dev.join("driver")).ok();
        if driver
            .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
            .as_deref()
            != Some("xe")
        {
            continue;
        }
        out.push(xe_card(&dev, &real));
    }
    out
}

fn xe_card(dev: &Path, real: &Path) -> Value {
    let slot = real
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut hw: Option<PathBuf> = None;
    if let Ok(d) = std::fs::read_dir(dev.join("hwmon")) {
        for h in d.flatten() {
            if read_str(&h.path().join("name")).as_deref() == Some("xe") {
                hw = Some(h.path());
            }
        }
    }
    // temperatures by label (pkg, vram, mctrl, pcie, vram_ch_N)
    let (mut pkg, mut vram, mut hottest) = (None, None, None::<f64>);
    if let Some(h) = &hw {
        for i in 1..=24 {
            let (Some(label), Some(t)) = (
                read_str(&h.join(format!("temp{i}_label"))),
                read_num(&h.join(format!("temp{i}_input"))),
            ) else {
                continue;
            };
            let c = t / 1000.0;
            hottest = Some(hottest.map_or(c, |o| o.max(c)));
            match label.as_str() {
                "pkg" => pkg = Some(c),
                "vram" => vram = Some(c),
                _ => {}
            }
        }
    }
    let gt = dev.join("tile0/gt0");
    let freq = gt.join("freq0");
    let now = Instant::now();
    let energy = hw.as_ref().and_then(|h| read_num(&h.join("energy1_input")));
    let idle = read_num(&gt.join("gtidle/idle_residency_ms"));
    let (mut power, mut util) = (None, None);
    {
        let mut prev = XE_PREV
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(&(t0, e0, i0)) = prev.get(real) {
            let dt = now.duration_since(t0).as_secs_f64();
            if dt > 0.2 {
                if let Some(e1) = energy {
                    power = Some(((e1 - e0) / 1e6 / dt).max(0.0));
                }
                if let Some(i1) = idle {
                    util = Some((100.0 * (1.0 - (i1 - i0) / 1e3 / dt)).clamp(0.0, 100.0));
                }
            }
        }
        if let (Some(e), Some(i)) = (energy, idle) {
            // keep the older sample until 0.2 s have passed, so two quick calls do not divide by ~0
            match prev.get(real) {
                Some(&(t0, ..)) if now.duration_since(t0).as_secs_f64() <= 0.2 => {}
                _ => {
                    prev.insert(real.to_path_buf(), (now, e, i));
                }
            }
        }
    }
    let throttle: Vec<&str> = XE_REASONS
        .iter()
        .filter(|(k, _)| read_num(&freq.join(format!("throttle/reason_{k}"))).unwrap_or(0.0) > 0.0)
        .map(|&(_, n)| n)
        .collect();
    json!({
        "vendor": "intel",
        "name": pci_name(&slot).unwrap_or_else(|| format!("Intel GPU (xe, {slot})")),
        "temp_c": pkg.or(hottest), "vram_temp_c": vram,
        "mhz": read_num(&freq.join("act_freq")), "mhz_max": read_num(&freq.join("rp0_freq")),
        "power_w": power.map(|w| (w * 10.0).round() / 10.0),
        "util_pct": util.map(|u| u.round()),
        "fan_rpm": hw.as_ref().and_then(|h| read_num(&h.join("fan1_input"))),
        "throttle": throttle,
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
    fn a_sample_has_the_cpu_and_a_list_of_gpus() {
        let v = sample();
        assert!(v.get("cpu").is_some() && v["gpus"].is_array());
        for g in v["gpus"].as_array().unwrap() {
            assert!(g["vendor"].is_string() && g["name"].is_string());
        }
    }
}
