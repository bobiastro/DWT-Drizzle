//! Headless `run_job` harness: the exact code path the GUI thread runs, driven
//! from a JSON config so GUI regressions can be reproduced without the UI.
//!
//! Usage: `cargo run --release -p dwt-backend --example job_headless -- cfg.json`
//!
//! Recognised keys mirror `JobConfig`; unknown keys are rejected.  Values that
//! stay absent keep the `JobConfig::default()` value, exactly like the GUI's
//! own parameter page.  Additionally accepts `"cfg_skip": ["a","b"]` to *reset*
//! those fields to their default after the JSON is applied (useful to express
//! "the GUI left this box empty").

use std::io::BufRead;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: job_headless <cfg.json>");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).expect("read cfg json");
    let v: serde_json::Value = serde_json::from_str(&text).expect("parse cfg json");
    let mut cfg = dwt_backend::JobConfig::default();
    // `"picks": ["H","O","S"]` 走多通道顺序批跑；缺省时退回单通道 `pick`。
    let picks: Vec<String> = v
        .get("picks")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let obj = v.as_object().expect("cfg json must be an object");
    for (k, val) in obj {
        match k.as_str() {
            "photos" => cfg.photos = s(val),
            "out" => cfg.out = s(val),
            "tag" => cfg.tag = s(val),
            "pick" => cfg.pick = s(val),
            "frame" => cfg.frame = s(val),
            "frames_dir" => cfg.frames_dir = s(val),
            "xdrz" => cfg.xdrz = s(val),
            "cache_dir" => cfg.cache_dir = s(val),
            "center" => cfg.center = s(val),
            "a" => cfg.a = n(val),
            "rej_k" => cfg.rej_k = n(val),
            "snr_clip" => cfg.snr_clip = n(val),
            "limit" => cfg.limit = val.as_u64().unwrap_or(0) as usize,
            "crop" => cfg.crop = val.as_u64().unwrap_or(0) as usize,
            "n_star" => cfg.n_star = val.as_u64().unwrap_or(120) as usize,
            "c_star" => cfg.c_star = val.as_u64().unwrap_or(64) as usize,
            "ref_k" => cfg.ref_k = val.as_u64().unwrap_or(0) as usize,
            "fwhm_search" => cfg.fwhm_search = val.as_u64().unwrap_or(0) as usize,
            "mem_budget" => cfg.mem_budget = val.as_u64().unwrap_or(0),
            "jobs" => cfg.jobs = val.as_u64().unwrap_or(0) as usize,
            "crop_cover" => cfg.crop_cover = n(val),
            "pix" | "drizzle_pix" => cfg.drizzle_pix = n(val),
            "scale" | "drizzle_scale" => cfg.drizzle_scale = n(val),
            "drizzle" => cfg.drizzle = b(val),
            "cache" => cfg.cache = b(val),
            "aligned" => cfg.aligned = b(val),
            "trail_drop" => cfg.trail_drop = b(val),
            "native_1x" => cfg.native_1x = b(val),
            "cfa" => cfg.cfa = s(val),
            "cfa_debayer" => cfg.cfa_debayer = s(val),
            "rej_mode" => cfg.rej_mode = s(val),
            "rej_z" => cfg.rej_z = b(val),
            "kernel" => cfg.kernel = s(val),
            // 2.7.140-D 起 GUI 的高级页参数（复现「R 场平滑 + psfmatch」必需）
            "r_blur" => cfg.r_blur = n(val),
            "psf_target" => cfg.psf_target = n(val),
            "rej_gate" => cfg.rej_gate = n(val),
            "max_share" => cfg.max_share = n(val),
            "detail_snr" => cfg.detail_snr = n(val),
            "b" => cfg.b = n(val),
            "bgdeg" => cfg.bgdeg = val.as_i64().unwrap_or(1) as i32,
            "bg_r" => cfg.bg_r = n(val),
            "env_win_mult" => cfg.env_win_mult = n(val),
            "env_eps" => cfg.env_eps = n(val),
            "env_p" => cfg.env_p = n(val),
            "star_grow_pct" => cfg.star_grow_pct = n(val),
            "r_mode" => cfg.r_mode = s(val),
            "r_win" => cfg.r_win = n(val),
            "r_k" => cfg.r_k = n(val),
            "r_floor" => cfg.r_floor = n(val),
            "sharp_tiles" => cfg.sharp_tiles = val.as_u64().unwrap_or(0) as usize,
            "sharp_w" => cfg.sharp_w = n(val),
            "flux_pow" => cfg.flux_pow = n(val),
            "two_pass" => cfg.two_pass = b(val),
            "ln" => cfg.ln = b(val),
            "match_path" => cfg.match_path = s(val),
            "match_scale" => cfg.match_scale = b(val),
            "edge_fix" => cfg.edge_fix = b(val),
            "edge_trim" => cfg.edge_trim = b(val),
            "edge_cover" => cfg.edge_cover = n(val),
            "edge_halo" => cfg.edge_halo = val.as_u64().unwrap_or(32) as usize,
            "edge_halo_force" => cfg.edge_halo_force = b(val),
            "keep_frames" => cfg.keep_frames = b(val),
            "dump_sims" => {}
            "picks" => {}
            other => panic!("unknown cfg key {other}"),
        }
    }
    // Mirror the GUI: an empty spin box means 0, not the library default.
    if let Some(skip) = obj.get("cfg_gui_empty").and_then(|x| x.as_array()) {
        for k in skip {
            match k.as_str().unwrap_or("") {
                "fwhm_search" => cfg.fwhm_search = 0,
                "crop" => cfg.crop = 0,
                "limit" => cfg.limit = 0,
                "ref_k" => cfg.ref_k = 0,
                other => panic!("unknown cfg_gui_empty key {other}"),
            }
        }
    }
    let dump_sims = obj.get("dump_sims").and_then(|x| x.as_str()).map(|p| p.to_string());
    // RSS 采样：`DWT_RSS_LOG=<path>` 时每 200 ms 追加一行 `ms,rss_mb`。
    // 进程被系统在分配失败时终结也不会丢数据 —— 最后一行就是死亡前的 RSS。
    let rss_peak = start_rss_sampler();
    let started = std::time::Instant::now();
    let out_dir = cfg.out.clone();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let report = dwt_backend::run_job_set(
        &cfg,
        &picks,
        |line| {
            println!("{line}");
            use std::io::Write;
            let _ = std::io::stdout().flush();
        },
        |_p| {},
        &cancel,
    );
    let peak_mb = rss_peak.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
    for e in &report.entries {
        match &e.result {
            Ok(res) => println!(
                "[headless] ok pick={} path={} {}x{} frames={} reject={:.4} elapsed={:.1}s",
                e.pick,
                res.image_path,
                res.width,
                res.height,
                res.frames,
                res.reject_rate,
                res.elapsed_secs
            ),
            Err(err) => println!("[headless] fail pick={} error={err}", e.pick),
        }
    }
    println!(
        "[headless] set ok={} failed={} skipped={} wall={:.1}s peak_rss={:.2} GB",
        report.succeeded(),
        report.failed(),
        report.skipped,
        started.elapsed().as_secs_f32(),
        peak_mb / 1024.0
    );
    if report.succeeded() == 0 {
        std::process::exit(1);
    }
    if let Some(p) = dump_sims {
        let _ = std::fs::write(p, format!("{}
", out_dir));
    }
    // Keep stdin unused-but-referenced so the example builds on all targets.
    let _ = std::io::stdin().lock();
}

fn s(v: &serde_json::Value) -> String {
    v.as_str().unwrap_or("").to_string()
}
fn n(v: &serde_json::Value) -> f32 {
    v.as_f64().unwrap_or(0.0) as f32
}
fn b(v: &serde_json::Value) -> bool {
    v.as_bool().unwrap_or(false)
}

/// 后台采样本进程 RSS（字节），峰值写回 `AtomicU64`。
///
/// 每 200 ms 把 `毫秒,RSS_MB` 追加到 `DWT_RSS_LOG` 指定的文件并 flush ——
/// 崩溃/被杀时文件里最后一行就是死亡瞬间的驻留内存，无需事后推算。
fn start_rss_sampler() -> std::sync::Arc<std::sync::atomic::AtomicU64> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};
    let peak = std::sync::Arc::new(AtomicU64::new(0));
    let Ok(path) = std::env::var("DWT_RSS_LOG") else {
        return peak;
    };
    let p2 = peak.clone();
    std::thread::spawn(move || {
        let pid = sysinfo::Pid::from_u32(std::process::id());
        let mut file = std::fs::File::create(&path).ok();
        let t0 = std::time::Instant::now();
        loop {
            let mut sys = sysinfo::System::new();
            sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
            if let Some(p) = sys.process(pid) {
                let mem = p.memory();
                let _ = p2.fetch_max(mem, Ordering::Relaxed);
                if let Some(f) = file.as_mut() {
                    let _ = writeln!(
                        f,
                        "{},{}",
                        t0.elapsed().as_millis(),
                        mem as f64 / (1024.0 * 1024.0)
                    );
                    let _ = f.flush();
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    });
    peak
}
