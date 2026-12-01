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
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: job_headless <cfg.json>");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).expect("read cfg json");
    let v: serde_json::Value = serde_json::from_str(&text).expect("parse cfg json");
    let mut cfg = dwt_backend::JobConfig::default();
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
            "kernel" => cfg.kernel = s(val),
            "dump_sims" => {}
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
    let started = std::time::Instant::now();
    let out_dir = cfg.out.clone();
    let r = dwt_backend::run_job(&cfg, |line| {
        println!("{line}");
        use std::io::Write;
        let _ = std::io::stdout().flush();
    });
    match r {
        Ok(res) => {
            println!(
                "[headless] ok path={} {}x{} frames={} reject={:.4} elapsed={:.1}s wall={:.1}s",
                res.image_path,
                res.width,
                res.height,
                res.frames,
                res.reject_rate,
                res.elapsed_secs,
                started.elapsed().as_secs_f32()
            );
            if let Some(p) = dump_sims {
                let _ = std::fs::write(p, format!("{}\n", out_dir));
            }
            let _ = Path::new(&res.image_path);
        }
        Err(e) => {
            println!("[headless] error: {e}");
            std::process::exit(1);
        }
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
