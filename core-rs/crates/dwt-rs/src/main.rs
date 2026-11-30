//! `dwt-rs` command line: photos dir in, stacked XISF out.
//!
//! Mirrors the Python `--cli` behaviour for monochrome, already-aligned frames:
//! read + crop, exposure normalization, sky flattening, per-frame PSF quality
//! (C), per-frame noise quality (S), the R support field, partition weights,
//! sigma-clip rejection, weighted mean and (optionally) drizzle.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use dwt_rs::bggrad;
use dwt_rs::detect::{build_star_table, measure_fwhm_each, measure_fwhm_search, noise_sigma};
use dwt_rs::cfa;
use dwt_rs::drizzle::{drizzle_add_many, Acc, FramePlace, Plan};
use dwt_rs::register::Sim;
use dwt_rs::image::{coverage_count, median, median_of, percentile, sky_sigma, Img};
use dwt_rs::rfield::{build_r_field_ext, RMode};
use dwt_rs::stack::{
    reject_ext, stack_strip, stack_strip_mode, strip_weights_ext, RejMode, WeightOpts,
};
use dwt_rs::xisf::{
    aggregate_fits_keywords, aggregate_properties, pws_properties, py_g6, read_xisf,
    read_xisf_luma, write_npy_f32, write_xisf, write_xisf_rgb, OutMeta, PwsDiag, XisfMeta,
};

const EXPTIME_REF: f64 = 300.0;

/// `--cfa-debayer` 真正实现了的拆色算法。`superpixel`（2×2 合并）在
/// 2.7.132-D 移除：后端从来没有实现它，只会静默回落 bilinear。GUI 的
/// 下拉（`dwt_gui::app::CFA_DEBAYER_CHOICES`）与这里是同一份口径，两边各
/// 有一个单测盯着，改一处不改另一处会直接测试失败。
const CFA_DEBAYER_CHOICES: [&str; 2] = ["bilinear", "vng"];
const A_SHARP: f32 = 20.0;
const REJ_K: f32 = 3.5;
/// `snr_clip`：S 权重限幅（Python 默认 3.0，与 `rej_gate` 无关）
const SNR_CLIP: f32 = 3.0;
const REJ_GATE: f32 = 1.0 / 3.0;
const MAX_SHARE: f32 = 0.25;
const R_DEC: usize = 2;

/// Geometry / metrology solved on the G channel and shared with R and B
/// (`cfa_weights = shared|auto`).  The similarity transform and the sharpness /
/// noise weights are shared, so all three channels land on the same grid.
struct Share {
    sims: Vec<Sim>,
    plan: Plan,
    c: Vec<f32>,
    s: Vec<f32>,
    fwhms: Vec<f32>,
    star_grow: f32,
    rfield: Img,
    probe: usize,
    stars: Vec<(usize, usize)>,
}

struct RunOut {
    image: Img,
    cov: Vec<f32>,
    share: Option<Share>,
}

/// `{:.2}` for a finite residual, `inf` when a hypothesis matched nothing.
fn fmt_px(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.2}")
    } else {
        "inf".to_string()
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("dwt-rs: {e}");
        std::process::exit(1);
    }
}

#[derive(Clone)]
struct Args {
    photos: PathBuf,
    out: PathBuf,
    tag: String,
    limit: usize,
    crop: usize,
    center: Option<(usize, usize)>,
    pick: Option<String>,
    drizzle: bool,
    force_drizzle: bool,
    dscale: f32,
    dpix: f32,
    a_exp: f32,
    b_exp: f32,
    beta: f32,
    max_share: f32,
    aligned: bool,
    register: Option<bool>,
    canvas_from: Option<String>,
    lsp_only: Option<String>,
    rej_k: f32,
    snr_clip: f32,
    rej_z: bool,
    sharp_w: f32,
    flux_pow: f32,
    fwhm_max: f32,
    trail_drop: bool,
    trail_penalty: f32,
    two_pass: bool,
    kernel: String,
    psf_target: f32,
    rej_mode: RejMode,
    star_grow: f32,
    r_floor: f32,
    r_mode: RMode,
    r_win: f32,
    r_k: f32,
    drop_mul: f32,
    bgdeg: usize,
    bg_r: f32,
    star_grow_fixed: f32,
    dump_r: Option<String>,
    save_aux: bool,
    dump_frames: Option<String>,
    dump_w: Option<String>,
    weights_from: Option<String>,
    seed_frame: Option<usize>,
    ref_frame: Option<usize>,
    geom: Option<String>,
    /// 成品出图前在**参考栅格**上做一次仿射精修（`--ref-warp 0` 关闭）。
    ref_warp: f32,
    fixed_probe: bool,
    per_frame_stars: bool,
    fwhm_search: usize,
    report: bool,
    gpu: String,
    jobs: usize,
    // ---- CFA / OSC ----
    cfa: String,
    cfa_debayer: String,
    cfa_weights: String,
    cfa_align: String,
    cfa_raw: String,
    cfa_ref: Option<String>,
    cfa_grid: Option<String>,
    cfa_drizzle: bool,
    cfa_drizzle_scale: f32,
    rgb_balance: String,
    match_scale: bool,
    crop_cover: f32,
    // ---- feature parity with core/pws_params.py ----------------------------
    tune: usize,
    tune_a: String,
    tune_jobs: usize,
    native_1x: usize,
    sharp_tiles: usize,
    xdrz: Option<String>,
    match_ref: Option<String>,
    cache: bool,
    cache_dir: Option<String>,
    frames_dir: Option<String>,
    keep_frames: bool,
    c_star: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            photos: PathBuf::from("."),
            out: PathBuf::from("."),
            tag: String::new(),
            limit: 0,
            crop: 0,
            center: None,
            pick: None,
            drizzle: false,
            force_drizzle: false,
            dscale: 2.0,
            dpix: 1.0,
            a_exp: A_SHARP,
            b_exp: 2.0,
            beta: 0.0,
            max_share: MAX_SHARE,
            aligned: false,
            register: None,
            canvas_from: None,
            lsp_only: None,
            rej_k: REJ_K,
            snr_clip: SNR_CLIP,
            rej_z: true,
            sharp_w: 0.0, // Python: drizzle 合成里的 `sharp_w`（core/drizzle.py:1990-2010），默认 0 即无效
            flux_pow: 0.0, // Python: 吞吐权重 `T^fp`，默认 0 即无效
            fwhm_max: 0.0, // Python: FWHM 上限筛帧（core/pws.py:3833-3841），0 即不筛
            // Python 2.7.122-D：卫星拖尾整帧剔除（core/pws.py:3460-3488），默认开；
            // `trail_penalty` 只是退路，仅在 drop 关闭时生效
            trail_drop: true,
            trail_penalty: 1.0,
            two_pass: false, // Python: `two_pass` 两遍加权（pws.py:4665-4690），默认关闭
            kernel: "box".to_string(), // Python: `kernel`（box/psfmatch），core/drizzle.py:2032-2130
            psf_target: 50.0, // Python: `psf_target` 百分位，默认 50
            rej_mode: RejMode::Winsor, // Python: `rej_mode` 默认 winsor
            star_grow: 100.0,
            r_floor: 0.0,
            r_mode: RMode::Max,
            r_win: 0.0,
            r_k: 3.0,
            drop_mul: 0.0,
            bgdeg: 1,
            bg_r: 0.0, // Python: `bg_r` 径向偶次项阶数（core/bggrad.py:143-153），0 即关闭
            star_grow_fixed: -1.0,
            dump_r: None,
            save_aux: false,
            dump_frames: None,
            dump_w: None,
            weights_from: None,

            seed_frame: None,
            ref_frame: None,
            geom: None,
            ref_warp: 1.0,
            fixed_probe: false,
            per_frame_stars: false,
            // 32 px, not Python's 0: this stack is dithered by tens of pixels
            // (the 176°-flipped frames move a star by >20 px), so measuring a
            // frame at the *seed* coordinates lands the 33×33 window on sky and
            // the free-centre fit then collapses to the σ floor (0.35 px,
            // FWHM 0.82 px).  Those bogus "sharpest" frames then get C = fmed/fwhm
            // = 3.4× (clamped to 11.4×) weight and dominate the stack.
            fwhm_search: 32,
            report: false,
            gpu: "auto".into(), // Python: `gpu` 默认 auto
            jobs: 0,
            cfa: "off".into(),
            cfa_debayer: "bilinear".into(),
            cfa_weights: "auto".into(),
            cfa_align: "auto".into(),
            cfa_raw: "auto".into(), // Python: `cfa_raw` 默认 auto
            cfa_ref: None,
            cfa_grid: Some("shared".into()),
            cfa_drizzle: false,
            cfa_drizzle_scale: 2.0,
            rgb_balance: "off".into(),
            match_scale: false,
            crop_cover: 0.9,
            tune: 0,
            tune_a: "10,14,20".into(),
            tune_jobs: 2,
            native_1x: 0,
            sharp_tiles: 0,
            xdrz: None,
            match_ref: None,
            cache: true,
            cache_dir: None,
            frames_dir: None,
            keep_frames: false,
            c_star: 64,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    parse_args_from(std::env::args().skip(1).collect())
}

/// Same parser with an injected argv, so the parity flags can be unit-tested.
fn parse_args_from(argv: Vec<String>) -> Result<Args, String> {
    let mut a = Args::default();
    let mut i = 0;
    let num = |s: &str, flag: &str| -> Result<f64, String> {
        s.parse::<f64>().map_err(|_| format!("{flag}: not a number: {s}"))
    };
    while i < argv.len() {
        let flag = argv[i].as_str();
        let val = || -> Result<&str, String> {
            argv.get(i + 1).map(|s| s.as_str()).ok_or_else(|| format!("{flag} needs a value"))
        };
        // Boolean-ish switches accept either "--flag 1" or a bare "--flag"
        // (the published command line writes `--drizzle --drizzle-scale 2`).
        let has_val = || -> bool {
            match argv.get(i + 1) {
                Some(s) => !s.starts_with("--"),
                None => false,
            }
        };
        match flag {
            "--photos" => {
                a.photos = PathBuf::from(val()?);
                i += 2;
            }
            "--out" => {
                a.out = PathBuf::from(val()?);
                i += 2;
            }
            "--tag" => {
                a.tag = val()?.to_string();
                i += 2;
            }
            "--pick" => {
                a.pick = Some(val()?.to_string());
                i += 2;
            }
            "--limit" => {
                a.limit = num(val()?, flag)? as usize;
                i += 2;
            }
            "--crop" => {
                a.crop = num(val()?, flag)? as usize;
                i += 2;
            }
            "--center" => {
                let s = val()?;
                let p: Vec<&str> = s.split(',').collect();
                if p.len() != 2 {
                    return Err("--center wants \"cy,cx\"".into());
                }
                let cy = p[0].trim().parse::<usize>().map_err(|_| "--center cy".to_string())?;
                let cx = p[1].trim().parse::<usize>().map_err(|_| "--center cx".to_string())?;
                a.center = Some((cy, cx));
                i += 2;
            }
            "--drizzle" => {
                a.drizzle = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--drizzle-force" => {
                a.force_drizzle = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--drizzle-scale" => {
                a.dscale = num(val()?, flag)? as f32;
                i += 2;
            }
            "--drizzle-pix" => {
                a.dpix = num(val()?, flag)? as f32;
                i += 2;
            }
            "--A" => {
                a.a_exp = num(val()?, flag)? as f32;
                i += 2;
            }
            "--B" => {
                a.b_exp = num(val()?, flag)? as f32;
                i += 2;
            }
            "--beta" => {
                a.beta = num(val()?, flag)? as f32;
                i += 2;
            }
            "--max-share" => {
                a.max_share = num(val()?, flag)? as f32;
                i += 2;
            }
            "--register" => {
                a.register = Some(if has_val() { num(val()?, flag)? != 0.0 } else { true });
                i += if has_val() { 2 } else { 1 };
            }
            "--canvas-from" | "--frame" => {
                a.canvas_from = Some(val()?.to_string());
                i += 2;
            }
            "--aligned" => {
                a.aligned = num(val()?, flag)? != 0.0;
                i += 2;
            }
            "--rej-k" => {
                a.rej_k = num(val()?, flag)? as f32;
                i += 2;
            }
            "--rej-z" => {
                // `--rej-z 0` / `--rej-z 1`；裸写 `--rej-z` 视为打开
                if has_val() {
                    a.rej_z = num(val()?, flag)? != 0.0;
                    i += 2;
                } else {
                    a.rej_z = true;
                    i += 1;
                }
            }
            "--sharp-w" => {
                a.sharp_w = num(val()?, flag)? as f32;
                i += 2;
            }
            "--flux-pow" => {
                a.flux_pow = num(val()?, flag)? as f32;
                i += 2;
            }
            "--two-pass" => {
                if has_val() {
                    a.two_pass = num(val()?, flag)? != 0.0;
                    i += 2;
                } else {
                    a.two_pass = true;
                    i += 1;
                }
            }
            "--kernel" => {
                a.kernel = val()?.to_string();
                if a.kernel != "box" && a.kernel != "psfmatch" && a.kernel != "psf" {
                    return Err(format!("unknown --kernel {}（box|psfmatch）", a.kernel));
                }
                i += 2;
            }
            "--psf-target" => {
                a.psf_target = num(val()?, flag)? as f32;
                i += 2;
            }
            "--fwhm-max" => {
                a.fwhm_max = num(val()?, flag)? as f32;
                i += 2;
            }
            "--trail-drop" => {
                a.trail_drop = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--no-trail-drop" => {
                a.trail_drop = false;
                i += 1;
            }
            "--trail-penalty" => {
                a.trail_penalty = num(val()?, flag)? as f32;
                i += 2;
            }
            "--rej-mode" => {
                a.rej_mode = RejMode::parse(val()?);
                i += 2;
            }
            "--r-mode" => {
                a.r_mode = RMode::parse(val()?);
                i += 2;
            }
            "--r-win" => {
                a.r_win = num(val()?, flag)? as f32;
                i += 2;
            }
            "--r-k" => {
                a.r_k = num(val()?, flag)? as f32;
                i += 2;
            }
            "--snr-clip" => {
                a.snr_clip = num(val()?, flag)? as f32;
                i += 2;
            }
            "--star-grow" => {
                a.star_grow = num(val()?, flag)? as f32;
                i += 2;
            }
            "--r-floor" => {
                a.r_floor = num(val()?, flag)? as f32;
                i += 2;
            }
            "--drop-mul" => {
                a.drop_mul = num(val()?, flag)? as f32;
                i += 2;
            }
            "--bg-r" => {
                a.bg_r = num(val()?, flag)? as f32;
                i += 2;
            }
            "--bgdeg" => {
                a.bgdeg = num(val()?, flag)? as usize;
                i += 2;
            }
            "--star-grow-fixed" => {
                a.star_grow_fixed = num(val()?, flag)? as f32;
                i += 2;
            }
            "--dump-r" => {
                a.dump_r = Some(val()?.to_string());
                i += 2;
            }
            "--fixed-probe" => {
                a.fixed_probe = num(val()?, flag)? != 0.0;
                i += 2;
            }
            "--geom" => {
                a.geom = Some(val()?.to_string());
                i += 2;
            }
            "--ref-warp" => {
                a.ref_warp = num(val()?, flag)? as f32;
                i += 2;
            }
            "--ref-frame" => {
                a.ref_frame = Some(val()?.parse().map_err(|_| "bad --ref-frame".to_string())?);
                i += 2;
            }
            "--seed-frame" => {
                a.seed_frame = Some(val()?.parse().map_err(|_| "bad --seed-frame".to_string())?);
                i += 2;
            }
            "--fwhm-search" => {
                a.fwhm_search = num(val()?, flag)? as usize;
                i += 2;
            }
            "--per-frame-stars" => {
                a.per_frame_stars = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--weights-from" => {
                a.weights_from = Some(val()?.to_string());
                i += 2;
            }
            "--crop-cover" => {
                a.crop_cover = num(val()?, flag)? as f32;
                i += 2;
            }
            "--save-aux" => {
                a.save_aux = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--dump-frames" => {
                a.dump_frames = Some(val()?.to_string());
                i += 2;
            }
            "--dump-w" => {
                a.dump_w = Some(val()?.to_string());
                i += 2;
            }
            // LSPR-only mode: read one finished stack and run the structure
            // rejection on it, no frame list, no stacking.  Exists so the
            // detector can be compared against `core/lsp.py` stage by stage.
            "--lsp-only" => {
                a.lsp_only = Some(val()?.to_string());
                i += 2;
            }
            "--report" => {
                a.report = true;
                i += 1;
            }
            "--gpu" => {
                a.gpu = val()?.to_string();
                i += 2;
            }
            "--jobs" => {
                a.jobs = num(val()?, flag)? as usize;
                i += 2;
            }
            "--cfa" => { a.cfa = val()?.to_string(); i += 2; }
            "--cfa-debayer" => { a.cfa_debayer = val()?.to_string(); i += 2; }
            "--cfa-weights" => { a.cfa_weights = val()?.to_string(); i += 2; }
            "--cfa-align" => { a.cfa_align = val()?.to_string(); i += 2; }
            "--cfa-raw" => { a.cfa_raw = val()?.to_string(); i += 2; }
            "--cfa-ref" => { a.cfa_ref = Some(val()?.to_string()); i += 2; }
            "--cfa-grid" => { a.cfa_grid = Some(val()?.to_string()); i += 2; }
            "--cfa-drizzle" => {
                a.cfa_drizzle = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--cfa-drizzle-scale" => { a.cfa_drizzle_scale = num(val()?, flag)? as f32; i += 2; }
            "--rgb-balance" => { a.rgb_balance = val()?.to_string(); i += 2; }
            "--match-scale" => {
                a.match_scale = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            // ---- parity flags, appended at the table tail (do not reorder) ----
            "--tune" => { a.tune = num(val()?, flag)? as usize; i += 2; }
            "--tune-a" => { a.tune_a = val()?.to_string(); i += 2; }
            "--tune-jobs" => { a.tune_jobs = num(val()?, flag)?.max(1.0) as usize; i += 2; }
            "--native-1x" => {
                a.native_1x = if has_val() { num(val()?, flag)? as usize } else { 1 };
                i += if has_val() { 2 } else { 1 };
            }
            "--sharp-tiles" => { a.sharp_tiles = num(val()?, flag)? as usize; i += 2; }
            "--xdrz" => { a.xdrz = Some(val()?.to_string()); i += 2; }
            "--match" => { a.match_ref = Some(val()?.to_string()); i += 2; }
            "--cache" => {
                a.cache = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--cache-dir" => { a.cache_dir = Some(val()?.to_string()); i += 2; }
            "--frames-dir" => { a.frames_dir = Some(val()?.to_string()); i += 2; }
            "--keep-frames" => {
                a.keep_frames = if has_val() { num(val()?, flag)? != 0.0 } else { true };
                i += if has_val() { 2 } else { 1 };
            }
            "--c-star" => { a.c_star = num(val()?, flag)? as usize; i += 2; }
            "-V" | "--version" => {
                println!("dwt-rs {} (DWT · Drizzle Rust 后端)", dwt_rs::VERSION);
                std::process::exit(0);
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(a)
}

const USAGE: &str = "dwt-rs --photos <dir> --out <dir> --tag t --limit N --crop 400 \
[--pick O] [--drizzle 1] [--drizzle-scale 2] [--drizzle-pix 1] [--A 6] [--B 2] \
[--aligned 1] [--center cy,cx] [--save-aux 1] [--report] [--gpu auto|cpu|gpu] [--jobs N]

already-aligned input (--aligned 1 -- say so only when the frames are registered):
  Registration is the default (`--aligned 0`).  `--aligned 1` skips it and adds
  the frames at a fixed offset; use it only for input you know is aligned.
  --crop N        N > 0 keeps an N x N window.  On `--aligned 1` (1:1) input it
                  cuts every frame, bit for bit the old path.  On a drizzled or
                  `--canvas-from` product it cuts the *output* canvas instead:
                  the frames stay whole, the window is centred on `--center`
                  (default: the canvas centre) and the product is N x N — the
                  same save-time slice Python's `--frame` mode does.
                  `--crop 0` (the default) keeps the whole canvas.
registration (the default; --register 1 is an explicit alias):
  --canvas-from F adopt the W/H of a reference stack; registration turns on
                  automatically.  Hard check, not a resize: the run aborts
                  (exit 1, no file) when the solved bounding box differs from
                  the reference by >2 px, or when rotation differs by >0.5 deg
                  or scale by >1%.
  --geom F        inject an external 'idx dx dy theta k' registration table.
  --ref-frame N   the frame that is the identity of the similarity chain.
  --drop-mul F    drizzle drop side in output pixels; defaults to 2.0 when
                  rotating (core/drizzle.py:1867) and 1.0 otherwise.
parity flags (Python 2.7.123-D semantics):
  --tune N        run the A x r_mode x rej_k grid on N sampled frames and exit
                  ([调参] log, tune_report.csv, TUNE-BEST json).
  --tune-a LIST   A candidates, comma separated (default 10,14,20).
  --tune-jobs N   parallel tune runs (default 2).
  --native-1x     also write <stem>_1x.xisf: NxN block mean of the drizzle.
  --sharp-tiles K per-tile sharpness weights, KxK tiles (K >= 2).
  --xdrz P        WBPP registered dir / *.xdrz: per-frame geometry as a guess.
  --match F       after stacking, align/crop the product onto reference F.
  --ref-warp[=0|1] with `--canvas-from F`: after the drizzle, fit one affine on
                  the product's own stars against F and resample onto F's grid
                  (default 1).  The per-frame similarity cannot absorb the
                  anisotropic scale between the two drizzles; this layer can.
                  Size and orientation never change and nothing is cropped.
                  `--ref-warp 0` turns it off (per-frame similarity only).
  --cache[=0|1]   reuse the registration solution (~/.dwt-cache, DWT_CACHE_OFF=1).
  --cache-dir D   cache directory (default $DWT_CACHE_DIR or ~/.dwt-cache).
  --frames-dir D  write the prepared frames to D/pws_frames_*.dat and read back.
  --keep-frames   keep that .dat after the run.
  --cfa-debayer M CFA channel split: bilinear (default, 3x3 same-colour
                  normalised interpolation) or vng (dcraw vng_interpolate port:
                  8-direction gradients + colour-difference reconstruction).
                  `superpixel` was removed in 2.7.132-D — it never existed in
                  the Rust core and silently fell back to bilinear.
  --c-star N      stars per frame used for the C measurement (0 = all).
  -V, --version   print the release string and exit.";


fn normalize_pattern(s: &str) -> Option<&'static str> {
    let up: String = s.chars().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase()).collect();
    cfa::PATTERNS.iter().copied().find(|p| *p == up)
}

fn raw_cfa(a: &Args, ch: Option<char>) -> bool {
    if ch.is_none() {
        return false;
    }
    match a.cfa_raw.trim().to_ascii_lowercase().as_str() {
        "on" | "1" | "true" | "yes" => true,
        "off" | "0" | "false" | "no" | "" => false,
        "hybrid" => ch == Some('G'),
        "auto" => a.drizzle,
        _ => false,
    }
}

fn pick_filter(files: &mut Vec<PathBuf>, a: &Args) {
    if let Some(p) = &a.pick {
        files.retain(|f| filter_hint(f).eq_ignore_ascii_case(p));
    } else {
        let mut groups: std::collections::BTreeMap<String, Vec<PathBuf>> =
            std::collections::BTreeMap::new();
        for f in files.iter() {
            groups.entry(filter_hint(f)).or_default().push(f.clone());
        }
        if groups.len() > 1 {
            let best = groups
                .iter()
                .max_by_key(|(k, v)| (v.len(), std::cmp::Reverse(k.to_string())))
                .map(|(k, _)| k.clone())
                .unwrap_or_default();
            let n = groups[&best].len();
            println!(
                "[选] 未指定 --pick，自动取帧数最多的滤镜 {best}（{n} 帧，共 {} 组）",
                groups.len()
            );
            *files = groups.remove(&best).unwrap_or_default();
        }
    }
}

/// `--crop N` is a window on the *output* raster whenever the product has one:
/// a `--canvas-from` reference fixes the grid, and a registered/drizzled run
/// builds a shift-bounding-box grid.  In those cases the frame pixels are what
/// the canvas is built *from*, so cutting them first would leave the very region
/// the crop asks for uncovered — Python's `--frame` mode says the same thing
/// (`core/pws.py:3307`: 输入帧不裁，N×N 在保存时按画布坐标切).  Only the
/// `--aligned 1` (already-registered, 1:1) product takes `--crop` on the input
/// window, which keeps that path bit-identical.
fn crop_on_output(a: &Args) -> bool {
    if a.crop == 0 {
        return false;
    }
    if a.canvas_from.is_some() {
        return true;
    }
    let reg = match a.register {
        Some(v) => v,
        None => !a.aligned,
    };
    // `--aligned 1` on its own is Python's 1:1 path: the crop is a window on the
    // frames (and `--drizzle-scale` then zooms that window), so keep it there.
    reg || a.geom.is_some()
}

/// Python's `resolve_center()`: median centre of an extended source over eight
/// frames spread across the *whole* list, before `--limit` truncates it.
fn resolve_center(files: &[PathBuf], a: &Args) -> Result<Option<(usize, usize)>, String> {
    if a.crop == 0 {
        return Ok(None);
    }
    // An output-raster crop is centred on the *canvas*, so a centre guessed in
    // frame pixels would land in the wrong place; only an explicit `--center`
    // (already read as canvas pixels, as in Python) applies.
    if crop_on_output(a) {
        return Ok(a.center);
    }
    if let Some(c) = a.center {
        return Ok(Some(c));
    }
    let n = files.len();
    let mut cys: Vec<f32> = Vec::new();
    let mut cxs: Vec<f32> = Vec::new();
    let mut used: Vec<usize> = Vec::new();
    for k in 0..8 {
        let idx = ((k as f64 * (n as f64 - 1.0) / 7.0).round() as usize).min(n - 1);
        if used.contains(&idx) {
            continue;
        }
        used.push(idx);
        let (_m, img) = read_xisf(&files[idx])?;
        let (y, x) = locate_extended_source(&img);
        cys.push(y as f32);
        cxs.push(x as f32);
    }
    Ok(Some((median(&mut cys) as usize, median(&mut cxs) as usize)))
}

fn reference_median(a: &Args) -> Result<Option<f32>, String> {
    if !a.match_scale {
        return Ok(None);
    }
    let p = match a.canvas_from.as_ref().or(a.cfa_ref.as_ref()) {
        Some(p) => p,
        None => {
            println!("[量纲] --match-scale 需要 --frame 或 --cfa-ref 的参考图，跳过");
            return Ok(None);
        }
    };
    let (_m, img) = read_xisf_luma(Path::new(p)).map_err(|e| format!("参考图 {p}: {e}"))?;
    let mut v: Vec<f32> = img.d.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return Ok(None);
    }
    let m = median(&mut v);
    println!("[量纲] 参考 {p} 天空中位 {m:.6e}");
    Ok(Some(m))
}

fn read_first_meta(f: &Path) -> Result<dwt_rs::xisf::XisfMeta, String> {
    let (m, _) = read_xisf(f).map_err(|e| format!("read {}: {e}", f.display()))?;
    Ok(m)
}

fn run() -> Result<(), String> {
    run_driver()
}

fn run_driver() -> Result<(), String> {
    let a = parse_args()?;
    if a.jobs > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(a.jobs).build_global();
    }
    if let Some(src) = a.lsp_only.clone() {
        let t = Instant::now();
        let (_m, mut img) =
            read_xisf(Path::new(&src)).map_err(|e| format!("read {src}: {e}"))?;
        println!("[LSPR] 单图模式 {src}（{}x{}）", img.w, img.h);
        let (n, px) = dwt_rs::lsp::process_auto(&mut img, None, None, None, None);
        println!(
            "[LSPR] 结构排异：检出并扣除 {n} 条细长结构，改动 {px} 像素（{:.3}%），用时 {:.2}s",
            px as f64 * 100.0 / (img.w * img.h) as f64,
            t.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    std::fs::create_dir_all(&a.out).map_err(|e| format!("mkdir {}: {e}", a.out.display()))?;

    // Per-channel input needs the `registered/aligned` directories that the
    // mono collector deliberately skips; decide the mode on that full scan.
    let probe_all = collect_frames(&a.photos, a.aligned, true)?;
    if probe_all.is_empty() {
        return Err(format!("no Light XISF under {}", a.photos.display()));
    }
    let per_channel = probe_all.iter().any(|f| cfa::channel_from_path(f).is_some());
    let mut files = if per_channel {
        probe_all
    } else {
        collect_frames(&a.photos, a.aligned, false)?
    };
    if files.is_empty() {
        return Err(format!("no Light XISF under {}", a.photos.display()));
    }

    let pattern: Option<String> = if per_channel {
        println!("[CFA] 输入已按通道拆分（__R/__G/__B），逐通道叠加后合成 RGB");
        None
    } else {
        match a.cfa.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "0" | "false" => None,
            "auto" => {
                let meta = read_first_meta(&files[0])?;
                match cfa::detect_pattern(&meta) {
                    Some(p) => {
                        println!("[CFA] auto 从首帧 {} 检出拜耳阵列 {p}", files[0].display());
                        Some(p.to_string())
                    }
                    None => {
                        println!("[CFA] auto 未在首帧找到 BAYERPAT / CFASourcePattern，按单色处理");
                        None
                    }
                }
            }
            s => match normalize_pattern(s) {
                Some(p) => {
                    println!("[CFA] 使用指定拜耳阵列 {p}");
                    Some(p.to_string())
                }
                None => return Err(format!("--cfa {s}: 不是 off/auto/RGGB/BGGR/GRBG/GBRG")),
            },
        }
    };

    // ---- auto-tune (Python `main.py --tune N --tune-a …`): run the grid and
    // exit without stacking; the recommendation is printed as `[调参]` lines.
    if a.tune > 0 {
        let opts = dwt_rs::feat::TuneOpts {
            photos: a.photos.clone(),
            out: a.out.clone(),
            tag: a.tag.clone(),
            // Python `tune.run_tune(p, int(p.tune))` always uses its own 1200 px
            // probe crop; `--crop` is not forwarded into the grid.
            crop: 1200,
            tune_a: a.tune_a.clone(),
            tune_jobs: a.tune_jobs,
            gpu: a.gpu.clone(),
            drizzle: true,
            // Python `tune.py` forwards `p.drizzle_scale` (2), but its product
            // still measures ~3.1 px FWHM because `drizzle_scale` there is an
            // output-pixel *size* factor, not this binary's supersample factor.
            // Keep the tuner on the native grid so candidate FWHM is comparable
            // with Python's report.
            dscale: 1.0,
            dpix: a.dpix,
            bgdeg: a.bgdeg,
            flux_pow: a.flux_pow,
            cfa: a.cfa.clone(),
            cfa_debayer: a.cfa_debayer.clone(),
            cfa_weights: a.cfa_weights.clone(),
            frames: files.clone(),
            tune_n: a.tune,
        };
        dwt_rs::feat::run_tune(&opts)?;
        return Ok(());
    }

    let refm = reference_median(&a)?;

    // ---- monochrome path ---------------------------------------------------
    if pattern.is_none() && !per_channel {
        pick_filter(&mut files, &a);
        let center = resolve_center(&files, &a)?;
        if a.limit > 0 && files.len() > a.limit {
            files.truncate(a.limit);
        }
        println!("[帧] {} 帧", files.len());
        let out = run_pipeline(&a, files, center, None, None, None, false, refm)?;
        let _ = out;
        return Ok(());
    }

    // ---- CFA / per-channel ------------------------------------------------
    // `cfa_weights=auto` follows the task's rule: measure the first frame's
    // lateral colour offset and only give every channel its own geometry when
    // that offset is significant (> 0.15 px).  Python's true-CFA auto path ends
    // up shared because its per-channel FWHM correlation is noise, so this
    // reproduces the same decision for well-corrected data while still catching
    // a genuinely mis-registered OSC train.
    if a.cfa_drizzle {
        // Python `core/pws.py:3053`：cfadz 在逐通道循环**之前**用整组原始 CFA 帧跑一次，
        // 然后 break 出那个循环 —— 三平面共用一次配准/权重/覆盖计数。
        let pat = match pattern.as_deref() {
            Some(p) => p.to_string(),
            None => {
                return Err(
                    "--cfa-drizzle 需要拜耳阵列：用 --cfa auto 或直接指定 RGGB/BGGR/GRBG/GBRG"
                        .into(),
                )
            }
        };
        pick_filter(&mut files, &a);
        if a.limit > 0 && files.len() > a.limit {
            files.truncate(a.limit);
        }
        let center = resolve_center(&files, &a)?;
        return run_cfadz(&a, files, center, &pat);
    }
    let deb = a.cfa_debayer.trim().to_ascii_lowercase();
    if pattern.is_some() && deb == "superpixel" {
        println!(
            "[CFA] 拆色算法 superpixel 在 2.7.132-D 移除（2×2 合并会把 CFA 并成半分辨率，后端一直回落到 bilinear）；改用 bilinear"
        );
    } else if pattern.is_some()
        && !deb.is_empty()
        && deb != "plane"
        && !CFA_DEBAYER_CHOICES.contains(&deb.as_str())
    {
        println!(
            "[CFA] 拆色算法 {deb} 未实现（Rust 支持 bilinear 的 3×3 同色归一化插值与 vng 的 dcraw VNG）；改用 bilinear"
        );
    }
    if pattern.is_some() && deb == "vng" {
        println!("[CFA] 拆色算法 vng（dcraw vng_interpolate 移植：8 方向梯度、阈值取方向数、色差重建）");
    }
    let weights_mode = a.cfa_weights.trim().to_ascii_lowercase();
    let align_mode = a.cfa_align.trim().to_ascii_lowercase();
    let grid_mode = a.cfa_grid.as_deref().unwrap_or("shared").trim().to_ascii_lowercase();
    let mut shared = if weights_mode == "own" || align_mode == "own" {
        false
    } else if weights_mode == "shared" || align_mode == "shared" {
        true
    } else if !per_channel {
            let pat = pattern.as_deref().unwrap_or("RGGB");
            let mut decided = true;
            match read_xisf(&files[0]) {
                Ok((_m, src)) => {
                    let planes = (|| -> Result<_, String> {
                        Ok((
                            cfa::plane(&src, pat, 'R', 0, 0)?,
                            cfa::plane(&src, pat, 'G', 0, 0)?,
                            cfa::plane(&src, pat, 'B', 0, 0)?,
                        ))
                    })();
                    match planes {
                        Ok((r, g, b)) => match cfa::estimate_ca(&g, &r, &b) {
                            Some(((dyr, dxr), (dyb, dxb), n)) => {
                                println!(
                                    "[CA] 通道偏移（相对 G）：R dy={dyr:+.3} dx={dxr:+.3}  B dy={dyb:+.3} dx={dxb:+.3} px（{n} 颗星）"
                                );
                                let ca = dyr.abs().max(dxr.abs()).max(dyb.abs()).max(dxb.abs());
                                decided = ca <= 0.15;
                                println!(
                                    "[CFA] 对齐方式 auto：首帧色差最大 {ca:.3} px（阈值 0.15）→ {}",
                                    if decided { "共用几何" } else { "逐通道独立配准" }
                                );
                            }
                            None => println!("[CFA] auto 判色差：可用星点不足，退回共用几何"),
                        },
                        Err(e) => println!("[CFA] auto 判色差失败（{e}），退回共用几何"),
                    }
                }
                Err(e) => println!("[CFA] auto 判色差：读首帧失败（{e}），退回共用几何"),
            }
            decided
    } else {
        true
    };
    if per_channel {
        // The inputs are already demosaiced; sharing a G solve would impose one
        // channel's crop/geometry on the others, which Python does not do here.
        shared = false;
    }
    if pattern.is_some() && grid_mode == "own" {
        // Python `core/pws.py:4322`: `cfa_grid=own` only skips the *canvas
        // unification* that folds `(plan.ox-geo.ox)/s` into dx/dy when each
        // channel solved independently.  It still reuses the first channel's G
        // geometry.  This binary's shared path already keeps G's plan for every
        // channel (it never folds an origin), so own and shared are identical by
        // construction — same as Python on data whose CA is below the 0.15 px
        // auto threshold (verified on M101: both give 718x627, FWHM 4.89 px).
        println!(
            "[CFA] 彩机画布 own：不折算画布原点（保留各通道自己的画布）；几何仍复用首通道 G"
        );
    }
    let mut order: Vec<char> = vec!['R', 'G', 'B'];
    let mut channel_files: Vec<(char, Vec<PathBuf>)> = Vec::new();
    if per_channel {
        for c in ['R', 'G', 'B'] {
            let mut fs: Vec<PathBuf> = files
                .iter()
                .filter(|f| cfa::channel_from_path(f) == Some(c))
                .cloned()
                .collect();
            if fs.is_empty() {
                return Err(format!("逐通道输入缺少 {c} 通道（__{c} 或文件名 _ {c}）"));
            }
            pick_filter(&mut fs, &a);
            if a.limit > 0 && fs.len() > a.limit {
                fs.truncate(a.limit);
            }
            channel_files.push((c, fs));
        }
    } else {
        order = if shared { vec!['G', 'R', 'B'] } else { vec!['R', 'G', 'B'] };
        pick_filter(&mut files, &a);
        if a.limit > 0 && files.len() > a.limit {
            files.truncate(a.limit);
        }
        for c in &order {
            channel_files.push((*c, files.clone()));
        }
    }

    // Python's tuner sets `DWT_CFA_CHANNELS=G`: only the luminance channel is
    // stacked (the RGB merge is skipped) so a grid candidate measures the same
    // FWHM ruler as the mono case.
    if let Ok(list) = std::env::var("DWT_CFA_CHANNELS") {
        let want: Vec<char> = list
            .chars()
            .filter(|c| "RGB".contains(c.to_ascii_uppercase()))
            .map(|c| c.to_ascii_uppercase())
            .collect();
        if !want.is_empty() {
            channel_files.retain(|(c, _)| want.contains(c));
            order.retain(|c| want.contains(c));
            println!(
                "[CFA] DWT_CFA_CHANNELS={} → 只叠通道 {}",
                list,
                want.iter().collect::<String>()
            );
        }
    }
    let mut outs: Vec<(char, RunOut)> = Vec::new();
    for (c, fs) in channel_files {
        let center = resolve_center(&fs, &a)?;
        let share = outs.first().and_then(|(_, o)| o.share.as_ref());
        // `own` alignment/weights: every channel solves its own geometry.  With
        // `shared` (and `auto` when the first-frame CA test keeps it shared) the
        // G channel runs first and R/B reuse its transform and C/S weights.
        println!("[CFA] 开始通道 {c}（{} 帧）", fs.len());
        let out = run_pipeline(
            &a,
            fs,
            center,
            Some(c),
            pattern.as_deref(),
            share,
            !per_channel && shared && c == 'G',
            None,
        )?;
        println!("[CFA] 通道 {c} 完成：{}x{}", out.image.w, out.image.h);
        outs.push((c, out));
    }

    if outs.len() < 3 {
        // Single-channel run (tuner luminance path): the per-channel product is
        // already on disk from run_pipeline; there is no RGB to merge.
        let names: String = outs.iter().map(|(c, _)| *c).collect();
        println!("[CFA] 只通道 {names} 完成，跳过 RGB 合成");
        return Ok(());
    }

    // ---- RGB merge ---------------------------------------------------------
    let find = |c: char| outs.iter().position(|(k, _)| *k == c);
    let (ir, ig, ib) = match (find('R'), find('G'), find('B')) {
        (Some(r), Some(g), Some(b)) => (r, g, b),
        _ => return Err("RGB 合成需要 R/G/B 三个通道都成功出图".into()),
    };
    let w = outs[ir].1.image.w.min(outs[ig].1.image.w).min(outs[ib].1.image.w);
    let h = outs[ir].1.image.h.min(outs[ig].1.image.h).min(outs[ib].1.image.h);
    let crop = |i: usize| -> Img {
        let im = &outs[i].1.image;
        if im.w == w && im.h == h { im.clone() } else { im.crop(0, 0, w, h) }
    };
    let planes = [crop(ir), crop(ig), crop(ib)];
    let mut cvs: Vec<Vec<f32>> = Vec::new();
    for i in [ir, ig, ib] {
        let c = &outs[i].1.cov;
        if c.len() == outs[i].1.image.w * outs[i].1.image.h && outs[i].1.image.w == w && outs[i].1.image.h == h {
            cvs.push(c.clone());
        } else if !c.is_empty() {
            let im = &outs[i].1.image;
            let mut v = vec![0.0f32; w * h];
            for y in 0..h { for x in 0..w { v[y * w + x] = c[y * im.w + x]; } }
            cvs.push(v);
        }
    }
    let covs = if cvs.len() == 3 {
        Some([cvs[0].as_slice(), cvs[1].as_slice(), cvs[2].as_slice()])
    } else {
        None
    };
    let mut log = |m: &str| println!("{m}");
    let (mut rgb, stats) = cfa::merge_rgb(&planes, covs, &a.rgb_balance, &mut log)?;
    // Raw-CFA drizzle leaves isolated sub-pixel gaps where no G/R/B sample
    // landed.  Python fills only all-zero holes; here the gaps are NaN, so fill
    // only tiny components (<= 64 px) from their neighbours.  Large corners are
    // genuine rotated-footprint no-data and must not be invented.
    let filled = cfa::fill_small_nan(&mut rgb, 64);
    if filled > 0 {
        println!("[CFA] 补洞：{filled} 个孤立无样本像素（{:.5}%）用邻域均值填充", 100.0 * filled as f64 / (w * h) as f64);
    }
    // Keep the RGB canvas at the exact single-channel dimensions.  A rotated
    // mosaic inside its bounding box leaves triangular no-data corners; Python
    // keeps those NaN in the primary product too, and cropping to the largest
    // all-finite rectangle would silently throw away most of the field (or make
    // the reported NaN ratio meaningless).  Only the tiny interior gaps are
    // filled above; real no-data stays visible as NaN.
    let (w, h) = (rgb[0].w, rgb[0].h);
    if let Some(rm) = refm {
        let mut vals: Vec<f32> = rgb.iter().flat_map(|p| p.d.iter().copied()).filter(|v| v.is_finite()).collect();
        if !vals.is_empty() {
            let om = median(&mut vals);
            if om.abs() > 1e-30 {
                let k = rm / om;
                for p in &mut rgb {
                    for v in &mut p.d {
                        *v *= k;
                    }
                }
                println!("[量纲] 按参考图标定：×{k:.4}（天空 {om:.6e} → {rm:.6e}）");
            }
        }
    }
    let stem = out_stem(&a.tag, None);
    let path = a.out.join(format!("{stem}_RGB.xisf"));
    write_xisf_rgb(&path, &rgb)?;
    let nan_px = (0..w * h)
        .filter(|&i| rgb.iter().any(|p| !p.d[i].is_finite()))
        .count();
    println!(
        "[CFA] 合成彩色 {}  {}x{}x3（与单通道同尺寸）NaN {:.4}% 像素（{} 个）  高光 {} 像素",
        path.display(),
        w,
        h,
        100.0 * nan_px as f64 / (w * h) as f64,
        nan_px,
        stats.hot_pixels
    );
    let _ = (a.cfa_grid.as_ref(), a.cfa_drizzle, a.cfa_drizzle_scale, a.cfa_debayer.as_str(), a.cfa_align.as_str());
    Ok(())
}


#[allow(clippy::too_many_arguments)]
/// GPU 叠加器（crates/dwt-rs/src/gpu.rs）只吃 A/B/β/cap/rej_k，不消费后接线的这些
/// 参数；一旦用户把它们调离默认值，就退回 CPU 路径，免得「拨了没反应」。
fn gpu_unhonored(a: &Args) -> Option<&'static str> {
    if a.sharp_w != 0.0 {
        return Some("--sharp-w");
    }
    if a.flux_pow != 0.0 {
        return Some("--flux-pow");
    }
    if a.two_pass {
        return Some("--two-pass");
    }
    if a.rej_mode != RejMode::Winsor {
        return Some("--rej-mode");
    }
    if !a.rej_z {
        return Some("--rej-z");
    }
    if a.kernel != "box" {
        return Some("--kernel");
    }
    None
}

/// 按 FWHM 升序给出帧下标（`kref` 选最锐帧、`--fwhm-max` 之后的排序都用它）。
///
/// 必须用 `total_cmp`：`partial_cmp(..).unwrap_or(Equal)` 会让 NaN 与**任何**值
/// 都「相等」，等价关系不具传递性，而 `slice::sort_by` 的 driftsort 会校验全序，
/// 一旦发现就 panic `user-provided comparison function does not correctly
/// implement a total order`（M81 60 帧配准全成功后崩在这里）。`total_cmp` 把
/// NaN 放在 `+inf` 之后、`-NaN` 放在 `-inf` 之前，是一个真正的全序。
fn sharpest_order(fwhms: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..fwhms.len()).collect();
    order.sort_by(|&i, &j| fwhms[i].total_cmp(&fwhms[j]));
    order
}

/// Keeps the prepared-frame dump alive until the run ends, deleting it when
/// `--keep-frames` was not given (Python `FrameSet.close(keep=...)`).
struct FrameStore {
    path: PathBuf,
    keep: bool,
}

impl Drop for FrameStore {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Python `core/cfadz.py::run_group` 的 Rust 版：**三平面单遍** CFA drizzle。
///
/// 与逐通道路径的全部差别只在「配准解、权重、覆盖计数只算一遍」：
///   · 只在 G 平面上量几何（Python 同样如此），dx/dy/θ 三平面共用；
///   · k 强制 1（`k≠1` 会让 2×2 相位格与输出格拍频）；pixfrac 强制 1.0；
///   · C/S 权重来自 G 平面（`--cfa-weights` 在单遍路径下没有 per-channel 的含义）；
///   · R 场一张，三平面共用；
///   · 累加在 `dwt_rs::cfadz`，逐字节对齐 Python 的 `_band_one`（含它那两处
///     「角度当弧度」和 `out = 桶均值 / Σcnt` 的口径）。
/// 对照用的注入几何（`DWT_CFADZ_GEO` → Python `dump_geo.py` 的产物）。
///
/// 只在调试时用：它把 Python 侧量到的天空基准/逐帧 off/位移/旋转/C/S/相位
/// 系数/画布直接喂给本文件的累加器，用来把「drizzle 数学是否一致」与
/// 「两边配准器给出的 dx/dy 不同」这两件事分开。不设该变量时完全不生效。
struct GeoRow {
    dx: f32,
    dy: f32,
    theta: f32,
    cw: f32,
    sn: f32,
    off: f32,
    pfac: [f32; 4],
}

struct Geo {
    path: String,
    rows: Vec<(String, GeoRow)>,
    sky0: f32,
    ox: f32,
    oy: f32,
    plan_w: usize,
    plan_h: usize,
}

impl Geo {
    fn row(&self, p: &std::path::Path) -> Option<&GeoRow> {
        let name = p.file_name()?.to_string_lossy().to_string();
        self.rows.iter().find(|(n, _)| *n == name).map(|(_, r)| r)
    }
}

fn geo_load() -> Option<Geo> {
    let path = std::env::var("DWT_CFADZ_GEO").ok()?;
    let txt = std::fs::read_to_string(&path).ok()?;
    let mut lines = txt.lines();
    let head = lines.next()?;
    let hv: Vec<&str> = head.trim_start_matches('#').split_whitespace().collect();
    if hv.len() < 7 {
        return None;
    }
    let plan_h: usize = hv[3].parse().ok()?;
    let plan_w: usize = hv[4].parse().ok()?;
    let ox: f32 = hv[5].parse().ok()?;
    let oy: f32 = hv[6].parse().ok()?;
    let sky0: f32 = hv[7].parse().ok()?;
    let mut rows = Vec::new();
    for ln in lines {
        let f: Vec<&str> = ln.split('\t').collect();
        if f.len() < 12 {
            continue;
        }
        let p = |i: usize| -> f32 { f[i].parse().unwrap_or(f32::NAN) };
        rows.push((
            f[0].to_string(),
            GeoRow {
                dx: p(1),
                dy: p(2),
                theta: p(3),
                cw: p(5),
                sn: p(6),
                off: p(7),
                pfac: [p(8), p(9), p(10), p(11)],
            },
        ));
    }
    if rows.is_empty() {
        return None;
    }
    Some(Geo { path, rows, sky0, ox, oy, plan_w, plan_h })
}

fn run_cfadz(
    a: &Args,
    files: Vec<PathBuf>,
    center: Option<(usize, usize)>,
    pattern: &str,
) -> Result<(), String> {
    let t_all = Instant::now();
    let cm = dwt_rs::cfadz::colmap(pattern)
        .ok_or_else(|| format!("--cfa-drizzle：拜耳阵列 {pattern} 无法解析"))?;
    let s = a.cfa_drizzle_scale.round().max(1.0) as usize;
    let pixfrac = 1.0f32;
    if files.is_empty() {
        return Err("--cfa-drizzle：没有输入帧".into());
    }
    if files.iter().any(|f| cfa::channel_from_path(f).is_some()) {
        return Err("--cfa-drizzle 需要原始 CFA 帧；已拆通道（__R/__G/__B）的输入请走逐通道路径".into());
    }
    let wmode = a.cfa_weights.trim().to_ascii_lowercase();
    if wmode == "own" {
        println!("[CFA-DZ] --cfa-weights own 在单遍路径下没有 per-channel 的含义：配准与 C/S 只在 G 平面上量一次（Python 同）");
    }
    println!(
        "[CFA-DZ] 单遍 CFA drizzle：{pattern}  {s}×  pixfrac {pixfrac}  三平面共用一次配准/权重/覆盖计数"
    );

    // ---- 读帧（Python `prepare_frames`：crop → 曝光归一 → 天空/噪声测量）----
    let t = Instant::now();
    let loaded: Result<Vec<(f64, Img, XisfMeta)>, String> = files
        .par_iter()
        .map(|f| {
            let (meta, img) = read_xisf(f)?;
            let kw = |k: &str| -> Option<String> {
                meta.keywords
                    .iter()
                    .find(|k2| k2.name == k)
                    .map(|k2| k2.value.trim_matches('\'').trim().to_string())
            };
            let expt = kw("EXPTIME")
                .or_else(|| kw("EXPOSURE"))
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(EXPTIME_REF);
            let typ = kw("IMAGETYP").unwrap_or_default();
            if !typ.is_empty() && !matches!(typ.as_str(), "LIGHT" | "Light" | "LightFrame" | "OBJECT")
            {
                return Err(format!("{}: not a light frame ({typ})", f.display()));
            }
            Ok((expt, img, meta))
        })
        .collect();
    let loaded = loaded?;
    let metas: Vec<XisfMeta> = loaded.iter().map(|(_, _, m)| m.clone()).collect();
    let (expts, full): (Vec<f64>, Vec<Img>) = loaded.into_iter().map(|(e, i, _)| (e, i)).unzip();
    let (fh, fw) = (full[0].h, full[0].w);
    let crop = a.crop.min(fh).min(fw);
    let (cy, cx) = center.unwrap_or((fh / 2, fw / 2));
    let (h, w) = if crop == 0 { (fh, fw) } else { (crop, crop) };
    let y0 = if crop == 0 {
        0
    } else {
        (cy as i64 - crop as i64 / 2).max(0).min((fh - crop) as i64) as usize
    };
    let x0 = if crop == 0 {
        0
    } else {
        (cx as i64 - crop as i64 / 2).max(0).min((fw - crop) as i64) as usize
    };
    println!(
        "[CFA-DZ] 读帧完成 {:.1}s  {w}×{h}  {} 帧（窗口 y={y0} x={x0}）",
        t.elapsed().as_secs_f32(),
        full.len()
    );
    let built: Vec<(Img, f32, f32)> = full
        .par_iter()
        .enumerate()
        .map(|(i, src)| {
            let mut d = src.crop(x0, y0, w, h);
            let k = (EXPTIME_REF / expts[i]) as f32;
            if (k - 1.0).abs() > 1e-9 {
                for v in &mut d.d {
                    *v *= k;
                }
            }
            let sky = median_strided(&d, 4);
            let sig = noise_sigma(&d);
            if a.bgdeg > 0 {
                let _ = bggrad::flatten(&mut d, a.bgdeg);
            }
            (d, sky, sig)
        })
        .collect();
    drop(full);
    let n = built.len();
    let mut frames: Vec<Img> = Vec::with_capacity(n);
    let mut skies: Vec<f32> = Vec::with_capacity(n);
    let mut sigmas: Vec<f32> = Vec::with_capacity(n);
    for (d, sky, sig) in built {
        frames.push(d);
        skies.push(sky);
        sigmas.push(sig);
    }
    // 天空基准 = 最接近中位的那一帧（Python prepare_frames）
    let sky_med = median_of(&skies);
    let anchor = (0..n)
        .min_by(|&i, &j| (skies[i] - sky_med).abs().total_cmp(&(skies[j] - sky_med).abs()))
        .unwrap();
    let mut sky0 = skies[anchor];
    let mut offs: Vec<f32> = skies.iter().map(|v| v - sky0).collect();
    // 对照用：DWT_CFADZ_GEO 指向 Python `dump_geo.py` 的产物，直接复用它的
    // 天空基准/逐帧 off/几何/C/S/相位系数/画布，用来把「drizzle 数学」与
    // 「配准器差异」分开考察。不设该环境变量时完全走本文件的实现。
    let geo = geo_load();
    if let Some(g) = &geo {
        sky0 = g.sky0;
        for (i, f) in files.iter().enumerate() {
            if let Some(r) = g.row(f) {
                offs[i] = r.off;
            }
        }
        println!("[CFA-DZ] 注入对照几何：{} 帧 来自 {}", g.rows.len(), g.path);
    }
    for (i, d) in frames.iter_mut().enumerate() {
        let off = offs[i];
        if off != 0.0 {
            for v in &mut d.d {
                *v -= off;
            }
        }
    }
    println!(
        "[CFA-DZ] 天空 {:.4e}~{:.4e}  基准帧 #{anchor}={sky0:.4e}  噪声中位 {:.4e}",
        skies.iter().cloned().fold(f32::INFINITY, f32::min),
        skies.iter().cloned().fold(0.0f32, f32::max),
        median_of(&sigmas)
    );

    // ---- 配准：只在 G 平面上量几何 ----------------------------------------
    let t = Instant::now();
    let g0 = cfa::plane(&frames[0], pattern, 'G', 0, 0)?;
    let stars = build_star_table(&g0, 120, 26, 25.0);
    if stars.is_empty() {
        return Err("--cfa-drizzle：参考帧 G 平面上一颗星都没检出".into());
    }
    let refc = dwt_rs::register::centroids(&g0, &stars, 8);
    let mut sims: Vec<Sim> = vec![Sim::identity(); n];
    let mut prior_theta = 0.0f32;
    let mut solved = 1usize;
    let max_shift = w.max(h) as f32;
    for i in 1..n {
        if let Some(g) = &geo {
            if let Some(r) = g.row(&files[i]) {
                sims[i] = Sim {
                    ux: -r.dx,
                    uy: -r.dy,
                    theta: r.theta,
                    k: 1.0,
                    n: 0,
                    rms: 0.0,
                };
                solved += 1;
                continue;
            }
        }
        let gi = cfa::plane(&frames[i], pattern, 'G', 0, 0)?;
        let own = build_star_table(&gi, 120, 26, 25.0);
        let c = dwt_rs::register::centroids(&gi, &own, 8);
        let d = dwt_rs::register::estimate_decided(
            &refc,
            &c,
            max_shift,
            (w as f32, h as f32),
            Some(prior_theta),
        );
        match d.sim {
            Some(sm) => {
                println!(
                    "[CFA-DZ] 帧{i}  ux={:+.2} uy={:+.2} rot={:+.3}deg 匹配{} rms={:.2}px 留出{}",
                    sm.ux, sm.uy, sm.theta, sm.n, sm.rms,
                    d.chosen.map(|k| d.hyps[k].n_hold).unwrap_or(0)
                );
                sims[i] = sm;
                prior_theta = sm.theta;
                solved += 1;
            }
            None => println!("[CFA-DZ] 帧{i} 无法锚定（{}），按恒等几何参与（Python 用前后帧插值）", d.reason),
        }
    }
    println!(
        "[CFA-DZ] 配准 {:.1}s  有效 {solved}/{n}  参考星 {}/{}",
        t.elapsed().as_secs_f32(),
        refc.len(),
        stars.len()
    );

    // ---- C / S：清晰度在 G 平面上量（原始 CFA 帧上是棋盘格，星点拟合必然失败）----
    let mut fw: Vec<f32> = Vec::with_capacity(n);
    for i in 0..n {
        let gi = if i == 0 { g0.clone() } else { cfa::plane(&frames[i], pattern, 'G', 0, 0)? };
        let v = measure_fwhm_each(&gi, &stars, 16, a.fwhm_search);
        let mut ok: Vec<f32> = v.into_iter().filter(|x| x.is_finite() && *x > 0.1).collect();
        fw.push(if ok.is_empty() { f32::NAN } else { median(&mut ok) });
    }
    let okf: Vec<f32> = fw.iter().copied().filter(|v| v.is_finite()).collect();
    let fmed = if okf.is_empty() { 6.0 } else { median_of(&okf) };
    let c: Vec<f32> =
        fw.iter().map(|v| if v.is_finite() && *v > 0.0 { fmed / *v } else { 1.0 }).collect();
    let sig_med = median_of(&sigmas);
    let mut sn: Vec<f32> = sigmas.iter().map(|v| sig_med / v.max(1e-30)).collect();
    let mut c: Vec<f32> = c;
    if let Some(g) = &geo {
        for (i, f) in files.iter().enumerate() {
            if let Some(r) = g.row(f) {
                c[i] = r.cw;
                sn[i] = r.sn;
            }
        }
    }
    println!(
        "[CFA-DZ] 清晰度 C {:.3}~{:.3}  信噪比 S {:.3}~{:.3}  FWHM 中位 {fmed:.2}px",
        c.iter().cloned().fold(f32::INFINITY, f32::min),
        c.iter().cloned().fold(0.0f32, f32::max),
        sn.iter().cloned().fold(f32::INFINITY, f32::min),
        sn.iter().cloned().fold(0.0f32, f32::max)
    );

    // ---- R 场：一张，三平面共用（Python 也只在 G 参考像上建一次）----------
    let sigma_psf = fmed / 2.3548;
    // Python cfadz：`star_grow = star_grow_pct * sigma_psf`（pct 默认 100）——
    // 它把「σ 倍数」与「像素」两种口径混用了，这里照抄，不做修正。
    let star_grow = a.star_grow * sigma_psf;
    let (rf, rinfo) = build_r_field_ext(
        &g0,
        sigma_psf,
        a.r_floor,
        2.0,
        16.0,
        1.0,
        star_grow,
        R_DEC,
        a.dump_r.as_ref().map(std::path::Path::new),
        a.r_mode,
        a.r_win,
        a.r_k,
    );
    println!(
        "[CFA-DZ] R 场 σ_psf={:.2}px 半径={}  R 中值 {:.3}  R>0.5 {:.2}%",
        rinfo.sigma_psf,
        rinfo.win,
        rinfo.r_mean,
        rinfo.r_gt50 * 100.0
    );
    // 对照用：DWT_CFADZ_R 指向 Python 落盘的 R 场（native 网格 float32），
    // 直接替换本文件的 R，用来隔离「R 场口径」对 PWS 权重的放大效应。
    let mut rf = rf;
    if let Ok(p) = std::env::var("DWT_CFADZ_R") {
        let bytes = std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?;
        if bytes.len() != w * h * 4 {
            return Err(format!(
                "DWT_CFADZ_R: 期望 {} 字节（{w}×{h} float32），实得 {}",
                w * h * 4,
                bytes.len()
            ));
        }
        let mut d = Vec::with_capacity(w * h);
        for c in bytes.chunks_exact(4) {
            d.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        println!("[CFA-DZ] 注入对照 R 场 {w}×{h} 来自 {p}");
        rf = Img::from_vec(w, h, d);
    }

    // ---- 画布（Python `plan_output_rot`，margin=1）+ R 场最近邻上采样 -------
    let plan = match &geo {
        Some(g) => Plan { s: s as f32, ox: g.ox, oy: g.oy, w: g.plan_w, h: g.plan_h },
        None => Plan::new_sim(w, h, &sims, s as f32, 1.0, Some((0, 0))),
    };
    let (pw, phh) = (plan.w, plan.h);
    println!("[CFA-DZ] 画布 {pw}×{phh}  ox={:.2} oy={:.2}", plan.ox, plan.oy);
    let mut r_out = Img::new(pw, phh);
    for yy in 0..phh {
        let sy = (((yy as f64 - plan.oy as f64) / s as f64) as i64).clamp(0, rf.h as i64 - 1)
            as usize;
        for xx in 0..pw {
            let sx = (((xx as f64 - plan.ox as f64) / s as f64) as i64).clamp(0, rf.w as i64 - 1)
                as usize;
            r_out.d[yy * pw + xx] = rf.d[sy * rf.w + sx];
        }
    }

    // ---- 相位平衡（`_pfac`）与逐帧几何 -------------------------------------
    let kk = vec![1.0f32; n]; // Python：CFA drizzle 固定 k=1
    let mut fgeo: Vec<dwt_rs::cfadz::FrameIn> = Vec::with_capacity(n);
    for i in 0..n {
        let pf = dwt_rs::cfadz::phase_factors(&frames[i], offs[i]);
        let pfac = match geo.as_ref().and_then(|g| g.row(&files[i])) {
            Some(r) => r.pfac,
            None => pf,
        };
        fgeo.push(dwt_rs::cfadz::FrameIn {
            ux: sims[i].ux,
            uy: sims[i].uy,
            theta: sims[i].theta,
            k: 1.0,
            off: offs[i],
            pfac,
        });
    }
    println!("[CFA-DZ] 相位平衡：4 个分组的中位已按帧对齐（Python `_pfac` 口径）");

    // ---- 单遍累加 ---------------------------------------------------------
    let pad = dwt_rs::cfadz::band_pad(s, pixfrac, &kk);
    let br = dwt_rs::cfadz::band_rows(pw, n);
    let t = Instant::now();
    let cfg = dwt_rs::cfadz::Cfg {
        plan: &plan,
        colmap: cm,
        s,
        pixfrac,
        pad,
        band_rows: br,
        a_exp: a.a_exp,
        b_exp: a.b_exp,
        c: &c,
        sn: &sn,
        r_out: &r_out,
        sky0,
    };
    let out = dwt_rs::cfadz::run(&frames, &fgeo, &cfg);
    if let Ok(dir) = std::env::var("DWT_CFADZ_DUMPCNT") {
        for (ch, c) in ["R", "G", "B"].iter().enumerate() {
            let p = std::path::Path::new(&dir).join(format!("cnt_{c}.bin"));
            let mut buf: Vec<u8> = Vec::with_capacity(out.covs[ch].d.len() * 4);
            for v in &out.covs[ch].d {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(&p, &buf);
        }
        eprintln!(
            "[dbg] cnt dumped to {dir}  {}x{} ({} floats)",
            out.covs[0].w,
            out.covs[0].h,
            out.covs[0].d.len()
        );
    }
    println!(
        "[CFA-DZ] 累加 {} 带（{br} 行/带，pad {pad}）  {:.1}s  剔除率 0.000%（phase 模式不做排异，Python 同）",
        out.bands,
        t.elapsed().as_secs_f32()
    );

    // ---- 写盘 -------------------------------------------------------------
    let stem = out_stem(&a.tag, None);
    let mode_text = format!(
        "CFA Drizzle {s}×（pixfrac {pixfrac}，不解马赛克；逐平面排异 k={:.0}；A={} B={}）",
        a.rej_k, a.a_exp, a.b_exp
    );
    let mut diag = PwsDiag {
        a: Some(a.a_exp as f64),
        b: Some(a.b_exp as f64),
        rej_k: Some(a.rej_k as f64),
        rej_gate: Some(1.0 / 3.0),
        scale_out: Some(s as f64),
        rej_rate: Some(0.0),
        star_count: Some(stars.len() as i64),
        fwhm_frame_median: Some(fmed as f64),
        fwhm_output: None,
        neff_median: None,
        sigma_frame_median: Some(sig_med as f64 * s as f64),
        sigma_sky: None,
    };
    let neff_ok: Vec<f32> = out.covs[1].d.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if !neff_ok.is_empty() {
        diag.neff_median = Some(median_of(&neff_ok) as f64);
    }
    for (ch, im) in "RGB".chars().zip(out.planes.iter()) {
        let path = a.out.join(format!("{stem}_{ch}.xisf"));
        let mut keywords = aggregate_fits_keywords(&metas, &expts);
        keywords.retain(|k| !matches!(k.name.as_str(), "TOTALEXP" | "NCOMBINE" | "STACKMODE"));
        let mut properties = aggregate_properties(&metas);
        properties.extend(pws_properties(&diag));
        let meta = OutMeta {
            total_exp: expts.iter().sum(),
            ncombine: n as u32,
            stack_mode: mode_text.clone(),
            keywords,
            properties,
        };
        write_xisf(&path, im, &meta)?;
        let (lo, hi) = im
            .d
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        println!("[CFA-DZ] 输出 {}  {pw}×{phh}  值域 {lo:.4e}~{hi:.4e}", path.display());
        // 逐通道附带产物（与逐通道路径同名同格式）
        let cov = &out.covs["RGB".find(ch).unwrap()];
        let (q, qh, qw) = dwt_rs::cropcover::q4_mean(&cov.d, phh, pw);
        if qh > 0 {
            write_npy_f32(&a.out.join(format!("{stem}_{ch}_ncov_q4.npy")), &q, qh, qw)?;
            // cfadz 的 Σcnt 本身就是「有效帧数 × 0.25」的加权和，与逐通道路径的 N_eff 同义
            write_npy_f32(&a.out.join(format!("{stem}_{ch}_neff_q4.npy")), &q, qh, qw)?;
        }
        match dwt_rs::cropcover::q4_mean(&r_out.d, phh, pw) {
            (q, qh, qw) if qh > 0 => {
                write_npy_f32(&a.out.join(format!("{stem}_{ch}_R_q4.npy")), &q, qh, qw)?;
            }
            _ => {}
        }
        // 调试口径（DWT_CFADZ_PREMUL=1）：桶均值、不除 Σcnt 的平面，用来和逐通道路径
        // 做「同一量纲」的 FWHM / 噪声对照（成品平面被 Python 的 1/Σcnt 放大了）
        if let Some(pm) = &out.premul {
            let p = a.out.join(format!("{stem}_{ch}_premul.xisf"));
            let mut keywords = aggregate_fits_keywords(&metas, &expts);
            keywords.retain(|k| !matches!(k.name.as_str(), "TOTALEXP" | "NCOMBINE" | "STACKMODE"));
            let meta = OutMeta {
                total_exp: expts.iter().sum(),
                ncombine: n as u32,
                stack_mode: mode_text.clone(),
                keywords,
                properties: aggregate_properties(&metas),
            };
            write_xisf(&p, &pm["RGB".find(ch).unwrap()], &meta)?;
            println!("[CFA-DZ] 调试输出（不除 Σcnt）{}", p.display());
        }
        let mut txt = String::from("# idx fwhm_px C_sharp sigma S_snr\n");
        for i in 0..n {
            txt.push_str(&format!(
                "{} {} {} {} {}\n",
                i,
                py_g6(fw[i] as f64),
                py_g6(c[i] as f64),
                py_g6(sigmas[i] as f64 * s as f64),
                py_g6(sn[i] as f64)
            ));
        }
        std::fs::write(a.out.join(format!("{stem}_{ch}_weights.txt")), txt)
            .map_err(|e| format!("write weights: {e}"))?;
    }

    // ---- RGB 合成 -------------------------------------------------------
    // cfadz 的三平面覆盖互补（同一像素通常只有 R 或只有 B），逐像素「三方齐备」
    // 判据会把整幅打成 NaN。先把每个平面的空洞按邻域补上、缺色像素中性填充，
    // 再交给 merge_rgb 复用其通道平衡 / 高光保护 / NaN 收尾。
    let covs: Vec<Vec<f32>> = out.covs.iter().map(|c| c.d.clone()).collect();
    let cov_slices = [covs[0].as_slice(), covs[1].as_slice(), covs[2].as_slice()];
    let mut log = |m: &str| println!("{m}");
    let arr: [Img; 3] = [out.planes[0].clone(), out.planes[1].clone(), out.planes[2].clone()];
    let (prep, mask) = cfa::prepare_cfadz_planes(&arr, cov_slices, 8);
    let mask_slices = [mask[0].as_slice(), mask[1].as_slice(), mask[2].as_slice()];
    let holes = (0..pw * phh)
        .filter(|&p| mask.iter().all(|m| m[p] <= 0.0))
        .count();
    println!(
        "[CFA-DZ] 三平面互补合成：补洞后仅 {:} 个像素三通道全无覆盖（{:.4}%）",
        holes,
        100.0 * holes as f64 / (pw * phh) as f64
    );
    let (mut rgb, stats) = cfa::merge_rgb(&prep, Some(mask_slices), &a.rgb_balance, &mut log)?;
    let filled = cfa::fill_small_nan(&mut rgb, 64);
    if filled > 0 {
        println!("[CFA-DZ] 补洞：{filled} 个孤立无样本像素用邻域均值填充");
    }
    let rgbpath = a.out.join(format!("{stem}_RGB.xisf"));
    write_xisf_rgb(&rgbpath, &rgb)?;
    let nan_px = (0..pw * phh)
        .filter(|&i| rgb.iter().any(|p| !p.d[i].is_finite()))
        .count();
    println!(
        "[CFA-DZ] 合成彩色 {}  {pw}×{phh}×3  NaN {:.4}% 像素（{nan_px} 个）  高光 {} 像素",
        rgbpath.display(),
        100.0 * nan_px as f64 / (pw * phh) as f64,
        stats.hot_pixels
    );

    // 成品 G 平面自量 FWHM（Python 在成品上重测，量不出就是 NaN）
    let mut g_out = out.planes[1].clone();
    for v in &mut g_out.d {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    let probe = build_star_table(&g_out, 120, 26, 25.0);
    let fwhm_out = if probe.is_empty() {
        f32::NAN
    } else {
        measure_fwhm_search(&g_out, &probe, 16, a.fwhm_search)
    };
    println!(
        "[CFA-DZ] 成品星点 FWHM {:.2}px（图上 {:.2}px @×{s}）  单帧中位 {fmed:.2}px  用时 {:.1}s",
        fwhm_out,
        fwhm_out * s as f32,
        t_all.elapsed().as_secs_f32()
    );
    Ok(())
}

fn run_pipeline(    a: &Args,
    files: Vec<PathBuf>,
    center: Option<(usize, usize)>,
    ch: Option<char>,
    pattern: Option<&str>,
    share: Option<&Share>,
    emit_share: bool,
    refm: Option<f32>,
) -> Result<RunOut, String> {
    let t_all = Instant::now();
    // ---- read full frames (needed to locate the crop centre) --------------
    let t = Instant::now();
    // Frames are independent: read (and inflate) them in parallel.  `collect`
    // into `Result<Vec<_>>` keeps them in `files` order.
    let loaded: Result<Vec<(f64, Img, XisfMeta)>, String> = files
        .par_iter()
        .map(|f| {
            let (meta, img) = read_xisf(f)?;
            let kw = |k: &str| -> Option<String> {
                // XISF writers pad string keyword values (e.g. "Light   "), so trim
                // quotes *and* whitespace before matching on them.
                meta.keywords
                    .iter()
                    .find(|k2| k2.name == k)
                    .map(|k2| k2.value.trim_matches('\'').trim().to_string())
            };
            let expt = kw("EXPTIME")
                .or_else(|| kw("EXPOSURE"))
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            let typ = kw("IMAGETYP").unwrap_or_default();
            let filt = kw("FILTER").or_else(|| kw("FILTERID")).unwrap_or_default();
            if !typ.is_empty() && !matches!(typ.as_str(), "LIGHT" | "Light" | "LightFrame" | "OBJECT") {
                return Err(format!("{}: not a light frame ({typ})", f.display()));
            }
            if let Some(p) = &a.pick {
                if !filt.is_empty() && !filt.eq_ignore_ascii_case(p) {
                    return Err(format!("{}: FILTER={filt} but --pick {p}", f.display()));
                }
            }
            Ok((expt, img, meta))
        })
        .collect();
    let loaded = loaded?;
    // keep every frame header: the product header is aggregated from them the same
    // way Python's `_aggregate_fits_keywords` / `_aggregate_properties` do
    let metas: Vec<XisfMeta> = loaded.iter().map(|(_, _, m)| m.clone()).collect();
    let (expts, full): (Vec<f64>, Vec<Img>) =
        loaded.into_iter().map(|(e, i, _)| (e, i)).unzip();
    let t_read = t.elapsed().as_secs_f32();
    let t_med = median_of(&expts.iter().map(|v| *v as f32).collect::<Vec<_>>()) as f64;
    println!("[帧] 读 {:.2}s  曝光中位 {t_med}s  内部归一 {EXPTIME_REF}s", t_read);

    // ---- crop centre ------------------------------------------------------
    // Two different crops share the flag.  On an already-aligned 1:1 product it
    // is a window on every *input* frame (bit-for-bit the old path).  On a
    // drizzled / `--canvas-from` product the canvas is built from whole frames
    // and the window is cut out of the *output* raster at the very end, exactly
    // like `crop_window` does below — so the frames must stay whole here.
    let (fh, fw) = (full[0].h, full[0].w);
    let crop_win = crop_on_output(a);
    let crop = if crop_win || a.crop == 0 { 0 } else { a.crop.min(fh).min(fw) };
    let (cy, cx) = center.unwrap_or((fh / 2, fw / 2));
    if crop_win {
        println!(
            "[裁] --crop {} 作用于输出栅格：输入帧整幅参与叠加，出图后按画布坐标切 {}x{}",
            a.crop, a.crop, a.crop
        );
    } else {
        println!("[裁] 中心 ({cy},{cx})  窗口 {crop}x{crop}");
    }

    let (h, w) = if crop == 0 { (fh, fw) } else { (crop, crop) };
    let y0 = if crop == 0 { 0 } else { (cy as i64 - crop as i64 / 2).max(0).min((fh - crop) as i64) as usize };
    let x0 = if crop == 0 { 0 } else { (cx as i64 - crop as i64 / 2).max(0).min((fw - crop) as i64) as usize };
    let mut frames: Vec<Img> = Vec::with_capacity(full.len());
    let mut fpaths: Vec<PathBuf> = files.clone();
    let mut skies: Vec<f32> = Vec::with_capacity(full.len());
    let mut sigmas: Vec<f32> = Vec::with_capacity(full.len());
    let mut mosaics: Vec<Img> = Vec::new();
    let raw = raw_cfa(a, ch);
    let vng_debayer = pattern.is_some() && a.cfa_debayer.trim().eq_ignore_ascii_case("vng");
    if let (Some(pat), Some(c)) = (pattern, ch) {
        if raw {
            println!("[CFA] 通道 {c}：真 CFA 采样，只投 {c} 的原始格点（插值只用于测光/定心）");
        } else if vng_debayer {
            println!("[CFA] 通道 {c}：{pat} 相位拆分 + VNG 拆色（真样本保留，其余按色差重建）");
        } else {
            println!("[CFA] 通道 {c}：{pat} 相位拆分（真样本保留，其余按同色 3x3 归一均值填充）");
        }
    }
    let built: Result<Vec<(Img, f32, f32, Option<Img>)>, String> = full
        .par_iter()
        .enumerate()
        .map(|(i, src)| {
            let mut d = src.crop(x0, y0, w, h);
            let k = (EXPTIME_REF / expts[i]) as f32;
            if (k - 1.0).abs() > 1e-9 {
                for v in &mut d.d {
                    *v *= k;
                }
            }
            // Python measures the sky/sigma on the stored mosaic, before demosaic.
            let sky = median_strided(&d, 4);
            let sig = noise_sigma(&d);
            if let (Some(pat), Some(c)) = (pattern, ch) {
                let plane = if vng_debayer {
                    // See `cfa::debayer_vng`: dcraw `vng_interpolate`.  Only the
                    // requested channel is materialised, but the bilinear base
                    // still has to be built for the gradients, so a CFA run pays
                    // the VNG cost once per channel.
                    cfa::vng_plane(&d, pat, c, y0, x0)
                        .map_err(|e| format!("CFA vng plane {}: {e}", files[i].display()))?
                } else {
                    cfa::plane(&d, pat, c, y0, x0)
                        .map_err(|e| format!("CFA plane {}: {e}", files[i].display()))?
                };
                let mosaic = if raw { Some(d) } else { None };
                Ok((plane, sky, sig, mosaic))
            } else {
                Ok((d, sky, sig, None))
            }
        })
        .collect();
    for (img, sky, sig, mosaic) in built? {
        frames.push(img);
        skies.push(sky);
        sigmas.push(sig);
        if let Some(m) = mosaic {
            mosaics.push(m);
        }
    }
    drop(full);
    // ---- prepared-frame store (Python `prepare_frames` memmap) -------------
    // Python always lands the cropped/demosaiced frames in a `.dat` under
    // `frames_dir` (or a drive with room) and reads them back.  The Rust core
    // keeps them in RAM; when the user names a directory we still write the
    // exact same payload there, read it back so the store really is the source,
    // and delete it at the end unless `--keep-frames` asks for it.
    let mut _frame_store: Option<FrameStore> = None;
    if let Some(dir) = &a.frames_dir {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        let p = dir.join(format!("pws_frames_{h}x{w}_{}_{}.dat", frames.len(), std::process::id()));
        let need = frames.len() * h * w * 4;
        {
            use std::io::Write as _;
            let mut f = std::fs::File::create(&p).map_err(|e| format!("create {}: {e}", p.display()))?;
            for fr in &frames {
                let bytes: &[u8] = bytemuck::cast_slice(&fr.d);
                f.write_all(bytes).map_err(|e| format!("write {}: {e}", p.display()))?;
            }
        }
        println!(
            "[帧] {} 帧  {}x{}  需 {:.2} GiB  memmap {}",
            frames.len(),
            w,
            h,
            need as f64 / (1u64 << 30) as f64,
            p.display()
        );
        let bytes = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        if bytes.len() == need {
            for (i, fr) in frames.iter_mut().enumerate() {
                let o = i * h * w * 4;
                fr.d.copy_from_slice(bytemuck::cast_slice(&bytes[o..o + h * w * 4]));
            }
        } else {
            println!("[帧] 帧存储回读长度不符（{} vs {need}），继续用内存副本", bytes.len());
        }
        _frame_store = Some(FrameStore { path: p, keep: a.keep_frames });
    }
    let sig_med = median_of(&sigmas);
    let sky_med_pre = median_of(&skies);
    // ---- 逐帧加性背景梯度（bggrad.py 语义：块中位 → 低阶面 → 减模型）----------
    if a.bgdeg > 0 {
        let tb = Instant::now();
        let mut rs: Vec<f32> = Vec::new();
        let mut amps: Vec<f32> = Vec::new();
        let mut ramp_warned = false;
        for d in frames.iter_mut() {
            // `bg_r > 0` 时用「低阶面 + 径向偶次项」的模型（Python bggrad.py:86-153，
            // fit_grid 的 rdeg 分支），否则原样走 flatten。
            if a.bg_r > 0.0 {
                if let Some((amp, resid, ramp)) =
                    dwt_rs::pws::bg_radial_subtract(d, a.bgdeg, a.bg_r as usize)
                {
                    if !ramp_warned {
                        println!("[背景] bg_r={} 径向项 |rc|={:.6e}", a.bg_r, ramp);
                        ramp_warned = true;
                    }
                    rs.push(resid);
                    amps.push(amp);
                }
            } else if let Some(f) = bggrad::flatten(d, a.bgdeg) {
                rs.push(f.resid as f32);
                amps.push(f.amp as f32);
            }
        }
        if !rs.is_empty() {
            let rmed = median_of(&rs);
            let rmax = rs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let amax = amps.iter().cloned().fold(0.0f32, f32::max);
            println!(
                "[背景] 逐帧梯度：{}阶 32px 中值块，{}/{} 帧拟合成功，残差中位 {:.2}% 最大 {:.2}%，梯度幅度最大 {:.2}%（{:.2}s）",
                a.bgdeg, rs.len(), frames.len(),
                100.0 * rmed / sky_med_pre.max(1e-30),
                100.0 * rmax / sky_med_pre.max(1e-30),
                100.0 * amax / sky_med_pre.max(1e-30),
                tb.elapsed().as_secs_f32()
            );
        }
    }
    // sky anchor = the frame closest to the median sky, then flatten to it
    let sky_med = median_of(&skies);
    let anchor = (0..skies.len())
        .min_by(|&i, &j| (skies[i] - sky_med).abs().total_cmp(&(skies[j] - sky_med).abs()))
        .unwrap();
    let sky0 = skies[anchor];
    for (i, d) in frames.iter_mut().enumerate() {
        let off = skies[i] - sky0;
        if off != 0.0 {
            for v in &mut d.d {
                *v -= off;
            }
        }
    }
    println!("[天] 天空基准 {sky0:.6e}  噪声中位 {sig_med:.6e}  归一 {:.2}s", t.elapsed().as_secs_f32());

    // ---- 卫星拖尾：整帧剔除（core/pws.py:3460-3488）------------------------
    // 放在逐帧星点/FWHM 统计之前：命中帧不进 fmed/C、不进权重表，也不参与配准与
    // 叠加。Python 那边的等价物是 `fwhms[_tdrop]=NaN` + `keep=False` + `n_keep-1`。
    // 为什么不能只降权：`strip_weights` 逐像素归一 mean_i(W)=1，某个画布像素只有
    // 这一帧覆盖时分母只剩它自己，标量权重被整体约掉，拖尾照样留痕（Python 注释里
    // 实测只压掉 16%）。
    let mut probe_req = a.ref_frame.or(a.seed_frame);
    if a.trail_drop {
        let t_tr = Instant::now();
        let hits: Vec<Option<(usize, f32)>> = frames
            .par_iter()
            .map(|f| {
                let (px, ln) = dwt_rs::trail::trail_pixels(f);
                (ln > 0.0).then_some((px, ln))
            })
            .collect();
        let hit_idx: Vec<usize> = (0..hits.len()).filter(|&i| hits[i].is_some()).collect();
        if hit_idx.is_empty() {
            println!(
                "[C] 未检出卫星拖尾（{} 帧全干净）  {:.1}s",
                frames.len(),
                t_tr.elapsed().as_secs_f32()
            );
        } else {
            let n_total = frames.len();
            let parts: Vec<String> = hit_idx
                .iter()
                .map(|&i| format!("#{i}（长 {:.0}px）", hits[i].expect("hit").1))
                .collect();
            println!(
                "[C] 卫星拖尾：剔除帧 {}  参与 {}/{}  {:.1}s",
                parts.join(" "),
                n_total - hit_idx.len(),
                n_total,
                t_tr.elapsed().as_secs_f32()
            );
            // 整帧不参与：frames/skies/sigmas/mosaics 同步收缩，索引仍然对齐
            let keep: Vec<usize> = (0..n_total).filter(|&i| hits[i].is_none()).collect();
            let mut src: Vec<Option<Img>> =
                std::mem::take(&mut frames).into_iter().map(Some).collect();
            frames = keep.iter().map(|&i| src[i].take().expect("frame taken twice")).collect();
            fpaths = keep.iter().map(|&i| fpaths[i].clone()).collect();
            skies = keep.iter().map(|&i| skies[i]).collect();
            sigmas = keep.iter().map(|&i| sigmas[i]).collect();
            if !mosaics.is_empty() {
                let mut ms: Vec<Option<Img>> =
                    std::mem::take(&mut mosaics).into_iter().map(Some).collect();
                mosaics =
                    keep.iter().map(|&i| ms[i].take().expect("mosaic taken twice")).collect();
            }
            // --ref-frame/--seed-frame 是原始编号：换到新下标（被剔掉就回退到自动）
            probe_req = probe_req.and_then(|i| keep.iter().position(|&k| k == i));
            println!(
                "[筛选] 卫星拖尾帧不参与叠加：{}/{} 帧  （{}）",
                hit_idx.len(),
                n_total,
                hit_idx.iter().map(|i| format!("#{i}")).collect::<Vec<_>>().join(" ")
            );
        }
    }
    if let Some(dir) = &a.dump_frames {
        let _ = std::fs::create_dir_all(dir);
        for (i, d) in frames.iter().enumerate() {
            let p = std::path::Path::new(dir).join(format!("fr{i}.npy"));
            let _ = dwt_rs::xisf::write_npy_f32(&p, &d.d, d.h, d.w);
        }
    }

    // ---- per-frame quality ------------------------------------------------
    let t = Instant::now();
    // Star tables of every frame, built once.  A 120-star table is exactly the
    // prefix of the 400-star one (the detector sorts candidates by peak and then
    // greedily isolates them), so a single 400-star table per frame serves the
    // quality probe search, the per-frame PSF measure and the canvas
    // registration.  Building it serially three times was the single largest
    // cost in the pipeline.
    let mut fstars: Vec<Vec<(usize, usize)>> = Vec::new();
    let (mut probe, stars, mut fwhms): (usize, Vec<(usize, usize)>, Vec<f32>) =
        if let Some(sh) = share {
            (sh.probe, sh.stars.clone(), sh.fwhms.clone())
        } else {
            // the star table must come from a single frame: these frames are dithered by
            // several px, so a median stack blurs the PSF cores into the noise.
            let want400 = a.geom.is_none() && a.canvas_from.is_some();
            if want400 {
                fstars = frames.par_iter().map(|f| build_star_table(f, 400, 26, 25.0)).collect();
            }
            let probe = match probe_req {
                Some(i) => i.min(frames.len() - 1),
                None => {
                    let mut best = (0usize, 0usize);
                    if fstars.is_empty() {
                        for (i, f) in frames.iter().enumerate() {
                            let k = build_star_table(f, 120, 26, 25.0).len();
                            if k > best.1 {
                                best = (i, k);
                            }
                        }
                    } else {
                        for (i, t) in fstars.iter().enumerate() {
                            let k = t.len().min(120);
                            if k > best.1 {
                                best = (i, k);
                            }
                        }
                    }
                    best.0
                }
            };
            let mut stars = if fstars.is_empty() {
                build_star_table(&frames[probe], 120, 26, 25.0)
            } else {
                fstars[probe].clone()
            };
            stars.truncate(120);
            println!("[星表] 探针帧 #{probe} 上检出 {} 颗", stars.len());
            // Python `c_star` only subsamples the table used for the per-frame
            // PSF probe (`_cs`); registration still uses the full table.
            let mut cstars = stars.clone();
            if a.c_star > 0 && cstars.len() > a.c_star {
                let step = (cstars.len() / a.c_star).max(1);
                cstars = cstars.iter().copied().step_by(step).take(a.c_star).collect();
                println!("[C] 星点池按 --c-star {} 抽样：步长 {step}，保留 {} 颗", a.c_star, cstars.len());
            }
            let fwhms: Vec<f32> = if a.per_frame_stars {
                let own: Vec<Vec<(usize, usize)>> = if fstars.is_empty() {
                    frames.par_iter().map(|f| build_star_table(f, 120, 26, 25.0)).collect()
                } else {
                    fstars
                        .iter()
                        .map(|t| {
                            let mut v = t.clone();
                            v.truncate(120);
                            v
                        })
                        .collect()
                };
                frames
                    .par_iter()
                    .zip(own.par_iter())
                    .map(|(f, o)| {
                        let cs: Vec<(usize, usize)> = if a.c_star > 0 && o.len() > a.c_star {
                            let step = (o.len() / a.c_star).max(1);
                            o.iter().copied().step_by(step).take(a.c_star).collect()
                        } else {
                            o.clone()
                        };
                        measure_fwhm_search(f, &cs, 16, a.fwhm_search)
                    })
                    .collect()
            } else {
                frames
                    .par_iter()
                    .map(|f| measure_fwhm_search(f, &cstars, 16, a.fwhm_search))
                    .collect()
            };
            (probe, stars, fwhms)
        };
    // Same stride subsample Python keeps in `_cs`; `fwhms` was measured on it,
    // so the per-tile sharpness map indexes exactly these stars.
    let cstars: Vec<(usize, usize)> = {
        let mut v = stars.clone();
        if a.c_star > 0 && v.len() > a.c_star {
            let step = (v.len() / a.c_star).max(1);
            v = v.iter().copied().step_by(step).take(a.c_star).collect();
        }
        v
    };

    // ---- frame-to-frame registration --------------------------------------
    // Python's `measure_shifts` (core/drizzle.py) detects stars on every frame,
    // votes for the translation, then refines a similarity fit.  Same here.
    // `--canvas-from` names the product we must reproduce, so it defines both the
    // output grid and the geometry: without an external solution (--geom) every
    // frame is registered against its pixels directly.  The old behaviour solved
    // frame-to-frame and only borrowed the reference's *size*, which leaves the
    // mosaic in the probe frame's orientation (a few tenths of a degree away)
    // and shifts the whole field by tens of pixels.
    let mut canvas_img: Option<Img> = None;
    // 画布来自 `W×H` 文本（不是参考产品）：只定栅格，不参与配准、也不激活
    // 「参考产品固定网格」那条分支。
    let mut size_only = false;
    let canvas: Option<(usize, usize)> = if share.is_some() {
        // Geometry comes from the shared G-channel solution.  Passing the plan
        // size here would trip the "--canvas-from needs registration" branch and
        // silently turn a mean stack into a drizzle at a different scale.
        None
    } else { match &a.canvas_from {
        // `W×H` 文本形态：画布就是这个尺寸，不读文件、不拿它当配准参考。
        // 与 GUI「输出网格」的同一个字段同义（`dwt_rs::canvas::canvas_spec`）。
        Some(p) if matches!(dwt_rs::canvas::canvas_spec(p), dwt_rs::canvas::CanvasSpec::Size(..)) => {
            let (w, h) = match dwt_rs::canvas::canvas_spec(p) {
                dwt_rs::canvas::CanvasSpec::Size(w, h) => (w, h),
                _ => unreachable!(),
            };
            println!("[画布] 输出网格 = 指定尺寸 {w}x{h}");
            size_only = true;
            Some((w, h))
        }
        Some(p) => {
            let (m, mut im) = dwt_rs::xisf::read_xisf(std::path::Path::new(p))
                .map_err(|e| format!("--canvas-from {p}: {e}"))?;
            println!("[画布] 参考 {p}  {}x{}", im.w, im.h);
            let _ = m;
            // NaN border pixels (uncovered canvas) poison the star table; the
            // canvas is only used for geometry, so replace them with the sky.
            let finite: Vec<f32> = im.d.iter().copied().filter(|v| v.is_finite()).collect();
            if finite.len() != im.d.len() && !finite.is_empty() {
                let sky = median_of(&finite);
                for v in &mut im.d {
                    if !v.is_finite() {
                        *v = sky;
                    }
                }
            }
            let sz = (im.w, im.h);
            canvas_img = Some(im);
            Some(sz)
        }
        None => None,
    } };
    let mut register = match a.register {
        Some(v) => v,
        None => !a.aligned,
    };
    // `--canvas-from` names a reference stacked product, which can only be
    // reproduced on the same grid when the frames are actually placed with a
    // similarity transform; silently falling back to a plain mean would emit a
    // different region, which is exactly what the flag exists to prevent.
    if canvas.is_some() && !size_only && !register {
        println!("[画布] --canvas-from 需要配准；已自动启用 --register 1");
        register = true;
    }
    // A registered crop no longer needs a special case here: `crop_on_output`
    // above decides *where* the window is taken, and the drz branch applies it to
    // the output plan as a pure grid-origin translation (see `Plan::crop_window`).
    let mut sims: Vec<Sim> = if let Some(sh) = share {
        sh.sims.clone()
    } else {
        vec![Sim::identity(); frames.len()]
    };
    // Which frames were actually anchored to the reference geometry.  A frame
    // that cannot be solved is *excluded* from the stack rather than parked at a
    // median offset: parking hundreds of blurred copies of the same field on top
    // of the good frames washes out the fine structures the stack exists to keep.
    let mut anchored: Vec<bool> = vec![true; frames.len()];
    let mut canvas_anchored = false;

    // ---- geometry auto-discovery (Python `core/xdrz.py`) -------------------
    // 「几何目录」留空 = 自动：素材目录（或它上一级，例如 `calibrated` 旁边的
    // `registered`）里有 WBPP 的 `.xdrz` 就自动启用。GUI 的空框同义。
    // `DWT_XDRZ_AUTO=0` 可关掉。
    let xdrz_auto: Option<String> = if a.xdrz.is_some() {
        None
    } else if canvas_img.is_some() {
        // 输出网格填的是一份成品（`.xisf`）：要的是「和它同栅格」，也就是把每帧
        // 直接对齐到那份成品的星场上。.xdrz 给的是相对 WBPP 参考帧的几何，少了
        // 参考帧自己的朝向（实测 HFG1-3 差了 0.2° 旋转 + 十几个像素平移），
        // 于是成品会整体错位——所以这条路上不自动加载 `.xdrz`。显式 `--xdrz`
        // 仍然优先（上面那支），脚本要 WBPP 几何时照旧可用。
        println!("[几何] 输出网格是参考产品：直接对齐它的栅格，跳过 .xdrz 自动加载");
        None
    } else if std::env::var("DWT_XDRZ_AUTO").map(|v| v != "0").unwrap_or(true) {
        fpaths
            .first()
            .and_then(|f0| {
                let d0 = std::path::Path::new(f0).parent()?;
                dwt_rs::feat::find_xdrz_dir(d0)
                    .or_else(|| d0.parent().and_then(|g| dwt_rs::feat::find_xdrz_dir(g)))
            })
            .map(|p| {
                println!("[几何] 自动加载 {}", p.display());
                p.to_string_lossy().into_owned()
            })
    } else {
        None
    };
    let xdrz_arg: Option<String> = a.xdrz.clone().or(xdrz_auto);
    // 自动发现的目录可能只覆盖少数帧（素材目录里零散几份 `.xdrz`）：覆盖率不到
    // 一半就当没找到，回退星点配准——否则那几百个没配对的帧会被整批排除。
    let xdrz_arg: Option<String> = match xdrz_arg {
        Some(p) if a.xdrz.is_none() => match dwt_rs::feat::xdrz_for(&fpaths, std::path::Path::new(&p)) {
            Ok((t, _)) => {
                let n = t.iter().filter(|e| e.is_some()).count();
                let probe_ok = t.get(probe).map(|e| e.is_some()).unwrap_or(false);
                if n == 0 || !probe_ok {
                    println!("[几何] 自动加载的 .xdrz 里没有可用条目，改用星点配准");
                    None
                } else if n * 2 < fpaths.len() {
                    println!(
                        "[几何] 自动加载的 .xdrz 只覆盖 {n}/{} 帧，改用星点配准",
                        fpaths.len()
                    );
                    None
                } else {
                    Some(p)
                }
            }
            // 自动发现只是"猜"目录（素材可能躺在 `H:\Temp` 这类杂物堆里），
            // 读不出来/对不上帧名时退回星点配准，不中断整次叠加；显式 --xdrz
            // 仍按错误处理，用户得知道参数给错了。
            Err(e) => {
                println!("[几何] 自动加载的 .xdrz 不可用（{e}），改用星点配准");
                None
            }
        },
        other => other,
    };

    // ---- alignment cache (Python core/cache.py) ----------------------------
    // Keyed on the frame signatures plus every option that changes the solve;
    // the second run skips the star-to-star registration entirely.
    let cache_root = dwt_rs::feat::cache_root(a.cache_dir.as_deref());
    let cache_on = dwt_rs::feat::cache_enabled(a.cache)
        && register
        && share.is_none()
        && a.geom.is_none()
        && xdrz_arg.is_none();
    let cache_key = if cache_on {
        let extra = vec![
            ("crop".to_string(), a.crop.to_string()),
            ("center".to_string(), format!("{:?}", center)),
            ("limit".to_string(), a.limit.to_string()),
            ("seed".to_string(), format!("{}", probe)),
            ("n_star".to_string(), a.c_star.to_string()),
            ("aligned".to_string(), "0".to_string()),
            ("canvas".to_string(), a.canvas_from.clone().unwrap_or_default()),
        ];
        Some(dwt_rs::feat::frames_key(&fpaths, &extra))
    } else {
        None
    };
    let mut cache_hit = false;
    if let Some(k) = cache_key.as_ref() {
        match dwt_rs::feat::AlignCache::load(&cache_root, k) {
            Ok(c) if c.n() == frames.len() => {
                sims = c.to_sims();
                anchored = c.keep.clone();
                cache_hit = true;
                println!(
                    "[缓存] 命中 {}/{} 帧（{}）；跳过测位移。要重测请加 --cache 0 或设 DWT_CACHE_OFF=1",
                    c.keep.iter().filter(|v| **v).count(),
                    frames.len(),
                    cache_root.display()
                );
            }
            Ok(c) => println!(
                "[缓存] 记录的帧数对不上（{} vs {}），作废重算",
                c.n(),
                frames.len()
            ),
            Err(e) => println!("[缓存] 未命中：{e}"),
        }
    }

    if register && share.is_none() && !cache_hit {
        let t = Instant::now();
        // `--canvas-from` without `--geom`: solve each frame against the reference
        // product itself, so the transforms are already expressed on the output
        // grid and no bbox rebase is needed.
        if let Some(xp) = xdrz_arg.as_deref() {
            // WBPP `.xdrz`: the PI alignment matrix gives a per-frame geometry.
            // Python refines each frame against its own stars; the guess is
            // projected through the probe frame so every transform lands on the
            // same canvas.
            let (table, bad) = dwt_rs::feat::xdrz_for(&fpaths, std::path::Path::new(xp))?;
            let n_ok = table.iter().filter(|e| e.is_some()).count();
            println!("[xdrz] 读入 {n_ok} 份几何数据（{}）", std::path::Path::new(xp).display());
            if bad > 0 {
                println!("[xdrz] {bad} 份无法解析，已跳过");
            }
            let ep = table
                .get(probe)
                .and_then(|e| e.clone())
                .ok_or_else(|| format!("探针帧 #{} 在 .xdrz 里没有对应条目", probe))?;
            // PI writes `src = M · ref`, so `Mi = inv(M)` maps reference pixels to
            // frame pixels and *is* the `Sim` this code passes to drizzle
            // (`q = k·R(θ)·p + u`, `drizzle.rs`: `cx = s*(k*(ct*x - st*y) + ux) + ox`).
            // Frame -> probe is therefore `Mp⁻¹ · Mi_i`; the previous code used
            // `-u` and `si⁻¹∘sp`, i.e. the opposite order, which put 335 of 393
            // frames tens to thousands of pixels off.
            let sp = Sim { ux: ep.ux, uy: ep.uy, theta: ep.theta, k: ep.k, rms: 0.0, n: 0 };
            let pc = dwt_rs::register::centroids(&frames[probe], &stars, 8);
            let mut refined = 0usize;
            let mut direct = 0usize;
            for i in 0..frames.len() {
                match table.get(i).and_then(|e| e.clone()) {
                    Some(e) => {
                        if i == probe {
                            sims[i] = Sim::identity();
                            continue;
                        }
                        let si = Sim { ux: e.ux, uy: e.uy, theta: e.theta, k: e.k, rms: 0.0, n: 0 };
                        // frame -> probe, straight into drizzle; its inverse is the
                        // initial guess that projects probe stars onto this frame.
                        let to_canvas = sp.inverse().compose(&si);
                        let guess = to_canvas.inverse();
                        match dwt_rs::feat::refine_sim(&frames[i], &pc, &guess) {
                            Some(r) => {
                                sims[i] = r;
                                refined += 1;
                            }
                            None => {
                                sims[i] = to_canvas;
                                direct += 1;
                            }
                        }
                    }
                    None => {
                        anchored[i] = false;
                        println!("[xdrz] 帧{i} 在 .xdrz 里无配对，排除出叠加");
                    }
                }
            }
            println!(
                "[drizzle] 几何初值来自 WBPP .xdrz（逐帧用本帧星点精修）：精修 {refined} 帧，直接用初值 {direct} 帧"
            );
            canvas_anchored = true;
        } else if a.geom.is_none() {
            if let Some(cim) = canvas_img.as_ref() {
                let cstars = build_star_table(cim, 400, 26, 25.0);
                let refc = dwt_rs::register::centroids(cim, &cstars, 8);
                println!("[配准] 参考画布星表 {} 颗", refc.len());
                if refc.len() < 8 {
                    return Err("参考画布上找不到足够的星，无法把帧锚定到参考网格".to_string());
                }
                // The reference product may be a drizzle master whose pixel grid is
                // finer than the input frames (a 2x `PWS_dwt-*` master, say).  Match
                // in *frame* units, then scale the similarity up to canvas units —
                // Python's `matchref.align` k / `_inv` composition in core/pws.py.
                let ratio = if frames[0].w > 0 {
                    cim.w as f32 / frames[0].w as f32
                } else {
                    1.0
                };
                let ratio = if ratio.is_finite() && ratio > 0.0 { ratio } else { 1.0 };
                let refc: Vec<(f32, f32, f32)> =
                    refc.iter().map(|&(x, y, a)| (x / ratio, y / ratio, a)).collect();
                if (ratio - 1.0).abs() > 1e-6 {
                    println!("[配准] 参考画布是帧的 {ratio:.3}× 网格，相似变换按此换算");
                }
                let mut placed: Vec<dwt_rs::register::Sim> = Vec::new();
                // Reuse the tables built for the quality pass; only fall back to
                // building them here when that pass did not run the 400-star path.
                let own_tables: Vec<Vec<(usize, usize)>> = if fstars.len() == frames.len() {
                    Vec::new()
                } else {
                    frames.par_iter().map(|f| build_star_table(f, 400, 26, 25.0)).collect()
                };
                let centres: Vec<Vec<(f32, f32, f32)>> = (0..frames.len())
                    .into_par_iter()
                    .map(|i| {
                        let own: &[(usize, usize)] =
                            if own_tables.is_empty() { &fstars[i] } else { &own_tables[i] };
                        dwt_rs::register::centroids(&frames[i], own, 8)
                    })
                    .collect();
                // The vote grid is integer pixels, so a faint frame occasionally
                // returns no inlier set at the nominal search radius; widen it
                // before giving up on the frame.
                // Nights of the same target can be offset by hundreds of pixels
                // (the reference product may be a mosaic from another night), so
                // the vote radius covers most of a frame; the vote is sparse, so a
                // wide radius costs no more than a narrow one.
                //
                // The direct fit is a pure function of (refc, centres[i]), so all
                // frames are solved up front in parallel.  The chain fallback below
                // still runs in frame order: it reads the neighbours' placements.
                let wide = 0.75 * frames[0].w.max(frames[0].h) as f32;
                let directs: Vec<Option<dwt_rs::register::Sim>> = centres
                    .par_iter()
                    .map(|c| {
                        let mut got = None;
                        for ms in [wide, 0.5 * wide] {
                            if let Some(s) = dwt_rs::register::estimate(&refc, c, ms) {
                                got = Some(s);
                                break;
                            }
                        }
                        // A similarity supported by only a handful of star pairs is a
                        // false peak.  Refusing it is what keeps junk placements out of
                        // the stack: the reference matcher needs a comparable inlier set,
                        // and a frame that cannot earn one has no honest place here.
                        // A direct fit is only trusted when a real inlier set supports
                        // it; the triangle matcher routinely returns 200+ matches at
                        // rms<1 px for these frames, so `n>=40, rms<=1.0` costs nothing
                        // and keeps the rare 15-pair junk solution out of the stack.
                        got.filter(|s| s.rms <= 1.0 && s.n >= 40).map(|s| dwt_rs::register::Sim {
                            ux: s.ux * ratio,
                            uy: s.uy * ratio,
                            theta: s.theta,
                            k: s.k * ratio,
                            rms: s.rms * ratio,
                            n: s.n,
                        })
                    })
                    .collect();
                for i in 0..frames.len() {
                    let c = centres[i].clone();
                    let direct = directs[i];
                    // Chain fallback (Python's `[位移] 三角配准兜底救回`): a frame
                    // that cannot be matched against the reference product is first
                    // matched against its nearest already-placed neighbour and the
                    // transform is composed onto the canvas.  Neighbours in time see
                    // the same field with a few pixels of dither, so this is the
                    // reliable path for a night whose pointing is far off.
                    let chained = if direct.is_none() && !placed.is_empty() {
                        let mut best: Option<dwt_rs::register::Sim> = None;
                        for step in 1..=12usize {
                            for j in [i.checked_sub(step), Some(i + step)] {
                                let Some(j) = j else { continue };
                                if j >= frames.len() || !anchored[j] {
                                    continue;
                                }
                                let wide = 0.5 * frames[0].w.max(frames[0].h) as f32;
                                if let Some(rel) = dwt_rs::register::estimate(&centres[j], &c, wide) {
                                    if rel.rms <= 1.0 && rel.n >= 30 {
                                        best = Some(sims[j].compose(&rel));
                                        break;
                                    }
                                }
                            }
                            if best.is_some() {
                                break;
                            }
                        }
                        best
                    } else {
                        None
                    };
                    let s = match direct.or(chained) {
                        Some(s) => s,
                        None => {
                            if placed.is_empty() {
                                return Err(format!(
                                    "帧{i} 无法与参考画布匹配（星点 {}），且此前没有可用的解，拒绝用错位的几何出图",
                                    c.len()
                                ));
                            }
                            // Leave it out of the stack: a frame whose star field is
                            // not on the reference grid cannot be placed honestly, and
                            // Python's bad placements land off-canvas for the same
                            // reason — they contribute nothing either way.
                            anchored[i] = false;
                            println!(
                                "[配准] 帧{i} 无法与参考画布匹配（星点 {}），排除出叠加",
                                c.len()
                            );
                            dwt_rs::register::Sim::identity()
                        }
                    };
                    println!(
                        "[配准] 帧{i} →画布  dx={:+.2} dy={:+.2} rot={:+.3}deg k={:.5} 匹配{} rms={:.2}px",
                        s.ux, s.uy, s.theta, s.k, s.n, s.rms
                    );
                    sims[i] = s;
                    placed.push(s);
                }
                canvas_anchored = true;
                println!(
                    "[配准] {} 帧锚定到参考画布，用时 {:.2}s",
                    frames.len(),
                    t.elapsed().as_secs_f32()
                );
            }
        }
        if !canvas_anchored {
            let refc = dwt_rs::register::centroids(&frames[probe], &stars, 8);
            // Adjudicate `theta` against `theta+180` on held-out stars instead of
            // taking whichever solution happens to keep the most inliers: a
            // meridian flip is a real 176..179 deg solution and must survive, a
            // coincidental asterism match must not (see register::estimate_decided).
            let mut prior_theta = 0.0f32;
            let mut dropped: Vec<(usize, String)> = Vec::new();
            for (i, f) in frames.iter().enumerate() {
                if i == probe {
                    continue;
                }
                let own = build_star_table(f, 120, 26, 25.0);
                let c = dwt_rs::register::centroids(f, &own, 8);
                let d = dwt_rs::register::estimate_decided(
                    &refc,
                    &c,
                    64.0,
                    (f.w as f32, f.h as f32),
                    Some(prior_theta),
                );
                match d.sim {
                    Some(s) => {
                        let ev: Vec<String> = d
                            .hyps
                            .iter()
                            .map(|h| format!("{} {}/{}", h.label, h.n_hold, fmt_px(h.rms_hold)))
                            .collect();
                        let ch = d.chosen.map(|k| d.hyps[k]).unwrap_or(d.hyps[0]);
                        println!(
                            "[配准] 帧{i}  dx={:+.2} dy={:+.2} rot={:+.3}deg k={:.5} 匹配{} rms={:.2}px 留出{}/{}px 假设[{}]",
                            s.ux,
                            s.uy,
                            s.theta,
                            s.k,
                            s.n,
                            s.rms,
                            ch.n_hold,
                            fmt_px(ch.rms_hold),
                            ev.join(" ")
                        );
                        sims[i] = s;
                        prior_theta = s.theta;
                    }
                    None => {
                        println!("[配准] 帧{i} 排除：{}", d.reason);
                        anchored[i] = false;
                        dropped.push((i, d.reason));
                    }
                }
            }
            // Everything was solved relative to the probe frame; rebase onto the
            // requested reference frame (Python's `measure_shifts(ref=...)`).
            let r = probe;
            if !sims[r].is_identity() {
                let inv = sims[r].inverse();
                for s in sims.iter_mut() {
                    *s = s.compose(&inv);
                }
            }
            let tmax = sims.iter().map(|s| s.theta.abs()).fold(0.0f32, f32::max);
            let kmax = sims.iter().map(|s| (s.k - 1.0).abs()).fold(0.0f32, f32::max);
            let solved = frames.len() - dropped.len();
            println!(
                "[配准] {} 帧，成功 {solved}，排除 {}，最大旋转 {tmax:.3}deg  最大尺度偏差 {kmax:.2}  用时 {:.2}s",
                frames.len(),
                dropped.len(),
                t.elapsed().as_secs_f32()
            );
            for (i, why) in &dropped {
                println!("[配准] 排除明细：帧{i} {why}");
            }
            // A per-frame 180 deg flip is legitimate (meridian flip), and a
            // cross-night run can change pixel scale by a couple of percent, so
            // absolute rotation/scale are diagnostics only.  What must not pass
            // is geometry that is not a similarity at all.
            let broken = sims
                .iter()
                .filter(|s| {
                    !s.theta.is_finite()
                        || !s.k.is_finite()
                        || s.k < 0.5
                        || s.k > 2.0
                        || s.ux.is_nan()
                        || s.uy.is_nan()
                })
                .count();
            if broken > 0 {
                return Err(format!("{broken} 帧的相似变换非法（旋转/尺度/平移非有限值或越界），拒绝出图"));
            }
        }
        if let Some(k) = cache_key.as_ref() {
            let ac = dwt_rs::feat::AlignCache::from_sims(&sims, &anchored);
            match ac.save(&cache_root, k) {
                Ok(()) => println!("[缓存] 已保存配准结果（{} 帧 → {}）", ac.n(), cache_root.display()),
                Err(e) => println!("[缓存] 保存失败：{e}"),
            }
        }
    }

    // --geom: reuse an externally solved registration (used to attribute a parity
    // difference to the registration solution versus the rest of the pipeline).
    if let Some(p) = &a.geom {
        let txt = std::fs::read_to_string(p).map_err(|e| format!("--geom {p}: {e}"))?;
        for line in txt.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() < 5 || f[0].starts_with('#') {
                continue;
            }
            let i: usize = f[0].parse().map_err(|_| "bad --geom index".to_string())?;
            if i >= sims.len() {
                continue;
            }
            let dx: f32 = f[1].parse().map_err(|_| "bad dx".to_string())?;
            let dy: f32 = f[2].parse().map_err(|_| "bad dy".to_string())?;
            let th: f32 = f[3].parse().map_err(|_| "bad theta".to_string())?;
            let k: f32 = f[4].parse().map_err(|_| "bad k".to_string())?;
            sims[i] = dwt_rs::register::Sim { ux: -dx, uy: -dy, theta: th, k, rms: 0.0, n: 0 };
        }
        println!("[配准] 使用外部解（--geom {p}）");
    }

    // Drop the frames that could not be anchored (see `anchored` above) so every
    // per-frame vector stays index-parallel.
    let drop_n = anchored.iter().filter(|v| !**v).count();
    if drop_n > 0 {
        let keep: Vec<usize> = (0..frames.len()).filter(|&i| anchored[i]).collect();
        if keep.is_empty() {
            return Err("没有一帧能锚定到参考画布，拒绝出图".to_string());
        }
        let mut src: Vec<Option<Img>> = std::mem::take(&mut frames).into_iter().map(Some).collect();
        frames = keep.iter().map(|&i| src[i].take().expect("frame taken twice")).collect();
        fpaths = keep.iter().map(|&i| fpaths[i].clone()).collect();
        sims = keep.iter().map(|&i| sims[i]).collect();
        fwhms = keep.iter().map(|&i| fwhms[i]).collect();
        sigmas = keep.iter().map(|&i| sigmas[i]).collect();
        let _ = &skies;
        probe = keep.iter().position(|&i| i == probe).unwrap_or(0);
        println!(
            "[配准] 排除 {drop_n} 帧无法锚定的帧（不参与叠加），参与叠加 {} 帧",
            frames.len()
        );
    }

    // Python: FWHM 超过 `fwhm_max` 的帧整帧剔除，不参与叠加
    // （core/pws.py:3833-3841: `_cut = np.nonzero(~(fwhms <= _fm))[0];
    //  dx[_cut] = dy[_cut] = np.nan`，随后 idx 只保留有限 dx/dy）。
    if a.fwhm_max > 0.0 {
        let cut: Vec<usize> = dwt_rs::pws::fwhm_max_cut(&fwhms, a.fwhm_max);
        if !cut.is_empty() {
            if cut.len() == frames.len() {
                return Err(format!("--fwhm-max {} 把所有帧都筛掉了", a.fwhm_max));
            }
            let keep: Vec<usize> = (0..frames.len()).filter(|i| !cut.contains(i)).collect();
            let mut src: Vec<Option<Img>> =
                std::mem::take(&mut frames).into_iter().map(Some).collect();
            frames = keep.iter().map(|&i| src[i].take().expect("frame taken twice")).collect();
            fpaths = keep.iter().map(|&i| fpaths[i].clone()).collect();
            sims = keep.iter().map(|&i| sims[i]).collect();
            fwhms = keep.iter().map(|&i| fwhms[i]).collect();
            sigmas = keep.iter().map(|&i| sigmas[i]).collect();
            probe = keep.iter().position(|&i| i == probe).unwrap_or(0);
            println!(
                "[筛选] 剔除 {} 帧 FWHM > {}（剩余 {} 帧）",
                cut.len(),
                a.fwhm_max,
                frames.len()
            );
        } else {
            println!("[筛选] 没有帧的 FWHM 超过 {}（{} 帧全保留）", a.fwhm_max, frames.len());
        }
    }

    // Python builds the reference from the k *sharpest* frames only
    // (core/pws.py:4245: k = max(1, min(refn=8, n)); idx = argsort(fwhms)[:k]).
    // Taking a median over every frame instead would blur the dithered PSF cores.
    let kref = 8.min(frames.len());
    let order = sharpest_order(&fwhms);
    let ref_idx: Vec<usize> = order[..kref].to_vec();
    // Python builds this reference on the *output* grid from frames placed at
    // their own offsets (`drizzle.py:_sharp_ref_shift`): roll each sharpest frame
    // by its integer shift, median, then one bilinear resample onto the canvas.
    // A plain median of the raw frames smears the dithered PSF cores, and the R
    // envelope then measures sharpness on a blur that is not in the data.
    let plan_r = if let (Some((cw, ch)), None) = (canvas, a.geom.as_ref()) {
        Plan { s: 1.0, ox: 0.0, oy: 0.0, w: cw, h: ch }
    } else if register || a.geom.is_some() {
        Plan::new_sim(w, h, &sims, a.dscale, 1.0, canvas)
    } else {
        Plan { s: 1.0, ox: 0.0, oy: 0.0, w, h }
    };
    let tmax = sims.iter().map(|s| s.theta.abs()).fold(0.0f32, f32::max);
    let kmax = sims.iter().map(|s| (s.k - 1.0).abs()).fold(0.0f32, f32::max);

    // ---- accumulation grid ------------------------------------------------
    // Drizzle is a weighted mean, so *where* each sample's weight lands decides
    // the noise.  Scattering onto a canvas that is `g` times finer than the
    // frames hands every cell a different share of each sample (`a = wx*wy`,
    // with the sub-pixel phase re-drawn every frame), and that per-cell weight
    // jitter does not average down: a Monte-Carlo over this field's own dither
    // measured 1.34x the photon limit on the fine grid, against 0.51x for a 1x
    // accumulate plus one resample to the canvas.  Python accumulates at 1x for
    // the same reason (its `[wgpu][start] scale=1.00` on a 2x canvas, then
    // `ndimage.zoom`), so the stack is always accumulated on the grid where one
    // input pixel is one cell, and the canvas is reached by resampling once.
    //
    // `g` is that factor: canvas cells per input pixel.  For the `--canvas-from`
    // case the canvas is the 2x reference and the frames sit at k ~ 2, so
    // `plan.s*k_med = 1*2` -> g = 2 and the accumulation grid is exactly the
    // native 2758x2204 raster.  `g == 1` leaves every code path below untouched,
    // which is what keeps a `--drizzle-scale 1` product bit-identical.
    let k_med = {
        let kv: Vec<f32> = sims
            .iter()
            .map(|s| s.k.abs())
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        if kv.is_empty() {
            1.0
        } else {
            median_of(&kv)
        }
    };
    // A shared run fixed the canvas *and* the R field; re-deriving a grid from
    // the shared plan would index that R field with the wrong stride.  And when
    // the run does not drizzle at all (the same predicate as `drz` below, which
    // is computed after this point), the product stays on the frame grid, so
    // there is nothing to coarsen and `--drizzle-scale 1` keeps its bytes.
    let will_drz = register || a.geom.is_some() || (a.drizzle && (a.force_drizzle || a.dscale > 1.001));
    let grid_g = if share.is_some() || !will_drz {
        1
    } else {
        Plan::fit_coarsen(plan_r.s * k_med)
    };
    let plan_r = plan_r.coarsen(grid_g);
    let (sref, sigma_meas) = if let Some(sh) = share {
        (sh.rfield.clone(), None)
    } else if tmax < 0.5 && kmax < 0.005 {
        sharp_ref(&frames, &ref_idx, &sims, &plan_r, &stars, probe)
    } else {
        // Rotated/translated stack: a median of the sharpest frames smears the
        // PSF by the dither itself (this field moves by 20+ px between frames),
        // and the R envelope then reads that smear as real structure — R came
        // out at a median of 0.085 on HFG1 where the (drizzled) Python reference
        // gives 0.026, which pushed `A·R` to 1.7 in the *sky* and let the C term
        // shred the effective frame count there.  Take the sharpest single frame
        // instead: its PSF is the real one, so R is honest in the sky and saturates
        // only on real stars.
        let i = ref_idx[0];
        let fw = fwhms[i];
        let sig = if fw.is_finite() && fw > 0.5 { Some(fw / 2.3548) } else { None };
        (frames[i].clone(), sig)
    };
    println!(
        "[R] 参考像 = 最锐 {kref} 帧等权中位（{}）",
        if sigma_meas.is_none() { "原帧中位" } else { "按位移回卷 + 画布重采样" }
    );

    let finite: Vec<f32> = fwhms.iter().copied().filter(|v| v.is_finite() && *v > 0.5 && *v < 40.0).collect();
    let mut fmed = if finite.is_empty() { 1.0 } else { median_of(&finite) };
    let mut c: Vec<f32> = fwhms.iter().map(|v| if v.is_finite() && *v > 0.0 { fmed / *v } else { 1.0 }).collect();
    let mut s: Vec<f32> = dwt_rs::pws::snr_weights(&sigmas, sig_med, a.snr_clip);
    // ---- 卫星拖尾惩罚（退路，默认关，core/pws.py:3594-3621）-----------------
    // 只有 `--no-trail-drop` 且 `0 < trail_penalty < 0.999` 时才走这里。
    // 局限已在 pws.py 注释里写明：逐像素归一 mean_i(W)=1 会把标量权重整体约掉，
    // 某像素只有这一帧覆盖时沿线照样留痕（实测只能压掉 16%）。能剔除就剔除。
    if !a.trail_drop && a.trail_penalty > 0.0 && a.trail_penalty < 0.999 {
        let t_tr = Instant::now();
        let hits: Vec<(usize, usize, f32)> = frames
            .par_iter()
            .enumerate()
            .filter_map(|(i, f)| {
                let (px, ln) = dwt_rs::trail::trail_pixels(f);
                (ln > 0.0).then_some((i, px, ln))
            })
            .collect();
        if hits.is_empty() {
            println!(
                "[C] 未检出卫星拖尾（{} 帧全干净）  {:.1}s",
                frames.len(),
                t_tr.elapsed().as_secs_f32()
            );
        } else {
            for (i, _, _) in &hits {
                c[*i] *= a.trail_penalty;
            }
            println!(
                "[C] 卫星拖尾惩罚 {} 帧 ×{:.2}（检出长直线结构，未剔除）  {:.1}s",
                hits.len(),
                a.trail_penalty,
                t_tr.elapsed().as_secs_f32()
            );
            let mut top = hits.clone();
            top.sort_by(|x, y| y.2.total_cmp(&x.2));
            for (i, px, ln) in top.iter().take(3) {
                println!(
                    "[C] 拖尾帧 #{i} 长 {ln:.0}px / {px} 像素  FWHM {:.2}px  C→{:.3}",
                    fwhms[*i], c[*i]
                );
            }
        }
    }
    // --weights-from: inject an external C/S table (python's PWS_t_weights.txt) so the
    // rest of the pipeline can be compared without the PSF-metrology difference.
    if let Some(p) = &a.weights_from {
        let txt = std::fs::read_to_string(p).map_err(|e| format!("read {p}: {e}"))?;
        let mut injected: Vec<f32> = Vec::new();
        let mut n_inj = 0usize;
        for line in txt.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() < 5 {
                continue;
            }
            let Ok(idx) = f[0].parse::<usize>() else { continue };
            if idx >= c.len() {
                continue;
            }
            c[idx] = f[2].parse().map_err(|_| format!("bad C in '{line}'"))?;
            s[idx] = f[4].parse().map_err(|_| format!("bad S in '{line}'"))?;
            let fw: f32 = f[1].parse().map_err(|_| format!("bad fwhm in '{line}'"))?;
            if fw.is_finite() && fw > 0.5 && fw < 40.0 {
                injected.push(fw);
            }
            n_inj += 1;
        }
        if !injected.is_empty() {
            fmed = median_of(&injected);
        }
        println!("[W] 从 {p} 注入 {n_inj} 帧 C/S（fmed={fmed:.4}）");
    }
    if let Some(sh) = share {
        c = sh.c.clone();
        s = sh.s.clone();
        fmed = median_of(&sh.fwhms);
        println!("[CFA] 权重共用：C/S/T 取 G 通道的量（{} 帧）", sh.c.len());
    }
    let sigma_psf = fmed / 2.3548;
    // ---- 拖线长度 → 自动 star_grow（core/pws.py:3518-3581 语义）------------
    let mut star_grow = if let Some(sh) = share { sh.star_grow } else { 0.0f32 };
    if share.is_none() && a.star_grow_fixed >= 0.0 {
        star_grow = a.star_grow_fixed;
    } else if share.is_none() && a.star_grow > 0.0 && !stars.is_empty() {
        let mut lam1: Vec<f32> = Vec::with_capacity(frames.len());
        for fr in frames.iter() {
            let (l1, _pa) = dwt_rs::detect::measure_trail(fr, &stars, sigma_psf);
            lam1.push(l1);
        }
        let fin: Vec<f32> = lam1.iter().cloned().filter(|v| v.is_finite()).collect();
        if !fin.is_empty() {
            let ref1 = median_of(&fin);
            let ls: Vec<f32> = lam1
                .iter()
                .map(|v| if v.is_finite() { (12.0 * (*v - ref1).max(0.0)).sqrt() } else { f32::NAN })
                .collect();
            let mut lv: Vec<f32> = ls.iter().cloned().filter(|v| v.is_finite()).collect();
            if !lv.is_empty() {
                let grow_auto = percentile(&mut lv, 90.0);
                let sg_sigma = grow_auto / sigma_psf.max(0.5);
                star_grow = sg_sigma * a.star_grow / 100.0;
                println!(
                    "[拖线] 自动外扩 {grow_auto:.1}px ÷ σ_psf {:.2}px = {sg_sigma:.2}σ_psf；按 {}% 取 {star_grow:.2}σ_psf",
                    sigma_psf, a.star_grow
                );
            }
        }
    }
    println!(
        "[C] {} 星  FWHM {:.2}~{:.2}px 中位 {:.2}px  σ_psf={:.3}px  {:.2}s",
        stars.len(),
        fwhms.iter().cloned().fold(f32::INFINITY, f32::min),
        fwhms.iter().cloned().fold(0.0f32, f32::max),
        fmed,
        sigma_psf,
        t.elapsed().as_secs_f32()
    );
    if a.report {
        println!("# idx fwhm_px C_sharp sigma S_snr");
        for i in 0..frames.len() {
            println!("{i} {:.5} {:.6} {:.9} {:.6}", fwhms[i], c[i], sigmas[i], s[i]);
        }
    }

    // ---- R support field --------------------------------------------------
    let t = Instant::now();
    // Python measures the reference's own PSF on the output grid and gives *that*
    // width to the R field (`core/pws.py`: 参考像自量 → σ_psf); a drizzled k-frame
    // median is wider than a single frame, so the per-frame median under-estimates
    // the support halo.  Fall back to the frame median when the fit fails.
    let (rfield, rinfo) = if let Some(sh) = share {
        println!("[R] 共用 G 通道的 R 支撑场（{}x{}）", sh.rfield.w, sh.rfield.h);
        (sh.rfield.clone(), None)
    } else {
        let sigma_ref = match sigma_meas {
            Some(v) if v.is_finite() && v > 0.05 => v,
            _ => sigma_psf,
        };
        println!(
            "[R] 参考像自量 FWHM {:.2}px（画布网格）→ R 场建在 {}x{} 网格上，σ_psf {:.2}px（中位帧折算 {:.2}px）",
            sigma_ref * 2.3548 * grid_g as f32,
            sref.w,
            sref.h,
            sigma_ref,
            sigma_psf
        );
        let (rfield, rinfo) = build_r_field_ext(
            &sref,
            sigma_ref,
            a.r_floor,
            2.0,
            16.0,
            1.0,
            star_grow,
            R_DEC,
            a.dump_r.as_ref().map(std::path::Path::new),
            a.r_mode,
            a.r_win,
            a.r_k,
        );
        if let Some(dir) = &a.dump_r {
            let _ = std::fs::create_dir_all(dir);
            let _ = dwt_rs::xisf::write_npy_f32(&std::path::Path::new(dir).join("r.npy"), &rfield.d, rfield.h, rfield.w);
            let _ = dwt_rs::xisf::write_npy_f32(&std::path::Path::new(dir).join("sref.npy"), &sref.d, sref.h, sref.w);
        }
        println!(
            "[R] σ_psf={:.2}px 半径={} T 高度={:.4e}  R 中值 {:.3}  R>0.5 {:.2}%  {:.2}s",
            rinfo.sigma_psf,
            rinfo.win,
            rinfo.sig_hp,
            rinfo.r_mean,
            rinfo.r_gt50 * 100.0,
            t.elapsed().as_secs_f32()
        );
        (rfield, Some(rinfo))
    };
    let _ = &rinfo;

    // ---- weights + rejection + combine ------------------------------------
    let t = Instant::now();
    // 吞吐权重 T（配准后按参考星表测流量；Python pws.py:3941-3990）
    let tflux: Option<Vec<f32>> = if a.flux_pow != 0.0 {
        let tv = dwt_rs::pws::throughput(&frames, &stars, &sims, &plan_r, probe, 16, 7.0);
        println!(
            "[吞吐] T = {}",
            tv.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" ")
        );
        Some(tv)
    } else {
        None
    };
    let wopts = WeightOpts {
        sharp_w: a.sharp_w,
        flux_pow: a.flux_pow,
    };
    // 两遍加权（Python pws.py:4665-4690 `two_pass`）：先用 64×64 瓦片清晰度场
    // （`_local_sharp_maps`）替代标量 C，再跑一遍加权。
    let tile_blk = if a.sharp_tiles >= 2 {
        (plan_r.w.min(plan_r.h) as f32 / a.sharp_tiles as f32).round().max(8.0) as usize
    } else {
        64
    };
    let tiles: Option<Vec<Vec<f32>>> = if a.sharp_tiles >= 2 {
        // Python measures per-star FWHM on each frame (`measure_fwhm_each`) and
        // bins that into the tile grid; the frame median (`fwhms`) is not enough
        // for a spatial map.  `per_frame_stars` uses a different table per frame,
        // so it cannot be binned against the probe stars.
        let each: Option<Vec<Vec<f32>>> = if a.per_frame_stars {
            None
        } else {
            Some(
                frames
                    .par_iter()
                    .map(|f| measure_fwhm_each(f, &cstars, 16, a.fwhm_search))
                    .collect(),
            )
        };
        let maps = each.and_then(|ev| {
            dwt_rs::feat::sharp_tile_maps(
                &cstars,
                &ev,
                &c,
                frames[0].w,
                frames[0].h,
                plan_r.w,
                plan_r.h,
                a.sharp_tiles,
            )
        });
        match maps {
            Some(t) => {
                let mn = t.iter().flatten().fold(f32::INFINITY, |m, v| m.min(*v));
                let mx = t.iter().flatten().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                println!(
                    "[清晰度] 逐瓦片 {}×{} 格（{} 帧，源 {}×{} → 画布 {}×{}） 范围 {:.3}~{:.3}",
                    a.sharp_tiles,
                    a.sharp_tiles,
                    t.len(),
                    frames[0].w,
                    frames[0].h,
                    plan_r.w,
                    plan_r.h,
                    mn,
                    mx
                );
                Some(t)
            }
            None => {
                println!("[清晰度] 逐瓦片 FWHM 不足（星太少或按帧重选星表），退回全帧标量 C");
                None
            }
        }
    } else if a.two_pass {
        match dwt_rs::pws::local_sharp_maps(&frames, &plan_r, tile_blk) {
            Some(t) => {
                let mn = t.iter().flatten().fold(f32::INFINITY, |m, v| m.min(*v));
                let mx = t.iter().flatten().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                println!(
                    "{} {}px 瓦片（≈{}×{} 格）  {} 帧 范围 {:.3}~{:.3}",
                    if a.sharp_tiles >= 2 { "[清晰度] 逐瓦片" } else { "[两遍] 瓦片清晰度场" },
                    tile_blk,
                    plan_r.w.div_ceil(tile_blk),
                    plan_r.h.div_ceil(tile_blk),
                    t.len(),
                    mn,
                    mx
                );
                Some(t)
            }
            None => {
                println!("[清晰度] 帧数不足或瓦片太少，退回标量 C");
                None
            }
        }
    } else {
        None
    };
    let wts = strip_weights_ext(
        &c,
        &s,
        &rfield,
        a.a_exp,
        a.b_exp,
        a.beta,
        a.max_share,
        wopts,
        tflux.as_deref(),
        tiles.as_deref(),
    );
    let t_prof_sw = t.elapsed().as_secs_f32();
    if let Some(dir) = &a.dump_w {
        let _ = std::fs::create_dir_all(dir);
        for (i, m) in wts.iter().enumerate() {
            let p = std::path::Path::new(dir).join(format!("w{i}.npy"));
            let _ = dwt_rs::xisf::write_npy_f32(&p, &m.d, m.h, m.w);
        }
    }
    let wmax = wts.iter().map(|w| w.d.iter().cloned().fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
    let l_cap = if a.max_share > 0.0 && a.max_share < 1.0 && frames.len() > 1 {
        0.5 * (((frames.len() - 1) as f32 * a.max_share / (1.0 - a.max_share)).max(1e-9)).ln()
    } else {
        f32::INFINITY
    };
    println!("[W] A={} B={}  逐帧最大权重 {wmax:.3}  clamp {:.3}~{:.3}", a.a_exp, a.b_exp, (-l_cap).exp(), l_cap.exp());

    // drizzle is used only when it would actually change the grid (same rule as
    // the Python side: already-aligned frames at scale<=1 skip drizzle entirely,
    // unless --drizzle-force asks for it explicitly)
    let register = register || a.geom.is_some();
    let drz = register || (a.drizzle && (a.force_drizzle || a.dscale > 1.001));
    let mut wts = wts;

    // -- micro-benchmark of the CPU combine only (used for the GPU speedup table)
    if let Ok(v) = std::env::var("DWT_BENCH_CPU") {
        let reps: usize = v.parse().unwrap_or(1).max(1);
        let mut best = f32::INFINITY;
        let mut tot = 0.0f32;
        for _ in 0..reps {
            let mut w2 = wts.clone();
            let tb = Instant::now();
            let _ = stack_strip(&frames, &mut w2, Some(&rfield), sky0, a.rej_k, REJ_GATE, Some(&sigmas));
            let dt = tb.elapsed().as_secs_f32();
            if dt < best { best = dt; }
            tot += dt;
        }
        println!(
            "[BENCH-CPU] stack_strip reps={reps} mean {:.4}s best {:.4}s  grid {}x{} n={}",
            tot / reps as f32, best, frames[0].w, frames[0].h, frames.len()
        );
    }

    // ---- GPU path (weights -> rejection -> accumulate) ---------------------
    // For the plain weighted-mean case the canvas is identity (margin 0), so the
    // GPU gather reproduces `stack_strip` pixel for pixel.
    let margin = if drz { 1.0 } else { 0.0 };
    // LSPR needs the exact canvas→frame placement of every frame; keep the plan
    // the accumulator used (None = pre-aligned frames on their own grid).
    let mut lsp_plan: Option<Plan> = None;
    // `--gpu auto|cpu|gpu`（`off` 是 `cpu` 的旧别名）。`auto` 会自动挑硬件适配器，
    // 挑不到或跑挂了就打印 `[wgpu][fallback] reason=…` 回 CPU；`gpu` 只是不允许
    // 「静默」回退，真失败还是得回 CPU 出图。
    let gpu_mode = match a.gpu.as_str() {
        "cpu" | "off" | "0" | "none" => "cpu",
        "gpu" | "force" | "on" => "gpu",
        _ => "auto",
    };
    if let Some(why) = gpu_unhonored(&a) {
        if gpu_mode != "cpu" {
            println!("[GPU] 跳过：{why} 只有 CPU 路径消费，改用 CPU 叠加");
            println!("[wgpu][fallback] reason=unhonored:{why}");
        }
    }
    let gpu_out: Option<(Img, Vec<f32>)> =
        if !register && gpu_mode != "cpu" && gpu_unhonored(&a).is_none() {
            if !dwt_rs::gpu::available() {
                println!("[wgpu][fallback] reason=no_hardware_adapter（软件适配器不算）");
                None
            } else {
                let dx = vec![0.0f32; frames.len()];
                let dy = vec![0.0f32; frames.len()];
                let scale = if drz { a.dscale } else { 1.0 };
                let plan = Plan::new(w, h, &dx, &dy, scale, margin);
                // 平移是仿射的特例：`X = s·x + (s·ux + ox)`，作用在像素索引 +0.5 上，
                // 与 `drizzle::drizzle_add_many` 的 `cx = plan.s·(xc + ux) + plan.ox` 同源。
                let p: Vec<f32> = (0..frames.len())
                    .flat_map(|i| {
                        [
                            scale,
                            0.0,
                            scale * dx[i] + plan.ox,
                            0.0,
                            scale,
                            scale * dy[i] + plan.oy,
                            0.0,
                            0.0,
                        ]
                    })
                    .collect();
                lsp_plan = Some(plan);
                let gpu_in = dwt_rs::gpu::GpuInput {
                    frames: &frames,
                    rej_frames: None,
                    r: &rfield,
                    c: &c,
                    s: &s,
                    sig: &sigmas,
                    // drizzle 分支的 CPU 口径是 `frame_sig = None`，别在这里偷偷
                    // 打开：那会让 `thr` 多除一次 σ，排异结果与 CPU 不一致。
                    has_sig: !drz,
                    a_exp: a.a_exp,
                    b_exp: a.b_exp,
                    beta: a.beta,
                    cap: a.max_share,
                    sky: sky0,
                    rej_k: a.rej_k,
                    rej_frac: REJ_GATE,
                    m_ratio: 0.0,
                    drizzle_style: drz,
                    s_scale: scale,
                    ox: plan.ox,
                    oy: plan.oy,
                    pixfrac: a.dpix,
                    ow: plan.w,
                    oh: plan.h,
                    p: &p,
                    cfa_mask: 0,
                    canvas: None,
                };
                let t_gpu = Instant::now();
                match dwt_rs::gpu::stack_gpu(&gpu_in) {
                    Ok((img, neff_g, _rate)) => {
                        println!(
                            "[GPU] {}  {}x{}  用时 {:.2}s",
                            dwt_rs::gpu::adapter_info(),
                            img.w,
                            img.h,
                            t_gpu.elapsed().as_secs_f32()
                        );
                        Some((img, neff_g))
                    }
                    Err(e) => {
                        println!("[GPU] 失败（回退 CPU）：{e}");
                        println!("[wgpu][fallback] reason=stack_failed:{e}");
                        None
                    }
                }
            }
        } else {
            None
        };

    let mut cov_acc: Vec<f32> = Vec::new();
    let mut out_plan: Option<Plan> = None;
    // `--crop` on a drizzled product: the *uncropped* canvas the plan was solved
    // on, plus the window's top-left corner.  The R field lives on the
    // accumulation grid, whose rows are indexed by input pixels, so the maps at
    // the end reach the window by zooming to `plan_full` first and cutting the
    // same rectangle (`crop_window` only translates the grid origin, it does not
    // touch the frames).
    let mut plan_full: Option<Plan> = None;
    let mut win: Option<(usize, usize)> = None;
    let (stk, mut neff, rej_rate) = if let Some((img, nf)) = gpu_out {
        (img, nf, f32::NAN)
    } else if drz {
        let dx = vec![0.0f32; frames.len()];
        let dy = vec![0.0f32; frames.len()];
        if std::env::var("DWT_RS_DEBUG").is_ok() {
            for (i, s) in sims.iter().enumerate() {
                eprintln!("[dbg] sim{i} ux={:.4} uy={:.4} th={:.5} k={:.6}", s.ux, s.uy, s.theta, s.k);
            }
            eprintln!("[dbg] bbox from w={} h={}", w, h);
        }
        let plan = if let Some(sh) = share {
            sh.plan
        } else if let (Some((cw, ch)), None) = (canvas, a.geom.as_ref()) {
            // The reference product is the grid: origin (0,0), no rescale.
            //
            // `s` is canvas pixels per *mapped* input pixel, i.e.
            // `(cw / native_w) / k̄`.  The division by the median registration
            // scale matters: when the frames are registered against the reference
            // itself (a 2x drizzle of the same field) the solution carries
            // `k ≈ 2`, and `s` must collapse to 1 or every frame lands at double
            // size; when they are placed from WBPP's `.xdrz` the solution is on
            // the native grid (`k ≈ 1`) and `s = cw / native_w`.  One formula
            // covers both, and it makes the reference raster the identity.
            let kn = {
                let mut k: Vec<f32> = sims
                    .iter()
                    .map(|v| v.k)
                    .filter(|v| v.is_finite() && *v > 1e-3)
                    .collect();
                if k.is_empty() { 1.0 } else { median_of(&k) }
            };
            let s = (cw as f32 / w.max(1) as f32) / kn;
            // 配准给的是「像素索引」坐标，散点核按「索引+0.5 是像素中心」解释；
            // 两者差半个输入像素，在 s*k̄=2 的参考成品上就是 0.5 px 的双轴系统
            // 偏移。挪原点（而不是改散点核），一处生效、1:1 路径为 0。
            let ox = dwt_rs::canvas::half_pixel_origin(s, kn);
            let hh = h as f32 * s * kn;
            if (hh - ch as f32).abs() > 2.0f32.max(0.01 * ch as f32) {
                return Err(format!(
                    "画布 {cw}x{ch} 与素材 {w}x{h} 的宽高比不一致（按宽算高应是 {hh:.0}）"
                ));
            }
            if !size_only && (a.dscale - 1.0).abs() > 1e-6 {
                println!("[画布] --canvas-from 已固定输出网格，忽略 --drizzle-scale {}", a.dscale);
            }
            println!("[画布] 输出网格 = {cw}x{ch}（倍率 {s:.3}，配准尺度 k̄={kn:.3}，原点 {:.2}）", ox);
            Plan { s, ox, oy: ox, w: cw, h: ch }
        } else if register {
            Plan::new_sim(w, h, &sims, a.dscale, 1.0, canvas)
        } else {
            Plan::new(w, h, &dx, &dy, a.dscale, 1.0)
        };
        if let Some((cw, ch)) = canvas {
            if a.geom.is_some() {
                // A reference product fixes the field of view.  Anything beyond a
                // rounding difference means our registration behaves differently
                // (or the reference used another scale), so refuse instead of
                // emitting a differently-cropped image.
                let dw = (plan.w as i64 - cw as i64).abs();
                let dh = (plan.h as i64 - ch as i64).abs();
                if dw > 2 || dh > 2 {
                    return Err(format!(
                        "画布 {}x{} 与本进程解出的包围盒 {}x{} 相差 {}x{} px，超过 2px 容差；                     请核对 --drizzle-scale、参考帧与配准解，或去掉 --canvas-from 单独出图",
                        cw, ch, plan.w, plan.h, dw, dh
                    ));
                }
                println!("[画布] 参考 {}x{}，本进程包围盒 {}x{}（差 {}x{} px）", cw, ch, plan.w, plan.h, dw, dh);
            } else if !size_only {
                println!("[画布] 输出网格 = 参考 {}x{}（原点对齐参考像素）", cw, ch);
            }
        }
        // `--crop N` on this canvas: keep only the N x N window Python slices out
        // of the saved array (`core/pws.py:5370`), but express it as a grid-origin
        // translation instead of a post-hoc array cut, so the accumulation grid,
        // the coverage map and the diagnostics shrink with it in one step.
        // `plan_full`/`win` remember the full canvas and the window so the R field
        // (which stays on the frame grid) can be resampled and then cut identically.
        let plan = if crop_win && share.is_none() {
            let (cp, (wy, wx)) = plan.crop_window(center, a.crop)?;
            println!(
                "[裁剪] 输出画布 {}x{} → 切片 y {}..{}  x {}..{}（{}x{}）",
                plan.w,
                plan.h,
                wy,
                wy + cp.h,
                wx,
                wx + cp.w,
                cp.w,
                cp.h
            );
            plan_full = Some(plan);
            win = Some((wy, wx));
            cp
        } else {
            plan
        };
        // The accumulation grid (see `grid_g` above): one input pixel per cell.
        // Everything that has to agree pixel for pixel — the rejection anchor, the
        // per-pixel scale, the R field and the coverage map — lives on this grid,
        // not on the canvas; only the resample at the end knows about `plan`.
        let acc_plan = plan.coarsen(grid_g);
        let acc_s = acc_plan.s;
        lsp_plan = Some(plan);
        out_plan = Some(plan);
        // Rejection is a *cross-frame* decision, so it has to be taken where the
        // frames actually co-register: on the output canvas, after each frame's
        // similarity transform.  On the raw frame stack a dithered (here:
        // 176°-rotated, ±30px) star core looks like "every frame is an outlier";
        // the drizzle-style rescue rule then writes the sky value into the core,
        // which is exactly the black hole seen in the product.
        // Python does the same thing on the output grid (core/drizzle.py:1900-1985).
        let t_prof_rj = Instant::now();
        // The drop geometry is needed by the rejection as well: the anchor and the
        // per-pixel scale must be built with the *same* pixfrac as the stack, or
        // the comparison runs at two different smoothing levels (a pixfrac-1
        // anchor against pixfrac-2 samples looks far more scattered than it is and
        // the clip fires on pure smoothing mismatch).
        // Drop side must follow Python: mono uses pixfrac*s (dmul = 1), CFA uses
        // pixfrac*s*2 (handled in the `raw` branch below).  The old "register => 2"
        // heuristic doubled the drop whenever registration was on, which is exactly
        // the same as the CFA factor: at scale=2 it blurred the product by ~2 input
        // pixels (measured FWHM 10.81 px vs the Python master's 6.87 px on HFG1-3 O).
        let dmul = if a.drop_mul > 0.0 {
            a.drop_mul
        } else {
            1.0
        };
        let pf = if raw {
            let pfx = if a.dpix < 1.0 { 1.0 } else { a.dpix };
            pfx * 2.0 * 1.15
        } else {
            a.dpix * dmul
        };
        // `pf` above is the drop side in *input* pixels, which on the accumulation
        // grid is the same number of cells.  The scatter turns it into
        // `fp = 0.5*plan.s*pixfrac` grid pixels, so it has to be expressed in that
        // grid's scale: with `acc.s = plan.s/g` the sample then lands whole in one
        // cell (`--drizzle-pixfrac 1`, no partial coverage anywhere).
        let pf = if grid_g > 1 { pf / acc_s } else { pf };
        // ---- GPU：任意仿射 + 画布空间排异 ---------------------------------
        // 到这里 `acc_plan` / `pf` 都定了，仿射系数可以直接由 `sims` + `acc_plan`
        // 拼出来（`Plan::s·(k·R(θ)·xc + u) + o`，展开即 2×3）：配准**求解**留在 CPU，
        // 累加 / 权重 / 排异整段下沉到 GPU。
        // CFA（真拜耳）：帧换成逐通道 mosaic，相位掩码进 `cfa_mask`，其余同一条 gather。
        // 相位偏移与 CPU 的 `FramePlace::cfa` 同源（锚帧裁切原点 `y0/x0` 的奇偶）。
        let gpu_cfa_mask: Option<[[bool; 2]; 2]> = if raw {
            cfa::mask2(pattern.unwrap_or("RGGB"), ch.unwrap_or('G'))
        } else {
            None
        };
        let gpu_raw_ok = !raw || (gpu_cfa_mask.is_some() && mosaics.len() == frames.len());
        let gpu_drz: Option<(Img, Vec<f32>, f32)> = if gpu_mode != "cpu"
            && gpu_unhonored(&a).is_none()
            && gpu_raw_ok
            && a.kernel != "psfmatch"
            && a.kernel != "psf"
        {
            if !dwt_rs::gpu::available() {
                println!("[wgpu][fallback] reason=no_hardware_adapter（软件适配器不算）");
                None
            } else {
                let n = frames.len();
                let mut fp6 = vec![0.0f32; 8 * n];
                let (cpy, cpx) = ((y0 % 2) as f32, (x0 % 2) as f32);
                for (i, sm) in sims.iter().enumerate() {
                    // `FramePlace::theta` 是**度**（drizzle.rs 里 `to_radians()`）
                    let (st, ct) = (sm.theta.to_radians().sin(), sm.theta.to_radians().cos());
                    let k = sm.k;
                    fp6[8 * i] = acc_s * k * ct;
                    fp6[8 * i + 1] = -acc_s * k * st;
                    fp6[8 * i + 2] = acc_s * sm.ux + acc_plan.ox;
                    fp6[8 * i + 3] = acc_s * k * st;
                    fp6[8 * i + 4] = acc_s * k * ct;
                    fp6[8 * i + 5] = acc_s * sm.uy + acc_plan.oy;
                    fp6[8 * i + 6] = cpy;
                    fp6[8 * i + 7] = cpx;
                }
                let mut cmask = 0u32;
                if let Some(m) = gpu_cfa_mask.as_ref() {
                    for (r, row) in m.iter().enumerate() {
                        for (c, on) in row.iter().enumerate() {
                            if *on {
                                cmask |= 1 << (r * 2 + c);
                            }
                        }
                    }
                }
                // CFA 也走画布空间排异（CPU 那边 `register||geom` 对 CFA 同样成立）；
                // 锚/尺度在插值平面上统计，所以 `rej_frames` 指回 `frames`。
                let canvas = if a.rej_k > 0.0 {
                    let kclip = if a.rej_mode == RejMode::Esd {
                        (0.5 * a.rej_k).max(1.0)
                    } else {
                        a.rej_k
                    };
                    Some(dwt_rs::gpu::CanvasRej {
                        kclip,
                        gate: REJ_GATE,
                        scale_k: a.rej_k.max(2.0),
                        mstep: (n / 24).max(1),
                    })
                } else {
                    None
                };
                // CFA 累加的是逐通道 mosaic（与 `FramePlace.img` 同源），不是插值平面：
                // 平面只用于配准/权重；把平面喂给 gather 会让相位掩码挑到重建像素。
                let gpu_frames: &[Img] = if gpu_cfa_mask.is_some() { &mosaics } else { &frames };
                // 排异统计始终用插值平面（CPU 的 `reject_ext(&frames, …)` 同源）。
                let gpu_rej_frames = if gpu_cfa_mask.is_some() { Some(&frames[..]) } else { None };
                let gpu_in = dwt_rs::gpu::GpuInput {
                    frames: gpu_frames,
                    rej_frames: gpu_rej_frames,
                    r: &rfield,
                    c: &c,
                    s: &s,
                    sig: &sigmas,
                    has_sig: false,
                    a_exp: a.a_exp,
                    b_exp: a.b_exp,
                    beta: a.beta,
                    cap: a.max_share,
                    sky: sky0,
                    rej_k: a.rej_k,
                    rej_frac: REJ_GATE,
                    m_ratio: 0.0,
                    drizzle_style: true,
                    s_scale: acc_s,
                    ox: acc_plan.ox,
                    oy: acc_plan.oy,
                    pixfrac: pf,
                    ow: acc_plan.w,
                    oh: acc_plan.h,
                    p: &fp6,
                    cfa_mask: cmask,
                    canvas,
                };
                let t_gpu = Instant::now();
                match dwt_rs::gpu::stack_gpu(&gpu_in) {
                    Ok((img, cov, grate)) => {
                        println!(
                            "[GPU] {}  {}x{}  用时 {:.2}s",
                            dwt_rs::gpu::adapter_info(),
                            img.w,
                            img.h,
                            t_gpu.elapsed().as_secs_f32()
                        );
                        Some((img, cov, grate))
                    }
                    Err(e) => {
                        println!("[GPU] 失败（回退 CPU）：{e}");
                        println!("[wgpu][fallback] reason=stack_failed:{e}");
                        None
                    }
                }
            }
        } else {
            None
        };
        if let Some((gimg, gcov, grate)) = gpu_drz {
            let img = dwt_rs::drizzle::upsample(&gimg, &plan, grid_g);
            cov_acc = dwt_rs::drizzle::upsample_slice(
                &gcov, acc_plan.w, acc_plan.h, plan.w, plan.h, grid_g, false,
            );
            println!(
                "[drizzle] 输出 {}x{}  scale={} pixfrac={} (x{}) drop_mul={}  ox={} oy={}",
                img.w, img.h, plan.s, a.dpix, pf, dmul, plan.ox, plan.oy
            );
            (img, Vec::new(), grate)
        } else {
        let rate = if a.rej_k > 0.0 {
            if register || a.geom.is_some() {
                let (_, _, sig) = sharp_ref_sim(&frames, &ref_idx, &sims, &acc_plan, &stars, probe, pf);
                // Anchor: the equal-weight mean of the *whole* stack, drizzled at
                // the stack's own pixfrac.  A median of the k sharpest frames has
                // √8 more noise of its own, and rejecting on |v − noisy anchor|
                // pumps that anchor noise straight into the product (measured:
                // 10.8% rejection → 2.93e-5, 15.2% → 3.44e-5, vs 2.09e-5 with the
                // clip off).  Python's scatter kernel rejects against a running
                // mean over all frames, i.e. an anchor with negligible noise.
                let ones = vec![1.0f32; frames[0].d.len()];
                let places: Vec<FramePlace> = frames
                    .iter()
                    .zip(sims.iter())
                    .map(|(f, s)| FramePlace {
                        img: f,
                        ux: s.ux,
                        uy: s.uy,
                        theta: s.theta,
                        k: s.k,
                        w: &ones,
                        vsrc: None,
                        cfa: None,
                    })
                    .collect();
                let mut acc_a = Acc::new(acc_plan);
                dwt_rs::drizzle::drizzle_add_many(&mut acc_a, &places, pf);
                let anchor = acc_a.finish();
                // Scale: Python's estimator — one 64x64 block value per block,
                // from the winsorised block mean of |dev| over the *whole* stack
                // (`core/drizzle.py::_winsor_scale`, `:1704`, called from `:1948`
                // with `k = max(2.0, rej_k)`).
                //
                // The previous estimator took a per-pixel MAD over a stratified
                // sample of 16 *drizzled* frames.  Two things are wrong with it:
                // those 16 frames are a 16-frame mean (so the scatter shrinks by
                // sqrt(16) on top of the drizzle's own four-tap averaging), and a
                // per-pixel MAD is dominated by whichever residual those 16 frames
                // happen to share.  Measured on HFG1-3 O it landed at 0.44x the
                // canvas noise, so every threshold sat ~2.3x low.
                let nf = frames.len();
                let kw = a.rej_k.max(2.0);
                let sc =
                    dwt_rs::drzrej::winsor_block_scale(&frames, &wts, &sims, acc_plan, &anchor, kw);
                // Python's drizzle backend clips at `max(1, rej_k/2)` in esd mode
                // (core/gpu_wgpu_cfa_fatom.py: p[31]).
                let kclip = if a.rej_mode == RejMode::Esd {
                    (0.5 * a.rej_k).max(1.0)
                } else {
                    a.rej_k
                };
                let smed = median_of(&sc.d.iter().copied().filter(|v| v.is_finite()).collect::<Vec<f32>>());
                println!(
                    "[排异] 累加网格锚 = 全栈 {} 帧等权 drizzle 均值（{}x{}，pixfrac {}），尺度 = 64x64 块 winsor(k={:.2}) 中位 {:.3e}；kclip {:.2} → 单边理论 {:.2}%；参考像自量 FWHM {:.2}px",
                    nf,
                    acc_plan.w,
                    acc_plan.h,
                    pf,
                    kw,
                    smed,
                    kclip,
                    100.0 * dwt_rs::drzrej::expected_rate(kclip),
                    sig.map(|v| v * 2.3548 * grid_g as f32).unwrap_or(f32::NAN)
                );
                let rule = dwt_rs::drzrej::CanvasRule {
                    anchor: &anchor,
                    scale: &sc,
                    r: dwt_rs::drzrej::RGrid::Frame(&rfield),
                    sky: sky0,
                    // Python's drizzle backend clips at `max(1, rej_k/2)` in esd
                    // mode (core/gpu_wgpu_cfa_fatom.py: p[31]) — the mode name
                    // promises a stronger test than the nominal k.
                    kclip,
                    rej_k: a.rej_k,
                    gate: REJ_GATE,

                };
                dwt_rs::drzrej::canvas_reject(&frames, &mut wts, &sims, acc_plan, &rule, 24)
            } else {
                // Pre-aligned stack: the frames already share a pixel grid, so the
                // frame-space rule is the right one.
                // Python 的 drizzle 排异不带逐帧 σ（frame_sig 只存在于非 drizzle 的
                // stack_strip，见 core/pws.py:1855/4834/4867），`rej_z` 因此只影响叠加路径。
                reject_ext(
                    &frames,
                    &mut wts,
                    Some(&rfield),
                    sky0,
                    a.rej_k,
                    REJ_GATE,
                    None,
                    true,
                    a.rej_mode,
                )
            }
        } else {
            0.0
        };
        let d_prof_rj = t_prof_rj.elapsed().as_secs_f32();
        let mut acc = Acc::new(acc_plan);
        let t_prof_dz = Instant::now();
        let cfa_mask = if raw {
            cfa::mask2(pattern.unwrap_or("RGGB"), ch.unwrap_or('G'))
        } else {
            None
        };
        // `pf` (and the registration 2x multiplier behind it) is computed before
        // the rejection: core/drizzle.py: a CFA drop must cover the 2x2 cell of
        // one colour, so Python raises pixfrac to 1.0 and uses a drop side of
        // `pixfrac * s * 2.0 * 1.15`; Rust's full side is `s * pf`, hence
        // pf = pixfrac * 2 * 1.15 (2.3 at pixfrac 1).
        if cfa_mask.is_some() && a.dpix < 1.0 {
            println!("[CFA] 液滴边长按同色格点铺满：pixfrac {} → 1.0", a.dpix);
        }
        // Band-parallel drizzle: every output pixel still receives each frame's
        // contribution in frame order, so the result is bit-identical to the
        // per-frame serial loop this replaces.
        // Python `kernel='psfmatch'`：按 PSF 目标把每帧的核换成更宽的高斯
        // （core/drizzle.py:2032-2130；`_psfmatch_blur` 用 `extra/s` 源像素 σ）。
        let pm_frames: Option<Vec<Img>> = if a.kernel == "psfmatch" || a.kernel == "psf" {
            let v = dwt_rs::pws::psfmatch_frames(&frames, &fwhms, acc_s, a.psf_target);
            match &v {
                Some(pm) => {
                    let extra = dwt_rs::pws::psfmatch_extra_sigma(&fwhms, acc_s, a.psf_target)
                        .unwrap_or_default();
                    println!(
                        "[核] psfmatch：目标 {} 百分位 σ_psf={:.3}px（输出网格），额外 σ(源像素) = {}",
                        a.psf_target,
                        extra.iter().fold(0.0f32, |m, v| m.max(*v)),
                        extra.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" ")
                    );
                    let _ = pm;
                }
                None => println!("[核] psfmatch：有效 FWHM 帧数 <4，退回 box 核"),
            }
            v
        } else {
            None
        };
        let places: Vec<FramePlace<'_>> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let s = sims[i];
                let img: &Img = if cfa_mask.is_some() {
                    &mosaics[i]
                } else if let Some(pm) = pm_frames.as_ref() {
                    &pm[i]
                } else {
                    f
                };
                FramePlace {
                    img,
                    ux: s.ux,
                    uy: s.uy,
                    theta: s.theta,
                    k: s.k,
                    w: &wts[i].d,
                    vsrc: None,
                    cfa: cfa_mask.as_ref().map(|m| (m, y0 % 2, x0 % 2)),
                }
            })
            .collect();
        drizzle_add_many(&mut acc, &places, pf);
        if std::env::var("DWT_RS_PROF").is_ok() {
            println!(
                "[PROF] strip {:.2}s reject {:.2}s drizzle {:.2}s",
                t_prof_sw,
                d_prof_rj,
                t_prof_dz.elapsed().as_secs_f32()
            );
        }
        let acc_img = acc.finish();
        let acc_cov = std::mem::take(&mut acc.cov);
        // The stack lives on the accumulation grid; the canvas is reached with one
        // cubic-convolution resample for the image (sharper than `order=1`, which
        // costs 0.31 px of FWHM on this field — see `drizzle::upsample`) and a
        // bilinear one for the coverage counts.  Doing the resample here, after
        // the average, is not the same thing as drizzling onto the fine grid: the
        // average then never sees a partial-coverage weight.  Both are no-ops for
        // `g == 1`, so a 1x canvas keeps its bytes.
        let img = dwt_rs::drizzle::upsample(&acc_img, &plan, grid_g);
        cov_acc = dwt_rs::drizzle::upsample_slice(
            &acc_cov,
            acc_plan.w,
            acc_plan.h,
            plan.w,
            plan.h,
            grid_g,
            false,
        );
        println!(
            "[drizzle] 输出 {}x{}  scale={} pixfrac={} (x{}) drop_mul={}  ox={} oy={}",
            img.w, img.h, plan.s, a.dpix, pf, dmul, plan.ox, plan.oy
        );
        if grid_g > 1 {
            println!(
                "[drizzle] 累加网格 {}x{}（1×，pixfrac {} → 每样本整份落 1 格）→ 三次卷积上采样 ×{} 到画布",
                acc_plan.w, acc_plan.h, pf, grid_g
            );
        }
        (img, Vec::new(), rate)
        }
    } else {
        let res = stack_strip_mode(
            &frames,
            &mut wts,
            Some(&rfield),
            sky0,
            a.rej_k,
            REJ_GATE,
            if a.rej_z { Some(&sigmas) } else { None },
            a.rej_mode,
        );
        if let Some(dir) = &a.dump_w {
            for (i, m) in wts.iter().enumerate() {
                let p = std::path::Path::new(dir).join(format!("wr{i}.npy"));
                let _ = dwt_rs::xisf::write_npy_f32(&p, &m.d, m.h, m.w);
            }
        }
        out_plan = Some(Plan { s: 1.0, ox: 0.0, oy: 0.0, w: res.image.w, h: res.image.h });
        (res.image, res.neff, res.reject_rate)
    };
    println!(
        "[叠] {:.2}s  像素剔除率 {}  {}",
        t.elapsed().as_secs_f32(),
        if rej_rate.is_nan() { "GPU".to_string() } else { format!("{:.3}%", rej_rate * 100.0) },
        if drz { "drizzle" } else { "加权平均" }
    );
    {
        let nf: Vec<f32> = neff.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
        if !nf.is_empty() {
            let med = dwt_rs::image::median_of(&nf);
            println!("[叠] N_eff 中位 {med:.1}  有效 {} 像素", nf.len());
        }
    }

    // ---- export -----------------------------------------------------------
    let scale_out = (t_med / EXPTIME_REF) as f32;
    let mut image = stk;
    // LSPR runs on the *material* stack (before the exposure re-multiply), so
    // the per-frame sigma it compares against has the same units.
    if std::env::var("DWT_LSPR").map(|v| v.trim() != "0").unwrap_or(true) {
        let t_l = Instant::now();
        let sf = median_of(&sigmas) as f64;
        // The frame-domain gate needs the exact canvas→frame affine of every
        // frame; only the registered/drizzled path has one (Python likewise
        // only builds a sampler when `n > 1` frames are placed on a canvas).
        let maps: Option<Vec<dwt_rs::lsp::Map>> = match (register, lsp_plan) {
            (true, Some(pl)) if frames.len() > 1 => Some(
                sims.iter()
                    .map(|s| {
                        dwt_rs::lsp::Map::from_sim(pl.s as f64, pl.ox as f64, pl.oy as f64, s)
                    })
                    .collect(),
            ),
            _ => None,
        };
        let (nl, npx) = dwt_rs::lsp::process_auto(
            &mut image,
            None,
            maps.as_ref().map(|_| frames.as_slice()),
            maps.as_deref(),
            Some(sf),
        );
        let npix = (image.w * image.h) as f64;
        println!(
            "[LSPR] 结构排异：检出并扣除 {} 条细长结构，改动 {} 像素（{:.3}%），用时 {:.2}s",
            nl,
            npx,
            if npix > 0.0 { 100.0 * npx as f64 / npix } else { 0.0 },
            t_l.elapsed().as_secs_f32()
        );
    }
    if (scale_out - 1.0).abs() > 1e-9 {
        for v in &mut image.d {
            *v *= scale_out;
        }
    }
    println!("[量纲] 成品回乘 ×{scale_out}");

    // Final scale calibration against a reference (--match-scale).  For a
    // colour product the scale is applied to the merged RGB, never per channel.
    if ch.is_none() {
        if let Some(rm) = refm {
            let mut vals: Vec<f32> = image.d.iter().copied().filter(|v| v.is_finite()).collect();
            if !vals.is_empty() {
                let om = median(&mut vals);
                if om.abs() > 1e-30 && rm.is_finite() && rm > 0.0 {
                    let k = rm / om;
                    for v in &mut image.d {
                        *v *= k;
                    }
                    println!("[量纲] 按参考图标定：×{k:.4}（天空 {om:.6e} → {rm:.6e}）");
                }
            }
        }
    }
    let suffix = ch.map(|c| c.to_string());
    let stem = out_stem(&a.tag, suffix.as_deref());

    // ---- coverage map -----------------------------------------------------
    // Python's drizzle returns `ncov` (frames per output pixel); the
    // `--aligned` fast path has no such accumulator, so count the finite
    // frames per pixel instead of dropping `_ncov.npy` altogether.
    if cov_acc.is_empty() {
        cov_acc = coverage_count(&frames, image.w, image.h);
    }
    if cov_acc.is_empty() {
        // Python's wgpu fallback: covered pixels get the frame count
        let n = frames.len() as f32;
        cov_acc = image
            .d
            .iter()
            .map(|v| if v.is_finite() && *v != 0.0 { n } else { 0.0 })
            .collect();
    }
    // The drizzle branch has no n_eff map either; the frame count is the
    // equal-weight limit of Python's `(Σw)²/Σw²`, so reuse the coverage.
    if neff.len() != image.d.len() && cov_acc.len() == image.d.len() {
        neff = cov_acc.clone();
    }

    // ---- 参考域对齐精修（`--ref-warp`）--------------------------------------
    // 相似变换（k、θ、平移）吃不掉「各向异性尺度」：实测 8 帧成品相对参考 master
    // 在 y 上长 +3.2e-4、x 上短 -9.4e-5（4408 行上约 1.4 px 的拉伸），四角因此
    // 各差 0.4~1.0 px 且方向不齐。这一层在成品自己的星点上拟合一次 6 参数仿射，
    // 把成品重采样到参考栅格：尺寸/方向不变、不裁切、只挪亚像素。`--ref-warp 0`
    // 关掉这条链，逐帧相似变换就是最终几何。
    if a.ref_warp != 0.0 && !size_only {
        if let Some(cim) = canvas_img.as_ref() {
            if cim.w == image.w && cim.h == image.h {
                let t_rw = Instant::now();
                // 成品的覆盖边缘是 NaN（未落点），检测器吃不了 NaN，先铺天空。
                let san = {
                    let v: Vec<f32> = image.d.iter().copied().filter(|v| v.is_finite()).collect();
                    let sky = if v.is_empty() { 0.0 } else { median_of(&v) };
                    let mut d = image.d.clone();
                    for p in d.iter_mut() {
                        if !p.is_finite() {
                            *p = sky;
                        }
                    }
                    Img::from_vec(image.w, image.h, d)
                };
                let detect = |img: &Img| -> Vec<(f32, f32, f32)> {
                    let st = dwt_rs::detect::build_star_table(img, 1200, 26, 18.0);
                    dwt_rs::register::centroids(img, &st, 8)
                        .into_iter()
                        .filter(|v| v.0.is_finite() && v.1.is_finite())
                        .collect()
                };
                let rc = detect(cim);
                let mc = detect(&san);
                match dwt_rs::refwarp::refine(&image, &rc, &mc) {
                    Some((warped, msg)) => {
                        println!(
                            "[refwarp] 参考域精修 {msg}  用时 {:.2}s",
                            t_rw.elapsed().as_secs_f32()
                        );
                        image = warped;
                        let after = {
                            let v: Vec<f32> =
                                image.d.iter().copied().filter(|v| v.is_finite()).collect();
                            let sky = if v.is_empty() { 0.0 } else { median_of(&v) };
                            let mut d = image.d.clone();
                            for p in d.iter_mut() {
                                if !p.is_finite() {
                                    *p = sky;
                                }
                            }
                            Img::from_vec(image.w, image.h, d)
                        };
                        let mc2 = detect(&after);
                        if let Some((_, r2, n2)) = dwt_rs::refwarp::fit(&rc, &mc2) {
                            println!("[refwarp] 复测 {n2} 颗星  rms={r2:.3}px");
                        }
                    }
                    None => println!("[refwarp] 残差在容差内或解不稳定，未重采样"),
                }
            }
        }
    }

    // ---- PWS properties ---------------------------------------------------
    let sig_ok: Vec<f32> = sigmas.iter().copied().filter(|v| v.is_finite()).collect();
    let neff_ok: Vec<f32> = neff.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    let fwhm_output = {
        // `stars` are in input-frame coordinates; after `--crop` the product is a
        // sub-rectangle, so measure on stars detected in the product itself
        // (the tuner only needs a consistent ruler for the same crop).
        let probe = build_star_table(&image, 80, 26, 25.0);
        let v = if probe.is_empty() { f32::NAN } else { measure_fwhm_search(&image, &probe, 16, 0) };
        if v.is_finite() && v > 0.0 { Some(v as f64) } else { None }
    };
    let diag = PwsDiag {
        a: Some(a.a_exp as f64),
        b: Some(a.b_exp as f64),
        rej_k: Some(a.rej_k as f64),
        rej_gate: Some(1.0 / 3.0),
        scale_out: if scale_out.is_finite() { Some(scale_out as f64) } else { None },
        rej_rate: if rej_rate.is_finite() { Some(rej_rate as f64) } else { None },
        star_count: Some(stars.len() as i64),
        fwhm_frame_median: Some(fmed as f64),
        fwhm_output,
        neff_median: if neff_ok.is_empty() { None } else { Some(median_of(&neff_ok) as f64) },
        sigma_frame_median: if sig_ok.is_empty() {
            None
        } else {
            Some(median_of(&sig_ok) as f64 * scale_out as f64)
        },
        sigma_sky: sky_sigma(&image),
    };

    // ---- product header: Python's `_aggregate_fits_keywords` + `_pws_props` --
    let mut keywords = aggregate_fits_keywords(&metas, &expts);
    // A re-stacked product carries our own three keywords; they must not shadow
    // the freshly computed ones (Python skips them in `_aggregate_fits_keywords`)
    keywords.retain(|k| !matches!(k.name.as_str(), "TOTALEXP" | "NCOMBINE" | "STACKMODE"));
    let mut properties = aggregate_properties(&metas);
    properties.extend(pws_properties(&diag));

    let path = a.out.join(format!("{stem}.xisf"));
    let mode_text = format!("PWS A={} B={} rej_k={}", a.a_exp, a.b_exp, a.rej_k);
    let meta = OutMeta {
        total_exp: expts.iter().sum(),
        ncombine: frames.len() as u32,
        stack_mode: mode_text,
        keywords: keywords.clone(),
        properties,
    };
    write_xisf(&path, &image, &meta)?;
    println!("[输出] {}  {}x{}  值域 {:.4e}~{:.4e}", path.display(), image.w, image.h,
        image.d.iter().cloned().fold(f32::INFINITY, f32::min),
        image.d.iter().cloned().fold(0.0f32, f32::max));
    // Python prints this line right after the product (`pws.py:5360`); the tune
    // driver parses it to rank candidates, so keep the exact wording.
    if let (Some(fo), Some(fs)) = (diag.fwhm_output, diag.fwhm_frame_median) {
        let gain = if fs > 0.0 { (1.0 - fo / fs) * 100.0 } else { 0.0 };
        println!(
            "成品星点 FWHM {:.2}px 单帧中位 {:.2}px 改善 {:+.2}%  N_eff 中位 {:.2}  排异剔除率 {:.2}%",
            fo,
            fs,
            gain,
            diag.neff_median.unwrap_or(0.0),
            diag.rej_rate.unwrap_or(0.0) * 100.0
        );
    }

    // ---- diagnostic maps --------------------------------------------------
    // `rfield` is the R support field *and* the drizzle weight map: the scatter
    // reads it as `wmap[y * fw + x]` with `fw = frame.w` (drizzle.rs:579) and
    // `strip_weights_ext` sized every weight image from it, so it always lives on
    // the **input-pixel** grid -- never on the canvas, never cropped.  `--crop`
    // only moves the output window; cutting this field handed the next CFA
    // channel a 400x400 slice while the frames were still 3840x2160 wide, which
    // is exactly the `len 160000 but index ~4.2e6` panic (index = y * fw + x).
    //
    // The maps below are a *separate copy*.  Python keeps the support field at
    // (at most) half resolution and zooms it to the canvas at the very end
    // (`core/pws.py:4289`, `np.clip(ndimage.zoom(R,2,order=1)[:H,:W],0,1)`), then
    // slices it together with `Stk` (`core/pws.py:5377`): resample through the
    // *uncropped* canvas and cut the same rectangle the stack took.
    let weight_field = rfield;
    let rmap = match (plan_full, win) {
        (Some(pf0), Some((wy, wx))) => {
            // `grid_g` is the coarsening *inside* the canvas, so it is not the
            // zoom factor: with `--drizzle-scale 2` the field is 3840x2160 while
            // `pf0` is 7680x4320 and `grid_g` is 1.  Take the factor from the two
            // grids themselves.
            let g = if weight_field.w > 0 && pf0.w >= weight_field.w {
                (pf0.w / weight_field.w).max(1)
            } else {
                1
            };
            let full = if weight_field.w == pf0.w && weight_field.h == pf0.h {
                weight_field.clone()
            } else if g > 1 {
                dwt_rs::drizzle::upsample_linear(&weight_field, &pf0, g)
            } else {
                weight_field.clone()
            };
            if full.w >= wx + image.w && full.h >= wy + image.h {
                full.crop(wx, wy, image.w, image.h)
            } else {
                full
            }
        }
        _ => if grid_g > 1 && (weight_field.w != image.w || weight_field.h != image.h) {
            dwt_rs::drizzle::upsample_linear(
                &weight_field,
                &Plan { s: 1.0, ox: 0.0, oy: 0.0, w: image.w, h: image.h },
                grid_g,
            )
        } else if weight_field.w == image.w && weight_field.h == image.h {
            weight_field.clone()
        } else {
            // no `--crop`: the field is on the frame/accum grid, the product on
            // the canvas -- resample so the diagnostic maps keep its geometry
            let g = if weight_field.w > 0 && image.w >= weight_field.w {
                (image.w / weight_field.w).max(1)
            } else {
                1
            };
            dwt_rs::drizzle::upsample_linear(
                &weight_field,
                &Plan { s: 1.0, ox: 0.0, oy: 0.0, w: image.w, h: image.h },
                g,
            )
        },
    };
    // Python writes the quarter-resolution maps and the weights table on every
    // run; the full-resolution copies are the `DWT_SAVE_AUX=1` extra.
    if cov_acc.len() == image.d.len() {
        write_npy_f32(&a.out.join(format!("{stem}_ncov.npy")), &cov_acc, image.h, image.w)?;
        let (q, qh, qw) = dwt_rs::cropcover::q4_mean(&cov_acc, image.h, image.w);
        if qh > 0 {
            write_npy_f32(&a.out.join(format!("{stem}_ncov_q4.npy")), &q, qh, qw)?;
        }
    }
    if rmap.d.len() == image.d.len() {
        let (q, qh, qw) = dwt_rs::cropcover::q4_mean(&rmap.d, image.h, image.w);
        if qh > 0 {
            write_npy_f32(&a.out.join(format!("{stem}_R_q4.npy")), &q, qh, qw)?;
        }
    }
    if neff.len() == image.d.len() {
        let (q, qh, qw) = dwt_rs::cropcover::q4_mean(&neff, image.h, image.w);
        if qh > 0 {
            write_npy_f32(&a.out.join(format!("{stem}_neff_q4.npy")), &q, qh, qw)?;
        }
    }
    if a.save_aux {
        if rmap.d.len() == image.d.len() {
            write_npy_f32(&a.out.join(format!("{stem}_R.npy")), &rmap.d, rmap.h, rmap.w)?;
        }
        if neff.len() == image.d.len() {
            write_npy_f32(&a.out.join(format!("{stem}_neff.npy")), &neff, image.h, image.w)?;
        }
    }
    {
        let mut txt = String::from("# idx fwhm_px C_sharp sigma S_snr\n");
        for i in 0..frames.len() {
            // Python: np.savetxt(..., fmt='%.6g') over [idx, fwhm, C, sig_out, S].
            txt.push_str(&format!(
                "{} {} {} {} {}\n",
                i,
                py_g6(fwhms[i] as f64),
                py_g6(c[i] as f64),
                py_g6(sigmas[i] as f64 * scale_out as f64),
                py_g6(s[i] as f64)
            ));
        }
        std::fs::write(a.out.join(format!("{stem}_weights.txt")), txt)
            .map_err(|e| format!("write weights: {e}"))?;
    }

    // ---- auto crop (`crop_cover`, Python's cropcover.crop_box) -------------
    if a.crop_cover > 0.0 && cov_acc.len() == image.d.len() {
        if let Some((y0, y1, x0, x1)) = dwt_rs::cropcover::crop_box(
            &cov_acc,
            image.w,
            image.h,
            a.crop_cover as f64,
            3.0,
        ) {
            let (bh, bw) = (y1 - y0, x1 - x0);
            if bh >= 32 && bw >= 32 {
                let sub = image.crop(x0, y0, bw, bh);
                let mut cprops = aggregate_properties(&metas);
                let cmode = format!("PWS A={} B={} crop={}", a.a_exp, a.b_exp, a.crop_cover);
                cprops.extend(pws_properties(&diag.autocrop_subset()));
                let cmeta = OutMeta {
                    total_exp: expts.iter().sum(),
                    ncombine: frames.len() as u32,
                    stack_mode: cmode,
                    keywords: keywords.clone(),
                    properties: cprops,
                };
                let cpath = a.out.join(format!("{stem}_autocrop.xisf"));
                write_xisf(&cpath, &sub, &cmeta)?;
                if rmap.d.len() == image.d.len() {
                    let (v, vh, vw) = dwt_rs::cropcover::crop_map(&rmap.d, image.w, y0, y1, x0, x1);
                    write_npy_f32(&a.out.join(format!("{stem}_autocrop_R.npy")), &v, vh, vw)?;
                }
                if neff.len() == image.d.len() {
                    let (v, vh, vw) = dwt_rs::cropcover::crop_map(&neff, image.w, y0, y1, x0, x1);
                    write_npy_f32(&a.out.join(format!("{stem}_autocrop_neff.npy")), &v, vh, vw)?;
                }
                println!("[输出] {}  {}x{}  裁边 x={x0} y={y0}", cpath.display(), bw, bh);
            }
        }
    }

    // ---- native 1x copy (Python `native_1x`, pws.py:5487) -----------------
    // Losing the drizzle gain on purpose: NxN block mean of the finished stack,
    // so the "native" product is directly comparable with the input sampling.
    if a.native_1x > 0 {
        let fx = if will_drz {
            out_plan.map(|p| p.s.round().max(1.0) as usize).unwrap_or(1)
        } else {
            1
        };
        if fx > 1 {
            let b = dwt_rs::feat::block_mean(&image, fx);
            let bmeta = OutMeta {
                total_exp: expts.iter().sum(),
                ncombine: frames.len() as u32,
                stack_mode: format!("PWS A={} B={} 1x", a.a_exp, a.b_exp),
                keywords: keywords.clone(),
                properties: aggregate_properties(&metas),
            };
            let one = a.out.join(format!("{stem}_1x.xisf"));
            write_xisf(&one, &b, &bmeta)?;
            println!(
                "[输出] 原生尺寸副本 {}  {}×{}（由 {fx}× 块平均 {}×{}）",
                one.display(),
                b.w,
                b.h,
                fx,
                fx
            );
            if neff.len() == image.d.len() {
                let nb = dwt_rs::feat::block_mean(
                    &Img { w: image.w, h: image.h, d: neff.clone() },
                    fx,
                );
                write_npy_f32(&a.out.join(format!("{stem}_1x_neff.npy")), &nb.d, nb.h, nb.w)?;
            }
            if rmap.d.len() == image.d.len() {
                let rb = dwt_rs::feat::block_mean(&rmap, fx);
                write_npy_f32(&a.out.join(format!("{stem}_1x_R.npy")), &rb.d, rb.h, rb.w)?;
            }
        } else {
            println!("[输出] 另存原尺寸：当前就是 1×，无需再缩");
        }
    }

    // ---- reference match (`--match`, Python matchref.apply) ----------------
    if let Some(rp) = a.match_ref.as_deref() {
        match read_xisf_luma(std::path::Path::new(rp)) {
            Ok((_m, reff)) => match dwt_rs::feat::match_to_ref(&image, &reff) {
                Ok((mo, sim)) => {
                    let mprops = aggregate_properties(&metas);
                    let mmeta = OutMeta {
                        total_exp: expts.iter().sum(),
                        ncombine: frames.len() as u32,
                        stack_mode: format!("PWS A={} B={} match", a.a_exp, a.b_exp),
                        keywords: keywords.clone(),
                        properties: mprops,
                    };
                    let mp = a.out.join(format!("{stem}_match.xisf"));
                    write_xisf(&mp, &mo, &mmeta)?;
                    println!(
                        "[裁切] 匹配参考 {}  {}×{}  尺度 {:.4} 旋转 {:+.3}°  覆盖 {}",
                        mp.display(),
                        mo.w,
                        mo.h,
                        sim.k,
                        sim.theta,
                        sim.n
                    );
                }
                Err(e) => println!("[裁切] 失败：{e}"),
            },
            Err(e) => println!("[裁切] 失败：读参考图 {rp}: {e}"),
        }
    }

    let nf = image.d.iter().filter(|v| v.is_finite()).count();
    println!(
        "[时] 总计 {:.2}s  有效像素 {:.2}%",
        t_all.elapsed().as_secs_f32(),
        100.0 * nf as f32 / image.d.len() as f32
    );
    let cov = if cov_acc.is_empty() {
        image.d.iter().map(|v| if v.is_finite() { 1.0 } else { 0.0 }).collect()
    } else {
        cov_acc
    };
    let plan = out_plan.unwrap_or(Plan { s: 1.0, ox: 0.0, oy: 0.0, w: image.w, h: image.h });
    let emitted_share = if emit_share && share.is_none() {
        Some(Share {
            sims,
            plan,
            c,
            s,
            fwhms,
            star_grow,
            rfield: weight_field.clone(),
            probe,
            stars,
        })
    } else {
        None
    };
    Ok(RunOut {
        image,
        cov,
        share: emitted_share,
    })

}


fn out_stem(tag: &str, fname: Option<&str>) -> String {
    let mut parts = vec!["PWS".to_string()];
    if !tag.is_empty() {
        parts.push(tag.to_string());
    }
    if let Some(f) = fname {
        if !f.is_empty() {
            parts.push(f.to_string());
        }
    }
    parts.join("_")
}

/// Python's R reference (`drizzle.py:_sharp_ref_shift`): the k sharpest frames
/// are rolled by their integer shift, median-combined, and resampled once onto
/// the output canvas.  Building it from the raw frames instead (no roll, no
/// resample) smears the dithered PSF cores, so the envelope measured a blur that
/// is not in the data.
///
/// Python then measures that reference's own FWHM on the output grid and hands
/// the width to the R field (`core/pws.py: 参考像自量`).  The measurement lives
/// here because the projected star positions are already available.
///
/// Returns the reference on the canvas plus its measured width (σ in canvas
/// pixels), or `None` when the PSF fit fails.
fn sharp_ref(
    frames: &[Img],
    idx: &[usize],
    sims: &[dwt_rs::register::Sim],
    plan: &Plan,
    stars: &[(usize, usize)],
    probe: usize,
) -> (Img, Option<f32>) {
    let (h, w) = (frames[0].h, frames[0].w);
    let n = idx.len().max(1);
    let sx: Vec<i64> = idx.iter().map(|&i| sims[i].ux.round() as i64).collect();
    let sy: Vec<i64> = idx.iter().map(|&i| sims[i].uy.round() as i64).collect();
    let mut med = Img::new(w, h);
    let mut rowbuf = vec![0.0f32; n * w];
    let mut col = vec![0.0f32; n];
    for y in 0..h {
        for (q, &i) in idx.iter().enumerate() {
            let yy = (y as i64 - sy[q]).rem_euclid(h as i64) as usize;
            let src = &frames[i].d[yy * w..yy * w + w];
            let dst = &mut rowbuf[q * w..(q + 1) * w];
            for (x, d) in dst.iter_mut().enumerate() {
                *d = src[(x as i64 - sx[q]).rem_euclid(w as i64) as usize];
            }
        }
        for x in 0..w {
            for (q, c) in col.iter_mut().enumerate() {
                *c = rowbuf[q * w + x];
            }
            med.d[y * w + x] = median_of(&col);
        }
    }
    let sample = |coord: f32, n: usize| -> (usize, usize, f32) {
        let c = coord.max(0.0).min((n - 1) as f32);
        let i0 = c.floor() as usize;
        (i0, (i0 + 1).min(n - 1), c - i0 as f32)
    };
    let mut out = Img::new(plan.w, plan.h);
    for y in 0..plan.h {
        let yy = (y as f32 + 0.5 - plan.oy) / plan.s - 0.5;
        let (y0, y1, ty) = sample(yy, h);
        for x in 0..plan.w {
            let xx = (x as f32 + 0.5 - plan.ox) / plan.s - 0.5;
            let (x0, x1, tx) = sample(xx, w);
            let a = med.at(y0, x0) * (1.0 - tx) + med.at(y0, x1) * tx;
            let b = med.at(y1, x0) * (1.0 - tx) + med.at(y1, x1) * tx;
            out.set(y, x, a * (1.0 - ty) + b * ty);
        }
    }
    // Python measures the reference's own FWHM (`core/pws.py: 参考像自量`) and
    // hands *that* width to the R field: the median of the k sharpest frames is
    // sharper than the frame median, and the frame median would widen the
    // envelope by ~1.6x.  The projected star positions are only integer-accurate
    // here, so recentre by up to +-2 px inside the fixed-centre fit -- a
    // mis-centred fit inflates sigma (3 px reads as 7 px).
    let s = sims[probe];
    let th = s.theta.to_radians();
    let (ct, st) = (th.cos(), th.sin());
    let pts: Vec<(usize, usize)> = stars
        .iter()
        .map(|&(x, y)| {
            let (xf, yf) = (x as f32 + 0.5, y as f32 + 0.5);
            let cx = plan.s * (s.k * (ct * xf - st * yf) + s.ux) + plan.ox;
            let cy = plan.s * (s.k * (st * xf + ct * yf) + s.uy) + plan.oy;
            (cx.floor().max(0.0) as usize, cy.floor().max(0.0) as usize)
        })
        .collect();
    let fw = dwt_rs::detect::measure_fwhm_search(&out, &pts, 16, 2);
    let sigma = if fw.is_finite() && fw > 0.5 { Some(fw / 2.3548) } else { None };
    (out, sigma)
}

/// [`sharp_ref`] for a *rotated* stack: the k sharpest frames are drizzled onto
/// the output canvas at their own similarity transform and median-combined
/// there.
///
/// `sharp_ref` can only roll frames by an integer shift, which is why the caller
/// gated it behind `tmax < 0.5`.  A 176°-rotated stack therefore fell through to
/// a *frame-space* `stack_median`: the R field, the "参考像自量" width and (with
/// the old rule) the rejection anchor were all built on an image that is not on
/// the output grid — so σ_psf came out in frame pixels while everything
/// downstream consumed it as output pixels.
///
/// Returns the canvas reference, its per-pixel across-frame scale (1.4826·MAD of
/// the k samples) and the reference's own σ measured on the output grid.
fn sharp_ref_sim(
    frames: &[Img],
    idx: &[usize],
    sims: &[dwt_rs::register::Sim],
    plan: &Plan,
    stars: &[(usize, usize)],
    probe: usize,
    pixfrac: f32,
) -> (Img, Img, Option<f32>) {
    let k = idx.len().max(1);
    let mut planes: Vec<Img> = Vec::with_capacity(k);
    let mut ones: Vec<f32> = Vec::new();
    for &i in idx {
        let s = sims[i];
        if ones.len() != frames[i].d.len() {
            ones = vec![1.0f32; frames[i].d.len()];
        }
        let mut acc = dwt_rs::drizzle::Acc::new(*plan);
        dwt_rs::drizzle::drizzle_add(&mut acc, &frames[i], s.ux, s.uy, s.theta, s.k, pixfrac, &ones);
        planes.push(acc.finish());
    }
    let n = plan.w * plan.h;
    let mut med = Img::new(plan.w, plan.h);
    let mut sc = Img::new(plan.w, plan.h);
    let mut col: Vec<f32> = vec![0.0f32; k];
    let mut ad: Vec<f32> = vec![0.0f32; k];
    for p in 0..n {
        let mut cnt = 0usize;
        for pl in planes.iter() {
            let v = pl.d[p];
            if v.is_finite() {
                col[cnt] = v;
                cnt += 1;
            }
        }
        if cnt == 0 {
            med.d[p] = f32::NAN;
            sc.d[p] = f32::NAN;
            continue;
        }
        let vals = &col[..cnt];
        let mm = median_of(vals);
        med.d[p] = mm;
        if cnt >= 3 {
            for j in 0..cnt {
                ad[j] = (vals[j] - mm).abs();
            }
            sc.d[p] = 1.4826 * median_of(&ad[..cnt]);
        } else {
            sc.d[p] = f32::NAN;
        }
    }
    let s = sims[probe];
    let th = s.theta.to_radians();
    let (ct, st) = (th.cos(), th.sin());
    let pts: Vec<(usize, usize)> = stars
        .iter()
        .map(|&(x, y)| {
            let (xf, yf) = (x as f32 + 0.5, y as f32 + 0.5);
            let cx = plan.s * (s.k * (ct * xf - st * yf) + s.ux) + plan.ox;
            let cy = plan.s * (s.k * (st * xf + ct * yf) + s.uy) + plan.oy;
            (cx.floor().max(0.0) as usize, cy.floor().max(0.0) as usize)
        })
        .collect();
    let fw = dwt_rs::detect::measure_fwhm_search(&med, &pts, 16, 2);
    if std::env::var("DWT_RS_DEBUG").is_ok() {
        let per: Vec<f32> = planes
            .iter()
            .map(|p| dwt_rs::detect::measure_fwhm_search(p, &pts, 16, 2))
            .collect();
        let mut srt = per.clone();
        srt.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "[dbg] sharp_ref_sim 单帧画布 FWHM {:?} 中位 {:.2}  中位合成 {:.2}",
            per.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>(),
            median_of(&srt),
            fw
        );
    }
    let sigma = if fw.is_finite() && fw > 0.5 { Some(fw / 2.3548) } else { None };
    (med, sc, sigma)
}

fn median_strided(img: &Img, step: usize) -> f32 {
    let mut v: Vec<f32> = Vec::new();
    let mut y = 0;
    while y < img.h {
        let mut x = 0;
        while x < img.w {
            v.push(img.d[y * img.w + x]);
            x += step;
        }
        y += step;
    }
    median(&mut v)
}

/// `DWT_DetailCore.locate_extended_source`: 32 px block medians, 3 px Gaussian
/// smoothing, minus the median, then the brightest block.
fn locate_extended_source(img: &Img) -> (usize, usize) {
    const B: usize = 32;
    let ny = img.h / B;
    let nx = img.w / B;
    if ny == 0 || nx == 0 {
        return (img.h / 2, img.w / 2);
    }
    let mut grid = Img::new(nx, ny);
    let mut block = Vec::with_capacity(B * B);
    for j in 0..ny {
        for i in 0..nx {
            block.clear();
            for y in 0..B {
                let row = (j * B + y) * img.w + i * B;
                block.extend_from_slice(&img.d[row..row + B]);
            }
            grid.d[j * nx + i] = median(&mut block);
        }
    }
    let smooth = dwt_rs::image::gaussian_filter(&grid, 3.0);
    let m = median_of(&smooth.d);
    let mut best = (0usize, 0usize);
    let mut bv = f32::NEG_INFINITY;
    for j in 0..ny {
        for i in 0..nx {
            let v = smooth.d[j * nx + i] - m;
            if v > bv {
                bv = v;
                best = (j, i);
            }
        }
    }
    (((best.0 as f32 + 0.5) * B as f32) as usize, ((best.1 as f32 + 0.5) * B as f32) as usize)
}

fn collect_frames(
    dir: &Path,
    allow_aligned: bool,
    include_registered: bool,
) -> Result<Vec<PathBuf>, String> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
        let rd = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out)?;
            } else if p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("xisf"))
                == Some(true)
            {
                out.push(p);
            }
        }
        Ok(())
    }
    let mut all = Vec::new();
    walk(dir, &mut all)?;
    all.sort_by_key(|p| p.to_string_lossy().to_lowercase());
    all.retain(|p| {
        let s = p.to_string_lossy().to_lowercase();
        let seg: Vec<&str> = s.split(['/', '\\']).collect();
        let mut bad = vec!["flat", "dark", "bias"];
        if !include_registered {
            bad.extend(["registered", "registration", "aligned"]);
        }
        for part in &seg[..seg.len().saturating_sub(1)] {
            if bad.iter().any(|b| part.contains(b)) {
                return false;
            }
        }
        allow_aligned || !bad.iter().any(|b| s.contains(b))
    });
    Ok(all)
}

/// Filter name from the file name (`..._FILTER-O_...` or `DATE_x_O_-...`).
fn filter_hint(p: &Path) -> String {
    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(i) = name.find("FILTER-") {
        let rest = &name[i + 7..];
        let end = rest.find('_').unwrap_or(rest.len());
        return rest[..end].to_string();
    }
    let parts: Vec<&str> = name.split('_').collect();
    if parts.len() > 2 && parts[2].len() == 1 && parts[2].chars().all(|c| c.is_ascii_alphabetic()) {
        return parts[2].to_string();
    }
    String::new()
}

#[cfg(test)]
mod args_defaults_tests {
    use super::*;

    /// CLI 默认值必须与 Python 版一致：`cfa_raw=auto`、`gpu=auto`，以及新接线的那些
    /// 参数各自的「不生效」默认。
    ///
    /// 唯一的例外是 `fwhm_search`：Python 默认 0，本实现默认 32。星表取自单一探针帧，
    /// 而本组数据的帧间抖动最大到 ~20px，`search=0` 时 33x33 窗口会落到天空上，
    /// 自由中心拟合收敛到 σ 下限（0.35px）⇒ 帧 FWHM 读数 0.82px、清晰度权重被放大
    /// 到 clamp 上限 11.4 倍，坏帧主导叠加、参考像被拉宽到 7.9px。默认 32 让读数
    /// 落在单帧真值 2.5–3.7px（见 detect.rs::fwhm_tests 与 hfg 实跑日志）。
    #[test]
    fn defaults_match_the_python_reference() {
        let a = Args::default();
        assert_eq!(a.fwhm_search, 32);
        assert_eq!(a.cfa_raw, "auto");
        assert_eq!(a.gpu, "auto");
        assert_eq!(a.snr_clip, 3.0);
        assert!(a.rej_z);
        assert_eq!(a.rej_mode, RejMode::Winsor);
        assert_eq!(a.flux_pow, 0.0);
        assert_eq!(a.sharp_w, 0.0);
        assert_eq!(a.r_mode, RMode::Max);
        assert_eq!(a.r_win, 0.0);
        assert_eq!(a.r_k, 3.0);
        assert_eq!(a.bg_r, 0.0);
        assert_eq!(a.kernel, "box");
        assert_eq!(a.psf_target, 50.0);
        assert!(!a.two_pass);
        assert_eq!(a.fwhm_max, 0.0);
        // 默认参数下 GPU 门控不触发（gpu=auto 仍按老行为走 GPU）
        assert!(gpu_unhonored(&a).is_none());
    }
}

#[cfg(test)]
mod nan_sort_tests {
    use super::*;

    /// 回归：M81 60 帧在 `--limit 60` 时 `fwhms` 里混进了 NaN（某帧 FWHM 测不出来），
    /// 旧的 `partial_cmp(..).unwrap_or(Equal)` 比较器违反全序，`sort_by` 直接 panic。
    /// 现在用 `total_cmp`：含 NaN 的向量必须排完不 panic，且 NaN 落在末尾。
    #[test]
    fn sharpest_order_survives_nan() {
        let vals = [3.5f32, f32::NAN, 1.25, f32::NEG_INFINITY, 2.0, f32::NAN, 0.9];
        let order = sharpest_order(&vals);
        assert_eq!(order.len(), vals.len());
        assert_eq!(order, vec![3, 6, 2, 4, 0, 1, 5]);
        assert!(vals[order[5]].is_nan() && vals[order[6]].is_nan());
    }

    /// 200 个元素 + 29 个 NaN：旧比较器在这规模上必 panic（driftsort 的
    /// bidirectional_merge 会检出非全序），这里断言排完且下标是排列。
    #[test]
    fn sharpest_order_no_panic_many_nans() {
        let vals: Vec<f32> = (0..200)
            .map(|i| if i % 7 == 0 { f32::NAN } else { (i as f32 * 0.37).sin() })
            .collect();
        let order = sharpest_order(&vals);
        let mut seen = vec![false; vals.len()];
        for &i in &order {
            assert!(!seen[i], "下标 {i} 重复");
            seen[i] = true;
        }
        assert!(seen.iter().all(|&s| s));
        // 有限值全部排在 NaN 之前
        let first_nan = order.iter().position(|&i| vals[i].is_nan()).unwrap();
        assert!(order[first_nan..].iter().all(|&i| vals[i].is_nan()));
        assert_eq!(order.len() - first_nan, 29);
    }

    /// Parity flags: every newly wired option parses to the documented field.
    #[test]
    fn parity_flags_parse() {
        let argv: Vec<String> = [
            "--photos", "P", "--out", "O", "--tune", "3", "--tune-a", "10, 14", "--tune-jobs", "4",
            "--native-1x", "--sharp-tiles", "6", "--xdrz", "X", "--match", "M", "--cache", "0",
            "--cache-dir", "C", "--frames-dir", "F", "--keep-frames", "--c-star", "16",
            "--cfa-grid", "own",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let a = parse_args_from(argv).unwrap();
        assert_eq!(a.tune, 3);
        assert_eq!(a.tune_a, "10, 14");
        assert_eq!(a.tune_jobs, 4);
        assert_eq!(a.native_1x, 1);
        assert_eq!(a.sharp_tiles, 6);
        assert_eq!(a.xdrz.as_deref(), Some("X"));
        assert_eq!(a.match_ref.as_deref(), Some("M"));
        assert!(!a.cache);
        assert_eq!(a.cache_dir.as_deref(), Some("C"));
        assert_eq!(a.frames_dir.as_deref(), Some("F"));
        assert!(a.keep_frames);
        assert_eq!(a.c_star, 16);
        assert_eq!(a.cfa_grid.as_deref(), Some("own"));
    }

    /// `--native-1x` without a value means 1 (same boolean-ish convention as
    /// the other switches), and `--cache` without a value means on.
    #[test]
    fn parity_switches_accept_bare_form() {
        let argv: Vec<String> =
            ["--photos", "P", "--native-1x", "--cache"].iter().map(|s| s.to_string()).collect();
        let a = parse_args_from(argv).unwrap();
        assert_eq!(a.native_1x, 1);
        assert!(a.cache);
        // `--cache` default is already true; the explicit 0 form above must win.
    }

    /// The new fields keep Python's "off" defaults.
    #[test]
    fn parity_defaults_are_off() {
        let a = Args::default();
        assert_eq!(a.tune, 0);
        assert_eq!(a.tune_a, "10,14,20");
        assert_eq!(a.tune_jobs, 2);
        assert_eq!(a.native_1x, 0);
        assert_eq!(a.sharp_tiles, 0);
        assert!(a.xdrz.is_none() && a.match_ref.is_none() && a.frames_dir.is_none());
        assert!(!a.keep_frames);
        assert_eq!(a.c_star, 64);
        assert!(a.cache);
        assert_eq!(a.cfa_grid.as_deref(), Some("shared"));
    }

    /// `--cfa-debayer` 的合法值只有 bilinear / vng；`superpixel` 必须已经不在
    /// 列表里（GUI 下拉与这里是同一份口径，见 dwt-gui/src/app.rs 的同名单测）。
    #[test]
    fn cfa_debayer_choices_are_bilinear_and_vng_only() {
        assert_eq!(CFA_DEBAYER_CHOICES, ["bilinear", "vng"]);
        assert!(!CFA_DEBAYER_CHOICES.contains(&"superpixel"));
        // 默认值必须落在合法列表里，否则默认跑一次就会打印「未实现」。
        assert!(CFA_DEBAYER_CHOICES.contains(&Args::default().cfa_debayer.as_str()));
    }

    /// 全是 NaN 也不能崩，并且保持原顺序（全序下互相相等，稳定排序）。
    #[test]
    fn sharpest_order_all_nan() {
        let vals = [f32::NAN; 5];
        assert_eq!(sharpest_order(&vals), vec![0, 1, 2, 3, 4]);
        assert!(sharpest_order(&[]).is_empty());
    }
}
