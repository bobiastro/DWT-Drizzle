//! `gpu_check` — wgpu 后端的自检与基准工具。
//!
//! 三个子命令：
//!   * `probe`  — 只初始化适配器，打印后端/型号/limits/free memory，
//!                用来证明「适配器能被独立进程初始化」，也是 `cargo test` 之外
//!                做 GPU 自检的入口（libtest 线程栈太小，见 README）。
//!   * `bench`  — 从准备好的 `.dat` 帧流里取 N 帧，跑一遍 CPU 与 GPU，出
//!                `corr` / `max|Δ|/sky` / 耗时 / 加速比 / 显存峰值。
//!   * `emit`   — 把 `.dat` 帧流裁成 XISF 目录，便于用真 CLI 端到端跑。
//!
//! 这一份刻意不依赖 `--features gpu` 之外的任何东西，`cargo build -p dwt-rs
//! --bin gpu_check` 即可。

use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use dwt_rs::drizzle::{drizzle_add_many, Acc, FramePlace, Plan};
use dwt_rs::image::Img;
use dwt_rs::stack::{reject_ext, strip_weights_ext, RejMode, WeightOpts};

const REJ_GATE: f32 = 1.0 / 3.0;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().cloned().unwrap_or_default();
    let code = match cmd.as_str() {
        "probe" => probe(),
        "bench" => bench(&argv[1..]),
        "emit" => emit(&argv[1..]),
        _ => {
            eprintln!(
                "usage:\n  \
                 gpu_check probe\n  \
                 gpu_check bench [--frames N] [--scale S] [--crop WxH] [--cpu-only] [--gpu-only]\n  \
                 gpu_check emit --out DIR [--frames N] [--crop WxH]"
            );
            2
        }
    };
    std::process::exit(code);
}

// ---------------------------------------------------------------------------
// probe
// ---------------------------------------------------------------------------

fn probe() -> i32 {
    use dwt_rs::gpu;
    match gpu::probe() {
        Ok(p) => {
            println!("[wgpu][probe] adapter={}", p.name);
            println!("[wgpu][probe] backend={} device_type={}", p.backend, p.device_type);
            println!("[wgpu][probe] is_software_adapter={}", p.software);
            println!("[wgpu][probe] max_buffer_size={}", p.max_buffer_size);
            println!("[wgpu][probe] max_storage_buffers_per_stage={}", p.max_storage_buffers);
            println!("[wgpu][probe] max_workgroup_size={}", p.max_workgroup);
            println!("[wgpu][probe] max_compute_invocations={}", p.max_invocations);
            println!("[wgpu][probe] available()={}", gpu::available());
            0
        }
        Err(e) => {
            println!("[wgpu][probe] 失败：{e}");
            println!("[wgpu][fallback] reason=probe_failed:{e}");
            1
        }
    }
}

// ---------------------------------------------------------------------------
// 帧流
// ---------------------------------------------------------------------------

const DEFAULT_DAT: &str = "G:/DWT/DWT/_DWT_frames/pws_frames_2160x2752_173.dat";
const DAT_W: usize = 2752;
const DAT_H: usize = 2160;

struct Opt {
    dat: String,
    frames: usize,
    scale: f32,
    crop: Option<(usize, usize)>,
    cpu_only: bool,
    gpu_only: bool,
    out: String,
    rej_k: f32,
    sky: f32,
}

fn parse(args: &[String]) -> Opt {
    let mut o = Opt {
        dat: DEFAULT_DAT.to_string(),
        frames: 8,
        scale: 1.0,
        crop: None,
        cpu_only: false,
        gpu_only: false,
        out: "out/gpu_check".to_string(),
        rej_k: 3.5,
        sky: 0.0,
    };
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned();
        match args[i].as_str() {
            "--dat" => o.dat = v.unwrap_or_default(),
            "--frames" => o.frames = v.and_then(|s| s.parse().ok()).unwrap_or(o.frames),
            "--scale" => o.scale = v.and_then(|s| s.parse().ok()).unwrap_or(o.scale),
            "--rej-k" => o.rej_k = v.and_then(|s| s.parse().ok()).unwrap_or(o.rej_k),
            "--sky" => o.sky = v.and_then(|s| s.parse().ok()).unwrap_or(o.sky),
            "--crop" => {
                if let Some(s) = v {
                    let p: Vec<usize> = s.split(['x', 'X']).filter_map(|t| t.parse().ok()).collect();
                    if p.len() == 2 {
                        o.crop = Some((p[0], p[1]));
                    }
                }
            }
            "--cpu-only" => o.cpu_only = true,
            "--gpu-only" => o.gpu_only = true,
            "--out" => o.out = v.unwrap_or_default(),
            _ => {}
        }
        i += 1;
    }
    o
}

/// 从 `pws_frames_{H}x{W}_{N}.dat` 读前 `count` 帧（纯 f32、行主序、逐帧拼接）。
/// `crop` 给定时只取左上角窗口，方便快速迭代。
fn load_frames(path: &str, count: usize, crop: Option<(usize, usize)>) -> Result<(Vec<Img>, usize, usize), String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let meta = f.metadata().map_err(|e| format!("stat {path}: {e}"))?;
    let per = DAT_W * DAT_H * 4;
    let total = meta.len() as usize / per;
    if total == 0 {
        return Err(format!("{path} 太短，不像帧流（{} B）", meta.len()));
    }
    let count = count.min(total);
    let (cw, ch) = crop.unwrap_or((DAT_W, DAT_H));
    let (cw, ch) = (cw.min(DAT_W), ch.min(DAT_H));
    let mut frames = Vec::with_capacity(count);
    let mut buf = vec![0.0f32; DAT_W * DAT_H];
    let mut bytes: Vec<u8> = vec![0u8; DAT_W * DAT_H * 4];
    for i in 0..count {
        f.seek(SeekFrom::Start((i * per) as u64))
            .map_err(|e| format!("seek frame {i}: {e}"))?;
        f.read_exact(&mut bytes).map_err(|e| format!("read frame {i}: {e}"))?;
        // SAFETY 不需要：用 bytemuck 的 cast 版本
        let vals: &[f32] = bytemuck::cast_slice(&bytes);
        buf.copy_from_slice(vals);
        if crop.is_none() {
            frames.push(Img::from_vec(DAT_W, DAT_H, buf.clone()));
        } else {
            let mut im = Img::new(cw, ch);
            for y in 0..ch {
                let s0 = y * DAT_W;
                im.d[y * cw..(y + 1) * cw].copy_from_slice(&buf[s0..s0 + cw]);
            }
            frames.push(im);
        }
    }
    let (h, w) = (frames[0].h, frames[0].w);
    Ok((frames, h, w))
}

fn emit(args: &[String]) -> i32 {
    let o = parse(args);
    let (frames, _, _) = match load_frames(&o.dat, o.frames, o.crop) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    if let Err(e) = std::fs::create_dir_all(&o.out) {
        eprintln!("mkdir {}: {e}", o.out);
        return 1;
    }
    for (i, fr) in frames.iter().enumerate() {
        let p = format!("{}/f{:04}.xisf", o.out, i);
        let meta = dwt_rs::xisf::OutMeta {
            total_exp: 0.0,
            ncombine: frames.len() as u32,
            stack_mode: "gpu_check emit".to_string(),
            keywords: Vec::new(),
            properties: Vec::new(),
        };
        if let Err(e) = dwt_rs::xisf::write_xisf(std::path::Path::new(&p), fr, &meta) {
            eprintln!("write {p}: {e}");
            return 1;
        }
    }
    println!("[emit] {} 帧 {}x{} -> {}", frames.len(), frames[0].w, frames[0].h, o.out);
    0
}

// ---------------------------------------------------------------------------
// bench
// ---------------------------------------------------------------------------

fn corr(a: &[f32], b: &[f32]) -> (f64, f64, usize) {
    let mut sa = 0.0f64;
    let mut sb = 0.0f64;
    let mut saa = 0.0f64;
    let mut sbb = 0.0f64;
    let mut sab = 0.0f64;
    let mut m = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..a.len().min(b.len()) {
        let (x, y) = (a[i], b[i]);
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let (x, y) = (x as f64, y as f64);
        sa += x;
        sb += y;
        saa += x * x;
        sbb += y * y;
        sab += x * y;
        m = m.max((x - y).abs());
        cnt += 1;
    }
    if cnt == 0 {
        return (f64::NAN, f64::NAN, 0);
    }
    let n = cnt as f64;
    let cov = sab / n - (sa / n) * (sb / n);
    let va = saa / n - (sa / n) * (sa / n);
    let vb = sbb / n - (sb / n) * (sb / n);
    let c = if va > 0.0 && vb > 0.0 { cov / (va.sqrt() * vb.sqrt()) } else { f64::NAN };
    (c, m, cnt)
}

fn bench(args: &[String]) -> i32 {
    let o = parse(args);
    let (frames, h, w) = match load_frames(&o.dat, o.frames, o.crop) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let n = frames.len();
    let np = h * w;
    println!(
        "[bench] 数据 {n} 帧 {w}x{h}（{:.1} Mpx/帧，{:.2} GB 原始）scale={} crop={:?}",
        np as f64 / 1e6,
        (n * np * 4) as f64 / 1e9,
        o.scale,
        o.crop
    );

    // ---- 帧参数（与管线同形：C = 均值，S = 1，σ = 全 1）---------------------
    let c: Vec<f32> = frames.iter().map(|f| f.d.iter().sum::<f32>() / np as f32).collect();
    let s: Vec<f32> = vec![1.0; n];
    let sig: Vec<f32> = vec![1.0; n];
    let mut rfield = Img::new(w, h);
    for (i, v) in rfield.d.iter_mut().enumerate() {
        // 确定性的「有信号区域」：中间 80% 为 1，边缘 0 —— 与真实 R 场的语义一致
        let (x, y) = (i % w, i / w);
        *v = if x > w / 10 && x < w - w / 10 && y > h / 10 && y < h - h / 10 { 1.0 } else { 0.0 };
    }
    let sky = o.sky;
    let a_exp = 7.0f32;
    let b_exp = 1.0f32;
    let beta = 0.0f32;
    let cap = 0.25f32;
    let rej_k = o.rej_k;
    let pixfrac = 1.0f32;
    let drz = o.scale != 1.0;
    let margin = if drz { 1.0 } else { 0.0 };

    let dx = vec![0.0f32; n];
    let dy = vec![0.0f32; n];
    let plan = Plan::new(w, h, &dx, &dy, o.scale, margin);
    println!(
        "[bench] 输出网格 {}x{}（{:.2} Mpx）drizzle_style={drz} margin={margin}",
        plan.w,
        plan.h,
        (plan.w * plan.h) as f64 / 1e6
    );

    // ---- CPU 参考 -----------------------------------------------------------
    let mut cpu_img: Option<(Img, Vec<f32>)> = None;
    if !o.gpu_only {
        let t_w = Instant::now();
        let wts = strip_weights_ext(&c, &s, &rfield, a_exp, b_exp, beta, cap, WeightOpts::default(), None, None);
        let tw = t_w.elapsed().as_secs_f64();
        let mut wts2 = wts.clone();
        drop(wts);
        let t_c = Instant::now();
        let (img, neff) = if drz {
            // main.rs 的 drizzle 分支：frame_sig=None、drizzle_style=true
            drop(reject_ext(&frames, &mut wts2, Some(&rfield), sky, rej_k, REJ_GATE, None, true, RejMode::Winsor));
            let places: Vec<FramePlace> = frames
                .iter()
                .zip(wts2.iter())
                .map(|(f, wt)| FramePlace {
                    img: f,
                    ux: 0.0,
                    uy: 0.0,
                    theta: 0.0,
                    k: 1.0,
                    w: &wt.d,
                    vsrc: None,
                    cfa: None,
                })
                .collect();
            let mut acc = Acc::new(plan);
            drizzle_add_many(&mut acc, &places, pixfrac);
            // main.rs 的 drizzle 分支把 `neff` 交给 cov（`Acc::cov`）——不是 den²/Σw²
            let cov = acc.cov.clone();
            (acc.finish(), cov)
        } else {
            let r = dwt_rs::stack::stack_strip(&frames, &mut wts2, Some(&rfield), sky, rej_k, REJ_GATE, Some(&sig));
            (r.image, r.neff)
        };
        let tc = t_c.elapsed().as_secs_f64();
        println!("[bench][cpu] weights {tw:.3}s  stack {tc:.3}s  合计 {:.3}s", tw + tc);
        cpu_img = Some((img, neff));
    }

    // ---- GPU ---------------------------------------------------------------
    if !o.cpu_only {
        let gpu_in = dwt_rs::gpu::GpuInput {
            frames: &frames,
            r: &rfield,
            c: &c,
            s: &s,
            sig: &sig,
            has_sig: !drz,
            a_exp,
            b_exp,
            beta,
            cap,
            sky,
            rej_k,
            rej_frac: REJ_GATE,
            m_ratio: 0.0,
            drizzle_style: drz,
            s_scale: o.scale,
            ox: plan.ox,
            oy: plan.oy,
            pixfrac,
            ow: plan.w,
            oh: plan.h,
            ux: &dx,
            uy: &dy,
        };
        // 设备初始化（D3D12 ~2 s，含 WGSL 编译）只在该进程第一次调用时发生；
        // 先热身一次，第二次才是「稳定态」的耗时。
        let t_warm = Instant::now();
        match dwt_rs::gpu::stack_gpu(&gpu_in) {
            Ok(_) => println!("[bench][gpu] 热身（含设备初始化/管线编译）{:.3}s", t_warm.elapsed().as_secs_f64()),
            Err(e) => {
                println!("[bench][gpu] 失败：{e}");
                println!("[wgpu][fallback] reason=bench_stack_failed:{e}");
                return 0;
            }
        }
        let t = Instant::now();
        match dwt_rs::gpu::stack_gpu(&gpu_in) {
            Ok((gimg, gneff)) => {
                let dt = t.elapsed().as_secs_f64();
                println!("[bench][gpu] {} {:.3}s", dwt_rs::gpu::adapter_info(), dt);
                if let Some((cimg, cneff)) = cpu_img {
                    let (cc, mm, cnt) = corr(&cimg.d, &gimg.d);
                    let nan_c = cimg.d.iter().filter(|v| !v.is_finite()).count();
                    let nan_g = gimg.d.iter().filter(|v| !v.is_finite()).count();
                    let nan_diff = (0..cimg.d.len())
                        .filter(|&i| cimg.d[i].is_finite() != gimg.d[i].is_finite())
                        .count();
                    println!("[bench][cmp] NaN cpu={nan_c} gpu={nan_g} 不一致={nan_diff}");
                    let denom = if sky.abs() > 0.0 { sky.abs() as f64 } else { 1.0 };
                    println!(
                        "[bench][cmp] corr={cc:.9} max|Δ|={mm:.3e} max|Δ|/sky={:.3e} 有效像素={cnt}/{}",
                        mm / denom,
                        cimg.d.len()
                    );
                    if cneff.len() == gneff.len() {
                        let (nc, nm, _) = corr(&cneff, &gneff);
                        println!("[bench][cmp] neff corr={nc:.9} max|Δneff|={nm:.3e}");
                        let mut wn: Vec<(f32, usize, f32, f32)> = (0..cneff.len())
                            .filter(|&i| cneff[i].is_finite() && gneff[i].is_finite())
                            .map(|i| ((cneff[i] - gneff[i]).abs(), i, cneff[i], gneff[i]))
                            .collect();
                        wn.sort_by(|a, b| b.0.total_cmp(&a.0));
                        for k in 0..wn.len().min(3) {
                            let (d, i, a, b) = wn[k];
                            println!(
                                "    neffworst[{k}] px={i} ({},{}) cpu={a:.4} gpu={b:.4} Δ={d:.3}",
                                i % gimg.w,
                                i / gimg.w
                            );
                        }
                    }
                    // 最差的几个像素：定位「是排异差异还是纯舍入」
                    let mut worst: Vec<(f32, usize, f32, f32)> = (0..cimg.d.len().min(gimg.d.len()))
                        .filter(|&i| cimg.d[i].is_finite() && gimg.d[i].is_finite())
                        .map(|i| ((cimg.d[i] - gimg.d[i]).abs(), i, cimg.d[i], gimg.d[i]))
                        .collect();
                    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for k in 0..worst.len().min(4) {
                        let (d, i, a, b) = worst[k];
                        println!(
                            "    worst[{k}] px={i} ({},{}) cpu={a:.7e} gpu={b:.7e} Δ={d:.3e}",
                            i % gimg.w,
                            i / gimg.w
                        );
                    }
                    println!("[bench][cmp] gpu_time={dt:.3}s");
                }
            }
            Err(e) => {
                println!("[bench][gpu] 失败：{e}");
                println!("[wgpu][fallback] reason=bench_stack_failed:{e}");
            }
        }
    }
    0
}
