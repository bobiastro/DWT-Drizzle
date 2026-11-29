//! 回归：`--crop N` + 未对齐配准 + `--drizzle` 在 CFA 三通道路径上 panic
//! （`drizzle.rs:579`，`index out of bounds: the len is 160000 but the index is ~4.2e6`）。
//!
//! 现场：G 通道先把已经裁成 N×N 的 R 支撑场写进 `Share`，R/B 通道再拿它当
//! **帧网格**权重图（`strip_weights_ext` 按它的尺寸建 `wmap`，而 scatter 用
//! `wmap[y * frame.w + x]` 索引），于是 400×400 的 160000 个元素被 3840 步长越界。
//!
//! 这里用合成 RGGB 帧跑真的二进制：`--crop 400` + 配准（不加 `--aligned`）+
//! `--drizzle`，断言进程不 panic 且成品尺寸就是 400（drizzle 倍率只改画布大小，
//! `--crop` 是输出画布上的窗口，成品仍是 N×N）。

use dwt_rs::image::Img;
use dwt_rs::xisf::{read_xisf, read_xisf_planes, write_xisf, FitsKeyword, OutMeta};
use std::path::{Path, PathBuf};
use std::process::Command;

const W: usize = 800;
const H: usize = 640;
const CROP: usize = 400;
const NFRAMES: usize = 3;

/// 固定种子的星场：60 颗高斯星，σ=1.3 px，峰值 1.0，天空 0.01。
fn star_field(dx: f32, dy: f32) -> Img {
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32) / ((1u64 << 31) as f32)
    };
    // 亮度必须拉开：`build_star_table` 会丢掉 `v >= 0.8 * peak_max` 的「饱和核」，
    // 全同亮度的合成星会让整张表只剩噪声。
    // 配准精修要求 >=30 个共同星（register.rs:726 `best.n < 30`），40 颗只匹配出 25。
    let stars: Vec<(f32, f32, f32)> = (0..150)
        .map(|_| {
            (
                60.0 + rnd() * (W as f32 - 120.0),
                60.0 + rnd() * (H as f32 - 120.0),
                0.10 + rnd() * 0.60,
            )
        })
        .collect();
    // 真实噪声是星点检出/配准的前提：零噪声会让 σ 塌成 0，探测器把整幅当星点。
    let mut noise = || {
        let u1 = rnd().max(1e-6);
        let u2 = rnd();
        (-2.0 * u1.ln()).sqrt() * (6.283_185_3 * u2).cos()
    };
    let mut img = Img::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let mut v = 0.05f32 + 0.004 * noise();
            for &(sx, sy, amp) in &stars {
                let ddx = x as f32 + 0.5 - (sx + dx);
                let ddy = y as f32 + 0.5 - (sy + dy);
                let r2 = ddx * ddx + ddy * ddy;
                if r2 < 49.0 {
                    v += amp * (-r2 / (2.0 * 1.4 * 1.4)).exp();
                }
            }
            img.set(y, x, v);
        }
    }
    img
}

fn write_frame(path: &Path, img: &Img) {
    let meta = OutMeta {
        total_exp: 300.0,
        ncombine: 1,
        stack_mode: "synthetic".into(),
        // EXPTIME 必须写：管线按 `EXPTIME_REF / EXPTIME` 做帧间归一，缺这个关键字
        // 会让 k=300/0=inf，整帧变 inf，星表/配准全灭（NaN 星表、0 星）。
        keywords: vec![
            FitsKeyword::new("EXPTIME", "300.0", "exposure seconds"),
            FitsKeyword::new("IMAGETYP", "'Light'", "frame type"),
            FitsKeyword::new("FILTER", "'L'", "filter"),
        ],
        properties: Vec::new(),
    };
    write_xisf(path, img, &meta).expect("write synthetic frame");
}

#[test]
fn crop_with_unaligned_registration_keeps_frame_grid_weights() {
    let root = std::path::PathBuf::from(std::env::var("DWT_SYNTH_ROOT").unwrap_or_else(|_| std::env::temp_dir().join(format!("dwt_crop_share_{}", std::process::id())).to_string_lossy().into_owned()));
    let frames_dir = root.join("frames");
    let out_dir = root.join("out");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&frames_dir).expect("mkdir frames");
    std::fs::create_dir_all(&out_dir).expect("mkdir out");

    // 抖动 + 轻微旋转之外的纯平移：配准（未加 --aligned）解出 (dx, dy)，
    // 帧本身保持整幅，`--crop` 只能作用在输出画布上。
    let dither = [(0.0f32, 0.0f32), (3.0, -2.0), (-4.0, 5.0)];
    for (i, (dx, dy)) in dither.iter().enumerate().take(NFRAMES) {
        write_frame(&frames_dir.join(format!("frame_{i:03}.xisf")), &star_field(*dx, *dy));
    }

    // 合成帧必须能原样读回：写/读一旦不一致，配准会拿到整幅 NaN。
    let (rmeta, back) = read_xisf(&frames_dir.join("frame_000.xisf")).expect("read back");
    let bad = back.d.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(bad, 0, "合成帧读回有 {bad} 个非有限值（meta {:?}）", rmeta);

    let out = Command::new(env!("CARGO_BIN_EXE_dwt-rs"))
        .args([
            "--photos",
            frames_dir.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--tag",
            "t",
            "--crop",
            &CROP.to_string(),
            "--drizzle",
            "1",
            "--drizzle-scale",
            "2",
            "--A",
            "10",
            "--B",
            "2",
            "--register",
            "1",
            "--cfa",
            "RGGB",
            "--cfa-raw",
            "on",
            "--cfa-debayer",
            "bilinear",
            "--cfa-align",
            "shared",
            "--cache",
            "0",
            "--crop-cover",
            "0",
        ])
        .output()
        .expect("spawn dwt-rs");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "dwt-rs 退出码 {:?}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        out.status.code()
    );
    assert!(
        !stderr.contains("panicked"),
        "线程 panic：\n{stderr}\n--- stdout ---\n{stdout}"
    );

    // 三平面 + RGB 都必须存在，且都是 CROP×CROP（不是画布 2×）。
    for ch in ["R", "G", "B"] {
        let p: PathBuf = out_dir.join(format!("PWS_t_{ch}.xisf"));
        let (_m, img) = read_xisf(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        assert_eq!((img.w, img.h), (CROP, CROP), "{ch} 平面尺寸");
    }
    let rgb = out_dir.join("PWS_t_RGB.xisf");
    let (meta, planes) = read_xisf_planes(&rgb).unwrap_or_else(|e| panic!("{}: {e}", rgb.display()));
    assert_eq!(planes.len(), 3, "RGB 平面数");
    for p in &planes {
        assert_eq!((p.w, p.h), (CROP, CROP), "RGB 平面尺寸");
    }
    assert!(meta.width == CROP && meta.height == CROP, "RGB 头尺寸");

    let n_nan = planes.iter().flat_map(|p| p.d.iter()).filter(|v| !v.is_finite()).count();
    assert_eq!(n_nan, 0, "RGB 里有 {n_nan} 个非有限值");

    if std::env::var("DWT_SYNTH_KEEP").is_err() {
        let _ = std::fs::remove_dir_all(&root);
    }
}
