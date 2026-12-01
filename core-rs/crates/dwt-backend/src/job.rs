//! GUI-friendly full pipeline: calibrated, un-registered XISF frames in, one
//! stacked XISF plus the usual R / N_eff / weights companions out.
//!
//! This module only orchestrates the public `dwt-rs` primitives.  It does not
//! re-implement any numeric kernel; the existing command line pipeline remains
//! the reference implementation.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::framestore::FrameStore;
use crate::memplan::{self, BudgetSource, MemPlan};

use dwt_rs::bggrad;
use dwt_rs::cfa;
use dwt_rs::cropcover;
use dwt_rs::detect;
use dwt_rs::drizzle::{self, Acc, Plan};
use dwt_rs::image::{self, Img};
use dwt_rs::register::{self, Sim};
use dwt_rs::rfield;
use dwt_rs::stack;
use rayon::prelude::*;
use dwt_rs::xisf::{self, OutMeta, PwsDiag};

/// 帧栈的来源。预算放得下就整栈驻留（旧版的快路径，一次 XISF 解码之后
/// 再没有 IO）；放不下就落盘成裸 f32，之后每个阶段按帧重读。
///
/// 两条路给出**同一批字节**（落盘写的就是驻留时的那份 `d`），所以成品不变。
enum Frames {
    Resident(Vec<Img>),
    Spill(FrameStore),
}

/// 一次「取一块帧」的结果：驻留时借切片，落盘时给自有缓冲。
enum FrameChunk<'a> {
    Borrowed(&'a [Img]),
    Owned(Vec<Img>),
}

impl std::ops::Deref for FrameChunk<'_> {
    type Target = [Img];
    fn deref(&self) -> &[Img] {
        match self {
            FrameChunk::Borrowed(v) => v,
            FrameChunk::Owned(v) => v,
        }
    }
}

/// 一个片段的并行粒度：驻留时每块 12 帧（rayon 自己再拆任务），落盘时每块
/// 8 帧 —— 落盘要先把整块读进内存，块大一点摊销 IO，块小一点不撑预算。
const PAR_CHUNK_RESIDENT: usize = 12;
const PAR_CHUNK_SPILL: usize = 8;

/// 按帧并行跑 `f`，结果按帧序收集。块内并行、块间串行，块首做一次取消检查。
fn par_frames<T, F>(frames: &Frames, cancel: &AtomicBool, mut f: F) -> Result<Vec<T>, String>
where
    T: Send,
    F: Fn(&Img) -> T + Sync,
{
    use rayon::prelude::*;
    let n = frames.len();
    let step = if frames.is_resident() { PAR_CHUNK_RESIDENT } else { PAR_CHUNK_SPILL };
    let mut out: Vec<T> = Vec::with_capacity(n);
    for i0 in (0..n).step_by(step) {
        check_cancel(cancel)?;
        let i1 = (i0 + step).min(n);
        let ch = frames.chunk(i0, i1);
        let mut part: Vec<T> = ch.par_iter().map(|img| f(img)).collect();
        out.append(&mut part);
    }
    Ok(out)
}

/// 一次「取第 i 帧」的结果：驻留时借引用（零拷贝），落盘时给所有权。
enum FRef<'a> {
    B(&'a Img),
    O(Img),
}

impl std::ops::Deref for FRef<'_> {
    type Target = Img;
    fn deref(&self) -> &Img {
        match self {
            FRef::B(i) => i,
            FRef::O(i) => i,
        }
    }
}

impl FRef<'_> {
    fn into_owned(self) -> Img {
        match self {
            FRef::B(i) => i.clone(),
            FRef::O(i) => i,
        }
    }
}

impl Frames {
    fn len(&self) -> usize {
        match self {
            Frames::Resident(v) => v.len(),
            Frames::Spill(s) => s.len(),
        }
    }
    fn is_resident(&self) -> bool {
        matches!(self, Frames::Resident(_))
    }

    fn push(&mut self, img: Img) -> std::io::Result<()> {
        match self {
            Frames::Resident(v) => {
                v.push(img);
                Ok(())
            }
            Frames::Spill(s) => s.push(&img),
        }
    }

    fn get(&self, i: usize) -> FRef<'_> {
        match self {
            Frames::Resident(v) => FRef::B(&v[i]),
            Frames::Spill(s) => {
                FRef::O(s.load(i).unwrap_or_else(|e| panic!("读帧缓存 {i} 失败: {e}")))
            }
        }
    }

    fn load_into(&self, i: usize, dst: &mut [f32]) -> Result<(), String> {
        match self {
            Frames::Resident(v) => {
                dst.copy_from_slice(&v[i].d);
                Ok(())
            }
            Frames::Spill(s) => {
                s.load_into(i, dst).map_err(|e| format!("读帧缓存 {i} 失败: {e}"))
            }
        }
    }

    /// 取 `[i0, i1)` 的整块视图。驻留时直接借源切片（零拷贝，rayon 可以在
    /// 块内并行），落盘时按帧读进一块自有缓冲。逐帧内容与 `get(i)` 完全一致，
    /// 所以下游并行计算的每一个结果都与串行版逐位相同。
    fn chunk(&self, i0: usize, i1: usize) -> FrameChunk<'_> {
        match self {
            Frames::Resident(v) => FrameChunk::Borrowed(&v[i0..i1]),
            Frames::Spill(s) => {
                let mut out = Vec::with_capacity(i1 - i0);
                for i in i0..i1 {
                    out.push(s.load(i).unwrap_or_else(|e| panic!("读帧缓存 {i} 失败: {e}")));
                }
                FrameChunk::Owned(out)
            }
        }
    }

    /// 天空基准平移。驻留时就是原地的 `*v -= off`（与 2.7.135-D 逐字相同），
    /// 落盘时只记账、读盘时再减 —— 两条路给出同一批 f32。
    fn set_offs(&mut self, offs: &[f32]) {
        match self {
            Frames::Resident(v) => {
                for (i, f) in v.iter_mut().enumerate() {
                    let o = offs[i];
                    for x in &mut f.d {
                        *x -= o;
                    }
                }
            }
            Frames::Spill(s) => s.set_offs(offs),
        }
    }

    fn retain(&mut self, keep: &[usize]) {
        match self {
            Frames::Resident(v) => {
                let mut src: Vec<Option<Img>> = std::mem::take(v).into_iter().map(Some).collect();
                *v = keep
                    .iter()
                    .map(|&i| src[i].take().expect("frame taken twice"))
                    .collect();
            }
            Frames::Spill(s) => s.retain(keep),
        }
    }
}

/// 非默认路径（`flux_pow` / `sharp_tiles` / `two_pass` / `psfmatch` / 1× stack）
/// 才需要整栈：按需一次性载入并缓存，默认路径永远走不到这里。
fn whole_stack<'a>(slot: &'a mut Option<Vec<Img>>, frames: &Frames) -> &'a [Img] {
    if slot.is_none() {
        let n = frames.len();
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(frames.get(i).into_owned());
        }
        *slot = Some(v);
    }
    slot.as_ref().expect("just filled").as_slice()
}

/// Reference exposure used by the Python pipeline.
const EXPTIME_REF: f32 = 300.0;

/// 分段计时：每次 `lap` 记下自上一次 `lap` 以来的墙钟时间，任务结束打印
/// `[耗时] 阶段 秒 占比`。仅用于观测，不参与任何数值路径。
struct StageClock {
    t: Instant,
    rows: Vec<(&'static str, f64)>,
}

impl StageClock {
    fn new() -> Self {
        Self { t: Instant::now(), rows: Vec::new() }
    }
    fn lap(&mut self, name: &'static str) {
        let e = self.t.elapsed().as_secs_f64();
        self.rows.push((name, e));
        self.t = Instant::now();
    }
    fn report(&self, log: &dyn Fn(&str)) {
        let tot: f64 = self.rows.iter().map(|r| r.1).sum::<f64>().max(1e-9);
        log(&format!("[耗时] 分段明细（合计 {tot:.1}s）"));
        for (n, s) in &self.rows {
            log(&format!("[耗时] {:>12} {:8.1}s {:5.1}%", n, s, 100.0 * s / tot));
        }
    }
}

/// Everything the GUI needs to describe a stack run.  Field names are kept in
/// the same spelling as `core/pws_params.py` so settings can be exchanged with
/// the Python front end.
#[derive(Debug, Clone)]
pub struct JobConfig {
    pub photos: String,
    pub out: String,
    pub tag: String,
    pub a: f32,
    pub rej_k: f32,
    pub snr_clip: f32,
    pub detail_snr: f32,
    pub limit: usize,
    pub pick: String,
    pub tune: usize,
    pub tune_a: String,
    pub tune_jobs: usize,
    /// 内存预算（MB）。0 = 自动（探测可用内存）；也可由 `DWT_MEM_BUDGET` 给。
    pub mem_budget: u64,
    pub frames_dir: String,
    pub keep_frames: bool,
    /// 卫星拖尾整帧剔除（CLI `--trail-drop` 同款，默认开）。
    pub trail_drop: bool,
    pub crop: usize,
    pub sharp_tiles: usize,
    pub center: String,
    pub b: f32,
    pub flux_pow: f32,
    pub fwhm_search: usize,
    pub gpu: String,
    pub frame: String,
    pub crop_cover: f32,
    pub native_1x: bool,
    pub bgdeg: i32,
    pub bg_r: f32,
    pub env_win_mult: f32,
    pub env_eps: f32,
    pub env_p: f32,
    pub star_grow_pct: f32,
    pub aligned: bool,
    pub cfa: String,
    pub cfa_debayer: String,
    pub cfa_weights: String,
    pub cfa_ref: String,
    pub cfa_raw: String,
    pub cfa_align: String,
    pub rgb_balance: String,
    pub cfa_grid: String,
    pub ref_k: usize,
    pub cfa_drizzle: bool,
    pub cfa_drizzle_scale: f32,
    pub r_floor: f32,
    pub n_star: usize,
    pub c_star: usize,
    pub jobs: usize,
    pub rej_mode: String,
    pub rej_z: bool,
    pub max_share: f32,
    pub kernel: String,
    pub two_pass: bool,
    pub cache: bool,
    pub cache_dir: String,
    pub psf_target: f32,
    pub rej_gate: f32,
    pub drizzle: bool,
    pub drizzle_scale: f32,
    pub drizzle_pix: f32,
    pub sharp_w: f32,
    pub fwhm_max: f32,
    pub r_blur: f32,
    pub r_mode: String,
    pub r_win: f32,
    pub r_k: f32,
    pub ln: bool,
    pub xdrz: String,
    pub match_path: String,
    pub match_scale: bool,
    /// 终校 warp 的越界采样：`false` = 老行为（clamp，边缘出现整行/整列复制带，
    /// 也就是用户报的「梳状边」）。
    pub edge_fix: bool,
    /// 边缘修复后把不足覆盖的外圈**裁掉**（`false` = 只置 NaN，尺寸与参考保持一致）。
    pub edge_trim: bool,
    /// 覆盖内缩阈值：`ncov < 比值 · median(ncov)` 的外圈算「不足覆盖」，默认 0.95。
    pub edge_cover: f32,
    /// 累加画布向外扩的 halo 像素数（0 = 老行为，边界只能收到框内 drop）。
    pub edge_halo: usize,
    /// 强制使用 `edge_halo` 原值，不按终校预估自动抬高（对照/调试用）。
    pub edge_halo_force: bool,
}

impl Default for JobConfig {
    fn default() -> Self {
        Self {
            photos: String::new(),
            out: String::new(),
            tag: String::new(),
            a: 20.0,
            rej_k: 3.5,
            snr_clip: 3.0,
            detail_snr: 0.0,
            limit: 0,
            pick: String::new(),
            tune: 0,
            tune_a: "10,14,20".into(),
            tune_jobs: 2,
            mem_budget: 0,
            frames_dir: String::new(),
            keep_frames: false,
            trail_drop: true,
            crop: 0,
            sharp_tiles: 0,
            center: String::new(),
            b: 2.0,
            flux_pow: 0.0,
            // CLI 默认 `--fwhm-search 32`（`crates/dwt-rs/src/main.rs`:220）；0 会跳过
            // 复心搜索，`fwhm_at` 落在离星核偏心的窗口上，实测中位 2.97px vs CLI 3.61px。
            fwhm_search: 32,
            gpu: "auto".into(),
            frame: String::new(),
            crop_cover: 0.9,
            native_1x: false,
            bgdeg: 1,
            bg_r: 0.0,
            env_win_mult: 2.0,
            env_eps: 16.0,
            env_p: 1.0,
            star_grow_pct: 100.0,
            aligned: false,
            cfa: "off".into(),
            cfa_debayer: "bilinear".into(),
            cfa_weights: "auto".into(),
            cfa_ref: String::new(),
            cfa_raw: "auto".into(),
            cfa_align: "auto".into(),
            rgb_balance: "off".into(),
            cfa_grid: "shared".into(),
            ref_k: 0,
            cfa_drizzle: false,
            cfa_drizzle_scale: 2.0,
            r_floor: 0.0,
            n_star: 120,
            c_star: 64,
            jobs: 0,
            rej_mode: "winsor".into(),
            rej_z: true,
            max_share: 0.25,
            kernel: "box".into(),
            two_pass: false,
            cache: true,
            cache_dir: String::new(),
            psf_target: 50.0,
            rej_gate: 1.0 / 3.0,
            drizzle: false,
            drizzle_scale: 2.0,
            drizzle_pix: 1.0,
            sharp_w: 0.0,
            fwhm_max: 0.0,
            r_blur: 0.0,
            r_mode: "max".into(),
            r_win: 0.0,
            r_k: 3.0,
            ln: false,
            xdrz: String::new(),
            match_path: String::new(),
            match_scale: false,
            edge_fix: true,
            edge_trim: false,
            edge_cover: 0.95,
            edge_halo: 32,
            edge_halo_force: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct JobProgress {
    pub stage: String,
    pub current: usize,
    pub total: usize,
}

impl JobProgress {
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            (self.current as f32 / self.total as f32).clamp(0.0, 1.0)
        }
    }

    /// 阶段加权进度。
    ///
    /// 各阶段成本差别很大（排异/叠加远重于读帧），线性 `current/total` 会让
    /// 进度条长时间停在 40% 再猛冲。这里给每个阶段一个固定的百分比区间：
    /// 读帧 10% / 配准（含拖尾·星表·清晰度）25% / 权重+排异 45% /
    /// 累加 15% / 写出 5%，阶段内部再按 `current/total` 展开。
    pub fn weighted_fraction(&self) -> f32 {
        let (base, span) = stage_span(&self.stage);
        (base + span * self.fraction()).clamp(0.0, 1.0)
    }
}

/// 阶段在总进度条上的区间 `(起点, 跨度)`，见 [`JobProgress::weighted_fraction`]。
pub fn stage_span(stage: &str) -> (f32, f32) {
    match stage {
        "读取素材" => (0.00, 0.05),
        "归一化" => (0.05, 0.05),
        "拖尾" => (0.10, 0.02),
        "星表" => (0.12, 0.02),
        "清晰度" => (0.14, 0.02),
        "配准" => (0.16, 0.19),
        "R 场" => (0.35, 0.01),
        "分块清晰度" => (0.36, 0.01),
        "调参 k/n" => (0.16, 0.19),
        "权重" => (0.37, 0.05),
        "叠加" | "彩机通道叠加" => (0.42, 0.55),
        "写出" => (0.97, 0.03),
        _ => (0.0, 0.0),
    }
}

/// 「输出网格」单一字段的解析在 `dwt_rs::canvas`（CLI 与后端共用一份规则），
/// 这里只做再导出，免得两处判断漂移。
pub use dwt_rs::canvas::{CanvasSpec, canvas_spec};

/// 画布像素 ÷ 素材像素。宽高比不一致时直接报错——宁可不跑，也不静默拉伸。
/// 预注册帧（`_c.xisf` 本身就是参考几何的 1:1 裁剪）的几何：尺度恒为 1，
/// 朝向只有 0°/180° 两种（子午翻转），平移由质心投票给初值、再按「固定旋转、
/// 只解平移」迭代收紧。
///
/// 为什么不能直接信 `.xdrz`：HFG1-3 的三个晚次里，`AlignmentMatrix` 的
/// `sqrt|det|` 分成 1.0007 与 0.9816 两簇、θ 分成 ≈0° 与 ≈−176.5° 两簇，可
/// 实测**每一晚的注册帧对 master 都是 k=2.00000/θ≈0**（10-18、10-19、11-18 各
/// 验过一帧）——那套矩阵里额外的 1.9% 尺度与 3.5° 偏差是另一套坐标系的遗产。
/// 直接吃会把同一栈撕成两个尺度（成品整体小 1.94%、四角差 167 px），还会把
/// 该翻的帧翻到错位置。
/// 把一个候选 `Sim` 的帧内星点投到探针星点上，数 1 px 内的内点数。
/// 正确的几何能让几百颗星同时重合，错位/错朝向只有个位数——用它来在
/// 「局部自洽但整体错」的解之间做仲裁，比 rms 可靠得多。
/// 参考域终校的稳健残差：以 `res` 把参考星点投到成品星点上做 1:1 最近邻，
/// 返回 (中位残差, 90 分位残差, 匹配数)。`estimate` 给的 rms 会把密集星场里的
/// 错配也算进去（8 px 容差时尤其明显），用它当门会误杀本质已对齐的成品。

/// 星点检测用的「NaN 免费」副本：成品可以合法地留 NaN（终校 warp 之后画布外的
/// 边角、覆盖不足的角块），但 `build_star_table` 的 `box_filter`/`gaussian_filter`
/// 会把这些 NaN 摊到 31 px 半径里，甚至把 σ 估计变成 NaN ⇒ 整幅一个星点都检测
/// 不到、复测直接判「星点对不上」。所以检测前先把非有限值填成天空值。
fn nanless(img: &Img, fill: f32) -> Img {
    let mut d = img.d.clone();
    for v in &mut d {
        if !v.is_finite() {
            *v = fill;
        }
    }
    Img { w: img.w, h: img.h, d }
}

fn residual_stats(
    rc: &[(f32, f32, f32)],
    oc: &[(f32, f32, f32)],
    res: &Sim,
) -> (f32, f32, usize) {
    use std::collections::HashMap;
    if rc.is_empty() || oc.is_empty() {
        return (f32::INFINITY, f32::INFINITY, 0);
    }
    let cell = 8.0f32;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(oc.len());
    for (i, p) in oc.iter().enumerate() {
        grid.entry(((p.0 / cell).floor() as i32, (p.1 / cell).floor() as i32))
            .or_default()
            .push(i);
    }
    let (ct, st) = (res.theta.to_radians().cos(), res.theta.to_radians().sin());
    let mut used = vec![false; oc.len()];
    let mut d: Vec<f32> = Vec::with_capacity(rc.len());
    for p in rc {
        let px = res.k * (ct * p.0 - st * p.1) + res.ux;
        let py = res.k * (st * p.0 + ct * p.1) + res.uy;
        let (gx, gy) = ((px / cell).floor() as i32, (py / cell).floor() as i32);
        let mut best = (f32::INFINITY, usize::MAX);
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(ids) = grid.get(&(gx + dx, gy + dy)) {
                    for &i in ids {
                        if used[i] {
                            continue;
                        }
                        let (ex, ey) = (px - oc[i].0, py - oc[i].1);
                        let e2 = ex * ex + ey * ey;
                        if e2 < best.0 {
                            best = (e2, i);
                        }
                    }
                }
            }
        }
        if best.1 != usize::MAX && best.0 <= 4.0 {
            used[best.1] = true;
            d.push(best.0.sqrt());
        }
    }
    if d.is_empty() {
        return (f32::INFINITY, f32::INFINITY, 0);
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = d[d.len() / 2];
    let p90 = d[(d.len() * 9) / 10 - 1usize.min(d.len() - 1)];
    (med, p90, d.len())
}

fn score_sim(
    fpts: &[(f32, f32, f32)],
    pc: &[(f32, f32, f32)],
    s: &Sim,
    tol: f32,
) -> u32 {
    if fpts.is_empty() || pc.is_empty() {
        return 0;
    }
    use std::collections::HashMap;
    let inv = 1.0f32 / tol.max(0.2);
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(pc.len());
    for (i, p) in pc.iter().enumerate() {
        let key = ((p.0 * inv).floor() as i32, (p.1 * inv).floor() as i32);
        grid.entry(key).or_default().push(i);
    }
    let (ct, st) = (s.theta.to_radians().cos(), s.theta.to_radians().sin());
    let t2 = tol * tol;
    let mut hit = 0u32;
    for (x, y, _w) in fpts {
        let px = s.k * (ct * x - st * y) + s.ux;
        let py = s.k * (st * x + ct * y) + s.uy;
        let (gx, gy) = ((px * inv).floor() as i32, (py * inv).floor() as i32);
        let mut ok = false;
        'nb: for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(ids) = grid.get(&(gx + dx, gy + dy)) {
                    for &i in ids {
                        let (qx, qy) = (pc[i].0, pc[i].1);
                        let (ex, ey) = (px - qx, py - qy);
                        if ex * ex + ey * ey <= t2 {
                            ok = true;
                            break 'nb;
                        }
                    }
                }
            }
        }
        if ok {
            hit += 1;
        }
    }
    hit
}

fn fit_prereg(
    fpts: &[(f32, f32, f32)],
    pc: &[(f32, f32, f32)],
    theta_deg: f32,
) -> Option<(Sim, u32)> {
    if fpts.len() < 12 || pc.len() < 12 {
        return None;
    }
    let th = theta_deg.to_radians();
    let (ct, st) = (th.cos(), th.sin());
    let nf = fpts.len().min(400);
    let np = pc.len().min(800);
    // 1) 平移投票（4 px 分箱），取众数箱的均值当初值。
    const BIN: f32 = 4.0;
    let mut hist: std::collections::HashMap<(i32, i32), (f32, f32, u32)> =
        std::collections::HashMap::new();
    for &(x, y, _) in fpts.iter().take(nf) {
        let rx = ct * x - st * y;
        let ry = st * x + ct * y;
        for &(px, py, _) in pc.iter().take(np) {
            let (dx, dy) = (px - rx, py - ry);
            let key = ((dx / BIN).round() as i32, (dy / BIN).round() as i32);
            let e = hist.entry(key).or_insert((0.0, 0.0, 0));
            e.0 += dx;
            e.1 += dy;
            e.2 += 1;
        }
    }
    let mut best_c = 0u32;
    let mut ux = 0.0f32;
    let mut uy = 0.0f32;
    for (_, &(sx, sy, c)) in hist.iter() {
        if c > best_c {
            best_c = c;
            ux = sx / c as f32;
            uy = sy / c as f32;
        }
    }
    if best_c < 12 {
        return None;
    }
    // 2) 固定旋转、只解平移：三轮越来越紧的最近邻 + 中位偏移。
    let mut n = 0usize;
    let mut rms = f32::INFINITY;
    for tol in [10.0f32, 4.0, 2.0] {
        let mut dxs: Vec<f32> = Vec::new();
        let mut dys: Vec<f32> = Vec::new();
        for &(x, y, _) in fpts.iter().take(600) {
            let (ax, ay) = (ct * x - st * y, st * x + ct * y);
            let (rx, ry) = (ax + ux, ay + uy);
            let mut bd = f32::INFINITY;
            let mut bx = 0.0f32;
            let mut by = 0.0f32;
            for &(px, py, _) in pc.iter().take(1200) {
                let d = (px - rx) * (px - rx) + (py - ry) * (py - ry);
                if d < bd {
                    bd = d;
                    bx = px;
                    by = py;
                }
            }
            if bd.sqrt() < tol {
                dxs.push(bx - ax);
                dys.push(by - ay);
            }
        }
        if dxs.len() < 20 {
            return None;
        }
        dxs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        dys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ux = dxs[dxs.len() / 2];
        uy = dys[dys.len() / 2];
        n = dxs.len();
        let mut s2 = 0.0f64;
        for i in 0..dxs.len() {
            let (dx, dy) = (dxs[i] - ux, dys[i] - uy);
            s2 += (dx * dx + dy * dy) as f64;
        }
        rms = (s2 / dxs.len() as f64).sqrt() as f32;
    }
    Some((Sim { ux, uy, theta: theta_deg, k: 1.0, rms, n }, best_c))
}

fn canvas_scale(w: usize, h: usize, cw: usize, ch: usize) -> Result<f32, String> {
    let s = w as f32 / cw.max(1) as f32;
    let hh = ch as f32 * s;
    if (hh - h as f32).abs() > 2.0f32.max(0.01 * h as f32) {
        return Err(format!(
            "输出网格 {w}×{h} 与素材 {cw}×{ch} 的宽高比不一致（按宽算高应是 {hh:.0}）"
        ));
    }
    Ok(s)
}

/// sims 的中位配准尺度。几何来自 WBPP `.xdrz` 或帧间配准时 `k ≈ 1`；若某次解
/// 是对着参考产品（已经是 2× drizzle）配的，`k ≈ 2`——画布倍率要把这部分除掉，
/// 否则成品会是参考栅格的两倍大。
/// 画布倍率自检：竖着算一遍。`canvas_scale` 已经按宽算了倍率并校验过高度，
/// 这里再独立核一次「宽比 == 高比」，把「参考尺寸和素材不是同一套方形像素」的
/// 情况挡在出图之前（否则成品会被拉成非等比）。
fn assert_canvas_ratio(s: f32, w: usize, h: usize, cw: usize, ch: usize) -> Result<(), String> {
    let rx = w as f32 / cw.max(1) as f32;
    let ry = h as f32 / ch.max(1) as f32;
    if (s - rx).abs() > 1e-3 || (rx - ry).abs() / rx.max(1e-6) > 1e-3 {
        return Err(format!(
            "输出网格自检失败：画布倍率 {s:.6}，宽比 {rx:.6}，高比 {ry:.6}（差 >1e-3，拒绝出图）"
        ));
    }
    Ok(())
}

/// 已不再参与画布倍率（倍率只由参考尺寸决定，见 `assert_canvas_ratio`）。
/// 保留它是因为「对着参考产品自动解配准」那条路（`CanvasSpec::Auto` + 星点
/// 求解）解出来的 `k` 本来就带着参考产品的 2× 孔径，将来若要按解出的 k 反推
/// 画布倍率仍需这一口中位数。
#[allow(dead_code)]
fn median_k(sims: &[Sim]) -> f32 {
    let mut k: Vec<f32> = sims
        .iter()
        .map(|s| s.k)
        .filter(|v| v.is_finite() && *v > 1e-3)
        .collect();
    if k.is_empty() {
        return 1.0;
    }
    k.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    k[k.len() / 2]
}

/// 读一帧的像素尺寸 `(宽, 高)`，给 GUI「输出网格」自动填充用。
///
/// 只读一帧，代价是一次 XISF 解码（几十毫秒量级），换来界面显示的数字
/// 与真实成品尺寸严格一致。
pub fn probe_dims(path: &Path) -> Option<(usize, usize)> {
    dwt_rs::xisf::read_xisf(path).ok().map(|(_meta, img)| (img.w, img.h))
}

#[derive(Debug, Clone)]
pub struct JobResult {
    pub image_path: String,
    pub r_path: Option<String>,
    pub neff_path: Option<String>,
    pub weights_path: Option<String>,
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub reject_rate: f32,
    pub elapsed_secs: f32,
    /// 本次实际使用的累加画布 halo（px，0 = 未启用 / 非 drizzle 路径）。
    /// GUI 高级页用它显示「自动抬升后到底用了多少」。
    pub halo: usize,
}

/// Run a complete stack with a per-line log callback.  The caller is expected
/// to run this on a worker thread; all callbacks are invoked on that thread.
pub fn run_job(cfg: &JobConfig, log: impl Fn(&str) + Sync) -> Result<JobResult, String> {
    run_job_with_progress(cfg, log, |_| {}, &AtomicBool::new(false))
}

/// Run a complete stack with progress and cooperative cancellation.
pub fn run_job_with_progress(
    cfg: &JobConfig,
    log: impl Fn(&str) + Sync,
    progress: impl Fn(JobProgress) + Sync,
    cancel: &AtomicBool,
) -> Result<JobResult, String> {
    validate(cfg)?;
    let t0 = Instant::now();
    // Colour / OSC runs share the exact numeric chain with the CLI.  Keeping a
    // second copy of the whole registration+drizzle+CFA pipeline in this crate
    // would be the classic place for the two front ends to drift apart, so the
    // GUI hands the fully-populated JobConfig to `dwt-rs` and streams its log.
    // The binary is built from the same workspace (`cargo build -p dwt-gui`
    // places dwt-rs.exe beside dwt-gui.exe).
    if needs_colour_pipeline(cfg)? {
        return run_colour_job(cfg, log, progress, cancel, t0);
    }
    let photos = PathBuf::from(&cfg.photos);
    let out_dir = PathBuf::from(&cfg.out);
    fs::create_dir_all(&out_dir).map_err(|e| format!("创建输出目录失败: {e}"))?;

    log(&format!("[分组] 扫描素材：{}", photos.display()));
    let mut files = Vec::new();
    collect_xisf(&photos, &mut files).map_err(|e| format!("扫描素材失败: {e}"))?;
    if files.is_empty() {
        return Err("素材目录里没有找到可叠的 XISF（Flat/Dark/Bias 已跳过）".into());
    }

    let mut groups: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for p in files {
        groups.entry(filter_hint(&p).unwrap_or_else(|| "UNKNOWN".into())).or_default().push(p);
    }
    let mut channels: Vec<(String, usize)> =
        groups.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    channels.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    log(&format!(
        "[分组] 发现 {} 帧，{} 个通道：{}",
        groups.values().map(Vec::len).sum::<usize>(),
        channels.len(),
        channels.iter().map(|(k, n)| format!("{k}({n})")).collect::<Vec<_>>().join(" ")
    ));

    let pick = if cfg.pick.trim().is_empty() {
        channels.first().map(|(k, _)| k.clone()).unwrap_or_else(|| "UNKNOWN".into())
    } else {
        cfg.pick.trim().to_string()
    };
    let mut selected = groups.get(&pick).cloned().unwrap_or_default();
    if selected.is_empty() {
        return Err(format!("没有找到通道 {pick} 的素材"));
    }
    selected.sort();
    if cfg.limit > 0 && selected.len() > cfg.limit {
        selected.truncate(cfg.limit);
    }
    if selected.is_empty() {
        return Err("选中的通道没有帧".into());
    }
    log(&format!("[分组] 使用通道 {pick}，{} 帧", selected.len()));

    // ---- 自动调参（Python `--tune N` / CLI `crates/dwt-rs/src/main.rs`:816）----
    // 跑完网格就早退，不叠正式成品：这正是 Python `tune.run_tune` 的语义，也让
    // 「调参帧数」变成真正会改变流程的开关，而不是只写进日志的装饰。
    if cfg.tune > 0 {
        return run_tune_grid(cfg, &selected, &log, &progress, cancel, t0);
    }

    check_cancel(cancel)?;
    let total = selected.len() + 12;
    progress(JobProgress { stage: "读取素材".into(), current: 0, total });
    let mut clk = StageClock::new();

    // First pass: dimensions and exposure time.  Cropping happens below.
    let mut dims: Option<(usize, usize)> = None;
    let mut exps = Vec::with_capacity(selected.len());
    // keep every frame header: the product header is aggregated from them
    let mut metas: Vec<xisf::XisfMeta> = Vec::with_capacity(selected.len());
    // 表头这一趟只要几何和 EXPTIME：用 `read_xisf_meta` 只读文件头，不碰像素
    // 载荷（旧版为了读一个 EXPTIME 把 6 MP 全解码一遍，393 帧白花 ~25 s）。
    // 逐帧独立，按块并行，再按帧序检查尺寸/类型，首个不一致的错误文本与串行版
    // 逐字相同（顺序检查，先到先报）。
    {
        const HEAD_CHUNK: usize = 16;
        let mut parts: Vec<(xisf::XisfMeta, f64)> = Vec::with_capacity(selected.len());
        for i0 in (0..selected.len()).step_by(HEAD_CHUNK) {
            check_cancel(cancel)?;
            let i1 = (i0 + HEAD_CHUNK).min(selected.len());
            let mut part: Vec<(xisf::XisfMeta, f64)> = selected[i0..i1]
                .par_iter()
                .map(|p| {
                    let meta = xisf::read_xisf_meta(p)
                        .map_err(|e| format!("读取 {}: {e}", p.display()))?;
                    let exp = meta
                        .keyword_f64("EXPTIME")
                        .or_else(|| meta.keyword_f64("EXPOSURE"))
                        .unwrap_or(0.0);
                    Ok((meta, exp))
                })
                .collect::<Result<Vec<_>, String>>()?;
            parts.append(&mut part);
            for j in 0..(i1 - i0) {
                progress(JobProgress {
                    stage: "读取素材".into(),
                    current: i0 + j + 1,
                    total: total + selected.len(),
                });
            }
        }
        for (i, (meta, exp)) in parts.into_iter().enumerate() {
            let p = &selected[i];
            let typ = meta.keyword_str("IMAGETYP").unwrap_or_default().to_ascii_lowercase();
            if typ.contains("flat") || typ.contains("dark") || typ.contains("bias") {
                return Err(format!("{} 不是 Light 帧", p.display()));
            }
            if let Some((w, h)) = dims {
                if (w, h) != (meta.width, meta.height) {
                    return Err(format!(
                        "{} 尺寸 {}x{} 与首帧 {}x{} 不一致",
                        p.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
                        meta.width,
                        meta.height,
                        w,
                        h
                    ));
                }
            } else {
                dims = Some((meta.width, meta.height));
            }
            exps.push(exp);
            metas.push(meta);
        }
    }
    let (w0, h0) = dims.ok_or("没有可用帧")?;
    log(&format!("[读数] {} 帧，{}×{}，曝光中位 {:.1}s", selected.len(), w0, h0, median_f64(&exps)));
    clk.lap("读帧:表头");

    // Crop centre is measured on a sparse subset of the original frames.
    let (cw, ch, cx, cy) = if cfg.crop > 0 {
        let side = cfg.crop.min(w0).min(h0);
        let (ccx, ccy) = if let Some((cx, cy)) = parse_center(&cfg.center) {
            (cx, cy)
        } else {
            locate_center(&selected, w0, h0).unwrap_or((w0 as f32 * 0.5, h0 as f32 * 0.5))
        };
        let x0 = (ccx - side as f32 * 0.5).round().clamp(0.0, (w0 - side) as f32) as usize;
        let y0 = (ccy - side as f32 * 0.5).round().clamp(0.0, (h0 - side) as f32) as usize;
        log(&format!("[读数] 裁剪 {side}×{side}，起点 ({x0},{y0})"));
        (side, side, x0, y0)
    } else {
        (w0, h0, 0, 0)
    };

    // ---- 归一化：逐帧读入 → 归一 → 落盘裸 f32 ---------------------------
    // 393 帧 × 2758 × 2204 × f32 ≈ 9.55 GB。帧栈与权重平面两套全驻留时叠加
    // 峰值 19.9 GB（实测 19.38 GiB），32 GB 机器上会被系统直接杀掉 —— 没有
    // panic、没有堆栈、日志断在半行，正是「闪退」的样子。这里把归一化之后的
    // 帧立刻写盘，之后每个阶段按帧重读，进程只留正在处理的那一两帧。
    // 预算：命令行 > 环境变量 > 运行时探测。三个旋钮（帧是否驻留、在飞组数、
    // 排异行带）全部由它反推，没有写死的机器假设。
    let budget_mb = if cfg.mem_budget > 0 {
        cfg.mem_budget
    } else {
        MemPlan::env_budget_mb().unwrap_or(0)
    };
    let bsrc = if cfg.mem_budget > 0 {
        BudgetSource::Cli
    } else if budget_mb > 0 {
        BudgetSource::Env
    } else {
        BudgetSource::Auto
    };
    let out_scale = if cfg.drizzle { cfg.drizzle_scale.max(1.0) } else { 1.0 };
    let out_px_est = ((cw as f64 * ch as f64) * (out_scale as f64 * out_scale as f64)) as usize;
    // psfmatch 的额外瞬时预留：批缓冲 `BATCH` 帧 + 一帧中继 + 一帧读盘兜底。
    // 不随 `n_frames` 增长（逐帧现算，不物化整栈核/整栈模糊帧），但必须计入
    // `need`，否则预算会在「帧驻留」判定上和真实峰值打架。
    let psf_extra = if cfg.kernel == "psfmatch" || cfg.kernel == "psf" {
        ((memplan::MAX_GROUPS as u64) + 2).saturating_mul((cw * ch) as u64 * 4)
    } else {
        0
    };
    let mut mem = MemPlan::decide_extra(
        budget_mb,
        bsrc,
        out_px_est,
        cw * ch,
        selected.len(),
        psf_extra,
    );
    log(&mem.log_line());
    let peak_gb = mem.peak_estimate(cw * ch) as f64 / (1024.0 * 1024.0 * 1024.0);
    let avail_gb = mem.avail as f64 / (1024.0 * 1024.0 * 1024.0);
    log(&format!(
        "[内存] 预计峰值 {:.1} GB / 可用 {:.1} GB（{}{}）",
        peak_gb,
        avail_gb,
        if mem.resident { "帧驻留" } else { "帧落盘，逐帧流式" },
        if psf_extra > 0 { "，psfmatch 逐帧现算" } else { "" }
    ));
    let mut frames: Frames = if mem.resident {
        Frames::Resident(Vec::with_capacity(selected.len()))
    } else {
        let fc_dir = FrameStore::default_dir(&cfg.out);
        log(&format!("[帧] 帧缓存 {}", fc_dir.display()));
        Frames::Spill(
            FrameStore::create(fc_dir, cw, ch).map_err(|e| format!("创建帧缓存失败: {e}"))?,
        )
    };
    // 每个 `store[i]` 在 `selected` 里的原始下标。整帧剔除（拖尾 / fwhm_max /
    // 配准失败）之后仍要靠它把配准缓存按 `selected` 的顺序写回去。
    let mut src_idx: Vec<usize> = (0..selected.len()).collect();
    let mut frame_sigmas: Vec<f32> = Vec::with_capacity(selected.len());
    let mut skies: Vec<f32> = Vec::with_capacity(selected.len());
    let read_step = PAR_CHUNK_SPILL;
    for i0 in (0..selected.len()).step_by(read_step) {
        check_cancel(cancel)?;
        let i1 = (i0 + read_step).min(selected.len());
        let part: Vec<(Img, f32, f32)> = selected[i0..i1]
            .par_iter()
            .enumerate()
            .map(|(j, p)| {
                let i = i0 + j;
                let (_, src) =
                    xisf::read_xisf(p).map_err(|e| format!("读取 {}: {e}", p.display()))?;
                let mut img = if cfg.crop > 0 { src.crop(cx, cy, cw, ch) } else { src };
                let exp = exps[i];
                if exp.is_finite() && exp > 1.0 {
                    let f = EXPTIME_REF / exp as f32;
                    for v in &mut img.d {
                        *v *= f;
                    }
                }
                let sky = image::median_of(&sample_stride(&img, 4));
                let sig = detect::noise_sigma(&img);
                // `bg_r > 0` 用「低阶面 + 径向偶次项」模型（Python bggrad.py:86-153），否则原样 flatten。
                if cfg.bg_r.is_finite() && cfg.bg_r > 0.0 {
                    let _ = dwt_rs::pws::bg_radial_subtract(
                        &mut img,
                        cfg.bgdeg.max(0) as usize,
                        cfg.bg_r as usize,
                    );
                } else {
                    let _ = bggrad::flatten(&mut img, cfg.bgdeg.max(0) as usize);
                }
                Ok((img, sky, sig))
            })
            .collect::<Result<Vec<_>, String>>()?;
        for (j, (img, sky, sig)) in part.into_iter().enumerate() {
            let i = i0 + j;
            let exp = exps[i];
            log(&format!(
                "[归一] 帧{i} sky={sky:.4} σ={sig:.4} 曝光={exp:.1}s fwhm_search={}",
                cfg.fwhm_search
            ));
            frame_sigmas.push(sig.max(1e-6));
            skies.push(sky);
            frames.push(img).map_err(|e| format!("写帧缓存失败: {e}"))?;
            progress(JobProgress {
                stage: "归一化".into(),
                current: selected.len() + i + 1,
                total: total + selected.len(),
            });
        }
    }
    let mut nf = frames.len();

    clk.lap("读帧:解码+归一");

    // ---- 天空基准：把每帧的 pedestal 拉到「最接近中位天光的那一帧」 ----
    // 与 CLI 的 `[天]` 一步等价（`crates/dwt-rs/src/main.rs`:1352-1366）：
    // flatten 只去倾角、保留各帧自己的电平，所以帧间天光差（本组实测中位 ±10%，
    // 最大 +590%）会原样留到帧栈里。叠加本身能容忍它，但跨帧排异的尺度是
    // `mean|dev|`（`drzrej::winsor_block_scale`），这份 pedestal 散布会把阈值抬
    // 高——实测尺度中位 3.903e-4 vs CLI 1.075e-4（3.6×），于是 clip 打不到宇迹，
    // 只打到帧间天光差。
    if !skies.is_empty() {
        let sky_med = image::median_of(&skies);
        let anchor_i = (0..skies.len())
            .min_by(|&i, &j| {
                (skies[i] - sky_med)
                    .abs()
                    .total_cmp(&(skies[j] - sky_med).abs())
            })
            .unwrap_or(0);
        let sky0 = skies[anchor_i];
        // 平移量记在 FrameStore 里，读回时 `v -= off_i`。与「写盘前先平移」是
        // 同一次 f32 减法，位级等价；省掉一遍全栈遍历。
        let offs: Vec<f32> = skies.iter().map(|v| v - sky0).collect();
        let shifted = offs.iter().filter(|v| **v != 0.0).count();
        frames.set_offs(&offs);
        log(&format!(
            "[天] 天空基准 {sky0:.6e}（锚帧 {anchor_i}，中位 {sky_med:.6e}）噪声中位 {:.6e} 平移 {shifted}/{nf} 帧",
            image::median_of(&frame_sigmas)
        ));
    }

    // ---- 帧落盘（Python 的 `frames_dir` + `keep_frames`）-------------------
    // 落的是**归一化之后**的帧（曝光归一到 EXPTIME_REF、已去梯度/径向背景、
    // 天光已平），所以调参或复跑可以直接拿这批帧，不必再走一遍归一化。
    if !cfg.frames_dir.trim().is_empty() {
        let fd = PathBuf::from(cfg.frames_dir.trim());
        fs::create_dir_all(&fd).map_err(|e| format!("创建帧缓存目录失败: {e}"))?;
        for i in 0..nf {
            let f = frames.get(i).into_owned();
            let p = fd.join(format!("frame_{i:04}.xisf"));
            let fmeta = OutMeta {
                total_exp: src_idx.get(i).and_then(|&oi| exps.get(oi)).copied().unwrap_or(0.0),
                ncombine: 1,
                stack_mode: format!("normalized frame {i}"),
                keywords: Vec::new(),
                properties: Vec::new(),
            };
            xisf::write_xisf(&p, &f, &fmeta)
                .map_err(|e| format!("写帧 {} 失败: {e}", p.display()))?;
        }
        log(&format!("[帧] 归一化帧落盘 {nf} 帧 → {}", fd.display()));
        if !cfg.keep_frames {
            for i in 0..nf {
                let _ = fs::remove_file(fd.join(format!("frame_{i:04}.xisf")));
            }
            log("[帧] 保留帧缓存=关：落盘后即删（只让调参复用同一批帧）");
        }
    }

    clk.lap("背景");

    // ---- 卫星拖尾：整帧剔除（Python `core/pws.py`:3460-3488；CLI 同款）----
    // 放在逐帧 FWHM 统计之前：命中帧不进 fmed/C、不进权重表，也不参与配准与
    // 叠加。不能只降权——`strip_weights` 逐像素归一 mean_i(W)=1，某个画布像素
    // 只剩这一帧覆盖时分母只剩它自己，标量权重被整体约掉，拖尾照样留痕。
    if cfg.trail_drop {
        // 逐帧独立 → 按帧并行（块内 rayon，块间串行），结果按帧序收集，与
        // 串行循环逐位相同：`trail_pixels` 只读本帧，不共享任何累加器。
        let probe_stage = &progress;
        let hits: Vec<Option<(usize, f32)>> = par_frames(&frames, cancel, |f| {
            let (px, ln) = dwt_rs::trail::trail_pixels(f);
            (ln > 0.0).then_some((px, ln))
        })?;
        for i in 0..hits.len() {
            probe_stage(JobProgress {
                stage: "拖尾".into(),
                current: selected.len() + i + 1,
                total: total + 2 * selected.len(),
            });
        }
        let hit_idx: Vec<usize> = (0..hits.len()).filter(|&i| hits[i].is_some()).collect();
        if hit_idx.is_empty() {
            log(&format!("[C] 未检出卫星拖尾（{nf} 帧全干净）"));
        } else {
            let n_total = nf;
            let keep: Vec<usize> = (0..n_total).filter(|&i| hits[i].is_none()).collect();
            frames.retain(&keep);
            nf = frames.len();
            // skies 只被上面 [天] 平移读过，这里不必再裁剪。
            frame_sigmas = keep.iter().map(|&i| frame_sigmas[i]).collect();
            src_idx = keep.iter().map(|&i| src_idx[i]).collect();
            log(&format!(
                "[筛选] 卫星拖尾整帧剔除 {} 帧（{}），参与 {nf}/{n_total}",
                hit_idx.len(),
                hit_idx
                    .iter()
                    .map(|&i| format!("#{i}（长 {:.0}px）", hits[i].expect("hit").1))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
    }

    clk.lap("拖尾");

    // Pick the frame with the most detected stars, then measure all frames on
    // that common star table (matching the CLI pipeline).
    //
    // 星表逐帧独立（只读本帧像素），按帧并行算；结果按帧序收集，`>` 比较让
    // 并列时仍取**第一个**最大帧，与串行循环的 `best` 完全一致。表本身留着给
    // 下面配准复用：配准循环原本每帧再建一次同样的表（约一半星表时间白花）。
    let mut tables: Vec<Vec<(usize, usize)>> = par_frames(&frames, cancel, |f| {
        detect::build_star_table(f, cfg.n_star, 26, 25.0)
    })?;
    let mut best = (0usize, 0usize);
    for (i, t) in tables.iter().enumerate() {
        if t.len() > best.1 {
            best = (i, t.len());
        }
    }
    {
        let probe_stage = &progress;
        for i in 0..nf {
            probe_stage(JobProgress {
                stage: "星表".into(),
                current: selected.len() * 2 + i + 1,
                total: total + selected.len(),
            });
        }
    }
    let mut probe = best.0;
    // 探针帧整帧常驻：配准的 `centroids` 反复用它，一帧 24 MB 不算负担。
    let mut probe_img =
        frames.get(probe).into_owned();
    let mut stars = tables[probe].clone();

    clk.lap("星表");

    // Python 的 `c_star` 只给「逐帧 PSF 探针」抽样（`_cs`），配准仍用整表；
    // CLI 默认 `--c-star 64`（`crates/dwt-rs/src/main.rs`:1483-1486）。用整表
    // 120 颗去 `measure_fwhm_search` 会把暗星也拉进同一个全局搜索，实测中位
    // 2.82px vs CLI 3.61px；`C_i=(fmed/fwhm_i)^A`（A=20）对这份偏差极敏感。
    let cstars: Vec<(usize, usize)> = if cfg.c_star > 0 && stars.len() > cfg.c_star {
        let step = (stars.len() / cfg.c_star).max(1);
        let v: Vec<(usize, usize)> =
            stars.iter().copied().step_by(step).take(cfg.c_star).collect();
        log(&format!(
            "[C] 星点池按 c_star {} 抽样：步长 {step}，保留 {} 颗",
            cfg.c_star,
            v.len()
        ));
        v
    } else {
        stars.clone()
    };
    // 逐帧独立：每帧只读本帧 + 共享的 `cstars`，并行后按帧序收集结果，日志
    // 仍按帧序打印（日志顺序与串行版一致，便于和旧日志逐行比对）。
    let mut fwhms: Vec<f32> = par_frames(&frames, cancel, |f| {
        detect::measure_fwhm_search(f, &cstars, 16, cfg.fwhm_search)
    })?;
    for i in 0..nf {
        let v = fwhms[i];
        let msg = if v.is_finite() {
            format!("[C] 帧{i} FWHM={v:.2}px")
        } else {
            format!("[C] 帧{i} FWHM 测量失败")
        };
        log(&msg);
        progress(JobProgress {
            stage: "清晰度".into(),
            current: selected.len() * 3 + i + 1,
            total: total + selected.len(),
        });
    }
    // Python `fwhm_max`：超限的帧整帧不参与叠加（pws.py:3833-3841）。
    if cfg.fwhm_max.is_finite() && cfg.fwhm_max > 0.0 {
        let cut = dwt_rs::pws::fwhm_max_cut(&fwhms, cfg.fwhm_max);
        if !cut.is_empty() {
            if cut.len() == nf {
                return Err(format!("fwhm_max {} 把所有帧都筛掉了", cfg.fwhm_max));
            }
            let keep: Vec<usize> = (0..nf).filter(|i| !cut.contains(i)).collect();
            frames.retain(&keep);
            nf = frames.len();
            fwhms = keep.iter().map(|&i| fwhms[i]).collect();
            tables = keep.iter().map(|&i| std::mem::take(&mut tables[i])).collect();
            frame_sigmas = keep.iter().map(|&i| frame_sigmas[i]).collect();
            src_idx = keep.iter().map(|&i| src_idx[i]).collect();
            log(&format!(
                "[筛选] 剔除 {} 帧 FWHM > {}（剩余 {nf} 帧）",
                cut.len(),
                cfg.fwhm_max
            ));
        }
    }
    let mut fw: Vec<f32> = fwhms.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    let fmed = if fw.is_empty() { 3.0 } else { image::median_of(&mut fw) };
    let mut sig = frame_sigmas.clone();
    let sig_med = image::median_of(&mut sig);
    let c: Vec<f32> = fwhms.iter().map(|v| if v.is_finite() && *v > 0.0 { fmed / *v } else { 1.0 }).collect();
    // S 权重限幅用 `snr_clip`（Python pws.py:3305-3320），`rej_gate`
    // （= Python 的 `rej_max_frac`）只做排异比例上限，两者不再混用。
    let s: Vec<f32> = frame_sigmas
        .iter()
        .map(|v| {
            let raw = sig_med / v.max(1e-30);
            if cfg.snr_clip.is_finite() && cfg.snr_clip > 1.0 {
                raw.clamp(1.0 / cfg.snr_clip, cfg.snr_clip)
            } else {
                raw
            }
        })
        .collect();

    clk.lap("清晰度");

    // Registration (skipped when the caller says the input is already aligned).
    let mut sims = vec![Sim::identity(); nf];
    let mut dbg_sp: Option<(f32, f32)> = None; // [dbg] 临时
    if !cfg.aligned {
        // ---- 配准缓存 / WBPP 几何：都能免掉逐帧求解 --------------------------
        // 键与 CLI 同构（`crates/dwt-rs/src/main.rs`:1602-1625）：帧清单 + 会影响
        // 几何的整数/文本参数。`c_star`、`sharp_tiles` 只改权重不改几何，故意不进键。
        // 几何目录：显式填了就用它；留空时按素材目录自动发现（GUI「几何目录」
        // 留空 = 自动，Python 版就是这种行为）。`DWT_XDRZ_AUTO=0` 可关掉。
        let xdrz_auto_on = std::env::var("DWT_XDRZ_AUTO").map(|v| v != "0").unwrap_or(true);
        let mut xdrz_dir: Option<std::path::PathBuf> = None;
        let mut xdrz_auto = false;
        if !cfg.xdrz.trim().is_empty() {
            xdrz_dir = Some(std::path::PathBuf::from(cfg.xdrz.trim()));
        } else if xdrz_auto_on {
            if let Some(d) = dwt_rs::feat::find_xdrz_dir(std::path::Path::new(&cfg.photos)) {
                log(&format!("[几何] 自动加载 {}", d.display()));
                xdrz_dir = Some(d);
                xdrz_auto = true;
            }
        }
        // 走 `.xdrz` 时不查也不写缓存：那些变换不属于本实现的求解器，缓存键里
        // 也没有它，命中旧记录会把上一次的几何当成这次的（CLI `main.rs`:2237 同款）。
        let cache_on = dwt_rs::feat::cache_enabled(cfg.cache) && xdrz_dir.is_none();
        // 缓存目录：显式填了就用它；留空时自动嗅探素材目录附近的 `.dwt-cache/`
        // 或已有的 `align-*.npz`；都没有才退回 `~/.dwt-cache`（Python 版默认）。
        let (cache_root, cache_how) = if !cfg.cache_dir.trim().is_empty() {
            (std::path::PathBuf::from(cfg.cache_dir.trim()), "手动指定".to_string())
        } else if let Some((p, why)) = dwt_rs::feat::sniff_cache_root(std::path::Path::new(&cfg.photos)) {
            (p, why)
        } else {
            (
                dwt_rs::feat::cache_root(None),
                "素材目录附近没有 .dwt-cache/align-*.npz，用默认目录".to_string(),
            )
        };
        if cache_on {
            log(&format!("[缓存] 自动使用 {}（{cache_how}）", cache_root.display()));
        }
        let cache_key = dwt_rs::feat::frames_key(
            &selected,
            &[
                ("crop".to_string(), cfg.crop.to_string()),
                ("center".to_string(), cfg.center.clone()),
                ("limit".to_string(), cfg.limit.to_string()),
                ("probe".to_string(), probe.to_string()),
                ("n_star".to_string(), cfg.n_star.to_string()),
                ("aligned".to_string(), "0".to_string()),
            ],
        );
        let cached = if cache_on { Some(dwt_rs::feat::AlignCache::load(&cache_root, &cache_key)) } else { None };
        let mut dropped: Vec<(usize, String)> = Vec::new();
        let mut anchored_by_ext = false;
        // `.xdrz` 路径下真正拿到几何的帧数（逐帧精修 + 直用初值）。旧代码的
        // `solved` 只在星点求解分支里累加，走 `.xdrz` 时它永远是 0，日志就印成
        // 「成功 0」——那是计数漏加，不是一帧都没成。
        let mut n_xdrz_ok = 0usize;
        let mut cache_note = String::new();
        match cached {
            Some(Ok(c)) if c.n() == selected.len() && c.keep.len() == selected.len() => {
                for (k, &oi) in src_idx.iter().enumerate() {
                    sims[k] = Sim {
                        ux: c.ux[oi],
                        uy: c.uy[oi],
                        theta: c.theta[oi],
                        k: c.k[oi],
                        rms: 0.0,
                        n: 0,
                    };
                    if !c.keep[oi] {
                        dropped.push((k, "缓存记作不参与".to_string()));
                    }
                }
                anchored_by_ext = true;
                let hit = c.keep.iter().filter(|v| **v).count();
                cache_note = format!(
                    "[缓存] 命中 {hit}/{} 帧，跳过配准求解：{}",
                    selected.len(),
                    dwt_rs::feat::AlignCache::path(&cache_root, &cache_key).display()
                );
            }
            Some(Ok(c)) => {
                cache_note = format!(
                    "[缓存] 记录的帧数对不上（{} vs {}），作废重算",
                    c.n(),
                    selected.len()
                );
            }
            Some(Err(e)) => {
                cache_note = format!(
                    "[缓存] 未命中：{e}；本次结果会写入 {}",
                    dwt_rs::feat::AlignCache::path(&cache_root, &cache_key).display()
                );
            }
            None => {}
        }
        if !cache_note.is_empty() {
            log(&cache_note);
        }
        if !anchored_by_ext && xdrz_dir.is_some() {
            // WBPP `.xdrz`：直接拿 PI 的相似变换当初值，再逐帧用本帧星点精修。
            //
            // 符号/方向约定（与 CLI `crates/dwt-rs/src/main.rs`:1650-1698 同一套）：
            // PI 写的是 `src = M · ref`，故 `Mi = inv(M)` 是 `ref -> src`，也即
            // 参考帧像素 -> 本帧像素。`Sim` 的约定是 `q = k·R(θ)·p + u`
            // （`drizzle.rs:567`：`cx = plan.s*(k*(ct*x - st*y) + d.ux) + plan.ox`），
            // 所以帧 -> 画布就是 `Mp⁻¹ · Mi_i`，`guess`（探针 -> 帧）是它的逆。
            // 旧代码把 u 取负再 `si.inverse().compose(&sp)`，等于把「帧->参考」
            // 当成「参考->帧」用：393 帧里 335 帧直接用初值时中位偏 86.8px，
            // 画布覆盖塌缩成 1939×237 的细条。
            let dirp = xdrz_dir.as_deref().expect("xdrz_dir checked");
            let table_res = dwt_rs::feat::xdrz_for(&selected, dirp);
            let (table, bad) = match table_res {
                Ok(v) => v,
                Err(e) if xdrz_auto => {
                    log(&format!("[几何] 自动加载的 .xdrz 不可用（{e}），改用星点配准"));
                    (Vec::new(), 0)
                }
                Err(e) => return Err(e),
            };
            let mut n_ok = table.iter().filter(|e| e.is_some()).count();
            // 自动发现只能"猜"目录：素材目录里要是只剩一两份零散的 .xdrz（例如某个
            // 子夜只登记过几帧），照用会把其它几百帧全排除掉。覆盖率不到一半就当
            // 没找到，回退星点配准。
            let thin = xdrz_auto && n_ok * 2 < selected.len();
            if thin {
                log(&format!(
                    "[几何] 自动加载的 .xdrz 只覆盖 {n_ok}/{} 帧，改用星点配准",
                    selected.len()
                ));
                n_ok = 0;
            }
            if n_ok == 0 {
                if !thin {
                    log("[几何] .xdrz 里没有可用的帧，改用星点配准");
                }
            } else {
                log(&format!(
                    "[几何] 读入 {n_ok} 份 WBPP .xdrz（{}）{}",
                    dirp.display(),
                    if bad > 0 { format!("，{bad} 份无法解析已跳过") } else { String::new() }
                ));
            }
            let ep = table.get(probe).and_then(|e| e.as_ref());
            if n_ok == 0 {
                if !xdrz_auto {
                    return Err(".xdrz 里没有可用的帧".into());
                }
            } else if ep.is_none() {
                if xdrz_auto {
                    log(&format!("[几何] 探针帧 #{probe} 在 .xdrz 里没有对应条目，改用星点配准"));
                } else {
                    return Err(format!("探针帧 #{probe} 在 .xdrz 里没有对应条目"));
                }
            } else {
                let ep = ep.expect("checked");
                let sp = Sim { ux: ep.ux, uy: ep.uy, theta: ep.theta, k: ep.k, rms: 0.0, n: 0 };
                dbg_sp = Some((sp.k, sp.theta)); // [dbg] 临时
                let pc = register::centroids(&probe_img, &stars, 8);
                let mut refined = 0usize;
                let mut direct = 0usize;
                let mut pre_aligned = 0usize;
                let mut scale_fix = 0usize;
                // 逐帧精修只读本帧 + 探针质心表，帧间无依赖 → 按块并行；结果
                // 按帧序回填，`dropped` 的顺序与串行循环一致（都是升序 k）。
                let step = if frames.is_resident() { PAR_CHUNK_RESIDENT } else { PAR_CHUNK_SPILL };
                for i0 in (0..nf).step_by(step) {
                    check_cancel(cancel)?;
                    let i1 = (i0 + step).min(nf);
                    let ch = frames.chunk(i0, i1);
                    let part: Vec<(usize, Option<Sim>, u8)> = ch
                        .par_iter()
                        .enumerate()
                        .map(|(j, fk)| {
                            let k = i0 + j;
                            let oi = src_idx[k];
                            match table.get(oi).and_then(|e| e.as_ref()) {
                                None => (k, None, 0),
                                Some(e) => {
                                    if k == probe {
                                        return (k, Some(Sim::identity()), 1);
                                    }
                                    let si = Sim {
                                        ux: e.ux,
                                        uy: e.uy,
                                        theta: e.theta,
                                        k: e.k,
                                        rms: 0.0,
                                        n: 0,
                                    };
                                    // 帧 -> 探针（drizzle 直接吃这个），再取逆当初值。
                                    let to_canvas = sp.inverse().compose(&si);
                                    let guess = to_canvas.inverse();
                                    // `.xdrz` 的 AlignmentMatrix 不可信：实测每一张注册帧
                                    // 都落在 master 栅格的 k=2.00000、θ≈0 上，而这份矩阵分成
                                    // 1.0007 / 0.9816 两簇、θ 分成 0° / 176.5° 两簇。直接
                                    // 吃它的初值，那 176.5° 的一批会被 `refine_sim` 收敛成
                                    // 「局部自洽但整体错位」的解（k≈1 还能骗过尺度门），成品
                                    // 就变成两套朝向糊在一起。所以改成「多假设 + 内点计分」：
                                    //   A=原初值精修  B=恒等初值精修  C=固定 .xdrz 旋转的平移投票
                                    // 谁把最多的帧内星点落到探针星点 1 px 内就用谁。
                                    // 先走基线那条路（只解一次）。只有它给出的尺度明显
                                    // 偏离 1 时才启动「多假设 + 内点计分」的补救，避免给
                                    // 390 帧的常规运行凭空加一遍星点检测（时间预算 ±10%）。
                                    let primary = dwt_rs::feat::refine_sim(fk, &pc, &guess);
                                    let mut cands: Vec<Sim> = Vec::with_capacity(3);
                                    if let Some(r) = primary {
                                        if (r.k - 1.0).abs() <= 3e-3 {
                                            return (k, Some(r), 1);
                                        }
                                        cands.push(r);
                                    }
                                    let fst = dwt_rs::detect::build_star_table(fk, 400, 26, 25.0);
                                    let fp = register::centroids(fk, &fst, 8);
                                    if let Some(r) = dwt_rs::feat::refine_sim(fk, &pc, &Sim::identity())
                                    {
                                        cands.push(r);
                                    }
                                    if let Some((s, _peak)) = fit_prereg(&fp, &pc, guess.theta) {
                                        cands.push(s);
                                    }
                                    let mut best: Option<(u32, Sim)> = None;
                                    for s in cands {
                                        let sc = score_sim(&fp, &pc, &s, 1.0);
                                        if std::env::var("DWT_ALIGN_DBG").is_ok() {
                                            eprintln!("[arb] k={k} cand th={:.2} k={:.5} score={sc}", s.theta, s.k);
                                        }
                                        if best.as_ref().map_or(true, |(b, _)| sc > *b) {
                                            best = Some((sc, s));
                                        }
                                    }
                                    match best {
                                        Some((sc, s)) if sc >= 100 => (k, Some(s), 1),
                                        _ => (k, Some(to_canvas), 0),
                                    }
                                }
                            }
                        })
                        .collect();
                    for (k, sim, kind) in part {
                        match sim {
                            Some(s) => {
                                sims[k] = s;
                                match kind {
                                    2 | 3 | 4 => pre_aligned += 1,
                                    5 => scale_fix += 1,
                                    1 => refined += 1,
                                    _ => {
                                        if k != probe {
                                            direct += 1;
                                        }
                                    }
                                }
                            }
                            None => dropped.push((k, ".xdrz 里没有对应帧".to_string())),
                        }
                    }
                }
                // 「成功」是**真的拿到几何的帧数**：`.xdrz` 这条路走的是 PI 的
                // 几何 + 本帧星点精修，旧代码的 `solved` 只在星点求解分支里
                // 累加，于是日志永远印「成功 0」/「排除 0」——那是计数漏加，不是
                // 真的一帧都没成。这里把精修与直用初值的帧数并进去。
                n_xdrz_ok = refined + direct + pre_aligned + scale_fix;
                log(&format!(
                    "[几何] 几何初值来自 .xdrz（已预注册/恒等初值收敛 {pre_aligned} 帧，逐帧精修 {refined} 帧，尺度离群回退 {scale_fix} 帧，直接用初值 {direct} 帧，排除 {} 帧）",
                    dropped.len()
                ));
                if pre_aligned + scale_fix > 0 {
                    let kk: Vec<f32> = (0..nf).filter(|i| !sims[*i].is_identity()).map(|i| sims[i].k).collect();
                    // 尺度一致性自检：`.xdrz` 尺度不可信时，恒等初值那一批会给出
                    // k≈1，而沿用 `.xdrz` 的那批可能整体偏 1.9%——两者混在一张
                    // 画布上就是把星点糊成两套栅格。这里直接把分布打出来，并在
                    // 中位偏离 1 超过 3e-3 时报错，绝不出图。
                    let med = median_k(&sims);
                    let mut hist = [0usize; 6];
                    for &k in &kk {
                        let i = (((k - 0.995) / 0.005).floor() as isize).clamp(0, 5) as usize;
                        hist[i] += 1;
                    }
                    log(&format!(
                        "[配准] k 直方图 0.995+0.005i = {:?}  中位 {med:.6}  n={}  预注册 {pre_aligned} 尺度离群回退 {scale_fix}",
                        hist,
                        kk.len()
                    ));
                    if (med - 1.0).abs() > 3e-3 {
                        return Err(format!(
                            "输出网格：帧间尺度不自洽（k 中位 {med:.6}，偏离 1 超过 3e-3）；\
                             参考文件已经给了画布，逐帧几何却没落在同一栅格上，拒绝出图"
                        ));
                    }
                }
                anchored_by_ext = true;
            }
        }
        let refc = register::centroids(&probe_img, &stars, 8);
        let mut solved = 0usize;
        // `theta` vs `theta+180` on held-out stars (register::estimate_decided):
        // a meridian flip is a genuine 176..179 deg solution, a coincidental
        // asterism match has to be refused instead of forced into the canvas.
        //
        // 求解本身逐帧独立（`prepare`：三个假设 + 留出打分 + 9 档尺度精修，
        // 全都不看 `prior_theta`），所以先按帧并行算完，再串行过一致性门
        // （`decide_prepared`）。门是逐帧链式依赖上一帧的 theta，不能并行；
        // 但它只做比较，不重算几何，数值与拆分前逐位相同。
        let preps: Vec<register::Prep> = if anchored_by_ext {
            Vec::new()
        } else {
            let mut v: Vec<register::Prep> = Vec::with_capacity(nf);
            let step = if frames.is_resident() { PAR_CHUNK_RESIDENT } else { PAR_CHUNK_SPILL };
            for i0 in (0..nf).step_by(step) {
                check_cancel(cancel)?;
                let i1 = (i0 + step).min(nf);
                let ch = frames.chunk(i0, i1);
                let mut part: Vec<register::Prep> = ch
                    .par_iter()
                    .enumerate()
                    .map(|(j, f)| {
                        let i = i0 + j;
                        let cc = register::centroids(f, &tables[i], 8);
                        register::prepare(&refc, &cc, 64.0, (f.w as f32, f.h as f32))
                    })
                    .collect();
                v.append(&mut part);
            }
            v
        };
        let mut prior_theta = 0.0f32;
        for i in 0..nf {
            if anchored_by_ext {
                break;
            }
            if i == probe {
                continue;
            }
            check_cancel(cancel)?;
            let d = register::decide_prepared(preps[i].clone(), Some(prior_theta));
            match d.sim {
                Some(sim) => {
                    let ev: Vec<String> = d
                        .hyps
                        .iter()
                        .map(|h| format!("{} {}/{}", h.label, h.n_hold, h.rms_hold))
                        .collect();
                    let ch = d.chosen.map(|k| d.hyps[k]).unwrap_or(d.hyps[0]);
                    log(&format!(
                        "[配准] 帧{i} dx={:+.2} dy={:+.2} rot={:+.3} k={:.5} n={} rms={:.2} 留出{}/{} 假设[{}]",
                        sim.ux, sim.uy, sim.theta, sim.k, sim.n, sim.rms, ch.n_hold, ch.rms_hold,
                        ev.join(" ")
                    ));
                    sims[i] = sim;
                    prior_theta = sim.theta;
                    solved += 1;
                }
                None => {
                    log(&format!("[配准] 帧{i} 排除：{}", d.reason));
                    dropped.push((i, d.reason));
                }
            }
        }
        if !anchored_by_ext {
            if let Some(ps) = sims.get(probe).filter(|s| !s.is_identity()) {
                let inv = ps.inverse();
                for s in sims.iter_mut() {
                    *s = s.compose(&inv);
                }
            }
        }
        // 只有真的自己解出来的才写缓存：命中缓存后回写是空转，走 .xdrz 时那些
        // 变换并不属于本实现的求解器，写进去会让下次不走 xdrz 的运行读错几何。
        if cache_on && !anchored_by_ext && nf == src_idx.len() {
            let mut all = vec![Sim::identity(); selected.len()];
            let mut keep = vec![false; selected.len()];
            for (k, &oi) in src_idx.iter().enumerate() {
                all[oi] = sims[k];
                keep[oi] = !dropped.iter().any(|(j, _)| *j == k);
            }
            match dwt_rs::feat::AlignCache::from_sims(&all, &keep).save(&cache_root, &cache_key) {
                Ok(()) => log(&format!(
                    "[缓存] 已保存配准结果 {}",
                    dwt_rs::feat::AlignCache::path(&cache_root, &cache_key).display()
                )),
                Err(e) => log(&format!("[缓存] 保存失败：{e}")),
            }
        }
        // 朝向离群剔除：`.xdrz` 的 θ 天然有两簇（0° / 176.5°），多假设仲裁偶尔
        // 仍会选中一个「内点数够多但朝向差 180°」的解。这种帧混进栈里就是把星
        // 点糊成两套栅格，所以以中位朝向为准，偏 >20° 的直接剔除并逐帧报原因。
        if anchored_by_ext && nf > 3 && std::env::var("DWT_ALIGN_REJ").is_ok() {
            let mut th: Vec<f32> = sims
                .iter()
                .filter(|s| !s.is_identity())
                .map(|s| s.theta)
                .collect();
            if th.len() >= 4 {
                th.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med = th[th.len() / 2];
                let mut bad: Vec<usize> = Vec::new();
                for k in 0..nf {
                    if sims[k].is_identity() {
                        continue;
                    }
                    let mut d = (sims[k].theta - med).abs() % 360.0;
                    if d > 180.0 {
                        d = 360.0 - d;
                    }
                    if d > 20.0 {
                        bad.push(k);
                    }
                }
                if !bad.is_empty() {
                    log(&format!(
                        "[配准] 朝向离群 {} 帧已剔除（中位 θ={med:.3}°）",
                        bad.len()
                    ));
                    for k in bad {
                        let d = sims[k].theta;
                        dropped.push((k, format!("朝向离群（θ={d:.2}° 与中位 {med:.2}° 差 >20°）")));
                    }
                }
            }
        }
        // Drop the frames no hypothesis could anchor: keeping them with an
        // identity sim would smear them across the whole canvas.
        if !dropped.is_empty() {
            if dropped.len() == nf {
                return Err("没有一帧能配准，拒绝出图".to_string());
            }
            let keep: Vec<usize> = (0..nf)
                .filter(|i| !dropped.iter().any(|(j, _)| j == i))
                .collect();
            frames.retain(&keep);
            nf = frames.len();
            fwhms = keep.iter().map(|&i| fwhms[i]).collect();
            frame_sigmas = keep.iter().map(|&i| frame_sigmas[i]).collect();
            sims = keep.iter().map(|&i| sims[i]).collect();
            src_idx = keep.iter().map(|&i| src_idx[i]).collect();
            probe = keep.iter().position(|&i| i == probe).unwrap_or(0);
            probe_img =
                frames.get(probe).into_owned();
            stars = detect::build_star_table(&probe_img, cfg.n_star, 26, 25.0);
            log(&format!(
                "[配准] 排除 {} 帧无法配准的帧（不参与叠加），参与叠加 {nf} 帧",
                dropped.len()
            ));
        }
        // 帧落盘/参考匹配都在配准之前完成，这之后源索引不再被读取；显式消费一次，
        // 保持 `src_idx` 与帧数的长度不变式在整段流程里都是真的。
        let _ = &src_idx;
        // 「成功」= 真拿到几何的帧数。`.xdrz` 路径由 `n_xdrz_ok` 记，星点求解由
        // `solved` 记，两者相加才是这一遍真正成功的帧数（旧版只数后者，于是走
        // `.xdrz` 时日志永远印「成功 0」）。
        log(&format!("[配准] {nf} 帧，成功 {}，排除 {}，最大旋转 {:.3}°/尺度偏差 {:.3}", solved + n_xdrz_ok,
            dropped.len(),
            sims.iter().map(|s| s.theta.abs()).fold(0.0f32, f32::max),
            sims.iter().map(|s| (s.k - 1.0).abs()).fold(0.0f32, f32::max)));
    } else {
        log("[配准] --aligned：输入已对齐，跳过");
    }

    clk.lap("配准");

    // Reference = median of the sharpest frames (8 like the CLI, unless fewer).
    // 参考像帧数（Python `ref_k`，0=自动）：Python 建 R 场参考像取最锐的
    // `k = max(1, min(ref_k or 8, n))` 帧做中值；R/B 通道因只有 1/4 采样由
    // CLI 传 16。这里单色路径沿用 8。
    let ref_k = if cfg.ref_k > 0 { cfg.ref_k } else { 8 };
    let k = nf.min(ref_k).max(1);
    let mut order: Vec<usize> = (0..nf).collect();
    order.sort_by(|&a, &b| fwhms[a].total_cmp(&fwhms[b]));
    let ref_idx: Vec<usize> = order.into_iter().take(k).collect();
    // 参考像只要最锐的 8 帧，读完就释放（8 × 24 MB 峰值）。
    let refs_owned: Vec<Img> = ref_idx.iter().map(|&i| frames.get(i).into_owned()).collect();
    let refs: Vec<&Img> = refs_owned.iter().collect();
    let sref = image::stack_median(&refs);
    log(&format!(
        "[R 场] 参考帧 {:?}（最锐 {k} 帧，参考像帧数={}），FWHM 中位 {fmed:.3}px",
        ref_idx,
        if cfg.ref_k > 0 { cfg.ref_k.to_string() } else { "自动 8".into() }
    ));

    let sigma_ref = (fmed / 2.3548).max(0.2);
    // Trailing-star growth, matching the CLI's `star_grow` semantics: measure
    // the trailing length on every frame, take the 90th percentile, express it
    // in PSF sigmas, then scale by the user's percentage.
    let mut star_grow = 0.0f32;
    if cfg.star_grow_pct > 0.0 {
        let mut lam1: Vec<f32> = Vec::with_capacity(nf);
        for i in 0..nf {
            check_cancel(cancel)?;
            let fr = frames.get(i).into_owned();
            let (l1, _pa) = detect::measure_trail(&fr, &stars, sigma_ref);
            lam1.push(l1);
        }
        let fin: Vec<f32> = lam1.iter().copied().filter(|v| v.is_finite()).collect();
        if !fin.is_empty() {
            let ref1 = image::median_of(&fin);
            let mut ls: Vec<f32> = lam1
                .iter()
                .map(|v| if v.is_finite() { (12.0 * (*v - ref1).max(0.0)).sqrt() } else { f32::NAN })
                .collect();
            ls.retain(|v| v.is_finite());
            if !ls.is_empty() {
                let grow_auto = image::percentile(&mut ls, 90.0);
                star_grow = grow_auto / sigma_ref.max(0.5) * cfg.star_grow_pct / 100.0;
                log(&format!(
                    "[拖线] 自动外扩 {grow_auto:.1}px ÷ σ_psf {:.2}px；按 {}% 取 {star_grow:.2}σ_psf",
                    sigma_ref, cfg.star_grow_pct
                ));
            }
        }
    }
    let (mut rfield_img, rinfo) = rfield::build_r_field_ext(
        &sref,
        sigma_ref,
        cfg.r_floor,
        cfg.env_win_mult,
        cfg.env_eps,
        cfg.env_p,
        star_grow,
        2,
        None,
        rfield::RMode::parse(&cfg.r_mode),
        cfg.r_win,
        cfg.r_k,
    );
    if cfg.r_blur > 0.0 {
        // 「R 场平滑」：σ ≤ 0 视为不平滑（`validate` 已挡掉负数/NaN），
        // 这里把实际生效的值写进日志，避免用户以为开了其实没开。
        let before = rfield_img.d.iter().copied().fold(0.0f32, f32::max);
        rfield_img = image::gaussian_filter(&rfield_img, cfg.r_blur);
        let after = rfield_img.d.iter().copied().fold(0.0f32, f32::max);
        log(&format!(
            "[R 场] 平滑 σ={:.2}px 已应用（R 场峰值 {:.4} → {:.4}）",
            cfg.r_blur, before, after
        ));
    }
    progress(JobProgress {
        stage: "R 场".into(),
        current: selected.len() * 4 + 1,
        total: total + selected.len(),
    });
    log(&format!(
        "[R 场] σ_psf={:.3} win={} grow={:.2} t50={:.2} t90={:.2} mean={:.3} >50%={:.1}%",
        rinfo.sigma_psf, rinfo.win, rinfo.grow_px, rinfo.t_p50, rinfo.t_p90, rinfo.r_mean,
        rinfo.r_gt50 * 100.0
    ));

    clk.lap("R 场");

    let out_scale = if cfg.drizzle { cfg.drizzle_scale.max(1.0) } else { 1.0 };
    // Identity 1× stacks use a plain canvas; a similarity plan would add a
    // one-pixel margin and break the `stack_strip` fast path below.
    //
    // 「输出网格」是唯一的画布来源（2.7.137-D，与 Python `--frame` 同义）：
    //   · 路径 ⇒ 画布=该文件的像素栅格，`ox=oy=0`、`s=宽比`，因为 sims 是以探针帧
    //     为身份的（`k≈1`），所以这条就是把成品摆进参考栅格的第一格；
    //   · `W×H` ⇒ 画布就是这个尺寸，`s=宽比`；
    //   · 空 ⇒ 素材尺寸 × 输出倍率（老行为）。
            // 通道一致性提醒：输出网格来自参考产品的栅格（几何上完全正确），但如果
        // 参考文件是另一种滤镜的成品，语义上就是「拿 O 的栅格去装 H」，需要
        // 让人一眼看见，而不是等到出图后才发现。
        if let dwt_rs::canvas::CanvasSpec::File(p) = dwt_rs::canvas::canvas_spec(&cfg.frame) {
            let base = std::path::Path::new(&p)
                .file_name()
                .map(|s| s.to_string_lossy().to_uppercase())
                .unwrap_or_default();
            let pk = cfg.pick.to_uppercase();
            let ref_ch = ["-O_", "_O_", "-H_", "_H_"]
                .iter()
                .find(|t| base.contains(**t))
                .map(|t| t.trim_matches('_').trim_matches('-').to_string());
            if let (Some(rc), false) = (ref_ch, pk.is_empty()) {
                if !rc.eq_ignore_ascii_case(&pk) {
                    log(&format!(
                        "[警告] 输出网格来自 {rc} 通道、本次叠加 {pk}：几何一致但语义可疑（通道串了）"
                    ));
                }
            }
        }
let mut plan = if cfg.drizzle || !cfg.aligned {
        match canvas_spec(&cfg.frame) {
            CanvasSpec::Auto => Plan::new_sim(cw, ch, &sims, out_scale, 1.0, None),
            CanvasSpec::Size(w, h) => {
                // 画布倍率**只由参考尺寸决定**。过去这里还除以 `median_k(&sims)`：
                // 那个除法的前提是「sims 是对着参考产品解出来的（k≈2）」，可这份
                // 数据里 sims 是「帧→探针」（k 应当恒为 1），除以 1.0194 直接把
                // 成品整体缩小 1.94%（实测 k=1.0196、四角差到 167 px）。
                let s = canvas_scale(w, h, cw, ch)?;
                assert_canvas_ratio(s, w, h, cw, ch)?;
                log(&format!(
                    "[画布] s={s:.6}（参考 {w}/{h} vs 探针 {cw}/{ch}，比值 {:.6}）",
                    w as f32 / cw.max(1) as f32
                ));
                Plan { s, ox: 0.0, oy: 0.0, w, h }
            }
            CanvasSpec::File(p) => {
                let (rw, rh) = probe_dims(Path::new(&p))
                    .ok_or_else(|| format!("输出网格：读不到参考文件尺寸：{p}"))?;
                let s = canvas_scale(rw, rh, cw, ch)?;
                assert_canvas_ratio(s, rw, rh, cw, ch)?;
                log(&format!(
                    "[画布] s={s:.6}（参考 {rw}/{rh} vs 探针 {cw}/{ch}，比值 {:.6}，参考 {p}）",
                    rw as f32 / cw.max(1) as f32
                ));
                Plan { s, ox: 0.0, oy: 0.0, w: rw, h: rh }
            }
        }
    } else {
        Plan::new(cw, ch, &[0.0], &[0.0], 1.0, 0.0)
    };
    // ---- 累加画布 halo（物理层消「梳状边」）--------------------------------
    // 之前 `plan.w/h` 就等于参考矩形：边界那一列输出像素只能收到「落点中心落在
    // 框内」的 drop，而各帧有效域边界各不相同 ⇒ 每列/每行参与帧数成阶梯，边界
    // 就出现细密条纹（梳状调制，星点被拉成短线）。
    // 现在把**累加**画布向外各扩 `edge_halo` 像素（ox/oy 同步 +H，坐标语义不变），
    // 落进扩框的 drop 全部参与累加；结束只取中间 `out_w×out_h` 那块 —— 输出尺寸
    // 与参考矩形逐像素对应，边界像素拿到的是完整的一组 drop。
    let out_w = plan.w;
    let out_h = plan.h;
    // ---- halo 预估：终校 warp 的越界采样需要多少真数据 ----------------------
    // 终校把成品按相似变换 (k,θ,t) 重采样到参考栅格；输出格点越界多少，halo 就
    // 得有多大。所需边距由**画布四角**在参考系里的位移决定（平移/旋转/尺度三项
    // 一起算，不靠经验系数）：
    //     d_i = |k·R·c_i + u − c_i|,  halo_need = ceil(max_i max(|dx_i|,|dy_i|)) + 16
    // (k,θ,u) 用「参考产品 ↔ 探针帧」的星点相似变换预测（与终校同一个估计器），
    // 探针坐标再按 plan.s 换到画布坐标（c = p·s）。这只决定画布扩边，不影响
    // 成品像素：终校仍用实测 sim 重采样，并在事后核对 halo 是否够（不够就报错，
    // 绝不静默 clamp 成复制带）。
    let mut halo_need: Option<usize> = None;
    let mut ref_pre: Option<(Vec<(f32, f32, f32)>, usize, usize)> = None;
    if cfg.drizzle {
        if let CanvasSpec::File(p) = canvas_spec(&cfg.frame) {
            if let Ok((_pm, rimg)) = dwt_rs::xisf::read_xisf(Path::new(&p)) {
                let rst = dwt_rs::detect::build_star_table(&rimg, 400, 26, 25.0);
                let rc = dwt_rs::register::centroids(&rimg, &rst, 8);
                // 探针星点先换到画布坐标（×plan.s）：终校 sim 是「画布→参考」，
                // 不换算会把 2× drizzle 的倍率当成尺度差（实测会估出 k≈0.97）。
                let pc: Vec<(f32, f32, f32)> = dwt_rs::register::centroids(&probe_img, &stars, 8)
                    .into_iter()
                    .map(|(x, y, f)| (x * plan.s, y * plan.s, f))
                    .collect();
                if rc.len() >= 12 && pc.len() >= 12 {
                    // 星点三角匹配偶尔会撞到「看起来自洽」的假解（实测 R/B 通道对
                    // O 参考时估出 θ=8°、t 700px）。预测只用来「提前抬高 halo」，
                    // 假解会把正常任务直接判死，因此先做物理合理性闸门：同一台
                    // 望远镜同一夜、同一参考网格下，尺度差 ≤10%、夹角 ≤3°、
                    // 残差 ≤2px 才算可信；不可信就跳过预测，交给累加后的实测自检。
                    let sane = |s: &dwt_rs::register::Sim| {
                        s.k >= 0.9 && s.k <= 1.1 && s.theta.abs() <= 3.0 && s.rms <= 2.0 && s.n >= 20
                    };
                    let mut sim_pre = dwt_rs::register::estimate_tri(&rc, &pc).filter(|s| sane(s));
                    if sim_pre.is_none() {
                        sim_pre = dwt_rs::register::estimate(&rc, &pc, 0.75 * rimg.w.max(rimg.h) as f32)
                            .filter(|s| sane(s));
                    }
                    if sim_pre.is_none() {
                        log("[画布] halo 预估不可靠（星点假解），跳过自动抬高，按用户设定 + 累加后实测自检");
                    }
                    if let Some(sp) = sim_pre {
                        let k = sp.k;
                        let th = sp.theta.to_radians();
                        let (ct, st) = (th.cos(), th.sin());
                        let (mut mx, mut my) = (0.0f32, 0.0f32);
                        for (cx, cy) in [
                            (0.0f32, 0.0f32),
                            (out_w as f32, 0.0f32),
                            (0.0f32, out_h as f32),
                            (out_w as f32, out_h as f32),
                        ] {
                            let sx = k * (ct * cx - st * cy) + sp.ux;
                            let sy = k * (st * cx + ct * cy) + sp.uy;
                            mx = mx.max((sx - cx).abs());
                            my = my.max((sy - cy).abs());
                        }
                        let need = mx.max(my).ceil() as usize + 16;
                        halo_need = Some(need);
                        ref_pre = Some((rc, rimg.w, rimg.h));
                        log(&format!(
                            "[画布] halo 预估：参考↔探针 k={:.6} θ={:+.4}° t=({:+.2},{:+.2})，画布四角最大位移 {:.1}/{:.1}px → 需要 {need} px",
                            sp.k, sp.theta, sp.ux, sp.uy, mx, my
                        ));
                    }
                }
            }
        }
    }
    let mut halo = if cfg.drizzle && cfg.edge_halo > 0 { cfg.edge_halo } else { 0 };
    // 用户手填的 halo 若小于预测所需，警告并自动抬高（`edge_halo_force` 可关掉）。
    // 0 是「显式关闭 halo」的老行为，保持不动。
    if cfg.drizzle && cfg.edge_halo > 0 {
        if let Some(need) = halo_need {
            if need > 512 {
                return Err(format!(
                    "画布：终校位移过大，需要 halo≈{need}px > 上限 512px；请加大 halo 或换参考产品（避免静默 clamp 出复制带）"
                ));
            }
            let floor = 32usize.max(need);
            if halo < floor {
                if cfg.edge_halo_force {
                    log(&format!(
                        "[警告] edge-halo-force：halo={halo} < 预估需要 {need}px，越界样本会被 mask 成 NaN"
                    ));
                } else {
                    log(&format!(
                        "[画布] halo {halo} → 自动抬到 {floor}（终校预估需要 {need}px，用户设定 {halo}）"
                    ));
                    halo = floor;
                }
            }
        }
    }
    if halo > 0 {
        plan = Plan {
            s: plan.s,
            ox: plan.ox + halo as f32,
            oy: plan.oy + halo as f32,
            w: plan.w + 2 * halo,
            h: plan.h + 2 * halo,
        };
    }
    log(&format!(
        "[drizzle] 输出 {out_w}×{out_h} 倍率 {:.3} pixfrac {}{}（输出网格: {}）",
        plan.s,
        cfg.drizzle_pix,
        if halo > 0 {
            format!(" halo {halo} → 累加画布 {}×{}，已裁回", plan.w, plan.h)
        } else {
            String::new()
        },
        if cfg.frame.trim().is_empty() { "自动".to_string() } else { cfg.frame.trim().to_string() }
    ));
    // halo 计入内存预算：`out_px_est` 只按参考矩形算，实际画布是 plan.w×plan.h。
    // 用真实画布重跑一次 `MemPlan`，只收紧在飞帧组数（帧驻留/落盘已按旧预算定下，
    // 这里改不了，但至少要让人看见峰值变高）。
    if halo > 0 {
        let canvas_px = plan.w.saturating_mul(plan.h);
        if canvas_px > out_px_est {
            let m2 = MemPlan::decide_extra(
                budget_mb,
                bsrc,
                canvas_px,
                cw * ch,
                selected.len(),
                psf_extra,
            );
            log(&format!(
                "[内存] 画布含 halo {halo} 后按 {}×{} 重算：预计峰值 {:.1} GB，在飞组数 {} → {}",
                plan.w,
                plan.h,
                m2.peak_estimate(cw * ch) as f64 / (1024.0 * 1024.0 * 1024.0),
                mem.groups,
                m2.groups
            ));
            mem.groups = mem.groups.min(m2.groups).max(4);
        }
    }
    {
        // [dbg] 临时诊断：画布尺度与 sims 的 k 分布（对齐问题定位用，收尾删除）
        let mut ks: Vec<f32> = sims.iter().map(|s| s.k).filter(|v| v.is_finite()).collect();
        ks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = ks.len();
        let pick = |p: f32| if n == 0 { f32::NAN } else { ks[((n as f32 - 1.0) * p) as usize] };
        {
            let mut hist = [0usize; 12];
            let mut th = [0usize; 8];
            for s in sims.iter() {
                if !s.k.is_finite() { continue; }
                let b = (((s.k - 0.9990) / 0.002).floor() as isize).clamp(0, 11) as usize;
                hist[b] += 1;
                let t = ((s.theta + 180.0) / 45.0).floor() as isize;
                th[(t.clamp(0, 7)) as usize] += 1;
            }
            log(&format!("[dbg2] sp={:?} khist={:?} thhist={:?}", dbg_sp, hist, th));
        }
        log(&format!(
            "[dbg] cw={cw} ch={ch} plan.s={:.6} median_k={:.6} k[min]={:.6} k[q25]={:.6} k[med]={:.6} k[q75]={:.6} k[max]={:.6} n={n} probe={probe} probe_k={:.6}",
            plan.s,
            median_k(&sims),
            pick(0.0),
            pick(0.25),
            pick(0.5),
            pick(0.75),
            pick(1.0),
            sims.get(probe).map(|s| s.k).unwrap_or(f32::NAN),
        ));
    }

    // 输出尺寸已知：把行带定下来（`log_line` 会重打一行带最终取值）。
    let band_changed = mem.band_rows;
    mem = mem.with_out_dims(plan.w, plan.h);
    if mem.band_rows != band_changed {
        log(&mem.log_line());
    }
    check_cancel(cancel)?;

    // 非默认路径（flux_pow / sharp_tiles / two_pass / psfmatch / 1× stack_strip）
    // 仍然按整栈处理；需要时一次性载入，默认路径永远走不到这里。
    let mut whole: Option<Vec<Img>> = None;
    // 吞吐权重 T（Python pws.py:3941-3990），仅在 flux_pow != 0 时测量
    let tflux: Option<Vec<f32>> = if cfg.flux_pow != 0.0 {
        let t = dwt_rs::pws::throughput(
            whole_stack(&mut whole, &frames),
            &stars,
            &sims,
            &plan,
            probe,
            16,
            7.0,
        );
        log(&format!(
            "[吞吐] T = {}",
            t.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" ")
        ));
        Some(t)
    } else {
        None
    };
    // 两遍加权：64×64 瓦片清晰度场替代标量 C（Python pws.py:3150-3185 / 4665-4690）
    // 清晰度分块（Python `sharp_tiles`，CLI `--sharp-tiles`）：把逐帧的**每颗星**
    // FWHM 摊到 K×K 瓦片上，得到空间变化的 C 场，压掉「一片天空代表整幅图」的
    // 近似。0/1 = 关；此时退回两遍加权的 64px 瓦片场（两者互斥，避免叠两层场）。
    let tiles: Option<Vec<Vec<f32>>> = if cfg.sharp_tiles >= 2 {
        let mut each: Vec<Vec<f32>> = Vec::with_capacity(nf);
        let all_sharp = whole_stack(&mut whole, &frames);
        for (i, f) in all_sharp.iter().enumerate() {
            check_cancel(cancel)?;
            each.push(detect::measure_fwhm_each(f, &cstars, 16, cfg.fwhm_search));
            progress(JobProgress {
                stage: "分块清晰度".into(),
                current: selected.len() * 3 + i + 1,
                total: total + 2 * selected.len(),
            });
        }
        let t = dwt_rs::feat::sharp_tile_maps(
            &cstars,
            &each,
            &c,
            cw,
            ch,
            plan.w,
            plan.h,
            cfg.sharp_tiles,
        );
        match &t {
            Some(t) => log(&format!(
                "[分块] 清晰度瓦片 {}×{}，{} 帧各自成场（源 {}×{} → 画布 {}×{}）",
                cfg.sharp_tiles, cfg.sharp_tiles, t.len(), cw, ch, plan.w, plan.h
            )),
            None => log(&format!(
                "[分块] {}×{} 瓦片里有效星点不足（每格至少 2 颗），退回标量 C",
                cfg.sharp_tiles, cfg.sharp_tiles
            )),
        }
        t
    } else if cfg.two_pass {
        let t = dwt_rs::pws::local_sharp_maps(whole_stack(&mut whole, &frames), &plan, 64);
        if let Some(t) = &t {
            log(&format!("[两遍] 瓦片清晰度场 64px {} 帧", t.len()));
        }
        t
    } else {
        None
    };
    // 权重不再整栈驻留（393 × 24 MB ≈ 9.5 GB，这是峰值的另一半）。`WeightCtx`
    // 只留 `mean[p]`（一张 24 MB 的平面）与逐帧标量，任何阶段要哪一帧的权重就
    // 现算哪一帧 —— 表达式与 `strip_weights_ext` 逐字相同，逐元素结果一致。
    let wctx = stack::WeightCtx::new(
        &c,
        &s,
        &rfield_img,
        cfg.a,
        cfg.b,
        if cfg.detail_snr > 0.5 { 1.0 } else { 0.0 },
        cfg.max_share,
        stack::WeightOpts { sharp_w: cfg.sharp_w, flux_pow: cfg.flux_pow },
        tflux.as_deref(),
        tiles.as_deref(),
    );
    // 权重算一次、落盘，之后三处（winsor 两遍 + 排异 Pass1 + 叠加）读回。
    // `exp` 是这条流水线里最贵的标量函数：393 帧 × 6.08 M ≈ 2.4 G 次，单遍
    // 18 s。过去整栈驻留时只算一遍，改成「按需现算」后就算四遍（+55 s）。
    // 落盘 9.4 GB、读回三遍 ≈ 11 s，换掉 55 s，稳赚；峰值仍然只有一帧。
    // 不开排异时权重只被叠加用一次，直接现算更省事。
    let wdisk = cfg.rej_k > 0.0;
    let mut wstore: Option<FrameStore> = if wdisk {
        let wdir = FrameStore::default_dir(&format!("{}_w", cfg.out));
        Some(FrameStore::create(wdir, cw, ch).map_err(|e| format!("创建权重缓存失败: {e}"))?)
    } else {
        None
    };
    if let Some(ws) = wstore.as_mut() {
        // 权重逐帧独立（`mean` 是只读的预计算平面），`many_into` 按帧并行、
        // 帧内串行（避免嵌套并行），逐元素表达式与 `one_into` 逐字相同。
        let batch = PAR_CHUNK_SPILL;
        let mut buf: Vec<Img> = (0..batch).map(|_| Img::new(cw, ch)).collect();
        let mut i0 = 0usize;
        while i0 < nf {
            check_cancel(cancel)?;
            let n = batch.min(nf - i0);
            wctx.many_into(i0, n, &rfield_img, tiles.as_deref(), &mut buf);
            for w in buf.iter().take(n) {
                ws.push(w).map_err(|e| format!("写权重缓存失败: {e}"))?;
            }
            i0 += n;
        }
    }
    let sky_level = image::median_of(&sample_stride(&probe_img, 4));
    log(&format!("[S] C 权重 A={} B={} κ={} 单帧上限={}", cfg.a, cfg.b, cfg.rej_k, cfg.max_share));
    clk.lap("权重");
    progress(JobProgress {
        stage: "权重".into(),
        current: selected.len() * 4 + 2,
        total: total + selected.len(),
    });


    let mut acc = Acc::new(plan);
    // `N_eff = (Σw)²/Σw²`，两个矩都按**帧**累加（每个输出像素每帧计一次，
    // 与 droplet 面积无关）。原来只留 `Σw²` 一张平面、且按 droplet 访问次数累加
    // 并乘面积 `a`，等于算成 `(Σ√a·w)²/Σa·w²`：s=2/pixfrac=0.8 时 392 帧的
    // 等权素材显示成 ~190 帧（见 `drizzle_add_many_sq`）。现在两张平面
    // （各 97 MB @5516×4408）都留，和 `acc` 在同一次散点里累加。
    let mut sw_num = vec![0.0f32; acc.num.len()];
    let mut sq_num = vec![0.0f32; acc.num.len()];
    let pixfrac = if cfg.drizzle { cfg.drizzle_pix.clamp(0.3, 1.0) } else { 1.0 };
    // 单色（已校准）路径的液滴边长 = pixfrac，与 Python 一致（CLI 的 `dmul = 1`）。
    // 旧代码在 `!aligned` 时乘 2，那是「开了配准就加倍」的启发式，等价于 CFA 的
    // 2×2 同色格点补偿；单色用它等于把成品多糊 ~2 个输入像素（实测 FwhmOutput
    // 8.25px vs CLI 5.92px on HFG1-3 O）。
    let drop_mul = 1.0f32;
    let rej_rate: f32;
    if cfg.drizzle || !cfg.aligned {
        // 与 Python 一致：drizzle 路径不传 frame_sig（rej_z 只影响非 drizzle 路径），
        // 排异比例上限用 rej_gate（= rej_max_frac）。
        //
        // 排异是「跨帧」判断，必须在帧真正对齐的地方做：输出画布上、每帧相似变换
        // 之后（CLI `crates/dwt-rs/src/main.rs`:2586-2700 的同一段逻辑）。在未配准
        // 的原始帧栈上做逐像素跨帧检验，一个旋转 176°/平移 3000px 的星核在每一帧
        // 的同一像素上都对应别处的天空，于是「每帧都是离群」→ 权重清零 → 救援规则
        // 把天光写进星核，这就是 15× 强度稀释（σ 反而变大、天光不变）。
        let pf_drop = (pixfrac * drop_mul).max(0.3);
        // 在飞帧组数由预算反推（下限 4，上限 48）。批大小不影响数值：
        // `drizzle_add_many` 的带内累加顺序只取决于帧序，与分批无关。
        let BATCH: usize = mem.groups;
        // 排异的 Pass2（逐帧清零权重）与下面的叠加合并：Pass2 对每帧独立，先改
        // 权重再累加，与「全栈先排异、再整栈叠加」逐位等价，却省掉一整份
        // 393 × 24 MB 的权重常驻。Pass1（跨帧计数）在这里流式跑完，只留两张
        // u32 计数图（2 × 97 MB）。
        let mut anchor_slot: Option<Img> = None;
        let mut scale_slot: Option<Img> = None;
        let mut rej_setup: Option<(dwt_rs::drzrej::CanvasRule<'_>, Vec<u32>, Vec<u32>, f32, f32)> =
            None;
        if cfg.rej_k > 0.0 {
            let ones = vec![1.0f32; cw * ch];
            let mut acc_a = Acc::new(plan);
            // 等权锚：分批读帧 drizzle。`drizzle_add_many` 的 `epoch` 只用于带内
            // 去重、不进数值，所以分批与整栈一次性调用的结果逐字节相同。
            for i0 in (0..nf).step_by(BATCH) {
                let i1 = (i0 + BATCH).min(nf);
                let mut batch: Vec<Img> = Vec::with_capacity(i1 - i0);
                for i in i0..i1 {
                    check_cancel(cancel)?;
                    batch.push(frames.get(i).into_owned());
                }
                let places_a: Vec<drizzle::FramePlace<'_>> = batch
                    .iter()
                    .enumerate()
                    .map(|(b, f)| drizzle::FramePlace {
                        img: f,
                        ux: sims[i0 + b].ux,
                        uy: sims[i0 + b].uy,
                        theta: sims[i0 + b].theta,
                        k: sims[i0 + b].k,
                        w: &ones,
                        vsrc: None,
                        cfa: None,
                    })
                    .collect();
                drizzle::drizzle_add_many(&mut acc_a, &places_a, pf_drop);
            }
            anchor_slot = Some(acc_a.finish());
            let kw = cfg.rej_k.max(2.0);
            // winsor 的四步拆开跑：中间只留 sigma / lim（2.7M 交点网格）与块
            // 累加器（每块 54 MB）。每一步的帧分块与块合并顺序都与整栈版逐字
            // 相同，f64 累加顺序不变 ⇒ 尺度图位级不变。
            let load = |i: usize| -> Img {
                frames.get(i).into_owned()
            };
            let wload = |i: usize| -> Img {
                match wstore.as_ref() {
                    Some(ws) => ws.load(i).unwrap_or_else(|e| panic!("读权重缓存 {i} 失败: {e}")),
                    None => {
                        let mut w = Img::new(cw, ch);
                        wctx.one_into(i, &rfield_img, tiles.as_deref().and_then(|t| t.get(i)).map(|v| v.as_slice()), &mut w.d);
                        w
                    }
                }
            };
            let load_r: dwt_rs::drzrej::FrameLoad = &load;
            let wload_r: dwt_rs::drzrej::FrameLoad = &wload;
            let anchor_ref = anchor_slot.as_ref().expect("just filled");
            let (sigma, hit) =
                dwt_rs::drzrej::winsor_stream_sigma(nf, load_r, wload_r, &sims, plan);
            let lim = dwt_rs::drzrej::winsor_stream_lim(&sigma, plan, kw);
            let (bsum, bcnt) = dwt_rs::drzrej::winsor_stream_scale(
                nf, load_r, wload_r, &sims, plan, anchor_ref, &lim,
            );
            scale_slot = Some(dwt_rs::drzrej::winsor_stream_finish(&bsum, &bcnt, &hit, plan));
            let sc = scale_slot.as_ref().expect("just filled");
            let smed = image::median_of(
                &sc.d.iter().copied().filter(|v| v.is_finite()).collect::<Vec<f32>>(),
            );
            let mode = stack::RejMode::parse(&cfg.rej_mode);
            let kclip = if matches!(mode, stack::RejMode::Esd) {
                (0.5 * cfg.rej_k).max(1.0)
            } else {
                cfg.rej_k
            };
            log(&format!(
                "[排异] 画布锚 = 全栈 {nf} 帧等权 drizzle 均值（{}×{}，pixfrac {:.2}），尺度 = 64×64 块 winsor(k={:.2}) 中位 {:.3e}；kclip {:.2} → 单边理论 {:.2}%",
                plan.w,
                plan.h,
                pf_drop,
                kw,
                smed,
                kclip,
                100.0 * dwt_rs::drzrej::expected_rate(kclip)
            ));
            clk.lap("排异:折");
            let rule = dwt_rs::drzrej::CanvasRule {
                anchor: anchor_ref,
                scale: sc,
                r: dwt_rs::drzrej::RGrid::Frame(&rfield_img),
                sky: sky_level,
                kclip,
                rej_k: cfg.rej_k,
                gate: cfg.rej_gate,
            };
            // 静态计数器：本进程里上一次运行的残值先清掉，避免串味。
            let _ = dwt_rs::drzrej::take_reject_rate();
            let detail_m =
                dwt_rs::drzrej::detail_allowance_stream(nf, load_r, &sims, plan, &rule, 24);
            let (ncov, nbad) = dwt_rs::drzrej::canvas_pass1_stream(
                nf, load_r, wload_r, &sims, plan, &rule, detail_m,
            );
            let expected = dwt_rs::drzrej::expected_outliers(nf, kclip);
            rej_setup = Some((rule, ncov, nbad, detail_m, expected));
        }
        clk.lap("排异:主");
        // Python `kernel='psfmatch'`：按 PSF 目标把每帧核换成更宽的高斯
        // （drizzle.py:2032-2130 / `_psfmatch_blur`），只在 drizzle 路径生效。
        //
        // 这里以前是 `psfmatch_frames(whole_stack(...), ...)` —— 先把
        // 整个帧栈 clone 一份（393 帧 × 24 MB ≈ 9.5 GB）当参数，再拿回**又一整份**
        // 模糊后的帧（再 9.5 GB）。在 392 帧 / 5516×4408 / 32 GB 机器上，
        // 「驻留帧栈 9.5 GB + whole 9.5 GB + pm 9.5 GB」直接把进程顶到 ~29 GB，
        // 系统在 psfmatch 返回前就把它终结了：没有 panic、没有退出码，日志停在
        // `[排异] 画布锚 …` 之后、`[核] psfmatch …` 之前 —— 正是用户看到的三次闪退。
        //
        // 现在只预计算每帧的标量额外 σ（几百字节），模糊在叠加的批循环里
        // **逐帧现算**写进一块可复用的批缓冲（`BATCH × 一帧`，12 × 24 MB ≈ 0.3 GB），
        // 峰值与 `n_frames` 无关。数值与整栈版逐位相同：同一个 `gaussian_blur_xy`、
        // 同一边界、同一次「帧 → 模糊 → drizzle」顺序。
        let pm_extra: Option<Vec<f32>> = if cfg.kernel == "psfmatch" || cfg.kernel == "psf" {
            match dwt_rs::pws::psfmatch_extra_sigma(&fwhms, plan.s, cfg.psf_target) {
                Some(v) if v.iter().any(|e| *e > 0.05) => {
                    let n_blur = v.iter().filter(|e| **e > 0.05).count();
                    let max_e = v.iter().copied().filter(|e| *e > 0.05).fold(0.0f32, f32::max);
                    log(&format!(
                        "[核] psfmatch：目标 {} 百分位，{} 帧额外模糊（最大 σ_src {:.3}px），逐帧现算（批 {} 帧 = {:.0} MB 缓冲）",
                        cfg.psf_target,
                        n_blur,
                        max_e,
                        BATCH,
                        (BATCH as f64) * (cw as f64) * (ch as f64) * 4.0 / (1024.0 * 1024.0)
                    ));
                    Some(v)
                }
                Some(_) => {
                    log("[核] psfmatch：额外 σ 全 ≤0.05px，退回 box 核");
                    None
                }
                None => {
                    log("[核] psfmatch：无法定出目标 PSF（有效 FWHM 帧 <4 / 目标 σ 退化），退回 box 核");
                    None
                }
            }
        } else {
            None
        };
        // 叠加：按输出行带并行（`drizzle_add_many` 的带分解保证每个输出像素
        // 收到的贡献顺序仍是「帧序 → 源像素行主序」，所以与逐帧串行
        // `drizzle_add` 逐字节相同）。帧按 BATCH 分组，组间检查取消并报进度，
        // 停止按钮的响应粒度仍是几秒级。
        //
        // `Σw²` 那个累加器过去每帧要 `Img::from_vec(cw, ch, wts[i].d.clone())`
        // 复制一整帧权重（393 帧 × 24 MB ≈ 9.5 GB 纯拷贝，还逼着循环只能串行）；
        // 现在用 `FramePlace::vsrc` 直接指向权重平面，值和权重同一张切片。
        // 帧与权重的批次缓冲**跨批复用**：每批 `Vec::with_capacity` + `Img::new`
        // 会向系统反复要/还 2.3 GB 的页，实测光分配与首次触碰就吃掉十几秒。
        let bcap = BATCH.min(nf.max(1));
        // 帧不再预分配缓冲：驻留时直接借 `frames`（零拷贝），落盘时按帧读进
        // 一个临时 `Img`（FRef 持有它，本批结束即释放）。只有权重需要落地缓冲。
        let mut batch_w: Vec<Img> = (0..bcap).map(|_| Img::new(cw, ch)).collect();
        // psfmatch 的批缓冲：`BATCH` 帧，跨批复用（不随 n_frames 增长）。
        let mut pm_buf: Vec<Img> = if pm_extra.is_some() {
            (0..bcap).map(|_| Img::new(cw, ch)).collect()
        } else {
            Vec::new()
        };
        for (batch, i0) in (0..nf).step_by(BATCH).enumerate() {
            check_cancel(cancel)?;
            let i1 = (i0 + BATCH).min(nf);
            let nb = i1 - i0;
            // 本批的帧视图：驻留 → 借用；落盘 → 读盘；psfmatch → 先逐帧模糊进
            // 批缓冲，再借缓冲（不物化整栈核/整栈模糊帧）。
            if let Some(ex) = pm_extra.as_ref() {
                for b in 0..nb {
                    let i = i0 + b;
                    let sigma = ex[i];
                    if sigma > 0.05 {
                        let src = frames.get(i);
                        dwt_rs::pws::gaussian_blur_xy_into(&src, sigma, &mut pm_buf[b]);
                    } else {
                        frames.load_into(i, &mut pm_buf[b].d)?;
                    }
                }
            }
            let views: Vec<FRef<'_>> = (i0..i1)
                .map(|i| match pm_extra.as_ref() {
                    Some(_) => FRef::B(&pm_buf[i - i0]),
                    None => frames.get(i),
                })
                .collect();
            match wstore.as_ref() {
                Some(ws) => {
                    for i in i0..i1 {
                        ws.load_into(i, &mut batch_w[i - i0].d)
                            .map_err(|e| format!("读权重缓存 {i} 失败: {e}"))?;
                    }
                }
                None => wctx.many_into(i0, nb, &rfield_img, tiles.as_deref(), &mut batch_w),
            }
            // Pass2 与叠加合并：排异只改权重，改完立刻进 drizzle。批内并行
            // —— 原版是 `wts.par_iter_mut()` 全栈并行，合并进批循环后若逐帧
            // 串行，48 帧 × 6.08 M 要多花 20 s。`ncov/nbad` 只读，
            // `canvas_pass2_one` 内部用 atomic 汇总计数，并发安全。
            if let Some((rule, ncov, nbad, dm, exp_n)) = rej_setup.as_ref() {
                // 逐帧独立 → 交给 rayon（它自己会喂满所有核；原先的
                // `thread::scope` 固定 4 路，与帧内按带的 rayon 叠加后会开
                // 48 个线程抢 6 个物理核，实测反而更慢）。
                let rule = rule;
                let ncov = ncov.as_slice();
                let nbad = nbad.as_slice();
                batch_w[..nb]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(idx, w)| {
                        let _ = dwt_rs::drzrej::canvas_pass2_one(
                            &views[idx],
                            w,
                            &sims[i0 + idx],
                            plan,
                            rule,
                            *dm,
                            ncov,
                            nbad,
                            *exp_n,
                        );
                    });
            }
            let places: Vec<drizzle::FramePlace<'_>> = (0..nb)
                .map(|b| {
                    let s = &sims[i0 + b];
                    drizzle::FramePlace {
                        img: &views[b],
                        ux: s.ux,
                        uy: s.uy,
                        theta: s.theta,
                        k: s.k,
                        w: &batch_w[b].d,
                        vsrc: None,
                        cfa: None,
                    }
                })
                .collect();
            drizzle::drizzle_add_many_sq(&mut acc, &mut sw_num, &mut sq_num, &places, pf_drop);
            progress(JobProgress {
                stage: "叠加".into(),
                current: selected.len() * 5 + i1,
                total: total + selected.len() * 2,
            });
            let _ = batch;
        }
        // Pass2 的排异率（与 `canvas_reject` 的返回值同义）。
        rej_rate = if rej_setup.is_some() {
            dwt_rs::drzrej::take_reject_rate()
        } else {
            0.0
        };
        clk.lap("累加");
    } else {
        // 非 drizzle 路径才消费 rej_z（Python pws.py:4834/4867）
        let fsig: Option<&[f32]> = if cfg.rej_z { Some(&frame_sigmas) } else { None };
        let mut wts_all: Vec<Img> = (0..nf)
            .map(|i| {
                wctx.one(
                    i,
                    &rfield_img,
                    tiles.as_deref().and_then(|t| t.get(i)).map(|v| v.as_slice()),
                )
            })
            .collect();
        let stacked = stack::stack_strip_mode(
            whole_stack(&mut whole, &frames),
            &mut wts_all,
            Some(&rfield_img),
            sky_level,
            cfg.rej_k,
            cfg.rej_gate,
            fsig,
            stack::RejMode::parse(&cfg.rej_mode),
        );
        acc.num = stacked.image.d.clone();
        acc.den = vec![1.0f32; stacked.image.d.len()];
        rej_rate = stacked.reject_rate;
        log(&format!("[叠加] 1× 网格，排异率 {:.2}%", rej_rate * 100.0));
    }

    // halo：累加画布比参考矩形大一圈，但**这里先不裁**——终校 warp 要在 halo 里
    // 取边界样本（`t≈-6px` 时最上面几行本来就落在框外，halo 里才有真数据）。
    // `out_img` 只用于星点检测/拟合（与参考同坐标），`big_img` 留作 warp 的源。
    let full_img = if cfg.drizzle || !cfg.aligned { acc.finish() } else { acc.finish() };
    let (mut out_img, big_img) = if halo > 0 {
        (full_img.crop(halo, halo, out_w, out_h), Some(full_img))
    } else {
        (full_img, None)
    };
    if halo > 0 {
        log(&format!("[画布] 输出 {out_w}×{out_h}（halo {halo}，已裁回）"));
    }

    // ---- 参考域终校 --------------------------------------------------------
    // `CanvasSpec::File` 只借了参考产品的**尺寸**；`.xdrz` 与逐帧星点都不表达
    // 「探针帧相对参考产品的整体尺度/朝向/原点」。这里在成品自己的星点上对参考
    // 产品拟合一次整体相似变换，把成品真正摆进参考栅格；拟合不通过就报错——
    // 绝不静默出图（旧的 `MAX_SHIFT=4px` 护栏会把几十 px 的系统性偏差直接跳过，
    // 出图时什么都不说，正是「第三次报对齐没做好」的来源）。
    let mut ref_align: Option<dwt_rs::refwarp::Affine> = None;
    if cfg.drizzle || !cfg.aligned {
        if let CanvasSpec::File(p) = canvas_spec(&cfg.frame) {
            let t0 = std::time::Instant::now();
            // 预估 halo 时已经建过参考星表，直接复用（省一次读盘 + 星点检测）。
            let (rc, rw0, rh0) = match ref_pre.take() {
                Some(v) => v,
                None => {
                    let (_meta, rimg) = dwt_rs::xisf::read_xisf(Path::new(&p))
                        .map_err(|e| format!("参考域：读不到参考产品 {p}：{e:?}"))?;
                    let rst = dwt_rs::detect::build_star_table(&rimg, 400, 26, 25.0);
                    (
                        dwt_rs::register::centroids(&rimg, &rst, 8),
                        rimg.w,
                        rimg.h,
                    )
                }
            };
            let ost = dwt_rs::detect::build_star_table(&out_img, 400, 26, 25.0);
            let oc = dwt_rs::register::centroids(&out_img, &ost, 8);
            if rc.len() < 12 || oc.len() < 12 {
                return Err(format!(
                    "参考域：星点不足（参考 {} 颗 / 成品 {} 颗），无法锚定参考产品",
                    rc.len(),
                    oc.len()
                ));
            }
            // `estimate*` 的约定是 (refc, movc) -> movc→refc，即成品→参考。
            let tri = dwt_rs::register::estimate_tri(&rc, &oc);
            let sim = match tri {
                Some(t) if t.rms <= 3.0 && t.n >= 12 => t,
                _ => {
                    let wide = dwt_rs::register::estimate(&rc, &oc, 0.75 * rw0.max(rh0) as f32);
                    match (tri, wide) {
                        (Some(t), Some(w)) => {
                            if t.rms <= w.rms {
                                t
                            } else {
                                w
                            }
                        }
                        (Some(t), None) => t,
                        (None, Some(w)) => w,
                        (None, None) => {
                            return Err(
                                "参考域：星点配准失败（成品与参考产品的星场对不上），拒绝出图"
                                    .to_string(),
                            )
                        }
                    }
                }
            };
            // 只允许「整体相似变换」这一层：尺度偏差超过 2% 说明前面的画布/配准
            // 已经算错了，重采样掩盖不了，直接报错。
            if (sim.k - 1.0).abs() > 0.02 {
                return Err(format!(
                    "参考域：成品相对参考产品的尺度偏差 {:.2}%（k={:.6}），超出 2% 的重采样护栏，拒绝出图",
                    (sim.k - 1.0).abs() * 100.0,
                    sim.k
                ));
            }
            // 采样用逆变换：`warp` 的约定是「输出格点 → 输入格点」。
            let inv = sim.inverse();
            let th = inv.theta.to_radians();
            let (ct, st) = (th.cos(), th.sin());
            let a = dwt_rs::refwarp::Affine {
                a: [
                    [
                        inv.k as f64 * ct as f64,
                        -(inv.k as f64) * st as f64,
                        inv.ux as f64,
                    ],
                    [
                        inv.k as f64 * st as f64,
                        inv.k as f64 * ct as f64,
                        inv.uy as f64,
                    ],
                ],
            };
            // halo>0：源是 halo 画布，采样坐标整体 +halo，warp 完只取参考矩形那块。
            let mut a_src = a;
            if halo > 0 {
                a_src.a[0][2] += halo as f64;
                a_src.a[1][2] += halo as f64;
            }
            out_img = match big_img.as_ref() {
                Some(b) => dwt_rs::refwarp::warp(b, &a_src, f32::NAN).crop(0, 0, out_w, out_h),
                None => dwt_rs::refwarp::warp(&out_img, &a, f32::NAN),
            };
            // 复测：重采样后再对一次，残差必须收敛到亚像素，否则报错。
            let det = nanless(&out_img, sky_level as f32);
            let wst = dwt_rs::detect::build_star_table(&det, 400, 26, 25.0);
            let wc = dwt_rs::register::centroids(&det, &wst, 8);
            let res = dwt_rs::register::estimate(&rc, &wc, 1.5);
            let (rk, rth, rx, ry, rrms, rn) = match res {
                Some(r) => (r.k, r.theta, r.ux, r.uy, r.rms, r.n),
                None => {
                    return Err("参考域：终校复测失败（重采样后星点对不上），拒绝出图".to_string())
                }
            };
            log(&format!(
                "[对齐] 终校 k={:.6} θ={:+.4}° t=({:+.2},{:+.2}) rms={:.3}px n={} 用时 {:.2}s",
                sim.k, sim.theta, sim.ux, sim.uy, sim.rms, sim.n, t0.elapsed().as_secs_f32()
            ));
            // halo 自检：用实测 sim 的四角位移核对 halo 是否真的够。不够就报错，
            // 绝不静默 clamp 成复制带（老 `warp` 会把越界采样夹到边缘行列）。
            if halo > 0 {
                let (mut amx, mut amy) = (0.0f32, 0.0f32);
                for (cx, cy) in [
                    (0.0f32, 0.0f32),
                    (out_w as f32, 0.0f32),
                    (0.0f32, out_h as f32),
                    (out_w as f32, out_h as f32),
                ] {
                    let sx = a.a[0][0] as f32 * cx + a.a[0][1] as f32 * cy + a.a[0][2] as f32;
                    let sy = a.a[1][0] as f32 * cx + a.a[1][1] as f32 * cy + a.a[1][2] as f32;
                    amx = amx.max((sx - cx).abs());
                    amy = amy.max((sy - cy).abs());
                }
                let need_act = amx.max(amy).ceil() as usize;
                if need_act > halo {
                    if need_act > 512 && !cfg.edge_halo_force {
                        return Err(format!(
                            "画布：终校实测位移需要 halo ≥ {need_act}px（> 512px 上限），当前 {halo}px（k={:.6} θ={:+.4}° t=({:+.2},{:+.2})）；请加大 halo 或换参考产品",
                            sim.k, sim.theta, sim.ux, sim.uy
                        ));
                    }
                    // 预测阶段不可靠时（星点假解）这里才拿到真实位移：不静默 clamp，
                    // 越界像素按 NaN 留空，并把需要的 halo 直接告诉用户。
                    log(&format!(
                        "[警告] 终校实测需要 halo ≥ {need_act}px，当前 {halo}px（k={:.6} θ={:+.4}° t=({:+.2},{:+.2})）：越界像素按 NaN 留空，建议把 halo 设为 {need_act}",
                        sim.k, sim.theta, sim.ux, sim.uy
                    ));
                } else {
                    log(&format!(
                        "[画布] halo {halo} 覆盖终校实测位移（需要 {need_act}px）"
                    ));
                }
            }
            let (rmed, rp90, rn1) = residual_stats(&rc, &wc, &res.unwrap());
            // 中位残差阈值必须随栈深变：星点重心精度 ∝ 星点信噪比，而信噪比随
            // 叠加帧数按 √n 涨，少帧栈的中位残差天然更大。同一份数据的实测三点：
            //   8 帧 0.685px / 20 帧 0.303px / 386 帧 0.389px。
            // 以 8 帧点乘 1.31 倍余量（0.685×1.31≈0.90）定 n=8 的阈值，再按 1/√n
            // 下降；n≥20 时已低于 0.6px 地板，而深栈实测 0.389px 说明地板 0.6 仍有余量。
            //   thr_med = max(0.6, 0.9·√(8/n)) = max(0.6, 2.546/√n)
            // 真实错位（残差几十像素）照样拦得住，浅栈的重心噪声不会误杀正常成品。
            let stack_n = nf.max(1) as f32;
            let med_thr = (0.6f32).max(0.9 * (8.0 / stack_n).sqrt());
            log(&format!(
                "[对齐] 复测 k={:.6} θ={:+.4}° t=({:+.2},{:+.2}) rms={:.3}px 中位 {:.3}px（阈值 {:.3}px = max(0.6, 0.9·√(8/{}))）p90 {:.3}px n={}/{}",
                rk, rth, rx, ry, rrms, rmed, med_thr, nf, rp90, rn1, rn
            ));
            // 联合判据：几何（k、t）与残差分开看。
            //   · 几何硬门禁：|k−1|>2e-3 或 |t|>1.5px ⇒ 画布/配准真的算错了，拒；
            //   · 亚像素几何（|k−1|≤5e-3 且 |t|≤1.0px）内残差超标 ⇒ 只是重心噪声，
            //     降级为警告并放行（这就是 43 帧 S 通道 k=1.000024、t=0.25px 却被
            //     0.670px 中位残差拒掉的场景）；
            //   · 残差超标且几何不在亚像素门内 ⇒ 两者都不达标，拒。
            let dk = (rk - 1.0).abs();
            let geom_bad = dk > 2e-3 || rx.abs() > 1.5 || ry.abs() > 1.5;
            let geom_ok = dk <= 5e-3 && rx.abs() <= 1.0 && ry.abs() <= 1.0;
            let resid_bad = rmed > med_thr || rp90 > 1.5;
            if geom_bad {
                return Err(format!(
                    "参考域：终校未通过（几何没对上：k={rk:.6} 偏 {dk:.2e}，t=({rx:+.2},{ry:+.2})；中位残差 {rmed:.3}px（阈值 {med_thr:.3}）、p90 {rp90:.3}px），拒绝出图"
                ));
            }
            if resid_bad {
                if geom_ok {
                    log(&format!(
                        "[对齐] 残差偏大但几何已对齐（已放行）：中位 {rmed:.3}px（阈值 {med_thr:.3}）/ p90 {rp90:.3}px；k={rk:.6}（偏 {dk:.2e}）、t=({rx:+.2},{ry:+.2}) 均在亚像素门内"
                    ));
                } else {
                    return Err(format!(
                        "参考域：终校未通过（残差偏大且几何未达亚像素：k={rk:.6} 偏 {dk:.2e}，t=({rx:+.2},{ry:+.2})；中位残差 {rmed:.3}px>{med_thr:.3}px 或 p90 {rp90:.3}px>1.5），拒绝出图"
                    ));
                }
            }
            ref_align = Some(a);
        }
    }
    let exp_factor = median_f64(&exps).max(1.0) as f32 / EXPTIME_REF;
    for v in &mut out_img.d {
        if v.is_finite() {
            *v *= exp_factor;
        }
    }

    // Effective sample count: `N_eff = (Σw)² / Σw²`, both moments accumulated
    // once per (frame, output pixel) — so equal weights give exactly `cov`.
    let n_big = plan.w * plan.h;
    let mut neff = vec![0.0f32; if cfg.drizzle || !cfg.aligned { sw_num.len() } else { n_big }];
    if neff.len() != n_big {
        neff = vec![0.0f32; n_big];
    }
    if cfg.drizzle || !cfg.aligned {
        for p in 0..neff.len() {
            let w = sw_num[p];
            let w2 = sq_num[p];
            neff[p] = if w2 > 1e-12 { w * w / w2 } else { 0.0 };
        }
    } else {
        // stack_strip path is not currently used (all non-identity plans go
        // through drizzle_acc), kept for the 1×/aligned fast path.
        neff.fill(nf as f32);
    }

    // ---- coverage (`ncov`) ------------------------------------------------
    // The drizzle path accumulates it per output pixel; the 1× path does not,
    // so count the finite frames there (Python always writes `_ncov.npy`).
    let mut cov: Vec<f32> = acc.cov.clone();
    if cov.len() != n_big || cov.iter().all(|v| *v <= 0.0) {
        cov = image::coverage_count(whole_stack(&mut whole, &frames), plan.w, plan.h);
    }
    if cov.len() != n_big {
        cov = vec![nf as f32; n_big];
    }

    // 终校重采样过的成品，配套的 neff / cov 必须跟着同一套采样走，否则
    // `_ncov.npy` / 覆盖率裁边与成品错位（诊断量会骗人）。
    // halo>0 时：源是 halo 画布，采样坐标整体平移 +halo，warp 完之后只取
    // `out_w×out_h`（= 参考矩形）——边界样本因此来自 halo 里的真数据，而不是
    // clamp 出来的复制带，也不会因为「框外没数据」留一圈 NaN。
    let mut a_src = dwt_rs::refwarp::Affine { a: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] };
    let (src_w, src_h) = match big_img.as_ref() {
        Some(b) => {
            a_src = *ref_align.as_ref().unwrap_or(&a_src);
            a_src.a[0][2] += halo as f64;
            a_src.a[1][2] += halo as f64;
            (b.w, b.h)
        }
        None => {
            a_src = *ref_align.as_ref().unwrap_or(&a_src);
            (plan.w, plan.h)
        }
    };
    if let Some(a) = ref_align.as_ref() {
        let (w, h) = (plan.w, plan.h);
        let nw = dwt_rs::refwarp::warp(&dwt_rs::image::Img { w, h, d: neff.clone() }, &a_src, 0.0);
        let cw_ = dwt_rs::refwarp::warp(&dwt_rs::image::Img { w, h, d: cov.clone() }, &a_src, 0.0);
        neff = nw.d;
        cov = cw_.d;
        if halo > 0 {
            let cut = |src: &[f32], stride: usize| -> Vec<f32> {
                let mut dst = Vec::with_capacity(out_w * out_h);
                for y in 0..out_h {
                    dst.extend_from_slice(&src[y * stride..y * stride + out_w]);
                }
                dst
            };
            neff = cut(&neff, plan.w);
            cov = cut(&cov, plan.w);
            let _ = a;
        }
    }

    // ---- 边缘修复（终校 warp 的越界采样）-----------------------------------
    // `refwarp::warp` 把出界采样 clamp 到 `0` / `w-1`：平移 `t=(tx,ty)` 有几像素，
    // 就有几整行/整列被复制成同一行/同一列；再叠上旋转（`sy` 随 `x` 缓变），边缘
    // 出现 20–40 px 宽、细密条纹、星点被拉成短线的「梳状带」——成品上看到的就是
    // 这个，不是覆盖不足（NaN 一直是 0）。这里把越界像素置 NaN（不伪造数据），
    // 再按覆盖阈值收掉「不足覆盖」的外圈；`edge_trim` 决定裁掉还是只置 NaN。
    let mut trim = (0usize, 0usize, 0usize, 0usize);
    if let Some(a) = ref_align.as_ref() {
        if cfg.edge_fix {
            let (w, h) = (out_img.w, out_img.h);
            let geo = dwt_rs::refwarp::mask_outside_dims(&mut out_img, &a_src, src_w, src_h);
            let mut ni = dwt_rs::image::Img { w, h, d: std::mem::take(&mut neff) };
            dwt_rs::refwarp::mask_outside_dims(&mut ni, &a_src, src_w, src_h);
            neff = ni.d;
            let mut ci = dwt_rs::image::Img { w, h, d: std::mem::take(&mut cov) };
            dwt_rs::refwarp::mask_outside_dims(&mut ci, &a_src, src_w, src_h);
            cov = ci.d;
            log(&format!(
                "[边] 终校越界采样 上{}/下{}/左{}/右{} px 已置 NaN（不再 clamp 成复制带）",
                geo.0, geo.1, geo.2, geo.3
            ));
            // 覆盖阈值：逐行/逐列均值低于 `edge_cover × median(ncov)` 的整条收掉。
            // 用行/列均值而不是单点分位：单点会被个别块的相位针孔拉低，
            // 行/列均值反映的是「这一条到底有没有数据」。
            let ratio = if cfg.edge_cover > 0.0 && cfg.edge_cover < 1.0 { cfg.edge_cover } else { 0.95 };
            let mut samp: Vec<f32> = cov.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
            if !samp.is_empty() {
                samp.sort_by(f32::total_cmp);
                let med = samp[samp.len() / 2];
                let thr = ratio * med;
                let row_mean: Vec<f32> = (0..h)
                    .map(|y| {
                        let row = &cov[y * w..(y + 1) * w];
                        let mut s = 0.0f64;
                        let mut n = 0usize;
                        for v in row {
                            if v.is_finite() {
                                s += f64::from(*v);
                                n += 1;
                            }
                        }
                        if n == 0 { 0.0 } else { (s / n as f64) as f32 }
                    })
                    .collect();
                let col_mean: Vec<f32> = (0..w)
                    .map(|x| {
                        let mut s = 0.0f64;
                        let mut n = 0usize;
                        for y in 0..h {
                            let v = cov[y * w + x];
                            if v.is_finite() {
                                s += f64::from(v);
                                n += 1;
                            }
                        }
                        if n == 0 { 0.0 } else { (s / n as f64) as f32 }
                    })
                    .collect();
                let lim_y = h / 4;
                let lim_x = w / 4;
                let mut t = 0usize;
                while t < lim_y && row_mean[t] < thr {
                    t += 1;
                }
                let mut b = 0usize;
                while b < lim_y && row_mean[h - 1 - b] < thr {
                    b += 1;
                }
                let mut l = 0usize;
                while l < lim_x && col_mean[l] < thr {
                    l += 1;
                }
                let mut r = 0usize;
                while r < lim_x && col_mean[w - 1 - r] < thr {
                    r += 1;
                }
                log(&format!(
                    "[裁边] 内缩 上{t}/下{b}/左{l}/右{r} px（覆盖 <{:.0}%）",
                    ratio * 100.0
                ));
                trim = (t, b, l, r);
                // 只有显式 `edge_trim` 才真把「覆盖不足」的外圈置 NaN：覆盖率低
                // 不等于像素坏了（drizzle 本来就按覆盖率加权），而在成品上挖一圈
                // 几百 px 的 NaN 边框只会换来新的丑。诊断量照常打印。
                if cfg.edge_trim && trim != (0, 0, 0, 0) {
                    let (t, b, l, r) = trim;
                    for y in 0..h {
                        let bad = y < t || y >= h - b;
                        let row = &mut out_img.d[y * w..(y + 1) * w];
                        if bad {
                            row.fill(f32::NAN);
                        } else {
                            for x in 0..l.min(w) {
                                row[x] = f32::NAN;
                            }
                            for x in (w.saturating_sub(r))..w {
                                row[x] = f32::NAN;
                            }
                        }
                    }
                }
            }
        }
    }
    if cfg.edge_trim && trim != (0, 0, 0, 0) {
        let (t, b, l, r) = trim;
        let (w, h) = (out_img.w, out_img.h);
        let (nw, nh) = (w - l - r, h - t - b);
        if nw >= 64 && nh >= 64 {
            out_img = out_img.crop(l, t, nw, nh);
            let cut = |src: &Vec<f32>| -> Vec<f32> {
                let mut dst = Vec::with_capacity(nw * nh);
                for y in t..(t + nh) {
                    dst.extend_from_slice(&src[y * w + l..y * w + l + nw]);
                }
                dst
            };
            neff = cut(&neff);
            cov = cut(&cov);
            log(&format!(
                "[边] 裁掉不足覆盖外圈：{w}×{h} → {nw}×{nh}（上{t}/下{b}/左{l}/右{r}）；`edge_trim=false` 可只置 NaN 保留原尺寸"
            ));
        }
    }

    // ---- auto crop (Python `cropcover.crop_box`) --------------------------
    // The main product stays full frame; the crop is its own product, exactly
    // like `save_linear_xisf` + `{stem}_autocrop.*` in `core/pws.py`.
    let mut crop: Option<(usize, usize, usize, usize)> = None;
    if cfg.crop_cover > 0.0 && cfg.crop_cover < 1.0 {
        // 2× 及以上：先按倍率抹平覆盖场（详见 `cropcover::crop_box_scaled`），
        // 否则 drizzle 落点相位的随机针孔会把块投票打成一条横带。
        crop = cropcover::crop_box_scaled(
            &cov,
            out_img.w,
            out_img.h,
            cfg.crop_cover as f64,
            3.0,
            out_scale as f64,
        )
        .filter(|b| b.1 - b.0 >= 32 && b.3 - b.2 >= 32);
    }

    clk.lap("裁剪");

    // 停止按钮：裁剪之后再拦一次——此前的取消都不会留下任何产物文件。
    check_cancel(cancel)?;
    progress(JobProgress { stage: "写出".into(), current: 0, total: 1 });

    let stem = output_stem(&cfg.tag, &pick);
    let image_path = out_dir.join(format!("{stem}.xisf"));

    // ---- product header: frame keywords + PWS properties ------------------
    let neff_ok: Vec<f32> = neff.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    // 一行把 N_eff / 覆盖数摆在同一行：N_eff 的定义是 `(Σw)²/Σw²`，权重全等时
    // 它必然等于覆盖帧数，所以这两列一并打印就能一眼看出「是权重集中还是算错」。
    if !neff_ok.is_empty() {
        let step = (neff_ok.len() / 200_000).max(1);
        let mut samp: Vec<f32> = neff_ok.iter().step_by(step).copied().collect();
        samp.sort_by(f32::total_cmp);
        let q = |f: f64| samp[((samp.len() - 1) as f64 * f) as usize];
        let mut csamp: Vec<f32> = cov.iter().copied().filter(|v| *v > 0.0).step_by(step).collect();
        csamp.sort_by(f32::total_cmp);
        let cq = |f: f64| if csamp.is_empty() { 0.0 } else { csamp[((csamp.len() - 1) as f64 * f) as usize] };
        log(&format!(
            "[N_eff] (Σw)²/Σw² → p10 {:.1} / p50 {:.1} / p90 {:.1} / max {:.1}；覆盖帧数 p50 {:.0} / max {:.0}（{} 帧）",
            q(0.10),
            q(0.50),
            q(0.90),
            samp[samp.len() - 1],
            cq(0.50),
            csamp.last().copied().unwrap_or(0.0),
            nf,
        ));
    }
    let fwhm_out = {
        // `stars` live in input-frame coordinates; the product is on the canvas
        // grid (plan.s ×), so detect the probes in the product itself — that is
        // what the CLI does (`crates/dwt-rs/src/main.rs`:2951-2958) and why the
        // old number (8.25 px) was not comparable to the CLI's 5.92 px.
        let det = nanless(&out_img, sky_level as f32);
        let probe = detect::build_star_table(&det, 80, 26, 25.0);
        let v = if probe.is_empty() {
            f32::NAN
        } else {
            detect::measure_fwhm_search(&out_img, &probe, 16, 0)
        };
        if v.is_finite() && v > 0.0 {
            Some(v as f64)
        } else {
            None
        }
    };
    let diag = PwsDiag {
        a: Some(cfg.a as f64),
        b: Some(cfg.b as f64),
        rej_k: Some(cfg.rej_k as f64),
        rej_gate: Some(1.0 / 3.0),
        scale_out: Some(exp_factor as f64),
        rej_rate: if rej_rate.is_finite() { Some(rej_rate as f64) } else { None },
        star_count: Some(stars.len() as i64),
        fwhm_frame_median: Some(dwt_rs::image::median_of(&fwhms) as f64),
        fwhm_output: fwhm_out,
        neff_median: if neff_ok.is_empty() { None } else { Some(dwt_rs::image::median_of(&neff_ok) as f64) },
        // Python: sig_out = sig * scale_out -- reported in product units.
        sigma_frame_median: Some(dwt_rs::image::median_of(&frame_sigmas) as f64 * exp_factor as f64),
        sigma_sky: image::sky_sigma(&out_img),
    };
    let mut keywords = xisf::aggregate_fits_keywords(&metas, &exps);
    keywords.retain(|k| !matches!(k.name.as_str(), "TOTALEXP" | "NCOMBINE" | "STACKMODE"));
    let mut properties = xisf::aggregate_properties(&metas);
    properties.extend(xisf::pws_properties(&diag));
    let meta = OutMeta {
        total_exp: exps.iter().sum::<f64>(),
        ncombine: nf as u32,
        stack_mode: format!("PWS A={} B={} rej_k={}", cfg.a, cfg.b, cfg.rej_k),
        keywords: keywords.clone(),
        properties,
    };
    xisf::write_xisf(&image_path, &out_img, &meta).map_err(|e| format!("写 XISF 失败: {e}"))?;
    log(&format!(
        "[输出] {}  {}×{}  σ_psf={:.2} 排异率={:.2}% 用时 {:.1}s",
        image_path.display(), out_img.w, out_img.h, rinfo.sigma_psf, rej_rate * 100.0,
        t0.elapsed().as_secs_f32()
    ));

    clk.lap("写出:主图");

    // ---- 原生尺寸副本（Python `native_1x`, pws.py:5487；CLI 同段）---------
    // 故意丢掉 drizzle 的增益：对成品做 fx×fx 块平均，得到与输入采样率可直接
    // 比较的 1× 版本。drizzle 关或倍率 1 时什么都不写。
    if cfg.native_1x {
        let fx = if cfg.drizzle { cfg.drizzle_scale.round().max(1.0) as usize } else { 1 };
        if fx > 1 {
            let b = dwt_rs::feat::block_mean(&out_img, fx);
            let bmeta = OutMeta {
                total_exp: exps.iter().sum::<f64>(),
                ncombine: nf as u32,
                stack_mode: format!("PWS A={} B={} 1x", cfg.a, cfg.b),
                keywords: keywords.clone(),
                properties: xisf::aggregate_properties(&metas),
            };
            let one = out_dir.join(format!("{stem}_1x.xisf"));
            xisf::write_xisf(&one, &b, &bmeta)
                .map_err(|e| format!("写 1x XISF 失败: {e}"))?;
            log(&format!(
                "[输出] 原生尺寸副本 {}  {}×{}（由 {fx}×{fx} 块平均）",
                one.display(),
                b.w,
                b.h
            ));
            if neff.len() == out_img.d.len() {
                let nb = dwt_rs::feat::block_mean(
                    &Img { w: out_img.w, h: out_img.h, d: neff.clone() },
                    fx,
                );
                xisf::write_npy_f32(&out_dir.join(format!("{stem}_1x_neff.npy")), &nb.d, nb.h, nb.w)
                    .map_err(|e| format!("写 1x N_eff 失败: {e}"))?;
            }
            if rfield_img.d.len() == out_img.d.len() {
                let rb = dwt_rs::feat::block_mean(&rfield_img, fx);
                xisf::write_npy_f32(&out_dir.join(format!("{stem}_1x_R.npy")), &rb.d, rb.h, rb.w)
                    .map_err(|e| format!("写 1x R 场失败: {e}"))?;
            }
        } else {
            log("[输出] 另存原尺寸：当前就是 1×，无需再缩");
        }
    }

    // ---- 参考像匹配（`--match`，Python matchref.apply）---------------------
    if !cfg.match_path.trim().is_empty() {
        let rp = Path::new(cfg.match_path.trim());
        match xisf::read_xisf(rp) {
            Ok((_rm, reff)) => match dwt_rs::feat::match_to_ref(&out_img, &reff) {
                Ok((mo, msim)) => {
                    let mut mo = mo;
                    if cfg.match_scale {
                        // 与 WBPP master 同量级：把本幅天光按参考的 sky 标定。
                        let s1 = image::median_of(&sample_stride(&mo, 4));
                        let s0 = image::median_of(&sample_stride(&reff, 4));
                        if s1.abs() > 1e-9 && s0 > 0.0 {
                            let g = s0 / s1;
                            for v in &mut mo.d {
                                if v.is_finite() {
                                    *v *= g;
                                }
                            }
                            log(&format!(
                                "[裁切] 匹配缩放 ×{g:.4}（本幅天光 {s1:.4e} → 参考 {s0:.4e}）"
                            ));
                        }
                    }
                    let mp = out_dir.join(format!("{stem}_match.xisf"));
                    let mmeta = OutMeta {
                        total_exp: exps.iter().sum::<f64>(),
                        ncombine: nf as u32,
                        stack_mode: format!("PWS A={} B={} match", cfg.a, cfg.b),
                        keywords: keywords.clone(),
                        properties: xisf::aggregate_properties(&metas),
                    };
                    match xisf::write_xisf(&mp, &mo, &mmeta) {
                        Ok(()) => log(&format!(
                            "[裁切] 匹配参考 {}  {}×{}  尺度 {:.4} 旋转 {:+.3}°  覆盖 {}",
                            mp.display(),
                            mo.w,
                            mo.h,
                            msim.k,
                            msim.theta,
                            msim.n
                        )),
                        Err(e) => log(&format!("[裁切] 写匹配图失败：{e}")),
                    }
                }
                Err(e) => log(&format!("[裁切] 失败：{e}")),
            },
            Err(e) => log(&format!("[裁切] 失败：读参考图 {}：{e}", rp.display())),
        }
    }

    // ---- companion maps: Python writes the 4×4 block means every run ------
    let r_q4 = cropcover::q4_mean(&rfield_img.d, rfield_img.h, rfield_img.w);
    let neff_q4 = cropcover::q4_mean(&neff, out_img.h, out_img.w);
    let cov_q4 = cropcover::q4_mean(&cov, out_img.h, out_img.w);
    let r_path = out_dir.join(format!("{stem}_R_q4.npy"));
    let neff_path = out_dir.join(format!("{stem}_neff_q4.npy"));
    let ncov_path = out_dir.join(format!("{stem}_ncov.npy"));
    let ncov_q4_path = out_dir.join(format!("{stem}_ncov_q4.npy"));
    let weights_path = out_dir.join(format!("{stem}_weights.txt"));
    xisf::write_npy_f32(&r_path, &r_q4.0, r_q4.1, r_q4.2)
        .map_err(|e| format!("写 R 场失败: {e}"))?;
    xisf::write_npy_f32(&neff_path, &neff_q4.0, neff_q4.1, neff_q4.2)
        .map_err(|e| format!("写 N_eff 失败: {e}"))?;
    xisf::write_npy_f32(&ncov_path, &cov, out_img.h, out_img.w)
        .map_err(|e| format!("写覆盖计数失败: {e}"))?;
    xisf::write_npy_f32(&ncov_q4_path, &cov_q4.0, cov_q4.1, cov_q4.2)
        .map_err(|e| format!("写 1/4 覆盖计数失败: {e}"))?;
    let mut table = String::from("# idx fwhm_px C_sharp sigma S_snr\n");
    for i in 0..nf {
        table.push_str(&format!(
            "{} {} {} {} {}\n",
            i,
            xisf::py_g6(fwhms[i] as f64),
            xisf::py_g6(c[i] as f64),
            xisf::py_g6(frame_sigmas[i] as f64 * exp_factor as f64),
            xisf::py_g6(s[i] as f64)
        ));
    }
    fs::write(&weights_path, table).map_err(|e| format!("写权重表失败: {e}"))?;

    // ---- the cropped product ---------------------------------------------
    if let Some((y0, y1, x0, x1)) = crop {
        let (bw, bh) = (x1 - x0, y1 - y0);
        let sub = out_img.crop(x0, y0, bw, bh);
        let mut cprops = xisf::aggregate_properties(&metas);
        cprops.extend(xisf::pws_properties(&diag.autocrop_subset()));
        let cmeta = OutMeta {
            total_exp: exps.iter().sum::<f64>(),
            ncombine: nf as u32,
            stack_mode: format!("PWS A={} B={} crop={}", cfg.a, cfg.b, cfg.crop_cover),
            keywords: keywords.clone(),
            properties: cprops,
        };
        let cpath = out_dir.join(format!("{stem}_autocrop.xisf"));
        xisf::write_xisf(&cpath, &sub, &cmeta).map_err(|e| format!("写裁边 XISF 失败: {e}"))?;
        // The R support field lives on the frame/accumulation grid (cw×ch) while
        // the crop box is in canvas coordinates (plan.w×plan.h).  Indexing the
        // frame-grid map with the canvas width runs off the end of the slice
        // (panic: "range start index out of range"), so scale the rectangle onto
        // the R field's own grid when the two disagree.
        let (ry0, ry1, rx0, rx1) =
            if rfield_img.w == out_img.w && rfield_img.h == out_img.h {
                (y0, y1, x0, x1)
            } else {
                let sx = rfield_img.w as f64 / out_img.w.max(1) as f64;
                let sy = rfield_img.h as f64 / out_img.h.max(1) as f64;
                let cy = |v: usize, n: usize, k: f64, up: bool| -> usize {
                    let t = v as f64 * k;
                    let r = if up { t.ceil() } else { t.floor() };
                    (r.max(0.0) as usize).min(n)
                };
                (
                    cy(y0, rfield_img.h, sy, false),
                    cy(y1, rfield_img.h, sy, true),
                    cy(x0, rfield_img.w, sx, false),
                    cy(x1, rfield_img.w, sx, true),
                )
            };
        let (ry1, rx1) = (ry1.max(ry0 + 1), rx1.max(rx0 + 1));
        let (rv, rh, rw) = cropcover::crop_map(&rfield_img.d, rfield_img.w, ry0, ry1, rx0, rx1);
        let (nv, nh, nw) = cropcover::crop_map(&neff, out_img.w, y0, y1, x0, x1);
        let cr_path = out_dir.join(format!("{stem}_autocrop_R.npy"));
        let cn_path = out_dir.join(format!("{stem}_autocrop_neff.npy"));
        xisf::write_npy_f32(&cr_path, &rv, rh, rw)
            .map_err(|e| format!("写裁边 R 失败: {e}"))?;
        xisf::write_npy_f32(&cn_path, &nv, nh, nw)
            .map_err(|e| format!("写裁边 N_eff 失败: {e}"))?;
        log(&format!(
            "[输出] {}  {}×{}（裁边 x={x0} y={y0}）",
            cpath.display(),
            bw,
            bh
        ));
    }
    log(&format!("[输出] {}", r_path.display()));
    log(&format!("[输出] {}", neff_path.display()));
    log(&format!("[输出] {}", ncov_path.display()));
    log(&format!("[输出] {}", weights_path.display()));
    clk.lap("写出:图件");
    clk.report(&log);

    Ok(JobResult {
        image_path: image_path.to_string_lossy().into_owned(),
        r_path: Some(r_path.to_string_lossy().into_owned()),
        neff_path: Some(neff_path.to_string_lossy().into_owned()),
        weights_path: Some(weights_path.to_string_lossy().into_owned()),
        frames: nf,
        width: out_img.w,
        height: out_img.h,
        reject_rate: rej_rate,
        elapsed_secs: t0.elapsed().as_secs_f32(),
        halo,
    })
}

// 递归调用必须走 dyn 入口：直接 `run_job_with_progress(&sub, |s| log(s), …)`
// 会让每组 A 生成一层新的闭包类型，rustc 在单态化时无限展开（实测 LTO 下
//直接 STATUS_STACK_BUFFER_OVERRUN）。这里把回调钉成 trait object，递归就只剩
// 同一个实例，编译期收敛。
fn run_job_dyn(
    cfg: &JobConfig,
    log: &(dyn Fn(&str) + Sync),
    progress: &(dyn Fn(JobProgress) + Sync),
    cancel: &AtomicBool,
) -> Result<JobResult, String> {
    run_job_with_progress(cfg, |s: &str| log(s), |p: JobProgress| progress(p), cancel)
}

/// 多通道批跑里单个通道的结果。
#[derive(Debug, Clone)]
pub struct JobSetEntry {
    pub pick: String,
    pub result: Result<JobResult, String>,
}

/// 一次多通道批跑的汇总。
///
/// `entries` 按请求顺序排列；某通道失败只会记进自己的条目，后续通道照常执行。
/// `skipped` 是用户点「停止」后没有启动的通道数。
#[derive(Debug, Clone, Default)]
pub struct JobSetReport {
    pub entries: Vec<JobSetEntry>,
    pub skipped: usize,
}

impl JobSetReport {
    pub fn succeeded(&self) -> usize {
        self.entries.iter().filter(|e| e.result.is_ok()).count()
    }

    pub fn failed(&self) -> usize {
        self.entries.iter().filter(|e| e.result.is_err()).count()
    }

    /// 第一个成功通道的成品路径（GUI 的「叠加评价 / 权重场」入口用）。
    pub fn first_ok(&self) -> Option<&JobResult> {
        self.entries.iter().find_map(|e| e.result.as_ref().ok())
    }

    /// 最后一个成功通道的成品路径（GUI 显示「产物在」与成品尺寸用）。
    pub fn last_ok(&self) -> Option<&JobResult> {
        self.entries.iter().rev().find_map(|e| e.result.as_ref().ok())
    }
}

/// 顺序跑完一组通道，每个通道一套产物（`PWS_<tag>_<通道>.xisf`）。
///
/// 这是 GUI「多选通道」的唯一执行入口：旧版 `start_run` 只取
/// `selected.iter().next()`，其余勾选直接丢弃（日志里那句「本次先叠 X」），
/// 于是多通道永远只出第一个通道的图。这里一个通道一次 `run_job`，
/// 任一通道失败（门禁拒绝、缺帧……）只记日志并继续，最后统一汇总
/// 「成功 N / 失败 M（原因）」。
///
/// `picks` 里可以带逗号/分号/空格分隔的多通道（如 `"H,O,S"`），重复项按
/// 大小写不敏感去重；空列表退回 `cfg.pick` 的单通道行为。
pub fn run_job_set(
    cfg: &JobConfig,
    picks: &[String],
    log: impl Fn(&str) + Sync,
    progress: impl Fn(JobProgress) + Sync,
    cancel: &AtomicBool,
) -> JobSetReport {
    let mut wanted: Vec<String> = Vec::new();
    for raw in picks {
        for part in raw.split([',', ';', ' ', '\t', '\n']) {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if !wanted.iter().any(|q| q.eq_ignore_ascii_case(p)) {
                wanted.push(p.to_string());
            }
        }
    }
    if wanted.is_empty() {
        wanted.push(cfg.pick.trim().to_string());
    }
    let total = wanted.len();
    log(&format!(
        "[批次] 排队 {total} 个通道：{}（顺序执行；单通道失败不中断后续通道）",
        wanted
            .iter()
            .map(|p| if p.is_empty() { "<自动>".to_string() } else { p.clone() })
            .collect::<Vec<_>>()
            .join(" ")
    ));
    let mut report = JobSetReport { entries: Vec::with_capacity(total), skipped: 0 };
    for (i, pick) in wanted.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            report.skipped = total - i;
            log(&format!("[批次] 已停止：剩余 {} 个通道未启动", report.skipped));
            break;
        }
        log(&format!(
            "[批次] ===== 通道 {}（{}/{total}）开始 =====",
            if pick.is_empty() { "<自动>" } else { pick.as_str() },
            i + 1
        ));
        let mut sub = cfg.clone();
        sub.pick = pick.clone();
        let r = run_job_dyn(&sub, &log, &progress, cancel);
        match &r {
            Ok(res) => log(&format!(
                "[批次] 通道 {} 完成：{}  {}×{}  用时 {:.1}s",
                if pick.is_empty() { "<自动>" } else { pick.as_str() },
                res.image_path,
                res.width,
                res.height,
                res.elapsed_secs
            )),
            Err(e) => log(&format!(
                "[批次] 通道 {} 失败：{e}（不中断，继续后续通道）",
                if pick.is_empty() { "<自动>" } else { pick.as_str() }
            )),
        }
        let cancelled = r.as_ref().err().is_some_and(|e| e.contains("取消"));
        report.entries.push(JobSetEntry { pick: pick.clone(), result: r });
        if cancelled {
            report.skipped = total - i - 1;
            log(&format!("[批次] 已停止：剩余 {} 个通道未启动", report.skipped));
            break;
        }
    }

    let ok = report.succeeded();
    let bad = report.failed();
    let reasons = report
        .entries
        .iter()
        .filter_map(|e| {
            e.result
                .as_ref()
                .err()
                .map(|m| format!("{}: {m}", if e.pick.is_empty() { "<自动>" } else { e.pick.as_str() }))
        })
        .collect::<Vec<_>>();
    let mut line = format!("[批次] 汇总：成功 {ok} / 失败 {bad}");
    if report.skipped > 0 {
        line.push_str(&format!(" / 未跑 {}", report.skipped));
    }
    if reasons.is_empty() {
        line.push_str("（全部通道出图）");
    } else {
        line.push_str(&format!("（原因：{}）", reasons.join("；")));
    }
    log(&line);
    report
}

/// 调参（Python `--tune` / `tune_a`；GUI 的「调参帧数 / 调参 A 候选 / 调参进程」）。
///
/// 对每个 A 候选递归跑一次完整叠加（只换 A），读回产品量 FWHM 与噪声，按 FWHM
/// 最小选优。子跑显式关掉配准缓存与 .xdrz/参考匹配：同一份配准结果被不同 A 复用
/// 会把「配准的差别」当成「A 的差别」，调参就白做了。
fn run_tune_grid(
    cfg: &JobConfig,
    files: &[PathBuf],
    log: &(impl Fn(&str) + Sync),
    progress: &(impl Fn(JobProgress) + Sync),
    cancel: &AtomicBool,
    t0: Instant,
) -> Result<JobResult, String> {
    let mut cands: Vec<f64> = dwt_rs::feat::parse_grid(&cfg.tune_a)
        .into_iter()
        .filter(|v| *v > 0.0)
        .collect();
    cands.truncate(4);
    if cands.is_empty() {
        cands.push(cfg.a as f64);
    }
    let picked = dwt_rs::feat::sample_paths(files, cfg.tune.max(1));
    log(&format!(
        "[调参] 从 {} 帧里抽 {} 帧，A 候选 {}，{} 路",
        files.len(),
        picked.len(),
        cands
            .iter()
            .map(|v| format!("{v}"))
            .collect::<Vec<_>>()
            .join(","),
        cfg.tune_jobs.clamp(1, 4).min(cands.len())
    ));

    // 帧只暂存一次（硬链接，失败退回复制），各组子跑共用，避免每组重读源文件。
    let stage = std::env::temp_dir().join(format!("dwt_gui_tune_{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).map_err(|e| format!("创建调参临时目录失败: {e}"))?;
    for f in &picked {
        let dst = stage.join(f.file_name().unwrap_or_default());
        if fs::hard_link(f, &dst).is_err() && fs::copy(f, &dst).is_err() {
            return Err(format!("暂存帧 {} 失败", f.display()));
        }
    }
    let out_root = PathBuf::from(&cfg.out).join("_tune");
    fs::create_dir_all(&out_root).map_err(|e| format!("创建调参输出目录失败: {e}"))?;

    let n_workers = cfg.tune_jobs.clamp(1, 4).min(cands.len()).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<(usize, Result<JobResult, String>)>> =
        std::sync::Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= cands.len() || cancel.load(Ordering::SeqCst) {
                        break;
                    }
                    let a = cands[i];
                    let mut sub = cfg.clone();
                    sub.photos = stage.to_string_lossy().into_owned();
                    sub.out = out_root.join(format!("a{}", a as i64)).to_string_lossy().into_owned();
                    sub.limit = 0;
                    sub.tune = 0;
                    sub.tune_a = String::new();
                    sub.a = a as f32;
                    sub.tag = format!("tune_a{}", a as i64);
                    sub.crop = 1200; // 调参只看相对质量，裁 1200px 够且快
                    // 关掉一切会跨 A 复用的状态。
                    sub.cache = false;
                    sub.cache_dir = String::new();
                    sub.frames_dir = String::new();
                    sub.keep_frames = false;
                    sub.xdrz = String::new();
                    sub.match_path = String::new();
                    sub.native_1x = false;
                    log(&format!("[调参] A={} 开始（{}/{}）", a, i + 1, cands.len()));
                    let r = run_job_dyn(&sub, log, progress, cancel);
                    let k = done.fetch_add(1, Ordering::SeqCst);
                    progress(JobProgress {
                        stage: format!("调参 {}/{}", k + 1, cands.len()),
                        current: k + 1,
                        total: cands.len(),
                    });
                    if let Ok(res) = &r {
                        log(&format!(
                            "[调参] A={} 完成 {}×{} 用时 {:.1}s",
                            a, res.width, res.height, res.elapsed_secs
                        ));
                    } else if let Err(e) = &r {
                        log(&format!("[调参] A={} 失败：{e}", a));
                    }
                    results.lock().unwrap().push((i, r));
                }
            });
        }
    });
    let _ = fs::remove_dir_all(&stage);
    check_cancel(cancel)?;

    // 量质量：FWHM 用同一套检测阈值（80 颗、26px 边距、25σ），噪声走 detect。
    let mut rows: Vec<(f64, Option<f64>, Option<f64>, Option<JobResult>, String)> = Vec::new();
    let mut scored = results.into_inner().unwrap();
    scored.sort_by_key(|(i, _)| *i);
    for (i, r) in scored {
        let a = cands[i];
        match r {
            Ok(res) => match xisf::read_xisf(Path::new(&res.image_path)) {
                Ok((_m, img)) => {
                    let stars = detect::build_star_table(&img, 80, 26, 25.0);
                    let fwhm = detect::measure_fwhm_search(&img, &stars, 16, cfg.fwhm_search);
                    let noise = detect::noise_sigma(&img) as f64;
                    rows.push((
                        a,
                        if fwhm.is_finite() && fwhm > 0.0 { Some(fwhm as f64) } else { None },
                        Some(noise),
                        Some(res),
                        String::new(),
                    ));
                }
                Err(e) => rows.push((a, None, None, Some(res), format!("读回产品失败：{e}"))),
            },
            Err(e) => rows.push((a, None, None, None, e)),
        }
    }
    log("[调参]  A    FWHM(px)   噪声σ        用时");
    for (a, fwhm, noise, res, err) in &rows {
        log(&format!(
            "[调参]  {:<4} {:<11} {:<12} {}",
            a,
            fwhm.map(|v| format!("{v:.3}")).unwrap_or_else(|| "—".into()),
            noise.map(|v| format!("{v:.3e}")).unwrap_or_else(|| "—".into()),
            match res {
                Some(r) => format!("{:.1}s", r.elapsed_secs),
                None => format!("失败 {err}"),
            }
        ));
    }
    let best = rows
        .iter()
        .filter_map(|(a, fwhm, _, res, _)| fwhm.map(|f| (f, *a, res)))
        .min_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    match best {
        Some((f, a, Some(res))) => {
            log(&format!(
                "[调参] 最优 A={a}（FWHM {f:.3}px）→ {}",
                res.image_path
            ));
            let mut out = res.clone();
            out.elapsed_secs = t0.elapsed().as_secs_f32();
            Ok(out)
        }
        _ => Err("调参没有一组成功完成".into()),
    }
}

/// True when the run needs the colour pipeline: either a Bayer/colour mode was
/// selected, or the tree is already split into `__R` / `__G` / `__B` folders.
fn needs_colour_pipeline(cfg: &JobConfig) -> Result<bool, String> {
    let mode = cfg.cfa.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "" | "off" | "0" | "false") {
        return Ok(true);
    }
    fn walk(dir: &Path, hit: &mut bool) -> std::io::Result<()> {
        for e in fs::read_dir(dir)? {
            let p = e?.path();
            if p.is_dir() {
                walk(&p, hit)?;
            } else if *hit == false
                && p.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("xisf"))
                && cfa::channel_from_path(&p).is_some()
            {
                *hit = true;
            }
            if *hit {
                return Ok(());
            }
        }
        Ok(())
    }
    let mut hit = false;
    walk(Path::new(&cfg.photos), &mut hit).map_err(|e| format!("扫描素材失败: {e}"))?;
    Ok(hit)
}

fn find_dwt_rs() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("DWT_RS_BIN") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let mut cands = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join("dwt-rs.exe"));
            cands.push(dir.join("dwt-rs"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for rel in ["target/release/dwt-rs.exe", "target/debug/dwt-rs.exe",
                    "../target/release/dwt-rs.exe", "../target/debug/dwt-rs.exe"] {
            cands.push(cwd.join(rel));
        }
    }
    for p in cands {
        if p.is_file() {
            return Ok(p);
        }
    }
    Err("找不到 dwt-rs 可执行文件；请先 cargo build -p dwt-rs，或设置 DWT_RS_BIN".into())
}

fn run_colour_job(
    cfg: &JobConfig,
    log: impl Fn(&str),
    progress: impl Fn(JobProgress),
    cancel: &AtomicBool,
    t0: Instant,
) -> Result<JobResult, String> {
    check_cancel(cancel)?;
    let out_dir = PathBuf::from(&cfg.out);
    fs::create_dir_all(&out_dir).map_err(|e| format!("创建输出目录失败: {e}"))?;
    let exe = find_dwt_rs()?;
    let tag = if cfg.tag.trim().is_empty() { "PWS" } else { cfg.tag.trim() };
    let mut args: Vec<String> = vec![
        "--photos".into(), cfg.photos.clone(),
        "--out".into(), cfg.out.clone(),
        "--tag".into(), tag.to_string(),
        "--A".into(), cfg.a.to_string(),
        "--B".into(), cfg.b.to_string(),
        "--rej-k".into(), cfg.rej_k.to_string(),
        "--bgdeg".into(), cfg.bgdeg.to_string(),
        "--aligned".into(), if cfg.aligned { "1".into() } else { "0".into() },
        "--cfa".into(), if cfg.cfa.trim().is_empty() { "off".into() } else { cfg.cfa.clone() },
        "--cfa-debayer".into(), cfg.cfa_debayer.clone(),
        "--cfa-weights".into(), cfg.cfa_weights.clone(),
        "--cfa-align".into(), cfg.cfa_align.clone(),
        "--cfa-raw".into(), cfg.cfa_raw.clone(),
        "--rgb-balance".into(), cfg.rgb_balance.clone(),
    ];
    if cfg.limit > 0 { args.push("--limit".into()); args.push(cfg.limit.to_string()); }
    if cfg.crop > 0 { args.push("--crop".into()); args.push(cfg.crop.to_string()); }
    if !cfg.center.trim().is_empty() { args.push("--center".into()); args.push(cfg.center.clone()); }
    if !cfg.pick.trim().is_empty() { args.push("--pick".into()); args.push(cfg.pick.clone()); }
    if cfg.drizzle { args.push("--drizzle".into()); }
    args.push("--drizzle-scale".into()); args.push(cfg.drizzle_scale.to_string());
    args.push("--drizzle-pix".into()); args.push(cfg.drizzle_pix.to_string());
    if !cfg.cfa_ref.trim().is_empty() { args.push("--cfa-ref".into()); args.push(cfg.cfa_ref.clone()); }
    if !cfg.cfa_grid.trim().is_empty() { args.push("--cfa-grid".into()); args.push(cfg.cfa_grid.clone()); }
    if cfg.cfa_drizzle { args.push("--cfa-drizzle".into()); }
    args.push("--cfa-drizzle-scale".into()); args.push(cfg.cfa_drizzle_scale.to_string());
    if cfg.match_scale { args.push("--match-scale".into()); }
    if !cfg.frame.trim().is_empty() { args.push("--frame".into()); args.push(cfg.frame.clone()); }
    if cfg.jobs > 0 { args.push("--jobs".into()); args.push(cfg.jobs.to_string()); }
    if !cfg.gpu.trim().is_empty() && cfg.gpu.trim().to_ascii_lowercase() != "auto" {
        args.push("--gpu".into()); args.push(cfg.gpu.clone());
    }
    // 把「能改变成品数值」的参数也原样透传给 dwt-rs.exe（彩机路径走的是子进程，
    // 少一个 flag 就等于那条流程不认这个参数）。
    args.push("--fwhm-search".into());
    args.push(cfg.fwhm_search.to_string());
    args.push("--snr-clip".into());
    args.push(cfg.snr_clip.to_string());
    args.push("--rej-z".into());
    args.push(if cfg.rej_z { "1".into() } else { "0".into() });
    args.push("--rej-mode".into());
    args.push(cfg.rej_mode.clone());
    args.push("--flux-pow".into());
    args.push(cfg.flux_pow.to_string());
    args.push("--sharp-w".into());
    args.push(cfg.sharp_w.to_string());
    args.push("--r-mode".into());
    args.push(cfg.r_mode.clone());
    args.push("--r-win".into());
    args.push(cfg.r_win.to_string());
    args.push("--r-k".into());
    args.push(cfg.r_k.to_string());
    args.push("--bg-r".into());
    args.push(cfg.bg_r.to_string());
    args.push("--kernel".into());
    args.push(cfg.kernel.clone());
    args.push("--psf-target".into());
    args.push(cfg.psf_target.to_string());
    args.push("--two-pass".into());
    args.push(if cfg.two_pass { "1".into() } else { "0".into() });
    args.push("--fwhm-max".into());
    args.push(cfg.fwhm_max.to_string());
    // ---- 与 Python 一一对应的其余参数（GUI 里已可编辑，必须真的传下去）----
    args.push("--c-star".into());
    args.push(cfg.c_star.to_string());
    args.push("--sharp-tiles".into());
    args.push(cfg.sharp_tiles.to_string());
    if cfg.tune > 0 {
        args.push("--tune".into());
        args.push(cfg.tune.to_string());
        args.push("--tune-a".into());
        args.push(cfg.tune_a.clone());
        args.push("--tune-jobs".into());
        args.push(cfg.tune_jobs.max(1).to_string());
    }
    if cfg.native_1x { args.push("--native-1x".into()); }
    args.push("--cache".into());
    args.push(if cfg.cache { "1".into() } else { "0".into() });
    if !cfg.cache_dir.trim().is_empty() {
        args.push("--cache-dir".into());
        args.push(cfg.cache_dir.trim().to_string());
    }
    if !cfg.frames_dir.trim().is_empty() {
        args.push("--frames-dir".into());
        args.push(cfg.frames_dir.trim().to_string());
    }
    if cfg.keep_frames { args.push("--keep-frames".into()); }
    if !cfg.xdrz.trim().is_empty() {
        args.push("--xdrz".into());
        args.push(cfg.xdrz.trim().to_string());
    }
    if !cfg.match_path.trim().is_empty() {
        args.push("--match".into());
        args.push(cfg.match_path.trim().to_string());
    }

    log(&format!("[GUI] 彩机/分通道流程，调用 {}", exe.display()));
    log(&format!("[GUI] 参数：{}", args.join(" ")));
    progress(JobProgress { stage: "彩机通道叠加".into(), current: 1, total: 2 });
    let mut child = Command::new(&exe)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("启动 dwt-rs 失败: {e}"))?;
    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines() {
            match line {
                Ok(line) => log(&line),
                Err(_) => break,
            }
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                return Err("已取消".into());
            }
        }
    }
    let status = child.wait().map_err(|e| format!("等待 dwt-rs 失败: {e}"))?;
    if !status.success() {
        return Err(format!("dwt-rs 失败（{status}）"));
    }
    progress(JobProgress { stage: "彩机通道叠加".into(), current: 2, total: 2 });

    let mono = out_dir.join(format!("PWS_{tag}.xisf"));
    let rgb = out_dir.join(format!("PWS_{tag}_RGB.xisf"));
    let image_path = if rgb.is_file() { rgb } else { mono };
    let (w, h, frames) = if image_path.is_file() {
        match dwt_rs::xisf::read_xisf_planes(&image_path) {
            Ok((m, _)) => (m.width, m.height, 0),
            Err(_) => (0, 0, 0),
        }
    } else {
        (0, 0, 0)
    };
    log(&format!("[GUI] 完成：{}  {}×{}", image_path.display(), w, h));
    Ok(JobResult {
        image_path: image_path.to_string_lossy().into_owned(),
        r_path: None,
        neff_path: None,
        weights_path: None,
        frames,
        width: w,
        height: h,
        reject_rate: f32::NAN,
        elapsed_secs: t0.elapsed().as_secs_f32(),
        halo: 0,
    })
}

fn validate(cfg: &JobConfig) -> Result<(), String> {
    if cfg.photos.trim().is_empty() {
        return Err("请选择素材目录".into());
    }
    if !Path::new(&cfg.photos).is_dir() {
        return Err(format!("素材目录不存在：{}", cfg.photos));
    }
    if cfg.out.trim().is_empty() {
        return Err("请选择输出目录".into());
    }
    if !cfg.a.is_finite() || cfg.a <= 0.0 {
        return Err("清晰度 A 必须大于 0".into());
    }
    // R 场平滑：0=不平滑，>0 合法，<0 与 NaN/∞ 直接拒绝。
    // 以前这里没有校验，负数会一路传到 `gaussian_filter`（σ<0 被当成 clone，
    // 表面无害但参数被静默当 0），NaN 则让半径算成 0 后走空核 —— 与其静默
    // 吞掉，不如在开跑前报清楚。
    if !cfg.r_blur.is_finite() || cfg.r_blur < 0.0 {
        return Err(format!(
            "R 场平滑必须 ≥0（0=不平滑，单位 px）：收到 {}",
            cfg.r_blur
        ));
    }
    // 叠加核：只认 box / psfmatch（psf 是 psfmatch 的旧别名）。
    let k = cfg.kernel.trim().to_ascii_lowercase();
    if !matches!(k.as_str(), "box" | "psfmatch" | "psf") {
        return Err(format!("未知叠加核：{}（支持 box / psfmatch）", cfg.kernel));
    }
    Ok(())
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) { Err("已取消".into()) } else { Ok(()) }
}

fn collect_xisf(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        let lower = p.to_string_lossy().to_ascii_lowercase();
        let skip = ["flat", "dark", "bias", "registered", "registration", "aligned"]
            .iter()
            .any(|s| lower.split(['/', '\\']).any(|seg| seg.contains(s)));
        if p.is_dir() {
            if !skip {
                collect_xisf(&p, out)?;
            }
        } else if !skip && p.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("xisf")) {
            out.push(p);
        }
    }
    Ok(())
}

fn filter_hint(path: &Path) -> Option<String> {
    let s = path.to_string_lossy();
    let up = s.to_ascii_uppercase();
    if let Some(i) = up.find("FILTER-") {
        let rest = &s[i + 7..];
        let end = rest.find(['_', '\\', '/', '.']).unwrap_or(rest.len());
        let v = rest[..end].trim_matches(['\'', '"', ' ']);
        if !v.is_empty() {
            return Some(v.to_string());
        }
    }
    let stem = path.file_stem()?.to_string_lossy();
    // PixInsight's usual name is Light_<filter>_...; the CLI's legacy
    // fallback only looked at field 2.  Accept either position so scans of
    // both `Light_H_...` and `Light_BIN-1_...` trees work.
    for field in 1..=2 {
        if let Some(v) = stem.split('_').nth(field) {
            if v.len() == 1 && v.chars().all(|c| c.is_ascii_alphabetic()) {
                return Some(v.to_ascii_uppercase());
            }
        }
    }
    None
}

fn sample_stride(img: &Img, step: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity((img.w / step + 1) * (img.h / step + 1));
    let mut y = 0;
    while y < img.h {
        let mut x = 0;
        while x < img.w {
            let p = img.at(y, x);
            if p.is_finite() {
                v.push(p);
            }
            x += step;
        }
        y += step;
    }
    v
}

fn median_f64(v: &[f64]) -> f64 {
    let mut x: Vec<f64> = v.iter().copied().filter(|v| v.is_finite()).collect();
    if x.is_empty() {
        return 0.0;
    }
    x.sort_by(|a, b| a.total_cmp(b));
    x[x.len() / 2]
}

fn parse_center(s: &str) -> Option<(f32, f32)> {
    let mut it = s.split([',', 'x', 'X', ' ']).filter(|v| !v.trim().is_empty());
    let a = it.next()?.trim().parse().ok()?;
    let b = it.next()?.trim().parse().ok()?;
    Some((a, b))
}

/// Coarse source locator: downsample 4×, block-median 8×8, Gaussian blur, then
/// pick the brightest residual block.  Only used to centre a crop.
fn locate_center(files: &[PathBuf], w: usize, h: usize) -> Option<(f32, f32)> {
    let mut vals: Vec<Img> = Vec::new();
    let n = files.len();
    let take = n.min(8);
    for i in 0..take {
        let idx = i * n / take;
        if let Ok((_, img)) = xisf::read_xisf(&files[idx]) {
            if img.w == w && img.h == h {
                vals.push(image::downsample(&img, 4));
            }
        }
    }
    if vals.is_empty() {
        return None;
    }
    let (sw, sh) = (vals[0].w, vals[0].h);
    let mut map = vec![0.0f32; sw * sh];
    for img in &vals {
        for y in 0..sh {
            for x in 0..sw {
                map[y * sw + x] += img.at(y, x);
            }
        }
    }
    for v in &mut map {
        *v /= vals.len() as f32;
    }
    let bs = 8usize;
    let mut blocks = Vec::new();
    let mut yy = 0;
    while yy + bs <= sh {
        let mut xx = 0;
        while xx + bs <= sw {
            let mut tmp = Vec::with_capacity(bs * bs);
            for y in yy..yy + bs {
                for x in xx..xx + bs {
                    tmp.push(map[y * sw + x]);
                }
            }
            let m = image::median_of(&tmp);
            blocks.push((m, xx + bs / 2, yy + bs / 2));
            xx += bs;
        }
        yy += bs;
    }
    blocks.sort_by(|a, b| b.0.total_cmp(&a.0));
    blocks.first().map(|&(_, bx, by)| (bx as f32 * 4.0, by as f32 * 4.0))
}

fn output_stem(tag: &str, filter: &str) -> String {
    let mut s = String::from("PWS");
    let tag = tag.trim();
    if !tag.is_empty() {
        s.push('_');
        s.push_str(tag);
    }
    let f = filter.trim();
    if !f.is_empty() {
        s.push('_');
        s.push_str(f);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stem_matches_cli_convention() {
        assert_eq!(output_stem("drz", "H"), "PWS_drz_H");
        assert_eq!(output_stem("", "O"), "PWS_O");
        assert_eq!(output_stem("a", ""), "PWS_a");
    }

    #[test]
    fn filter_from_pixinsight_name() {
        let p = Path::new("Light_BIN-1_3072x2240_EXPOSURE-1200.00s_FILTER-H_mono_DATE-2026-10-05.xisf");
        assert_eq!(filter_hint(p).as_deref(), Some("H"));
        assert_eq!(filter_hint(Path::new("Light_O_0001.xisf")).as_deref(), Some("O"));
    }

    #[test]
    fn center_parser_accepts_comma_and_x() {
        assert_eq!(parse_center("100, 200"), Some((100.0, 200.0)));
        assert_eq!(parse_center("100x200"), Some((100.0, 200.0)));
    }

    fn cfg_for_validate() -> JobConfig {
        let tmp = std::env::temp_dir();
        let mut c = JobConfig::default();
        c.photos = tmp.to_string_lossy().into_owned();
        c.out = tmp.to_string_lossy().into_owned();
        c
    }

    /// 「R 场平滑」域校验：0=不平滑（合法），>0 合法，<0 / NaN / ∞ 开跑前报错。
    #[test]
    fn validate_rejects_bad_r_blur() {
        let mut c = cfg_for_validate();
        for ok in [0.0f32, 1.0, 0.5, 4.0] {
            c.r_blur = ok;
            assert!(validate(&c).is_ok(), "r_blur={ok} 应合法");
        }
        for bad in [-1.0f32, -0.001, f32::NAN, f32::INFINITY] {
            c.r_blur = bad;
            let e = validate(&c).expect_err("r_blur 非法值必须报错");
            assert!(e.contains("R 场平滑"), "错误信息要说清楚是哪一项：{e}");
        }
    }

    /// 叠加核只认 box / psfmatch（psf 别名），其它拼写开跑前报错，
    /// 不许静默退回 box —— 那会让用户以为 psfmatch 生效了。
    #[test]
    fn validate_rejects_unknown_kernel() {
        let mut c = cfg_for_validate();
        c.kernel = "psfmatch".into();
        assert!(validate(&c).is_ok());
        c.kernel = "PSF".into();
        assert!(validate(&c).is_ok(), "大小写不敏感");
        c.kernel = "box".into();
        assert!(validate(&c).is_ok());
        c.kernel = "wiener".into();
        let e = validate(&c).expect_err("未知核必须报错");
        assert!(e.contains("叠加核"), "{e}");
    }

    /// psfmatch 的瞬时预留必须进 `need`：同样帧数下，启用 psfmatch 的
    /// 需求估算要更大，且峰值预估不得低于画布本身。
    #[test]
    fn memplan_counts_psfmatch_scratch() {
        let (frame_px, out_px, n) = (2758 * 2204, 5516 * 4408, 392);
        let plain = MemPlan::decide_with_avail(
            20 << 30,
            false,
            BudgetSource::Auto,
            out_px,
            frame_px,
            n,
        );
        let extra = ((memplan::MAX_GROUPS as u64) + 2) * (frame_px as u64 * 4);
        let with_psf = MemPlan::decide_with_avail_extra(
            20 << 30,
            false,
            BudgetSource::Auto,
            out_px,
            frame_px,
            n,
            extra,
        );
        assert_eq!(with_psf.extra, extra);
        assert!(
            with_psf.need > plain.need,
            "psfmatch 的批缓冲必须计入 need：{} vs {}",
            with_psf.need,
            plain.need
        );
        assert!(
            with_psf.need - plain.need >= extra,
            "差额至少等于预留本身（还要含余量）"
        );
        assert!(with_psf.peak_estimate(frame_px) >= with_psf.canvas);
    }
}
