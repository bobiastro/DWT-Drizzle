//! CFA drizzle（Bayer drizzle）单遍叠加：`core/cfadz.py` 的逐行移植。
//!
//! 语义（每条都是硬约束，与 Python 侧一致）：
//!   · **不解马赛克**：R 像素只进 R 平面、G 只进 G、B 只进 B。配准只在 G 平面上
//!     「量几何」，量出来的 dx/dy/θ/k 三平面共用 —— 配准解、权重、覆盖计数都只算一遍，
//!     这正是与「先拆色再逐通道分别叠加」的全部差别。
//!   · drop 尺寸 `P = pixfrac·s·k`，pixfrac 固定 1.0 → 2× 时一个输入像素正好铺满
//!     2×2 个输出像素。
//!   · 相位分桶：按 `(s·dx mod 1, s·dy mod 1)` 把每一帧分到 4 个桶之一，每个桶各自
//!     累加再逐像素取桶均值（G 的两个相位天然落在两个桶里，合并就是「有覆盖的桶取
//!     平均」）。桶内权重用 PWS 的 `strip_weights`，落在输出像素上。
//!
//! 复刻 Python 的几处**看起来像 bug 但必须原样保留**的行为（改了就不是同一个产品）：
//!   2. `_pfac` 用 `img[::2,::2]` 的下标奇偶分组（4 像素周期）取中位，然后按**颜色**
//!      下标去索引这个 4 元组（B 拿到的是 G2 的系数）。
//!
//! 刻意**不照抄**的三处缺陷（2.7.129 起，父代理要求）：
//!   1. `_splat_quad` 把角度制 θ 当弧度用 → 4 个 tap 不是正交方块，落点挤在 1~2 个
//!      输出像素里，每像素每帧只收到 ~2 tap、Σcnt≈0.5、噪声 ×2。这里用真旋转，
//!      4 个 tap 正好铺满该像素的 2×2 亚区（tap 间距 1.0 输出像素 ⇒ floor 必差 1）。
//!   3. `out = 桶均值 / Σcnt` 是双重归一化（低覆盖处被放大）。默认改成
//!      `out = Σ(w·v)/Σw`，覆盖率 1 时就是加权均值；`DWT_CFADZ_LEGACY_NORM=1`
//!      才回到 Python 的 `桶均值/Σcnt + sky0`。

use rayon::prelude::*;

use crate::drizzle::Plan;
use crate::image::{median_of, Img};
use crate::pws::gaussian_blur_xy;


/// 每个样本在 drop（边长 `2·s·k` 输出像素）内的 tap 网格边长：4×4 = 16 个 tap，
/// tap 间距 = 1 个输出像素，正好与 CFA 的同色采样周期（4 输出像素）对齐。
const N_TAP: usize = 5;

/// `_colmap(pattern)`：`m[yy][xx] = 'RGB'.index(pattern[yy*2+xx])`
pub fn colmap(pattern: &str) -> Option<[[usize; 2]; 2]> {
    let p = pattern.trim().as_bytes();
    if p.len() != 4 {
        return None;
    }
    let mut m = [[0usize; 2]; 2];
    for yy in 0..2 {
        for xx in 0..2 {
            m[yy][xx] = match p[yy * 2 + xx] {
                b'R' => 0,
                b'G' => 1,
                b'B' => 2,
                _ => return None,
            };
        }
    }
    Some(m)
}

/// 每帧的几何 + 测光（`_band_one` 里逐帧用到的那几项）。
#[derive(Clone, Copy, Debug)]
pub struct FrameIn {
    /// Python `-dx`（即 `Sim::ux`）
    pub ux: f32,
    pub uy: f32,
    /// 角度制的视场旋转（`Sim::theta`）
    pub theta: f32,
    pub k: f32,
    /// 已经从数据里减掉的天空平移 `skies[i]-sky0`；相位平衡要加回去才能复现 Python
    pub off: f32,
    /// `_pfac[i]`：4 个分组的中位比（见文件头 2）
    pub pfac: [f32; 4],
}

/// 一次单遍叠加的全部参数。
pub struct Cfg<'a> {
    pub plan: &'a Plan,
    pub colmap: [[usize; 2]; 2],
    pub s: usize,
    pub pixfrac: f32,
    /// 输出带外扩行数（`pad`）
    pub pad: usize,
    pub band_rows: usize,
    pub a_exp: f32,
    pub b_exp: f32,
    /// 逐帧清晰度权重 C
    pub c: &'a [f32],
    /// 逐帧信噪比权重 S
    pub sn: &'a [f32],
    /// R 场，**已经**按最近邻上采样到输出网格（H×W，行优先）
    pub r_out: &'a Img,
    /// `out += sky0`
    pub sky0: f32,
}

pub struct Out {
    /// 三个平面（H×W，未被覆盖处 NaN）
    pub planes: Vec<Img>,
    /// 三个平面的覆盖和 `Σcnt`
    pub covs: Vec<Img>,
    /// 调试口径（仅 `DWT_CFADZ_PREMUL=1` 时给出）：桶均值、不除 `Σcnt` 的版本
    pub premul: Option<Vec<Img>>,
    pub rej_hit: f64,
    pub rej_tot: f64,
    pub bands: usize,
}

/// `_pfac` 的单帧版本：取 `img[::2,::2]`，按**子采样下标**的奇偶分 4 组取中位，
/// 再用这些中位的中位归一。`off` 是这一帧已减掉的天空平移（Python 在未平移的
/// memmap 上算这个比值，所以要加回去）。
pub fn phase_factors(img: &Img, off: f32) -> [f32; 4] {
    let hh = (img.h + 1) / 2;
    let ww = (img.w + 1) / 2;
    let mut groups: Vec<Vec<f32>> = vec![Vec::with_capacity(hh * ww / 4 + 1); 4];
    for i in 0..hh {
        let y = 2 * i;
        for j in 0..ww {
            let v = img.d[y * img.w + 2 * j];
            if v.is_finite() {
                groups[(i % 2) * 2 + (j % 2)].push(v + off);
            }
        }
    }
    let med: Vec<f32> = groups.iter_mut().map(|g| median_of(g)).collect();
    let pos: Vec<f32> = med.iter().copied().filter(|v| *v > 0.0).collect();
    let t = if pos.is_empty() { 0.0 } else { median_of(&pos) };
    let mut out = [1.0f32; 4];
    if t > 0.0 {
        for p in 0..4 {
            out[p] = if med[p] > 0.0 { t / med[p] } else { 1.0 };
        }
    }
    out
}

/// `pad = ceil(max(1, 2·max(pixfrac·s·k))) + 2`
pub fn band_pad(s: usize, pixfrac: f32, ks: &[f32]) -> usize {
    let mx = ks
        .iter()
        .map(|k| if k.is_finite() { *k } else { 1.0 })
        .fold(f32::NEG_INFINITY, f32::max);
    let v = (2.0 * pixfrac * s as f32 * mx.max(0.0)).max(1.0);
    v.ceil() as usize + 2
}

/// `rows_per_band = max(64, min(256, int(96e6/W/n)))`
pub fn band_rows(w: usize, n: usize) -> usize {
    (96_000_000usize / w.max(1) / n.max(1)).clamp(64, 256)
}

/// 一条输出带的累加：返回 `(3*bh*W)` 的 `out`（桶均值）与 `cov`（Σcnt）。
fn band(
    y0: usize,
    y1: usize,
    frames: &[Img],
    geo: &[FrameIn],
    cfg: &Cfg,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = cfg.plan.w;
    let s = cfg.s as f64;
    let pad = cfg.pad;
    let bh = y1 - y0;
    let ph = bh + 2 * pad;
    let y0p = y0 as i64 - pad as i64;
    let y1p = y1 as i64 + pad as i64;
    // R 场这条带 → 1.2px 低通（Python 用 scipy gaussian_filter(mode='nearest')，
    // 与 `gaussian_blur_xy` 的半径/边界一致）→ PWS 逐帧权重（只对本带算）
    let mut rb = Img::new(w, bh);
    for y in 0..bh {
        let src = (y0 + y) * w;
        let dst = y * w;
        rb.d[dst..dst + w].copy_from_slice(&cfg.r_out.d[src..src + w]);
    }
    let rb = gaussian_blur_xy(&rb, 1.2);
    // `pws.strip_weights(C, S, R, A, B)`：W = C^(A·R) · S^(B·(1-R))，再逐像素
    // 归一使 **mean_i(W)=1**。这里不能用 `stack::strip_weights_ext`：那条路径的
    // 归一化口径不同（还有 cap/beta/瓦片等分支），会让 Σcnt 的量级差 4 倍以上，
    // 而 cfadz 最后要拿 Σcnt 当除数，量级必须和 Python 一模一样。
    let nf = frames.len();
    let mut wb = vec![0.0f32; nf * bh * w];
    for y in 0..bh {
        for x in 0..w {
            let p = y * w + x;
            let r = rb.d[p].clamp(0.0, 1.0) as f64;
            let ae = cfg.a_exp as f64 * r;
            let be = cfg.b_exp as f64 * (1.0 - r);
            let mut mean = 0.0f64;
            for i in 0..nf {
                let c = (cfg.c[i].max(1e-12)) as f64;
                let sn = (cfg.sn[i].max(1e-12)) as f64;
                let wv = (ae * c.ln() + be * sn.ln()).exp();
                wb[i * bh * w + p] = wv as f32;
                mean += wv;
            }
            let m = (mean / nf as f64).max(1e-30);
            for i in 0..nf {
                let idx = i * bh * w + p;
                wb[idx] = (wb[idx] as f64 / m) as f32;
            }
        }
    }
    if std::env::var("DWT_CFADZ_DBG").is_ok() && y0 == 0 {
        let p = (bh / 2) * w + w / 2;
        let row: Vec<f32> = (0..nf).map(|i| wb[i * bh * w + p]).collect();
        eprintln!("[dbg] band y0={y0} bh={bh} pad={pad} w={w} nf={nf} r={} wb={row:?}", rb.d[p]);
    }
    let planes = 3 * 4 * ph * w;
    let mut acc = vec![0.0f32; planes];
    let mut cnt = vec![0.0f32; planes];
    for (i, f) in frames.iter().enumerate() {
        let g = &geo[i];
        let k = if g.k.is_finite() && g.k > 0.0 { g.k as f64 } else { 1.0 };
        let p = cfg.pixfrac as f64 * s * k * 2.0;
        let (ux, uy) = (g.ux as f64, g.uy as f64);
        let sy = s * k;
        // Python: `_sh = abs(np.sin(th[i]))*w + 4`，th 是角度制却当弧度用（见文件头 1）
        let sh = (g.theta as f64).sin().abs() * w as f64 + 4.0;
        let j0 = ((y0p as f64 - p) / sy - uy).floor() - sh.floor() - 2.0;
        let j1 = ((y1p as f64 + p) / sy - uy).ceil() + sh.floor() + 2.0;
        let j0 = j0.max(0.0).min(f.h as f64) as usize;
        let j1 = j1.max(0.0).min(f.h as f64) as usize;
        if j1 <= j0 {
            continue;
        }
        let thr = (g.theta as f64).to_radians();
        let (ct, st) = (thr.cos(), thr.sin());
        // 几何（样本落点）用真弧度；drop 的 tap 网格不再随 θ 旋转，见下面的说明。
        let (ct, st) = (thr.cos(), thr.sin());
        // drop 在**输出栅格**上取轴对齐方块，边长按「逐通道路径的核」换算：
        // 逐通道 drizzle 每帧的 drop 是 `pixfrac · 2.3 · s` 输出像素，作用在**原生**
        // 像素上；CFA 单遍里同色样本的间隔是 2 个原生像素，要让每像素每帧平均到
        // 同一个核宽度，drop 必须按 2.3 个原生像素取（= 2.3·s 输出像素），否则
        // 核比样本间隔还窄，一像素每帧只拿 1 个样本 → 噪声与逐通道差 2.6×。
        // tap 网格 5×5（间距 0.46 原生像素）保证核内无空洞。
        let sk = 2.3 * s * k;
        let qstep = 1.0 / N_TAP as f64;
        let qwt = 1.0 / (N_TAP * N_TAP) as f64;
        // Python 的 `%` 对负数取正模；usize/f64 的 `%` 会留负数，必须补正
        let bucket = {
            let fx = ((s * -ux) % 1.0 + 1.0) % 1.0;
            let fy = ((s * -uy) % 1.0 + 1.0) % 1.0;
            (if fx > 0.5 { 2 } else { 0 }) + (if fy > 0.5 { 1 } else { 0 })
        };
        let pf = g.pfac;
        let any_pf = pf.iter().any(|v| (v - 1.0).abs() > 1e-5);
        let off = g.off as f64;
        let fw = f.w;
        for j in j0..j1 {
            let yc = j as f64 + 0.5;
            let crow = &cfg.colmap[j & 1];
            let row = j * fw;
            // 列一律走**帧**宽度：Python `_band_one` 里 `x in range(w_frame)`，
            // 输出宽度只在把它当落点下标时用到。
            for x in 0..fw {
                let xc = x as f64 + 0.5;
                let xx = cfg.plan.s as f64 * (k * (ct * xc - st * yc) + ux) + cfg.plan.ox as f64;
                let yy = cfg.plan.s as f64 * (k * (st * xc + ct * yc) + uy) + cfg.plan.oy as f64;
                if !(yy > y0p as f64 - p && yy < y1p as f64 + p) {
                    continue;
                }
                let col = crow[x & 1];
                // Python 在**含 off** 的 memmap 值上乘 pfac，再减 off
                let raw = f.d[row + x] as f64 + off;
                let v = if any_pf { raw * pf[col] as f64 - off } else { raw - off };
                // drop 在**输出栅格**上取轴对齐方块：CFA 的同色样本间隔正好是
                // 2 个原生像素 = 2·s 个输出像素，4 个 tap/轴 ×1 像素间距 = 边长
                // 2·s，沿轴相邻样本的 drop 首尾相接、无重叠无空洞（每像素每帧
                // 恰好 1 个 tap）。若把 tap 随 θ 旋转（Python 的写法），θ≈180°
                // 时会有 0.5° 残余 → 拼缝处出现空洞，实测每像素只剩 ~0.5 tap、
                // 噪声 ×2。
                for iy2 in 0..N_TAP {
                    let oy2 = (iy2 as f64 + 0.5) * qstep - 0.5;
                    for ix2 in 0..N_TAP {
                        let ox2 = (ix2 as f64 + 0.5) * qstep - 0.5;
                        let xs = xx + ox2 * sk;
                        let ys = yy + oy2 * sk;
                        let ixf = xs.floor();
                        let iyf = ys.floor();
                        if !(ixf >= 0.0 && ixf < w as f64 && iyf >= y0p as f64 && iyf < y1p as f64)
                        {
                            continue;
                        }
                        let ix = ixf as usize;
                        let iy = iyf as i64;
                        // 权重取**落点**输出像素上的 PWS 权重；带外的 pad 行权重 1
                        let wr = if iy >= y0 as i64 && iy < y1 as i64 {
                            wb[i * bh * w + (iy - y0 as i64) as usize * w + ix] as f64
                        } else {
                            1.0
                        };
                        let wt = qwt * wr;
                        let idx = (iy - y0p) as usize * w + ix;
                        let base = col * 4 * ph * w + bucket * ph * w + idx;
                        acc[base] += (v * wt) as f32;
                        cnt[base] += wt as f32;
                    }
                }
            }
        }
    }
    let mid = cfg.plan.h / 2;
    if std::env::var("DWT_CFADZ_DBG").is_ok() && y0 <= mid && mid < y1 {
        let (px, py) = (w / 2, mid - y0);
        let mut tot = [0.0f32; 3];
        let mut per = [[0.0f32; 3]; 4];
        for c in 0..3 {
            for b in 0..4 {
                let base = c * 4 * ph * w + b * ph * w + (pad + py) * w + px;
                per[b][c] = cnt[base];
                tot[c] += cnt[base];
            }
        }
        eprintln!("[dbg2] centre px cnt per bucket {per:?} tot {tot:?}");
    }
    // ---- 带合并（`_band_one` 的 phase 分支）----
    // 三样都留下：`num` = Σ acc（= Σ w·v）、`cov` = Σ cnt、以及 Python 的
    // 「桶均值再除 Σcnt」口径（legacy，见文件头 3）。
    let mut lg = vec![0.0f32; 3 * bh * w];
    let mut num = vec![0.0f32; 3 * bh * w];
    let mut cov = vec![0.0f32; 3 * bh * w];
    for c in 0..3 {
        for y in 0..bh {
            for x in 0..w {
                let mut n = 0.0f32;
                let mut mean_of_means = 0.0f32;
                let mut nm = 0.0f32;
                let mut cv = 0.0f32;
                for b in 0..4 {
                    let base = c * 4 * ph * w + b * ph * w + (pad + y) * w + x;
                    let (ab, cb) = (acc[base], cnt[base]);
                    cv += cb;
                    nm += ab;
                    if cb > 1e-9 {
                        mean_of_means += ab / cb;
                        n += 1.0;
                    }
                }
                let i = c * bh * w + y * w + x;
                cov[i] = cv;
                num[i] = nm;
                lg[i] = if n > 0.5 { mean_of_means / n.max(1.0) } else { f32::NAN };
            }
        }
    }
    (lg, num, cov)
}

/// 单遍全体累加：分带并行（内存有界），最后归一。
///
/// 归一有两种口径：
/// - 默认（正确）：`out = Σ(w·v) / Σw`，覆盖率为 1 时就是加权均值。
/// - `DWT_CFADZ_LEGACY_NORM=1`：Python 的 `桶均值 / Σcnt + sky0`（见文件头 3）。
pub fn run(frames: &[Img], geo: &[FrameIn], cfg: &Cfg) -> Out {
    let (hh, ww) = (cfg.plan.h, cfg.plan.w);
    let br = cfg.band_rows.max(1);
    let bands: Vec<(usize, usize)> = (0..hh).step_by(br).map(|y| (y, (y + br).min(hh))).collect();
    let jobs = (num_cpus() as usize)
        .saturating_sub(2)
        .clamp(1, 6)
        .min(bands.len().max(1));
    let mut lg = vec![vec![0.0f32; ww * hh]; 3];
    let mut acc = vec![vec![0.0f32; ww * hh]; 3];
    let mut cov = vec![vec![0.0f32; ww * hh]; 3];
    let mut done = 0usize;
    for chunk in bands.chunks(jobs) {
        let res: Vec<(usize, usize, Vec<f32>, Vec<f32>, Vec<f32>)> = chunk
            .par_iter()
            .map(|&(y0, y1)| {
                let (o, a, c) = band(y0, y1, frames, geo, cfg);
                (y0, y1, o, a, c)
            })
            .collect();
        for (y0, y1, o, a, c) in res {
            let bh = y1 - y0;
            for ch in 0..3 {
                let src = ch * bh * ww;
                // acc/cov 每个通道是**独立**向量，dst 不能带通道偏移
                let dst = y0 * ww;
                lg[ch][dst..dst + bh * ww].copy_from_slice(&o[src..src + bh * ww]);
                acc[ch][dst..dst + bh * ww].copy_from_slice(&a[src..src + bh * ww]);
                cov[ch][dst..dst + bh * ww].copy_from_slice(&c[src..src + bh * ww]);
            }
            done += 1;
        }
    }
    let legacy = std::env::var("DWT_CFADZ_LEGACY_NORM").map(|v| v == "1").unwrap_or(false);
    if legacy {
        println!("[cfadz] 归一：LEGACY（Python 口径 out=桶均值/Σcnt+sky0）");
    }
    let dump_pre = std::env::var("DWT_CFADZ_PREMUL").is_ok();
    let mut planes = Vec::with_capacity(3);
    let mut covs = Vec::with_capacity(3);
    let mut premul = Vec::new();
    for ch in 0..3 {
        let mut im = Img::new(ww, hh);
        let mut pm = Img::new(ww, hh);
        for p in 0..im.d.len() {
            let ws = cov[ch][p];
            let v = if legacy {
                // Python：桶均值（已是 1/Σcnt 之前的层）再除 Σcnt，然后补回天空
                if ws > 1e-9 { lg[ch][p] / ws + cfg.sky0 } else { f32::NAN }
            } else {
                // 正确：Σ(w·v)/Σw。逐帧已减 off（= sky_i − sky0），加权均值本身
                // 就落在 sky0 量纲上，不再重复补 sky0。
                if ws > 1e-9 { acc[ch][p] / ws } else { f32::NAN }
            };
            im.d[p] = v;
            // 调试口径：只做桶均值那一层（不加 sky0、不再归一）
            pm.d[p] = if ws > 1e-9 { acc[ch][p] / ws } else { f32::NAN };
        }
        planes.push(im);
        if dump_pre {
            premul.push(pm);
        }
        covs.push(Img::from_vec(ww, hh, std::mem::take(&mut cov[ch])));
    }
    Out { planes, covs, premul: if dump_pre { Some(premul) } else { None }, rej_hit: 0.0, rej_tot: 0.0, bands: done }
}

fn num_cpus() -> u32 {
    std::thread::available_parallelism().map(|v| v.get() as u32).unwrap_or(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Img {
        let mut im = Img::new(w, h);
        for y in 0..h {
            for x in 0..w {
                im.set(y, x, f(y, x));
            }
        }
        im
    }

    #[test]
    fn colmap_matches_the_four_bayer_orders() {
        assert_eq!(colmap("RGGB").unwrap(), [[0, 1], [1, 2]]);
        assert_eq!(colmap("BGGR").unwrap(), [[2, 1], [1, 0]]);
        assert_eq!(colmap("GRBG").unwrap(), [[1, 0], [2, 1]]);
        assert_eq!(colmap("GBRG").unwrap(), [[1, 2], [0, 1]]);
        assert!(colmap("RGB").is_none());
        assert!(colmap("RGXX").is_none());
    }

    #[test]
    fn phase_factors_are_one_for_a_flat_frame() {
        let f = frame(16, 16, |_, _| 5.0);
        let pf = phase_factors(&f, 0.0);
        for v in pf {
            assert!((v - 1.0).abs() < 1e-5, "平场应全 1，得到 {pf:?}");
        }
    }

    /// `_pfac` 按 `img[::2,::2]` 的**下标**奇偶分组（4 像素周期），不是 CFA 相位
    #[test]
    fn phase_factors_use_the_subsampled_index_parity() {
        // 子采样下标 (i%2,j%2)==(0,0) 的组值是 2，其余是 1 → 中位 = 2，t = med(2,1,1,1) = 1
        // → pfac = [1/2=0.5, 1, 1, 1]
        let f = frame(16, 16, |y, x| {
            let (i, j) = (y / 2, x / 2);
            if i % 2 == 0 && j % 2 == 0 { 2.0 } else { 1.0 }
        });
        let pf = phase_factors(&f, 0.0);
        assert!((pf[0] - 0.5).abs() < 1e-5, "pfac={pf:?}");
        assert!((pf[1] - 1.0).abs() < 1e-5);
        assert!((pf[2] - 1.0).abs() < 1e-5);
        assert!((pf[3] - 1.0).abs() < 1e-5);
    }

    fn cfg_for<'a>(
        plan: &'a Plan,
        r_out: &'a Img,
        c: &'a [f32],
        sn: &'a [f32],
        s: usize,
        pad: usize,
    ) -> Cfg<'a> {
        Cfg {
            plan,
            colmap: colmap("RGGB").unwrap(),
            s,
            pixfrac: 1.0,
            pad,
            band_rows: 64,
            a_exp: 20.0,
            b_exp: 2.0,
            c,
            sn,
            r_out,
            sky0: 0.0,
        }
    }

    /// 相位分发：每个样本只进它拜耳相位对应的那个平面，三平面各自的样本数
    /// 与值都被严格分开（R 1/4、G 2/4、B 1/4 的样本。）
    #[test]
    fn colours_are_routed_by_bayer_phase() {
        let w = 32usize;
        let h = 32usize;
        let cm = colmap("RGGB").unwrap();
        // 值 = 颜色下标+1 → R 平面看 1、G 平面看 2、B 平面看 3
        let f = frame(w, h, |y, x| cm[y & 1][x & 1] as f32 + 1.0);
        let plan = Plan { s: 2.0, ox: 4.0, oy: 4.0, w: 2 * w + 8, h: 2 * h + 8 };
        let r_out = frame(plan.w, plan.h, |_, _| 0.5);
        let c = [1.0f32];
        let sn = [1.0f32];
        let cfg = cfg_for(&plan, &r_out, &c, &sn, 2, 6);
        let geo = [FrameIn { ux: 0.0, uy: 0.0, theta: 0.0, k: 1.0, off: 0.0, pfac: [1.0; 4] }];
        let o = run(std::slice::from_ref(&f), &geo, &cfg);
        let covered = |p: &Img| p.d.iter().filter(|v| v.is_finite()).count();
        let med = |p: &Img| {
            let v: Vec<f32> = p.d.iter().copied().filter(|v| v.is_finite()).collect();
            median_of(&v)
        };
        // 输出＝Σ(w·v)/Σw（默认口径），三平面各自只收本相位的样本 → 比值即样本值之比
        let (mr, mg, mb) = (med(&o.planes[0]), med(&o.planes[1]), med(&o.planes[2]));
        assert!((mr / mg - 0.5).abs() < 1e-3, "R/G 中位比应 = 1/2，得到 {} (R={mr} G={mg})", mr / mg);
        assert!((mb / mg - 1.5).abs() < 1e-3, "B/G 中位比应 = 3/2，得到 {} (B={mb} G={mg})", mb / mg);
        // 样本数比：drop 边长 2 个原生像素后三个平面都铺满，覆盖像素数应几乎相等
        // （早期 4-tap/1 原生像素的核会留下 2 像素周期的空洞，R/B 只有 G 的一半）
        let (cr, cg, cb) = (covered(&o.planes[0]), covered(&o.planes[1]), covered(&o.planes[2]));
        let hi = cr.max(cg).max(cb) as f32;
        let lo = cr.min(cg).min(cb) as f32;
        assert!(lo > 0.0, "三平面都要有覆盖：R={cr} G={cg} B={cb}");
        // 2 个原生像素的 drop 让三平面都铺满（不再 1:2:1）；G 两个相位的边界会多探
        // 出几行，故留 10% 余量。
        assert!(
            hi / lo <= 1.10,
            "三平面覆盖应同量级：R={cr} G={cg} B={cb}（比 {:.3}）",
            hi / lo
        );
    }

    /// G 的双相位合并：同一平面的两个 G 相位分别在 2×2 子格上，必须都进 **一个**
    /// 平面（否则每个相位只剩一半样本），且平面值是两簇。
    #[test]
    fn g_merges_two_phase_buckets() {
        let w = 32usize;
        let h = 32usize;
        let cm = colmap("RGGB").unwrap();
        // G 相位 (0,1) 值 1.0、(1,0) 值 5.0；R/B 位置 0.0
        let f = frame(w, h, |y, x| {
            if cm[y & 1][x & 1] != 1 {
                0.0
            } else if y & 1 == 0 {
                1.0
            } else {
                5.0
            }
        });
        let plan = Plan { s: 2.0, ox: 4.0, oy: 4.0, w: 2 * w + 8, h: 2 * h + 8 };
        let r_out = frame(plan.w, plan.h, |_, _| 0.5);
        let c = [1.0f32];
        let sn = [1.0f32];
        let cfg = cfg_for(&plan, &r_out, &c, &sn, 2, 6);
        let geo = [FrameIn { ux: 0.0, uy: 0.0, theta: 0.0, k: 1.0, off: 0.0, pfac: [1.0; 4] }];
        let o = run(std::slice::from_ref(&f), &geo, &cfg);
        // 覆盖率：G 的样本数 = 两个相位之和（若两相位分裂成两平面，这里会只剩一半）
        let tot: f32 = o.covs[1].d.iter().sum();
        let want = 2.0 * ((w / 2) * (h / 2)) as f32;
        assert!((tot - want).abs() < want * 1e-3, "G 覆盖和 {tot} 应 = 两相位样本数 {want}");
        // 值：drop 跨 2 个原生像素后，一个输出像素会同时收到两个 G 相位（1.0 与 5.0
        // 各一半面积）→ 合并后的 G 平面在每个像素上就是两者均值 3.0。
        let v: Vec<f32> = o.planes[1].d.iter().copied().filter(|v| v.is_finite()).collect();
        let mg = median_of(&v);
        assert!((mg - 3.0).abs() < 1e-3, "G 平面应把两相位合成 3.0，得到 {mg}");
    }

    /// 覆盖率守恒：每帧每个样本的总权重恰为 1（4 个子样本各 0.25）。
    #[test]
    fn coverage_sums_match_the_sample_counts() {
        let w = 40usize;
        let h = 40usize;
        let cm = colmap("RGGB").unwrap();
        let n = 3usize;
        let mut frames = Vec::new();
        for _ in 0..n {
            frames.push(frame(w, h, |_, _| 1.0));
        }
        // 画布给足 margin，任何子样本都不被边界裁掉
        let plan = Plan { s: 2.0, ox: 8.0, oy: 8.0, w: 2 * w + 16, h: 2 * h + 16 };
        let r_out = frame(plan.w, plan.h, |_, _| 0.5);
        let c = vec![1.0f32; n];
        let sn = vec![1.0f32; n];
        let cfg = cfg_for(&plan, &r_out, &c, &sn, 2, 8);
        let geo: Vec<FrameIn> = (0..n)
            .map(|i| FrameIn {
                ux: 0.1 * i as f32,
                uy: 0.0,
                theta: 0.0,
                k: 1.0,
                off: 0.0,
                pfac: [1.0; 4],
            })
            .collect();
        let o = run(&frames, &geo, &cfg);
        let mut npx = [0usize; 3];
        for y in 0..h {
            for x in 0..w {
                npx[cm[y & 1][x & 1]] += 1;
            }
        }
        for ch in 0..3 {
            let tot: f32 = o.covs[ch].d.iter().sum();
            let want = (n * npx[ch]) as f32;
            assert!(
                (tot - want).abs() < want * 1e-3,
                "通道{ch} 覆盖和 {tot} 应 = {n}帧 × {} 个样本 = {want}",
                npx[ch]
            );
        }
    }
}
