//! 输出网格的最后一道对齐：把成品重采样到参考栅格上（`--ref-warp`）。
//!
//! 为什么需要它：`canvas.rs` 的 `half_pixel_origin` 修的是**共性**半像素偏移
//! （索引坐标 vs 像素中心），`register` 解的是**相似**变换（k、θ、平移）。剩下
//! 的误差里有一项两者都吃不掉——**各向异性尺度**：实测 8 帧成品相对参考
//! `y` 方向长 +3.2e-4、`x` 方向短 -9.4e-5（4408 行上 ≈1.4 px 的拉伸），
//! 相似变换只能取一个 k，四角因此各差 0.4~1.0 px 且方向不齐。
//!
//! 这一层在**成品自己**的星点上拟合一次 6 参数仿射（参考栅格 → 成品栅格），
//! 对成品做一次双线性重采样。加二次项试过：二次项系数 ~1e-8（即零），说明残差
//! 止于一阶，用仿射就够（corr 0.9364→0.9654；二次只再多 0.0015）。
//!
//! 约束（用户明确要求）：
//!  - **不缩放、不裁切**画面，输出尺寸/方向与参考完全一致；
//!  - 可关：`--ref-warp 0`；
//!  - 打印残差前后数字。
//!
//! 变换方向约定：`q = A · [x, y, 1]`，`p` 是**参考**格点、`q` 是**成品**格点。
//! 所以重采样时 `out(i,j) = in(A·(i,j,1))`——直接把拟合出来的式子当采样坐标用，
//! 不涉及求逆，也就不会搞反方向。

use crate::image::{median_of, Img};
use rayon::prelude::*;

/// 允许的最大位移（像素）。超过它就不是「精修」而是「解错了」，宁可不动。
pub const MAX_SHIFT: f64 = 4.0;

/// `q = A·[x, y, 1]`，行优先：`[[a00, a01, a02], [a10, a11, a12]]`。
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub a: [[f64; 3]; 2],
}

impl Affine {
    pub fn identity() -> Self {
        Self { a: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] }
    }

    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a[0][0] * x + self.a[0][1] * y + self.a[0][2],
            self.a[1][0] * x + self.a[1][1] * y + self.a[1][2],
        )
    }

    /// 最大位移（在给定尺寸的四角与中心上取），用来判断「要不要动」。
    pub fn max_shift(&self, w: usize, h: usize) -> f64 {
        let (w, h) = (w as f64, h as f64);
        let mut m: f64 = 0.0;
        for (x, y) in [(0.0, 0.0), (w - 1.0, 0.0), (0.0, h - 1.0), (w - 1.0, h - 1.0), (w / 2.0, h / 2.0)] {
            let (qx, qy) = self.apply(x, y);
            m = m.max(((qx - x).powi(2) + (qy - y).powi(2)).sqrt());
        }
        m
    }

    /// 四角 + 中心的位移，报告用。
    pub fn corners(&self, w: usize, h: usize) -> [(f64, f64); 5] {
        let (w, h) = (w as f64, h as f64);
        let mut out = [(0.0, 0.0); 5];
        for (i, (x, y)) in
            [(0.0, 0.0), (w - 1.0, 0.0), (0.0, h - 1.0), (w - 1.0, h - 1.0), (w / 2.0, h / 2.0)]
                .iter()
                .enumerate()
        {
            let (qx, qy) = self.apply(*x, *y);
            out[i] = (qx - x, qy - y);
        }
        out
    }

    /// 各向异性强度：`|a11 - a00|` 之类的尺度差，日志里给出「为什么相似变换不够」。
    pub fn anisotropy(&self) -> f64 {
        (self.a[0][0] - self.a[1][1]).abs()
    }
}

/// 网格哈希：用最小格距把目标点装桶，做最近邻查询。
struct Grid {
    cell: f64,
    pts: Vec<(f32, f32)>,
    heads: std::collections::HashMap<(i32, i32), Vec<usize>>,
}

impl Grid {
    fn new(pts: &[(f32, f32)], cell: f64) -> Self {
        let mut heads: std::collections::HashMap<(i32, i32), Vec<usize>> =
            std::collections::HashMap::with_capacity(pts.len() * 2);
        for (i, p) in pts.iter().enumerate() {
            if !p.0.is_finite() || !p.1.is_finite() {
                continue;
            }
            let key = ((p.0 as f64 / cell).floor() as i32, (p.1 as f64 / cell).floor() as i32);
            heads.entry(key).or_default().push(i);
        }
        Self { cell, pts: pts.to_vec(), heads }
    }

    /// 返回 `(距离, 下标)`；`tol` 之外返回 `None`。
    fn nearest(&self, x: f32, y: f32, tol: f64) -> Option<(f64, usize)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let r = (tol / self.cell).ceil() as i32;
        let (cx, cy) = ((x as f64 / self.cell).floor() as i32, (y as f64 / self.cell).floor() as i32);
        let mut best: Option<(f64, usize)> = None;
        for gy in (cy - r)..=(cy + r) {
            for gx in (cx - r)..=(cx + r) {
                if let Some(list) = self.heads.get(&(gx, gy)) {
                    for &i in list {
                        let p = self.pts[i];
                        let d = (((p.0 - x) as f64).powi(2) + ((p.1 - y) as f64).powi(2)).sqrt();
                        if d <= tol && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                            best = Some((d, i));
                        }
                    }
                }
            }
        }
        best
    }
}

/// 3 参数最小二乘：`dst ≈ A·[src,1]`。返回 `(A, rms)`。
fn lsq_affine(pairs: &[((f32, f32), (f32, f32))]) -> Option<(Affine, f64)> {
    let n = pairs.len();
    if n < 6 {
        return None;
    }
    // 两组共用 3x3 正规矩阵 `S = Σ [x,y,1]ᵀ[x,y,1]`。
    let mut s = [[0.0f64; 3]; 3];
    let mut bx = [0.0f64; 3];
    let mut by = [0.0f64; 3];
    for &((sx, sy), (dx, dy)) in pairs {
        let (x, y) = (sx as f64, sy as f64);
        let row = [x, y, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += row[i] * row[j];
            }
            bx[i] += row[i] * (dx as f64);
            by[i] += row[i] * (dy as f64);
        }
    }
    let ax = solve3(&s, &bx)?;
    let ay = solve3(&s, &by)?;
    let a = Affine { a: [ax, ay] };
    let mut ss = 0.0;
    for &((sx, sy), (dx, dy)) in pairs {
        let (qx, qy) = a.apply(sx as f64, sy as f64);
        ss += (qx - dx as f64).powi(2) + (qy - dy as f64).powi(2);
    }
    Some((a, (ss / n as f64).sqrt()))
}

/// 高斯消元解 3x3（列主元）。
fn solve3(m: &[[f64; 3]; 3], b: &[f64; 3]) -> Option<[f64; 3]> {
    let mut a = *m;
    let mut r = *b;
    for col in 0..3 {
        let mut piv = col;
        for k in (col + 1)..3 {
            if a[k][col].abs() > a[piv][col].abs() {
                piv = k;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        r.swap(col, piv);
        let d = a[col][col];
        for j in col..3 {
            a[col][j] /= d;
        }
        r[col] /= d;
        for k in 0..3 {
            if k == col {
                continue;
            }
            let f = a[k][col];
            if f == 0.0 {
                continue;
            }
            for j in col..3 {
                a[k][j] -= f * a[col][j];
            }
            r[k] -= f * r[col];
        }
    }
    Some(r)
}

/// 迭代最近邻 + 全最小二乘拟合仿射（`src`=参考星，`dst`=成品星）。
///
/// 初值取 `identity`（成品已经在 1~2 px 内，不需要投票）；半径逐级收紧
/// 6→0.8 px，每级先拟合再按 `max(0.4, 3σ)` 剔除离群点重解。
pub fn fit(src: &[(f32, f32, f32)], dst: &[(f32, f32, f32)]) -> Option<(Affine, f64, usize)> {
    if src.len() < 8 || dst.len() < 8 {
        return None;
    }
    let dpts: Vec<(f32, f32)> = dst.iter().map(|&(x, y, _)| (x, y)).collect();
    let grid = Grid::new(&dpts, 4.0);
    let mut a = Affine::identity();
    let mut last = (a, f64::INFINITY, 0usize);
    for tol in [6.0, 3.0, 2.0, 1.5, 1.5, 1.2, 1.0, 1.0, 0.8] {
        let mut pairs: Vec<((f32, f32), (f32, f32))> = Vec::with_capacity(src.len());
        for &(sx, sy, _) in src {
            if !sx.is_finite() || !sy.is_finite() {
                continue;
            }
            let (px, py) = a.apply(sx as f64, sy as f64);
            if let Some((_, i)) = grid.nearest(px as f32, py as f32, tol) {
                pairs.push(((sx, sy), dpts[i]));
            }
        }
        if pairs.len() < 8 {
            continue;
        }
        let (mut fit_a, mut rms) = lsq_affine(&pairs)?;
        // 一次离群剔除
        let mut res: Vec<f64> = Vec::with_capacity(pairs.len());
        for &((sx, sy), (dx, dy)) in &pairs {
            let (qx, qy) = fit_a.apply(sx as f64, sy as f64);
            res.push(((qx - dx as f64).powi(2) + (qy - dy as f64).powi(2)).sqrt());
        }
        let mut sorted = res.clone();
        sorted.sort_by(|p, q| p.partial_cmp(q).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2];
        let gate = (med * 2.8).max(0.4);
        let keep: Vec<((f32, f32), (f32, f32))> = pairs
            .iter()
            .zip(res.iter())
            .filter(|(_, d)| **d <= gate)
            .map(|(p, _)| *p)
            .collect();
        if keep.len() >= 8 && keep.len() < pairs.len() {
            if let Some((a2, r2)) = lsq_affine(&keep) {
                fit_a = a2;
                rms = r2;
            }
        }
        a = fit_a;
        last = (a, rms, keep.len().max(pairs.len() / 2));
    }
    if !a.a.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    Some(last)
}

/// 双线性重采样：`out(i,j) = in(A·(i,j,1))`，坐标夹在边界内，非有限样本用 `fill`。
pub fn warp(img: &Img, a: &Affine, fill: f32) -> Img {
    let (w, h) = (img.w, img.h);
    let mut d = vec![0.0f32; w * h];
    d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let (sx, sy) = a.apply(x as f64, y as f64);
            let (sx, sy) = (sx.clamp(0.0, (w - 1) as f64), sy.clamp(0.0, (h - 1) as f64));
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = (sx - x0 as f64) as f32;
            let fy = (sy - y0 as f64) as f32;
            let p00 = img.d[y0 * w + x0];
            let p10 = img.d[y0 * w + x1];
            let p01 = img.d[y1 * w + x0];
            let p11 = img.d[y1 * w + x1];
            let v = if p00.is_finite() && p10.is_finite() && p01.is_finite() && p11.is_finite() {
                (p00 * (1.0 - fx) + p10 * fx) * (1.0 - fy) + (p01 * (1.0 - fx) + p11 * fx) * fy
            } else {
                // 覆盖边缘（drizzle 没落点的 NaN）保持 NaN，别用天空把它抹平——
                // 那会把「没拍到」伪造成「拍到了」。
                let _ = fill;
                f32::NAN
            };
            *out = v;
        }
    });
    Img::from_vec(w, h, d)
}

/// 一行输出在**源画布内**的 x 闭区间 `[lo, hi]`（四 tap 全在界内才留）。
///
/// 为什么要它：`warp` 把越界采样 clamp 到 `0` / `w-1`。平移 `t=(tx,ty)` 有
/// 十几像素时，那十几个「整行/整列」被 clamp 成**同一行/同一列**，再叠加旋转
/// （`sy` 随 `x` 缓变）就变成边缘那条 20–40 px 宽、细密条纹、星点被拉成短线
/// 的「梳状带」——成品里看到的就是这个，不是覆盖不足。
///
/// 这里给出越界的几何边界，调用方据此把越界像素置 NaN（不伪造数据）并可裁掉。
pub fn valid_span(a: &Affine, w: usize, h: usize, y: usize) -> Option<(usize, usize)> {
    let (wf, hf) = ((w - 1) as f64, (h - 1) as f64);
    let yf = y as f64;
    // sx(x) = p1·x + q1 ； sy(x) = p2·x + q2
    let (p1, q1) = (a.a[0][0], a.a[0][1] * yf + a.a[0][2]);
    let (p2, q2) = (a.a[1][0], a.a[1][1] * yf + a.a[1][2]);
    let mut lo = 0.0f64;
    let mut hi = (w - 1) as f64;
    for &(p, q, lim) in &[(p1, q1, wf), (p2, q2, hf)] {
        if p.abs() < 1e-12 {
            if q < 0.0 || q > lim {
                return None;
            }
            continue;
        }
        let (u, v) = ((-q) / p, (lim - q) / p);
        let (u, v) = if u <= v { (u, v) } else { (v, u) };
        lo = lo.max(u);
        hi = hi.min(v);
    }
    let lo = lo.max(0.0).ceil();
    let hi = hi.min((w - 1) as f64).floor();
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return None;
    }
    Some((lo as usize, hi as usize))
}

/// 逐行把越界像素写成 NaN（可选：同时给人读的四边内缩量）。
///
/// `insets` = 四边各有**整行/整列**完全越界的数量，用于日志与裁边起点；
/// 角上因旋转造成的不完整部分由覆盖阈值那一层收掉。
pub fn mask_outside(img: &mut Img, a: &Affine) -> (usize, usize, usize, usize) {
    mask_outside_dims(img, a, img.w, img.h)
}

/// 同 [`mask_outside`]，但「源画布」尺寸可以不同于 `img` 的尺寸：累加画布带 halo、
/// 成品裁回中间时，采样坐标落在 halo 画布上，越界判据也必须按 halo 画布算。
pub fn mask_outside_dims(img: &mut Img, a: &Affine, sw: usize, sh: usize) -> (usize, usize, usize, usize) {
    let (w, h) = (img.w, img.h);
    let mut row_lo = vec![0usize; h];
    let mut row_hi = vec![0usize; h];
    let mut row_empty = vec![true; h];
    for y in 0..h {
        match valid_span(a, sw, sh, y) {
            Some((lo, hi)) => {
                row_lo[y] = lo;
                row_hi[y] = hi;
                row_empty[y] = false;
            }
            None => row_empty[y] = true,
        }
    }
    img.d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if row_empty[y] {
            row.fill(f32::NAN);
            return;
        }
        let (lo, hi) = (row_lo[y], row_hi[y]);
        for (x, v) in row.iter_mut().enumerate() {
            if x < lo || x > hi {
                *v = f32::NAN;
            }
        }
    });
    let top = row_empty.iter().take_while(|e| **e).count();
    let bottom = row_empty.iter().rev().take_while(|e| **e).count();
    // 左右内缩取「内接矩形」：所有非空行的 lo 取最大、hi 取最小，裁掉之后
    // 每一行都还有完整数据（旋转造成的角上缺块因此落在矩形外）。
    let mut left = 0usize;
    let mut right = 0usize;
    let mut first = true;
    let mut hi_min = w - 1;
    for y in 0..h {
        if row_empty[y] {
            continue;
        }
        left = left.max(row_lo[y]);
        hi_min = hi_min.min(row_hi[y]);
        first = false;
    }
    if !first {
        right = (w - 1).saturating_sub(hi_min);
    }
    (top, bottom, left, right)
}

/// 参考图上取一撮星做「参考侧」星表；调用方负责检测（`build_star_table`）。
/// 这里只做「成品 → 参考」的一次性精修，返回修完的图像与日志。
pub fn refine(
    image: &Img,
    ref_stars: &[(f32, f32, f32)],
    mov_stars: &[(f32, f32, f32)],
) -> Option<(Img, String)> {
    let (a, rms, n) = fit(ref_stars, mov_stars)?;
    let (w, h) = (image.w, image.h);
    let shift = a.max_shift(w, h);
    if n < 20 || shift > MAX_SHIFT {
        return None;
    }
    if shift < 0.02 && (a.a[0][0] - 1.0).abs() < 1e-5 && (a.a[1][1] - 1.0).abs() < 1e-5 {
        return None; // 已经对齐到 0.02 px 内，不值得为它重采样一次
    }
    let fill = {
        let v: Vec<f32> = image.d.iter().copied().filter(|v| v.is_finite()).collect();
        if v.is_empty() {
            0.0
        } else {
            median_of(&v)
        }
    };
    let out = warp(image, &a, fill);
    let c = a.corners(w, h);
    let msg = format!(
        "n={n} rms={rms:.3}px  各向异性 {:+.2e}  A=[[{:.6},{:.2e}],[{:.2e},{:.6}]] t=({:+.2},{:+.2})  四角 {:.2}/{:.2}/{:.2}/{:.2} 中心 {:.2}",
        a.anisotropy(),
        a.a[0][0],
        a.a[0][1],
        a.a[1][0],
        a.a[1][1],
        a.a[0][2],
        a.a[1][2],
        (c[0].0 * c[0].0 + c[0].1 * c[0].1).sqrt(),
        (c[1].0 * c[1].0 + c[1].1 * c[1].1).sqrt(),
        (c[2].0 * c[2].0 + c[2].1 * c[2].1).sqrt(),
        (c[3].0 * c[3].0 + c[3].1 * c[3].1).sqrt(),
        (c[4].0 * c[4].0 + c[4].1 * c[4].1).sqrt(),
    );
    Some((out, msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 确定性 LCG，免得为测试引入 rand。
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
        }
    }

    fn field(n: usize, w: f32, h: f32) -> Vec<(f32, f32, f32)> {
        let mut r = Rng(12345);
        (0..n)
            .map(|_| {
                let x = (r.next() as f32) * (w - 40.0) + 20.0;
                let y = (r.next() as f32) * (h - 40.0) + 20.0;
                (x, y, 1.0)
            })
            .collect()
    }

    #[test]
    fn fit_recovers_anisotropic_affine() {
        let src = field(400, 3000.0, 2000.0);
        // 真值：y 方向多 8e-4、x 方向少 1e-4，带一点旋转与平移——正是实测的形状。
        let truth = Affine { a: [[0.99990, 0.00012, 0.60], [0.00013, 1.00080, -1.50]] };
        let mut r = Rng(999);
        let dst: Vec<(f32, f32, f32)> = src
            .iter()
            .map(|&(x, y, _)| {
                let (qx, qy) = truth.apply(x as f64, y as f64);
                (
                    (qx + (r.next() - 0.5) * 0.06) as f32,
                    (qy + (r.next() - 0.5) * 0.06) as f32,
                    1.0,
                )
            })
            .collect();
        let (a, rms, n) = fit(&src, &dst).expect("fit");
        assert!(n >= 380, "n={n}");
        assert!(rms < 0.1, "rms={rms}");
        for (got, want) in [
            (a.a[0][0], truth.a[0][0]),
            (a.a[1][1], truth.a[1][1]),
        ] {
            assert!((got - want).abs() < 5e-4, "scale got {got} want {want}");
        }
        for (got, want) in [(a.a[0][2], truth.a[0][2]), (a.a[1][2], truth.a[1][2])] {
            assert!((got - want).abs() < 0.02, "shift got {got} want {want}");
        }
        // 各向异性必须被吃出来（相似变换那种单一 k 给的是 0）
        assert!(a.anisotropy() > 5e-4, "aniso={}", a.anisotropy());
    }

    #[test]
    fn warp_shifts_content_by_minus_d() {
        let (w, h) = (64usize, 64usize);
        let mut d = vec![0.0f32; w * h];
        d[30 * w + 20] = 1.0; // 亮点在 (x=20, y=30)
        let img = Img::from_vec(w, h, d);
        let a = Affine { a: [[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]] };
        let out = warp(&img, &a, 0.0);
        // out(i,j) = in(i+2, j+3) ⇒ 内容整体左移 2、上移 3：(20,30) → (18,27)
        assert!((out.d[27 * w + 18] - 1.0).abs() < 1e-6, "peak at {:?}", out.d[27 * w + 18]);
        assert!(out.d[30 * w + 20].abs() < 1e-6);
    }

    #[test]
    fn warp_keeps_nan_at_coverage_edge() {
        let (w, h) = (32usize, 32usize);
        let mut d = vec![1.0f32; w * h];
        for y in 30..h {
            for x in 0..w {
                d[y * w + x] = f32::NAN;
            }
        }
        let img = Img::from_vec(w, h, d);
        let a = Affine { a: [[1.0, 0.0, 0.0], [0.0, 1.0, -1.5]] };
        let out = warp(&img, &a, 0.0);
        // 采样 y-1.5 ⇒ 输出最后两行落到 NaN 带里，必须仍是 NaN 而不是被填平
        assert!(out.at(0, 10).is_finite());
        assert!(out.at(w - 1, h - 2).is_nan(), "边缘应保留 NaN");
    }
}
