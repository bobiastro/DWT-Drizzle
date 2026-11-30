//! Star table and per-frame PSF size measurement.
//!
//! The Python pipeline uses `photutils` (`DAOStarFinder` + `fit_fwhm`'s
//! circular-Gaussian Levenberg-Marquardt fit). Here we use a deterministic
//! equivalent that only has to be *relative*: the weights consume
//! `C_i = fwhm_median / fwhm_i` and `S_i = sigma_median / sigma_i`, both of which
//! are invariant under a global scale factor of the estimator.

use crate::image::{gaussian_filter, median_of, Img};
use rayon::prelude::*;

pub const FWHM_GUESS: f32 = 6.0;

/// Detects isolated stars on the reference image; returns integer (x, y) pixels.
pub fn build_star_table(sref: &Img, n_star: usize, margin: usize, iso_px: f32) -> Vec<(usize, usize)> {
    if sref.w < 2 * margin + 8 || sref.h < 2 * margin + 8 {
        return Vec::new();
    }
    let sky = median_of(&sref.d);
    // `nz` 只在下面对 `DWT_RS_DEBUG` 的诊断行里用到。它要一次 600 万元素的
    // copy + abs + O(n) select（实测 0.08–0.15 s/帧，393 帧就是 30–60 s），
    // 所以只在真要打印时才算。
    let debug = std::env::var("DWT_RS_DEBUG").is_ok();
    let nz = if debug {
        let dev: Vec<f32> = sref.d.iter().map(|v| (v - sky).abs()).collect();
        1.4826 * median_of(&dev)
    } else {
        0.0
    };
    // DAOStarFinder works on a background-subtracted image; the raw sky here is
    // ~25x the noise, so without this every pixel would clear a 5 sigma cut.
    let bg = crate::image::box_filter(sref, 31);
    let mut hp = sref.clone();
    for p in 0..hp.d.len() {
        hp.d[p] = sref.d[p] - bg.d[p];
    }
    let smooth = gaussian_filter(&hp, FWHM_GUESS / 2.3548);
    // DAOStarFinder thresholds the *convolved* image: smoothing averages the noise
    // down while the matched-filter peak survives, so the raw-frame sigma is the
    // wrong yardstick (it hides ~3/4 of the table on these frames).
    let smed = median_of(&smooth.d);
    let sdev: Vec<f32> = smooth.d.iter().map(|v| (v - smed).abs()).collect();
    let nz_smooth = 1.4826 * median_of(&sdev);
    let thresh = 5.0 * nz_smooth;
    let mut peak_max = f32::NEG_INFINITY;
    for v in &sref.d {
        if *v > peak_max {
            peak_max = *v;
        }
    }
    let local = crate::image::max_filter(&smooth, 5);
    let mut cand: Vec<(f32, usize, usize)> = Vec::new();
    for y in margin..sref.h - margin {
        for x in margin..sref.w - margin {
            let v = smooth.at(y, x);
            if v < thresh || v < local.at(y, x) {
                continue;
            }
            if sref.at(y, x) >= 0.8 * peak_max {
                continue; // saturated core
            }
            cand.push((v, x, y));
        }
    }
    if debug {
        eprintln!("[table] sky={sky:.4e} nz={nz:.4e} thresh={thresh:.4e} peak_max={peak_max:.4e} cand={}", cand.len());
        let mut top = cand.clone();
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (v, x, y) in top.iter().take(5) {
            eprintln!("   top v={v:.4e} at ({x},{y}) raw={:.4e}", sref.at(*y, *x));
        }
    }
    cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<(usize, usize)> = Vec::new();
    let iso2 = iso_px * iso_px;
    for (_, x, y) in cand {
        if kept.len() >= n_star {
            break;
        }
        let ok = kept.iter().all(|(kx, ky)| {
            let dx = *kx as f32 - x as f32;
            let dy = *ky as f32 - y as f32;
            dx * dx + dy * dy >= iso2
        });
        if ok {
            kept.push((x, y));
        }
    }
    kept
}

/// Circular-Gaussian model fit on a 33x33 patch, returned as FWHM in pixels.
///
/// `photutils.psf.fit_fwhm` fits `B + A*exp(-r^2/2s^2)` with a **free centre**
/// (Levenberg-Marquardt over flux, x_0, y_0 and fwhm).  Pinning the centre to
/// the window middle -- which is what this function used to do -- measures the
/// *dither*, not the PSF: a star wanders up to +-20 px between the HFG1-3 O
/// exposures, so a pinned window sits on the star's wing and the fit answers
/// 7-40 px where the frame truth is 3.0 px.  The median of those numbers
/// (`[C] 120 星 FWHM 中位 13.74px`) then set `sigma_psf` 4.5x too wide and every
/// downstream weight inherited the error (over-smoothed product).
///
/// This is now the same five-parameter fit as photutils, seeded from the
/// parabolic peak of the patch, so `search` (per-frame recentring) is only a
/// convergence accelerator instead of a correctness requirement.
fn fwhm_at(img: &Img, x: usize, y: usize, half: usize) -> Option<f32> {
    let (x, y) = (x as isize, y as isize);
    let r = half as isize;
    if x - r < 0 || y - r < 0 || x + r >= img.w as isize || y + r >= img.h as isize {
        return None;
    }
    let n = (2 * r + 1) as usize;
    let mut p = vec![0.0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            p[j * n + i] = img.at((y - r + j as isize) as usize, (x - r + i as isize) as usize);
        }
    }
    // annulus background (13 <= rr <= 16), as in `_fwhm_each`
    let mut ann: Vec<f32> = Vec::new();
    for k in 0..n * n {
        let (i, j) = (k % n, k / n);
        let dx = i as f32 - r as f32;
        let dy = j as f32 - r as f32;
        let rr = (dx * dx + dy * dy).sqrt();
        if (13.0..=16.0).contains(&rr) {
            ann.push(p[k]);
        }
    }
    if ann.len() < 8 {
        return None;
    }
    let bg = median_of(&ann);
    for v in &mut p {
        *v -= bg;
    }
    // noise from the annulus between 8 and 13 px
    let mut outer: Vec<f32> = Vec::new();
    for k in 0..n * n {
        let (i, j) = (k % n, k / n);
        let dx = i as f32 - r as f32;
        let dy = j as f32 - r as f32;
        let rr = (dx * dx + dy * dy).sqrt();
        if (8.0..13.0).contains(&rr) {
            outer.push(p[k]);
        }
    }
    let m = median_of(&outer);
    let dev: Vec<f32> = outer.iter().map(|q| (q - m).abs()).collect();
    let noise = (1.4826 * median_of(&dev)).max(1e-12);

    // ---- seed: parabolic sub-pixel peak + a coarse sigma scan --------------
    let (mut cx, mut cy) = subpixel_peak(&p, n);
    let mut best = (f64::INFINITY, 1.3f32, 0.0f64, 0.0f64);
    for step in 0..22 {
        let sigma = 0.45 * (1.13f32).powi(step); // 0.45 .. ~7.4 px
        if let Some((a, b, c2)) = linear_amp(&p, n, cx, cy, sigma) {
            if c2 < best.0 {
                best = (c2, sigma, a, b);
            }
        }
    }
    if !best.0.is_finite() {
        return None;
    }
    let mut sigma = best.1;
    let mut a = best.2;
    let mut b = best.3;
    let mut chi = best.0;

    // ---- five-parameter Levenberg-Marquardt (A, B, cx, cy, sigma) ----------
    let mut lambda = 1e-3f64;
    for _ in 0..48 {
        let inv = 1.0 / (2.0 * sigma * sigma);
        let s2 = (sigma * sigma) as f64;
        let mut jtj = [[0.0f64; 5]; 5];
        let mut jtr = [0.0f64; 5];
        for k in 0..n * n {
            let (i, j) = (k % n, k / n);
            let dx = i as f32 - cx;
            let dy = j as f32 - cy;
            let q = dx * dx + dy * dy;
            let g = (-q * inv).exp() as f64;
            let jac = [
                g,
                1.0,
                a * g * dx as f64 / s2,
                a * g * dy as f64 / s2,
                a * g * q as f64 / (s2 * sigma as f64),
            ];
            let res = p[k] as f64 - (b + a * g);
            for u in 0..5 {
                jtr[u] += jac[u] * res;
                for v in u..5 {
                    jtj[u][v] += jac[u] * jac[v];
                }
            }
        }
        for u in 0..5 {
            for v in 0..u {
                jtj[u][v] = jtj[v][u];
            }
        }
        // column scaling keeps the 5x5 solve conditioned (A ~ 1e-2, cx ~ 16)
        let mut d = [1.0f64; 5];
        for u in 0..5 {
            d[u] = jtj[u][u].abs().sqrt().max(1e-12);
        }
        let mut mm = [[0.0f64; 5]; 5];
        let mut rhs = [0.0f64; 5];
        for u in 0..5 {
            rhs[u] = jtr[u] / d[u];
            for v in 0..5 {
                mm[u][v] = jtj[u][v] / (d[u] * d[v]);
            }
            mm[u][u] += lambda;
        }
        let Some(sol) = solve5(mm, rhs) else { break };
        let step = [
            sol[0] / d[0],
            sol[1] / d[1],
            sol[2] / d[2],
            sol[3] / d[3],
            sol[4] / d[4],
        ];
        let na = a + step[0];
        let nb = b + step[1];
        let ncx = (cx + (step[2] as f32).clamp(-2.0, 2.0)).clamp(2.0, (n - 3) as f32);
        let ncy = (cy + (step[3] as f32).clamp(-2.0, 2.0)).clamp(2.0, (n - 3) as f32);
        let nsig = (sigma + (step[4] as f32).clamp(-0.5, 0.5)).clamp(0.35, 15.0);
        if !(na.is_finite() && nb.is_finite() && nsig.is_finite()) {
            break;
        }
        if na <= 0.0 {
            lambda *= 6.0;
            if lambda > 1e7 {
                break;
            }
            continue;
        }
        let nchi = chi2_model(&p, n, na, nb, ncx, ncy, nsig);
        if nchi.is_finite() && nchi < chi {
            let gain = (chi - nchi) / chi.max(1e-30);
            a = na;
            b = nb;
            cx = ncx;
            cy = ncy;
            sigma = nsig;
            chi = nchi;
            lambda = (lambda * 0.4).max(1e-9);
            if gain < 1e-9 {
                break;
            }
        } else {
            lambda *= 6.0;
            if lambda > 1e7 {
                break;
            }
        }
    }

    if !chi.is_finite() || !(sigma > 0.0) || !a.is_finite() || a <= 0.0 {
        return None;
    }
    // photutils 的 `fit_fwhm` 没有额外的振幅门限，只由调用方筛 0.5<v<40；
    // 加了门限会把"窗边被截断"的伪影值丢掉，与 Python 的 C 就对不上了。
    let _ = b;
    if std::env::var("DWT_RS_NO_AMP_GATE").is_err() && a < 3.0 * noise as f64 {
        return None;
    }
    Some(2.3548 * sigma)
}

/// Parabolic sub-pixel peak of the patch: brightest pixel plus a 2D parabola
/// through its 3x3 neighbourhood, each axis clipped to +-0.5 px.
fn subpixel_peak(p: &[f32], n: usize) -> (f32, f32) {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for k in 0..n * n {
        if p[k] > bv {
            bv = p[k];
            bi = k;
        }
    }
    let (i, j) = (bi % n, bi / n);
    if i == 0 || j == 0 || i + 1 >= n || j + 1 >= n {
        return (i as f32, j as f32);
    }
    let dx = parab_offset(p[j * n + i - 1], bv, p[j * n + i + 1]);
    let dy = parab_offset(p[(j - 1) * n + i], bv, p[(j + 1) * n + i]);
    (i as f32 + dx, j as f32 + dy)
}

/// Offset of a 1D parabola vertex through (lo, mid, hi), clipped to +-0.5 px.
fn parab_offset(lo: f32, mid: f32, hi: f32) -> f32 {
    let den = lo - 2.0 * mid + hi;
    if den.abs() < 1e-20 {
        return 0.0;
    }
    let d = 0.5 * (lo - hi) / den;
    if d.is_finite() {
        d.clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// Closed-form amplitude/background for a fixed centre and sigma.
fn linear_amp(p: &[f32], n: usize, cx: f32, cy: f32, sigma: f32) -> Option<(f64, f64, f64)> {
    let inv = 1.0 / (2.0 * sigma * sigma);
    let (mut sgg, mut sg, mut s1, mut sgp, mut sp) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut gs = vec![0.0f32; n * n];
    for k in 0..n * n {
        let (i, j) = (k % n, k / n);
        let dx = i as f32 - cx;
        let dy = j as f32 - cy;
        let g = (-(dx * dx + dy * dy) * inv).exp();
        gs[k] = g;
        let g = g as f64;
        let v = p[k] as f64;
        sgg += g * g;
        sg += g;
        s1 += 1.0;
        sgp += g * v;
        sp += v;
    }
    let det = sgg * s1 - sg * sg;
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    let a = (sgp * s1 - sg * sp) / det;
    let b = (sgg * sp - sgp * sg) / det;
    if !(a.is_finite() && b.is_finite()) || a <= 0.0 {
        return None;
    }
    let mut chi2 = 0.0f64;
    for k in 0..n * n {
        let d = p[k] as f64 - (b + a * gs[k] as f64);
        chi2 += d * d;
    }
    Some((a, b, chi2))
}

fn chi2_model(p: &[f32], n: usize, a: f64, b: f64, cx: f32, cy: f32, sigma: f32) -> f64 {
    let inv = 1.0 / (2.0 * sigma * sigma);
    let mut chi2 = 0.0f64;
    for k in 0..n * n {
        let (i, j) = (k % n, k / n);
        let dx = i as f32 - cx;
        let dy = j as f32 - cy;
        let g = (-(dx * dx + dy * dy) * inv).exp() as f64;
        let d = p[k] as f64 - (b + a * g);
        chi2 += d * d;
    }
    chi2
}

/// Gaussian elimination with partial pivoting on a 5x5 system.
fn solve5(mut m: [[f64; 5]; 5], mut v: [f64; 5]) -> Option<[f64; 5]> {
    for col in 0..5 {
        let mut piv = col;
        for row in col + 1..5 {
            if m[row][col].abs() > m[piv][col].abs() {
                piv = row;
            }
        }
        if m[piv][col].abs() < 1e-14 || !m[piv][col].is_finite() {
            return None;
        }
        if piv != col {
            m.swap(piv, col);
            v.swap(piv, col);
        }
        let d = m[col][col];
        for row in col + 1..5 {
            let f = m[row][col] / d;
            if f == 0.0 {
                continue;
            }
            for c in col..5 {
                m[row][c] -= f * m[col][c];
            }
            v[row] -= f * v[col];
        }
    }
    let mut out = [0.0f64; 5];
    for row in (0..5).rev() {
        let mut s = v[row];
        for c in row + 1..5 {
            s -= m[row][c] * out[c];
        }
        out[row] = s / m[row][row];
        if !out[row].is_finite() {
            return None;
        }
    }
    Some(out)
}

/// Python's per-frame recentring (`measure_fwhm_frame(..., search=N)`).
///
/// Takes the brightest pixel inside `x +- (half+search)`, `y +- (half+search)`
/// and centres the fit window on it, so an un-registered dither does not turn a
/// PSF fit into an 8 px artefact. Falls back to the seed coordinate when the
/// shifted window would leave the image.
pub fn recenter_brightest(
    img: &Img,
    x: usize,
    y: usize,
    half: usize,
    search: usize,
) -> (usize, usize) {
    if search == 0 {
        return (x, y);
    }
    let x0 = x.saturating_sub(half + search);
    let y0 = y.saturating_sub(half + search);
    let x1 = (x + half + search + 1).min(img.w);
    let y1 = (y + half + search + 1).min(img.h);
    let mut best = f32::NEG_INFINITY;
    let (mut bx, mut by) = (x, y);
    for yy in y0..y1 {
        for xx in x0..x1 {
            let v = img.at(yy, xx);
            if v > best {
                best = v;
                bx = xx;
                by = yy;
            }
        }
    }
    if bx < half || by < half || bx + half >= img.w || by + half >= img.h {
        (x, y)
    } else {
        (bx, by)
    }
}

/// Median FWHM over the star table, in pixels (`NaN` when nothing fits).
pub fn measure_fwhm(img: &Img, stars: &[(usize, usize)], half: usize) -> f32 {
    measure_fwhm_search(img, stars, half, 0)
}

/// [`measure_fwhm`] with Python's per-frame recentring (`search` px first).
pub fn measure_fwhm_search(
    img: &Img,
    stars: &[(usize, usize)],
    half: usize,
    search: usize,
) -> f32 {
    // Stars are independent, so spread them over the rayon pool — unless the
    // caller already runs one frame per worker (`set_seq_filters(true)`), in
    // which case an inner `par_iter` just steals the outer parallelism.
    let one = |&(x, y): &(usize, usize)| -> Option<f32> {
        // python's `kut` drops stars whose *seed* window already leaves the frame
        if x < half || y < half || x + half >= img.w || y + half >= img.h {
            return None;
        }
        let (cx, cy) = recenter_brightest(img, x, y, half, search);
        let v = fwhm_at(img, cx, cy, half)?;
        if v.is_finite() && v > 0.5 && v < 40.0 { Some(v) } else { None }
    };
    let vals: Vec<f32> = if crate::image::seq_filters() {
        stars.iter().filter_map(one).collect()
    } else {
        stars.par_iter().filter_map(one).collect()
    };
    if std::env::var("DWT_RS_DEBUG").is_ok() {
        eprintln!("  kept {} of {} stars", vals.len(), stars.len());
    }
    if vals.is_empty() {
        f32::NAN
    } else {
        median_of(&vals)
    }
}

/// Per-star FWHM, aligned with `stars` (`NaN` where the fit failed).
/// Python's `measure_fwhm_each` — used by `--sharp-tiles`, which needs the
/// spatial distribution, not just the frame median.
pub fn measure_fwhm_each(
    img: &Img,
    stars: &[(usize, usize)],
    half: usize,
    search: usize,
) -> Vec<f32> {
    stars
        .par_iter()
        .map(|&(x, y)| {
            if x < half || y < half || x + half >= img.w || y + half >= img.h {
                return f32::NAN;
            }
            let (cx, cy) = recenter_brightest(img, x, y, half, search);
            match fwhm_at(img, cx, cy, half) {
                Some(v) if v.is_finite() && v > 0.5 && v < 40.0 => v,
                _ => f32::NAN,
            }
        })
        .collect()
}

/// Background noise sigma used for the `S` term (`_noise_sigma` in `core/pws.py`):
/// robust sigma of first differences on a 2x2 subsample, scaled by 1/sqrt(2).
pub fn noise_sigma(img: &Img) -> f32 {
    let mut diffs: Vec<f32> = Vec::new();
    let mut y = 0usize;
    while y + 2 < img.h {
        let mut x = 0usize;
        while x < img.w {
            diffs.push(img.at(y + 2, x) - img.at(y, x));
            x += 2;
        }
        y += 2;
    }
    if diffs.is_empty() {
        return f32::NAN;
    }
    let med = median_of(&diffs);
    let dev: Vec<f32> = diffs.iter().map(|v| (v - med).abs()).collect();
    1.4826 * median_of(&dev) / std::f32::consts::SQRT_2
}

/// 逐星二阶矩 → 帧级长轴方差 λ1 与长轴方向（core/pws.py:_trail_each 移植）
///
/// 口径固定为 TRAIL_AP×σ_psf；背景取 `rr >= max(r_ap, half-2)` 的环带中位，
/// 圆孔外的像素置 0（不是负值），故负噪声不会把矩拉偏。
pub const TRAIL_AP: f32 = 3.7;

pub fn measure_trail(img: &Img, stars: &[(usize, usize)], sigma_psf: f32) -> (f32, f32) {
    let r_ap = TRAIL_AP * sigma_psf.max(0.5);
    let half = (r_ap.ceil() as usize) + 3;
    let (h, w) = (img.h, img.w);
    let n = 2 * half + 1;
    let mut rr = vec![0.0f32; n * n];
    let mut xx = vec![0.0f32; n * n];
    let mut yy = vec![0.0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            let dx = i as f32 - half as f32;
            let dy = j as f32 - half as f32;
            xx[j * n + i] = dx;
            yy[j * n + i] = dy;
            rr[j * n + i] = (dx * dx + dy * dy).sqrt();
        }
    }
    let ap: Vec<bool> = rr.iter().map(|v| *v <= r_ap).collect();
    let bmax = r_ap.max(half as f32 - 2.0);
    let border: Vec<bool> = rr.iter().map(|v| *v >= bmax).collect();
    let mut l1s: Vec<f32> = Vec::new();
    let (mut vx, mut vy) = (0.0f64, 0.0f64);
    for &(xi, yi) in stars {
        let xi = xi as i64;
        let yi = yi as i64;
        let hh = half as i64;
        if xi - hh < 0 || yi - hh < 0 || xi + hh >= w as i64 || yi + hh >= h as i64 {
            continue;
        }
        let mut b = vec![0.0f64; n * n];
        let mut bbuf: Vec<f32> = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let v = img.d[(yi as usize + j - half) * w + (xi as usize + i - half)] as f64;
                b[j * n + i] = v;
                if border[j * n + i] {
                    bbuf.push(v as f32);
                }
            }
        }
        let bg = if bbuf.is_empty() { 0.0 } else { median_of(&bbuf) as f64 };
        let mut tot = 0.0f64;
        for k in 0..n * n {
            if ap[k] {
                let v = (b[k] - bg).max(0.0);
                b[k] = v;
                tot += v;
            } else {
                b[k] = 0.0;
            }
        }
        if tot <= 0.0 {
            continue;
        }
        let mut mx = 0.0f64;
        let mut my = 0.0f64;
        let mut mxy = 0.0f64;
        for k in 0..n * n {
            let x = xx[k] as f64;
            let y = yy[k] as f64;
            mx += b[k] * x * x;
            my += b[k] * y * y;
            mxy += b[k] * x * y;
        }
        mx /= tot;
        my /= tot;
        mxy /= tot;
        let tr = mx + my;
        let det = mx * my - mxy * mxy;
        let disc = (tr * tr / 4.0 - det).max(0.0);
        l1s.push((tr / 2.0 + disc.sqrt()) as f32);
        vx += mx - my;
        vy += 2.0 * mxy;
    }
    if l1s.is_empty() {
        return (f32::NAN, f32::NAN);
    }
    (median_of(&l1s), 0.5 * (vy as f32).atan2(vx as f32))
}

#[cfg(test)]
mod fwhm_tests {
    use super::*;

    /// 合成一个圆形高斯星，中心可任意偏离窗口中心（模拟帧间抖动/指向漂移）。
    fn synth(w: usize, h: usize, cx: f32, cy: f32, sigma: f32, amp: f32, sky: f32) -> Img {
        let mut img = Img::new(w, h);
        for yy in 0..h {
            for xx in 0..w {
                let dx = xx as f32 - cx;
                let dy = yy as f32 - cy;
                img.d[yy * w + xx] =
                    sky + amp * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
            }
        }
        img
    }

    /// 回归（P1 根因）：旧的 `fwhm_at` 把高斯中心钉死在窗口中心
    /// (`let (cx, cy) = (0.0f32, 0.0f32)`)，星点偏 4–5px 就被读成 9–40px
    /// （真值 2.9px）。自由中心拟合必须让「偏心」和「居中」读到同一个 FWHM。
    #[test]
    fn fwhm_tracks_an_offset_star() {
        let truth = 2.9f32;
        let sigma = truth / 2.3548;
        let centred = synth(64, 64, 32.0, 32.0, sigma, 1.0, 0.01);
        let offset = synth(64, 64, 32.0 + 4.0, 32.0 - 5.0, sigma, 1.0, 0.01);
        let f_c = fwhm_at(&centred, 32, 32, 16).expect("居中星必须测得出");
        let f_o = fwhm_at(&offset, 32, 32, 16).expect("偏心星必须测得出");
        assert!((f_c - truth).abs() < 0.3, "居中星 FWHM={f_c}，真值 {truth}");
        assert!((f_o - truth).abs() < 0.3, "偏心星 FWHM={f_o}，真值 {truth}");
        assert!((f_o - f_c).abs() < 0.3, "偏心 {f_o} 与居中 {f_c} 差得太多");
    }

    /// 不同 σ 的星必须单调可分（权重 C=fwhm_med/fwhm_i 依赖这一点）。
    #[test]
    fn fwhm_is_monotone_in_sigma() {
        let mut last = 0.0f32;
        for sigma in [0.9f32, 1.2, 1.6, 2.1, 2.8] {
            let img = synth(64, 64, 30.5, 33.5, sigma, 1.0, 0.01);
            let f = fwhm_at(&img, 32, 32, 16).expect("star");
            let want = sigma * 2.3548;
            assert!((f - want).abs() < 0.25, "σ={sigma}: FWHM={f}，期望 {want}");
            assert!(f > last, "σ={sigma}: FWHM 不单调 ({f} <= {last})");
            last = f;
        }
    }

    /// 窗口里混进 NaN 像素（坏像素/饱和标记）时不许 panic。
    #[test]
    fn fwhm_survives_nan_pixels() {
        let mut img = synth(64, 64, 32.0, 32.0, 1.2, 1.0, 0.01);
        img.d[32 * 64 + 32] = f32::NAN;
        img.d[10 * 64 + 10] = f32::NAN;
        let _ = fwhm_at(&img, 32, 32, 16);
    }
}
