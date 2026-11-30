//! Frame-to-frame registration (translation + field rotation + pixel scale).
//!
//! Mirrors the *shape* of `core/drizzle.py::measure_shifts`: detect stars on each
//! frame, vote for a translation, then refine with a least-squares similarity fit
//! `q ~= k*R(theta)*p + u` over all matched pairs. Python uses a length-spectrum
//! matcher to survive 180 deg flips; we only need the well-behaved same-night case
//! (a few px of dither plus a few tenths of a degree of field rotation), so a
//! translation vote followed by nearest-neighbour refinement is enough and much
//! cheaper.

use crate::image::{median_of, Img};

/// A similarity transform taking frame pixel coordinates to the reference frame:
/// `q = k*R(theta)*p + u`.
#[derive(Clone, Copy, Debug)]
pub struct Sim {
    pub ux: f32,
    pub uy: f32,
    pub theta: f32, // degrees
    pub k: f32,
    pub rms: f32,
    pub n: usize,
}

impl Sim {
    pub fn identity() -> Self {
        Self { ux: 0.0, uy: 0.0, theta: 0.0, k: 1.0, rms: 0.0, n: 0 }
    }
    pub fn is_identity(&self) -> bool {
        self.theta.abs() < 1e-6 && (self.k - 1.0).abs() < 1e-7 && self.ux == 0.0 && self.uy == 0.0
    }

    /// Compose two transforms: `self` applied after `b`
    /// (`x -> self(b(x))`).  With `q = k R(theta) p + u` this is
    /// `k = k1 k2`, `theta = theta1 + theta2`, `u = u1 + k1 R(theta1) u2`.
    pub fn compose(&self, b: &Sim) -> Sim {
        let th = self.theta.to_radians();
        let (ct, st) = (th.cos(), th.sin());
        Sim {
            ux: self.ux + self.k * (ct * b.ux - st * b.uy),
            uy: self.uy + self.k * (st * b.ux + ct * b.uy),
            theta: self.theta + b.theta,
            k: self.k * b.k,
            rms: (self.rms * self.rms + b.rms * b.rms).sqrt(),
            n: self.n.min(b.n),
        }
    }

    /// Inverse transform (`self.compose(&self.inverse())` is the identity).
    pub fn inverse(&self) -> Sim {
        let th = self.theta.to_radians();
        let (ct, st) = (th.cos(), th.sin());
        let ki = 1.0 / self.k;
        Sim {
            ux: -ki * (ct * self.ux + st * self.uy),
            uy: -ki * (-st * self.ux + ct * self.uy),
            theta: -self.theta,
            k: ki,
            rms: self.rms,
            n: self.n,
        }
    }
}

/// Sub-pixel, flux-weighted centroids for the given integer seed positions.
/// Returns `(x, y, flux)`; entries that cannot be measured are dropped.
pub fn centroids(img: &Img, stars: &[(usize, usize)], half: usize) -> Vec<(f32, f32, f32)> {
    let h = half as i64;
    let mut out = Vec::with_capacity(stars.len());
    for &(sx, sy) in stars {
        let (mut cx, mut cy) = (sx as f32, sy as f32);
        let mut ok = true;
        for _ in 0..3 {
            let xi = cx.round() as i64;
            let yi = cy.round() as i64;
            if xi - h < 0 || yi - h < 0 || xi + h >= img.w as i64 || yi + h >= img.h as i64 {
                ok = false;
                break;
            }
            // local background from the annulus, then flux-weighted centroid
            let mut ring: Vec<f32> = Vec::with_capacity(64);
            let rin = (h as f32 - 1.5).max(1.0);
            for dy in -h..=h {
                for dx in -h..=h {
                    let r = ((dx * dx + dy * dy) as f32).sqrt();
                    if r >= rin {
                        let v = img.d[((yi + dy) as usize) * img.w + (xi + dx) as usize];
                        if v.is_finite() {
                            ring.push(v);
                        }
                    }
                }
            }
            if ring.len() < 4 {
                ok = false;
                break;
            }
            let bg = median_of(&ring);
            let rmax = (h as f32 - 1.0).max(2.0);
            let (mut sw, mut sxw, mut syw, mut peak) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for dy in -h..=h {
                for dx in -h..=h {
                    let r = ((dx * dx + dy * dy) as f32).sqrt();
                    if r > rmax {
                        continue;
                    }
                    let v = img.d[((yi + dy) as usize) * img.w + (xi + dx) as usize] - bg;
                    if v <= 0.0 {
                        continue;
                    }
                    peak = peak.max(v);
                    sw += v;
                    sxw += v * (xi + dx) as f32;
                    syw += v * (yi + dy) as f32;
                }
            }
            if sw <= 0.0 {
                ok = false;
                break;
            }
            let nx = sxw / sw;
            let ny = syw / sw;
            if !nx.is_finite() || !ny.is_finite() {
                ok = false;
                break;
            }
            cx = nx;
            cy = ny;
            if peak <= 0.0 {
                ok = false;
                break;
            }
        }
        if ok {
            out.push((cx, cy, 1.0));
        }
    }
    out
}

fn vmedian(v: &mut Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    median_of(v)
}

/// Least-squares similarity `q ~= k*R(p) + u` (Umeyama in 2-D, scale free).
fn fit_sim(p: &[(f32, f32)], q: &[(f32, f32)]) -> Option<Sim> {
    let n = p.len();
    if n < 3 {
        return None;
    }
    let (mut px, mut py, mut qx, mut qy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        px += p[i].0 as f64;
        py += p[i].1 as f64;
        qx += q[i].0 as f64;
        qy += q[i].1 as f64;
    }
    let nn = n as f64;
    let (px, py, qx, qy) = (px / nn, py / nn, qx / nn, qy / nn);
    let (mut a, mut b, mut c) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let ux = p[i].0 as f64 - px;
        let uy = p[i].1 as f64 - py;
        let vx = q[i].0 as f64 - qx;
        let vy = q[i].1 as f64 - qy;
        a += ux * ux + uy * uy;
        b += ux * vx + uy * vy;
        c += ux * vy - uy * vx;
    }
    if a <= 1e-12 {
        return None;
    }
    let k = (b * b + c * c).sqrt() / a;
    if !k.is_finite() || k <= 0.0 {
        return None;
    }
    let th = c.atan2(b); // radians
    let (ct, st) = (th.cos(), th.sin());
    let ux = qx - k * (ct * px - st * py);
    let uy = qy - k * (st * px + ct * py);
    // residual
    let mut sr = 0.0f64;
    for i in 0..n {
        let x = k * (ct * p[i].0 as f64 - st * p[i].1 as f64) + ux;
        let y = k * (st * p[i].0 as f64 + ct * p[i].1 as f64) + uy;
        sr += (x - q[i].0 as f64).powi(2) + (y - q[i].1 as f64).powi(2);
    }
    Some(Sim {
        ux: ux as f32,
        uy: uy as f32,
        theta: (th.to_degrees()) as f32,
        k: k as f32,
        rms: (sr / nn).sqrt() as f32,
        n,
    })
}

/// Match `mov` onto `ref` given a translation guess; returns the index pairs.
fn match_pairs(refc: &[(f32, f32, f32)], movc: &[(f32, f32, f32)], sim: &Sim, tol: f32) -> Vec<(usize, usize)> {
    let ct = (sim.theta as f32).to_radians().cos();
    let st = (sim.theta as f32).to_radians().sin();
    let mut pairs = Vec::new();
    let mut used = vec![false; refc.len()];
    for (i, m) in movc.iter().enumerate() {
        let px = sim.k * (ct * m.0 - st * m.1) + sim.ux;
        let py = sim.k * (st * m.0 + ct * m.1) + sim.uy;
        let mut best = (f32::INFINITY, usize::MAX);
        for (j, r) in refc.iter().enumerate() {
            if used[j] {
                continue;
            }
            let d = (r.0 - px).hypot(r.1 - py);
            if d < best.0 {
                best = (d, j);
            }
        }
        if best.1 != usize::MAX && best.0 <= tol {
            used[best.1] = true;
            pairs.push((i, best.1));
        }
    }
    pairs
}

/// Vote for the most common shift after rotating `mov` by `theta`, with no
/// search window: the vote table is a sparse map, so a radius of thousands of
/// pixels costs the same as a small one.  Python's `matchref.align` is
/// translation-free (length-spectrum matching); later nights of the same target
/// are often offset by far more than a dithered frame, and a bounded vote would
/// silently fall back to a bogus placement.
fn vote_all(
    refc: &[(f32, f32, f32)],
    movc: &[(f32, f32, f32)],
    theta: f32,
    k: f32,
    quant: f32,
    max_shift: f32,
) -> (u32, f32, f32) {
    use std::collections::HashMap;
    let nr = refc.len().min(40);
    let nm = movc.len().min(28);
    let (ct, st) = (theta.to_radians().cos(), theta.to_radians().sin());
    let mut votes: HashMap<(i32, i32), u32> = HashMap::with_capacity(nr * nm);
    for mv in movc.iter().take(nm) {
        let mx = k * (ct * mv.0 - st * mv.1);
        let my = k * (st * mv.0 + ct * mv.1);
        for r in refc.iter().take(nr) {
            let dx = r.0 - mx;
            let dy = r.1 - my;
            if dx.abs() > max_shift || dy.abs() > max_shift {
                continue;
            }
            let key = ((dx / quant).round() as i32, (dy / quant).round() as i32);
            *votes.entry(key).or_insert(0) += 1;
        }
    }
    // Score each bin by the votes in its 3x3 neighbourhood: when the assumed
    // angle or scale is a fraction of a step off, the true peak smears over the
    // neighbouring bins, and ranking single bins lets a random spike win.
    let mut best: Option<(u32, f32, f32)> = None;
    for (&(ix, iy), _) in votes.iter() {
        let (mut sum, mut wx, mut wy) = (0u32, 0.0f32, 0.0f32);
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if let Some(m) = votes.get(&(ix + dx, iy + dy)) {
                    sum += *m;
                    wx += (ix + dx) as f32 * *m as f32;
                    wy += (iy + dy) as f32 * *m as f32;
                }
            }
        }
        if sum == 0 {
            continue;
        }
        let better = match best {
            None => true,
            Some((bs, _, _)) => sum > bs,
        };
        if better {
            best = Some((sum, wx / sum as f32 * quant, wy / sum as f32 * quant));
        }
    }
    best.unwrap_or((0, 0.0, 0.0))
}


/// Refine a coarse hypothesis: the vote lands within a few pixels and a percent
/// or so of scale, so the first match radius is deliberately wide and shrinks
/// as the fit improves.
fn refine_sim_wide(refc: &[(f32, f32, f32)], movc: &[(f32, f32, f32)], sim0: Sim) -> Option<Sim> {
    let mut sim = sim0;
    let mut fitted = false;
    for tol in [20.0f32, 12.0, 8.0, 5.0, 3.0, 2.0, 1.5] {
        let pairs = match_pairs(refc, movc, &sim, tol);
        if pairs.len() < 6 {
            continue;
        }
        let p: Vec<(f32, f32)> = pairs.iter().map(|&(i, _)| (movc[i].0, movc[i].1)).collect();
        let q: Vec<(f32, f32)> = pairs.iter().map(|&(_, j)| (refc[j].0, refc[j].1)).collect();
        if let Some(s) = fit_sim(&p, &q) {
            sim = s;
            fitted = true;
        }
    }
    if fitted && sim.n >= 6 { Some(sim) } else { None }
}

/// Sweep rotation (and the given pixel scales) with a sparse translation vote,
/// then refine the strongest hypotheses into a similarity.
fn grid_search(
    refc: &[(f32, f32, f32)],
    movc: &[(f32, f32, f32)],
    scales: &[f32],
    tstep: f32,
    tmax: f32,
    max_shift: f32,
) -> Option<Sim> {
    let mut coarse: Vec<(u32, f32, f32, f32, f32)> = Vec::new();
    for &k0 in scales {
        let mut t = -tmax;
        while t <= tmax + 0.001 {
            let (v, dx, dy) = vote_all(refc, movc, t, k0, 4.0, max_shift);
            coarse.push((v, t, k0, dx, dy));
            t += tstep;
        }
    }
    coarse.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    let mut best: Option<Sim> = None;
    for &(v, theta, k0, sx, sy) in coarse.iter().take(40) {
        if v < 2 {
            break;
        }
        let sim0 = Sim { ux: sx, uy: sy, theta, k: k0, rms: 0.0, n: 0 };
        let Some(sim) = refine_sim_wide(refc, movc, sim0) else { continue };
        let better = match best {
            None => true,
            Some(b) => sim.n > b.n || (sim.n == b.n && sim.rms < b.rms),
        };
        if better {
            best = Some(sim);
        }
    }
    best
}

/// Estimate the transform of `mov` relative to `ref` (both are centroid lists).
///
/// `max_shift` bounds the translation search.  A single translation vote only
/// survives a *sub-0.1 deg* rotation, so the vote is repeated over a rotation
/// grid before a similarity fit refines `theta`, `k` and the shift.  Frames
/// from another night can also differ in pixel scale by a percent or two
/// (focus, reducer, binning), and a scale-blind vote finds *nothing at all*
/// there — Python's triangle matcher searches scale for the same reason, so a
/// second grid over k in 0.96..1.04 is tried whenever the k=1 grid is weak.
pub fn estimate(refc: &[(f32, f32, f32)], movc: &[(f32, f32, f32)], max_shift: f32) -> Option<Sim> {
    if refc.len() < 8 || movc.len() < 8 {
        return None;
    }
    // Fast path: frames from the same night share the pixel scale exactly, and
    // the field rotation of one run is a fraction of a degree.
    let same = grid_search(refc, movc, &[1.0], 1.0, 12.0, max_shift);
    if let Some(s) = same {
        if s.rms <= 1.2 && s.n >= 40 {
            return Some(s);
        }
    }
    // Another night can change the pixel scale (a re-focused or re-binned run,
    // a drizzle master on a finer grid) and the field rotation, so the fallback
    // sweeps the scale family and keeps every hypothesis worth refining.
    let scales: Vec<f32> = (0..9).map(|i| 0.97 + 0.01 * i as f32).collect();
    let wide = grid_search(refc, movc, &scales, 2.0, 12.0, max_shift);
    let mut best = same;
    if let Some(b) = wide {
        let better = match best {
            None => true,
            Some(a) => b.n > a.n || (b.n == a.n && b.rms < a.rms),
        };
        if better {
            best = Some(b);
        }
    }
    // The vote search is weak on cross-night data (a percent or two of pixel
    // scale, a degree of field rotation, a different optical train).  Python
    // answers exactly that with the triangle matcher (`core/trireg.py`, called
    // from `drizzle.py` for frames the fast path rejects), which is invariant
    // to rotation/scale/translation and needs no initial guess.
    let weak = best.as_ref().map_or(true, |s| s.rms > 1.5 || s.n < 40);
    if weak {
        if let Some(t) = estimate_tri(refc, movc) {
            let better = match best {
                None => true,
                Some(a) => t.n > a.n || (t.n == a.n && t.rms < a.rms),
            };
            if better {
                best = Some(t);
            }
        }
    }
    best
}

/// Triangle (asterism) registration — port of Python `core/trireg.py`.
///
/// Python's frame-to-frame gate is `trireg.solve(s_lo=0.98, s_hi=1.02)`.  Real
/// cross-night data measured `k` up to 1.0199 (393-frame O run), i.e. right on
/// that edge, so the gate here is 0.97..1.03 and the acceptance
/// (`n_in >= 15 && rms <= 2.0 px`, as in `core/drizzle.py`) is unchanged.
/// `tol=0.03`, `inlier_px=2.5`, `max_pts=48` are Python's defaults.
pub fn estimate_tri(refc: &[(f32, f32, f32)], movc: &[(f32, f32, f32)]) -> Option<Sim> {
    if refc.len() < 8 || movc.len() < 8 {
        return None;
    }
    let src: Vec<[f64; 2]> = movc.iter().map(|s| [s.0 as f64, s.1 as f64]).collect();
    let dst: Vec<[f64; 2]> = refc.iter().map(|s| [s.0 as f64, s.1 as f64]).collect();
    // Two candidate pools: Python's `k=2` nearest descriptors first (fast and
    // clean), then a wider `k` for fields whose true triangles are crowded out
    // by near-ties — a 178 deg meridian flip plus a 2 % scale change does that
    // on real cross-night data.  The acceptance is identical for both.
    let mut best: Option<crate::tri::TriSolution> = None;
    for kk in [2usize, 8] {
        if let Some(sol) = crate::tri::solve(&src, &dst, None, 48, 0.03, 2.5, 0.97, 1.03, 0.5, 1500, kk)
        {
            if sol.n_in < 15 || sol.rms > 2.0 {
                continue;
            }
            let better = best.as_ref().map_or(true, |b| sol.n_in > b.n_in);
            if better {
                best = Some(sol);
            }
        }
    }
    let sol = best?;
    Some(Sim {
        ux: sol.t[0] as f32,
        uy: sol.t[1] as f32,
        theta: sol.theta_deg as f32,
        k: sol.scale as f32,
        rms: sol.rms as f32,
        n: sol.n_in,
    })
}

// ---------------------------------------------------------------------------
// Hypothesis adjudication: real meridian flip vs. a solver artefact
// ---------------------------------------------------------------------------

impl Sim {
    /// Apply the transform to a pixel coordinate: `q = k*R(theta)*p + u`.
    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        let th = self.theta.to_radians();
        let (ct, st) = (th.cos(), th.sin());
        (self.k * (ct * x - st * y) + self.ux, self.k * (st * x + ct * y) + self.uy)
    }
}

/// How many *held-out* reference stars (excluded from the fit) land within
/// `tol` px of a moving-catalog star under `sim`, and the RMS of those matches.
///
/// This is the only number that can tell a genuine 176 deg meridian flip from a
/// coincidental asterism match: an inlier count is a property of the fit and
/// therefore always looks good, a held-out residual is not.
pub fn holdout_score(
    hold: &[(f32, f32, f32)],
    movc: &[(f32, f32, f32)],
    sim: &Sim,
    tol: f32,
) -> (usize, f32) {
    let inv = sim.inverse();
    let mut n = 0usize;
    let mut s2 = 0.0f32;
    for r in hold {
        let (px, py) = inv.apply(r.0, r.1);
        let mut best = f32::INFINITY;
        for m in movc {
            let d = (m.0 - px) * (m.0 - px) + (m.1 - py) * (m.1 - py);
            if d < best {
                best = d;
            }
        }
        let d = best.sqrt();
        if d <= tol {
            n += 1;
            s2 += d * d;
        }
    }
    let rms = if n > 0 { (s2 / n as f32).sqrt() } else { f32::INFINITY };
    (n, rms)
}

/// Split a reference catalog into a fit set and a held-out set (`i % 3 == 1`).
fn split_hold(n: usize) -> (Vec<usize>, Vec<usize>) {
    let mut fit = Vec::with_capacity(n);
    let mut hold = Vec::with_capacity(n / 3 + 1);
    for i in 0..n {
        if i % 3 == 1 {
            hold.push(i);
        } else {
            fit.push(i);
        }
    }
    (fit, hold)
}

/// The *small-rotation* hypothesis family: the translation vote over
/// `theta +- 12 deg` plus the pixel-scale family, with no triangle fallback.
///
/// [`estimate`] cannot serve here: its triangle matcher searches every rotation,
/// so on a flipped frame it returns the 176 deg solution for *both* hypotheses
/// and there is nothing left to adjudicate.
pub fn estimate_small(
    refc: &[(f32, f32, f32)],
    movc: &[(f32, f32, f32)],
    max_shift: f32,
) -> Option<Sim> {
    if refc.len() < 8 || movc.len() < 8 {
        return None;
    }
    let mut best = grid_search(refc, movc, &[1.0], 1.0, 12.0, max_shift);
    // Cross-night runs change the pixel scale by up to a couple of percent
    // (measured: k = 0.9998 .. 1.0199 over 393 real frames), so the family is
    // 0.97..1.05 rather than Python's 0.98..1.02 frame-to-frame gate.
    let scales: Vec<f32> = (0..9).map(|i| 0.97 + 0.01 * i as f32).collect();
    if let Some(b) = grid_search(refc, movc, &scales, 2.0, 12.0, max_shift) {
        let better = match best {
            None => true,
            Some(a) => b.n > a.n || (b.n == a.n && b.rms < a.rms),
        };
        if better {
            best = Some(b);
        }
    }
    best
}

/// One adjudicated hypothesis for a frame.
#[derive(Clone, Copy, Debug)]
pub struct Hypothesis {
    pub label: &'static str,
    pub sim: Sim,
    /// Held-out matches / RMS (`0`, `inf` when the hypothesis explains nothing).
    pub n_hold: usize,
    pub rms_hold: f32,
}

/// Outcome of the two-hypothesis adjudication for one frame.
#[derive(Clone, Debug)]
pub struct Decision {
    /// `None` when no hypothesis reached the bar — the frame must be dropped.
    pub sim: Option<Sim>,
    pub hyps: Vec<Hypothesis>,
    pub chosen: Option<usize>,
    /// Why the frame was dropped (empty when it was accepted).
    pub reason: String,
}

fn wrap180(d: f32) -> f32 {
    let mut a = d % 360.0;
    if a > 180.0 {
        a -= 360.0;
    }
    if a < -180.0 {
        a += 360.0;
    }
    a
}

impl Decision {
    /// `true` when the accepted solution disagrees with the prior by >90 deg.
    pub fn is_flip(&self, prior_theta: f32) -> bool {
        match &self.sim {
            Some(s) => wrap180(s.theta - prior_theta).abs() > 90.0,
            None => false,
        }
    }
}

/// Decide between the `theta` and `theta + 180 deg` families for one frame.
///
/// Both hypotheses are always solved; the winner is the one with the better
/// **held-out** residual, and a >90 deg disagreement with `prior_theta` (the
/// previous accepted frame, or the reference frame) is only accepted when the
/// flip explains at least 20 held-out stars at <=0.9 px RMS *and* is at least
/// 25 % better than anything the same-side family can offer.  A frame that
/// clears neither bar comes back with `sim: None` and a `reason`, so the caller
/// drops it instead of forcing a 176 deg solution into the canvas.
/// 与 `prior` 无关的那一半：三个假设 + 留出打分 + 冠军选择 + 9 档尺度精修。
/// 全部只依赖 `(refc, movc, max_shift, frame_wh)`，逐帧独立，所以上层可以按帧
/// 并行预计算；`prior_theta` 只在后面那道一致性门里用得到（见 `decide_prepared`）。
#[derive(Clone, Debug)]
pub struct Prep {
    pub hyps: Vec<Hypothesis>,
    pub pick: Option<usize>,
    pub best: Option<Sim>,
    /// `Some(原因)`：原函数里那几种「无解」早退，原样留到 `decide_prepared` 再说。
    pub fail: Option<String>,
}

pub fn prepare(
    refc: &[(f32, f32, f32)],
    movc: &[(f32, f32, f32)],
    max_shift: f32,
    frame_wh: (f32, f32),
) -> Prep {
    let fail = |reason: String, hyps: Vec<Hypothesis>| Prep {
        hyps,
        pick: None,
        best: None,
        fail: Some(reason),
    };
    if refc.len() < 8 || movc.len() < 8 {
        return fail("星点不足（参考/目标 < 8）".to_string(), Vec::new());
    }
    let (fit, hold) = split_hold(refc.len());
    // Degenerate catalogs (a handful of stars) cannot afford a holdout at all.
    let (fitc, holdc): (Vec<(f32, f32, f32)>, Vec<(f32, f32, f32)>) = if fit.len() < 12
        || hold.len() < 8
    {
        (refc.to_vec(), refc.to_vec())
    } else {
        (fit.iter().map(|&i| refc[i]).collect(), hold.iter().map(|&i| refc[i]).collect())
    };

    let mut hyps: Vec<Hypothesis> = Vec::new();
    let push = |label: &'static str, sim: Sim, hyps: &mut Vec<Hypothesis>| {
        let (n_hold, rms_hold) = holdout_score(&holdc, movc, &sim, 1.2);
        hyps.push(Hypothesis { label, sim, n_hold, rms_hold });
    };
    if let Some(s) = estimate_small(&fitc, movc, max_shift) {
        push("theta", s, &mut hyps);
    }
    // theta+180: rotate the moving catalog about the frame centre, solve there,
    // then compose back.  `flip` maps p -> (W,H) - p, i.e. R(180) + centre.
    let flip = Sim {
        ux: frame_wh.0,
        uy: frame_wh.1,
        theta: 180.0,
        k: 1.0,
        rms: 0.0,
        n: 0,
    };
    let movf: Vec<(f32, f32, f32)> =
        movc.iter().map(|c| (flip.ux - c.0, flip.uy - c.1, c.2)).collect();
    if let Some(s) = estimate_small(&fitc, &movf, max_shift) {
        push("theta+180", s.compose(&flip), &mut hyps);
    }
    // The triangle matcher covers arbitrary rotations (a real flip lands on
    // 174..179 deg, not exactly 180) and is kept as its own candidate.
    if let Some(t) = estimate_tri(&fitc, movc) {
        push("三角", t, &mut hyps);
    }
    if hyps.is_empty() {
        return fail("两个假设都无解".to_string(), hyps);
    }

    // Minimum bar for a candidate to be considered at all.
    let usable: Vec<usize> = (0..hyps.len())
        .filter(|&i| hyps[i].n_hold >= 6 && hyps[i].rms_hold <= 1.5)
        .collect();
    if usable.is_empty() {
        let best = hyps
            .iter()
            .max_by(|a, b| a.n_hold.cmp(&b.n_hold))
            .expect("hyps non-empty");
        return fail(
            format!(
                "所有假设留出残差不合格（最好 {} 留出 {}/{}px）",
                best.label,
                best.n_hold,
                fmt2(best.rms_hold)
            ),
            hyps,
        );
    }
    // Winner by held-out residual, then by held-out support.
    let mut pick = usable[0];
    for &i in &usable[1..] {
        let (a, b) = (&hyps[i], &hyps[pick]);
        if a.rms_hold < b.rms_hold - 1e-4
            || ((a.rms_hold - b.rms_hold).abs() <= 1e-4 && a.n_hold > b.n_hold)
        {
            pick = i;
        }
    }

    // Polish the winner on the full catalog, jointly over the scale family so
    // `k` is chosen together with `theta` instead of inherited from the grid.
    let base = hyps[pick].sim;
    let mut best = base;
    let mut best_score = (0usize, f32::INFINITY);
    for i in 0..9 {
        let k0 = 0.97 + 0.01 * i as f32;
        let seed = Sim { k: k0, rms: 0.0, n: 0, ..base };
        let Some(cand) = refine_sim_wide(refc, movc, seed) else { continue };
        if !cand.k.is_finite() || cand.k < 0.97 || cand.k > 1.05 {
            continue;
        }
        let (n_h, rms_h) = holdout_score(&holdc, movc, &cand, 1.2);
        let better = rms_h < best_score.1 - 1e-4
            || ((rms_h - best_score.1).abs() <= 1e-4 && n_h > best_score.0);
        if better {
            best = cand;
            best_score = (n_h, rms_h);
        }
    }
    Prep { hyps, pick: Some(pick), best: Some(best), fail: None }
}

/// `prepare` 之后串行的那一半：对上一帧（或 0）的旋转一致性门 + 最终尺度检查。
/// 逐帧顺序调用即可复现原 `estimate_decided` 的语义与日志文本。
pub fn decide_prepared(prep: Prep, prior_theta: Option<f32>) -> Decision {
    let prior = prior_theta.unwrap_or(0.0);
    let Prep { hyps, pick, best, fail } = prep;
    if let Some(reason) = fail {
        return Decision { sim: None, hyps, chosen: None, reason };
    }
    let pick = pick.expect("prepared pick");
    let best = best.expect("prepared best");
    let usable: Vec<usize> = (0..hyps.len())
        .filter(|&i| hyps[i].n_hold >= 6 && hyps[i].rms_hold <= 1.5)
        .collect();
    // Consistency gate against the previous accepted frame / reference frame.
    if wrap180(hyps[pick].sim.theta - prior).abs() > 90.0 {
        let same_side = usable
            .iter()
            .copied()
            .filter(|&i| wrap180(hyps[i].sim.theta - prior).abs() <= 90.0)
            .min_by(|&a, &b| hyps[a].rms_hold.total_cmp(&hyps[b].rms_hold));
        let strong = hyps[pick].n_hold >= 20 && hyps[pick].rms_hold <= 0.9;
        let better = match same_side {
            Some(j) => hyps[pick].rms_hold <= 0.75 * hyps[j].rms_hold,
            None => true,
        };
        if !strong || !better {
            let rival = same_side
                .map(|j| format!("，同侧最好 {} 留出 {}/{}px", hyps[j].label, hyps[j].n_hold, fmt2(hyps[j].rms_hold)))
                .unwrap_or_else(|| "，同侧无可用假设".to_string());
            let reason = format!(
                "与前一帧旋转差 {:+.1}deg 缺强证据（{} 留出 {}/{}px{rival}）",
                wrap180(hyps[pick].sim.theta - prior),
                hyps[pick].label,
                hyps[pick].n_hold,
                fmt2(hyps[pick].rms_hold)
            );
            return Decision { sim: None, hyps, chosen: None, reason };
        }
    }
    if !best.k.is_finite() {
        return Decision {
            sim: None,
            hyps,
            chosen: None,
            reason: "精修后尺度非有限值".to_string(),
        };
    }
    if !(0.97..=1.05).contains(&best.k) {
        let reason = format!("尺度 {:.4} 超出先验 0.97..1.05", best.k);
        return Decision { sim: None, hyps, chosen: None, reason };
    }
    if best.n < 30 || best.rms > 1.2 {
        let reason = format!("精修失败（匹配 {} rms {:.2}px）", best.n, best.rms);
        return Decision { sim: None, hyps, chosen: None, reason };
    }
    Decision { sim: Some(best), hyps, chosen: Some(pick), reason: String::new() }
}

/// 一次算完两半（老接口）。语义与拆分前逐字相同。
pub fn estimate_decided(
    refc: &[(f32, f32, f32)],
    movc: &[(f32, f32, f32)],
    max_shift: f32,
    frame_wh: (f32, f32),
    prior_theta: Option<f32>,
) -> Decision {
    decide_prepared(prepare(refc, movc, max_shift, frame_wh), prior_theta)
}

fn fmt2(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.2}")
    } else {
        "inf".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(n: usize, w: f32, h: f32, seed0: u32) -> Vec<(f32, f32, f32)> {
        let mut seed = seed0;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / 16777216.0
        };
        (0..n).map(|_| (60.0 + rnd() * (w - 120.0), 60.0 + rnd() * (h - 120.0), 1.0)).collect()
    }

    /// A real meridian flip: the reference is the moving field rotated by
    /// 180 deg about the frame centre.  The `theta+180` hypothesis must win on
    /// the held-out stars even though the prior says "same side".
    #[test]
    fn accepts_real_180_flip_on_holdout() {
        let (w, h) = (2758.0f32, 2204.0f32);
        let mov = field(90, w, h, 987654321);
        let rf: Vec<(f32, f32, f32)> = mov.iter().map(|c| (w - c.0, h - c.1, c.2)).collect();
        let d = estimate_decided(&rf, &mov, 80.0, (w, h), Some(0.0));
        let s = d.sim.expect("flip should be accepted");
        assert!((s.theta.abs() - 180.0).abs() < 1.0, "theta {}", s.theta);
        assert!(d.is_flip(0.0));
        let h0 = d.hyps.iter().find(|x| x.label == "theta+180").expect("flip hypothesis");
        assert!(h0.n_hold >= 20, "held-out support {}", h0.n_hold);
        assert!(h0.rms_hold <= 0.9, "held-out rms {}", h0.rms_hold);
    }

    /// A field that only overlaps partially plus a same-side transform: the
    /// 0 deg family wins, so the frame must not be reported as flipped.
    #[test]
    fn normal_frame_is_not_reported_as_flip() {
        let (w, h) = (2758.0f32, 2204.0f32);
        let mov = field(90, w, h, 24680);
        let (k, th) = (1.0f32, 0.2f32.to_radians());
        let (ux, uy) = (12.5f32, -8.25f32);
        let rf: Vec<(f32, f32, f32)> = mov
            .iter()
            .map(|c| {
                (k * (th.cos() * c.0 - th.sin() * c.1) + ux, k * (th.sin() * c.0 + th.cos() * c.1) + uy, 1.0)
            })
            .collect();
        let d = estimate_decided(&rf, &mov, 64.0, (w, h), Some(0.0));
        let s = d.sim.expect("same-side solution");
        assert!(s.theta.abs() < 2.0, "theta {}", s.theta);
        assert!(!d.is_flip(0.0));
        assert!((s.ux - ux).abs() < 0.2 && (s.uy - uy).abs() < 0.2, "u {} {}", s.ux, s.uy);
    }

    /// The measured k range on real data is 0.9998..1.0199, i.e. the old
    /// 0.98..1.02 gate was saturated: the joint theta/k refine must still
    /// recover a 1.9 % scale change.
    #[test]
    fn recovers_scale_at_prior_edge() {
        let (w, h) = (2758.0f32, 2204.0f32);
        let mov = field(90, w, h, 13579);
        let (k, th) = (1.019f32, 2.0f32.to_radians());
        let (ux, uy) = (30.0f32, -20.0f32);
        let rf: Vec<(f32, f32, f32)> = mov
            .iter()
            .map(|c| {
                (k * (th.cos() * c.0 - th.sin() * c.1) + ux, k * (th.sin() * c.0 + th.cos() * c.1) + uy, 1.0)
            })
            .collect();
        let d = estimate_decided(&rf, &mov, 64.0, (w, h), Some(0.0));
        let s = d.sim.expect("solution at the prior edge");
        assert!((s.k - k).abs() < 2e-3, "k {} vs {}", s.k, k);
        assert!((s.theta - 2.0).abs() < 0.1, "theta {}", s.theta);
    }

    /// Two unrelated catalogs must be dropped with a reason, not forced into
    /// some 176 deg solution.
    #[test]
    fn unrelated_fields_are_dropped_with_reason() {
        let (w, h) = (2758.0f32, 2204.0f32);
        let a = field(90, w, h, 111);
        let b = field(90, w, h, 222);
        let d = estimate_decided(&a, &b, 64.0, (w, h), Some(0.0));
        assert!(d.sim.is_none(), "unrelated fields must not solve");
        assert!(!d.reason.is_empty());
    }

    #[test]
    fn recovers_known_similarity() {
        let mut mov = Vec::new();
        let mut rf = Vec::new();
        let (k, th) = (0.9999f32, 0.12f32.to_radians());
        let (ux, uy) = (7.3f32, -4.25f32);
        for i in 0..40 {
            let x = 20.0 + (i as f32 * 37.0) % 300.0;
            let y = 15.0 + (i as f32 * 53.0) % 200.0;
            mov.push((x, y, 1.0));
            rf.push((
                k * (th.cos() * x - th.sin() * y) + ux,
                k * (th.sin() * x + th.cos() * y) + uy,
                1.0,
            ));
        }
        let s = estimate(&rf, &mov, 40.0).expect("fit");
        assert!((s.ux - ux).abs() < 0.01, "ux {} vs {}", s.ux, ux);
        assert!((s.uy - uy).abs() < 0.01);
        assert!((s.k - k).abs() < 1e-4);
        assert!((s.theta - 0.12).abs() < 5e-3, "theta {}", s.theta);
        assert!(s.rms < 0.01);
    }

    /// A mosaic from another night can be rotated by several degrees; the
    /// single-translation vote alone cannot find that, the rotation sweep must.
    #[test]
    fn recovers_seven_degree_rotation() {
        let mut mov = Vec::new();
        let mut rf = Vec::new();
        let (k, th) = (1.0f32, 7.1f32.to_radians());
        let (ux, uy) = (-41.0f32, 31.0f32);
        for i in 0..60 {
            let x = 200.0 + (i as f32 * 131.0) % 2200.0;
            let y = 150.0 + (i as f32 * 197.0) % 1700.0;
            mov.push((x, y, 1.0));
            rf.push((
                k * (th.cos() * x - th.sin() * y) + ux,
                k * (th.sin() * x + th.cos() * y) + uy,
                1.0,
            ));
        }
        let s = estimate(&rf, &mov, 64.0).expect("fit");
        assert!((s.theta - 7.1).abs() < 0.05, "theta {}", s.theta);
        assert!((s.ux - ux).abs() < 0.05, "ux {}", s.ux);
        assert!((s.uy - uy).abs() < 0.05, "uy {}", s.uy);
        assert!((s.k - 1.0).abs() < 1e-3, "k {}", s.k);
        assert!(s.rms < 0.05, "rms {}", s.rms);
    }

    /// A frame from another night can sit hundreds of pixels away from the
    /// reference pointing; a bounded translation vote returns a spurious peak
    /// there, so the coarse vote must be sparse/unbounded.
    #[test]
    fn recovers_large_offset_and_rotation() {
        let mut mov = Vec::new();
        let mut rf = Vec::new();
        let (k, th) = (1.0003f32, 2.4f32.to_radians());
        let (ux, uy) = (520.0f32, -340.0f32);
        // A lattice would alias onto itself under a one-star shift, so draw the
        // synthetic field from an LCG — real star fields are not periodic.
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / 16777216.0
        };
        for _ in 0..60 {
            let x = 100.0 + rnd() * 2500.0;
            let y = 80.0 + rnd() * 2000.0;
            mov.push((x, y, 1.0));
            rf.push((
                k * (th.cos() * x - th.sin() * y) + ux,
                k * (th.sin() * x + th.cos() * y) + uy,
                1.0,
            ));
        }
        let s = estimate(&rf, &mov, 1650.0).expect("fit");
        assert!((s.theta - 2.4).abs() < 0.05, "theta {}", s.theta);
        assert!((s.ux - ux).abs() < 0.2, "ux {} vs {}", s.ux, ux);
        assert!((s.uy - uy).abs() < 0.2, "uy {} vs {}", s.uy, uy);
        assert!((s.k - k).abs() < 2e-3, "k {}", s.k);
    }
}

pub fn _unused(v: &mut Vec<f32>) -> f32 {
    vmedian(v)
}
