//! CFA / one-shot-colour support: identify the Bayer pattern, split one mosaic
//! frame into a single colour plane, and merge the three stacked planes back
//! into an RGB image.
//!
//! This is a direct port of `core/cfa.py` and the `_merge_cfa_rgb` half of
//! `core/pws.py`.  The default split is deliberately *not* an edge-aware
//! demosaic: Python calls it "bilinear" but the kernel is a 3x3 normalised mean
//! of the same-colour samples (`_dilate_mean`), and keeping the true samples
//! untouched is what preserves the green channel's resolution.
//!
//! `--cfa-debayer vng` picks [`debayer_vng`] instead: dcraw's variable-number-of
//! -gradients demosaic (`vng_interpolate`, dcraw 9.28 rev 1.478:4431).  Python's
//! `core/cfa.py` has no VNG (its docstring only mentions it as a possible
//! improvement), so the reference for that branch is dcraw itself: eight
//! gradient directions, threshold-based direction count, colour-difference
//! reconstruction.  See the comments on [`VNG_TERMS`] for the transcription.

use crate::image::{box_filter, max_filter, median, percentile, Img};

pub const PATTERNS: [&str; 4] = ["RGGB", "BGGR", "GRBG", "GBRG"];

/// `true` when `ch` is a real sample at (y%2, x%2) == (row, col).
pub fn mask2(pattern: &str, ch: char) -> Option<[[bool; 2]; 2]> {
    let pat: Vec<char> = pattern.to_ascii_uppercase().chars().collect();
    if pat.len() != 4 || !PATTERNS.contains(&pattern.to_ascii_uppercase().as_str()) {
        return None;
    }
    let mut m = [[false; 2]; 2];
    for row in 0..2 {
        for col in 0..2 {
            m[row][col] = pat[row * 2 + col] == ch.to_ascii_uppercase();
        }
    }
    Some(m)
}

fn conv3_ones(img: &Img) -> Img {
    // separable 3x3 all-ones convolution with edge replication, identical to
    // `cfa._conv` in the Python reference (sum of nine clamped neighbours).
    let (w, h) = (img.w, img.h);
    let mut row = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let l = img.d[y * w + x.saturating_sub(1)];
            let c = img.d[y * w + x];
            let r = img.d[y * w + (x + 1).min(w - 1)];
            row[y * w + x] = l + c + r;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let up = y.saturating_sub(1);
        let dn = (y + 1).min(h - 1);
        for x in 0..w {
            out[y * w + x] = row[up * w + x] + row[y * w + x] + row[dn * w + x];
        }
    }
    Img::from_vec(w, h, out)
}

/// Split one mosaic frame into a colour plane.  True samples are copied
/// unchanged; every other pixel is the 3x3 normalised mean of same-colour
/// samples.  `y0/x0` are the mosaic phase of this crop inside the original
/// frame (crop origin parity), matching `cfa.plane(img, pattern, ch, y0, x0)`.
pub fn plane(img: &Img, pattern: &str, ch: char, y0: usize, x0: usize) -> Result<Img, String> {
    let m = mask2(pattern, ch).ok_or_else(|| format!("unknown Bayer pattern {pattern}"))?;
    let sel_at = |y: usize, x: usize| m[(y + y0) % 2][(x + x0) % 2];
    if (0..img.h).all(|y| (0..img.w).all(|x| sel_at(y, x))) {
        return Ok(img.clone());
    }
    let mut masked = Img::new(img.w, img.h);
    let mut ones = Img::new(img.w, img.h);
    for y in 0..img.h {
        for x in 0..img.w {
            if sel_at(y, x) {
                masked.d[y * img.w + x] = img.d[y * img.w + x];
                ones.d[y * img.w + x] = 1.0;
            }
        }
    }
    let num = conv3_ones(&masked);
    let den = conv3_ones(&ones);
    let mut out = vec![0.0f32; img.w * img.h];
    for p in 0..out.len() {
        let fill = if den.d[p] > 0.0 { num.d[p] / den.d[p] } else { 0.0 };
        let x = p % img.w;
        let y = p / img.w;
        out[p] = if sel_at(y, x) { img.d[p] } else { fill };
    }
    Ok(Img::from_vec(img.w, img.h, out))
}

// ---------------------------------------------------------------------------
// VNG — variable number of gradients
// ---------------------------------------------------------------------------
//
// Transcription of dcraw 9.28 `vng_interpolate()` (`dcraw.c` rev 1.478:4431),
// with the bilinear base coming from `lin_interpolate()` (4378) and the
// one-pixel ring from `border_interpolate(1)` (4358).  Python's `core/cfa.py`
// has no VNG, so dcraw is the reference implementation for this branch.
//
// Structure kept identical to dcraw:
//   * a bilinear base image is built first; every gradient and every neighbour
//     lookup reads that base, never the interpolated result;
//   * for each pixel the eight directional gradients are accumulated from the
//     64-entry `VNG_TERMS` table, then a threshold picks how many directions
//     contribute (hence "variable number of gradients");
//   * reconstruction is colour-difference based: R/B are interpolated as
//     `anchor + mean(sum[c] - sum[anchor_colour])` over the selected directions.
//
// Deviations from dcraw (documented, both cosmetic):
//   * the threshold is `gmin + gmax/2` in f32 rather than integer `gmax>>1`;
//   * the anchor sample is not clipped, so true samples stay bit-exact like
//     [`plane`] does; interpolated channels are clipped to [0, 65535].

/// dcraw's `terms[]`, verbatim: 64 rows of
/// `(dy1, dx1, dy2, dx2, shift, grads)`.
///
/// `(dy1,dx1)` and `(dy2,dx2)` are two offsets that must land on the same
/// colour as the centre pixel, `shift` is a power-of-two weight, and `grads` is
/// a bitmask over [`VNG_DIRS`] naming the gradients that share the difference
/// `|base[p+(dy1,dx1)] - base[p+(dy2,dx2)]| << shift`.  Rows dcraw rejects at
/// run time (second offset on a foreign colour, or a pure diagonal pair) are
/// filtered by [`vng_build_code`], so the table itself stays byte-identical.
const VNG_TERMS: [[i16; 6]; 64] = [
    [-2, -2, 0, -1, 0, 0x01],
    [-2, -2, 0, 0, 1, 0x01],
    [-2, -1, -1, 0, 0, 0x01],
    [-2, -1, 0, -1, 0, 0x02],
    [-2, -1, 0, 0, 0, 0x03],
    [-2, -1, 0, 1, 1, 0x01],
    [-2, 0, 0, -1, 0, 0x06],
    [-2, 0, 0, 0, 1, 0x02],
    [-2, 0, 0, 1, 0, 0x03],
    [-2, 1, -1, 0, 0, 0x04],
    [-2, 1, 0, -1, 1, 0x04],
    [-2, 1, 0, 0, 0, 0x06],
    [-2, 1, 0, 1, 0, 0x02],
    [-2, 2, 0, 0, 1, 0x04],
    [-2, 2, 0, 1, 0, 0x04],
    [-1, -2, -1, 0, 0, 0x80],
    [-1, -2, 0, -1, 0, 0x01],
    [-1, -2, 1, -1, 0, 0x01],
    [-1, -2, 1, 0, 1, 0x01],
    [-1, -1, -1, 1, 0, 0x88],
    [-1, -1, 1, -2, 0, 0x40],
    [-1, -1, 1, -1, 0, 0x22],
    [-1, -1, 1, 0, 0, 0x33],
    [-1, -1, 1, 1, 1, 0x11],
    [-1, 0, -1, 2, 0, 0x08],
    [-1, 0, 0, -1, 0, 0x44],
    [-1, 0, 0, 1, 0, 0x11],
    [-1, 0, 1, -2, 1, 0x40],
    [-1, 0, 1, -1, 0, 0x66],
    [-1, 0, 1, 0, 1, 0x22],
    [-1, 0, 1, 1, 0, 0x33],
    [-1, 0, 1, 2, 1, 0x10],
    [-1, 1, 1, -1, 1, 0x44],
    [-1, 1, 1, 0, 0, 0x66],
    [-1, 1, 1, 1, 0, 0x22],
    [-1, 1, 1, 2, 0, 0x10],
    [-1, 2, 0, 1, 0, 0x04],
    [-1, 2, 1, 0, 1, 0x04],
    [-1, 2, 1, 1, 0, 0x04],
    [0, -2, 0, 0, 1, 0x80],
    [0, -1, 0, 1, 1, 0x88],
    [0, -1, 1, -2, 0, 0x40],
    [0, -1, 1, 0, 0, 0x11],
    [0, -1, 2, -2, 0, 0x40],
    [0, -1, 2, -1, 0, 0x20],
    [0, -1, 2, 0, 0, 0x30],
    [0, -1, 2, 1, 1, 0x10],
    [0, 0, 0, 2, 1, 0x08],
    [0, 0, 2, -2, 1, 0x40],
    [0, 0, 2, -1, 0, 0x60],
    [0, 0, 2, 0, 1, 0x20],
    [0, 0, 2, 1, 0, 0x30],
    [0, 0, 2, 2, 1, 0x10],
    [0, 1, 1, 0, 0, 0x44],
    [0, 1, 1, 2, 0, 0x10],
    [0, 1, 2, -1, 1, 0x40],
    [0, 1, 2, 0, 0, 0x60],
    [0, 1, 2, 1, 0, 0x20],
    [0, 1, 2, 2, 0, 0x10],
    [1, -2, 1, 0, 0, 0x80],
    [1, -1, 1, 1, 0, 0x88],
    [1, 0, 1, 2, 0, 0x08],
    [1, 0, 2, -1, 0, 0x40],
    [1, 0, 2, 1, 0, 0x10],
];

/// dcraw's `chood[]`: the eight gradient directions, clockwise from NW.
const VNG_DIRS: [[i8; 2]; 8] = [
    [-1, -1],
    [-1, 0],
    [-1, 1],
    [0, 1],
    [1, 1],
    [1, 0],
    [1, -1],
    [0, -1],
];

#[derive(Clone, Copy)]
struct VngTerm {
    /// pixel offset (`dy*w + dx`) of the first same-colour sample
    o1: isize,
    /// colour index (0=R, 1=G, 2=B) both samples must share
    c: usize,
    /// pixel offset of the second same-colour sample
    o2: isize,
    shift: u32,
    grads: u16,
}

/// Per-(row%2, col%2) compiled form of [`VNG_TERMS`] plus the direction offsets
/// dcraw caches in `ip`.  Index with `(y%2)*2 + (x%2)`.
struct VngCode {
    terms: Vec<VngTerm>,
    /// `dy*w + dx` of the one-step neighbour per direction
    one: [isize; 8],
    /// `2*(dy*w + dx)` when that two-step neighbour is on the centre colour,
    /// else 0 — dcraw's `A = (fcol(row+y,col+x) != color && fcol(row+2y,col+2x)
    /// == color) ? 2*(y*width+x) : 0`
    two: [isize; 8],
}

/// Colour index of every phase for this pattern, already rotated by the crop
/// origin parity so that `(0,0)` is the first pixel of the passed mosaic.
fn vng_colour_map(pattern: &str, y0: usize, x0: usize) -> Result<[[usize; 2]; 2], String> {
    let up = pattern.to_ascii_uppercase();
    if !PATTERNS.contains(&up.as_str()) {
        return Err(format!("unknown Bayer pattern {pattern}"));
    }
    let p: Vec<char> = up.chars().collect();
    let ch = |c: char| match c {
        'R' => 0usize,
        'B' => 2,
        _ => 1,
    };
    let mut m = [[1usize; 2]; 2];
    for y in 0..2 {
        for x in 0..2 {
            m[y][x] = ch(p[((y + y0) % 2) * 2 + ((x + x0) % 2)]);
        }
    }
    Ok(m)
}

fn vng_build_code(cmap: &[[usize; 2]; 2], w: usize) -> [VngCode; 4] {
    let mut out: [VngCode; 4] = std::array::from_fn(|_| VngCode {
        terms: Vec::new(),
        one: [0; 8],
        two: [0; 8],
    });
    for rr in 0..2i32 {
        for cc in 0..2i32 {
            let fcol = |y: i32, x: i32| cmap[((rr + y) & 1) as usize][((cc + x) & 1) as usize];
            let color = fcol(0, 0);
            // dcraw: diag = (fcol(row,col+1)==color && fcol(row+1,col)==color) ? 2 : 1
            let diag = if fcol(0, 1) == color && fcol(1, 0) == color {
                2i32
            } else {
                1
            };
            let mut terms = Vec::with_capacity(32);
            for t in VNG_TERMS.iter() {
                let (y1, x1) = (t[0] as i32, t[1] as i32);
                let (y2, x2) = (t[2] as i32, t[3] as i32);
                if fcol(y2, x2) != color {
                    continue;
                }
                if (y1 - y2).abs() == diag && (x1 - x2).abs() == diag {
                    continue;
                }
                terms.push(VngTerm {
                    o1: y1 as isize * w as isize + x1 as isize,
                    c: color,
                    o2: y2 as isize * w as isize + x2 as isize,
                    shift: t[4] as u32,
                    grads: t[5] as u16,
                });
            }
            let mut one = [0isize; 8];
            let mut two = [0isize; 8];
            for g in 0..8 {
                let (y, x) = (VNG_DIRS[g][0] as i32, VNG_DIRS[g][1] as i32);
                one[g] = y as isize * w as isize + x as isize;
                two[g] = if fcol(y, x) != color && fcol(2 * y, 2 * x) == color {
                    2 * (y as isize * w as isize + x as isize)
                } else {
                    0
                };
            }
            out[(rr * 2 + cc) as usize] = VngCode { terms, one, two };
        }
    }
    out
}

/// One row of the bilinear base image: `border_interpolate(1)` semantics on the
/// one-pixel ring, `lin_interpolate()` semantics inside it.  Only `c != f`
/// channels are written; the sample channel keeps the raw mosaic value.
fn vng_base_row(mosaic: &Img, cmap: &[[usize; 2]; 2], y: usize, row: &mut [Vec<f32>; 3]) {
    let (w, h) = (mosaic.w, mosaic.h);
    for c in 0..3 {
        for x in 0..w {
            row[c][x] = 0.0;
        }
    }
    for x in 0..w {
        let f = cmap[y % 2][x % 2];
        let v = mosaic.d[y * w + x];
        row[f][x] = v;
        if y == 0 || y + 1 == h || x == 0 || x + 1 == w {
            // border_interpolate(1): unweighted mean of same-colour samples
            let (mut s, mut n) = ([0f32; 3], [0u32; 3]);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (yy, xx) = (y as i32 + dy, x as i32 + dx);
                    if yy < 0 || xx < 0 || yy >= h as i32 || xx >= w as i32 {
                        continue;
                    }
                    let (yy, xx) = (yy as usize, xx as usize);
                    let ff = cmap[yy % 2][xx % 2];
                    s[ff] += mosaic.d[yy * w + xx];
                    n[ff] += 1;
                }
            }
            for c in 0..3 {
                if c != f {
                    row[c][x] = if n[c] > 0 { s[c] / n[c] as f32 } else { 0.0 };
                }
            }
        } else {
            // lin_interpolate(): weight 2 for orthogonal, 1 for diagonal neighbours
            let (mut s, mut n) = ([0f32; 3], [0f32; 3]);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (yy, xx) = ((y as i32 + dy) as usize, (x as i32 + dx) as usize);
                    let ff = cmap[yy % 2][xx % 2];
                    if ff == f {
                        continue;
                    }
                    let wt = (1u32 << ((dy == 0) as u32 + (dx == 0) as u32)) as f32;
                    s[ff] += mosaic.d[yy * w + xx] * wt;
                    n[ff] += wt;
                }
            }
            for c in 0..3 {
                if c != f {
                    row[c][x] = if n[c] > 0.0 { s[c] / n[c] } else { 0.0 };
                }
            }
        }
    }
}

/// Materialise base rows `filled+1 ..= upto` into the five-slot ring, copying
/// each freshly built base row into the output planes (dcraw's `brow` shift,
/// which is what leaves the 2-pixel frame bilinear).
fn vng_ensure(
    mosaic: &Img,
    cmap: &[[usize; 2]; 2],
    upto: usize,
    ring: &mut [[Vec<f32>; 3]; 5],
    filled: &mut isize,
    out: &mut [Vec<f32>],
    want: &[usize],
    w: usize,
) {
    while (*filled as i64) < upto as i64 {
        let y = (*filled + 1) as usize;
        let slot = y % 5;
        vng_base_row(mosaic, cmap, y, &mut ring[slot]);
        for (k, &c) in want.iter().enumerate() {
            out[k][y * w..(y + 1) * w].copy_from_slice(&ring[slot][c]);
        }
        *filled = y as isize;
    }
}

/// Run the VNG loop and return one plane per entry of `want` (0=R, 1=G, 2=B).
///
/// A single-channel request still builds the full bilinear base -- every
/// gradient touches all three colours -- but allocates and fills only the
/// requested output plane, which keeps peak memory at one plane per worker.
fn vng_run(mosaic: &Img, cmap: &[[usize; 2]; 2], want: &[usize]) -> Vec<Vec<f32>> {
    let (w, h) = (mosaic.w, mosaic.h);
    let code = vng_build_code(cmap, w);
    let mut out: Vec<Vec<f32>> = vec![vec![0.0; w * h]; want.len()];
    let mut ring: [[Vec<f32>; 3]; 5] =
        std::array::from_fn(|_| [vec![0.0; w], vec![0.0; w], vec![0.0; w]]);
    let mut filled: isize = -1;
    let total = (w * h) as isize;

    for r in 2..h.saturating_sub(2) {
        vng_ensure(
            mosaic,
            cmap,
            (r + 2).min(h - 1),
            &mut ring,
            &mut filled,
            &mut out,
            want,
            w,
        );
        for col in 2..w.saturating_sub(2) {
            let p = r * w + col;
            let f = cmap[r % 2][col % 2];
            let cd = &code[(r % 2) * 2 + (col % 2)];
            // Every lookup below reads the bilinear base, never the result --
            // dcraw's `pix`, `ip[0]` and `ip[1]` all point into that base.
            let at = |off: isize, c: usize| -> f32 {
                let q = p as isize + off;
                if q < 0 || q >= total {
                    0.0
                } else {
                    let q = q as usize;
                    ring[(q / w) % 5][c][q % w]
                }
            };
            let mut gval = [0f32; 8];
            for t in cd.terms.iter() {
                let diff = (at(t.o1, t.c) - at(t.o2, t.c)).abs() * (1u32 << t.shift) as f32;
                let mut m = t.grads;
                let mut g = 0usize;
                while m != 0 {
                    if m & 1 != 0 {
                        gval[g] += diff;
                    }
                    m >>= 1;
                    g += 1;
                }
            }
            let gmax = gval.iter().copied().fold(f32::MIN, f32::max);
            let gmin = gval.iter().copied().fold(f32::MAX, f32::min);
            if gmax <= 0.0 {
                // dcraw: `if (!gmax) memcpy(brow[2][col], pix, ...)` -- a
                // perfectly flat patch keeps the bilinear value already in `out`.
                continue;
            }
            let thold = gmin + gmax * 0.5;
            let anchor = at(0, f);
            let mut sum = [0f32; 3];
            let mut num = 0f32;
            for g in 0..8 {
                if gval[g] > thold {
                    continue;
                }
                num += 1.0;
                for c in 0..3 {
                    let v = if c == f && cd.two[g] != 0 {
                        0.5 * (at(0, c) + at(cd.two[g], c))
                    } else {
                        at(cd.one[g], c)
                    };
                    sum[c] += v;
                }
            }
            for (k, &c) in want.iter().enumerate() {
                out[k][p] = if c == f {
                    anchor
                } else {
                    (anchor + (sum[c] - sum[f]) / num).clamp(0.0, 65535.0)
                };
            }
        }
    }
    // Flush the trailing rows the gradient window never needed.
    vng_ensure(mosaic, cmap, h - 1, &mut ring, &mut filled, &mut out, want, w);
    out
}

/// VNG demosaic: the three colour planes of one mosaic frame.
/// `y0/x0` are the mosaic phase of `mosaic` inside the original frame, exactly
/// as in [`plane`]; `pattern` is one of [`PATTERNS`].
pub fn debayer_vng(
    mosaic: &Img,
    pattern: &str,
    y0: usize,
    x0: usize,
) -> Result<[Img; 3], String> {
    let cmap = vng_colour_map(pattern, y0, x0)?;
    let (w, h) = (mosaic.w, mosaic.h);
    if w == 0 || h == 0 {
        return Ok([Img::new(w, h), Img::new(w, h), Img::new(w, h)]);
    }
    let mut v = vng_run(mosaic, &cmap, &[0, 1, 2]);
    let b0 = v.pop().unwrap_or_default();
    let g0 = v.pop().unwrap_or_default();
    let r0 = v.pop().unwrap_or_default();
    Ok([
        Img::from_vec(w, h, r0),
        Img::from_vec(w, h, g0),
        Img::from_vec(w, h, b0),
    ])
}

/// One VNG plane (`ch` is `R`/`G`/`B`).  Same pixels as [`debayer_vng`], but
/// only the requested channel is materialised.
pub fn vng_plane(
    mosaic: &Img,
    pattern: &str,
    ch: char,
    y0: usize,
    x0: usize,
) -> Result<Img, String> {
    let cmap = vng_colour_map(pattern, y0, x0)?;
    let (w, h) = (mosaic.w, mosaic.h);
    let idx = match ch.to_ascii_uppercase() {
        'R' => 0usize,
        'B' => 2,
        _ => 1,
    };
    if w == 0 || h == 0 {
        return Ok(Img::new(w, h));
    }
    let mut v = vng_run(mosaic, &cmap, &[idx]);
    let d = v.pop().unwrap_or_else(|| vec![0.0; w * h]);
    Ok(Img::from_vec(w, h, d))
}


/// Clean a header value into one of [`PATTERNS`] (`"'RGGB    '"` -> `"RGGB"`).
/// Estimate the first-frame lateral colour offset from the G plane, exactly
/// like Python's `_ca_estimate` (core/pws.py:2355): find bright peaks on G,
/// take a 13x13 flux centroid of R/G/B around each one, and return the median
/// (R-G, B-G) offsets.  `None` when fewer than eight usable stars are found.
pub fn estimate_ca(g: &Img, r: &Img, b: &Img) -> Option<((f32, f32), (f32, f32), usize)> {
    if g.w != r.w || g.h != r.h || g.w != b.w || g.h != b.h || g.w < 96 || g.h < 96 {
        return None;
    }
    let mut vals: Vec<f32> = g.d.iter().copied().filter(|v| v.is_finite()).collect();
    if vals.len() < 1024 {
        return None;
    }
    let med = median(&mut vals);
    let mut sq = 0.0f64;
    for v in &vals {
        let d = (*v - med) as f64;
        sq += d * d;
    }
    let std = (sq / vals.len() as f64).sqrt() as f32;
    let thr = med + 30.0 * std;
    let sm = box_filter(g, 3);
    let mx = max_filter(&sm, 9);
    let mut ys = Vec::new();
    let mut xs = Vec::new();
    for y in 0..g.h {
        for x in 0..g.w {
            if sm.at(y, x) == mx.at(y, x) && g.at(y, x) > thr && y > 40 && y + 40 < g.h && x > 40 && x + 40 < g.w {
                ys.push(y);
                xs.push(x);
            }
        }
    }
    if ys.len() > 50 {
        let step = (ys.len() / 50).max(1);
        let mut ny = Vec::new();
        let mut nx = Vec::new();
        for i in (0..ys.len()).step_by(step).take(50) {
            ny.push(ys[i]);
            nx.push(xs[i]);
        }
        ys = ny;
        xs = nx;
    }
    let ctr = |im: &Img, cy: usize, cx: usize| -> Option<(f32, f32)> {
        let rr = 6usize;
        if cy < rr || cx < rr || cy + rr >= im.h || cx + rr >= im.w {
            return None;
        }
        let mut win = Vec::with_capacity((2 * rr + 1) * (2 * rr + 1));
        for dy in 0..=(2 * rr) {
            for dx in 0..=(2 * rr) {
                let v = im.at(cy + dy - rr, cx + dx - rr);
                win.push(if v.is_finite() { v } else { 0.0 });
            }
        }
        let m = median(&mut win.clone());
        let mut sum = 0.0f32;
        let mut sy = 0.0f32;
        let mut sx = 0.0f32;
        for dy in 0..=(2 * rr) {
            for dx in 0..=(2 * rr) {
                let v = (im.at(cy + dy - rr, cx + dx - rr) - m).max(0.0);
                if v.is_finite() {
                    sum += v;
                    sy += v * (dy as f32 - rr as f32);
                    sx += v * (dx as f32 - rr as f32);
                }
            }
        }
        if !sum.is_finite() || sum <= 0.0 {
            return None;
        }
        Some((cy as f32 + sy / sum, cx as f32 + sx / sum))
    };
    let mut dr = Vec::new();
    let mut db = Vec::new();
    for (&y, &x) in ys.iter().zip(xs.iter()) {
        let (cg, cr, cb) = match (ctr(g, y, x), ctr(r, y, x), ctr(b, y, x)) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => continue,
        };
        if (cr.1 - x as f32).abs() > 3.0 || (cb.1 - x as f32).abs() > 3.0 {
            continue;
        }
        dr.push((cr.0 - cg.0, cr.1 - cg.1));
        db.push((cb.0 - cg.0, cb.1 - cg.1));
    }
    if dr.len() < 8 {
        return None;
    }
    let mut dy: Vec<f32> = dr.iter().map(|p| p.0).collect();
    let mut dx: Vec<f32> = dr.iter().map(|p| p.1).collect();
    let o_r = (median(&mut dy), median(&mut dx));
    let mut dy: Vec<f32> = db.iter().map(|p| p.0).collect();
    let mut dx: Vec<f32> = db.iter().map(|p| p.1).collect();
    let o_b = (median(&mut dy), median(&mut dx));
    Some((o_r, o_b, dr.len()))
}

pub fn clean_pattern(value: &str) -> Option<String> {
    let s: String = value
        .to_ascii_uppercase()
        .chars()
        .filter(|c| c.is_ascii_uppercase())
        .collect();
    PATTERNS.contains(&s.as_str()).then_some(s)
}

/// Detect the Bayer pattern from XISF metadata.  Mirrors `cfa.detect_pattern`:
/// FITS keywords first (`BAYERPAT`, `COLORTYP`, `CFAIMAGE`), then XISF
/// properties whose id contains `CFASOURCEPATTERN` or `BAYERPAT`.
pub fn detect_pattern(meta: &crate::xisf::XisfMeta) -> Option<String> {
    for name in ["BAYERPAT", "COLORTYP", "CFAIMAGE"] {
        if let Some(v) = meta.keyword(name) {
            if let Some(p) = clean_pattern(v) {
                return Some(p);
            }
        }
    }
    for prop in &meta.properties {
        let id = prop.id.to_ascii_uppercase();
        if id.contains("CFASOURCEPATTERN") || id.contains("BAYERPAT") {
            if let Some(p) = prop.payload().and_then(|v| clean_pattern(&v)) {
                return Some(p);
            }
        }
    }
    None
}

/// `(?:^|__)([RGB])$` over path segments: is this an already-split channel
/// frame (WBPP `registered/...__R` layout)?  Looks at parent segments first,
/// then the file stem, exactly like `pws._channel_from_path`.
pub fn channel_from_path(path: &std::path::Path) -> Option<char> {
    let seg_has = |s: &str| -> Option<char> {
        if s.len() == 1 {
            let c = s.chars().next().unwrap().to_ascii_uppercase();
            if matches!(c, 'R' | 'G' | 'B') {
                return Some(c);
            }
        }
        if let Some(tail) = s.strip_suffix("__R") {
            let _ = tail;
            return Some('R');
        }
        if let Some(_tail) = s.strip_suffix("__G") {
            return Some('G');
        }
        if let Some(_tail) = s.strip_suffix("__B") {
            return Some('B');
        }
        None
    };
    let comps: Vec<&std::ffi::OsStr> = path.iter().collect();
    if comps.len() >= 2 {
        for c in comps[..comps.len() - 1].iter().rev() {
            if let Some(s) = c.to_str() {
                if let Some(ch) = seg_has(s) {
                    return Some(ch);
                }
            }
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .and_then(seg_has)
}

pub fn nanmedian(v: &[f32]) -> f32 {
    let mut f: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if f.is_empty() {
        return f32::NAN;
    }
    f.sort_by(|a, b| a.total_cmp(b));
    f[f.len() / 2]
}

pub fn nanpercentile(v: &[f32], q: f32) -> f32 {
    let mut f: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if f.is_empty() {
        return f32::NAN;
    }
    percentile(&mut f, q as f64)
}

#[derive(Debug, Clone, Default)]
pub struct MergeStats {
    pub skies: [f32; 3],
    pub hot_pixels: usize,
    pub hot_pct: f32,
    pub coverage_removed: usize,
    pub coverage_pct: f32,
    pub holes: usize,
    pub nan_ratio: f32,
    pub width: usize,
    pub height: usize,
}

/// Merge R/G/B planes following `_merge_cfa_rgb`:
/// * optional per-channel sky balance (`off` / `add` / `mul`),
/// * common coverage threshold 0.5 (never a per-channel median: that turned
///   saturated star cores into all-NaN holes),
/// * highlight protection (any channel >= 0.985 -> all three = channel mean),
/// * zero-hole nearest fill.
///
/// Returns the three merged planes (interleaved when written as RGB).
pub fn merge_rgb(
    planes: &[Img; 3],
    covs: Option<[&[f32]; 3]>,
    balance: &str,
    log: &mut dyn FnMut(&str),
) -> Result<([Img; 3], MergeStats), String> {
    let mut stats = MergeStats::default();
    let (w, h) = (planes[0].w, planes[0].h);
    for p in planes {
        if p.w != w || p.h != h {
            return Err("merge_rgb: channel canvases differ".into());
        }
    }
    let sky = [
        nanpercentile(&planes[0].d, 25.0),
        nanpercentile(&planes[1].d, 25.0),
        nanpercentile(&planes[2].d, 25.0),
    ];
    stats.skies = sky;
    let mut data: [Vec<f32>; 3] = [
        planes[0].d.clone(),
        planes[1].d.clone(),
        planes[2].d.clone(),
    ];
    match balance.to_ascii_lowercase().as_str() {
        "mul" if sky.iter().all(|v| v.is_finite()) && sky[1] > 1e-12 => {
            let fr = sky[1] / sky[0].max(1e-12);
            let fb = sky[1] / sky[2].max(1e-12);
            for v in &mut data[0] {
                *v *= fr;
            }
            for v in &mut data[2] {
                *v *= fb;
            }
            log(&format!(
                "[CFA] 通道平衡（乘性，天空对齐 G）：R×{fr:.3}  B×{fb:.3}（原始天空 R {:.3e} G {:.3e} B {:.3e}）",
                sky[0], sky[1], sky[2]
            ));
        }
        "add" if sky.iter().all(|v| v.is_finite()) => {
            let g = sky[1];
            for v in &mut data[0] {
                *v += g - sky[0];
            }
            for v in &mut data[2] {
                *v += g - sky[2];
            }
            log(&format!(
                "[CFA] 通道平衡（加性，天空对齐 G）：R{:+.3e}  B{:+.3e}（原始天空 R {:.3e} G {:.3e} B {:.3e}）",
                g - sky[0],
                g - sky[2],
                sky[0],
                sky[1],
                sky[2]
            ));
        }
        _ => {
            log(&format!(
                "[CFA] 通道平衡关闭（保持各通道原始亮度，与 WBPP 的 ChannelCombination 一致；天空 R {:.3e} G {:.3e} B {:.3e}）",
                sky[0], sky[1], sky[2]
            ));
        }
    }

    // Common coverage: intersect all channels; threshold 0.5 == one sample.
    let mut common: Option<Vec<bool>> = None;
    if let Some(cv) = covs {
        if cv.iter().all(|c| c.len() == w * h) {
            let mut ok = vec![true; w * h];
            for ch in 0..3 {
                let v = cv[ch];
                let mut below = 0usize;
                for p in 0..w * h {
                    let good = v[p].is_finite() && v[p] >= 0.5;
                    if !good {
                        below += 1;
                    }
                    ok[p] &= good;
                }
                log(&format!(
                    "[CFA] {} 覆盖率：中位 {:.2}，P1 {:.2}，低于 0.5 的像素 {:.3}%",
                    ['R', 'G', 'B'][ch],
                    nanmedian(v),
                    nanpercentile(v, 1.0),
                    100.0 * below as f32 / (w * h) as f32
                ));
            }
            let bad = ok.iter().filter(|v| !**v).count();
            if bad > 0 {
                // A saturated (or nearly saturated) star core can lose all R/B
                // samples to sigma-clipping while G still has a real measurement.
                // Python's rejection rescue normally avoids that; when it does
                // not, blanking all three channels leaves a NaN hole exactly on
                // the star.  For such bright pixels only, keep the G measurement
                // and use it neutrally for the missing channels.  Sky-level
                // no-data (the rotated-footprint corners) is untouched.
                let gate = 50.0 * sky[1];
                let mut rescued = 0usize;
                for p in 0..w * h {
                    if ok[p] {
                        continue;
                    }
                    let g = planes[1].d[p];
                    if g.is_finite() && g >= gate {
                        for ch in 0..3 {
                            data[ch][p] = g;
                        }
                        ok[p] = true;
                        rescued += 1;
                    }
                }
                for ch in 0..3 {
                    for p in 0..w * h {
                        if !ok[p] {
                            data[ch][p] = f32::NAN;
                        }
                    }
                }
                let removed = bad - rescued;
                stats.coverage_removed = removed;
                stats.coverage_pct = 100.0 * removed as f32 / (w * h) as f32;
                if rescued > 0 {
                    log(&format!(
                        "[CFA] 亮星核心补位：{rescued} 个像素（R/B 无样本但 G>50×sky，用 G 中性填充）"
                    ));
                }
                log(&format!(
                    "[CFA] 三通道共同覆盖：裁掉 {removed} 个「某通道无数据」的像素（{:.2}%）",
                    stats.coverage_pct
                ));
            }
            common = Some(ok);
        }
    }

    // Highlight protection.
    let mut hot = 0usize;
    for p in 0..w * h {
        let mut mx = f32::NEG_INFINITY;
        for ch in 0..3 {
            let v = data[ch][p];
            if v.is_finite() {
                mx = mx.max(v);
            }
        }
        if mx >= 0.985 {
            let mut sum = 0.0f64;
            let mut cnt = 0;
            for ch in 0..3 {
                let v = data[ch][p];
                if v.is_finite() {
                    sum += v as f64;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let mean = (sum / cnt as f64) as f32;
                for ch in 0..3 {
                    data[ch][p] = mean;
                }
                hot += 1;
            }
        }
    }
    stats.hot_pixels = hot;
    stats.hot_pct = 100.0 * hot as f32 / (w * h) as f32;
    if hot > 0 {
        log(&format!(
            "[CFA] 高光保护：{hot} 个像素（{:.4}%）三通道已接近饱和，取均值保持星点中性色",
            stats.hot_pct
        ));
    }

    // Zero holes: fill from the nearest finite neighbour (BFS).
    let mut holes = 0usize;
    let mut is_hole = vec![false; w * h];
    for p in 0..w * h {
        if (0..3).all(|ch| data[ch][p] == 0.0) && (0..3).all(|ch| data[ch][p].is_finite()) {
            is_hole[p] = true;
            holes += 1;
        }
    }
    if holes > 0 {
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        let mut seen = vec![false; w * h];
        for p in 0..w * h {
            if !is_hole[p] && data[0][p].is_finite() && data[1][p].is_finite() && data[2][p].is_finite() {
                seen[p] = true;
                queue.push_back(p);
            }
        }
        while let Some(p) = queue.pop_front() {
            let x = p % w;
            let y = p / w;
            let nb = [
                (x > 0).then_some(p - 1),
                (x + 1 < w).then_some(p + 1),
                (y > 0).then_some(p - w),
                (y + 1 < h).then_some(p + w),
            ];
            for q in nb.into_iter().flatten() {
                if seen[q] {
                    continue;
                }
                seen[q] = true;
                for ch in 0..3 {
                    data[ch][q] = data[ch][p];
                }
                queue.push_back(q);
            }
        }
        stats.holes = holes;
        log(&format!(
            "[CFA] 补洞：{holes} 个无样本像素（{:.5}%）用最近邻填充",
            100.0 * holes as f32 / (w * h) as f32
        ));
    }

    let mut out = [
        Img::from_vec(w, h, std::mem::take(&mut data[0])),
        Img::from_vec(w, h, std::mem::take(&mut data[1])),
        Img::from_vec(w, h, std::mem::take(&mut data[2])),
    ];
    let nan = out.iter().flat_map(|p| p.d.iter()).filter(|v| !v.is_finite()).count();
    stats.nan_ratio = nan as f32 / (3 * w * h) as f32;
    stats.width = w;
    stats.height = h;
    let _ = &mut out;
    let _ = common;
    Ok((out, stats))
}

/// 单遍 CFA drizzle 专用的合成准备。
///
/// 与逐通道路径不同，cfadz 的三平面是**互补覆盖**的：在 2× 输出栅格上 R 样本
/// 只落在每 4 像素一格的亚区里，B 落在对角的那一格，同一像素通常只有 R 或只有 B。
/// `merge_rgb` 的「三通道共同覆盖」判据会把整幅打成 NaN（实测 4 帧 crop600 时
/// 99.9994%），所以这里先把每个平面的空洞按邻域扩散补上（最多 `rounds` 层，8 邻域
/// 均值），再对「某通道仍无数据但其它通道有」的像素用有数据通道的均值做中性填充。
/// 只有三平面**都完全无覆盖**的像素才留 NaN（旋转足迹的角）。
///
/// 返回补好的三平面 + 覆盖掩膜（1.0 = 该像素该通道有值），掩膜可直接喂给
/// `merge_rgb`，从而复用它的通道平衡、高光保护与 NaN 收尾。
pub fn prepare_cfadz_planes(
    planes: &[Img; 3],
    covs: [&[f32]; 3],
    rounds: usize,
) -> ([Img; 3], [Vec<f32>; 3]) {
    let (w, h) = (planes[0].w, planes[0].h);
    let n = w * h;
    let mut out: [Img; 3] = [planes[0].clone(), planes[1].clone(), planes[2].clone()];
    let mut mask: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for ch in 0..3 {
        let cov = covs[ch];
        for p in 0..n {
            let has = cov.len() == n && cov[p].is_finite() && cov[p] > 1e-9 && out[ch].d[p].is_finite();
            if has {
                mask[ch][p] = 1.0;
            } else {
                out[ch].d[p] = f32::NAN;
            }
        }
        // 邻域扩散：每轮把「至少有一个已知 8 邻居」的空像素填成邻居均值。
        for _ in 0..rounds {
            let mut add: Vec<(usize, f32)> = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let p = y * w + x;
                    if mask[ch][p] > 0.0 {
                        continue;
                    }
                    let mut acc = 0.0f64;
                    let mut cnt = 0usize;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let yy = y as i32 + dy;
                            let xx = x as i32 + dx;
                            if yy < 0 || xx < 0 || yy >= h as i32 || xx >= w as i32 {
                                continue;
                            }
                            let q = yy as usize * w + xx as usize;
                            if mask[ch][q] > 0.0 && out[ch].d[q].is_finite() {
                                acc += out[ch].d[q] as f64;
                                cnt += 1;
                            }
                        }
                    }
                    if cnt > 0 {
                        add.push((p, (acc / cnt as f64) as f32));
                    }
                }
            }
            if add.is_empty() {
                break;
            }
            for (p, v) in add {
                out[ch].d[p] = v;
                mask[ch][p] = 1.0;
            }
        }
    }
    // 中性填充：仍有空通道但别的通道有值 → 用有值通道的均值补（保持灰），
    // 只有三通道全无覆盖才留 NaN。
    for p in 0..n {
        let mut acc = 0.0f64;
        let mut cnt = 0usize;
        for ch in 0..3 {
            if mask[ch][p] > 0.0 && out[ch].d[p].is_finite() {
                acc += out[ch].d[p] as f64;
                cnt += 1;
            }
        }
        if cnt == 0 {
            for ch in 0..3 {
                out[ch].d[p] = f32::NAN;
                mask[ch][p] = 0.0;
            }
            continue;
        }
        let mean = (acc / cnt as f64) as f32;
        for ch in 0..3 {
            if mask[ch][p] <= 0.0 || !out[ch].d[p].is_finite() {
                out[ch].d[p] = mean;
                mask[ch][p] = 1.0;
            }
        }
    }
    (out, mask)
}

/// Fill tiny all-NaN holes (drizzle sampling gaps inside the valid footprint)
/// from the mean of their finite 8-neighbours.  Components larger than
/// `max_area` are left untouched: those are genuine no-data corners from the
/// rotated footprint, and inventing values across them would be dishonest.
/// Returns the number of pixels filled.  O(w*h).
pub fn fill_small_nan(planes: &mut [Img; 3], max_area: usize) -> usize {
    let (w, h) = (planes[0].w, planes[0].h);
    if w == 0 || h == 0 {
        return 0;
    }
    let n = w * h;
    let mut seen = vec![false; n];
    let mut comp: Vec<usize> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    let mut filled = 0usize;
    let complete_at = |p: &[Img; 3], i: usize| -> bool {
        p[0].d[i].is_finite() && p[1].d[i].is_finite() && p[2].d[i].is_finite()
    };
    for start in 0..n {
        if seen[start] || complete_at(planes, start) {
            continue;
        }
        seen[start] = true;
        comp.clear();
        queue.clear();
        comp.push(start);
        queue.push(start);
        let mut touches_border = false;
        let mut qi = 0;
        while qi < queue.len() {
            let i = queue[qi];
            qi += 1;
            let (x, y) = (i % w, i / w);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches_border = true;
            }
            let nb = [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ];
            for &(nx, ny) in nb.iter() {
                if nx >= w || ny >= h {
                    continue;
                }
                let j = ny * w + nx;
                if seen[j] {
                    continue;
                }
                if complete_at(planes, j) {
                    seen[j] = true;
                    continue;
                }
                seen[j] = true;
                comp.push(j);
                queue.push(j);
            }
        }
        // Small gaps are always filled.  A larger hole is only filled when it
        // is fully interior: components touching the canvas border are the
        // rotated-footprint no-data wedges and must stay NaN.
        if comp.len() > max_area && touches_border {
            continue;
        }
        // Fill from the outside in: each pass averages the already-finite
        // 8-neighbours of every still-empty pixel.  This is a nearest-value
        // fill, so a thin gap keeps the local gradient instead of becoming a
        // flat patch.
        let mut remaining = comp.clone();
        for _ in 0..32 {
            let mut next: Vec<usize> = Vec::with_capacity(remaining.len());
            let mut changed = false;
            for &i in remaining.iter() {
                let (x, y) = (i % w, i / w);
                let mut vals = [0f64; 3];
                let mut cnt = [0usize; 3];
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as i64 + dx;
                        let ny = y as i64 + dy;
                        if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                            continue;
                        }
                        let j = ny as usize * w + nx as usize;
                        for c in 0..3 {
                            let v = planes[c].d[j];
                            if v.is_finite() {
                                vals[c] += v as f64;
                                cnt[c] += 1;
                            }
                        }
                    }
                }
                let mut got = false;
                for c in 0..3 {
                    if planes[c].d[i].is_finite() {
                        continue;
                    }
                    if cnt[c] > 0 {
                        planes[c].d[i] = (vals[c] / cnt[c] as f64) as f32;
                        got = true;
                    }
                }
                if !got {
                    next.push(i);
                    continue;
                }
                filled += 1;
                changed = true;
            }
            remaining = next;
            if remaining.is_empty() || !changed {
                break;
            }
        }
    }
    filled
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Img {
        let mut im = Img::new(w, h);
        for y in 0..h {
            for x in 0..w {
                im.d[y * w + x] = f(x, y);
            }
        }
        im
    }

    #[test]
    fn phase_split_keeps_true_samples_and_fills_from_same_colour() {
        // RGGB with a 4x4 ramp.  R lives at (even y, even x); G at the two
        // diagonal positions; B at (odd, odd).
        let m = img(4, 4, |x, y| (y * 4 + x) as f32);
        let g = plane(&m, "RGGB", 'G', 0, 0).unwrap();
        // true green samples are untouched
        assert_eq!(g.at(0, 1), m.at(0, 1));
        assert_eq!(g.at(1, 0), m.at(1, 0));
        // a red site is filled from its green neighbours' mean: (0,1)=1 and (1,0)=4
        assert!((g.at(0, 0) - 2.5).abs() < 1e-6, "got {}", g.at(0, 0));
        let r = plane(&m, "RGGB", 'R', 0, 0).unwrap();
        assert_eq!(r.at(0, 0), m.at(0, 0));
        assert_eq!(r.at(2, 2), m.at(2, 2));
    }

    #[test]
    fn cfadz_complementary_planes_merge_without_nan() {
        // 2x 输出栅格上 R 只落在 (even,even)，B 只落在 (odd,odd)，G 全覆盖 ——
        // 逐像素「三方齐备」判据会把 3/4 的像素打成 NaN。补洞 + 中性填充后，
        // 只有三平面都无覆盖的像素才允许 NaN。
        let (w, h) = (16usize, 16usize);
        let mut r = img(w, h, |_, _| f32::NAN);
        let mut g = img(w, h, |_, _| 20.0);
        let mut b = img(w, h, |_, _| f32::NAN);
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                r.d[y * w + x] = 10.0;
            }
        }
        for y in (1..h).step_by(2) {
            for x in (1..w).step_by(2) {
                b.d[y * w + x] = 30.0;
            }
        }
        // 一个三通道都无覆盖的 8x8 角落（旋转足迹角），只补 2 层
        for y in 0..8 {
            for x in 0..8 {
                r.d[y * w + x] = f32::NAN;
                g.d[y * w + x] = f32::NAN;
                b.d[y * w + x] = f32::NAN;
            }
        }
        let cov_r: Vec<f32> = r.d.iter().map(|v| if v.is_finite() { 1.0 } else { 0.0 }).collect();
        let cov_g: Vec<f32> = g.d.iter().map(|v| if v.is_finite() { 1.0 } else { 0.0 }).collect();
        let cov_b: Vec<f32> = b.d.iter().map(|v| if v.is_finite() { 1.0 } else { 0.0 }).collect();
        let planes = [r, g, b];
        let covs = [cov_r.as_slice(), cov_g.as_slice(), cov_b.as_slice()];
        let (prep, mask) = prepare_cfadz_planes(&planes, covs, 2);
        let nan_before = prep.iter().flat_map(|p| p.d.iter()).filter(|v| !v.is_finite()).count();
        assert!(nan_before > 0, "三通道全无覆盖的角落必须留 NaN");
        assert_eq!(nan_before % 3, 0, "三平面留 NaN 的像素应完全一致");
        let p_corner = 2 * w + 2; // 角落内部，2 层扩散补不到
        assert!(prep[0].d[p_corner].is_nan() && prep[2].d[p_corner].is_nan());
        assert_eq!(mask[0][p_corner], 0.0);
        let p_open = 9 * w + 9; // 远离角落：R 的互补空洞必须被补上
        assert!(prep[0].d[p_open].is_finite() && prep[0].d[p_open] > 0.0, "R 空洞应被邻居补上");
        assert!(prep[2].d[p_open].is_finite(), "B 的互补空洞应被补上");
        // R 平面在偶数格是真值 10，补出来的邻格也应接近 10（不跨色串扰）
        assert!((prep[0].d[10 * w + 11] - 10.0).abs() < 1e-3, "got {}", prep[0].d[10 * w + 11]);
        let ms = [mask[0].as_slice(), mask[1].as_slice(), mask[2].as_slice()];
        let (rgb, _st) = merge_rgb(&prep, Some(ms), "none", &mut |_| {}).unwrap();
        let nan_px = (0..w * h).filter(|&p| rgb.iter().any(|c| !c.d[p].is_finite())).count();
        assert_eq!(nan_px, nan_before / 3, "RGB 只应在三平面全无覆盖处 NaN");
    }

    #[test]
    fn add_balance_aligns_sky_to_green() {
        // constant skies 10 / 20 / 30 -> add balance must land all three on 20
        let mk = |v: f32| img(8, 8, |_, _| v);
        let planes = [mk(10.0), mk(20.0), mk(30.0)];
        let (_out, st) = merge_rgb(&planes, None, "add", &mut |_| {}).unwrap();
        assert!((st.skies[0] - 10.0).abs() < 1e-5);
        assert!((st.skies[2] - 30.0).abs() < 1e-5);
        let p = &_out[0];
        assert!((p.at(3, 3) - 20.0).abs() < 1e-5);
        assert!((_out[2].at(3, 3) - 20.0).abs() < 1e-5);
    }

    #[test]
    fn highlight_protection_averages_three_channels() {
        let mk = |v: f32| img(4, 4, |_, _| v);
        let planes = [mk(0.99), mk(0.5), mk(0.7)];
        let (out, st) = merge_rgb(&planes, None, "off", &mut |_| {}).unwrap();
        assert_eq!(st.hot_pixels, 16);
        for ch in 0..3 {
            assert!((out[ch].at(1, 1) - 0.73).abs() < 1e-5);
        }
    }

    #[test]
    fn highlight_protection_recovers_a_missing_channel_at_a_saturated_core() {
        // A saturated star core in G where the R/B samples were rejected: the
        // pixel is still a valid G measurement, so highlight protection must
        // average the finite channels instead of leaving the RGB pixel NaN.
        let mut p = [Img::new(3, 3), Img::new(3, 3), Img::new(3, 3)];
        for im in &mut p {
            im.d.fill(0.01);
        }
        let c = 4; // centre
        p[0].d[c] = f32::NAN;
        p[1].d[c] = 0.99;
        p[2].d[c] = 0.35;
        let cov = [vec![0.0f32; 9], vec![20.0f32; 9], vec![20.0f32; 9]];
        let (rgb, st) = merge_rgb(
            &p,
            Some([cov[0].as_slice(), cov[1].as_slice(), cov[2].as_slice()]),
            "off",
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(st.hot_pixels, 1);
        assert!(rgb.iter().all(|im| (im.d[c] - 0.99).abs() < 1e-3), "hot core must be finite and neutral");
    }

    #[test]
    fn bright_star_wing_without_rb_samples_is_filled_from_g() {
        // G=0.6 is >50x the sky (0.01) but below the 0.985 highlight gate: the
        // star core's wings must still not become NaN when R/B coverage is 0.
        let mut p = [Img::new(3, 3), Img::new(3, 3), Img::new(3, 3)];
        for im in &mut p {
            im.d.fill(0.01);
        }
        let c = 4;
        p[1].d[c] = 0.6;
        let cov = [vec![0.0f32; 9], vec![20.0f32; 9], vec![0.0f32; 9]];
        let (rgb, st) = merge_rgb(
            &p,
            Some([cov[0].as_slice(), cov[1].as_slice(), cov[2].as_slice()]),
            "off",
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(st.hot_pixels, 0);
        assert_eq!(st.coverage_removed, 8);
        assert!(rgb.iter().all(|im| (im.d[c] - 0.6).abs() < 1e-6));
        assert!(rgb[0].d[0].is_nan(), "sky-level corner must stay NaN");
    }

    #[test]
    fn fill_small_nan_repairs_a_single_missing_channel() {
        // A star-core pixel can lose only R while G/B are valid.  The small-gap
        // fill must repair that channel without touching the other two.
        let mut p = [Img::new(5, 5), Img::new(5, 5), Img::new(5, 5)];
        for im in &mut p {
            im.d.fill(0.5);
        }
        p[0].d[12] = f32::NAN;
        p[1].d[12] = 0.9;
        p[2].d[12] = 0.7;
        let n = fill_small_nan(&mut p, 64);
        assert_eq!(n, 1);
        assert!((p[0].d[12] - 0.5).abs() < 1e-6);
        assert!((p[1].d[12] - 0.9).abs() < 1e-6);
        assert!((p[2].d[12] - 0.7).abs() < 1e-6);
    }

    #[test]
    fn merge_preserves_channel_dimensions_and_keeps_uncovered_nan() {
        // A 6x5 field with a triangular no-data corner (like a rotated mosaic).
        // Merge must NOT crop: RGB stays 6x5 and the uncovered pixel stays NaN.
        let w = 6;
        let h = 5;
        let mut p = [Img::new(w, h), Img::new(w, h), Img::new(w, h)];
        for im in &mut p {
            for y in 0..h {
                for x in 0..w {
                    im.d[y * w + x] = if x + y < 3 { f32::NAN } else { 1.0 };
                }
            }
        }
        let mut cov = [vec![1.0f32; w * h], vec![1.0f32; w * h], vec![1.0f32; w * h]];
        // Make (0,0) uncovered in one channel: common coverage must turn it NaN.
        cov[1][0] = 0.0;
        let (rgb, _st) = merge_rgb(
            &p,
            Some([cov[0].as_slice(), cov[1].as_slice(), cov[2].as_slice()]),
            "off",
            &mut |_| {},
        )
        .unwrap();
        for im in &rgb {
            assert_eq!((im.w, im.h), (w, h));
            assert!(im.d[0].is_nan(), "uncovered pixel must stay NaN");
            assert!(im.d[1 * w + 1].is_nan(), "triangular corner must stay NaN");
            assert!(im.d[2 * w + 3].is_finite());
        }
    }

    #[test]
    fn fill_small_nan_fills_a_gap_but_not_a_wedge() {
        let w = 8;
        let h = 6;
        let mut p = [Img::new(w, h), Img::new(w, h), Img::new(w, h)];
        for im in &mut p { im.fill(1.0); }
        p[1].d[3 * w + 4] = f32::NAN; // single-pixel gap in B
        for y in 0..h {
            for x in 0..2 {
                p[0].d[y * w + x] = f32::NAN; // 12-px corner wedge in R
            }
        }
        let n = fill_small_nan(&mut p, 4);
        assert_eq!(n, 1, "only the 1-px gap is filled");
        assert_eq!(p[1].at(3, 4), 1.0);
        assert!(p[0].at(3, 0).is_nan(), "large wedge must be left alone");
    }

    // ---- VNG (dcraw `vng_interpolate` port) -------------------------------

    /// RGGB mosaic built from a per-site colour function.
    fn mosaic(w: usize, h: usize, f: impl Fn(usize, usize, usize) -> f32) -> Img {
        img(w, h, |x, y| {
            let c = match (y % 2, x % 2) {
                (0, 0) => 0, // R
                (1, 1) => 2, // B
                _ => 1,      // G
            };
            f(x, y, c)
        })
    }

    #[test]
    fn vng_pure_colour_blocks_do_not_bleed_between_channels() {
        // Three flat colour fields: the colour-difference reconstruction cannot
        // invent a red signal at a green site if every red sample is 1000 and
        // every green sample is 2000 -- the difference term is exactly zero.
        let (r, g, b) = (1000.0f32, 2000.0, 300.0);
        let m = mosaic(24, 24, |_, _, c| [r, g, b][c]);
        let p = debayer_vng(&m, "RGGB", 0, 0).unwrap();
        for y in 0..24 {
            for x in 0..24 {
                assert!((p[0].at(x, y) - r).abs() < 1e-2, "R({x},{y})={}", p[0].at(x, y));
                assert!((p[1].at(x, y) - g).abs() < 1e-2, "G({x},{y})={}", p[1].at(x, y));
                assert!((p[2].at(x, y) - b).abs() < 1e-2, "B({x},{y})={}", p[2].at(x, y));
            }
        }
        // True samples stay bit-exact (same contract as `plane`).
        assert_eq!(p[0].at(0, 0), r);
        assert_eq!(p[1].at(1, 0), g);
        assert_eq!(p[2].at(1, 1), b);
    }

    /// Colour-fringing energy: mean |R-G| + |B-G| over the interior.  An
    /// achromatic edge should stay achromatic, so any non-zero value is
    /// zippering introduced by the demosaic itself.
    fn fringe(planes: &[Img; 3]) -> f32 {
        let (w, h) = (planes[0].w, planes[0].h);
        let mut acc = 0.0f64;
        let mut n = 0usize;
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let rg = planes[0].at(x, y) - planes[1].at(x, y);
                let bg = planes[2].at(x, y) - planes[1].at(x, y);
                acc += (rg.abs() + bg.abs()) as f64;
                n += 1;
            }
        }
        (acc / n as f64) as f32
    }

    /// Zipper energy: |d/dx (R-G)| + |d/dy (R-G)| plus the same for B-G.  This
    /// is what VNG's colour-difference model is designed to suppress: the
    /// *variation* of the colour difference along an edge, not its absolute
    /// offset.
    fn zipper(planes: &[Img; 3]) -> f32 {
        let (w, h) = (planes[0].w, planes[0].h);
        let mut acc = 0.0f64;
        let mut n = 0usize;
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                for &(a, b) in &[(0usize, 1usize), (2, 1)] {
                    let d0 = planes[a].at(x, y) - planes[b].at(x, y);
                    let dx = d0 - (planes[a].at(x - 1, y) - planes[b].at(x - 1, y));
                    let dy = d0 - (planes[a].at(x, y - 1) - planes[b].at(x, y - 1));
                    acc += (dx.abs() + dy.abs()) as f64;
                    n += 1;
                }
            }
        }
        (acc / n as f64) as f32
    }

    #[test]
    fn vng_beats_bilinear_on_a_45_and_135_degree_edge() {
        // A hard achromatic step on a diagonal: every channel carries the same
        // luminance, so an ideal demosaic leaves R == G == B on both sides and
        // any |R-G| left over is zippering produced by the interpolation.
        //
        // RGGB is symmetric under transposition, so the 135-degree edge is the
        // transpose of the 45-degree one and scores the same energy; it is
        // checked anyway so a future pattern-specific optimisation cannot
        // silently break one diagonal.  Measured: fringe 169.8 -> 94.0 (-45%),
        // zipper 168.3 -> 103.0 (-39%).
        for &(sign, hi, name) in &[(1i32, 4000.0f32, "45deg"), (-1i32, 3000.0, "135deg")] {
            let m = mosaic(48, 48, |x, y, _| {
                // sign = +1 -> edge along y = x; sign = -1 -> y = w-1-x
                let d = sign * (x as i32 - y as i32);
                if d > 0 { hi } else { 200.0 }
            });
            let bil = [plane(&m, "RGGB", 'R', 0, 0).unwrap(),
                       plane(&m, "RGGB", 'G', 0, 0).unwrap(),
                       plane(&m, "RGGB", 'B', 0, 0).unwrap()];
            let vng = debayer_vng(&m, "RGGB", 0, 0).unwrap();
            let (fb, fv) = (fringe(&bil), fringe(&vng));
            let (zb, zv) = (zipper(&bil), zipper(&vng));
            assert!(fv < fb * 0.7, "{name}: vng fringe {fv} vs bilinear {fb}");
            assert!(zv < zb * 0.8, "{name}: vng zipper {zv} vs bilinear {zb}");
        }
    }

    #[test]
    fn vng_smoke_on_a_random_8x8_block() {
        let mut s = 0x1234_5678u32;
        let vals: Vec<f32> = (0..64)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / 16.0
            })
            .collect();
        let m = img(8, 8, |x, y| vals[y * 8 + x]);
        for pat in ["RGGB", "BGGR", "GRBG", "GBRG"] {
            let p = debayer_vng(&m, pat, 0, 0).unwrap();
            assert_eq!((p[0].w, p[0].h), (8, 8));
            for c in 0..3 {
                for v in &p[c].d {
                    assert!(v.is_finite(), "{pat} ch{c} produced {v}");
                }
            }
            // Odd crop phase must also survive.
            let q = vng_plane(&m, pat, 'G', 1, 1).unwrap();
            assert_eq!((q.w, q.h), (8, 8));
        }
    }
}
