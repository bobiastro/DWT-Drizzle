//! Feature-parity helpers shared by the CLI: alignment cache, WBPP `.xdrz`
//! geometry, native-1x block binning, reference matching and the pre-stack
//! auto-tune grid.
//!
//! Everything here is pure/std-only so it can be unit-tested without the
//! pipeline (the CLI wires these into `main.rs`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::image::Img;
use crate::register::{centroids, estimate, Sim};

// ---------------------------------------------------------------- SHA-1 ----

/// Minimal SHA-1 (FIPS 180-1).  The Python cache key is
/// `sha1("v1" + Σ(name|size|mtime\n) + Σ(k=v;))[:20]`, so the digest has to be
/// the real thing to interoperate with an existing `.dwt-cache`.
pub fn sha1_hex(data: &[u8]) -> String {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let ml = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&ml.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let t = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

/// Python `cache._frame_sig`: `name|size|int(mtime)`.
pub fn frame_sig(p: &Path) -> String {
    let md = std::fs::metadata(p).ok();
    let size = md.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let name = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    format!("{name}|{size}|{mtime}")
}

/// Python `cache.frames_key`: sha1 over `v1`, every signature, then the extras
/// sorted by key.  Truncated to the first 20 hex chars.
pub fn frames_key(frames: &[PathBuf], extra: &[(String, String)]) -> String {
    let mut s = String::from("v1");
    for f in frames {
        s.push_str(&frame_sig(f));
        s.push('\n');
    }
    let mut sorted: BTreeMap<&str, &str> = BTreeMap::new();
    for (k, v) in extra {
        sorted.insert(k.as_str(), v.as_str());
    }
    for (k, v) in sorted {
        s.push_str(&format!("{k}={v};"));
    }
    sha1_hex(s.as_bytes())[..20].to_string()
}

/// Python `cache.cache_root`: explicit dir, else `DWT_CACHE_DIR`, else
/// `~/.dwt-cache`.
pub fn cache_root(explicit: Option<&str>) -> PathBuf {
    if let Some(d) = explicit {
        let d = d.trim();
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    if let Ok(d) = std::env::var("DWT_CACHE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".dwt-cache")
}

/// `DWT_CACHE_OFF=1` disables the cache exactly like Python.
pub fn cache_enabled(requested: bool) -> bool {
    requested && std::env::var("DWT_CACHE_OFF").map(|v| v != "1").unwrap_or(true)
}

/// Auto-sniff a cache directory next to the data, so the GUI can leave the
/// field empty: `<photos>/.dwt-cache`, then the three directory levels above
/// it, then `<photos>` itself when it already holds Python `align-*.npz`
/// files.  Returns the directory plus a short human reason for the log.
pub fn sniff_cache_root(photos: &Path) -> Option<(PathBuf, String)> {
    let own = photos.join(".dwt-cache");
    if own.is_dir() {
        return Some((own, "素材目录下的 .dwt-cache".to_string()));
    }
    for anc in photos.ancestors().skip(1).take(3) {
        let c = anc.join(".dwt-cache");
        if c.is_dir() {
            return Some((c, format!("上层目录 {} 里的 .dwt-cache", anc.display())));
        }
    }
    if has_align_npz(photos) {
        return Some((photos.to_path_buf(), "素材目录里已有的 align-*.npz".to_string()));
    }
    None
}

fn has_align_npz(dir: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else { return false };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_ascii_lowercase();
        if name.starts_with("align-") && name.ends_with(".npz") {
            return true;
        }
    }
    false
}

// ------------------------------------------------------------ align cache ---

#[derive(Clone, Debug, Default)]
pub struct AlignCache {
    pub ux: Vec<f32>,
    pub uy: Vec<f32>,
    pub theta: Vec<f32>,
    pub k: Vec<f32>,
    pub keep: Vec<bool>,
}

impl AlignCache {
    pub fn n(&self) -> usize {
        self.ux.len()
    }

    /// `<root>/align-<key>.bin`.  Version 2 stores the full key inside the
    /// header so a hit can never be an old answer for a different frame set or
    /// different parameters (version 1 files are rejected outright).
    pub fn path(root: &Path, key: &str) -> PathBuf {
        root.join(format!("align-{key}.bin"))
    }

    /// `Err(reason)` explains why the on-disk record was discarded, for the
    /// `[缓存]` log line.
    pub fn load(root: &Path, key: &str) -> Result<Self, String> {
        let p = Self::path(root, key);
        let b = match std::fs::read(&p) {
            Ok(b) => b,
            Err(_) => return Err("没有对应记录（首次计算）".into()),
        };
        if b.len() < 20 || &b[..8] != b"DWTCACHE" {
            return Err(format!("{} 头部无效", p.display()));
        }
        let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if ver != 2 {
            return Err(format!("记录版本 {ver} 不是 2，作废重算"));
        }
        let klen = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        if b.len() < 16 + klen + 4 {
            return Err("记录被截断，作废重算".into());
        }
        let stored = std::str::from_utf8(&b[16..16 + klen]).unwrap_or("");
        if stored != key {
            return Err(format!(
                "键不一致（帧集合或 crop/center/limit/aligned 变了：{} ≠ {key}），作废重算",
                &stored[..stored.len().min(8)]
            ));
        }
        let mut o = 16 + klen;
        let n = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        let need = o + n * 17;
        if b.len() < need {
            return Err("记录载荷长度不符，作废重算".into());
        }
        let mut take = |cnt: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                v.push(f32::from_le_bytes(b[o..o + 4].try_into().unwrap()));
                o += 4;
            }
            v
        };
        let ux = take(n);
        let uy = take(n);
        let theta = take(n);
        let k = take(n);
        let mut keep = Vec::with_capacity(n);
        for i in 0..n {
            keep.push(b[o + i] != 0);
        }
        Ok(Self { ux, uy, theta, k, keep })
    }

    pub fn save(&self, root: &Path, key: &str) -> Result<(), String> {
        std::fs::create_dir_all(root).map_err(|e| format!("mkdir {}: {e}", root.display()))?;
        let mut b = Vec::with_capacity(20 + key.len() + self.n() * 17);
        b.extend_from_slice(b"DWTCACHE");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&(key.len() as u32).to_le_bytes());
        b.extend_from_slice(key.as_bytes());
        b.extend_from_slice(&(self.n() as u32).to_le_bytes());
        for v in [&self.ux, &self.uy, &self.theta, &self.k] {
            for x in v.iter() {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        for x in &self.keep {
            b.push(*x as u8);
        }
        let tmp = Self::path(root, &format!("{key}.tmp"));
        let dst = Self::path(root, key);
        {
            let mut f = std::fs::File::create(&tmp).map_err(|e| format!("create: {e}"))?;
            f.write_all(&b).map_err(|e| format!("write: {e}"))?;
        }
        std::fs::rename(&tmp, &dst).map_err(|e| format!("rename: {e}"))?;
        Ok(())
    }

    pub fn from_sims(sims: &[Sim], keep: &[bool]) -> Self {
        Self {
            ux: sims.iter().map(|s| s.ux).collect(),
            uy: sims.iter().map(|s| s.uy).collect(),
            theta: sims.iter().map(|s| s.theta).collect(),
            k: sims.iter().map(|s| s.k).collect(),
            keep: keep.to_vec(),
        }
    }

    pub fn to_sims(&self) -> Vec<Sim> {
        (0..self.n())
            .map(|i| Sim { ux: self.ux[i], uy: self.uy[i], theta: self.theta[i], k: self.k[i], rms: 0.0, n: 0 })
            .collect()
    }
}

// ------------------------------------------------------------------ xdrz ---

#[derive(Clone, Debug)]
pub struct XdrzEntry {
    pub stem: String,
    pub k: f32,
    pub theta: f32,
    pub ux: f32,
    pub uy: f32,
}

fn xml_text<'a>(s: &'a str, tag: &str) -> Option<&'a str> {
    // XDRZ elements look like `<SourceImage>foo.xisf</SourceImage>` and the
    // 3x3 matrix is 9 comma separated numbers, possibly across lines.
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let i = s.find(&open)? + open.len();
    let j = s[i..].find(&close)? + i;
    Some(&s[i..j])
}

/// Port of `core/xdrz.py:parse_xdrz`: `Mi = inv(M)`, `k = hypot(Mi00, Mi10)`,
/// `theta = atan2(Mi10, Mi00)`, `u = (Mi02, Mi12)`.
pub fn parse_xdrz_str(text: &str) -> Option<XdrzEntry> {
    let src = xml_text(text, "SourceImage")?.trim();
    let mat = xml_text(text, "AlignmentMatrix")?;
    let vals: Vec<f64> = mat
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.trim().is_empty())
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .collect();
    if vals.len() != 9 || src.is_empty() {
        return None;
    }
    let m = [
        [vals[0], vals[1], vals[2]],
        [vals[3], vals[4], vals[5]],
        [vals[6], vals[7], vals[8]],
    ];
    // 3x3 inverse via the adjugate.
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    let inv = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det,
        ],
    ];
    let (a, b) = (inv[0][0], inv[1][0]);
    let k = (a * a + b * b).sqrt();
    if !k.is_finite() || k <= 0.0 {
        return None;
    }
    let base = src.replace('/', "\\");
    let stem = Path::new(&base)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    Some(XdrzEntry {
        stem,
        k: k as f32,
        theta: b.atan2(a).to_degrees() as f32,
        ux: inv[0][2] as f32,
        uy: inv[1][2] as f32,
    })
}

fn walk_xdrz(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk_xdrz(&p, out);
        } else if p.extension().map(|x| x.eq_ignore_ascii_case("xdrz")).unwrap_or(false) {
            out.push(p);
        }
    }
}

/// Does `dir` (or a child two levels down) hold any `.xdrz`?
fn dir_has_xdrz(dir: &Path, depth: usize) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else { return false };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if depth > 0 && dir_has_xdrz(&p, depth - 1) {
                return true;
            }
        } else if p.extension().map(|x| x.eq_ignore_ascii_case("xdrz")).unwrap_or(false) {
            return true;
        }
    }
    false
}

/// Find the geometry directory that belongs to a set of frames.
///
/// PI writes one `.xdrz` per registered sub, either next to the subs or into a
/// `registered/` sibling of the calibrated directory.  The Python pipeline
/// picked them up automatically; the Rust rewrite only honoured an explicit
/// `--xdrz` / GUI "几何目录", so a user who never filled that box silently lost
/// the WBPP geometry.  Search order: the frames' own directory, its `logs/`,
/// `xdrz/` and `registered/` children, then the same names beside the parent
/// (`.../calibrated` is normally paired with `.../registered`).
pub fn find_xdrz_dir(photos: &Path) -> Option<PathBuf> {
    // (目录, 递归深度)。只按 WBPP / PI 的实际摆放去探，**不**递归扫父目录本身
    // ——素材常常放在 `H:\Temp\...` 这类杂物堆里，父目录递归会撞上无关的 `.xdrz`。
    let mut roots: Vec<(PathBuf, usize)> = Vec::new();
    let mut push = |p: PathBuf, d: usize| {
        if !roots.iter().any(|(q, _)| *q == p) {
            roots.push((p, d));
        }
    };
    // 帧旁边 / 素材目录自己的子目录
    push(photos.to_path_buf(), 0);
    push(photos.join("xdrz"), 1);
    push(photos.join("logs"), 1);
    push(photos.join("registered"), 2); // registered/<filter>/*.xdrz
    push(photos.join("registered").join("logs"), 1);
    // 上一级：`.../calibrated` 通常配 `.../registered`
    if let Some(parent) = photos.parent() {
        push(parent.join("registered"), 2);
        push(parent.join("registered").join("logs"), 1);
        push(parent.join("xdrz"), 1);
        push(parent.join("logs"), 1);
    }
    roots
        .into_iter()
        .find(|(r, d)| dir_has_xdrz(r, *d))
        .map(|(r, _)| r)
}

/// Python `load_xdrz_dir`: recursive, one entry per source stem (newest mtime).
pub fn load_xdrz(path: &Path) -> Result<(Vec<XdrzEntry>, usize), String> {
    let mut files = Vec::new();
    if path.is_dir() {
        walk_xdrz(path, &mut files);
        files.sort();
    } else if path.is_file() {
        files.push(path.to_path_buf());
    }
    if files.is_empty() {
        return Err(format!("没有找到 .xdrz 文件：{}", path.display()));
    }
    let mut map: BTreeMap<String, (std::time::SystemTime, XdrzEntry)> = BTreeMap::new();
    let mut bad = 0usize;
    for f in files {
        let Ok(txt) = std::fs::read_to_string(&f) else {
            bad += 1;
            continue;
        };
        match parse_xdrz_str(&txt) {
            Some(e) => {
                let mt = std::fs::metadata(&f)
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::UNIX_EPOCH);
                let replace = map.get(&e.stem).map(|(t, _)| mt >= *t).unwrap_or(true);
                if replace {
                    map.insert(e.stem.clone(), (mt, e));
                }
            }
            None => bad += 1,
        }
    }
    if map.is_empty() {
        return Err(format!(".xdrz 全部无法解析：{}", path.display()));
    }
    Ok((map.into_values().map(|(_, e)| e).collect(), bad))
}

/// Pair the table with the frame list; missing frames are `None` (and get
/// excluded, as in Python).
pub fn xdrz_for(frames: &[PathBuf], path: &Path) -> Result<(Vec<Option<XdrzEntry>>, usize), String> {
    let (table, bad) = load_xdrz(path)?;
    let map: BTreeMap<String, XdrzEntry> = table.into_iter().map(|e| (e.stem.clone(), e)).collect();
    let mut out = Vec::with_capacity(frames.len());
    let mut missing = 0usize;
    for f in frames {
        let stem = f.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        match map.get(&stem) {
            Some(e) => out.push(Some(e.clone())),
            None => {
                missing += 1;
                out.push(None);
            }
        }
    }
    if missing == frames.len() {
        return Err(".xdrz 里的源文件名和素材目录里的帧名对不上，请检查 --xdrz 指向的目录".into());
    }
    Ok((out, bad))
}

// --------------------------------------------------------------- geometry ---

/// Forward similarity: `q = k R(theta) p + u` (same convention as
/// `register::Sim` / `drizzle::scatter`).
pub fn sim_apply(s: &Sim, x: f32, y: f32) -> (f32, f32) {
    let th = s.theta.to_radians();
    let (ct, st) = (th.cos(), th.sin());
    (s.k * (ct * x - st * y) + s.ux, s.k * (st * x + ct * y) + s.uy)
}

/// Refine an `.xdrz` guess by matching the probe frame's stars through the
/// guessed transform onto the frame's own detections, then solving the
/// similarity on those pairs (Python's per-frame star refinement).
pub fn refine_sim(frame: &Img, probe_pts: &[(f32, f32, f32)], guess: &Sim) -> Option<Sim> {
    if probe_pts.len() < 8 {
        return None;
    }
    let stars = crate::detect::build_star_table(frame, 400, 26, 25.0);
    let c = centroids(frame, &stars, 8);
    if c.len() < 8 {
        return None;
    }
    let mut src: Vec<(f32, f32, f32)> = Vec::new();
    let mut dst: Vec<(f32, f32, f32)> = Vec::new();
    // The `.xdrz` matrix is only a coarse initial guess (WBPP registration
    // differs from this stack's reference by ~10-20 px), so the star match must
    // search wider than a normal refinement radius.
    const R: f32 = 30.0;
    for &(px, py, pf) in probe_pts {
        let (qx, qy) = sim_apply(guess, px, py);
        let mut best = None;
        let mut bd = R;
        for &(cx, cy, cf) in &c {
            let d = ((cx - qx).powi(2) + (cy - qy).powi(2)).sqrt();
            if d < bd {
                bd = d;
                best = Some((cx, cy, cf));
            }
        }
        if let Some((cx, cy, cf)) = best {
            src.push((cx, cy, cf));
            dst.push((px, py, pf));
        }
    }
    if src.len() < 12 {
        return None;
    }
    // estimate(refc, movc) returns movc -> refc; we want frame -> probe, so
    // refc = probe points and movc = frame points.
    let s0 = estimate(&dst, &src, 8.0)?;
    // Second pass: the wide first search can pair a probe star with a
    // neighbour; re-project through the solved transform and re-match at the
    // normal 4 px radius before the final least-squares fit.
    let mut src2: Vec<(f32, f32, f32)> = Vec::new();
    let mut dst2: Vec<(f32, f32, f32)> = Vec::new();
    for &(px, py, pf) in probe_pts {
        let (qx, qy) = sim_apply(&s0, px, py);
        let mut best = None;
        let mut bd = 4.0f32;
        for &(cx, cy, cf) in &c {
            let d = ((cx - qx).powi(2) + (cy - qy).powi(2)).sqrt();
            if d < bd {
                bd = d;
                best = Some((cx, cy, cf));
            }
        }
        if let Some((cx, cy, cf)) = best {
            src2.push((cx, cy, cf));
            dst2.push((px, py, pf));
        }
    }
    let s = if src2.len() >= 12 {
        estimate(&dst2, &src2, 8.0).unwrap_or(s0)
    } else {
        s0
    };
    if s.rms <= 2.0 && s.n >= 12 {
        Some(s)
    } else {
        None
    }
}

// -------------------------------------------------------------- native 1x ---
/// NxN block average (`pws.py:5498 _blk`), edges dropped to a multiple of N.
pub fn block_mean(img: &Img, fx: usize) -> Img {
    let fx = fx.max(1);
    if fx == 1 {
        return img.clone();
    }
    let h1 = (img.h / fx) * fx;
    let w1 = (img.w / fx) * fx;
    let mut o = Img::new(w1 / fx, h1 / fx);
    for y in 0..o.h {
        for x in 0..o.w {
            let mut s = 0.0f64;
            for dy in 0..fx {
                for dx in 0..fx {
                    s += img.at(y * fx + dy, x * fx + dx) as f64;
                }
            }
            o.set(y, x, (s / (fx * fx) as f64) as f32);
        }
    }
    o
}

// ------------------------------------------------------------------ match ---

/// Resample `src` onto `ref`'s grid with the similarity estimated from their
/// star fields (Python `matchref.align`, triangle path).  Returns the image
/// and the solved transform.
pub fn match_to_ref(src: &Img, reff: &Img) -> Result<(Img, Sim), String> {
    let rs = crate::detect::build_star_table(reff, 400, 26, 25.0);
    let rc = centroids(reff, &rs, 8);
    if rc.len() < 12 {
        return Err(format!("参考图星点太少（{} 颗），无法配准", rc.len()));
    }
    let ss = crate::detect::build_star_table(src, 400, 26, 25.0);
    let sc = centroids(src, &ss, 8);
    if sc.len() < 12 {
        return Err(format!("成品星点太少（{} 颗），无法配准", sc.len()));
    }
    // 与 Python matchref 一致：先三角配准（对同视场/近似同画布最稳），
    // 失败或残差过大再退回带尺度族的相似变换搜索；两者都拿到时取残差小的。
    let tri = crate::register::estimate_tri(&rc, &sc);
    let sim = match tri {
        Some(t) if t.rms <= 3.0 && t.n >= 12 => t,
        _ => {
            let wide = estimate(&rc, &sc, 0.75 * reff.w.max(reff.h) as f32);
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
                    return Err("星点配准失败（视场不同或星点对不上）".to_string())
                }
            }
        }
    };
    let inv = sim.inverse();
    let th = inv.theta.to_radians();
    let (ct, st) = (th.cos(), th.sin());
    let mut out = Img::new(reff.w, reff.h);
    let mut cover = 0usize;
    for y in 0..out.h {
        for x in 0..out.w {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let sx = inv.k * (ct * px - st * py) + inv.ux - 0.5;
            let sy = inv.k * (st * px + ct * py) + inv.uy - 0.5;
            if sx < 0.0 || sy < 0.0 || sx > (src.w - 1) as f32 || sy > (src.h - 1) as f32 {
                out.set(y, x, f32::NAN);
                continue;
            }
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(src.w - 1);
            let y1 = (y0 + 1).min(src.h - 1);
            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;
            let a = src.at(y0, x0) * (1.0 - tx) + src.at(y0, x1) * tx;
            let b = src.at(y1, x0) * (1.0 - tx) + src.at(y1, x1) * tx;
            out.set(y, x, a * (1.0 - ty) + b * ty);
            cover += 1;
        }
    }
    println!(
        "[裁切] 匹配参考：尺度 {:.4}  旋转 {:+.2}°  平移 ({:+.1},{:+.1})  覆盖 {:.1}%",
        1.0 / sim.k,
        sim.theta,
        sim.ux,
        sim.uy,
        100.0 * cover as f64 / (out.w * out.h) as f64
    );
    Ok((out, sim))
}

// ------------------------------------------------------------------- tune ---

#[derive(Clone, Debug)]
pub struct TuneOpts {
    pub photos: PathBuf,
    pub out: PathBuf,
    pub tag: String,
    pub crop: usize,
    pub tune_a: String,
    pub tune_jobs: usize,
    pub gpu: String,
    pub drizzle: bool,
    pub dscale: f32,
    pub dpix: f32,
    pub bgdeg: usize,
    pub flux_pow: f32,
    pub cfa: String,
    pub cfa_debayer: String,
    pub cfa_weights: String,
    pub frames: Vec<PathBuf>,
    pub tune_n: usize,
}

#[derive(Clone, Debug, Default)]
pub struct TuneRow {
    pub a: f64,
    pub mode: String,
    pub rej_k: f64,
    pub fwhm: f64,
    pub single: f64,
    pub gain: f64,
    pub neff: f64,
    pub rej: f64,
    pub dsnr: f64,
    pub sec: f64,
    pub ok: bool,
    pub err: String,
}

// ------------------------------------------------------- tune: detect ratio ---

fn img_sub(a: &Img, b: &Img) -> Vec<f32> {
    a.d.iter().zip(&b.d).map(|(x, y)| x - y).collect()
}

fn mad_of(v: &[f32]) -> f32 {
    let mut copy: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if copy.is_empty() {
        return f32::NAN;
    }
    let m = crate::image::median(&mut copy);
    let mut dev: Vec<f32> = v
        .iter()
        .filter(|x| x.is_finite())
        .map(|x| (x - m).abs())
        .collect();
    1.4826 * crate::image::median(&mut dev)
}

/// 21×21 binary dilation, separable max filter (same footprint as
/// `scipy.ndimage.binary_dilation(..., np.ones((21, 21)))`).
fn dilate21(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    const R: isize = 10;
    let mut tmp = vec![0u8; mask.len()];
    for y in 0..h {
        for x in 0..w {
            let mut m = 0u8;
            for dx in -R..=R {
                let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                m |= mask[y * w + xx];
            }
            tmp[y * w + x] = m;
        }
    }
    let mut out = vec![0u8; mask.len()];
    for y in 0..h {
        for x in 0..w {
            let mut m = 0u8;
            for dy in -R..=R {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                m |= tmp[yy * w + x];
            }
            out[y * w + x] = m;
        }
    }
    out
}

/// `core/tune.py:detect_ratio` — ring median of a multi-scale DoG z-map over
/// the 90th percentile of the sky.  This is the tie-breaker Python uses among
/// A/r_mode/rej_k candidates whose FWHM gain is within 0.3 %.
pub fn detect_ratio(path: &Path) -> Option<f64> {
    let (_m, img) = crate::xisf::read_xisf(path).ok()?;
    if img.len() == 0 {
        return None;
    }
    let hp = img_sub(&img, &crate::image::gaussian_filter(&img, 3.0));
    let smad = mad_of(&hp);
    if !(smad > 0.0) || !smad.is_finite() {
        return None;
    }
    let stars: Vec<u8> = hp.iter().map(|v| u8::from(*v > 8.0 * smad)).collect();
    let stars = dilate21(&stars, img.w, img.h);
    let mut z = vec![0.0f64; img.len()];
    for s in [8.0f32, 32.0, 128.0] {
        let d = img_sub(
            &crate::image::gaussian_filter(&img, s),
            &crate::image::gaussian_filter(&img, 1.6 * s),
        );
        let mad = mad_of(&d);
        if mad > 0.0 && mad.is_finite() {
            for (zi, di) in z.iter_mut().zip(&d) {
                let q = (*di as f64) / (mad as f64);
                *zi += q * q;
            }
        }
    }
    for v in &mut z {
        *v = v.sqrt();
    }
    let (h, w) = (img.h, img.w);
    let base = h.min(w) as f64;
    let (r0, r1) = if base < 2500.0 {
        (70.0 / 2500.0 * base, 200.0 / 2500.0 * base)
    } else {
        (70.0, 200.0)
    };
    let cy = h as f64 / 2.0;
    let cx = w as f64 / 2.0;
    let mut ring: Vec<f32> = Vec::new();
    let mut sky: Vec<f32> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if stars[i] != 0 {
                continue;
            }
            let rr = ((y as f64 - cy).powi(2) + (x as f64 - cx).powi(2)).sqrt();
            if rr > r0 && rr < r1 {
                ring.push(z[i] as f32);
            }
            if rr > base * 0.45 {
                sky.push(z[i] as f32);
            }
        }
    }
    if ring.len() < 200 || sky.len() < 200 {
        return None;
    }
    let zr = crate::image::median(&mut ring) as f64;
    let zs = crate::image::percentile(&mut sky, 90.0) as f64;
    if zs <= 0.0 {
        return None;
    }
    Some(zr / zs)
}

fn product_path(dir: &Path, tag: &str) -> Option<PathBuf> {
    let direct = dir.join(format!("PWS_{tag}.xisf"));
    if direct.exists() {
        return Some(direct);
    }
    let g = dir.join(format!("PWS_{tag}_G.xisf"));
    if g.exists() {
        return Some(g);
    }
    let mut hits: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().map(|x| x.eq_ignore_ascii_case("xisf")).unwrap_or(false)
                && p.file_name()
                    .map(|n| n.to_string_lossy().starts_with(&format!("PWS_{tag}")))
                    .unwrap_or(false)
                && !p.to_string_lossy().contains("_autocrop")
                && !p.to_string_lossy().contains("_match")
                && !p.to_string_lossy().contains("_1x")
        })
        .collect();
    hits.sort();
    hits.into_iter().next()
}

pub fn parse_grid(text: &str) -> Vec<f64> {
    let mut v: Vec<f64> = Vec::new();
    for piece in text.replace('，', ",").split(',') {
        let Ok(x) = piece.trim().parse::<f64>() else { continue };
        if x > 0.0 && !v.iter().any(|y| (x - *y).abs() < 1e-9) {
            v.push(x);
        }
    }
    if v.is_empty() {
        v = vec![10.0, 14.0, 20.0];
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}

pub fn sample_paths(paths: &[PathBuf], n: usize) -> Vec<PathBuf> {
    if n == 0 || paths.len() <= n {
        return paths.to_vec();
    }
    if n == 1 {
        return vec![paths[0].clone()];
    }
    let mut idx: Vec<usize> = (0..n)
        .map(|i| ((i as f64 * (paths.len() - 1) as f64) / (n - 1) as f64).round() as usize)
        .collect();
    idx.sort_unstable();
    idx.dedup();
    idx.into_iter().map(|i| paths[i].clone()).collect()
}

fn grab(text: &str, key: &str) -> Option<f64> {
    let i = text.find(key)? + key.len();
    let rest = text[i..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn parse_log(text: &str) -> (f64, f64, f64, f64, f64) {
    let fwhm = grab(text, "成品星点 FWHM ").unwrap_or(0.0);
    let single = grab(text, "单帧中位 ").unwrap_or(0.0);
    let gain = grab(text, "改善 ").unwrap_or(0.0);
    let neff = grab(text, "N_eff 中位 ").unwrap_or(0.0);
    let rej = grab(text, "排异剔除率 ").unwrap_or(0.0);
    (fwhm, single, gain, neff, rej)
}

/// Run the A × r_mode × rej_k grid by spawning this same binary on a sampled
/// frame set, exactly like `core/tune.py` spawns `main.py`.  Returns the rows
/// and the recommendation.
pub fn run_tune(o: &TuneOpts) -> Result<(Vec<TuneRow>, Option<TuneRow>), String> {
    let a_grid = parse_grid(&o.tune_a);
    let modes = ["max", "band"];
    let rej = [2.5, 3.5, 4.0];
    let sampled = sample_paths(&o.frames, if o.tune_frames() > 0 { o.tune_frames() } else { 16 });
    println!(
        "[调参] 从 {} 通道 {} 帧里抽 {} 帧，裁剪 {}×{}",
        "无滤镜信息",
        o.frames.len(),
        sampled.len(),
        o.crop,
        o.crop
    );
    let n_run = a_grid.len() * modes.len() * rej.len();
    let jobs = o.tune_jobs.clamp(1, 4).min(n_run);
    println!(
        "[调参] A 候选 {} × R 场 {} × 排异 {} → 共 {} 组，{} 路并发",
        a_grid.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(","),
        modes.join("/"),
        rej.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join("/"),
        n_run,
        jobs
    );
    // Hard links avoid copying gigabytes of frames; fall back to copy.
    let tmp = std::env::temp_dir().join(format!("dwt_tune_{}", std::process::id()));
    let links = tmp.join("frames");
    std::fs::create_dir_all(&links).map_err(|e| format!("mkdir: {e}"))?;
    for f in &sampled {
        let dst = links.join(f.file_name().unwrap_or_default());
        if std::fs::hard_link(f, &dst).is_err() {
            let _ = std::fs::copy(f, &dst);
        }
    }
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let base = o.out.join("_tune");
    let _ = std::fs::create_dir_all(&base);
    let mut combo: Vec<(f64, &str, f64)> = Vec::new();
    for a in &a_grid {
        for m in modes {
            for r in rej {
                combo.push((*a, m, r));
            }
        }
    }
    for (a, mode, r) in &combo {
        println!("[调参] 排队 A={a} r_mode={mode} rej_k={r}");
    }
    let mut rows: Vec<TuneRow> = Vec::new();
    // Simple worker pool over the combo list.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::<(usize, TuneRow)>::new());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if i >= combo.len() {
                    break;
                }
                let (a, mode, rk) = combo[i];
                let tag = format!("tune_a{a}_{mode}_k{rk}");
                let dst = base.join(&tag);
                let mut cmd = std::process::Command::new(&exe);
                cmd.arg("--photos").arg(&links)
                    .arg("--out").arg(&dst)
                    .arg("--tag").arg(&tag)
                    .arg("--crop").arg(o.crop.to_string())
                    .arg("--A").arg(format!("{a}"))
                    .arg("--r-mode").arg(mode)
                    .arg("--rej-k").arg(format!("{rk}"))
                    .arg("--gpu").arg(&o.gpu)
                    .arg("--bgdeg").arg(o.bgdeg.to_string())
                    .arg("--flux-pow").arg(format!("{}", o.flux_pow))
                    .arg("--frames-dir").arg(dst.join("frames"));
                if o.drizzle {
                    cmd.arg("--drizzle")
                        .arg("--drizzle-scale").arg(format!("{}", o.dscale))
                        .arg("--drizzle-pix").arg(format!("{}", o.dpix));
                }
                let cfa_on = !o.cfa.is_empty() && o.cfa != "off";
                if cfa_on {
                    cmd.arg("--cfa").arg(if o.cfa == "auto" { "auto".into() } else { o.cfa.to_uppercase() });
                    if o.cfa_debayer != "bilinear" {
                        cmd.arg("--cfa-debayer").arg(&o.cfa_debayer);
                    }
                    if o.cfa_weights != "shared" {
                        cmd.arg("--cfa-weights").arg(&o.cfa_weights);
                    }
                    cmd.env("DWT_CFA_CHANNELS", "G");
                }
                let t0 = std::time::Instant::now();
                let out = cmd.output();
                let sec = t0.elapsed().as_secs_f64();
                let text = match out {
                    Ok(o) => format!(
                        "{}{}",
                        String::from_utf8_lossy(&o.stdout),
                        String::from_utf8_lossy(&o.stderr)
                    ),
                    Err(e) => format!("spawn failed: {e}"),
                };
                let (fwhm, single, gain, neff, rejv) = parse_log(&text);
                let mut row = TuneRow {
                    a,
                    mode: mode.to_string(),
                    rej_k: rk,
                    fwhm,
                    single,
                    gain,
                    neff,
                    rej: rejv,
                    dsnr: 0.0,
                    sec,
                    ok: fwhm > 0.0,
                    err: String::new(),
                };
                if !row.ok {
                    row.err = text.chars().rev().take(200).collect::<String>().chars().rev().collect();
                }
                results.lock().unwrap().push((i, row));
            });
        }
    });
    let mut all = results.into_inner().unwrap();
    all.sort_by_key(|(i, _)| *i);
    rows = all.into_iter().map(|(_, r)| r).collect();
    for r in &rows {
        if r.ok {
            println!(
                "[调参] ✔ A={} {} k={} → FWHM {:.2}px（改善 {:+.1}%） N_eff {:.1} 排异 {:.2}% {:.0}s",
                r.a, r.mode, r.rej_k, r.fwhm, r.gain, r.neff, r.rej, r.sec
            );
        } else {
            println!("[调参] ✘ A={} {} k={} 失败：{}", r.a, r.mode, r.rej_k, r.err);
        }
    }
    let good: Vec<usize> = (0..rows.len()).filter(|i| rows[*i].ok).collect();
    let mut best: Option<TuneRow> = None;
    if !good.is_empty() {
        let neff_max = good.iter().map(|i| rows[*i].neff).fold(0.0f64, f64::max);
        let mut pool: Vec<usize> = good
            .iter()
            .copied()
            .filter(|i| rows[*i].gain > 0.0 && rows[*i].neff >= 0.70 * neff_max)
            .collect();
        if pool.is_empty() {
            pool = good.clone();
        }
        let top = pool.iter().map(|i| rows[*i].gain).fold(f64::NEG_INFINITY, f64::max);
        // Python scores every successful run with detect_ratio; only the
        // candidates within 0.3 % of the best gain can ever win the tie-break,
        // so compute the (expensive) multiscale DoG only for those.
        let tie: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|i| rows[*i].gain >= top - 0.3)
            .collect();
        for i in tie {
            let tag = format!("tune_a{}_{}_k{}", rows[i].a, rows[i].mode, rows[i].rej_k);
            if let Some(p) = product_path(&base.join(&tag), &tag) {
                if let Some(d) = detect_ratio(&p) {
                    rows[i].dsnr = d;
                }
            }
        }
        let near: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|i| rows[*i].gain >= top - 0.3)
            .collect();
        // Python's `max(..., key=(dsnr, gain))` keeps the *first* candidate on a
        // tie; `max_by` would keep the last.  Walk in grid order and only replace
        // on a strictly better score (with an epsilon so float noise cannot flip
        // an exact tie).
        let mut bi = near[0];
        for &i in &near[1..] {
            let better = rows[i].dsnr > rows[bi].dsnr + 1e-9
                || ((rows[i].dsnr - rows[bi].dsnr).abs() <= 1e-9 && rows[i].gain > rows[bi].gain + 1e-9);
            if better {
                bi = i;
            }
        }
        let b = rows[bi].clone();
        println!();
        println!("[调参] A      r_mode  rej_k  FWHM(px)  改善     N_eff   排异    检测  用时");
        for r in &rows {
            if r.ok {
                println!(
                    "[调参] {:<6} {:<7} {:<6} {:<9.2} {:+.1}%  {:<7.1} {:<6.2} {:<6.2} {:.0}s",
                    r.a, r.mode, r.rej_k, r.fwhm, r.gain, r.neff, r.rej, r.dsnr, r.sec
                );
            } else {
                println!("[调参] {:<6} {:<7} {:<6} 失败", r.a, r.mode, r.rej_k);
            }
        }
        let fwhms: Vec<f64> = good.iter().map(|i| rows[*i].fwhm).collect();
        let spread = (fwhms.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - fwhms.iter().cloned().fold(f64::INFINITY, f64::min))
            / fwhms.iter().cloned().fold(f64::INFINITY, f64::min).max(1e-9)
            * 100.0;
        println!(
            "[调参] 建议：A={}  R 场定义={}  rej_k={}（成品 FWHM {:.2}px，改善 {:+.1}%，N_eff {:.1}，检测信噪比 {:.2}）",
            b.a, b.mode, b.rej_k, b.fwhm, b.gain, b.neff, b.dsnr
        );
        if spread < 1.5 {
            println!(
                "[调参] 注意：各组的成品 FWHM 只差 {spread:.1}%（在抽样噪声内），说明这批数据对这几个参数不敏感，保持当前设置即可"
            );
        } else {
            println!("[调参] 各组 FWHM 相差 {spread:.1}%，这个差异是真的");
        }
        println!(
            "[调参] TUNE-BEST {{\"A\":{},\"r_mode\":\"{}\",\"rej_k\":{},\"fwhm\":{:.3},\"gain\":{:.2},\"neff\":{:.2},\"dsnr\":{:.2}}}",
            b.a, b.mode, b.rej_k, b.fwhm, b.gain, b.neff, b.dsnr
        );
        best = Some(b);
    }
    let csv = o.out.join("tune_report.csv");
    let mut text = String::from(
        "\u{feff}A,r_mode,rej_k,成品FWHM(px),单帧FWHM(px),改善(%),N_eff中位,排异(%),检测信噪比,用时(s),成功\n",
    );
    for r in &rows {
        text.push_str(&format!(
            "{},{},{},{:.3},{:.3},{:.1},{:.2},{:.3},{:.3},{:.1},{}\n",
            r.a,
            r.mode,
            r.rej_k,
            r.fwhm,
            r.single,
            r.gain,
            r.neff,
            r.rej,
            r.dsnr,
            r.sec,
            u8::from(r.ok)
        ));
    }
    match std::fs::write(&csv, text) {
        Ok(()) => println!("[调参] 明细已写到 {}", csv.display()),
        Err(e) => println!("[调参] 写 CSV 失败：{e}"),
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok((rows, best))
}

impl TuneOpts {
    /// `tune` is the frame count, kept in the option struct by the CLI.
    pub fn tune_frames(&self) -> usize {
        self.tune_n
    }
}

/// Per-tile sharpness weights, matching Python `pws.tile_fwhm_map` + the
/// `C_tiles` construction in `core/pws.py:3624-3672`: bin each star's measured
/// FWHM into a `k x k` grid over the *source* frame, tile value = median FWHM,
/// weight = global median / tile FWHM, missing tiles fall back to the frame's
/// scalar C, then a sigma-0.6 Gaussian smooth.  The returned maps are already
/// upsampled to the output grid (Python `band_cfield`'s nearest neighbour).
pub fn sharp_tile_maps(
    stars: &[(usize, usize)],
    fwhms: &[Vec<f32>],
    c: &[f32],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    k: usize,
) -> Option<Vec<Vec<f32>>> {
    let n = fwhms.len();
    if n < 1 || k < 2 || out_w == 0 || out_h == 0 {
        return None;
    }
    let mut ft = vec![vec![f32::NAN; k * k]; n];
    let mut any = false;
    for i in 0..n {
        if fwhms[i].len() != stars.len() {
            continue;
        }
        let mut bins: Vec<Vec<f32>> = vec![Vec::new(); k * k];
        for (j, &(x, y)) in stars.iter().enumerate() {
            let v = fwhms[i][j];
            if !v.is_finite() {
                continue;
            }
            let a = (y * k / src_h.max(1)).min(k - 1);
            let b = (x * k / src_w.max(1)).min(k - 1);
            bins[a * k + b].push(v);
        }
        for (t, vals) in bins.iter_mut().enumerate() {
            if vals.len() >= 2 {
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let m = vals.len() / 2;
                ft[i][t] = if vals.len() % 2 == 0 { (vals[m - 1] + vals[m]) * 0.5 } else { vals[m] };
                any = true;
            }
        }
    }
    if !any {
        return None;
    }
    let mut all: Vec<f32> = ft.iter().flatten().copied().filter(|v| v.is_finite()).collect();
    if all.is_empty() {
        return None;
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let gmed = if all.len() % 2 == 0 {
        (all[all.len() / 2 - 1] + all[all.len() / 2]) * 0.5
    } else {
        all[all.len() / 2]
    };
    if !(gmed > 0.0) {
        return None;
    }
    let mut ct: Vec<Vec<f32>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = vec![0.0f32; k * k];
        for t in 0..k * k {
            row[t] = if ft[i][t].is_finite() { gmed / ft[i][t].max(1e-9) } else { c.get(i).copied().unwrap_or(1.0) };
        }
        gauss_smooth_2d(&mut row, k, k, 0.6);
        ct.push(row);
    }
    // band_cfield: output pixel (x,y) -> tile (y*k/out_h, x*k/out_w).
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut m = vec![1.0f32; out_w * out_h];
        for y in 0..out_h {
            let a = (y * k / out_h.max(1)).min(k - 1);
            for x in 0..out_w {
                let b = (x * k / out_w.max(1)).min(k - 1);
                m[y * out_w + x] = ct[i][a * k + b];
            }
        }
        out.push(m);
    }
    Some(out)
}

fn gauss_smooth_2d(v: &mut [f32], w: usize, h: usize, sigma: f32) {
    let r = (4.0 * sigma).ceil() as isize;
    let mut kern: Vec<f32> = (-r..=r).map(|d| (-(d * d) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = kern.iter().sum();
    for k in kern.iter_mut() {
        *k /= sum;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (t, &kv) in kern.iter().enumerate() {
                let xx = (x as isize + t as isize - r).clamp(0, w as isize - 1) as usize;
                s += v[y * w + xx] * kv;
            }
            tmp[y * w + x] = s;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (t, &kv) in kern.iter().enumerate() {
                let yy = (y as isize + t as isize - r).clamp(0, h as isize - 1) as usize;
                s += tmp[yy * w + x] * kv;
            }
            v[y * w + x] = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha1_matches_reference() {
        assert_eq!(sha1_hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(sha1_hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    }

    #[test]
    fn grid_parsing_dedupes_and_sorts() {
        assert_eq!(parse_grid("20, 10，14,10"), vec![10.0, 14.0, 20.0]);
        assert_eq!(parse_grid(""), vec![10.0, 14.0, 20.0]);
    }

    #[test]
    fn sampling_keeps_endpoints() {
        let p: Vec<PathBuf> = (0..100).map(|i| PathBuf::from(format!("{i}.xisf"))).collect();
        let s = sample_paths(&p, 10);
        assert_eq!(s.len(), 10);
        assert_eq!(s.first().unwrap().to_string_lossy(), "0.xisf");
        assert_eq!(s.last().unwrap().to_string_lossy(), "99.xisf");
    }

    #[test]
    fn xdrz_identity_matrix() {
        let x = parse_xdrz_str(
            "<XDRZ><SourceImage>a/b/Light_001.xisf</SourceImage>\
             <AlignmentMatrix>1,0,0,0,1,0,0,0,1</AlignmentMatrix></XDRZ>",
        )
        .unwrap();
        assert_eq!(x.stem, "Light_001");
        assert!((x.k - 1.0).abs() < 1e-6);
        assert!((x.theta).abs() < 1e-6);
    }

    #[test]
    fn xdrz_translation_is_inverted() {
        let x = parse_xdrz_str(
            "<XDRZ><SourceImage>f.xisf</SourceImage>\
             <AlignmentMatrix>1,0,7,0,1,-3,0,0,1</AlignmentMatrix></XDRZ>",
        )
        .unwrap();
        assert!((x.ux + 7.0).abs() < 1e-5, "Mi[0,2] = -7");
        assert!((x.uy - 3.0).abs() < 1e-5, "Mi[1,2] = +3");
    }

    #[test]
    fn block_mean_averages_fx() {
        let mut im = Img::new(4, 4);
        for i in 0..16 {
            im.d[i] = i as f32;
        }
        let b = block_mean(&im, 2);
        assert_eq!((b.w, b.h), (2, 2));
        assert!((b.at(0, 0) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn sharp_tile_maps_are_inverse_fwhm() {
        // Four stars, one per quadrant, FWHM 2 px on the left and 4 px on the
        // right.  The global median is 3, so the left tiles get ~1.5 and the
        // right ~0.75 before the sigma-0.6 smoothing.
        // Two stars per tile: Python requires >= 2 to fill a tile.
        let stars = vec![(4, 4), (12, 12), (52, 4), (60, 12), (4, 52), (12, 60), (52, 52), (60, 60)];
        let fwhms = vec![vec![2.0, 2.0, 4.0, 4.0, 2.0, 2.0, 4.0, 4.0]];
        let c = vec![1.0];
        let m = sharp_tile_maps(&stars, &fwhms, &c, 64, 64, 64, 64, 2).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].len(), 64 * 64);
        let left = m[0][8 * 64 + 8];
        let right = m[0][8 * 64 + 56];
        assert!(left > right, "left {left} should be sharper than right {right}");
        assert!((left - 1.5).abs() < 0.15, "left = {left}");
        assert!((right - 0.75).abs() < 0.15, "right = {right}");
    }

    #[test]
    fn cache_roundtrip() {
        let dir = std::env::temp_dir().join(format!("dwtcachetest{}", std::process::id()));
        let c = AlignCache {
            ux: vec![1.0, -2.0],
            uy: vec![0.5, 3.0],
            theta: vec![0.1, -0.2],
            k: vec![1.0, 0.99],
            keep: vec![true, false],
        };
        c.save(&dir, "deadbeef").unwrap();
        let l = AlignCache::load(&dir, "deadbeef").expect("hit");
        assert_eq!(l.ux, c.ux);
        assert_eq!(l.keep, c.keep);
        // 同一个文件换一个键就是另一份几何：必须作废，不能静默用错解。
        let stale = AlignCache::load(&dir, "feedface");
        assert!(stale.is_err(), "键不一致时必须拒绝");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
