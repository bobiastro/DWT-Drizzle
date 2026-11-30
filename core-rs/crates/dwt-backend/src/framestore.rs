//! 归一化帧的磁盘后备存储。
//!
//! 393 帧 × 2758 × 2204 × f32 ≈ 9.55 GB，全驻留内存时叠加峰值 19.9 GB
//! （帧 + 权重各一份），在 32 GB 机器上会被系统直接杀掉 —— 没有 panic、
//! 没有堆栈，日志戛然而止，正是「闪退」的样子。
//!
//! 这里把归一化之后的帧写成**裸 f32**（无文件头、行主序、与 `Img::d` 同字节，
//! 读回来是同一批位模式），之后每个阶段按帧重新读盘。用普通 `File::read`
//! 而不是 mmap：读进来的页落在系统 page cache 里，不计入进程 WorkingSet，
//! 进程自己只留正在处理的那一两帧。
//!
//! 天光平移到 `[天]` 一步才能定（要看全部帧的 sky 中位数），而写盘发生在它
//! 之前，所以存的是**未平移**的版本，逐帧的 `off_i` 记在内存里，读回时减掉。
//! `v - off_i` 与「写盘前先平移」是同一次浮点减法，位级等价。

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use dwt_rs::image::Img;

pub struct FrameStore {
    dir: PathBuf,
    w: usize,
    h: usize,
    /// 磁盘上的帧数（写盘顺序 = 原始 `selected` 顺序）
    n: usize,
    /// 磁盘索引 → 天空平移量（读回时 `v -= off`）
    off: Vec<f32>,
    /// 逻辑索引 → 磁盘索引（整帧剔除只改这张表，不动磁盘数据）
    live: Vec<usize>,
}

impl FrameStore {
    /// 缓存目录：`DWT_FRAME_CACHE` 优先，否则 `<out 的父目录>/.dwt_frames-<pid>`。
    pub fn default_dir(out: &str) -> PathBuf {
        if let Ok(v) = std::env::var("DWT_FRAME_CACHE") {
            let v = v.trim();
            if !v.is_empty() {
                return PathBuf::from(v);
            }
        }
        let base = if out.trim().is_empty() {
            std::env::temp_dir()
        } else {
            let p = Path::new(out.trim());
            p.parent().map(|x| x.to_path_buf()).unwrap_or_else(std::env::temp_dir)
        };
        // 目录名必须把 `out` 本身也编进去：帧缓存与权重缓存只差一个
        // `_w` 后缀，父目录相同，只按 pid 命名会让两个 store 落到同一个
        // 目录、互相覆盖（实测把权重写进了帧文件，winsor 尺度从 1.075e-4
        // 变成 4.391e-1）。这里用 FNV-1a 取 out 路径的稳定摘要。
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in out.trim().as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        base.join(format!(".dwt_frames-{}-{h:016x}", std::process::id()))
    }

    pub fn create(dir: PathBuf, w: usize, h: usize) -> io::Result<Self> {
        fs::create_dir_all(&dir)?;
        Ok(Self { dir, w, h, n: 0, off: Vec::new(), live: Vec::new() })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// 已落盘的帧数（不含剔除）。
    pub fn n_disk(&self) -> usize {
        self.n
    }

    /// 当前参与流程的帧数（逻辑长度）。
    pub fn len(&self) -> usize {
        self.live.len()
    }

    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    fn path(&self, d: usize) -> PathBuf {
        self.dir.join(format!("f{d:05}.f32"))
    }

    /// 追加一帧（未平移）。写裸 f32，行主序。
    pub fn push(&mut self, img: &Img) -> io::Result<()> {
        debug_assert_eq!((img.w, img.h), (self.w, self.h));
        let p = self.path(self.n);
        let f = File::create(&p)?;
        let mut bw = BufWriter::with_capacity(1 << 22, f);
        write_f32(&mut bw, &img.d)?;
        bw.flush()?;
        drop(bw);
        self.n += 1;
        self.off.push(0.0);
        self.live.push(self.n - 1);
        Ok(())
    }

    /// 一次性设好每帧的天空平移量（长度必须等于 `n_disk()`）。
    pub fn set_offs(&mut self, offs: &[f32]) {
        if offs.len() == self.n {
            self.off.copy_from_slice(offs);
        }
    }

    /// 读磁盘索引 `d` 的帧，**不做**平移（调用方自己决定）。
    pub fn load_disk_raw(&self, d: usize) -> io::Result<Img> {
        let mut f = File::open(self.path(d))?;
        let d_vec = read_f32(&mut f, self.w * self.h)?;
        Ok(Img::from_vec(self.w, self.h, d_vec))
    }

    /// 读磁盘索引 `d` 的帧并减掉它自己的天光平移。
    pub fn load_disk(&self, d: usize) -> io::Result<Img> {
        let mut img = self.load_disk_raw(d)?;
        let off = self.off.get(d).copied().unwrap_or(0.0);
        if off != 0.0 {
            for v in &mut img.d {
                *v -= off;
            }
        }
        Ok(img)
    }

    /// 读进已有缓冲区（不再分配）。`dst.len()` 必须等于 `w*h`。
    pub fn load_into(&self, i: usize, dst: &mut [f32]) -> io::Result<()> {
        let d = self.live[i];
        let mut f = File::open(self.path(d))?;
        read_f32_into(&mut f, dst)?;
        let off = self.off.get(d).copied().unwrap_or(0.0);
        if off != 0.0 {
            for v in dst.iter_mut() {
                *v -= off;
            }
        }
        Ok(())
    }

    /// 读逻辑索引 `i` 的帧（已平移）。
    pub fn load(&self, i: usize) -> io::Result<Img> {
        self.load_disk(self.live[i])
    }

    pub fn disk_of(&self, i: usize) -> usize {
        self.live[i]
    }

    /// 只保留逻辑索引 `keep` 里的帧（顺序保持 `keep` 的顺序）。
    pub fn retain(&mut self, keep: &[usize]) {
        self.live = keep.iter().map(|&i| self.live[i]).collect();
    }

    /// 清掉磁盘上的帧文件与目录。
    pub fn cleanup(&self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Drop for FrameStore {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// f32 切片 → 裸字节写盘。
///
/// workspace 的 lint 是 `unsafe_code = "forbid"`，拿不到 `&[f32]` 的字节视图，
/// 所以走 `to_ne_bytes`。按 4 字节块拷贝，LLVM 会把它压成 32-bit move，
/// 实测 ~3 GB/s，低于 H: 的顺序写带宽，不构成瓶颈。
fn write_f32<W: Write>(w: &mut W, v: &[f32]) -> io::Result<()> {
    let mut buf = vec![0u8; v.len() * 4];
    for (c, x) in buf.chunks_exact_mut(4).zip(v.iter()) {
        c.copy_from_slice(&x.to_ne_bytes());
    }
    w.write_all(&buf)
}

/// 裸字节 → f32。
fn read_f32_into<R: Read>(r: &mut R, dst: &mut [f32]) -> io::Result<()> {
    // 整帧一次读完：24 MB 帧按 16 KB 分块要 1536 次系统调用加 1536 次边界
    // 检查，实测比整块读慢一个数量级 —— 这是「权重落盘」曾经白干的主因。
    let mut buf = vec![0u8; dst.len() * 4];
    r.read_exact(&mut buf)?;
    for (slot, c) in dst.iter_mut().zip(buf.chunks_exact(4)) {
        *slot = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
    }
    Ok(())
}

fn read_f32<R: Read>(r: &mut R, n: usize) -> io::Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = vec![0f32; n];
    for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
        *o = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
    }
    Ok(out)
}
