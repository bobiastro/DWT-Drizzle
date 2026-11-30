//! GPU（wgpu → D3D12 / Vulkan）后端，覆盖叠加段里最贵的两个热核。
//!
//! 与 CPU 路径的关系是**逐字一致**，不是近似一致：三个 kernel 的表达式、循环
//! 次序、除法顺序全部照抄 `stack.rs` / `drizzle.rs`，所以同一份数据跑出来只差
//! 浮点实现的 1–2 ULP，不是「统计上接近」。
//!
//! ## kernel 分工
//!
//! 1. `k_weights` — 逐输入像素：`W_i = exp(clamp(A·R·lnC + (B·(1−R)+β·R)·lnS))`，
//!    再按 `mean_i W = 1` 归一，`max_share` 的 log-cap 先做（`strip_weights_ext`）。
//! 2. `k_reject`  — 逐输入像素：跨帧 σ-clip（`reject_ext`），含 median/MAD、
//!    天空区单边规则、`_ok`/`_one` 门控和 drizzle 路径的「全灭救援」。
//! 3. `k_accum`   — 逐输出像素：gather 掉帧（`drizzle_add_many` 的等价物）。
//!
//! ## 为什么是 gather 而不是 scatter + 定点原子
//!
//! scatter 每个 tap 要三次原子加（`num` / `den` / `Σw²`），而 `wgpu` 没有
//! `atomic<f32>`，只能用 `atomic<u32>` 定点。定点的问题不是能不能做，是**动态
//! 范围**：累加器是 `Σ w·v·a`，量级取决于 `v`（帧值）、`w`（归一后可以 >1）和
//! tap 数，π×2^20 在 `v > 4e3` 时直接溢出 u32，而真实天文帧的 ADU 可以到 65535；
//! 反过来把 scale 压下去，误差又顶不住 `max|Δ|/sky ≤ 1e-4`。
//!
//! gather 没有这个问题：**每个输出像素只归一个线程所有**，跨帧、跨 tap 的累加
//! 是纯 f32 顺序累加，既不需要原子，也不用定点，天然与 CPU 同序同精度。
//! 代价是每输出像素要看 `n·taps` 个候选：2× drizzle 时 `taps = 4`（不是 25——
//! 用 `(fp+0.5)/s` 的紧致半径，见 `k_accum` 里的 `reach`），40 帧 6 Mpx 的输出
//! 是 3.8e9 次内层迭代，对一块 4070 Ti 是几十毫秒的量级，比 scatter 的 1.1e10
//! 次原子操作快。实测见 `docs/gpu-report.md`。
//!
//! （定点原子版本作为 A/B 参考留在 `k_accum_fix` 的名字下没有意义——它算的是同
//! 一个和的另一个舍入方式，留着只会让「到底哪个是准的」变成问题。真正需要协作
//! 归约的 CFA 路径不在这里。）
//!
//! ## 显存与分带
//!
//! 累加器不常驻：输出按行带处理，每带只把「这一带输出行的 drop 会碰到的输入行」
//! 传上去。单带临时缓冲（帧带 + 权重带）由 `adapter.limits()` 和 `BAND_BUDGET`
//! 一起算，帧数越多带越矮，**峰值显存与帧数解耦**，4200 万像素 × 64 帧也压得住
//! 1.5 GB。
//!
//! ## 栈
//!
//! D3D12 的适配器/设备初始化递归很深，在 libtest 的 8 MB 线程栈上会爆。所有
//! wgpu 调用都从 `on_big_stack()` 的 32 MB 线程上发起（`cargo test` 和 GUI 线程
//! 都会走到这条路）。

use std::sync::{Arc, Mutex, OnceLock};

use crate::image::Img;

/// 帧数上限：`k_reject` 的寄存器内排序数组是定长 `array<f32, 64>`。
/// 真实数据 40 帧一组、插件默认 32 帧一组都在范围内；超过就回退 CPU。
pub const MAX_FRAMES: usize = 64;

const WORKGROUP: u32 = 64;
const MAX_WG_DIM: u32 = 65535;

/// 一维工作量摊到二维 workgroup 网格上：单维上限 65535，2× 全幅一次就是 22.9 万，
/// 直接派发会被 wgpu 拒掉。着色器用 `gid.x + gid.y * (p.gx * 64u)` 复原线性下标。
fn grid_for(n: usize) -> (u32, u32) {
    let groups = (n as u64).div_ceil(WORKGROUP as u64).max(1);
    let gx = groups.min(MAX_WG_DIM as u64) as u32;
    let gy = groups.div_ceil(gx as u64).max(1) as u32;
    (gx, gy)
}
/// 单带临时缓冲的软预算；实测峰值远低于 1.5 GB 的硬上限，留足余量。
const BAND_BUDGET: u64 = 448 << 20;
/// 累加器输出缓冲的软上限（`out` + `neff` 各一份）。
const OUT_BUDGET: u64 = 384 << 20;

// ---------------------------------------------------------------------------
// WGSL
// ---------------------------------------------------------------------------

const WGSL: &str = r#"
struct P {
  n: u32,
  np: u32,
  ow: u32,
  oh: u32,
  fh: u32,
  fw: u32,
  a_exp: f32,
  b_exp: f32,
  beta: f32,
  cap_l: f32,
  sky: f32,
  rej_k: f32,
  rej_frac: f32,
  m_ratio: f32,
  s: f32,
  oxp: f32,
  oyp: f32,
  pixfrac: f32,
  expected: f32,
  flags: u32,
  obh: u32,
  oh0: u32,
  row0: u32,
  gx: u32,
};

const FLAG_SIG: u32      = 1u;
const FLAG_DRIZZLE: u32  = 2u;
const FLAG_REJ: u32      = 4u;

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> rfield: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;      // n 个 C 然后 n 个 S
@group(0) @binding(3) var<storage, read> sig: array<f32>;     // 逐帧 σ
@group(0) @binding(4) var<storage, read> frames: array<f32>;  // n × np（带内）
@group(0) @binding(5) var<storage, read_write> w: array<f32>; // n × np（带内）
@group(0) @binding(6) var<storage, read> sh: array<f32>;      // n 个 ux 然后 n 个 uy
@group(0) @binding(7) var<storage, read_write> outv: array<f32>;
@group(0) @binding(8) var<storage, read_write> neff: array<f32>;
@group(0) @binding(9) var<storage, read_write> anchorv: array<f32>;
@group(0) @binding(10) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> cnt: array<atomic<u32>>;

const NB: u32 = 6400u;

// 插入排序：n <= 64
fn srt(v: ptr<function, array<f32, 64>>, n: u32) {
  for (var i = 1u; i < n; i = i + 1u) {
    let key = (*v)[i];
    var j = i32(i) - 1;
    loop {
      if (j < 0) { break; }
      if ((*v)[u32(j)] <= key) { break; }
      (*v)[u32(j) + 1u] = (*v)[u32(j)];
      j = j - 1;
    }
    (*v)[u32(j) + 1u] = key;
  }
}

fn med(v: ptr<function, array<f32, 64>>, n: u32) -> f32 {
  if (n == 0u) { return 0.0; }
  srt(v, n);
  if (n % 2u == 1u) { return (*v)[n / 2u]; }
  return 0.5 * ((*v)[n / 2u - 1u] + (*v)[n / 2u]);
}

// numpy percentile(linear) —— 只在 25% 这一点用，等价于 CPU 的 `percentile(&mut col, 25.0)`
fn pct25(v: ptr<function, array<f32, 64>>, n: u32) -> f32 {
  if (n == 0u) { return 0.0; }
  srt(v, n);
  let pos = 0.25 * f32(n - 1u);
  let lo = u32(floor(pos));
  let fr = pos - f32(lo);
  let hi = min(lo + 1u, n - 1u);
  return (*v)[lo] + ((*v)[hi] - (*v)[lo]) * fr;
}

fn overlap(fp: f32, d: f32) -> f32 {
  return clamp((fp + 0.5) - abs(d), 0.0, min(2.0 * fp, 1.0));
}

// n 可以到 64，u32 位掩码要用两个字
fn mset(a: ptr<function, u32>, b: ptr<function, u32>, i: u32) {
  if (i < 32u) { *a = *a | (1u << i); } else { *b = *b | (1u << (i - 32u)); }
}
fn mclr(a: ptr<function, u32>, b: ptr<function, u32>, i: u32) {
  if (i < 32u) { *a = *a & ~(1u << i); } else { *b = *b & ~(1u << (i - 32u)); }
}
fn mtst(a: u32, b: u32, i: u32) -> bool {
  if (i < 32u) { return (a & (1u << i)) != 0u; }
  return (b & (1u << (i - 32u))) != 0u;
}

fn sigdiv(i: u32) -> f32 {
  if ((p.flags & FLAG_SIG) == 0u) { return 1.0; }
  return max(sig[i], 1e-12);
}

@compute @workgroup_size(64)
fn k_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
  let px = gid.x + gid.y * (p.gx * 64u);
  if (px >= p.np) { return; }
  let rp = rfield[p.row0 * p.fw + px];
  var acc = 0.0;
  for (var i = 0u; i < p.n; i = i + 1u) {
    let lc = log(max(cs[i], 1e-12));
    let ls = log(max(cs[p.n + i], 1e-12));
    var lw = p.a_exp * rp * lc + (p.b_exp * (1.0 - rp) + p.beta * rp) * ls;
    if (p.cap_l < 1e29) { lw = clamp(lw, -p.cap_l, p.cap_l); }
    let val = exp(lw);
    w[i * p.np + px] = val;
    acc = acc + val;
  }
  // CPU: mean = max(sum / n, 1e-30)，再 w /= mean（两遍，与 mean 的累加次序一致）
  let mean = max(acc / f32(p.n), 1e-30);
  for (var i = 0u; i < p.n; i = i + 1u) {
    w[i * p.np + px] = w[i * p.np + px] / mean;
  }
}

@compute @workgroup_size(64)
fn k_anchor(@builtin(global_invocation_id) gid: vec3<u32>) {
  let px = gid.x + gid.y * (p.gx * 64u);
  if (px >= p.np) { return; }
  if ((p.flags & FLAG_REJ) == 0u) { return; }
  let nn = p.n;
  var d0: array<f32, 64>;
  var tmp: array<f32, 64>;
  for (var i = 0u; i < nn; i = i + 1u) {
    d0[i] = frames[i * p.np + px];
    tmp[i] = d0[i];
  }
  let anchor = med(&tmp, nn);
  anchorv[p.row0 * p.fw + px] = anchor;

  // CPU 的 `m`：R>0.5 且 sig>0 的像素上，逐帧把 dev/sig 塞进 6400 桶、0.01 步长
  // 的直方图，再取「累计到 99% 的那个桶」当作该帧的 P99。整幅图统计，所以必须
  // 跨带累加到全局 hist。
  let rp = rfield[p.row0 * p.fw + px];
  let sig_px = max(anchor - p.sky, 0.0);
  if (rp > 0.5 && sig_px > 0.0) {
    for (var i = 0u; i < nn; i = i + 1u) {
      let q = abs(d0[i] - anchor) / sigdiv(i) / sig_px;
      var b = 0u;
      let qv = q / 0.01;
      if (qv > 0.0) { b = u32(min(qv, f32(NB - 1u))); }
      atomicAdd(&hist[i * NB + b], 1u);
      atomicAdd(&cnt[i], 1u);
    }
  }
}

@compute @workgroup_size(64)
fn k_reject(@builtin(global_invocation_id) gid: vec3<u32>) {
  let px = gid.x + gid.y * (p.gx * 64u);
  if (px >= p.np) { return; }
  if ((p.flags & FLAG_REJ) == 0u) { return; }
  let rp = rfield[p.row0 * p.fw + px];
  let nn = p.n;

  var d0: array<f32, 64>;
  var tmp: array<f32, 64>;
  for (var i = 0u; i < nn; i = i + 1u) {
    d0[i] = frames[i * p.np + px];
  }
  // anchor 由 `k_anchor` 预先算好（整幅图的 `m` 需要它），这里只负责 MAD 与门控
  let anchor = anchorv[p.row0 * p.fw + px];

  var mad = 0.0;
  for (var i = 0u; i < nn; i = i + 1u) {
    tmp[i] = abs(d0[i] - anchor) / sigdiv(i);
  }
  mad = 1.4826 * med(&tmp, nn);

  let sig_px = max(anchor - p.sky, 0.0);
  var bl: u32 = 0u;
  var bh_: u32 = 0u;
  for (var i = 0u; i < nn; i = i + 1u) {
    var t = p.rej_k * mad;
    if (rp > 0.0) {
      // CPU: `extra = m * R * sig`，有 frame_sig 时再 `/= fs_i`
      var extra = p.m_ratio * rp * sig_px;
      if ((p.flags & FLAG_SIG) != 0u) { extra = extra / max(sig[i], 1e-12); }
      t = t + extra;
    }
    if (abs(d0[i] - anchor) / sigdiv(i) > t) { mset(&bl, &bh_, i); }
  }

  // 天空区单边规则：只有非 drizzle 路径才走
  if ((p.flags & FLAG_DRIZZLE) == 0u && rp < 0.1) {
    for (var i = 0u; i < nn; i = i + 1u) {
      tmp[i] = d0[i] / sigdiv(i);
    }
    let q25 = pct25(&tmp, nn);
    for (var i = 0u; i < nn; i = i + 1u) {
      tmp[i] = abs(d0[i] / sigdiv(i) - q25);
    }
    let s2 = max(1.4826 * med(&tmp, nn), 1e-12);
    var nb = 0u;
    var hl: u32 = 0u;
    var hh: u32 = 0u;
    for (var i = 0u; i < nn; i = i + 1u) {
      if ((d0[i] / sigdiv(i) - q25) / s2 > p.rej_k) {
        nb = nb + 1u;
        mset(&hl, &hh, i);
      }
    }
    if (f32(nb) > 0.8 * f32(nn)) {
      bl = 0u;                      // sky_dim：整列判成天空噪声，谁都不剔
      bh_ = 0u;
    } else {
      bl = hl;
      bh_ = hh;
    }
  }

  var nbad = 0u;
  var nhi = 0u;
  for (var i = 0u; i < nn; i = i + 1u) {
    var t = p.rej_k * mad;
    if (rp > 0.0) {
      var extra = p.m_ratio * rp * sig_px;
      if ((p.flags & FLAG_SIG) != 0u) { extra = extra / max(sig[i], 1e-12); }
      t = t + extra;
    }
    // CPU 的 `_nhi` 覆盖**全部**样本（pws.py:1903），不是只看 bad 的那些
    if (abs(d0[i] - anchor) / sigdiv(i) > t && d0[i] > anchor) { nhi = nhi + 1u; }
    if (mtst(bl, bh_, i)) { nbad = nbad + 1u; }
  }

  let fn_ = f32(nn);
  let ok = select(0.0, 1.0, f32(nbad) - p.expected <= max(1.0, p.rej_frac * fn_));
  var keep = ok;
  if ((p.flags & FLAG_DRIZZLE) == 0u) {
    let one = select(0.0, 1.0,
      (f32(nbad) - f32(nhi) <= 0.05 * fn_) && (f32(nhi) - p.expected <= 0.7 * fn_));
    keep = max(ok, one);
  }
  if (keep < 0.5) { return; }

  if ((p.flags & FLAG_DRIZZLE) != 0u && nbad == nn) {
    // 整列全灭时的救援：留下离 anchor 最近的那一帧（core/drizzle.py:1976）
    var best = 0u;
    var bestd = abs(d0[0] - anchor) / sigdiv(0u);
    for (var i = 1u; i < nn; i = i + 1u) {
      let dv = abs(d0[i] - anchor) / sigdiv(i);
      if (dv < bestd) { bestd = dv; best = i; }
    }
    mclr(&bl, &bh_, best);
  }

  for (var i = 0u; i < nn; i = i + 1u) {
    if (mtst(bl, bh_, i)) { w[i * p.np + px] = 0.0; }
  }
}

@compute @workgroup_size(64)
fn k_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x + gid.y * (p.gx * 64u);
  let total = p.obh * p.ow;
  if (q >= total) { return; }
  let oxi = q % p.ow;
  let oyi = p.oh0 + q / p.ow;
  let cx = f32(oxi) + 0.5;
  let cy = f32(oyi) + 0.5;
  let fp = 0.5 * p.s * p.pixfrac;
  // 覆盖半径：|cx − fx| < fp + 0.5。CPU 用 floor/ceil 的粗包围盒，这里是紧的，
  // 但包含全部有正权重的 tap，所以结果逐像素相同。
  let r = (fp + 0.5) / p.s + 1e-4;

  var num = 0.0;
  var den = 0.0;
  var sw2 = 0.0;
  // drizzle 口径下 `neff` 输出的是「有几帧碰到过这个输出像素」（Acc::cov /
  // main.rs 的 cov_acc），n ≤ 64 用两个字装得下。
  var ml: u32 = 0u;
  var mh: u32 = 0u;
  for (var f = 0u; f < p.n; f = f + 1u) {
    let ux = sh[f];
    let uy = sh[p.n + f];
    let sx = (cx - p.oxp) / p.s - 0.5 - ux;
    let sy = (cy - p.oyp) / p.s - 0.5 - uy;
    let i0 = max(i32(ceil(sx - r)), 0);
    let i1 = min(i32(floor(sx + r)), i32(p.fw) - 1);
    let j0 = max(i32(ceil(sy - r)), i32(p.row0));
    let j1 = min(i32(floor(sy + r)), i32(p.row0 + p.fh) - 1);
    if (i0 > i1 || j0 > j1) { continue; }
    for (var y = j0; y <= j1; y = y + 1) {
      let fy = p.s * (f32(y) + 0.5 + uy) + p.oyp;
      let wy = overlap(fp, cy - fy);
      if (wy <= 0.0) { continue; }
      let base = f * p.np + u32(y - i32(p.row0)) * p.fw;
      for (var x = i0; x <= i1; x = x + 1) {
        let fx = p.s * (f32(x) + 0.5 + ux) + p.oxp;
        let wx = overlap(fp, cx - fx);
        let idx = base + u32(x);
        let wt = w[idx];
        if (wt <= 0.0) { continue; }
        let a = wx * wy;
        if (a <= 0.0) { continue; }
        // CPU 的 cov 也只在 wx>0 && wy>0 时 +1（`if wx <= 0.0 { continue; }` 之内），
        // 所以位掩码必须放在 a 的门限之后，否则画布边缘会多记一圈覆盖。
        mset(&ml, &mh, f);
        // 与 CPU 同序：v = raw·wt，然后 num += v·a；den += a·wt
        num = num + (frames[idx] * wt) * a;
        den = den + a * wt;
        sw2 = sw2 + a * a * wt * wt;
      }
    }
  }
  let g = oyi * p.ow + oxi;
  if ((p.flags & FLAG_DRIZZLE) != 0u) {
    // Acc::finish 的门限：den <= 1e-4·s² 一律 NaN（不是 0）
    outv[g] = select(bitcast<f32>(0x7fc00000u), num / den, den > 1e-4 * p.s * p.s);
    neff[g] = f32(countOneBits(ml) + countOneBits(mh));
  } else if (den > 0.0) {
    outv[g] = num / den;
    neff[g] = (den * den) / max(sw2, 1e-30);
  } else {
    outv[g] = 0.0;
    neff[g] = 0.0;
  }
}
"#;

// ---------------------------------------------------------------------------
// 参数
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    np: u32,
    ow: u32,
    oh: u32,
    fh: u32,
    fw: u32,
    a_exp: f32,
    b_exp: f32,
    beta: f32,
    cap_l: f32,
    sky: f32,
    rej_k: f32,
    rej_frac: f32,
    m_ratio: f32,
    s: f32,
    oxp: f32,
    oyp: f32,
    pixfrac: f32,
    expected: f32,
    flags: u32,
    obh: u32,
    oh0: u32,
    row0: u32,
    gx: u32,
}

const FLAG_SIG: u32 = 1;
const FLAG_DRIZZLE: u32 = 2;
const FLAG_REJ: u32 = 4;

/// GPU 需要的一切（帧已完成天空平移）。
pub struct GpuInput<'a> {
    pub frames: &'a [Img],
    pub r: &'a Img,
    pub c: &'a [f32],
    pub s: &'a [f32],
    /// 逐帧 σ；`has_sig == false` 时不读。
    pub sig: &'a [f32],
    pub has_sig: bool,
    pub a_exp: f32,
    pub b_exp: f32,
    pub beta: f32,
    pub cap: f32,
    pub sky: f32,
    pub rej_k: f32,
    pub rej_frac: f32,
    pub m_ratio: f32,
    /// drizzle 路径的排异口径（`reject_ext(..., drizzle_style = true, ...)`）
    pub drizzle_style: bool,
    pub s_scale: f32,
    pub ox: f32,
    pub oy: f32,
    pub pixfrac: f32,
    pub ow: usize,
    pub oh: usize,
    pub ux: &'a [f32],
    pub uy: &'a [f32],
}

/// 适配器自检信息（`gpu_check probe` / `--gpu probe`）。
#[derive(Debug, Clone)]
pub struct ProbeInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub software: bool,
    pub max_buffer_size: u64,
    pub max_storage_buffers: u32,
    pub max_workgroup: u32,
    pub max_invocations: u32,
}

// ---------------------------------------------------------------------------
// 大栈线程
// ---------------------------------------------------------------------------

/// 在 32 MB 栈的线程上跑 `f` 并等它结束。
///
/// D3D12 的设备初始化会把调用栈压到几个 MB；libtest 的工作线程栈只有 8 MB，
/// `cargo test` 里直接爆栈。所有 wgpu 入口都从这条线程发起。
fn on_big_stack<T: Send>(f: impl FnOnce() -> Result<T, String> + Send) -> Result<T, String> {
    std::thread::scope(|sc| {
        let h = std::thread::Builder::new()
            .name("dwt-gpu".to_string())
            .stack_size(32 << 20)
            .spawn_scoped(sc, f);
        match h {
            Ok(h) => match h.join() {
                Ok(r) => r,
                Err(_) => Err("gpu worker panicked".to_string()),
            },
            Err(e) => Err(format!("spawn gpu worker: {e}")),
        }
    })
}

// ---------------------------------------------------------------------------
// 适配器选择 / 设备缓存
// ---------------------------------------------------------------------------

/// 软件适配器的名字特征：命中就不是真 GPU。
fn looks_software(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    [
        "basic render",
        "warp",
        "software",
        "llvmpipe",
        "swiftshader",
        "softpipe",
        "virtual display",
        "idddriver",
        "indirect display",
        "remote display",
        "microsoft adapter",
    ]
    .iter()
    .any(|k| n.contains(k))
}

fn backend_rank(b: wgpu::Backend) -> u32 {
    match b {
        wgpu::Backend::Dx12 => 0,
        wgpu::Backend::Vulkan => 1,
        _ => 2,
    }
}

fn device_rank(t: wgpu::DeviceType) -> u32 {
    match t {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 9,
    }
}

struct Ctx {
    #[allow(dead_code)]
    instance: wgpu::Instance,
    #[allow(dead_code)]
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    #[allow(dead_code)]
    module: wgpu::ShaderModule,
    lay: wgpu::BindGroupLayout,
    p_weights: wgpu::ComputePipeline,
    p_anchor: wgpu::ComputePipeline,
    p_reject: wgpu::ComputePipeline,
    p_accum: wgpu::ComputePipeline,
}

static CTX: OnceLock<Mutex<Option<Arc<Ctx>>>> = OnceLock::new();

fn ctx_slot() -> &'static Mutex<Option<Arc<Ctx>>> {
    CTX.get_or_init(|| Mutex::new(None))
}

fn lock_slot() -> std::sync::MutexGuard<'static, Option<Arc<Ctx>>> {
    ctx_slot().lock().unwrap_or_else(|e| e.into_inner())
}

fn build_ctx() -> Result<Ctx, String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::DX12 | wgpu::Backends::VULKAN);
    if adapters.is_empty() {
        return Err("没有可用的 DX12/Vulkan 适配器".to_string());
    }
    let mut best: Option<(u32, u32, wgpu::Adapter, wgpu::AdapterInfo)> = None;
    let mut seen: Vec<String> = Vec::new();
    // 验收用：把真卡也当成软件适配器，走「没有硬件适配器」那条回退路径。
    let force_software = std::env::var_os("DWT_GPU_FORCE_SOFTWARE").is_some();
    for a in adapters {
        let i = a.get_info();
        seen.push(format!("{} [{:?} {:?}]", i.name, i.backend, i.device_type));
        // Python 版的判据是 adapter_type：TypeCpu 一律拒绝，名字像软件的也拒绝
        if force_software || i.device_type == wgpu::DeviceType::Cpu || looks_software(&i.name) {
            continue;
        }
        let key = (backend_rank(i.backend), device_rank(i.device_type));
        if best.as_ref().map(|b| key < (b.0, b.1)).unwrap_or(true) {
            best = Some((key.0, key.1, a, i));
        }
    }
    let Some((_, _, adapter, info)) = best else {
        return Err(format!("适配器全是软件实现：{}", seen.join("; ")));
    };
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("dwt-rs"),
        required_features: wgpu::Features::empty(),
        required_limits: limits.clone(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("request_device: {e}"))?;

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dwt"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let e = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let uni = wgpu::BufferBindingType::Uniform;
    // 一个 layout 覆盖全部 kernel：1 个 uniform + 11 个 storage。
    // 排异那遍要多 3 个（anchor / 6400 桶直方图 / 逐帧计数）。
    if limits.max_storage_buffers_per_shader_stage < 11 {
        return Err(format!(
            "适配器只支持 {} 个 storage buffer/着色阶段，排异那遍要 11 个",
            limits.max_storage_buffers_per_shader_stage
        ));
    }
    let lay = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dwt"),
        entries: &[
            e(0, uni),
            e(1, ro),
            e(2, ro),
            e(3, ro),
            e(4, ro),
            e(5, rw),
            e(6, ro),
            e(7, rw),
            e(8, rw),
            e(9, rw),
            e(10, rw),
            e(11, rw),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dwt"),
        bind_group_layouts: &[&lay],
        push_constant_ranges: &[],
    });
    let pipe = |name: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let p_weights = pipe("k_weights");
    let p_anchor = pipe("k_anchor");
    let p_reject = pipe("k_reject");
    let p_accum = pipe("k_accum");

    Ok(Ctx {
        instance,
        adapter,
        device,
        queue,
        info,
        limits,
        module,
        lay,
        p_weights,
        p_anchor,
        p_reject,
        p_accum,
    })
}

fn ctx() -> Result<Arc<Ctx>, String> {
    {
        let g = lock_slot();
        if let Some(c) = g.as_ref() {
            return Ok(Arc::clone(c));
        }
    }
    let built = Arc::new(on_big_stack(build_ctx)?);
    *lock_slot() = Some(Arc::clone(&built));
    Ok(built)
}

/// 适配器自检。故意不复用缓存：它要能在任何线程回答「这台机器有没有真 GPU」。
pub fn probe() -> Result<ProbeInfo, String> {
    on_big_stack(|| {
        let c = build_ctx()?;
        Ok(ProbeInfo {
            name: c.info.name.clone(),
            backend: format!("{:?}", c.info.backend),
            device_type: format!("{:?}", c.info.device_type),
            software: c.info.device_type == wgpu::DeviceType::Cpu || looks_software(&c.info.name),
            max_buffer_size: c.limits.max_buffer_size,
            max_storage_buffers: c.limits.max_storage_buffers_per_shader_stage,
            max_workgroup: c.limits.max_compute_workgroup_size_x,
            max_invocations: c.limits.max_compute_invocations_per_workgroup,
        })
    })
}

/// 有真 GPU 才返回 true（软件适配器不算）。
pub fn available() -> bool {
    ctx().is_ok()
}

/// 跑日志用的适配器摘要。
pub fn adapter_info() -> String {
    match ctx() {
        Ok(c) => format!("{} [{:?} {:?}]", c.info.name, c.info.backend, c.info.device_type),
        Err(_) => "unavailable".to_string(),
    }
}

fn erfc(x: f32) -> f32 {
    let z = x.abs();
    if z > 3.0 {
        return if x > 0.0 { 0.0 } else { 2.0 };
    }
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let v = poly * (-z * z).exp();
    if x >= 0.0 { v } else { 2.0 - v }
}

// ---------------------------------------------------------------------------
// 主入口
// ---------------------------------------------------------------------------

fn buf(device: &wgpu::Device, size: u64, usage: wgpu::BufferUsages, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage,
        mapped_at_creation: false,
    })
}

/// 权重 → 排异 → 累加，全部在 GPU 上跑；失败一律返回 `Err`（调用方回退 CPU）。
pub fn stack_gpu(inp: &GpuInput) -> Result<(Img, Vec<f32>), String> {
    let n = inp.frames.len();
    if n == 0 {
        return Err("没有帧".to_string());
    }
    if n > MAX_FRAMES {
        return Err(format!("frames={n} > MAX_FRAMES={MAX_FRAMES}"));
    }
    if inp.c.len() != n || inp.s.len() != n || inp.ux.len() != n || inp.uy.len() != n {
        return Err("逐帧参数长度不一致".to_string());
    }
    if inp.has_sig && inp.sig.len() != n {
        return Err("sig 长度与帧数不一致".to_string());
    }
    if inp.ow == 0 || inp.oh == 0 {
        return Err("输出网格为空".to_string());
    }
    let (h, w) = (inp.r.h, inp.r.w);
    if h == 0 || w == 0 || inp.r.d.len() != h * w {
        return Err("R 场尺寸不一致".to_string());
    }
    for f in inp.frames {
        if f.w != w || f.h != h {
            return Err("帧尺寸不一致".to_string());
        }
    }
    let nout = inp.ow * inp.oh;
    on_big_stack(|| run(inp, n, h, w, nout))
}

fn run(inp: &GpuInput, n: usize, h: usize, w: usize, nout: usize) -> Result<(Img, Vec<f32>), String> {
    let c = ctx()?;
    let dev = &c.device;
    let q = &c.queue;
    let np = h * w;

    // ------- 单缓冲/单带容量 ------------------------------------------------
    let min_cap = c
        .limits
        .max_buffer_size
        .min(c.limits.max_storage_buffer_binding_size as u64);
    let per_band_limit = (min_cap / 2).min(BAND_BUDGET / 2);
    // 每行带占 2 份 × n 帧 × W × 4B
    let row_bytes = 2 * n * w * 4;
    if (row_bytes as u64) > per_band_limit {
        return Err(format!(
            "单行带就已超预算（{row_bytes} B > {per_band_limit} B），帧数/宽度太大"
        ));
    }
    let max_src_rows = (per_band_limit / row_bytes as u64).max(1) as usize;

    let out_bytes = (nout * 4) as u64;
    if out_bytes > OUT_BUDGET.min(min_cap) {
        return Err(format!(
            "输出网格 {nout} px 需要 {out_bytes} B，超过单缓冲上限 {}",
            OUT_BUDGET.min(min_cap)
        ));
    }

    // ------- 常量缓冲 -------------------------------------------------------
    let mut cs: Vec<f32> = Vec::with_capacity(2 * n);
    cs.extend_from_slice(inp.c);
    cs.extend_from_slice(inp.s);
    let mut sh: Vec<f32> = Vec::with_capacity(2 * n);
    sh.extend_from_slice(inp.ux);
    sh.extend_from_slice(inp.uy);
    let sig_host: Vec<f32> = if inp.has_sig { inp.sig.to_vec() } else { vec![1.0; n] };

    let l_cap = if inp.cap > 0.0 && inp.cap < 1.0 && n > 1 {
        0.5 * (((n - 1) as f32 * inp.cap / (1.0 - inp.cap)).max(1e-9)).ln()
    } else {
        1e30
    };
    let mut flags = 0u32;
    if inp.has_sig {
        flags |= FLAG_SIG;
    }
    if inp.drizzle_style {
        flags |= FLAG_DRIZZLE;
    }
    if inp.rej_k > 0.0 {
        flags |= FLAG_REJ;
    }

    let usage_c = wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_DST
        | wgpu::BufferUsages::COPY_SRC;

    let b_cs = buf(dev, (2 * n * 4) as u64, usage_c, "cs");
    q.write_buffer(&b_cs, 0, bytemuck::cast_slice(&cs));
    let b_sig = buf(dev, (n * 4) as u64, usage_c, "sig");
    q.write_buffer(&b_sig, 0, bytemuck::cast_slice(&sig_host));
    let b_sh = buf(dev, (2 * n * 4) as u64, usage_c, "sh");
    q.write_buffer(&b_sh, 0, bytemuck::cast_slice(&sh));
    let b_r = buf(dev, (np * 4) as u64, usage_c, "rfield");
    q.write_buffer(&b_r, 0, bytemuck::cast_slice(&inp.r.d));
    let b_out = buf(dev, out_bytes, usage_c, "out");
    let b_neff = buf(dev, out_bytes, usage_c, "neff");
    // 排异那遍的全局状态：anchor 逐像素常驻，直方图/计数跨带累加。
    let b_anchor = buf(dev, (np * 4) as u64, usage_c, "anchor");
    let b_hist = buf(dev, (n * NB * 4) as u64, usage_c, "hist");
    let b_cnt = buf(dev, (n * 4) as u64, usage_c, "cnt");
    let mk_bg = |b_uni: &wgpu::Buffer, b_frames: &wgpu::Buffer, b_w: &wgpu::Buffer| {
        dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dwt"),
            layout: &c.lay,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b_uni.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_r.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_cs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_sig.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_frames.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: b_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b_sh.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: b_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: b_neff.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: b_anchor.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: b_hist.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: b_cnt.as_entire_binding() },
            ],
        })
    };

    // ------- 输出带规划 -----------------------------------------------------
    let fp = 0.5 * inp.s_scale * inp.pixfrac;
    let r_src = (fp + 0.5) / inp.s_scale;
    // span ≈ (obh-1)/s + 2r + 1  <= max_src_rows
    let obh_max = (((max_src_rows as f32) - 2.0 * r_src - 1.0).max(1.0) * inp.s_scale) as usize;
    let obh = obh_max.clamp(1, inp.oh);

    let mut bands: Vec<(usize, usize, usize, usize)> = Vec::new(); // (o0, o1, s0, s1)
    let mut o0 = 0usize;
    while o0 < inp.oh {
        let o1 = (o0 + obh).min(inp.oh);
        let cy0 = o0 as f32 + 0.5;
        let cy1 = (o1 - 1) as f32 + 0.5;
        let sy0 = ((cy0 - inp.oy) / inp.s_scale - 0.5 - r_src).floor().max(0.0) as usize;
        let sy1 = (((cy1 - inp.oy) / inp.s_scale - 0.5 + r_src).ceil() as i64 + 1)
            .clamp(0, h as i64) as usize;
        bands.push((o0, o1, sy0, sy1.min(h)));
        o0 = o1;
    }

    let mut out = Img::new(inp.ow, inp.oh);
    let neff;

    let t0 = std::time::Instant::now();
    println!(
        "[wgpu][start] t={:.3} adapter=\"{}\" n={n} grid={w}x{h} out={}x{} bands={} obh={obh} max_src_rows={max_src_rows}",
        epoch(),
        c.info.name,
        inp.ow,
        inp.oh,
        bands.len()
    );

    let mut peak_bytes: u64 = out_bytes * 2 + (np * 4) as u64 * 2 + (n * NB * 4) as u64 + 256;
    let mut rej_any = false;

    let mk_params = |np_: usize, fh_: usize, obh_: usize, oh0_: usize, row0_: usize, m_r: f32, gx: u32| Params {
        n: n as u32,
        np: np_ as u32,
        ow: inp.ow as u32,
        oh: inp.oh as u32,
        fh: fh_ as u32,
        fw: w as u32,
        a_exp: inp.a_exp,
        b_exp: inp.b_exp,
        beta: inp.beta,
        cap_l: l_cap,
        sky: inp.sky,
        rej_k: inp.rej_k,
        rej_frac: inp.rej_frac,
        m_ratio: m_r,
        s: inp.s_scale,
        oxp: inp.ox,
        oyp: inp.oy,
        pixfrac: inp.pixfrac,
        expected: n as f32 * erfc(inp.rej_k / std::f32::consts::SQRT_2),
        flags,
        obh: obh_ as u32,
        oh0: oh0_ as u32,
        row0: row0_ as u32,
        gx,
    };

    // ------- phase A：整幅图的 `m`（细节配额）--------------------------------
    // CPU 的 `m` 是整幅统计量（逐帧 P99 再取中位数），必须在任何像素被排异之前
    // 算出来，所以先只跑 anchor + 直方图，回读后再进主循环。
    let mut m_ratio_eff = inp.m_ratio;
    if inp.rej_k > 0.0 && inp.r.w > 0 {
        for (bi, &(_b0, _b1, s0, s1)) in bands.iter().enumerate() {
            let bh = s1.saturating_sub(s0).max(1);
            let bnp = bh * w;
            let b_frames = buf(dev, (n * bnp * 4) as u64, usage_c, "frames-a");
            let b_w = buf(dev, 4, usage_c, "w-a");
            for (f, img) in inp.frames.iter().enumerate() {
                let src = &img.d[s0 * w..s1 * w];
                q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
            }
            let (gx, gy) = grid_for(bnp);
            let pb = mk_params(bnp, bh, 0, 0, s0, 0.0, gx);
            let b_uni = buf(
                dev,
                std::mem::size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                "params-a",
            );
            q.write_buffer(&b_uni, 0, bytemuck::bytes_of(&pb));
            let bg = mk_bg(&b_uni, &b_frames, &b_w);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("anchor"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&c.p_anchor);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            q.submit(Some(enc.finish()));
            dev.poll(wgpu::PollType::wait())
                .map_err(|e| format!("poll phase A 带 {bi}: {e}"))?;
        }
        let hist = read_back::<u32>(&c, &b_hist, n * NB)?;
        let cnt = read_back::<u32>(&c, &b_cnt, n)?;
        m_ratio_eff = m_from_hist(&hist, &cnt, n);
        println!("[wgpu][m] detail_ratio={m_ratio_eff:.9}");
    }

    for (bi, &(bo0, bo1, s0, s1)) in bands.iter().enumerate() {
        let bh = s1.saturating_sub(s0).max(1);
        let bnp = bh * w;
        let band_bytes = (2 * n * bnp * 4) as u64;
        peak_bytes = peak_bytes.max(
            out_bytes * 2 + (np * 4) as u64 * 2 + (n * NB * 4) as u64 + band_bytes,
        );
        if band_bytes / 2 > per_band_limit {
            return Err(format!("带 {bi} 的缓冲 {band_bytes} B 超预算"));
        }

        let b_frames = buf(dev, band_bytes / 2, usage_c, "frames-band");
        let b_w = buf(dev, band_bytes / 2, usage_c, "w-band");
        for (f, img) in inp.frames.iter().enumerate() {
            let src = &img.d[s0 * w..s1 * w];
            q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
        }

        let (gx, gy) = grid_for(bnp);
        let pb = mk_params(bnp, bh, bo1 - bo0, bo0, s0, m_ratio_eff, gx);
        let b_uni = buf(
            dev,
            std::mem::size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "params",
        );
        q.write_buffer(&b_uni, 0, bytemuck::bytes_of(&pb));

        let bg = mk_bg(&b_uni, &b_frames, &b_w);

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("weights"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&c.p_weights);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reject"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&c.p_reject);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        {
            let obnp = (bo1 - bo0) * inp.ow;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("accum"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&c.p_accum);
            // accum 的输出下标同样走 `gid.x + gid.y * (p.gx * 64u)`，只是行数更多：
            // 沿用同一 gx，把多出来的块摊到 y 上。
            let agy = (((obnp as u64).div_ceil(WORKGROUP as u64)).div_ceil(gx as u64)).max(1) as u32;
            pass.dispatch_workgroups(gx, agy, 1);
        }
        q.submit(Some(enc.finish()));
        dev.poll(wgpu::PollType::wait())
            .map_err(|e| format!("poll 带 {bi}: {e}"))?;
        if inp.rej_k > 0.0 {
            rej_any = true;
        }
    }

    let out_host = read_back(&c, &b_out, nout)?;
    let neff_host = read_back(&c, &b_neff, nout)?;
    out.d = out_host;
    neff = neff_host;

    // 结果校验：算错了宁可回退，也别把垃圾写到成品里。三条都不看「像不像 CPU」，
    // 只看 GPU 自己的输出自洽性（覆盖率、有限值比例、量级），所以不需要 CPU 参考。
    {
        // 验收钩子：`DWT_GPU_FAKE_BAD=1` 把输出打坏，用来演示「校验不过回退」这条路。
        if std::env::var_os("DWT_GPU_FAKE_BAD").is_some() {
            out.d.iter_mut().for_each(|v| *v = f32::NAN);
        }
        let finite = out.d.iter().filter(|v| v.is_finite()).count();
        let nonfinite = out.d.len() - finite;
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for (v, w) in out.d.iter().zip(neff.iter()) {
            if v.is_finite() {
                sum += *v as f64 * *w as f64;
                wsum += *w as f64;
            }
        }
        let mean = if wsum > 0.0 { (sum / wsum) as f32 } else { f32::NAN };
        let cover = finite as f64 / out.d.len().max(1) as f64;
        println!(
            "[wgpu][check] finite={finite} nonfinite={nonfinite} cover={cover:.6} mean={mean:.6}"
        );
        if finite == 0 {
            return Err(format!(
                "结果校验不过：{}/{} 个像素全为非有限值",
                nonfinite,
                out.d.len()
            ));
        }
        if inp.drizzle_style && cover < 0.5 {
            return Err(format!("结果校验不过：覆盖率 {cover:.4} < 0.5（带区间算错了？）"));
        }
        if !inp.drizzle_style && !(mean.is_finite() && mean.abs() < 1e12) {
            return Err(format!("结果校验不过：加权均值 {mean} 不像像素值"));
        }
    }

    println!(
        "[wgpu][done] t={:.3} elapsed={:.3}s bands={} rej={} peak_vram≈{:.1} MiB",
        epoch(),
        t0.elapsed().as_secs_f64(),
        bands.len(),
        rej_any,
        peak_bytes as f64 / 1048576.0
    );
    Ok((out, neff))
}

/// CPU `reject_ext` 里那条 6400 桶、0.01 步长的 P99 直方图。
const NB: usize = 6400;

/// 把 GPU 累出来的直方图还原成 CPU 的 `m`：逐帧取「累计到 99% 的桶」，再在 n 个
/// 比值上取中位数。`cnt[i]` 逐帧相同，`cnt=0` 说明整幅图没有一个像素进统计。
fn m_from_hist(hist: &[u32], cnt: &[u32], n: usize) -> f32 {
    if cnt.iter().all(|&c| c == 0) {
        return 0.0;
    }
    let mut ratios = vec![0.0f32; n];
    for i in 0..n {
        let c = cnt[i] as f64;
        if c <= 0.0 {
            continue;
        }
        let want = 0.99 * c;
        let mut acc = 0.0f64;
        let mut r = 64.0f32;
        for b in 0..NB {
            acc += hist[i * NB + b] as f64;
            if acc >= want {
                r = b as f32 * 0.01 + 0.005;
                break;
            }
        }
        ratios[i] = r;
    }
    ratios.sort_by(|a, b| a.total_cmp(b));
    if n % 2 == 1 { ratios[n / 2] } else { 0.5 * (ratios[n / 2 - 1] + ratios[n / 2]) }
}

fn epoch() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn read_back<T: bytemuck::Pod>(c: &Ctx, src: &wgpu::Buffer, count: usize) -> Result<Vec<T>, String> {
    let dev = &c.device;
    let bytes = (count * std::mem::size_of::<T>()) as u64;
    let staging = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: bytes.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
    c.queue.submit(Some(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    dev.poll(wgpu::PollType::wait()).map_err(|e| format!("poll readback: {e}"))?;
    rx.recv()
        .map_err(|e| format!("map channel: {e}"))?
        .map_err(|e| format!("map: {e}"))?;
    let data = slice.get_mapped_range();
    let vals: Vec<T> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    Ok(vals)
}
