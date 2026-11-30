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
/// 单块「全幅帧缓冲」的硬上限：分带压不下去时（例如栈里混了 180° 旋转的帧，
/// 任一输出带都要整幅源高）就只能一次性上传全部帧，这里给出它的天花板。
const SINGLE_BUDGET: u64 = 1280 << 20;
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
  // --- 仿射 / 画布尺度（2.7.139-D）---
  mstep: u32,   // detail_allowance 的取样步长（CPU: (n/probes).max(1)）
  bw: u32,      // 64px 块的列数
  nblk: u32,    // 块总数
  off_bs: u32,  // scratch 里 lim/bsum/bcnt/bmean 的起点（元素下标）
  ntw: u32,     // tap 网格列数 = ceil(ow/3)
  nth: u32,     // tap 网格行数 = ceil(oh/3)
  cgate: f32,   // 画布排异的闸门（CPU `REJ_GATE`）
  mc: f32,      // 细节配额 m（CPU `detail_allowance`）
  kclip_t: f32, // 画布排异的 kclip（CPU `CanvasRule.kclip`）
  i_drop: u32,  // hist 尾部：被丢掉的样本数（跨像素汇总）
  i_tot: u32,   // hist 尾部：参与统计的样本数
  cfa_mask: u32,
};

const FLAG_SIG: u32      = 1u;
const FLAG_DRIZZLE: u32  = 2u;
const FLAG_REJ: u32      = 4u;
/// 输入是 2×3 仿射（`aff`）而不是平移；`k_accum` 走逆仿射包围盒 gather。
const FLAG_AFF: u32      = 8u;
const FLAG_CFA: u32      = 64u;
const FLAG_INLINE_W: u32 = 128u;
/// 画布空间排异（`drzrej::canvas_reject` 的等价物），逐输出像素自带闸门。
const FLAG_CANVAS: u32   = 16u;
/// 这一遍只算 anchor（等权 drizzle 均值），不写 `out`。
const FLAG_ANCHOR: u32   = 32u;

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> rfield: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;      // n 个 C 然后 n 个 S
@group(0) @binding(3) var<storage, read> sig: array<f32>;     // 逐帧 σ
@group(0) @binding(4) var<storage, read> frames: array<f32>;  // n × np（带内）
@group(0) @binding(5) var<storage, read_write> w: array<f32>; // n × np（带内）
@group(0) @binding(6) var<storage, read> aff: array<f32>;      // 6n 个 p0..p5（逐帧 2×3 仿射）
@group(0) @binding(7) var<storage, read_write> outv: array<f32>;
@group(0) @binding(8) var<storage, read_write> neff: array<f32>;
@group(0) @binding(9) var<storage, read_write> anchorv: array<f32>;
@group(0) @binding(10) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> cnt: array<atomic<u32>>;
// 画布排异的临时区：taps(3·ntap) ++ lim(nblk) ++ bsum(nblk) ++ bcnt(nblk) ++ bmean(nblk)
@group(0) @binding(12) var<storage, read_write> scratch: array<f32>;
// 画布空间排异的逐像素计数：ncc=覆盖样本数，nbb=超阈样本数（CPU `canvas_reject` 的 ncov/nbad）
@group(0) @binding(13) var<storage, read_write> ncc: array<atomic<u32>>;
@group(0) @binding(14) var<storage, read_write> nbb: array<atomic<u32>>;
// 排异判定专用的取值平面：CFA 时是插值平面（与 CPU `canvas_reject` 的 frames 一致），
// 否则与 binding 4 是同一块缓冲。累加仍用 binding 4（CFA 时是 mosaic）。
@group(0) @binding(15) var<storage, read> rejf: array<f32>;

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

// 单帧单像素的原始权重（未归一）。CPU 侧见 `stack.rs::strip_weights_ext`。
fn wt_of(i: u32, rp: f32) -> f32 {
  let lc = log(max(cs[i], 1e-12));
  let ls = log(max(cs[p.n + i], 1e-12));
  var lw = p.a_exp * rp * lc + (p.b_exp * (1.0 - rp) + p.beta * rp) * ls;
  if (p.cap_l < 1e29) { lw = clamp(lw, -p.cap_l, p.cap_l); }
  return exp(lw);
}

@compute @workgroup_size(64)
fn k_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
  let px = gid.x + gid.y * (p.gx * 64u);
  if (px >= p.np) { return; }
  let inline_w = (p.flags & FLAG_INLINE_W) != 0u;
  let rp = rfield[p.row0 * p.fw + px];
  var acc = 0.0;
  for (var i = 0u; i < p.n; i = i + 1u) {
    let val = wt_of(i, rp);
    if (!inline_w) { w[i * p.np + px] = val; }
    acc = acc + val;
  }
  // CPU: mean = max(sum / n, 1e-30)，再 w /= mean（两遍，与 mean 的累加次序一致）
  let mean = max(acc / f32(p.n), 1e-30);
  if (inline_w) {
    // 内联模式只保留归一化因子，累加核里按需重算（省 n× 的权重缓冲）
    w[px] = mean;
  } else {
    for (var i = 0u; i < p.n; i = i + 1u) {
      w[i * p.np + px] = w[i * p.np + px] / mean;
    }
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

  // 剔除率：CPU 的 `reject_ext` 也是「丢掉数 / 参与数」，所以这里按样本计。
  for (var i = 0u; i < nn; i = i + 1u) {
    if (w[i * p.np + px] > 0.0) { atomicAdd(&hist[p.i_tot], 1u); }
  }
  for (var i = 0u; i < nn; i = i + 1u) {
    if (mtst(bl, bh_, i)) {
      if (w[i * p.np + px] > 0.0) { atomicAdd(&hist[p.i_drop], 1u); }
      w[i * p.np + px] = 0.0;
    }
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
  let g = oyi * p.ow + oxi;
  let fp = 0.5 * p.s * p.pixfrac;
  let canvas = (p.flags & FLAG_CANVAS) != 0u;
  let anchor_only = (p.flags & FLAG_ANCHOR) != 0u;
  let cfa = (p.flags & FLAG_CFA) != 0u;
  // 覆盖半径 + 归格半径：|cx−fx| ≤ fp（正权重）与 |fx−cx| ≤ 0.5（中心归格），
  // 两个都要覆盖，所以取 max。源栅格里的包围盒半径 = 半径 × (|i00|+|i01|)。
  // `overlap(fp,d)` 的支撑是 |d| < fp+0.5（不是 fp）：1px 像素与 2fp 宽的液滴
  // 在画布上做面积重叠，半径就是 fp+0.5。取小了会漏掉角上的四邻像素。
  let reach = fp + 0.5 + 1e-4;

  var num = 0.0;
  var den = 0.0;
  var sw2 = 0.0;
  // drizzle 口径下 `neff` 输出的是「有几帧碰到过这个输出像素」（Acc::cov /
  // main.rs 的 cov_acc），n ≤ 64 用两个字装得下。
  var ml: u32 = 0u;
  var mh: u32 = 0u;
  // 画布排异：样本按自身中心格查 ncc/nbb，命中闸门的坏样本直接不参与累加（与 CPU 等序）。

  // 该输出像素的 winsor 尺度（64px 块常量，CPU `winsor_block_scale` 的广播值）。
  var sc = 0.0;
  if (canvas) {
    let bi = (oyi / 64u) * p.bw + oxi / 64u;
    sc = scratch[p.off_bs + 3u * p.nblk + bi];
  }

  for (var f = 0u; f < p.n; f = f + 1u) {
    let p0 = aff[8u * f];
    let p1 = aff[8u * f + 1u];
    let p2 = aff[8u * f + 2u];
    let p3 = aff[8u * f + 3u];
    let p4 = aff[8u * f + 4u];
    let p5 = aff[8u * f + 5u];
    let det = p0 * p4 - p1 * p3;
    if (abs(det) < 1e-20) { continue; }
    let i00 = p4 / det;
    let i01 = -p1 / det;
    let i10 = -p3 / det;
    let i11 = p0 / det;
    let dx = cx - p2;
    let dy = cy - p5;
    let sx = i00 * dx + i01 * dy - 0.5;
    let sy = i10 * dx + i11 * dy - 0.5;
    let rx = reach * (abs(i00) + abs(i01));
    let ry = reach * (abs(i10) + abs(i11));
    let i0 = max(i32(ceil(sx - rx)), 0);
    let i1 = min(i32(floor(sx + rx)), i32(p.fw) - 1);
    let j0 = max(i32(ceil(sy - ry)), i32(p.row0));
    let j1 = min(i32(floor(sy + ry)), i32(p.row0 + p.fh) - 1);
    if (i0 > i1 || j0 > j1) { continue; }
    for (var y = j0; y <= j1; y = y + 1) {
      let yc = f32(y) + 0.5;
      let base = f * p.np + u32(y - i32(p.row0)) * p.fw;
      for (var x = i0; x <= i1; x = x + 1) {
        if (cfa) {
          let py = u32(aff[8u * f + 6u]);
          let px = u32(aff[8u * f + 7u]);
          let bit = ((u32(y) + py) & 1u) * 2u + ((u32(x) + px) & 1u);
          if (((p.cfa_mask >> bit) & 1u) == 0u) { continue; }
        }
        let xc = f32(x) + 0.5;
        let fx = p0 * xc + p1 * yc + p2;
        let fy = p3 * xc + p4 * yc + p5;
        let wx = overlap(fp, cx - fx);
        let wy = overlap(fp, cy - fy);
        let a = wx * wy;
        if (a <= 0.0) { continue; }
        let idx = base + u32(x);
        if (anchor_only) {
          // CPU 的 anchor = `drizzle_add_many(w = ones)`：权重恒 1，不读 w。
          mset(&ml, &mh, f);
          num = num + frames[idx] * a;
          den = den + a;
          sw2 = sw2 + a * a;
          continue;
        }
        // 带内下标：`rfield`/`w` 都是按带上传的，行号必须减掉 `row0`
        let sx_i = u32(y - i32(p.row0)) * p.fw + u32(x);
        var wt = w[idx];
        if ((p.flags & FLAG_INLINE_W) != 0u) {
          wt = wt_of(f, rfield[p.row0 * p.fw + sx_i]) / max(w[sx_i], 1e-30);
        }
        if (wt <= 0.0) { continue; }
        // CPU `canvas_reject` 的口径：样本按**自身中心格** q=(floor(fx),floor(fy)) 判，
        // 判掉之后它对所有覆盖到的输出像素都不再贡献（源权重整体清零）。
        if (canvas) {
          let qx = floor(fx);
          let qy = floor(fy);
          if (qx >= 0.0 && qy >= 0.0 && qx < f32(p.ow) && qy < f32(p.oh)) {
            let q1 = u32(qy) * p.ow + u32(qx);
            let nc = atomicLoad(&ncc[q1]);
            let nb = atomicLoad(&nbb[q1]);
            if (nb > 0u && nb < nc && (f32(nb) - p.expected) <= max(p.cgate * f32(nc), 1.0)) {
              let aq = anchorv[q1];
              let sq = scratch[p.off_bs + 3u * p.nblk + (u32(qy) / 64u) * p.bw + u32(qx) / 64u];
              if (sq > 0.0 && aq == aq) {
                let rv = rfield[p.row0 * p.fw + sx_i];
                let t = p.kclip_t * max(sq, 1e-30)
                        + p.mc * clamp(rv, 0.0, 1.0) * max(aq - p.sky, 0.0);
                if (abs(rejf[idx] - aq) > t) { continue; }
              }
            }
          }
        }
        mset(&ml, &mh, f);
        // 与 CPU 同序：v = raw·wt，然后 num += v·a；den += a·wt
        let v = frames[idx] * wt;
        num = num + v * a;
        den = den + a * wt;
        sw2 = sw2 + a * a * wt * wt;
      }
    }
  }

  if (anchor_only) {
    anchorv[g] = select(bitcast<f32>(0x7fc00000u), num / den, den > 1e-4 * p.s * p.s);
    return;
  }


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

/// 逐源像素把「中心落在哪个画布像素」统计进 ncc / nbb（CPU `canvas_reject` 的 Pass1）。
/// 这一步必须做成 scatter：判掉的是**源像素**，它影响覆盖到的全部输出像素。
@compute @workgroup_size(64)
fn k_cstat(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tot = p.n * p.np;
  let i = gid.x + gid.y * (p.gx * 64u);
  if (i >= tot) { return; }
  let f = i / p.np;
  let px = i % p.np;
  let y = i32(px / p.fw) + i32(p.row0);
  let x = i32(px % p.fw);
  let p0 = aff[8u * f];
  let p1 = aff[8u * f + 1u];
  let p2 = aff[8u * f + 2u];
  let p3 = aff[8u * f + 3u];
  let p4 = aff[8u * f + 4u];
  let p5 = aff[8u * f + 5u];
  let xc = f32(x) + 0.5;
  let yc = f32(y) + 0.5;
  let fx = p0 * xc + p1 * yc + p2;
  let fy = p3 * xc + p4 * yc + p5;
  let qx = floor(fx);
  let qy = floor(fy);
  if (qx < 0.0 || qy < 0.0 || qx >= f32(p.ow) || qy >= f32(p.oh)) { return; }
  let q = u32(qy) * p.ow + u32(qx);
  atomicAdd(&ncc[q], 1u);
  let aq = anchorv[q];
  let sq = scratch[p.off_bs + 3u * p.nblk + (u32(qy) / 64u) * p.bw + u32(qx) / 64u];
  if (!(sq > 0.0) || aq != aq) { return; }
  let rv = rfield[u32(y - i32(p.row0)) * p.fw + u32(x)];
  let t = p.kclip_t * max(sq, 1e-30) + p.mc * clamp(rv, 0.0, 1.0) * max(aq - p.sky, 0.0);
  if (abs(rejf[i] - aq) > t) { atomicAdd(&nbb[q], 1u); }
}

/// Pass2：按 CPU `canvas_reject` 的分母统计剔除率（丢弃样本 / 全部样本），
/// 与累加走的掩码子集无关——这样 CFA 的剔除率才和 CPU 同口径。
@compute @workgroup_size(64)
fn k_cdrop(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tot = p.n * p.np;
  let i = gid.x + gid.y * (p.gx * 64u);
  if (i >= tot) { return; }
  let f = i / p.np;
  let px = i % p.np;
  let y = i32(px / p.fw) + i32(p.row0);
  let x = i32(px % p.fw);
  let p0 = aff[8u * f];
  let p1 = aff[8u * f + 1u];
  let p2 = aff[8u * f + 2u];
  let p3 = aff[8u * f + 3u];
  let p4 = aff[8u * f + 4u];
  let p5 = aff[8u * f + 5u];
  let xc = f32(x) + 0.5;
  let yc = f32(y) + 0.5;
  let qx = floor(p0 * xc + p1 * yc + p2);
  let qy = floor(p3 * xc + p4 * yc + p5);
  if (qx < 0.0 || qy < 0.0 || qx >= f32(p.ow) || qy >= f32(p.oh)) { return; }
  let q = u32(qy) * p.ow + u32(qx);
  atomicAdd(&hist[p.i_tot], 1u);
  let nc = atomicLoad(&ncc[q]);
  let nb = atomicLoad(&nbb[q]);
  if (nb > 0u && nb < nc && (f32(nb) - p.expected) <= max(p.cgate * f32(nc), 1.0)) {
    let aq = anchorv[q];
    let sq = scratch[p.off_bs + 3u * p.nblk + (u32(qy) / 64u) * p.bw + u32(qx) / 64u];
    if (sq > 0.0 && aq == aq) {
      let rv = rfield[u32(y - i32(p.row0)) * p.fw + u32(x)];
      let t = p.kclip_t * max(sq, 1e-30) + p.mc * clamp(rv, 0.0, 1.0) * max(aq - p.sky, 0.0);
      if (abs(rejf[i] - aq) > t) { atomicAdd(&hist[p.i_drop], 1u); }
    }
  }
}

// ---------------------------------------------------------------------------
// 画布空间排异的三个辅助 kernel（`drzrej.rs` 的 GPU 版）
// ---------------------------------------------------------------------------

/// 逆仿射包围盒：给定画布矩形 [x0,x1)×[y0,y1) 在第 f 帧源栅格里的候选范围。
fn bbox_of(p0: f32, p1: f32, p2: f32, p3: f32, p4: f32, p5: f32,
           x0: f32, x1: f32, y0: f32, y1: f32, reach: f32,
           fw: i32, r0: i32, r1: i32) -> vec4<i32> {
  let det = p0 * p4 - p1 * p3;
  if (abs(det) < 1e-20) { return vec4<i32>(1, 0, 0, 1); }
  let i00 = p4 / det;
  let i01 = -p1 / det;
  let i10 = -p3 / det;
  let i11 = p0 / det;
  let rx = reach * (abs(i00) + abs(i01));
  let ry = reach * (abs(i10) + abs(i11));
  var sx0 = 1e30;
  var sx1 = -1e30;
  var sy0 = 1e30;
  var sy1 = -1e30;
  for (var c = 0u; c < 4u; c = c + 1u) {
    let px = select(x0, x1, (c & 1u) != 0u) - p2;
    let py = select(y0, y1, (c & 2u) != 0u) - p5;
    let sx = i00 * px + i01 * py;
    let sy = i10 * px + i11 * py;
    sx0 = min(sx0, sx);
    sx1 = max(sx1, sx);
    sy0 = min(sy0, sy);
    sy1 = max(sy1, sy);
  }
  let i0 = max(i32(ceil(sx0 - rx - 0.5)), 0);
  let i1 = min(i32(floor(sx1 + rx + 0.5)), fw - 1);
  let j0 = max(i32(ceil(sy0 - ry - 0.5)), r0);
  let j1 = min(i32(floor(sy1 + ry + 0.5)), r1 - 1);
  return vec4<i32>(i0, i1, j0, j1);
}

/// 逐 tap 格（画布 3 的倍数坐标）累 `Σ(v−anchor)` / `Σ(v−anchor)²` / `cnt`。
/// 对应 CPU `winsor_block_scale` 的第 1 步。用 `v−anchor` 做平移，避免 f32 把
/// 3.2e-5 量级的方差淹掉。
@compute @workgroup_size(64)
fn k_taps(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * (p.gx * 64u);
  if (i >= p.ntw * p.nth) { return; }
  let tx = i % p.ntw;
  let ty = i / p.ntw;
  let qx = f32(tx * 3u);
  let qy = f32(ty * 3u);
  if (qy < f32(p.oh0) || qy >= f32(p.oh0 + p.obh)) { return; }
  let cx = qx + 0.5;
  let cy = qy + 0.5;
  let fp = 0.5 * p.s * p.pixfrac;
  // `overlap(fp,d)` 的支撑是 |d| < fp+0.5（不是 fp）：1px 像素与 2fp 宽的液滴
  // 在画布上做面积重叠，半径就是 fp+0.5。取小了会漏掉角上的四邻像素。
  let reach = fp + 0.5 + 1e-4;
  let ntap = p.ntw * p.nth;
  var s1 = 0.0;
  var s2 = 0.0;
  var c = 0.0;
  for (var f = 0u; f < p.n; f = f + 1u) {
    let p0 = aff[8u * f];
    let p1 = aff[8u * f + 1u];
    let p2 = aff[8u * f + 2u];
    let p3 = aff[8u * f + 3u];
    let p4 = aff[8u * f + 4u];
    let p5 = aff[8u * f + 5u];
    let bb = bbox_of(p0, p1, p2, p3, p4, p5, qx, qx + 1.0, qy, qy + 1.0, reach,
                     i32(p.fw), i32(p.row0), i32(p.row0 + p.fh));
    if (bb.x > bb.y || bb.z > bb.w) { continue; }
    for (var y = bb.z; y <= bb.w; y = y + 1) {
      let yc = f32(y) + 0.5;
      let base = f * p.np + u32(y - i32(p.row0)) * p.fw;
      for (var x = bb.x; x <= bb.y; x = x + 1) {
        let xc = f32(x) + 0.5;
        let fx = p0 * xc + p1 * yc + p2;
        let fy = p3 * xc + p4 * yc + p5;
        if (floor(fx) != qx || floor(fy) != qy) { continue; }
        let idx = base + u32(x);
        let a = anchorv[ty * 3u * p.ow + tx * 3u];
        let d = frames[idx] - a;
        s1 = s1 + d;
        s2 = s2 + d * d;
        c = c + 1.0;
      }
    }
  }
  scratch[i] = s1;
  scratch[ntap + i] = s2;
  scratch[2u * ntap + i] = c;
}

/// 逐 64×64 块累 winsor（截断）后的 `Σ|v−anchor|` 与计数。对应 CPU
/// `winsor_block_scale` 的第 3 步：只统计画布坐标为 3 的倍数的像素。
@compute @workgroup_size(64)
fn k_bdev(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * (p.gx * 64u);
  if (i >= p.nblk) { return; }
  let bx = i % p.bw;
  let by = i / p.bw;
  let lim = scratch[p.off_bs + i];
  let x0 = f32(bx * 64u);
  let y0 = f32(by * 64u);
  let x1 = min(x0 + 64.0, f32(p.ow));
  let y1 = min(y0 + 64.0, f32(p.oh));
  if (y0 < f32(p.oh0) || y0 >= f32(p.oh0 + p.obh)) { return; }
  let fp = 0.5 * p.s * p.pixfrac;
  // `overlap(fp,d)` 的支撑是 |d| < fp+0.5（不是 fp）：1px 像素与 2fp 宽的液滴
  // 在画布上做面积重叠，半径就是 fp+0.5。取小了会漏掉角上的四邻像素。
  let reach = fp + 0.5 + 1e-4;
  var sum = 0.0;
  var c = 0.0;
  for (var f = 0u; f < p.n; f = f + 1u) {
    let p0 = aff[8u * f];
    let p1 = aff[8u * f + 1u];
    let p2 = aff[8u * f + 2u];
    let p3 = aff[8u * f + 3u];
    let p4 = aff[8u * f + 4u];
    let p5 = aff[8u * f + 5u];
    let bb = bbox_of(p0, p1, p2, p3, p4, p5, x0, x1, y0, y1, reach,
                     i32(p.fw), i32(p.row0), i32(p.row0 + p.fh));
    if (bb.x > bb.y || bb.z > bb.w) { continue; }
    for (var y = bb.z; y <= bb.w; y = y + 1) {
      // CPU `winsor_block_scale` 第 3 步只在**源行** y%3==0 上取样
      // （`for y { if y % WINSOR_ST != 0 { continue; } }`）。少了这一条会把
      // 样本数放大 3 倍，截尾均值偏向 `lim`，块尺度整体偏大。
      if (y % 3 != 0) { continue; }
      let yc = f32(y) + 0.5;
      let base = f * p.np + u32(y - i32(p.row0)) * p.fw;
      for (var x = bb.x; x <= bb.y; x = x + 1) {
        let xc = f32(x) + 0.5;
        let fx = p0 * xc + p1 * yc + p2;
        let fy = p3 * xc + p4 * yc + p5;
        let qxf = floor(fx);
        let qyf = floor(fy);
        if (qxf < x0 || qxf >= x1 || qyf < y0 || qyf >= y1) { continue; }
        let qi = u32(qxf);
        let qj = u32(qyf);
        if (qi % 3u != 0u || qj % 3u != 0u) { continue; }
        let d = abs(frames[base + u32(x)] - anchorv[qj * p.ow + qi]);
        sum = sum + min(d, lim);
        c = c + 1.0;
      }
    }
  }
  scratch[p.off_bs + p.nblk + i] = sum;
  scratch[p.off_bs + 2u * p.nblk + i] = c;
}

/// `drzrej::detail_allowance` 的 1024 桶直方图：结构像素（R>0.5）上
/// `|v−anchor| / (anchor−sky)` 的 P99，逐帧一次，CPU 再取中位数。
@compute @workgroup_size(64)
fn k_mhist(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * (p.gx * 64u);
  if (i >= p.np) { return; }
  let x = i % p.fw;
  let y = i / p.fw;
  if (rfield[p.row0 * p.fw + i] <= 0.5) { return; }
  let xc = f32(x) + 0.5;
  // 仿射吃的是**绝对**源行：`i` 是带内下标，必须加回 `p.row0`
  // （否则第 2 带起会把行 y 映射到画布行 y，anchor 取错、dev/sig 整条偏高）。
  let yc = f32(y + p.row0) + 0.5;
  for (var f = 0u; f < p.n; f = f + 1u) {
    if (p.mstep > 1u && (f % p.mstep) != 0u) { continue; }
    let p0 = aff[8u * f];
    let p1 = aff[8u * f + 1u];
    let p2 = aff[8u * f + 2u];
    let p3 = aff[8u * f + 3u];
    let p4 = aff[8u * f + 4u];
    let p5 = aff[8u * f + 5u];
    let qxf = floor(p0 * xc + p1 * yc + p2);
    let qyf = floor(p3 * xc + p4 * yc + p5);
    if (qxf < 0.0 || qyf < 0.0 || qxf >= f32(p.ow) || qyf >= f32(p.oh)) { continue; }
    let a = anchorv[u32(qyf) * p.ow + u32(qxf)];
    let sig = a - p.sky;
    if (!(sig > 0.0) || a != a) { continue; }
    let b = abs(frames[f * p.np + i] - a) / sig;
    if (b != b) { continue; }
    let k = u32(clamp(b / 8.0 * 1024.0, 0.0, 1024.0));
    atomicAdd(&hist[f * 1025u + k], 1u);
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
    mstep: u32,
    bw: u32,
    nblk: u32,
    off_bs: u32,
    ntw: u32,
    nth: u32,
    cgate: f32,
    mc: f32,
    kclip_t: f32,
    i_drop: u32,
    i_tot: u32,
    cfa_mask: u32,
}

const FLAG_SIG: u32 = 1;
const FLAG_DRIZZLE: u32 = 2;
const FLAG_REJ: u32 = 4;
const FLAG_AFF: u32 = 8;
const FLAG_CFA: u32 = 64;
const FLAG_INLINE_W: u32 = 128;
const FLAG_CANVAS: u32 = 16;
const FLAG_ANCHOR: u32 = 32;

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
    /// 8n 个浮点（逐帧）：前 6 个是仿射系数 `X = p0·x + p1·y + p2`，
    /// `Y = p3·x + p4·y + p5`（作用在「像素索引 + 0.5」上，与 `drizzle::Plan`
    /// / `drzrej` 同源）；后 2 个是该帧的 CFA 相位偏移 `(oy, ox)`，非 CFA 时写 0。
    /// 排异统计专用的帧集：CFA 累加用 mosaic（只含 1/4 格点），但权重/排异必须与
    /// CPU 一样在插值平面上统计，所以两条路径的帧可以不同。
    pub rej_frames: Option<&'a [Img]>,
    pub p: &'a [f32],
    /// CFA 2×2 相位掩码：bit `(dy&1)*2 + (dx&1)` 为 1 表示该相位属于当前输出通道。
    /// 非 CFA 路径写 `0` 并不要设 `FLAG_CFA`。
    pub cfa_mask: u32,
    /// 画布空间排异（参考网格 + drizzle）；`None` = 只累加，不排异。
    pub canvas: Option<CanvasRej>,
}

/// 画布空间排异的参数（`drzrej::CanvasRule` 里需要标量的那几项）。
#[derive(Clone, Copy, Debug)]
pub struct CanvasRej {
    /// 阈值系数（CPU `CanvasRule.kclip`）
    pub kclip: f32,
    /// 闸门（CPU `REJ_GATE`）
    pub gate: f32,
    /// winsor 的 k（CPU `max(rej_k, 2)`）
    pub scale_k: f32,
    /// `detail_allowance` 的取样步长（CPU `(n / 24).max(1)`）
    pub mstep: usize,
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
                Err(e) => {
                    let msg = if let Some(s) = e.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = e.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown".to_string()
                    };
                    Err(format!("gpu worker panicked: {msg}"))
                }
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
    p_taps: wgpu::ComputePipeline,
    p_cstat: wgpu::ComputePipeline,
    p_cdrop: wgpu::ComputePipeline,
    p_bdev: wgpu::ComputePipeline,
    p_mhist: wgpu::ComputePipeline,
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
    // 一个 layout 覆盖全部 kernel：1 个 uniform + 12 个 storage。
    // 排异那遍要多 3 个（anchor / 6400 桶直方图 / 逐帧计数）；仿射+画布尺度那遍
    // 再多 1 个 scratch（taps / lim / bsum / bcnt / bmean 共用一块）。
    if limits.max_storage_buffers_per_shader_stage < 15 {
        return Err(format!(
            "适配器只支持 {} 个 storage buffer/着色阶段，仿射+画布排异要 15 个",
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
            e(12, rw),
            e(13, rw),
            e(14, rw),
            e(15, ro),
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
    let p_taps = pipe("k_taps");
    let p_bdev = pipe("k_bdev");
    let p_mhist = pipe("k_mhist");
    let p_cstat = pipe("k_cstat");
    let p_cdrop = pipe("k_cdrop");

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
        p_taps,
        p_cstat,
        p_cdrop,
        p_bdev,
        p_mhist,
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
pub fn stack_gpu(inp: &GpuInput) -> Result<(Img, Vec<f32>, f32), String> {
    let n = inp.frames.len();
    if n == 0 {
        return Err("没有帧".to_string());
    }
    if n > MAX_FRAMES {
        return Err(format!("frames={n} > MAX_FRAMES={MAX_FRAMES}"));
    }
    if inp.c.len() != n || inp.s.len() != n {
        return Err("逐帧参数长度不一致".to_string());
    }
    if inp.p.len() != 8 * n {
        return Err(format!("仿射系数长度 {} != 8n={}", inp.p.len(), 8 * n));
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

fn plan_bands(
    p: &[f32],
    n: usize,
    ow: usize,
    oh: usize,
    h: usize,
    fp: f32,
    max_src_rows: usize,
    single_bytes: u64,
    single_limit: u64,
) -> Result<Vec<(usize, usize, usize, usize)>, String> {
    // 每帧逆仿射的 y 半径（保守），用来给带窗口留边。
    let mut max_iy = 0.0f32;
    for f in 0..n {
        let (p0, p1, p3, p4) = (p[8 * f], p[8 * f + 1], p[8 * f + 3], p[8 * f + 4]);
        let det = p0 * p4 - p1 * p3;
        if det.abs() < 1e-20 {
            return Err(format!("第 {f} 帧仿射退化（det={det}）"));
        }
        let i10 = -p3 / det;
        let i11 = p0 / det;
        max_iy = max_iy.max(i10.abs() + i11.abs());
    }
    let reach = (fp + 0.5).max(0.5);
    let ypad = reach * max_iy;
    let win = |o0: usize, o1: usize| -> (usize, usize) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for f in 0..n {
            let (p0, p1, p2, p3, p4, p5) = (
                p[8 * f],
                p[8 * f + 1],
                p[8 * f + 2],
                p[8 * f + 3],
                p[8 * f + 4],
                p[8 * f + 5],
            );
            let det = p0 * p4 - p1 * p3;
            let i10 = -p3 / det;
            let i11 = p0 / det;
            for &cx in &[0.0f32, ow as f32] {
                for &cy in &[o0 as f32, o1 as f32] {
                    let y = i10 * (cx - p2) + i11 * (cy - p5) - 0.5;
                    lo = lo.min(y);
                    hi = hi.max(y);
                }
            }
        }
        let s0 = ((lo - ypad - 1.0).floor()).max(0.0) as usize;
        let s1 = (((hi + ypad).ceil()) as i64 + 2).clamp(0, h as i64) as usize;
        (s0.min(h.saturating_sub(1)), s1.max(s0 + 1).min(h))
    };
    // 贪心分带：先按「每带源行窗口 ≈ max_src_rows」估一个输出行高，再逐带
    // 校验窗口；窗口仍超预算就把带高减半重试。旧实现用「按比例缩带 + 相邻带
    // 跨度不再变小就收下」的启发式，在 n 大（max_src_rows 小）时会退化成
    // obh→1 的数千条带，并且收下的那条带窗口仍是整幅源图（带缓冲直接超预算）。
    let rows_per_out = max_iy.max(1e-3);
    let mut step = ((max_src_rows as f32 / rows_per_out) as usize)
        .saturating_sub(8)
        .clamp(1, oh.max(1));
    let mut bands = Vec::new();
    let mut o0 = 0usize;
    while o0 < oh {
        let mut guard = 0;
        let (o1, s0, s1) = loop {
            let o1 = (o0 + step).min(oh);
            let (s0, s1) = win(o0, o1);
            if s1 - s0 <= max_src_rows || step <= 1 {
                break (o1, s0, s1);
            }
            guard += 1;
            if guard > 8 {
                break (o1, s0, s1);
            }
            step = (step / 2).max(1);
        };
        if s1 - s0 > max_src_rows {
            // 分带压不下去：栈里混了 ~180° 旋转的帧时，任一输出带都要整幅源高。
            // 整幅帧缓冲装得下就退回单带（一次上传，只受 single_limit 约束）。
            if single_bytes.max(1) <= single_limit {
                return Ok(vec![(0, oh, 0, h)]);
            }
            return Err(format!(
                "带窗口 {s1}-{s0}={} 行超过预算 {max_src_rows} 行，整幅 {single_bytes} B 也超过 {single_limit} B（帧数 {n} 太多）",
                s1 - s0
            ));
        }
        bands.push((o0, o1, s0, s1));
        o0 = o1;
    }
    Ok(bands)
}

fn run(inp: &GpuInput, n: usize, h: usize, w: usize, nout: usize) -> Result<(Img, Vec<f32>, f32), String> {
    let c = ctx()?;
    let dev = &c.device;
    let q = &c.queue;
    let np = h * w;
    let cj = inp.canvas;
    let is_canvas = cj.is_some();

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
    // 分带压不下去时的兜底：整幅一次装下（只受显存/单缓冲上限约束）。
    let single_bytes = (n * np * 4) as u64;
    let single_limit = min_cap.min(SINGLE_BUDGET);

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
    let sig_host: Vec<f32> = if inp.has_sig { inp.sig.to_vec() } else { vec![1.0; n] };
    if inp.p.len() != 8 * n {
        return Err(format!("仿射系数长度 {} != 8n={}", inp.p.len(), 8 * n));
    }

    let l_cap = if inp.cap > 0.0 && inp.cap < 1.0 && n > 1 {
        0.5 * (((n - 1) as f32 * inp.cap / (1.0 - inp.cap)).max(1e-9)).ln()
    } else {
        1e30
    };
    let mut flags = FLAG_AFF;
    if inp.cfa_mask != 0 {
        flags |= FLAG_CFA;
    }
    if is_canvas {
        flags |= FLAG_INLINE_W;
    }
    if inp.has_sig {
        flags |= FLAG_SIG;
    }
    if inp.drizzle_style {
        flags |= FLAG_DRIZZLE;
    }
    if inp.rej_k > 0.0 && !is_canvas {
        flags |= FLAG_REJ;
    }
    if is_canvas {
        flags |= FLAG_CANVAS;
    }

    let usage_c =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;

    let b_cs = buf(dev, (2 * n * 4) as u64, usage_c, "cs");
    q.write_buffer(&b_cs, 0, bytemuck::cast_slice(&cs));
    let b_sig = buf(dev, (n * 4) as u64, usage_c, "sig");
    q.write_buffer(&b_sig, 0, bytemuck::cast_slice(&sig_host));
    let b_aff = buf(dev, (8 * n * 4) as u64, usage_c, "aff");
    q.write_buffer(&b_aff, 0, bytemuck::cast_slice(inp.p));
    let b_r = buf(dev, (np * 4) as u64, usage_c, "rfield");
    q.write_buffer(&b_r, 0, bytemuck::cast_slice(&inp.r.d));
    let b_out = buf(dev, out_bytes, usage_c, "out");
    let b_neff = buf(dev, out_bytes, usage_c, "neff");

    // 画布排异的元数据布局（元素下标，全部挤在 scratch 里）
    let (ntw, nth, ntap, bw_, bhh, nblk, off_bs, scratch_floats) = if is_canvas {
        let ntw = inp.ow.div_ceil(3);
        let nth = inp.oh.div_ceil(3);
        let ntap = ntw * nth;
        let bw_ = inp.ow.div_ceil(64);
        let bhh = inp.oh.div_ceil(64);
        let nblk = bw_ * bhh;
        (ntw, nth, ntap, bw_, bhh, nblk, 3 * ntap, 3 * ntap + 4 * nblk)
    } else {
        (0, 0, 0, 0, 0, 0, 0, 0)
    };

    // 排异那遍的全局状态：anchor 逐像素常驻，直方图/计数跨带累加。
    let b_anchor = buf(
        dev,
        if is_canvas { out_bytes } else { (np * 4) as u64 },
        usage_c,
        "anchor",
    );
    let b_hist = buf(
        dev,
        // 尾部两槽（`i_drop` / `i_tot`）两条路径都要：帧空间排异也要报剔除率。
        if is_canvas {
            // +2：i_drop/i_tot；+32：诊断用的 (ncov, nbadv) 分布直方图
            ((n * 1025 + 40) * 4) as u64
        } else {
            ((n * NB + 2) * 4) as u64
        },
        usage_c,
        "hist",
    );
    let b_cnt = buf(
        dev,
        if is_canvas { 4 } else { (n * 4) as u64 },
        usage_c,
        "cnt",
    );
    let b_scratch = buf(
        dev,
        if is_canvas {
            (scratch_floats * 4).max(16) as u64
        } else {
            16
        },
        usage_c,
        "scratch",
    );
    // 画布排异的逐像素计数（CPU `canvas_reject` 的 ncov / nbad）
    let canvas_px = inp.ow * inp.oh;
    let b_nc = buf(dev, if is_canvas { (canvas_px * 4) as u64 } else { 16 }, usage_c, "ncc");
    let b_nb = buf(dev, if is_canvas { (canvas_px * 4) as u64 } else { 16 }, usage_c, "nbb");
    let mk_bg = |b_uni: &wgpu::Buffer,
                 b_frames: &wgpu::Buffer,
                 b_w: &wgpu::Buffer,
                 b_rej: &wgpu::Buffer| {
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
                wgpu::BindGroupEntry { binding: 6, resource: b_aff.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: b_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: b_neff.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: b_anchor.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: b_hist.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: b_cnt.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: b_scratch.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: b_nc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: b_nb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: b_rej.as_entire_binding() },
            ],
        })
    };

    // ------- 输出带规划（仿射版）-------------------------------------------
    let fp = 0.5 * inp.s_scale * inp.pixfrac;
    let bands = plan_bands(inp.p, n, inp.ow, inp.oh, h, fp, max_src_rows, single_bytes, single_limit)?;
    let obh0 = bands.first().map(|b| b.1 - b.0).unwrap_or(0);

    let mut out = Img::new(inp.ow, inp.oh);
    let neff;

    let t0 = std::time::Instant::now();
    println!(
        "[wgpu][start] t={:.3} adapter=\"{}\" n={n} grid={w}x{h} out={}x{} bands={} obh={obh0} max_src_rows={max_src_rows} aff=1 canvas={is_canvas}",
        epoch(),
        c.info.name,
        inp.ow,
        inp.oh,
        bands.len()
    );

    let mut peak_bytes: u64 = out_bytes * 2;
    let mut rej_any = false;
    // canvas 前置统计（anchor / taps / bdev / m 直方图）与帧空间 m 前置都读
    // `rej_frames`：CFA 的主累加是 mosaic，但排异必须在插值平面上统计。
    let src_frames: &[Img] = inp.rej_frames.unwrap_or(inp.frames);
    // 前置各遍（anchor / taps / bdev / mhist / cstat / cdrop）都在**完整平面**上统计，
    // 与 CPU 对齐（`drzrej` 的 anchor 是 `cfa: None` 的等权 drizzle，winsor 的 σ 也按整平面取样）。
    // CFA 的 2×2 相位只用于最终累加。
    let pre_flags = flags & !FLAG_CFA;
    let mut m_ratio_eff = inp.m_ratio;
    let mut rej_rate = 0.0f32;

    #[derive(Clone, Copy)]
    struct Knobs {
        np: usize,
        fh: usize,
        obh: usize,
        oh0: usize,
        row0: usize,
        m_r: f32,
        gx: u32,
        flags: u32,
        expected: f32,
    }
    let mkp = |k: Knobs| Params {
        n: n as u32,
        np: k.np as u32,
        ow: inp.ow as u32,
        oh: inp.oh as u32,
        fh: k.fh as u32,
        fw: w as u32,
        a_exp: inp.a_exp,
        b_exp: inp.b_exp,
        beta: inp.beta,
        cap_l: l_cap,
        sky: inp.sky,
        rej_k: inp.rej_k,
        rej_frac: inp.rej_frac,
        m_ratio: k.m_r,
        s: inp.s_scale,
        oxp: inp.ox,
        oyp: inp.oy,
        pixfrac: inp.pixfrac,
        expected: k.expected,
        flags: k.flags,
        obh: k.obh as u32,
        oh0: k.oh0 as u32,
        row0: k.row0 as u32,
        gx: k.gx,
        mstep: cj.map(|v| v.mstep as u32).unwrap_or(1),
        bw: bw_ as u32,
        nblk: nblk as u32,
        off_bs: off_bs as u32,
        ntw: ntw as u32,
        nth: nth as u32,
        cgate: cj.map(|v| v.gate).unwrap_or(1.0 / 3.0),
        // 细节配额：CPU `thresh()` 里 `kclip·scale + m·R·(anchor−sky)`，m 缺失会把
        // 结构像素的阈值压到只剩 `kclip·scale`，随机噪点被误剔。
        mc: k.m_r,
        kclip_t: cj.map(|v| v.kclip).unwrap_or(inp.rej_k),
        i_drop: (if is_canvas { n * 1025 } else { n * NB }) as u32,
        i_tot: (if is_canvas { n * 1025 + 1 } else { n * NB + 1 }) as u32,
        cfa_mask: inp.cfa_mask,
    };
    let params_buf = |pb: &Params| {
        let b = buf(
            dev,
            std::mem::size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "params",
        );
        q.write_buffer(&b, 0, bytemuck::bytes_of(pb));
        b
    };

    // ------- 画布空间排异的前置：anchor → taps → lim → bdev → m ------------
    if let Some(cv) = cj {
        // 1) anchor：等权 drizzle 均值（CPU `drizzle_add_many(w = ones)`）
        for &(bo0, bo1, s0, s1) in &bands {
            let bh = s1.saturating_sub(s0).max(1);
            let bnp = bh * w;
            let band_bytes = (n * bnp * 4) as u64;
            if band_bytes > single_limit {
                return Err(format!("带缓冲 {band_bytes} B 超预算 {single_limit} B"));
            }
            let b_frames = buf(dev, band_bytes, usage_c, "frames-anchor");
            let b_w = buf(dev, 16, usage_c, "w-anchor");
            for (f, img) in src_frames.iter().enumerate() {
                let src = &img.d[s0 * w..s1 * w];
                q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
            }
            let (gx, gy) = grid_for(bnp);
            let pb = mkp(Knobs {
                np: bnp,
                fh: bh,
                obh: bo1 - bo0,
                oh0: bo0,
                row0: s0,
                m_r: 0.0,
                gx,
                flags: pre_flags | FLAG_ANCHOR,
                expected: 0.0,
            });
            let b_uni = params_buf(&pb);
            let bg = mk_bg(&b_uni, &b_frames, &b_w, &b_frames);
            let obnp = (bo1 - bo0) * inp.ow;
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("anchor-canvas"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&c.p_accum);
                let agy = (((obnp as u64).div_ceil(WORKGROUP as u64)).div_ceil(gx as u64)).max(1) as u32;
                pass.dispatch_workgroups(gx, agy, 1);
            }
            q.submit(Some(enc.finish()));
            dev.poll(wgpu::PollType::wait())
                .map_err(|e| format!("poll anchor 带 {s0}..{s1}: {e}"))?;
        }

        // 2) taps：逐 tap 格累 Σ(v−anchor) / Σ(v−anchor)² / cnt
        for &(_bo0, _bo1, s0, s1) in &bands {
            let bh = s1.saturating_sub(s0).max(1);
            let bnp = bh * w;
            let b_frames = buf(dev, (n * bnp * 4) as u64, usage_c, "frames-taps");
            let b_w = buf(dev, 16, usage_c, "w-taps");
            for (f, img) in src_frames.iter().enumerate() {
                let src = &img.d[s0 * w..s1 * w];
                q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
            }
            let (gx, gy) = grid_for(ntap);
            let pb = mkp(Knobs {
                np: bnp,
                fh: bh,
                obh: _bo1 - _bo0,
                oh0: _bo0,
                row0: s0,
                m_r: 0.0,
                gx,
                flags: pre_flags,
                expected: 0.0,
            });
            let b_uni = params_buf(&pb);
            let bg = mk_bg(&b_uni, &b_frames, &b_w, &b_frames);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("taps"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&c.p_taps);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            q.submit(Some(enc.finish()));
            dev.poll(wgpu::PollType::wait())
                .map_err(|e| format!("poll taps 带 {s0}..{s1}: {e}"))?;
        }
        let taps = read_back::<f32>(&c, &b_scratch, 3 * ntap)?;
        // sigma → 逐 64×64 块的 winsor 上界 lim
        let mut lim = vec![f32::INFINITY; nblk];
        {
            let kh = cv.scale_k.max(1.0);
            for by in 0..bhh {
                // 与 CPU 完全同窗：`iy = (y0+st-1)/st` 起、`while iy*st < y1`
                // （之前用 floor(y0/3) 起，把上一块的边界行也算进来，
                // 且右/下边界块会多收一行 σ）。
                let ty0 = (by * 64 + 2) / 3;
                let ty1 = (((by * 64 + 64).min(inp.oh)).saturating_sub(1)) / 3;
                for bx in 0..bw_ {
                    let tx0 = (bx * 64 + 2) / 3;
                    let tx1 = (((bx * 64 + 64).min(inp.ow)).saturating_sub(1)) / 3;
                    let mut vals: Vec<f32> = Vec::new();
                    for ty in ty0..=ty1.min(nth.saturating_sub(1)) {
                        if ty * 3 >= inp.oh || ty < ty0 {
                            continue;
                        }
                        for tx in tx0..=tx1.min(ntw.saturating_sub(1)) {
                            if tx * 3 >= inp.ow || tx < tx0 {
                                continue;
                            }
                            let i = ty * ntw + tx;
                            let cnt = taps[2 * ntap + i];
                            if cnt < 2.0 {
                                continue;
                            }
                            let mean = taps[i] / cnt;
                            let var = (taps[ntap + i] / cnt - mean * mean).max(0.0);
                            let s = var.sqrt();
                            if s > 0.0 {
                                vals.push(s);
                            }
                        }
                    }
                    vals.sort_by(|a, b| a.total_cmp(b));
                    if !vals.is_empty() {
                        // CPU 对偶数个样本取中间两个的平均（`0.5*(a+b)`）。
                        let n = vals.len();
                        let med = if n % 2 == 1 {
                            vals[n / 2]
                        } else {
                            0.5 * (vals[n / 2 - 1] + vals[n / 2])
                        };
                        if med > 0.0 {
                            lim[by * bw_ + bx] = kh * med;
                        }
                    }
                }
            }
        }
        q.write_buffer(&b_scratch, (off_bs * 4) as u64, bytemuck::cast_slice(&lim));

        // 3) bdev：逐块累截断后的 Σ|v−anchor| 与计数
        for &(_bo0, _bo1, s0, s1) in &bands {
            let bh = s1.saturating_sub(s0).max(1);
            let bnp = bh * w;
            let b_frames = buf(dev, (n * bnp * 4) as u64, usage_c, "frames-bdev");
            let b_w = buf(dev, 16, usage_c, "w-bdev");
            for (f, img) in src_frames.iter().enumerate() {
                let src = &img.d[s0 * w..s1 * w];
                q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
            }
            let (gx, gy) = grid_for(nblk);
            let pb = mkp(Knobs {
                np: bnp,
                fh: bh,
                obh: _bo1 - _bo0,
                oh0: _bo0,
                row0: s0,
                m_r: 0.0,
                gx,
                flags: pre_flags,
                expected: 0.0,
            });
            let b_uni = params_buf(&pb);
            let bg = mk_bg(&b_uni, &b_frames, &b_w, &b_frames);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bdev"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&c.p_bdev);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            q.submit(Some(enc.finish()));
            dev.poll(wgpu::PollType::wait())
                .map_err(|e| format!("poll bdev 带 {s0}..{s1}: {e}"))?;
        }
        let bsum = read_back_at::<f32>(&c, &b_scratch, off_bs + nblk, nblk)?;
        let bcnt = read_back_at::<f32>(&c, &b_scratch, off_bs + 2 * nblk, nblk)?;
        let mut bmean = vec![0.0f32; nblk];
        for i in 0..nblk {
            if bcnt[i] > 0.0 {
                let v = 1.15 * (bsum[i] / bcnt[i]);
                if v.is_finite() && v > 0.0 {
                    bmean[i] = v;
                }
            }
        }
        q.write_buffer(
            &b_scratch,
            ((off_bs + 3 * nblk) * 4) as u64,
            bytemuck::cast_slice(&bmean),
        );
        // 4) mhist：结构像素上的 dev/sig 直方图（逐帧 1024 桶）
        for &(_bo0, _bo1, s0, s1) in &bands {
            let bh = s1.saturating_sub(s0).max(1);
            let bnp = bh * w;
            let b_frames = buf(dev, (n * bnp * 4) as u64, usage_c, "frames-m");
            let b_w = buf(dev, 16, usage_c, "w-m");
            for (f, img) in src_frames.iter().enumerate() {
                let src = &img.d[s0 * w..s1 * w];
                q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
            }
            let (gx, gy) = grid_for(bnp);
            let pb = mkp(Knobs {
                np: bnp,
                fh: bh,
                obh: _bo1 - _bo0,
                oh0: _bo0,
                row0: s0,
                m_r: 0.0,
                gx,
                flags: pre_flags,
                expected: 0.0,
            });
            let b_uni = params_buf(&pb);
            let bg = mk_bg(&b_uni, &b_frames, &b_w, &b_frames);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mhist"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&c.p_mhist);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            q.submit(Some(enc.finish()));
            dev.poll(wgpu::PollType::wait())
                .map_err(|e| format!("poll mhist 带 {s0}..{s1}: {e}"))?;
        }
        let hh = read_back::<u32>(&c, &b_hist, n * 1025)?;
        m_ratio_eff = m_from_hist1024(&hh, n, cv.mstep);
        println!("[wgpu][m] detail_ratio={m_ratio_eff:.9} taps={ntap} blocks={nblk}");
        // ---- Pass1（CPU `canvas_reject` 第一遍）：逐源像素把中心格统计进 ncc / nbad ----
        // 按**源行**分块，和输出带无关：带窗口在旋转/大尺度下会互相重叠，按带统计会重复计数。
        // 必须先清点完，主累加才能按像素闸门决定丢不丢。
        let one_row = (n * w * 4) as u64;
        let rows_per_chunk = ((single_limit / one_row.max(1)).max(1) as usize).min(h);
        let mut cr0 = 0usize;
        while cr0 < h {
            let cr1 = (cr0 + rows_per_chunk).min(h);
            let cnh = cr1 - cr0;
            let cnp = cnh * w;
            let b_frames = buf(dev, (n * cnp * 4) as u64, usage_c, "cstat-frames");
            for (f, img) in src_frames.iter().enumerate() {
                let src = &img.d[cr0 * w..cr1 * w];
                q.write_buffer(&b_frames, (f * cnp * 4) as u64, bytemuck::cast_slice(src));
            }
            // 2 号槽是 R 场（细节图），按块上传：`k_cstat` 用 `(y-row0)*fw+x` 取。
            let b_rfc = buf(dev, (cnp * 4) as u64, usage_c, "cstat-rfield");
            q.write_buffer(
                &b_rfc,
                0,
                bytemuck::cast_slice(&inp.r.d[cr0 * w..cr1 * w]),
            );
            let b_w = buf(dev, 16, usage_c, "cstat-w");
            let (gx, _gy) = grid_for(cnp);
            let pb = mkp(Knobs {
                np: cnp,
                fh: cnh,
                obh: inp.oh,
                oh0: 0,
                row0: cr0,
                m_r: m_ratio_eff,
                gx,
                flags: pre_flags,
                expected: n as f32 * erfc(cj.map(|v| v.kclip).unwrap_or(inp.rej_k) / std::f32::consts::SQRT_2),
            });
            let b_uni = params_buf(&pb);
            let bg = mk_bg(&b_uni, &b_rfc, &b_w, &b_frames);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cstat"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&c.p_cstat);
                let tot = (n * cnp) as u64;
                let agy = tot.div_ceil(WORKGROUP as u64).div_ceil(gx as u64).max(1) as u32;
                pass.dispatch_workgroups(gx, agy, 1);
            }
            q.submit(Some(enc.finish()));
            dev.poll(wgpu::PollType::wait())
                .map_err(|e| format!("poll cstat 源行 {cr0}..{cr1}: {e}"))?;
            cr0 = cr1;
        }
        // ---- Pass2：按 CPU 口径统计剔除率（丢弃样本 / 全部样本，不受 CFA 掩码影响）----
        let mut cr0 = 0usize;
        while cr0 < h {
            let cr1 = (cr0 + rows_per_chunk).min(h);
            let cnh = cr1 - cr0;
            let cnp = cnh * w;
            let b_frames = buf(dev, (n * cnp * 4) as u64, usage_c, "cdrop-frames");
            for (f, img) in src_frames.iter().enumerate() {
                let src = &img.d[cr0 * w..cr1 * w];
                q.write_buffer(&b_frames, (f * cnp * 4) as u64, bytemuck::cast_slice(src));
            }
            let b_rfc = buf(dev, (cnp * 4) as u64, usage_c, "cdrop-rfield");
            q.write_buffer(
                &b_rfc,
                0,
                bytemuck::cast_slice(&inp.r.d[cr0 * w..cr1 * w]),
            );
            let b_w = buf(dev, 16, usage_c, "cdrop-w");
            let (gx, _gy) = grid_for(cnp);
            let pb = mkp(Knobs {
                np: cnp,
                fh: cnh,
                obh: inp.oh,
                oh0: 0,
                row0: cr0,
                m_r: m_ratio_eff,
                gx,
                flags: pre_flags,
                expected: n as f32 * erfc(cj.map(|v| v.kclip).unwrap_or(inp.rej_k) / std::f32::consts::SQRT_2),
            });
            let b_uni = params_buf(&pb);
            let bg = mk_bg(&b_uni, &b_rfc, &b_w, &b_frames);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cdrop"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&c.p_cdrop);
                let tot = (n * cnp) as u64;
                let agy = tot.div_ceil(WORKGROUP as u64).div_ceil(gx as u64).max(1) as u32;
                pass.dispatch_workgroups(gx, agy, 1);
            }
            q.submit(Some(enc.finish()));
            dev.poll(wgpu::PollType::wait())
                .map_err(|e| format!("poll cdrop 源行 {cr0}..{cr1}: {e}"))?;
            cr0 = cr1;
        }
        peak_bytes = peak_bytes.max(
            out_bytes * 3 + (scratch_floats * 4) as u64 + ((n * 1025 + 2) * 4) as u64,
        );
    }

    // ------- 旧路：整幅图的 `m`（细节配额）---------------------------------
    if !is_canvas && inp.rej_k > 0.0 && inp.r.w > 0 {
        for (bi, &(_b0, _b1, s0, s1)) in bands.iter().enumerate() {
            let bh = s1.saturating_sub(s0).max(1);
            let bnp = bh * w;
            let b_frames = buf(dev, (n * bnp * 4) as u64, usage_c, "frames-a");
            let b_w = buf(dev, 4, usage_c, "w-a");
            for (f, img) in src_frames.iter().enumerate() {
                let src = &img.d[s0 * w..s1 * w];
                q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
            }
            let (gx, gy) = grid_for(bnp);
            let pb = mkp(Knobs {
                np: bnp,
                fh: bh,
                obh: 0,
                oh0: 0,
                row0: s0,
                m_r: 0.0,
                gx,
                flags: pre_flags,
                expected: n as f32 * erfc(inp.rej_k / std::f32::consts::SQRT_2),
            });
            let b_uni = params_buf(&pb);
            let bg = mk_bg(&b_uni, &b_frames, &b_w, &b_frames);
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
        let frames_bytes = (n * bnp * 4) as u64;
        // canvas 模式走内联权重：只留每像素归一化因子（bnp 个 f32），不再存 n× 的 w
        let w_bytes = if is_canvas { (bnp * 4) as u64 } else { frames_bytes };
        let band_bytes = frames_bytes + w_bytes;
        peak_bytes = peak_bytes.max(
            out_bytes * 2
                + (np * 4) as u64 * 2
                + (n * NB * 4) as u64
                + (scratch_floats * 4) as u64
                + band_bytes
                + if inp.rej_frames.is_some() { frames_bytes } else { 0 },
        );
        if band_bytes > single_limit {
            return Err(format!("带 {bi} 的缓冲 {band_bytes} B 超预算 {single_limit} B"));
        }

        let b_frames = buf(dev, frames_bytes, usage_c, "frames-band");
        let b_w = buf(dev, w_bytes, usage_c, "w-band");
        for (f, img) in inp.frames.iter().enumerate() {
            let src = &img.d[s0 * w..s1 * w];
            q.write_buffer(&b_frames, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
        }
        let b_rf = inp
            .rej_frames
            .map(|_| buf(dev, frames_bytes, usage_c, "frames-rej"));
        if let (Some(rf), Some(bf)) = (inp.rej_frames, b_rf.as_ref()) {
            for (f, img) in rf.iter().enumerate() {
                let src = &img.d[s0 * w..s1 * w];
                q.write_buffer(bf, (f * bnp * 4) as u64, bytemuck::cast_slice(src));
            }
        }

        let (gx, gy) = grid_for(bnp);
        let pb = mkp(Knobs {
            np: bnp,
            fh: bh,
            obh: bo1 - bo0,
            oh0: bo0,
            row0: s0,
            m_r: m_ratio_eff,
            gx,
            flags: flags,
            expected: if is_canvas {
                n as f32 * erfc(cj.map(|v| v.kclip).unwrap_or(inp.rej_k) / std::f32::consts::SQRT_2)
            } else {
                n as f32 * erfc(inp.rej_k / std::f32::consts::SQRT_2)
            },
        });
        let b_uni = params_buf(&pb);

        let bg = mk_bg(&b_uni, &b_frames, &b_w, b_rf.as_ref().unwrap_or(&b_frames));
        let bg_r = b_rf.as_ref().map(|bf| mk_bg(&b_uni, bf, &b_w, bf));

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
        if !is_canvas {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reject"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg_r.as_ref().unwrap_or(&bg), &[]);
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

    if inp.rej_k > 0.0 {
        let base = if is_canvas { n * 1025 } else { n * NB };
        let cc = read_back_at::<u32>(&c, &b_hist, base, 2)?;
        if cc[1] > 0 {
            rej_rate = cc[0] as f32 / cc[1] as f32;
        }
    }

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
        "[wgpu][done] t={:.3} elapsed={:.3}s bands={} rej={} canvas={} rate={:.5} peak_vram≈{:.1} MiB",
        epoch(),
        t0.elapsed().as_secs_f64(),
        bands.len(),
        rej_any,
        is_canvas,
        rej_rate,
        peak_bytes as f64 / 1048576.0
    );
    Ok((out, neff, rej_rate))
}

/// `k_mhist` 的 1024 桶直方图 → CPU `detail_allowance` 的 `m`
/// （逐帧 P99 再取中位数，只统计 `f % mstep == 0` 的帧）。
fn m_from_hist1024(hist: &[u32], n: usize, mstep: usize) -> f32 {
    let mut per: Vec<f32> = Vec::new();
    for f in 0..n {
        if mstep > 1 && f % mstep != 0 {
            continue;
        }
        let base = f * 1025;
        let tot: u64 = hist[base..base + 1025].iter().map(|&v| v as u64).sum();
        if tot < 64 {
            continue;
        }
        let want = 0.99 * tot as f64;
        let mut acc = 0f64;
        let mut val = 8.0f32;
        for b in 0..1025usize {
            acc += hist[base + b] as f64;
            if acc >= want {
                val = 8.0 * (b as f32 / 1024.0f32).min(1.0);
                break;
            }
        }
        per.push(val);
    }
    if per.is_empty() {
        return 0.0;
    }
    per.sort_by(|a, b| a.total_cmp(b));
    per[per.len() / 2]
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

fn read_back_at<T: bytemuck::Pod>(
    c: &Ctx,
    src: &wgpu::Buffer,
    offset: usize,
    count: usize,
) -> Result<Vec<T>, String> {
    let dev = &c.device;
    let esz = std::mem::size_of::<T>() as u64;
    let bytes = (count as u64) * esz;
    let staging = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: bytes.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(src, offset as u64 * esz, &staging, 0, bytes);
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
