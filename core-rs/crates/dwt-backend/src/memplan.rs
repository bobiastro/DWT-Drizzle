//! 运行时内存预算。
//!
//! 2.7.135-D 把整栈帧与整栈权重都留在内存里：393 帧 × 2758 × 2204 × 4 B ≈
//! 9.55 GB 一份，两份 ≈ 19.1 GB。32 GB 的机器上叠加 2× 的峰值实测 19.4 GB，
//! 一旦可用内存不够，进程会被系统直接杀掉（无 panic、无堆栈、日志戛然而止）。
//!
//! 这里把「这台机器现在还能用多少」变成一个显式的预算，再反推三个旋钮：
//! 帧是否整栈驻留、在飞帧组数、排异统计的行带高度。
//!
//! 2.7.138-D：预算从「可用内存固定打折」改成「按本次任务的实际规模算」。
//! 旧公式 `budget = clamp(avail*0.55, 1.5 GB, 24 GB) − 画布` 与任务规模无关：
//! 393 帧 2× 需要 9.55 GB 帧栈 + 1 GB 画布，20 GB 可用的机器却只给 11 GB，
//! 于是「刚好卡在驻留线上下」，稍微有点别的进程占内存就翻到落盘慢路径。
//! 新公式先估需求，再给 25% 余量：`budget = min(0.75·avail, need·1.25)`。
//! 够用就用够，不再人为压低；真的不够（小机器 / `--mem-budget` 手动压低）时
//! 仍然按需求比例退到落盘 + 分带，任何配置都能跑完。

/// 单帧预算下限：再省也要能放下「帧 + 权重」各一张以上。
pub const MIN_BUDGET: u64 = 1536 * 1024 * 1024;
/// 显式 `--mem-budget` 时的绝对地板：低于这个数连「一帧 + 画布」都放不下，
/// 但用户明确要给一个更小的值，我们照做（只是分组退到下限）。
pub const FLOOR_BUDGET: u64 = 512 * 1024 * 1024;
/// 预算上限：超过这个数就没有再往上放宽的意义（24 GB 足够整栈驻留 393 帧）。
pub const MAX_BUDGET: u64 = 24 * 1024 * 1024 * 1024;
/// 在飞帧组数下限（再小就退化成逐帧 drizzle，并行度全丢）。
pub const MIN_GROUPS: usize = 4;
/// 在飞帧组数上限。批大小不影响数值（`drizzle_add_many` 的带内累加顺序只看
/// 帧序），但每组要常驻「帧 + 权重」两张平面：48 组 × 2 × 24 MB ≈ 2.3 GB 的
/// 工作集，是 393 帧驻留跑到 11 GB 峰值的另一半原因。12 组够撑满 12 核、
/// 取消响应也快。
pub const MAX_GROUPS: usize = 12;
/// 行带高度下限。
pub const MIN_BAND_ROWS: usize = 64;
/// 需求估算的余量：解码/归一缓冲、`f64` 中间量、rayon 栈、系统文件缓存。
/// 按「净需求」的 1/8 计，钳在 256 MB … 4 GB。
pub const MARGIN_DIV: u64 = 8;
pub const MARGIN_MIN: u64 = 256 * 1024 * 1024;
pub const MARGIN_MAX: u64 = 4 * 1024 * 1024 * 1024;
/// 自动模式下允许动用的可用内存上限（剩下的留给系统与其它进程）。
pub const AVAIL_SHARE: f64 = 0.75;
/// 需求上浮系数：估出来的 need 之外再留 25%。
pub const NEED_SLACK: f64 = 1.25;

/// 预算的来源，只用于日志。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetSource {
    /// 运行时探测（`GlobalMemoryStatusEx` 的可用物理内存）。
    Auto,
    /// `--mem-budget MB`。
    Cli,
    /// `DWT_MEM_BUDGET` 环境变量。
    Env,
}

impl BudgetSource {
    pub fn label(self) -> &'static str {
        match self {
            BudgetSource::Auto => "自动",
            BudgetSource::Cli => "命令行",
            BudgetSource::Env => "环境变量",
        }
    }
}

/// 一次运行的内存决策。默认值对应「什么都不知道」的情形：不驻留、最小并发、
/// 最小行带 —— 任何机器上都跑得完，只是慢。
#[derive(Clone, Debug)]
pub struct MemPlan {
    /// 探测/声明的可用内存（字节）。
    pub avail: u64,
    /// 真正可分配给本任务的预算（字节）。
    pub budget: u64,
    /// 按本次规模算出的需求（字节）：帧栈 + 一份权重平面 + 画布 + 余量。
    pub need: u64,
    /// 输出画布的固定开销（两个累加器 + 计数图）。
    pub canvas: u64,
    /// 单帧字节数。
    pub frame_bytes: u64,
    /// 帧与权重是否整栈驻留（旧版快路径）。
    pub resident: bool,
    /// 在飞帧组数。
    pub groups: usize,
    /// 排异统计的行带高度；等于输出高度即「整幅」。
    pub band_rows: usize,
    /// 排异统计是否分带（`band_rows < 输出高度`）。
    pub rej_banded: bool,
    /// 本任务额外的**瞬时**预留（字节），目前只有 `kernel=psfmatch` 的批缓冲。
    /// 不计入 `resident` 判定之外还要单独算进 `need`，否则预算会低估峰值。
    pub extra: u64,
    pub source: BudgetSource,
}

impl Default for MemPlan {
    fn default() -> Self {
        Self {
            avail: 0,
            budget: MIN_BUDGET,
            need: 0,
            canvas: 0,
            frame_bytes: 0,
            resident: false,
            groups: MIN_GROUPS,
            band_rows: MIN_BAND_ROWS,
            rej_banded: true,
            extra: 0,
            source: BudgetSource::Auto,
        }
    }
}

impl MemPlan {
    /// 读 `DWT_MEM_BUDGET`（MB，0/空 = 自动）。
    pub fn env_budget_mb() -> Option<u64> {
        let v = std::env::var("DWT_MEM_BUDGET").ok()?;
        let v = v.trim();
        if v.is_empty() {
            return None;
        }
        let mb: u64 = v.parse().ok()?;
        if mb == 0 {
            None
        } else {
            Some(mb)
        }
    }

    /// 探测可用物理内存。`sysinfo` 已经是本 crate 的依赖（`available_memory`
    /// 读的就是 `GlobalMemoryStatusEx` 的 `ullAvailPhys`），不必再引别的。
    pub fn probe_available() -> u64 {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        sys.available_memory()
    }

    /// 画布固定开销（字节）：`acc` 的 num/den/cov + `sq_acc` 的 num/den/cov
    /// 各 4 B/px，排异计数 `ncov`/`nbad` 各 4 B/px，另加 sigma 平面 4 B/px。
    fn canvas_bytes(out_px: usize) -> u64 {
        (out_px as u64).saturating_mul(9 * 4)
    }

    /// 需求估算：帧栈驻留 + 一份权重平面（`WeightCtx.mean`）+ 画布 + 余量。
    fn need_bytes(n: usize, frame_bytes: u64, canvas: u64) -> u64 {
        Self::need_bytes_extra(n, frame_bytes, canvas, 0)
    }

    /// 同上，外加任务自带的瞬时预留（psfmatch 的批缓冲等）。
    fn need_bytes_extra(n: usize, frame_bytes: u64, canvas: u64, extra: u64) -> u64 {
        let stack = (n as u64).saturating_mul(frame_bytes);
        let wplane = frame_bytes; // WeightCtx 的 mean 平面，与一帧同尺寸
        let net = stack
            .saturating_add(wplane)
            .saturating_add(canvas)
            .saturating_add(extra);
        let margin = (net / MARGIN_DIV).clamp(MARGIN_MIN, MARGIN_MAX);
        net.saturating_add(margin)
    }

    /// 由「可用内存 + 画布尺寸 + 帧尺寸 + 帧数」反推三个旋钮。
    ///
    /// `override_mb`：`--mem-budget` / `DWT_MEM_BUDGET` 的值（MB），0 = 自动。
    pub fn decide(
        override_mb: u64,
        source: BudgetSource,
        out_px: usize,
        frame_px: usize,
        n: usize,
    ) -> Self {
        Self::decide_extra(override_mb, source, out_px, frame_px, n, 0)
    }

    /// 带任务额外预留（`extra` 字节，例如 `kernel=psfmatch` 的批缓冲）的自动预算。
    pub fn decide_extra(
        override_mb: u64,
        source: BudgetSource,
        out_px: usize,
        frame_px: usize,
        n: usize,
        extra: u64,
    ) -> Self {
        let avail = if override_mb > 0 {
            override_mb.saturating_mul(1024 * 1024)
        } else {
            Self::probe_available()
        };
        Self::decide_with_avail_extra(avail, override_mb > 0, source, out_px, frame_px, n, extra)
    }

    /// `decide` 的纯函数版本：可用内存由调用方给出（测试与 `--mem-budget` 共用）。
    pub fn decide_with_avail(
        avail: u64,
        explicit: bool,
        source: BudgetSource,
        out_px: usize,
        frame_px: usize,
        n: usize,
    ) -> Self {
        Self::decide_with_avail_extra(avail, explicit, source, out_px, frame_px, n, 0)
    }

    /// `decide_with_avail` 加任务额外预留。
    pub fn decide_with_avail_extra(
        avail: u64,
        explicit: bool,
        source: BudgetSource,
        out_px: usize,
        frame_px: usize,
        n: usize,
        extra: u64,
    ) -> Self {
        let canvas = Self::canvas_bytes(out_px);
        let frame_bytes = (frame_px as u64).saturating_mul(4);
        let need = Self::need_bytes_extra(n, frame_bytes, canvas, extra);
        // 自动：够用就用够 —— 取「可用内存的 75%」与「需求 ×1.25」里小的那个。
        // 显式指定：按用户给的上限，不再打折也不放大（这是「压到 1.5 GB」的入口）。
        let budget = if explicit {
            avail.max(FLOOR_BUDGET)
        } else {
            ((avail as f64 * AVAIL_SHARE) as u64).min((need as f64 * NEED_SLACK) as u64)
        }
        .clamp(MIN_BUDGET, MAX_BUDGET);
        // 驻留判定用「净需求」（不含余量）：余量是给解码/线程栈留的浮动空间，
        // 不是常驻占用，拿它当门槛会把刚好够用的机器误判成落盘。
        let resident_net = need.saturating_sub(need / MARGIN_DIV);
        let resident = n > 0 && resident_net <= budget;
        // 在飞组：每组「帧 + 权重」各一张（落盘路径两者都要落地缓冲）。
        let rest = budget.saturating_sub(canvas);
        let per_group = frame_bytes.saturating_mul(2).max(1);
        let groups = ((rest / per_group) as usize).clamp(MIN_GROUPS, MAX_GROUPS);
        Self {
            avail,
            budget,
            need,
            canvas,
            frame_bytes,
            resident,
            groups,
            band_rows: MIN_BAND_ROWS,
            rej_banded: false,
            extra,
            source,
        }
    }

    /// 用实际的输出宽高把行带定下来（`decide` 时还不知道输出宽）。
    pub fn with_out_dims(mut self, out_w: usize, out_h: usize) -> Self {
        let per_row = (out_w as u64).saturating_mul(8).max(1);
        let rest = self.budget.saturating_sub(self.canvas);
        let rows = (rest / per_row) as usize;
        let rows = rows.clamp(MIN_BAND_ROWS, out_h.max(MIN_BAND_ROWS));
        self.band_rows = rows.min(out_h.max(1));
        self.rej_banded = self.band_rows < out_h;
        self
    }

    /// `[内存] 可用 20.0 GB → 需要 10.5 GB → 预算 13.2 GB（可用 75% 与需求 125% 取小）
    /// → 分带 4408 行 / 排异 整幅 / 并发 48 / 帧驻留`
    /// 预计峰值（字节）：驻留时就是 `need`；落盘时只有画布 + 在飞组 + 权重平面。
    /// 用来给日志和「预算是否够」一个可核对的数，避免再出现「报 11 GB、实际 29 GB」。
    pub fn peak_estimate(&self, frame_px: usize) -> u64 {
        let frame_bytes = (frame_px as u64).saturating_mul(4);
        if self.resident {
            self.need
        } else {
            let inflight = (self.groups as u64).saturating_mul(2).saturating_mul(frame_bytes);
            self.canvas
                .saturating_add(inflight)
                .saturating_add(frame_bytes)
                .saturating_add(self.extra)
        }
    }

    pub fn log_line(&self) -> String {
        let gb = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
        let extra = if self.extra > 0 {
            format!("（含 psfmatch 批缓冲 {:.2} GB）", gb(self.extra))
        } else {
            String::new()
        };
        format!(
            "[内存] 可用 {:.1} GB → 需要 {:.1} GB{extra} → 预算 {:.1} GB（{}）→ 分带 {} 行 / 排异 {} / 并发 {}{}",
            gb(self.avail),
            gb(self.need),
            gb(self.budget),
            if self.source == BudgetSource::Auto { "可用 75% 与需求 125% 取小" } else { "手动上限" },
            self.band_rows,
            if self.rej_banded { "分带" } else { "整幅" },
            self.groups,
            if self.resident { " / 帧驻留" } else { " / 帧落盘" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_is_clamped() {
        let p = MemPlan::decide(1, BudgetSource::Cli, 1000 * 1000, 1000 * 1000, 10);
        assert_eq!(p.budget, MIN_BUDGET);
        let p = MemPlan::decide(1_000_000, BudgetSource::Cli, 1000 * 1000, 1000 * 1000, 10);
        assert_eq!(p.budget, MAX_BUDGET);
    }

    #[test]
    fn resident_only_when_frames_fit() {
        // 10 帧 × 4 MB = 40 MB，预算 2 GB → 驻留
        let p = MemPlan::decide(2048, BudgetSource::Cli, 1000, 1000 * 1000, 10);
        assert!(p.resident);
        // 400 帧 × 24 MB = 9.6 GB，预算 1.5 GB → 落盘
        let p = MemPlan::decide(1500, BudgetSource::Cli, 24_000_000, 6_000_000, 400);
        assert!(!p.resident);
        assert!(p.groups >= MIN_GROUPS);
    }

    #[test]
    fn band_shrinks_with_budget() {
        let big = MemPlan::decide(24 * 1024, BudgetSource::Cli, 24_000_000, 6_000_000, 400)
            .with_out_dims(5516, 4408);
        let small = MemPlan::decide(1500, BudgetSource::Cli, 24_000_000, 6_000_000, 400)
            .with_out_dims(5516, 4408);
        assert!(big.band_rows >= small.band_rows);
        assert!(small.band_rows >= MIN_BAND_ROWS);
    }

    /// 规模驱动：需求小的任务不因为「机器很大」而拿到一个虚高的预算，
    /// 需求大的任务也不因为「可用内存打了 55% 折」而被判去落盘。
    #[test]
    fn budget_follows_need_not_a_fixed_share() {
        let gb = 1024 * 1024 * 1024u64;
        // 8 帧 × 24 MB = 192 MB 的小任务：预算被 need×1.25 拉住，不再动辄 11 GB。
        let small =
            MemPlan::decide_with_avail(20 * gb, false, BudgetSource::Auto, 24_000_000, 6_000_000, 8);
        assert!(small.budget <= (small.need as f64 * NEED_SLACK) as u64 + 1);
        assert!(small.resident);
        // 393 帧 × 24 MB ≈ 9.5 GB：预算至少是需求的 1.25 倍 ⇒ 驻留快路径。
        let big = MemPlan::decide_with_avail(
            20 * gb,
            false,
            BudgetSource::Auto,
            5516 * 4408,
            2758 * 2204,
            393,
        );
        assert!(big.budget >= big.need, "budget {} need {}", big.budget, big.need);
        assert!(big.resident);
        assert!(big.budget > MIN_BUDGET);
        // 同一台机器、可用内存被别的东西吃掉一半：需求没变，仍然允许驻留。
        let tight = MemPlan::decide_with_avail(
            13 * gb,
            false,
            BudgetSource::Auto,
            5516 * 4408,
            2758 * 2204,
            393,
        );
        assert!(tight.resident, "13 GB 可用时 10.5 GB 需求应当仍走驻留");
        // 显式压到 1500 MB：落盘，仍能跑完。分组只受预算约束（这里预算够开满
        // MAX_GROUPS，所以回不到 MIN_GROUPS —— 上限从 48 收到 12 之后，1.5 GB
        // 的预算仍能放 13 组「帧+权重」），关键是**落盘**而不是把并行度也砍掉。
        let low = MemPlan::decide(1500, BudgetSource::Cli, 5516 * 4408, 2758 * 2204, 393);
        assert!(!low.resident);
        assert_eq!(low.budget, MIN_BUDGET.max(1500 * 1024 * 1024));
        assert!((MIN_GROUPS..=MAX_GROUPS).contains(&low.groups));
    }

    /// 需求里必须真的包含「帧栈 + 一份权重平面 + 画布 + 余量」，不是只看帧栈。
    #[test]
    fn need_covers_stack_weights_canvas_and_margin() {
        let n = 100;
        let frame_px = 6_000_000;
        let out_px = 24_000_000;
        let p = MemPlan::decide(16_384, BudgetSource::Cli, out_px, frame_px, n);
        let stack = (n as u64) * 24_000_000;
        assert!(p.need >= stack + 24_000_000 + p.canvas);
        assert!(p.need > stack + 24_000_000 + p.canvas, "margin missing");
        assert_eq!(p.canvas, (out_px as u64) * 36);
    }
}
