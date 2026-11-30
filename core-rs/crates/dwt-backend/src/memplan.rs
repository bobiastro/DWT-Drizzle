//! 运行时内存预算。
//!
//! 2.7.135-D 把整栈帧与整栈权重都留在内存里：393 帧 × 2758 × 2204 × 4 B ≈
//! 9.55 GB 一份，两份 ≈ 19.1 GB。32 GB 的机器上叠加 2× 的峰值实测 19.4 GB，
//! 一旦可用内存不够，进程会被系统直接杀掉（无 panic、无堆栈、日志戛然而止）。
//!
//! 这里把「这台机器现在还能用多少」变成一个显式的预算，再反推三个旋钮：
//! 帧是否整栈驻留、在飞帧组数、排异统计的行带高度。没有写死的阈值 ——
//! 同一份二进制在 8 GB 笔记本和 128 GB 工作站上都按各自预算走。

/// 单帧预算下限：再省也要能放下「帧 + 权重」各一张以上。
pub const MIN_BUDGET: u64 = 1536 * 1024 * 1024;
/// 预算上限：超过这个数就没有再往上放宽的意义（24 GB 足够整栈驻留 393 帧）。
pub const MAX_BUDGET: u64 = 24 * 1024 * 1024 * 1024;
/// 在飞帧组数下限（再小就退化成逐帧 drizzle，并行度全丢）。
pub const MIN_GROUPS: usize = 4;
/// 在飞帧组数上限（与旧版固定 BATCH 一致；再大只会拖长取消响应）。
pub const MAX_GROUPS: usize = 48;
/// 行带高度下限。
pub const MIN_BAND_ROWS: usize = 64;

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
    pub source: BudgetSource,
}

impl Default for MemPlan {
    fn default() -> Self {
        Self {
            avail: 0,
            budget: MIN_BUDGET,
            canvas: 0,
            frame_bytes: 0,
            resident: false,
            groups: MIN_GROUPS,
            band_rows: MIN_BAND_ROWS,
            rej_banded: true,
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
        let avail = if override_mb > 0 {
            override_mb.saturating_mul(1024 * 1024)
        } else {
            Self::probe_available()
        };
        // 自动模式下只敢用 55%：剩下的留给 XISF 解码、rayon 栈、系统文件缓存。
        // 显式指定时按用户给的上限，不再打折不放大。
        let budget = if override_mb > 0 {
            avail.max(MIN_BUDGET)
        } else {
            (avail as f64 * 0.55) as u64
        }
        .clamp(MIN_BUDGET, MAX_BUDGET);
        // 画布固定开销：两个 Acc 的 num/den/cov（各 f32）+ 排异计数图
        // （ncov/nbad 各 u32）+ 带内 seen。按 40 B/输出像素估。
        let canvas = (out_px as u64).saturating_mul(40);
        let frame_bytes = (frame_px as u64).saturating_mul(4);
        let rest = budget.saturating_sub(canvas);
        // 2.7.136 起权重不再整栈驻留（按帧现算，只留一张 24 MB 的 mean 平面），
        // 所以驻留只需要「一份帧」+ 画布。这是峰值从 19.4 GB 掉到 ~11 GB 的原因。
        let resident_need = (n as u64).saturating_mul(frame_bytes);
        let resident = resident_need > 0 && resident_need + canvas <= budget;
        // 在飞组：每组「帧 + 权重」各一张（落盘路径两者都要落地缓冲）。
        let per_group = frame_bytes.saturating_mul(2).max(1);
        let groups = ((rest / per_group) as usize).clamp(MIN_GROUPS, MAX_GROUPS);
        Self {
            avail,
            budget,
            canvas,
            frame_bytes,
            resident,
            groups,
            band_rows: MIN_BAND_ROWS,
            rej_banded: false,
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

    /// `[内存] 可用 21.4 GB → 预算 11.8 GB → 分带 512 行 / 排异 整幅 / 并发 48`
    pub fn log_line(&self) -> String {
        let gb = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
        format!(
            "[内存] 可用 {:.1} GB → 预算 {:.1} GB → 分带 {} 行 / 排异 {} / 并发 {}{}",
            gb(self.avail),
            gb(self.budget),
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
}
