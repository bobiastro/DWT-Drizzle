use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dwt_backend::{self, EvalReport, JobProgress, JobResult, JobSetReport, NpyMap, StatBlock};
use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, FontFamily, FontId, Label, Layout, Margin,
    RichText, Sense, Stroke, TextureHandle, TextureOptions, Ui, Vec2,
};

use crate::config::Params;
use crate::license;
use crate::theme;

/// 「拆色算法」下拉的选项。 值是后端 `--cfa-debayer` 真正实现了的两种：
/// `bilinear`（3×3 同色归一化插值）与 `vng`（dcraw `vng_interpolate` 移植，
/// 8 方向梯度 + 色差重建）。
///
/// `superpixel`（2×2 合并）在 2.7.132-D 移除：后端从来没有实现它，一直在
/// 静默回落到 bilinear，下拉里留着等于给用户一个假的省噪声选项。
pub const CFA_DEBAYER_CHOICES: &[(&str, &str)] = &[("bilinear", "双线性"), ("vng", "VNG（8 方向）")];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Common,
    Advanced,
    Eval,
    Maps,
}

impl Tab {
    fn label(self) -> &'static str {
        match self {
            Tab::Common => "  常用  ",
            Tab::Advanced => "  高级  ",
            Tab::Eval => "  叠加评价  ",
            Tab::Maps => "  权重场  ",
        }
    }
}

#[derive(Clone, Copy)]
enum LogKind {
    Normal,
    Dim,
    Ok,
    Warn,
    Err,
}

struct LogLine {
    text: String,
    kind: LogKind,
}

impl LogLine {
    fn color(&self) -> Color32 {
        match self.kind {
            LogKind::Normal => theme::LOG_FG,
            LogKind::Dim => Color32::from_rgb(0x64, 0x74, 0x8b),
            LogKind::Ok => Color32::from_rgb(0x86, 0xef, 0xac),
            LogKind::Warn => Color32::from_rgb(0xfc, 0xd3, 0x4d),
            LogKind::Err => Color32::from_rgb(0xfc, 0xa5, 0xa5),
        }
    }
}

enum JobEvent {
    Log(String),
    Progress(JobProgress),
    Done(JobSetReport),
}

// ───────────────────────── 自证模式（--dump-pages） ─────────────────────────

/// 固定文件名，顺序与 [`DumpPages::tab`] 对应。
const DUMP_NAMES: [&str; 5] = [
    "01_common.png",
    "02_advanced.png",
    "03_eval.png",
    "04_maps.png",
    "05_about.png",
];
/// 每页先渲染这么多帧（第一帧布局、后两帧稳定），再请求截图。
const DUMP_SETTLE_FRAMES: u32 = 3;
/// 兜底：超过这个时间还没截完就直接失败退出，避免挂死。
const DUMP_DEADLINE: Duration = Duration::from_secs(60);

/// 日志环形缓冲上限（行）。超出只丢最旧，已丢弃行数在标题栏常显。
const LOG_MAX: usize = 20000;
/// 日志区每行高度（像素）。用定高虚拟化滚动，20000 行也不卡。
const LOG_ROW_H: f32 = 16.0;
/// 日志视口高度（像素）。**定高**而不是 `max_height`：日志卡整张都在页面的
/// `ScrollArea` 里，而 `ScrollArea::begin` 会把子 ui 的 `content_max_size` 压成
/// 视口高度，于是 `available_height()` 只剩「页面剩余空间」，日志框会被挤成几十
/// 像素、看起来像「内容被截断、滚不动」。这里先把 rect 占好，再在 rect 里画。
const LOG_VIEW_H: f32 = 300.0;
/// 日志区滚轮倍率。egui 0.31 没有 `ScrollArea::wheel_scroll_multiplier`，所以
/// 在滚动区自己读 `smooth_scroll_delta` 之前把指针悬停其上的 delta 放大。
const LOG_WHEEL_MUL: f32 = 2.5;

static DUMP_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// 解析 `--dump-pages <DIR>` / `--dump-pages=<DIR>`；不认识的其他参数原样忽略。
pub fn parse_dump_pages(args: &[String]) -> Result<Option<PathBuf>, String> {
    let mut dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--dump-pages" {
            match args.get(i + 1) {
                Some(v) => dir = Some(PathBuf::from(v)),
                None => return Err("--dump-pages 后面缺少目录".into()),
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("--dump-pages=") {
            if v.is_empty() {
                return Err("--dump-pages 后面缺少目录".into());
            }
            dir = Some(PathBuf::from(v));
            i += 1;
        } else {
            i += 1;
        }
    }
    Ok(dir)
}

/// 由 `main` 在 `run_native` 之前调用，把目标目录交给 [`DrizzleApp::new`]。
pub fn set_dump_dir(dir: PathBuf) {
    let _ = DUMP_DIR.set(dir);
}

/// 是否处于 `--dump-pages` 自证模式。自证截图会把窗口调高，让常用页
/// （素材 → 输出与几何 → 叠加参数 → Drizzle → 日志）整页入镜，
/// 不再因为折叠线把 Drizzle 卡片截掉。
pub fn dump_mode() -> bool {
    DUMP_DIR.get().is_some()
}

// ───────────────────── 自检模式（DWT_SELFTEST=<目录>） ─────────────────────

/// 自检要伪造的日志行数：≥500 行，才谈得上「滚到底」。
const SELFTEST_LINES: usize = 600;

static SELFTEST_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// 由 `main` 在 `run_native` 之前调用。
pub fn set_selftest_dir(dir: PathBuf) {
    let _ = SELFTEST_DIR.set(dir);
}

pub fn selftest_mode() -> bool {
    SELFTEST_DIR.get().is_some()
}

/// `DWT_SELFTEST` 自检：不靠人点，自己把三个问题各走一遍——
/// ① 灌 600 行日志，强制滚到顶/底，量 offset 与 max_offset 并截图；
/// ② 跑一次 3 帧小叠加，跑完后连扫两次通道，证明状态机复位；
/// ③ 把每一步的实测数字写进 `_selftest_report.txt`。
///
/// 和 `--dump-pages` 的分工：那个只截静态页，这个会真的驱动状态机。
struct SelfTest {
    dir: PathBuf,
    step: u8,
    wait: u32,
    lines: Vec<String>,
    t0: Instant,
    shots: Vec<String>,
}

impl SelfTest {
    fn new(dir: PathBuf) -> Self {
        Self { dir, step: 0, wait: 0, lines: Vec::new(), t0: Instant::now(), shots: Vec::new() }
    }

    fn write_report(&self) -> PathBuf {
        let p = self.dir.join("_selftest_report.txt");
        let mut s = String::new();
        s.push_str(&format!("DWT · Drizzle {} 自检报告\n", license::VERSION));
        s.push_str(&format!("耗时 {:.2} s\n", self.t0.elapsed().as_secs_f32()));
        for l in &self.lines {
            s.push_str(l);
            s.push('\n');
        }
        s.push_str(&format!("截图：{}\n", self.shots.join(" ")));
        let _ = std::fs::write(&p, s);
        p
    }
}

struct DumpPages {
    dir: PathBuf,
    index: usize,
    frames_on_page: u32,
    requested: bool,
    written: Vec<(String, [usize; 2], u64)>,
    started: Instant,
}

impl DumpPages {
    fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            index: 0,
            frames_on_page: 0,
            requested: false,
            written: Vec::new(),
            started: Instant::now(),
        }
    }

    /// 第 `index` 张图对应的页面；「关于」叠在权重场那一页上。
    fn tab(&self) -> Tab {
        match self.index {
            0 => Tab::Common,
            1 => Tab::Advanced,
            2 => Tab::Eval,
            _ => Tab::Maps,
        }
    }
}

pub struct DrizzleApp {
    params: Params,
    tab: Tab,
    license_open: bool,
    about_open: bool,
    help_open: bool,
    monitor_open: bool,
    log: Vec<LogLine>,
    log_file: Option<File>,
    log_path: Option<PathBuf>,
    /// 环形缓冲已丢弃的最旧行数（累计）。
    log_dropped: usize,
    /// 是否自动跟随到底部；用户手动上滚即自动置 false。
    log_follow: bool,
    /// 日志滚动区上一帧的实测 `(offset, max_offset, 视口高, 行数)`：
    /// 给 `--self-test` 断言「能滚到底 / 能滚回顶」，也给报告留证。
    log_metrics: (f32, f32, f32, usize),
    /// 「扫描通道」按钮旁常显的上次结果（`882 帧 / 6 个通道 · 17:31:47`）。
    scan_info: String,
    /// 三个自动填充项被手工改过吗（改过就不再被扫描覆盖）。
    grid_manual: bool,
    xdrz_manual: bool,
    cfa_ref_manual: bool,
    state: String,
    run_started: Option<Instant>,
    elapsed: Duration,
    progress: Option<JobProgress>,
    rx: Option<Receiver<JobEvent>>,
    cancel: Option<Arc<AtomicBool>>,
    channels: Vec<(String, usize)>,
    selected: BTreeSet<String>,
    last_out: String,
    last_stem: String,
    /// 上一次运行实际使用的 halo（px）；0 = 未启用/非 drizzle。
    last_halo: usize,
    eval_path: String,
    eval_report: Option<EvalReport>,
    eval_msg: String,
    map_path: String,
    map_r: Option<NpyMap>,
    map_neff: Option<NpyMap>,
    tex_r: Option<TextureHandle>,
    tex_neff: Option<TextureHandle>,
    map_log: bool,
    map_auto_loaded: bool,
    map_msg: String,
    auto_start: bool,
    started_once: bool,
    stop_after: Option<Duration>,
    stop_requested: bool,
    exit_after_job: bool,
    exit_at: Option<Instant>,
    frames: u32,
    /// `Some(..)` = 自证模式：不靠人点，自己切页截图然后退出。
    dump: Option<DumpPages>,
    /// `DWT_SELFTEST` 自检状态机。
    selftest: Option<SelfTest>,
    /// 自检：下一张截图的落盘路径（收到 `Event::Screenshot` 后写盘再清空）。
    shot_after: Option<PathBuf>,
    /// 自检：本帧把日志滚动区强制到这个 offset（`Some(1e9)` = 直接到底）。
    force_log_offset: Option<f32>,
    /// 「扫描通道」按钮的屏幕矩形（自检用来判断它有没有被运行监控窗盖住）。
    scan_btn_rect: Option<egui::Rect>,
    /// 自检：第一次扫描前的（通道数, 选中数），用来对比两次扫描。
    selftest_scan_before: Option<(usize, usize)>,
}

impl DrizzleApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install(&cc.egui_ctx);
        let (params, load_msg) = Params::load();
        let last_out = params.out.clone();
        let last_stem = params.last_stem();
        let initial_product = if last_out.trim().is_empty() {
            String::new()
        } else {
            PathBuf::from(&last_out)
                .join(format!("{last_stem}.xisf"))
                .display()
                .to_string()
        };
        let mut app = Self {
            params,
            tab: match std::env::var("DWT_GUI_TAB").unwrap_or_default().to_ascii_lowercase().as_str() {
                "advanced" | "高级" => Tab::Advanced,
                "eval" | "评价" => Tab::Eval,
                "maps" | "权重场" => Tab::Maps,
                _ => Tab::Common,
            },
            license_open: if DUMP_DIR.get().is_some() || SELFTEST_DIR.get().is_some() {
                // 自证/自检模式都不要开机说明窗挡住页面
                false
            } else {
                std::env::var("DWT_NO_STARTUP_DIALOG").map(|v| v != "1").unwrap_or(true)
            },
            about_open: false,
            help_open: false,
            monitor_open: false,
            log: Vec::new(),
            log_file: None,
            log_path: None,
            log_dropped: 0,
            log_follow: true,
            log_metrics: (0.0, 0.0, 0.0, 0),
            scan_info: String::new(),
            grid_manual: false,
            xdrz_manual: false,
            cfa_ref_manual: false,
            state: "空闲".into(),
            run_started: None,
            elapsed: Duration::ZERO,
            progress: None,
            rx: None,
            cancel: None,
            channels: Vec::new(),
            selected: BTreeSet::new(),
            last_out,
            last_stem,
            last_halo: 0,
            eval_path: initial_product.clone(),
            eval_report: None,
            eval_msg: String::new(),
            map_path: initial_product,
            map_r: None,
            map_neff: None,
            tex_r: None,
            tex_neff: None,
            map_log: false,
            map_auto_loaded: false,
            map_msg: String::new(),
            auto_start: std::env::var("DWT_GUI_AUTOSTART").map(|v| v == "1").unwrap_or(false),
            started_once: false,
            stop_after: std::env::var("DWT_GUI_STOP_AFTER_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map(Duration::from_millis),
            stop_requested: false,
            exit_after_job: std::env::var("DWT_GUI_EXIT_AFTER_JOB").map(|v| v == "1").unwrap_or(false),
            exit_at: None,
            frames: 0,
            dump: DUMP_DIR.get().cloned().map(DumpPages::new),
            selftest: SELFTEST_DIR.get().cloned().map(SelfTest::new),
            shot_after: None,
            force_log_offset: None,
            scan_btn_rect: None,
            selftest_scan_before: None,
        };
        app.log.push(LogLine { text: format!("DWT · Drizzle {}  |  原生 Rust GUI", license::VERSION), kind: LogKind::Ok });
        app.log.push(LogLine { text: "分区加权叠加 · Drizzle 几何重采样".into(), kind: LogKind::Dim });
        if let Some(m) = load_msg {
            app.log.push(LogLine { text: m, kind: LogKind::Dim });
        }
        app.log.push(LogLine {
            text: format!("设置文件：{}", Params::config_path().display()),
            kind: LogKind::Dim,
        });
        if app.dump.is_some() {
            // 自证模式：先载入最近一份真实运行日志，让截图里能看见全量历史、
            // 滚动条与「已丢弃最早 N 行」提示；再跑一次扫描把三件套自动填上。
            app.seed_dump_log();
            if app.params.frame.trim().is_empty() {
                app.scan_channels();
            }
        }
        app
    }

    /// `--dump-pages` 专用：把输出目录里最近一份真实日志读进环形缓冲。
    fn seed_dump_log(&mut self) {
        let out = PathBuf::from(self.params.out.trim());
        let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
        if let Ok(rd) = std::fs::read_dir(&out) {
            for e in rd.filter_map(|e| e.ok()) {
                let p = e.path();
                let name = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                if !name.contains("叠加日志") || !name.ends_with(".txt") {
                    continue;
                }
                if let Some(t) = e.metadata().ok().and_then(|m| m.modified().ok()) {
                    if best.as_ref().map(|(bt, _)| t > *bt).unwrap_or(true) {
                        best = Some((t, p));
                    }
                }
            }
        }
        let Some((_, path)) = best else { return };
        let Ok(text) = std::fs::read_to_string(&path) else { return };
        let lines: Vec<&str> = text.lines().collect();
        let skip = lines.len().saturating_sub(LOG_MAX);
        for l in &lines[skip..] {
            self.log.push(LogLine { text: (*l).to_string(), kind: LogKind::Normal });
        }
        self.log_dropped = skip;
        // 停在历史中间（不是底部），截图里滚动条滑块便不在最下方。
        self.log_follow = false;
        self.log_path = Some(path.clone());
        self.push(
            format!(
                "[界面] 自证模式：载入 {} 行日志历史（{}）",
                lines.len() - skip,
                path.display()
            ),
            LogKind::Dim,
        );
    }

    fn push(&mut self, text: impl Into<String>, kind: LogKind) {
        let text = text.into();
        if let Some(f) = self.log_file.as_mut() {
            let _ = writeln!(f, "{text}");
            let _ = f.flush();
        }
        self.log.push(LogLine { text, kind });
        // 环形缓冲：只丢最旧，保留最近 `LOG_MAX` 行；丢弃数量单独计数并提示，
        // 不把“丢了多少行”混进日志正文（那会污染真实输出）。
        if self.log.len() > LOG_MAX {
            let drop_n = self.log.len() - LOG_MAX;
            self.log.drain(0..drop_n);
            self.log_dropped += drop_n;
        }
    }

    fn push_auto(&mut self, text: impl Into<String>) {
        let s: String = text.into();
        let kind = if s.contains("[err]") || s.contains("错误") || s.contains("失败") {
            LogKind::Err
        } else if s.contains("警告") || s.contains("warn") || s.contains("跳过") {
            LogKind::Warn
        } else if s.contains("[输出]") || s.contains("完成") {
            LogKind::Ok
        } else if s.starts_with("[界面]") || s.starts_with("[命令]") {
            LogKind::Dim
        } else {
            LogKind::Normal
        };
        self.push(s, kind);
    }

    fn save_settings(&mut self, quiet: bool) {
        match self.params.save() {
            Ok(p) => {
                if !quiet {
                    self.push(format!("[界面] 设置已保存：{}", p.display()), LogKind::Dim);
                }
            }
            Err(e) => self.push(format!("[err] 保存设置失败：{e}"), LogKind::Err),
        }
    }

    fn open_log_file(&mut self) {
        let out = PathBuf::from(self.params.out.trim());
        if out.as_os_str().is_empty() {
            return;
        }
        if let Err(e) = std::fs::create_dir_all(&out) {
            self.push(format!("[err] 创建输出目录失败：{e}"), LogKind::Err);
            return;
        }
        let tag = if self.params.tag.trim().is_empty() { "PWS" } else { self.params.tag.trim() };
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        let path = out.join(format!("{tag}_叠加日志_{stamp}.txt"));
        match File::create(&path) {
            Ok(mut f) => {
                let _ = writeln!(f, "DWT-Drizzle 叠加日志");
                let _ = writeln!(f, "开始时间：{}", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"));
                let _ = writeln!(f, "{}", "=".repeat(60));
                let _ = f.flush();
                self.log_file = Some(f);
                self.log_path = Some(path);
            }
            Err(e) => self.push(format!("[err] 创建日志文件失败：{e}"), LogKind::Err),
        }
    }

    fn close_log_file(&mut self) {
        if let Some(mut f) = self.log_file.take() {
            let _ = writeln!(f, "结束时间：{}", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"));
            let _ = f.flush();
        }
    }

    fn stop_run(&mut self) {
        if self.stop_requested {
            return;
        }
        if let Some(c) = &self.cancel {
            c.store(true, Ordering::Relaxed);
            self.stop_requested = true;
            self.push("[界面] 正在停止…", LogKind::Warn);
        }
    }

    fn start_run(&mut self, ctx: &egui::Context) {
        if self.state == "运行中" {
            return;
        }
        // 通道列表只在点「扫描通道」时才填。一次叠加结束后如果列表还是空的
        // （从没扫过、或上次扫描失败），这里补扫一次，避免 `pick` 空着直接按
        // 「全部通道」跑一遍。注意只在**空列表**时补扫：用户主动「全不选」
        // 的语义是「不选 = 全部」，不能被这里改回全选。
        if self.channels.is_empty() {
            self.scan_channels();
            if self.channels.is_empty() {
                self.push("[err] 没有可用通道，先点「扫描通道」。", LogKind::Err);
                self.state = "失败".into();
                return;
            }
        }
        self.save_settings(true);
        let mut cfg = match self.params.job_config() {
            Ok(c) => c,
            Err(e) => {
                self.push(format!("[err] 参数错误：{e}"), LogKind::Err);
                self.state = "失败".into();
                return;
            }
        };
        // 多选 = 顺序跑完所有选中通道（每通道一套 PWS_<tag>_<通道>.xisf 产物）。
        // 「全不选」= 全部通道，与旧语义一致；顺序取通道列表顺序（扫描时按名字排序），
        // 这样日志分段、产物命名都可预期。
        let picks: Vec<String> = if self.selected.is_empty() {
            self.channels.iter().map(|(n, _)| n.clone()).collect()
        } else {
            self.channels
                .iter()
                .filter(|(n, _)| self.selected.contains(n))
                .map(|(n, _)| n.clone())
                .collect()
        };
        let picks: Vec<String> = if picks.is_empty() {
            self.selected.iter().cloned().collect()
        } else {
            picks
        };
        if let Some(first) = picks.first() {
            cfg.pick = first.clone();
            self.params.pick = first.clone();
        }
        if picks.len() > 1 {
            self.push(
                format!(
                    "[批次] 已勾选 {} 个通道，按顺序逐个叠加：{}（单个失败不中断后续）",
                    picks.len(),
                    picks.join(" → ")
                ),
                LogKind::Ok,
            );
        }
        // 输出网格拿的是另一个通道的 master：几何一致（同一栅格），但基准记错了通道。
        if crate::config::looks_like_path(&cfg.frame) {
            if let Some(fc) = crate::config::channel_of(&cfg.frame) {
                let pk = cfg.pick.trim().to_ascii_uppercase();
                if !pk.is_empty() && !fc.eq_ignore_ascii_case(&pk) {
                    self.push(
                        format!(
                            "[警告] 输出网格来自 {fc} 通道、本次叠加 {pk}：几何一致但语义可疑"
                        ),
                        LogKind::Warn,
                    );
                }
            }
        }
        self.log.clear();
        self.log_dropped = 0;
        self.log_follow = true;
        self.open_log_file();
        self.push(format!("DWT · Drizzle {} 叠加开始", license::VERSION), LogKind::Ok);
        self.push(
            format!(
                "命令：dwt-drizzle --photos \"{}\" --out \"{}\" --tag \"{}\" --A {} --rej-k {} --pick {}",
                cfg.photos, cfg.out, cfg.tag, cfg.a, cfg.rej_k, picks.join(",")
            ),
            LogKind::Dim,
        );
        self.push("=".repeat(60), LogKind::Dim);
        self.state = "运行中".into();
        self.run_started = Some(Instant::now());
        self.elapsed = Duration::ZERO;
        self.progress = Some(JobProgress { stage: "准备".into(), current: 0, total: 1 });
        self.cancel = Some(Arc::new(AtomicBool::new(false)));
        self.stop_requested = false;
        self.exit_at = None;
        // Python opens the monitor automatically.  Automation runs can turn
        // that off so the common-page log stays visible for screenshots.
        // 自检模式强制关掉运行监控窗：它会盖住常用页中部（包括「扫描通道」按钮），
        // 也挡住要截图的日志区。
        self.monitor_open = if selftest_mode() {
            false
        } else {
            std::env::var("DWT_GUI_MONITOR").map(|v| v != "0").unwrap_or(true)
        };
        self.started_once = true;

        let cancel = self.cancel.as_ref().unwrap().clone();
        let (tx, rx) = mpsc::channel::<JobEvent>();
        let tx_log = tx.clone();
        let tx_prog = tx.clone();
        let cfg2 = cfg.clone();
        std::thread::spawn(move || {
            let log = move |s: &str| {
                let _ = tx_log.send(JobEvent::Log(s.to_string()));
            };
            let progress = move |p: JobProgress| {
                let _ = tx_prog.send(JobEvent::Progress(p));
            };
            let res = dwt_backend::run_job_set(&cfg2, &picks, log, progress, &cancel);
            let _ = tx.send(JobEvent::Done(res));
        });
        self.rx = Some(rx);
        ctx.request_repaint();
    }

    fn poll_job(&mut self, ctx: &egui::Context) {
        let events: Vec<JobEvent> = self
            .rx
            .as_ref()
            .map(|rx| std::iter::from_fn(|| rx.try_recv().ok()).collect())
            .unwrap_or_default();
        let mut done = false;
        for ev in events {
            match ev {
                JobEvent::Log(s) => self.push_auto(s),
                JobEvent::Progress(p) => {
                    self.progress = Some(p.clone());
                    self.stage_from_progress(&p);
                }
                JobEvent::Done(res) => {
                    done = true;
                    self.finish_run(res);
                }
            }
        }
        if done {
            self.rx = None;
            self.cancel = None;
            self.run_started = None;
            ctx.request_repaint();
        } else if self.rx.is_some() {
            // The worker only wakes us through the channel; keep a light
            // repaint rhythm so progress and log lines stay live.
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn stage_from_progress(&mut self, p: &JobProgress) {
        // The visible stage label is intentionally short, like the Tk app.
        let _ = p;
    }

    fn finish_run(&mut self, report: JobSetReport) {
        let elapsed = self.run_started.map(|t| t.elapsed()).unwrap_or(self.elapsed);
        self.elapsed = elapsed;
        let ok_n = report.succeeded();
        let bad_n = report.failed();
        if report.entries.is_empty() {
            if self.stop_requested {
                self.state = "已停止".into();
                self.push("[界面] 已停止（没有通道启动）。", LogKind::Warn);
            } else {
                self.state = "失败".into();
                self.push("[err] 没有任何通道启动。", LogKind::Err);
            }
        } else if let Some(job) = report.last_ok() {
                self.state = "完成".into();
                self.progress = Some(JobProgress { stage: "完成".into(), current: 1, total: 1 });
                self.last_out = self.params.out.clone();
                self.eval_path = job.image_path.clone();
                self.map_path = job.image_path.clone();
                self.last_stem = Path::new(&job.image_path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("PWS")
                    .to_string();
                self.last_halo = job.halo;
                let out_msg = format!("[界面] 完成。产物在：{}", self.last_out);
                self.push(out_msg, LogKind::Ok);
                let out_line = format!(
                    "[输出] {}  {}×{}  用时 {:.1}s",
                    job.image_path, job.width, job.height, job.elapsed_secs
                );
                self.push(out_line, LogKind::Ok);
                // 界面显示的「输出网格」必须等于实际成品尺寸：写一个数就得出来同一个数。
                let actual = format!("{}×{}", job.width, job.height);
                // 「输出网格」里若是参考文件路径，那是画布来源，不能改成尺寸文本
                // （改了下次就跑不回这个栅格）。
                if crate::config::looks_like_path(&self.params.frame) {
                    let (rw, rh) = dwt_backend::probe_dims(Path::new(self.params.frame.trim()))
                        .unwrap_or((job.width, job.height));
                    if (rw, rh) != (job.width, job.height) {
                        self.push(
                            format!(
                                "[网格] 参考 {} 是 {rw}×{rh}，实际成品 {}×{}",
                                self.params.frame.trim(),
                                job.width,
                                job.height
                            ),
                            LogKind::Warn,
                        );
                    }
                } else if self.params.frame.trim() != actual {
                    if self.grid_manual {
                        self.push(
                            format!(
                                "[网格] 手填输出网格 {} 与实际成品 {actual} 不一致",
                                self.params.frame.trim()
                            ),
                            LogKind::Warn,
                        );
                    } else {
                        self.push(format!("[网格] 输出网格已校正为实际成品 {actual}"), LogKind::Dim);
                        self.params.frame = actual;
                    }
                }
                if bad_n > 0 {
                    self.push(
                        format!("[界面] 完成，但有 {bad_n} 个通道失败（原因见上方 [批次] 汇总）。"),
                        LogKind::Warn,
                    );
                }
            } else {
                self.state = "失败".into();
                for e in &report.entries {
                    if let Err(err) = &e.result {
                        self.push(format!("[err] 通道 {}：{}", e.pick, err), LogKind::Err);
                    }
                }
                self.push("[err] 全部通道失败，未产出成品。", LogKind::Err);
            }
        if ok_n + bad_n > 0 {
            self.push(
                format!("[界面] 本次通道汇总：成功 {ok_n} / 失败 {bad_n}"),
                if bad_n == 0 { LogKind::Ok } else { LogKind::Warn },
            );
        }
        self.push(
            format!(
                "[界面] 结束时间：{}  用时 {}",
                chrono::Local::now().format("%H:%M:%S"),
                fmt_elapsed(elapsed)
            ),
            LogKind::Dim,
        );
        self.close_log_file();
        if self.exit_after_job {
            self.exit_at = Some(Instant::now() + Duration::from_millis(900));
        }
    }

    fn scan_channels(&mut self) {
        let root = PathBuf::from(self.params.photos.trim());
        if !root.is_dir() {
            self.push(format!("[err] 素材目录不存在：{}", root.display()), LogKind::Err);
            return;
        }
        let mut files = Vec::new();
        if let Err(e) = collect_xisf(&root, &mut files) {
            self.push(format!("[err] 扫描素材失败：{e}"), LogKind::Err);
            return;
        }
        // 扫不到东西时**不要**把原来的通道列表清空：以前是先 clear 再扫，
        // 一旦这次没扫到（目录被改错、缓存盘没挂上），通道复选框会突然变空，
        // 看起来就像「点扫描通道没反应/反而坏了」。
        if files.is_empty() {
            self.push(
                format!(
                    "[err] 本次扫描没找到可用的 xisf（{}），保留上次的 {} 个通道",
                    root.display(),
                    self.channels.len()
                ),
                LogKind::Err,
            );
            return;
        }
        let mut groups: BTreeMap<String, usize> = BTreeMap::new();
        let mut first_for: BTreeMap<String, PathBuf> = BTreeMap::new();
        for p in files {
            let f = filter_of(&p).unwrap_or_else(|| "UNKNOWN".into());
            *groups.entry(f.clone()).or_insert(0) += 1;
            first_for.entry(f).or_insert(p);
        }
        self.channels = groups.into_iter().collect();
        self.channels.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        self.selected.clear();
        for (name, _) in &self.channels {
            self.selected.insert(name.clone());
        }
        let n_frames: usize = self.channels.iter().map(|(_, n)| n).sum();
        let n_ch: usize = self.channels.len();
        let scan_line = format!(
            "[分组] 扫描到 {n_frames} 帧，{n_ch} 个通道：{}",
            self.channels
                .iter()
                .map(|(k, n)| format!("{k}({n})"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        // 用户点名要的那一行：无论第几次扫都打，便于「跑完一次叠加后再扫」
        // 在日志里留下可核对的痕迹（N 帧 / M 个通道）。
        self.push(format!("[扫描] 重新扫描：发现 {n_frames} 帧 / {n_ch} 个通道"), LogKind::Ok);
        self.push(scan_line, LogKind::Ok);
        // 刚扫完就强制跟随到底，否则新行落在视口外——那正是「点了没反应」的观感来源。
        self.log_follow = true;
        // 按钮旁边常显一行结果，不必去日志里找。
        self.scan_info = format!(
            "{n_frames} 帧 / {n_ch} 个通道 · {}",
            chrono::Local::now().format("%H:%M:%S")
        );
        self.autofill_from_scan(&root, &first_for);
    }

    /// 扫描通道后自动填充三件套：输出网格 / 几何目录 / 彩机参考目录。
    ///
    /// 规则：手工改过的值不覆盖，**除非**当前为空（空 = 恢复自动）。
    fn autofill_from_scan(&mut self, root: &Path, first_for: &BTreeMap<String, PathBuf>) {
        // ① 输出网格：优先填探测到的 `masterLight*_drizzle_*` 参考路径——画布=该文件
        //    栅格，成品与 WBPP 摆位一致（这正是用户在 Python 版里做的事）；没有参考
        //    才退回「素材尺寸 × drizzle 倍率」。
        let base = self
            .channels
            .first()
            .and_then(|(name, _)| first_for.get(name))
            .cloned();
        let mult = if self.params.drizzle {
            self.params.scale.trim().parse::<f32>().unwrap_or(2.0)
        } else {
            1.0
        };
        let grid = base.and_then(|p| dwt_backend::probe_dims(&p)).map(|(w, h)| {
            (
                ((w as f32) * mult).round() as usize,
                ((h as f32) * mult).round() as usize,
            )
        });
        let grid_txt = grid.map(|(w, h)| format!("{w}×{h}")).unwrap_or_default();
        let cur = self.params.frame.trim().to_string();
        let out_dir = self.params.out.clone();
        let auto_ok = cur.is_empty() || !self.grid_manual;
        if crate::config::looks_like_path(&cur) && !self.grid_manual {
            // 迁移来的/上次填的参考路径：保住它，比自动推断的尺寸更精确。
            self.push(format!("[网格] 保留输出网格里的参考 {cur}"), LogKind::Dim);
        } else if !auto_ok {
            self.push(
                format!("[网格] 保留手填输出网格 {cur}（自动值 {grid_txt}）"),
                LogKind::Dim,
            );
        } else if let Some(master) = find_drizzle_master(root, &out_dir) {
            let s = master.display().to_string();
            if self.params.frame != s {
                self.params.frame = s.clone();
                self.push(format!("[网格] 自动填参考栅格 {s}"), LogKind::Ok);
            }
        } else if grid.is_some() {
            if self.params.frame != grid_txt {
                self.params.frame = grid_txt.clone();
                self.push(
                    format!("[网格] 自动推断输出网格 {grid_txt}（素材 × {mult}）"),
                    LogKind::Ok,
                );
            }
        } else if cur.is_empty() {
            self.push("[网格] 读不到首帧尺寸，输出网格留空走自动", LogKind::Warn);
        }

        // ② 几何目录：与后端同一条自动发现（`feat::find_xdrz_dir`）。
        match dwt_backend::find_xdrz_dir(root) {
            Some(d) => {
                let s = d.display().to_string();
                if self.params.xdrz.trim().is_empty() || !self.xdrz_manual {
                    if self.params.xdrz != s {
                        self.params.xdrz = s.clone();
                        self.push(format!("[几何] 自动加载 {s}"), LogKind::Ok);
                    }
                } else {
                    self.push(
                        format!(
                            "[几何] 保留手填几何目录 {}（自动探测 {s}）",
                            self.params.xdrz.trim()
                        ),
                        LogKind::Dim,
                    );
                }
            }
            None => {
                if self.params.xdrz.trim().is_empty() {
                    self.push("[几何] 未找到 .xdrz 目录，留空走自动发现", LogKind::Dim);
                }
            }
        }

        // ③ 彩机参考目录：同目录有 masterLight*/PWS_* 参考就填素材目录本身。
        let hit = std::fs::read_dir(root).ok().and_then(|rd| {
            rd.filter_map(|e| e.ok()).find_map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                let l = n.to_ascii_lowercase();
                (l.starts_with("masterlight") || l.starts_with("pws_")).then_some(n)
            })
        });
        match hit {
            Some(name) => {
                let s = root.display().to_string();
                if self.params.cfa_ref.trim().is_empty() || !self.cfa_ref_manual {
                    if self.params.cfa_ref != s {
                        self.params.cfa_ref = s.clone();
                        self.push(
                            format!("[彩机] 自动加载参考目录 {s}（命中 {name}）"),
                            LogKind::Ok,
                        );
                    }
                }
            }
            None => {
                if self.params.cfa_ref.trim().is_empty() {
                    self.push(
                        "[彩机] 同目录无 masterLight*/PWS_* 参考，彩机参考目录留空",
                        LogKind::Dim,
                    );
                }
            }
        }
    }

    fn load_maps(&mut self, ctx: &egui::Context) {
        let p = PathBuf::from(self.map_path.trim());
        if p.as_os_str().is_empty() || !p.exists() {
            self.map_msg = "成品文件不存在".into();
            return;
        }
        let rp = dwt_backend::find_aux(&p, "r");
        let np = dwt_backend::find_aux(&p, "neff");
        self.map_msg.clear();
        match rp.as_ref().map(|x| dwt_backend::load_npy_f32(x)) {
            Some(Ok(m)) => {
                self.map_msg.push_str(&format!("R：{}  ", rp.as_ref().unwrap().display()));
                self.tex_r = Some(build_texture(ctx, &m, false, "r_map"));
                self.map_r = Some(m);
            }
            Some(Err(e)) => self.map_msg.push_str(&format!("R 读取失败：{e}  ")),
            None => self.map_msg.push_str("未找到 R 场（_R_q4.npy）  "),
        }
        match np.as_ref().map(|x| dwt_backend::load_npy_f32(x)) {
            Some(Ok(m)) => {
                if let Some(p) = &np {
                    self.map_msg.push_str(&format!("N_eff：{}", p.display()));
                }
                self.tex_neff = Some(build_texture(ctx, &m, self.map_log, "neff_map"));
                self.map_neff = Some(m);
            }
            Some(Err(e)) => self.map_msg.push_str(&format!("  N_eff 读取失败：{e}")),
            None => self.map_msg.push_str("  未找到 N_eff（_neff_q4.npy）"),
        }
        let msg = format!("[界面] 权重场：{}", self.map_msg);
        self.push(msg, LogKind::Dim);
    }

    fn load_eval(&mut self) {
        let p = PathBuf::from(self.eval_path.trim());
        if p.as_os_str().is_empty() || !p.exists() {
            self.eval_msg = "请选择成品 .xisf".into();
            return;
        }
        match dwt_backend::eval_product(&p) {
            Ok(r) => {
                self.eval_msg = format!("已评价：{}", p.display());
                self.eval_report = Some(r);
            }
            Err(e) => {
                self.eval_msg = format!("评价失败：{e}");
                self.eval_report = None;
            }
        }
    }

    /// 「输出网格」填的是别的通道的 master 吗？
    ///
    /// 几何上无害（同一晚的 H/O master 本来就是同一栅格），但语义上错的：
    /// 拿 O 的 master 给 H 当画布，等于把这次叠加的对齐基准记在了另一个通道上，
    /// 一旦两个通道的栅格有一像素级差异（或者用户换滤镜），就会变成难查的错位。
    /// 返回 `(网格通道, 本次叠加通道)`，两者相同或任一侧认不出来就返回 `None`。
    fn grid_channel_mismatch(&self) -> Option<(String, String)> {
        if !crate::config::looks_like_path(&self.params.frame) {
            return None;
        }
        let fc = crate::config::channel_of(&self.params.frame)?;
        let pick = self.params.pick.trim().to_ascii_uppercase();
        if pick.is_empty() {
            return None;
        }
        if fc.eq_ignore_ascii_case(&pick) {
            None
        } else {
            Some((fc, pick))
        }
    }

    fn header(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("header")
            .exact_height(74.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::CARD)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .inner_margin(Margin::symmetric(18, 0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(98.0, 42.0), Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, egui::CornerRadius::same(10), theme::NAVY);
                    p.text(
                        rect.center() + Vec2::new(0.0, -3.0),
                        Align2::CENTER_CENTER,
                        "DWT",
                        FontId::new(15.0, FontFamily::Proportional),
                        Color32::from_rgb(0xea, 0xf7, 0xff),
                    );
                    p.rect_filled(
                        egui::Rect::from_min_size(
                            egui::pos2(rect.left() + 12.0, rect.bottom() - 11.0),
                            Vec2::new(74.0, 4.0),
                        ),
                        egui::CornerRadius::same(2),
                        theme::CYAN,
                    );
                    ui.add_space(14.0);
                    let (bar, _) = ui.allocate_exact_size(Vec2::new(3.0, 22.0), Sense::hover());
                    ui.painter().rect_filled(bar, egui::CornerRadius::same(1), theme::CYAN);
                    ui.add_space(10.0);
                    ui.vertical(|ui| {
                        ui.add_space(2.0);
                        ui.label(RichText::new("DWT · Drizzle").size(20.0).strong().color(theme::NAVY));
                        ui.label(
                            RichText::new("分区加权叠加 · Drizzle 几何重采样")
                                .size(11.0)
                                .color(theme::FG2),
                        );
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let c = theme::state_color(&self.state);
                        ui.label(RichText::new(&self.state).size(13.0).color(c).strong());
                        ui.label(RichText::new("状态").size(11.0).color(theme::FG2));
                    });
                });
            });
    }

    fn tabs(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("tabs")
            .exact_height(47.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(Margin::symmetric(18, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    for tab in [Tab::Common, Tab::Advanced, Tab::Eval, Tab::Maps] {
                        if theme::tab_button(ui, self.tab == tab, tab.label()).clicked() {
                            self.tab = tab;
                        }
                    }
                    // 通道串用常驻提示：四页都能看见（也进 --dump-pages 截图），
                    // 不只躺在日志里等人翻。
                    if let Some((fc, pk)) = self.grid_channel_mismatch() {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "⚠ 输出网格来自 {fc} 通道 · 本次叠加 {pk}"
                                ))
                                .size(12.0)
                                .strong()
                                .color(theme::WARN),
                            );
                        });
                    }
                });
            });
    }

    fn bottom_bar(&mut self, ctx: &egui::Context) {
        // 高度不再写死：`exact_height(54.0)` + 单行 `horizontal` 在窄窗口下会把
        // 右侧的「阶段 / 用时」整段裁掉（面板固定高、内容溢出就没了，既不能滚也
        // 不折行）。改成两行、由内容决定高度：第一行动作按钮（可折行），第二行
        // 进度 + 阶段 + 用时（阶段用 truncate + 悬停看全文）。
        egui::TopBottomPanel::bottom("bottom")
            .frame(
                egui::Frame::new()
                    .fill(theme::CARD)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| {
                let running = self.state == "运行中";
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(!running, theme::primary_button("开始叠加"))
                        .on_hover_text("扫描并按当前参数叠加")
                        .clicked()
                    {
                        self.start_run(ctx);
                    }
                    if ui
                        .add_enabled(running, theme::danger_button("停止"))
                        .clicked()
                    {
                        self.stop_run();
                    }
                    ui.add_space(4.0);
                    if ui.button("存为默认").clicked() {
                        self.save_settings(false);
                    }
                    if ui.button("查看权重场").clicked() {
                        self.tab = Tab::Maps;
                        if !self.map_path.is_empty() {
                            self.load_maps(ctx);
                        }
                    }
                    if ui.button("运行监控").clicked() {
                        self.monitor_open = true;
                    }
                    if ui.button("使用说明").clicked() {
                        self.help_open = true;
                    }
                    if ui.button("关于").clicked() {
                        self.about_open = true;
                    }
                    if ui.button("自动调参").clicked() {
                        self.tab = Tab::Advanced;
                        self.push(
                            "[界面] 自动调参：高级页可设「调参 A 候选」与「调参帧数」；当前版本先手动选择 A，再运行叠加。",
                            LogKind::Dim,
                        );
                    }
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    // 阶段加权：读帧/配准/权重+排异/累加/写出 成本差很大，
                    // 线性“第几帧”会让进度条长时间黏在低处。
                    let frac = if running {
                        self.progress.as_ref().map(|p| p.weighted_fraction()).unwrap_or(0.35)
                    } else if self.state == "完成" {
                        1.0
                    } else {
                        0.0
                    };
                    let stage = self.progress.as_ref().map(|p| p.stage.clone()).unwrap_or_else(|| "—".into());
                    let el = if let Some(t) = self.run_started {
                        t.elapsed()
                    } else {
                        self.elapsed
                    };
                    let right = format!("阶段：{stage}　用时 {}", fmt_elapsed(el));
                    // 先给右侧文字预留宽度，剩下的才是进度条。
                    let bar_w = (ui.available_width() - 260.0).clamp(120.0, 360.0);
                    ui.add(egui::ProgressBar::new(frac).desired_width(bar_w).show_percentage());
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.add(
                            Label::new(RichText::new(&right).size(11.0).color(theme::FG2))
                                .truncate()
                                .selectable(false),
                        )
                        .on_hover_text(format!("{right}\n状态：{}", self.state));
                    });
                });
            });
    }

    fn central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BG))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let width = ui.available_width().min(1260.0);
                        let pad = ((ui.available_width() - width) * 0.5).max(0.0);
                        ui.horizontal(|ui| {
                            ui.add_space(pad);
                            ui.vertical(|ui| {
                                ui.set_width(width);
                                ui.add_space(12.0);
                                match self.tab {
                                    Tab::Common => self.common_page(ui),
                                    Tab::Advanced => self.advanced_page(ui),
                                    Tab::Eval => self.eval_page(ui),
                                    Tab::Maps => self.maps_page(ui),
                                }
                                ui.add_space(20.0);
                            });
                        });
                    });
            });
    }

    fn common_page(&mut self, ui: &mut Ui) {
        let mut scan = false;
        let mut open_out = false;
        let mut select_all = false;
        let mut select_none = false;
        let mut rgb = false;

        theme::card(ui, "素材与输出", |ui| {
            let row = |ui: &mut Ui, label: &str, value: &mut String, browse: bool| {
                ui.horizontal(|ui| {
                    ui.add_sized([76.0, 24.0], Label::new(RichText::new(label).color(theme::FG)));
                    let w = (ui.available_width() - if browse { 76.0 } else { 0.0 }).max(120.0);
                    ui.add_sized([w, 24.0], theme::line_edit(value));
                    if browse && ui.button("浏览…").clicked() {
                        if let Some(p) = rfd::FileDialog::new().pick_folder() {
                            *value = p.display().to_string();
                        }
                    }
                });
            };
            row(ui, "素材目录", &mut self.params.photos, true);
            row(ui, "输出目录", &mut self.params.out, true);
            ui.horizontal(|ui| {
                ui.add_sized([76.0, 24.0], Label::new("成品名"));
                ui.add_sized([260.0, 24.0], theme::line_edit(&mut self.params.tag));
                theme::hint(ui, "   产物：PWS_<成品名>_<滤镜>.xisf");
                ui.add_space(10.0);
                // 内存预算：0/留空 = 自动。后端按可用内存决定分带行数、排异走
                // 整幅还是分带、并发帧组数、以及帧驻留还是落盘，启动日志打一行
                // `[内存] 可用 … → 预算 …`。
                //
                // 这里必须用内联控件：theme::text_row 自带一个 horizontal 和一条
                // 提示行，嵌进本行会把整张卡撑高四百像素，把 Drizzle 顶到折叠线
                // 以下（2.7.136-D 首次打包就是这么回归的）。
                ui.add_sized(
                    [92.0, 24.0],
                    Label::new(RichText::new("内存预算 MB").color(theme::FG)),
                );
                ui.add_sized([64.0, 24.0], theme::line_edit(&mut self.params.mem_budget));
                theme::hint(ui, "0 = 自动");
            });
            ui.add_space(4.0);
            theme::hint(
                ui,
                "素材要「已校准、未对齐」：WBPP 的 calibrated\\ 可直接用，registered\\ 不要用；Flat / Dark 会自动跳过，各通道自动分组",
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let scan_btn = ui.button("扫描通道");
                if scan_btn.clicked() {
                    scan = true;
                }
                self.scan_btn_rect = Some(scan_btn.rect);
                if ui.button("全选").clicked() {
                    select_all = true;
                }
                if ui.button("全不选").clicked() {
                    select_none = true;
                }
                if ui.button("重新合成 RGB…").clicked() {
                    rgb = true;
                }
                if ui.button("打开输出目录").clicked() {
                    open_out = true;
                }
                theme::hint(ui, "先扫描，再在下面选要叠的通道（不选 = 全部）");
                if !self.scan_info.is_empty() {
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(format!("已扫描：{}", self.scan_info))
                            .size(11.0)
                            .color(theme::OK),
                    );
                }
            });
            ui.add_space(4.0);
            egui::Frame::new()
                .fill(Color32::from_rgb(0xfa, 0xfd, 0xff))
                .stroke(Stroke::new(1.0_f32, theme::BORDER))
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_min_height(50.0);
                    if self.channels.is_empty() {
                        theme::hint(ui, "点「扫描通道」列出可叠的通道（不选 = 全部）");
                    } else {
                        let channels = self.channels.clone();
                        egui::ScrollArea::vertical().max_height(48.0).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                for (name, n) in channels {
                                    let mut checked = self.selected.contains(&name);
                                    if ui
                                        .checkbox(&mut checked, format!("{name}  ({n})"))
                                        .changed()
                                    {
                                        if checked {
                                            self.selected.insert(name.clone());
                                        } else {
                                            self.selected.remove(&name);
                                        }
                                    }
                                }
                            });
                        });
                    }
                });
        });

        if open_out {
            let p = PathBuf::from(&self.params.out);
            if p.is_dir() {
                Params::open_dir(&p);
            }
        }
        if scan {
            self.scan_channels();
        }
        if select_all {
            self.selected = self.channels.iter().map(|(n, _)| n.clone()).collect();
        }
        if select_none {
            self.selected.clear();
        }
        if rgb {
            let mut chosen = BTreeSet::new();
            for name in ["R", "G", "B"] {
                if self.channels.iter().any(|(n, _)| n == name) {
                    chosen.insert(name.to_string());
                }
            }
            if chosen.is_empty() {
                self.push("[警告] 未找到 R/G/B 通道，仍按全部通道处理", LogKind::Warn);
            } else {
                self.selected = chosen;
                self.push(
                    "[界面] 已选择 RGB 通道；实际运行仍按单通道叠加，RGB 合成请分别运行后合成。",
                    LogKind::Dim,
                );
            }
        }

        // ---- 输出与几何（扫描时自动填充，可手改）-----------------------------
        theme::card(ui, "输出与几何（扫描通道时自动填充）", |ui| {
            theme::hint(
                ui,
                "点「扫描通道」会按 素材尺寸 × drizzle 倍率 推断输出网格，并按 WBPP 的摆放自动找几何目录与彩机参考目录。手改过的项不再被扫描覆盖（清空后恢复自动）。",
            );
            ui.add_space(4.0);
            // 只有一个画布来源，跟 Python 版 `输出网格` 一样：填 `宽×高` 就直接用
            // 这个尺寸，填 XISF 路径就用该文件的像素栅格（等价 `--frame` /
            // `--canvas-from`）。空 = 自动（素材尺寸 × 倍率）。
            let f0 = self.params.frame.clone();
            theme::path_row(
                ui,
                "输出网格",
                &mut self.params.frame,
                "填 宽×高（如 5516×4408）或参考 master 的 .xisf 路径；空 = 素材尺寸×倍率",
                false,
            );
            if self.params.frame != f0 {
                self.grid_manual = true;
            }
            if let Some((fc, pk)) = self.grid_channel_mismatch() {
                ui.add_space(2.0);
                ui.label(
                    RichText::new(format!(
                        "⚠ 这个网格是 {fc} 通道的 master，本次叠加的是 {pk}：几何上同一栅格，但基准记在别的通道上。"
                    ))
                    .size(11.0)
                    .color(theme::WARN),
                );
            }
            let x0 = self.params.xdrz.clone();
            theme::path_row(
                ui,
                "几何目录",
                &mut self.params.xdrz,
                "WBPP 的 .xdrz 目录；扫描时自动探测并填，命中会打「[几何] 自动加载」",
                true,
            );
            if self.params.xdrz != x0 {
                self.xdrz_manual = true;
            }
            let c0 = self.params.cfa_ref.clone();
            theme::path_row(
                ui,
                "彩机参考目录",
                &mut self.params.cfa_ref,
                "同目录存在 masterLight* / PWS_* 参考时自动填；找不到就留空",
                true,
            );
            if self.params.cfa_ref != c0 {
                self.cfa_ref_manual = true;
            }
        });

        theme::card(ui, "叠加参数", |ui| {
            ui.columns(4, |cols| {
                let fields: [(&str, &str, &mut String); 4] = [
                    ("清晰度 A", "彩机建议 6（等效帧数更高、噪声低）；黑白建议 20（更锐）；14 折中", &mut self.params.a),
                    ("排异 κ", "3.5σ，越大越保守", &mut self.params.rej_k),
                    ("星点数", "120，视场大可以加", &mut self.params.n_star),
                    ("限帧", "只用前 N 帧；0 = 全部", &mut self.params.limit),
                ];
                for (i, (label, hint_text, value)) in fields.into_iter().enumerate() {
                    cols[i].vertical(|ui| {
                        theme::field_label(ui, label);
                        ui.add_sized([84.0, 24.0], theme::line_edit(value));
                        theme::hint(ui, hint_text);
                    });
                }
            });
        });

        theme::card(ui, "Drizzle", |ui| {
            ui.checkbox(
                &mut self.params.drizzle,
                "启用 drizzle 放大（取消 = 1× 网格，仍做配准）",
            );
            ui.add_space(6.0);
            ui.columns(2, |cols| {
                let c0 = &mut cols[0];
                c0.horizontal(|ui| {
                    ui.label("输出倍率");
                    ui.add_sized([72.0, 24.0], theme::line_edit(&mut self.params.scale));
                    theme::hint(ui, "σ 1.2–2.5px 用 2.0；比 2.5 大用 1.5");
                });
                c0.horizontal(|ui| {
                    ui.label("pixfrac");
                    ui.add_sized([72.0, 24.0], theme::line_edit(&mut self.params.pix));
                    theme::hint(ui, "1.0 最稳；确认有亚像素抖动才降到 0.7–0.8");
                });
                let c1 = &mut cols[1];
                c1.horizontal(|ui| {
                    ui.label("裁剪边长");
                    ui.add_sized([72.0, 24.0], theme::line_edit(&mut self.params.crop));
                    theme::hint(ui, "0 = 整幅；例 500。");
                });
                c1.horizontal(|ui| {
                    ui.label("R 场平滑");
                    ui.add_sized([72.0, 24.0], theme::line_edit(&mut self.params.r_blur));
                    theme::hint(ui, "0=原式；8 让星云区也参与锐度加权");
                });
            });
        });

        let mut clear = false;
        theme::card(ui, "日志", |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("实时输出").size(11.0).color(theme::FG2));
                let mut tip = format!("共 {} 行", self.log.len());
                if self.log_dropped > 0 {
                    tip.push_str(&format!(
                        " · 已丢弃最早 {} 行（环形缓冲上限 {} 行）",
                        self.log_dropped, LOG_MAX
                    ));
                }
                theme::hint(ui, &tip);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("清屏").clicked() {
                        clear = true;
                    }
                    if ui.button("跳到最新").clicked() {
                        self.log_follow = true;
                    }
                    let mut follow = self.log_follow;
                    if ui.add(egui::Checkbox::new(&mut follow, "自动跟随")).changed() {
                        self.log_follow = follow;
                    }
                });
            });
            ui.add_space(4.0);
            // 定高视口：先自己占住 `LOG_VIEW_H` 的高度，再在这块矩形里画滚动区。
            // 日志卡整张都在页面那个 `ScrollArea` 里，而 `ScrollArea::begin` 会把
            // 子 ui 的 `content_max_size` 压成视口高度，`available_height()` 于是
            // 只剩「页面剩余空间」——日志框会随窗口变矮被挤成几十像素，看起来就是
            // 「内容被截断、滚轮和滚动条都翻不动」（滚动范围被算成 0）。
            let view_h = LOG_VIEW_H;
            let rect = egui::Rect::from_min_size(ui.cursor().min, egui::vec2(ui.available_width(), view_h));
            ui.allocate_rect(rect, Sense::hover());
            // egui 0.31 没有 `ScrollArea::wheel_scroll_multiplier`（滚轮是在
            // `ScrollArea::end` 里直接读 `smooth_scroll_delta` 的），所以指针在
            // 日志区上时先把 delta 放大，再交给滚动区消费。
            if ui.rect_contains_pointer(rect) {
                ui.ctx().input_mut(|i| {
                    i.smooth_scroll_delta.y *= LOG_WHEEL_MUL;
                    i.raw_scroll_delta.y *= LOG_WHEEL_MUL;
                });
            }
            let mut log_ui =
                ui.new_child(egui::UiBuilder::new().max_rect(rect).layout(Layout::top_down(Align::Min)));
            egui::Frame::new()
                .fill(theme::LOG_BG)
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .show(&mut log_ui, |ui| {
                    ui.set_width(ui.available_width());
                    // 滚动条加粗并显示轨道：20000 行历史一眼可见「能滚、能拖」。
                    ui.style_mut().spacing.scroll.bar_width = 14.0;
                    ui.style_mut().spacing.scroll.floating = false;
                    // 定高虚拟化滚动：20000 行也只渲染视口内的那几十行。
                    // `max_height` 与 `min_scrolled_height` 都钉在同一个高度，
                    // 于是视口高度既不受父容器剩余空间影响、也不会塌成 0。
                    let box_h = (view_h - 16.0).max(LOG_ROW_H * 4.0);
                    let mut sa = egui::ScrollArea::vertical()
                        .id_salt("log_scroll")
                        .max_height(box_h)
                        .min_scrolled_height(box_h)
                        .auto_shrink([false, false])
                        // 强制定位时不粘底，否则 `stick_to_end` 会在 paint 阶段把
                        // offset 又拉回底部，「滚到顶」就永远量成底部。
                        .stick_to_bottom(self.log_follow && self.force_log_offset.is_none())
                        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible);
                    // 自检专用：把滚动区强制定位（`1e9` = 到底），用来量
                    // 「滚动范围是不是真的存在、能不能到达两端」。
                    if let Some(y) = self.force_log_offset {
                        sa = sa.vertical_scroll_offset(y);
                    }
                    let out = sa
                        .show_rows(ui, LOG_ROW_H, self.log.len(), |ui, range| {
                            for i in range {
                                let line = &self.log[i];
                                ui.add(
                                    Label::new(
                                        RichText::new(&line.text)
                                            .font(FontId::monospace(12.0))
                                            .color(line.color()),
                                    )
                                    .selectable(true)
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            }
                        });
                    // 用户往上滚（离开底部超过 4px）就暂停跟随；拖回底部自动恢复。
                    // 判据必须是「offset 真的往回走」：内容变长也会让 gap 变大，
                    // 老代码据此关掉跟随，于是叠加跑到一半日志就自己停止跟随，
                    // 最后几行（含 `[扫描]`）永远落在视口外——「点了没反应」的观感
                    // 有一半来自这里。
                    let content = out.content_size.y;
                    let inner_h = out.inner_rect.height();
                    let offset = out.state.offset.y;
                    let max_off = (content - inner_h).max(0.0);
                    let prev_offset = self.log_metrics.0;
                    let gap = (max_off - offset).max(0.0);
                    if prev_offset > 0.5 && offset < prev_offset - 0.5 {
                        self.log_follow = false;
                    } else if !self.log_follow && gap <= 4.0 && max_off > 0.0 {
                        self.log_follow = true;
                    }
                    self.log_metrics = (offset, max_off, inner_h, self.log.len());
                });
            if let Some(p) = &self.log_path {
                theme::hint(ui, &format!("日志文件：{}", p.display()));
            }
        });
        if clear {
            self.log.clear();
            self.log_dropped = 0;
            self.log_follow = true;
            self.push("[界面] 日志已清屏。", LogKind::Dim);
        }


    }

    fn advanced_page(&mut self, ui: &mut Ui) {
        theme::card(ui, "调参 / 缓存 / 几何（Rust 后端已接入）", |ui| {
            theme::hint(
                ui,
                "以下参数与原 Python 版同名同义，Rust 后端逐项真消费（等价于 CLI 的 --tune / --sharp-tiles / --cache / --xdrz / --match 等开关）。",
            );
            ui.add_space(6.0);
            theme::text_row(ui, "调参帧数", &mut self.params.tune, "0 = 不调参；N = 先跑 N 帧搜 A 再正式叠加");
            theme::text_row(ui, "调参进程", &mut self.params.tune_jobs, "自动调参并行数，默认 2");
            theme::text_row(ui, "调参 A 候选", &mut self.params.tune_a, "逗号分隔，默认 10,14,20");
            theme::check_row(ui, "原尺寸副本", &mut self.params.native_1x, "另存一份原生尺寸（1×，块平均）");
            theme::text_row(ui, "清晰度分块", &mut self.params.sharp_tiles, "0 = 全帧一个 C；K = 按 K×K 瓦片各测各的");
            theme::text_row(ui, "C 星点数", &mut self.params.c_star, "清晰度测量星点数，默认 64");
            theme::check_row(ui, "复用配准缓存", &mut self.params.cache, "跨运行复用配准结果（命中会跳过配准）");
            theme::path_row(ui, "缓存目录", &mut self.params.cache_dir, "空 = 自动（素材目录下的 .dwt-cache 或已有 align-*.npz 会被直接使用）；也可用 DWT_CACHE_DIR", true);
            theme::path_row(ui, "帧缓存目录", &mut self.params.frames_dir, "可选：已归一化帧缓存目录（调参落盘用）", true);
            theme::check_row(ui, "保留帧缓存", &mut self.params.keep_frames, "调参时保留中间帧");
            theme::text_row(ui, "参考像帧数", &mut self.params.ref_k, "0 = 自动（取最锐的 8 帧）");
            theme::path_row(ui, "裁切参考", &mut self.params.match_path, "可选：裁切参考 XISF（头部与朝向照抄它）", false);
            ui.add_space(4.0);
            theme::unsupported_choice(
                ui,
                "计算设备",
                &mut self.params.gpu,
                &[("auto", "自动"), ("cpu", "只用 CPU"), ("wgpu", "wgpu（跨平台）")],
                "GPU（wgpu）加速按计划留到下一版：这一行仍然置灰，Rust 版暂不支持",
            );
        });
        theme::card(ui, "高级参数", |ui| {
            theme::hint(
                ui,
                "参数清单与 core/pws_params.py 对齐；空值按 Python 的“默认/自动”处理。数值控件采用可编辑文本框，便于粘贴参数。",
            );
            ui.add_space(6.0);
            {
                    theme::text_row(ui, "背景梯度", &mut self.params.bgdeg, "0 关 / 1 平面（推荐）/ 2 二阶");
                    theme::choice_row(
                        ui,
                        "R 场定义",
                        &mut self.params.r_mode,
                        &[("max", "max 原式"), ("band", "band 带通"), ("ctn", "ctn 对比度")],
                        "max 原式 / band 带通（星云细节好）/ ctn 对比度",
                    );
                    theme::text_row(ui, "清晰度范围", &mut self.params.sharp_w, "空/0 = 全场；2 = 只作用星点");
                    theme::text_row(ui, "FWHM 上限", &mut self.params.fwhm_max, "0/空 = 不筛（一般用 A 就够）");
                    theme::text_row(ui, "吞吐权重", &mut self.params.flux_pow, "0 关 / 2 推荐：按每帧收光量加权");
                    theme::text_row(ui, "自动裁边", &mut self.params.crop_cover, "0 关 / 0.9 推荐；裁掉空四角与薄边带");
                    theme::text_row(ui, "径向背景", &mut self.params.bg_r, "0 关 / 2 拟 r² / 4 拟 r²+r⁴");
                    theme::check_row(ui, "对齐输入", &mut self.params.aligned, "输入已对齐（跳过配准与插值）");
                    theme::choice_row(
                        ui,
                        "彩机拜耳阵列",
                        &mut self.params.cfa,
                        &[("off", "关"), ("auto", "自动识别"), ("RGGB", "RGGB"), ("BGGR", "BGGR"), ("GRBG", "GRBG"), ("GBRG", "GBRG")],
                        "单色素材保持“关”",
                    );
                    theme::choice_row(
                        ui,
                        "拆色算法",
                        &mut self.params.cfa_debayer,
                        CFA_DEBAYER_CHOICES,
                        "双线性更锐；VNG 抑制彩色拉链（更慢）",
                    );
                    theme::choice_row(
                        ui,
                        "彩色权重",
                        &mut self.params.cfa_weights,
                        &[("auto", "自动"), ("shared", "共用"), ("own", "逐通道")],
                        "自动按通道信噪比决定",
                    );
                    theme::check_row(ui, "排异按噪声归一", &mut self.params.rej_z, "按每帧噪声归一后排异");
                    theme::text_row(ui, "单帧份额上限", &mut self.params.max_share, "0.25 = 单帧最多 25% 权重");
                    theme::choice_row(
                        ui,
                        "彩机画布",
                        &mut self.params.cfa_grid,
                        &[("shared", "共用画布"), ("own", "逐通道画布")],
                        "彩机对齐后共用几何或逐通道独立",
                    );
                    theme::choice_row(
                        ui,
                        "彩机对齐",
                        &mut self.params.cfa_align,
                        &[("auto", "自动判断"), ("shared", "共用几何"), ("own", "逐通道独立")],
                        "自动判断通常最好",
                    );
                    theme::text_row(ui, "并行进程", &mut self.params.jobs, "0 = 自动（CPU 核数）");
                    theme::choice_row(
                        ui,
                        "真 CFA 采样",
                        &mut self.params.cfa_raw,
                        &[("auto", "自动"), ("on", "强制开"), ("off", "强制关（走插值）"), ("hybrid", "混合（G 真 CFA + R/B 插值）")],
                        "自动按素材类型选择",
                    );
                    theme::choice_row(
                        ui,
                        "排异尺度",
                        &mut self.params.rej_mode,
                        &[("winsor", "winsorized（推荐）"), ("mad", "中位绝对偏差（旧）"), ("fast", "平均绝对偏差（最快）"), ("esd", "广义 ESD（少帧/拖线）")],
                        "默认 winsorized",
                    );
                    theme::choice_row(
                        ui,
                        "液滴核",
                        &mut self.params.kernel,
                        &[("box", "方框（快）"), ("psfmatch", "PSF 匹配（更干净）")],
                        "drizzle 落点核",
                    );
                    theme::text_row(ui, "PSF 目标", &mut self.params.psf_target, "1..99，默认 50");
                    theme::check_row(ui, "满月帧补偿", &mut self.params.detail_snr, "细节区也按 1/σ² 加权（β=1）");
                    theme::choice_row(
                        ui,
                        "彩色平衡",
                        &mut self.params.rgb_balance,
                        &[("off", "不平（与 WBPP 一致）"), ("add", "加性平衡"), ("mul", "乘性平衡")],
                        "默认保持与 WBPP 一致",
                    );
                    theme::check_row(ui, "两遍加权", &mut self.params.two_pass, "先估权重再叠一遍（更慢）");
                    theme::text_row(ui, "包络窗", &mut self.params.env_win_mult, "默认 2.0；R 场包络窗口倍数");
                    theme::text_row(ui, "包络噪声项", &mut self.params.env_eps, "默认 16.0；R 场包络噪声项");
                    theme::text_row(ui, "包络形状幂", &mut self.params.env_p, "默认 1.0；R 场包络形状幂");
                    theme::text_row(ui, "R 带通窗宽", &mut self.params.r_win, "0 = 关；band 模式下有效");
                    theme::text_row(ui, "对比度阈值", &mut self.params.r_k, "ctn 模式的对比度阈值，默认 3.0");
                    theme::text_row(ui, "FWHM 搜索", &mut self.params.fwhm_search, "0 = 不搜索（默认，与 Python 一致）");
                    theme::text_row(ui, "星点生长 %", &mut self.params.star_grow_pct, "R 场包络星点生长百分比，默认 100");
                    theme::text_row(ui, "R 场下限", &mut self.params.r_floor, "0..0.95，默认 0");
                    theme::text_row(ui, "信噪比裁剪", &mut self.params.snr_clip, "S 权重限幅 K，默认 3；0 = 关");
                    theme::text_row(ui, "裁切中心", &mut self.params.center, "cy,cx 或 cy×cx；空 = 自动找目标");
                    theme::check_row(
                        ui,
                        "CFA 单遍 drizzle",
                        &mut self.params.cfa_drizzle,
                        "彩机一次遍历：按相位投 R/G/B 三平面，配准/权重/排异只算一遍（需 CFA 模式非 off）",
                    );
                    theme::text_row(ui, "CFA 单遍倍率", &mut self.params.cfa_drizzle_scale, "1..4，默认 2；pixfrac 固定 1");
                    theme::check_row(ui, "线性噪声", &mut self.params.ln, "按线性噪声模型归一");
                    theme::check_row(ui, "裁切匹配缩放", &mut self.params.match_scale, "用裁切参考文件匹配缩放");
                    theme::text_row(ui, "通道 pick", &mut self.params.pick, "H / O / S / R / G / B；留空自动选最大组");
                    theme::text_row(ui, "S 指数 B", &mut self.params.b, "S 权重指数，默认 2.0");
                    theme::text_row(ui, "排异 κ（高级）", &mut self.params.rej_k, "3.5σ，越大越保守");
                    theme::text_row(ui, "清晰度 A（高级）", &mut self.params.a, "与常用页同步");
                    theme::text_row(ui, "星点数（高级）", &mut self.params.n_star, "与常用页同步");
                    theme::text_row(
                        ui,
                        "边缘修复 halo",
                        &mut self.params.edge_halo,
                        "0/空 = 自动按终校位移推算；手填值不足会被自动抬高（上限 512，超了直接报错让你换参考）",
                    );
                    // 只读：上一次运行实际用了多少 halo（自动抬升后的真值）。
                    ui.horizontal(|ui| {
                        ui.add_sized([76.0, 24.0], Label::new("本次实际 halo"));
                        let txt = if self.last_halo == 0 {
                            "—（未跑 drizzle，或 halo=0 关闭）".to_string()
                        } else {
                            format!("{} px（自动抬升后的实际值）", self.last_halo)
                        };
                        ui.add_sized(
                            [(ui.available_width() - 8.0).max(120.0), 24.0],
                            Label::new(RichText::new(txt).color(if self.last_halo == 0 {
                                Color32::from_gray(140)
                            } else {
                                Color32::from_rgb(120, 200, 120)
                            })),
                        );
                    });
                    theme::text_row(
                        ui,
                        "覆盖率阈值",
                        &mut self.params.edge_cover,
                        "配合下一项：ncov 低于「阈值 × 中位」的外圈才算覆盖不足（默认 0.95）",
                    );
                    theme::check_row(
                        ui,
                        "覆盖率内缩（默认关）",
                        &mut self.params.edge_trim,
                        "按 ncov 裁掉覆盖不足的外圈——会改变输出尺寸，只在需要内圈成品时打开",
                    );
            }
        });
    }

    fn eval_page(&mut self, ui: &mut Ui) {
        let mut run = false;
        theme::card(ui, "叠加评价", |ui| {
            ui.horizontal(|ui| {
                ui.add_sized([76.0, 24.0], Label::new("成品 XISF"));
                let w = (ui.available_width() - 150.0).max(180.0);
                ui.add_sized([w, 24.0], theme::line_edit(&mut self.eval_path));
                if ui.button("浏览…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("XISF", &["xisf"]).pick_file() {
                        self.eval_path = p.display().to_string();
                    }
                }
                if ui.button("开始评价").clicked() {
                    run = true;
                }
            });
            theme::hint(ui, "自动寻找同名 _R_q4.npy / _neff_q4.npy / _weights.txt；评价只读，不修改成品。");
            if !self.eval_msg.is_empty() {
                ui.label(RichText::new(&self.eval_msg).size(11.0).color(theme::FG2));
            }
        });
        if run {
            self.load_eval();
        }
        let Some(r) = &self.eval_report else {
            theme::card(ui, "评价结果", |ui| {
                theme::hint(ui, "选择成品后点「开始评价」。");
            });
            return;
        };
        theme::card(ui, "图像指标", |ui| {
            egui::Grid::new("eval_main").num_columns(4).spacing([18.0, 6.0]).show(ui, |ui| {
                metric(ui, "尺寸", &format!("{}×{}", r.width, r.height));
                metric(ui, "星点数", &r.star_count.to_string());
                metric(ui, "天空背景", &format!("{:.5}", r.sky));
                metric(ui, "噪声 σ", &format!("{:.5}", r.sigma));
                ui.end_row();
                metric(ui, "FWHM 中位", &format!("{:.2} px", r.fwhm));
                metric(ui, "R 场", &r.r.as_ref().map(|s| format!("mean {:.2}", s.mean)).unwrap_or_else(|| "—".into()));
                metric(ui, "N_eff", &r.neff.as_ref().map(|s| format!("P50 {:.2}", s.p50)).unwrap_or_else(|| "—".into()));
                metric(ui, "权重表", if r.weights.is_some() { "已找到" } else { "无" });
                ui.end_row();
            });
        });
        theme::card(ui, "径向 FWHM", |ui| {
            for (label, v) in &r.rings {
                ui.horizontal(|ui| {
                    ui.add_sized([90.0, 20.0], Label::new(label));
                    let frac = if v.is_finite() { (v / 8.0).clamp(0.0, 1.0) } else { 0.0 };
                    ui.add(egui::ProgressBar::new(frac).desired_width(240.0).text(if v.is_finite() { format!("{v:.2} px") } else { "—".into() }));
                });
            }
        });
        theme::card(ui, "R 场统计", |ui| stat_ui(ui, r.r.as_ref()));
        theme::card(ui, "N_eff 统计", |ui| stat_ui(ui, r.neff.as_ref()));
        if let Some(w) = &r.weights {
            theme::card(ui, "权重表（尾部）", |ui| {
                egui::Frame::new().fill(theme::LOG_BG).inner_margin(Margin::same(8)).show(ui, |ui| {
                    ui.add(Label::new(RichText::new(w).monospace().size(11.0).color(theme::LOG_FG)).selectable(true));
                });
            });
        }
        if !r.aux_note.is_empty() {
            theme::hint(ui, &r.aux_note);
        }
    }

    fn maps_page(&mut self, ui: &mut Ui) {
        let mut load = false;
        let mut save = false;
        theme::card(ui, "权重场 / N_eff", |ui| {
            ui.horizontal(|ui| {
                ui.add_sized([76.0, 24.0], Label::new("成品 XISF"));
                let w = (ui.available_width() - 230.0).max(180.0);
                ui.add_sized([w, 24.0], theme::line_edit(&mut self.map_path));
                if ui.button("浏览…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("XISF", &["xisf"]).pick_file() {
                        self.map_path = p.display().to_string();
                    }
                }
                if ui.button("载入").clicked() {
                    load = true;
                }
                if ui.button("保存 PNG…").clicked() {
                    save = true;
                }
            });
            ui.checkbox(&mut self.map_log, "N_eff 对数色标");
            if !self.map_msg.is_empty() {
                theme::hint(ui, &self.map_msg);
            }
        });
        if load {
            self.load_maps(ui.ctx());
        }
        if save {
            self.save_map_png();
        }
        if !self.map_log {
            // texture already built with the current scale; no action
        }
        ui.columns(2, |cols| {
            map_panel(&mut cols[0], "R 场（锐度/权重）", self.tex_r.as_ref(), self.map_r.as_ref());
            map_panel(&mut cols[1], "N_eff（有效帧数）", self.tex_neff.as_ref(), self.map_neff.as_ref());
        });
        // 一行口径说明：N_eff 的定义不是「总帧数」，而是加权后的有效样本数。
        // 不加这句，用户看到 390 帧素材却只有 ~330 的 N_eff 会以为算错了。
        theme::hint(
            ui,
            "N_eff = (Σw)² / Σw²（每帧权重 w 的加权有效帧数）：权重越集中越低，结构区因为帧间锐度/权重差异会明显低于总帧数；\
             亮度 A=0 且不限单帧份额（max-share=0）时 N_eff ≈ 该像素被覆盖的帧数（≈ 总帧数）。",
        );
    }

    fn save_map_png(&mut self) {
        let (Some(r), Some(n)) = (&self.map_r, &self.map_neff) else {
            self.map_msg = "请先载入 R 场与 N_eff".into();
            return;
        };
        let path = rfd::FileDialog::new()
            .set_file_name("weights.png")
            .add_filter("PNG", &["png"])
            .save_file();
        let Some(path) = path else { return };
        // Side-by-side RGBA canvas, nearest-neighbour, 1:1 pixels.
        let (w, h) = (r.w + n.w + 8, r.h.max(n.h));
        let mut rgba = vec![255u8; w * h * 4];
        blit_map(&mut rgba, w, r, 0, 0, false);
        blit_map(&mut rgba, w, n, r.w + 8, 0, self.map_log);
        match image::save_buffer(&path, &rgba, w as u32, h as u32, image::ColorType::Rgba8) {
            Ok(()) => {
                self.map_msg = format!("已保存：{}", path.display());
                let msg = format!("[界面] 已保存权重场 PNG：{}", path.display());
                self.push(msg, LogKind::Dim);
            }
            Err(e) => self.map_msg = format!("保存失败：{e}"),
        }
    }

    fn windows(&mut self, ctx: &egui::Context) {
        if self.license_open {
            ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("license_dim"),
            ))
            .rect_filled(ctx.screen_rect(), egui::CornerRadius::ZERO, Color32::from_black_alpha(60));
            let mut open = self.license_open;
            egui::Window::new("关于本软件的方法来源")
                .collapsible(false)
                .resizable(false)
                .default_width(600.0)
                .min_width(560.0)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.set_min_width(520.0);
                    ui.label(RichText::new("DWT · Drizzle").size(20.0).strong().color(theme::NAVY));
                    ui.label(
                        RichText::new("使用前请先阅读下面的方法来源与版权说明")
                            .size(11.0)
                            .color(theme::FG2),
                    );
                    ui.add_space(8.0);
                    egui::ScrollArea::vertical().max_height(330.0).max_width(560.0).show(ui, |ui| {
                        ui.add(Label::new(RichText::new(license::LICENSE_TEXT).size(13.0).color(theme::FG)).wrap());
                    });
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui.button("打开原文链接").clicked() {
                            theme::open_url(license::URL);
                        }
                        if ui.button("我知道了").clicked() {
                            open = false;
                        }
                    });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                open = false;
            }
            self.license_open = open;
        }

        if self.about_open {
            let mut open = self.about_open;
            egui::Window::new("关于")
                .collapsible(false)
                .resizable(true)
                .default_width(560.0)
                .show(ctx, |ui| {
                    ui.label(RichText::new(format!("DWT · Drizzle {}", license::VERSION)).strong().size(16.0));
                    ui.add_space(6.0);
                    egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                        ui.add(Label::new(RichText::new(license::LICENSE_TEXT).size(12.0)).wrap());
                    });
                    if ui.button("关闭").clicked() {
                        open = false;
                    }
                });
            self.about_open = open;
        }

        if self.help_open {
            let mut open = self.help_open;
            egui::Window::new("使用说明")
                .collapsible(false)
                .resizable(true)
                .default_width(700.0)
                .default_height(560.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.add(Label::new(RichText::new(license::HELP_TEXT).size(13.0)).wrap());
                    });
                    if ui.button("关闭").clicked() {
                        open = false;
                    }
                });
            self.help_open = open;
        }

        if self.monitor_open {
            let mut open = self.monitor_open;
            let mut stop = false;
            // 位置很关键：2.7.141-D 里这个窗口按「居中」摊在窗口正中，正好压在
            // 常用页的「素材与输出」卡片上（扫描通道/全选/全不选/打开输出目录 那一行），
            // 命令跑完后它也不关——用户再点「扫描通道」时点击落在窗口上，界面上
            // 一点反应都没有，看起来非重开软件不可（见 H:/Temp/issue2-before）。
            // 现在固定从右下角起（在底部状态栏上方），不再遮住那排按钮。
            egui::Window::new("运行监控")
                .collapsible(false)
                .resizable(true)
                .default_pos(egui::Align2::RIGHT_BOTTOM.pos_in_rect(&ctx.screen_rect()) - egui::vec2(576.0, 420.0))
                .default_width(560.0)
                .default_height(400.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("状态：{}", self.state)).strong().color(theme::state_color(&self.state)));
                        ui.add_space(20.0);
                        let stage = self.progress.as_ref().map(|p| p.stage.as_str()).unwrap_or("—");
                        ui.label(format!("阶段：{stage}"));
                        ui.add_space(20.0);
                        ui.label(format!("用时 {}", fmt_elapsed(self.run_started.map(|t| t.elapsed()).unwrap_or(self.elapsed))));
                    });
                    let frac = self.progress.as_ref().map(|p| p.fraction()).unwrap_or(0.0);
                    ui.add(egui::ProgressBar::new(frac).show_percentage());
                    ui.separator();
                    ui.label(RichText::new("最近日志").strong());
                    egui::Frame::new().fill(theme::LOG_BG).inner_margin(Margin::same(8)).show(ui, |ui| {
                        egui::ScrollArea::vertical().stick_to_bottom(true).max_height(260.0).show(ui, |ui| {
                            for line in self.log.iter().rev().take(80).rev() {
                                ui.add(Label::new(RichText::new(&line.text).font(FontId::monospace(11.0)).color(line.color())).wrap());
                            }
                        });
                    });
                    ui.horizontal(|ui| {
                        if ui.add_enabled(self.state == "运行中", theme::danger_button("停止")).clicked() {
                            stop = true;
                        }
                        if ui.button("关闭").clicked() {
                            open = false;
                        }
                    });
                });
            if stop {
                self.stop_run();
            }
            self.monitor_open = open;
        }
    }

    /// 自证模式的一帧：收图 → 换页 → 请求下一张。
    fn dump_tick(&mut self, ctx: &egui::Context) {
        let Some(mut d) = self.dump.take() else {
            return;
        };
        let _ = std::fs::create_dir_all(&d.dir);

        // 1) 收上一帧请求的截图（eframe 在 paint 之后 read_pixels，下一帧作为事件送进来）
        let shot = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(img) = shot {
            if d.requested {
                let name = DUMP_NAMES[d.index].to_string();
                let path = d.dir.join(&name);
                let [w, h] = img.size;
                let raw: &[u8] = img.as_raw();
                let bytes = raw.len() as u64;
                if let Err(e) =
                    image::save_buffer(&path, raw, w as u32, h as u32, image::ExtendedColorType::Rgba8)
                {
                    self.dump_fail(&d, format!("写 {} 失败：{e}", path.display()));
                    return;
                }
                // 顺手自检：整幅图是否纯色（纯色说明没渲染出东西）
                let uniform = img.pixels.windows(2).all(|p| p[0] == p[1]);
                self.log.push(LogLine {
                    text: format!(
                        "[dump] {name}  {w}x{h}  {bytes} B{}",
                        if uniform { "  ← 纯色！" } else { "" }
                    ),
                    kind: if uniform { LogKind::Err } else { LogKind::Ok },
                });
                d.written.push((name, [w, h], bytes));
                d.index += 1;
                d.frames_on_page = 0;
                d.requested = false;
            }
        }

        // 2) 五张都拿到 → 写报告，退出 0
        if d.index >= DUMP_NAMES.len() {
            dump_write_report(&d);
            std::process::exit(0);
        }

        // 3) 换页（最后一页把「关于」弹窗叠上去）
        self.tab = d.tab();
        self.about_open = d.index == 4;
        self.license_open = false;

        // 4) 页面稳定若干帧后再请求截图
        if !d.requested && d.frames_on_page >= DUMP_SETTLE_FRAMES {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            d.requested = true;
        }
        d.frames_on_page = d.frames_on_page.saturating_add(1);

        if d.started.elapsed() > DUMP_DEADLINE {
            self.dump_fail(&d, format!("超时（{:.1}s）", d.started.elapsed().as_secs_f32()));
            return;
        }

        ctx.request_repaint();
        self.dump = Some(d);
    }

    fn dump_fail(&mut self, d: &DumpPages, why: String) {
        self.log.push(LogLine { text: format!("[dump] 失败：{why}"), kind: LogKind::Err });
        dump_write_report(d);
        std::process::exit(3);
    }
}

/// `DWT_SELFTEST` 自检状态机：不靠人点，自己把三个问题各走一遍（见 [`SelfTest`]）。
///
/// 为什么需要它：问题 2（「跑完一次叠加后点扫描通道没反应」）和问题 1（「日志
/// 滚不到底」）都只在**真实交互序列**里出现，`--dump-pages` 只截静态页，量不出
/// 状态机是否复位、也量不出滚动范围。这里直接驱动 `start_run` / `scan_channels`
/// 并读 `ScrollArea` 的 `offset / max_offset`，把数字写进报告。
fn selftest_tick(app: &mut DrizzleApp, ctx: &egui::Context) {
    // 先把上一帧请求的截图落盘（`Event::Screenshot` 是异步回来的）。
    if let Some(path) = app.shot_after.clone() {
        let shot = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(img) = shot {
            let (w, h) = (img.width() as u32, img.height() as u32);
            let ok = image::save_buffer(&path, img.as_raw(), w, h, image::ColorType::Rgba8).is_ok();
            let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            if let Some(s) = app.selftest.as_mut() {
                s.lines.push(format!("截图 {name} {w}x{h} wrote={ok}"));
                s.shots.push(name);
            }
            app.shot_after = None;
        }
    }

    let (step, wait) = match &app.selftest {
        Some(s) => (s.step, s.wait),
        None => return,
    };
    if wait > 0 {
        if let Some(s) = app.selftest.as_mut() {
            s.wait = wait - 1;
        }
        ctx.request_repaint();
        return;
    }

    match step {
        // 0：注入 600 行日志（远大于视口能显示的 15 行），并要求跟随到底。
        0 => {
            app.log.clear();
            app.log_dropped = 0;
            for i in 0..SELFTEST_LINES {
                app.log.push(LogLine {
                    text: format!("[自检] 第 {i:03} 行：0123456789 abcdefghijklmnopqrstuvwxyz 用于验证滚动"),
                    kind: LogKind::Normal,
                });
            }
            app.log_follow = true;
            app.push("[自检] 已注入 600 行日志。", LogKind::Ok);
            app.ns_step(1, 4);
        }
        // 1：跟随态基线（offset 应贴在底部）。
        1 => {
            let (off, max, h, n) = app.log_metrics;
            app.ns_push(format!(
                "日志跟随态：行 {n}，视口高 {h:.1}，max_offset {max:.1}，offset {off:.1}（贴底={}）",
                (max - off).abs() <= 4.0
            ));
            app.ns_step(2, 1);
        }
        // 2：窗口加高到 1400（940 高时日志卡在折叠线以下，截不到）+ 强制滚到顶。
        2 => {
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(1180.0, 1400.0)));
            app.force_log_offset = Some(0.0);
            app.ns_step(3, 4);
        }
        // 3：量顶部 offset（此时 force 仍为 0，画面就停在顶部）。
        3 => {
            let (off, max, h, n) = app.log_metrics;
            app.ns_push(format!(
                "滚到顶：行 {n}，视口高 {h:.1}，max_offset {max:.1}，offset {off:.1}（可滚动={}，到顶={}）",
                max > 1.0,
                off <= 4.0
            ));
            app.ns_step(4, 1);
        }
        // 4：截图（这一帧不改任何状态，拍到的就是顶部）。
        4 => {
            app.selftest_shot(ctx, "selftest_01_log_top.png");
            app.ns_step(5, 3);
        }
        // 5：强制滚到底（先给一个超大的 offset，由 ScrollArea 自己夹到 max）。
        5 => {
            app.force_log_offset = Some(1e9);
            app.ns_step(6, 2);
        }
        // 6：量到底后的 max_offset，再把它精确写回去（`1e9` 那一帧的行区间会算到
        // 内容之外，什么都不画，所以截图必须用夹过之后的确切值）。
        6 => {
            let (off, max, h, n) = app.log_metrics;
            let bottom = (max - off).abs() <= 4.0;
            app.ns_push(format!(
                "滚到底：行 {n}，视口高 {h:.1}，max_offset {max:.1}，offset {off:.1}（到底={bottom}）"
            ));
            app.force_log_offset = Some(max);
            app.ns_step(7, 2);
        }
        // 7：截底部。
        7 => {
            app.selftest_shot(ctx, "selftest_02_log_bottom.png");
            app.ns_step(8, 3);
        }
        // 8：恢复窗口尺寸与跟随，开跑一次小叠加（输出改到自检目录，绝不碰用户产物）。
        8 => {
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(1180.0, 940.0)));
            app.force_log_offset = None;
            app.log_follow = true;
            let dir = app.selftest.as_ref().map(|s| s.dir.clone()).unwrap();
            app.params.out = dir.join("out").to_string_lossy().to_string();
            app.params.tag = "selftest".into();
            // 8 帧：参考域终校要求「有效 FWHM 帧 ≥ 4」，3 帧会被判失败。
            // `DWT_SELFTEST_LIMIT=0` ⇒ 全栈（问题 3 的量化验证就跑这个）。
            app.params.limit = std::env::var("DWT_SELFTEST_LIMIT").unwrap_or_else(|_| "8".into());
            // 先扫一次，再把选中收敛到 O 通道（否则按名字排序会落到 B 通道，
            // 触发「输出网格来自 O 通道、本次叠加 B」的通道串用警告）。
            app.scan_channels();
            app.selected.clear();
            app.selected.insert("O".to_string());
            app.push("[自检] 开始小叠加（输出 = 自检目录/out）。", LogKind::Ok);
            app.start_run(ctx);
            app.ns_step(9, 2);
        }
        // 9：等叠加结束（状态机必须回到「完成 / 失败 / 已停止」）。
        9 => {
            if app.state == "运行中" {
                ctx.request_repaint_after(Duration::from_millis(120));
                return;
            }
            let st = app.state.clone();
            app.ns_push(format!(
                "叠加结束：状态「{st}」；rx={}，cancel={}（都应为 false）",
                app.rx.is_some(),
                app.cancel.is_some()
            ));
            app.ns_step(10, 2);
        }
        // 10：紧接着连扫两次通道 —— 这就是用户报的「再点扫描通道没反应」。
        10 => {
            let before = (app.channels.len(), app.selected.len());
            app.selftest_scan_before = Some(before);
            app.push("[自检] 第 1 次扫描通道（叠加刚结束，不重启）。", LogKind::Ok);
            app.scan_channels();
            let first = (app.channels.len(), app.selected.len());
            app.ns_push(format!("扫描 #1：扫描前 {:?} → 通道 {} / 选中 {}", before, first.0, first.1));
            app.ns_step(11, 1);
        }
        // 11：再扫一次，证明不是「只能扫一次」。
        11 => {
            app.push("[自检] 第 2 次扫描通道（再次点同一按钮）。", LogKind::Ok);
            app.scan_channels();
            let second = (app.channels.len(), app.selected.len());
            let n_scan = app
                .log
                .iter()
                .filter(|l| l.text.starts_with("[扫描] 重新扫描："))
                .count();
            let (off, max, _, _) = app.log_metrics;
            app.ns_push(format!("扫描 #2：通道 {} / 选中 {}", second.0, second.1));
            app.ns_push(format!("日志里「[扫描] 重新扫描：」共 {n_scan} 行（应为 2）"));
            app.ns_push(format!("扫描徽标：{}", app.scan_info));
            app.ns_push(format!("扫描后日志：行 {}，max_offset {max:.1}，offset {off:.1}", app.log.len()));
            app.ns_step(12, 2);
        }
        // 12：截一张扫描后的常用页。
        12 => {
            app.selftest_shot(ctx, "selftest_03_after_scan.png");
            app.ns_step(13, 3);
        }
        // 13：模拟「刚跑完一次叠加」的界面状态：运行监控窗自己弹开（start_run
        // 里 `monitor_open = true`）。用它来说明为什么用户会觉得「点扫描通道没反应」。
        13 => {
            app.monitor_open = true;
            app.ns_step(14, 5);
        }
        // 14：量「扫描通道」按钮的中心点被哪一层接住。`Order::Background` 才是
        // 常用页本身，其它层（窗口）在它上面 ⇒ 真实点击落到窗口上，扫描不触发。
        14 => {
            let msg = match app.scan_btn_rect {
                Some(r) => {
                    let c = r.center();
                    let layer = ctx.layer_id_at(c);
                    let dbg = format!("{layer:?}");
                    format!(
                        "监控窗开着：按钮中心 ({:.0},{:.0}) 顶层 = {dbg} → 点得到={}",
                        c.x,
                        c.y,
                        dbg.contains("Background")
                    )
                }
                None => "监控窗开着：没记录到按钮矩形".to_string(),
            };
            app.ns_push(msg);
            app.ns_step(15, 1);
        }
        // 15：拍一张「监控窗开着」的画面，证明它已经挪到右下角、不压按钮。
        15 => {
            app.selftest_shot(ctx, "selftest_04_monitor_open.png");
            app.ns_step(16, 2);
        }
        // 16：关掉监控窗。
        16 => {
            app.monitor_open = false;
            app.ns_step(17, 5);
        }
        // 17：同样的量法，这次点得到。
        17 => {
            let msg = match app.scan_btn_rect {
                Some(r) => {
                    let c = r.center();
                    let dbg = format!("{:?}", ctx.layer_id_at(c));
                    format!(
                        "监控窗关着：按钮中心 ({:.0},{:.0}) 顶层 = {dbg} → 点得到={}",
                        c.x,
                        c.y,
                        dbg.contains("Background")
                    )
                }
                None => "监控窗关着：没记录到按钮矩形".to_string(),
            };
            app.ns_push(msg);
            app.ns_step(18, 2);
        }
        // 18：写报告并退出。
        _ => {
            if let Some(s) = app.selftest.as_ref() {
                let p = s.write_report();
                eprintln!("self-test report: {}", p.display());
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

fn dump_write_report(d: &DumpPages) {
    let mut s = String::from("DWT · Drizzle 自证截图\n");
    for (name, [w, h], bytes) in &d.written {
        s.push_str(&format!("{name}\t{w}x{h}\t{bytes} B\n"));
    }
    s.push_str(&format!("elapsed\t{:.2} s\n", d.started.elapsed().as_secs_f32()));
    let _ = std::fs::write(d.dir.join("_dump_report.txt"), s);
}

/// 自检需要的最小记账接口（只给 `selftest_tick` 用）。
impl DrizzleApp {
    /// 推进自检步骤并设置等待帧数。
    fn ns_step(&mut self, step: u8, wait: u32) {
        if let Some(s) = self.selftest.as_mut() {
            s.step = step;
            s.wait = wait;
        }
    }

    /// 往自检报告里追加一行（同时回显到日志，便于人肉看）。
    fn ns_push(&mut self, msg: String) {
        if let Some(s) = self.selftest.as_mut() {
            s.lines.push(msg.clone());
        }
        self.push(format!("[自检] {msg}"), LogKind::Dim);
    }

    /// 请求一帧截图，下一帧收到 `Event::Screenshot` 后写到自检目录。
    fn selftest_shot(&mut self, ctx: &egui::Context, name: &str) {
        let dir = match &self.selftest {
            Some(s) => s.dir.clone(),
            None => return,
        };
        self.shot_after = Some(dir.join(name));
        if let Some(s) = self.selftest.as_mut() {
            s.lines.push(format!("请求截图 {name}"));
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
    }
}

impl eframe::App for DrizzleApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.frames += 1;
        if self.dump.is_some() {
            // 自证模式：自己切页、自己截图，不走人的点击
            self.dump_tick(ctx);
        }
        if self.selftest.is_some() {
            // 自检模式：自己扫通道、跑叠加、量滚动范围（见 `selftest_tick`）
            selftest_tick(self, ctx);
        }
        self.poll_job(ctx);
        if self.state == "运行中" {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        if let Some(t) = self.run_started {
            self.elapsed = t.elapsed();
        }
        if self.state == "运行中" && !self.stop_requested {
            if let Some(limit) = self.stop_after {
                if self.run_started.map(|t| t.elapsed() >= limit).unwrap_or(false) {
                    self.stop_run();
                }
            }
        }
        if self.auto_start && !self.started_once && self.frames >= 3 {
            self.auto_start = false;
            self.start_run(ctx);
        }
        if let Some(at) = self.exit_at {
            if Instant::now() >= at {
                self.exit_at = None;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
        }
        if self.tab == Tab::Maps
            && !self.map_auto_loaded
            && !self.map_path.is_empty()
            && Path::new(&self.map_path).exists()
        {
            self.map_auto_loaded = true;
            self.load_maps(ctx);
        }
        self.header(ctx);
        self.tabs(ctx);
        self.bottom_bar(ctx);
        self.central(ctx);
        self.windows(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(c) = &self.cancel {
            c.store(true, Ordering::Relaxed);
        }
        self.close_log_file();
    }
}

fn metric(ui: &mut Ui, label: &str, value: &str) {
    ui.vertical(|ui| {
        ui.set_min_width(150.0);
        ui.label(RichText::new(label).size(11.0).color(theme::FG2));
        ui.label(RichText::new(value).size(16.0).strong().color(theme::FG));
    });
}

fn stat_ui(ui: &mut Ui, s: Option<&StatBlock>) {
    let Some(s) = s else {
        theme::hint(ui, "没有对应的 .npy（R 场 / N_eff）");
        return;
    };
    egui::Grid::new("stat_grid").num_columns(6).spacing([18.0, 6.0]).show(ui, |ui| {
        for (i, (k, v)) in [
            ("像素数", format!("{}", s.count)),
            ("最小 / 最大", format!("{:.3} / {:.3}", s.min, s.max)),
            ("均值", format!("{:.3}", s.mean)),
            ("P10", format!("{:.3}", s.p10)),
            ("P50", format!("{:.3}", s.p50)),
            ("P90", format!("{:.3}", s.p90)),
            ("零值比例", format!("{:.1}%", s.zero_frac * 100.0)),
            ("> 50", format!("{:.2}%", s.gt50 * 100.0)),
            ("< 10", format!("{:.2}%", s.lt10 * 100.0)),
        ]
        .into_iter()
        .enumerate()
        {
            ui.label(RichText::new(k).size(11.0).color(theme::FG2));
            ui.label(RichText::new(v).strong());
            if i % 3 == 2 {
                ui.end_row();
            }
        }
    });
}

fn map_panel(
    ui: &mut Ui,
    title: &str,
    tex: Option<&TextureHandle>,
    map: Option<&NpyMap>,
) {
    egui::Frame::new()
        .fill(theme::CARD)
        .stroke(Stroke::new(1.0_f32, theme::BORDER))
        .corner_radius(egui::CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.label(RichText::new(title).strong().color(theme::FG));
            ui.add_space(4.0);
            if let (Some(t), Some(m)) = (tex, map) {
                let avail = ui.available_width();
                let h = (avail * m.h as f32 / m.w.max(1) as f32).min(380.0);
                let resp = ui.add(
                    egui::Image::new((t.id(), t.size_vec2()))
                        .fit_to_exact_size(Vec2::new(avail, h)),
                );
                if let Some(pos) = resp.hover_pos() {
                    let fx = ((pos.x - resp.rect.left()) / resp.rect.width()).clamp(0.0, 0.999);
                    let fy = ((pos.y - resp.rect.top()) / resp.rect.height()).clamp(0.0, 0.999);
                    let x = (fx * m.w as f32) as usize;
                    let y = (fy * m.h as f32) as usize;
                    let v = m.data[y.min(m.h - 1) * m.w + x.min(m.w - 1)];
                    ui.label(
                        RichText::new(format!("x={x} y={y}  value={v:.3}"))
                            .size(11.0)
                            .color(theme::FG2),
                    );
                } else {
                    ui.label(
                        RichText::new(format!("{}×{}  P50 {:.3}", m.w, m.h, m.stat().p50))
                            .size(11.0)
                            .color(theme::FG2),
                    );
                }
            } else {
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 180.0), Sense::hover());
                theme::hint(ui, "载入成品后显示伪彩色图");
            }
        });
}

fn build_texture(ctx: &egui::Context, map: &NpyMap, log: bool, name: &str) -> TextureHandle {
    let mut vals: Vec<f32> = map.data.iter().copied().filter(|v| v.is_finite()).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let lo = if vals.is_empty() { 0.0 } else { vals[(vals.len() as f32 * 0.02) as usize] };
    let hi = if vals.is_empty() { 1.0 } else { vals[(vals.len() as f32 * 0.98) as usize].max(lo + 1e-6) };
    let mut img = ColorImage::new([map.w, map.h], Color32::BLACK);
    for y in 0..map.h {
        for x in 0..map.w {
            let v = map.data[y * map.w + x];
            let t = if v.is_finite() {
                let mut t = (v - lo) / (hi - lo);
                if log {
                    t = (1.0 + t.max(0.0) * 9.0).ln() / 10.0_f32.ln();
                }
                t.clamp(0.0, 1.0)
            } else {
                0.0
            };
            img[(x, y)] = viridis(t);
        }
    }
    ctx.load_texture(name, img, TextureOptions::LINEAR)
}

fn blit_map(rgba: &mut [u8], stride_w: usize, map: &NpyMap, ox: usize, oy: usize, log: bool) {
    let mut vals: Vec<f32> = map.data.iter().copied().filter(|v| v.is_finite()).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let lo = vals.first().copied().unwrap_or(0.0);
    let hi = vals.last().copied().unwrap_or(1.0).max(lo + 1e-6);
    for y in 0..map.h {
        for x in 0..map.w {
            let v = map.data[y * map.w + x];
            let mut t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
            if log {
                t = (1.0 + t * 9.0).ln() / 10.0_f32.ln();
            }
            let c = viridis(t);
            let p = ((oy + y) * stride_w + ox + x) * 4;
            rgba[p] = c.r();
            rgba[p + 1] = c.g();
            rgba[p + 2] = c.b();
            rgba[p + 3] = 255;
        }
    }
}

fn viridis(t: f32) -> Color32 {
    // Small polynomial approximation of the viridis ramp.
    let t = t.clamp(0.0, 1.0);
    let r = (0.28 + 0.72 * t - 0.45 * t * t).clamp(0.0, 1.0);
    let g = (0.05 + 0.93 * t - 0.22 * t * t).clamp(0.0, 1.0);
    let b = (0.33 + 0.55 * (1.0 - t) - 0.45 * (1.0 - t).powi(2)).clamp(0.0, 1.0);
    Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

fn fmt_elapsed(d: Duration) -> String {
    let s = d.as_secs();
    format!("{:02}:{:02}", s / 60, s % 60)
}

fn collect_xisf(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        let lower = p.to_string_lossy().to_ascii_lowercase();
        let skip = ["flat", "dark", "bias", "registered", "registration", "aligned"]
            .iter()
            .any(|s| lower.split(['/', '\\']).any(|seg| seg.contains(s)));
        if p.is_dir() {
            if !skip {
                collect_xisf(&p, out)?;
            }
        } else if !skip
            && p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("xisf"))
        {
            out.push(p);
        }
    }
    Ok(())
}

/// 找 WBPP 的参考 master：`masterLight*_drizzle_*.xisf`（大小写不敏感）。
///
/// 看这几个目录（都不递归）：输出目录 → 素材目录 → 素材目录的 `master/` 子目录 →
/// 素材目录的上级。命中多份时优先 `_drizzle_2x`，其次最新的那份。
///
/// 存在的意义：这份 master 就是用户想对齐的栅格。填它的路径比填一个手抄的
/// `宽×高` 更不容易错（宽高、朝向、原点全都跟着文件走）。
fn find_drizzle_master(root: &Path, out: &str) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let out = out.trim();
    if !out.is_empty() {
        dirs.push(PathBuf::from(out));
    }
    dirs.push(root.to_path_buf());
    dirs.push(root.join("master"));
    if let Some(up) = root.parent() {
        dirs.push(up.to_path_buf());
        dirs.push(up.join("master"));
    }
    dirs.dedup();

    let mut hits: Vec<(u8, std::time::SystemTime, PathBuf)> = Vec::new();
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            let is_ref = name.starts_with("masterlight")
                && name.contains("_drizzle_")
                && name.ends_with(".xisf");
            if !is_ref {
                continue;
            }
            let rank = if name.contains("_drizzle_2x") { 1 } else { 0 };
            let mtime = e
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if hits.iter().any(|(_, _, q)| q == &p) {
                continue;
            }
            hits.push((rank, mtime, p));
        }
        if !hits.is_empty() {
            break;
        }
    }
    hits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    hits.into_iter().next().map(|(_, _, p)| p)
}

fn filter_of(path: &Path) -> Option<String> {
    let s = path.to_string_lossy();
    let up = s.to_ascii_uppercase();
    if let Some(i) = up.find("FILTER-") {
        let rest = &s[i + 7..];
        let end = rest.find(['_', '\\', '/', '.']).unwrap_or(rest.len());
        let v = rest[..end].trim_matches(['\'', '"', ' ']);
        if !v.is_empty() {
            return Some(v.to_string());
        }
    }
    let stem = path.file_stem()?.to_string_lossy();
    stem.split('_')
        .nth(2)
        .filter(|v| v.len() == 1 && v.chars().all(|c| c.is_ascii_alphabetic()))
        .map(|v| v.to_ascii_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 下拉必须恰好是后端实现了的两种（`CFA_DEBAYER_CHOICES` 锁死）：
    /// 少一个就是把功能藏起来，多一个就是给用户一个后端会静默回落的假选项
    /// （`superpixel` 2.7.132-D 已删）。
    #[test]
    fn debayer_choices_match_backend_modes() {
        let vals: Vec<&str> = CFA_DEBAYER_CHOICES.iter().map(|(v, _)| *v).collect();
        assert_eq!(vals, ["bilinear", "vng"]);
        assert!(!vals.iter().any(|v| *v == "superpixel"), "superpixel 已移除");
        // 默认值必须仍是列表里的第一个，否则老配置读进来会显示成空白。
        assert_eq!(Params::default().cfa_debayer, vals[0]);
        assert!(CFA_DEBAYER_CHOICES.iter().any(|(v, label)| *v == "vng" && label.contains("VNG")));
        // 空标签会让 choice_row 画出一个看不见的按钮。
        assert!(CFA_DEBAYER_CHOICES.iter().all(|(_, label)| !label.trim().is_empty()));
    }
}
