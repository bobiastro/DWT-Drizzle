#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod config;
mod license;
mod theme;

/// 打包自检：`dwt-drizzle.exe --version`。
///
/// 发布版是 `windows_subsystem = "windows"`，进程自己没有控制台：从 cmd /
/// PowerShell 启动时继承父进程的 stdout，`println!` 照样能落到终端；从资源
/// 管理器启动就没有终端可写，所以再顺手写一份到 `%TEMP%`，自检不依赖终端。
fn print_version_and_exit() -> ! {
    let line = format!("DWT · Drizzle {}", license::VERSION);
    println!("{line}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let p = std::env::temp_dir().join("dwt-drizzle-version.txt");
    let _ = std::fs::write(&p, format!("{line}\n"));
    std::process::exit(0);
}

fn main() -> eframe::Result<()> {
    // 自证模式：dwt-drizzle.exe --dump-pages <目录>
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| matches!(a.as_str(), "--version" | "-V" | "-v")) {
        print_version_and_exit();
    }
    match app::parse_dump_pages(&args) {
        Ok(Some(dir)) => app::set_dump_dir(dir),
        Ok(None) => {}
        Err(e) => {
            eprintln!("参数错误：{e}");
            eprintln!("用法：dwt-drizzle.exe [--dump-pages <目录>]");
            std::process::exit(2);
        }
    }
    // 自检模式：`DWT_SELFTEST=<目录> dwt-drizzle.exe`
    //
    // 不靠人点，自己灌 600 行日志量「滚不滚得到底」、跑一次 3 帧叠加后连扫两次
    // 通道证明状态机复位，结果写 `<目录>/_selftest_report.txt`。窗口按普通运行
    // 尺寸（1180×940）开，因为用户报的正是这个尺寸下不好用。
    if let Ok(dir) = std::env::var("DWT_SELFTEST") {
        if !dir.trim().is_empty() {
            app::set_selftest_dir(std::path::PathBuf::from(dir));
        }
    }
    let title = format!("DWT · Drizzle {}", license::VERSION);
    // 自证模式把窗口加高：常用页现在有 5 张卡片，940pt 会把 Drizzle 压到
    // 折叠线以下，截图就「看不见」它了。普通运行仍是 1180×940。
    let inner = if app::dump_mode() { [1180.0, 1280.0] } else { [1180.0, 940.0] };
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title(title.clone())
            .with_inner_size(inner)
            .with_min_inner_size([1000.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        &title,
        options,
        Box::new(|cc| Ok(Box::new(app::DrizzleApp::new(cc)))),
    )
}
