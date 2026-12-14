#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod ai_cull;
mod app;
mod auto;
mod cli;
mod brain;
mod collections;
mod cull;
mod develop;
mod editmodel;
mod edits;
mod export;
mod faces;
mod formats;
mod imgbuf;
mod jobs;
mod library;
mod looks;
mod manage;
mod masks;
mod meta;
mod ml;
mod people;
mod pipeline;
mod presets;
mod process;
mod profiles;
mod sidecar;
mod training;
mod userdata;
mod view;
mod xmp;

fn icon() -> egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/stillscraft.png")).map(|i| i.into_rgba8());
    match img {
        Ok(i) => egui::IconData { width: i.width(), height: i.height(), rgba: i.into_raw() },
        Err(_) => egui::IconData::default(),
    }
}

/// Where a crash report goes: ~/.cache/stillscraft/crash.log (Windows: %LOCALAPPDATA%).
pub fn crash_log_path() -> std::path::PathBuf {
    dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("crash.log")
}

/// Write every panic (from any thread) with a backtrace to the crash log, so a crash can be fixed.
fn install_panic_hook() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let bt = std::backtrace::Backtrace::force_capture();
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        let report = format!(
            "---- {} Stillscraft {} on {} ----\nthread '{thread}': {info}\n{bt}\n",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS
        );
        let path = crash_log_path();
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            use std::io::Write;
            let _ = f.write_all(report.as_bytes());
        }
        default(info);
    }));
}

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    install_panic_hook();
    let args: Vec<String> = std::env::args().collect();
    if let Some(code) = cli::run(&args) {
        sidecar::flush();
        std::process::exit(code);
    }
    let _ = rustls::crypto::ring::default_provider().install_default();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Stillscraft")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([900.0, 600.0])
            .with_drag_and_drop(true)
            .with_icon(icon()),
        ..Default::default()
    };
    let r = eframe::run_native("Stillscraft", options, Box::new(|cc| Ok(Box::new(app::StillscraftApp::new(cc)))));
    // ratings and flags are saved in the background: finish writing them before leaving
    sidecar::flush();
    r
}
