#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod ai_cull;
mod app;
mod auto;
mod collections;
mod cull;
mod develop;
mod edits;
mod export;
mod faces;
mod formats;
mod imgbuf;
mod jobs;
mod library;
mod looks;
mod masks;
mod meta;
mod ml;
mod people;
mod pipeline;
mod presets;
mod process;
mod sidecar;
mod view;
mod xmp;

fn icon() -> egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/stillscraft.png")).map(|i| i.into_rgba8());
    match img {
        Ok(i) => egui::IconData { width: i.width(), height: i.height(), rgba: i.into_raw() },
        Err(_) => egui::IconData::default(),
    }
}

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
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
    eframe::run_native("Stillscraft", options, Box::new(|cc| Ok(Box::new(app::StillscraftApp::new(cc)))))
}
