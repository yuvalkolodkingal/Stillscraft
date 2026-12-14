//! The Develop view: sliders, crop, masks, before/after, with rendering on a background thread.
//!
//! The photo is decoded once at full resolution; sliders render a ≤2048 px working copy so they
//! respond immediately, and a full-resolution render replaces it when you zoom in. Edits are
//! saved to the sidecar half a second after the last change.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, unbounded};
use egui::{Color32, ColorImage, Key, Modifiers, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, Ui, Vec2, pos2, vec2};

use crate::edits::Edits;
use crate::imgbuf::{Plane, RgbF};
use crate::library::Entry;
use crate::masks::{Combine, MaskLayer, MaskPart, Shape, Stroke as BrushStroke};
use crate::pipeline::{self, AiMasks};
use crate::view::{Zoom, fit_rect, paint_image, to_norm, to_screen};

const WORK_EDGE: usize = 2048;

#[derive(Clone)]
struct Req {
    generation: u64,
    edits: Edits,
    full: bool,
    overlay: Option<usize>,
    before: bool,
}

enum Out {
    Loaded { w: usize, h: usize, is_raw: bool, small: Arc<RgbF> },
    Image { generation: u64, img: ColorImage, hist: [[u32; 256]; 3], full: bool, before: bool, size: (usize, usize) },
    Status(String),
    Error(String),
}

/// Geometry and AI masks are cached per geometry so moving a slider never redoes them.
struct WorkerCache {
    key: String,
    geo: Option<Arc<RgbF>>,
    ai: AiMasks,
    ai_subject_done: bool,
    ai_sky_done: bool,
    stage: pipeline::StageCache,
}

fn geo_key(e: &Edits, full: bool) -> String {
    format!("{}|{}|{:?}|{full}", e.turns, e.angle, e.crop)
}

/// Runs the develop worker; a panic (a malformed RAW, a bug in a render step) becomes an error
/// message instead of leaving the view on "Decoding…" forever.
fn worker(path: PathBuf, rx: Receiver<Req>, tx: Sender<Out>, repaint: impl Fn()) {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker_inner(&path, &rx, &tx, &repaint)));
    if r.is_err() {
        let _ = tx.send(Out::Error(format!("Internal error while developing this photo (details in {})", crate::crash_log_path().display())));
        repaint();
    }
}

fn worker_inner(path: &std::path::Path, rx: &Receiver<Req>, tx: &Sender<Out>, repaint: &impl Fn()) {
    // a full-size RAW decode takes about 0.5 GB: share the decode slots with export and process,
    // so flicking through photos in Develop can't start dozens of decodes at once
    let _slot = crate::formats::decode_slot();
    // the photo was left while this worker waited for a slot: nothing to do
    if tx.send(Out::Status("Decoding…".into())).is_err() {
        return;
    }
    repaint();
    let (full, is_raw) = match crate::formats::load_linear(path) {
        Ok(v) => v,
        Err(e) => {
            let _ = tx.send(Out::Error(format!("{e:#}")));
            repaint();
            return;
        }
    };
    drop(_slot);
    let full = Arc::new(full);
    let work = Arc::new(full.downscaled(WORK_EDGE));
    let small = Arc::new(work.downscaled(crate::auto::AUTO_EDGE * 2));
    let _ = tx.send(Out::Loaded { w: full.w, h: full.h, is_raw, small });
    repaint();
    let mut caches = [
        WorkerCache { key: String::new(), geo: None, ai: AiMasks::default(), ai_subject_done: false, ai_sky_done: false, stage: Default::default() },
        WorkerCache { key: String::new(), geo: None, ai: AiMasks::default(), ai_subject_done: false, ai_sky_done: false, stage: Default::default() },
    ];
    // newest request of each kind (preview, before, full size); older ones of the same kind are dropped
    let mut pending: Vec<Req> = Vec::new();
    loop {
        if pending.is_empty() {
            match rx.recv() {
                Ok(r) => pending.push(r),
                Err(_) => break,
            }
        }
        while let Ok(r) = rx.try_recv() {
            pending.retain(|p| (p.full, p.before) != (r.full, r.before));
            pending.push(r);
        }
        // the preview first (it is what you look at while moving a slider), then before, then full size
        let i = pending
            .iter()
            .position(|p| !p.full && !p.before)
            .or_else(|| pending.iter().position(|p| p.before))
            .unwrap_or(0);
        let req = pending.remove(i);
        let c = &mut caches[req.full as usize];
        let key = geo_key(&req.edits, req.full);
        if c.key != key || c.geo.is_none() {
            let src = if req.full { &full } else { &work };
            c.geo = Some(Arc::new(pipeline::apply_geometry(src, &req.edits)));
            c.key = key;
            c.ai = AiMasks::default();
            c.ai_subject_done = false;
            c.ai_sky_done = false;
            c.stage.clear();
        }
        let geo = c.geo.clone().unwrap();
        let wants = |s: &Shape| req.edits.masks.iter().any(|m| m.parts.iter().any(|p| &p.shape == s));
        if wants(&Shape::Subject) && !c.ai_subject_done {
            let _ = tx.send(Out::Status("Finding the subject…".into()));
            repaint();
            c.ai.subject = Some(crate::ml::subject_mask(&geo));
            c.ai_subject_done = true;
        }
        if wants(&Shape::Sky) && !c.ai_sky_done {
            let _ = tx.send(Out::Status("Finding the sky…".into()));
            repaint();
            c.ai.sky = Some(crate::ml::sky_mask(&geo));
            c.ai_sky_done = true;
        }
        let edits = if req.before {
            Edits { turns: req.edits.turns, angle: req.edits.angle, crop: req.edits.crop, ..Edits::default() }
        } else {
            req.edits.clone()
        };
        // the preview reuses the white balance / noise reduction stage while other sliders move; the
        // full-size render doesn't keep it (it would hold close to half a gigabyte)
        let (mut out, mask) = if req.full || req.before {
            pipeline::render_ext(&geo, is_raw, &edits, &c.ai, req.overlay)
        } else {
            pipeline::render_cached(&geo, is_raw, &edits, &c.ai, req.overlay, &mut c.stage)
        };
        if let Some(m) = mask {
            // red overlay of the selected mask, like Lightroom's
            for (p, a) in out.data.chunks_exact_mut(3).zip(m.data.iter()) {
                let a = a * 0.55;
                p[0] = p[0] * (1.0 - a) + a;
                p[1] *= 1.0 - a;
                p[2] *= 1.0 - a;
            }
        }
        let hist = pipeline::histogram(&out);
        let rgb = pipeline::to_rgb8(&out);
        let img = ColorImage::from_rgb([out.w, out.h], rgb.as_raw());
        let _ = tx.send(Out::Image { generation: req.generation, img, hist, full: req.full, before: req.before, size: (geo.w, geo.h) });
        repaint();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tool {
    None,
    Crop,
    Mask,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CropGrab {
    Move,
    Edge { l: bool, r: bool, t: bool, b: bool },
    New,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Handle {
    LinearP0,
    LinearP1,
    LinearNew,
    RadialCenter,
    RadialRx,
    RadialRy,
    RadialNew,
}

pub struct Develop {
    pub id: usize,
    primary: PathBuf,
    /// what the fingerprint is taken from (the camera JPEG of a RAW+JPEG pair)
    preview: PathBuf,
    name: String,
    /// sliders when the session opened, and the last auto edit suggestion (for the training history)
    opened: crate::training::Sliders,
    auto_used: Option<crate::training::Suggestion>,
    tx: Sender<Req>,
    rx: Receiver<Out>,
    pub edits: Edits,
    stack: Vec<serde_json::Value>,
    unknown: Vec<String>,
    generation: u64,
    sent: Option<(Edits, Option<usize>, bool)>,
    tex: Option<TextureHandle>,
    tex_full: Option<(u64, TextureHandle)>,
    tex_before: Option<TextureHandle>,
    last_img: Option<ColorImage>,
    /// generation of the last preview sent with no mask overlay and no crop tool, so its image looks like the finished photo
    plain_gen: Option<u64>,
    /// the newest preview that looks like the finished photo, for the library thumbnail
    plain_img: Option<ColorImage>,
    hist: [[u32; 256]; 3],
    /// size of the full-resolution image after geometry
    full_size: Option<(usize, usize)>,
    src_size: Option<(usize, usize)>,
    is_raw: bool,
    status: Option<String>,
    error: Option<String>,
    dirty_at: Option<Instant>,
    history: Vec<Edits>,
    future: Vec<Edits>,
    zoom: Zoom,
    last_zoom_change: Instant,
    tool: Tool,
    before: bool,
    crop_aspect: Option<f32>,
    crop_drag: Option<(CropGrab, [f32; 4], Pos2)>,
    selected_mask: Option<usize>,
    selected_part: usize,
    show_overlay: bool,
    brush_size: f32,
    brush_hardness: f32,
    brush_flow: f32,
    brush_erase: bool,
    handle_drag: Option<Handle>,
    painting: bool,
    picking_color: bool,
    closing: bool,
    /// small pre-geometry copy of the photo for auto edit
    small: Option<Arc<RgbF>>,
    auto_rx: Option<Receiver<Result<(Edits, String), String>>>,
    auto_note: Option<String>,
    /// AI settings from the app (for Auto with Jev)
    pub ai_settings: Option<crate::ai_cull::AiSettings>,
    /// the active profile's editing layer, its strength and name (for Auto in my style)
    pub style: Option<(std::sync::Arc<crate::profiles::EditHead>, f32, String)>,
    hsl_tab: usize,
    presets: Vec<crate::presets::Preset>,
    preset_name: String,
    curve_drag: Option<usize>,
}

fn new_id() -> String {
    format!("{:x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) & 0xffff_ffff)
}

impl Develop {
    pub fn open(ctx: &egui::Context, e: &Entry) -> Develop {
        let (tx, wrx) = unbounded::<Req>();
        let (wtx, rx) = unbounded::<Out>();
        let path = e.primary.clone();
        let c = ctx.clone();
        std::thread::Builder::new()
            .name("stillscraft-develop".into())
            .spawn(move || worker(path, wrx, wtx, move || c.request_repaint()))
            .expect("spawn develop worker");
        let sc = crate::sidecar::Sidecar::load(&e.primary).unwrap_or_else(|_| crate::sidecar::Sidecar::new_default(&e.primary));
        let stack = sc.stack();
        let (edits, unknown) = Edits::from_stack(&stack);
        Develop {
            id: e.id,
            primary: e.primary.clone(),
            preview: e.preview_source().to_path_buf(),
            name: e.name.clone(),
            opened: crate::training::Sliders::of(&edits),
            auto_used: None,
            tx,
            rx,
            edits,
            stack,
            unknown,
            generation: 0,
            sent: None,
            tex: None,
            tex_full: None,
            tex_before: None,
            last_img: None,
            plain_gen: None,
            plain_img: None,
            hist: [[0; 256]; 3],
            full_size: None,
            src_size: None,
            is_raw: false,
            status: Some("Opening…".into()),
            error: None,
            dirty_at: None,
            history: Vec::new(),
            future: Vec::new(),
            zoom: Zoom::default(),
            last_zoom_change: Instant::now(),
            tool: Tool::None,
            before: false,
            crop_aspect: None,
            crop_drag: None,
            selected_mask: None,
            selected_part: 0,
            show_overlay: true,
            brush_size: 60.0,
            brush_hardness: 0.5,
            brush_flow: 1.0,
            brush_erase: false,
            handle_drag: None,
            painting: false,
            picking_color: false,
            closing: false,
            small: None,
            auto_rx: None,
            auto_note: None,
            ai_settings: None,
            style: None,
            hsl_tab: 0,
            presets: crate::presets::all(),
            preset_name: String::new(),
            curve_drag: None,
        }
    }

    pub fn request_close(&mut self) {
        self.closing = true;
    }

    /// Save now if anything is pending. Returns `Some(edited)` when the sidecar was written, so the
    /// library can update the photo's thumbnail and "edited" state.
    pub fn flush(&mut self) -> Option<bool> {
        self.dirty_at?;
        self.dirty_at = None;
        match self.save() {
            Ok(()) => Some(!self.edits.is_default()),
            Err(e) => {
                log::warn!("could not save edits of {}: {e:#}", self.primary.display());
                crate::sidecar::report_error(format!("{}: could not save edits: {e:#}", self.name));
                None
            }
        }
    }

    /// What this session teaches the personal editing model: recorded when you changed the main
    /// sliders or tried auto edit (even when you then undid it: that says the suggestion was wrong).
    pub fn history_record(&self) -> Option<crate::training::EditRecord> {
        let fin = crate::training::Sliders::of(&self.edits);
        if fin == self.opened && self.auto_used.is_none() {
            return None;
        }
        Some(crate::training::EditRecord {
            time: chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
            photo: self.primary.clone(),
            preview: self.preview.clone(),
            source: "develop".into(),
            opened: Some(self.opened),
            auto: self.auto_used.clone(),
            final_: fin,
            unknown: Vec::new(),
            extra: [("Texture", self.edits.texture), ("Dehaze", self.edits.dehaze), ("Saturation", self.edits.saturation)]
                .into_iter()
                .filter(|(_, v)| *v != 0.0)
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        })
    }

    fn save(&self) -> anyhow::Result<()> {
        // merge with what is on disk now, so changes made elsewhere to other ops are kept
        let edits = &self.edits;
        crate::sidecar::update(&self.primary, |sc| {
            let stack = edits.to_stack(&sc.stack());
            sc.set_stack(stack);
        })?;
        Ok(())
    }

    /// Record the current state for undo before a change.
    fn checkpoint(&mut self) {
        if self.history.last() != Some(&self.edits) {
            self.history.push(self.edits.clone());
            if self.history.len() > 200 {
                self.history.remove(0);
            }
            self.future.clear();
        }
    }

    fn changed(&mut self) {
        self.dirty_at = Some(Instant::now());
    }

    pub fn handle_key(&mut self, key: Key, m: Modifiers) -> bool {
        match key {
            Key::Z if m.command && !m.shift => {
                if let Some(prev) = self.history.pop() {
                    self.future.push(std::mem::replace(&mut self.edits, prev));
                    self.changed();
                }
                true
            }
            Key::Z | Key::Y if m.command => {
                if let Some(next) = self.future.pop() {
                    self.history.push(std::mem::replace(&mut self.edits, next));
                    self.changed();
                }
                true
            }
            Key::Backslash => {
                self.before = !self.before;
                true
            }
            Key::R if !m.command => {
                self.tool = if self.tool == Tool::Crop { Tool::None } else { Tool::Crop };
                true
            }
            Key::M if !m.command => {
                self.tool = if self.tool == Tool::Mask { Tool::None } else { Tool::Mask };
                true
            }
            Key::B if !m.command => {
                self.add_mask(Shape::Brush { strokes: vec![] });
                true
            }
            Key::Escape if self.tool != Tool::None => {
                self.tool = Tool::None;
                self.picking_color = false;
                true
            }
            Key::Z | Key::Space if !m.command => {
                self.zoom.fit = !self.zoom.fit;
                if !self.zoom.fit {
                    self.zoom.scale = 1.0;
                    self.zoom.center = vec2(0.5, 0.5);
                }
                self.last_zoom_change = Instant::now();
                true
            }
            Key::OpenBracket if self.tool == Tool::Mask => {
                self.brush_size = (self.brush_size / 1.2).max(3.0);
                true
            }
            Key::CloseBracket if self.tool == Tool::Mask => {
                self.brush_size = (self.brush_size * 1.2).min(600.0);
                true
            }
            Key::Delete | Key::Backspace if self.tool == Tool::Mask && self.selected_mask.is_some() => {
                self.checkpoint();
                let i = self.selected_mask.unwrap();
                if i < self.edits.masks.len() {
                    self.edits.masks.remove(i);
                }
                self.selected_mask = None;
                self.changed();
                true
            }
            // ratings, flags and photo navigation still work while developing
            _ => false,
        }
    }

    fn add_mask(&mut self, shape: Shape) {
        self.checkpoint();
        let mut layer = MaskLayer::new(new_id(), shape);
        let n = self.edits.masks.iter().filter(|m| m.name.starts_with(&layer.name)).count();
        if n > 0 {
            layer.name = format!("{} {}", layer.name, n + 1);
        }
        self.edits.masks.push(layer);
        self.selected_mask = Some(self.edits.masks.len() - 1);
        self.selected_part = 0;
        self.tool = Tool::Mask;
        self.show_overlay = true;
        self.changed();
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let auto = self.auto_rx.as_ref().map(|rx| match rx.try_recv() {
            Ok(r) => Some(r),
            // the auto edit thread died without answering
            Err(crossbeam_channel::TryRecvError::Disconnected) => Some(Err("Auto edit failed (internal error)".to_string())),
            Err(crossbeam_channel::TryRecvError::Empty) => None,
        });
        if let Some(Some(r)) = auto {
            self.auto_rx = None;
            self.status = None;
            match r {
                Ok((e, note)) => {
                    let mode = if note.starts_with("Auto: algorithmic") { "algorithmic" } else if note.starts_with("Stillscraft model") { "model" } else { "jev" };
                    self.auto_used = Some(crate::training::Suggestion { mode: mode.into(), sliders: crate::training::Sliders::of(&e) });
                    self.checkpoint();
                    self.edits = e;
                    self.changed();
                    self.error = None;
                    self.auto_note = Some(note);
                }
                Err(e) => self.error = Some(e),
            }
        }
        loop {
            let o = match self.rx.try_recv() {
                Ok(o) => o,
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    // the worker is gone: stop showing "Decoding…" and say so once
                    if self.status.is_some() && self.error.is_none() {
                        self.error = Some("The photo could not be developed (the background worker stopped)".into());
                    }
                    self.status = None;
                    break;
                }
            };
            match o {
                Out::Loaded { w, h, is_raw, small } => {
                    self.small = Some(small);
                    self.src_size = Some((w, h));
                    self.is_raw = is_raw;
                    self.status = None;
                }
                Out::Status(s) => self.status = Some(s),
                Out::Error(e) => {
                    self.error = Some(e);
                    self.status = None;
                }
                Out::Image { generation, img, hist, full, before, size } => {
                    self.status = None;
                    let opts = egui::TextureOptions { mipmap_mode: Some(egui::TextureFilter::Linear), ..egui::TextureOptions::LINEAR };
                    if before {
                        match &mut self.tex_before {
                            Some(t) => t.set(img, opts),
                            None => self.tex_before = Some(ctx.load_texture("before", img, opts)),
                        }
                    } else if full {
                        // a full-size render of older settings would block the current one
                        if generation != self.generation {
                            continue;
                        }
                        self.full_size = Some(size);
                        self.tex_full = Some((generation, ctx.load_texture("dev-full", img, opts)));
                    } else {
                        self.hist = hist;
                        // logical size of the result at full resolution
                        if let (Some((sw, sh)), Some(work)) = (self.src_size, Some(size)) {
                            let s = sw.max(sh) as f32 / (WORK_EDGE.min(sw.max(sh))) as f32;
                            self.full_size = Some(((work.0 as f32 * s).round() as usize, (work.1 as f32 * s).round() as usize));
                        }
                        if self.plain_gen == Some(generation) {
                            self.plain_img = Some(img.clone());
                        }
                        self.last_img = Some(img.clone());
                        match &mut self.tex {
                            Some(t) => t.set(img, opts),
                            None => self.tex = Some(ctx.load_texture("dev", img, opts)),
                        }
                    }
                }
            }
        }
    }

    /// Auto (Stillscraft model): guesser, your style and the rater, in the background.
    fn start_model_auto(&mut self, ctx: &egui::Context) {
        let Some(small) = self.small.clone() else { return };
        let (tx, rx) = unbounded();
        self.auto_rx = Some(rx);
        self.auto_note = None;
        self.status = Some("Auto editing in your style…".into());
        let base = self.edits.clone();
        let is_raw = self.is_raw;
        let preview = self.preview.clone();
        let style = self.style.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let st = style.as_ref().map(|(h, s, n)| (h.as_ref(), *s, n.as_str()));
            let r = crate::editmodel::auto_edit(&small, is_raw, &base, &preview, st, true).map_err(|e| format!("{e:#}"));
            let _ = tx.send(r);
            ctx.request_repaint();
        });
    }

    /// Run auto edit in the background; `with_jev` asks Jev which way to move each setting.
    fn start_auto(&mut self, ctx: &egui::Context, with_jev: bool) {
        let Some(small) = self.small.clone() else { return };
        let (tx, rx) = unbounded();
        self.auto_rx = Some(rx);
        self.auto_note = None;
        self.status = Some(if with_jev { "Asking the AI how to edit…".into() } else { "Auto editing…".into() });
        let base = self.edits.clone();
        let is_raw = self.is_raw;
        let settings = self.ai_settings.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let r = (|| -> Result<(Edits, String), String> {
                if !with_jev {
                    return Ok((crate::auto::algorithmic(&small, is_raw, &base), "Auto: algorithmic".into()));
                }
                let s = settings.ok_or("Add an AI key in AI cull settings first")?;
                // show Jev the photo with tone and colour reset, so its answers are about the photo
                let mut neutral = base.clone();
                for k in crate::auto::Knob::ALL {
                    *k.get(&mut neutral) = 0.0;
                }
                let geo = pipeline::apply_geometry(&small, &neutral);
                let img = pipeline::to_rgb8(&pipeline::render(&geo, is_raw, &neutral, &AiMasks::default()));
                let mut jpeg = Vec::new();
                image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::Cursor::new(&mut jpeg), 88).encode_image(&img).map_err(|e| e.to_string())?;
                let who = s.label();
                let dirs = crate::ai_cull::edit_directions(&s, &jpeg).map_err(|e| format!("{who}: {e:#}"))?;
                let note = dirs
                    .iter()
                    .filter(|d| d.1 != crate::auto::Dir::Keep)
                    .map(|(k, d, c)| format!("{} {} ({:.0}%)", k.name(), if *d == crate::auto::Dir::Up { "up" } else { "down" }, c * 100.0))
                    .collect::<Vec<_>>()
                    .join(", ");
                let note = if note.is_empty() { format!("{who}: keep everything as it is") } else { format!("{who}: {note}") };
                Ok((crate::auto::guided(&small, is_raw, &base, &dirs), note))
            })();
            let _ = tx.send(r);
            ctx.request_repaint();
        });
    }

    /// A small copy of the current preview for the library thumbnail, when it shows the latest settings
    /// as they will look (no mask overlay, not mid-crop). Saves decoding the RAW again after each autosave.
    pub fn thumbnail(&self, max_edge: u32) -> Option<image::RgbImage> {
        let img = self.plain_img.as_ref()?;
        if self.plain_gen != Some(self.generation) {
            return None;
        }
        let [w, h] = img.size();
        let rgb: Vec<u8> = img.pixels().iter().flat_map(|c| [c.r(), c.g(), c.b()]).collect();
        let full = image::RgbImage::from_raw(w as u32, h as u32, rgb)?;
        let scale = max_edge as f32 / w.max(h) as f32;
        if scale >= 1.0 {
            return Some(full);
        }
        let (tw, th) = (((w as f32 * scale).round() as u32).max(1), ((h as f32 * scale).round() as u32).max(1));
        Some(image::imageops::thumbnail(&full, tw, th))
    }

    fn request_renders(&mut self) {
        if self.src_size.is_none() {
            return;
        }
        let mut edits = self.edits.clone();
        if self.tool == Tool::Crop {
            edits.crop = None;
        }
        let overlay = if self.tool == Tool::Mask && self.show_overlay { self.selected_mask } else { None };
        let key = (edits.clone(), overlay, self.before);
        if self.sent.as_ref() != Some(&key) {
            self.generation += 1;
            self.sent = Some(key);
            self.plain_gen = (overlay.is_none() && self.tool != Tool::Crop).then_some(self.generation);
            let _ = self.tx.send(Req { generation: self.generation, edits: edits.clone(), full: false, overlay, before: false });
            if self.before {
                let _ = self.tx.send(Req { generation: self.generation, edits: edits.clone(), full: false, overlay: None, before: true });
            }
            self.tex_full = None;
        }
        // full resolution when zoomed in and the sliders have been still for a moment
        let zoomed = !self.zoom.fit && self.zoom.scale > 0.0;
        let still = self.dirty_at.is_none_or(|t| t.elapsed() > Duration::from_millis(350));
        // (zooming in while the photo is still decoding: wait for the first preview)
        if zoomed
            && still
            && self.tex_full.is_none()
            && self.last_zoom_change.elapsed() > Duration::from_millis(200)
            && let Some(tex) = self.tex.clone()
        {
            self.tex_full = Some((u64::MAX, tex));
            let _ = self.tx.send(Req { generation: self.generation, edits, full: true, overlay, before: false });
        }
    }

    /// Returns `Some(edited)` when the sidecar was written this frame.
    pub fn ui(&mut self, ui: &mut Ui) -> Option<bool> {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        let mut saved = None;
        if let Some(t) = self.dirty_at
            && (t.elapsed() > Duration::from_millis(500) || self.closing)
        {
            match self.save() {
                Ok(()) => saved = Some(!self.edits.is_default()),
                Err(e) => self.error = Some(format!("Could not save edits: {e:#}")),
            }
            self.dirty_at = None;
        }
        egui::Panel::right("develop-panel").resizable(true).default_size(320.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.panel(ui));
        });
        egui::CentralPanel::default().frame(egui::Frame::new().fill(Color32::from_gray(24))).show(ui, |ui| self.canvas(ui));
        if self.tex.is_some() || self.src_size.is_some() {
            self.request_renders();
        }
        if self.dirty_at.is_some() || self.status.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        saved
    }

    // ------------------------------------------------------------------ panel

    fn slider(&mut self, ui: &mut Ui, label: &str, get: impl Fn(&mut Edits) -> &mut f32, range: std::ops::RangeInclusive<f32>, decimals: usize) {
        self.slider_def(ui, label, get, range, decimals, 0.0);
    }

    fn slider_def(&mut self, ui: &mut Ui, label: &str, get: impl Fn(&mut Edits) -> &mut f32, range: std::ops::RangeInclusive<f32>, decimals: usize, default: f32) {
        let mut v = *get(&mut self.edits);
        let resp = ui
            .horizontal(|ui| {
                let (lr, l) = ui.allocate_exact_size(vec2(78.0, 18.0), Sense::click());
                ui.painter().text(lr.left_center(), egui::Align2::LEFT_CENTER, label, egui::TextStyle::Body.resolve(ui.style()), ui.visuals().text_color());
                let l = l.on_hover_text("Double-click to reset");
                ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(80.0);
                let s = ui.add(egui::Slider::new(&mut v, range).fixed_decimals(decimals).trailing_fill(true));
                (l, s)
            })
            .inner;
        if resp.0.double_clicked() || resp.1.double_clicked() {
            self.checkpoint();
            *get(&mut self.edits) = default;
            self.changed();
            return;
        }
        if resp.1.drag_started() || (resp.1.changed() && !resp.1.dragged()) {
            self.checkpoint();
        }
        if resp.1.changed() {
            *get(&mut self.edits) = v;
            self.changed();
        }
    }

    fn histogram(&self, ui: &mut Ui) {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 90.0), Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, 3.0, Color32::from_gray(20));
        let max = self.hist.iter().flat_map(|h| h[2..254].iter()).copied().max().unwrap_or(1).max(1) as f32;
        let colors = [Color32::from_rgba_unmultiplied(230, 60, 60, 120), Color32::from_rgba_unmultiplied(60, 210, 60, 120), Color32::from_rgba_unmultiplied(70, 110, 240, 120)];
        for (c, h) in self.hist.iter().enumerate() {
            let pts: Vec<Pos2> = (0..256)
                .map(|i| {
                    let x = rect.min.x + rect.width() * i as f32 / 255.0;
                    let y = rect.max.y - (h[i] as f32 / max).min(1.0) * rect.height();
                    pos2(x, y)
                })
                .collect();
            let mut poly = vec![rect.left_bottom()];
            poly.extend(pts);
            poly.push(rect.right_bottom());
            p.add(egui::Shape::convex_polygon(poly, colors[c], Stroke::NONE));
        }
        let clip_hi: u32 = self.hist.iter().map(|h| h[255]).sum();
        let clip_lo: u32 = self.hist.iter().map(|h| h[0]).sum();
        if clip_hi > 50 {
            p.circle_filled(rect.right_top() + vec2(-8.0, 8.0), 4.0, Color32::from_rgb(255, 80, 80));
        }
        if clip_lo > 50 {
            p.circle_filled(rect.left_top() + vec2(8.0, 8.0), 4.0, Color32::from_rgb(80, 120, 255));
        }
    }

    fn panel(&mut self, ui: &mut Ui) {
        ui.heading(&self.name);
        if let Some(s) = &self.status {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(s);
            });
        }
        if let Some(e) = &self.error {
            ui.label(RichText::new(e).color(Color32::from_rgb(230, 90, 90)));
        }
        self.histogram(ui);
        ui.horizontal(|ui| {
            if ui.selectable_label(self.before, "Before / after (\\)").clicked() {
                self.before = !self.before;
            }
            let busy = self.auto_rx.is_some() || self.small.is_none();
            if ui.add_enabled(!busy, egui::Button::new("Auto")).on_hover_text("Algorithmic auto edit: exposure, white balance, tone and colour from measurements").clicked() {
                let ctx = ui.ctx().clone();
                self.start_auto(&ctx, false);
            }
            let ready = self.ai_settings.as_ref().is_some_and(|s| s.edit_ready());
            let who = self.ai_settings.as_ref().map(|s| s.label()).unwrap_or_else(|| "AI".into());
            if ui
                .add_enabled(!busy && ready, egui::Button::new("Auto with AI"))
                .on_hover_text(format!("{who} decides which settings to change and which way; the algorithms set the amounts. Change the AI in AI cull settings."))
                .on_disabled_hover_text("Add an AI key (Gemini, OpenAI-compatible or Jev) in AI cull settings")
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.start_auto(&ctx, true);
            }
            let can = self.style.is_some() || crate::editmodel::guesser().is_some();
            let who = self.style.as_ref().map(|s| format!("“{}”", s.2)).unwrap_or_else(|| "the expert model".into());
            if ui
                .add_enabled(!busy && can, egui::Button::new("My style"))
                .on_hover_text(format!("Stillscraft's own model: a first guess, pulled towards {who}, then small variations are rendered and the best-looking one is kept"))
                .on_disabled_hover_text("Train a profile in My style (library panel) first")
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.start_model_auto(&ctx);
            }
        });
        if let Some(n) = &self.auto_note {
            ui.label(RichText::new(n).weak().small());
        }
        ui.horizontal(|ui| {
            if ui.button("Reset all").clicked() {
                self.checkpoint();
                self.edits = Edits::default();
                self.changed();
            }
            let mut chosen = None;
            egui::ComboBox::from_id_salt("dev_presets").selected_text("Presets").width(110.0).show_ui(ui, |ui| {
                for (i, p) in self.presets.iter().enumerate() {
                    if ui.selectable_label(false, if p.builtin { p.name.clone() } else { format!("★ {}", p.name) }).clicked() {
                        chosen = Some(i);
                    }
                }
            });
            if let Some(i) = chosen {
                self.checkpoint();
                self.edits = crate::presets::apply(&self.presets[i].edits, &self.edits);
                self.changed();
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.preset_name).hint_text("New preset name").desired_width(130.0));
            let name = self.preset_name.trim().to_string();
            if ui.add_enabled(!name.is_empty(), egui::Button::new("Save preset")).on_hover_text("Saves the look (not crop or masks)").clicked() {
                match crate::presets::save(&name, &self.edits) {
                    Ok(()) => {
                        self.presets = crate::presets::all();
                        self.preset_name.clear();
                        self.auto_note = Some(format!("Saved preset “{name}”"));
                    }
                    Err(e) => self.error = Some(format!("Could not save preset: {e:#}")),
                }
            }
            if self.presets.iter().any(|p| !p.builtin && p.name == name) && ui.small_button("Delete").clicked() {
                let _ = crate::presets::delete(&name);
                self.presets = crate::presets::all();
                self.preset_name.clear();
            }
        });
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.history.is_empty(), egui::Button::new("Undo")).clicked() {
                self.handle_key(Key::Z, Modifiers::COMMAND);
            }
            if ui.add_enabled(!self.future.is_empty(), egui::Button::new("Redo")).clicked() {
                self.handle_key(Key::Z, Modifiers { command: true, shift: true, ..Default::default() });
            }
        });
        if !self.unknown.is_empty() {
            ui.label(RichText::new(format!("Also in this photo's photo-studio edits (kept, not shown here): {}", self.unknown.join(", "))).weak().small());
        }
        ui.separator();
        egui::CollapsingHeader::new(RichText::new("Light and colour").strong()).default_open(true).show(ui, |ui| {
            self.slider(ui, "Temperature", |e| &mut e.temperature, -100.0..=100.0, 0);
            self.slider(ui, "Tint", |e| &mut e.tint, -100.0..=100.0, 0);
            self.slider(ui, "Exposure", |e| &mut e.exposure, -5.0..=5.0, 2);
            self.slider(ui, "Contrast", |e| &mut e.contrast, -100.0..=100.0, 0);
            self.slider(ui, "Highlights", |e| &mut e.highlights, -100.0..=100.0, 0);
            self.slider(ui, "Shadows", |e| &mut e.shadows, -100.0..=100.0, 0);
            self.slider(ui, "Whites", |e| &mut e.whites, -100.0..=100.0, 0);
            self.slider(ui, "Blacks", |e| &mut e.blacks, -100.0..=100.0, 0);
        });
        egui::CollapsingHeader::new(RichText::new("Presence").strong()).default_open(true).show(ui, |ui| {
            self.slider(ui, "Texture", |e| &mut e.texture, -100.0..=100.0, 0);
            self.slider(ui, "Clarity", |e| &mut e.clarity, -100.0..=100.0, 0);
            self.slider(ui, "Dehaze", |e| &mut e.dehaze, -100.0..=100.0, 0);
            self.slider(ui, "Vibrance", |e| &mut e.vibrance, -100.0..=100.0, 0);
            self.slider(ui, "Saturation", |e| &mut e.saturation, -100.0..=100.0, 0);
        });
        egui::CollapsingHeader::new(RichText::new("Tone curve").strong()).default_open(false).show(ui, |ui| self.curve_editor(ui));
        egui::CollapsingHeader::new(RichText::new("Color mixer").strong()).default_open(false).show(ui, |ui| self.color_mixer(ui));
        egui::CollapsingHeader::new(RichText::new("Color grading").strong()).default_open(false).show(ui, |ui| {
            ui.label(RichText::new("Shadows").weak());
            self.slider_def(ui, "Hue", |e| &mut e.grade[0], 0.0..=360.0, 0, 220.0);
            self.slider(ui, "Saturation", |e| &mut e.grade[1], 0.0..=100.0, 0);
            ui.label(RichText::new("Highlights").weak());
            self.slider_def(ui, "Hue", |e| &mut e.grade[2], 0.0..=360.0, 0, 40.0);
            self.slider(ui, "Saturation", |e| &mut e.grade[3], 0.0..=100.0, 0);
            self.slider(ui, "Balance", |e| &mut e.grade[4], -100.0..=100.0, 0);
        });
        egui::CollapsingHeader::new(RichText::new("Detail").strong()).default_open(false).show(ui, |ui| {
            self.slider(ui, "Sharpening", |e| &mut e.sharpen, 0.0..=150.0, 0);
            self.slider(ui, "Noise", |e| &mut e.nr_luma, 0.0..=100.0, 0);
            self.slider(ui, "Color noise", |e| &mut e.nr_chroma, 0.0..=100.0, 0);
        });
        egui::CollapsingHeader::new(RichText::new("Effects").strong()).default_open(false).show(ui, |ui| {
            self.slider(ui, "Vignette", |e| &mut e.vignette, -100.0..=100.0, 0);
            self.slider(ui, "Grain", |e| &mut e.grain, 0.0..=100.0, 0);
            self.slider_def(ui, "Grain size", |e| &mut e.grain_size, 0.5..=4.0, 1, 1.0);
        });
        egui::CollapsingHeader::new(RichText::new("Crop and straighten").strong()).default_open(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("⟲ Left").clicked() {
                    self.checkpoint();
                    self.edits.turns = (self.edits.turns + 3) % 4;
                    self.edits.crop = None;
                    self.changed();
                }
                if ui.button("⟳ Right").clicked() {
                    self.checkpoint();
                    self.edits.turns = (self.edits.turns + 1) % 4;
                    self.edits.crop = None;
                    self.changed();
                }
                if ui.selectable_label(self.tool == Tool::Crop, "✂ Crop (R)").clicked() {
                    self.tool = if self.tool == Tool::Crop { Tool::None } else { Tool::Crop };
                }
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(self.small.is_some(), egui::Button::new("Auto straighten")).on_hover_text("Levels the horizon or the strongest vertical lines").clicked()
                    && let Some(small) = &self.small
                {
                    match crate::looks::auto_straighten(&small.rotated90(self.edits.turns)) {
                        Some(a) => {
                            self.checkpoint();
                            self.edits.angle = (a * 10.0).round() / 10.0;
                            self.changed();
                            self.auto_note = Some(format!("Straightened by {:.1}°", self.edits.angle));
                        }
                        None => self.auto_note = Some("No clear horizon or vertical lines found".into()),
                    }
                }
            });
            self.slider(ui, "Straighten", |e| &mut e.angle, -45.0..=45.0, 1);
            ui.horizontal_wrapped(|ui| {
                ui.label("Aspect:");
                for (name, a) in [("Free", None), ("Original", Some(0.0)), ("1:1", Some(1.0)), ("4:5", Some(0.8)), ("3:2", Some(1.5)), ("16:9", Some(16.0 / 9.0)), ("2:3", Some(2.0 / 3.0))] {
                    if ui.selectable_label(self.crop_aspect == a, name).clicked() {
                        self.crop_aspect = a;
                        if a.is_some() {
                            self.checkpoint();
                            self.edits.crop = Some(self.fit_aspect(self.edits.crop.unwrap_or([0.0, 0.0, 1.0, 1.0])));
                            self.changed();
                        }
                    }
                }
            });
            if self.edits.crop.is_some() && ui.button("Clear crop").clicked() {
                self.checkpoint();
                self.edits.crop = None;
                self.changed();
            }
        });
        egui::CollapsingHeader::new(RichText::new("Masks").strong()).default_open(true).show(ui, |ui| self.masks_panel(ui));
    }

    fn color_mixer(&mut self, ui: &mut Ui) {
        let mut mono = self.edits.mono;
        if ui.checkbox(&mut mono, "Black & white").changed() {
            self.checkpoint();
            self.edits.mono = mono;
            self.changed();
        }
        let names = ["Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"];
        let ch = if self.edits.mono {
            ui.label(RichText::new("B&W mix: how bright each colour turns out").weak());
            2
        } else {
            ui.horizontal(|ui| {
                for (i, t) in ["Hue", "Saturation", "Luminance"].iter().enumerate() {
                    if ui.selectable_label(self.hsl_tab == i, *t).clicked() {
                        self.hsl_tab = i;
                    }
                }
            });
            self.hsl_tab
        };
        for (b, n) in names.iter().enumerate() {
            self.slider(ui, n, move |e| &mut e.hsl[b][ch], -100.0..=100.0, 0);
        }
    }

    fn curve_editor(&mut self, ui: &mut Ui) {
        let size = ui.available_width().min(260.0);
        let (rect, resp) = ui.allocate_exact_size(vec2(size, size), Sense::click_and_drag());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 3.0, Color32::from_gray(22));
        // faint histogram of the current render
        let lum: Vec<u32> = (0..256).map(|i| self.hist[0][i] + self.hist[1][i] + self.hist[2][i]).collect();
        let max = lum[2..254].iter().copied().max().unwrap_or(1).max(1) as f32;
        for (i, v) in lum.iter().enumerate() {
            let x = rect.min.x + rect.width() * i as f32 / 255.0;
            let hgt = (*v as f32 / max).min(1.0) * rect.height() * 0.9;
            p.line_segment([pos2(x, rect.max.y), pos2(x, rect.max.y - hgt)], Stroke::new(1.0, Color32::from_gray(45)));
        }
        for i in 1..4 {
            let t = i as f32 / 4.0;
            let c = Stroke::new(1.0, Color32::from_gray(55));
            p.line_segment([pos2(rect.min.x + t * rect.width(), rect.min.y), pos2(rect.min.x + t * rect.width(), rect.max.y)], c);
            p.line_segment([pos2(rect.min.x, rect.min.y + t * rect.height()), pos2(rect.max.x, rect.min.y + t * rect.height())], c);
        }
        let mut pts = if self.edits.curve.is_empty() { vec![[0.0, 0.0], [1.0, 1.0]] } else { self.edits.curve.clone() };
        let to_s = |q: [f32; 2]| pos2(rect.min.x + q[0] * rect.width(), rect.max.y - q[1] * rect.height());
        let from_s = |s: Pos2| [((s.x - rect.min.x) / rect.width()).clamp(0.0, 1.0), ((rect.max.y - s.y) / rect.height()).clamp(0.0, 1.0)];
        let lut = crate::looks::curve_lut(&pts);
        let line: Vec<Pos2> = (0..=64).map(|i| {
            let x = i as f32 / 64.0;
            to_s([x, lut[((x * (lut.len() - 1) as f32) as usize).min(lut.len() - 1)]])
        }).collect();
        p.add(egui::Shape::line(line, Stroke::new(2.0, Color32::from_gray(220))));
        for q in &pts {
            p.circle_filled(to_s(*q), 4.5, Color32::WHITE);
        }
        let near = |pts: &[[f32; 2]], s: Pos2| pts.iter().position(|q| to_s(*q).distance(s) < 10.0);
        let mut changed = false;
        if resp.drag_started()
            && let Some(origin) = ui.input(|i| i.pointer.press_origin())
        {
            self.checkpoint();
            self.curve_drag = match near(&pts, origin) {
                Some(i) => Some(i),
                None => {
                    let q = from_s(origin);
                    let i = pts.iter().position(|p| p[0] > q[0]).unwrap_or(pts.len());
                    pts.insert(i, q);
                    changed = true;
                    Some(i)
                }
            };
        }
        if resp.dragged()
            && let (Some(i), Some(pos)) = (self.curve_drag, resp.interact_pointer_pos())
            && i < pts.len()
        {
            let mut q = from_s(pos);
            let lo = if i == 0 { 0.0 } else { pts[i - 1][0] + 0.01 };
            let hi = if i + 1 == pts.len() { 1.0 } else { pts[i + 1][0] - 0.01 };
            q[0] = q[0].clamp(lo, hi.max(lo));
            pts[i] = q;
            changed = true;
        }
        if resp.drag_stopped() {
            self.curve_drag = None;
        }
        if resp.clicked()
            && let Some(pos) = resp.interact_pointer_pos()
            && near(&pts, pos).is_none()
        {
            self.checkpoint();
            let q = from_s(pos);
            let i = pts.iter().position(|p| p[0] > q[0]).unwrap_or(pts.len());
            pts.insert(i, q);
            changed = true;
        }
        if (resp.double_clicked() || resp.secondary_clicked())
            && let Some(pos) = resp.interact_pointer_pos()
            && let Some(i) = near(&pts, pos)
            && i > 0
            && i + 1 < pts.len()
        {
            self.checkpoint();
            pts.remove(i);
            changed = true;
        }
        if changed {
            self.edits.curve = if crate::looks::is_identity(&pts) { Vec::new() } else { pts };
            self.changed();
        }
        resp.on_hover_text("Click to add a point, drag to move, right-click a point to remove it");
        ui.horizontal_wrapped(|ui| {
            for (name, c) in [
                ("Linear", vec![]),
                ("Medium contrast", vec![[0.0, 0.0], [0.25, 0.21], [0.75, 0.8], [1.0, 1.0]]),
                ("Strong contrast", vec![[0.0, 0.0], [0.25, 0.17], [0.75, 0.85], [1.0, 1.0]]),
                ("Matte", vec![[0.0, 0.08], [0.25, 0.25], [0.75, 0.78], [1.0, 0.95]]),
            ] {
                if ui.small_button(name).clicked() {
                    self.checkpoint();
                    self.edits.curve = c;
                    self.changed();
                }
            }
        });
    }

    /// Crop rectangle adjusted to the chosen aspect ratio, centred on the current one.
    fn fit_aspect(&self, r: [f32; 4]) -> [f32; 4] {
        let Some(a) = self.crop_aspect else { return r };
        let (iw, ih) = self.uncropped_size();
        let a = if a == 0.0 { iw / ih } else if (iw < ih) != (a < 1.0) && a != 1.0 { 1.0 / a } else { a };
        let (cx, cy) = (r[0] + r[2] / 2.0, r[1] + r[3] / 2.0);
        // in pixels: w/h = a
        let mut w = r[2] * iw;
        let mut h = w / a;
        if h > r[3] * ih {
            h = r[3] * ih;
            w = h * a;
        }
        let (wn, hn) = ((w / iw).min(1.0), (h / ih).min(1.0));
        [(cx - wn / 2.0).clamp(0.0, 1.0 - wn), (cy - hn / 2.0).clamp(0.0, 1.0 - hn), wn, hn]
    }

    /// Pixel size of the straightened image before cropping (full resolution).
    fn uncropped_size(&self) -> (f32, f32) {
        let (w, h) = self.src_size.unwrap_or((3, 2));
        let (w, h) = if self.edits.turns % 2 == 1 { (h, w) } else { (w, h) };
        let (w, h) = (w as f32, h as f32);
        if self.edits.angle.abs() < 0.01 {
            return (w, h);
        }
        let a = self.edits.angle.to_radians();
        let scale = 1.0 / (a.cos().abs() + a.sin().abs() * (w / h).max(h / w));
        (w * scale, h * scale)
    }

    fn masks_panel(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("New mask:").weak());
        ui.horizontal_wrapped(|ui| {
            if ui.button("👤 Subject").on_hover_text("Detects the main subject (people, animals, objects)").clicked() {
                self.add_mask(Shape::Subject);
            }
            if ui.button("☁ Sky").clicked() {
                self.add_mask(Shape::Sky);
            }
            if ui.button("🖊 Brush (B)").clicked() {
                self.add_mask(Shape::Brush { strokes: vec![] });
            }
            if ui.button("Linear").clicked() {
                self.add_mask(Shape::Linear { p0: [0.5, 0.0], p1: [0.5, 0.45] });
            }
            if ui.button("Radial").clicked() {
                self.add_mask(Shape::Radial { center: [0.5, 0.5], radii: [0.25, 0.25], rotation: 0.0, feather: 0.5 });
            }
            if ui.button("Luminance").clicked() {
                self.add_mask(Shape::Luminance { lo: 0.7, hi: 1.0, softness: 0.1 });
            }
            if ui.button("🎨 Colour").clicked() {
                self.add_mask(Shape::ColorRange { color: [0.3, 0.5, 0.8], tolerance: 25.0 });
                self.picking_color = true;
            }
        });
        if self.edits.masks.is_empty() {
            ui.label(RichText::new("Masks apply their own adjustments to part of the photo.").weak().small());
            return;
        }
        ui.separator();
        let mut remove = None;
        for i in 0..self.edits.masks.len() {
            let layer = &mut self.edits.masks[i];
            let mut changed = false;
            ui.horizontal(|ui| {
                changed |= ui.checkbox(&mut layer.enabled, "").on_hover_text("Enable").changed();
                let sel = self.selected_mask == Some(i);
                if ui.selectable_label(sel, &layer.name).clicked() {
                    self.selected_mask = if sel { None } else { Some(i) };
                    self.selected_part = 0;
                    self.tool = Tool::Mask;
                }
                if ui.small_button("🗑").on_hover_text("Delete mask").clicked() {
                    remove = Some(i);
                }
            });
            if changed {
                self.changed();
            }
        }
        if let Some(i) = remove {
            self.checkpoint();
            self.edits.masks.remove(i);
            self.selected_mask = None;
            self.changed();
        }
        let Some(i) = self.selected_mask.filter(|&i| i < self.edits.masks.len()) else { return };
        ui.separator();
        ui.checkbox(&mut self.show_overlay, "Show mask overlay");
        // parts
        let mut part_changed = false;
        let mut remove_part = None;
        let n_parts = self.edits.masks[i].parts.len();
        for k in 0..n_parts {
            let part = &mut self.edits.masks[i].parts[k];
            ui.horizontal(|ui| {
                if k > 0 {
                    egui::ComboBox::from_id_salt(("mode", i, k))
                        .width(80.0)
                        .selected_text(match part.mode {
                            Combine::Add => "Add",
                            Combine::Subtract => "Subtract",
                            Combine::Intersect => "Intersect",
                        })
                        .show_ui(ui, |ui| {
                            part_changed |= ui.selectable_value(&mut part.mode, Combine::Add, "Add").changed();
                            part_changed |= ui.selectable_value(&mut part.mode, Combine::Subtract, "Subtract").changed();
                            part_changed |= ui.selectable_value(&mut part.mode, Combine::Intersect, "Intersect").changed();
                        });
                }
                if ui.selectable_label(self.selected_part == k, part.shape.name()).clicked() {
                    self.selected_part = k;
                }
                part_changed |= ui.checkbox(&mut part.invert, "Invert").changed();
                if n_parts > 1 && ui.small_button("x").clicked() {
                    remove_part = Some(k);
                }
            });
        }
        if let Some(k) = remove_part {
            self.checkpoint();
            self.edits.masks[i].parts.remove(k);
            self.selected_part = 0;
            part_changed = true;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Add to mask:").weak());
            let mut add = None;
            for (n, s) in [
                ("Subject", Shape::Subject),
                ("Sky", Shape::Sky),
                ("Brush", Shape::Brush { strokes: vec![] }),
                ("Linear", Shape::Linear { p0: [0.5, 0.0], p1: [0.5, 0.45] }),
                ("Radial", Shape::Radial { center: [0.5, 0.5], radii: [0.25, 0.25], rotation: 0.0, feather: 0.5 }),
                ("Luminance", Shape::Luminance { lo: 0.7, hi: 1.0, softness: 0.1 }),
                ("Colour", Shape::ColorRange { color: [0.3, 0.5, 0.8], tolerance: 25.0 }),
            ] {
                if ui.small_button(n).clicked() {
                    add = Some(s);
                }
            }
            if let Some(s) = add {
                self.checkpoint();
                let is_color = matches!(s, Shape::ColorRange { .. });
                self.edits.masks[i].parts.push(MaskPart { shape: s, mode: Combine::Add, invert: false });
                self.selected_part = self.edits.masks[i].parts.len() - 1;
                self.picking_color = is_color;
                part_changed = true;
            }
        });
        // shape parameters
        let k = self.selected_part.min(self.edits.masks[i].parts.len().saturating_sub(1));
        if let Some(part) = self.edits.masks[i].parts.get_mut(k) {
            match &mut part.shape {
                Shape::Brush { strokes } => {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.brush_erase, false, "Paint");
                        ui.selectable_value(&mut self.brush_erase, true, "Erase");
                        if !strokes.is_empty() && ui.small_button("Clear strokes").clicked() {
                            strokes.clear();
                            part_changed = true;
                        }
                    });
                    ui.add(egui::Slider::new(&mut self.brush_size, 3.0..=600.0).logarithmic(true).text("Size ([ ])"));
                    ui.add(egui::Slider::new(&mut self.brush_hardness, 0.0..=1.0).text("Hardness"));
                    ui.add(egui::Slider::new(&mut self.brush_flow, 0.05..=1.0).text("Flow"));
                    ui.label(RichText::new("Paint on the photo. Hold Alt to erase.").weak().small());
                }
                Shape::Radial { feather, .. } => {
                    part_changed |= ui.add(egui::Slider::new(feather, 0.0..=1.0).text("Feather")).changed();
                    ui.label(RichText::new("Drag the centre or the edge handles; drag elsewhere to draw a new one.").weak().small());
                }
                Shape::Linear { .. } => {
                    ui.label(RichText::new("Drag across the photo: full effect where you start, none where you end.").weak().small());
                }
                Shape::Luminance { lo, hi, softness } => {
                    part_changed |= ui.add(egui::Slider::new(lo, 0.0..=1.0).text("From")).changed();
                    part_changed |= ui.add(egui::Slider::new(hi, 0.0..=1.0).text("To")).changed();
                    part_changed |= ui.add(egui::Slider::new(softness, 0.01..=0.5).text("Softness")).changed();
                }
                Shape::ColorRange { color, tolerance } => {
                    ui.horizontal(|ui| {
                        let c = Color32::from_rgb((color[0] * 255.0) as u8, (color[1] * 255.0) as u8, (color[2] * 255.0) as u8);
                        let (r, _) = ui.allocate_exact_size(vec2(20.0, 20.0), Sense::hover());
                        ui.painter().rect_filled(r, 3.0, c);
                        if ui.selectable_label(self.picking_color, "Pick colour from photo").clicked() {
                            self.picking_color = !self.picking_color;
                        }
                    });
                    part_changed |= ui.add(egui::Slider::new(tolerance, 1.0..=100.0).text("Range")).changed();
                }
                Shape::Subject | Shape::Sky => {
                    ui.label(RichText::new("Detected automatically. Combine with a brush (Subtract) to fix edges.").weak().small());
                }
            }
        }
        if part_changed {
            self.changed();
        }
        ui.separator();
        ui.label(RichText::new("Adjustments in this mask").strong());
        let layer = &mut self.edits.masks[i];
        let mut adj_changed = false;
        let mut start = false;
        ui.add(egui::TextEdit::singleline(&mut layer.name).desired_width(160.0));
        {
            let a = &mut layer.adj;
            for (label, v, r) in [
                ("Exposure", &mut a.exposure, -4.0..=4.0f32),
                ("Contrast", &mut a.contrast, -100.0..=100.0),
                ("Highlights", &mut a.highlights, -100.0..=100.0),
                ("Shadows", &mut a.shadows, -100.0..=100.0),
                ("Temperature", &mut a.temperature, -100.0..=100.0),
                ("Tint", &mut a.tint, -100.0..=100.0),
                ("Saturation", &mut a.saturation, -100.0..=100.0),
                ("Clarity", &mut a.clarity, -100.0..=100.0),
            ] {
                let dec = if label == "Exposure" { 2 } else { 0 };
                let resp = ui.add(egui::Slider::new(v, r).text(label).fixed_decimals(dec).trailing_fill(true));
                start |= resp.drag_started();
                if resp.double_clicked() {
                    *v = 0.0;
                    adj_changed = true;
                }
                adj_changed |= resp.changed();
            }
            adj_changed |= ui.add(egui::Slider::new(&mut layer.opacity, 0.0..=1.0).text("Amount")).changed();
        }
        if start {
            let snapshot = self.edits.clone();
            if self.history.last() != Some(&snapshot) {
                self.history.push(snapshot);
            }
        }
        if adj_changed {
            self.changed();
        }
    }

    // ------------------------------------------------------------------ canvas

    fn canvas(&mut self, ui: &mut Ui) {
        let (area, resp) = crate::view::canvas(ui);
        let ppp = ui.ctx().pixels_per_point();
        let Some(tex) = self.tex.clone() else {
            let msg = self.error.clone().or(self.status.clone()).unwrap_or_else(|| "Loading…".into());
            ui.painter().text(area.center(), egui::Align2::CENTER_CENTER, msg, egui::FontId::proportional(16.0), Color32::GRAY);
            return;
        };
        let size = self
            .full_size
            .map(|(w, h)| vec2(w as f32, h as f32))
            .unwrap_or(tex.resolution_vec2());
        let mask_mode = self.tool == Tool::Mask && self.selected_mask.is_some();
        let interacting = self.tool == Tool::Crop || mask_mode;
        if self.zoom.handle(ui, &resp, size, area, !interacting || ui.input(|i| i.key_down(Key::Space))) {
            self.last_zoom_change = Instant::now();
            self.tex_full = None;
        }
        let img_rect = self.zoom.image_rect(size, area, ppp);
        let show_full = self.tex_full.as_ref().filter(|(g, _)| *g == self.generation).map(|(_, t)| t.clone());
        if self.before && let Some(b) = self.tex_before.clone() {
            // split view: before on the left half
            let left = Rect::from_min_max(area.min, pos2(area.center().x, area.max.y));
            let right = Rect::from_min_max(pos2(area.center().x, area.min.y), area.max);
            paint_image(ui, &b, img_rect, left);
            paint_image(ui, show_full.as_ref().unwrap_or(&tex), img_rect, right);
            ui.painter().line_segment([pos2(area.center().x, area.min.y), pos2(area.center().x, area.max.y)], Stroke::new(1.0, Color32::WHITE));
            ui.painter().text(left.left_top() + vec2(10.0, 10.0), egui::Align2::LEFT_TOP, "Before", egui::FontId::proportional(14.0), Color32::WHITE);
            ui.painter().text(right.right_top() + vec2(-10.0, 10.0), egui::Align2::RIGHT_TOP, "After", egui::FontId::proportional(14.0), Color32::WHITE);
        } else {
            paint_image(ui, show_full.as_ref().unwrap_or(&tex), img_rect, area);
        }
        if !self.zoom.fit {
            let label = format!("{:.0}%{}", self.zoom.scale * 100.0, if show_full.is_some() { "" } else { " (rendering full size…)" });
            ui.painter().text(area.right_bottom() + vec2(-10.0, -10.0), egui::Align2::RIGHT_BOTTOM, label, egui::FontId::proportional(13.0), Color32::WHITE);
        }
        match self.tool {
            Tool::Crop => self.crop_overlay(ui, &resp, img_rect),
            Tool::Mask => self.mask_overlay(ui, &resp, img_rect),
            Tool::None => {
                if resp.double_clicked() {
                    self.zoom.toggle(size, area, ppp, resp.interact_pointer_pos());
                    self.last_zoom_change = Instant::now();
                }
            }
        }
    }

    fn crop_overlay(&mut self, ui: &mut Ui, resp: &egui::Response, img: Rect) {
        let r = self.edits.crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        let sr = Rect::from_min_max(to_screen([r[0], r[1]], img), to_screen([r[0] + r[2], r[1] + r[3]], img));
        let p = ui.painter();
        let shade = Color32::from_black_alpha(140);
        p.rect_filled(Rect::from_min_max(img.min, pos2(img.max.x, sr.min.y)), 0.0, shade);
        p.rect_filled(Rect::from_min_max(pos2(img.min.x, sr.max.y), img.max), 0.0, shade);
        p.rect_filled(Rect::from_min_max(pos2(img.min.x, sr.min.y), pos2(sr.min.x, sr.max.y)), 0.0, shade);
        p.rect_filled(Rect::from_min_max(pos2(sr.max.x, sr.min.y), pos2(img.max.x, sr.max.y)), 0.0, shade);
        p.rect_stroke(sr, 0.0, Stroke::new(1.5, Color32::WHITE), StrokeKind::Middle);
        for t in [1.0 / 3.0, 2.0 / 3.0] {
            let x = sr.min.x + sr.width() * t;
            let y = sr.min.y + sr.height() * t;
            p.line_segment([pos2(x, sr.min.y), pos2(x, sr.max.y)], Stroke::new(0.5, Color32::from_white_alpha(120)));
            p.line_segment([pos2(sr.min.x, y), pos2(sr.max.x, y)], Stroke::new(0.5, Color32::from_white_alpha(120)));
        }
        for c in [sr.left_top(), sr.right_top(), sr.left_bottom(), sr.right_bottom()] {
            p.rect_filled(Rect::from_center_size(c, vec2(10.0, 10.0)), 1.0, Color32::WHITE);
        }
        if resp.drag_started()
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let near = |a: f32, b: f32| (a - b).abs() < 12.0;
            let (l, rr, t, b) = (near(pos.x, sr.min.x), near(pos.x, sr.max.x), near(pos.y, sr.min.y), near(pos.y, sr.max.y));
            let inside_y = pos.y > sr.min.y - 12.0 && pos.y < sr.max.y + 12.0;
            let inside_x = pos.x > sr.min.x - 12.0 && pos.x < sr.max.x + 12.0;
            let grab = if (l || rr) && inside_y || (t || b) && inside_x {
                CropGrab::Edge { l: l && inside_y, r: rr && inside_y, t: t && inside_x, b: b && inside_x }
            } else if sr.contains(pos) {
                CropGrab::Move
            } else {
                CropGrab::New
            };
            self.checkpoint();
            self.crop_drag = Some((grab, r, pos));
        }
        if let Some((grab, start, p0)) = self.crop_drag {
            if resp.dragged()
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let d = [(pos.x - p0.x) / img.width(), (pos.y - p0.y) / img.height()];
                let mut n = start;
                match grab {
                    CropGrab::Move => {
                        n[0] = (start[0] + d[0]).clamp(0.0, 1.0 - start[2]);
                        n[1] = (start[1] + d[1]).clamp(0.0, 1.0 - start[3]);
                    }
                    CropGrab::Edge { l, r, t, b } => {
                        let (mut x0, mut y0, mut x1, mut y1) = (start[0], start[1], start[0] + start[2], start[1] + start[3]);
                        if l {
                            x0 = (x0 + d[0]).clamp(0.0, x1 - 0.03);
                        }
                        if r {
                            x1 = (x1 + d[0]).clamp(x0 + 0.03, 1.0);
                        }
                        if t {
                            y0 = (y0 + d[1]).clamp(0.0, y1 - 0.03);
                        }
                        if b {
                            y1 = (y1 + d[1]).clamp(y0 + 0.03, 1.0);
                        }
                        n = [x0, y0, x1 - x0, y1 - y0];
                        if self.crop_aspect.is_some() {
                            n = self.fit_aspect(n);
                        }
                    }
                    CropGrab::New => {
                        let a = to_norm(p0, img);
                        let b = to_norm(pos, img);
                        let (x0, x1) = (a[0].min(b[0]).clamp(0.0, 1.0), a[0].max(b[0]).clamp(0.0, 1.0));
                        let (y0, y1) = (a[1].min(b[1]).clamp(0.0, 1.0), a[1].max(b[1]).clamp(0.0, 1.0));
                        if x1 - x0 > 0.02 && y1 - y0 > 0.02 {
                            n = [x0, y0, x1 - x0, y1 - y0];
                            if self.crop_aspect.is_some() {
                                n = self.fit_aspect(n);
                            }
                        }
                    }
                }
                let full = n[2] > 0.999 && n[3] > 0.999;
                self.edits.crop = if full { None } else { Some(n) };
                self.changed();
            }
            if resp.drag_stopped() {
                self.crop_drag = None;
            }
        }
        if resp.double_clicked() {
            self.tool = Tool::None;
        }
    }

    fn mask_overlay(&mut self, ui: &mut Ui, resp: &egui::Response, img: Rect) {
        let Some(i) = self.selected_mask.filter(|&i| i < self.edits.masks.len()) else {
            return;
        };
        let k = self.selected_part.min(self.edits.masks[i].parts.len().saturating_sub(1));
        let hover = resp.hover_pos();
        let alt = ui.input(|inp| inp.modifiers.alt);
        let painter = ui.painter().with_clip_rect(img.expand(20.0));
        let handle = |p: Pos2| Rect::from_center_size(p, vec2(12.0, 12.0));
        let long_px = img.width().max(img.height());
        let Some(part) = self.edits.masks[i].parts.get(k).cloned() else { return };

        if self.picking_color {
            if let Some(h) = hover {
                painter.circle_stroke(h, 8.0, Stroke::new(1.5, Color32::WHITE));
            }
            if resp.clicked()
                && let (Some(pos), Some(imgc)) = (resp.interact_pointer_pos(), self.last_img.as_ref())
            {
                let n = to_norm(pos, img);
                let x = ((n[0] * imgc.width() as f32) as usize).min(imgc.width() - 1);
                let y = ((n[1] * imgc.height() as f32) as usize).min(imgc.height() - 1);
                let c = imgc.pixels()[y * imgc.width() + x];
                self.history.push(self.edits.clone());
                if let Shape::ColorRange { color, .. } = &mut self.edits.masks[i].parts[k].shape {
                    *color = [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0];
                }
                // the overlay paints the photo red; sampling again would pick the overlay
                self.picking_color = false;
                self.changed();
            }
            return;
        }

        match part.shape {
            Shape::Brush { .. } => {
                let r_screen = self.brush_size * long_px / 2000.0;
                if let Some(h) = hover {
                    painter.circle_stroke(h, r_screen, Stroke::new(1.0, Color32::WHITE));
                    painter.circle_stroke(h, r_screen * self.brush_hardness.max(0.05), Stroke::new(0.5, Color32::from_white_alpha(140)));
                }
                if resp.drag_started()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    self.checkpoint();
                    let stroke = BrushStroke {
                        points: vec![to_norm(pos, img)],
                        radius: self.brush_size,
                        hardness: self.brush_hardness,
                        flow: self.brush_flow,
                        erase: self.brush_erase || alt,
                    };
                    if let Shape::Brush { strokes } = &mut self.edits.masks[i].parts[k].shape {
                        strokes.push(stroke);
                    }
                    self.painting = true;
                    self.changed();
                }
                if self.painting && resp.dragged()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    let n = to_norm(pos, img);
                    if let Shape::Brush { strokes } = &mut self.edits.masks[i].parts[k].shape
                        && let Some(s) = strokes.last_mut()
                    {
                        let last = *s.points.last().unwrap();
                        let dist = ((n[0] - last[0]) * img.width()).hypot((n[1] - last[1]) * img.height());
                        if dist > 3.0 {
                            s.points.push(n);
                            self.changed();
                        }
                    }
                }
                if resp.drag_stopped() {
                    self.painting = false;
                }
                if resp.clicked()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    self.checkpoint();
                    if let Shape::Brush { strokes } = &mut self.edits.masks[i].parts[k].shape {
                        strokes.push(BrushStroke {
                            points: vec![to_norm(pos, img)],
                            radius: self.brush_size,
                            hardness: self.brush_hardness,
                            flow: self.brush_flow,
                            erase: self.brush_erase || alt,
                        });
                    }
                    self.changed();
                }
            }
            Shape::Linear { p0, p1 } => {
                let (s0, s1) = (to_screen(p0, img), to_screen(p1, img));
                let dir = (s1 - s0).normalized();
                let perp = vec2(-dir.y, dir.x) * long_px;
                for (s, w) in [(s0, 2.0), (s1, 1.0)] {
                    painter.line_segment([s - perp, s + perp], Stroke::new(w, Color32::WHITE));
                }
                painter.line_segment([s0, s1], Stroke::new(1.0, Color32::from_white_alpha(160)));
                painter.rect_filled(handle(s0), 2.0, Color32::WHITE);
                painter.rect_filled(handle(s1), 2.0, Color32::LIGHT_GRAY);
                if resp.drag_started()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    self.checkpoint();
                    self.handle_drag = Some(if handle(s0).expand(4.0).contains(pos) {
                        Handle::LinearP0
                    } else if handle(s1).expand(4.0).contains(pos) {
                        Handle::LinearP1
                    } else {
                        if let Shape::Linear { p0, p1 } = &mut self.edits.masks[i].parts[k].shape {
                            *p0 = to_norm(pos, img);
                            *p1 = *p0;
                        }
                        Handle::LinearNew
                    });
                }
                if let Some(h) = self.handle_drag
                    && resp.dragged()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    let n = to_norm(pos, img);
                    if let Shape::Linear { p0, p1 } = &mut self.edits.masks[i].parts[k].shape {
                        match h {
                            Handle::LinearP0 => *p0 = n,
                            Handle::LinearP1 | Handle::LinearNew => *p1 = n,
                            _ => {}
                        }
                    }
                    self.changed();
                }
                if resp.drag_stopped() {
                    self.handle_drag = None;
                }
            }
            Shape::Radial { center, radii, rotation, .. } => {
                let c = to_screen(center, img);
                let (rx, ry) = (radii[0] * img.width(), radii[1] * img.height());
                let (s, co) = rotation.to_radians().sin_cos();
                let pts: Vec<Pos2> = (0..=64)
                    .map(|t| {
                        let a = t as f32 / 64.0 * std::f32::consts::TAU;
                        let (u, v) = (a.cos() * rx, a.sin() * ry);
                        c + vec2(u * co - v * s, u * s + v * co)
                    })
                    .collect();
                painter.add(egui::Shape::line(pts, Stroke::new(1.5, Color32::WHITE)));
                let hx = c + vec2(rx * co, rx * s);
                let hy = c + vec2(-ry * s, ry * co);
                for h in [c, hx, hy] {
                    painter.rect_filled(handle(h), 2.0, Color32::WHITE);
                }
                if resp.drag_started()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    self.checkpoint();
                    self.handle_drag = Some(if handle(hx).expand(4.0).contains(pos) {
                        Handle::RadialRx
                    } else if handle(hy).expand(4.0).contains(pos) {
                        Handle::RadialRy
                    } else if handle(c).expand(8.0).contains(pos) || (pos - c).length() < rx.min(ry) * 0.5 {
                        Handle::RadialCenter
                    } else {
                        if let Shape::Radial { center, radii, .. } = &mut self.edits.masks[i].parts[k].shape {
                            *center = to_norm(pos, img);
                            *radii = [0.01, 0.01];
                        }
                        Handle::RadialNew
                    });
                }
                if let Some(h) = self.handle_drag
                    && resp.dragged()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    let d = resp.drag_delta();
                    if let Shape::Radial { center, radii, .. } = &mut self.edits.masks[i].parts[k].shape {
                        let c = to_screen(*center, img);
                        match h {
                            Handle::RadialCenter => {
                                center[0] += d.x / img.width();
                                center[1] += d.y / img.height();
                            }
                            Handle::RadialRx => radii[0] = ((pos - c).length() / img.width()).max(0.005),
                            Handle::RadialRy => radii[1] = ((pos - c).length() / img.height()).max(0.005),
                            Handle::RadialNew => {
                                radii[0] = ((pos.x - c.x).abs() / img.width()).max(0.005);
                                radii[1] = ((pos.y - c.y).abs() / img.height()).max(0.005);
                            }
                            _ => {}
                        }
                    }
                    self.changed();
                }
                if resp.drag_stopped() {
                    self.handle_drag = None;
                }
            }
            _ => {}
        }
    }
}

#[allow(dead_code)]
fn _plane_unused(_: Plane, _: Vec2, _: fn(Vec2, Rect) -> Rect) {
    let _ = fit_rect;
}
