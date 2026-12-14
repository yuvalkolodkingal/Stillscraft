//! The application window: library panel, grid, loupe, survey, develop, export.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, unbounded};
use egui::{Color32, ColorImage, Key, Modifiers, RichText, TextureHandle, TextureOptions, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use crate::develop::Develop;
use crate::export;
use crate::jobs::{Done, Job, JobKind, Pool};
use crate::library::{Change, Entry, Filter, FlagFilter, Library, SortBy};
use crate::sidecar::{Flag, Label};
use crate::view::{Zoom, paint_image};

mod ai;
mod brain_ui;
mod panels;
mod manage_ui;
mod process_ui;
mod stats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Grid,
    Loupe,
    Survey,
    Develop,
}

const LOUPE_EDGE: u32 = 2560;
const MAX_THUMB_TEXTURES: usize = 900;
const MAX_LOUPE_TEXTURES: usize = 7;

#[derive(Serialize, Deserialize, Default)]
struct Persist {
    folders: Vec<PathBuf>,
    auto_advance: bool,
    thumb_size: f32,
    export: Option<ExportPersist>,
    #[serde(default)]
    no_xmp: bool,
    #[serde(default)]
    newest_first: bool,
    #[serde(default)]
    brain: brain_ui::BrainPersist,
}

#[derive(Serialize, Deserialize, Clone)]
struct ExportPersist {
    formats: Vec<String>,
    quality: u8,
    sixteen_bit: bool,
    long_edge: Option<u32>,
    folder: PathBuf,
    template: String,
    metadata: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExportScope {
    Current,
    Selected,
    Picks,
    Filtered,
}

struct ExportUi {
    open: bool,
    settings: export::Settings,
    scope: ExportScope,
    resize: bool,
    edge: u32,
    progress: Arc<Mutex<export::Progress>>,
    cancel: Arc<AtomicBool>,
    running: bool,
}

pub struct StillscraftApp {
    // fields are used by the panels in app_panels.rs
    lib: Library,
    pool: Pool,
    view: View,
    order: Vec<usize>,
    /// where each id sits in `order` (rebuilt with it), so finding a photo's place isn't a scan
    order_pos: HashMap<usize, usize>,
    /// background thumbnail building has done everything before this place in `order`
    backfill_next: usize,
    order_dirty: bool,
    stats: stats::PanelStats,
    cursor: Option<usize>,
    selection: BTreeSet<usize>,
    anchor: Option<usize>,
    filter: Filter,
    sort: SortBy,
    thumb_size: f32,
    auto_advance: bool,
    thumbs: HashMap<usize, TextureHandle>,
    thumb_lru: VecDeque<usize>,
    loupe: HashMap<usize, (TextureHandle, (u32, u32))>,
    loupe_lru: VecDeque<usize>,
    full: Option<(usize, TextureHandle)>,
    failed: HashMap<(usize, JobKind), String>,
    undo: Vec<Vec<Change>>,
    redo: Vec<Vec<Change>>,
    zoom: Zoom,
    toast: Option<(String, Instant)>,
    scan_rx: Receiver<(PathBuf, Vec<Entry>)>,
    scan_tx: crossbeam_channel::Sender<(PathBuf, Vec<Entry>)>,
    regroup_pending: bool,
    last_regroup: Instant,
    regroup_cost: Duration,
    scanning: usize,
    meta_pending: usize,
    last_sort: Instant,
    develop: Option<Develop>,
    export: ExportUi,
    show_help: bool,
    visible: HashSet<usize>,
    scroll_to_cursor: bool,
    clipboard_edits: Option<crate::edits::Edits>,
    /// Grid columns in the last frame (arrow keys move by a row).
    pub last_grid_cols: usize,
    /// `STILLSCRAFT_VIEW=loupe|compare|develop` opens that view once photos are loaded.
    start_view: Option<View>,
    ai: ai::AiUi,
    brain: brain_ui::BrainUi,
    cull: CullUi,
    /// photos whose thumbnails show a person's face in the People list
    people_covers: HashSet<usize>,
    renaming: Option<(usize, String)>,
    spray: Option<process_ui::Spray>,
    spray_pending: BTreeSet<usize>,
    spray_keyword: String,
    keyword_input: String,
    process: process_ui::ProcessUi,
    collections: Vec<crate::collections::Collection>,
    active_collection: Option<usize>,
    new_collection: String,
    manage: manage_ui::ManageUi,
    ctx: egui::Context,
    /// folders created in the app that hold no photos yet (shown in the folder tree)
    extra_folders: BTreeSet<PathBuf>,
    /// expanded folders in the folder tree
    open_folders: HashSet<PathBuf>,
}

struct CullUi {
    selectivity: f32,
    use_target: bool,
    target: usize,
}

fn to_color_image(img: &image::RgbImage) -> ColorImage {
    ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw())
}

fn tex_options() -> TextureOptions {
    TextureOptions { mipmap_mode: Some(egui::TextureFilter::Linear), ..TextureOptions::LINEAR }
}

pub fn stars(r: u8) -> String {
    (0..5).map(|i| if i < r { '★' } else { '·' }).collect()
}

fn label_color(l: Label) -> Color32 {
    let [r, g, b] = l.rgb();
    Color32::from_rgb(r, g, b)
}

impl StillscraftApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let ctx = cc.egui_ctx.clone();
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).saturating_sub(1).clamp(2, 12);
        let pool = Pool::new(threads, move || ctx.request_repaint());
        let persist: Persist = cc.storage.and_then(|s| eframe::get_value(s, eframe::APP_KEY)).unwrap_or_default();
        let (scan_tx, scan_rx) = unbounded();
        let mut settings = export::Settings::default();
        if let Some(p) = &persist.export {
            settings.formats = p
                .formats
                .iter()
                .filter_map(|f| export::Format::ALL.iter().copied().find(|x| x.ext() == f))
                .collect();
            if settings.formats.is_empty() {
                settings.formats = vec![export::Format::Jpeg];
            }
            settings.quality = p.quality;
            settings.sixteen_bit = p.sixteen_bit;
            settings.long_edge = p.long_edge;
            settings.folder = p.folder.clone();
            settings.template = p.template.clone();
            settings.metadata = p.metadata;
        }
        let resize = settings.long_edge.is_some();
        let edge = settings.long_edge.unwrap_or(2048);
        let mut app = StillscraftApp {
            lib: Library::default(),
            pool,
            view: View::Grid,
            order: Vec::new(),
            order_pos: HashMap::new(),
            stats: Default::default(),
            backfill_next: 0,
            order_dirty: true,
            cursor: None,
            selection: BTreeSet::new(),
            anchor: None,
            filter: Filter::default(),
            sort: if persist.newest_first { SortBy::Newest } else { SortBy::CaptureTime },
            thumb_size: if persist.thumb_size > 60.0 { persist.thumb_size } else { 170.0 },
            auto_advance: persist.auto_advance,
            thumbs: HashMap::new(),
            thumb_lru: VecDeque::new(),
            loupe: HashMap::new(),
            loupe_lru: VecDeque::new(),
            full: None,
            failed: HashMap::new(),
            undo: Vec::new(),
            redo: Vec::new(),
            zoom: Zoom::default(),
            toast: None,
            scan_rx,
            scan_tx,
            scanning: 0,
            meta_pending: 0,
            last_sort: Instant::now(),
            manage: Default::default(),
            ctx: cc.egui_ctx.clone(),
            extra_folders: BTreeSet::new(),
            open_folders: HashSet::new(),
            regroup_pending: false,
            last_regroup: Instant::now(),
            regroup_cost: Duration::ZERO,
            develop: None,
            export: ExportUi {
                open: false,
                settings,
                scope: ExportScope::Selected,
                resize,
                edge,
                progress: Arc::new(Mutex::new(export::Progress::default())),
                cancel: Arc::new(AtomicBool::new(false)),
                running: false,
            },
            show_help: false,
            visible: HashSet::new(),
            scroll_to_cursor: false,
            clipboard_edits: None,
            last_grid_cols: 1,
            start_view: match std::env::var("STILLSCRAFT_VIEW").as_deref() {
                Ok("loupe") => Some(View::Loupe),
                Ok("compare") => Some(View::Survey),
                Ok("develop") => Some(View::Develop),
                _ => None,
            },
            ai: ai::AiUi::default(),
            brain: brain_ui::BrainUi { persist: persist.brain.clone(), ..Default::default() },
            cull: CullUi { selectivity: 0.5, use_target: false, target: 50 },
            people_covers: HashSet::new(),
            renaming: None,
            spray: None,
            spray_pending: BTreeSet::new(),
            spray_keyword: String::new(),
            keyword_input: String::new(),
            process: process_ui::ProcessUi::default(),
            collections: crate::collections::load(),
            active_collection: None,
            new_collection: String::new(),
        };
        crate::library::WRITE_XMP.store(!persist.no_xmp, std::sync::atomic::Ordering::Relaxed);
        app.lib.style = crate::cull::Style::load();
        app.lib.people_db = crate::people::PeopleDb::load();
        app.start_brain();
        // folders from the last session, plus any given on the command line
        let mut folders = persist.folders;
        for a in std::env::args().skip(1) {
            let p = PathBuf::from(a);
            if p.is_dir() {
                folders.push(p);
            } else if p.is_file()
                && let Some(parent) = p.parent()
            {
                // "Open with Stillscraft" on a photo opens its folder
                folders.push(parent.to_path_buf());
            }
        }
        for f in folders {
            app.add_folder(f);
        }
        app
    }

    fn toast(&mut self, s: impl Into<String>) {
        self.toast = Some((s.into(), Instant::now()));
    }

    pub fn add_folder(&mut self, folder: PathBuf) {
        if self.lib.folders.contains(&folder) {
            return;
        }
        self.lib.folders.push(folder.clone());
        self.scan(folder);
    }

    fn scan(&mut self, folder: PathBuf) {
        self.scanning += 1;
        let tx = self.scan_tx.clone();
        std::thread::spawn(move || {
            // reading thousands of sidecars is slow on some disks: do it here, not on the UI thread
            let files = crate::library::scan_folder(&folder);
            let built = crate::library::build_entries(files, 0);
            let _ = tx.send((folder, built));
        });
    }

    fn job(&self, e: &Entry, kind: JobKind) -> Job {
        Job {
            id: e.id,
            kind,
            preview_src: e.preview_source().to_path_buf(),
            primary: e.primary.clone(),
            edited: e.edited,
            max_edge: LOUPE_EDGE,
        }
    }

    // ------------------------------------------------------------------ background results

    fn poll(&mut self, ctx: &egui::Context) {
        while let Ok((folder, built)) = self.scan_rx.try_recv() {
            self.scanning = self.scanning.saturating_sub(1);
            if !self.lib.folders.contains(&folder) {
                continue;
            }
            let before: HashSet<usize> = self.lib.entries.iter().map(|e| e.id).collect();
            let n = self.lib.add_entries(built);
            let new: Vec<Job> = self.lib.entries.iter().filter(|e| !before.contains(&e.id)).map(|e| self.job(e, JobKind::Meta)).collect();
            for (i, j) in new.into_iter().enumerate() {
                self.pool.request(j, 1_000_000 + i as i64);
                self.meta_pending += 1;
            }
            self.order_dirty = true;
            self.toast(format!("{n} photos added from {}", folder.display()));
        }
        let gen_now = self.pool.generation();
        let mut regroup = false;
        let mut budget = 24; // texture uploads per frame, keeps scrolling smooth
        while budget > 0 {
            let Ok((generation, done)) = self.pool.rx.try_recv() else { break };
            if generation != gen_now {
                continue;
            }
            match done {
                Done::Meta { id, meta } => {
                    self.meta_pending = self.meta_pending.saturating_sub(1);
                    if let Some(e) = self.lib.get_mut(id) {
                        e.meta = Some(meta);
                    }
                }
                Done::Thumb { id, img, metrics } => {
                    if let Some(e) = self.lib.get_mut(id)
                        && metrics.is_some()
                    {
                        e.metrics = metrics;
                        regroup = true;
                    }
                    if self.visible.contains(&id) || self.cursor == Some(id) || self.people_covers.contains(&id) {
                        budget -= 1;
                        let tex = ctx.load_texture(format!("t{id}"), to_color_image(&img), tex_options());
                        self.thumbs.insert(id, tex);
                        self.thumb_lru.retain(|&x| x != id);
                        self.thumb_lru.push_back(id);
                        // Evict the oldest that aren't on screen. Visible ones go back in the queue; the
                        // old loop dropped them from it for good and, once the queue ran dry with the
                        // cache still full, spun forever and froze the app.
                        let mut tries = self.thumb_lru.len();
                        while self.thumbs.len() > MAX_THUMB_TEXTURES && tries > 0 {
                            tries -= 1;
                            let Some(old) = self.thumb_lru.pop_front() else { break };
                            if self.visible.contains(&old) || old == id {
                                self.thumb_lru.push_back(old);
                            } else {
                                self.thumbs.remove(&old);
                                self.pool.forget(old, JobKind::Thumb);
                            }
                        }
                    }
                }
                Done::Fingerprint { id, fp, model } => self.on_fingerprint(id, fp, model),
                Done::Loupe { id, img, full_size, full } => {
                    budget -= 4;
                    let tex = ctx.load_texture(format!("l{id}{}", if full { "f" } else { "" }), to_color_image(&img), tex_options());
                    if full {
                        self.full = Some((id, tex));
                    } else {
                        self.loupe.insert(id, (tex, full_size));
                        self.loupe_lru.retain(|&x| x != id);
                        self.loupe_lru.push_back(id);
                        while self.loupe.len() > MAX_LOUPE_TEXTURES {
                            let Some(old) = self.loupe_lru.pop_front() else { break };
                            self.loupe.remove(&old);
                            self.pool.forget(old, JobKind::Loupe);
                        }
                    }
                }
                Done::Failed { id, kind, error } => {
                    if kind == JobKind::Meta {
                        self.meta_pending = self.meta_pending.saturating_sub(1);
                    }
                    self.failed.insert((id, kind), error);
                }
            }
        }
        // sort by capture time once metadata arrives (at most twice a second while loading)
        if self.meta_pending == 0 && self.last_sort.elapsed() > Duration::from_millis(500) && self.order_dirty {
            if self.lib.sort_only(self.sort) {
                self.regroup_pending = true;
            }
            self.last_sort = Instant::now();
        }
        if regroup {
            self.regroup_pending = true;
        }
        // regrouping looks at the whole library (bursts, duplicates, people): while thumbnails stream
        // in, do it now and then, not every frame, so big libraries stay smooth
        if self.regroup_pending && self.last_regroup.elapsed() > (self.regroup_cost * 8).max(Duration::from_millis(1500)) {
            let t = Instant::now();
            self.lib.regroup();
            self.regroup_cost = t.elapsed();
            self.last_regroup = Instant::now();
            self.regroup_pending = false;
            self.order_dirty = true;
            self.last_sort = Instant::now();
        } else if self.regroup_pending {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
        self.poll_brain();
        for err in crate::sidecar::take_errors().into_iter().take(1) {
            self.toast(format!("Could not save: {err}"));
        }
        if self.order_dirty {
            self.rebuild_order();
        }
        if self.cursor.is_some() && self.scanning == 0 && self.meta_pending == 0
            && let Some(v) = self.start_view.take()
        {
            self.set_view(v);
        }
    }

    fn rebuild_order(&mut self) {
        let old = std::mem::take(&mut self.order);
        self.order = self.lib.entries.iter().filter(|e| self.filter.matches_with(e, &self.lib.people)).map(|e| e.id).collect();
        if self.sort == SortBy::Newest {
            self.order.reverse();
        }
        self.order_dirty = false;
        self.order_pos = self.order.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        self.backfill_next = 0;
        self.stats.invalidate();
        let set: HashSet<usize> = self.order.iter().copied().collect();
        self.selection.retain(|id| set.contains(id));
        match self.cursor {
            Some(c) if set.contains(&c) => {}
            Some(c) => {
                // the current photo was filtered out: move to the next one that is still shown
                let pos = old.iter().position(|&x| x == c).unwrap_or(0);
                self.cursor = old[pos..].iter().chain(old[..pos].iter().rev()).find(|id| set.contains(id)).copied();
            }
            None => self.cursor = self.order.first().copied(),
        }
    }

    fn cursor_index(&self) -> Option<usize> {
        self.cursor.and_then(|c| self.pos_of(c))
    }

    /// Place of `id` in `order`.
    pub(super) fn pos_of(&self, id: usize) -> Option<usize> {
        match self.order_pos.get(&id) {
            Some(&p) if self.order.get(p) == Some(&id) => Some(p),
            // `order` was swapped for a moment (Process narrows it): fall back to a scan
            _ => self.order.iter().position(|&x| x == id),
        }
    }

    fn move_cursor(&mut self, delta: isize, extend: bool) {
        if self.order.is_empty() {
            return;
        }
        let i = self.cursor_index().unwrap_or(0) as isize;
        let j = (i + delta).clamp(0, self.order.len() as isize - 1) as usize;
        self.set_cursor(self.order[j], extend);
    }

    fn set_cursor(&mut self, id: usize, extend: bool) {
        if extend {
            let a = self.anchor.or(self.cursor).unwrap_or(id);
            let (ia, ib) = (
                self.pos_of(a).unwrap_or(0),
                self.pos_of(id).unwrap_or(0),
            );
            let (lo, hi) = (ia.min(ib), ia.max(ib));
            self.selection = self.order[lo..=hi].iter().copied().collect();
            self.anchor = Some(a);
        } else {
            self.selection.clear();
            self.selection.insert(id);
            self.anchor = Some(id);
        }
        if self.cursor != Some(id) {
            self.zoom.fit = true;
            if let Some(d) = &mut self.develop {
                d.request_close();
            }
        }
        self.cursor = Some(id);
        self.scroll_to_cursor = true;
    }

    /// Photos a rating/flag/label key applies to: the selection in the grid, the current photo elsewhere.
    fn targets(&self) -> Vec<usize> {
        if self.view == View::Grid && self.selection.len() > 1 {
            self.selection.iter().copied().collect()
        } else {
            self.cursor.into_iter().collect()
        }
    }

    fn apply(&mut self, rating: Option<u8>, flag: Option<Flag>, label: Option<Label>, advance: bool) {
        let ids = self.targets();
        if ids.is_empty() {
            return;
        }
        // a label key on a photo that already has that label clears it (Lightroom behaviour)
        let label = label.map(|l| {
            if ids.iter().all(|id| self.lib.get(*id).is_some_and(|e| e.label == l)) { Label::None } else { l }
        });
        let (undo, errors) = self.lib.apply(&ids, rating, flag.map(|f| (f, "user")), label);
        if rating.is_some() || flag.is_some() {
            self.record_flags(&ids);
        }
        self.undo.push(undo);
        self.redo.clear();
        if let Some(e) = errors.first() {
            self.toast(format!("Could not save: {e}"));
        } else {
            let what = match (rating, flag, label) {
                (Some(r), _, _) => format!("Rating {}", stars(r)),
                (_, Some(Flag::Pick), _) => "Picked".into(),
                (_, Some(Flag::Reject), _) => "Rejected".into(),
                (_, Some(Flag::None), _) => "Unflagged".into(),
                (_, _, Some(Label::None)) => "Label cleared".into(),
                (_, _, Some(l)) => format!("Label {}", l.name().unwrap_or("")),
                _ => String::new(),
            };
            let n = ids.len();
            self.toast(if n > 1 { format!("{what} ({n} photos)") } else { what });
        }
        self.order_dirty = true;
        if advance && ids.len() == 1 {
            self.move_cursor(1, false);
        }
    }

    /// Add your own picks, rejects and ratings to the training history, with their burst.
    fn record_flags(&self, ids: &[usize]) {
        let mut by_group: HashMap<usize, Vec<PathBuf>> = HashMap::new();
        let wanted: HashSet<usize> = ids.iter().filter_map(|id| self.lib.get(*id).map(|e| e.burst)).collect();
        for e in &self.lib.entries {
            if wanted.contains(&e.burst) {
                by_group.entry(e.burst).or_default().push(e.primary.clone());
            }
        }
        let t = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();
        let recs = ids
            .iter()
            .filter_map(|id| self.lib.get(*id))
            .map(|e| crate::training::FlagRecord {
                time: t.clone(),
                photo: e.primary.clone(),
                preview: e.preview_source().to_path_buf(),
                flag: crate::training::flag_name(e.flag).into(),
                rating: e.rating,
                group: by_group.get(&e.burst).filter(|g| g.len() > 1).cloned().unwrap_or_default(),
                source: "user".into(),
            })
            .collect();
        crate::training::record_flags(recs);
    }

    fn undo(&mut self, redo: bool) {
        let (from, to) = if redo { (&mut self.redo, &mut self.undo) } else { (&mut self.undo, &mut self.redo) };
        if let Some(changes) = from.pop() {
            let current: Vec<Change> = changes
                .iter()
                .filter_map(|c| self.lib.snapshot(c.id))
                .collect();
            to.push(current);
            let errs = self.lib.restore(&changes);
            // the history must not keep a flag you took back (smart cull's flags are never recorded)
            let mine: Vec<usize> = changes
                .iter()
                .map(|c| c.id)
                .filter(|id| self.lib.get(*id).is_some_and(|e| e.flag_source.as_deref().is_none_or(|s| s == "user")))
                .collect();
            self.record_flags(&mine);
            self.order_dirty = true;
            self.toast(if errs.is_empty() { if redo { "Redone" } else { "Undone" }.to_string() } else { errs[0].clone() });
        }
    }

    /// Smart cull over the photos shown: picks the best frame of each group, marks highlights
    /// (pick + 5 stars), rejects blurry, closed-eye, badly exposed and duplicate frames. Photos you
    /// flagged yourself are never touched.
    fn smart_cull(&mut self) {
        if self.regroup_pending {
            self.lib.regroup();
            self.regroup_pending = false;
        }
        let ids: Vec<usize> = self.order.clone();
        let assess: Vec<Option<crate::cull::Assessment>> = ids.iter().map(|id| self.lib.get(*id).and_then(|e| e.assess.clone())).collect();
        let target = self.cull.use_target.then_some(self.cull.target);
        let d = crate::cull::decide(&assess, self.cull.selectivity, target);
        let mine = |e: &Entry| e.flag != Flag::None && !matches!(e.flag_source.as_deref(), Some("cull") | Some("ai"));
        let (mut picks, mut highs, mut rejects, mut clear) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (id, dec) in ids.iter().zip(d) {
            let Some(e) = self.lib.get(*id) else { continue };
            if mine(e) {
                continue;
            }
            match dec {
                crate::cull::Decision::Pick => picks.push(*id),
                crate::cull::Decision::Highlight => highs.push(*id),
                crate::cull::Decision::Reject => rejects.push(*id),
                crate::cull::Decision::Leave => {
                    if e.flag != Flag::None {
                        clear.push(*id);
                    }
                }
            }
        }
        let mut undo = Vec::new();
        undo.extend(self.lib.apply(&picks, None, Some((Flag::Pick, "cull")), None).0);
        let unrated: Vec<usize> = highs.iter().copied().filter(|id| self.lib.get(*id).is_some_and(|e| e.rating == 0 || e.rating == 5)).collect();
        undo.extend(self.lib.apply(&unrated, Some(5), Some((Flag::Pick, "cull")), None).0);
        let rated: Vec<usize> = highs.iter().copied().filter(|id| !unrated.contains(id)).collect();
        undo.extend(self.lib.apply(&rated, None, Some((Flag::Pick, "cull")), None).0);
        undo.extend(self.lib.apply(&rejects, None, Some((Flag::Reject, "cull")), None).0);
        undo.extend(self.lib.apply(&clear, None, Some((Flag::None, "cull")), None).0);
        if !undo.is_empty() {
            self.undo.push(undo);
            self.redo.clear();
        }
        self.order_dirty = true;
        self.toast(format!(
            "Smart cull: {} selected ({} highlights), {} rejected (Ctrl+Z undoes)",
            picks.len() + highs.len(),
            highs.len(),
            rejects.len()
        ));
    }

    /// Learn from the picks and rejects you made yourself.
    fn learn_style(&mut self) {
        let mut foc: Vec<f32> = self.lib.entries.iter().filter_map(|e| e.metrics.as_ref().map(|m| m.sharp_peak)).collect();
        foc.sort_by(|a, b| a.total_cmp(b));
        let typical = foc.get(foc.len() / 2).copied().unwrap_or(1.0);
        let data: Vec<([f32; 8], bool)> = self
            .lib
            .entries
            .iter()
            .filter(|e| e.flag != Flag::None && e.flag_source.as_deref().is_none_or(|s| s == "user"))
            .filter_map(|e| {
                let m = e.metrics.as_ref()?;
                let rel = e.assess.as_ref().map(|a| a.rel_focus).unwrap_or(1.0);
                Some((crate::cull::features(m, rel, typical), e.flag == Flag::Pick))
            })
            .collect();
        match crate::cull::Style::train(&data) {
            Some(st) => {
                let n = st.samples;
                let _ = st.save();
                self.lib.style = st;
                self.lib.regroup();
                self.order_dirty = true;
                self.toast(format!("Learned your taste from {n} of your own picks and rejects"));
            }
            None => self.toast("Flag at least 12 photos yourself (some picks, some rejects) first"),
        }
    }

    /// Flag suggested rejects that have no flag yet (marked as coming from the cull, not you).
    fn apply_suggestions(&mut self) {
        let ids: Vec<usize> = self
            .order
            .iter()
            .filter(|id| self.lib.get(**id).is_some_and(|e| e.flag == Flag::None && e.suggestion.as_ref().is_some_and(|s| s.reject)))
            .copied()
            .collect();
        if ids.is_empty() {
            self.toast("No suggested rejects among unflagged photos");
            return;
        }
        let (undo, _) = self.lib.apply(&ids, None, Some((Flag::Reject, "cull")), None);
        self.undo.push(undo);
        self.order_dirty = true;
        self.toast(format!("Marked {} suggested rejects (Ctrl+Z to undo)", ids.len()));
    }

    // ------------------------------------------------------------------ keyboard

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() || self.manage_modal() {
            return;
        }
        let events = ctx.input(|i| i.events.clone());
        for ev in events {
            let egui::Event::Key { key, pressed: true, modifiers, repeat, .. } = ev else { continue };
            let m: Modifiers = modifiers;
            let advance = m.shift || self.auto_advance;
            if self.view == View::Develop
                && let Some(d) = &mut self.develop
                && d.handle_key(key, m)
            {
                continue;
            }
            match key {
                Key::ArrowRight => self.move_cursor(1, m.shift && self.view == View::Grid),
                Key::ArrowLeft => self.move_cursor(-1, m.shift && self.view == View::Grid),
                Key::ArrowDown if self.view == View::Grid => {
                    let cols = self.grid_cols();
                    self.move_cursor(cols as isize, m.shift)
                }
                Key::ArrowUp if self.view == View::Grid => {
                    let cols = self.grid_cols();
                    self.move_cursor(-(cols as isize), m.shift)
                }
                Key::Home => {
                    if let Some(&f) = self.order.first() {
                        self.set_cursor(f, false)
                    }
                }
                Key::End => {
                    if let Some(&l) = self.order.last() {
                        self.set_cursor(l, false)
                    }
                }
                _ if repeat => {}
                Key::Z if m.command && m.shift => self.undo(true),
                Key::Y if m.command => self.undo(true),
                Key::Z if m.command => self.undo(false),
                Key::A if m.command => self.selection = self.order.iter().copied().collect(),
                Key::E if m.command => self.export.open = true,
                Key::O if m.command => self.pick_folders(),
                Key::C if m.command && m.shift => self.copy_edits(),
                Key::V if m.command && m.shift => self.paste_edits(),
                Key::Num0 | Key::Num1 | Key::Num2 | Key::Num3 | Key::Num4 | Key::Num5 if !m.command => {
                    let r = match key {
                        Key::Num0 => 0,
                        Key::Num1 => 1,
                        Key::Num2 => 2,
                        Key::Num3 => 3,
                        Key::Num4 => 4,
                        _ => 5,
                    };
                    self.apply(Some(r), None, None, advance)
                }
                Key::Num6 => self.apply(None, None, Some(Label::Red), advance),
                Key::Num7 => self.apply(None, None, Some(Label::Yellow), advance),
                Key::Num8 => self.apply(None, None, Some(Label::Green), advance),
                Key::Num9 => self.apply(None, None, Some(Label::Blue), advance),
                Key::P if !m.command => self.apply(None, Some(Flag::Pick), None, advance),
                Key::X if !m.command => self.apply(None, Some(Flag::Reject), None, advance),
                Key::Backspace => self.apply(None, Some(Flag::Reject), None, advance),
                Key::Delete => {
                    let ids = self.current_targets();
                    self.ask_trash(ids);
                }
                Key::U if !m.command => self.apply(None, Some(Flag::None), None, advance),
                Key::Backtick => {
                    let cur = self.cursor.and_then(|c| self.lib.get(c)).map(|e| e.flag).unwrap_or_default();
                    let next = match cur {
                        Flag::None => Flag::Pick,
                        Flag::Pick => Flag::Reject,
                        Flag::Reject => Flag::None,
                    };
                    self.apply(None, Some(next), None, false)
                }
                Key::G => self.set_view(View::Grid),
                Key::E | Key::Enter => self.set_view(View::Loupe),
                Key::N | Key::C if !m.command => self.set_view(View::Survey),
                Key::D if !m.command => self.set_view(View::Develop),
                Key::B if !m.command && self.view == View::Grid => {
                    self.spray = if self.spray.is_some() { None } else { Some(process_ui::Spray::Pick) };
                    self.spray_pending.clear();
                }
                Key::Escape => {
                    if self.spray.is_some() {
                        self.spray = None;
                        self.spray_pending.clear();
                    } else if self.export.open {
                        self.export.open = false;
                    } else if self.view != View::Grid {
                        self.set_view(View::Grid)
                    }
                }
                Key::Space | Key::Z if self.view == View::Loupe || self.view == View::Survey => self.toggle_zoom(ctx),
                Key::F1 | Key::Questionmark | Key::Slash => self.show_help = !self.show_help,
                Key::F11 => {
                    let fs = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!fs));
                }
                _ => {}
            }
        }
    }

    fn toggle_zoom(&mut self, ctx: &egui::Context) {
        let Some(id) = self.cursor else { return };
        let size = self.loupe.get(&id).map(|(_, s)| vec2(s.0 as f32, s.1 as f32)).unwrap_or(vec2(3.0, 2.0));
        let view = ctx.input(|i| i.content_rect());
        let at = ctx.input(|i| i.pointer.hover_pos());
        self.zoom.toggle(size, view, ctx.pixels_per_point(), at);
    }

    fn set_view(&mut self, v: View) {
        if v == View::Develop && self.cursor.is_none() {
            return;
        }
        self.view = v;
        self.scroll_to_cursor = true;
        self.zoom.fit = true;
    }

    fn grid_cols(&self) -> usize {
        self.last_grid_cols.max(1)
    }

    fn pick_folders(&mut self) {
        if let Some(dirs) = rfd::FileDialog::new().set_title("Add folders to the library").pick_folders() {
            for d in dirs {
                self.add_folder(d);
            }
        }
    }

    fn copy_edits(&mut self) {
        if let Some(id) = self.cursor
            && let Some(e) = self.lib.get(id)
            && let Ok(sc) = crate::sidecar::Sidecar::load(&e.primary)
        {
            let (edits, _) = crate::edits::Edits::from_stack(&sc.stack());
            self.clipboard_edits = Some(edits);
            self.toast("Edit settings copied (Ctrl+Shift+V pastes to the selection)");
        }
    }

    fn paste_edits(&mut self) {
        let Some(edits) = self.clipboard_edits.clone() else {
            self.toast("Copy edit settings first (Ctrl+Shift+C)");
            return;
        };
        let ids: Vec<usize> = if self.selection.is_empty() { self.cursor.into_iter().collect() } else { self.selection.iter().copied().collect() };
        self.close_develop_of(&ids);
        let mut n = 0;
        for id in ids {
            let Some(e) = self.lib.get(id).cloned() else { continue };
            // crop and brush strokes are specific to one photo; everything else carries over
            let ed = edits.clone();
            let res = crate::sidecar::update(&e.primary, move |sc| {
                let (own, _) = crate::edits::Edits::from_stack(&sc.stack());
                let mut ed = ed;
                ed.crop = own.crop;
                ed.angle = own.angle;
                ed.turns = own.turns;
                let stack = ed.to_stack(&sc.stack());
                sc.set_stack(stack);
                ed.is_default()
            });
            if let Ok(default) = res {
                n += 1;
                self.mark_edited(id, !default);
            }
        }
        self.toast(format!("Pasted edit settings to {n} photos"));
    }

    /// Save and close the develop session. Its unsaved slider changes are written, the library learns
    /// about them, and the next visit reads the sidecar again (so edits made elsewhere meanwhile,
    /// like pasted settings or a batch auto edit, are not overwritten by an old session).
    pub(crate) fn close_develop(&mut self) {
        if let Some(mut d) = self.develop.take() {
            if let Some(edited) = d.flush() {
                self.mark_edited(d.id, edited);
            }
            if let Some(r) = d.history_record() {
                crate::training::record_edit(r);
            }
        }
    }

    /// Close the develop session when it shows one of `ids`, before their sidecars change elsewhere.
    pub(crate) fn close_develop_of(&mut self, ids: &[usize]) {
        if self.develop.as_ref().is_some_and(|d| ids.contains(&d.id)) {
            self.close_develop();
        }
    }

    pub fn mark_edited(&mut self, id: usize, edited: bool) {
        if let Some(e) = self.lib.get_mut(id) {
            e.edited = edited;
        }
        self.thumbs.remove(&id);
        // an earlier failure was for the old settings: try again
        self.failed.remove(&(id, JobKind::Thumb));
        self.pool.forget(id, JobKind::Thumb);
    }

    fn entry_ids_for_export(&self) -> Vec<usize> {
        match self.export.scope {
            ExportScope::Current => self.cursor.into_iter().collect(),
            ExportScope::Selected => {
                if self.selection.is_empty() {
                    self.cursor.into_iter().collect()
                } else {
                    self.order.iter().filter(|id| self.selection.contains(id)).copied().collect()
                }
            }
            ExportScope::Picks => self.order.iter().filter(|id| self.lib.get(**id).is_some_and(|e| e.flag == Flag::Pick)).copied().collect(),
            ExportScope::Filtered => self.order.clone(),
        }
    }
}

/// Logs frames that keep the window from responding (`RUST_LOG=warn`, the default).
struct SlowFrame(Instant);

impl Drop for SlowFrame {
    fn drop(&mut self) {
        let t = self.0.elapsed();
        if t > Duration::from_millis(250) {
            log::warn!("slow frame: {} ms", t.as_millis());
        }
    }
}

impl eframe::App for StillscraftApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // edits made in the last half second before quitting
        self.close_develop();
        crate::sidecar::flush();
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        let s = &self.export.settings;
        let p = Persist {
            folders: self.lib.folders.clone(),
            auto_advance: self.auto_advance,
            thumb_size: self.thumb_size,
            export: Some(ExportPersist {
                formats: s.formats.iter().map(|f| f.ext().to_string()).collect(),
                quality: s.quality,
                sixteen_bit: s.sixteen_bit,
                long_edge: if self.export.resize { Some(self.export.edge) } else { None },
                folder: s.folder.clone(),
                template: s.template.clone(),
                metadata: s.metadata,
            }),
            newest_first: self.sort == SortBy::Newest,
            brain: self.brain.persist.clone(),
            no_xmp: !crate::library::WRITE_XMP.load(std::sync::atomic::Ordering::Relaxed),
        };
        eframe::set_value(storage, eframe::APP_KEY, &p);
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let frame_start = Instant::now();
        let ctx = ui.ctx().clone();
        let _slow = SlowFrame(frame_start);
        self.poll(&ctx);
        self.poll_ai();
        self.poll_process();
        self.poll_manage();
        self.keys(&ctx);
        self.handle_drops(&ctx);
        self.refresh_stats();

        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        if self.view != View::Develop {
            egui::Panel::left("library").resizable(true).default_size(240.0).show(ui, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.library_panel(ui));
            });
        }
        if self.view == View::Loupe || self.view == View::Survey || self.view == View::Develop {
            egui::Panel::bottom("filmstrip").exact_size(96.0).show(ui, |ui| self.filmstrip(ui));
        }
        if self.view == View::Develop {
            self.develop_view(ui);
        } else {
            // leaving Develop: save what is pending now, not when you come back
            self.close_develop();
            if self.view != View::Grid {
                egui::Panel::right("info").resizable(true).default_size(250.0).show(ui, |ui| self.info_panel(ui));
            }
            egui::CentralPanel::default().show(ui, |ui| match self.view {
                View::Grid => self.grid(ui),
                View::Loupe => self.loupe_view(ui),
                View::Survey => self.survey(ui),
                View::Develop => {}
            });
        }
        self.export_window(&ctx);
        self.help_window(&ctx);
        self.ai_settings_window(&ctx);
        self.process_window(&ctx);
        self.manage_windows(&ctx);
        self.prefetch();
        if let Some((t, at)) = &self.toast {
            if at.elapsed() < Duration::from_millis(1600) {
                let rect = ctx.content_rect();
                egui::Area::new(egui::Id::unique("toast"))
                    .fixed_pos(pos2(rect.center().x - 120.0, rect.max.y - 160.0))
                    .show(&ctx, |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| {
                            ui.label(RichText::new(t).size(16.0));
                        });
                    });
                ctx.request_repaint_after(Duration::from_millis(200));
            } else {
                self.toast = None;
            }
        }
        if self.scanning > 0 || self.pool.pending_count() > 0 || self.ai.running || self.process.run.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }
}
