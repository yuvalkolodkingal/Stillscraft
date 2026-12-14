//! Process folder window, spray-can tagging in the grid, and the keyword editor.

use egui::{Color32, RichText, Stroke, StrokeKind};

use super::*;
use crate::process::{self, EditMode};

#[derive(Clone, PartialEq, Debug)]
pub enum Spray {
    Pick,
    Reject,
    Unflag,
    Stars(u8),
    Label(Label),
    Keyword,
}

impl Spray {
    fn name(&self) -> String {
        match self {
            Spray::Pick => "Pick".into(),
            Spray::Reject => "Reject".into(),
            Spray::Unflag => "Unflag".into(),
            Spray::Stars(0) => "No stars".into(),
            Spray::Stars(n) => format!("{n} ★"),
            Spray::Label(l) => l.name().unwrap_or("No label").to_string(),
            Spray::Keyword => "Keyword".into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ProcessScope {
    Shown,
    Selected,
}

pub struct ProcessUi {
    pub open: bool,
    pub scope: ProcessScope,
    pub cull: bool,
    pub categorize: bool,
    pub content: bool,
    pub auto_edit: bool,
    pub mode: EditMode,
    pub skip_edited: bool,
    pub organize: bool,
    pub run: Option<process::Run>,
    pub ids: Vec<usize>,
    pub errors: Vec<String>,
    pub edited: usize,
    pub categorized: usize,
    pub tagged: usize,
    /// date-folder preview, recomputed only when the photos change (it touches the disk)
    pub plan_cache: Option<(u64, usize, usize, Option<std::path::PathBuf>)>,
}

impl Default for ProcessUi {
    fn default() -> Self {
        ProcessUi {
            open: false,
            scope: ProcessScope::Shown,
            cull: true,
            categorize: true,
            content: false,
            auto_edit: true,
            mode: EditMode::Algorithmic,
            skip_edited: true,
            organize: false,
            run: None,
            ids: Vec::new(),
            errors: Vec::new(),
            edited: 0,
            categorized: 0,
            tagged: 0,
            plan_cache: None,
        }
    }
}

impl StillscraftApp {
    pub(super) fn spray_toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let on = self.spray.is_some();
            if ui
                .selectable_label(on, "Spray can")
                .on_hover_text("Paint a flag, rating, label or keyword over thumbnails by dragging across them (B)")
                .clicked()
            {
                self.spray = if on { None } else { Some(Spray::Pick) };
                self.spray_pending.clear();
            }
            if let Some(cur) = self.spray.clone() {
                let mut sel = cur.clone();
                egui::ComboBox::from_id_salt("spray_kind").selected_text(cur.name()).show_ui(ui, |ui| {
                    let mut opts = vec![Spray::Pick, Spray::Reject, Spray::Unflag];
                    opts.extend((0..=5).map(Spray::Stars));
                    opts.extend(Label::ALL.into_iter().map(Spray::Label));
                    opts.push(Spray::Label(Label::None));
                    opts.push(Spray::Keyword);
                    for o in opts {
                        let n = o.name();
                        ui.selectable_value(&mut sel, o, n);
                    }
                });
                if sel != cur {
                    self.spray = Some(sel.clone());
                }
                if sel == Spray::Keyword {
                    ui.add(egui::TextEdit::singleline(&mut self.spray_keyword).hint_text("keyword").desired_width(120.0));
                }
                ui.label(RichText::new("Drag across thumbnails. Esc or B to stop.").weak());
            }
        });
    }

    /// Called by a thumbnail while the spray can is active.
    pub(super) fn spray_cell(&mut self, ui: &Ui, id: usize, rect: egui::Rect) {
        if ui.input(|i| i.pointer.primary_down()) && ui.rect_contains_pointer(rect) {
            self.spray_pending.insert(id);
        }
        if self.spray_pending.contains(&id) {
            ui.painter().rect_stroke(rect, 4.0, Stroke::new(3.0, Color32::from_rgb(90, 170, 255)), StrokeKind::Inside);
        }
    }

    pub(super) fn finish_spray(&mut self, ui: &Ui) {
        if self.spray_pending.is_empty() || ui.input(|i| i.pointer.primary_down()) {
            return;
        }
        let ids: Vec<usize> = std::mem::take(&mut self.spray_pending).into_iter().collect();
        let Some(s) = self.spray.clone() else { return };
        let (undo, errors) = match &s {
            Spray::Pick => self.lib.apply(&ids, None, Some((Flag::Pick, "user")), None),
            Spray::Reject => self.lib.apply(&ids, None, Some((Flag::Reject, "user")), None),
            Spray::Unflag => self.lib.apply(&ids, None, Some((Flag::None, "user")), None),
            Spray::Stars(n) => self.lib.apply(&ids, Some(*n), None, None),
            Spray::Label(l) => self.lib.apply(&ids, None, None, Some(*l)),
            Spray::Keyword => {
                let k = self.spray_keyword.trim().to_string();
                if k.is_empty() {
                    self.toast("Type a keyword to spray first");
                    return;
                }
                self.lib.edit_keywords(&ids, Some(&k), None)
            }
        };
        if !undo.is_empty() {
            self.undo.push(undo);
            self.redo.clear();
        }
        self.order_dirty = true;
        self.toast(match errors.first() {
            Some(e) => format!("Could not save: {e}"),
            None => format!("{}: {} photos (Ctrl+Z undoes)", s.name(), ids.len()),
        });
    }

    /// Keyword chips for the current photo (or the selection) with add and remove.
    pub(super) fn keywords_ui(&mut self, ui: &mut Ui) {
        let ids = self.targets();
        let Some(first) = ids.first().and_then(|id| self.lib.get(*id)) else { return };
        let shown = first.keywords.clone();
        ui.label(RichText::new(if ids.len() > 1 { format!("Keywords ({} photos)", ids.len()) } else { "Keywords".into() }).strong());
        let mut remove = None;
        ui.horizontal_wrapped(|ui| {
            for k in &shown {
                let auto = process::CATEGORIES.contains(&k.as_str());
                let txt = RichText::new(format!("{k} ✖")).color(if auto { Color32::from_rgb(150, 200, 255) } else { Color32::LIGHT_GRAY });
                if ui.small_button(txt).on_hover_text(if auto { "Category (from Process folder). Click to remove" } else { "Click to remove" }).clicked() {
                    remove = Some(k.clone());
                }
            }
        });
        let r = ui.add(egui::TextEdit::singleline(&mut self.keyword_input).hint_text("Add keyword, Enter"));
        let mut add = None;
        if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !self.keyword_input.trim().is_empty() {
            add = Some(std::mem::take(&mut self.keyword_input));
            r.request_focus();
        }
        // suggestions from the rest of the library
        if r.has_focus() && !self.keyword_input.is_empty() {
            let q = self.keyword_input.to_lowercase();
            ui.horizontal_wrapped(|ui| {
                for (k, n) in self.lib.all_keywords().into_iter().filter(|(k, _)| k.to_lowercase().starts_with(&q) && !shown.contains(k)).take(6) {
                    if ui.small_button(format!("{k} ({n})")).clicked() {
                        add = Some(k);
                        self.keyword_input.clear();
                    }
                }
            });
        }
        if add.is_some() || remove.is_some() {
            let (undo, errors) = self.lib.edit_keywords(&ids, add.as_deref(), remove.as_deref());
            if !undo.is_empty() {
                self.undo.push(undo);
                self.redo.clear();
            }
            if let Some(e) = errors.first() {
                self.toast(format!("Could not save: {e}"));
            }
            self.order_dirty = true;
        }
    }

    /// Dates in the library panel, by month: click a day (or a month) to work on just those photos.
    pub(super) fn dates_ui(&mut self, ui: &mut Ui) {
        let days = self.stats.days.clone();
        if days.is_empty() {
            return;
        }
        let mut months: std::collections::BTreeMap<String, Vec<(String, usize)>> = Default::default();
        for (d, n) in days {
            months.entry(d.get(..7).unwrap_or("").to_string()).or_default().push((d, n));
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("DATES").small().strong());
            if self.filter.date.is_some() && ui.small_button("all dates").clicked() {
                self.filter.date = None;
                self.order_dirty = true;
            }
        });
        let before = self.filter.date.clone();
        let newest = self.sort == crate::library::SortBy::Newest;
        let mut list: Vec<_> = months.into_iter().collect();
        if newest {
            list.reverse();
        }
        for (m, mut ds) in list {
            if newest {
                ds.reverse();
            }
            let total: usize = ds.iter().map(|d| d.1).sum();
            let title = chrono::NaiveDate::parse_from_str(&format!("{m}-01"), "%Y-%m-%d").map(|d| d.format("%B %Y").to_string()).unwrap_or(m.clone());
            let open_now = self.filter.date.as_ref().is_some_and(|d| d.starts_with(&m));
            egui::CollapsingHeader::new(format!("{title} ({total})")).id_salt(("month", &m)).default_open(open_now || ds.len() <= 3).show(ui, |ui| {
                if ui.selectable_label(self.filter.date.as_deref() == Some(m.as_str()), "Whole month").clicked() {
                    self.filter.date = Some(m.clone());
                }
                ui.horizontal_wrapped(|ui| {
                    for (d, n) in &ds {
                        let label = chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").map(|x| x.format("%a %-d").to_string()).unwrap_or(d.clone());
                        let on = self.filter.date.as_deref() == Some(d.as_str());
                        if ui.selectable_label(on, format!("{label} ({n})")).on_hover_text(d).clicked() {
                            self.filter.date = if on { None } else { Some(d.clone()) };
                        }
                    }
                });
            });
        }
        if self.filter.date != before {
            self.order_dirty = true;
            self.selection.clear();
        }
        ui.separator();
    }

    pub(super) fn collections_ui(&mut self, ui: &mut Ui) {
        use crate::collections::{self as col, Collection, Kind, Rules};
        ui.label(RichText::new("COLLECTIONS").small().strong());
        let sel: Vec<std::path::PathBuf> = {
            let ids: Vec<usize> = if self.selection.is_empty() { self.cursor.into_iter().collect() } else { self.selection.iter().copied().collect() };
            ids.iter().filter_map(|id| self.lib.get(*id).map(|e| e.primary.clone())).collect()
        };
        let mut changed = false;
        let mut delete = None;
        let mut clicked = None;
        for (i, c) in self.collections.iter_mut().enumerate() {
            let label = match &c.kind {
                Kind::Photos(p) => format!("{} ({})", c.name, p.len()),
                Kind::Smart(_) => format!("⚙ {}", c.name),
            };
            let r = ui.selectable_label(self.active_collection == Some(i), label);
            if r.clicked() {
                clicked = Some(i);
            }
            r.context_menu(|ui| {
                if matches!(c.kind, Kind::Photos(_)) {
                    if ui.button(format!("Add {} selected photos", sel.len())).clicked() {
                        col::add(c, &sel);
                        changed = true;
                        ui.close();
                    }
                    if ui.button(format!("Remove {} selected photos", sel.len())).clicked() {
                        col::remove(c, &sel);
                        changed = true;
                        ui.close();
                    }
                }
                if ui.button("Delete collection").clicked() {
                    delete = Some(i);
                    ui.close();
                }
            });
        }
        if let Some(i) = clicked {
            if self.active_collection == Some(i) {
                self.active_collection = None;
                self.filter.collection = None;
            } else {
                self.active_collection = Some(i);
                match &self.collections[i].kind {
                    Kind::Photos(_) => self.filter.collection = self.collections[i].paths().map(std::sync::Arc::new),
                    Kind::Smart(r) => {
                        let folder = self.filter.folder.clone();
                        self.filter = r.to_filter();
                        self.filter.folder = folder;
                    }
                }
            }
            self.order_dirty = true;
        }
        if let Some(i) = delete {
            self.collections.remove(i);
            if self.active_collection == Some(i) {
                self.active_collection = None;
                self.filter.collection = None;
            } else if let Some(a) = self.active_collection.filter(|a| *a > i) {
                self.active_collection = Some(a - 1);
            }
            changed = true;
            self.order_dirty = true;
        }
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.new_collection).hint_text("New collection name").desired_width(140.0));
        });
        let name = self.new_collection.trim().to_string();
        ui.horizontal_wrapped(|ui| {
            if ui.add_enabled(!name.is_empty() && !sel.is_empty(), egui::Button::new(format!("New from {} selected", sel.len()))).clicked() {
                self.collections.push(Collection { name: name.clone(), kind: Kind::Photos(sel.clone()) });
                self.new_collection.clear();
                changed = true;
            }
            let rules = Rules::from_filter(&self.filter);
            if ui
                .add_enabled(!name.is_empty() && !rules.is_empty(), egui::Button::new("Save filter as smart"))
                .on_hover_text("A smart collection keeps showing whatever matches the current filters (rating, flag, label, keyword, date, bucket)")
                .clicked()
            {
                self.collections.push(Collection { name: name.clone(), kind: Kind::Smart(rules) });
                self.new_collection.clear();
                changed = true;
            }
        });
        if self.collections.is_empty() {
            ui.label(RichText::new("Right-click a collection to add or remove photos.").weak().small());
        }
        if changed {
            if let Some(i) = self.active_collection
                && let Some(c) = self.collections.get(i)
                && matches!(c.kind, Kind::Photos(_))
            {
                self.filter.collection = c.paths().map(std::sync::Arc::new);
                self.order_dirty = true;
            }
            if let Err(e) = col::save(&self.collections) {
                self.toast(format!("Could not save collections: {e}"));
            }
        }
        ui.separator();
    }

    /// Keyword list in the library panel: click one to show only those photos.
    pub(super) fn keyword_filter_ui(&mut self, ui: &mut Ui) {
        let all = std::mem::take(&mut self.stats.keywords);
        if all.is_empty() {
            return;
        }
        ui.label(RichText::new("KEYWORDS & CATEGORIES").small().strong());
        let before = self.filter.keyword.clone();
        ui.horizontal_wrapped(|ui| {
            for (k, n) in all.iter().take(40) {
                let on = self.filter.keyword.as_deref() == Some(k.as_str());
                if ui.selectable_label(on, format!("{k} {n}")).clicked() {
                    self.filter.keyword = if on { None } else { Some(k.clone()) };
                }
            }
        });
        self.stats.keywords = all;
        if self.filter.keyword != before {
            self.order_dirty = true;
        }
        ui.separator();
    }

    /// Apply a develop preset to the selected photos (or the current one).
    pub(super) fn presets_ui(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("PRESETS").small().strong());
        let ids: Vec<usize> = if self.selection.is_empty() { self.cursor.into_iter().collect() } else { self.selection.iter().copied().collect() };
        let mut chosen = None;
        ui.add_enabled_ui(!ids.is_empty(), |ui| {
            egui::ComboBox::from_id_salt("lib_presets").selected_text(format!("Apply to {} photos", ids.len())).show_ui(ui, |ui| {
                for p in crate::presets::all() {
                    if ui.selectable_label(false, if p.builtin { p.name.clone() } else { format!("★ {}", p.name) }).clicked() {
                        chosen = Some(p);
                    }
                }
            });
        });
        if let Some(p) = chosen {
            self.close_develop_of(&ids);
            let mut n = 0;
            for id in &ids {
                let Some(e) = self.lib.get(*id).cloned() else { continue };
                let pe = p.edits.clone();
                let res = crate::sidecar::update(&e.primary, move |sc| {
                    let (own, _) = crate::edits::Edits::from_stack(&sc.stack());
                    let ed = crate::presets::apply(&pe, &own);
                    sc.set_stack(ed.to_stack(&sc.stack()));
                    ed.is_default()
                });
                if let Ok(default) = res {
                    n += 1;
                    self.mark_edited(*id, !default);
                    self.thumbs.remove(id);
                }
            }
            self.toast(format!("Preset “{}” applied to {n} photos", p.name));
        }
        ui.separator();
    }

    fn process_targets(&self) -> Vec<usize> {
        match self.process.scope {
            ProcessScope::Shown => self.order.clone(),
            ProcessScope::Selected => {
                if self.selection.is_empty() {
                    self.cursor.into_iter().collect()
                } else {
                    self.selection.iter().copied().collect()
                }
            }
        }
    }

    pub(super) fn process_window(&mut self, ctx: &egui::Context) {
        if !self.process.open {
            return;
        }
        let mut open = true;
        let running = self.process.run.is_some();
        egui::Window::new("Process folder").open(&mut open).resizable(false).default_width(420.0).show(ctx, |ui| {
            let ids = self.process_targets();
            ui.add_enabled_ui(!running, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Photos:");
                    ui.selectable_value(&mut self.process.scope, ProcessScope::Shown, format!("All shown ({})", self.order.len()));
                    let nsel = if self.selection.is_empty() { self.cursor.is_some() as usize } else { self.selection.len() };
                    ui.selectable_value(&mut self.process.scope, ProcessScope::Selected, format!("Selected ({nsel})"));
                });
                ui.separator();
                ui.checkbox(&mut self.process.cull, "Auto cull")
                    .on_hover_text("Smart cull with the settings in the library panel: best of each group, highlights, rejects blurry, closed-eye and duplicate frames");
                ui.checkbox(&mut self.process.categorize, "Categorize")
                    .on_hover_text("Adds category keywords: People, Portrait, Group, Landscape, Nature, Sunset, Night, Astro, Indoor, Monochrome, Close-up");
                let ready = self.ai.settings.edit_ready();
                ui.add_enabled(ready, egui::Checkbox::new(&mut self.process.content, format!("Content tags with AI ({})", self.ai.settings.label())))
                    .on_hover_text("Keywords for what is in each photo (dog, beach, night sky…). Searchable, and written to XMP.")
                    .on_disabled_hover_text("Add an AI key in AI cull settings");
                ui.checkbox(&mut self.process.auto_edit, "Auto edit every photo");
                ui.add_enabled_ui(self.process.auto_edit, |ui| {
                    ui.horizontal(|ui| {
                        ui.add_space(20.0);
                        ui.radio_value(&mut self.process.mode, EditMode::Algorithmic, "No AI");
                        let ready = self.ai.settings.edit_ready();
                        ui.add_enabled(ready, egui::RadioButton::new(self.process.mode == EditMode::Ai, format!("With AI ({})", self.ai.settings.label())))
                            .on_disabled_hover_text("Add an AI key in AI cull settings")
                            .clicked()
                            .then(|| self.process.mode = EditMode::Ai);
                        let style = self.brain.active_profile().is_some_and(|p| p.edit.is_some()) || crate::editmodel::guesser().is_some();
                        ui.add_enabled(style, egui::RadioButton::new(self.process.mode == EditMode::Model, "My style"))
                            .on_hover_text("Stillscraft's own model with your active profile (set in My style)")
                            .on_disabled_hover_text("Train a profile in My style first")
                            .clicked()
                            .then(|| self.process.mode = EditMode::Model);
                    });
                    ui.horizontal(|ui| {
                        ui.add_space(20.0);
                        ui.checkbox(&mut self.process.skip_edited, "Skip photos I already edited");
                    });
                });
                ui.checkbox(&mut self.process.organize, "Sort into date folders (Year / Year-Month-Day)");
                if self.process.organize {
                    let key = {
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        for id in &ids {
                            if let Some(e) = self.lib.get(*id) {
                                e.primary.hash(&mut h);
                                e.time_key().hash(&mut h);
                            }
                        }
                        h.finish()
                    };
                    if self.process.plan_cache.as_ref().is_none_or(|c| c.0 != key) {
                        let entries: Vec<&Entry> = ids.iter().filter_map(|id| self.lib.get(*id)).collect();
                        let plan = process::plan(&entries, &self.lib.folders);
                        let files: usize = plan.iter().map(|(_, m)| m.len()).sum();
                        let example = plan.iter().find_map(|(_, m)| m.first()).map(|m| m.to.clone());
                        self.process.plan_cache = Some((key, plan.len(), files, example));
                    }
                    if let Some((_, n, files, example)) = &self.process.plan_cache {
                        ui.label(
                            RichText::new(format!(
                                "{n} photos ({files} files with sidecars) will move inside their library folder. Undo with the button below, even after a restart."
                            ))
                            .weak(),
                        );
                        if let Some(p) = example {
                            ui.label(RichText::new(format!("e.g. {}", p.display())).weak().small());
                        }
                    }
                }
            });
            ui.separator();
            if let Some(run) = &self.process.run {
                let p = run.progress.lock().unwrap_or_else(|e| e.into_inner()).clone();
                ui.add(egui::ProgressBar::new(p.done as f32 / p.total.max(1) as f32).text(format!("{} of {}", p.done, p.total)));
                if let Some(s) = &p.stopped {
                    ui.label(RichText::new(s).color(Color32::from_rgb(240, 120, 90)));
                }
                if ui.button("Stop").clicked() {
                    run.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            } else {
                ui.horizontal(|ui| {
                    let any = self.process.cull || self.process.categorize || self.process.content || self.process.auto_edit || self.process.organize;
                    if ui.add_enabled(any && !ids.is_empty(), egui::Button::new(RichText::new(format!("Process {} photos", ids.len())).strong())).clicked() {
                        self.start_process(ctx, ids.clone());
                    }
                    if process::has_undo() && ui.button("Undo last date sort").clicked() {
                        self.undo_organize();
                    }
                });
            }
            if !self.process.errors.is_empty() {
                ui.collapsing(format!("{} problems", self.process.errors.len()), |ui| {
                    egui::ScrollArea::vertical().max_height(120.0).show(ui, |ui| {
                        for e in &self.process.errors {
                            ui.label(RichText::new(e).small());
                        }
                    });
                });
            }
        });
        self.process.open = open;
    }

    fn start_process(&mut self, ctx: &egui::Context, ids: Vec<usize>) {
        self.process.errors.clear();
        self.process.edited = 0;
        self.process.categorized = 0;
        self.process.tagged = 0;
        self.process.ids = ids.clone();
        if self.process.cull {
            // cull runs on what is shown; narrow it to the chosen photos for the moment
            let order = std::mem::replace(&mut self.order, ids.clone());
            self.smart_cull();
            self.order = order;
        }
        let content = self.process.content && self.ai.settings.edit_ready();
        if !self.process.categorize && !self.process.auto_edit && !content {
            self.finish_process();
            return;
        }
        let jobs: Vec<process::Job> = ids
            .iter()
            .filter_map(|id| self.lib.get(*id))
            .map(|e| process::Job::from_entry(e, self.process.categorize, self.process.auto_edit, content))
            .collect();
        let ai = (content || (self.process.auto_edit && self.process.mode == EditMode::Ai)).then(|| self.ai.settings.clone());
        let c = ctx.clone();
        let style = self
            .brain
            .active_profile()
            .filter(|p| Some(&p.base_model) == self.brain.model_version.as_ref())
            .and_then(|p| Some((std::sync::Arc::new(p.edit.clone()?), p.strength, p.name.clone())));
        self.process.run = Some(process::spawn(jobs, self.process.mode, self.process.skip_edited, ai, style, move || c.request_repaint()));
    }

    pub(super) fn poll_process(&mut self) {
        let Some(run) = &self.process.run else { return };
        let msgs: Vec<process::Msg> = run.rx.try_iter().collect();
        let mut done = false;
        for m in msgs {
            match m {
                process::Msg::Categories(id, cats) => {
                    let Some(e) = self.lib.get_mut(id) else { continue };
                    let mut kw: Vec<String> = e.keywords.iter().filter(|k| !process::CATEGORIES.contains(&k.as_str())).cloned().collect();
                    kw.extend(cats);
                    if kw != e.keywords {
                        e.keywords = kw;
                        let e = e.clone();
                        if let Err(err) = crate::library::write_state(&e) {
                            self.process.errors.push(format!("{}: {err}", e.name));
                        }
                    }
                    self.process.categorized += 1;
                }
                process::Msg::Content(id, tags) => {
                    let Some(e) = self.lib.get_mut(id) else { continue };
                    // replace the content tags from an earlier run, keep the user's own keywords
                    let primary = e.primary.clone();
                    let old: Vec<String> = crate::sidecar::Sidecar::load(&primary)
                        .ok()
                        .and_then(|sc| sc.doc.get("content_tags").and_then(|v| serde_json::from_value(v.clone()).ok()))
                        .unwrap_or_default();
                    let mut kw: Vec<String> = e.keywords.iter().filter(|k| !old.contains(k)).cloned().collect();
                    for t in &tags {
                        if !kw.iter().any(|k| k.eq_ignore_ascii_case(t)) {
                            kw.push(t.clone());
                        }
                    }
                    e.keywords = kw;
                    let e = e.clone();
                    if let Err(err) = crate::library::write_state(&e) {
                        self.process.errors.push(format!("{}: {err}", e.name));
                    }
                    crate::sidecar::queue(&primary, move |sc| {
                        sc.doc.insert("content_tags".into(), serde_json::json!(tags));
                    });
                    self.process.tagged += 1;
                }
                process::Msg::Edited(id, edited) => {
                    // an open develop session of this photo holds the old settings
                    self.close_develop_of(&[id]);
                    self.mark_edited(id, edited);
                    self.thumbs.remove(&id);
                    self.process.edited += 1;
                }
                process::Msg::Failed(e) => self.process.errors.push(e),
                process::Msg::Done => done = true,
            }
        }
        if done {
            self.process.run = None;
            self.finish_process();
        }
    }

    fn finish_process(&mut self) {
        let mut moved = 0;
        if self.process.organize {
            // pending sidecar writes must land before their photos move
            crate::sidecar::flush();
            self.process.plan_cache = None;
            let entries: Vec<&Entry> = self.process.ids.iter().filter_map(|id| self.lib.get(*id)).collect();
            let plan = process::plan(&entries, &self.lib.folders);
            let (done, errors) = process::execute(&plan);
            self.process.errors.extend(errors);
            moved = done.len();
            for (id, moves) in done {
                self.relocate(id, &moves);
            }
        }
        self.order_dirty = true;
        let mut parts = Vec::new();
        if self.process.categorize {
            parts.push(format!("{} categorized", self.process.categorized));
        }
        if self.process.tagged > 0 {
            parts.push(format!("{} tagged", self.process.tagged));
        }
        if self.process.auto_edit {
            parts.push(format!("{} auto edited", self.process.edited));
        }
        if self.process.organize {
            parts.push(format!("{moved} moved into date folders"));
        }
        if !parts.is_empty() {
            self.toast(format!("Done: {}", parts.join(", ")));
        }
    }

    /// Point a photo at its files' new places after a move.
    pub(super) fn relocate(&mut self, id: usize, moves: &[process::Move]) {
        let mut col_changed = false;
        for m in moves {
            col_changed |= crate::collections::relocate(&mut self.collections, &m.from, &m.to);
        }
        if col_changed {
            let _ = crate::collections::save(&self.collections);
        }
        if let Some(e) = self.lib.get_mut(id) {
            for m in moves {
                if e.primary == m.from {
                    e.primary = m.to.clone();
                    if let Some(p) = m.to.parent() {
                        e.folder = p.to_path_buf();
                    }
                    if let Some(n) = m.to.file_name() {
                        e.name = n.to_string_lossy().into_owned();
                    }
                }
                if e.companion.as_ref() == Some(&m.from) {
                    e.companion = Some(m.to.clone());
                }
            }
        }
    }

    fn undo_organize(&mut self) {
        crate::sidecar::flush();
        self.process.plan_cache = None;
        match process::undo_last() {
            Ok(back) => {
                let by_from: std::collections::HashMap<&std::path::Path, &process::Move> = back.iter().map(|m| (m.from.as_path(), m)).collect();
                let work: Vec<(usize, Vec<process::Move>)> = self
                    .lib
                    .entries
                    .iter()
                    .filter_map(|e| {
                        let mv: Vec<process::Move> = e.files().into_iter().filter_map(|f| by_from.get(f).map(|m| (*m).clone())).collect();
                        (!mv.is_empty()).then_some((e.id, mv))
                    })
                    .collect();
                for (id, mv) in work {
                    self.relocate(id, &mv);
                }
                self.order_dirty = true;
                self.toast(format!("Moved {} files back", back.len()));
            }
            Err(e) => self.toast(format!("Could not undo: {e:#}")),
        }
    }
}

