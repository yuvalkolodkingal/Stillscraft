//! Panels and views of the main window.

use std::sync::atomic::Ordering;

use egui::{Align, Color32, Rect, RichText, Sense, Stroke, StrokeKind, Ui, Vec2, pos2, vec2};

use super::*;

impl StillscraftApp {
    pub(super) fn top_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.heading(RichText::new("Stillscraft").strong());
            ui.separator();
            for (v, name, key) in [(View::Grid, "Library", "G"), (View::Loupe, "Loupe", "E"), (View::Survey, "Compare", "C"), (View::Develop, "Develop", "D")] {
                if ui.selectable_label(self.view == v, name).on_hover_text(format!("Shortcut: {key}")).clicked() {
                    self.set_view(v);
                }
            }
            ui.separator();
            if ui.button("➕ Add folders").on_hover_text("Ctrl+O. Folders are scanned with all subfolders").clicked() {
                self.pick_folders();
            }
            if ui
                .button("⚙ Process folder…")
                .on_hover_text("One pass: auto cull, categorize, auto edit every photo, sort into date folders")
                .clicked()
            {
                self.process.open = true;
            }
            if ui.button("⟳").on_hover_text("Rescan folders for new photos").clicked() {
                for f in self.lib.folders.clone() {
                    self.scan(f);
                }
            }
            ui.separator();
            egui::ComboBox::from_id_salt("sort")
                .selected_text(match self.sort {
                    SortBy::CaptureTime => "Date, oldest first",
                    SortBy::Newest => "Date, newest first",
                    SortBy::Name => "File name",
                    SortBy::Rating => "Rating",
                    SortBy::Person => "People",
                })
                .show_ui(ui, |ui| {
                    for (s, n) in [(SortBy::CaptureTime, "Date, oldest first"), (SortBy::Newest, "Date, newest first"), (SortBy::Name, "File name"), (SortBy::Rating, "Rating"), (SortBy::Person, "People")] {
                        if ui.selectable_value(&mut self.sort, s, n).clicked() {
                            self.lib.sort(self.sort);
                            self.order_dirty = true;
                        }
                    }
                });
            if self.view == View::Grid {
                ui.add(egui::Slider::new(&mut self.thumb_size, 90.0..=360.0).show_value(false)).on_hover_text("Thumbnail size");
            }
            ui.checkbox(&mut self.auto_advance, "Auto-advance")
                .on_hover_text("Move to the next photo after rating or flagging (hold Shift for a one-off)");
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                if ui.button("❓").on_hover_text("Keyboard shortcuts (F1)").clicked() {
                    self.show_help = !self.show_help;
                }
                let n = self.selection.len().max(self.cursor.is_some() as usize);
                if ui.button(RichText::new(format!("Export… ({n})")).strong()).on_hover_text("Ctrl+E").clicked() {
                    self.export.open = true;
                }
                if ui.add_enabled(!self.redo.is_empty(), egui::Button::new("Redo")).on_hover_text("Redo (Ctrl+Shift+Z)").clicked() {
                    self.undo(true);
                }
                if ui.add_enabled(!self.undo.is_empty(), egui::Button::new("Undo")).on_hover_text("Undo (Ctrl+Z)").clicked() {
                    self.undo(false);
                }
            });
        });
    }

    pub(super) fn status_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let total = self.lib.entries.len();
            let (picks, rejects) = (self.stats.picks, self.stats.rejects);
            ui.label(format!("{} shown of {total}  ·  {picks} picks  ·  {rejects} rejects", self.order.len()));
            if self.selection.len() > 1 {
                ui.label(format!("·  {} selected", self.selection.len()));
            }
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                let pending = self.pool.pending_count();
                if self.scanning > 0 {
                    ui.spinner();
                    ui.label("Scanning folders…");
                } else if pending > 0 {
                    ui.spinner();
                    ui.label(format!("Building previews ({pending})"));
                }
                if self.export.running {
                    let p = self.export.progress.lock().unwrap_or_else(|e| e.into_inner());
                    ui.label(format!("Exporting {}/{}", p.done, p.total));
                }
            });
        });
    }

    pub(super) fn library_panel(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        ui.label(RichText::new("FOLDERS").small().strong());
        let all = self.filter.folder.is_none();
        if ui.selectable_label(all, format!("All photos ({})", self.lib.entries.len())).clicked() {
            self.filter.folder = None;
            self.order_dirty = true;
        }
        let mut remove = None;
        // photos per folder, for the tree (cheap: one pass over the library)
        let mut direct = self.stats.folders.clone();
        for d in &self.extra_folders {
            direct.entry(d.clone()).or_insert(0);
        }
        let mut menu_for: Option<std::path::PathBuf> = None;
        for f in self.lib.folders.clone() {
            // every folder under this root that holds photos, plus the folders in between
            let mut subs: std::collections::BTreeMap<std::path::PathBuf, usize> = std::collections::BTreeMap::new();
            let mut n = 0;
            for (d, c) in direct.range(f.clone()..) {
                if !d.starts_with(&f) {
                    break;
                }
                n += c;
                let mut cur = d.as_path();
                while cur != f.as_path() {
                    *subs.entry(cur.to_path_buf()).or_insert(0) += c;
                    match cur.parent() {
                        Some(p) => cur = p,
                        None => break,
                    }
                }
            }
            let open = self.open_folders.contains(&f);
            ui.horizontal(|ui| {
                if !subs.is_empty() {
                    if ui.small_button(if open { "-" } else { "+" }).on_hover_text("Show subfolders").clicked() {
                        if open {
                            self.open_folders.remove(&f);
                        } else {
                            self.open_folders.insert(f.clone());
                        }
                    }
                }
                let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| f.display().to_string());
                let sel = self.filter.folder.as_ref() == Some(&f);
                let r = ui.selectable_label(sel, format!("📁 {name} ({n})")).on_hover_text(format!("{}\nRight-click for folder actions", f.display()));
                if r.clicked() {
                    self.filter.folder = Some(f.clone());
                    self.order_dirty = true;
                }
                r.context_menu(|ui| {
                    menu_for = Some(f.clone());
                    self.folder_menu(ui, &f);
                });
                if ui.small_button("x").on_hover_text("Remove from the library (files are not touched)").clicked() {
                    remove = Some(f.clone());
                }
            });
            if open {
                for (d, c) in &subs {
                    let depth = d.strip_prefix(&f).map(|r| r.components().count()).unwrap_or(1);
                    // children of a closed parent are hidden
                    if d.ancestors().skip(1).take_while(|a| *a != f.as_path()).any(|a| !self.open_folders.contains(a)) {
                        continue;
                    }
                    let has_kids = subs.keys().any(|k| k.parent() == Some(d.as_path()));
                    ui.horizontal(|ui| {
                        ui.add_space(12.0 * depth as f32);
                        if has_kids {
                            let o = self.open_folders.contains(d);
                            if ui.small_button(if o { "-" } else { "+" }).clicked() {
                                if o {
                                    self.open_folders.remove(d);
                                } else {
                                    self.open_folders.insert(d.clone());
                                }
                            }
                        }
                        let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        let sel = self.filter.folder.as_ref() == Some(d);
                        let r = ui.selectable_label(sel, format!("{name} ({c})")).on_hover_text(d.display().to_string());
                        if r.clicked() {
                            self.filter.folder = Some(d.clone());
                            self.order_dirty = true;
                        }
                        r.context_menu(|ui| self.folder_menu(ui, d));
                    });
                }
            }
        }
        let _ = menu_for;
        self.trash_rejects_button(ui);
        if let Some(f) = remove {
            self.lib.remove_folder(&f);
            if self.filter.folder.as_ref() == Some(&f) {
                self.filter.folder = None;
            }
            self.pool.reset();
            self.thumbs.clear();
            self.loupe.clear();
            self.order_dirty = true;
        }
        if self.lib.folders.is_empty() {
            ui.label(RichText::new("Add a folder, or drop folders and photos on the window.").weak());
        }
        ui.separator();
        ui.label(RichText::new("FILTER").small().strong());
        let before = self.filter.clone();
        egui::ComboBox::from_id_salt("flagf")
            .selected_text(match self.filter.flag {
                FlagFilter::All => "All flags",
                FlagFilter::Picks => "Picks",
                FlagFilter::Unflagged => "Unflagged",
                FlagFilter::NotRejected => "Hide rejects",
                FlagFilter::Rejects => "Rejects",
            })
            .show_ui(ui, |ui| {
                for (f, n) in [
                    (FlagFilter::All, "All flags"),
                    (FlagFilter::Picks, "Picks"),
                    (FlagFilter::Unflagged, "Unflagged"),
                    (FlagFilter::NotRejected, "Hide rejects"),
                    (FlagFilter::Rejects, "Rejects"),
                ] {
                    ui.selectable_value(&mut self.filter.flag, f, n);
                }
            });
        ui.horizontal(|ui| {
            ui.label("Rating ≥");
            for r in 0..=5u8 {
                if ui.selectable_label(self.filter.min_rating == r, if r == 0 { "any".into() } else { r.to_string() }).clicked() {
                    self.filter.min_rating = r;
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.selectable_label(self.filter.label.is_none(), "any").clicked() {
                self.filter.label = None;
            }
            for l in Label::ALL {
                let (rect, resp) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::click());
                ui.painter().rect_filled(rect, 3.0, label_color(l));
                if self.filter.label == Some(l) {
                    ui.painter().rect_stroke(rect, 3.0, Stroke::new(2.0, Color32::WHITE), StrokeKind::Outside);
                }
                if resp.on_hover_text(l.name().unwrap_or("")).clicked() {
                    self.filter.label = Some(l);
                }
            }
        });
        ui.checkbox(&mut self.filter.edited_only, "Edited only");
        ui.add(egui::TextEdit::singleline(&mut self.filter.text).hint_text("Search file names"));
        if self.filter != before {
            self.order_dirty = true;
        }
        ui.separator();
        self.dates_ui(ui);
        self.collections_ui(ui);
        self.keyword_filter_ui(ui);
        ui.label(RichText::new("BUCKETS").small().strong());
        let before_b = self.filter.bucket;
        ui.horizontal_wrapped(|ui| {
            for (i, b) in crate::library::Bucket::ALL.into_iter().enumerate() {
                let n = self.stats.buckets[i];
                let label = if b == crate::library::Bucket::All { b.name().to_string() } else { format!("{} {n}", b.name()) };
                ui.selectable_value(&mut self.filter.bucket, b, label);
            }
        });
        if self.filter.bucket != before_b {
            self.order_dirty = true;
        }
        ui.separator();
        self.people_panel(ui);
        ui.separator();
        ui.label(RichText::new("SMART CULL").small().strong());
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.cull.use_target, "Keep about");
            ui.add_enabled(self.cull.use_target, egui::DragValue::new(&mut self.cull.target).range(1..=10_000).suffix(" photos"));
        });
        ui.add_enabled_ui(!self.cull.use_target, |ui| {
            ui.horizontal(|ui| {
                ui.label("Lenient");
                ui.add(egui::Slider::new(&mut self.cull.selectivity, 0.0..=1.0).show_value(false));
                ui.label("Strict");
            });
        });
        if ui
            .button("Run smart cull")
            .on_hover_text("Picks the best frame of each group, makes the top ones highlights (5 stars), rejects blurry, closed-eye, badly exposed and duplicate frames. Your own flags are never changed.")
            .clicked()
        {
            self.smart_cull();
        }
        let mine = self.stats.mine;
        ui.horizontal(|ui| {
            if ui.button("Learn from my picks").on_hover_text(format!("{mine} photos flagged by you")).clicked() {
                self.learn_style();
            }
            if self.lib.style.samples > 0 {
                ui.label(RichText::new(format!("learned from {}", self.lib.style.samples)).weak().small());
            }
        });
        ui.label(RichText::new("Ctrl+Z undoes a cull.").weak().small());
        ui.separator();
        self.brain_panel(ui);
        ui.separator();
        self.presets_ui(ui);
        self.ai_panel(ui);
        ui.separator();
        let mut xmp = crate::library::WRITE_XMP.load(std::sync::atomic::Ordering::Relaxed);
        if ui
            .checkbox(&mut xmp, "Write XMP for Lightroom")
            .on_hover_text("Ratings, rejects, labels and keywords also go into .xmp files next to RAW photos, which Lightroom, Capture One, darktable and Bridge read")
            .changed()
        {
            crate::library::WRITE_XMP.store(xmp, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub(super) fn info_panel(&mut self, ui: &mut Ui) {
        let Some(e) = self.cursor.and_then(|c| self.lib.get(c)).cloned() else { return };
        ui.heading(&e.name);
        if let Some(c) = &e.companion {
            ui.label(RichText::new(format!("+ {}", c.file_name().unwrap_or_default().to_string_lossy())).weak());
        }
        ui.label(RichText::new(stars(e.rating)).size(18.0));
        ui.horizontal(|ui| {
            match e.flag {
                Flag::Pick => ui.label(RichText::new("⚑ Pick").color(Color32::from_rgb(120, 220, 120))),
                Flag::Reject => ui.label(RichText::new("✖ Reject").color(Color32::from_rgb(230, 90, 90))),
                Flag::None => ui.label(RichText::new("Unflagged").weak()),
            };
            match e.flag_source.as_deref() {
                Some("cull") => {
                    ui.label(RichText::new("(suggested)").weak());
                }
                Some("ai") => {
                    ui.label(RichText::new("(AI)").weak());
                }
                _ => {}
            }
            if e.label != Label::None {
                ui.label(RichText::new("■").color(label_color(e.label)));
            }
        });
        if let Some(s) = &e.suggestion {
            ui.label(RichText::new(format!("⚠ {}", s.reason)).color(Color32::from_rgb(240, 190, 60)));
        }
        if let Some(v) = &e.ai {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("AI: {} · {}/100", v.verdict, v.score)).color(super::ai::verdict_color(&v.verdict)).strong());
                ui.label(RichText::new(&v.reason).weak());
            });
        }
        if let Some(a) = &e.assess {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Score {}", a.score)).strong());
                if a.group_size > 1 {
                    ui.label(RichText::new(if a.best_in_group { format!("best of {} similar", a.group_size) } else { format!("1 of {} similar", a.group_size) }).weak());
                }
            });
        }
        if let Some(m) = &e.metrics
            && !m.faces.is_empty()
        {
            // face zoom: every face, cropped from the loupe image, with its eyes and focus
            let tex = self.loupe.get(&e.id).map(|(t, _)| t.id()).or_else(|| self.thumbs.get(&e.id).map(|t| t.id()));
            ui.label(RichText::new(format!("Faces ({})", m.faces.len())).strong());
            ui.horizontal_wrapped(|ui| {
                for f in m.faces.iter().take(8) {
                    let (rect, resp) = ui.allocate_exact_size(vec2(72.0, 86.0), Sense::hover());
                    let pad = 0.25;
                    let (x0, y0) = ((f.rect[0] - f.rect[2] * pad).max(0.0), (f.rect[1] - f.rect[3] * pad).max(0.0));
                    let (x1, y1) = ((f.rect[0] + f.rect[2] * (1.0 + pad)).min(1.0), (f.rect[1] + f.rect[3] * (1.0 + pad)).min(1.0));
                    let img_r = Rect::from_min_size(rect.min, vec2(72.0, 72.0));
                    if let Some(t) = tex {
                        ui.painter().image(t, img_r, Rect::from_min_max(pos2(x0, y0), pos2(x1, y1)), Color32::WHITE);
                    }
                    let (txt, col) = match f.eyes_open {
                        Some(_) if f.eyes_closed() => ("eyes closed", Color32::from_rgb(240, 110, 90)),
                        Some(_) => ("eyes open", Color32::from_rgb(130, 220, 130)),
                        None => ("too small", Color32::GRAY),
                    };
                    ui.painter().text(pos2(rect.center().x, rect.max.y), egui::Align2::CENTER_BOTTOM, txt, egui::FontId::proportional(11.0), col);
                    resp.on_hover_text(format!("focus {:.0}", f.sharp));
                }
            });
        }
        ui.separator();
        self.keywords_ui(ui);
        if let Some((i, n)) = self.lib.burst_of(e.id) {
            ui.label(format!("Burst: frame {i} of {n}"));
        }
        ui.separator();
        if let Some(m) = &e.meta {
            egui::Grid::new("meta").num_columns(2).show(ui, |ui| {
                let mut row = |k: &str, v: Option<String>| {
                    if let Some(v) = v {
                        ui.label(RichText::new(k).weak());
                        ui.label(v);
                        ui.end_row();
                    }
                };
                row("Taken", m.time_text.clone());
                row("Camera", m.camera.clone());
                row("Lens", m.lens.clone());
                row("Exposure", Some(m.exposure_line()).filter(|s| !s.is_empty()));
                row("Size", self.loupe.get(&e.id).map(|(_, s)| format!("{} × {}", s.0, s.1)));
                row("File", Some(format!("{:.1} MB", e.size as f64 / 1e6)));
            });
        }
        if let Some(m) = &e.metrics {
            ui.separator();
            ui.label(RichText::new("Focus check").strong());
            // relative to the sharpest frame among its neighbours in the burst/folder
            let best = self
                .lib
                .entries
                .iter()
                .filter(|o| o.burst == e.burst)
                .filter_map(|o| o.metrics.as_ref().map(|m| m.sharp_peak))
                .fold(m.sharp_peak, f32::max);
            let rel = if best > 0.0 { m.sharp_peak / best } else { 1.0 };
            ui.add(egui::ProgressBar::new(rel.clamp(0.0, 1.0)).text(format!("detail {:.0}% of the sharpest in its burst", rel * 100.0)));
            ui.label(format!("Clipped highlights {:.1}%  ·  shadows {:.1}%", m.clip_hi * 100.0, m.clip_lo * 100.0));
        }
        if let Some(err) = self.failed.get(&(e.id, JobKind::Loupe)).or(self.failed.get(&(e.id, JobKind::Thumb))) {
            ui.separator();
            ui.label(RichText::new(format!("Could not read this file: {err}")).color(Color32::from_rgb(230, 90, 90)));
        }
        ui.separator();
        ui.label(RichText::new(e.primary.display().to_string()).weak().small());
    }

    fn thumb_cell(&mut self, ui: &mut Ui, id: usize, size: f32) {
        let Some(e) = self.lib.get(id).cloned() else { return };
        let (rect, resp) = ui.allocate_exact_size(vec2(size, size + 20.0), Sense::click());
        let selected = self.selection.contains(&id);
        let is_cursor = self.cursor == Some(id);
        let bg = if e.label != Label::None {
            label_color(e.label).linear_multiply(0.25)
        } else if selected {
            Color32::from_gray(70)
        } else {
            Color32::from_gray(38)
        };
        let p = ui.painter();
        p.rect_filled(rect, 4.0, bg);
        let img_area = Rect::from_min_size(rect.min + vec2(6.0, 6.0), vec2(size - 12.0, size - 12.0));
        if let Some(tex) = self.thumbs.get(&id) {
            let r = crate::view::fit_rect(tex.resolution_vec2(), img_area);
            let tint = if e.flag == Flag::Reject { Color32::from_gray(90) } else { Color32::WHITE };
            p.image(tex.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint);
        } else if self.failed.contains_key(&(id, JobKind::Thumb)) {
            p.text(img_area.center(), egui::Align2::CENTER_CENTER, "unreadable", egui::FontId::proportional(12.0), Color32::from_rgb(220, 90, 90));
        } else {
            p.text(img_area.center(), egui::Align2::CENTER_CENTER, "…", egui::FontId::proportional(18.0), Color32::GRAY);
        }
        if is_cursor {
            p.rect_stroke(rect, 4.0, Stroke::new(2.0, Color32::WHITE), StrokeKind::Inside);
        } else if selected {
            p.rect_stroke(rect, 4.0, Stroke::new(1.0, Color32::LIGHT_GRAY), StrokeKind::Inside);
        }
        let foot = rect.min.y + size - 2.0;
        p.text(pos2(rect.min.x + 6.0, foot), egui::Align2::LEFT_TOP, stars(e.rating), egui::FontId::proportional(13.0), Color32::from_rgb(240, 200, 80));
        let mut badges = String::new();
        if e.edited {
            badges.push_str("✏ ");
        }
        if e.suggestion.is_some() && e.flag == Flag::None {
            badges.push_str("⚠ ");
        }
        if e.companion.is_some() {
            badges.push_str("R+J ");
        }
        p.text(pos2(rect.max.x - 6.0, foot), egui::Align2::RIGHT_TOP, badges, egui::FontId::proportional(12.0), Color32::LIGHT_GRAY);
        if let Some(v) = &e.ai {
            let pill = p.text(
                pos2(rect.max.x - 10.0, rect.min.y + 10.0),
                egui::Align2::RIGHT_TOP,
                format!("AI {}", v.score),
                egui::FontId::proportional(12.0),
                Color32::BLACK,
            );
            p.rect_filled(pill.expand2(vec2(4.0, 1.0)), 3.0, super::ai::verdict_color(&v.verdict));
            p.text(pill.min, egui::Align2::LEFT_TOP, format!("AI {}", v.score), egui::FontId::proportional(12.0), Color32::BLACK);
        }
        match e.flag {
            Flag::Pick => {
                p.text(rect.min + vec2(9.0, 8.0), egui::Align2::LEFT_TOP, "⚑", egui::FontId::proportional(18.0), Color32::from_rgb(120, 230, 120));
            }
            Flag::Reject => {
                p.text(rect.min + vec2(9.0, 8.0), egui::Align2::LEFT_TOP, "✖", egui::FontId::proportional(18.0), Color32::from_rgb(240, 80, 80));
            }
            Flag::None => {}
        }
        if self.spray.is_some() {
            self.spray_cell(ui, id, rect);
            if is_cursor && self.scroll_to_cursor {
                self.scroll_to_cursor = false;
            }
            return;
        }
        let resp = resp.on_hover_text(&e.name);
        resp.context_menu(|ui| self.photo_menu(ui, id));
        if resp.double_clicked() {
            self.set_cursor(id, false);
            self.set_view(View::Loupe);
        } else if resp.clicked() {
            let m = ui.input(|i| i.modifiers);
            if m.command {
                if !self.selection.insert(id) {
                    self.selection.remove(&id);
                }
                self.cursor = Some(id);
                self.anchor = Some(id);
            } else {
                self.set_cursor(id, m.shift);
            }
        }
        if is_cursor && self.scroll_to_cursor {
            ui.scroll_to_rect(rect, None);
            self.scroll_to_cursor = false;
        }
    }

    pub(super) fn grid(&mut self, ui: &mut Ui) {
        if self.order.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new(if self.lib.entries.is_empty() {
                    "No photos yet.\nClick “Add folders” (Ctrl+O) or drop folders here."
                } else {
                    "No photos match the filter."
                }).size(18.0).weak());
            });
            return;
        }
        self.spray_toolbar(ui);
        let size = self.thumb_size;
        let cell = size + 8.0;
        let cols = ((ui.available_width() / cell).floor() as usize).max(1);
        self.last_grid_cols = cols;
        let rows = self.order.len().div_ceil(cols);
        let row_h = size + 28.0;
        // jump the scroll position to the cursor's row when it moved off screen
        let mut scroll = egui::ScrollArea::vertical().auto_shrink([false, false]);
        if self.scroll_to_cursor
            && let Some(i) = self.cursor_index()
        {
            let row = i / cols;
            let y = row as f32 * (row_h + ui.spacing().item_spacing.y);
            let view_h = ui.available_height();
            let off = ui.ctx().memory(|m| m.data.get_temp::<f32>(egui::Id::unique("grid_off"))).unwrap_or(0.0);
            if y < off || y + row_h > off + view_h {
                scroll = scroll.vertical_scroll_offset((y - view_h / 2.0 + row_h / 2.0).max(0.0));
            }
        }
        self.visible.clear();
        let order = self.order.clone();
        let out = scroll.show_rows(ui, row_h, rows, |ui, range| {
            for r in range {
                ui.horizontal(|ui| {
                    for c in 0..cols {
                        let i = r * cols + c;
                        if let Some(&id) = order.get(i) {
                            self.visible.insert(id);
                            self.thumb_cell(ui, id, size);
                        }
                    }
                });
            }
        });
        ui.ctx().memory_mut(|m| m.data.insert_temp(egui::Id::unique("grid_off"), out.state.clamped_offset().y));
        self.scroll_to_cursor = false;
        self.finish_spray(ui);
    }

    pub(super) fn filmstrip(&mut self, ui: &mut Ui) {
        let Some(ci) = self.cursor_index() else { return };
        let h = ui.available_height() - 8.0;
        let w = h * 1.3;
        let n_side = ((ui.available_width() / (w + 4.0)) as usize / 2).max(1);
        let lo = ci.saturating_sub(n_side);
        let hi = (ci + n_side + 1).min(self.order.len());
        let order = self.order[lo..hi].to_vec();
        ui.horizontal_centered(|ui| {
            for id in order {
                self.visible.insert(id);
                let Some(e) = self.lib.get(id).cloned() else { continue };
                let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
                let p = ui.painter();
                p.rect_filled(rect, 3.0, if e.label != Label::None { label_color(e.label).linear_multiply(0.3) } else { Color32::from_gray(35) });
                if let Some(tex) = self.thumbs.get(&id) {
                    let r = crate::view::fit_rect(tex.resolution_vec2(), rect.shrink(3.0));
                    let tint = if e.flag == Flag::Reject { Color32::from_gray(80) } else { Color32::WHITE };
                    p.image(tex.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint);
                }
                if e.flag == Flag::Pick {
                    p.text(rect.min + vec2(4.0, 2.0), egui::Align2::LEFT_TOP, "⚑", egui::FontId::proportional(14.0), Color32::from_rgb(120, 230, 120));
                }
                if e.rating > 0 {
                    p.text(rect.left_bottom() + vec2(4.0, -2.0), egui::Align2::LEFT_BOTTOM, "★".repeat(e.rating as usize), egui::FontId::proportional(10.0), Color32::from_rgb(240, 200, 80));
                }
                if self.cursor == Some(id) {
                    p.rect_stroke(rect, 3.0, Stroke::new(2.0, Color32::WHITE), StrokeKind::Inside);
                } else if self.selection.contains(&id) {
                    p.rect_stroke(rect, 3.0, Stroke::new(1.0, Color32::GRAY), StrokeKind::Inside);
                }
                if resp.clicked() {
                    let m = ui.input(|i| i.modifiers);
                    if m.command {
                        if !self.selection.insert(id) {
                            self.selection.remove(&id);
                        }
                    } else {
                        self.set_cursor(id, m.shift);
                    }
                }
            }
        });
    }

    /// Draw one photo zoomable in `area` (loupe and survey tiles).
    fn photo(&mut self, ui: &mut Ui, id: usize, area: Rect, zoom: &mut Zoom, interactive: bool) -> egui::Response {
        let resp = ui.allocate_rect(area, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let (tex, size) = match (self.loupe.get(&id), self.thumbs.get(&id)) {
            (Some((t, s)), _) => (Some(t.clone()), vec2(s.0 as f32, s.1 as f32)),
            (None, Some(t)) => (Some(t.clone()), t.resolution_vec2()),
            _ => (None, vec2(3.0, 2.0)),
        };
        if interactive {
            zoom.handle(ui, &resp, size, area, true);
            if resp.double_clicked() {
                zoom.toggle(size, area, ppp, resp.interact_pointer_pos());
            }
        }
        let img_rect = zoom.image_rect(size, area, ppp);
        // at 100 % show the full-resolution decode once it is ready
        let full = self.full.as_ref().filter(|(fid, _)| *fid == id).map(|(_, t)| t.clone());
        if !zoom.fit && full.is_none() && !self.pool.is_done(id, JobKind::Full) {
            if let Some(e) = self.lib.get(id) {
                self.pool.request(self.job(e, JobKind::Full), -1);
            }
        }
        match full.filter(|_| !zoom.fit).or(tex) {
            Some(t) => paint_image(ui, &t, img_rect, area),
            None => {
                let msg = match self.failed.get(&(id, JobKind::Loupe)) {
                    Some(e) => format!("Cannot show this file:\n{e}"),
                    None => "Loading…".into(),
                };
                ui.painter().text(area.center(), egui::Align2::CENTER_CENTER, msg, egui::FontId::proportional(16.0), Color32::GRAY);
            }
        }
        resp
    }

    pub(super) fn loupe_view(&mut self, ui: &mut Ui) {
        let Some(id) = self.cursor else {
            ui.label("No photo selected");
            return;
        };
        let (area, _) = (ui.available_rect_before_wrap(), ());
        let mut zoom = self.zoom;
        self.photo(ui, id, area, &mut zoom, true);
        self.zoom = zoom;
        // overlay
        if let Some(e) = self.lib.get(id).cloned() {
            let mut lines = vec![e.name.clone()];
            if let Some(m) = &e.meta {
                let ex = m.exposure_line();
                if !ex.is_empty() {
                    lines.push(ex);
                }
            }
            let flag = match e.flag {
                Flag::Pick => "  ⚑ Pick",
                Flag::Reject => "  ✖ Reject",
                Flag::None => "",
            };
            lines.push(format!("{}{flag}", stars(e.rating)));
            if let Some((i, n)) = self.lib.burst_of(id) {
                lines.push(format!("Burst {i}/{n}"));
            }
            if let Some(s) = &e.suggestion
                && e.flag == Flag::None
            {
                lines.push(format!("⚠ {}", s.reason));
            }
            let text = lines.join("\n");
            let pos = area.min + vec2(10.0, 10.0);
            let galley = ui.painter().layout_no_wrap(text, egui::FontId::proportional(14.0), Color32::WHITE);
            let bg = Rect::from_min_size(pos - vec2(6.0, 4.0), galley.size() + vec2(12.0, 8.0));
            ui.painter().rect_filled(bg, 4.0, Color32::from_black_alpha(150));
            ui.painter().galley(pos, galley, Color32::WHITE);
            if !self.zoom.fit {
                ui.painter().text(area.right_top() + vec2(-10.0, 10.0), egui::Align2::RIGHT_TOP, format!("{:.0}%", self.zoom.scale * 100.0), egui::FontId::proportional(14.0), Color32::WHITE);
            }
        }
    }

    /// Compare the selected photos side by side (or the current and the next one). Zoom is shared,
    /// so 100 % on one shows the same spot on all — the quickest way to pick the sharpest of a burst.
    pub(super) fn survey(&mut self, ui: &mut Ui) {
        let mut ids: Vec<usize> = if self.selection.len() > 1 {
            self.order.iter().filter(|i| self.selection.contains(i)).copied().take(16).collect()
        } else if let Some(g) = self.cursor.and_then(|c| self.lib.get(c)).map(|e| e.burst)
            && self.order.iter().filter(|i| self.lib.get(**i).is_some_and(|e| e.burst == g)).count() > 1
        {
            // the whole group of near-identical frames, like Aftershoot's group view
            self.order.iter().filter(|i| self.lib.get(**i).is_some_and(|e| e.burst == g)).copied().take(16).collect()
        } else {
            let i = self.cursor_index().unwrap_or(0);
            self.order.iter().skip(i).take(2).copied().collect()
        };
        if ids.is_empty() {
            return;
        }
        ids.dedup();
        let area = ui.available_rect_before_wrap();
        let n = ids.len();
        let cols = (n as f32).sqrt().ceil() as usize;
        let cols = if n == 2 { 2 } else { cols };
        let rows = n.div_ceil(cols);
        let cw = area.width() / cols as f32;
        let ch = area.height() / rows as f32;
        let mut zoom = self.zoom;
        for (k, id) in ids.iter().enumerate() {
            let r = Rect::from_min_size(area.min + vec2((k % cols) as f32 * cw, (k / cols) as f32 * ch), vec2(cw, ch)).shrink(3.0);
            let resp = self.photo(ui, *id, r, &mut zoom, true);
            if resp.clicked() {
                self.cursor = Some(*id);
            }
            if let Some(e) = self.lib.get(*id) {
                let flag = match e.flag {
                    Flag::Pick => " ⚑",
                    Flag::Reject => " ✖",
                    Flag::None => "",
                };
                ui.painter().text(r.left_top() + vec2(6.0, 4.0), egui::Align2::LEFT_TOP, format!("{}  {}{flag}", e.name, stars(e.rating)), egui::FontId::proportional(13.0), Color32::WHITE);
            }
            let stroke = if self.cursor == Some(*id) { Stroke::new(2.0, Color32::WHITE) } else { Stroke::new(1.0, Color32::from_gray(60)) };
            ui.painter().rect_stroke(r, 2.0, stroke, StrokeKind::Outside);
        }
        self.zoom = zoom;
    }

    /// Ask the workers for what the current view needs, most urgent first.
    /// Faces recognised across the library: click to show that person's photos, name them once.
    fn people_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("PEOPLE").small().strong());
            if self.filter.person.is_some() && ui.small_button("show everyone").clicked() {
                self.filter.person = None;
                self.order_dirty = true;
            }
        });
        let people: Vec<crate::people::Person> = self.lib.people.iter().filter(|p| p.photos >= 2 || p.name.is_some()).take(30).cloned().collect();
        if people.is_empty() {
            ui.label(RichText::new("People appear here once faces are found in two or more photos.").weak().small());
            return;
        }
        self.people_covers = people.iter().map(|p| p.cover.0).collect();
        egui::ScrollArea::vertical().id_salt("people").max_height(220.0).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for p in &people {
                    let (rect, resp) = ui.allocate_exact_size(vec2(62.0, 80.0), Sense::click());
                    let face_r = Rect::from_min_size(rect.min + vec2(3.0, 0.0), vec2(56.0, 56.0));
                    let selected = self.filter.person.as_ref().is_some_and(|f| f.0 == p.id);
                    let painter = ui.painter();
                    painter.rect_filled(face_r, 28.0, Color32::from_gray(50));
                    if let (Some(tex), Some(f)) = (self.thumbs.get(&p.cover.0), self.lib.get(p.cover.0).and_then(|e| e.metrics.as_ref()).and_then(|m| m.faces.get(p.cover.1))) {
                        let pad = 0.15;
                        let uv = Rect::from_min_max(
                            pos2((f.rect[0] - f.rect[2] * pad).max(0.0), (f.rect[1] - f.rect[3] * pad).max(0.0)),
                            pos2((f.rect[0] + f.rect[2] * (1.0 + pad)).min(1.0), (f.rect[1] + f.rect[3] * (1.0 + pad)).min(1.0)),
                        );
                        painter.image(tex.id(), face_r, uv, Color32::WHITE);
                    } else if let Some(e) = self.lib.get(p.cover.0) {
                        // ask for the thumbnail so the face can be shown
                        let j = self.job(e, JobKind::Thumb);
                        self.pool.request(j, 500);
                    }
                    if selected {
                        painter.rect_stroke(face_r, 4.0, Stroke::new(2.0, Color32::WHITE), StrokeKind::Outside);
                    }
                    let label = p.name.clone().unwrap_or_else(|| format!("Person {}", p.id + 1));
                    let short: String = label.chars().take(10).collect();
                    painter.text(pos2(rect.center().x, face_r.max.y + 3.0), egui::Align2::CENTER_TOP, short, egui::FontId::proportional(11.0), Color32::LIGHT_GRAY);
                    painter.text(face_r.right_top(), egui::Align2::RIGHT_TOP, format!("{}", p.photos), egui::FontId::proportional(10.0), Color32::from_rgb(240, 200, 80));
                    let resp = resp.on_hover_text(format!("{label}: {} photos. Click to show, right-click to name.", p.photos));
                    if resp.clicked() {
                        self.filter.person = if selected { None } else { Some((p.id, p.name.clone())) };
                        self.order_dirty = true;
                    }
                    if resp.secondary_clicked() {
                        self.renaming = Some((p.id, p.name.clone().unwrap_or_default()));
                    }
                }
            });
        });
        if let Some((id, mut name)) = self.renaming.take() {
            let mut done = false;
            let mut keep = true;
            ui.horizontal(|ui| {
                ui.label("Name:");
                let r = ui.add(egui::TextEdit::singleline(&mut name).desired_width(110.0));
                r.request_focus();
                if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) || ui.small_button("Save").clicked() {
                    done = true;
                }
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    keep = false;
                }
            });
            if done {
                if let Some(p) = self.lib.people.get(id) {
                    let c = p.centroid.clone();
                    self.lib.people_db.set_name(&c, &name);
                    let _ = self.lib.people_db.save();
                    self.lib.update_people();
                    self.order_dirty = true;
                    self.toast(format!("Named {name}"));
                }
            } else if keep {
                self.renaming = Some((id, name));
            }
        }
    }

    pub(super) fn prefetch(&mut self) {
        let Some(ci) = self.cursor_index() else { return };
        let near: Vec<(usize, i64)> = [0isize, 1, -1, 2, 3, -2]
            .iter()
            .enumerate()
            .filter_map(|(k, d)| {
                let j = ci as isize + d;
                (j >= 0 && (j as usize) < self.order.len()).then(|| (self.order[j as usize], k as i64))
            })
            .collect();
        // Develop decodes the photo itself and needs the cores: no loupe previews or library
        // backfill while it is open, only the filmstrip thumbnails on screen.
        let developing = self.view == View::Develop;
        if developing {
            self.pool.drop_pending(&[JobKind::Loupe]);
        }
        if self.view != View::Grid && !developing {
            for (id, pri) in &near {
                if !self.loupe.contains_key(id) && !self.pool.is_done(*id, JobKind::Loupe) && !self.failed.contains_key(&(*id, JobKind::Loupe)) {
                    if let Some(e) = self.lib.get(*id) {
                        self.pool.request(self.job(e, JobKind::Loupe), *pri);
                    }
                }
            }
        }
        let visible: Vec<usize> = self.visible.iter().copied().collect();
        for id in visible {
            if !self.thumbs.contains_key(&id) && !self.failed.contains_key(&(id, JobKind::Thumb)) {
                if self.pool.is_done(id, JobKind::Thumb) {
                    // generated earlier while off screen: load it again from the disk cache
                    self.pool.forget(id, JobKind::Thumb);
                }
                let pos = self.pos_of(id).unwrap_or(0) as i64;
                let pri = 10 + (pos - ci as i64).abs();
                if let Some(e) = self.lib.get(id) {
                    self.pool.request(self.job(e, JobKind::Thumb), pri);
                }
            }
        }
        // build every thumbnail (and its focus metrics) in the background, slowly
        if !developing && self.pool.pending_count() < 4 {
            let todo = |id: &usize| !self.thumbs.contains_key(id) && !self.pool.is_done(*id, JobKind::Thumb) && !self.failed.contains_key(&(*id, JobKind::Thumb));
            // everything before `backfill_next` is built already: start there instead of walking the
            // whole library every frame (once all thumbnails existed, that walk never stopped)
            let start = self.backfill_next.min(self.order.len());
            let skip = self.order[start..].iter().take_while(|id| !todo(id)).count();
            let from = start + skip;
            let next: Vec<Job> = self.order[from..]
                .iter()
                .filter(|id| todo(id))
                .take(16)
                .filter_map(|id| self.lib.get(*id).map(|e| self.job(e, JobKind::Thumb)))
                .collect();
            self.backfill_next = from;
            for (i, j) in next.into_iter().enumerate() {
                self.pool.request(j, 100_000 + i as i64);
            }
        }
    }

    pub(super) fn handle_drops(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        for p in dropped {
            if p.is_dir() {
                self.add_folder(p);
            } else if let Some(parent) = p.parent() {
                self.add_folder(parent.to_path_buf());
            }
        }
    }

    pub(super) fn develop_view(&mut self, ui: &mut Ui) {
        let Some(id) = self.cursor else { return };
        let Some(e) = self.lib.get(id).cloned() else { return };
        if self.develop.as_ref().is_none_or(|d| d.id != id) {
            self.close_develop();
            self.develop = Some(Develop::open(ui.ctx(), &e));
        }
        let d = self.develop.as_mut().unwrap();
        d.ai_settings = Some(self.ai.settings.clone());
        if d.style.as_ref().map(|s| (s.1, s.2.as_str())) != self.brain.active_profile().map(|p| (p.strength, p.name.as_str())) {
            d.style = self
                .brain
                .active_profile()
                .filter(|p| Some(&p.base_model) == self.brain.model_version.as_ref())
                .and_then(|p| Some((std::sync::Arc::new(p.edit.clone()?), p.strength, p.name.clone())));
        }
        let saved = d.ui(ui);
        if let Some(edited) = saved {
            // Use the preview already on screen for the thumbnail instead of decoding the RAW again
            // on every autosave. The cached thumbnail is rebuilt once, when Develop closes.
            match d.thumbnail(crate::jobs::THUMB_EDGE) {
                Some(img) => {
                    if let Some(e) = self.lib.get_mut(id) {
                        e.edited = edited;
                    }
                    self.pool.forget(id, JobKind::Thumb);
                    self.failed.remove(&(id, JobKind::Thumb));
                    let tex = ui.ctx().load_texture(format!("t{id}"), super::to_color_image(&img), super::tex_options());
                    self.thumbs.insert(id, tex);
                }
                None => self.mark_edited(id, edited),
            }
        }
    }

    pub(super) fn export_window(&mut self, ctx: &egui::Context) {
        if !self.export.open {
            return;
        }
        let mut open = true;
        let ids = self.entry_ids_for_export();
        egui::Window::new("Export").open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            let ex = &mut self.export;
            ui.horizontal(|ui| {
                ui.label("Photos:");
                ui.selectable_value(&mut ex.scope, ExportScope::Current, "Current");
                ui.selectable_value(&mut ex.scope, ExportScope::Selected, "Selected");
                ui.selectable_value(&mut ex.scope, ExportScope::Picks, "Picks");
                ui.selectable_value(&mut ex.scope, ExportScope::Filtered, "All shown");
            });
            ui.label(RichText::new(format!("{} photos will be exported", ids.len())).strong());
            ui.separator();
            ui.label("Formats (each photo is written in every format ticked):");
            ui.horizontal_wrapped(|ui| {
                for f in export::Format::ALL {
                    let mut on = ex.settings.formats.contains(&f);
                    if ui.checkbox(&mut on, f.label()).changed() {
                        if on {
                            ex.settings.formats.push(f);
                        } else {
                            ex.settings.formats.retain(|x| *x != f);
                        }
                    }
                }
            });
            ui.add(egui::Slider::new(&mut ex.settings.quality, 50..=100).text("Quality (JPEG, AVIF)"));
            ui.checkbox(&mut ex.settings.sixteen_bit, "16-bit TIFF and PNG");
            ui.horizontal(|ui| {
                ui.checkbox(&mut ex.resize, "Resize long edge to");
                ui.add_enabled(ex.resize, egui::DragValue::new(&mut ex.edge).range(256..=20000).suffix(" px"));
                for p in [1080u32, 2048, 3840] {
                    if ui.small_button(p.to_string()).clicked() {
                        ex.resize = true;
                        ex.edge = p;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Folder:");
                ui.label(RichText::new(ex.settings.folder.display().to_string()).monospace());
                if ui.button("Choose…").clicked()
                    && let Some(d) = rfd::FileDialog::new().set_directory(&ex.settings.folder).pick_folder()
                {
                    ex.settings.folder = d;
                }
            });
            ui.horizontal(|ui| {
                ui.label("File name:");
                ui.text_edit_singleline(&mut ex.settings.template);
            });
            ui.label(RichText::new("Tokens: {name} {seq} {date} {rating} {camera}").weak().small());
            ui.horizontal(|ui| {
                ui.label("If a file exists:");
                ui.selectable_value(&mut ex.settings.exists, export::Exists::Rename, "Add a number");
                ui.selectable_value(&mut ex.settings.exists, export::Exists::Overwrite, "Overwrite");
                ui.selectable_value(&mut ex.settings.exists, export::Exists::Skip, "Skip");
            });
            ui.checkbox(&mut ex.settings.metadata, "Include camera and exposure metadata (EXIF)");
            ui.separator();
            let (done, total, finished, errors, last) = {
                let p = ex.progress.lock().unwrap_or_else(|e| e.into_inner());
                (p.done, p.total, p.finished, p.errors.clone(), p.written.last().cloned())
            };
            if ex.running {
                ui.add(egui::ProgressBar::new(if total > 0 { done as f32 / total as f32 } else { 0.0 }).text(format!("{done} / {total}")));
                if finished {
                    ex.running = false;
                }
                if ui.button("Cancel").clicked() {
                    ex.cancel.store(true, Ordering::Relaxed);
                }
            } else {
                let can = !ids.is_empty() && !ex.settings.formats.is_empty();
                if ui.add_enabled(can, egui::Button::new(RichText::new("Export").strong())).clicked() {
                    ex.settings.long_edge = ex.resize.then_some(ex.edge);
                    let items: Vec<export::Item> = ids
                        .iter()
                        .filter_map(|id| self.lib.get(*id))
                        .map(|e| export::Item { primary: e.primary.clone(), preview_src: e.preview_source().to_path_buf(), rating: e.rating })
                        .collect();
                    ex.cancel = Arc::new(AtomicBool::new(false));
                    ex.running = true;
                    let c = ctx.clone();
                    export::spawn(items, ex.settings.clone(), ex.progress.clone(), ex.cancel.clone(), move || c.request_repaint());
                }
                if finished && total > 0 {
                    ui.label(format!("Done: {} of {total} exported to {}", total - errors.len(), ex.settings.folder.display()));
                    if let Some(l) = last {
                        ui.label(RichText::new(format!("Last file: {}", l.display())).weak().small());
                    }
                }
            }
            for e in errors.iter().take(5) {
                ui.label(RichText::new(e).color(Color32::from_rgb(230, 90, 90)).small());
            }
        });
        if !open {
            self.export.open = false;
        }
    }

    pub(super) fn help_window(&mut self, ctx: &egui::Context) {
        if !self.show_help {
            return;
        }
        let mut open = true;
        egui::Window::new("Keyboard shortcuts").open(&mut open).show(ctx, |ui| {
            egui::Grid::new("keys").num_columns(2).striped(true).show(ui, |ui| {
                for (k, v) in [
                    ("← → (↑ ↓ in grid)", "Previous / next photo"),
                    ("0 – 5", "Star rating"),
                    ("P / X / U", "Pick / reject / unflag"),
                    ("Backspace", "Reject"),
                    ("Delete", "Move to Trash (asks first; right-click a photo for move, copy, rename)"),
                    ("`", "Cycle flag"),
                    ("6 7 8 9", "Red / yellow / green / blue label"),
                    ("Shift + any of the above", "Apply and go to the next photo"),
                    ("G / E / C / D", "Library / loupe / compare / develop"),
                    ("B (grid)", "Spray can on / off"),
                    ("Z or Space, double-click", "Toggle 100 % zoom"),
                    ("Mouse wheel, drag", "Zoom and pan"),
                    ("Ctrl+Z / Ctrl+Shift+Z", "Undo / redo"),
                    ("Ctrl+A", "Select all shown"),
                    ("Ctrl+Shift+C / V", "Copy / paste edit settings"),
                    ("Ctrl+E", "Export"),
                    ("Ctrl+O", "Add folders"),
                    ("\\", "Develop: before / after"),
                    ("R / B / M", "Develop: crop / brush / masks"),
                    ("F11", "Full screen"),
                ] {
                    ui.label(RichText::new(k).monospace());
                    ui.label(v);
                    ui.end_row();
                }
            });
        });
        if !open {
            self.show_help = false;
        }
    }
}

#[allow(dead_code)]
fn _unused(_: Vec2) {}
