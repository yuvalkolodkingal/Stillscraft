//! Photo management in the app: delete to trash, move, copy, rename, new folder, show in folder.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crossbeam_channel::Receiver;
use egui::{Color32, RichText, Ui};

use super::StillscraftApp;
use crate::jobs::JobKind;
use crate::library::Entry;
use crate::manage::{self, Op, Outcome};
use crate::sidecar::Flag;

#[derive(Default)]
pub struct ManageUi {
    /// photos waiting for "Move to Trash" to be confirmed
    confirm_trash: Option<Vec<usize>>,
    rename: Option<(usize, String, Option<String>)>,
    /// parent folder, name, error
    new_folder: Option<(PathBuf, String, Option<String>)>,
    busy: Option<(String, Receiver<Outcome>)>,
    /// rating, flag, label and keywords of the photos being moved, as they were when the move began
    moving: HashMap<usize, Marks>,
}

type Marks = (u8, crate::sidecar::Flag, crate::sidecar::Label, Vec<String>);

fn marks(e: &Entry) -> Marks {
    (e.rating, e.flag, e.label, e.keywords.clone())
}

impl StillscraftApp {
    /// The photos an action applies to: the selection when `id` is part of it, otherwise just `id`.
    fn targets_for(&self, id: usize) -> Vec<usize> {
        if self.selection.contains(&id) {
            self.order.iter().copied().filter(|i| self.selection.contains(i)).collect()
        } else {
            vec![id]
        }
    }

    /// The selection, or the photo under the cursor.
    pub(super) fn current_targets(&self) -> Vec<usize> {
        if self.selection.is_empty() {
            self.cursor.into_iter().collect()
        } else {
            self.order.iter().copied().filter(|i| self.selection.contains(i)).collect()
        }
    }

    /// A dialog that takes the keyboard is open (photo shortcuts pause).
    pub(super) fn manage_modal(&self) -> bool {
        self.manage.confirm_trash.is_some() || self.manage.rename.is_some() || self.manage.new_folder.is_some()
    }

    pub(super) fn ask_trash(&mut self, ids: Vec<usize>) {
        if !ids.is_empty() && self.manage.busy.is_none() {
            self.manage.confirm_trash = Some(ids);
        }
    }

    fn start_op(&mut self, label: String, op: Op) {
        self.manage.moving.clear();
        if let Op::Transfer { plans, copy: false } = &op {
            for p in plans {
                if let Some(e) = self.lib.get(p.id) {
                    self.manage.moving.insert(p.id, marks(e));
                }
            }
        }
        let (tx, rx) = crossbeam_channel::bounded(1);
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let out = manage::run(op);
            let _ = tx.send(out);
            ctx.request_repaint();
        });
        self.manage.busy = Some((label, rx));
    }

    fn transfer(&mut self, ids: Vec<usize>, copy: bool) {
        let verb = if copy { "Copy" } else { "Move" };
        let Some(dest) = rfd::FileDialog::new().set_title(format!("{verb} {} photos to…", ids.len())).pick_folder() else { return };
        let entries: Vec<&Entry> = ids.iter().filter_map(|id| self.lib.get(*id)).collect();
        let (plans, errors) = manage::plan_transfer(&entries, &dest);
        for e in errors.iter().take(1) {
            self.toast(format!("Skipped: {e}"));
        }
        if plans.is_empty() {
            if errors.is_empty() {
                self.toast("Already in that folder");
            }
            return;
        }
        let n = plans.len();
        self.start_op(format!("{}ing {n} photos…", if copy { "Copy" } else { "Mov" }), Op::Transfer { plans, copy });
    }

    pub(super) fn poll_manage(&mut self) {
        let Some((_, rx)) = &self.manage.busy else { return };
        let Ok(out) = rx.try_recv() else { return };
        self.manage.busy = None;
        match out {
            Outcome::Trashed { ids, errors } => {
                let gone: HashSet<usize> = ids.iter().copied().collect();
                let files: Vec<PathBuf> = ids.iter().filter_map(|id| self.lib.get(*id)).flat_map(|e| e.files().into_iter().map(Path::to_path_buf)).collect();
                let mut col_changed = false;
                for c in &mut self.collections {
                    if let crate::collections::Kind::Photos(v) = &c.kind
                        && v.iter().any(|p| files.contains(p))
                    {
                        crate::collections::remove(c, &files);
                        col_changed = true;
                    }
                }
                if col_changed {
                    let _ = crate::collections::save(&self.collections);
                }
                self.lib.remove_ids(&gone);
                for id in &ids {
                    self.thumbs.remove(id);
                    self.loupe.remove(id);
                    self.selection.remove(id);
                }
                self.order_dirty = true;
                self.regroup_pending = true;
                let msg = format!("Moved {} photos to the Trash (restore them from your system's Trash)", ids.len());
                self.toast(match errors.first() {
                    Some(e) => format!("{msg}. {} failed: {e}", errors.len()),
                    None => msg,
                });
            }
            Outcome::Moved { done, errors } => {
                let n = done.len();
                let mut new_roots = Vec::new();
                for p in done {
                    if let Some(d) = p.moves.iter().find_map(|m| m.to.parent())
                        && !self.lib.folders.iter().any(|r| d.starts_with(r))
                        && !new_roots.iter().any(|r: &PathBuf| r == d)
                    {
                        new_roots.push(d.to_path_buf());
                    }
                    self.relocate(p.id, &p.moves);
                    // a rating or label changed while the files were on their way was written to the old
                    // place and dropped: write it again at the new one
                    if let Some(e) = self.lib.get(p.id)
                        && self.manage.moving.get(&p.id).is_some_and(|m| *m != marks(e))
                    {
                        let _ = crate::library::write_state(e);
                    }
                    self.thumbs.remove(&p.id);
                    self.failed.retain(|(i, _), _| *i != p.id);
                    self.pool.forget(p.id, JobKind::Thumb);
                }
                // a photo moved outside the library: show its new folder in the list
                for r in new_roots {
                    if !self.lib.folders.contains(&r) {
                        self.lib.folders.push(r);
                    }
                }
                self.order_dirty = true;
                self.toast(match errors.first() {
                    Some(e) => format!("Moved {n} photos. {} failed: {e}", errors.len()),
                    None => format!("Moved {n} photos"),
                });
            }
            Outcome::Copied { dest_dirs, n, errors } => {
                for d in dest_dirs {
                    match self.lib.folders.iter().find(|r| d.starts_with(r)).cloned() {
                        Some(root) => self.scan(root),
                        None => self.add_folder(d),
                    }
                }
                self.toast(match errors.first() {
                    Some(e) => format!("Copied {n} photos. {} failed: {e}", errors.len()),
                    None => format!("Copied {n} photos"),
                });
            }
        }
    }

    /// Right-click menu on a photo.
    pub(super) fn photo_menu(&mut self, ui: &mut Ui, id: usize) {
        let ids = self.targets_for(id);
        let n = ids.len();
        let what = if n == 1 { "photo".to_string() } else { format!("{n} photos") };
        let busy = self.manage.busy.is_some();
        if ui.button("Show in folder").clicked() {
            if let Some(e) = self.lib.get(id) {
                manage::reveal(&e.primary);
            }
            ui.close();
        }
        if n == 1 && ui.add_enabled(!busy, egui::Button::new("Rename…")).clicked() {
            if let Some(e) = self.lib.get(id) {
                let stem = e.primary.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                self.manage.rename = Some((id, stem, None));
            }
            ui.close();
        }
        if ui.add_enabled(!busy, egui::Button::new(format!("Move {what} to folder…"))).clicked() {
            ui.close();
            self.transfer(ids.clone(), false);
        }
        if ui.add_enabled(!busy, egui::Button::new(format!("Copy {what} to folder…"))).clicked() {
            ui.close();
            self.transfer(ids.clone(), true);
        }
        ui.separator();
        if ui.add_enabled(!busy, egui::Button::new(RichText::new(format!("Move {what} to Trash…")).color(Color32::from_rgb(240, 110, 90)))).clicked() {
            self.ask_trash(ids);
            ui.close();
        }
    }

    /// Right-click menu on a folder in the library panel.
    pub(super) fn folder_menu(&mut self, ui: &mut Ui, folder: &Path) {
        if ui.button("Open in file manager").clicked() {
            manage::reveal(folder);
            ui.close();
        }
        if ui.button("New folder inside…").clicked() {
            self.manage.new_folder = Some((folder.to_path_buf(), String::new(), None));
            ui.close();
        }
        let sel = self.current_targets();
        if !sel.is_empty() && ui.add_enabled(self.manage.busy.is_none(), egui::Button::new(format!("Move {} selected here", sel.len()))).clicked() {
            ui.close();
            let entries: Vec<&Entry> = sel.iter().filter_map(|id| self.lib.get(*id)).collect();
            let (plans, errors) = manage::plan_transfer(&entries, folder);
            if let Some(e) = errors.first() {
                self.toast(format!("Skipped: {e}"));
            }
            if !plans.is_empty() {
                let n = plans.len();
                self.start_op(format!("Moving {n} photos…"), Op::Transfer { plans, copy: false });
            }
        }
    }

    /// "Delete rejected" in the library panel.
    pub(super) fn trash_rejects_button(&mut self, ui: &mut Ui) {
        let rejects: Vec<usize> = self.order.iter().copied().filter(|id| self.lib.get(*id).is_some_and(|e| e.flag == Flag::Reject)).collect();
        if rejects.is_empty() {
            return;
        }
        if ui
            .add_enabled(self.manage.busy.is_none(), egui::Button::new(format!("🗑 Delete {} rejected…", rejects.len())))
            .on_hover_text("Moves the rejected photos shown to the Trash, with their sidecars")
            .clicked()
        {
            self.ask_trash(rejects);
        }
    }

    pub(super) fn manage_windows(&mut self, ctx: &egui::Context) {
        if let Some((label, _)) = &self.manage.busy {
            egui::Area::new(egui::Id::new("manage-busy")).anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -40.0)).show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(label.as_str());
                    });
                });
            });
        }

        if let Some(ids) = self.manage.confirm_trash.clone() {
            let mut close = false;
            let n = ids.len();
            let files: usize = ids.iter().filter_map(|id| self.lib.get(*id)).map(|e| e.files().len()).sum();
            egui::Window::new("Move to Trash").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0)).show(ctx, |ui| {
                let name = (n == 1).then(|| self.lib.get(ids[0]).map(|e| e.name.clone())).flatten();
                ui.label(match name {
                    Some(nm) => format!("Move {nm} to the Trash?"),
                    None => format!("Move {n} photos ({files} image files) to the Trash?"),
                });
                ui.label(RichText::new("Their sidecars and XMP files go too. You can restore them from your system's Trash.").weak().small());
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let go = ui.button(RichText::new("Move to Trash").strong().color(Color32::from_rgb(240, 110, 90)));
                    if go.clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        let items: Vec<(usize, Vec<PathBuf>)> = ids.iter().filter_map(|id| self.lib.get(*id)).map(|e| (e.id, manage::files_of(e))).filter(|(_, f)| !f.is_empty()).collect();
                        self.start_op(format!("Moving {n} photos to the Trash…"), Op::Trash(items));
                        close = true;
                    }
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        close = true;
                    }
                });
            });
            if close {
                self.manage.confirm_trash = None;
            }
        }

        if let Some((id, mut name, err)) = self.manage.rename.take() {
            let mut keep = true;
            let mut submit = false;
            egui::Window::new("Rename photo").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0)).show(ctx, |ui| {
                let ext = self.lib.get(id).and_then(|e| e.primary.extension()).map(|x| format!(".{}", x.to_string_lossy())).unwrap_or_default();
                ui.horizontal(|ui| {
                    let r = ui.add(egui::TextEdit::singleline(&mut name).desired_width(240.0));
                    r.request_focus();
                    ui.label(ext);
                    submit = (r.lost_focus() || r.has_focus()) && ui.input(|i| i.key_pressed(egui::Key::Enter));
                });
                ui.label(RichText::new("The RAW+JPEG pair, sidecars and XMP are renamed together.").weak().small());
                if let Some(e) = &err {
                    ui.label(RichText::new(e).color(Color32::from_rgb(240, 110, 90)).small());
                }
                ui.horizontal(|ui| {
                    submit |= ui.button("Rename").clicked();
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        keep = false;
                    }
                });
            });
            let mut err = err;
            if submit && keep {
                match self.lib.get(id).map(|e| manage::plan_rename(e, &name)) {
                    Some(Ok(plan)) => {
                        self.start_op("Renaming…".into(), Op::Transfer { plans: vec![plan], copy: false });
                        keep = false;
                    }
                    Some(Err(e)) => err = Some(format!("{e:#}")),
                    None => keep = false,
                }
            }
            if keep {
                self.manage.rename = Some((id, name, err));
            }
        }

        if let Some((parent, mut name, err)) = self.manage.new_folder.take() {
            let mut keep = true;
            let mut submit = false;
            egui::Window::new("New folder").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0)).show(ctx, |ui| {
                ui.label(RichText::new(format!("Inside {}", parent.display())).weak().small());
                let r = ui.add(egui::TextEdit::singleline(&mut name).hint_text("Folder name").desired_width(260.0));
                r.request_focus();
                submit = (r.lost_focus() || r.has_focus()) && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if let Some(e) = &err {
                    ui.label(RichText::new(e).color(Color32::from_rgb(240, 110, 90)).small());
                }
                let nsel = self.current_targets().len();
                ui.label(RichText::new(if nsel > 0 { format!("Right-click the new folder to move the {nsel} selected photos into it.") } else { String::new() }).weak().small());
                ui.horizontal(|ui| {
                    submit |= ui.button("Create").clicked();
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        keep = false;
                    }
                });
            });
            let mut err = err;
            if submit && keep {
                let n = name.trim();
                if n.is_empty() || n.contains(['/', '\\']) || n == "." || n == ".." {
                    err = Some("Not a valid folder name".into());
                } else {
                    let dir = parent.join(n);
                    match std::fs::create_dir(&dir) {
                        Ok(()) => {
                            self.extra_folders.insert(dir.clone());
                            for a in dir.ancestors().skip(1) {
                                self.open_folders.insert(a.to_path_buf());
                            }
                            self.toast(format!("Created {}", dir.display()));
                            keep = false;
                        }
                        Err(e) => err = Some(e.to_string()),
                    }
                }
            }
            if keep {
                self.manage.new_folder = Some((parent, name, err));
            }
        }
    }
}
