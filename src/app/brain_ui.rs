//! The "MY STYLE" panel: model size, personal profiles (train, switch, strength, export, import)
//! and importing past work into the training history. Also feeds fingerprints to the library.

use std::sync::Arc;

use crossbeam_channel::{Receiver, unbounded};
use egui::{RichText, Ui};

use super::*;
use crate::brain::{Choice, Size};
use crate::profiles::{Profile, Progress};

#[derive(Serialize, Deserialize, Clone, Default)]
pub struct BrainPersist {
    pub choice: Choice,
    pub profile: Option<String>,
}

#[derive(Default)]
pub struct BrainUi {
    pub persist: BrainPersist,
    /// size in use once the model has loaded
    pub size: Option<Size>,
    pub model_version: Option<String>,
    pub loading: Option<Receiver<Result<Option<Size>, String>>>,
    pub status: String,
    pub profiles: Vec<Profile>,
    pub training: Option<(Progress, Receiver<Result<Profile, String>>)>,
    pub importing: Option<Receiver<Result<crate::training::ImportReport, String>>>,
    pub new_name: String,
    /// next place in the display order that may still need a fingerprint
    pub fp_next: usize,
}

impl BrainUi {
    pub fn active_profile(&self) -> Option<&Profile> {
        let name = self.persist.profile.as_ref()?;
        self.profiles.iter().find(|p| &p.name == name)
    }
}

impl StillscraftApp {
    /// Load the chosen model size in the background (the first Auto start runs the speed test).
    pub(super) fn start_brain(&mut self) {
        self.brain.profiles = crate::profiles::list();
        let (tx, rx) = unbounded();
        let choice = self.brain.persist.choice;
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(crate::brain::activate(choice).map_err(|e| format!("{e:#}")));
            ctx.request_repaint();
        });
        self.brain.loading = Some(rx);
        self.brain.status = "Loading the image model…".into();
    }

    /// Fingerprints belong to one model: when it changes they are made again.
    fn forget_fingerprints(&mut self) {
        for e in &mut self.lib.entries {
            e.fp = None;
        }
        let ids: Vec<usize> = self.lib.entries.iter().map(|e| e.id).collect();
        for id in ids {
            self.pool.forget(id, JobKind::Fingerprint);
            self.failed.remove(&(id, JobKind::Fingerprint));
        }
        self.brain.fp_next = 0;
    }

    /// Put the active profile's culling layer into the library (or take it out).
    pub(super) fn apply_profile(&mut self) {
        let layer = self
            .brain
            .active_profile()
            .filter(|p| Some(&p.base_model) == self.brain.model_version.as_ref())
            .and_then(|p| p.cull.clone().map(|h| (Arc::new(h), p.strength)));
        // no profile (or one without a culling layer): the general model, if there is one for this size
        self.lib.general_cull = match (&layer, self.brain.size, &self.brain.model_version) {
            (None, Some(size), Some(v)) => crate::editmodel::cull_general(size, v).map(|m| (m, 0.5)),
            _ => None,
        };
        self.lib.aesthetic = (layer.is_none() && crate::brain::aesthetic().is_some()).then_some(crate::cull::AESTHETIC_WEIGHT);
        crate::brain::WANT_AESTHETIC.store(self.lib.aesthetic.is_some(), std::sync::atomic::Ordering::Relaxed);
        self.lib.cull_layer = layer;
        self.regroup_pending = true;
    }

    fn train_profile(&mut self, p: Profile) {
        let Some(l) = crate::brain::active() else {
            self.toast("Install an image model first (see the Models folder in My style)");
            return;
        };
        let progress: Progress = Default::default();
        let pr = progress.clone();
        let (tx, rx) = unbounded();
        let ctx = self.ctx.clone();
        std::thread::Builder::new()
            .name("stillscraft-train".into())
            .spawn(move || {
                crate::sidecar::flush();
                let _ = tx.send(crate::profiles::train(p, &l, &pr).map_err(|e| format!("{e:#}")));
                ctx.request_repaint();
            })
            .expect("spawn trainer");
        self.brain.training = Some((progress, rx));
    }

    fn import_history(&mut self) {
        let roots = self.lib.folders.clone();
        let (tx, rx) = unbounded();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let items = crate::cli::import_items(&roots);
            let _ = tx.send(crate::training::import(&items).map_err(|e| format!("{e:#}")));
            ctx.request_repaint();
        });
        self.brain.importing = Some(rx);
    }

    /// Results of background work, and fingerprint requests (called every frame).
    pub(super) fn poll_brain(&mut self) {
        if let Some(rx) = &self.brain.loading
            && let Ok(r) = rx.try_recv()
        {
            self.brain.loading = None;
            match r {
                Ok(size) => {
                    self.brain.size = size;
                    let v = crate::brain::active().map(|l| l.manifest.version.clone());
                    if v != self.brain.model_version {
                        self.forget_fingerprints();
                    }
                    self.brain.model_version = v;
                    self.brain.status = match size {
                        Some(s) => format!("Image model: {}", s.name()),
                        None if crate::brain::installed().is_empty() => "No image model installed".into(),
                        None => "Image model off".into(),
                    };
                    // a profile made for another model refits itself from the history
                    if let Some(p) = self.brain.active_profile().cloned()
                        && size.is_some()
                        && p.base_model != *self.brain.model_version.as_ref().unwrap()
                        && !p.base_model.is_empty()
                    {
                        self.toast(format!("Refitting “{}” for the new image model…", p.name));
                        self.train_profile(p);
                    }
                    self.apply_profile();
                }
                Err(e) => {
                    self.brain.size = None;
                    self.brain.status = format!("The image model could not load ({e}); using the hand-made cull and auto edit");
                }
            }
        }
        if let Some((_, rx)) = &self.brain.training
            && let Ok(r) = rx.try_recv()
        {
            self.brain.training = None;
            match r {
                Ok(p) => {
                    let msg = match (&p.cull_check, &p.edit_check) {
                        (Some(c), _) => c.text(),
                        (None, Some(e)) => e.text(),
                        _ => "Not enough history yet: flag at least 12 photos yourself, or edit 20".into(),
                    };
                    if let Err(e) = p.save() {
                        self.toast(format!("Could not save the profile: {e:#}"));
                    } else {
                        self.toast(format!("“{}” trained. {msg}", p.name));
                    }
                    self.brain.persist.profile = Some(p.name.clone());
                    self.brain.profiles = crate::profiles::list();
                    self.apply_profile();
                }
                Err(e) => self.toast(format!("Training failed: {e}")),
            }
        }
        if let Some(rx) = &self.brain.importing
            && let Ok(r) = rx.try_recv()
        {
            self.brain.importing = None;
            match r {
                Ok(rep) => self.toast(format!("Added {} past edits ({} from Lightroom) and {} of your flags to the history", rep.edits, rep.from_xmp, rep.flags)),
                Err(e) => self.toast(format!("Import failed: {e}")),
            }
        }
        // fingerprints for the library, a few at a time after the thumbnails
        if self.brain.size.is_some() && self.develop.is_none() && self.pool.pending_count() < 4 {
            let start = self.brain.fp_next.min(self.order.len());
            let todo = |id: &usize| self.lib.get(*id).is_some_and(|e| e.fp.is_none()) && !self.pool.is_done(*id, JobKind::Fingerprint) && !self.failed.contains_key(&(*id, JobKind::Fingerprint));
            let skip = self.order[start..].iter().take_while(|id| !todo(id)).count();
            let from = start + skip;
            let next: Vec<Job> = self.order[from..].iter().filter(|id| todo(id)).take(8).filter_map(|id| self.lib.get(*id).map(|e| self.job(e, JobKind::Fingerprint))).collect();
            self.brain.fp_next = from;
            for (i, j) in next.into_iter().enumerate() {
                self.pool.request(j, 300_000 + i as i64);
            }
        }
    }

    pub(super) fn on_fingerprint(&mut self, id: usize, fp: Arc<crate::brain::Fp>, model: String) {
        if Some(&model) != self.brain.model_version.as_ref() {
            return;
        }
        if let Some(e) = self.lib.get_mut(id) {
            e.fp = Some(fp);
            if self.lib.cull_layer.is_some() || self.lib.general_cull.is_some() || self.lib.aesthetic.is_some() {
                self.regroup_pending = true;
            }
        }
    }

    pub(super) fn brain_panel(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("MY STYLE").small().strong());
        let before = self.brain.persist.choice;
        ui.horizontal(|ui| {
            ui.label("Model size");
            let text = match self.brain.persist.choice {
                Choice::Auto => format!("Auto{}", self.brain.size.map(|s| format!(" ({})", s.name())).unwrap_or_default()),
                Choice::Fixed(s) => s.name().to_string(),
                Choice::Off => "Off".into(),
            };
            egui::ComboBox::from_id_salt("model_size").selected_text(text).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.brain.persist.choice, Choice::Auto, "Auto");
                for s in crate::brain::installed() {
                    ui.selectable_value(&mut self.brain.persist.choice, Choice::Fixed(s), s.name());
                }
                ui.selectable_value(&mut self.brain.persist.choice, Choice::Off, "Off");
            });
        });
        if self.brain.persist.choice != before {
            self.start_brain();
        }
        if self.brain.loading.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(&self.brain.status).weak().small());
            });
        } else {
            ui.label(RichText::new(&self.brain.status).weak().small());
        }
        if crate::brain::installed().is_empty() {
            ui.label(RichText::new(format!("Put fast.onnx / balanced.onnx / best.onnx and their .json files in {}", crate::brain::models_dir().display())).weak().small());
            return;
        }
        // profiles
        let names: Vec<String> = self.brain.profiles.iter().map(|p| p.name.clone()).collect();
        let before_p = self.brain.persist.profile.clone();
        ui.horizontal(|ui| {
            ui.label("Profile");
            egui::ComboBox::from_id_salt("profile").selected_text(self.brain.persist.profile.clone().unwrap_or_else(|| "None".into())).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.brain.persist.profile, None, "None");
                for n in &names {
                    ui.selectable_value(&mut self.brain.persist.profile, Some(n.clone()), n);
                }
            });
        });
        if self.brain.persist.profile != before_p {
            self.apply_profile();
        }
        if let Some(p) = self.brain.active_profile().cloned() {
            let mut strength = p.strength * 100.0;
            let changed = ui
                .add(egui::Slider::new(&mut strength, 0.0..=100.0).suffix(" %").text("strength"))
                .on_hover_text("How much your style counts against the baseline (hand-made cull score, algorithmic auto edit)")
                .drag_stopped();
            if (strength / 100.0 - p.strength).abs() > 1e-4 {
                if let Some(q) = self.brain.profiles.iter_mut().find(|q| q.name == p.name) {
                    q.strength = strength / 100.0;
                }
            }
            if changed && let Some(q) = self.brain.active_profile().cloned() {
                let _ = q.save();
                self.apply_profile();
            }
            ui.label(RichText::new(p.summary()).weak().small());
            if let Some(c) = &p.cull_check {
                ui.label(RichText::new(c.text()).weak().small());
            }
            if let Some(c) = &p.edit_check {
                ui.label(RichText::new(c.text()).weak().small());
            }
            if p.base_model != *self.brain.model_version.as_ref().unwrap_or(&String::new()) && !p.base_model.is_empty() {
                ui.label(RichText::new("Trained for another model size: retrain to use it").weak().small());
            }
        }
        if let Some((pr, _)) = &self.brain.training {
            let s = pr.lock().unwrap_or_else(|e| e.into_inner()).clone();
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(if s.is_empty() { "Training…".to_string() } else { s }).small());
            });
            return;
        }
        ui.horizontal(|ui| {
            if let Some(p) = self.brain.active_profile().cloned()
                && ui.button("Retrain").on_hover_text("Learn again from your whole history (seconds once fingerprints are cached)").clicked()
            {
                self.train_profile(p);
            }
            if ui.button("Export…").clicked()
                && let Some(p) = self.brain.active_profile().cloned()
                && let Some(path) = rfd::FileDialog::new().set_file_name(format!("{}.json", p.name)).save_file()
            {
                match p.save_to(&path) {
                    Ok(()) => self.toast(format!("Saved “{}”", p.name)),
                    Err(e) => self.toast(format!("Could not save: {e:#}")),
                }
            }
            if ui.button("Import…").clicked()
                && let Some(path) = rfd::FileDialog::new().add_filter("Stillscraft profile", &["json"]).pick_file()
            {
                match Profile::load_from(&path).and_then(|p| p.save().map(|_| p)) {
                    Ok(p) => {
                        self.brain.persist.profile = Some(p.name.clone());
                        self.brain.profiles = crate::profiles::list();
                        self.apply_profile();
                        self.toast(format!("Imported “{}”", p.name));
                    }
                    Err(e) => self.toast(format!("Not a profile: {e:#}")),
                }
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.brain.new_name).hint_text("New profile (e.g. Weddings)").desired_width(150.0));
            let name = self.brain.new_name.trim().to_string();
            if ui
                .add_enabled(!name.is_empty(), egui::Button::new("Train"))
                .on_hover_text("Learn from your own picks, rejects and edits in the library's folders")
                .clicked()
            {
                let mut p = crate::profiles::new_profile(&name);
                p.folders = self.lib.folders.clone();
                self.brain.new_name.clear();
                self.train_profile(p);
            }
        });
        let busy = self.brain.importing.is_some();
        if ui
            .add_enabled(!busy, egui::Button::new(if busy { "Importing…" } else { "Import past work" }))
            .on_hover_text("Adds edits (.ps.json, Lightroom / Camera Raw XMP) and your own flags from the library's folders to the training history")
            .clicked()
        {
            self.import_history();
        }
    }
}
