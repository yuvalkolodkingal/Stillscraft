//! AI cull: settings window, running it on photos, and turning verdicts into flags.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use egui::{Color32, RichText};

use super::*;
use crate::ai_cull::{self, AiSettings, JevHost, Progress, Provider};

/// Largest number of photos sent in one request (a long burst is split).
const MAX_GROUP: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AiScope {
    Selected,
    Unflagged,
    Shown,
}

type ModelList = Arc<Mutex<Option<Result<Vec<String>, String>>>>;

pub struct AiUi {
    pub settings: AiSettings,
    pub settings_open: bool,
    pub scope: AiScope,
    pub skip_done: bool,
    pub set_stars: bool,
    pub progress: Arc<Mutex<Progress>>,
    pub cancel: Arc<AtomicBool>,
    pub running: bool,
    /// How many results of the current run have been stored already.
    pub stored: usize,
    pub models: ModelList,
    pub listing: bool,
    pub saved_note: Option<String>,
    pub test: Arc<Mutex<Option<Result<String, String>>>>,
    pub testing: bool,
}

impl Default for AiUi {
    fn default() -> Self {
        AiUi {
            settings: AiSettings::load(),
            settings_open: false,
            scope: AiScope::Unflagged,
            skip_done: true,
            set_stars: false,
            progress: Arc::new(Mutex::new(Progress::default())),
            cancel: Arc::new(AtomicBool::new(false)),
            running: false,
            stored: 0,
            models: Arc::new(Mutex::new(None)),
            listing: false,
            saved_note: None,
            test: Arc::new(Mutex::new(None)),
            testing: false,
        }
    }
}

fn red() -> Color32 {
    Color32::from_rgb(230, 90, 90)
}

pub fn verdict_color(v: &str) -> Color32 {
    match v {
        "pick" => Color32::from_rgb(120, 220, 120),
        "reject" => Color32::from_rgb(230, 100, 100),
        _ => Color32::from_rgb(200, 200, 140),
    }
}

impl StillscraftApp {
    fn ai_ids(&self) -> Vec<usize> {
        let skip = self.ai.skip_done;
        let keep = |id: &&usize| self.lib.get(**id).is_some_and(|e| !(skip && e.ai.is_some()));
        match self.ai.scope {
            AiScope::Selected => {
                if self.selection.is_empty() {
                    self.cursor.into_iter().filter(|id| keep(&id)).collect()
                } else {
                    self.order.iter().filter(|id| self.selection.contains(id)).filter(keep).copied().collect()
                }
            }
            AiScope::Unflagged => self.order.iter().filter(|id| self.lib.get(**id).is_some_and(|e| e.flag == Flag::None)).filter(keep).copied().collect(),
            AiScope::Shown => self.order.iter().filter(keep).copied().collect(),
        }
    }

    pub(super) fn start_ai_cull(&mut self, ctx: &egui::Context) {
        if !self.ai.settings.ready() {
            self.ai.settings_open = true;
            self.toast("Add an API key first");
            return;
        }
        // bursts are worked out a moment after photos load; before that every photo still has the
        // same burst number, and unrelated photos would be sent (and judged) as one burst
        if self.regroup_pending {
            self.lib.regroup();
            self.regroup_pending = false;
        }
        let ids = self.ai_ids();
        if ids.is_empty() {
            self.toast("No photos to send (try another scope, or untick “skip judged”)");
            return;
        }
        // keep bursts together so the model compares frames, in display order
        let mut groups: Vec<Vec<ai_cull::Item>> = Vec::new();
        let mut last_burst = None;
        for id in ids {
            let Some(e) = self.lib.get(id) else { continue };
            let item = ai_cull::Item { id, primary: e.primary.clone(), preview_src: e.preview_source().to_path_buf() };
            match groups.last_mut() {
                Some(g) if last_burst == Some(e.burst) && g.len() < MAX_GROUP => g.push(item),
                _ => groups.push(vec![item]),
            }
            last_burst = Some(e.burst);
        }
        self.ai.cancel.store(false, Ordering::Relaxed);
        self.ai.running = true;
        self.ai.stored = 0;
        let ctx = ctx.clone();
        ai_cull::spawn(groups, self.ai.settings.clone(), self.ai.progress.clone(), self.ai.cancel.clone(), move || ctx.request_repaint());
    }

    /// Store new verdicts (on the UI thread, so sidecar writes never race).
    pub(super) fn poll_ai(&mut self) {
        if !self.ai.running {
            return;
        }
        let (new, finished, errors, stopped) = {
            let p = self.ai.progress.lock().unwrap_or_else(|e| e.into_inner());
            (p.results[self.ai.stored.min(p.results.len())..].to_vec(), p.finished, p.errors.len(), p.stopped.is_some())
        };
        self.ai.stored += new.len();
        for (id, v) in new {
            if let Some(e) = self.lib.get_mut(id) {
                if let Err(err) = ai_cull::store(&e.primary, &v) {
                    log::warn!("could not store AI verdict: {err:#}");
                }
                e.ai = Some(v);
            }
        }
        if finished {
            self.ai.running = false;
            let n = self.ai.stored;
            self.toast(if stopped {
                format!("AI cull stopped: out of credits ({n} photos judged)")
            } else if errors > 0 { format!("AI cull judged {n} photos, {errors} failed") } else { format!("AI cull judged {n} photos") });
        }
    }

    /// Turn AI verdicts into flags (and optionally stars) on photos you have not flagged yourself.
    pub(super) fn apply_ai(&mut self) {
        let mine = |e: &Entry| e.flag != Flag::None && !matches!(e.flag_source.as_deref(), Some("ai") | Some("cull"));
        let mut picks = Vec::new();
        let mut rejects = Vec::new();
        let mut stars: [Vec<usize>; 6] = Default::default();
        for id in &self.order {
            let Some(e) = self.lib.get(*id) else { continue };
            let Some(v) = &e.ai else { continue };
            if !mine(e) {
                match v.flag() {
                    Some(Flag::Pick) => picks.push(*id),
                    Some(Flag::Reject) => rejects.push(*id),
                    _ => {}
                }
            }
            if self.ai.set_stars && e.rating == 0 {
                stars[v.stars() as usize].push(*id);
            }
        }
        let mut undo = Vec::new();
        undo.extend(self.lib.apply(&picks, None, Some((Flag::Pick, "ai")), None).0);
        undo.extend(self.lib.apply(&rejects, None, Some((Flag::Reject, "ai")), None).0);
        let mut rated = 0;
        for (r, ids) in stars.iter().enumerate() {
            if r > 0 && !ids.is_empty() {
                rated += ids.len();
                undo.extend(self.lib.apply(ids, Some(r as u8), None, None).0);
            }
        }
        if undo.is_empty() {
            self.toast("Nothing to apply: no AI verdicts on photos you haven't flagged");
            return;
        }
        self.undo.push(undo);
        self.redo.clear();
        self.order_dirty = true;
        let stars_note = if rated > 0 { format!(", rated {rated}") } else { String::new() };
        self.toast(format!("AI: {} picks, {} rejects{stars_note} (Ctrl+Z to undo)", picks.len(), rejects.len()));
    }

    pub(super) fn ai_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("AI CULL").small().strong());
            if ui.small_button("Settings").clicked() {
                self.ai.settings_open = true;
            }
        });
        let s = &self.ai.settings;
        if !s.ready() {
            ui.label(RichText::new("Add a Gemini, Jev or OpenAI-compatible API key to let a vision model pick your best shots.").weak());
            if ui.button("Add API key…").clicked() {
                self.ai.settings_open = true;
            }
            return;
        }
        ui.label(RichText::new(format!("{} · {}", match s.provider { Provider::Gemini => "Gemini", Provider::OpenAi => "OpenAI-compatible", Provider::Jev => "Jev" }, s.model())).weak().small());
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.ai.scope, AiScope::Unflagged, "Unflagged");
            ui.selectable_value(&mut self.ai.scope, AiScope::Selected, "Selected");
            ui.selectable_value(&mut self.ai.scope, AiScope::Shown, "All shown");
        });
        ui.checkbox(&mut self.ai.skip_done, "Skip photos already judged");
        if self.ai.running {
            let (done, total) = {
                let p = self.ai.progress.lock().unwrap_or_else(|e| e.into_inner());
                (p.done, p.total)
            };
            ui.add(egui::ProgressBar::new(if total > 0 { done as f32 / total as f32 } else { 0.0 }).text(format!("{done} / {total}")));
            if ui.button("Stop").clicked() {
                self.ai.cancel.store(true, Ordering::Relaxed);
            }
        } else {
            let n = self.ai_ids().len();
            if ui.add_enabled(n > 0, egui::Button::new(format!("Judge {n} photos"))).on_hover_text("Bursts are sent together so the model picks the best frame").clicked() {
                let ctx = ui.ctx().clone();
                self.start_ai_cull(&ctx);
            }
        }
        let judged = self.order.iter().filter(|id| self.lib.get(**id).is_some_and(|e| e.ai.is_some())).count();
        if judged > 0 {
            ui.checkbox(&mut self.ai.set_stars, "Also rate unrated photos from the score");
            if ui.button(format!("Apply AI verdicts ({judged} judged)")).clicked() {
                self.apply_ai();
            }
        }
        let (errs, stopped) = {
            let p = self.ai.progress.lock().unwrap_or_else(|e| e.into_inner());
            (p.errors.clone(), p.stopped.clone())
        };
        if let Some(m) = stopped {
            ui.label(RichText::new(m).color(red()).small());
        }
        if let Some(e) = errs.last() {
            ui.label(RichText::new(format!("{} failed. Last error: {e}", errs.len())).color(red()).small());
        }
    }

    pub(super) fn ai_settings_window(&mut self, ctx: &egui::Context) {
        if !self.ai.settings_open {
            return;
        }
        let mut open = true;
        let mut save = false;
        egui::Window::new("AI cull settings").open(&mut open).resizable(false).collapsible(false).default_width(460.0).show(ctx, |ui| {
            let ai = &mut self.ai;
            let s = &mut ai.settings;
            ui.horizontal(|ui| {
                ui.label("Provider:");
                ui.selectable_value(&mut s.provider, Provider::Gemini, "Google Gemini");
                ui.selectable_value(&mut s.provider, Provider::OpenAi, "OpenAI-compatible");
                ui.selectable_value(&mut s.provider, Provider::Jev, "Jev (TypeSafe)");
            });
            ui.separator();
            egui::Grid::new("ai_settings").num_columns(2).spacing([10.0, 8.0]).show(ui, |ui| {
                match s.provider {
                    Provider::Gemini => {
                        ui.label("API key");
                        ui.add(egui::TextEdit::singleline(&mut s.gemini_key).password(true).desired_width(300.0).hint_text("from aistudio.google.com"));
                        ui.end_row();
                        ui.label("Model");
                        ui.add(egui::TextEdit::singleline(&mut s.gemini_model).desired_width(300.0));
                        ui.end_row();
                    }
                    Provider::Jev => {
                        ui.label("Through");
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut s.jev_host, JevHost::OpenRouter, "OpenRouter");
                            ui.selectable_value(&mut s.jev_host, JevHost::TypeSafe, "TypeSafe API");
                        });
                        ui.end_row();
                        match s.jev_host {
                            JevHost::OpenRouter => {
                                ui.label("OpenRouter key");
                                ui.add(egui::TextEdit::singleline(&mut s.openrouter_key).password(true).desired_width(300.0).hint_text("sk-or-… from openrouter.ai/keys"));
                                ui.end_row();
                                ui.label("Model");
                                ui.add(egui::TextEdit::singleline(&mut s.jev_or_model).desired_width(300.0));
                                ui.end_row();
                            }
                            JevHost::TypeSafe => {
                                ui.label("TypeSafe key");
                                ui.add(egui::TextEdit::singleline(&mut s.jev_key).password(true).desired_width(300.0));
                                ui.end_row();
                                ui.label("Model");
                                ui.add(egui::TextEdit::singleline(&mut s.jev_model).desired_width(300.0));
                                ui.end_row();
                                ui.label("Base URL");
                                ui.add(egui::TextEdit::singleline(&mut s.jev_base).desired_width(300.0));
                                ui.end_row();
                            }
                        }
                        ui.label("");
                        ui.label(RichText::new("Jev answers fixed questions (keep or reject, quality level, best frame of a burst) with confidence, instead of writing a reason. Use typesafe/jev-1.14 (1.13 cannot see photos).").weak().small());
                        ui.end_row();
                    }
                    Provider::OpenAi => {
                        ui.label("Base URL");
                        ui.add(egui::TextEdit::singleline(&mut s.openai_base).desired_width(300.0));
                        ui.end_row();
                        ui.label("");
                        ui.horizontal(|ui| {
                            for (name, url) in [
                                ("OpenAI", "https://api.openai.com/v1"),
                                ("OpenRouter", "https://openrouter.ai/api/v1"),
                                ("Ollama", "http://localhost:11434/v1"),
                                ("LM Studio", "http://localhost:1234/v1"),
                            ] {
                                if ui.small_button(name).clicked() {
                                    s.openai_base = url.into();
                                }
                            }
                        });
                        ui.end_row();
                        ui.label("API key");
                        ui.add(egui::TextEdit::singleline(&mut s.openai_key).password(true).desired_width(300.0).hint_text("not needed for a local server"));
                        ui.end_row();
                        ui.label("Model");
                        ui.add(egui::TextEdit::singleline(&mut s.openai_model).desired_width(300.0));
                        ui.end_row();
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(!ai.listing, egui::Button::new("List models for this key")).clicked() {
                    ai.listing = true;
                    *ai.models.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    let (s2, slot, ctx2) = (s.clone(), ai.models.clone(), ui.ctx().clone());
                    std::thread::spawn(move || {
                        let r = ai_cull::list_models(&s2).map_err(|e| format!("{e:#}"));
                        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
                        ctx2.request_repaint();
                    });
                }
                if ai.listing && ai.models.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
                    ui.spinner();
                }
                if ui.add_enabled(!ai.testing, egui::Button::new("Test connection")).on_hover_text("Sends one tiny request with no photos").clicked() {
                    ai.testing = true;
                    *ai.test.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    let (s2, slot, ctx2) = (s.clone(), ai.test.clone(), ui.ctx().clone());
                    std::thread::spawn(move || {
                        let r = ai_cull::test_connection(&s2).map_err(|e| format!("{e:#}"));
                        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
                        ctx2.request_repaint();
                    });
                }
                if ai.testing && ai.test.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
                    ui.spinner();
                }
            });
            if let Some(r) = ai.test.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                ai.testing = false;
                match r {
                    Ok(m) => ui.label(RichText::new(format!("Works: {m} answered.")).color(Color32::from_rgb(120, 220, 120))),
                    Err(e) => ui.label(RichText::new(e).color(red())),
                };
            }
            if s.provider == Provider::OpenAi && s.openai_model.to_lowercase().contains("jev") {
                ui.label(RichText::new("Jev is a decision model, not a chat model, so it will be sent through OpenRouter's Decisions API.").weak().small());
            }
            ui.label(RichText::new("The AI chosen here is also used by Auto with AI in Develop and Process folder.").weak().small());
            let models = ai.models.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(r) = models {
                ai.listing = false;
                match r {
                    Ok(list) if list.is_empty() => {
                        ui.label("The key works but no models were listed.");
                    }
                    Ok(list) => {
                        ui.label(RichText::new("Key works. Click a model to use it:").color(Color32::from_rgb(120, 220, 120)));
                        egui::ScrollArea::vertical().max_height(140.0).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                for m in list {
                                    let cur = s.model() == m;
                                    if ui.selectable_label(cur, &m).clicked() {
                                        match s.provider {
                                            Provider::Gemini => s.gemini_model = m.clone(),
                                            Provider::OpenAi => s.openai_model = m.clone(),
                                            Provider::Jev => match s.jev_host {
                                                JevHost::TypeSafe => s.jev_model = m.clone(),
                                                JevHost::OpenRouter => s.jev_or_model = m.clone(),
                                            },
                                        }
                                    }
                                }
                            });
                        });
                    }
                    Err(e) => {
                        ui.label(RichText::new(e).color(red()));
                    }
                }
            }
            ui.separator();
            ui.label("What you care about (optional, added to the instructions):");
            ui.add(egui::TextEdit::multiline(&mut s.taste).desired_rows(2).desired_width(f32::INFINITY).hint_text("e.g. I like moody night skies; reject anything with a tilted horizon"));
            ui.horizontal(|ui| {
                ui.label("Upload size");
                ui.add(egui::Slider::new(&mut s.image_edge, 512..=2048).suffix(" px"));
            });
            ui.horizontal(|ui| {
                ui.label("Requests at once");
                ui.add(egui::Slider::new(&mut s.parallel, 1..=12));
            });
            ui.separator();
            ui.label(
                RichText::new(
                    "Downscaled copies of your photos are uploaded to the provider you choose and billed to your key. \
                     Keys are stored only on this computer.",
                )
                .weak()
                .small(),
            );
            ui.horizontal(|ui| {
                if ui.button("Save").clicked() {
                    save = true;
                }
                if let Some(n) = &ai.saved_note {
                    ui.label(RichText::new(n).weak());
                }
            });
        });
        if save {
            self.ai.saved_note = Some(match self.ai.settings.save() {
                Ok(()) => "Saved".into(),
                Err(e) => format!("Could not save: {e:#}"),
            });
        }
        if !open {
            let _ = self.ai.settings.save();
            self.ai.settings_open = false;
            self.ai.saved_note = None;
        }
    }
}
