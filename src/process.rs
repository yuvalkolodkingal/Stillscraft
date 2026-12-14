//! "Process folder": one pass that culls, sorts photos into categories, auto edits every photo
//! and optionally files them into date folders. The slow parts run on a background thread.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crossbeam_channel::{Receiver, Sender, unbounded};
use serde::{Deserialize, Serialize};

use crate::edits::Edits;
use crate::library::Entry;

/// Keywords the categoriser owns. Running it again replaces these and keeps every other keyword.
pub const CATEGORIES: &[&str] = &[
    "People", "Portrait", "Group", "Landscape", "Nature", "Sunset", "Night", "Astro", "Indoor", "Monochrome", "Close-up",
];

#[derive(Clone)]
pub struct Job {
    pub id: usize,
    pub primary: PathBuf,
    pub preview: PathBuf,
    pub categorize: bool,
    pub auto_edit: bool,
    pub content: bool,
    pub faces: Vec<crate::faces::Face>,
    pub meta: Option<crate::meta::Meta>,
}

impl Job {
    pub fn from_entry(e: &Entry, categorize: bool, auto_edit: bool, content: bool) -> Job {
        Job {
            id: e.id,
            primary: e.primary.clone(),
            preview: e.preview_source().to_path_buf(),
            categorize,
            auto_edit,
            content,
            faces: e.metrics.as_ref().map(|m| m.faces.clone()).unwrap_or_default(),
            meta: e.meta.clone(),
        }
    }
}

pub enum Msg {
    Categories(usize, Vec<String>),
    Content(usize, Vec<String>),
    Edited(usize, bool),
    Failed(String),
    Done,
}

#[derive(Default, Clone)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    pub stopped: Option<String>,
}

pub struct Run {
    pub rx: Receiver<Msg>,
    pub progress: Arc<Mutex<Progress>>,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EditMode {
    Algorithmic,
    Ai,
    /// Stillscraft's own model: the expert guesser and your style (no candidate search, for speed)
    Model,
}

/// The active profile's editing layer, its strength and name.
pub type Style = Option<(Arc<crate::profiles::EditHead>, f32, String)>;

pub fn spawn(jobs: Vec<Job>, mode: EditMode, skip_edited: bool, ai: Option<crate::ai_cull::AiSettings>, style: Style, repaint: impl Fn() + Send + Sync + 'static) -> Run {
    let (tx, rx) = unbounded();
    let progress = Arc::new(Mutex::new(Progress { done: 0, total: jobs.len(), stopped: None }));
    let cancel = Arc::new(AtomicBool::new(false));
    let threads = match (mode, &ai) {
        (EditMode::Ai, _) | (_, Some(_)) => ai.as_ref().map(|s| s.parallel.max(1)).unwrap_or(1),
        // each full-size RAW decode takes about 0.5 GB: a few at a time is as fast and never runs out of memory
        (EditMode::Algorithmic | EditMode::Model, None) => crate::formats::decode_slots(),
    };
    let queue = Arc::new(Mutex::new(jobs));
    let repaint = Arc::new(repaint);
    let alive = Arc::new(std::sync::atomic::AtomicUsize::new(threads));
    for _ in 0..threads {
        let (queue, tx, progress, cancel, ai, repaint, alive, style) =
            (queue.clone(), tx.clone(), progress.clone(), cancel.clone(), ai.clone(), repaint.clone(), alive.clone(), style.clone());
        std::thread::spawn(move || {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let Some(job) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { break };
                // one bad photo must never take the app down
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::ai_cull::with_cancel(&cancel, || one(&job, mode, skip_edited, ai.as_ref(), &style, &tx))
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("internal error (details in {})", crate::crash_log_path().display())));
                // Stop pressed while the AI was waiting to retry: not a failure of this photo
                if let Err(e) = r
                    && !e.is::<crate::ai_cull::Cancelled>()
                {
                    if e.downcast_ref::<crate::ai_cull::OutOfCredits>().is_some() {
                        cancel.store(true, Ordering::Relaxed);
                        progress.lock().unwrap_or_else(|e| e.into_inner()).stopped = Some(format!("Stopped: out of credits ({e})"));
                    }
                    let name = job.primary.file_name().unwrap_or_default().to_string_lossy().into_owned();
                    let _ = tx.send(Msg::Failed(format!("{name}: {e:#}")));
                }
                progress.lock().unwrap_or_else(|e| e.into_inner()).done += 1;
                repaint();
            }
            if alive.fetch_sub(1, Ordering::SeqCst) == 1 {
                let _ = tx.send(Msg::Done);
                repaint();
            }
        });
    }
    Run { rx, progress, cancel }
}

fn one(job: &Job, mode: EditMode, skip_edited: bool, ai: Option<&crate::ai_cull::AiSettings>, style: &Style, tx: &Sender<Msg>) -> anyhow::Result<()> {
    // Auto edit first and on its own: the keyword messages below make the UI thread write the
    // sidecar, so nothing here may hold an older copy of it while that happens.
    if job.auto_edit {
        let (base, _) = Edits::from_stack(&crate::sidecar::Sidecar::load(&job.primary)?.stack());
        if !(skip_edited && !base.is_default()) {
            let (small, is_raw) = {
                let _slot = crate::formats::decode_slot();
                let (full, is_raw) = crate::formats::load_linear(&job.primary)?;
                (full.downscaled(crate::auto::AUTO_EDGE * 2), is_raw)
            };
            let edits = match mode {
                EditMode::Algorithmic => crate::auto::algorithmic(&small, is_raw, &base),
                EditMode::Model => {
                    let st = style.as_ref().map(|(h, s, n)| (h.as_ref(), *s, n.as_str()));
                    crate::editmodel::auto_edit(&small, is_raw, &base, &job.preview, st, false)?.0
                }
                EditMode::Ai => {
                    let s = ai.ok_or_else(|| anyhow::anyhow!("add an AI key in AI cull settings first"))?;
                    let mut neutral = base.clone();
                    for k in crate::auto::Knob::ALL {
                        *k.get(&mut neutral) = 0.0;
                    }
                    let geo = crate::pipeline::apply_geometry(&small, &neutral);
                    let img = crate::pipeline::to_rgb8(&crate::pipeline::render(&geo, is_raw, &neutral, &crate::pipeline::AiMasks::default()));
                    let mut jpeg = Vec::new();
                    image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::Cursor::new(&mut jpeg), 88).encode_image(&img)?;
                    let dirs = crate::ai_cull::edit_directions(s, &jpeg)?;
                    crate::auto::guided(&small, is_raw, &base, &dirs)
                }
            };
            // read the sidecar again right before writing, so nothing written meanwhile is lost
            crate::sidecar::update(&job.primary, |sc| {
                let stack = edits.to_stack(&sc.stack());
                sc.set_stack(stack);
            })?;
            let _ = tx.send(Msg::Edited(job.id, !edits.is_default()));
        }
    }
    if job.categorize {
        let pv = crate::formats::load_preview(&job.preview, 384, false)?;
        let _ = tx.send(Msg::Categories(job.id, categorize(&pv.img, &job.faces, job.meta.as_ref())));
    }
    if job.content {
        let s = ai.ok_or_else(|| anyhow::anyhow!("add an AI key in AI cull settings first"))?;
        let jpeg = crate::ai_cull::upload_jpeg(&job.preview, 768)?;
        let _ = tx.send(Msg::Content(job.id, crate::ai_cull::content_tags(s, &jpeg)?));
    }
    Ok(())
}

/// Scene categories from faces, exposure data and the colours of a small preview.
pub fn categorize(img: &image::RgbImage, faces: &[crate::faces::Face], meta: Option<&crate::meta::Meta>) -> Vec<String> {
    let mut out = Vec::new();
    let big = faces.iter().filter(|f| f.rect[2] * f.rect[3] > 0.003).count();
    if big > 0 {
        out.push("People");
        if big >= 3 {
            out.push("Group");
        } else if faces[0].rect[2] * faces[0].rect[3] > 0.025 {
            out.push("Portrait");
        }
    }
    let (w, h) = img.dimensions();
    let (mut sky, mut green, mut warm_top, mut chroma, mut lum, mut n_top, mut n) = (0f32, 0f32, 0f32, 0f32, Vec::new(), 0f32, 0f32);
    for (x, y, p) in img.enumerate_pixels() {
        let _ = x;
        let [r, g, b] = p.0.map(|v| v as f32 / 255.0);
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let sat = if mx > 0.0 { (mx - mn) / mx } else { 0.0 };
        lum.push(l);
        chroma += mx - mn;
        n += 1.0;
        if g > r * 1.05 && g > b * 1.02 && sat > 0.2 && l > 0.08 {
            green += 1.0;
        }
        if y < h / 3 {
            n_top += 1.0;
            if b > r * 1.08 && b >= g * 0.95 && l > 0.25 {
                sky += 1.0;
            }
            if r > b * 1.3 && r > g * 1.05 && sat > 0.3 && l > 0.2 {
                warm_top += 1.0;
            }
        }
    }
    let _ = w;
    lum.sort_by(|a, b| a.total_cmp(b));
    let median = lum.get(lum.len() / 2).copied().unwrap_or(0.5);
    let (sky, green, warm_top, chroma) = (sky / n_top.max(1.0), green / n.max(1.0), warm_top / n_top.max(1.0), chroma / n.max(1.0));
    let shutter = meta.and_then(|m| m.shutter).unwrap_or(0.0);
    let iso = meta.and_then(|m| m.iso).unwrap_or(100);
    let hour = meta.and_then(|m| m.time_ms).map(|t| ((t / 3_600_000).rem_euclid(24)) as i32);
    let night_hour = hour.is_some_and(|h| !(6..19).contains(&h));
    let night = median < 0.16 && (shutter >= 1.0 / 15.0 || iso >= 1600 || night_hour);
    if night {
        out.push("Night");
        if shutter >= 4.0 {
            out.push("Astro");
        }
    }
    if chroma < 0.02 {
        out.push("Monochrome");
    }
    if warm_top > 0.18 && !night {
        out.push("Sunset");
    }
    if big == 0 && !night && (sky > 0.25 || (sky > 0.1 && green > 0.15) || warm_top > 0.18) {
        out.push("Landscape");
    }
    if big == 0 && green > 0.3 {
        out.push("Nature");
    }
    if !night && sky < 0.03 && warm_top < 0.05 && iso >= 800 && meta.and_then(|m| m.shutter).is_some() {
        out.push("Indoor");
    }
    if big == 0 && meta.and_then(|m| m.focal).is_some_and(|f| f >= 90.0) && sky < 0.05 {
        out.push("Close-up");
    }
    out.into_iter().map(String::from).collect()
}

// ---------------------------------------------------------------------------------------------
// Organise into date folders

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Move {
    pub from: PathBuf,
    pub to: PathBuf,
}

/// Every file that belongs with a photo: the photo, its companion, their sidecars and XMP files.
pub fn bundle(e: &Entry) -> Vec<PathBuf> {
    let mut v = Vec::new();
    for f in e.files() {
        v.push(f.to_path_buf());
        let sc = crate::sidecar::sidecar_path(f);
        let mut bak = sc.clone().into_os_string();
        bak.push(".bak");
        v.push(sc);
        v.push(PathBuf::from(bak));
        v.push(crate::xmp::path_for(f));
    }
    v.sort();
    v.dedup();
    v.into_iter().filter(|p| p.exists()).collect()
}

/// Where a photo goes: `<library folder>/<YYYY>/<YYYY-MM-DD>/`.
pub fn date_folder(e: &Entry, roots: &[PathBuf]) -> Option<PathBuf> {
    let root = roots.iter().filter(|r| e.primary.starts_with(r)).max_by_key(|r| r.components().count())?;
    let t = chrono::DateTime::from_timestamp_millis(e.time_key())?.naive_utc();
    Some(root.join(t.format("%Y").to_string()).join(t.format("%Y-%m-%d").to_string()))
}

/// The moves that would file these photos into date folders. Photos already in place are left out,
/// and a photo is skipped whole if any of its files would overwrite something.
pub fn plan(entries: &[&Entry], roots: &[PathBuf]) -> Vec<(usize, Vec<Move>)> {
    let mut out = Vec::new();
    let mut taken = std::collections::HashSet::new();
    for e in entries {
        let Some(dir) = date_folder(e, roots) else { continue };
        if e.primary.parent() == Some(dir.as_path()) {
            continue;
        }
        let moves: Vec<Move> = bundle(e).into_iter().map(|from| Move { to: dir.join(from.file_name().unwrap_or_default()), from }).collect();
        if moves.iter().any(|m| m.to.exists() || taken.contains(&m.to)) {
            continue;
        }
        taken.extend(moves.iter().map(|m| m.to.clone()));
        out.push((e.id, moves));
    }
    out
}

// Tests point the undo log somewhere private. A thread-local instead of `set_var`: changing the
// environment while other tests run in parallel is undefined behaviour and made runs flaky.
#[cfg(test)]
thread_local! {
    static TEST_LOG_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

fn log_dir() -> PathBuf {
    #[cfg(test)]
    if let Some(d) = TEST_LOG_DIR.with(|d| d.borrow().clone()) {
        return d;
    }
    if let Some(d) = std::env::var_os("STILLSCRAFT_MOVES_DIR") {
        return PathBuf::from(d);
    }
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("moves")
}

/// Move the files and keep a log so the whole operation can be undone, even after a restart.
pub fn execute(plan: &[(usize, Vec<Move>)]) -> (Vec<(usize, Vec<Move>)>, Vec<String>) {
    let mut done = Vec::new();
    let mut errors = Vec::new();
    for (id, moves) in plan {
        let mut ok = Vec::new();
        for m in moves {
            let r = m.to.parent().map(std::fs::create_dir_all).transpose().and_then(|_| std::fs::rename(&m.from, &m.to));
            match r {
                Ok(()) => ok.push(m.clone()),
                Err(err) => {
                    errors.push(format!("{}: {err}", m.from.display()));
                    // put back what already moved, so a photo is never split from its sidecar
                    for b in ok.iter().rev() {
                        let _ = std::fs::rename(&b.to, &b.from);
                    }
                    ok.clear();
                    break;
                }
            }
        }
        if !ok.is_empty() {
            done.push((*id, ok));
        }
    }
    if !done.is_empty() {
        let all: Vec<&Move> = done.iter().flat_map(|(_, m)| m).collect();
        let _ = std::fs::create_dir_all(log_dir());
        let name = chrono::Local::now().format("%Y%m%d-%H%M%S%.3f.json").to_string();
        let _ = std::fs::write(log_dir().join(name), serde_json::to_vec_pretty(&all).unwrap_or_default());
    }
    (done, errors)
}

/// Undo the most recent organise: move every file back and remove folders left empty.
pub fn undo_last() -> anyhow::Result<Vec<Move>> {
    let mut logs: Vec<PathBuf> = std::fs::read_dir(log_dir())?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    logs.sort();
    let last = logs.pop().ok_or_else(|| anyhow::anyhow!("nothing to undo"))?;
    let moves: Vec<Move> = serde_json::from_slice(&std::fs::read(&last)?)?;
    let mut back = Vec::new();
    for m in moves.iter().rev() {
        if m.to.exists() && !m.from.exists() {
            if let Some(p) = m.from.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::fs::rename(&m.to, &m.from)?;
            back.push(Move { from: m.to.clone(), to: m.from.clone() });
            remove_empty_parents(&m.to);
        }
    }
    std::fs::remove_file(last)?;
    Ok(back)
}

pub fn has_undo() -> bool {
    std::fs::read_dir(log_dir()).map(|mut d| d.any(|e| e.is_ok_and(|e| e.path().extension().is_some_and(|x| x == "json")))).unwrap_or(false)
}

fn remove_empty_parents(p: &Path) {
    let mut d = p.parent();
    for _ in 0..2 {
        let Some(dir) = d else { break };
        if std::fs::remove_dir(dir).is_err() {
            break;
        }
        d = dir.parent();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_from_colours() {
        let sky = image::RgbImage::from_fn(90, 60, |_, y| if y < 25 { image::Rgb([110, 160, 230]) } else { image::Rgb([60, 140, 50]) });
        let c = categorize(&sky, &[], None);
        assert!(c.contains(&"Landscape".to_string()), "{c:?}");
        assert!(c.contains(&"Nature".to_string()), "{c:?}");
        let night = image::RgbImage::from_pixel(60, 40, image::Rgb([8, 10, 20]));
        let m = crate::meta::Meta { shutter: Some(10.0), iso: Some(400), ..Default::default() };
        let c = categorize(&night, &[], Some(&m));
        assert!(c.contains(&"Night".to_string()) && c.contains(&"Astro".to_string()), "{c:?}");
        let grey = image::RgbImage::from_fn(40, 40, |x, _| image::Rgb([(x * 6) as u8; 3]));
        assert!(categorize(&grey, &[], None).contains(&"Monochrome".to_string()));
    }

    #[test]
    fn organise_moves_bundles_and_undoes() {
        let dir = std::env::temp_dir().join(format!("stillscraft-org-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // keep the test's undo log away from the real one
        TEST_LOG_DIR.with(|d| *d.borrow_mut() = Some(dir.join(".moves")));
        let raw = dir.join("IMG_1.CR3");
        std::fs::write(&raw, b"x").unwrap();
        std::fs::write(crate::sidecar::sidecar_path(&raw), b"{}").unwrap();
        std::fs::write(crate::xmp::path_for(&raw), b"<x/>").unwrap();
        let mut lib = crate::library::Library::default();
        lib.folders.push(dir.clone());
        lib.add_files(vec![raw.clone()]);
        let e = lib.entries[0].clone();
        let p = plan(&[&e], std::slice::from_ref(&dir));
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].1.len(), 3);
        let target = date_folder(&e, std::slice::from_ref(&dir)).unwrap();
        let (done, errs) = execute(&p);
        assert!(errs.is_empty());
        assert!(target.join("IMG_1.CR3").exists() && target.join("IMG_1.xmp").exists());
        assert!(!raw.exists());
        assert_eq!(done[0].1.len(), 3);
        let back = undo_last().unwrap();
        assert_eq!(back.len(), 3);
        assert!(raw.exists() && crate::sidecar::sidecar_path(&raw).exists());
        assert!(!target.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
