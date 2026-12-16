//! Background work: thumbnails, loupe previews, metadata, with priorities.
//!
//! The UI asks for what it needs every frame (visible thumbnails, the current photo and its
//! neighbours) with a priority; asking again only updates the priority, so scrolling quickly never
//! queues thousands of stale jobs. Workers always take the most urgent job. Thumbnails and their
//! cull metrics are cached on disk, keyed by file path, size, modification time and edits.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

use crossbeam_channel::{Receiver, Sender, unbounded};

use crate::cull::Metrics;
use crate::meta::Meta;

pub const THUMB_EDGE: u32 = 384;
const THUMB_VERSION: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum JobKind {
    Loupe,
    Full,
    Thumb,
    Meta,
    /// the photo's fingerprint for the personal models (needs an installed model)
    Fingerprint,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub id: usize,
    pub kind: JobKind,
    pub preview_src: PathBuf,
    pub primary: PathBuf,
    pub edited: bool,
    pub max_edge: u32,
}

pub enum Done {
    Thumb { id: usize, img: image::RgbImage, metrics: Option<Metrics> },
    Loupe { id: usize, img: image::RgbImage, full_size: (u32, u32), full: bool },
    Meta { id: usize, meta: Meta },
    Fingerprint { id: usize, fp: std::sync::Arc<crate::brain::Fp>, model: String },
    Failed { id: usize, kind: JobKind, error: String },
}

struct State {
    pending: HashMap<(usize, JobKind), (i64, Job)>,
    /// the same jobs sorted by priority, so a worker finds the next one without scanning them all
    /// (adding a folder queues one job per photo; the scan made loading big folders quadratic)
    by_priority: BTreeSet<(i64, usize, JobKind)>,
    running: HashSet<(usize, JobKind)>,
    done_ok: HashSet<(usize, JobKind)>,
    /// running jobs whose result is out of date (the photo was edited meanwhile): thrown away
    stale: HashSet<(usize, JobKind)>,
    generation: u64,
}

pub struct Pool {
    shared: Arc<(Mutex<State>, Condvar)>,
    pub rx: Receiver<(u64, Done)>,
}

pub fn cache_dir() -> PathBuf {
    dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("thumbs")
}

fn mtime(p: &Path) -> (u64, u64) {
    std::fs::metadata(p)
        .map(|m| {
            (m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0), m.len())
        })
        .unwrap_or((0, 0))
}

fn thumb_key(job: &Job) -> String {
    let mut h = blake3::Hasher::new();
    h.update(job.preview_src.to_string_lossy().as_bytes());
    let (t, s) = mtime(&job.preview_src);
    h.update(&t.to_le_bytes());
    h.update(&s.to_le_bytes());
    h.update(&THUMB_VERSION.to_le_bytes());
    h.update(crate::faces::eye_check_version().as_bytes());
    if job.edited {
        let sc = crate::sidecar::sidecar_path(&job.primary);
        let (t, s) = mtime(&sc);
        h.update(b"edited");
        h.update(&t.to_le_bytes());
        h.update(&s.to_le_bytes());
    }
    h.finalize().to_hex()[..24].to_string()
}

/// Render the photo with its saved edits (used for edited thumbnails and exports).
pub fn render_edited(primary: &Path, max_edge: usize) -> anyhow::Result<image::RgbImage> {
    let sc = crate::sidecar::Sidecar::load(primary)?;
    let (edits, _) = crate::edits::Edits::from_stack(&sc.stack());
    let slot = crate::formats::decode_slot();
    let (lin, is_raw) = crate::formats::load_linear(primary)?;
    let small = if max_edge > 0 { lin.downscaled(max_edge) } else { lin.clone() };
    let noise = crate::pipeline::AiMasks::noise_for(&lin, &small);
    let lin = small;
    if max_edge > 0 {
        drop(slot); // the rest works on the small copy
    }
    let geo = crate::pipeline::apply_geometry(&lin, &edits);
    let ai = crate::pipeline::AiMasks {
        subject: edits.masks.iter().any(|m| m.parts.iter().any(|p| p.shape == crate::masks::Shape::Subject)).then(|| crate::ml::subject_mask(&geo)),
        sky: edits.masks.iter().any(|m| m.parts.iter().any(|p| p.shape == crate::masks::Shape::Sky)).then(|| crate::ml::sky_mask(&geo)),
        noise: Some(noise),
    };
    Ok(crate::pipeline::to_rgb8(&crate::pipeline::render(&geo, is_raw, &edits, &ai)))
}

fn run(job: &Job) -> Done {
    let id = job.id;
    let res: anyhow::Result<Done> = (|| match job.kind {
        JobKind::Thumb => {
            let dir = cache_dir();
            let key = thumb_key(job);
            let jpg = dir.join(format!("{key}.jpg"));
            let meta_json = dir.join(format!("{key}.json"));
            if jpg.exists()
                && let Ok(img) = image::open(&jpg)
            {
                let metrics = std::fs::read_to_string(&meta_json).ok().and_then(|s| serde_json::from_str(&s).ok());
                return Ok(Done::Thumb { id, img: img.to_rgb8(), metrics });
            }
            // analyse the camera preview (what you judge focus on), thumbnail the edit if any
            let pv = crate::formats::load_preview(&job.preview_src, 1024, false)?;
            let mut metrics = crate::cull::analyze(&pv.img);
            metrics.faces = crate::faces::detect(&pv.img);
            let thumb_src = if job.edited {
                render_edited(&job.primary, 1024).unwrap_or(pv.img)
            } else {
                pv.img
            };
            let img = image::DynamicImage::ImageRgb8(thumb_src).thumbnail(THUMB_EDGE, THUMB_EDGE).to_rgb8();
            let _ = std::fs::create_dir_all(&dir);
            let _ = img.save_with_format(&jpg, image::ImageFormat::Jpeg);
            let _ = std::fs::write(&meta_json, serde_json::to_string(&metrics).unwrap_or_default());
            Ok(Done::Thumb { id, img, metrics: Some(metrics) })
        }
        JobKind::Loupe | JobKind::Full => {
            let full = job.kind == JobKind::Full;
            let pv = crate::formats::load_preview(&job.preview_src, if full { 0 } else { job.max_edge }, true)?;
            Ok(Done::Loupe { id, img: pv.img, full_size: pv.full_size, full })
        }
        JobKind::Fingerprint => {
            let l = crate::brain::active().ok_or_else(|| anyhow::anyhow!("no fingerprint model"))?;
            let want = crate::brain::WANT_AESTHETIC.load(std::sync::atomic::Ordering::Relaxed);
            let fp = crate::brain::fingerprint_file_with(&l, &job.preview_src, false, want)?;
            Ok(Done::Fingerprint { id, fp: std::sync::Arc::new(fp), model: l.manifest.version.clone() })
        }
        JobKind::Meta => {
            let mut m = crate::meta::read(&job.preview_src);
            if m.time_ms.is_none() && job.primary != job.preview_src {
                m = crate::meta::read(&job.primary);
            }
            Ok(Done::Meta { id, meta: m })
        }
    })();
    res.unwrap_or_else(|e| Done::Failed { id, kind: job.kind, error: format!("{e:#}") })
}

impl State {
    fn unqueue(&mut self, key: (usize, JobKind)) {
        if let Some((p, _)) = self.pending.remove(&key) {
            self.by_priority.remove(&(p, key.0, key.1));
        }
    }
}

impl Pool {
    pub fn new(threads: usize, repaint: impl Fn() + Send + Sync + 'static) -> Pool {
        let shared = Arc::new((
            Mutex::new(State { pending: HashMap::new(), by_priority: BTreeSet::new(), running: HashSet::new(), done_ok: HashSet::new(), stale: HashSet::new(), generation: 0 }),
            Condvar::new(),
        ));
        let (tx, rx): (Sender<(u64, Done)>, _) = unbounded();
        let repaint = Arc::new(repaint);
        for i in 0..threads.max(1) {
            let shared = shared.clone();
            let tx = tx.clone();
            let repaint = repaint.clone();
            std::thread::Builder::new()
                .name(format!("stillscraft-worker-{i}"))
                .spawn(move || {
                    loop {
                        let (job, generation) = {
                            let (lock, cv) = &*shared;
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some((_, id, kind)) = st.by_priority.pop_first() {
                                    let k = (id, kind);
                                    let Some((_, job)) = st.pending.remove(&k) else { continue };
                                    st.running.insert(k);
                                    break (job, st.generation);
                                }
                                st = cv.wait(st).unwrap();
                            }
                        };
                        let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&job)))
                            .unwrap_or_else(|_| Done::Failed { id: job.id, kind: job.kind, error: "decoder crashed".into() });
                        {
                            let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                            let key = (job.id, job.kind);
                            st.running.remove(&key);
                            // forgotten while it ran: the app asks again and gets a fresh result
                            if st.stale.remove(&key) {
                                continue;
                            }
                            if st.generation == generation && !matches!(done, Done::Failed { .. }) {
                                st.done_ok.insert(key);
                            }
                        }
                        if tx.send((generation, done)).is_err() {
                            return;
                        }
                        repaint();
                    }
                })
                .expect("spawn worker");
        }
        Pool { shared, rx }
    }

    pub fn generation(&self) -> u64 {
        self.shared.0.lock().unwrap_or_else(|e| e.into_inner()).generation
    }

    /// Ask for a job; lower priority runs first. Repeating a request only updates its priority.
    pub fn request(&self, job: Job, priority: i64) {
        let key = (job.id, job.kind);
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if st.running.contains(&key) {
            return;
        }
        st.unqueue(key);
        st.by_priority.insert((priority, key.0, key.1));
        st.pending.insert(key, (priority, job));
        cv.notify_one();
    }

    /// Whether a job finished successfully in this generation (so it need not be asked again).
    pub fn is_done(&self, id: usize, kind: JobKind) -> bool {
        self.shared.0.lock().unwrap_or_else(|e| e.into_inner()).done_ok.contains(&(id, kind))
    }

    pub fn forget(&self, id: usize, kind: JobKind) {
        let mut st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
        st.done_ok.remove(&(id, kind));
        st.unqueue((id, kind));
        if st.running.contains(&(id, kind)) {
            st.stale.insert((id, kind));
        }
    }

    /// Drop queued jobs of some kinds (e.g. thumbnails that scrolled off screen).
    pub fn drop_pending(&self, kinds: &[JobKind]) {
        let mut st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
        st.pending.retain(|(_, k), _| !kinds.contains(k));
        st.by_priority.retain(|(_, _, k)| !kinds.contains(k));
    }

    /// Start over (library changed): results of older jobs are ignored.
    pub fn reset(&self) {
        let mut st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
        st.pending.clear();
        st.by_priority.clear();
        st.done_ok.clear();
        st.stale.clear();
        st.generation += 1;
    }

    pub fn pending_count(&self) -> usize {
        let st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
        st.pending.len() + st.running.len()
    }
}
