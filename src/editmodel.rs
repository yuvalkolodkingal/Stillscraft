//! Auto (Stillscraft model): the edit guesser, the edit rater and the search that uses them.
//!
//! 1. The **guesser** reads the fingerprint and tone summary of a neutral render and predicts the
//!    10 main sliders at once (fast enough for Process folder).
//! 2. Your **personal layer** (from the active profile) pulls the guess towards how you edit,
//!    as strongly as the profile's strength says.
//! 3. The **rater** scores rendered candidates: 64 to 200 small variations around the guess (and
//!    around the algorithmic result) are rendered at 256 px with Stillscraft's own pipeline and
//!    scored by looking at them; the best wins, then the search narrows around it.
//!
//! Guesser and rater are optional files (`edit-guesser.json`, `edit-rater.json` in the models
//! folder), small networks trained on expert edits. Without them the algorithmic auto edit is the
//! base and the personal layer adjusts it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::auto::Knob;
use crate::brain::{Loaded, Size};
use crate::edits::Edits;
use crate::imgbuf::RgbF;
use crate::pipeline::{self, AiMasks};
use crate::profiles::{EditHead, Norm};
use crate::training::Sliders;

/// Long edge of the candidate renders.
pub const SEARCH_EDGE: usize = 256;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Layer {
    /// `out` rows of `in` weights
    pub w: Vec<Vec<f32>>,
    pub b: Vec<f32>,
}

/// A small fully connected network (ReLU between layers), as exported by the training scripts.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Mlp {
    /// fingerprint size the network was trained with (`fast`, `balanced` or `best`)
    pub fingerprint: Size,
    pub fingerprint_version: String,
    /// its own copy of the image model (`<name>.onnx` in the models folder), so the culling side
    /// can use a model tuned on your picks without changing what this network was trained on
    #[serde(default)]
    pub fingerprint_file: Option<String>,
    pub norm: Norm,
    pub layers: Vec<Layer>,
    /// guesser only: names of the editors it learned (one-hot input after the features)
    #[serde(default)]
    pub styles: Vec<String>,
    #[serde(default)]
    pub default_style: usize,
    /// what the held-out test said, for the UI
    #[serde(default)]
    pub note: String,
    /// what the network reads, in order (empty: the original layout of its kind). Blocks:
    /// `fp`, `tone`, `neutral` (description of the neutral render), `colour` (colour statistics of
    /// the neutral render), `style` (one-hot), `cand` and `cand_colour` (of the version being rated)
    #[serde(default)]
    pub inputs: Vec<String>,
    /// rater only: how the search uses it (tuned with the network)
    #[serde(default)]
    pub search: Option<SearchCfg>,
}

/// How the rater search explores (stored in the rater, evolved with it).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SearchCfg {
    /// score lost per small step away from the guess (no profile)
    pub pull: f32,
    /// the same with a style profile
    pub pull_style: f32,
    /// candidates rendered
    pub budget: usize,
    /// how far candidates move (1 = about 1.5 small steps)
    pub scale: f32,
    /// how far temperature and tint may move, relative to the rest (0 = the guess is kept)
    pub wb_scale: f32,
    /// chance that a slider moves in a candidate
    #[serde(default = "default_move")]
    pub move_chance: f32,
}

fn default_move() -> f32 {
    0.4
}

impl Default for SearchCfg {
    fn default() -> Self {
        SearchCfg { pull: 0.03, pull_style: 0.15, budget: 128, scale: 1.0, wb_scale: 1.0, move_chance: 0.4 }
    }
}

/// What the edit networks can read about a photo.
#[derive(Clone, Default)]
pub struct Feats {
    pub fp: Vec<f32>,
    pub tone: Vec<f32>,
    pub neutral: Vec<f32>,
    pub colour: Vec<f32>,
}

impl Feats {
    /// From the neutral render (and its fingerprint).
    pub fn of(fp: Vec<f32>, img: &image::RgbImage) -> Feats {
        Feats { fp, tone: crate::brain::tone(img).to_vec(), neutral: describe(img), colour: colour(img) }
    }
}

impl Mlp {
    /// The network's input for a photo (`cand`: the rendered version being rated).
    pub fn input(&self, f: &Feats, style: Option<usize>, cand: Option<&image::RgbImage>, legacy: &[&str]) -> Vec<f32> {
        let mut x = Vec::with_capacity(self.norm.mean.len());
        let blocks: Vec<&str> = if self.inputs.is_empty() { legacy.to_vec() } else { self.inputs.iter().map(String::as_str).collect() };
        for b in blocks {
            match b {
                "fp" => x.extend_from_slice(&f.fp),
                "tone" => x.extend_from_slice(&f.tone),
                "neutral" => x.extend_from_slice(&f.neutral),
                "colour" => x.extend_from_slice(&f.colour),
                "style" => (0..self.styles.len()).for_each(|i| x.push((i == style.unwrap_or(self.default_style)) as u8 as f32)),
                "cand" => x.extend(cand.map(describe).unwrap_or_else(|| vec![0.0; crate::brain::TONE + 16])),
                "cand_colour" => x.extend(cand.map(colour).unwrap_or_else(|| vec![0.0; COLOUR])),
                other => log::warn!("unknown network input {other}"),
            }
        }
        x
    }
}

/// Number of colour statistics.
pub const COLOUR: usize = 56;

/// Colour statistics of a render, for white balance: log-chroma (ln g/r, ln g/b) averages over the
/// whole photo, by brightness zone, of the brightest pixels, of near-grey pixels, shades of grey,
/// edges, and a 6x6 histogram of log-chroma.
pub fn colour(img: &image::RgbImage) -> Vec<f32> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let px = img.as_raw();
    let at = |x: usize, y: usize| {
        let i = (y * w + x) * 3;
        [px[i] as f32 / 255.0 + 0.01, px[i + 1] as f32 / 255.0 + 0.01, px[i + 2] as f32 / 255.0 + 0.01]
    };
    let uv = |c: [f32; 3]| ((c[1] / c[0]).ln(), (c[1] / c[2]).ln());
    let mut f = Vec::with_capacity(COLOUR);
    let mut all = [0f64; 3];
    let mut zone = [[0f64; 3]; 3];
    let mut zn = [0f64; 3];
    let mut grey = [0f64; 3];
    let mut gn = 0f64;
    let mut p6 = [0f64; 3];
    let mut edge = [0f64; 3];
    let mut hist = [0f32; 36];
    let mut lum: Vec<(f32, [f32; 3])> = Vec::with_capacity(w * h);
    let mut n = 0f64;
    for y in 0..h {
        for x in 0..w {
            let c = at(x, y);
            let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            lum.push((l, c));
            if c.iter().any(|&v| v > 0.99) {
                continue; // clipped
            }
            n += 1.0;
            for k in 0..3 {
                all[k] += c[k] as f64;
                p6[k] += (c[k] as f64).powi(6);
            }
            let z = if l < 0.2 { 0 } else if l < 0.6 { 1 } else { 2 };
            zn[z] += 1.0;
            for k in 0..3 {
                zone[z][k] += c[k] as f64;
            }
            let (mx, mn) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
            if mx - mn < 0.12 * mx && l > 0.05 {
                gn += 1.0;
                for k in 0..3 {
                    grey[k] += c[k] as f64;
                }
            }
            if x + 1 < w && y + 1 < h {
                let (r, d) = (at(x + 1, y), at(x, y + 1));
                for k in 0..3 {
                    edge[k] += ((r[k] - c[k]).abs() + (d[k] - c[k]).abs()) as f64;
                }
            }
            let (u, v) = uv(c);
            let bin = |t: f32| (((t + 0.9) / 1.8 * 6.0).floor() as i32).clamp(0, 5) as usize;
            hist[bin(u) * 6 + bin(v)] += 1.0;
        }
    }
    let chroma = |s: [f64; 3]| -> [f32; 2] {
        if s[1] <= 0.0 {
            return [0.0, 0.0];
        }
        let (u, v) = uv([s[0] as f32 + 1e-6, s[1] as f32 + 1e-6, s[2] as f32 + 1e-6]);
        [u, v]
    };
    f.extend(chroma(all));
    for z in 0..3 {
        f.extend(chroma(zone[z]));
        f.push((zn[z] / n.max(1.0)) as f32);
    }
    lum.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top: Vec<&(f32, [f32; 3])> = lum.iter().filter(|p| p.1.iter().all(|&v| v < 0.99)).take((w * h / 33).max(1)).collect();
    let mut t = [0f64; 3];
    for p in &top {
        for k in 0..3 {
            t[k] += p.1[k] as f64;
        }
    }
    f.extend(chroma(t));
    f.extend(chroma(grey));
    f.push((gn / n.max(1.0)) as f32);
    f.extend(chroma(p6.map(|v| v.powf(1.0 / 6.0))));
    f.extend(chroma(edge));
    let hn = hist.iter().sum::<f32>().max(1.0);
    f.extend(hist.iter().map(|v| v / hn));
    // pad to the fixed size
    f.resize(COLOUR, 0.0);
    f
}

impl Mlp {
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut h: Vec<f32> = x.iter().zip(&self.norm.mean).zip(&self.norm.std).map(|((v, m), s)| (v - m) / s).collect();
        // inputs past the normalised part (the style one-hot) are passed as they are
        h.extend_from_slice(&x[self.norm.mean.len().min(x.len())..]);
        for (i, l) in self.layers.iter().enumerate() {
            let mut o: Vec<f32> = l.w.iter().zip(&l.b).map(|(row, b)| row.iter().zip(&h).map(|(w, v)| w * v).sum::<f32>() + b).collect();
            if i + 1 < self.layers.len() {
                o.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            h = o;
        }
        h
    }

    pub fn load(path: &Path) -> anyhow::Result<Mlp> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}

fn cached(name: &str) -> Option<Arc<Mlp>> {
    static C: OnceLock<Mutex<HashMap<String, Option<Arc<Mlp>>>>> = OnceLock::new();
    let mut c = C.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    c.entry(name.to_string())
        .or_insert_with(|| {
            let p = MODELS_FROM.get().map(|d| d.join(name)).unwrap_or_else(|| crate::brain::model_file(name));
            p.exists().then(|| Mlp::load(&p).inspect_err(|e| log::warn!("{}: {e:#}", p.display())).ok()).flatten().map(Arc::new)
        })
        .clone()
}

/// Load the edit networks from another folder (for comparing trained versions).
pub fn use_models_from(dir: PathBuf) {
    let _ = MODELS_FROM.set(dir);
}

static MODELS_FROM: OnceLock<PathBuf> = OnceLock::new();

/// White balance network: temperature and tint like the retouchers (overrides the guesser's).
pub fn wb_model() -> Option<Arc<Mlp>> {
    cached("edit-wb.json")
}

pub fn guesser() -> Option<Arc<Mlp>> {
    cached("edit-guesser.json")
}

pub fn rater() -> Option<Arc<Mlp>> {
    cached("edit-rater.json")
}

/// General culling model for a model size: how photographers rate a photo (trained on AVA), used
/// by Smart cull when no profile is active. Only for the image model it was trained with.
pub fn cull_general(size: Size, version: &str) -> Option<Arc<Mlp>> {
    cached(&format!("cull-general-{}.json", size.file())).filter(|m| m.fingerprint_version == version)
}

/// The fingerprint model a guesser or rater needs (loaded once), checked against the version it
/// was trained with.
fn fingerprint_model(net: &Mlp) -> Option<Arc<Loaded>> {
    if let Some(a) = crate::brain::active().filter(|a| a.manifest.version == net.fingerprint_version) {
        return Some(a);
    }
    static M: OnceLock<Mutex<HashMap<String, Option<Arc<Loaded>>>>> = OnceLock::new();
    let stem = net.fingerprint_file.clone().unwrap_or_else(|| net.fingerprint.file().to_string());
    let mut m = M.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    m.entry(stem.clone())
        .or_insert_with(|| {
            let l = crate::brain::load_stem(&stem, net.fingerprint).ok()?;
            if l.manifest.version != net.fingerprint_version {
                log::warn!("{stem}: image model {} is not the one the edit models were trained with ({})", l.manifest.version, net.fingerprint_version);
                return None;
            }
            Some(Arc::new(l))
        })
        .clone()
}

/// Numbers describing a rendered candidate (what the rater looks at besides the fingerprint):
/// the tone summary plus, per hue band, how much colour there is and how bright it is.
pub fn describe(img: &image::RgbImage) -> Vec<f32> {
    let mut f = crate::brain::tone(img).to_vec();
    let mut chroma = [0f32; 8];
    let mut light = [0f32; 8];
    let mut count = [0f32; 8];
    for p in img.as_raw().chunks_exact(3) {
        let (r, g, b) = (p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let c = mx - mn;
        if c < 0.04 {
            continue;
        }
        let h = if mx == r {
            ((g - b) / c).rem_euclid(6.0)
        } else if mx == g {
            (b - r) / c + 2.0
        } else {
            (r - g) / c + 4.0
        } / 6.0;
        let band = ((h * 8.0) as usize).min(7);
        chroma[band] += c;
        light[band] += (mx + mn) / 2.0;
        count[band] += 1.0;
    }
    let n = (img.width() * img.height()).max(1) as f32;
    for k in 0..8 {
        f.push(chroma[k] / n * 4.0);
        f.push(if count[k] > 0.0 { light[k] / count[k] } else { 0.0 });
    }
    f
}

/// The neutral version the guesser looks at: geometry kept, tone and colour sliders at zero.
pub fn neutral(base: &Edits) -> Edits {
    let mut e = base.clone();
    for k in Knob::ALL {
        *k.get(&mut e) = 0.0;
    }
    e
}

fn render8(geo: &RgbF, is_raw: bool, e: &Edits) -> image::RgbImage {
    pipeline::to_rgb8(&pipeline::render(geo, is_raw, e, &AiMasks::default()))
}

pub fn guess(g: &Mlp, f: &Feats, style: Option<usize>) -> Sliders {
    let y = g.run(&g.input(f, style, None, &["fp", "tone", "style"]));
    let mut s = [0f32; 10];
    for k in 0..10 {
        s[k] = y.get(k).copied().unwrap_or(0.0) / if k == 0 { 20.0 } else { 1.0 };
    }
    clamp(Sliders(s))
}

fn clamp(mut s: Sliders) -> Sliders {
    for (i, k) in Knob::ALL.iter().enumerate() {
        let (lo, hi) = k.range();
        s.0[i] = s.0[i].clamp(lo, hi);
    }
    s
}

pub fn rate(r: &Mlp, f: &Feats, cand: &image::RgbImage) -> f32 {
    r.run(&r.input(f, None, Some(cand), &["fp", "cand"])).first().copied().unwrap_or(0.0)
}

/// Temperature and tint from the white balance network.
pub fn white_balance(m: &Mlp, f: &Feats, style: Option<usize>) -> (f32, f32) {
    let y = m.run(&m.input(f, style, None, &["fp", "tone", "neutral", "colour"]));
    let t = Knob::ALL[6].range();
    let i = Knob::ALL[7].range();
    (y.first().copied().unwrap_or(0.0).clamp(t.0, t.1), y.get(1).copied().unwrap_or(0.0).clamp(i.0, i.1))
}

/// A tiny deterministic random source (the search gives the same result every time).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % 1_000_000) as f32 / 1_000_000.0
    }
    fn gauss(&mut self) -> f32 {
        let (u, v) = (self.next().max(1e-6), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// Render candidates around `starts`, score them with the rater, keep the best and narrow down
/// around it. `anchor` and `pull` keep the result close to your style: the score is lowered by
/// `pull` per small step of distance from it.
pub fn search(geo: &RgbF, is_raw: bool, base: &Edits, rater: &Mlp, feats: &Feats, starts: &[Sliders], anchor: Sliders, pull: f32, cfg: &SearchCfg) -> (Sliders, f32) {
    let budget = cfg.budget;
    use rayon::prelude::*;
    let score = |s: &Sliders| -> f32 {
        let mut e = base.clone();
        s.apply_to(&mut e);
        let img = render8(geo, is_raw, &e);
        let dist: f32 = s.scaled().iter().zip(anchor.scaled()).enumerate().map(|(k, (a, b))| ((a - b) / crate::profiles::small_step(k)).powi(2)).sum::<f32>().sqrt();
        rate(rater, feats, &img) - pull * dist
    };
    let mut rng = Rng(0x5eed_1234_abcd_0001);
    let mut best: Vec<(Sliders, f32)> = starts.par_iter().map(|s| (*s, score(s))).collect();
    best.sort_by(|a, b| b.1.total_cmp(&a.1));
    let rounds = [(budget / 2, 1.0f32), (budget / 4, 0.5), (budget / 4, 0.25)];
    for (n, scale) in rounds {
        let centre = best[0].0;
        let cands: Vec<Sliders> = (0..n)
            .map(|_| {
                let mut s = centre;
                for k in 0..10 {
                    // move a few sliders at a time, by about one small step
                    let wb = if k == 6 || k == 7 { cfg.wb_scale } else { 1.0 };
                    if wb > 0.0 && rng.next() < cfg.move_chance {
                        s.0[k] += rng.gauss() * scale * cfg.scale * wb * crate::profiles::small_step(k) * 1.5 / if k == 0 { 20.0 } else { 1.0 };
                    }
                }
                clamp(s).rounded()
            })
            .collect();
        let mut scored: Vec<(Sliders, f32)> = cands.par_iter().map(|s| (*s, score(s))).collect();
        best.append(&mut scored);
        best.sort_by(|a, b| b.1.total_cmp(&a.1));
        best.truncate(8);
    }
    best[0]
}

/// The personal layer's prediction for a photo (from its camera preview), if a profile can edit.
pub fn personal(head: &EditHead, preview: &Path, algo: &Sliders, pro: Option<&Sliders>) -> Option<Sliders> {
    let l = crate::brain::active()?;
    let fp = crate::brain::fingerprint_file(&l, preview, false).ok()?;
    head.predict_for(&crate::profiles::edit_input(&fp.v, &fp.tone), algo, pro)
}

/// Auto (Stillscraft model). `small` is the pre-geometry working copy, `base` the current edits
/// (geometry, masks and detail are kept). Returns the edits and a note for the panel.
/// The edit networks to use (the installed ones, or another trained set for comparing).
#[derive(Clone, Default)]
pub struct EditModels {
    pub guesser: Option<Arc<Mlp>>,
    pub rater: Option<Arc<Mlp>>,
    pub wb: Option<Arc<Mlp>>,
}

impl EditModels {
    pub fn installed() -> EditModels {
        EditModels { guesser: guesser(), rater: rater(), wb: wb_model() }
    }

    /// Load a set from a folder (not cached).
    pub fn from_dir(dir: &Path) -> EditModels {
        let load = |n: &str| {
            let p = dir.join(n);
            p.exists().then(|| Mlp::load(&p).ok()).flatten().map(Arc::new)
        };
        EditModels { guesser: load("edit-guesser.json"), rater: load("edit-rater.json"), wb: load("edit-wb.json") }
    }

    fn fingerprint_model(&self) -> Option<Arc<Loaded>> {
        self.guesser.as_ref().or(self.rater.as_ref()).or(self.wb.as_ref()).and_then(|m| fingerprint_model(m))
    }
}

/// What the edit networks need from a photo, worked out once.
pub struct Prepared {
    pub algo: Sliders,
    /// the small working copy with the photo's geometry, for the candidate renders
    pub geo: RgbF,
    /// fingerprint and statistics of the neutral render (when there is an image model)
    pub feats: Option<Feats>,
    /// a face big enough to edit it like a portrait
    pub portrait: bool,
}

pub fn prepare(small: &RgbF, is_raw: bool, base: &Edits, fp: Option<&Loaded>, want_portrait: bool) -> Prepared {
    let algo = Sliders::of(&crate::auto::algorithmic(small, is_raw, base));
    let tiny = small.downscaled(SEARCH_EDGE);
    let geo = pipeline::apply_geometry(&tiny, base);
    let feats = fp.and_then(|l| {
        let img = render8(&geo, is_raw, &neutral(base));
        Some(Feats::of(l.embed(&img).ok()?, &img))
    });
    let portrait = want_portrait && feats.is_some() && {
        let mid = small.downscaled(640);
        let img = render8(&pipeline::apply_geometry(&mid, base), is_raw, &neutral(base));
        crate::faces::detect(&img).first().is_some_and(|f| f.area() > 0.01)
    };
    Prepared { algo, geo, feats, portrait }
}

/// Auto (Stillscraft model). `small` is the pre-geometry working copy, `base` the current edits
/// (geometry, masks and detail are kept). Returns the edits and a note for the panel.
pub fn auto_edit(small: &RgbF, is_raw: bool, base: &Edits, preview: &Path, style: Option<(&EditHead, f32, &str)>, full_search: bool) -> anyhow::Result<(Edits, String)> {
    let m = EditModels::installed();
    let fp = m.fingerprint_model();
    let want_portrait = m.guesser.as_ref().is_some_and(|g| g.styles.iter().any(|s| s == "ppr10k"));
    let prep = prepare(small, is_raw, base, fp.as_deref(), want_portrait);
    auto_edit_with(&prep, is_raw, base, preview, style, full_search, &m)
}

/// [`auto_edit`] from a prepared photo and a given set of networks.
pub fn auto_edit_with(prep: &Prepared, is_raw: bool, base: &Edits, preview: &Path, style: Option<(&EditHead, f32, &str)>, full_search: bool, m: &EditModels) -> anyhow::Result<(Edits, String)> {
    let algo = prep.algo;
    let mut note = Vec::new();
    let (g, r, wbm, feats, geo) = (&m.guesser, &m.rater, &m.wb, &prep.feats, &prep.geo);
    // 1. the guesser, from a neutral render
    let mut start = algo;
    let mut style_used = None;
    if let (Some(g), Some(f)) = (g, feats) {
        // portraits are edited like the portrait retouchers (PPR10K), everything else like FiveK
        let portrait = g.styles.iter().position(|s| s == "ppr10k").filter(|_| prep.portrait);
        start = guess(g, f, portrait);
        style_used = portrait;
        note.push(if portrait.is_some() { "guesser (portrait)".to_string() } else { "guesser".to_string() });
    } else {
        note.push("algorithmic base".into());
    }
    // white balance like the retouchers
    if let (Some(wm), Some(f)) = (wbm, feats) {
        let st = style_used.and_then(|i| g.as_ref().and_then(|g| g.styles.get(i))).and_then(|n| wm.styles.iter().position(|s| s == n));
        let (t, i) = white_balance(wm, f, st);
        start.0[6] = t;
        start.0[7] = i;
        note.push("white balance model".into());
    }
    // 2. your style
    let mut anchor = start;
    if let Some((head, strength, name)) = style
        && let Some(p) = personal(head, preview, &algo, (start != algo).then_some(&start))
    {
        for k in 0..10 {
            anchor.0[k] = start.0[k] + strength * (p.0[k] - start.0[k]);
        }
        note.push(format!("your style “{name}” {:.0}%", strength * 100.0));
    }
    let mut result = clamp(anchor).rounded();
    // 3. rate candidates
    if full_search
        && let (Some(r), Some(f)) = (r, feats)
    {
        let cfg = r.search.clone().unwrap_or_default();
        let pull = if style.is_some() { cfg.pull_style } else { cfg.pull };
        // the algorithmic edit as a starting point, with the white balance kept from the guess
        let mut alt = algo;
        if cfg.wb_scale < 1.0 {
            alt.0[6] = result.0[6];
            alt.0[7] = result.0[7];
        }
        let (best, _) = search(geo, is_raw, base, r, f, &[result, alt.rounded(), start.rounded()], result, pull, &cfg);
        result = best;
        note.push(format!("rated {} candidates", cfg.budget));
    }
    let mut e = base.clone();
    result.rounded().apply_to(&mut e);
    Ok((e, format!("Stillscraft model: {}", note.join(", "))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mlp(layers: Vec<Layer>, inputs: usize) -> Mlp {
        Mlp {
            fingerprint: Size::Fast,
            fingerprint_version: String::new(),
            fingerprint_file: None,
            norm: Norm { mean: vec![0.0; inputs], std: vec![1.0; inputs] },
            layers,
            styles: vec![],
            default_style: 0,
            note: String::new(),
            inputs: vec![],
            search: None,
        }
    }

    #[test]
    fn mlp_runs_relu_between_layers() {
        let m = mlp(vec![Layer { w: vec![vec![1.0, -1.0], vec![-1.0, 1.0]], b: vec![0.0, 0.0] }, Layer { w: vec![vec![1.0, 1.0]], b: vec![0.5] }], 2);
        assert_eq!(m.run(&[2.0, 1.0]), vec![1.5]);
    }

    #[test]
    fn describe_sees_colour_bands() {
        let red = image::RgbImage::from_pixel(32, 32, image::Rgb([220, 30, 30]));
        let blue = image::RgbImage::from_pixel(32, 32, image::Rgb([30, 30, 220]));
        let (r, b) = (describe(&red), describe(&blue));
        assert_eq!(r.len(), crate::brain::TONE + 16);
        assert!(r[crate::brain::TONE] > 0.5 && b[crate::brain::TONE] == 0.0);
    }

    #[test]
    fn search_climbs_the_rater() {
        // a rater that likes a bright median (tone[4] is the median)
        let n = 4 + crate::brain::TONE + 16;
        let mut w = vec![0f32; n];
        w[4 + 4] = 10.0;
        let r = mlp(vec![Layer { w: vec![w], b: vec![0.0] }], n);
        let img = RgbF { w: 48, h: 32, data: vec![0.05; 48 * 32 * 3] };
        let fp = vec![0f32; 4];
        let f = Feats { fp, ..Default::default() };
        let cfg = SearchCfg { budget: 48, ..Default::default() };
        let (best, _) = search(&img, false, &Edits::default(), &r, &f, &[Sliders::default()], Sliders::default(), 0.0, &cfg);
        assert!(best.0[0] > 0.3, "{best:?}");
    }
}
