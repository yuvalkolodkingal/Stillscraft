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
use std::path::Path;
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
            let p = crate::brain::models_dir().join(name);
            p.exists().then(|| Mlp::load(&p).inspect_err(|e| log::warn!("{}: {e:#}", p.display())).ok()).flatten().map(Arc::new)
        })
        .clone()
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

pub fn guess(g: &Mlp, fp: &[f32], tone: &[f32], style: Option<usize>) -> Sliders {
    let mut x = fp.to_vec();
    x.extend_from_slice(tone);
    for i in 0..g.styles.len() {
        x.push((i == style.unwrap_or(g.default_style)) as u8 as f32);
    }
    let y = g.run(&x);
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

pub fn rate(r: &Mlp, fp: &[f32], cand: &[f32]) -> f32 {
    let mut x = fp.to_vec();
    x.extend_from_slice(cand);
    r.run(&x).first().copied().unwrap_or(0.0)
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
pub fn search(geo: &RgbF, is_raw: bool, base: &Edits, rater: &Mlp, fp: &[f32], starts: &[Sliders], anchor: Sliders, pull: f32, budget: usize) -> (Sliders, f32) {
    use rayon::prelude::*;
    let score = |s: &Sliders| -> f32 {
        let mut e = base.clone();
        s.apply_to(&mut e);
        let img = render8(geo, is_raw, &e);
        let dist: f32 = s.scaled().iter().zip(anchor.scaled()).enumerate().map(|(k, (a, b))| ((a - b) / crate::profiles::small_step(k)).powi(2)).sum::<f32>().sqrt();
        rate(rater, fp, &describe(&img)) - pull * dist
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
                    if rng.next() < 0.4 {
                        s.0[k] += rng.gauss() * scale * crate::profiles::small_step(k) * 1.5 / if k == 0 { 20.0 } else { 1.0 };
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
pub fn personal(head: &EditHead, preview: &Path, algo: &Sliders) -> Option<Sliders> {
    let l = crate::brain::active()?;
    let fp = crate::brain::fingerprint_file(&l, preview, false).ok()?;
    head.predict_for(&crate::profiles::edit_input(&fp.v, &fp.tone), algo)
}

/// Auto (Stillscraft model). `small` is the pre-geometry working copy, `base` the current edits
/// (geometry, masks and detail are kept). Returns the edits and a note for the panel.
pub fn auto_edit(small: &RgbF, is_raw: bool, base: &Edits, preview: &Path, style: Option<(&EditHead, f32, &str)>, full_search: bool) -> anyhow::Result<(Edits, String)> {
    let algo = Sliders::of(&crate::auto::algorithmic(small, is_raw, base));
    let mut note = Vec::new();
    let tiny = small.downscaled(SEARCH_EDGE);
    let geo = pipeline::apply_geometry(&tiny, base);
    // 1. the guesser, from a neutral render
    let g = guesser();
    let r = rater();
    let fp_model = g.as_ref().or(r.as_ref()).and_then(|m| fingerprint_model(m));
    let neutral_fp = fp_model.as_ref().and_then(|l| {
        let img = render8(&geo, is_raw, &neutral(base));
        Some((l.embed(&img).ok()?, crate::brain::tone(&img)))
    });
    let mut start = algo;
    if let (Some(g), Some((fp, tone))) = (&g, &neutral_fp) {
        // portraits are edited like the portrait retouchers (PPR10K), everything else like FiveK
        let portrait = g.styles.iter().position(|s| s == "ppr10k").filter(|_| {
            let mid = small.downscaled(640);
            let img = render8(&pipeline::apply_geometry(&mid, base), is_raw, &neutral(base));
            crate::faces::detect(&img).first().is_some_and(|f| f.area() > 0.01)
        });
        start = guess(g, fp, tone, portrait);
        note.push(if portrait.is_some() { "guesser (portrait)".to_string() } else { "guesser".to_string() });
    } else {
        note.push("algorithmic base".into());
    }
    // 2. your style
    let mut anchor = start;
    if let Some((head, strength, name)) = style
        && let Some(p) = personal(head, preview, &algo)
    {
        for k in 0..10 {
            anchor.0[k] = start.0[k] + strength * (p.0[k] - start.0[k]);
        }
        note.push(format!("your style “{name}” {:.0}%", strength * 100.0));
    }
    let mut result = clamp(anchor).rounded();
    // 3. rate candidates
    if full_search
        && let (Some(r), Some((fp, _))) = (&r, &neutral_fp)
    {
        let pull = if style.is_some() { 0.15 } else { 0.03 };
        let (best, _) = search(&geo, is_raw, base, r, fp, &[result, algo.rounded(), start.rounded()], result, pull, 128);
        result = best;
        note.push("rated 128 candidates".into());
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
        let (best, _) = search(&img, false, &Edits::default(), &r, &fp, &[Sliders::default()], Sliders::default(), 0.0, 48);
        assert!(best.0[0] > 0.3, "{best:?}");
    }
}
