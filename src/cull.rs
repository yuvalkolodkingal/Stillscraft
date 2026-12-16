//! Culling helpers: per-image sharpness and exposure metrics, burst grouping, and suggestions.
//!
//! Like photo-studio, suggestions are explainable and never applied silently: the UI shows the
//! reason and only flags images the user has not flagged by hand (`flag_source = cull`).

/// How much the aesthetic model counts against the hand-made score in Smart cull without a profile
/// (0..1), tuned on hand-culled shoots.
pub const AESTHETIC_WEIGHT: f32 = 0.5;

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::imgbuf::luma;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Metrics {
    /// Variance of the Laplacian over the whole frame (on a ~1024 px preview).
    pub sharp_global: f32,
    /// Mean of the sharpest 5 % of 32 px tiles: a proxy for "is the subject in focus".
    pub sharp_peak: f32,
    /// Fraction of pixels at or above 254/255 in any channel.
    pub clip_hi: f32,
    /// Fraction of pixels at or below 2/255 in luminance.
    pub clip_lo: f32,
    /// Median display luminance 0..1.
    pub median: f32,
    /// 64-bit difference hash of the frame, for finding near-duplicates.
    #[serde(default)]
    pub dhash: u64,
    /// Faces, largest first.
    #[serde(default)]
    pub faces: Vec<crate::faces::Face>,
}

/// 64-bit difference hash (9×8 grey thumbnail, one bit per horizontal step).
pub fn dhash(img: &image::RgbImage) -> u64 {
    let g = image::imageops::resize(&image::DynamicImage::ImageRgb8(img.clone()).to_luma8(), 9, 8, image::imageops::FilterType::Triangle);
    let mut h = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            h = (h << 1) | (g.get_pixel(x, y)[0] < g.get_pixel(x + 1, y)[0]) as u64;
        }
    }
    h
}

pub fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Metrics from an 8-bit sRGB preview (any size; it is analysed at most 1024 px wide).
pub fn analyze(img: &image::RgbImage) -> Metrics {
    let img = if img.width().max(img.height()) > 1024 {
        image::imageops::thumbnail(img, 1024 * img.width() / img.width().max(img.height()), 1024 * img.height() / img.width().max(img.height()))
    } else {
        img.clone()
    };
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w < 8 || h < 8 {
        return Metrics::default();
    }
    let raw = img.as_raw();
    let mut l = vec![0f32; w * h];
    let mut hist = [0u32; 256];
    let mut hi = 0usize;
    let mut lo = 0usize;
    for i in 0..w * h {
        let (r, g, b) = (raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]);
        let y = luma(r as f32, g as f32, b as f32) / 255.0;
        l[i] = y;
        hist[(y * 255.0) as usize] += 1;
        if r >= 254 || g >= 254 || b >= 254 {
            hi += 1;
        }
        if y <= 2.0 / 255.0 {
            lo += 1;
        }
    }
    // Laplacian
    let mut lap = vec![0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            lap[i] = 4.0 * l[i] - l[i - 1] - l[i + 1] - l[i - w] - l[i + w];
        }
    }
    let inner = ((w - 2) * (h - 2)) as f64;
    let mean: f64 = lap.iter().map(|&v| v as f64).sum::<f64>() / inner;
    let var: f64 = lap.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / inner;
    // tile variances
    const T: usize = 32;
    let mut tiles = Vec::new();
    for ty in (1..h - 1).step_by(T) {
        for tx in (1..w - 1).step_by(T) {
            let (mut s, mut s2, mut n) = (0f64, 0f64, 0f64);
            for y in ty..(ty + T).min(h - 1) {
                for x in tx..(tx + T).min(w - 1) {
                    let v = lap[y * w + x] as f64;
                    s += v;
                    s2 += v * v;
                    n += 1.0;
                }
            }
            if n > 16.0 {
                tiles.push((s2 / n - (s / n).powi(2)) as f32);
            }
        }
    }
    tiles.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let k = (tiles.len() / 20).max(1).min(tiles.len());
    let peak = if k > 0 { tiles[..k].iter().sum::<f32>() / k as f32 } else { 0.0 };
    // median
    let half = (w * h / 2) as u32;
    let mut acc = 0;
    let mut median = 0.5;
    for (i, c) in hist.iter().enumerate() {
        acc += c;
        if acc >= half {
            median = i as f32 / 255.0;
            break;
        }
    }
    let n = (w * h) as f32;
    Metrics {
        sharp_global: (var * 1e4) as f32,
        sharp_peak: peak * 1e4,
        clip_hi: hi as f32 / n,
        clip_lo: lo as f32 / n,
        median,
        dhash: dhash(&img),
        faces: Vec::new(),
    }
}

/// Group consecutive images into bursts: each image starts a new group unless it was taken within
/// `gap_ms` of the previous one. `times` must be in display order; `None` breaks a burst.
pub fn bursts(times: &[Option<i64>], gap_ms: i64) -> Vec<usize> {
    let mut out = Vec::with_capacity(times.len());
    let mut g = 0usize;
    for (i, t) in times.iter().enumerate() {
        if i > 0 {
            let joined = matches!((times[i - 1], t), (Some(a), Some(b)) if (b - a).abs() <= gap_ms);
            if !joined {
                g += 1;
            }
        }
        out.push(g);
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct Suggestion {
    pub reject: bool,
    pub reason: String,
}

/// Reject suggestions: the clearly softer frames of a burst, frames far blurrier than the
/// library's typical sharpness, and badly clipped exposures. Returns one entry per input.
pub fn suggest(metrics: &[Option<Metrics>], groups: &[usize]) -> Vec<Option<Suggestion>> {
    let mut peaks: Vec<f32> = metrics.iter().flatten().map(|m| m.sharp_peak).collect();
    peaks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let typical = if peaks.is_empty() { 0.0 } else { peaks[peaks.len() / 2] };
    let mut best_in_group: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
    for (m, g) in metrics.iter().zip(groups) {
        if let Some(m) = m {
            let e = best_in_group.entry(*g).or_insert(0.0);
            *e = e.max(m.sharp_peak);
        }
    }
    let mut group_size: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for g in groups {
        *group_size.entry(*g).or_insert(0) += 1;
    }
    metrics
        .iter()
        .zip(groups)
        .map(|(m, g)| {
            let m = m.as_ref()?;
            let best = best_in_group.get(g).copied().unwrap_or(0.0);
            if group_size[g] > 1 && best > 0.0 && m.sharp_peak < 0.45 * best {
                return Some(Suggestion {
                    reject: true,
                    reason: format!("softer than the best frame of its burst ({:.0}% of its detail)", 100.0 * m.sharp_peak / best),
                });
            }
            if typical > 0.0 && m.sharp_peak < 0.08 * typical && m.sharp_global < 0.1 * typical {
                return Some(Suggestion { reject: true, reason: "much blurrier than the rest of this folder".into() });
            }
            if m.clip_hi > 0.25 {
                return Some(Suggestion { reject: true, reason: format!("{:.0}% of the frame is blown out", m.clip_hi * 100.0) });
            }
            if m.clip_lo > 0.6 && m.median < 0.03 {
                return Some(Suggestion { reject: true, reason: "almost entirely black".into() });
            }
            None
        })
        .collect()
}


// ------------------------------------------------------------------ smart cull

/// Everything the smart cull knows about one photo.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Assessment {
    /// 0..100, higher is better
    pub score: u8,
    /// group of near-identical frames (same moment, same framing)
    pub group: usize,
    pub group_size: usize,
    pub best_in_group: bool,
    pub blurry: bool,
    pub closed_eyes: bool,
    pub bad_exposure: bool,
    /// focus relative to the sharpest frame of its group (0..1)
    pub rel_focus: f32,
    pub reasons: Vec<String>,
}

impl Assessment {
    pub fn duplicate(&self) -> bool {
        self.group_size > 1 && !self.best_in_group
    }
    /// Closed eyes alone do not reject a photo: the check is not reliable enough on real shoots
    /// (dim and coloured light, tilted heads), so it lowers the score and is shown as a warning,
    /// and an open-eyed frame of the same moment wins.
    pub fn reject(&self) -> bool {
        self.blurry || self.bad_exposure || self.duplicate()
    }
}

/// The face that matters: the largest one, if it is big enough to judge.
fn main_face(m: &Metrics) -> Option<&crate::faces::Face> {
    m.faces.first().filter(|f| f.area() > 0.004)
}

/// What focus is judged on: the main face when there is one, otherwise the sharpest area.
pub fn focus(m: &Metrics) -> f32 {
    match main_face(m) {
        Some(f) => f.sharp.max(m.sharp_peak * 0.5),
        None => m.sharp_peak,
    }
}

fn exposure_quality(m: &Metrics) -> f32 {
    let mut q: f32 = 1.0;
    q -= (m.clip_hi * 4.0).min(0.6);
    q -= ((m.clip_lo - 0.1).max(0.0) * 1.5).min(0.5);
    q -= ((m.median - 0.45).abs() - 0.25).max(0.0) * 1.5;
    q.clamp(0.0, 1.0)
}

/// Feature vector used by the learned style model (all roughly 0..1).
pub fn features(m: &Metrics, rel_focus: f32, typical: f32) -> [f32; 8] {
    let f = main_face(m);
    [
        rel_focus,
        (focus(m) / typical.max(1e-3)).min(2.0) / 2.0,
        exposure_quality(m),
        f.and_then(|f| f.eyes_open).unwrap_or(1.0),
        f.is_some() as u8 as f32,
        f.map(|f| (f.area() * 10.0).min(1.0)).unwrap_or(0.0),
        m.median,
        (m.clip_hi * 10.0).min(1.0),
    ]
}

/// A tiny logistic model of your own picks and rejects.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Style {
    pub weights: Vec<f32>,
    pub bias: f32,
    pub samples: usize,
}

impl Style {
    pub fn predict(&self, x: &[f32; 8]) -> Option<f32> {
        if self.weights.len() != 8 {
            return None;
        }
        let z: f32 = self.bias + self.weights.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
        Some(1.0 / (1.0 + (-z).exp()))
    }

    /// Fit on (features, kept?) pairs. Needs both picks and rejects.
    pub fn train(data: &[([f32; 8], bool)]) -> Option<Style> {
        let pos = data.iter().filter(|d| d.1).count();
        if data.len() < 12 || pos == 0 || pos == data.len() {
            return None;
        }
        let mut w = [0f32; 8];
        let mut b = 0f32;
        let lr = 0.5;
        for _ in 0..600 {
            let mut gw = [0f32; 8];
            let mut gb = 0f32;
            for (x, y) in data {
                let z: f32 = b + w.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
                let p = 1.0 / (1.0 + (-z).exp());
                let e = p - *y as u8 as f32;
                for k in 0..8 {
                    gw[k] += e * x[k];
                }
                gb += e;
            }
            let n = data.len() as f32;
            for k in 0..8 {
                w[k] -= lr * (gw[k] / n + 0.01 * w[k]);
            }
            b -= lr * gb / n;
        }
        Some(Style { weights: w.to_vec(), bias: b, samples: data.len() })
    }

    fn path() -> std::path::PathBuf {
        dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("style.json")
    }
    pub fn load() -> Style {
        std::fs::read_to_string(Self::path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }
    pub fn save(&self) -> anyhow::Result<()> {
        let p = Self::path();
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(p, serde_json::to_string(self)?)?;
        Ok(())
    }
}

/// Group near-identical frames: consecutive photos (display order) taken within `gap_ms`, or
/// within a minute and looking alike (difference hash within 10 of 64 bits).
pub fn similar_groups(times: &[Option<i64>], hashes: &[Option<u64>], gap_ms: i64) -> Vec<usize> {
    let mut out = Vec::with_capacity(times.len());
    let mut g = 0usize;
    for i in 0..times.len() {
        if i > 0 {
            let close = |limit: i64| matches!((times[i - 1], times[i]), (Some(a), Some(b)) if (b - a).abs() <= limit);
            let alike = matches!((hashes[i - 1], hashes[i]), (Some(a), Some(b)) if hamming(a, b) <= 10);
            let unknown_time = times[i - 1].is_none() || times[i].is_none();
            if !(close(gap_ms) || (alike && (close(60_000) || unknown_time))) {
                g += 1;
            }
        }
        out.push(g);
    }
    out
}

/// The hand-made keeper score (0..100) from focus, exposure, eyes and faces.
pub fn formula_score(m: &Metrics, rel: f32, typical: f32) -> f32 {
    let f = focus(m);
    let face = main_face(m);
    let fq = (f / (typical.max(1e-3) * 1.2)).min(1.0) * 0.5 + rel.min(1.0) * 0.5;
    let eq = exposure_quality(m);
    let eyes = face.and_then(|f| f.eyes_open).unwrap_or(1.0);
    let people = face.map(|f| 0.6 + 0.4 * (f.sharp / typical.max(1e-3)).min(1.0)).unwrap_or(0.7);
    100.0 * (0.45 * fq + 0.2 * eq + 0.2 * eyes + 0.15 * people)
}

/// Median focus of a set of photos (what "typical sharpness" means for this folder).
pub fn typical_focus<'a>(ms: impl Iterator<Item = &'a Metrics>) -> f32 {
    let mut foc: Vec<f32> = ms.map(focus).collect();
    foc.sort_by(|a, b| a.total_cmp(b));
    if foc.is_empty() { 0.0 } else { foc[foc.len() / 2] }
}

/// Assess every photo (display order). `style` blends in what was learned from your own picks.
pub fn assess(metrics: &[Option<Metrics>], times: &[Option<i64>], style: &Style) -> Vec<Option<Assessment>> {
    assess_with(metrics, times, &|_, m, rel, typical, formula| style.predict(&features(m, rel, typical)).map(|p| 0.5 * formula + 50.0 * p))
}

/// Like [`assess`], with `score(i, metrics, rel_focus, typical, formula)` giving the keeper score
/// when a learned model has one for photo `i` (the hard rules and their reasons stay as they are).
pub fn assess_with(
    metrics: &[Option<Metrics>],
    times: &[Option<i64>],
    score: &dyn Fn(usize, &Metrics, f32, f32, f32) -> Option<f32>,
) -> Vec<Option<Assessment>> {
    let hashes: Vec<Option<u64>> = metrics.iter().map(|m| m.as_ref().map(|m| m.dhash).filter(|h| *h != 0)).collect();
    let groups = similar_groups(times, &hashes, 1500);
    let typical = typical_focus(metrics.iter().flatten());
    let mut best_focus: HashMap<usize, f32> = HashMap::new();
    let mut size: HashMap<usize, usize> = HashMap::new();
    for (m, g) in metrics.iter().zip(&groups) {
        *size.entry(*g).or_insert(0) += 1;
        if let Some(m) = m {
            let e = best_focus.entry(*g).or_insert(0.0);
            *e = e.max(focus(m));
        }
    }
    let mut out: Vec<Option<Assessment>> = metrics
        .iter()
        .zip(&groups)
        .enumerate()
        .map(|(i, (m, g))| {
            let m = m.as_ref()?;
            let f = focus(m);
            let best = best_focus.get(g).copied().unwrap_or(0.0);
            let rel = if best > 0.0 { f / best } else { 1.0 };
            let gs = size[g];
            let mut a = Assessment { group: *g, group_size: gs, rel_focus: rel, ..Default::default() };
            let face = main_face(m);
            if gs > 1 && rel < 0.45 {
                a.blurry = true;
                a.reasons.push(format!("softer than the best frame of its group ({:.0}% of its detail)", rel * 100.0));
            } else if typical > 0.0 && f < 0.08 * typical && m.sharp_global < 0.1 * typical {
                a.blurry = true;
                a.reasons.push("much blurrier than the rest of this folder".into());
            }
            if let Some(fc) = face
                && fc.eyes_closed()
            {
                a.closed_eyes = true;
                a.reasons.push("eyes look closed".into());
            }
            if m.clip_hi > 0.25 {
                a.bad_exposure = true;
                a.reasons.push(format!("{:.0}% of the frame is blown out", m.clip_hi * 100.0));
            } else if m.clip_lo > 0.6 && m.median < 0.03 {
                a.bad_exposure = true;
                a.reasons.push("almost entirely black".into());
            }
            let formula = formula_score(m, rel, typical);
            let s = score(i, m, rel, typical, formula).unwrap_or(formula);
            a.score = s.round().clamp(0.0, 100.0) as u8;
            if a.closed_eyes {
                a.score = a.score.saturating_sub(15);
            }
            Some(a)
        })
        .collect();
    // best frame of each group
    let mut best: HashMap<usize, (usize, u8)> = HashMap::new();
    for (i, a) in out.iter().enumerate() {
        if let Some(a) = a {
            let e = best.entry(a.group).or_insert((i, a.score));
            if a.score > e.1 {
                *e = (i, a.score);
            }
        }
    }
    for (i, a) in out.iter_mut().enumerate() {
        if let Some(a) = a {
            a.best_in_group = best.get(&a.group).is_some_and(|b| b.0 == i);
            if a.duplicate() {
                a.reasons.push(format!("a weaker duplicate (group of {})", a.group_size));
            }
        }
    }
    out
}

/// What a smart cull run should do with each photo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Pick,
    Highlight,
    Reject,
    Leave,
}

/// Decide picks, highlights and rejects. `selectivity` 0 (keep a lot) .. 1 (keep very few);
/// `target` (if set) keeps about that many photos instead.
pub fn decide(assess: &[Option<Assessment>], selectivity: f32, target: Option<usize>) -> Vec<Decision> {
    let mut cand: Vec<(usize, u8)> = assess
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.as_ref().filter(|a| a.best_in_group && !a.reject()).map(|a| (i, a.score)))
        .collect();
    cand.sort_by(|a, b| b.1.cmp(&a.1));
    let keep_n = match target {
        Some(t) => t.min(cand.len()),
        None => {
            let min_score = 35.0 + 50.0 * selectivity.clamp(0.0, 1.0);
            cand.iter().filter(|c| c.1 as f32 >= min_score).count().max((cand.len() > 0) as usize)
        }
    };
    let mut out: Vec<Decision> = assess.iter().map(|a| if a.as_ref().is_some_and(|a| a.reject()) { Decision::Reject } else { Decision::Leave }).collect();
    let highlights = ((keep_n as f32 * 0.1).round() as usize).max((keep_n > 0) as usize);
    for (rank, (i, _)) in cand.iter().take(keep_n).enumerate() {
        out[*i] = if rank < highlights { Decision::Highlight } else { Decision::Pick };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker(blur: bool) -> image::RgbImage {
        let img = image::RgbImage::from_fn(256, 256, |x, y| {
            let v = if (x / 4 + y / 4) % 2 == 0 { 230 } else { 20 };
            image::Rgb([v, v, v])
        });
        if blur { image::imageops::blur(&img, 3.0) } else { img }
    }

    #[test]
    fn blur_lowers_sharpness() {
        let a = analyze(&checker(false));
        let b = analyze(&checker(true));
        assert!(a.sharp_peak > b.sharp_peak * 3.0, "{} vs {}", a.sharp_peak, b.sharp_peak);
    }

    #[test]
    fn burst_groups() {
        let t = [Some(0), Some(300), Some(5000), None, Some(5100)];
        assert_eq!(bursts(&t, 1000), vec![0, 0, 1, 2, 3]);
    }

    #[test]
    fn soft_burst_frame_is_suggested() {
        let sharp = analyze(&checker(false));
        let soft = analyze(&checker(true));
        let s = suggest(&[Some(sharp), Some(soft)], &[0, 0]);
        assert!(s[0].is_none());
        assert!(s[1].as_ref().unwrap().reject);
    }

    fn m(sharp: f32, hash: u64) -> Option<Metrics> {
        Some(Metrics { sharp_global: sharp, sharp_peak: sharp, clip_hi: 0.0, clip_lo: 0.0, median: 0.45, dhash: hash, faces: Vec::new() })
    }

    #[test]
    fn smart_cull_keeps_best_of_each_group() {
        // a burst of three (one soft), then a different scene
        let times = [Some(0), Some(300), Some(600), Some(120_000)];
        let ms = [m(10.0, 0xFF00), m(3.0, 0xFF01), m(9.0, 0xFF03), m(8.0, 0x00FF_00FF_1234)];
        let a = assess(&ms, &times, &Style::default());
        assert_eq!(a[0].as_ref().unwrap().group, a[2].as_ref().unwrap().group);
        assert_ne!(a[0].as_ref().unwrap().group, a[3].as_ref().unwrap().group);
        assert!(a[1].as_ref().unwrap().blurry);
        assert!(a[0].as_ref().unwrap().best_in_group && a[2].as_ref().unwrap().duplicate());
        let d = decide(&a, 0.0, None);
        assert_eq!(d[1], Decision::Reject);
        assert_eq!(d[2], Decision::Reject);
        assert!(matches!(d[0], Decision::Pick | Decision::Highlight));
        assert!(matches!(d[3], Decision::Pick | Decision::Highlight));
        assert_eq!(decide(&a, 0.0, Some(1)).iter().filter(|d| matches!(d, Decision::Pick | Decision::Highlight)).count(), 1);
    }

    #[test]
    fn look_alike_frames_group_without_times() {
        let g = similar_groups(&[None, None, None], &[Some(0b1111), Some(0b1110), Some(!0u64)], 1000);
        assert_eq!(g, vec![0, 0, 1]);
    }

    #[test]
    fn style_learns_a_preference() {
        let mut data = Vec::new();
        for i in 0..40 {
            let bright = (i % 2) as f32;
            let mut x = [0.5f32; 8];
            x[6] = bright;
            data.push((x, bright > 0.5));
        }
        let s = Style::train(&data).unwrap();
        let mut hi = [0.5f32; 8];
        hi[6] = 1.0;
        let mut lo = [0.5f32; 8];
        lo[6] = 0.0;
        assert!(s.predict(&hi).unwrap() > 0.7 && s.predict(&lo).unwrap() < 0.3);
    }
}
