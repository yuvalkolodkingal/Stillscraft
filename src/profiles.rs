//! Personal style profiles: a small layer per profile, on top of the frozen fingerprint model, that
//! learns how you cull and edit from your own history (see `training.rs`).
//!
//! * Culling layer: fingerprint + today's measurements (focus relative to the burst, exposure,
//!   eyes, faces) → how likely you are to keep the photo. Trained on your picks and rejects, with
//!   the choices inside a burst counted double (the model must learn which frame you prefer).
//! * Editing layer: fingerprint + tone summary → the 10 main sliders as you would set them.
//!
//! Both train in a few seconds on the CPU. Before a profile is used, 1 in 5 photos (whole bursts
//! at a time) is held back and the layer is scored on them, so the app can say how close it gets.
//! Profiles are small JSON files in `~/.config/stillscraft/profiles/`, each with the fingerprint
//! model version it was trained for; when that changes, the profile is refitted from the history.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::brain::{Fp, Loaded, TONE};
use crate::training::{EditRecord, FlagRecord};

pub const KNOBS: usize = 10;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Norm {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl Norm {
    fn fit(rows: &[Vec<f32>]) -> Norm {
        let d = rows.first().map(|r| r.len()).unwrap_or(0);
        let n = rows.len().max(1) as f64;
        let mut mean = vec![0f64; d];
        for r in rows {
            for (m, v) in mean.iter_mut().zip(r) {
                *m += *v as f64 / n;
            }
        }
        let mut var = vec![0f64; d];
        for r in rows {
            for ((s, v), m) in var.iter_mut().zip(r).zip(&mean) {
                *s += (*v as f64 - m).powi(2) / n;
            }
        }
        Norm { mean: mean.iter().map(|m| *m as f32).collect(), std: var.iter().map(|v| (v.sqrt() as f32).max(1e-4)).collect() }
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        x.iter().zip(&self.mean).zip(&self.std).map(|((v, m), s)| (v - m) / s).collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

// ------------------------------------------------------------------ culling layer

/// Inputs of the culling layer: the fingerprint and the 8 hand-made features.
pub fn cull_input(fp: &[f32], feats: &[f32; 8]) -> Vec<f32> {
    let mut x = fp.to_vec();
    x.extend_from_slice(feats);
    x
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CullHead {
    pub norm: Norm,
    pub w: Vec<f32>,
    pub b: f32,
    pub lambda: f32,
}

impl CullHead {
    /// Probability (0..1) that you keep the photo.
    pub fn predict(&self, x: &[f32]) -> f32 {
        if x.len() != self.w.len() {
            return 0.5;
        }
        sigmoid(dot(&self.norm.apply(x), &self.w) + self.b)
    }
}

/// One training example: a photo, whether you kept it, and its burst (None = on its own).
#[derive(Clone, Debug)]
pub struct CullSample {
    pub x: Vec<f32>,
    pub keep: bool,
    pub group: Option<usize>,
    /// the hand-made score (for comparing against)
    pub formula: f32,
}

/// Logistic regression on `samples` plus pairwise terms for bursts where you kept some frames and
/// rejected others ("you kept A over B"), weighted double. L2 weight `lambda` on standardised inputs.
pub fn fit_cull(samples: &[&CullSample], lambda: f32) -> Option<CullHead> {
    let pos = samples.iter().filter(|s| s.keep).count();
    if samples.len() < 12 || pos == 0 || pos == samples.len() {
        return None;
    }
    let rows: Vec<Vec<f32>> = samples.iter().map(|s| s.x.clone()).collect();
    let norm = Norm::fit(&rows);
    let xs: Vec<Vec<f32>> = rows.iter().map(|r| norm.apply(r)).collect();
    let d = xs[0].len();
    // pairs inside bursts
    let mut by_group: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, s) in samples.iter().enumerate() {
        if let Some(g) = s.group {
            by_group.entry(g).or_default().push(i);
        }
    }
    let mut pairs: Vec<Vec<f32>> = Vec::new();
    for members in by_group.values() {
        for &a in members.iter().filter(|&&i| samples[i].keep) {
            for &b in members.iter().filter(|&&i| !samples[i].keep) {
                pairs.push(xs[a].iter().zip(&xs[b]).map(|(p, q)| p - q).collect());
            }
        }
    }
    // balance picks and rejects
    let (wp, wn) = (samples.len() as f32 / (2.0 * pos as f32), samples.len() as f32 / (2.0 * (samples.len() - pos) as f32));
    let n_total = samples.len() as f32 + 2.0 * pairs.len() as f32;
    let mut w = vec![0f32; d];
    let mut b = 0f32;
    let (mut mw, mut vw, mut mb, mut vb) = (vec![0f32; d], vec![0f32; d], 0f32, 0f32);
    let (lr, b1, b2) = (0.02f32, 0.9f32, 0.999f32);
    for t in 1..=500 {
        let mut gw: Vec<f32> = w.iter().map(|x| lambda * x).collect();
        let mut gb = 0f32;
        for (x, s) in xs.iter().zip(samples) {
            let p = sigmoid(dot(x, &w) + b);
            let e = (p - s.keep as u8 as f32) * if s.keep { wp } else { wn } / n_total;
            for (g, v) in gw.iter_mut().zip(x) {
                *g += e * v;
            }
            gb += e;
        }
        for x in &pairs {
            let p = sigmoid(dot(x, &w));
            let e = 2.0 * (p - 1.0) / n_total;
            for (g, v) in gw.iter_mut().zip(x) {
                *g += e * v;
            }
        }
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        for k in 0..d {
            mw[k] = b1 * mw[k] + (1.0 - b1) * gw[k];
            vw[k] = b2 * vw[k] + (1.0 - b2) * gw[k] * gw[k];
            w[k] -= lr * (mw[k] / c1) / ((vw[k] / c2).sqrt() + 1e-8);
        }
        mb = b1 * mb + (1.0 - b1) * gb;
        vb = b2 * vb + (1.0 - b2) * gb * gb;
        b -= lr * (mb / c1) / ((vb / c2).sqrt() + 1e-8);
    }
    Some(CullHead { norm, w, b, lambda })
}

/// Area under the ROC curve: how often a kept photo scores above a rejected one (0.5 = chance).
pub fn auc(scores: &[(f32, bool)]) -> f32 {
    let pos: Vec<f32> = scores.iter().filter(|s| s.1).map(|s| s.0).collect();
    let neg: Vec<f32> = scores.iter().filter(|s| !s.1).map(|s| s.0).collect();
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0f64;
    for p in &pos {
        for n in &neg {
            wins += if p > n { 1.0 } else if p == n { 0.5 } else { 0.0 };
        }
    }
    (wins / (pos.len() * neg.len()) as f64) as f32
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CullCheck {
    pub held_out: usize,
    /// share of held-back photos where the layer agrees with your pick or reject
    pub agree: f32,
    /// the same for the hand-made score (at its best threshold on the training photos)
    pub formula_agree: f32,
    pub auc: f32,
    pub formula_auc: f32,
    /// held-back bursts where you kept exactly one frame: how often the layer chose the same one
    pub burst_hits: usize,
    pub bursts: usize,
    pub formula_burst_hits: usize,
}

impl CullCheck {
    pub fn text(&self) -> String {
        let mut s = format!(
            "Agrees with your picks and rejects on {:.0} of 10 held-back photos (hand-made score: {:.0} of 10)",
            self.agree * 10.0,
            self.formula_agree * 10.0
        );
        if self.bursts > 0 {
            s += &format!("; chose your frame in {} of {} bursts (hand-made: {})", self.burst_hits, self.bursts, self.formula_burst_hits);
        }
        s
    }
}

fn held_out(key: usize) -> bool {
    // 1 in 5, decided by a hash (splitmix64) so it is the same on every run
    let mut z = (key as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) % 5 == 0
}

fn burst_agreement(test: &[&CullSample], score: &dyn Fn(&CullSample) -> f32) -> (usize, usize) {
    let mut by_group: HashMap<usize, Vec<&CullSample>> = HashMap::new();
    for s in test {
        if let Some(g) = s.group {
            by_group.entry(g).or_default().push(s);
        }
    }
    let (mut hits, mut n) = (0, 0);
    for members in by_group.values() {
        if members.len() < 2 || members.iter().filter(|s| s.keep).count() != 1 {
            continue;
        }
        n += 1;
        let best = members.iter().max_by(|a, b| score(a).total_cmp(&score(b))).unwrap();
        hits += best.keep as usize;
    }
    (hits, n)
}

/// Pick the L2 weight on held-back photos, report how well it does there, then fit on everything.
pub fn train_cull(samples: &[CullSample]) -> Option<(CullHead, CullCheck)> {
    let key = |i: usize, s: &CullSample| s.group.map(|g| g * 7919 + 13).unwrap_or(i * 104_729 + 1);
    let (train, test): (Vec<(usize, &CullSample)>, Vec<(usize, &CullSample)>) = samples.iter().enumerate().partition(|(i, s)| !held_out(key(*i, s)));
    let train: Vec<&CullSample> = train.into_iter().map(|x| x.1).collect();
    let test: Vec<&CullSample> = test.into_iter().map(|x| x.1).collect();
    let mut best: Option<(f32, CullHead)> = None;
    for lambda in [0.003f32, 0.01, 0.03, 0.1, 0.3] {
        let Some(h) = fit_cull(&train, lambda) else { continue };
        // held-back log loss
        let loss: f32 = test.iter().map(|s| {
            let p = h.predict(&s.x).clamp(1e-4, 1.0 - 1e-4);
            -if s.keep { p.ln() } else { (1.0 - p).ln() }
        }).sum::<f32>() / test.len().max(1) as f32;
        if best.as_ref().is_none_or(|b| loss < b.0) {
            best = Some((loss, h));
        }
    }
    let (_, h) = best?;
    // the hand-made score's best threshold on the training photos
    let mut thr_best = (50.0, 0usize);
    for t in (20..=90).step_by(2) {
        let ok = train.iter().filter(|s| (s.formula >= t as f32) == s.keep).count();
        if ok > thr_best.1 {
            thr_best = (t as f32, ok);
        }
    }
    let n = test.len().max(1) as f32;
    let (bh, bn) = burst_agreement(&test, &|s| h.predict(&s.x));
    let (fbh, _) = burst_agreement(&test, &|s| s.formula);
    let check = CullCheck {
        held_out: test.len(),
        agree: test.iter().filter(|s| (h.predict(&s.x) >= 0.5) == s.keep).count() as f32 / n,
        formula_agree: test.iter().filter(|s| (s.formula >= thr_best.0) == s.keep).count() as f32 / n,
        auc: auc(&test.iter().map(|s| (h.predict(&s.x), s.keep)).collect::<Vec<_>>()),
        formula_auc: auc(&test.iter().map(|s| (s.formula, s.keep)).collect::<Vec<_>>()),
        burst_hits: bh,
        bursts: bn,
        formula_burst_hits: fbh,
    };
    let all: Vec<&CullSample> = samples.iter().collect();
    let full = fit_cull(&all, h.lambda)?;
    Some((full, check))
}

// ------------------------------------------------------------------ editing layer

pub fn edit_input(fp: &[f32], tone: &[f32; TONE]) -> Vec<f32> {
    let mut x = fp.to_vec();
    x.extend_from_slice(tone);
    x
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EditHead {
    pub norm: Norm,
    /// one weight vector and intercept per slider (on the scaled slider: exposure ×20)
    pub w: Vec<Vec<f32>>,
    pub b: Vec<f32>,
    pub lambda: f32,
    /// it predicts your corrections to an auto edit (added to it), not the values
    #[serde(default)]
    pub residual: bool,
    /// which auto edit the corrections are to: "pro" (Pro edit's guess) or the algorithmic one
    #[serde(default)]
    pub on: String,
}

impl EditHead {
    /// Your sliders for a photo; `algo` is the algorithmic auto edit and `pro` Pro edit's guess
    /// (the one the layer corrects is needed when `residual`).
    pub fn predict_for(&self, x: &[f32], algo: &crate::training::Sliders, pro: Option<&crate::training::Sliders>) -> Option<crate::training::Sliders> {
        let mut p = self.raw(x)?;
        if self.residual {
            let base = if self.on == "pro" { pro? } else { algo };
            for k in 0..KNOBS {
                p.0[k] += base.0[k];
            }
        }
        for (i, knob) in crate::auto::Knob::ALL.iter().enumerate() {
            let (lo, hi) = knob.range();
            p.0[i] = p.0[i].clamp(lo, hi);
        }
        Some(p)
    }

    /// The layer's own output (values, or corrections when `residual`).
    fn raw(&self, x: &[f32]) -> Option<crate::training::Sliders> {
        if self.w.len() != KNOBS || x.len() != self.norm.mean.len() {
            return None;
        }
        let z = self.norm.apply(x);
        let mut s = [0f32; KNOBS];
        for k in 0..KNOBS {
            s[k] = dot(&z, &self.w[k]) + self.b[k];
        }
        s[0] /= 20.0;
        Some(crate::training::Sliders(s))
    }

    pub fn predict(&self, x: &[f32]) -> Option<crate::training::Sliders> {
        if self.w.len() != KNOBS || x.len() != self.norm.mean.len() {
            return None;
        }
        let z = self.norm.apply(x);
        let mut s = [0f32; KNOBS];
        for k in 0..KNOBS {
            s[k] = dot(&z, &self.w[k]) + self.b[k];
        }
        s[0] /= 20.0;
        let mut out = crate::training::Sliders(s);
        for (i, knob) in crate::auto::Knob::ALL.iter().enumerate() {
            let (lo, hi) = knob.range();
            out.0[i] = out.0[i].clamp(lo, hi);
        }
        Some(out)
    }
}

#[derive(Clone, Debug)]
pub struct EditSample {
    pub x: Vec<f32>,
    /// sliders on the common scale (exposure ×20)
    pub y: [f32; KNOBS],
    pub known: [bool; KNOBS],
    pub weight: f32,
    /// the algorithmic auto edit of the photo, same scale (when it could be worked out)
    pub base: Option<[f32; KNOBS]>,
    /// Pro edit's guess for the photo, same scale (when the edit models are installed)
    pub pro: Option<[f32; KNOBS]>,
}

impl EditSample {
    fn base_for(&self, on: &str) -> Option<[f32; KNOBS]> {
        if on == "pro" { self.pro } else { self.base }
    }
}

/// Solve `a x = b` for a symmetric positive definite `a` (n×n, row-major) by Cholesky.
fn cholesky_solve(a: &mut [f64], n: usize, b: &mut [f64]) -> bool {
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= a[j * n + k] * a[j * n + k];
        }
        if s <= 0.0 {
            return false;
        }
        let d = s.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    true
}

/// Weighted ridge regression per slider, in its dual form (few photos, many inputs).
pub fn fit_edit(samples: &[&EditSample], lambda: f32) -> Option<EditHead> {
    if samples.len() < 8 {
        return None;
    }
    let rows: Vec<Vec<f32>> = samples.iter().map(|s| s.x.clone()).collect();
    let norm = Norm::fit(&rows);
    let xs: Vec<Vec<f32>> = rows.iter().map(|r| norm.apply(r)).collect();
    let d = xs[0].len();
    let mut w = Vec::with_capacity(KNOBS);
    let mut b = Vec::with_capacity(KNOBS);
    for k in 0..KNOBS {
        let idx: Vec<usize> = (0..samples.len()).filter(|&i| samples[i].known[k]).collect();
        if idx.len() < 4 {
            w.push(vec![0f32; d]);
            b.push(0.0);
            continue;
        }
        let wsum: f64 = idx.iter().map(|&i| samples[i].weight as f64).sum();
        let mean: f64 = idx.iter().map(|&i| samples[i].weight as f64 * samples[i].y[k] as f64).sum::<f64>() / wsum;
        let n = idx.len();
        // rows scaled by sqrt(weight): K = X Xᵀ + λ I, α = K⁻¹ y, w = Xᵀ α
        let sw: Vec<f64> = idx.iter().map(|&i| (samples[i].weight as f64).sqrt()).collect();
        let mut kmat = vec![0f64; n * n];
        for a in 0..n {
            for c in a..n {
                let v = xs[idx[a]].iter().zip(&xs[idx[c]]).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>() * sw[a] * sw[c];
                kmat[a * n + c] = v;
                kmat[c * n + a] = v;
            }
            kmat[a * n + a] += lambda as f64;
        }
        let mut alpha: Vec<f64> = idx.iter().zip(&sw).map(|(&i, s)| (samples[i].y[k] as f64 - mean) * s).collect();
        if !cholesky_solve(&mut kmat, n, &mut alpha) {
            return None;
        }
        let mut wk = vec![0f64; d];
        for (a, &i) in idx.iter().enumerate() {
            let c = alpha[a] * sw[a];
            for (wv, xv) in wk.iter_mut().zip(&xs[i]) {
                *wv += c * *xv as f64;
            }
        }
        w.push(wk.iter().map(|v| *v as f32).collect());
        b.push(mean as f32);
    }
    Some(EditHead { norm, w, b, lambda, residual: false, on: String::new() })
}

/// "Within a small step": 0.25 EV of exposure, 8 of temperature or tint, 10 of the others.
pub fn small_step(k: usize) -> f32 {
    match k {
        0 => 0.25 * 20.0,
        6 | 7 => 8.0,
        _ => 10.0,
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EditCheck {
    pub held_out: usize,
    /// average share of the 10 sliders within a small step of your value, on held-back photos
    pub within: f32,
    /// the same when always guessing your average edit
    pub average_within: f32,
    /// mean absolute error per slider (natural units)
    pub mae: Vec<f32>,
    pub average_mae: Vec<f32>,
    /// the same for the plain algorithmic auto edit, when it was worked out for these photos
    #[serde(default)]
    pub algo_within: Option<f32>,
    #[serde(default)]
    pub residual: bool,
    /// the same for Pro edit's guess
    #[serde(default)]
    pub pro_within: Option<f32>,
    #[serde(default)]
    pub on: String,
}

impl EditCheck {
    pub fn text(&self) -> String {
        format!(
            "Matches your edits within a small step on {:.1} of 10 sliders on held-back photos (your average edit: {:.1}{})",
            self.within * 10.0,
            self.average_within * 10.0,
            self.algo_within.map(|a| format!(", plain Auto: {:.1}", a * 10.0)).unwrap_or_default()
                + &self.pro_within.map(|a| format!(", Pro edit: {:.1}", a * 10.0)).unwrap_or_default()
        )
    }
}

pub fn train_edit(samples: &[EditSample]) -> Option<(EditHead, EditCheck)> {
    let (train, test): (Vec<(usize, &EditSample)>, Vec<(usize, &EditSample)>) = samples.iter().enumerate().partition(|(i, _)| !held_out(i * 104_729 + 1));
    let train: Vec<&EditSample> = train.into_iter().map(|x| x.1).collect();
    let test: Vec<&EditSample> = test.into_iter().map(|x| x.1).collect();
    let d = samples.first()?.x.len() as f32;
    // held-back error of a predictor of the final values (absolute, natural units)
    let eval = |pred: &dyn Fn(&EditSample) -> Option<[f32; KNOBS]>| -> (f32, Vec<f32>) {
        let mut hits = 0f32;
        let mut cnt = 0f32;
        let mut mae = vec![0f32; KNOBS];
        let mut mn = vec![0f32; KNOBS];
        for s in &test {
            let Some(p) = pred(s) else { continue };
            for k in 0..KNOBS {
                if !s.known[k] {
                    continue;
                }
                let e = (p[k] - s.y[k]).abs();
                hits += (e <= small_step(k)) as u8 as f32;
                cnt += 1.0;
                mae[k] += e / if k == 0 { 20.0 } else { 1.0 };
                mn[k] += 1.0;
            }
        }
        (hits / cnt.max(1.0), mae.iter().zip(&mn).map(|(a, n)| a / n.max(1.0)).collect())
    };
    let score_of = |mae: &[f32]| -mae.iter().enumerate().map(|(k, e)| e / small_step(k) * if k == 0 { 20.0 } else { 1.0 }).sum::<f32>();
    let head_pred = |h: &EditHead, s: &EditSample| -> Option<[f32; KNOBS]> {
        let z = h.norm.apply(&s.x);
        let mut p = [0f32; KNOBS];
        for k in 0..KNOBS {
            p[k] = dot(&z, &h.w[k]) + h.b[k] + if h.residual { s.base_for(&h.on)?[k] } else { 0.0 };
        }
        Some(p)
    };
    let with_base = samples.iter().filter(|s| s.base.is_some()).count();
    let with_pro = samples.iter().filter(|s| s.pro.is_some()).count();
    let mut modes: Vec<(bool, &str)> = vec![(false, "")];
    if with_base * 5 >= samples.len() * 4 {
        modes.push((true, "algorithmic"));
    }
    if with_pro * 5 >= samples.len() * 4 {
        modes.push((true, "pro"));
    }
    let mut best: Option<(f32, EditHead, f32, Vec<f32>)> = None;
    for &(residual, on) in &modes {
        // residual: learn final - auto edit on the photos where that edit is known
        let rows: Vec<EditSample> = train
            .iter()
            .filter(|s| !residual || s.base_for(on).is_some())
            .map(|s| {
                let mut t = (*s).clone();
                if residual {
                    let b = s.base_for(on).unwrap();
                    for k in 0..KNOBS {
                        t.y[k] -= b[k];
                    }
                }
                t
            })
            .collect();
        let refs: Vec<&EditSample> = rows.iter().collect();
        for f in [0.03f32, 0.1, 0.3, 1.0, 3.0, 10.0] {
            let Some(mut h) = fit_edit(&refs, f * d) else { continue };
            h.residual = residual;
            h.on = on.to_string();
            let (within, mae) = eval(&|s| head_pred(&h, s));
            let score = score_of(&mae);
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, h, within, mae));
            }
        }
    }
    let (_, h, within, mae) = best?;
    // baselines: always your average edit; the plain algorithmic auto edit
    let mut avg = [0f32; KNOBS];
    let mut n = [0f32; KNOBS];
    for s in &train {
        for k in 0..KNOBS {
            if s.known[k] {
                avg[k] += s.y[k];
                n[k] += 1.0;
            }
        }
    }
    for k in 0..KNOBS {
        avg[k] /= n[k].max(1.0);
    }
    let (aw, amae) = eval(&|_| Some(avg));
    let algo_within = (with_base > 0).then(|| eval(&|s| s.base).0);
    let pro_within = (with_pro > 0).then(|| eval(&|s| s.pro).0);
    let check = EditCheck { held_out: test.len(), within, average_within: aw, mae, average_mae: amae, algo_within, residual: h.residual, pro_within, on: h.on.clone() };
    let rows: Vec<EditSample> = samples
        .iter()
        .filter(|s| !h.residual || s.base_for(&h.on).is_some())
        .map(|s| {
            let mut t = s.clone();
            if h.residual {
                for k in 0..KNOBS {
                    t.y[k] -= s.base_for(&h.on).unwrap()[k];
                }
            }
            t
        })
        .collect();
    let all: Vec<&EditSample> = rows.iter().collect();
    let mut full = fit_edit(&all, h.lambda)?;
    full.residual = h.residual;
    full.on = h.on.clone();
    Some((full, check))
}

// ------------------------------------------------------------------ profiles

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    /// fingerprint model the layers were trained for
    pub base_model: String,
    pub created: String,
    /// 0..1: blend of your style with the baseline (hand-made cull score, algorithmic auto edit)
    pub strength: f32,
    /// only photos under these folders train it (empty = your whole history)
    #[serde(default)]
    pub folders: Vec<PathBuf>,
    pub cull_samples: usize,
    pub edit_samples: usize,
    pub cull: Option<CullHead>,
    pub cull_check: Option<CullCheck>,
    pub edit: Option<EditHead>,
    pub edit_check: Option<EditCheck>,
}

pub fn dir() -> PathBuf {
    if let Some(d) = std::env::var_os("STILLSCRAFT_PROFILES_DIR") {
        return PathBuf::from(d);
    }
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("profiles")
}

fn slug(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    let s = s.trim_matches('-').to_string();
    if s.is_empty() { "profile".into() } else { s }
}

impl Profile {
    pub fn path(&self) -> PathBuf {
        dir().join(format!("{}.json", slug(&self.name)))
    }
    pub fn save(&self) -> anyhow::Result<()> {
        std::fs::create_dir_all(dir())?;
        self.save_to(&self.path())
    }
    pub fn save_to(&self, p: &Path) -> anyhow::Result<()> {
        let tmp = p.with_extension("json.part");
        std::fs::write(&tmp, serde_json::to_string(self)?)?;
        std::fs::rename(tmp, p)?;
        Ok(())
    }
    pub fn load_from(p: &Path) -> anyhow::Result<Profile> {
        Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?)
    }
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.cull.is_some() {
            parts.push(format!("culling from {} flags", self.cull_samples));
        }
        if self.edit.is_some() {
            parts.push(format!("editing from {} photos", self.edit_samples));
        }
        if parts.is_empty() { "not trained yet".into() } else { parts.join(", ") }
    }
}

pub fn list() -> Vec<Profile> {
    let mut v: Vec<Profile> = std::fs::read_dir(dir())
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| Profile::load_from(&e.path()).ok())
        .collect();
    v.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    v
}

/// The camera JPEG of a RAW+JPEG pair when there is one (what culling and fingerprints look at).
pub fn preview_for(photo: &Path) -> PathBuf {
    if crate::formats::kind_of(photo) == Some(crate::formats::Kind::Raw)
        && let (Some(dir), Some(stem)) = (photo.parent(), photo.file_stem())
    {
        for ext in ["JPG", "jpg", "jpeg", "JPEG"] {
            let p = dir.join(format!("{}.{ext}", stem.to_string_lossy()));
            if p.exists() {
                return p;
            }
        }
    }
    photo.to_path_buf()
}

/// Progress of a training run, shown in the panel.
pub type Progress = std::sync::Arc<std::sync::Mutex<String>>;

fn say(p: &Progress, s: String) {
    *p.lock().unwrap_or_else(|e| e.into_inner()) = s;
}

fn under(folders: &[PathBuf], p: &Path) -> bool {
    folders.is_empty() || folders.iter().any(|f| p.starts_with(f))
}

/// Fingerprints for many files at once, on all cores. Files that cannot be read are left out.
fn fingerprints(l: &Loaded, files: &[PathBuf], with_metrics: bool, progress: &Progress, what: &str) -> HashMap<PathBuf, Fp> {
    use rayon::prelude::*;
    let done = std::sync::atomic::AtomicUsize::new(0);
    let n = files.len();
    files
        .par_iter()
        .filter_map(|f| {
            let r = crate::brain::fingerprint_file(l, f, with_metrics).ok().map(|fp| (f.clone(), fp));
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if k % 20 == 0 || k == n {
                say(progress, format!("{what}: looking at photos {k} of {n}…"));
            }
            r
        })
        .collect()
}

/// Culling examples from your flag history: each photo's fingerprint and features, its burst.
pub fn cull_samples(l: &Loaded, flags: &[FlagRecord], folders: &[PathBuf], progress: &Progress) -> Vec<CullSample> {
    let recs: Vec<&FlagRecord> = flags
        .iter()
        .filter(|r| under(folders, &r.photo) && r.photo.exists())
        .filter(|r| r.flag != "none" || r.rating >= 4)
        .collect();
    // every frame of each burst is measured, labelled or not: focus is judged relative to the best one
    let mut files: Vec<PathBuf> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for r in &recs {
        for p in std::iter::once(&r.photo).chain(r.group.iter()) {
            if seen.insert(p.clone()) && p.exists() {
                files.push(preview_for(p));
            }
        }
    }
    let fps = fingerprints(l, &files, true, progress, "Culling");
    let typical = crate::cull::typical_focus(fps.values().filter_map(|f| f.metrics.as_ref()));
    let mut group_ids: HashMap<Vec<PathBuf>, usize> = HashMap::new();
    let mut out = Vec::new();
    for r in recs {
        let Some(fp) = fps.get(&preview_for(&r.photo)) else { continue };
        let Some(m) = &fp.metrics else { continue };
        let best = r.group.iter().filter_map(|g| fps.get(&preview_for(g))?.metrics.as_ref().map(crate::cull::focus)).fold(crate::cull::focus(m), f32::max);
        let rel = if best > 0.0 { crate::cull::focus(m) / best } else { 1.0 };
        let feats = crate::cull::features(m, rel, typical);
        let group = (r.group.len() > 1).then(|| {
            let n = group_ids.len();
            *group_ids.entry(r.group.clone()).or_insert(n)
        });
        out.push(CullSample { x: cull_input(&fp.v, &feats), keep: r.flag == "pick" || (r.flag == "none" && r.rating >= 4), group, formula: crate::cull::formula_score(m, rel, typical) });
    }
    out
}

pub fn edit_samples(l: &Loaded, edits: &[EditRecord], folders: &[PathBuf], progress: &Progress) -> Vec<EditSample> {
    let recs: Vec<&EditRecord> = edits.iter().filter(|r| under(folders, &r.photo) && r.preview.exists()).collect();
    let files: Vec<PathBuf> = recs.iter().map(|r| r.preview.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let fps = fingerprints(l, &files, false, progress, "Editing");
    let pairs: Vec<(PathBuf, PathBuf)> = recs.iter().map(|r| (r.photo.clone(), r.preview.clone())).collect();
    let bases = algorithmic_bases(&pairs, progress);
    recs.iter()
        .filter_map(|r| {
            let fp = fps.get(&r.preview)?;
            let base = bases.get(&r.photo).map(|s| s.0.scaled());
            let pro = bases.get(&r.photo).and_then(|s| s.1).map(|s| s.scaled());
            Some(EditSample { x: edit_input(&fp.v, &fp.tone), y: r.final_.scaled(), known: r.known(), weight: r.weight(), base, pro })
        })
        .collect()
}

/// The algorithmic auto edit of a photo (what the Auto button sets), cached per file.
pub fn algorithmic_cached(photo: &Path) -> anyhow::Result<crate::training::Sliders> {
    let mut h = blake3::Hasher::new();
    h.update(photo.to_string_lossy().as_bytes());
    if let Ok(m) = std::fs::metadata(photo) {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        h.update(&t.to_le_bytes());
        h.update(&m.len().to_le_bytes());
    }
    h.update(b"algorithmic-1");
    let dir = dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("auto-edits");
    let file = dir.join(format!("{}.json", &h.finalize().to_hex()[..24]));
    if let Some(s) = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str(&t).ok()) {
        return Ok(s);
    }
    // (callers limit how many run at once: a full RAW decode takes about 0.5 GB)
    let (small, is_raw) = {
        let (lin, is_raw) = crate::formats::load_linear(photo)?;
        (lin.downscaled(crate::auto::AUTO_EDGE * 2), is_raw)
    };
    let s = crate::training::Sliders::of(&crate::auto::algorithmic(&small, is_raw, &crate::edits::Edits::default()));
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(&file, serde_json::to_string(&s)?);
    Ok(s)
}

/// Pro edit's guess for a photo (no search: the guesser and the white balance network), cached per
/// file and per version of the edit models. None when they are not installed.
pub fn pro_cached(photo: &Path, preview: &Path) -> Option<crate::training::Sliders> {
    let models = crate::brain::models_dir();
    let g = models.join("edit-guesser.json");
    if !g.exists() {
        return None;
    }
    let mut h = blake3::Hasher::new();
    h.update(photo.to_string_lossy().as_bytes());
    for f in [photo.to_path_buf(), g, models.join("edit-wb.json")] {
        if let Ok(m) = std::fs::metadata(&f) {
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
            h.update(&t.to_le_bytes());
            h.update(&m.len().to_le_bytes());
        }
    }
    h.update(b"pro-1");
    let dir = dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("auto-edits");
    let file = dir.join(format!("{}.json", &h.finalize().to_hex()[..24]));
    if let Some(s) = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str(&t).ok()) {
        return Some(s);
    }
    let (lin, is_raw) = crate::formats::load_linear(photo).ok()?;
    let small = lin.downscaled(crate::auto::AUTO_EDGE * 2);
    drop(lin);
    let (e, note) = crate::editmodel::auto_edit(&small, is_raw, &crate::edits::Edits::default(), preview, None, false).ok()?;
    if !note.contains("guesser") {
        return None;
    }
    let s = crate::training::Sliders::of(&e);
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(&file, serde_json::to_string(&s).ok()?);
    Some(s)
}

/// The algorithmic auto edit and Pro edit's guess of each photo (photo, preview).
fn algorithmic_bases(photos: &[(PathBuf, PathBuf)], progress: &Progress) -> HashMap<PathBuf, (crate::training::Sliders, Option<crate::training::Sliders>)> {
    use rayon::prelude::*;
    let done = std::sync::atomic::AtomicUsize::new(0);
    let n = photos.len();
    // a pool of its own, as wide as the decode slots: waiting for a slot from inside the shared
    // pool deadlocked once every worker waited while the decodes needed workers to finish
    let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(crate::formats::decode_slots().max(2)).build() else { return HashMap::new() };
    pool.install(|| photos
        .par_iter()
        .filter_map(|p| {
            let (p, pv) = p;
            let r = std::panic::catch_unwind(|| algorithmic_cached(p)).ok()?.ok().map(|s| (p.clone(), (s, std::panic::catch_unwind(|| pro_cached(p, pv)).ok().flatten())));
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if k % 20 == 0 || k == n {
                say(progress, format!("Editing: working out the plain Auto and Pro edits, {k} of {n}…"));
            }
            r
        })
        .collect())
}

/// Train (or refit) a profile's layers from the history. Returns the profile with what was learned.
pub fn train(mut p: Profile, l: &Loaded, progress: &Progress) -> anyhow::Result<Profile> {
    let flags = crate::training::load_flags();
    let edits = crate::training::load_edits();
    let cs = cull_samples(l, &flags, &p.folders, progress);
    say(progress, format!("Learning how you cull from {} photos…", cs.len()));
    match train_cull(&cs) {
        Some((h, c)) => {
            p.cull = Some(h);
            p.cull_check = Some(c);
            p.cull_samples = cs.len();
        }
        None => {
            p.cull = None;
            p.cull_check = None;
            p.cull_samples = cs.len();
        }
    }
    let es = edit_samples(l, &edits, &p.folders, progress);
    say(progress, format!("Learning how you edit from {} photos…", es.len()));
    match (es.len() >= 20).then(|| train_edit(&es)).flatten() {
        Some((h, c)) => {
            p.edit = Some(h);
            p.edit_check = Some(c);
        }
        None => {
            p.edit = None;
            p.edit_check = None;
        }
    }
    p.edit_samples = es.len();
    p.base_model = l.manifest.version.clone();
    p.created = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
    Ok(p)
}

pub fn new_profile(name: &str) -> Profile {
    Profile {
        name: name.to_string(),
        base_model: String::new(),
        created: String::new(),
        strength: 0.7,
        folders: Vec::new(),
        cull_samples: 0,
        edit_samples: 0,
        cull: None,
        cull_check: None,
        edit: None,
        edit_check: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a tiny deterministic random source
    fn rnd(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed % 10_000) as f32 / 10_000.0
    }

    #[test]
    fn cull_layer_learns_a_hidden_preference_and_burst_choice() {
        let mut s = 42u64;
        let mut samples = Vec::new();
        for i in 0..240 {
            let mut x: Vec<f32> = (0..40).map(|_| rnd(&mut s) - 0.5).collect();
            x.extend([0.5f32; 8]);
            // you keep photos whose 3rd fingerprint number is high
            let keep = x[2] + 0.1 * (rnd(&mut s) - 0.5) > 0.0;
            samples.push(CullSample { x, keep, group: Some(i / 3), formula: 50.0 + 20.0 * (rnd(&mut s) - 0.5) });
        }
        let (h, c) = train_cull(&samples).unwrap();
        assert!(c.auc > 0.9 && c.agree > 0.8, "{c:?}");
        assert!(c.formula_auc < 0.7, "{c:?}");
        let mut a = vec![0f32; 48];
        a[2] = 0.4;
        let mut b = a.clone();
        b[2] = -0.4;
        assert!(h.predict(&a) > 0.7 && h.predict(&b) < 0.3);
    }

    #[test]
    fn edit_layer_learns_a_habit() {
        let mut s = 7u64;
        let mut samples = Vec::new();
        for _ in 0..150 {
            let x: Vec<f32> = (0..60).map(|_| rnd(&mut s) - 0.5).collect();
            let mut y = [0f32; KNOBS];
            // brighter when x0 is low, always a bit warmer, shadows follow x1
            y[0] = (-x[0] * 2.0 + 0.3) * 20.0;
            y[6] = 12.0;
            y[3] = 40.0 * x[1] + 15.0;
            let mut known = [true; KNOBS];
            known[7] = false;
            samples.push(EditSample { x, y, known, weight: 1.0, base: None, pro: None });
        }
        let (h, c) = train_edit(&samples).unwrap();
        assert!(c.within > 0.9 && c.within >= c.average_within, "{c:?}");
        let mut x = vec![0f32; 60];
        x[0] = -0.4;
        let p = h.predict(&x).unwrap();
        assert!((p.0[0] - 1.1).abs() < 0.2 && (p.0[6] - 12.0).abs() < 2.0, "{p:?}");
    }

    #[test]
    fn cholesky_solves() {
        let mut a = vec![4.0, 2.0, 2.0, 3.0];
        let mut b = vec![2.0, 1.0];
        assert!(cholesky_solve(&mut a, 2, &mut b));
        assert!((b[0] - 0.5).abs() < 1e-9 && b[1].abs() < 1e-9);
    }
}
