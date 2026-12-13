//! Culling helpers: per-image sharpness and exposure metrics, burst grouping, and suggestions.
//!
//! Like photo-studio, suggestions are explainable and never applied silently: the UI shows the
//! reason and only flags images the user has not flagged by hand (`flag_source = cull`).

use serde::{Deserialize, Serialize};

use crate::imgbuf::luma;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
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
            let m = (*m)?;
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
}
