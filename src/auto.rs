//! Auto edit.
//!
//! *Algorithmic*: measures the rendered photo (brightness, clipping, colour cast, contrast,
//! colourfulness) and solves for the sliders, re-rendering a small copy to check the result.
//!
//! *Guided*: a decision model (Jev) looks at the photo and says, per setting, whether to raise
//! it, lower it or leave it. The algorithms then work out how far to move it, so the amounts
//! always come from measurements of the image, never from the model.

use crate::edits::Edits;
use crate::imgbuf::RgbF;
use crate::pipeline::{self, AiMasks};

/// Size the auto edit works at: plenty for statistics, fast to render repeatedly.
pub const AUTO_EDGE: usize = 640;

#[derive(Clone, Copy, Debug, Default)]
pub struct Look {
    /// display-space luminance percentiles
    pub p01: f32,
    pub p05: f32,
    pub p50: f32,
    pub p95: f32,
    pub p995: f32,
    /// fraction of pixels at the top / bottom
    pub clip_hi: f32,
    pub clip_lo: f32,
    /// mean colour of mid-tone, low-saturation pixels relative to grey (r/g, b/g)
    pub cast_rb: (f32, f32),
    /// mean chroma (0..~0.5)
    pub chroma: f32,
}

fn luma(p: &[f32]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// Measure a rendered (display-encoded) image.
pub fn measure(img: &RgbF) -> Look {
    let n = img.w * img.h;
    if n == 0 {
        return Look::default();
    }
    let mut ys: Vec<f32> = img.data.chunks_exact(3).map(luma).collect();
    let mut hi = 0usize;
    let mut lo = 0usize;
    let (mut sr, mut sg, mut sb, mut cnt) = (0f64, 0f64, 0f64, 0usize);
    let mut chroma = 0f64;
    for p in img.data.chunks_exact(3) {
        let y = luma(p);
        let mx = p[0].max(p[1]).max(p[2]);
        let mn = p[0].min(p[1]).min(p[2]);
        if mx >= 0.995 {
            hi += 1;
        }
        if mx <= 0.01 {
            lo += 1;
        }
        chroma += (mx - mn) as f64;
        // grey-world on mid-tones that are not strongly coloured
        if (0.15..0.85).contains(&y) && (mx - mn) < 0.25 {
            sr += p[0] as f64;
            sg += p[1] as f64;
            sb += p[2] as f64;
            cnt += 1;
        }
    }
    ys.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f32| ys[((n - 1) as f32 * f) as usize];
    // brightness of the content: ignore large pure-black areas (night sky, studio backdrop)
    let first = ys.partition_point(|&y| y < 0.03);
    // (n - first > 0: a tiny all-black crop has no content pixels at all)
    let p50 = if n - first > 0 && n - first >= n / 5 { ys[first + (n - first) / 2] } else { q(0.5) };
    let cast_rb = if cnt > n / 50 && sg > 0.0 { ((sr / sg) as f32, (sb / sg) as f32) } else { (1.0, 1.0) };
    Look {
        p01: q(0.01),
        p05: q(0.05),
        p50,
        p95: q(0.95),
        p995: q(0.995),
        clip_hi: hi as f32 / n as f32,
        clip_lo: lo as f32 / n as f32,
        cast_rb,
        chroma: (chroma / n as f64) as f32,
    }
}

fn render_small(img: &RgbF, is_raw: bool, e: &Edits) -> RgbF {
    let geo = pipeline::apply_geometry(img, e);
    pipeline::render(&geo, is_raw, e, &AiMasks::default())
}

/// The settings auto edit touches; geometry, masks and detail are left as they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Knob {
    Exposure,
    Contrast,
    Highlights,
    Shadows,
    Whites,
    Blacks,
    Temperature,
    Tint,
    Vibrance,
    Clarity,
}

impl Knob {
    pub const ALL: [Knob; 10] = [
        Knob::Exposure,
        Knob::Contrast,
        Knob::Highlights,
        Knob::Shadows,
        Knob::Whites,
        Knob::Blacks,
        Knob::Temperature,
        Knob::Tint,
        Knob::Vibrance,
        Knob::Clarity,
    ];

    pub fn get(self, e: &mut Edits) -> &mut f32 {
        match self {
            Knob::Exposure => &mut e.exposure,
            Knob::Contrast => &mut e.contrast,
            Knob::Highlights => &mut e.highlights,
            Knob::Shadows => &mut e.shadows,
            Knob::Whites => &mut e.whites,
            Knob::Blacks => &mut e.blacks,
            Knob::Temperature => &mut e.temperature,
            Knob::Tint => &mut e.tint,
            Knob::Vibrance => &mut e.vibrance,
            Knob::Clarity => &mut e.clarity,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Knob::Exposure => "Exposure",
            Knob::Contrast => "Contrast",
            Knob::Highlights => "Highlights",
            Knob::Shadows => "Shadows",
            Knob::Whites => "Whites",
            Knob::Blacks => "Blacks",
            Knob::Temperature => "Temperature",
            Knob::Tint => "Tint",
            Knob::Vibrance => "Vibrance",
            Knob::Clarity => "Clarity",
        }
    }

    /// Slider range.
    pub fn range(self) -> (f32, f32) {
        match self {
            Knob::Exposure => (-5.0, 5.0),
            _ => (-100.0, 100.0),
        }
    }

    /// A sensible move when the model asks for a change the measurements do not call for.
    pub fn step(self) -> f32 {
        match self {
            Knob::Exposure => 0.4,
            Knob::Contrast => 15.0,
            Knob::Highlights => 30.0,
            Knob::Shadows => 25.0,
            Knob::Whites => 12.0,
            Knob::Blacks => 12.0,
            Knob::Temperature => 12.0,
            Knob::Tint => 8.0,
            Knob::Vibrance => 18.0,
            Knob::Clarity => 15.0,
        }
    }
}

/// Fully algorithmic auto edit: start from `base` (geometry, masks and detail kept) and solve the
/// tone and colour sliders from measurements of the rendered result.
pub fn algorithmic(img: &RgbF, is_raw: bool, base: &Edits) -> Edits {
    let small = img.downscaled(AUTO_EDGE);
    let mut e = base.clone();
    for k in Knob::ALL {
        *k.get(&mut e) = 0.0;
    }

    // 1. white balance: neutralise the mid-tone cast (searching the two sliders), keep 70 % of
    //    the correction so warm sunsets and cool blue hours keep some of their mood
    let look = measure(&render_small(&small, is_raw, &e));
    let (mut best, mut best_err) = ((0.0f32, 0.0f32), f32::MAX);
    let (r, b) = look.cast_rb;
    if (r - 1.0).abs() > 0.02 || (b - 1.0).abs() > 0.02 {
        // the gains are smooth, so predict the cast analytically instead of re-rendering
        for ti in -30..=30 {
            for mi in -20..=20 {
                let (t, m) = (ti as f32 * 3.0, mi as f32 * 3.0);
                let tt = t / 100.0;
                let mm = m / 100.0;
                let (gr, gg, gb) = ((0.28 * tt).exp(), (-0.22 * mm).exp(), (-0.28 * tt).exp());
                // display encoding roughly squares ratios down; use a 1/2.2 power
                let rr = r * (gr / gg).powf(1.0 / 2.2);
                let bb = b * (gb / gg).powf(1.0 / 2.2);
                let err = (rr - 1.0).powi(2) + (bb - 1.0).powi(2) + 1e-7 * (t * t + m * m);
                if err < best_err {
                    best_err = err;
                    best = (t, m);
                }
            }
        }
        e.temperature = (best.0 * 0.7).round();
        e.tint = (best.1 * 0.7).round();
    }

    // 2. exposure: bring the median to a mid-grey-ish target, iterating on real renders
    //    (the tone curve is not linear)
    let target = 0.42;
    for _ in 0..4 {
        let l = measure(&render_small(&small, is_raw, &e));
        if l.p50 <= 0.0 {
            e.exposure += 1.0;
            continue;
        }
        let d = (target / l.p50.max(0.01)).log2() * 1.6;
        if d.abs() < 0.05 {
            break;
        }
        e.exposure = (e.exposure + d.clamp(-1.5, 1.5)).clamp(-4.0, 4.0);
    }
    e.exposure = (e.exposure * 20.0).round() / 20.0;

    // 3. tone: pull back clipped highlights, open blocked shadows, then set the end points
    let l = measure(&render_small(&small, is_raw, &e));
    if l.clip_hi > 0.002 || l.p995 > 0.97 {
        e.highlights = -(25.0 + 700.0 * l.clip_hi).min(60.0).round();
    }
    if l.p05 < 0.06 {
        e.shadows = (20.0 + (0.06 - l.p05) * 500.0).min(60.0).round();
    }
    let l = measure(&render_small(&small, is_raw, &e));
    if l.p995 < 0.92 {
        e.whites = ((0.95 - l.p995) * 160.0).clamp(0.0, 40.0).round();
    }
    if l.p01 > 0.04 {
        e.blacks = -((l.p01 - 0.02) * 250.0).clamp(0.0, 35.0).round();
    }

    // 4. contrast and presence from the spread of tones and colour
    let l = measure(&render_small(&small, is_raw, &e));
    let spread = l.p95 - l.p05;
    if spread < 0.6 {
        e.contrast = ((0.6 - spread) * 60.0).clamp(0.0, 25.0).round();
    } else if spread > 0.9 {
        e.contrast = -((spread - 0.9) * 80.0).clamp(0.0, 15.0).round();
    }
    if l.chroma < 0.12 {
        e.vibrance = ((0.12 - l.chroma) * 250.0).clamp(0.0, 25.0).round();
    }
    e.clarity = if spread < 0.55 { 10.0 } else { 0.0 };
    e
}

/// Direction the model chose for one setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Up,
    Down,
    Keep,
}

/// Guided auto edit: `dirs[k]` (with the model's confidence) says which way each setting should
/// go; the measured, algorithmic value supplies the amount when it agrees, otherwise a standard
/// step in the model's direction is used, scaled by the model's confidence.
pub fn guided(img: &RgbF, is_raw: bool, base: &Edits, dirs: &[(Knob, Dir, f32)]) -> Edits {
    let algo = algorithmic(img, is_raw, base);
    let mut e = algo.clone();
    let mut algo_m = algo.clone();
    for &(k, d, conf) in dirs {
        let suggested = *k.get(&mut algo_m);
        let conf = conf.clamp(0.3, 1.0);
        let v = match d {
            Dir::Keep => 0.0,
            Dir::Up if suggested > 0.0 => suggested,
            Dir::Down if suggested < 0.0 => suggested,
            Dir::Up => k.step() * conf,
            Dir::Down => -k.step() * conf,
        };
        let (lo, hi) = k.range();
        *k.get(&mut e) = v.clamp(lo, hi);
    }
    e.exposure = (e.exposure * 20.0).round() / 20.0;
    for k in Knob::ALL {
        if k != Knob::Exposure {
            let v = k.get(&mut e);
            *v = v.round();
        }
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(gain: f32, cast: [f32; 3]) -> RgbF {
        let (w, h) = (96, 64);
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // a gradient with some texture: linear values spanning several stops
                let v = (0.02 + 0.6 * (x as f32 / w as f32).powf(2.0) + 0.05 * ((y / 4) % 2) as f32) * gain;
                data.extend_from_slice(&[v * cast[0], v * cast[1], v * cast[2]]);
            }
        }
        RgbF { w, h, data }
    }

    #[test]
    fn dark_photo_is_brightened_and_bright_one_darkened() {
        let dark = algorithmic(&scene(0.15, [1.0; 3]), false, &Edits::default());
        assert!(dark.exposure > 0.8, "{dark:?}");
        let bright = algorithmic(&scene(3.0, [1.0; 3]), false, &Edits::default());
        assert!(bright.exposure < -0.3 || bright.highlights < 0.0, "{bright:?}");
        // result lands near the target
        let out = render_small(&scene(0.15, [1.0; 3]), false, &dark);
        let m = measure(&out).p50;
        assert!((0.3..0.55).contains(&m), "median {m}");
    }

    #[test]
    fn colour_cast_is_reduced() {
        let warm = scene(1.0, [1.3, 1.0, 0.7]);
        let e = algorithmic(&warm, false, &Edits::default());
        assert!(e.temperature < -10.0, "{e:?}");
        let before = measure(&render_small(&warm, false, &Edits::default())).cast_rb;
        let after = measure(&render_small(&warm, false, &e)).cast_rb;
        assert!((after.0 - after.1).abs() < (before.0 - before.1).abs());
    }

    #[test]
    fn guided_follows_the_models_direction() {
        let img = scene(1.0, [1.0; 3]);
        let e = guided(&img, false, &Edits::default(), &[(Knob::Vibrance, Dir::Down, 1.0), (Knob::Exposure, Dir::Keep, 0.9), (Knob::Shadows, Dir::Up, 0.5)]);
        assert!(e.vibrance < 0.0 && e.exposure == 0.0 && e.shadows > 0.0, "{e:?}");
    }
}
