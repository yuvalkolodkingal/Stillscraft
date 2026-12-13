//! Automatic masks: subject (U2-Net, a salient-object network, run on the CPU with tract) and sky
//! (colour, brightness, texture and a flood fill from the top edge). Both are refined against the
//! image with a guided filter so edges follow hair and branches instead of the network's 320 px
//! grid.
//!
//! The U2-Net-p weights (Apache-2.0, Qin et al. 2020) are compiled into the binary, so subject
//! detection works offline and needs no download. When the network cannot run, a classical
//! fallback (in-focus detail weighted towards the centre) keeps the tool working.

use std::sync::OnceLock;

use rayon::prelude::*;
use tract_onnx::prelude::*;

use crate::imgbuf::{Plane, RgbF, box_blur, gaussian_blur, guided, linear_to_srgb, luma};

const MODEL: &[u8] = include_bytes!("../models/u2netp.onnx");
const SIDE: usize = 320;

type Model = std::sync::Arc<TypedRunnableModel>;

fn model() -> Result<&'static Model, String> {
    static M: OnceLock<Result<Model, String>> = OnceLock::new();
    M.get_or_init(|| {
        let build = || -> TractResult<Model> {
            let m = tract_onnx::onnx()
                .model_for_read(&mut std::io::Cursor::new(MODEL))?
                .with_input_fact(0, f32::fact([1, 3, SIDE, SIDE]).into())?
                .into_optimized()?;
            m.into_runnable()
        };
        build().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// Display-encoded copy (what the networks and heuristics expect).
fn display(img: &RgbF) -> RgbF {
    RgbF {
        w: img.w,
        h: img.h,
        data: img.data.par_iter().map(|v| linear_to_srgb(v.clamp(0.0, 1.0))).collect(),
    }
}

fn lightness(d: &RgbF) -> Plane {
    let mut p = Plane::new(d.w, d.h, 0.0);
    p.data.par_iter_mut().zip(d.data.par_chunks(3)).for_each(|(o, c)| *o = luma(c[0], c[1], c[2]));
    p
}

/// Refine a coarse mask at the image's resolution, guided by its lightness.
fn refine(coarse: &Plane, guide: &Plane) -> Plane {
    let up = coarse.resized(guide.w, guide.h);
    let r = ((guide.w.max(guide.h) as f32 / 2000.0) * 10.0).round().max(2.0) as usize;
    let mut out = guided(guide, &up, r, 1e-3);
    out.data.par_iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    out
}

/// Salient-subject probability per pixel, at the size of `img` (scene-linear input).
pub fn subject_mask(img: &RgbF) -> Plane {
    let d = display(img);
    let guide = lightness(&d);
    match run_u2net(&d) {
        Ok(coarse) => refine(&coarse, &guide),
        Err(e) => {
            log::warn!("subject network unavailable, using the classical fallback: {e}");
            refine(&subject_fallback(&d), &guide)
        }
    }
}

fn run_u2net(d: &RgbF) -> Result<Plane, String> {
    let m = model()?;
    let small = d.resized_area(SIDE, SIDE);
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let input: Tensor = tract_ndarray::Array4::from_shape_fn((1, 3, SIDE, SIDE), |(_, c, y, x)| {
        (small.data[(y * SIDE + x) * 3 + c] - MEAN[c]) / STD[c]
    })
    .into();
    let out = m.run(tvec!(input.into())).map_err(|e| format!("{e:#}"))?;
    let t = out[0].to_plain_array_view::<f32>().map_err(|e| format!("{e:#}"))?;
    let vals: Vec<f32> = t.iter().copied().collect();
    if vals.len() != SIDE * SIDE {
        return Err(format!("unexpected output size {}", vals.len()));
    }
    let (mn, mx) = vals.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let span = (mx - mn).max(1e-6);
    Ok(Plane { w: SIDE, h: SIDE, data: vals.iter().map(|v| (v - mn) / span).collect() })
}

/// In-focus detail, smoothed, weighted towards the centre, then normalised.
fn subject_fallback(d: &RgbF) -> Plane {
    let small = d.downscaled(512);
    let l = lightness(&small);
    let (w, h) = (l.w, l.h);
    let mut e = Plane::new(w, h, 0.0);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let lap = 4.0 * l.at(x, y) - l.at(x - 1, y) - l.at(x + 1, y) - l.at(x, y - 1) - l.at(x, y + 1);
            e.data[y * w + x] = lap.abs();
        }
    }
    let e = gaussian_blur(&e, w.max(h) as f32 / 40.0);
    let mut out = e.clone();
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 / w as f32 - 0.5) * 2.0;
            let dy = (y as f32 / h as f32 - 0.5) * 2.0;
            out.data[y * w + x] *= (-(dx * dx + dy * dy) * 1.2).exp();
        }
    }
    let mx = out.data.iter().cloned().fold(0.0, f32::max).max(1e-6);
    out.data.iter_mut().for_each(|v| *v = ((*v / mx - 0.25) * 2.5).clamp(0.0, 1.0));
    out
}

/// Sky probability per pixel at the size of `img` (scene-linear input).
pub fn sky_mask(img: &RgbF) -> Plane {
    let d = display(img);
    let guide = lightness(&d);
    refine(&sky_coarse(&d), &guide)
}

fn sky_coarse(d: &RgbF) -> Plane {
    let s = d.downscaled(384);
    let (w, h) = (s.w, s.h);
    let l = lightness(&s);
    // texture: local mean absolute gradient
    let mut grad = Plane::new(w, h, 0.0);
    for y in 0..h {
        for x in 0..w {
            let gx = l.at((x + 1).min(w - 1), y) - l.at(x.saturating_sub(1), y);
            let gy = l.at(x, (y + 1).min(h - 1)) - l.at(x, y.saturating_sub(1));
            grad.data[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    let tex = box_blur(&grad, 2);
    // is the top of the frame a night sky?
    let top_rows = (h / 10).max(1);
    let top_mean: f32 = l.data[..top_rows * w].iter().sum::<f32>() / (top_rows * w) as f32;
    let night = top_mean < 0.18;
    let cand: Vec<bool> = (0..w * h)
        .map(|i| {
            let p = &s.data[i * 3..i * 3 + 3];
            let (r, g, b) = (p[0], p[1], p[2]);
            let v = l.data[i];
            let mx = r.max(g).max(b);
            let sat = if mx > 1e-4 { (mx - r.min(g).min(b)) / mx } else { 0.0 };
            let smooth = tex.data[i] < if night { 0.06 } else { 0.045 };
            let blue = b >= r && b >= g * 0.92 && v > 0.3;
            let overcast = v > 0.72 && sat < 0.18;
            let dusk = v > 0.35 && r > b && sat < 0.6 && (i / w) < h / 2; // sunset sky in the upper half
            let dark = night && v < top_mean + 0.12;
            smooth && (blue || overcast || dusk || dark)
        })
        .collect();
    // flood fill from the top edge through candidates
    let mut sky = vec![false; w * h];
    let mut stack: Vec<usize> = (0..w).filter(|&x| cand[x]).collect();
    while let Some(i) = stack.pop() {
        if sky[i] || !cand[i] {
            continue;
        }
        sky[i] = true;
        let (x, y) = (i % w, i / w);
        if x > 0 {
            stack.push(i - 1);
        }
        if x + 1 < w {
            stack.push(i + 1);
        }
        if y > 0 {
            stack.push(i - w);
        }
        if y + 1 < h {
            stack.push(i + w);
        }
    }
    let p = Plane { w, h, data: sky.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect() };
    gaussian_blur(&p, 1.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sky_is_found_above_a_horizon() {
        // blue smooth top half, textured green bottom half
        let (w, h) = (200, 120);
        let mut img = RgbF::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let px = if y < h / 2 {
                    [0.15, 0.3, 0.7]
                } else {
                    let n = if (x * 7 + y * 13) % 5 < 2 { 0.02 } else { 0.12 };
                    [n, n * 2.0, n * 0.5]
                };
                img.data[i..i + 3].copy_from_slice(&px);
            }
        }
        let m = sky_mask(&img);
        assert_eq!((m.w, m.h), (w, h));
        assert!(m.at(100, 10) > 0.8, "top {}", m.at(100, 10));
        assert!(m.at(100, 110) < 0.2, "bottom {}", m.at(100, 110));
    }

    #[test]
    fn subject_network_runs() {
        // a bright disc on a dark background should be the subject
        let (w, h) = (240, 160);
        let mut img = RgbF::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 120.0).powi(2) + (y as f32 - 80.0).powi(2)).sqrt();
                let v = if d < 40.0 { [0.8, 0.3, 0.1] } else { [0.02, 0.03, 0.04] };
                img.data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&v);
            }
        }
        assert!(run_u2net(&display(&img)).is_ok(), "{:?}", run_u2net(&display(&img)).err());
        let m = subject_mask(&img);
        assert!(m.at(120, 80) > m.at(5, 5) + 0.3, "centre {} corner {}", m.at(120, 80), m.at(5, 5));
    }
}
