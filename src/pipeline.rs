//! The develop pipeline: scene-linear float processing, then one tone map and display encoding.
//!
//! Order (each step skipped when its sliders are at zero):
//! geometry (90° turns, straighten, crop) → white balance shift → exposure → highlights / shadows /
//! whites / blacks (edge-aware, guided filter on log luminance, so no halos) → contrast → clarity
//! and texture → vibrance / saturation → local adjustments through masks → tone map (raw: filmic
//! shoulder; JPEG and other display images: clip) → sRGB encoding → sharpening → vignette.
//!
//! Pixel sizes are defined at a 2000 px long edge and scale with the image, so the preview and
//! the full-size export look the same.

use rayon::prelude::*;

use crate::edits::Edits;
use crate::imgbuf::{Plane, RgbF, gaussian_blur, guided_self, linear_to_srgb, linear_to_srgb8, luma};
use crate::masks::{LocalAdj, MaskInputs, display_lightness, draw_layer};

const GREY: f32 = 0.18;
/// Raw files get the baseline exposure most raw converters apply, so an untouched raw looks
/// like the camera JPEG rather than a stop darker.
const RAW_BASELINE_EV: f32 = 0.5;

/// AI masks for the current (geometry-applied) image, at any resolution.
#[derive(Default, Clone)]
pub struct AiMasks {
    pub subject: Option<Plane>,
    pub sky: Option<Plane>,
    /// Noise of the photo, measured on the full-size photo before any edit and scaled to this
    /// image's size; without it, noise reduction measures the image itself.
    pub noise: Option<crate::looks::Noise>,
}

impl AiMasks {
    /// Measure the noise of `full` (the unedited full-size photo) for renders of `copy` (a smaller
    /// copy of it, before any rotation or crop).
    pub fn noise_for(full: &RgbF, copy: &RgbF) -> crate::looks::Noise {
        crate::looks::measure_noise(full).downscaled(full.w.max(full.h) as f32 / copy.w.max(copy.h).max(1) as f32)
    }
}

/// 90° turns, straighten and crop, in that order. Mask coordinates refer to the result.
pub fn apply_geometry(src: &RgbF, e: &Edits) -> RgbF {
    let mut img = if e.turns % 4 != 0 { src.rotated90(e.turns) } else { src.clone() };
    if e.angle.abs() >= 0.01 {
        img = img.straightened(e.angle);
    }
    if let Some(r) = e.crop {
        img = img.cropped(r);
    }
    img
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// White-balance shift as channel gains, normalised to keep luminance.
fn wb_gains(temperature: f32, tint: f32) -> [f32; 3] {
    let t = temperature / 100.0;
    let m = tint / 100.0;
    let g = [(0.28 * t).exp(), (-0.22 * m).exp(), (-0.28 * t).exp()];
    let y = luma(g[0], g[1], g[2]);
    [g[0] / y, g[1] / y, g[2] / y]
}

/// Planes derived from the image once per render and shared by the global and local tone tools.
struct Bases {
    /// log2 luminance, per pixel
    l: Plane,
    /// edge-aware smoothed log2 luminance (large radius): the "local brightness"
    m: Plane,
}

fn log_lum(img: &RgbF) -> Plane {
    let mut p = Plane::new(img.w, img.h, 0.0);
    p.data.par_iter_mut().zip(img.data.par_chunks(3)).for_each(|(o, c)| *o = luma(c[0], c[1], c[2]).max(1e-6).log2());
    p
}

/// Exposure change in EV for the highlights / shadows / whites / blacks sliders (each -100..100).
#[inline]
fn tone_ev(m: f32, l: f32, hl: f32, sh: f32, wh: f32, bl: f32) -> f32 {
    let lg = GREY.log2();
    let t = m - lg;
    const W: f32 = 2.0;
    let ms = 1.0 - smoothstep(-2.0 - W, -2.0 + W, t);
    let mh = smoothstep(1.0 - W, 1.0 + W, t);
    let mut ev = 3.0 * (sh / 100.0) * ms + 3.0 * (hl / 100.0) * mh;
    if wh != 0.0 || bl != 0.0 {
        let tp = l - lg;
        ev += 1.5 * (wh / 100.0) * sigmoid((tp - 2.0) / 0.7) + 1.5 * (bl / 100.0) * sigmoid(-(tp + 4.0) / 0.7);
    }
    ev
}

#[inline]
fn contrast_y(y: f32, c: f32) -> f32 {
    // photo-studio's power law around grey: Y' = f (Y/f)^(1+c)
    let e = (1.0 + c).max(0.05);
    GREY * (y.max(0.0) / GREY).powf(e)
}

#[inline]
fn scale_rgb(p: &mut [f32], k: f32) {
    p[0] *= k;
    p[1] *= k;
    p[2] *= k;
}

#[inline]
fn saturate(p: &mut [f32], sat: f32, vib: f32) {
    let y = luma(p[0], p[1], p[2]);
    let mx = p[0].max(p[1]).max(p[2]);
    let mn = p[0].min(p[1]).min(p[2]);
    let s = if mx > 1e-6 { ((mx - mn) / mx).clamp(0.0, 1.0) } else { 0.0 };
    // vibrance acts most on muted colours and spares skin-like (orange) hues a little
    let skin = if p[0] > p[1] && p[1] > p[2] { 0.6 } else { 1.0 };
    let k = (1.0 + sat / 100.0) * (1.0 + (vib / 100.0) * (1.0 - s) * skin);
    let k = k.max(0.0);
    for c in p.iter_mut().take(3) {
        *c = y + (*c - y) * k;
    }
}

/// Filmic tone curve for scene-referred data in log2 relative to grey: linear up to one stop
/// above grey, then a tanh shoulder that reaches white a little past the sensor's clip point.
#[inline]
fn filmic(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let t = (x / GREY).log2();
    let lg_white = (1.0 / GREY).log2() + 0.3;
    const T0: f32 = 1.0;
    let o = if t <= T0 { t } else { T0 + (lg_white - T0) * ((t - T0) / (lg_white - T0)).tanh() };
    (GREY * o.exp2()).min(1.0)
}

/// Tone map + sRGB encoding as a table over sqrt(x), which gives fine steps in the shadows where the
/// curve is steepest. Values past the table's end are exactly 1 (the curve has reached white).
pub struct DisplayLut {
    xmax: f32,
    table: Vec<f32>,
    exact: fn(f32) -> f32,
}

const LUT_SIZE: usize = 1 << 18;

impl DisplayLut {
    fn build(exact: fn(f32) -> f32) -> DisplayLut {
        // where the curve reaches white (1.0 for display values, a few stops over for filmic)
        let mut xmax = 1.0f32;
        while exact(xmax) < 1.0 && xmax < 4096.0 {
            xmax *= 2.0;
        }
        let table = (0..=LUT_SIZE + 1).map(|i| {
            let u = (i.min(LUT_SIZE)) as f32 / LUT_SIZE as f32;
            exact(u * u * xmax)
        }).collect();
        DisplayLut { xmax, table, exact }
    }

    #[inline]
    pub fn get(&self, x: f32) -> f32 {
        if !(x > 0.0) {
            return (self.exact)(x.max(0.0));
        }
        if x >= self.xmax {
            return (self.exact)(x);
        }
        let f = (x / self.xmax).sqrt() * LUT_SIZE as f32;
        let i = f as usize;
        let t = f - i as f32;
        let (a, b) = (self.table[i], self.table[i + 1]);
        a + (b - a) * t
    }
}

fn display_exact_raw(x: f32) -> f32 {
    linear_to_srgb(filmic(x))
}

fn display_exact_raster(x: f32) -> f32 {
    linear_to_srgb(x.clamp(0.0, 1.0))
}

pub fn display_lut(is_raw: bool) -> &'static DisplayLut {
    static RAW: std::sync::OnceLock<DisplayLut> = std::sync::OnceLock::new();
    static RASTER: std::sync::OnceLock<DisplayLut> = std::sync::OnceLock::new();
    if is_raw { RAW.get_or_init(|| DisplayLut::build(display_exact_raw)) } else { RASTER.get_or_init(|| DisplayLut::build(display_exact_raster)) }
}

/// Apply local adjustments to one pixel (in place).
#[inline]
fn local_pixel(p: &mut [f32], a: &LocalAdj, gains: [f32; 3], m: f32, l: f32, detail: f32) {
    if a.temperature != 0.0 || a.tint != 0.0 {
        p[0] *= gains[0];
        p[1] *= gains[1];
        p[2] *= gains[2];
    }
    let mut ev = a.exposure;
    if a.highlights != 0.0 || a.shadows != 0.0 {
        ev += tone_ev(m, l, a.highlights, a.shadows, 0.0, 0.0);
    }
    if a.clarity != 0.0 {
        ev += (a.clarity / 100.0 * 0.8 * detail).clamp(-2.0, 2.0);
    }
    if ev != 0.0 {
        scale_rgb(p, ev.exp2());
    }
    if a.contrast != 0.0 {
        let y = luma(p[0], p[1], p[2]);
        if y > 1e-6 {
            scale_rgb(p, contrast_y(y, a.contrast * 0.005) / y);
        }
    }
    if a.saturation != 0.0 {
        saturate(p, a.saturation, 0.0);
    }
}

/// Render `img` (geometry already applied, scene-linear) to display-encoded sRGB 0..1.
pub fn render(img: &RgbF, is_raw: bool, e: &Edits, ai: &AiMasks) -> RgbF {
    render_ext(img, is_raw, e, ai, None).0
}

/// Like [`render`], and also returns the coverage of mask layer `show_mask` (for the overlay),
/// computed exactly as the pipeline uses it.
pub fn render_ext(img: &RgbF, is_raw: bool, e: &Edits, ai: &AiMasks, show_mask: Option<usize>) -> (RgbF, Option<Plane>) {
    let out = scene_stage(img, is_raw, e, ai.noise.as_ref());
    let bases = needs_bases(e).then(|| make_bases(&out));
    finish(out, bases.as_ref(), is_raw, e, ai, show_mask)
}

/// What a slider drag in Develop leaves unchanged: the white balance / exposure / noise
/// reduction / dehaze result and the planes derived from it. Dragging any later slider
/// (highlights, contrast, colour, masks…) skips this part, which is the slowest one.
#[derive(Default)]
pub struct StageCache {
    key: Option<[u32; 8]>,
    out: Option<RgbF>,
    bases: Option<Bases>,
}

impl StageCache {
    pub fn clear(&mut self) {
        *self = StageCache::default();
    }
}

fn stage_key(is_raw: bool, e: &Edits) -> [u32; 8] {
    [e.temperature.to_bits(), e.tint.to_bits(), e.exposure.to_bits(), e.nr_luma.to_bits(), e.nr_chroma.to_bits(), e.dehaze.to_bits(), is_raw as u32, e.nr_auto as u32]
}

/// [`render_ext`] reusing `cache`. The cache belongs to one source image: clear it when `img` changes.
pub fn render_cached(img: &RgbF, is_raw: bool, e: &Edits, ai: &AiMasks, show_mask: Option<usize>, cache: &mut StageCache) -> (RgbF, Option<Plane>) {
    let key = stage_key(is_raw, e);
    if cache.key != Some(key) || cache.out.as_ref().is_none_or(|o| (o.w, o.h) != (img.w, img.h)) {
        *cache = StageCache { key: Some(key), out: Some(scene_stage(img, is_raw, e, ai.noise.as_ref())), bases: None };
    }
    let Some(stage) = cache.out.as_ref() else { unreachable!() };
    if needs_bases(e) && cache.bases.is_none() {
        cache.bases = Some(make_bases(stage));
    }
    let bases = if needs_bases(e) { cache.bases.as_ref() } else { None };
    finish(stage.clone(), bases, is_raw, e, ai, show_mask)
}

fn needs_bases(e: &Edits) -> bool {
    let need_tone = e.highlights != 0.0 || e.shadows != 0.0 || e.whites != 0.0 || e.blacks != 0.0;
    let need_detail = e.clarity != 0.0 || e.masks.iter().any(|m| m.enabled && m.adj.clarity != 0.0);
    let need_local_tone = e.masks.iter().any(|m| m.enabled && (m.adj.highlights != 0.0 || m.adj.shadows != 0.0));
    need_tone || need_detail || need_local_tone
}

fn make_bases(out: &RgbF) -> Bases {
    let scale = out.w.max(out.h) as f32 / 2000.0;
    let l = log_lum(out);
    let r = (40.0 * scale).round().max(1.0) as usize;
    let m = guided_self(&l, r, 0.36);
    Bases { l, m }
}

/// Steps 1 and 1b: white balance, exposure, noise reduction and dehaze, on scene values.
pub fn scene_stage(img: &RgbF, is_raw: bool, e: &Edits, noise: Option<&crate::looks::Noise>) -> RgbF {
    let mut out = img.clone();

    // 1. white balance shift and exposure (one gain per channel)
    let gains = wb_gains(e.temperature, e.tint);
    let ev = e.exposure + if is_raw { RAW_BASELINE_EV } else { 0.0 };
    let k = ev.exp2();
    let g = [gains[0] * k, gains[1] * k, gains[2] * k];
    if g != [1.0, 1.0, 1.0] {
        out.data.par_chunks_mut(3).for_each(|p| {
            p[0] *= g[0];
            p[1] *= g[1];
            p[2] *= g[2];
        });
    }

    // 1b. noise reduction and dehaze, on scene values before any tone work
    let noise = noise.map(|n| n.with_gain((g[0] + 2.0 * g[1] + g[2]) / 4.0));
    crate::looks::denoise(&mut out, noise, e.nr_auto, e.nr_luma, e.nr_chroma);
    if e.dehaze != 0.0 {
        crate::looks::dehaze(&mut out, e.dehaze / 100.0);
    }
    out
}

/// Steps 2 to 10, on the result of [`scene_stage`].
fn finish(mut out: RgbF, bases: Option<&Bases>, is_raw: bool, e: &Edits, ai: &AiMasks, show_mask: Option<usize>) -> (RgbF, Option<Plane>) {
    let (w, h) = (out.w, out.h);
    let scale = w.max(h) as f32 / 2000.0;
    let need_tone = e.highlights != 0.0 || e.shadows != 0.0 || e.whites != 0.0 || e.blacks != 0.0;
    let need_detail = e.clarity != 0.0 || e.masks.iter().any(|m| m.enabled && m.adj.clarity != 0.0);

    // 2. highlights / shadows / whites / blacks
    if need_tone && let Some(b) = bases {
        let (hl, sh, wh, bl) = (e.highlights, e.shadows, e.whites, e.blacks);
        out.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
            let ev = tone_ev(b.m.data[i], b.l.data[i], hl, sh, wh, bl);
            if ev != 0.0 {
                scale_rgb(p, ev.exp2());
            }
        });
    }

    // 3. contrast
    if e.contrast != 0.0 {
        let c = e.contrast * 0.005;
        out.data.par_chunks_mut(3).for_each(|p| {
            let y = luma(p[0], p[1], p[2]);
            if y > 1e-6 {
                scale_rgb(p, contrast_y(y, c) / y);
            }
        });
    }

    // 4. clarity (mid-scale, edge-aware) and texture (fine scale) on log luminance
    let detail = if need_detail || e.texture != 0.0 {
        let l = log_lum(&out);
        let clar = if need_detail {
            let r = (60.0 * scale).round().max(1.0) as usize;
            let base = guided_self(&l, r, 0.09);
            Some(Plane { w, h, data: l.data.par_iter().zip(base.data.par_iter()).map(|(a, b)| a - b).collect() })
        } else {
            None
        };
        if e.clarity != 0.0 || e.texture != 0.0 {
            let tex = if e.texture != 0.0 {
                let base = gaussian_blur(&l, 2.5 * scale.max(0.5));
                Some(base)
            } else {
                None
            };
            let (ca, ta) = (e.clarity / 100.0 * 0.8, e.texture / 100.0 * 0.7);
            out.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
                let mut d = 0.0;
                if let Some(c) = &clar {
                    d += ca * c.data[i];
                }
                if let Some(t) = &tex {
                    d += ta * (l.data[i] - t.data[i]);
                }
                if d != 0.0 {
                    scale_rgb(p, d.clamp(-2.0, 2.0).exp2());
                }
            });
        }
        clar
    } else {
        None
    };

    // 5. vibrance and saturation
    if e.vibrance != 0.0 || e.saturation != 0.0 {
        let (s, v) = (e.saturation, e.vibrance);
        out.data.par_chunks_mut(3).for_each(|p| saturate(p, s, v));
    }

    // 5b. HSL mixer, or black and white with the HSL luminance as the mix
    if e.mono {
        let mix: [f32; 8] = std::array::from_fn(|i| e.hsl[i][2]);
        crate::looks::monochrome(&mut out, &mix);
    } else if e.hsl != [[0.0; 3]; 8] {
        crate::looks::hsl(&mut out, &e.hsl);
    }

    // 6. local adjustments
    let active: Vec<_> = e.masks.iter().filter(|m| m.enabled && !m.adj.is_zero() && !m.parts.is_empty()).collect();
    let shown_layer = show_mask.and_then(|i| e.masks.get(i)).filter(|l| !l.parts.is_empty());
    let mut shown_plane = None;
    if !active.is_empty() || shown_layer.is_some() {
        let light = display_lightness(&out);
        let inputs = MaskInputs {
            w,
            h,
            lightness: &light,
            linear: &out,
            subject: ai.subject.as_ref(),
            sky: ai.sky.as_ref(),
        };
        let masks: Vec<Plane> = active.iter().map(|layer| draw_layer(layer, &inputs)).collect();
        if let Some(l) = shown_layer {
            shown_plane = Some(draw_layer(l, &inputs));
        }
        drop(inputs);
        for (layer, mask) in active.iter().zip(masks.iter()) {
            let a = &layer.adj;
            let lg = wb_gains(a.temperature, a.tint);
            out.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
                let m = mask.data[i];
                if m <= 1e-4 {
                    return;
                }
                let (bm, bl) = bases.map(|b| (b.m.data[i], b.l.data[i])).unwrap_or((0.0, 0.0));
                let d = detail.as_ref().map(|d| d.data[i]).unwrap_or(0.0);
                let mut q = [p[0], p[1], p[2]];
                local_pixel(&mut q, a, lg, bm, bl, d);
                for c in 0..3 {
                    p[c] += m * (q[c] - p[c]);
                }
            });
        }
    }

    // 7. tone map and display encoding (through a table: log2, tanh and powf per channel were a
    // third of a preview render)
    let lut = display_lut(is_raw);
    out.data.par_chunks_mut(3 * 1024).for_each(|chunk| {
        for c in chunk.iter_mut() {
            *c = lut.get(*c);
        }
    });

    // 7b. tone curve and colour grading on display values
    if !crate::looks::is_identity(&e.curve) {
        crate::looks::apply_curve(&mut out, &e.curve);
    }
    crate::looks::split_tone(&mut out, e.grade);

    // 8. sharpening: unsharp mask on display luminance
    if e.sharpen > 0.0 {
        let mut y = Plane::new(w, h, 0.0);
        y.data.par_iter_mut().zip(out.data.par_chunks(3)).for_each(|(o, c)| *o = luma(c[0], c[1], c[2]));
        let blur = gaussian_blur(&y, (1.0 * scale).max(0.6));
        let amt = e.sharpen / 100.0 * 1.2;
        out.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
            let d = y.data[i] - blur.data[i];
            // small threshold keeps flat areas (sky, skin) clean
            let d = if d.abs() < 0.004 { 0.0 } else { d };
            for c in p.iter_mut() {
                *c = (*c + amt * d).clamp(0.0, 1.0);
            }
        });
    }

    // 9. vignette
    if e.vignette != 0.0 {
        let a = e.vignette / 100.0;
        let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
        out.data.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let dy = (y as f32 + 0.5 - cy) / cy;
            for x in 0..w {
                let dx = (x as f32 + 0.5 - cx) / cx;
                let r = ((dx * dx + dy * dy) / 2.0).sqrt();
                let f = smoothstep(0.35, 1.0, r);
                let k = if a < 0.0 { 1.0 + a * f } else { 1.0 };
                for c in 0..3 {
                    let v = &mut row[x * 3 + c];
                    *v = if a < 0.0 { *v * k } else { *v + (1.0 - *v) * a * f };
                }
            }
        });
    }

    // 10. grain
    crate::looks::grain(&mut out, e.grain, e.grain_size);

    (out, shown_plane)
}

pub fn to_rgb8(img: &RgbF) -> image::RgbImage {
    let data: Vec<u8> = img.data.par_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    image::RgbImage::from_raw(img.w as u32, img.h as u32, data).expect("size")
}

pub fn to_rgb16(img: &RgbF) -> image::ImageBuffer<image::Rgb<u16>, Vec<u16>> {
    let data: Vec<u16> = img.data.par_iter().map(|v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).collect();
    image::ImageBuffer::from_raw(img.w as u32, img.h as u32, data).expect("size")
}

/// Default rendering of a linear image straight to 8-bit (previews of raws without a JPEG).
pub fn quick_display(lin: &RgbF, is_raw: bool) -> image::RgbImage {
    let ev = if is_raw { RAW_BASELINE_EV.exp2() } else { 1.0 };
    let data: Vec<u8> = lin
        .data
        .par_iter()
        .map(|v| {
            let x = v * ev;
            linear_to_srgb8(if is_raw { filmic(x) } else { x })
        })
        .collect();
    image::RgbImage::from_raw(lin.w as u32, lin.h as u32, data).expect("size")
}

/// Luminance histogram and per-channel histograms (256 bins each) of a display image.
pub fn histogram(img: &RgbF) -> [[u32; 256]; 3] {
    let step = ((img.w * img.h) / 400_000).max(1);
    let mut hist = [[0u32; 256]; 3];
    for p in img.data.chunks_exact(3).step_by(step) {
        for c in 0..3 {
            hist[c][(p[c].clamp(0.0, 1.0) * 255.0) as usize] += 1;
        }
    }
    hist
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(v: f32) -> RgbF {
        RgbF { w: 64, h: 48, data: vec![v; 64 * 48 * 3] }
    }

    #[test]
    fn untouched_jpeg_is_identity() {
        let img = grey(0.2);
        let out = render(&img, false, &Edits::default(), &AiMasks::default());
        let expect = linear_to_srgb(0.2);
        assert!(out.data.iter().all(|v| (v - expect).abs() < 1e-5));
    }

    #[test]
    fn exposure_one_stop_doubles_linear() {
        let img = grey(0.1);
        let e = Edits { exposure: 1.0, ..Default::default() };
        let out = render(&img, false, &e, &AiMasks::default());
        assert!((out.data[0] - linear_to_srgb(0.2)).abs() < 1e-4);
    }

    #[test]
    fn display_table_matches_the_exact_curve() {
        for (is_raw, exact) in [(true, display_exact_raw as fn(f32) -> f32), (false, display_exact_raster)] {
            let lut = display_lut(is_raw);
            let mut worst = 0.0f32;
            for i in 0..200_000 {
                let x = (i as f32 / 200_000.0).powi(3) * 40.0;
                worst = worst.max((lut.get(x) - exact(x)).abs());
            }
            for x in [-1.0, 0.0, 1e-9, 1e-4, 0.18, 1.0, 50.0, 1e6] {
                worst = worst.max((lut.get(x) - exact(x)).abs());
            }
            // under one step of a 16-bit TIFF export
            assert!(worst < 1.0 / 65535.0, "raw {is_raw}: off by {worst}");
        }
    }

    #[test]
    fn cached_render_matches_a_fresh_one() {
        let mut img = RgbF::new(96, 64);
        for (i, v) in img.data.iter_mut().enumerate() {
            *v = (i % 251) as f32 / 251.0 * 1.3;
        }
        let ai = AiMasks::default();
        let mut cache = StageCache::default();
        let mut e = Edits { exposure: 0.4, nr_luma: 20.0, highlights: -40.0, shadows: 30.0, clarity: 10.0, ..Default::default() };
        for step in 0..4 {
            match step {
                1 => e.contrast = 25.0,
                2 => e.exposure = -0.2,
                3 => e.highlights = 0.0,
                _ => {}
            }
            let (a, _) = render_cached(&img, true, &e, &ai, None, &mut cache);
            let (b, _) = render_ext(&img, true, &e, &ai, None);
            assert_eq!(a.data, b.data, "step {step}");
        }
    }

    #[test]
    fn filmic_is_monotone_and_keeps_grey() {
        assert!((filmic(GREY) - GREY).abs() < 1e-6);
        let mut last = 0.0;
        for i in 1..2000 {
            let v = filmic(i as f32 / 200.0);
            assert!(v >= last);
            last = v;
        }
        assert!(filmic(1.0) > 0.8 && filmic(1.4) > 0.9);
    }

    #[test]
    fn shadows_lift_darks_more_than_brights() {
        let mut img = RgbF::new(64, 32);
        for y in 0..32 {
            for x in 0..64 {
                let v = if x < 32 { 0.01 } else { 0.8 };
                let i = (y * 64 + x) * 3;
                img.data[i..i + 3].copy_from_slice(&[v, v, v]);
            }
        }
        let base = render(&img, false, &Edits::default(), &AiMasks::default());
        let e = Edits { shadows: 80.0, ..Default::default() };
        let out = render(&img, false, &e, &AiMasks::default());
        let dark_gain = out.px(5, 16)[0] - base.px(5, 16)[0];
        let bright_gain = out.px(60, 16)[0] - base.px(60, 16)[0];
        assert!(dark_gain > 0.05, "dark gain {dark_gain}");
        assert!(bright_gain.abs() < dark_gain / 3.0);
    }

    #[test]
    fn masked_exposure_only_inside() {
        use crate::masks::{MaskLayer, Shape};
        let img = grey(0.1);
        let mut layer = MaskLayer::new("m".into(), Shape::Radial { center: [0.5, 0.5], radii: [0.2, 0.2], rotation: 0.0, feather: 0.1 });
        layer.adj.exposure = 1.0;
        let e = Edits { masks: vec![layer], ..Default::default() };
        let out = render(&img, false, &e, &AiMasks::default());
        assert!((out.px(32, 24)[0] - linear_to_srgb(0.2)).abs() < 2e-3);
        assert!((out.px(1, 1)[0] - linear_to_srgb(0.1)).abs() < 1e-4);
    }

    #[test]
    fn geometry_turns_and_crop() {
        let img = RgbF::new(40, 20);
        let e = Edits { turns: 1, crop: Some([0.0, 0.0, 0.5, 0.5]), ..Default::default() };
        let g = apply_geometry(&img, &e);
        assert_eq!((g.w, g.h), (10, 20));
    }
}

/// Speed check, not part of the normal run:
/// `cargo test --release bench_render -- --ignored --nocapture`
#[cfg(test)]
mod bench {
    use super::*;

    fn scene(w: usize, h: usize) -> RgbF {
        let mut img = RgbF::new(w, h);
        let mut seed = 1u32;
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = (seed >> 9) as f32 / (1u32 << 23) as f32 * 0.02;
                let i = (y * w + x) * 3;
                img.data[i] = x as f32 / w as f32 * 1.5 + n;
                img.data[i + 1] = y as f32 / h as f32 + n;
                img.data[i + 2] = ((x + y) % 97) as f32 / 97.0 * 0.4 + n;
            }
        }
        img
    }

    fn time(label: &str, img: &RgbF, e: &Edits) {
        let ai = AiMasks::default();
        let _ = render(img, true, e, &ai);
        let t = std::time::Instant::now();
        let n = 5;
        for _ in 0..n {
            std::hint::black_box(render(img, true, e, &ai));
        }
        eprintln!("{label}: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
    }

    #[test]
    #[ignore]
    fn bench_render() {
        let basic = Edits { exposure: 0.3, contrast: 20.0, highlights: -30.0, shadows: 25.0, vibrance: 15.0, ..Default::default() };
        let heavy = Edits { clarity: 20.0, texture: 15.0, nr_luma: 30.0, nr_chroma: 40.0, dehaze: 10.0, sharpen: 40.0, vignette: -20.0, ..basic.clone() };
        for (w, h, name) in [(2048, 1365, "preview 2048"), (6000, 4000, "full 24 MP")] {
            let img = scene(w, h);
            time(&format!("{name} basic"), &img, &basic);
            time(&format!("{name} heavy"), &img, &heavy);
            if w < 3000 {
                // dragging contrast with the heavy edit: what a slider move costs in Develop
                let mut cache = StageCache::default();
                let ai = AiMasks::default();
                let mut e = heavy.clone();
                let _ = render_cached(&img, true, &e, &ai, None, &mut cache);
                let t = std::time::Instant::now();
                for i in 0..5 {
                    e.contrast = 20.0 + i as f32;
                    std::hint::black_box(render_cached(&img, true, &e, &ai, None, &mut cache));
                }
                eprintln!("{name} heavy, slider drag: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0 / 5.0);
            }
        }
    }
}
