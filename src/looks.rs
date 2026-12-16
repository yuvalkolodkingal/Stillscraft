//! Lightroom-style develop tools: noise reduction, dehaze, HSL mixer, black and white, tone curve,
//! colour grading (split toning) and film grain. Each follows the photo-studio op of the same name
//! so that sidecars stay compatible.

use rayon::prelude::*;

use crate::imgbuf::{Plane, RgbF, gaussian_blur, luma};

/// Hue centres in degrees of the eight HSL bands (red, orange, yellow, green, aqua, blue, purple, magenta).
pub const BANDS: [&str; 8] = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"];
const CENTRES: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0];

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ----------------------------------------------------------------- noise reduction (linear)
//
// Wavelet denoising in a square-root space (where shot noise is about even across brightness),
// on luma and two colour-difference channels. The noise is measured in the photo itself, per
// brightness, so each pixel is cleaned by as much as the noise at its brightness and scale: a clean
// photo is left alone, a high-ISO one is cleaned, and its shadows more than its highlights.

const NBINS: usize = 10;
const OFFSET: f32 = 0.002;
/// Noise of the B3-spline wavelet details of white noise of standard deviation 1, by scale.
const WHITE: [f32; 7] = [0.8908, 0.2007, 0.0856, 0.0413, 0.0205, 0.0103, 0.0052];
/// 25th percentile of |x| for a standard normal x.
const Q25: f32 = 0.3186;

#[inline]
fn to_work(c: f32) -> f32 {
    (c.max(-OFFSET) + OFFSET).sqrt()
}
#[inline]
fn from_work(v: f32) -> f32 {
    let v = v.max(0.0);
    v * v - OFFSET
}

/// The noise measured in a photo.
#[derive(Clone, Debug, PartialEq)]
pub struct Noise {
    /// Standard deviation of the finest wavelet detail, per channel (luma, two colour) and brightness bin.
    pub sigma: [[f32; NBINS]; 3],
    /// How much faster than white noise the noise grows at coarser scales (demosaicing and
    /// resizing correlate neighbouring pixels), per channel, 1..2.5.
    pub corr: [f32; 3],
    /// Turns `sigma` into the noise of the photo as at 24 megapixels (a smaller copy of the same
    /// photo has less noise per pixel but the same noise to the eye, so it gets the same level).
    pub norm: f32,
}

const LEVEL_PIXELS: f32 = 24e6;
const DOWNSCALE_POWER: f32 = 0.4;

impl Noise {
    fn norm(&self) -> f32 {
        self.norm
    }
    /// The noise of a copy of the measured photo made `f` times smaller (for the previews: noise is
    /// measured on the full-size photo, where it can be told from fine detail).
    pub fn downscaled(&self, f: f32) -> Noise {
        // camera noise is correlated over a few pixels (demosaicing), so a smaller copy keeps more of
        // it than averaging independent pixels would: measured on high-ISO raw files, about f^0.4
        let f = f.max(1.0).powf(DOWNSCALE_POWER);
        let mut n = self.clone();
        for ch in 0..3 {
            for v in &mut n.sigma[ch] {
                *v /= f;
            }
        }
        n.norm *= f;
        n
    }
    /// The noise after the photo's channels were multiplied by about `gain` (white balance and
    /// exposure): in the square-root space noise and brightness both grow by its square root.
    pub fn with_gain(&self, gain: f32) -> Noise {
        let g = gain.max(1e-3).sqrt();
        let mut n = self.clone();
        for ch in 0..3 {
            for bin in 0..NBINS {
                let b = (bin as f32 + 0.5) / NBINS as f32;
                n.sigma[ch][bin] = self.at(ch, b / g) * g;
            }
        }
        n
    }
    /// Typical luma noise of the mid-tones, as at 24 megapixels (in the working space; ISO 100 about
    /// 0.003, ISO 1600 about 0.010, ISO 6400 about 0.020 on an APS-C camera).
    pub fn luma_level(&self) -> f32 {
        self.sigma[0][3..8].iter().sum::<f32>() / 5.0 * self.norm()
    }
    /// Typical colour noise of the mid-tones, as at 24 megapixels.
    pub fn chroma_level(&self) -> f32 {
        (self.sigma[1][3..8].iter().sum::<f32>() + self.sigma[2][3..8].iter().sum::<f32>()) / 10.0 * self.norm()
    }
    /// How much the automatic noise reduction cleans luma and colour, 0 (clean photo) .. 1.
    pub fn auto_amount(&self) -> (f32, f32) {
        (smoothstep(AUTO_LUMA.0, AUTO_LUMA.1, self.luma_level()), smoothstep(AUTO_CHROMA.0, AUTO_CHROMA.1, self.chroma_level()))
    }
    #[inline]
    fn at(&self, ch: usize, bright: f32) -> f32 {
        let f = (bright * NBINS as f32 - 0.5).clamp(0.0, (NBINS - 1) as f32);
        let i = (f as usize).min(NBINS - 2);
        let t = f - i as f32;
        self.sigma[ch][i] * (1.0 - t) + self.sigma[ch][i + 1] * t
    }
}

/// Mid-tone noise levels where automatic noise reduction starts and reaches full strength.
pub const AUTO_LUMA: (f32, f32) = (0.004, 0.010);
pub const AUTO_CHROMA: (f32, f32) = (0.003, 0.008);

/// Square-root space luma and colour differences (YCoCg) of the photo.
fn split(img: &RgbF) -> [Plane; 3] {
    let (w, h) = (img.w, img.h);
    let mut out = [Plane::new(w, h, 0.0), Plane::new(w, h, 0.0), Plane::new(w, h, 0.0)];
    let [y, co, cg] = &mut out;
    img.data.par_chunks(3).zip(y.data.par_iter_mut()).zip(co.data.par_iter_mut().zip(cg.data.par_iter_mut())).for_each(|((p, y), (co, cg))| {
        let (r, g, b) = (to_work(p[0]), to_work(p[1]), to_work(p[2]));
        *y = 0.25 * r + 0.5 * g + 0.25 * b;
        *co = 0.5 * (r - b);
        *cg = 0.5 * g - 0.25 * (r + b);
    });
    out
}

#[inline]
fn mirror(i: isize, n: usize) -> usize {
    let n = n as isize;
    let i = if i < 0 { -i } else { i };
    let i = if i >= n { 2 * (n - 1) - i } else { i };
    i.clamp(0, n - 1) as usize
}

/// One step of the "à trous" B3-spline smoothing with holes of `s` pixels.
fn atrous(p: &Plane, s: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    let si = s as isize;
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src = &p.data[y * w..(y + 1) * w];
        let tap = |x: usize| {
            let xi = x as isize;
            (src[mirror(xi - 2 * si, w)] + src[mirror(xi + 2 * si, w)] + 4.0 * (src[mirror(xi - si, w)] + src[mirror(xi + si, w)]) + 6.0 * src[x]) * 0.0625
        };
        if w > 4 * s {
            for x in 0..2 * s {
                row[x] = tap(x);
            }
            for x in 2 * s..w - 2 * s {
                row[x] = (src[x - 2 * s] + src[x + 2 * s] + 4.0 * (src[x - s] + src[x + s]) + 6.0 * src[x]) * 0.0625;
            }
            for x in w - 2 * s..w {
                row[x] = tap(x);
            }
        } else {
            for x in 0..w {
                row[x] = tap(x);
            }
        }
    });
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as isize;
        let r = |d: isize| &tmp[mirror(yi + d, h) * w..][..w];
        let (a, b, c, d, e) = (r(-2 * si), r(-si), r(0), r(si), r(2 * si));
        for x in 0..w {
            row[x] = (a[x] + e[x] + 4.0 * (b[x] + d[x]) + 6.0 * c[x]) * 0.0625;
        }
    });
    Plane { w, h, data: out }
}

fn q25(v: &mut [f32]) -> f32 {
    let k = v.len() / 4;
    *v.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

/// Measure the noise of a photo (scene-linear, after white balance and exposure). Large photos are
/// measured on 16 tiles spread over the frame.
pub fn measure_noise(img: &RgbF) -> Noise {
    const T: usize = 256;
    const M: usize = 8; // border of each tile left out (the mirrored edges)
    let tiles: Vec<RgbF> = if img.w * img.h <= 1_600_000 || img.w < 2 * T || img.h < 2 * T {
        vec![img.clone()]
    } else {
        (0..16)
            .map(|i| {
                let (tx, ty) = (i % 4, i / 4);
                let x0 = (img.w - T) * (2 * tx + 1) / 8;
                let y0 = (img.h - T) * (2 * ty + 1) / 8;
                let mut t = RgbF::new(T, T);
                for y in 0..T {
                    let s = ((y0 + y) * img.w + x0) * 3;
                    t.data[y * T * 3..(y + 1) * T * 3].copy_from_slice(&img.data[s..s + T * 3]);
                }
                t
            })
            .collect()
    };
    // |detail| at scales 1 and 2, per channel and brightness bin
    let mut d1: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); NBINS]; 3];
    let mut d2: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); NBINS]; 3];
    for t in &tiles {
        if t.w <= 2 * M + 4 || t.h <= 2 * M + 4 {
            continue;
        }
        let planes = split(t);
        let mut bright = None;
        let mut det = Vec::new();
        for (ch, c0) in planes.iter().enumerate() {
            let c1 = atrous(c0, 1);
            let c2 = atrous(&c1, 2);
            if ch == 0 {
                bright = Some(c2.clone());
            }
            det.push((c0.data.iter().zip(&c1.data).map(|(a, b)| a - b).collect::<Vec<f32>>(), c1.data.iter().zip(&c2.data).map(|(a, b)| a - b).collect::<Vec<f32>>()));
        }
        let bright = bright.unwrap();
        for y in M..t.h - M {
            for x in M..t.w - M {
                let i = y * t.w + x;
                let bin = ((bright.data[i] * NBINS as f32) as usize).min(NBINS - 1);
                for ch in 0..3 {
                    d1[ch][bin].push(det[ch].0[i].abs());
                    d2[ch][bin].push(det[ch].1[i].abs());
                }
            }
        }
    }
    let mut sigma = [[0f32; NBINS]; 3];
    let mut corr = [1f32; 3];
    for ch in 0..3 {
        let mut ratios = Vec::new();
        let mut have = [false; NBINS];
        for bin in 0..NBINS {
            if d1[ch][bin].len() < 300 {
                continue;
            }
            let s1 = q25(&mut d1[ch][bin]) / Q25;
            let s2 = q25(&mut d2[ch][bin]) / Q25;
            sigma[ch][bin] = s1 / WHITE[0];
            have[bin] = true;
            if s1 > 1e-6 {
                ratios.push((s2 / s1) / (WHITE[1] / WHITE[0]));
            }
        }
        // a bin full of edges (stripes, foliage) looks noisier than it is: no bin more than 3 times
        // the typical noise of the photo
        let mut measured: Vec<f32> = (0..NBINS).filter(|&b| have[b]).map(|b| sigma[ch][b]).collect();
        if !measured.is_empty() {
            measured.sort_by(f32::total_cmp);
            let cap = 3.0 * measured[measured.len() / 2];
            for v in &mut sigma[ch] {
                *v = v.min(cap);
            }
        }
        // bins without enough pixels take their nearest measured neighbour
        for bin in 0..NBINS {
            if !have[bin] {
                sigma[ch][bin] = (1..NBINS).find_map(|d| [bin.checked_sub(d), Some(bin + d)].into_iter().flatten().find(|&b| b < NBINS && have[b]).map(|b| sigma[ch][b])).unwrap_or(0.0);
            }
        }
        if !ratios.is_empty() {
            ratios.sort_by(f32::total_cmp);
            corr[ch] = ratios[ratios.len() / 2].clamp(1.0, 2.5);
        }
    }
    Noise { sigma, corr, norm: (LEVEL_PIXELS / (img.w * img.h).max(1) as f32).sqrt() }
}

/// Remove noise. `luma` and `chroma` are strengths: 1 removes details up to about the measured noise.
pub fn denoise_with(img: &mut RgbF, n: &Noise, luma: f32, chroma: f32) {
    if (luma <= 0.0 && chroma <= 0.0) || img.w < 16 || img.h < 16 {
        return;
    }
    let (w, h) = (img.w, img.h);
    let [mut y, mut co, mut cg] = split(img);
    let big = w.max(h) > 3000;
    // the brightness of each pixel (a smooth copy of luma) decides its noise
    let bright = atrous(&atrous(&y, 1), 2);
    for (ch, plane) in [&mut y, &mut co, &mut cg].into_iter().enumerate() {
        let k = if ch == 0 { luma } else { chroma };
        if k <= 0.0 {
            continue;
        }
        let scales = if ch == 0 { 5 } else if big { 7 } else { 6 };
        let mut c = std::mem::take(plane);
        let mut acc = vec![0f32; w * h];
        for j in 0..scales {
            let next = atrous(&c, 1 << j);
            // correlated noise looks like white noise one scale coarser: one step of growth, not one per scale
            let scale_f = WHITE[j] * n.corr[ch].powi(j.min(1) as i32);
            acc.par_iter_mut().enumerate().zip(c.data.par_iter().zip(next.data.par_iter())).for_each(|((i, a), (&cv, &nv))| {
                let d = cv - nv;
                let t = k * n.at(ch, bright.data[i]) * scale_f;
                // non-negative garrote: small details (noise) go, large ones (edges) stay
                let d2 = d * d;
                let t2 = t * t;
                *a += if d2 > t2 { d - t2 / d } else { 0.0 };
            });
            c = next;
        }
        c.data.par_iter_mut().zip(acc.par_iter()).for_each(|(v, a)| *v += a);
        *plane = c;
    }
    img.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
        let (yv, o, g) = (y.data[i], co.data[i], cg.data[i]);
        p[0] = from_work(yv + o - g);
        p[1] = from_work(yv + g);
        p[2] = from_work(yv - o - g);
    });
}

/// Noise reduction of the develop settings: automatic (by how much noise the photo has) when
/// `auto`, plus the manual `luma` and `chroma` amounts 0..100.
/// `known` is the noise measured on the full-size photo (see [`Noise::downscaled`]), already
/// adjusted to `img`'s white balance and exposure; without it the noise is measured on `img`.
pub fn denoise(img: &mut RgbF, known: Option<Noise>, auto: bool, luma_amt: f32, chroma_amt: f32) {
    // small copies (thumbnails, the candidates of auto edit) show no noise worth the time
    let auto = auto && img.w * img.h >= AUTO_MIN_PIXELS;
    if !auto && luma_amt <= 0.0 && chroma_amt <= 0.0 {
        return;
    }
    let mut n = known.unwrap_or_else(|| measure_noise(img));
    let (al, ac) = if auto { n.auto_amount() } else { (0.0, 0.0) };
    // manual amounts work on at least a little noise, so the sliders always do something
    if luma_amt > 0.0 || chroma_amt > 0.0 {
        for ch in 0..3 {
            for v in &mut n.sigma[ch] {
                *v = v.max(if ch == 0 { 0.006 } else { 0.004 });
            }
        }
    }
    let luma = AUTO_STRENGTH.0 * al + 2.0 * luma_amt / 100.0;
    let chroma = AUTO_STRENGTH.1 * ac + 3.0 * chroma_amt / 100.0;
    denoise_with(img, &n, luma, chroma);
}

/// Images smaller than this are not cleaned automatically.
pub const AUTO_MIN_PIXELS: usize = 400_000;

/// Strength of the automatic noise reduction on luma and colour at full noise.
pub const AUTO_STRENGTH: (f32, f32) = (1.0, 2.0);

// ----------------------------------------------------------------- dehaze (linear)

/// Dark channel prior dehaze. `strength` -1..1; negative adds haze.
pub fn dehaze(img: &mut RgbF, strength: f32) {
    let s = strength.clamp(-1.0, 1.0);
    if s.abs() < 1e-4 {
        return;
    }
    let small = img.downscaled(400);
    let (sw, sh) = (small.w, small.h);
    let mins: Vec<f32> = small.data.chunks(3).map(|p| p[0].min(p[1]).min(p[2]).max(0.0)).collect();
    let dark = min_filter(&Plane { w: sw, h: sh, data: mins }, 3);
    // airlight: mean colour of the 0.1 % haziest pixels
    let mut idx: Vec<usize> = (0..dark.data.len()).collect();
    idx.sort_by(|a, b| dark.data[*b].total_cmp(&dark.data[*a]));
    let n = (idx.len() / 1000).max(1);
    let mut a = [0f32; 3];
    for &i in &idx[..n] {
        for c in 0..3 {
            a[c] += small.data[i * 3 + c] / n as f32;
        }
    }
    let a = a.map(|v| v.max(0.05));
    let norm: Vec<f32> = small.data.chunks(3).map(|p| (p[0] / a[0]).min(p[1] / a[1]).min(p[2] / a[2]).max(0.0)).collect();
    let dn = min_filter(&Plane { w: sw, h: sh, data: norm }, 3);
    let t_small = Plane { w: sw, h: sh, data: dn.data.iter().map(|d| 1.0 - 0.95 * d).collect() };
    let t = gaussian_blur(&t_small, 2.0).resized(img.w, img.h);
    img.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
        let ti = t.data[i].clamp(0.0, 1.0);
        if s > 0.0 {
            let tt = 1.0 - s * (1.0 - ti);
            let tt = tt.max(0.2);
            for c in 0..3 {
                p[c] = ((p[c] - a[c]) / tt + a[c]).max(0.0);
            }
        } else {
            let k = -s * 0.7 * (1.0 - ti * 0.5);
            for c in 0..3 {
                p[c] += k * (a[c] - p[c]);
            }
        }
    });
}

fn min_filter(p: &Plane, r: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
            tmp[y * w + x] = p.data[y * w + x0..=y * w + x1].iter().copied().fold(f32::MAX, f32::min);
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            out[y * w + x] = (y0..=y1).map(|yy| tmp[yy * w + x]).fold(f32::MAX, f32::min);
        }
    }
    Plane { w, h, data: out }
}

// ----------------------------------------------------------------- HSL and B&W (linear)

fn rgb_to_hsv(p: &[f32]) -> (f32, f32, f32) {
    let (r, g, b) = (p[0].max(0.0), p[1].max(0.0), p[2].max(0.0));
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let s = if mx > 1e-6 { d / mx } else { 0.0 };
    let h = if d < 1e-7 {
        0.0
    } else if mx == r {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if mx == g {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    (h, s, mx)
}

pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let (r, g, b) = match h as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [r + m, g + m, b + m]
}

/// Value of a per-band setting at hue `h`, interpolated between the two nearest band centres.
fn band_value(vals: &[f32; 8], h: f32) -> f32 {
    for i in 0..8 {
        let (c0, c1) = (CENTRES[i], if i == 7 { 360.0 } else { CENTRES[i + 1] });
        if h >= c0 && h < c1 {
            let t = (h - c0) / (c1 - c0);
            let t = t * t * (3.0 - 2.0 * t);
            return vals[i] * (1.0 - t) + vals[(i + 1) % 8] * t;
        }
    }
    vals[0]
}

/// `hsl[band] = [hue, sat, lum]`, each ±100 (hue ±30°, sat ×0..×2, lum ±1 EV of the colour).
pub fn hsl(img: &mut RgbF, hsl: &[[f32; 3]; 8]) {
    let hue: [f32; 8] = std::array::from_fn(|i| hsl[i][0]);
    let sat: [f32; 8] = std::array::from_fn(|i| hsl[i][1]);
    let lum: [f32; 8] = std::array::from_fn(|i| hsl[i][2]);
    img.data.par_chunks_mut(3).for_each(|p| {
        let (h, s, v) = rgb_to_hsv(p);
        let gate = smoothstep(0.02, 0.15, s);
        if gate <= 0.0 {
            return;
        }
        let dh = band_value(&hue, h) / 100.0 * 30.0 * gate;
        let ds = 1.0 + band_value(&sat, h) / 100.0 * gate;
        let dl = (band_value(&lum, h) / 100.0 * gate * s).exp2();
        let q = hsv_to_rgb(h + dh, (s * ds).clamp(0.0, 1.0), v * dl);
        p.copy_from_slice(&q);
    });
}

/// Black and white. The HSL luminance values act as the B&W mix (how bright each colour turns out).
pub fn monochrome(img: &mut RgbF, mix: &[f32; 8]) {
    img.data.par_chunks_mut(3).for_each(|p| {
        let y = luma(p[0], p[1], p[2]).max(0.0);
        let (h, s, _) = rgb_to_hsv(p);
        let f = (band_value(mix, h) / 100.0 * smoothstep(0.02, 0.3, s) * 1.5).exp2();
        let v = y * f;
        p.copy_from_slice(&[v, v, v]);
    });
}

// ----------------------------------------------------------------- tone curve (display)

/// Monotone cubic (Fritsch–Carlson) curve through `points`, sampled into a lookup table.
pub fn curve_lut(points: &[[f32; 2]]) -> Vec<f32> {
    const N: usize = 1024;
    let mut pts: Vec<[f32; 2]> = points.iter().map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)]).collect();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4);
    if pts.len() < 2 {
        return (0..N).map(|i| i as f32 / (N - 1) as f32).collect();
    }
    let n = pts.len();
    let d: Vec<f32> = (0..n - 1).map(|i| (pts[i + 1][1] - pts[i][1]) / (pts[i + 1][0] - pts[i][0])).collect();
    let mut m = vec![0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { (d[i - 1] + d[i]) / 2.0 };
    }
    for i in 0..n - 1 {
        if d[i] == 0.0 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
    }
    (0..N)
        .map(|k| {
            let x = k as f32 / (N - 1) as f32;
            if x <= pts[0][0] {
                return pts[0][1];
            }
            if x >= pts[n - 1][0] {
                return pts[n - 1][1];
            }
            let i = pts.windows(2).position(|w| x >= w[0][0] && x <= w[1][0]).unwrap_or(0);
            let (x0, x1, y0, y1) = (pts[i][0], pts[i + 1][0], pts[i][1], pts[i + 1][1]);
            let hh = x1 - x0;
            let t = (x - x0) / hh;
            let (t2, t3) = (t * t, t * t * t);
            ((2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (t3 - 2.0 * t2 + t) * hh * m[i] + (-2.0 * t3 + 3.0 * t2) * y1 + (t3 - t2) * hh * m[i + 1]).clamp(0.0, 1.0)
        })
        .collect()
}

pub fn is_identity(points: &[[f32; 2]]) -> bool {
    points.is_empty() || points.iter().all(|p| (p[0] - p[1]).abs() < 1e-4)
}

pub fn apply_curve(img: &mut RgbF, points: &[[f32; 2]]) {
    let lut = curve_lut(points);
    let n = (lut.len() - 1) as f32;
    img.data.par_iter_mut().for_each(|v| {
        let x = v.clamp(0.0, 1.0) * n;
        let i = x.floor() as usize;
        let f = x - i as f32;
        *v = if i + 1 < lut.len() { lut[i] * (1.0 - f) + lut[i + 1] * f } else { lut[lut.len() - 1] };
    });
}

// ----------------------------------------------------------------- colour grading (display)

/// Split toning: `g = [shadow hue, shadow sat, highlight hue, highlight sat, balance]` (sat 0..100,
/// balance -100..100), the same as photo-studio's `split_tone`.
pub fn split_tone(img: &mut RgbF, g: [f32; 5]) {
    let [shh, shs, hlh, hls, bal] = g;
    if shs == 0.0 && hls == 0.0 {
        return;
    }
    let tint = |hue: f32| {
        let c = hsv_to_rgb(hue, 1.0, 1.0);
        let y = luma(c[0], c[1], c[2]);
        [c[0] - y, c[1] - y, c[2] - y]
    };
    let (ts, th) = (tint(shh), tint(hlh));
    let pivot = 0.5 - 0.3 * bal / 100.0;
    img.data.par_chunks_mut(3).for_each(|p| {
        let l = luma(p[0], p[1], p[2]).clamp(0.0, 1.0);
        let m_sh = 1.0 - smoothstep(pivot - 0.35, pivot + 0.35, l);
        let ends = 0.5 + 0.5 * (4.0 * l * (1.0 - l)).clamp(0.0, 1.0).sqrt();
        let (a, b) = (shs / 100.0 * 0.22 * m_sh * ends, hls / 100.0 * 0.22 * (1.0 - m_sh) * ends);
        for c in 0..3 {
            p[c] = (p[c] + a * ts[c] + b * th[c]).clamp(0.0, 1.0);
        }
    });
}

// ----------------------------------------------------------------- grain (display)

fn hash(x: i32, y: i32) -> f32 {
    let mut n = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    n = (n ^ (n >> 13)).wrapping_mul(0x5bd1_e995);
    n ^= n >> 15;
    (n & 0xffff) as f32 / 65535.0 * 2.0 - 1.0
}

fn value_noise(x: f32, y: f32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let a = hash(xi, yi) + (hash(xi + 1, yi) - hash(xi, yi)) * sx;
    let b = hash(xi, yi + 1) + (hash(xi + 1, yi + 1) - hash(xi, yi + 1)) * sx;
    a + (b - a) * sy
}

/// Film grain: `amount` 0..100, `size` in pixels at a 2000 px long edge (so previews match exports).
pub fn grain(img: &mut RgbF, amount: f32, size: f32) {
    if amount <= 0.0 {
        return;
    }
    let w = img.w;
    let scale = img.w.max(img.h) as f32 / 2000.0;
    let cell = (size.max(0.3) * scale).max(0.5);
    let sigma = amount / 100.0 * 0.09;
    img.data.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let (u, v) = (x as f32 / cell, y as f32 / cell);
            let n = 0.75 * value_noise(u, v) + 0.25 * value_noise(u * 2.3 + 17.0, v * 2.3 + 5.0);
            let p = &mut row[x * 3..x * 3 + 3];
            let l = luma(p[0], p[1], p[2]).clamp(0.0, 1.0);
            let k = sigma * (0.35 + 0.65 * 4.0 * l * (1.0 - l)) * n * 1.6;
            for c in p.iter_mut() {
                *c = (*c + k).clamp(0.0, 1.0);
            }
        }
    });
}

// ----------------------------------------------------------------- auto straighten

/// Angle in degrees (for the Straighten slider) that levels the strongest near-horizontal or
/// near-vertical lines, or None when the photo has no clear lines.
pub fn auto_straighten(img: &RgbF) -> Option<f32> {
    let small = img.downscaled(800);
    let (w, h) = (small.w, small.h);
    let l: Vec<f32> = small.data.chunks(3).map(|p| crate::imgbuf::linear_to_srgb(luma(p[0], p[1], p[2]).clamp(0.0, 1.0))).collect();
    // a little blur so stair-stepped (aliased) edges read as the line they are
    let l = gaussian_blur(&Plane { w, h, data: l }, 1.2).data;
    // histogram of edge directions within ±12° of level / plumb, weighted by gradient strength
    const BINS: usize = 241; // 0.1° steps
    let mut hist = vec![0f32; BINS];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let gx = (l[i + 1 + w] + 2.0 * l[i + 1] + l[i + 1 - w]) - (l[i - 1 + w] + 2.0 * l[i - 1] + l[i - 1 - w]);
            let gy = (l[i + w - 1] + 2.0 * l[i + w] + l[i + w + 1]) - (l[i - w - 1] + 2.0 * l[i - w] + l[i - w + 1]);
            let mag = (gx * gx + gy * gy).sqrt();
            if mag < 0.25 {
                continue;
            }
            // direction of the edge line (perpendicular to the gradient), folded to -45..45
            let ang = gy.atan2(gx).to_degrees() + 90.0;
            let mut a = ang.rem_euclid(90.0);
            if a > 45.0 {
                a -= 90.0;
            }
            if a.abs() <= 12.0 {
                let b = ((a + 12.0) * 10.0).round() as usize;
                hist[b.min(BINS - 1)] += mag;
            }
        }
    }
    // smooth and find the peak, ignoring exactly level lines (already straight)
    let sm: Vec<f32> = (0..BINS).map(|i| (i.saturating_sub(4)..(i + 5).min(BINS)).map(|j| hist[j]).sum()).collect();
    let total: f32 = sm.iter().sum();
    let (bi, peak) = sm.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    if total <= 0.0 || *peak * BINS as f32 / total < 3.0 {
        return None;
    }
    let a = bi as f32 / 10.0 - 12.0;
    if a.abs() < 0.15 {
        return Some(0.0);
    }
    // the edge leans by `a` degrees (image coordinates, y down); the Straighten slider takes that angle
    Some(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_is_monotone_and_hits_points() {
        let lut = curve_lut(&[[0.0, 0.0], [0.25, 0.15], [0.75, 0.85], [1.0, 1.0]]);
        assert!(lut.windows(2).all(|w| w[1] >= w[0] - 1e-6));
        assert!((lut[255] - 0.15).abs() < 0.01, "{}", lut[255]);
        assert!(is_identity(&[[0.0, 0.0], [1.0, 1.0]]));
    }

    #[test]
    fn hsl_moves_only_its_band() {
        let mut img = RgbF { w: 2, h: 1, data: vec![0.05, 0.05, 0.6, 0.6, 0.05, 0.05] };
        let mut s = [[0.0; 3]; 8];
        s[5][1] = -100.0; // blue saturation to zero
        hsl(&mut img, &s);
        assert!((img.data[0] - img.data[2]).abs() < 0.02, "blue became grey: {:?}", &img.data[..3]);
        assert!(img.data[3] > 0.5 && img.data[4] < 0.1, "red untouched: {:?}", &img.data[3..]);
    }

    #[test]
    fn dehaze_adds_contrast_to_haze() {
        let mut img = RgbF { w: 64, h: 64, data: (0..64 * 64).flat_map(|i| { let v = 0.5 + 0.1 * ((i % 64) as f32 / 64.0); [v, v, v * 1.05] }).collect() };
        let before = img.data[3 * 63] - img.data[0];
        dehaze(&mut img, 0.8);
        let after = img.data[3 * 63] - img.data[0];
        assert!(after > before * 1.3, "{before} -> {after}");
    }

    #[test]
    fn straighten_finds_a_tilted_horizon() {
        let (w, h) = (600, 400);
        let tilt = 3.0f32.to_radians();
        let mut img = RgbF::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let horizon = 200.0 + (x as f32 - 300.0) * tilt.tan();
                let t = (y as f32 + 0.5 - horizon).clamp(-0.5, 0.5) + 0.5;
                let v = 0.7 * (1.0 - t) + 0.1 * t;
                img.data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[v, v, v]);
            }
        }
        let a = auto_straighten(&img).unwrap();
        assert!((a.abs() - 3.0).abs() < 0.4, "{a}");
        // rotating by the answer levels it
        let fixed = img.straightened(a);
        let b = auto_straighten(&fixed).unwrap_or(0.0);
        assert!(b.abs() < 0.5, "after straightening by {a}: {b}");
    }

    #[test]
    fn grain_is_the_same_at_every_size() {
        let mut a = RgbF { w: 400, h: 300, data: vec![0.5; 400 * 300 * 3] };
        grain(&mut a, 50.0, 1.0);
        let sd = (a.data.iter().map(|v| (v - 0.5).powi(2)).sum::<f32>() / a.data.len() as f32).sqrt();
        assert!(sd > 0.01 && sd < 0.08, "{sd}");
    }

    /// An 800 x 600 scene (gradients, a bright square, stripes) with Gaussian noise of `sd` added
    /// in the square-root working space.
    fn scene(sd: f32) -> (RgbF, RgbF) {
        let (w, h) = (800, 600);
        let mut clean = RgbF::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let mut v = [0.05 + 0.4 * x as f32 / w as f32, 0.08 + 0.3 * y as f32 / h as f32, 0.12];
                if (200..400).contains(&x) && (150..350).contains(&y) {
                    v = [0.6, 0.3, 0.1];
                }
                if x > 600 && (y / 12) % 2 == 0 {
                    v = [0.02, 0.02, 0.02];
                }
                clean.data[i..i + 3].copy_from_slice(&v);
            }
        }
        let mut noisy = clean.clone();
        let mut seed = 12345u64;
        let mut gauss = || {
            let mut u = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 + 0.5) / (1u64 << 24) as f32
            };
            let (a, b) = (u(), u());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        };
        for v in &mut noisy.data {
            *v = from_work(to_work(*v) + sd * gauss());
        }
        (clean, noisy)
    }

    fn mse(a: &RgbF, b: &RgbF) -> f32 {
        a.data.iter().zip(&b.data).map(|(x, y)| (to_work(*x) - to_work(*y)).powi(2)).sum::<f32>() / a.data.len() as f32
    }

    #[test]
    fn noise_is_measured() {
        let (clean, noisy) = scene(0.01);
        let n = measure_noise(&noisy);
        // luma of independent channel noise: sd * sqrt(1/16 + 1/4 + 1/16)
        let want = 0.01 * 0.375f32.sqrt();
        let got = n.sigma[0][3..8].iter().sum::<f32>() / 5.0;
        assert!((got / want - 1.0).abs() < 0.2, "luma noise {got} vs {want}");
        assert!(measure_noise(&clean).sigma[0].iter().all(|v| *v < 0.001), "{:?}", measure_noise(&clean).sigma[0]);
        assert_eq!(n.auto_amount().0, 1.0, "noise this strong is cleaned fully");
        assert_eq!(measure_noise(&clean).auto_amount(), (0.0, 0.0));
    }

    #[test]
    fn auto_noise_reduction_cleans_noisy_and_leaves_clean_alone() {
        let (clean, noisy) = scene(0.012);
        let mut d = noisy.clone();
        denoise(&mut d, None, true, 0.0, 0.0);
        let (before, after) = (mse(&noisy, &clean), mse(&d, &clean));
        eprintln!("error {before} -> {after}");
        assert!(after < before / 1.6, "error {before} -> {after}");
        // average brightness kept
        let mean = |i: &RgbF| i.data.iter().sum::<f32>() / i.data.len() as f32;
        assert!((mean(&d) / mean(&clean) - 1.0).abs() < 0.03, "{} vs {}", mean(&d), mean(&clean));
        let mut c = clean.clone();
        denoise(&mut c, None, true, 0.0, 0.0);
        assert_eq!(c.data, clean.data, "a clean image is not touched");
        // the manual sliders still work on it
        let mut m = clean.clone();
        denoise(&mut m, None, false, 50.0, 50.0);
        assert!(m.data != clean.data);
    }

    #[test]
    fn noise_of_a_smaller_copy_keeps_its_level() {
        let (_, noisy) = scene(0.01);
        let n = measure_noise(&noisy);
        let s = n.downscaled(3.0);
        assert!(s.sigma[0][5] < n.sigma[0][5]);
        assert!((s.luma_level() - n.luma_level()).abs() < 1e-6);
        assert_eq!(s.auto_amount(), n.auto_amount());
        let g = n.with_gain(4.0);
        assert!(g.luma_level() > n.luma_level() * 1.5, "brightening shows more noise");
    }
}
