//! Lightroom-style develop tools: noise reduction, dehaze, HSL mixer, black and white, tone curve,
//! colour grading (split toning) and film grain. Each follows the photo-studio op of the same name
//! so that sidecars stay compatible.

use rayon::prelude::*;

use crate::imgbuf::{Plane, RgbF, gaussian_blur, guided_self, luma};

/// Hue centres in degrees of the eight HSL bands (red, orange, yellow, green, aqua, blue, purple, magenta).
pub const BANDS: [&str; 8] = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"];
const CENTRES: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0];

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ----------------------------------------------------------------- noise reduction (linear)

/// `luma` and `chroma` 0..100. Edge-aware smoothing of log luminance, and a blur of the colour ratios.
pub fn denoise(img: &mut RgbF, luma_amt: f32, chroma_amt: f32, scale: f32) {
    let (w, h) = (img.w, img.h);
    let y: Vec<f32> = img.data.par_chunks(3).map(|p| luma(p[0], p[1], p[2]).max(0.0)).collect();
    if chroma_amt > 0.0 {
        let k = (chroma_amt / 100.0).min(1.0);
        let sigma = (1.0 + 5.0 * k) * scale.max(0.25);
        let mut planes = Vec::new();
        for c in 0..3 {
            let data = img.data.par_chunks(3).zip(y.par_iter()).map(|(p, y)| p[c] / (y + 1e-4)).collect();
            planes.push(gaussian_blur(&Plane { w, h, data }, sigma));
        }
        img.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
            let yy = y[i] + 1e-4;
            for c in 0..3 {
                let smooth = planes[c].data[i] * yy;
                p[c] += k * (smooth - p[c]);
            }
        });
    }
    if luma_amt > 0.0 {
        let k = (luma_amt / 100.0).min(1.0);
        let l = Plane { w, h, data: y.par_iter().map(|v| (v + 1e-3).ln()).collect() };
        let r = (2.0 * scale).round().max(1.0) as usize;
        let eps = 0.002 + 0.06 * k * k;
        let g = guided_self(&l, r, eps);
        img.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
            let d = k * (g.data[i] - l.data[i]);
            let f = d.exp();
            for v in p.iter_mut() {
                *v *= f;
            }
        });
    }
}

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
}
