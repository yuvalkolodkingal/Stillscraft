//! Float RGB images and the small set of pixel operations everything else builds on.

use rayon::prelude::*;
use std::sync::OnceLock;

/// Interleaved RGB, f32 per channel, row-major.
#[derive(Clone, Debug, Default)]
pub struct RgbF {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

/// One float channel.
#[derive(Clone, Debug, Default)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Plane {
    pub fn new(w: usize, h: usize, v: f32) -> Plane {
        Plane { w, h, data: vec![v; w * h] }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }
    /// Bilinear sample at continuous pixel coordinates (clamped at the borders).
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.w - 1) as f32);
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let a = self.at(x0, y0) * (1.0 - fx) + self.at(x1, y0) * fx;
        let b = self.at(x0, y1) * (1.0 - fx) + self.at(x1, y1) * fx;
        a * (1.0 - fy) + b * fy
    }
    /// Bilinear resize to `w` x `h`.
    pub fn resized(&self, w: usize, h: usize) -> Plane {
        if w == self.w && h == self.h {
            return self.clone();
        }
        let sx = self.w as f32 / w as f32;
        let sy = self.h as f32 / h as f32;
        let mut out = Plane::new(w, h, 0.0);
        out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let fy = (y as f32 + 0.5) * sy - 0.5;
            for (x, v) in row.iter_mut().enumerate() {
                *v = self.sample((x as f32 + 0.5) * sx - 0.5, fy);
            }
        });
        out
    }
}

impl RgbF {
    pub fn new(w: usize, h: usize) -> RgbF {
        RgbF { w, h, data: vec![0.0; w * h * 3] }
    }
    #[inline]
    pub fn px(&self, x: usize, y: usize) -> [f32; 3] {
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn luminance(&self) -> Plane {
        let mut p = Plane::new(self.w, self.h, 0.0);
        p.data.par_iter_mut().zip(self.data.par_chunks(3)).for_each(|(o, c)| *o = luma(c[0], c[1], c[2]));
        p
    }

    /// Area-averaging downscale so the long edge is at most `max_edge` (never upscales).
    pub fn downscaled(&self, max_edge: usize) -> RgbF {
        let long = self.w.max(self.h);
        if long <= max_edge || max_edge == 0 {
            return self.clone();
        }
        let s = max_edge as f64 / long as f64;
        let nw = ((self.w as f64 * s).round() as usize).max(1);
        let nh = ((self.h as f64 * s).round() as usize).max(1);
        self.resized_area(nw, nh)
    }

    /// Box-filter (area) resample to an exact size; good for any downscale ratio.
    pub fn resized_area(&self, nw: usize, nh: usize) -> RgbF {
        let mut out = RgbF::new(nw, nh);
        let sx = self.w as f64 / nw as f64;
        let sy = self.h as f64 / nh as f64;
        out.data.par_chunks_mut(nw * 3).enumerate().for_each(|(oy, row)| {
            let y0 = oy as f64 * sy;
            let y1 = ((oy + 1) as f64 * sy).min(self.h as f64);
            for ox in 0..nw {
                let x0 = ox as f64 * sx;
                let x1 = ((ox + 1) as f64 * sx).min(self.w as f64);
                let mut acc = [0f64; 3];
                let mut wsum = 0f64;
                let mut y = y0.floor() as usize;
                while (y as f64) < y1 {
                    let wy = ((y + 1) as f64).min(y1) - (y as f64).max(y0);
                    let mut x = x0.floor() as usize;
                    while (x as f64) < x1 {
                        let wx = ((x + 1) as f64).min(x1) - (x as f64).max(x0);
                        let wgt = wx * wy;
                        let i = (y * self.w + x) * 3;
                        acc[0] += self.data[i] as f64 * wgt;
                        acc[1] += self.data[i + 1] as f64 * wgt;
                        acc[2] += self.data[i + 2] as f64 * wgt;
                        wsum += wgt;
                        x += 1;
                    }
                    y += 1;
                }
                let o = ox * 3;
                let inv = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };
                row[o] = (acc[0] * inv) as f32;
                row[o + 1] = (acc[1] * inv) as f32;
                row[o + 2] = (acc[2] * inv) as f32;
            }
        });
        out
    }

    /// Rotate by `turns` x 90 degrees clockwise.
    pub fn rotated90(&self, turns: u8) -> RgbF {
        let t = turns % 4;
        if t == 0 {
            return self.clone();
        }
        let (nw, nh) = if t % 2 == 1 { (self.h, self.w) } else { (self.w, self.h) };
        let mut out = RgbF::new(nw, nh);
        out.data.par_chunks_mut(nw * 3).enumerate().for_each(|(y, row)| {
            for x in 0..nw {
                let (sx, sy) = match t {
                    1 => (y, self.h - 1 - x),
                    2 => (self.w - 1 - x, self.h - 1 - y),
                    _ => (self.w - 1 - y, x),
                };
                let p = self.px(sx, sy);
                row[x * 3..x * 3 + 3].copy_from_slice(&p);
            }
        });
        out
    }

    pub fn flipped_h(&self) -> RgbF {
        let mut out = self.clone();
        out.data.par_chunks_mut(self.w * 3).for_each(|row| {
            let w = row.len() / 3;
            for x in 0..w / 2 {
                for c in 0..3 {
                    row.swap(x * 3 + c, (w - 1 - x) * 3 + c);
                }
            }
        });
        out
    }

    pub fn flipped_v(&self) -> RgbF {
        let mut out = RgbF::new(self.w, self.h);
        let rl = self.w * 3;
        out.data.par_chunks_mut(rl).enumerate().for_each(|(y, row)| {
            let sy = self.h - 1 - y;
            row.copy_from_slice(&self.data[sy * rl..(sy + 1) * rl]);
        });
        out
    }

    /// Apply an EXIF orientation value (1..8).
    pub fn oriented(self, orientation: u16) -> RgbF {
        match orientation {
            2 => self.flipped_h(),
            3 => self.rotated90(2),
            4 => self.flipped_v(),
            5 => self.rotated90(1).flipped_h(),
            6 => self.rotated90(1),
            7 => self.rotated90(3).flipped_h(),
            8 => self.rotated90(3),
            _ => self,
        }
    }

    /// Rotate by `deg` (counter-clockwise positive) around the centre with bilinear sampling,
    /// then crop to the largest axis-aligned rectangle of the original aspect that has no empty
    /// corners. Returns the image unchanged for |deg| < 0.01.
    pub fn straightened(&self, deg: f32) -> RgbF {
        if deg.abs() < 0.01 {
            return self.clone();
        }
        let (w, h) = (self.w as f32, self.h as f32);
        let a = deg.to_radians();
        let (s, c) = (a.sin().abs(), a.cos().abs());
        // largest same-aspect rectangle inside the rotated frame
        let scale = 1.0 / (c + s * (w / h).max(h / w));
        let nw = ((w * scale).floor() as usize).max(1);
        let nh = ((h * scale).floor() as usize).max(1);
        let (sa, ca) = a.sin_cos();
        let mut out = RgbF::new(nw, nh);
        let (cx, cy) = (w / 2.0, h / 2.0);
        let (ncx, ncy) = (nw as f32 / 2.0, nh as f32 / 2.0);
        out.data.par_chunks_mut(nw * 3).enumerate().for_each(|(y, row)| {
            for x in 0..nw {
                let dx = x as f32 + 0.5 - ncx;
                let dy = y as f32 + 0.5 - ncy;
                let sx = ca * dx - sa * dy + cx - 0.5;
                let sy = sa * dx + ca * dy + cy - 0.5;
                let p = self.sample(sx, sy);
                row[x * 3..x * 3 + 3].copy_from_slice(&p);
            }
        });
        out
    }

    pub fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        let x = x.clamp(0.0, (self.w - 1) as f32);
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let p00 = self.px(x0, y0);
        let p10 = self.px(x1, y0);
        let p01 = self.px(x0, y1);
        let p11 = self.px(x1, y1);
        let mut o = [0.0; 3];
        for c in 0..3 {
            let a = p00[c] * (1.0 - fx) + p10[c] * fx;
            let b = p01[c] * (1.0 - fx) + p11[c] * fx;
            o[c] = a * (1.0 - fy) + b * fy;
        }
        o
    }

    /// Crop to a normalised rectangle [x, y, w, h].
    pub fn cropped(&self, r: [f32; 4]) -> RgbF {
        let x0 = ((r[0].clamp(0.0, 1.0) * self.w as f32).round() as usize).min(self.w - 1);
        let y0 = ((r[1].clamp(0.0, 1.0) * self.h as f32).round() as usize).min(self.h - 1);
        let cw = ((r[2].clamp(0.0, 1.0) * self.w as f32).round() as usize).clamp(1, self.w - x0);
        let ch = ((r[3].clamp(0.0, 1.0) * self.h as f32).round() as usize).clamp(1, self.h - y0);
        let mut out = RgbF::new(cw, ch);
        out.data.par_chunks_mut(cw * 3).enumerate().for_each(|(y, row)| {
            let s = ((y0 + y) * self.w + x0) * 3;
            row.copy_from_slice(&self.data[s..s + cw * 3]);
        });
        out
    }

    /// Linear sRGB from 8-bit sRGB-encoded RGB.
    pub fn from_srgb8(w: usize, h: usize, rgb: &[u8]) -> RgbF {
        let lut = srgb8_to_linear_lut();
        let data = rgb.par_iter().map(|&v| lut[v as usize]).collect();
        RgbF { w, h, data }
    }

    /// Linear sRGB from 16-bit sRGB-encoded RGB.
    pub fn from_srgb16(w: usize, h: usize, rgb: &[u16]) -> RgbF {
        let data = rgb.par_iter().map(|&v| srgb_to_linear(v as f32 / 65535.0)).collect();
        RgbF { w, h, data }
    }

    /// Linear sRGB from a decoded raster image (assumed sRGB-encoded unless float).
    pub fn from_dynamic(img: &image::DynamicImage) -> RgbF {
        use image::DynamicImage as D;
        let (w, h) = (img.width() as usize, img.height() as usize);
        match img {
            D::ImageRgb16(_) | D::ImageRgba16(_) | D::ImageLuma16(_) | D::ImageLumaA16(_) => {
                RgbF::from_srgb16(w, h, img.to_rgb16().as_raw())
            }
            D::ImageRgb32F(_) | D::ImageRgba32F(_) => {
                // float sources (EXR) are scene-linear already
                RgbF { w, h, data: img.to_rgb32f().into_raw() }
            }
            _ => RgbF::from_srgb8(w, h, img.to_rgb8().as_raw()),
        }
    }
}

#[inline]
pub fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

pub fn srgb8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut l = [0.0; 256];
        for (i, v) in l.iter_mut().enumerate() {
            *v = srgb_to_linear(i as f32 / 255.0);
        }
        l
    })
}

/// Fast linear (0..1) -> sRGB 8-bit through a 4096-entry table.
pub fn linear_to_srgb8(v: f32) -> u8 {
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    let lut = LUT.get_or_init(|| (0..=4095).map(|i| (linear_to_srgb(i as f32 / 4095.0) * 255.0 + 0.5) as u8).collect());
    lut[(v.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize]
}

// ------------------------------------------------------------------ blurs and the guided filter

/// Running-sum box blur of radius `r` along rows then columns (edges clamp).
pub fn box_blur(p: &Plane, r: usize) -> Plane {
    if r == 0 {
        return p.clone();
    }
    let (w, h) = (p.w, p.h);
    let mut tmp = Plane::new(w, h, 0.0);
    tmp.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src = &p.data[y * w..(y + 1) * w];
        blur_line(src, row, r);
    });
    // columns: transpose, blur rows, transpose back (cache-friendly in both passes)
    let t = transpose(&tmp);
    let mut t2 = Plane::new(t.w, t.h, 0.0);
    t2.data.par_chunks_mut(t.w).enumerate().for_each(|(y, row)| {
        blur_line(&t.data[y * t.w..(y + 1) * t.w], row, r);
    });
    let out = transpose(&t2);
    out
}

pub fn transpose(p: &Plane) -> Plane {
    const B: usize = 32;
    let (w, h) = (p.w, p.h);
    let mut out = Plane::new(h, w, 0.0);
    // each output row-block (B source columns) is written by one task
    out.data.par_chunks_mut(h * B).enumerate().for_each(|(bx, chunk)| {
        let x0 = bx * B;
        let xs = chunk.len() / h;
        for y0 in (0..h).step_by(B) {
            for x in 0..xs {
                for y in y0..(y0 + B).min(h) {
                    chunk[x * h + y] = p.data[y * w + x0 + x];
                }
            }
        }
    });
    out
}

fn blur_line(src: &[f32], dst: &mut [f32], r: usize) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let r = r.min(n.saturating_sub(1)).max(1);
    let norm = 1.0 / (2 * r + 1) as f64;
    let get = |i: isize| -> f64 { src[i.clamp(0, n as isize - 1) as usize] as f64 };
    let mut acc: f64 = (-(r as isize)..=(r as isize)).map(get).sum();
    for (i, d) in dst.iter_mut().enumerate() {
        *d = (acc * norm) as f32;
        let i = i as isize;
        acc += get(i + r as isize + 1) - get(i - r as isize);
    }
}

/// Three box passes approximate a Gaussian of standard deviation `sigma`.
pub fn gaussian_blur(p: &Plane, sigma: f32) -> Plane {
    if sigma < 0.5 {
        return p.clone();
    }
    // radius per pass for 3 passes: sigma^2 = 3 * r(r+1)/3
    let r = (((sigma * sigma) + 0.25).sqrt() - 0.5).round().max(1.0) as usize;
    box_blur(&box_blur(&box_blur(p, r), r), r)
}

/// Self-guided filter (He et al.): an edge-preserving smoothing of `p` with radius `r` and
/// regularisation `eps` (in the units of `p` squared).
pub fn guided_self(p: &Plane, r: usize, eps: f32) -> Plane {
    let mean = box_blur(p, r);
    let sq = Plane { w: p.w, h: p.h, data: p.data.par_iter().map(|v| v * v).collect() };
    let mean_sq = box_blur(&sq, r);
    let mut a = Plane::new(p.w, p.h, 0.0);
    let mut b = Plane::new(p.w, p.h, 0.0);
    a.data
        .par_iter_mut()
        .zip(b.data.par_iter_mut())
        .zip(mean.data.par_iter().zip(mean_sq.data.par_iter()))
        .for_each(|((a, b), (&m, &ms))| {
            let var = (ms - m * m).max(0.0);
            *a = var / (var + eps);
            *b = m - *a * m;
        });
    let ma = box_blur(&a, r);
    let mb = box_blur(&b, r);
    Plane {
        w: p.w,
        h: p.h,
        data: p.data.par_iter().zip(ma.data.par_iter().zip(mb.data.par_iter())).map(|(i, (a, b))| a * i + b).collect(),
    }
}

/// Guided filter of `p` with a separate guide `g` (both planes the same size).
pub fn guided(g: &Plane, p: &Plane, r: usize, eps: f32) -> Plane {
    let mg = box_blur(g, r);
    let mp = box_blur(p, r);
    let gp = Plane { w: p.w, h: p.h, data: g.data.par_iter().zip(p.data.par_iter()).map(|(a, b)| a * b).collect() };
    let gg = Plane { w: p.w, h: p.h, data: g.data.par_iter().map(|a| a * a).collect() };
    let mgp = box_blur(&gp, r);
    let mgg = box_blur(&gg, r);
    let n = p.w * p.h;
    let mut a = Plane::new(p.w, p.h, 0.0);
    let mut b = Plane::new(p.w, p.h, 0.0);
    a.data.par_iter_mut().zip(b.data.par_iter_mut()).enumerate().for_each(|(i, (a, b))| {
        let cov = mgp.data[i] - mg.data[i] * mp.data[i];
        let var = (mgg.data[i] - mg.data[i] * mg.data[i]).max(0.0);
        *a = cov / (var + eps);
        *b = mp.data[i] - *a * mg.data[i];
    });
    let _ = n;
    let ma = box_blur(&a, r);
    let mb = box_blur(&b, r);
    Plane {
        w: p.w,
        h: p.h,
        data: g.data.par_iter().zip(ma.data.par_iter().zip(mb.data.par_iter())).map(|(i, (a, b))| a * i + b).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_round_trip() {
        for i in 0..=255u8 {
            let l = srgb8_to_linear_lut()[i as usize];
            assert_eq!(linear_to_srgb8(l), i);
        }
    }

    #[test]
    fn rotate_four_times_is_identity() {
        let mut img = RgbF::new(5, 3);
        for (i, v) in img.data.iter_mut().enumerate() {
            *v = i as f32;
        }
        let r = img.rotated90(1);
        assert_eq!((r.w, r.h), (3, 5));
        let back = r.rotated90(1).rotated90(1).rotated90(1);
        assert_eq!(back.data, img.data);
    }

    #[test]
    fn box_blur_preserves_constant() {
        let p = Plane::new(17, 9, 0.25);
        let b = gaussian_blur(&p, 3.0);
        assert!(b.data.iter().all(|v| (v - 0.25).abs() < 1e-5));
    }

    #[test]
    fn area_downscale_averages() {
        let mut img = RgbF::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                let v = if (x + y) % 2 == 0 { 1.0 } else { 0.0 };
                let i = (y * 4 + x) * 3;
                img.data[i..i + 3].copy_from_slice(&[v, v, v]);
            }
        }
        let d = img.resized_area(2, 2);
        assert!(d.data.iter().all(|v| (v - 0.5).abs() < 1e-6));
    }
}
