//! Faces: detection with YuNet (OpenCV Zoo, MIT licence, compiled into the binary), plus per-face
//! focus and an eyes-open estimate.
//!
//! The eyes check is a measurement, not a trained classifier: an open eye shows a dark iris that is
//! tall relative to the eye opening, a closed eye only a thin line of lashes. It is reliable on
//! portraits and gets unsure on small faces, so faces whose eyes are under ~14 px apart are skipped.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use tract_onnx::prelude::*;

const MODEL: &[u8] = include_bytes!("../models/yunet.onnx");
/// SFace (OpenCV Zoo, Apache-2.0): 128-number face descriptors for recognising people.
const SFACE: &[u8] = include_bytes!("../models/sface.onnx");
const SIDE: usize = 640;
const MIN_SCORE: f32 = 0.6;

type Model = std::sync::Arc<TypedRunnableModel>;

fn model() -> Option<&'static Model> {
    static M: OnceLock<Option<Model>> = OnceLock::new();
    M.get_or_init(|| {
        let build = || -> TractResult<Model> {
            tract_onnx::onnx()
                .model_for_read(&mut std::io::Cursor::new(MODEL))?
                .with_input_fact(0, f32::fact([1, 3, SIDE, SIDE]).into())?
                .into_optimized()?
                .into_runnable()
        };
        match build() {
            Ok(m) => Some(m),
            Err(e) => {
                log::warn!("face model unavailable: {e:#}");
                None
            }
        }
    })
    .as_ref()
}

fn sface() -> Option<&'static Model> {
    static M: OnceLock<Option<Model>> = OnceLock::new();
    M.get_or_init(|| {
        let build = || -> TractResult<Model> {
            tract_onnx::onnx()
                .model_for_read(&mut std::io::Cursor::new(SFACE))?
                .with_input_fact(0, f32::fact([1, 3, 112, 112]).into())?
                .into_optimized()?
                .into_runnable()
        };
        match build() {
            Ok(m) => Some(m),
            Err(e) => {
                log::warn!("face recognition model unavailable: {e:#}");
                None
            }
        }
    })
    .as_ref()
}

/// Where SFace expects the five landmarks in its 112x112 input.
const TEMPLATE: [[f32; 2]; 5] = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

/// Similarity transform (scale, rotation, shift) taking `src` onto `dst` in the least-squares sense.
fn similarity(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> (f32, f32, f32, f32) {
    let ms = src.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / 5.0, a[1] + p[1] / 5.0]);
    let md = dst.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / 5.0, a[1] + p[1] / 5.0]);
    let (mut a, mut b, mut n) = (0f32, 0f32, 0f32);
    for (p, q) in src.iter().zip(dst) {
        let (x, y) = (p[0] - ms[0], p[1] - ms[1]);
        let (u, v) = (q[0] - md[0], q[1] - md[1]);
        a += x * u + y * v;
        b += x * v - y * u;
        n += x * x + y * y;
    }
    let (c, s) = if n > 0.0 { (a / n, b / n) } else { (1.0, 0.0) };
    let tx = md[0] - (c * ms[0] - s * ms[1]);
    let ty = md[1] - (s * ms[0] + c * ms[1]);
    (c, s, tx, ty)
}

/// Unit-length 128-number descriptor of the face with landmarks `lm` (pixels of `img`).
fn embed(img: &image::RgbImage, lm: &[[f32; 2]; 5]) -> Option<Vec<f32>> {
    let m = sface()?;
    let (c, s, tx, ty) = similarity(lm, &TEMPLATE);
    let det = c * c + s * s;
    if det <= 0.0 {
        return None;
    }
    let (w, h) = (img.width() as f32, img.height() as f32);
    let sample = |x: f32, y: f32, ch: usize| -> f32 {
        let x = x.clamp(0.0, w - 1.001);
        let y = y.clamp(0.0, h - 1.001);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let g = |xx: f32, yy: f32| img.get_pixel(xx as u32, yy as u32)[ch] as f32;
        let top = g(x0, y0) * (1.0 - fx) + g(x0 + 1.0, y0) * fx;
        let bot = g(x0, y0 + 1.0) * (1.0 - fx) + g(x0 + 1.0, y0 + 1.0) * fx;
        top * (1.0 - fy) + bot * fy
    };
    let input = tract_ndarray::Array4::from_shape_fn((1, 3, 112, 112), |(_, ch, v, u)| {
        // output pixel -> source pixel through the inverse transform (input is RGB, 0..255)
        let (du, dv) = (u as f32 - tx, v as f32 - ty);
        let x = (c * du + s * dv) / det;
        let y = (-s * du + c * dv) / det;
        sample(x, y, ch)
    });
    let out = m.run(tvec!(Tensor::from(input).into())).ok()?;
    let v = out[0].to_plain_array_view::<f32>().ok()?;
    let mut e: Vec<f32> = v.iter().copied().collect();
    let n = e.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n <= 0.0 {
        return None;
    }
    e.iter_mut().for_each(|x| *x /= n);
    Some(e)
}

/// Above this cosine similarity two faces are taken to be the same person.
pub const SAME_PERSON: f32 = 0.4;

/// Cosine similarity of two descriptors.
pub fn similarity_of(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Face {
    /// box, as fractions of the image (x, y, w, h)
    pub rect: [f32; 4],
    pub score: f32,
    /// eye centres (the subject's right, then left), as fractions of the image
    pub eyes: [[f32; 2]; 2],
    /// focus inside the face box (same scale as `Metrics::sharp_peak`)
    pub sharp: f32,
    /// 0 = closed .. 1 = open, for the less open eye; `None` when the face is too small to tell
    pub eyes_open: Option<f32>,
    /// descriptor for recognising the person (empty when the face is too small)
    #[serde(default)]
    pub embed: Vec<f32>,
}

impl Face {
    pub fn eyes_closed(&self) -> bool {
        self.eyes_open.is_some_and(|o| o < 0.35)
    }
    pub fn area(&self) -> f32 {
        self.rect[2] * self.rect[3]
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let u = a[2] * a[3] + b[2] * b[3] - inter;
    if u > 0.0 { inter / u } else { 0.0 }
}

/// Raw detections in pixel coordinates of `img`: (score, box, five landmarks).
fn detect_raw(img: &image::RgbImage) -> Vec<(f32, [f32; 4], [[f32; 2]; 5])> {
    let Some(m) = model() else { return Vec::new() };
    let (w, h) = (img.width() as f32, img.height() as f32);
    if w < 32.0 || h < 32.0 {
        return Vec::new();
    }
    let s = SIDE as f32 / w.max(h);
    let (rw, rh) = ((w * s).round().max(1.0) as u32, (h * s).round().max(1.0) as u32);
    let small = image::imageops::resize(img, rw, rh, image::imageops::FilterType::Triangle);
    // letterboxed, BGR, 0..255
    let input = tract_ndarray::Array4::from_shape_fn((1, 3, SIDE, SIDE), |(_, c, y, x)| {
        if (x as u32) < rw && (y as u32) < rh { small.get_pixel(x as u32, y as u32)[2 - c] as f32 } else { 0.0 }
    });
    let Ok(out) = m.run(tvec!(Tensor::from(input).into())) else { return Vec::new() };
    let mut found = Vec::new();
    // outputs: cls_8,16,32, obj_8,16,32, bbox_8,16,32, kps_8,16,32
    for (si, stride) in [8usize, 16, 32].into_iter().enumerate() {
        let (Ok(cls), Ok(obj), Ok(bb), Ok(kp)) = (
            out[si].to_plain_array_view::<f32>(),
            out[3 + si].to_plain_array_view::<f32>(),
            out[6 + si].to_plain_array_view::<f32>(),
            out[9 + si].to_plain_array_view::<f32>(),
        ) else {
            continue;
        };
        let (cls, obj, bb, kp) = (cls.as_slice().unwrap_or(&[]), obj.as_slice().unwrap_or(&[]), bb.as_slice().unwrap_or(&[]), kp.as_slice().unwrap_or(&[]));
        let cols = SIDE / stride;
        let st = stride as f32;
        for i in 0..cls.len().min(obj.len()) {
            let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
            if score < MIN_SCORE || bb.len() < (i + 1) * 4 || kp.len() < (i + 1) * 10 {
                continue;
            }
            let (r, c) = ((i / cols) as f32, (i % cols) as f32);
            let cx = (c + bb[i * 4]) * st;
            let cy = (r + bb[i * 4 + 1]) * st;
            let bw = bb[i * 4 + 2].exp() * st;
            let bh = bb[i * 4 + 3].exp() * st;
            let rect = [(cx - bw / 2.0) / s, (cy - bh / 2.0) / s, bw / s, bh / s];
            let mut lm = [[0f32; 2]; 5];
            for (j, l) in lm.iter_mut().enumerate() {
                *l = [(kp[i * 10 + 2 * j] + c) * st / s, (kp[i * 10 + 2 * j + 1] + r) * st / s];
            }
            found.push((score, rect, lm));
        }
    }
    // non-maximum suppression
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut keep: Vec<(f32, [f32; 4], [[f32; 2]; 5])> = Vec::new();
    for f in found {
        if keep.iter().all(|k| iou(&k.1, &f.1) < 0.3) {
            keep.push(f);
        }
    }
    keep.truncate(20);
    keep
}

fn lum(img: &image::RgbImage, x: i64, y: i64) -> f32 {
    let x = x.clamp(0, img.width() as i64 - 1) as u32;
    let y = y.clamp(0, img.height() as i64 - 1) as u32;
    let p = img.get_pixel(x, y);
    (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0
}

/// Laplacian variance inside a box (×1e4, like the frame metrics).
fn sharpness(img: &image::RgbImage, r: [f32; 4]) -> f32 {
    let (x0, y0) = (r[0].max(1.0) as i64, r[1].max(1.0) as i64);
    let x1 = ((r[0] + r[2]) as i64).min(img.width() as i64 - 2);
    let y1 = ((r[1] + r[3]) as i64).min(img.height() as i64 - 2);
    let (mut s, mut s2, mut n) = (0f64, 0f64, 0f64);
    for y in y0..y1 {
        for x in x0..x1 {
            let v = (4.0 * lum(img, x, y) - lum(img, x - 1, y) - lum(img, x + 1, y) - lum(img, x, y - 1) - lum(img, x, y + 1)) as f64;
            s += v;
            s2 += v * v;
            n += 1.0;
        }
    }
    if n < 16.0 { 0.0 } else { ((s2 / n - (s / n).powi(2)) * 1e4) as f32 }
}

/// How tall the dark iris/lash region is within the eye opening: ~0.5+ open, ~0.2 closed.
/// The open/closed eye network (`eyes.onnx` in the models folder), when installed.
pub fn eye_model() -> Option<std::sync::Arc<crate::brain::Loaded>> {
    static M: OnceLock<Option<std::sync::Arc<crate::brain::Loaded>>> = OnceLock::new();
    M.get_or_init(|| {
        crate::brain::models_dir().join("eyes.onnx").exists().then(|| crate::brain::load_stem("eyes", crate::brain::Size::Fast).inspect_err(|e| log::warn!("eye model: {e:#}")).ok()).flatten().map(std::sync::Arc::new)
    })
    .clone()
}

/// Which eye check measured the faces (part of the cache keys of measured photos).
pub fn eye_check_version() -> String {
    eye_model().map(|m| m.manifest.version.clone()).unwrap_or_else(|| "heuristic".into())
}

/// Chance that the eye at `eye` is open: a square of half the eye distance around it, to the network.
fn eye_open(m: &crate::brain::Loaded, img: &image::RgbImage, eye: [f32; 2], d: f32) -> Option<f32> {
    let h = 0.25 * d;
    let (x0, y0) = ((eye[0] - h).max(0.0) as u32, (eye[1] - h).max(0.0) as u32);
    let side = (2.0 * h).ceil() as u32;
    if x0 + side > img.width() || y0 + side > img.height() || side < 6 {
        return None;
    }
    let crop = image::imageops::crop_imm(img, x0, y0, side, side).to_image();
    m.embed(&crop).ok()?.first().copied().filter(|v| v.is_finite())
}

fn eye_extent(img: &image::RgbImage, eye: [f32; 2], d: f32) -> f32 {
    let (hw, hh) = (0.22 * d, 0.16 * d);
    // skin reference from the cheek just below the eye
    let mut cheek = Vec::new();
    for y in (eye[1] + 0.3 * d) as i64..=(eye[1] + 0.45 * d) as i64 {
        for x in (eye[0] - 0.12 * d) as i64..=(eye[0] + 0.12 * d) as i64 {
            cheek.push(lum(img, x, y));
        }
    }
    if cheek.is_empty() {
        return 1.0;
    }
    cheek.sort_by(|a, b| a.total_cmp(b));
    let skin = cheek[cheek.len() / 2];
    let (x0, x1) = ((eye[0] - hw) as i64, (eye[0] + hw) as i64);
    let (y0, y1) = ((eye[1] - hh) as i64, (eye[1] + hh) as i64);
    let rows = (y1 - y0).max(1);
    let cw = x1 - x0;
    let (cx0, cx1) = (x0 + cw / 4, x0 + 3 * cw / 4);
    let mut first = None;
    let mut last = None;
    for y in y0..y1 {
        let dark = (cx0..cx1).filter(|&x| lum(img, x, y) < skin * 0.55).count();
        if dark as f32 > 0.08 * (cx1 - cx0).max(1) as f32 {
            first.get_or_insert(y);
            last = Some(y);
        }
    }
    match (first, last) {
        (Some(a), Some(b)) => (b - a + 1) as f32 / rows as f32,
        _ => 0.0,
    }
}

/// Faces in an 8-bit preview, largest first.
pub fn detect(img: &image::RgbImage) -> Vec<Face> {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let mut faces: Vec<Face> = detect_raw(img)
        .into_iter()
        .map(|(score, r, lm)| {
            let d = ((lm[0][0] - lm[1][0]).powi(2) + (lm[0][1] - lm[1][1]).powi(2)).sqrt();
            let eyes_open = match eye_model() {
                // the eye network: closed only when both eyes look closed; too small to tell: no answer
                Some(m) => (d >= 20.0)
                    .then(|| match (eye_open(&m, img, lm[0], d), eye_open(&m, img, lm[1], d)) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (a, b) => a.or(b),
                    })
                    .flatten(),
                None if d >= 14.0 => {
                    let a = eye_extent(img, lm[0], d);
                    let b = eye_extent(img, lm[1], d);
                    Some(((a.min(b) - 0.2) / 0.3).clamp(0.0, 1.0))
                }
                None => None,
            };
            Face {
                rect: [r[0] / w, r[1] / h, r[2] / w, r[3] / h],
                score,
                eyes: [[lm[0][0] / w, lm[0][1] / h], [lm[1][0] / w, lm[1][1] / h]],
                sharp: sharpness(img, r),
                eyes_open,
                embed: if d >= 18.0 { embed(img, &lm).unwrap_or_default() } else { Vec::new() },
            }
        })
        .collect();
    faces.sort_by(|a, b| b.area().total_cmp(&a.area()));
    faces
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth "face": no network should fire on a plain gradient.
    #[test]
    fn no_faces_in_a_gradient() {
        let img = image::RgbImage::from_fn(400, 300, |x, y| image::Rgb([(x / 2) as u8, (y / 2) as u8, 128]));
        assert!(detect(&img).is_empty());
    }

    #[test]
    fn eye_extent_tells_open_from_closed() {
        // skin-coloured patch with either a tall dark iris or a thin dark line
        let skin = image::Rgb([210, 170, 150]);
        let mut open = image::RgbImage::from_pixel(200, 200, skin);
        let mut closed = open.clone();
        for y in 0..200u32 {
            for x in 0..200u32 {
                let (dx, dy) = (x as f32 - 100.0, y as f32 - 100.0);
                if dx * dx + dy * dy < 9.0 * 9.0 {
                    open.put_pixel(x, y, image::Rgb([40, 30, 25]));
                }
                if dy.abs() < 1.5 && dx.abs() < 18.0 {
                    closed.put_pixel(x, y, image::Rgb([40, 30, 25]));
                }
            }
        }
        let d = 70.0;
        assert!(eye_extent(&open, [100.0, 100.0], d) > 0.45);
        assert!(eye_extent(&closed, [100.0, 100.0], d) < 0.25);
    }

    /// Run with STILLSCRAFT_FACE_OPEN=<photo, eyes open>, optionally STILLSCRAFT_FACE_CLOSED (same
    /// person, eyes closed), STILLSCRAFT_FACE_SAME (same person, other shot) and
    /// STILLSCRAFT_FACE_OTHER (someone else).
    #[test]
    #[ignore]
    fn sample_photos() {
        let load = |k: &str| std::env::var(k).ok().map(|p| detect(&image::open(p).unwrap().to_rgb8()));
        let open = load("STILLSCRAFT_FACE_OPEN").unwrap();
        assert!(!open.is_empty() && !open[0].eyes_closed() && open[0].embed.len() == 128);
        if let Some(c) = load("STILLSCRAFT_FACE_CLOSED") {
            assert!(c[0].eyes_closed(), "{:?}", c[0].eyes_open);
        }
        if let Some(f) = load("STILLSCRAFT_FACE_SAME") {
            let sim = similarity_of(&open[0].embed, &f[0].embed);
            println!("same: {sim}");
            assert!(sim > SAME_PERSON);
        }
        if let Some(f) = load("STILLSCRAFT_FACE_OTHER") {
            let sim = f.iter().map(|g| similarity_of(&open[0].embed, &g.embed)).fold(0.0, f32::max);
            println!("other: {sim} over {} faces", f.len());
            assert!(sim < SAME_PERSON);
        }
    }
}
