//! Opening files: which extensions are photos, fast previews for culling, full decodes for editing.
//!
//! Culling never decodes sensor data: a raw shows the JPEG the camera embedded in it (full size
//! for Canon CR3), and a RAW+JPEG pair shows the camera JPEG. Editing decodes the sensor data with
//! rawler (demosaic, white balance, camera matrix to linear sRGB primaries).

use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, anyhow};
use image::{DynamicImage, ImageDecoder, ImageReader};
use rawler::decoders::RawDecodeParams;
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::rawsource::RawSource;

use crate::imgbuf::RgbF;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Raw,
    Heif,
    Raster,
}

pub const RAW_EXTS: &[&str] = &[
    "cr3", "cr2", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "rwl", "pef", "dng", "srw", "3fr",
    "fff", "iiq", "mos", "mef", "mrw", "erf", "kdc", "dcr", "dcs", "ari", "x3f", "gpr", "cap",
];
pub const HEIF_EXTS: &[&str] = &["heic", "heif", "hif"];
pub const RASTER_EXTS: &[&str] = &["jpg", "jpeg", "jpe", "png", "tif", "tiff", "webp", "bmp", "gif", "exr", "avif", "tga", "qoi"];

pub fn kind_of(path: &Path) -> Option<Kind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if RAW_EXTS.contains(&ext.as_str()) {
        Some(Kind::Raw)
    } else if HEIF_EXTS.contains(&ext.as_str()) {
        Some(Kind::Heif)
    } else if RASTER_EXTS.contains(&ext.as_str()) {
        Some(Kind::Raster)
    } else {
        None
    }
}

pub fn is_jpeg(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
        Some("jpg" | "jpeg" | "jpe")
    )
}

/// An 8-bit sRGB preview, already upright.
pub struct Preview {
    pub img: image::RgbImage,
    /// Pixel size of the full image (for 100 % zoom and info), when known.
    pub full_size: (u32, u32),
}

/// Decode a raster file, upright (EXIF orientation applied).
pub fn decode_raster(bytes: &[u8]) -> anyhow::Result<DynamicImage> {
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut dec = reader.into_decoder()?;
    let orient = dec.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(dec)?;
    img.apply_orientation(orient);
    Ok(img)
}

fn heif_decode(bytes: &[u8]) -> anyhow::Result<DynamicImage> {
    let opts = heic_rs::DecodeOptions::default();
    let im = heic_rs::decode(bytes, &opts).map_err(|e| anyhow!("HEIF: {e:?}"))?;
    let (w, h) = (im.width, im.height);
    let bpp = im.layout.bytes_per_pixel();
    let rgb: Vec<u8> = match bpp {
        3 => im.data,
        4 => im.data.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(),
        1 => im.data.iter().flat_map(|&v| [v, v, v]).collect(),
        n => return Err(anyhow!("HEIF: unsupported pixel layout ({n} bytes per pixel)")),
    };
    let mut rgb = rgb;
    if matches!(im.layout, heic_rs::PixelLayout::Bgr8 | heic_rs::PixelLayout::Bgra8) {
        for p in rgb.chunks_exact_mut(3) {
            p.swap(0, 2);
        }
    }
    let buf = image::RgbImage::from_raw(w, h, rgb).ok_or_else(|| anyhow!("HEIF: bad buffer"))?;
    Ok(DynamicImage::ImageRgb8(buf))
}

/// The orientation stored in a raw's EXIF (1 when unknown).
fn raw_orientation(src: &RawSource) -> u16 {
    let params = RawDecodeParams::default();
    rawler::get_decoder(src)
        .ok()
        .and_then(|d| d.raw_metadata(src, &params).ok())
        .and_then(|m| m.exif.orientation)
        .unwrap_or(1)
}

fn orient_dynamic(img: DynamicImage, o: u16) -> DynamicImage {
    match o {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// The largest JPEG embedded in a raw, upright. `want_full` asks for the full-size one (loupe);
/// otherwise the smaller preview is fine (grid thumbnails).
pub fn raw_embedded(path: &Path, want_full: bool) -> anyhow::Result<DynamicImage> {
    let src = RawSource::new(path).with_context(|| format!("open {}", path.display()))?;
    let dec = rawler::get_decoder(&src).map_err(|e| anyhow!("{e}"))?;
    let params = RawDecodeParams::default();
    let mut img = None;
    if want_full {
        img = dec.full_image(&src, &params).ok().flatten();
    }
    if img.is_none() {
        img = dec.preview_image(&src, &params).ok().flatten();
    }
    if img.is_none() {
        img = dec.full_image(&src, &params).ok().flatten();
    }
    if img.is_none() {
        img = dec.thumbnail_image(&src, &params).ok().flatten();
    }
    let img = img.ok_or_else(|| anyhow!("no embedded preview"))?;
    Ok(orient_dynamic(img, raw_orientation(&src)))
}

/// A preview for culling: fast, upright, at most `max_edge` px on the long side (0 = no limit).
pub fn load_preview(path: &Path, max_edge: u32, want_full: bool) -> anyhow::Result<Preview> {
    let kind = kind_of(path).ok_or_else(|| anyhow!("not a supported image"))?;
    let img = match kind {
        Kind::Raw => match raw_embedded(path, want_full) {
            Ok(i) => i,
            // no usable embedded JPEG: develop the sensor data at reduced size
            Err(_) => {
                let lin = decode_raw_linear(path)?;
                let lin = lin.downscaled(if max_edge == 0 { 4096 } else { max_edge as usize });
                DynamicImage::ImageRgb8(crate::pipeline::quick_display(&lin, true))
            }
        },
        Kind::Heif => heif_decode(&std::fs::read(path)?)?,
        Kind::Raster => decode_raster(&std::fs::read(path)?)?,
    };
    let full_size = (img.width(), img.height());
    let img = img.into_rgb8();
    let img = if max_edge > 0 && img.width().max(img.height()) > max_edge { fit_within(img, max_edge) } else { img };
    Ok(Preview { img, full_size })
}

/// Shrink to fit within `max_edge` px (same size and filter as `image`'s Triangle resize), using SIMD.
/// `image`'s own resize is plain scalar code and took most of the time of a thumbnail from a 24 MP JPEG.
pub fn fit_within(img: image::RgbImage, max_edge: u32) -> image::RgbImage {
    let (w, h) = img.dimensions();
    let ratio = (max_edge as f64 / w as f64).min(max_edge as f64 / h as f64);
    let (tw, th) = (((w as f64 * ratio).round() as u32).max(1), ((h as f64 * ratio).round() as u32).max(1));
    resize_rgb8(img, tw, th)
}

pub fn resize_rgb8(img: image::RgbImage, tw: u32, th: u32) -> image::RgbImage {
    use fast_image_resize as fr;
    let (w, h) = img.dimensions();
    let fast = || -> Option<image::RgbImage> {
        let src = fr::images::ImageRef::new(w, h, img.as_raw(), fr::PixelType::U8x3).ok()?;
        let mut dst = fr::images::Image::new(tw, th, fr::PixelType::U8x3);
        let opts = fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Bilinear));
        fr::Resizer::new().resize(&src, &mut dst, &opts).ok()?;
        image::RgbImage::from_raw(tw, th, dst.into_vec())
    };
    fast().unwrap_or_else(|| image::imageops::resize(&img, tw, th, image::imageops::FilterType::Triangle))
}

/// Sensor data developed to scene-linear RGB with sRGB/Rec.709 primaries, upright.
pub fn decode_raw_linear(path: &Path) -> anyhow::Result<RgbF> {
    let src = RawSource::new(path).with_context(|| format!("open {}", path.display()))?;
    let params = RawDecodeParams::default();
    let dec = rawler::get_decoder(&src).map_err(|e| anyhow!("{e}"))?;
    let raw = dec.raw_image(&src, &params, false).map_err(|e| anyhow!("{e}"))?;
    let orient = dec.raw_metadata(&src, &params).ok().and_then(|m| m.exif.orientation).unwrap_or(1);
    let dev = RawDevelop::new_with(&[
        ProcessingStep::Rescale,
        ProcessingStep::Demosaic,
        ProcessingStep::CropActiveArea,
        ProcessingStep::WhiteBalance,
        ProcessingStep::Calibrate,
        ProcessingStep::CropDefault,
    ]);
    let inter = dev.develop_intermediate(&raw).map_err(|e| anyhow!("{e}"))?;
    let img = match inter {
        Intermediate::ThreeColor(px) => {
            let (w, h) = (px.width, px.height);
            RgbF { w, h, data: px.data.into_iter().flatten().collect() }
        }
        Intermediate::Monochrome(px) => {
            let (w, h) = (px.width, px.height);
            RgbF { w, h, data: px.data.into_iter().flat_map(|v| [v, v, v]).collect() }
        }
        Intermediate::FourColor(px) => {
            let (w, h) = (px.width, px.height);
            RgbF { w, h, data: px.data.into_iter().flat_map(|v| [v[0], v[1], v[2]]).collect() }
        }
    };
    Ok(img.oriented(orient))
}

/// How many full-size decodes may run at once: about one per 3 GB of RAM, between 1 and 4.
pub fn decode_slots() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let mem_gb = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemTotal:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
            .map(|kb| kb / 1_048_576)
            .unwrap_or(8);
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        ((mem_gb / 3) as usize).clamp(1, 4).min(cores.saturating_sub(1).max(1))
    })
}

pub struct DecodeSlot;

static SLOTS: (std::sync::Mutex<usize>, std::sync::Condvar) = (std::sync::Mutex::new(0), std::sync::Condvar::new());

/// Wait for a free full-size decode slot (held until dropped), so batch work never exhausts memory.
pub fn decode_slot() -> DecodeSlot {
    let mut n = SLOTS.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n >= decode_slots() {
        n = SLOTS.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    *n += 1;
    DecodeSlot
}

impl Drop for DecodeSlot {
    fn drop(&mut self) {
        let mut n = SLOTS.0.lock().unwrap_or_else(|e| e.into_inner());
        *n = n.saturating_sub(1);
        SLOTS.1.notify_one();
    }
}

/// Full decode for editing: scene-linear RGB, plus whether it came from sensor data.
pub fn load_linear(path: &Path) -> anyhow::Result<(RgbF, bool)> {
    match kind_of(path).ok_or_else(|| anyhow!("not a supported image"))? {
        Kind::Raw => Ok((decode_raw_linear(path)?, true)),
        Kind::Heif => Ok((RgbF::from_dynamic(&heif_decode(&std::fs::read(path)?)?), false)),
        Kind::Raster => Ok((RgbF::from_dynamic(&decode_raster(&std::fs::read(path)?)?), false)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(w: u32, h: u32) -> image::RgbImage {
        image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x * 7 % 256) as u8, (y * 5 % 256) as u8, ((x + y) % 256) as u8]))
    }

    #[test]
    fn fast_resize_matches_the_image_crate() {
        let img = sample(1200, 800);
        let ours = fit_within(img.clone(), 384);
        let theirs = image::DynamicImage::ImageRgb8(img).resize(384, 384, image::imageops::FilterType::Triangle).into_rgb8();
        assert_eq!(ours.dimensions(), theirs.dimensions());
        let diff: f64 = ours.as_raw().iter().zip(theirs.as_raw()).map(|(a, b)| (*a as f64 - *b as f64).abs()).sum::<f64>() / ours.as_raw().len() as f64;
        assert!(diff < 3.0, "mean difference {diff}");
        // portrait, and a size that is already small enough
        assert_eq!(fit_within(sample(300, 900), 384).dimensions(), (128, 384));
    }

    #[test]
    #[ignore]
    fn bench_resize() {
        let img = sample(6000, 4000);
        let t = std::time::Instant::now();
        let a = image::DynamicImage::ImageRgb8(img.clone()).resize(384, 384, image::imageops::FilterType::Triangle);
        let old = t.elapsed();
        let t = std::time::Instant::now();
        let b = fit_within(img, 384);
        let new = t.elapsed();
        eprintln!("24 MP to thumbnail: image crate {old:?}, fast_image_resize {new:?} ({}x{} / {}x{})", a.width(), a.height(), b.width(), b.height());
    }

    #[test]
    fn kinds() {
        assert_eq!(kind_of(Path::new("a/IMG_0001.CR3")), Some(Kind::Raw));
        assert_eq!(kind_of(Path::new("x.HEIC")), Some(Kind::Heif));
        assert_eq!(kind_of(Path::new("x.jpeg")), Some(Kind::Raster));
        assert_eq!(kind_of(Path::new("x.ps.json")), None);
        assert!(is_jpeg(Path::new("A.JPG")));
    }

    #[test]
    fn jpeg_preview_round_trip() {
        let dir = std::env::temp_dir().join(format!("stillscraft-fmt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.jpg");
        let img = image::RgbImage::from_fn(300, 200, |x, y| image::Rgb([x as u8, y as u8, 128]));
        img.save(&p).unwrap();
        let pv = load_preview(&p, 100, false).unwrap();
        assert_eq!(pv.full_size, (300, 200));
        assert_eq!(pv.img.width(), 100);
        let (lin, raw) = load_linear(&p).unwrap();
        assert!(!raw);
        assert_eq!((lin.w, lin.h), (300, 200));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
