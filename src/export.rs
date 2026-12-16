//! Batch export: many photos, several formats at once, resize, naming templates, EXIF.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use image::{ExtendedColorType, ImageEncoder};

use crate::meta::Meta;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Jpeg,
    Png,
    Tiff,
    WebP,
    Avif,
    Bmp,
}

impl Format {
    pub const ALL: [Format; 6] = [Format::Jpeg, Format::Tiff, Format::Png, Format::WebP, Format::Avif, Format::Bmp];
    pub fn ext(self) -> &'static str {
        match self {
            Format::Jpeg => "jpg",
            Format::Png => "png",
            Format::Tiff => "tif",
            Format::WebP => "webp",
            Format::Avif => "avif",
            Format::Bmp => "bmp",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Format::Jpeg => "JPEG",
            Format::Png => "PNG",
            Format::Tiff => "TIFF",
            Format::WebP => "WebP (lossless)",
            Format::Avif => "AVIF",
            Format::Bmp => "BMP",
        }
    }
    pub fn supports_16bit(self) -> bool {
        matches!(self, Format::Png | Format::Tiff)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exists {
    Rename,
    Overwrite,
    Skip,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub formats: Vec<Format>,
    pub quality: u8,
    pub sixteen_bit: bool,
    /// Long edge in pixels; None keeps full resolution.
    pub long_edge: Option<u32>,
    pub folder: PathBuf,
    /// Tokens: {name} {seq} {date} {rating} {camera}
    pub template: String,
    pub exists: Exists,
    pub metadata: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            formats: vec![Format::Jpeg],
            quality: 92,
            sixteen_bit: true,
            long_edge: None,
            folder: dirs::picture_dir().unwrap_or_default().join("Stillscraft exports"),
            template: "{name}".into(),
            exists: Exists::Rename,
            metadata: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Item {
    pub primary: PathBuf,
    pub preview_src: PathBuf,
    pub rating: u8,
}

#[derive(Default)]
pub struct Progress {
    pub total: usize,
    pub done: usize,
    pub errors: Vec<String>,
    pub written: Vec<PathBuf>,
    pub finished: bool,
}

pub fn expand_template(t: &str, stem: &str, seq: usize, meta: &Meta, rating: u8) -> String {
    let date = meta.time_text.as_deref().and_then(|s| s.get(..10)).unwrap_or("undated").to_string();
    let camera = meta.camera.clone().unwrap_or_default().replace(' ', "_");
    let s = t
        .replace("{name}", stem)
        .replace("{seq}", &format!("{seq:04}"))
        .replace("{date}", &date)
        .replace("{rating}", &rating.to_string())
        .replace("{camera}", &camera);
    // never let a template escape the folder or produce an invalid name
    let s: String = s.chars().map(|c| if "/\\:*?\"<>|".contains(c) || c.is_control() { '_' } else { c }).collect();
    if s.trim().is_empty() { stem.to_string() } else { s }
}

fn unique(path: PathBuf) -> PathBuf {
    if !path.exists() {
        return path;
    }
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = path.extension().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    for i in 1.. {
        let p = path.with_file_name(format!("{stem}-{i}.{ext}"));
        if !p.exists() {
            return p;
        }
    }
    unreachable!()
}

/// A small EXIF block (camera, lens, exposure, capture time, upright orientation).
pub fn exif_bytes(meta: &Meta) -> Option<Vec<u8>> {
    use exif::experimental::Writer;
    use exif::{Field, In, Rational, Tag, Value};
    let mut fields = Vec::new();
    let ascii = |s: &str| Value::Ascii(vec![s.as_bytes().to_vec()]);
    let rat = |v: f64| {
        let d = if v >= 1.0 { 10 } else { 1_000_000 };
        Value::Rational(vec![Rational { num: (v * d as f64).round() as u32, denom: d }])
    };
    fields.push(Field { tag: Tag::Orientation, ifd_num: In::PRIMARY, value: Value::Short(vec![1]) });
    fields.push(Field { tag: Tag::Software, ifd_num: In::PRIMARY, value: ascii("Stillscraft") });
    if let Some(c) = &meta.camera {
        fields.push(Field { tag: Tag::Model, ifd_num: In::PRIMARY, value: ascii(c) });
    }
    if let Some(t) = &meta.time_text {
        let t = t.replacen('-', ":", 2);
        fields.push(Field { tag: Tag::DateTimeOriginal, ifd_num: In::PRIMARY, value: ascii(&t) });
    }
    if let Some(s) = meta.shutter {
        fields.push(Field { tag: Tag::ExposureTime, ifd_num: In::PRIMARY, value: rat(s) });
    }
    if let Some(a) = meta.aperture {
        fields.push(Field { tag: Tag::FNumber, ifd_num: In::PRIMARY, value: rat(a) });
    }
    if let Some(i) = meta.iso {
        fields.push(Field { tag: Tag::PhotographicSensitivity, ifd_num: In::PRIMARY, value: Value::Short(vec![i.min(65535) as u16]) });
    }
    if let Some(f) = meta.focal {
        fields.push(Field { tag: Tag::FocalLength, ifd_num: In::PRIMARY, value: rat(f) });
    }
    if let Some(l) = &meta.lens {
        fields.push(Field { tag: Tag::LensModel, ifd_num: In::PRIMARY, value: ascii(l) });
    }
    let mut w = Writer::new();
    for f in &fields {
        w.push_field(f);
    }
    let mut buf = std::io::Cursor::new(Vec::new());
    w.write(&mut buf, false).ok()?;
    Some(buf.into_inner())
}

fn encode(img: &crate::imgbuf::RgbF, fmt: Format, s: &Settings, exif: Option<&[u8]>, path: &Path) -> anyhow::Result<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let (w, h) = (img.w as u32, img.h as u32);
    let deep = s.sixteen_bit && fmt.supports_16bit();
    let rgb8;
    let rgb16;
    let (bytes, ct): (&[u8], ExtendedColorType) = if deep {
        rgb16 = crate::pipeline::to_rgb16(img);
        (bytemuck_u16(rgb16.as_raw()), ExtendedColorType::Rgb16)
    } else {
        rgb8 = crate::pipeline::to_rgb8(img);
        (rgb8.as_raw().as_slice(), ExtendedColorType::Rgb8)
    };
    macro_rules! with_exif {
        ($enc:expr) => {{
            let mut enc = $enc;
            if let Some(e) = exif {
                let _ = enc.set_exif_metadata(e.to_vec());
            }
            enc.write_image(bytes, w, h, ct)?;
        }};
    }
    match fmt {
        Format::Jpeg => with_exif!(image::codecs::jpeg::JpegEncoder::new_with_quality(file, s.quality.clamp(1, 100))),
        Format::Png => with_exif!(image::codecs::png::PngEncoder::new(file)),
        Format::WebP => with_exif!(image::codecs::webp::WebPEncoder::new_lossless(file)),
        Format::Avif => {
            with_exif!(image::codecs::avif::AvifEncoder::new_with_speed_quality(file, 6, s.quality.clamp(1, 100)))
        }
        Format::Tiff => image::codecs::tiff::TiffEncoder::new(file).write_image(bytes, w, h, ct)?,
        Format::Bmp => {
            let mut f = file;
            image::codecs::bmp::BmpEncoder::new(&mut f).write_image(bytes, w, h, ct)?
        }
    }
    Ok(())
}

fn bytemuck_u16(v: &[u16]) -> &[u8] {
    // image expects native-endian u16 samples as bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Develop and write one photo in every requested format.
pub fn export_one(item: &Item, seq: usize, s: &Settings) -> anyhow::Result<Vec<PathBuf>> {
    let sc = crate::sidecar::Sidecar::load(&item.primary)?;
    let (edits, _) = crate::edits::Edits::from_stack(&sc.stack());
    let _slot = crate::formats::decode_slot();
    let (lin, is_raw) = crate::formats::load_linear(&item.primary)?;
    let geo = crate::pipeline::apply_geometry(&lin, &edits);
    drop(lin);
    let needs = |shape: crate::masks::Shape| edits.masks.iter().any(|m| m.enabled && m.parts.iter().any(|p| p.shape == shape));
    let ai = crate::pipeline::AiMasks {
        subject: needs(crate::masks::Shape::Subject).then(|| crate::ml::subject_mask(&geo)),
        sky: needs(crate::masks::Shape::Sky).then(|| crate::ml::sky_mask(&geo)),
        noise: None,
    };
    let mut out = crate::pipeline::render(&geo, is_raw, &edits, &ai);
    drop(geo);
    if let Some(le) = s.long_edge
        && out.w.max(out.h) > le as usize
    {
        out = out.downscaled(le as usize);
    }
    let meta = crate::meta::read(&item.preview_src);
    let exif = if s.metadata { exif_bytes(&meta) } else { None };
    let stem = item.primary.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
    let base = expand_template(&s.template, &stem, seq, &meta, item.rating);
    std::fs::create_dir_all(&s.folder)?;
    let mut written = Vec::new();
    for &fmt in &s.formats {
        let wanted = s.folder.join(format!("{base}.{}", fmt.ext()));
        if wanted.exists() && matches!(s.exists, Exists::Skip) {
            continue;
        }
        // write to a temp name of this photo first, so a crash never leaves a half file under the
        // real name and two photos exported at once never write the same temp file
        let tmp = s.folder.join(format!(".{base}.{seq}.{}.part", fmt.ext()));
        encode(&out, fmt, s, exif.as_deref(), &tmp).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        // pick the final name and claim it in one step: with a template like {date}, two photos
        // exported in parallel can want the same name
        let path = {
            static NAMING: Mutex<()> = Mutex::new(());
            let _g = NAMING.lock().unwrap_or_else(|e| e.into_inner());
            let mut path = wanted;
            if path.exists() {
                match s.exists {
                    Exists::Skip => {
                        let _ = std::fs::remove_file(&tmp);
                        continue;
                    }
                    Exists::Overwrite => {}
                    Exists::Rename => path = unique(path),
                }
            }
            std::fs::rename(&tmp, &path).inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })?;
            path
        };
        written.push(path);
    }
    Ok(written)
}

/// Export in the background, a few photos at a time (a 24 MP photo needs ~300 MB while developing).
pub fn spawn(items: Vec<Item>, s: Settings, progress: Arc<Mutex<Progress>>, cancel: Arc<AtomicBool>, repaint: impl Fn() + Send + Sync + 'static) {
    {
        let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
        *p = Progress { total: items.len(), ..Default::default() };
    }
    std::thread::spawn(move || {
        // whatever happens below, the export window must learn that the run is over
        struct Finish<'a, F: Fn()>(&'a Arc<Mutex<Progress>>, &'a F);
        impl<F: Fn()> Drop for Finish<'_, F> {
            fn drop(&mut self) {
                self.0.lock().unwrap_or_else(|e| e.into_inner()).finished = true;
                (self.1)();
            }
        }
        let _finish = Finish(&progress, &repaint);
        // A few photos at a time (each holds a full-size decode in memory), on plain threads so
        // that each photo's own rendering spreads over every core. A private 2-thread rayon pool
        // used to cap the rendering of the whole export at 2 cores.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = crate::formats::decode_slots().min(items.len()).max(1);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break };
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        // one photo that crashes the decoder must not take the whole export down
                        // (a panic here would also leave the export window stuck on "running")
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| export_one(item, i + 1, &s)))
                            .unwrap_or_else(|_| Err(anyhow::anyhow!("internal error (details in {})", crate::crash_log_path().display())));
                        let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                        p.done += 1;
                        match r {
                            Ok(paths) => p.written.extend(paths),
                            Err(e) => p.errors.push(format!("{}: {e:#}", item.primary.display())),
                        }
                        drop(p);
                        repaint();
                    }
                });
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_tokens_and_sanitising() {
        let m = Meta { time_text: Some("2026-11-26 21:03:04".into()), camera: Some("Canon EOS R50".into()), ..Default::default() };
        assert_eq!(expand_template("{date}_{name}_{seq}", "IMG_1", 7, &m, 3), "2026-11-26_IMG_1_0007");
        assert_eq!(expand_template("../{camera}", "x", 1, &m, 0), ".._Canon_EOS_R50");
        assert_eq!(expand_template("", "x", 1, &m, 0), "x");
    }

    #[test]
    fn exports_every_format() {
        let dir = std::env::temp_dir().join(format!("stillscraft-exp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("in.jpg");
        image::RgbImage::from_fn(120, 80, |x, y| image::Rgb([(x * 2) as u8, (y * 3) as u8, 90])).save(&src).unwrap();
        let s = Settings {
            formats: Format::ALL.to_vec(),
            long_edge: Some(60),
            folder: dir.join("out"),
            ..Default::default()
        };
        let item = Item { primary: src.clone(), preview_src: src, rating: 0 };
        let written = export_one(&item, 1, &s).unwrap();
        assert_eq!(written.len(), Format::ALL.len());
        for p in &written {
            assert!(std::fs::metadata(p).unwrap().len() > 0, "{}", p.display());
        }
        let back = image::open(dir.join("out/in.png")).unwrap();
        assert_eq!((back.width(), back.height()), (60, 40));
        // second export renames instead of overwriting
        let again = export_one(&item, 1, &s).unwrap();
        assert!(again[0].file_name().unwrap().to_string_lossy().contains("-1"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
