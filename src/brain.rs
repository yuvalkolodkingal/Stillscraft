//! Fingerprints: one image model looks at a small copy of each photo and turns it into a list of a
//! few hundred numbers. The personal culling and editing models are tiny layers on top of them, so
//! they cost almost nothing to run.
//!
//! Three sizes, all optional files in `~/.local/share/stillscraft/models/` (`STILLSCRAFT_MODELS_DIR`
//! overrides it), each an ONNX model plus a JSON manifest:
//!
//! | size     | image model             | per photo on a 4-core laptop (target) |
//! |----------|-------------------------|---------------------------------------|
//! | fast     | MobileNetV4-Conv-Small  | under 15 ms                           |
//! | balanced | MobileNetV4-Conv-Medium | under 40 ms                           |
//! | best     | DINOv2 ViT-S/14         | under 150 ms                          |
//!
//! When no model file is there, or one fails to load, everything falls back to the hand-made cull
//! score and the algorithmic auto edit, as the subject mask falls back today.
//!
//! Fingerprints are computed on the worker pool and cached in `~/.cache/stillscraft/fingerprints/`,
//! keyed by file, its size and time, and model version, so a folder is only processed once.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tract_onnx::prelude::*;

/// Numbers in the tone summary that goes with every fingerprint.
pub const TONE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Size {
    Fast,
    Balanced,
    Best,
}

impl Size {
    pub const ALL: [Size; 3] = [Size::Fast, Size::Balanced, Size::Best];
    pub fn file(self) -> &'static str {
        match self {
            Size::Fast => "fast",
            Size::Balanced => "balanced",
            Size::Best => "best",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Size::Fast => "Fast",
            Size::Balanced => "Balanced",
            Size::Best => "Best",
        }
    }
    /// Cost relative to Fast (multiply-adds per image), for estimating speed from one measurement.
    fn relative_cost(self) -> f32 {
        match self {
            Size::Fast => 1.0,
            Size::Balanced => 4.0,
            Size::Best => 23.0,
        }
    }
    /// The most time one photo may take for this size to be chosen automatically.
    fn budget_ms(self) -> f32 {
        match self {
            Size::Fast => f32::MAX,
            Size::Balanced => 40.0,
            Size::Best => 150.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Choice {
    #[default]
    Auto,
    Fixed(Size),
    Off,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    pub name: String,
    pub version: String,
    pub side: usize,
    pub dim: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

type Model = Arc<TypedRunnableModel>;

pub struct Loaded {
    pub size: Size,
    pub manifest: Manifest,
    model: Model,
}

pub fn models_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("STILLSCRAFT_MODELS_DIR") {
        return PathBuf::from(d);
    }
    dirs::data_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("models")
}

/// Folders the app's own trained models ship in: the installed package, then the source tree.
fn bundled_dirs() -> Vec<PathBuf> {
    let mut v = vec![];
    if let Some(bin) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
        v.push(bin.join("../share/stillscraft/models"));
    }
    v.push(PathBuf::from("/usr/share/stillscraft/models"));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models/ai")));
    v
}

/// Where a model file is: the user's models folder first (their own or newer models), then the
/// models that come with Stillscraft. With `STILLSCRAFT_MODELS_DIR` set, only that folder.
pub fn model_file(name: &str) -> PathBuf {
    let own = models_dir().join(name);
    if own.exists() || std::env::var_os("STILLSCRAFT_MODELS_DIR").is_some() {
        return own;
    }
    bundled_dirs().into_iter().map(|d| d.join(name)).find(|p| p.exists()).unwrap_or(own)
}

/// Sizes whose model files are installed.
pub fn installed() -> Vec<Size> {
    Size::ALL.into_iter().filter(|s| model_file(&format!("{}.onnx", s.file())).exists() && model_file(&format!("{}.json", s.file())).exists()).collect()
}

pub fn load(size: Size) -> anyhow::Result<Loaded> {
    load_stem(size.file(), size)
}

/// Load `<stem>.onnx` + `<stem>.json` from the models folder (e.g. the copy the edit models use).
pub fn load_stem(stem: &str, size: Size) -> anyhow::Result<Loaded> {
    let onnx = model_file(&format!("{stem}.onnx"));
    let d = onnx.parent().map(|p| p.to_path_buf()).unwrap_or_else(models_dir);
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(d.join(format!("{stem}.json")))?)?;
    let side = manifest.side;
    let model = tract_onnx::onnx()
        .model_for_path(&onnx)?
        .with_input_fact(0, f32::fact([1, 3, side, side]).into())?
        .into_optimized()?
        .into_runnable()?;
    Ok(Loaded { size, manifest, model })
}

fn active_slot() -> &'static RwLock<Option<Arc<Loaded>>> {
    static A: OnceLock<RwLock<Option<Arc<Loaded>>>> = OnceLock::new();
    A.get_or_init(|| RwLock::new(None))
}

/// The fingerprint model in use, if any.
pub fn active() -> Option<Arc<Loaded>> {
    active_slot().read().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn set_active(l: Option<Loaded>) {
    *active_slot().write().unwrap_or_else(|e| e.into_inner()) = l.map(Arc::new);
}

/// Model input from an 8-bit photo: squashed to a square, normalised, channels first.
fn input(m: &Manifest, img: &image::RgbImage) -> Tensor {
    let s = m.side;
    let small = crate::formats::resize_rgb8(img.clone(), s as u32, s as u32);
    let raw = small.as_raw();
    let mut t = tract_ndarray::Array4::<f32>::zeros((1, 3, s, s));
    for y in 0..s {
        for x in 0..s {
            let i = (y * s + x) * 3;
            for c in 0..3 {
                t[[0, c, y, x]] = (raw[i + c] as f32 / 255.0 - m.mean[c]) / m.std[c];
            }
        }
    }
    t.into()
}

impl Loaded {
    /// The fingerprint of an 8-bit photo (unit length).
    pub fn embed(&self, img: &image::RgbImage) -> anyhow::Result<Vec<f32>> {
        let out = self.model.run(tvec!(input(&self.manifest, img).into()))?;
        let v: Vec<f32> = out[0].to_plain_array_view::<f32>()?.iter().copied().collect();
        anyhow::ensure!(v.len() == self.manifest.dim, "model gave {} numbers, expected {}", v.len(), self.manifest.dim);
        Ok(v)
    }

    /// Time per photo, measured on 8 sample images (after one warm-up run).
    pub fn bench(&self) -> Duration {
        let imgs: Vec<image::RgbImage> = (0..8u32)
            .map(|k| image::RgbImage::from_fn(320, 240, |x, y| image::Rgb([((x * 3 + k * 31) % 256) as u8, ((y * 5 + k * 17) % 256) as u8, (((x ^ y) + k) % 256) as u8])))
            .collect();
        let _ = self.embed(&imgs[0]);
        let t = Instant::now();
        for i in &imgs {
            let _ = self.embed(i);
        }
        t.elapsed() / 8
    }
}

fn total_memory_gb() -> Option<f32> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: f32 = text.lines().find(|l| l.starts_with("MemTotal:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0 / 1024.0)
}

/// What the speed test found (kept so it only runs again after an update or a model change).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SpeedTest {
    pub app_version: String,
    pub installed: Vec<Size>,
    pub fast_ms: f32,
    pub cores: usize,
    pub memory_gb: f32,
    pub picked: Option<Size>,
}

fn speed_path() -> PathBuf {
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("speed-test.json")
}

/// The biggest installed size that stays under its time budget on this computer.
pub fn pick(installed: &[Size], fast_ms: f32, cores: usize, memory_gb: f32) -> Option<Size> {
    let mut best = None;
    for s in Size::ALL {
        if !installed.contains(&s) {
            continue;
        }
        // big models on small machines: also leave room for RAW decoding
        let enough_memory = match s {
            Size::Best => memory_gb >= 7.5 && cores >= 4,
            Size::Balanced => memory_gb >= 3.5,
            Size::Fast => true,
        };
        if enough_memory && fast_ms * s.relative_cost() <= s.budget_ms() {
            best = Some(s);
        }
    }
    best.or_else(|| installed.first().copied())
}

/// Load the model for `choice`. Auto runs the two-second speed test on the Fast model the first
/// time (and after an update) and picks the biggest size that keeps up.
pub fn activate(choice: Choice) -> anyhow::Result<Option<Size>> {
    let inst = installed();
    let size = match choice {
        Choice::Off => None,
        Choice::Fixed(s) => inst.contains(&s).then_some(s).or_else(|| inst.first().copied()),
        Choice::Auto => {
            let version = env!("CARGO_PKG_VERSION").to_string();
            let old: Option<SpeedTest> = std::fs::read_to_string(speed_path()).ok().and_then(|t| serde_json::from_str(&t).ok());
            match old.filter(|o| o.app_version == version && o.installed == inst) {
                Some(o) => o.picked,
                None if inst.is_empty() => None,
                None => {
                    let probe = load(*inst.first().unwrap())?;
                    let ms = probe.bench().as_secs_f32() * 1000.0 / probe.size.relative_cost();
                    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
                    let mem = total_memory_gb().unwrap_or(8.0);
                    let picked = pick(&inst, ms, cores, mem);
                    let st = SpeedTest { app_version: version, installed: inst.clone(), fast_ms: ms, cores, memory_gb: mem, picked };
                    if let Some(d) = speed_path().parent() {
                        let _ = std::fs::create_dir_all(d);
                    }
                    let _ = std::fs::write(speed_path(), serde_json::to_string_pretty(&st)?);
                    log::info!("model speed test: {st:?}");
                    picked
                }
            }
        }
    };
    match size {
        Some(s) => {
            let l = load(s)?;
            set_active(Some(l));
        }
        None => set_active(None),
    }
    Ok(size)
}

// ------------------------------------------------------------------ fingerprints

/// A photo's fingerprint, its tone summary and (for training) its cull measurements.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fp {
    pub v: Vec<f32>,
    pub tone: [f32; TONE],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<crate::cull::Metrics>,
    /// photographers' rating from the aesthetic model (when it is installed and wanted)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aesthetic: Option<f32>,
}

/// The aesthetic model (`aesthetic.onnx` in the models folder): DINOv2 fine-tuned on how
/// photographers rate photos (AVA). Used by Smart cull when no profile is active.
pub fn aesthetic() -> Option<Arc<Loaded>> {
    static A: OnceLock<Option<Arc<Loaded>>> = OnceLock::new();
    A.get_or_init(|| {
        model_file("aesthetic.onnx").exists().then(|| load_stem("aesthetic", Size::Best).inspect_err(|e| log::warn!("aesthetic model: {e:#}")).ok()).flatten().map(Arc::new)
    })
    .clone()
}

/// Whether fingerprint jobs should also rate photos with the aesthetic model (no profile active).
pub static WANT_AESTHETIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `fingerprint_file`, also rated by the aesthetic model when `aesthetic` is set and it is installed.
pub fn fingerprint_file_with(l: &Loaded, preview: &Path, with_metrics: bool, aesthetic: bool) -> anyhow::Result<Fp> {
    let mut fp = fingerprint_file(l, preview, with_metrics)?;
    if aesthetic
        && let Some(a) = self::aesthetic()
    {
        let file = cache_dir().join(format!("{}.json", cache_key(preview, &format!("{}+{}", l.manifest.version, a.manifest.version), with_metrics)));
        if let Some(c) = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str::<Fp>(&t).ok())
            && c.aesthetic.is_some()
        {
            return Ok(c);
        }
        let pv = crate::formats::load_preview(preview, 1024, false)?;
        fp.aesthetic = a.embed(&pv.img).ok().and_then(|v| v.first().copied()).filter(|v| v.is_finite());
        let _ = std::fs::write(&file, serde_json::to_string(&Fp { v: fp.v.iter().map(|x| (x * 1e5).round() / 1e5).collect(), ..fp.clone() })?);
    }
    Ok(fp)
}

/// A summary of the photo's tones and colour (all roughly 0..1): luminance percentiles, clipping,
/// colour cast, colourfulness, spread and fine detail.
pub fn tone(img: &image::RgbImage) -> [f32; TONE] {
    let small = if img.width().max(img.height()) > 256 { crate::formats::fit_within(img.clone(), 256) } else { img.clone() };
    let raw = small.as_raw();
    let n = raw.len() / 3;
    let mut t = [0f32; TONE];
    if n == 0 {
        return t;
    }
    let mut ys = Vec::with_capacity(n);
    let (mut hi, mut lo, mut sr, mut sg, mut sb, mut chroma) = (0usize, 0usize, 0f64, 0f64, 0f64, 0f64);
    for p in raw.chunks_exact(3) {
        let (r, g, b) = (p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        ys.push(y);
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        hi += (mx >= 0.995) as usize;
        lo += (mx <= 0.01) as usize;
        chroma += (mx - mn) as f64;
        sr += r as f64;
        sg += g as f64;
        sb += b as f64;
    }
    let mut sorted = ys.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f32| sorted[((n - 1) as f32 * f) as usize];
    for (i, f) in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99].into_iter().enumerate() {
        t[i] = q(f);
    }
    t[9] = hi as f32 / n as f32;
    t[10] = lo as f32 / n as f32;
    let g = sg.max(1e-6);
    t[11] = ((sr / g) as f32).ln().clamp(-1.0, 1.0);
    t[12] = ((sb / g) as f32).ln().clamp(-1.0, 1.0);
    t[13] = (chroma / n as f64) as f32;
    let mean = ys.iter().sum::<f32>() / n as f32;
    t[14] = (ys.iter().map(|y| (y - mean).powi(2)).sum::<f32>() / n as f32).sqrt();
    let w = small.width() as usize;
    let h = small.height() as usize;
    let mut detail = 0f32;
    if w > 2 && h > 2 {
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                detail += (4.0 * ys[i] - ys[i - 1] - ys[i + 1] - ys[i - w] - ys[i + w]).abs();
            }
        }
        detail /= ((w - 2) * (h - 2)) as f32;
    }
    t[15] = (detail * 10.0).min(1.0);
    t
}

pub fn cache_dir() -> PathBuf {
    dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("fingerprints")
}

fn cache_key(path: &Path, version: &str, metrics: bool) -> String {
    let mut h = blake3::Hasher::new();
    h.update(path.to_string_lossy().as_bytes());
    if let Ok(m) = std::fs::metadata(path) {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        h.update(&t.to_le_bytes());
        h.update(&m.len().to_le_bytes());
    }
    h.update(version.as_bytes());
    if metrics {
        h.update(crate::faces::eye_check_version().as_bytes());
    }
    h.update(&[metrics as u8, 2]);
    h.finalize().to_hex()[..24].to_string()
}

/// The fingerprint of a photo file (its camera preview), from the cache when it was made before.
/// `with_metrics` also measures focus, exposure and faces (for training outside the library).
pub fn fingerprint_file(l: &Loaded, preview: &Path, with_metrics: bool) -> anyhow::Result<Fp> {
    let dir = cache_dir();
    let key = cache_key(preview, &l.manifest.version, with_metrics);
    let file = dir.join(format!("{key}.json"));
    if let Some(fp) = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str::<Fp>(&t).ok())
        && fp.v.len() == l.manifest.dim
    {
        return Ok(fp);
    }
    let pv = crate::formats::load_preview(preview, 1024, false)?;
    let v = l.embed(&pv.img)?;
    let metrics = with_metrics.then(|| {
        let mut m = crate::cull::analyze(&pv.img);
        m.faces = crate::faces::detect(&pv.img);
        m
    });
    let fp = Fp { v, tone: tone(&pv.img), metrics, aesthetic: None };
    let _ = std::fs::create_dir_all(&dir);
    // short decimals: the cache stays small and the numbers are far more precise than the model
    let _ = std::fs::write(&file, serde_json::to_string(&Fp { v: fp.v.iter().map(|x| (x * 1e5).round() / 1e5).collect(), ..fp.clone() })?);
    Ok(fp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_biggest_size_that_keeps_up() {
        let all = Size::ALL.to_vec();
        assert_eq!(pick(&all, 4.0, 8, 16.0), Some(Size::Best));
        assert_eq!(pick(&all, 9.0, 8, 16.0), Some(Size::Balanced));
        assert_eq!(pick(&all, 20.0, 8, 16.0), Some(Size::Fast));
        assert_eq!(pick(&all, 4.0, 2, 4.0), Some(Size::Balanced), "small machine");
        assert_eq!(pick(&[Size::Best], 30.0, 8, 16.0), Some(Size::Best), "the only one there");
        assert_eq!(pick(&[], 1.0, 8, 16.0), None);
    }

    #[test]
    fn tone_summary_sees_brightness_and_cast() {
        let dark = image::RgbImage::from_pixel(64, 64, image::Rgb([20, 20, 20]));
        let warm = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 150, 100]));
        let (d, w) = (tone(&dark), tone(&warm));
        assert!(d[4] < 0.1 && w[4] > 0.5);
        assert!(w[11] > 0.2 && w[12] < -0.2, "{w:?}");
        assert!(d[11].abs() < 1e-3);
    }

    /// Runs only when the models are installed: `cargo test -- --ignored brain`.
    #[test]
    #[ignore]
    fn installed_models_load_and_agree_on_similar_photos() {
        for s in installed() {
            let l = load(s).unwrap();
            let a = image::RgbImage::from_fn(300, 200, |x, y| image::Rgb([(x % 256) as u8, (y % 256) as u8, 128]));
            let mut b = a.clone();
            b.put_pixel(5, 5, image::Rgb([0, 0, 0]));
            let c = image::RgbImage::from_fn(300, 200, |x, y| image::Rgb([((x * y) % 256) as u8, 30, ((x + y) % 256) as u8]));
            let (va, vb, vc) = (l.embed(&a).unwrap(), l.embed(&b).unwrap(), l.embed(&c).unwrap());
            let dot = |p: &[f32], q: &[f32]| p.iter().zip(q).map(|(x, y)| x * y).sum::<f32>();
            assert!(dot(&va, &vb) > dot(&va, &vc), "{s:?}");
            println!("{s:?}: {} dims, {:?} per photo", va.len(), l.bench());
        }
    }
}
