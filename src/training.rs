//! Training history: the choices you make by hand, recorded on this computer for the personal
//! culling and editing models. Nothing here is uploaded.
//!
//! Two append-only JSON-lines files live in `~/.local/share/stillscraft/training/`
//! (`%APPDATA%\stillscraft\training\` on Windows):
//!
//! * `edits.jsonl`: one line each time Develop closes after you changed the 10 main sliders or
//!   ran auto edit, with what the photo had when you opened it, what auto edit suggested and what
//!   you finally kept. Imports of past work (`.ps.json` stacks, Lightroom / Camera Raw XMP) add
//!   lines too, marked with their source.
//! * `flags.jsonl`: one line per pick, reject or rating you set yourself, with the other frames
//!   of its burst, because choosing between near-identical frames is what the culling model has
//!   to learn.
//!
//! Only hand-made choices are recorded: smart cull, the old AI cull, batch auto edit and pasted
//! settings never write here. Later lines win over earlier lines for the same photo.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::edits::Edits;

pub const EDITS_FILE: &str = "edits.jsonl";
pub const FLAGS_FILE: &str = "flags.jsonl";

/// Where the history is kept. `STILLSCRAFT_TRAINING_DIR` overrides it (tests, a second profile).
pub fn dir() -> PathBuf {
    if let Some(d) = std::env::var_os("STILLSCRAFT_TRAINING_DIR") {
        return PathBuf::from(d);
    }
    dirs::data_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("training")
}

fn now() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

/// The 10 main sliders, in the order of [`crate::auto::Knob::ALL`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sliders(pub [f32; 10]);

impl Sliders {
    pub fn of(e: &Edits) -> Sliders {
        Sliders([e.exposure, e.contrast, e.highlights, e.shadows, e.whites, e.blacks, e.temperature, e.tint, e.vibrance, e.clarity])
    }

    pub fn apply_to(&self, e: &mut Edits) {
        for (k, v) in crate::auto::Knob::ALL.iter().zip(self.0) {
            let (lo, hi) = k.range();
            *k.get(e) = v.clamp(lo, hi);
        }
    }

    /// Rounded to the slider steps (exposure 0.05 EV, the others whole numbers).
    pub fn rounded(mut self) -> Sliders {
        self.0[0] = (self.0[0] * 20.0).round() / 20.0;
        for v in &mut self.0[1..] {
            *v = v.round();
        }
        self
    }

    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|v| v.abs() < 1e-4)
    }

    /// Each slider on a common scale (exposure ×20, so one step of either counts the same).
    pub fn scaled(&self) -> [f32; 10] {
        let mut s = self.0;
        s[0] *= 20.0;
        s
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Suggestion {
    /// `algorithmic` or `model` (older records may say `jev`)
    pub mode: String,
    pub sliders: Sliders,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditRecord {
    pub time: String,
    /// the photo that was edited (the RAW of a RAW+JPEG pair)
    pub photo: PathBuf,
    /// the file the fingerprint is taken from (the camera JPEG of a pair)
    pub preview: PathBuf,
    /// `develop`, `import-sidecar` or `import-xmp`
    pub source: String,
    /// sliders when Develop opened (None for imports)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opened: Option<Sliders>,
    /// the last auto edit suggestion of the session, if auto edit ran
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto: Option<Suggestion>,
    #[serde(rename = "final")]
    pub final_: Sliders,
    /// sliders whose final value is not known (a Lightroom white balance in Kelvin without its as-shot value)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown: Vec<String>,
    /// other values worth keeping for later targets (texture, dehaze, saturation, Kelvin, ...)
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, f32>,
}

impl EditRecord {
    /// Which sliders of `final_` can be trusted.
    pub fn known(&self) -> [bool; 10] {
        let mut k = [true; 10];
        for (i, knob) in crate::auto::Knob::ALL.iter().enumerate() {
            if self.unknown.iter().any(|u| u == knob.name()) {
                k[i] = false;
            }
        }
        k
    }

    /// How much a training example from this record counts: your own Develop sessions most,
    /// imports of older work less (they may hold presets or batch edits).
    pub fn weight(&self) -> f32 {
        match self.source.as_str() {
            "develop" => 1.0,
            "import-xmp" => 0.7,
            _ => 0.5,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlagRecord {
    pub time: String,
    pub photo: PathBuf,
    pub preview: PathBuf,
    /// `pick`, `reject` or `none`
    pub flag: String,
    pub rating: u8,
    /// every frame of the photo's burst or group of near-duplicates (itself included), in order
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group: Vec<PathBuf>,
    /// `user`, `import-sidecar` or `import-xmp`
    #[serde(default = "user")]
    pub source: String,
}

fn user() -> String {
    "user".into()
}

pub fn flag_name(f: crate::sidecar::Flag) -> &'static str {
    match f {
        crate::sidecar::Flag::Pick => "pick",
        crate::sidecar::Flag::Reject => "reject",
        crate::sidecar::Flag::None => "none",
    }
}

fn append_lines<T: Serialize>(dir: &Path, file: &str, recs: &[T]) -> anyhow::Result<()> {
    if recs.is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let mut text = String::new();
    for r in recs {
        text.push_str(&serde_json::to_string(r)?);
        text.push('\n');
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(file))?;
    f.write_all(text.as_bytes())?;
    Ok(())
}

/// Record an edit in the background (in order with the sidecar writes).
pub fn record_edit(r: EditRecord) {
    let d = dir();
    crate::sidecar::queue_op(move || append_lines(&d, EDITS_FILE, &[r]));
}

/// Record flags and ratings you set yourself, in the background.
pub fn record_flags(rs: Vec<FlagRecord>) {
    let d = dir();
    crate::sidecar::queue_op(move || append_lines(&d, FLAGS_FILE, &rs));
}

fn read_lines<T: for<'a> Deserialize<'a>>(path: &Path) -> Vec<T> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    // a line cut short by a crash is skipped, not fatal
    text.lines().filter(|l| !l.trim().is_empty()).filter_map(|l| serde_json::from_str(l).ok()).collect()
}

/// Every edit record, latest per photo. A Develop session is never replaced by an import.
pub fn load_edits_in(dir: &Path) -> Vec<EditRecord> {
    let all: Vec<EditRecord> = read_lines(&dir.join(EDITS_FILE));
    let mut by: HashMap<PathBuf, usize> = HashMap::new();
    let mut out: Vec<EditRecord> = Vec::new();
    for r in all {
        match by.get(&r.photo) {
            Some(&i) if out[i].source == "develop" && r.source != "develop" => {}
            Some(&i) => out[i] = r,
            None => {
                by.insert(r.photo.clone(), out.len());
                out.push(r);
            }
        }
    }
    out
}

/// Every flag record, latest per photo; photos whose flag and rating were cleared are left out.
pub fn load_flags_in(dir: &Path) -> Vec<FlagRecord> {
    let all: Vec<FlagRecord> = read_lines(&dir.join(FLAGS_FILE));
    let mut by: HashMap<PathBuf, usize> = HashMap::new();
    let mut out: Vec<FlagRecord> = Vec::new();
    for r in all {
        match by.get(&r.photo) {
            Some(&i) if out[i].source == "user" && r.source != "user" => {}
            Some(&i) => out[i] = r,
            None => {
                by.insert(r.photo.clone(), out.len());
                out.push(r);
            }
        }
    }
    out.retain(|r| r.flag != "none" || r.rating > 0);
    out
}

pub fn load_edits() -> Vec<EditRecord> {
    load_edits_in(&dir())
}

pub fn load_flags() -> Vec<FlagRecord> {
    load_flags_in(&dir())
}

// ------------------------------------------------------------------ import of past work

/// One photo offered to the importer.
pub struct ImportItem {
    pub photo: PathBuf,
    pub preview: PathBuf,
    pub group: Vec<PathBuf>,
}

#[derive(Debug, Default, PartialEq)]
pub struct ImportReport {
    pub edits: usize,
    pub flags: usize,
    pub from_xmp: usize,
}

/// Lightroom / Camera Raw develop values mapped onto Stillscraft's sliders. Lightroom's Process
/// 2012+ sliders mean the same as ours; a Kelvin white balance can only be mapped when it is "As Shot".
pub fn sliders_from_crs(d: &crate::xmp::CrsDevelop) -> (Sliders, Vec<String>, BTreeMap<String, f32>) {
    let g = |names: &[&str]| names.iter().find_map(|n| d.values.get(*n).copied());
    let mut s = [0f32; 10];
    let mut unknown = Vec::new();
    s[0] = g(&["Exposure2012", "Exposure"]).unwrap_or(0.0);
    s[1] = g(&["Contrast2012", "Contrast"]).unwrap_or(0.0);
    s[2] = g(&["Highlights2012", "HighlightRecovery"]).map(|v| if d.values.contains_key("Highlights2012") { v } else { -v }).unwrap_or(0.0);
    s[3] = g(&["Shadows2012", "FillLight"]).unwrap_or(0.0);
    s[4] = g(&["Whites2012"]).unwrap_or(0.0);
    s[5] = g(&["Blacks2012"]).unwrap_or(0.0);
    let as_shot = d.white_balance.as_deref().is_none_or(|w| w.eq_ignore_ascii_case("As Shot"));
    match (g(&["IncrementalTemperature"]), as_shot) {
        (Some(t), _) => s[6] = t.clamp(-100.0, 100.0),
        (None, true) => s[6] = 0.0,
        (None, false) => unknown.push("Temperature".to_string()),
    }
    match (g(&["IncrementalTint"]), as_shot) {
        (Some(t), _) => s[7] = t.clamp(-100.0, 100.0),
        (None, true) => s[7] = 0.0,
        (None, false) => unknown.push("Tint".to_string()),
    }
    s[8] = g(&["Vibrance"]).unwrap_or(0.0);
    s[9] = g(&["Clarity2012", "Clarity"]).unwrap_or(0.0);
    let mut extra = BTreeMap::new();
    for k in ["Texture", "Dehaze", "Saturation", "Temperature", "Tint"] {
        if let Some(v) = d.values.get(k) {
            extra.insert(k.to_string(), *v);
        }
    }
    (Sliders(s), unknown, extra)
}

/// Read past work for `items`: `.ps.json` edit stacks and your own flags, and Lightroom / Camera
/// Raw XMP develop settings and ratings. Photos already in the history with the same values are
/// skipped, so importing twice adds nothing.
pub fn import_in(dir: &Path, items: &[ImportItem]) -> anyhow::Result<ImportReport> {
    let have_e: HashMap<PathBuf, EditRecord> = load_edits_in(dir).into_iter().map(|r| (r.photo.clone(), r)).collect();
    let have_f: HashSet<PathBuf> = load_flags_in(dir).into_iter().map(|r| r.photo).collect();
    let mut edits = Vec::new();
    let mut flags = Vec::new();
    let mut rep = ImportReport::default();
    let t = now();
    for it in items {
        let sc = crate::sidecar::sidecar_path(&it.photo).exists().then(|| crate::sidecar::Sidecar::load(&it.photo).ok()).flatten();
        let crs = crate::xmp::read_develop(&it.photo);
        // edits: a Stillscraft / photo-studio stack first, else the XMP develop settings
        let mut rec = None;
        if let Some(sc) = &sc {
            let (e, _) = Edits::from_stack(&sc.stack());
            let s = Sliders::of(&e);
            if !s.is_zero() {
                let mut extra = BTreeMap::new();
                for (k, v) in [("Texture", e.texture), ("Dehaze", e.dehaze), ("Saturation", e.saturation)] {
                    if v != 0.0 {
                        extra.insert(k.to_string(), v);
                    }
                }
                rec = Some((s, Vec::new(), extra, "import-sidecar"));
            }
        }
        if rec.is_none()
            && let Some(d) = &crs
            && d.has_develop()
        {
            let (s, unknown, extra) = sliders_from_crs(d);
            rec = Some((s, unknown, extra, "import-xmp"));
        }
        if let Some((s, unknown, extra, source)) = rec
            && have_e.get(&it.photo).is_none_or(|old| old.source != "develop" && old.final_ != s)
        {
            if source == "import-xmp" {
                rep.from_xmp += 1;
            }
            edits.push(EditRecord {
                time: t.clone(),
                photo: it.photo.clone(),
                preview: it.preview.clone(),
                source: source.into(),
                opened: None,
                auto: None,
                final_: s,
                unknown,
                extra,
            });
        }
        // flags: only those you set yourself (flag_source user, or a Lightroom reject / rating)
        if have_f.contains(&it.photo) {
            continue;
        }
        let mut fl = None;
        if let Some(sc) = &sc {
            let mine = sc.flag() != crate::sidecar::Flag::None && sc.flag_source().is_none_or(|s| s == "user");
            if mine {
                fl = Some((flag_name(sc.flag()), sc.rating(), "import-sidecar"));
            }
        }
        if fl.is_none()
            && let Some(d) = &crs
            && let Some(r) = d.rating
            && r != 0
        {
            fl = Some(if r < 0 { ("reject", 0, "import-xmp") } else { ("none", r.min(5) as u8, "import-xmp") });
        }
        if let Some((flag, rating, source)) = fl {
            flags.push(FlagRecord {
                time: t.clone(),
                photo: it.photo.clone(),
                preview: it.preview.clone(),
                flag: flag.into(),
                rating,
                group: if it.group.len() > 1 { it.group.clone() } else { Vec::new() },
                source: source.into(),
            });
        }
    }
    rep.edits = edits.len();
    rep.flags = flags.len();
    append_lines(dir, EDITS_FILE, &edits)?;
    append_lines(dir, FLAGS_FILE, &flags)?;
    Ok(rep)
}

pub fn import(items: &[ImportItem]) -> anyhow::Result<ImportReport> {
    crate::sidecar::flush();
    import_in(&dir(), items)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("stillscraft-training-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn later_lines_win_and_develop_beats_import() {
        let d = tmp("order");
        let rec = |src: &str, exp: f32| EditRecord {
            time: now(),
            photo: "/p/a.cr3".into(),
            preview: "/p/a.jpg".into(),
            source: src.into(),
            opened: None,
            auto: None,
            final_: Sliders([exp, 0., 0., 0., 0., 0., 0., 0., 0., 0.]),
            unknown: vec![],
            extra: BTreeMap::new(),
        };
        append_lines(&d, EDITS_FILE, &[rec("import-xmp", 0.5), rec("develop", 1.0), rec("import-sidecar", 2.0)]).unwrap();
        // a damaged last line is ignored
        std::fs::OpenOptions::new().append(true).open(d.join(EDITS_FILE)).unwrap().write_all(b"{\"time\":").unwrap();
        let all = load_edits_in(&d);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].final_.0[0], 1.0);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn imports_sidecars_and_lightroom_once() {
        let d = tmp("import");
        let photos = d.join("photos");
        std::fs::create_dir_all(&photos).unwrap();
        let a = photos.join("A.CR3");
        let b = photos.join("B.CR3");
        let c = photos.join("C.CR3");
        for p in [&a, &b, &c] {
            std::fs::write(p, b"x").unwrap();
        }
        // A: edited and picked by hand in photo-studio / Stillscraft
        crate::sidecar::update(&a, |sc| {
            let mut e = Edits::default();
            e.exposure = 0.7;
            e.shadows = 30.0;
            sc.set_stack(e.to_stack(&[]));
            sc.set_flag(crate::sidecar::Flag::Pick, "user");
        })
        .unwrap();
        // B: picked by smart cull only: no flag record
        crate::sidecar::update(&b, |sc| sc.set_flag(crate::sidecar::Flag::Pick, "cull")).unwrap();
        // C: Lightroom develop settings and a reject
        std::fs::write(
            crate::xmp::path_for(&c),
            "<x:xmpmeta><rdf:RDF><rdf:Description rdf:about=\"\" crs:ProcessVersion=\"11.0\" crs:WhiteBalance=\"Custom\" crs:Temperature=\"5600\" crs:Tint=\"+8\" crs:Exposure2012=\"+0.35\" crs:Contrast2012=\"+12\" crs:Highlights2012=\"-40\" crs:Shadows2012=\"+25\" crs:Whites2012=\"+5\" crs:Blacks2012=\"-10\" crs:Vibrance=\"+15\" crs:Clarity2012=\"+8\" crs:Texture=\"+6\" crs:Dehaze=\"+4\" xmp:Rating=\"-1\"/></rdf:RDF></x:xmpmeta>",
        )
        .unwrap();
        let items: Vec<ImportItem> = [&a, &b, &c].iter().map(|p| ImportItem { photo: (*p).clone(), preview: (*p).clone(), group: vec![a.clone(), b.clone()] }).collect();
        let hist = d.join("hist");
        let rep = import_in(&hist, &items).unwrap();
        assert_eq!(rep, ImportReport { edits: 2, flags: 2, from_xmp: 1 });
        let e = load_edits_in(&hist);
        let ea = e.iter().find(|r| r.photo == a).unwrap();
        assert!((ea.final_.0[0] - 0.7).abs() < 1e-4 && (ea.final_.0[3] - 30.0).abs() < 1e-3, "{ea:?}");
        let ec = e.iter().find(|r| r.photo == c).unwrap();
        assert_eq!(ec.final_.0[2], -40.0);
        assert_eq!(ec.unknown, vec!["Temperature".to_string(), "Tint".to_string()]);
        assert_eq!(ec.extra["Texture"], 6.0);
        assert!(!ec.known()[6] && ec.known()[0]);
        let f = load_flags_in(&hist);
        assert_eq!(f.iter().find(|r| r.photo == a).unwrap().flag, "pick");
        assert_eq!(f.iter().find(|r| r.photo == c).unwrap().flag, "reject");
        assert!(!f.iter().any(|r| r.photo == b));
        // importing again adds nothing
        assert_eq!(import_in(&hist, &items).unwrap(), ImportReport::default());
        std::fs::remove_dir_all(&d).ok();
    }
}
