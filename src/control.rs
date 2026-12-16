//! Control Stillscraft from outside the window: one set of tools, used by the `stillscraft ctl`
//! command line and by the MCP server (`stillscraft --mcp`), so an AI assistant can cull, rate,
//! edit, export and organise photos for you.
//!
//! Every tool takes a JSON object and returns JSON. Photos are named by path; a folder stands for
//! every photo in it. A RAW+JPEG pair is one photo (its RAW is the path reported).
//!
//! The tools write the same sidecars as the app. If the app has the same folder open, it does not
//! see the changes until the folder is opened again, and a change made in the app afterwards can
//! overwrite them: close the folder in the app (or the app) while an assistant works on it.

use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use serde_json::{Value, json};

use crate::library::Entry;
use crate::sidecar::{Flag, Label};

pub struct Tool {
    pub name: &'static str,
    pub description: &'static str,
    /// JSON schema of the arguments
    pub schema: Value,
    /// only reads (nothing on disk changes)
    pub read_only: bool,
    /// can remove or move files (to the Trash or another folder; never deletes outright)
    pub destructive: bool,
    pub run: fn(&Value) -> anyhow::Result<Output>,
}

pub enum Output {
    Json(Value),
    /// a JPEG to show, with a description of it
    Image { jpeg: Vec<u8>, info: Value },
}

// ------------------------------------------------------------------ arguments

fn arg<'a>(a: &'a Value, k: &str) -> Option<&'a Value> {
    a.get(k).filter(|v| !v.is_null())
}

fn s<'a>(a: &'a Value, k: &str) -> Option<&'a str> {
    arg(a, k).and_then(Value::as_str)
}

fn need_s<'a>(a: &'a Value, k: &str) -> anyhow::Result<&'a str> {
    s(a, k).ok_or_else(|| anyhow!("`{k}` is required"))
}

fn f(a: &Value, k: &str) -> Option<f64> {
    arg(a, k).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
}

fn b(a: &Value, k: &str) -> Option<bool> {
    arg(a, k).and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| matches!(s, "true" | "yes" | "1"))))
}

fn list(a: &Value, k: &str) -> Vec<String> {
    match arg(a, k) {
        Some(Value::Array(v)) => v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        Some(Value::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

fn expand(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => dirs::home_dir().unwrap_or_default().join(rest),
        None => PathBuf::from(p),
    }
}

// ------------------------------------------------------------------ photos

/// The photos behind a list of paths: files (with their RAW/JPEG partner) and folders (every photo
/// inside; `recursive` also takes subfolders).
fn photos(paths: &[String], recursive: bool) -> anyhow::Result<Vec<Entry>> {
    anyhow::ensure!(!paths.is_empty(), "give at least one photo or folder");
    let mut files = Vec::new();
    for p in paths {
        let p = expand(p);
        if p.is_dir() {
            let all = crate::library::scan_folder(&p);
            files.extend(all.into_iter().filter(|f| recursive || f.parent() == Some(p.as_path())));
        } else if p.is_file() {
            // the partner of a RAW+JPEG pair: same folder, same name
            let stem = p.file_stem().map(|s| s.to_string_lossy().to_lowercase());
            if let Some(dir) = p.parent()
                && let Ok(rd) = std::fs::read_dir(dir)
            {
                for e in rd.flatten() {
                    let q = e.path();
                    if q.is_file() && q.file_stem().map(|s| s.to_string_lossy().to_lowercase()) == stem && crate::formats::kind_of(&q).is_some() {
                        files.push(q);
                    }
                }
            }
            if crate::formats::kind_of(&p).is_none() {
                bail!("{} is not a photo Stillscraft can open", p.display());
            }
        } else {
            bail!("{} does not exist", p.display());
        }
    }
    files.sort();
    files.dedup();
    let mut entries = crate::library::build_entries(files, 0);
    let wanted: Vec<PathBuf> = paths.iter().map(|p| expand(p)).filter(|p| p.is_file()).collect();
    if !wanted.is_empty() && paths.iter().all(|p| expand(p).is_file()) {
        entries.retain(|e| e.files().iter().any(|f| wanted.iter().any(|w| w == f)));
    }
    Ok(entries)
}

fn with_meta(entries: &mut [Entry]) {
    use rayon::prelude::*;
    entries.par_iter_mut().for_each(|e| {
        let m = crate::meta::read(e.preview_source());
        e.meta = Some(if m.time_ms.is_some() { m } else { crate::meta::read(&e.primary) });
    });
}

fn flag_name(f: Flag) -> &'static str {
    match f {
        Flag::Pick => "pick",
        Flag::Reject => "reject",
        Flag::None => "none",
    }
}

fn entry_json(e: &Entry) -> Value {
    let mut v = json!({
        "photo": e.primary,
        "name": e.name,
        "rating": e.rating,
        "flag": flag_name(e.flag),
        "label": e.label.name(),
        "keywords": e.keywords,
        "edited": e.edited,
    });
    if let Some(c) = &e.companion {
        v["jpeg"] = json!(c);
    }
    if let Some(src) = e.flag_source.as_deref().filter(|_| e.flag != Flag::None) {
        v["flag_set_by"] = json!(match src {
            "cull" => "smart cull",
            "ai" => "old AI cull",
            _ => "you",
        });
    }
    if let Some(m) = &e.meta {
        if let Some(t) = &m.time_text {
            v["taken"] = json!(t);
        }
        if let Some(c) = &m.camera {
            v["camera"] = json!(c);
        }
        let x = m.exposure_line();
        if !x.is_empty() {
            v["exposure"] = json!(x);
        }
    }
    v
}

fn write(e: &Entry) -> anyhow::Result<()> {
    crate::library::write_state(e)
}

// ------------------------------------------------------------------ edit settings by name

const SETTINGS: &[(&str, f32, f32, &str)] = &[
    ("exposure", -5.0, 5.0, "EV"),
    ("contrast", -100.0, 100.0, ""),
    ("highlights", -100.0, 100.0, ""),
    ("shadows", -100.0, 100.0, ""),
    ("whites", -100.0, 100.0, ""),
    ("blacks", -100.0, 100.0, ""),
    ("temperature", -100.0, 100.0, "+ warmer"),
    ("tint", -100.0, 100.0, "+ magenta"),
    ("vibrance", -100.0, 100.0, ""),
    ("saturation", -100.0, 100.0, ""),
    ("clarity", -100.0, 100.0, ""),
    ("texture", -100.0, 100.0, ""),
    ("dehaze", -100.0, 100.0, ""),
    ("sharpen", 0.0, 150.0, ""),
    ("noise_reduction", 0.0, 100.0, "luminance"),
    ("color_noise_reduction", 0.0, 100.0, ""),
    ("vignette", -100.0, 100.0, "- darker corners"),
    ("grain", 0.0, 100.0, ""),
    ("straighten", -45.0, 45.0, "degrees"),
];

fn setting<'a>(e: &'a mut crate::edits::Edits, name: &str) -> Option<&'a mut f32> {
    Some(match name {
        "exposure" => &mut e.exposure,
        "contrast" => &mut e.contrast,
        "highlights" => &mut e.highlights,
        "shadows" => &mut e.shadows,
        "whites" => &mut e.whites,
        "blacks" => &mut e.blacks,
        "temperature" => &mut e.temperature,
        "tint" => &mut e.tint,
        "vibrance" => &mut e.vibrance,
        "saturation" => &mut e.saturation,
        "clarity" => &mut e.clarity,
        "texture" => &mut e.texture,
        "dehaze" => &mut e.dehaze,
        "sharpen" => &mut e.sharpen,
        "noise_reduction" => &mut e.nr_luma,
        "color_noise_reduction" => &mut e.nr_chroma,
        "vignette" => &mut e.vignette,
        "grain" => &mut e.grain,
        "straighten" => &mut e.angle,
        _ => return None,
    })
}

fn settings_json(e: &crate::edits::Edits) -> Value {
    let mut e = e.clone();
    let mut m = serde_json::Map::new();
    for (name, ..) in SETTINGS {
        let v = *setting(&mut e, name).unwrap();
        if v != 0.0 {
            m.insert(name.to_string(), json!((v as f64 * 100.0).round() / 100.0));
        }
    }
    if e.turns != 0 {
        m.insert("rotate".into(), json!(e.turns as u32 * 90));
    }
    if let Some(c) = e.crop {
        m.insert("crop".into(), json!(c));
    }
    if e.mono {
        m.insert("black_and_white".into(), json!(true));
    }
    if !e.nr_auto {
        m.insert("auto_noise_reduction".into(), json!(false));
    }
    if !e.masks.is_empty() {
        m.insert("masks".into(), json!(e.masks.len()));
    }
    if !e.curve.is_empty() {
        m.insert("tone_curve".into(), json!(e.curve));
    }
    Value::Object(m)
}

fn load_edits(primary: &Path) -> anyhow::Result<crate::edits::Edits> {
    let sc = crate::sidecar::Sidecar::load(primary)?;
    Ok(crate::edits::Edits::from_stack(&sc.stack()).0)
}

fn save_edits(primary: &Path, edits: &crate::edits::Edits) -> anyhow::Result<()> {
    crate::sidecar::update(primary, |sc| {
        let stack = edits.to_stack(&sc.stack());
        sc.set_stack(stack);
    })?;
    Ok(())
}

// ------------------------------------------------------------------ the tools

fn t_list(a: &Value) -> anyhow::Result<Output> {
    let mut v = photos(&[need_s(a, "folder")?.to_string()], b(a, "recursive").unwrap_or(false))?;
    with_meta(&mut v);
    v.sort_by_key(|e| (e.time_key(), e.name.clone()));
    let flag = s(a, "flag");
    let min = f(a, "min_rating").unwrap_or(0.0) as u8;
    let kw = s(a, "keyword").map(str::to_lowercase);
    let edited = b(a, "edited");
    let all: Vec<&Entry> = v
        .iter()
        .filter(|e| flag.is_none_or(|f| flag_name(e.flag) == f))
        .filter(|e| e.rating >= min)
        .filter(|e| kw.as_ref().is_none_or(|k| e.keywords.iter().any(|x| x.to_lowercase() == *k)))
        .filter(|e| edited.is_none_or(|x| e.edited == x))
        .collect();
    let limit = f(a, "limit").map(|l| l as usize).unwrap_or(500);
    let counts = json!({
        "photos": v.len(),
        "picks": v.iter().filter(|e| e.flag == Flag::Pick).count(),
        "rejects": v.iter().filter(|e| e.flag == Flag::Reject).count(),
        "edited": v.iter().filter(|e| e.edited).count(),
    });
    Ok(Output::Json(json!({
        "in_folder": counts,
        "matching": all.len(),
        "shown": all.len().min(limit),
        "photos": all.iter().take(limit).map(|e| entry_json(e)).collect::<Vec<_>>(),
    })))
}

fn t_info(a: &Value) -> anyhow::Result<Output> {
    let mut v = photos(&[need_s(a, "photo")?.to_string()], false)?;
    with_meta(&mut v);
    let e = v.first().ok_or_else(|| anyhow!("no photo"))?;
    let mut j = entry_json(e);
    if let Some(m) = &e.meta {
        j["lens"] = json!(m.lens);
    }
    j["settings"] = settings_json(&load_edits(&e.primary)?);
    Ok(Output::Json(j))
}

fn t_view(a: &Value) -> anyhow::Result<Output> {
    let v = photos(&[need_s(a, "photo")?.to_string()], false)?;
    let e = v.first().ok_or_else(|| anyhow!("no photo"))?;
    let size = f(a, "size").unwrap_or(1024.0).clamp(128.0, 2048.0) as u32;
    let img = if b(a, "edited").unwrap_or(true) && e.edited {
        crate::jobs::render_edited(&e.primary, size as usize)?
    } else {
        let pv = crate::formats::load_preview(e.preview_source(), size, false)?;
        image::DynamicImage::ImageRgb8(pv.img).thumbnail(size, size).to_rgb8()
    };
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::Cursor::new(&mut jpeg), 85).encode_image(&img)?;
    Ok(Output::Image { jpeg, info: json!({"photo": e.primary, "width": img.width(), "height": img.height(), "edited": e.edited}) })
}

fn t_set(a: &Value) -> anyhow::Result<Output> {
    let mut v = photos(&list(a, "photos"), false)?;
    let rating = f(a, "rating").map(|r| r.clamp(0.0, 5.0) as u8);
    let flag = match s(a, "flag") {
        Some("pick") => Some(Flag::Pick),
        Some("reject") => Some(Flag::Reject),
        Some("none") => Some(Flag::None),
        Some(x) => bail!("flag must be pick, reject or none (not {x})"),
        None => None,
    };
    let label = match s(a, "label") {
        Some("none") => Some(Label::None),
        Some(x) => Some(Label::ALL.into_iter().find(|l| l.name() == Some(x)).ok_or_else(|| anyhow!("label must be red, yellow, green, blue, purple or none"))?),
        None => None,
    };
    let add = list(a, "add_keywords");
    let remove: Vec<String> = list(a, "remove_keywords").iter().map(|k| k.to_lowercase()).collect();
    for e in &mut v {
        if let Some(r) = rating {
            e.rating = r;
        }
        if let Some(fl) = flag {
            e.flag = fl;
            e.flag_source = (fl != Flag::None).then(|| "user".to_string());
        }
        if let Some(l) = label {
            e.label = l;
        }
        e.keywords.retain(|k| !remove.contains(&k.to_lowercase()));
        for k in &add {
            if !e.keywords.iter().any(|x| x.eq_ignore_ascii_case(k)) {
                e.keywords.push(k.clone());
            }
        }
        write(e)?;
    }
    crate::sidecar::flush();
    Ok(Output::Json(json!({"changed": v.len(), "photos": v.iter().map(entry_json).collect::<Vec<_>>()})))
}

fn t_edit(a: &Value) -> anyhow::Result<Output> {
    let v = photos(&list(a, "photos"), false)?;
    let mut out = Vec::new();
    for e in &v {
        let mut ed = if b(a, "reset").unwrap_or(false) { crate::edits::Edits::default() } else { load_edits(&e.primary)? };
        if let Some(Value::Object(m)) = arg(a, "settings") {
            for (k, val) in m {
                let x = val.as_f64().ok_or_else(|| anyhow!("{k} needs a number"))? as f32;
                let relative = b(a, "relative").unwrap_or(false);
                match k.as_str() {
                    "rotate" => ed.turns = (((x / 90.0).round() as i32).rem_euclid(4)) as u8,
                    _ => {
                        let (_, lo, hi, _) = SETTINGS.iter().find(|s| s.0 == k).ok_or_else(|| anyhow!("unknown setting {k}"))?;
                        let slot = setting(&mut ed, k).unwrap();
                        *slot = if relative { *slot + x } else { x }.clamp(*lo, *hi);
                    }
                }
            }
        }
        if let Some(bw) = b(a, "black_and_white") {
            ed.mono = bw;
        }
        if let Some(on) = b(a, "auto_noise_reduction") {
            ed.nr_auto = on;
        }
        if let Some(Value::Array(c)) = arg(a, "crop") {
            let c: Vec<f32> = c.iter().filter_map(|x| x.as_f64().map(|v| v as f32)).collect();
            anyhow::ensure!(c.len() == 4, "crop is [x, y, width, height], each 0..1");
            ed.crop = Some([c[0], c[1], c[2], c[3]]);
        } else if arg(a, "crop").is_some_and(|c| c.as_str() == Some("none")) {
            ed.crop = None;
        }
        save_edits(&e.primary, &ed)?;
        out.push(json!({"photo": e.primary, "settings": settings_json(&ed)}));
    }
    Ok(Output::Json(json!({"edited": out})))
}

fn t_auto(a: &Value) -> anyhow::Result<Output> {
    let v = photos(&list(a, "photos"), b(a, "recursive").unwrap_or(false))?;
    let mode = s(a, "mode").unwrap_or("pro");
    let skip = b(a, "skip_edited").unwrap_or(false);
    let style = match (mode, s(a, "profile")) {
        ("my_style", name) => {
            let ps = crate::profiles::list();
            let p = match name {
                Some(n) => ps.into_iter().find(|p| p.name == n).ok_or_else(|| anyhow!("no profile called {n}"))?,
                None => ps.into_iter().next().ok_or_else(|| anyhow!("no profile yet: train one first"))?,
            };
            let _ = crate::brain::activate(crate::brain::Choice::Auto);
            let l = crate::brain::active().ok_or_else(|| anyhow!("no image model installed"))?;
            anyhow::ensure!(p.base_model == l.manifest.version, "profile {} was trained for another model size; retrain it", p.name);
            Some((p.edit.clone().ok_or_else(|| anyhow!("profile {} has no editing layer yet", p.name))?, p.strength, p.name.clone()))
        }
        ("pro", _) | ("auto", _) => None,
        (m, _) => bail!("mode is auto, pro or my_style (not {m})"),
    };
    if mode != "auto" {
        let _ = crate::brain::activate(crate::brain::Choice::Auto);
        anyhow::ensure!(style.is_some() || crate::editmodel::guesser().is_some(), "the Pro edit models are not installed; use mode auto");
    }
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(crate::formats::decode_slots().max(1)).build()?;
    let res: Vec<Value> = pool.install(|| {
        v.par_iter()
            .map(|e| {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> anyhow::Result<Value> {
                    let base = load_edits(&e.primary)?;
                    if skip && !base.is_default() {
                        return Ok(json!({"photo": e.primary, "skipped": "already edited"}));
                    }
                    let (lin, is_raw) = crate::formats::load_linear(&e.primary)?;
                    let small = lin.downscaled(crate::auto::AUTO_EDGE * 2);
                    drop(lin);
                    let (ed, note) = match mode {
                        "auto" => (crate::auto::algorithmic(&small, is_raw, &base), "algorithmic auto edit".to_string()),
                        _ => {
                            let st = style.as_ref().map(|(h, s, n)| (h, *s, n.as_str()));
                            crate::editmodel::auto_edit(&small, is_raw, &base, e.preview_source(), st, true)?
                        }
                    };
                    save_edits(&e.primary, &ed)?;
                    Ok(json!({"photo": e.primary, "how": note, "settings": settings_json(&ed)}))
                }));
                match r {
                    Ok(Ok(v)) => v,
                    Ok(Err(err)) => json!({"photo": e.primary, "error": format!("{err:#}")}),
                    Err(_) => json!({"photo": e.primary, "error": "the decoder crashed on this file"}),
                }
            })
            .collect()
    });
    Ok(Output::Json(json!({"results": res})))
}

fn t_presets(_: &Value) -> anyhow::Result<Output> {
    Ok(Output::Json(json!(crate::presets::all().iter().map(|p| json!({"name": p.name, "built_in": p.builtin})).collect::<Vec<_>>())))
}

fn t_preset(a: &Value) -> anyhow::Result<Output> {
    let name = need_s(a, "preset")?;
    let p = crate::presets::all().into_iter().find(|p| p.name.eq_ignore_ascii_case(name)).ok_or_else(|| anyhow!("no preset called {name} (see list_presets)"))?;
    let v = photos(&list(a, "photos"), false)?;
    for e in &v {
        let ed = crate::presets::apply(&p.edits, &load_edits(&e.primary)?);
        save_edits(&e.primary, &ed)?;
    }
    Ok(Output::Json(json!({"applied": p.name, "photos": v.len()})))
}

/// Measure photos the way the app's thumbnails do (sharpness, exposure, faces, eyes).
fn measure(v: &mut [Entry]) {
    use rayon::prelude::*;
    v.par_iter_mut().for_each(|e| {
        if let Ok(pv) = crate::formats::load_preview(e.preview_source(), 1024, false) {
            let mut m = crate::cull::analyze(&pv.img);
            m.faces = crate::faces::detect(&pv.img);
            e.metrics = Some(m);
        }
    });
}

/// Fingerprints for the general culling model or a profile, with the model the speed test picks.
fn fingerprints(v: &mut [Entry]) -> Option<std::sync::Arc<crate::brain::Loaded>> {
    use rayon::prelude::*;
    let _ = crate::brain::activate(crate::brain::Choice::Auto);
    let l = crate::brain::active()?;
    v.par_iter_mut().for_each(|e| {
        e.fp = crate::brain::fingerprint_file_with(&l, e.preview_source(), false, true).ok().map(std::sync::Arc::new);
    });
    Some(l)
}

fn scored_library(paths: &[String], recursive: bool, profile: Option<&str>) -> anyhow::Result<(crate::library::Library, String)> {
    let mut v = photos(paths, recursive)?;
    with_meta(&mut v);
    v.sort_by_key(|e| (e.time_key(), e.name.clone()));
    measure(&mut v);
    let l = fingerprints(&mut v);
    let mut lib = crate::library::Library::default();
    lib.add_entries(v);
    let mut how = "hand-made score (sharpness, exposure, faces and eyes)".to_string();
    if let Some(l) = &l {
        let p = match profile {
            Some(n) => Some(crate::profiles::list().into_iter().find(|p| p.name == n).ok_or_else(|| anyhow!("no profile called {n}"))?),
            None => None,
        };
        if let Some(p) = p {
            anyhow::ensure!(p.base_model == l.manifest.version, "profile {} was trained for another model size; retrain it", p.name);
            let head = p.cull.clone().ok_or_else(|| anyhow!("profile {} has no culling layer yet", p.name))?;
            lib.cull_layer = Some((std::sync::Arc::new(head), p.strength));
            how = format!("your profile “{}” with the hand-made score", p.name);
        } else if crate::brain::aesthetic().is_some() {
            lib.aesthetic = Some(crate::cull::AESTHETIC_WEIGHT);
            how = "aesthetic model (fine-tuned on photographers' ratings) with the hand-made score".into();
        } else if let Some(net) = crate::editmodel::cull_general(l.size, &l.manifest.version) {
            lib.general_cull = Some((net, 0.5));
            how = "photographers' ratings model (AVA) with the hand-made score".into();
        }
    }
    lib.regroup();
    Ok((lib, how))
}

fn t_cull(a: &Value) -> anyhow::Result<Output> {
    let (mut lib, how) = scored_library(&list(a, "photos"), b(a, "recursive").unwrap_or(false), s(a, "profile"))?;
    let assess: Vec<Option<crate::cull::Assessment>> = lib.entries.iter().map(|e| e.assess.clone()).collect();
    let target = f(a, "keep").map(|k| k as usize);
    let d = crate::cull::decide(&assess, f(a, "strictness").unwrap_or(0.5).clamp(0.0, 1.0) as f32, target);
    let apply = b(a, "apply").unwrap_or(true);
    let mut rows = Vec::new();
    let (mut picks, mut highs, mut rejects) = (0, 0, 0);
    for (i, dec) in d.into_iter().enumerate() {
        let e = &mut lib.entries[i];
        let mine = e.flag != Flag::None && !matches!(e.flag_source.as_deref(), Some("cull") | Some("ai"));
        let (word, flag, rating) = match dec {
            crate::cull::Decision::Pick => ("pick", Flag::Pick, None),
            crate::cull::Decision::Highlight => ("highlight", Flag::Pick, (e.rating == 0).then_some(5u8)),
            crate::cull::Decision::Reject => ("reject", Flag::Reject, None),
            crate::cull::Decision::Leave => ("leave", Flag::None, None),
        };
        match word {
            "pick" => picks += 1,
            "highlight" => highs += 1,
            "reject" => rejects += 1,
            _ => {}
        }
        let a = e.assess.as_ref();
        rows.push(json!({
            "photo": e.primary,
            "decision": word,
            "score": a.map(|a| a.score),
            "why": a.map(|a| a.reasons.clone()).unwrap_or_default(),
            "kept_your_flag": mine,
        }));
        if apply && !mine && (flag != e.flag || rating.is_some()) {
            e.flag = flag;
            e.flag_source = (flag != Flag::None).then(|| "cull".to_string());
            if let Some(r) = rating {
                e.rating = r;
            }
            write(e)?;
        }
    }
    crate::sidecar::flush();
    Ok(Output::Json(json!({
        "ranked_with": how,
        "applied": apply,
        "selected": picks + highs,
        "highlights": highs,
        "rejected": rejects,
        "note": "your own picks and rejects are never changed",
        "photos": rows,
    })))
}

fn t_rate(a: &Value) -> anyhow::Result<Output> {
    let (lib, how) = scored_library(&list(a, "photos"), b(a, "recursive").unwrap_or(false), s(a, "profile"))?;
    let mut rows: Vec<(u8, Value)> = lib
        .entries
        .iter()
        .map(|e| {
            let a = e.assess.as_ref();
            let sc = a.map(|a| a.score).unwrap_or(0);
            (sc, json!({"photo": e.primary, "score": sc, "best_of_its_burst": a.map(|a| a.best_in_group), "problems": a.map(|a| a.reasons.clone()).unwrap_or_default()}))
        })
        .collect();
    rows.sort_by(|x, y| y.0.cmp(&x.0));
    Ok(Output::Json(json!({"scored_with": how, "best_first": rows.into_iter().map(|r| r.1).collect::<Vec<_>>()})))
}

fn t_export(a: &Value) -> anyhow::Result<Output> {
    let v = photos(&list(a, "photos"), false)?;
    let mut st = crate::export::Settings::default();
    if let Some(d) = s(a, "folder") {
        st.folder = expand(d);
    }
    if let Some(fm) = s(a, "format") {
        let fmt = crate::export::Format::ALL.into_iter().find(|x| x.ext() == fm || x.label().eq_ignore_ascii_case(fm)).ok_or_else(|| anyhow!("format must be one of jpg, png, tif, webp, avif, bmp"))?;
        st.formats = vec![fmt];
    }
    if let Some(q) = f(a, "quality") {
        st.quality = q.clamp(1.0, 100.0) as u8;
    }
    st.long_edge = f(a, "long_edge").map(|x| x as u32);
    if let Some(t) = s(a, "name_template") {
        st.template = t.to_string();
    }
    let mut written = Vec::new();
    let mut errors = Vec::new();
    for (i, e) in v.iter().enumerate() {
        let item = crate::export::Item { primary: e.primary.clone(), preview_src: e.preview_source().to_path_buf(), rating: e.rating };
        match crate::export::export_one(&item, i + 1, &st) {
            Ok(w) => written.extend(w),
            Err(err) => errors.push(format!("{}: {err:#}", e.name)),
        }
    }
    Ok(Output::Json(json!({"written": written, "errors": errors})))
}

fn t_organize(a: &Value) -> anyhow::Result<Output> {
    let root = expand(need_s(a, "folder")?);
    let mut v = photos(&[root.to_string_lossy().into_owned()], true)?;
    with_meta(&mut v);
    for (i, e) in v.iter_mut().enumerate() {
        e.id = i;
    }
    let refs: Vec<&Entry> = v.iter().collect();
    let plan = crate::process::plan(&refs, std::slice::from_ref(&root));
    let moves = |p: &[(usize, Vec<crate::process::Move>)]| p.iter().flat_map(|(_, m)| m.iter().map(|m| json!({"from": m.from, "to": m.to}))).collect::<Vec<_>>();
    if !b(a, "apply").unwrap_or(false) {
        return Ok(Output::Json(json!({"applied": false, "photos_to_move": plan.len(), "moves": moves(&plan), "note": "nothing moved: call again with apply=true"})));
    }
    crate::sidecar::flush();
    let (done, errors) = crate::process::execute(&plan);
    Ok(Output::Json(json!({"applied": true, "photos_moved": done.len(), "errors": errors, "undo": "undo_organize puts them back"})))
}

fn t_undo_organize(_: &Value) -> anyhow::Result<Output> {
    let back = crate::process::undo_last()?;
    Ok(Output::Json(json!({"files_moved_back": back.len()})))
}

fn t_categorize(a: &Value) -> anyhow::Result<Output> {
    use rayon::prelude::*;
    let mut v = photos(&list(a, "photos"), b(a, "recursive").unwrap_or(false))?;
    with_meta(&mut v);
    let cats: Vec<Vec<String>> = v
        .par_iter()
        .map(|e| {
            crate::formats::load_preview(e.preview_source(), 384, false)
                .map(|pv| {
                    let faces = crate::faces::detect(&pv.img);
                    crate::process::categorize(&pv.img, &faces, e.meta.as_ref())
                })
                .unwrap_or_default()
        })
        .collect();
    let mut out = Vec::new();
    for (e, c) in v.iter_mut().zip(cats) {
        e.keywords.retain(|k| !crate::process::CATEGORIES.contains(&k.as_str()));
        e.keywords.extend(c.clone());
        write(e)?;
        out.push(json!({"photo": e.primary, "categories": c}));
    }
    crate::sidecar::flush();
    Ok(Output::Json(json!({"photos": out})))
}

fn t_move(a: &Value) -> anyhow::Result<Output> {
    let mut v = photos(&list(a, "photos"), false)?;
    for (i, e) in v.iter_mut().enumerate() {
        e.id = i;
    }
    let dest = expand(need_s(a, "destination")?);
    let copy = b(a, "copy").unwrap_or(false);
    let refs: Vec<&Entry> = v.iter().collect();
    let (plans, mut errors) = crate::manage::plan_transfer(&refs, &dest);
    match crate::manage::run(crate::manage::Op::Transfer { plans, copy }) {
        crate::manage::Outcome::Moved { done, errors: e } => {
            errors.extend(e);
            Ok(Output::Json(json!({"moved": done.len(), "to": dest, "errors": errors})))
        }
        crate::manage::Outcome::Copied { n, errors: e, .. } => {
            errors.extend(e);
            Ok(Output::Json(json!({"copied": n, "to": dest, "errors": errors})))
        }
        crate::manage::Outcome::Trashed { .. } => unreachable!(),
    }
}

fn t_trash(a: &Value) -> anyhow::Result<Output> {
    let v = photos(&list(a, "photos"), false)?;
    let items: Vec<(usize, Vec<PathBuf>)> = v.iter().enumerate().map(|(i, e)| (i, crate::manage::files_of(e))).collect();
    match crate::manage::run(crate::manage::Op::Trash(items)) {
        crate::manage::Outcome::Trashed { ids, errors } => Ok(Output::Json(json!({"moved_to_trash": ids.len(), "errors": errors, "note": "they can be restored from the system Trash"}))),
        _ => unreachable!(),
    }
}

fn t_profiles(_: &Value) -> anyhow::Result<Output> {
    Ok(Output::Json(json!(
        crate::profiles::list()
            .iter()
            .map(|p| json!({
                "name": p.name,
                "model": p.base_model,
                "strength": p.strength,
                "culling": p.cull_check.as_ref().map(|c| c.text()),
                "editing": p.edit_check.as_ref().map(|c| c.text()),
            }))
            .collect::<Vec<_>>()
    )))
}

fn t_train(a: &Value) -> anyhow::Result<Output> {
    let name = need_s(a, "name")?;
    let size = s(a, "size").and_then(|x| crate::brain::Size::ALL.into_iter().find(|s| s.file() == x));
    crate::brain::activate(size.map(crate::brain::Choice::Fixed).unwrap_or(crate::brain::Choice::Auto))?;
    let l = crate::brain::active().ok_or_else(|| anyhow!("no image model installed in {}", crate::brain::models_dir().display()))?;
    let mut p = crate::profiles::list().into_iter().find(|p| p.name == name).unwrap_or_else(|| crate::profiles::new_profile(name));
    let folders = list(a, "folders");
    if !folders.is_empty() {
        p.folders = folders.iter().map(|f| expand(f)).collect();
    }
    let p = crate::profiles::train(p, &l, &Default::default())?;
    p.save()?;
    Ok(Output::Json(json!({
        "name": p.name,
        "culling": p.cull_check.as_ref().map(|c| c.text()),
        "editing": p.edit_check.as_ref().map(|c| c.text()),
        "learned_from": {"flags": p.cull_samples, "edits": p.edit_samples},
    })))
}

fn t_import_history(a: &Value) -> anyhow::Result<Output> {
    let roots: Vec<PathBuf> = list(a, "folders").iter().map(|f| expand(f)).collect();
    anyhow::ensure!(!roots.is_empty(), "give the folders to import from");
    let rep = crate::training::import(&crate::cli::import_items(&roots)).context("import")?;
    Ok(Output::Json(json!({"edits_added": rep.edits, "from_lightroom": rep.from_xmp, "flags_added": rep.flags})))
}

// ------------------------------------------------------------------ checking the culling

/// `stillscraft --cull-check [FLAGS.jsonl]`: how well Smart cull without a profile agrees with
/// hand-culled shoots (the training history's picks and rejects by default): for each way of
/// scoring, how often a pick scores above a reject of the same shoot, and what the cull would do
/// with them.
pub fn cull_check(rest: &[String]) -> anyhow::Result<()> {
    let path = rest.first().map(PathBuf::from).unwrap_or_else(|| dirs::data_dir().unwrap_or_default().join("stillscraft/training/flags.jsonl"));
    let mut keep: std::collections::HashMap<PathBuf, bool> = Default::default();
    for l in std::fs::read_to_string(&path)?.lines() {
        let v: Value = serde_json::from_str(l)?;
        if let (Some(p), Some(f)) = (v["photo"].as_str(), v["flag"].as_str())
            && (f == "pick" || f == "reject")
        {
            keep.insert(PathBuf::from(p), f == "pick");
        }
    }
    let mut folders: Vec<PathBuf> = keep.keys().filter_map(|p| p.parent().map(Path::to_path_buf)).collect();
    folders.sort();
    folders.dedup();
    let weights = [0.0f32, 0.25, 0.5, 0.75, 1.0];
    // (label) -> (pairs right, pairs, picks kept, picks, rejects rejected, rejects)
    let mut table: Vec<(String, [f64; 6])> = Vec::new();
    for folder in &folders {
        let (mut lib, _) = scored_library(&[folder.to_string_lossy().into_owned()], false, None)?;
        let general = crate::brain::active().and_then(|l| crate::editmodel::cull_general(l.size, &l.manifest.version));
        let mut configs: Vec<(String, Option<f32>, Option<f32>)> = vec![("hand-made score only".into(), None, None)];
        if general.is_some() {
            configs.extend(weights[1..].iter().map(|w| (format!("AVA head {w:.2}"), Some(*w), None)));
        }
        if crate::brain::aesthetic().is_some() {
            configs.extend(weights[1..].iter().map(|w| (format!("aesthetic model {w:.2}"), None, Some(*w))));
        }
        for (label, g, a) in configs {
            lib.general_cull = g.and_then(|w| general.clone().map(|n| (n, w)));
            lib.aesthetic = a;
            lib.regroup();
            let rows: Vec<(f32, bool, bool)> = lib
                .entries
                .iter()
                .filter_map(|e| {
                    let k = *keep.get(&e.primary)?;
                    Some((e.assess.as_ref()?.score as f32, k, e.assess.as_ref()?.best_in_group))
                })
                .collect();
            let assess: Vec<Option<crate::cull::Assessment>> = lib.entries.iter().map(|e| e.assess.clone()).collect();
            let d = crate::cull::decide(&assess, 0.5, None);
            let mut t = [0f64; 6];
            for (x, kx, _) in &rows {
                for (y, ky, _) in &rows {
                    if *kx && !*ky {
                        t[1] += 1.0;
                        t[0] += if x > y { 1.0 } else if x == y { 0.5 } else { 0.0 };
                    }
                }
            }
            for (e, dec) in lib.entries.iter().zip(&d) {
                if let Some(k) = keep.get(&e.primary) {
                    let rejected = matches!(dec, crate::cull::Decision::Reject);
                    if *k {
                        t[3] += 1.0;
                        t[2] += (!rejected) as u8 as f64;
                    } else {
                        t[5] += 1.0;
                        t[4] += rejected as u8 as f64;
                    }
                }
            }
            match table.iter_mut().find(|r| r.0 == label) {
                Some(r) => (0..6).for_each(|i| r.1[i] += t[i]),
                None => table.push((label, t)),
            }
        }
    }
    println!("{} shoots, {} hand-flagged photos", folders.len(), keep.len());
    for (label, t) in &table {
        println!("{label:<24} pick above reject {:>5.1}%   keeps {:>3.0}% of your picks, rejects {:>3.0}% of your rejects", 100.0 * t[0] / t[1].max(1.0), 100.0 * t[2] / t[3].max(1.0), 100.0 * t[4] / t[5].max(1.0));
    }
    Ok(())
}

// ------------------------------------------------------------------ the table

fn photos_schema(desc: &str) -> Value {
    json!({"type": "array", "items": {"type": "string"}, "description": desc})
}

pub fn tools() -> Vec<Tool> {
    let settings_desc = SETTINGS.iter().map(|(n, lo, hi, u)| format!("{n} {lo}..{hi}{}", if u.is_empty() { String::new() } else { format!(" ({u})") })).collect::<Vec<_>>().join(", ");
    let some_photos = "photo files or folders (a folder means every photo in it)";
    vec![
        Tool {
            name: "list_photos",
            description: "List the photos in a folder with rating, flag (pick/reject), colour label, keywords, whether they are edited, capture time and camera. Filters are optional.",
            schema: json!({"type": "object", "required": ["folder"], "properties": {
                "folder": {"type": "string"},
                "recursive": {"type": "boolean", "description": "include subfolders (default false)"},
                "flag": {"type": "string", "enum": ["pick", "reject", "none"]},
                "min_rating": {"type": "integer", "minimum": 0, "maximum": 5},
                "keyword": {"type": "string"},
                "edited": {"type": "boolean"},
                "limit": {"type": "integer", "description": "most photos to return (default 500)"}}}),
            read_only: true,
            destructive: false,
            run: t_list,
        },
        Tool {
            name: "photo_info",
            description: "Everything about one photo: rating, flag, label, keywords, camera, lens, exposure and its current edit settings.",
            schema: json!({"type": "object", "required": ["photo"], "properties": {"photo": {"type": "string"}}}),
            read_only: true,
            destructive: false,
            run: t_info,
        },
        Tool {
            name: "view_photo",
            description: "Look at a photo: returns it as an image (with its edits applied unless edited=false). Use it to judge a photo or check an edit.",
            schema: json!({"type": "object", "required": ["photo"], "properties": {
                "photo": {"type": "string"},
                "size": {"type": "integer", "description": "long edge in pixels, 128..2048 (default 1024)"},
                "edited": {"type": "boolean", "description": "show the edit (default true) or the original"}}}),
            read_only: true,
            destructive: false,
            run: t_view,
        },
        Tool {
            name: "set_photos",
            description: "Set rating, flag (pick, reject, none), colour label and/or keywords of photos. Written to the photos' sidecars (and XMP for Lightroom).",
            schema: json!({"type": "object", "required": ["photos"], "properties": {
                "photos": photos_schema(some_photos),
                "rating": {"type": "integer", "minimum": 0, "maximum": 5},
                "flag": {"type": "string", "enum": ["pick", "reject", "none"]},
                "label": {"type": "string", "enum": ["red", "yellow", "green", "blue", "purple", "none"]},
                "add_keywords": {"type": "array", "items": {"type": "string"}},
                "remove_keywords": {"type": "array", "items": {"type": "string"}}}}),
            read_only: false,
            destructive: false,
            run: t_set,
        },
        Tool {
            name: "edit_photos",
            description: Box::leak(format!("Change edit settings of photos (non-destructive; the files are never changed). Settings: {settings_desc}, rotate (0/90/180/270). Values are absolute unless relative=true. reset=true starts from no edit.").into_boxed_str()),
            schema: json!({"type": "object", "required": ["photos"], "properties": {
                "photos": photos_schema(some_photos),
                "settings": {"type": "object", "additionalProperties": {"type": "number"}, "description": "e.g. {\"exposure\": 0.5, \"shadows\": 30}"},
                "relative": {"type": "boolean", "description": "add to the current values instead of setting them"},
                "reset": {"type": "boolean"},
                "black_and_white": {"type": "boolean"},
                "auto_noise_reduction": {"type": "boolean", "description": "clean noise by as much as the photo has (on by default)"},
                "crop": {"description": "[x, y, width, height] as fractions 0..1 of the rotated photo, or \"none\""}}}),
            read_only: false,
            destructive: false,
            run: t_edit,
        },
        Tool {
            name: "auto_edit",
            description: "Auto edit photos. mode: \"pro\" (default) = Stillscraft's model learned from professional retouchers' edits, which renders variations and keeps the best-looking; \"my_style\" = like the user, from a trained profile; \"auto\" = algorithmic. Takes about a second per photo.",
            schema: json!({"type": "object", "required": ["photos"], "properties": {
                "photos": photos_schema(some_photos),
                "mode": {"type": "string", "enum": ["pro", "my_style", "auto"]},
                "profile": {"type": "string", "description": "profile for my_style (default: the first one)"},
                "skip_edited": {"type": "boolean", "description": "leave photos that already have an edit"},
                "recursive": {"type": "boolean"}}}),
            read_only: false,
            destructive: false,
            run: t_auto,
        },
        Tool {
            name: "list_presets",
            description: "The looks that apply_preset can use (built in and the user's own).",
            schema: json!({"type": "object", "properties": {}}),
            read_only: true,
            destructive: false,
            run: t_presets,
        },
        Tool {
            name: "apply_preset",
            description: "Apply a preset look to photos. Exposure and white balance from an earlier edit are kept where the preset leaves them alone; crop and rotation are never touched.",
            schema: json!({"type": "object", "required": ["photos", "preset"], "properties": {"photos": photos_schema(some_photos), "preset": {"type": "string"}}}),
            read_only: false,
            destructive: false,
            run: t_preset,
        },
        Tool {
            name: "smart_cull",
            description: "Cull photos: groups bursts and near-duplicates, keeps the best frame of each, marks highlights (5 stars), and rejects blurry, closed-eye, badly exposed and duplicate frames. Ranks with the user's profile if given, else a model of photographers' ratings. The user's own picks and rejects are never changed. apply=false only reports.",
            schema: json!({"type": "object", "required": ["photos"], "properties": {
                "photos": photos_schema(some_photos),
                "keep": {"type": "integer", "description": "keep about this many photos"},
                "strictness": {"type": "number", "minimum": 0, "maximum": 1, "description": "0 keeps a lot, 1 very few (default 0.5; ignored with keep)"},
                "profile": {"type": "string"},
                "apply": {"type": "boolean", "description": "set the flags (default true)"},
                "recursive": {"type": "boolean"}}}),
            read_only: false,
            destructive: false,
            run: t_cull,
        },
        Tool {
            name: "rate_photos",
            description: "Score photos 0..100 (best first) with the problems found (blur, closed eyes, exposure, duplicates). Changes nothing.",
            schema: json!({"type": "object", "required": ["photos"], "properties": {"photos": photos_schema(some_photos), "profile": {"type": "string"}, "recursive": {"type": "boolean"}}}),
            read_only: true,
            destructive: false,
            run: t_rate,
        },
        Tool {
            name: "export_photos",
            description: "Export photos with their edits to image files.",
            schema: json!({"type": "object", "required": ["photos"], "properties": {
                "photos": photos_schema(some_photos),
                "folder": {"type": "string", "description": "default ~/Pictures/Stillscraft exports"},
                "format": {"type": "string", "enum": ["jpg", "png", "tif", "webp", "avif", "bmp"]},
                "quality": {"type": "integer", "minimum": 1, "maximum": 100},
                "long_edge": {"type": "integer", "description": "resize so the long edge is this many pixels"},
                "name_template": {"type": "string", "description": "tokens {name} {seq} {date} {rating} {camera}"}}}),
            read_only: false,
            destructive: false,
            run: t_export,
        },
        Tool {
            name: "categorize",
            description: "Add category keywords (People, Portrait, Group, Landscape, Nature, Sunset, Night, Astro, Indoor, Monochrome, Close-up).",
            schema: json!({"type": "object", "required": ["photos"], "properties": {"photos": photos_schema(some_photos), "recursive": {"type": "boolean"}}}),
            read_only: false,
            destructive: false,
            run: t_categorize,
        },
        Tool {
            name: "organize_folder",
            description: "Sort a folder's photos (with their sidecars) into Year/Year-Month-Day subfolders by capture date. Only reports the plan unless apply=true. undo_organize reverses it.",
            schema: json!({"type": "object", "required": ["folder"], "properties": {"folder": {"type": "string"}, "apply": {"type": "boolean"}}}),
            read_only: false,
            destructive: true,
            run: t_organize,
        },
        Tool {
            name: "undo_organize",
            description: "Put back the files moved by the last organize_folder.",
            schema: json!({"type": "object", "properties": {}}),
            read_only: false,
            destructive: true,
            run: t_undo_organize,
        },
        Tool {
            name: "move_photos",
            description: "Move (or copy) photos with their RAW/JPEG partner, sidecars and XMP into another folder. Never overwrites.",
            schema: json!({"type": "object", "required": ["photos", "destination"], "properties": {"photos": photos_schema(some_photos), "destination": {"type": "string"}, "copy": {"type": "boolean"}}}),
            read_only: false,
            destructive: true,
            run: t_move,
        },
        Tool {
            name: "trash_photos",
            description: "Move photos (with their partner files and sidecars) to the system Trash, where they can be restored. Ask the user before using this.",
            schema: json!({"type": "object", "required": ["photos"], "properties": {"photos": photos_schema("photo files")}}),
            read_only: false,
            destructive: true,
            run: t_trash,
        },
        Tool {
            name: "list_profiles",
            description: "The user's style profiles and how well each matches their culling and editing on held-back photos.",
            schema: json!({"type": "object", "properties": {}}),
            read_only: true,
            destructive: false,
            run: t_profiles,
        },
        Tool {
            name: "train_profile",
            description: "Train (or refit) a style profile from the user's own past picks, rejects and edits. Takes seconds to minutes.",
            schema: json!({"type": "object", "required": ["name"], "properties": {
                "name": {"type": "string"},
                "size": {"type": "string", "enum": ["fast", "balanced", "best"]},
                "folders": {"type": "array", "items": {"type": "string"}, "description": "only learn from photos under these folders"}}}),
            read_only: false,
            destructive: false,
            run: t_train,
        },
        Tool {
            name: "import_history",
            description: "Add the user's past edits and flags (Stillscraft sidecars, Lightroom/Camera Raw XMP) under folders to the history profiles learn from.",
            schema: json!({"type": "object", "required": ["folders"], "properties": {"folders": {"type": "array", "items": {"type": "string"}}}}),
            read_only: false,
            destructive: false,
            run: t_import_history,
        },
    ]
}

/// Run a tool by name.
pub fn call(name: &str, args: &Value) -> anyhow::Result<Output> {
    let t = tools().into_iter().find(|t| t.name == name).ok_or_else(|| anyhow!("no tool called {name}"))?;
    let args = if args.is_null() { json!({}) } else { args.clone() };
    let r = (t.run)(&args);
    crate::sidecar::flush();
    r
}

// ------------------------------------------------------------------ command line

/// `stillscraft ctl` lists the tools; `stillscraft ctl TOOL [JSON] [PATH...] [--key value]...` runs one
/// and prints JSON. Plain arguments fill the tool's photos (or photo / folder); `--key value` sets
/// any argument (a value that parses as JSON is used as JSON, e.g. `--rating 4`, `--apply false`).
pub fn ctl(args: &[String]) -> anyhow::Result<()> {
    let Some(name) = args.first() else {
        println!("stillscraft ctl TOOL [PATH...] [--key value]...   (or a JSON object of arguments)\n");
        for t in tools() {
            let req: Vec<String> = t.schema["required"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(str::to_string)).collect();
            let opt: Vec<String> = t.schema["properties"].as_object().into_iter().flatten().map(|(k, _)| k.clone()).filter(|k| !req.contains(k)).collect();
            println!("  {:<16} {}", t.name, t.description.chars().take(110).collect::<String>());
            println!("  {:<16} needs: {}   optional: {}\n", "", if req.is_empty() { "-".into() } else { req.join(", ") }, if opt.is_empty() { "-".into() } else { opt.join(", ") });
        }
        return Ok(());
    };
    let tool = tools().into_iter().find(|t| t.name == name.replace('-', "_")).ok_or_else(|| anyhow!("no tool called {name} (run `stillscraft ctl` for the list)"))?;
    let props = tool.schema["properties"].clone();
    let mut a = serde_json::Map::new();
    let mut plain = Vec::new();
    let mut out_file = None;
    let mut it = args[1..].iter();
    while let Some(x) = it.next() {
        if let Some(k) = x.strip_prefix("--") {
            let k = k.replace('-', "_");
            let val = it.next().ok_or_else(|| anyhow!("--{k} needs a value"))?;
            if k == "out" {
                out_file = Some(PathBuf::from(val));
                continue;
            }
            let v: Value = serde_json::from_str(val).unwrap_or_else(|_| Value::String(val.clone()));
            let is_array = props[&k]["type"] == "array";
            match a.get_mut(&k) {
                Some(Value::Array(arr)) => arr.push(v),
                _ if is_array && !v.is_array() => {
                    a.insert(k, Value::Array(vec![v]));
                }
                _ => {
                    a.insert(k, v);
                }
            }
        } else if x.starts_with('{') {
            if let Value::Object(m) = serde_json::from_str(x).context("the JSON arguments")? {
                a.extend(m);
            }
        } else {
            plain.push(Value::String(x.clone()));
        }
    }
    if !plain.is_empty() {
        let key = ["photos", "photo", "folder", "folders", "name"].into_iter().find(|k| props.get(*k).is_some()).ok_or_else(|| anyhow!("{name} takes no paths"))?;
        if props[key]["type"] == "array" {
            a.insert(key.into(), Value::Array(plain));
        } else {
            a.insert(key.into(), plain.remove(0));
        }
    }
    match call(&tool.name.to_string(), &Value::Object(a))? {
        Output::Json(v) => println!("{}", serde_json::to_string_pretty(&v)?),
        Output::Image { jpeg, mut info } => {
            let path = out_file.unwrap_or_else(|| std::env::temp_dir().join(format!("stillscraft-view-{}.jpg", std::process::id())));
            std::fs::write(&path, jpeg)?;
            info["saved_to"] = json!(path);
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ MCP server

/// Serve the tools over MCP (JSON-RPC 2.0, one message per line on stdin/stdout). Logs go to stderr.
pub fn mcp() -> anyhow::Result<()> {
    use base64::Engine;
    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let send = |out: &mut std::io::Stdout, v: Value| -> anyhow::Result<()> {
        writeln!(out, "{}", serde_json::to_string(&v)?)?;
        out.flush()?;
        Ok(())
    };
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                send(&mut stdout, json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("parse error: {e}")}}))?;
                continue;
            }
        };
        let id = msg.get("id").cloned();
        let method = msg["method"].as_str().unwrap_or_default();
        let Some(id) = id else { continue }; // a notification: nothing to answer
        let result: Result<Value, (i64, String)> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "stillscraft", "version": env!("CARGO_PKG_VERSION")},
                "instructions": "Stillscraft is a photo culling and editing app. Photos are named by file path; a folder stands for all photos in it. Start with list_photos on a folder, use view_photo to look at photos, smart_cull or set_photos to pick and reject, auto_edit or edit_photos to edit, export_photos to save results. Edits are non-destructive. Ask the user before trash_photos, move_photos or organize_folder with apply=true."
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tools().iter().map(|t| json!({
                "name": t.name,
                "description": t.description,
                "inputSchema": t.schema,
                "annotations": {"readOnlyHint": t.read_only, "destructiveHint": t.destructive, "openWorldHint": false},
            })).collect::<Vec<_>>()})),
            "tools/call" => {
                let name = msg["params"]["name"].as_str().unwrap_or_default().to_string();
                let args = msg["params"]["arguments"].clone();
                let r = std::panic::catch_unwind(|| call(&name, &args)).unwrap_or_else(|_| Err(anyhow!("internal error (details in {})", crate::crash_log_path().display())));
                Ok(match r {
                    Ok(Output::Json(v)) => json!({"content": [{"type": "text", "text": serde_json::to_string_pretty(&v).unwrap_or_default()}], "isError": false}),
                    Ok(Output::Image { jpeg, info }) => json!({"content": [
                        {"type": "image", "data": base64::engine::general_purpose::STANDARD.encode(&jpeg), "mimeType": "image/jpeg"},
                        {"type": "text", "text": info.to_string()},
                    ], "isError": false}),
                    Err(e) => json!({"content": [{"type": "text", "text": format!("{e:#}")}], "isError": true}),
                })
            }
            "resources/list" => Ok(json!({"resources": []})),
            "prompts/list" => Ok(json!({"prompts": []})),
            m => Err((-32601, format!("unknown method {m}"))),
        };
        let reply = match result {
            Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
            Err((code, message)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}),
        };
        send(&mut stdout, reply)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_photo() -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("stillscraft-ctl-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.jpg");
        image::RgbImage::from_fn(64, 48, |x, y| image::Rgb([(x * 4) as u8, (y * 5) as u8, 128])).save(&p).unwrap();
        (dir, p)
    }

    fn json(o: Output) -> Value {
        match o {
            Output::Json(v) => v,
            Output::Image { info, .. } => info,
        }
    }

    #[test]
    fn rates_flags_edits_and_lists_a_photo() {
        let (dir, p) = one_photo();
        let ps = p.to_string_lossy().to_string();
        call("set_photos", &json!({"photos": [ps], "rating": 4, "flag": "pick", "add_keywords": ["beach"]})).unwrap();
        call("edit_photos", &json!({"photos": [ps], "settings": {"exposure": 0.5, "shadows": 20}})).unwrap();
        let e = json(call("edit_photos", &json!({"photos": [ps], "settings": {"exposure": 0.25}, "relative": true})).unwrap());
        assert_eq!(e["edited"][0]["settings"]["exposure"], json!(0.75));
        let l = json(call("list_photos", &json!({"folder": dir, "flag": "pick"})).unwrap());
        assert_eq!(l["matching"], 1);
        let ph = &l["photos"][0];
        assert_eq!((ph["rating"].as_u64(), ph["edited"].as_bool()), (Some(4), Some(true)));
        assert_eq!(ph["keywords"], json!(["beach"]));
        let v = json(call("view_photo", &json!({"photo": ps, "size": 128})).unwrap());
        assert_eq!(v["width"], 64, "a small photo is not enlarged");
        assert!(call("set_photos", &json!({"photos": [ps], "flag": "maybe"})).is_err());
        assert!(call("edit_photos", &json!({"photos": [ps], "settings": {"sparkle": 3}})).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
