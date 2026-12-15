//! Headless commands for the personal models (no window opens):
//!
//! ```text
//! stillscraft --import-history DIR...            add past edits and flags under DIR to the history
//! stillscraft --train-profile NAME [--size S] [--folder DIR]...
//!                                                train or refit a profile from the history
//! stillscraft --history-stats                    what the history holds
//! stillscraft --dataset EXPERTS.jsonl RAW_DIR OUT.jsonl [--size S] [--negs N]
//!                                                render training data for the edit guesser and rater
//! ```
//!
//! `--dataset` reads expert slider values (one JSON object per line: `name`, `expert`, `sliders`,
//! `unknown`), renders each RAW in `RAW_DIR/<name>.dng` with Stillscraft's own pipeline (neutral,
//! each expert's values, and N slightly wrong versions of each) and writes, per photo, the
//! fingerprint and tone summary of the neutral render and the rater's description of every
//! version. Photos already in OUT are skipped, so it can be stopped and started again.
//!
//! `S` is fast, balanced or best (default: the size the speed test picks).

use std::path::{Path, PathBuf};

use crate::brain::{Choice, Size};

/// Photos under `roots` as import items, with bursts from capture times (1 s gap) or look-alikes.
pub fn import_items(roots: &[PathBuf]) -> Vec<crate::training::ImportItem> {
    use rayon::prelude::*;
    let mut files = Vec::new();
    for r in roots {
        files.extend(crate::library::scan_folder(r));
    }
    let mut entries = crate::library::build_entries(files, 0);
    let times: Vec<Option<i64>> = entries.par_iter().map(|e| crate::meta::read(e.preview_source()).time_ms.or_else(|| crate::meta::read(&e.primary).time_ms)).collect();
    let mut idx: Vec<usize> = (0..entries.len()).collect();
    idx.sort_by_key(|&i| (entries[i].folder.clone(), times[i].unwrap_or(i64::MAX), entries[i].name.clone()));
    let sorted_times: Vec<Option<i64>> = idx.iter().map(|&i| times[i]).collect();
    let groups = crate::cull::bursts(&sorted_times, 1000);
    let mut members: std::collections::HashMap<usize, Vec<PathBuf>> = std::collections::HashMap::new();
    for (k, &i) in idx.iter().enumerate() {
        members.entry(groups[k]).or_default().push(entries[i].primary.clone());
    }
    let order: Vec<(usize, usize)> = idx.iter().enumerate().map(|(k, &i)| (i, groups[k])).collect();
    let mut out = Vec::with_capacity(entries.len());
    for (i, g) in order {
        let e = &mut entries[i];
        out.push(crate::training::ImportItem { photo: e.primary.clone(), preview: e.preview_source().to_path_buf(), group: members[&g].clone() });
    }
    out
}

fn size_arg(s: &str) -> Option<Size> {
    Size::ALL.into_iter().find(|x| x.file() == s)
}

/// Runs a command when the arguments ask for one; `None` means start the app as usual.
pub fn run(args: &[String]) -> Option<i32> {
    let cmd = args.get(1)?.as_str();
    let rest = &args[2..];
    let r: anyhow::Result<()> = match cmd {
        "--import-history" => (|| {
            let roots: Vec<PathBuf> = rest.iter().map(PathBuf::from).collect();
            let items = import_items(&roots);
            let rep = crate::training::import(&items)?;
            println!("{} photos looked at: {} edits ({} from Lightroom XMP) and {} flags added to {}", items.len(), rep.edits, rep.from_xmp, rep.flags, crate::training::dir().display());
            Ok(())
        })(),
        "--history-stats" => {
            let e = crate::training::load_edits();
            let f = crate::training::load_flags();
            fn by(v: Vec<&str>) -> std::collections::BTreeMap<String, usize> {
                let mut m = std::collections::BTreeMap::new();
                for s in v {
                    *m.entry(s.to_string()).or_default() += 1;
                }
                m
            }
            println!("edits: {} {:?}", e.len(), by(e.iter().map(|r| r.source.as_str()).collect()));
            println!("flags: {} {:?}", f.len(), by(f.iter().map(|r| r.flag.as_str()).collect()));
            println!("flags in bursts: {}", f.iter().filter(|r| r.group.len() > 1).count());
            Ok(())
        }
        "--train-profile" => (|| {
            let name = rest.first().ok_or_else(|| anyhow::anyhow!("give the profile a name"))?;
            let mut size = None;
            let mut folders = Vec::new();
            let mut it = rest[1..].iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--size" => size = it.next().and_then(|s| size_arg(s)),
                    "--folder" => folders.extend(it.next().map(PathBuf::from)),
                    _ => anyhow::bail!("unknown option {a}"),
                }
            }
            let picked = crate::brain::activate(size.map(Choice::Fixed).unwrap_or(Choice::Auto))?;
            let l = crate::brain::active().ok_or_else(|| anyhow::anyhow!("no fingerprint model installed in {}", crate::brain::models_dir().display()))?;
            println!("fingerprint model: {:?} ({})", picked, l.manifest.version);
            let existing = crate::profiles::list().into_iter().find(|p| p.name == *name);
            let mut p = existing.unwrap_or_else(|| crate::profiles::new_profile(name));
            if !folders.is_empty() {
                p.folders = folders;
            }
            let progress: crate::profiles::Progress = Default::default();
            let pr = progress.clone();
            let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let d2 = done.clone();
            let printer = std::thread::spawn(move || {
                let mut last = String::new();
                while !d2.load(std::sync::atomic::Ordering::Relaxed) {
                    let s = pr.lock().unwrap().clone();
                    if s != last {
                        eprintln!("{s}");
                        last = s;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(500));
                }
            });
            let t = std::time::Instant::now();
            let p = crate::profiles::train(p, &l, &progress);
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = printer.join();
            let p = p?;
            p.save()?;
            println!("saved {} in {:.1} s: {}", p.path().display(), t.elapsed().as_secs_f32(), p.summary());
            if let Some(c) = &p.cull_check {
                println!("culling: {}", c.text());
                println!("  held back {} photos; AUC {:.2} (hand-made score {:.2})", c.held_out, c.auc, c.formula_auc);
            }
            if let Some(c) = &p.edit_check {
                println!("editing: {}", c.text());
                let names: Vec<&str> = crate::auto::Knob::ALL.iter().map(|k| k.name()).collect();
                for (k, n) in names.iter().enumerate() {
                    println!("  {n:<12} error {:>6.2}  (average edit {:>6.2})", c.mae[k], c.average_mae[k]);
                }
            }
            Ok(())
        })(),
        "--dataset" => dataset(rest),
        "--embed" => embed_list(rest),
        "--try-auto" => (|| {
            // stillscraft --try-auto PHOTO [PROFILE]: print what each auto edit would set
            let photo = PathBuf::from(rest.first().ok_or_else(|| anyhow::anyhow!("give a photo"))?);
            crate::brain::activate(Choice::Auto)?;
            let (lin, is_raw) = crate::formats::load_linear(&photo)?;
            let small = lin.downscaled(crate::auto::AUTO_EDGE * 2);
            let base = crate::edits::Edits::default();
            let show = |what: &str, e: &crate::edits::Edits, t: std::time::Duration| {
                let s = crate::training::Sliders::of(e);
                println!("{what:<22} {:>6.2} {}  ({} ms)", s.0[0], s.0[1..].iter().map(|v| format!("{v:>5.0}")).collect::<String>(), t.as_millis());
            };
            println!("{:<22} {:>6} {}", "", "Exp", ["Con", "Hi", "Sh", "Wh", "Bl", "Temp", "Tint", "Vib", "Clar"].iter().map(|n| format!("{n:>5}")).collect::<String>());
            let t = std::time::Instant::now();
            show("algorithmic", &crate::auto::algorithmic(&small, is_raw, &base), t.elapsed());
            let profile = rest.get(1).and_then(|n| crate::profiles::list().into_iter().find(|p| &p.name == n));
            let preview = crate::profiles::preview_for(&photo);
            let st = profile.as_ref().and_then(|p| Some((p.edit.as_ref()?, p.strength, p.name.as_str())));
            for (label, full) in [("model, guess only", false), ("model + rater search", true)] {
                let t = std::time::Instant::now();
                let (e, note) = crate::editmodel::auto_edit(&small, is_raw, &base, &preview, st, full)?;
                show(label, &e, t.elapsed());
                println!("  {note}");
            }
            if let Some(sc) = crate::sidecar::sidecar_path(&photo).exists().then(|| crate::sidecar::Sidecar::load(&photo).ok()).flatten() {
                show("your saved edit", &crate::edits::Edits::from_stack(&sc.stack()).0, std::time::Duration::ZERO);
            }
            Ok(())
        })(),
        _ => return None,
    };
    Some(match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e:#}");
            1
        }
    })
}

#[derive(serde::Deserialize)]
struct ExpertLine {
    name: String,
    expert: String,
    sliders: [f32; 10],
    #[serde(default)]
    unknown: Vec<String>,
    /// the photo to start from, relative to the image folder (default `<name>.dng`)
    #[serde(default)]
    file: Option<String>,
    /// the retoucher's finished photo: temperature and tint listed as unknown are worked out
    /// from its colour (for edits where the as-shot white balance is not known)
    #[serde(default)]
    target: Option<String>,
}

/// Temperature and tint that make `render` match the colour of `target` (both sRGB, any size):
/// compares the average colour of mid-tone pixels, coarse grid then fine.
fn fit_white_balance(target: &image::RgbImage, render: &dyn Fn(f32, f32) -> image::RgbImage) -> (f32, f32) {
    // compare the same pixels in both: those that are near grey and mid-tone in the finished photo,
    // so a retoucher's changes to skin or sky colour are not mistaken for white balance
    let ratios = |p: &image::Rgb<u8>| {
        let [r, g, b] = p.0.map(|v| v as f32 + 1.0);
        ((r + 2.0 * g + b) / 4.0, (r / g).ln(), (b / g).ln())
    };
    let mut pick: Vec<(u32, u32)> = Vec::new();
    for (x, y, p) in target.enumerate_pixels() {
        let (l, a, b) = ratios(p);
        if (40.0..215.0).contains(&l) && a.abs() < 0.12 && b.abs() < 0.12 {
            pick.push((x, y));
        }
    }
    if pick.len() < (target.width() * target.height() / 40) as usize {
        // hardly anything grey: fall back to every mid-tone pixel
        pick = target.enumerate_pixels().filter(|(_, _, p)| (40.0..215.0).contains(&ratios(p).0)).map(|(x, y, _)| (x, y)).collect();
    }
    let cast = |img: &image::RgbImage| {
        let (mut sa, mut sb) = (0f32, 0f32);
        for &(x, y) in &pick {
            let (_, a, b) = ratios(img.get_pixel(x, y));
            sa += a;
            sb += b;
        }
        let n = pick.len().max(1) as f32;
        (sa / n, sb / n)
    };
    let want = cast(target);
    let err = |t: f32, i: f32| {
        let r = image::imageops::resize(&render(t, i), target.width(), target.height(), image::imageops::FilterType::Triangle);
        let c = cast(&r);
        (c.0 - want.0).powi(2) + (c.1 - want.1).powi(2)
    };
    let mut best = (0f32, 0f32, err(0.0, 0.0));
    // walk downhill at each step size until no neighbour is better (the answer can be anywhere in ±100)
    for step in [16f32, 6.0, 2.0] {
        loop {
            let (t0, i0, e0) = best;
            for dt in -1..=1 {
                for di in -1..=1 {
                    let (t, i) = ((t0 + dt as f32 * step).clamp(-100.0, 100.0), (i0 + di as f32 * step).clamp(-100.0, 100.0));
                    if (t, i) == (t0, i0) {
                        continue;
                    }
                    let e = err(t, i);
                    if e < best.2 {
                        best = (t, i, e);
                    }
                }
            }
            if best.2 >= e0 {
                break;
            }
        }
    }
    (best.0, best.1)
}

#[derive(serde::Serialize)]
struct Version {
    expert: String,
    sliders: [f32; 10],
    feats: Vec<f32>,
    /// distance from the expert's version, in small steps (0 for the expert's own)
    dist: f32,
}

#[derive(serde::Serialize)]
struct PhotoLine {
    name: String,
    fp: Vec<f32>,
    tone: Vec<f32>,
    neutral: Vec<f32>,
    experts: Vec<Version>,
    negs: Vec<Version>,
}

/// `--embed LIST.txt OUT.jsonl [--size S]`: fingerprint + tone summary of each image listed (one path
/// per line), exactly as the app computes them. Resumes: images already in OUT are skipped.
fn embed_list(rest: &[String]) -> anyhow::Result<()> {
    use rayon::prelude::*;
    use std::io::Write;
    anyhow::ensure!(rest.len() >= 2, "usage: --embed LIST.txt OUT.jsonl [--size fast|balanced|best]");
    let size = match rest.iter().position(|a| a == "--size") {
        Some(i) => rest.get(i + 1).and_then(|s| size_arg(s)).ok_or_else(|| anyhow::anyhow!("bad size"))?,
        None => Size::Best,
    };
    let l = crate::brain::load(size)?;
    let out = PathBuf::from(&rest[1]);
    let done: std::collections::HashSet<String> = std::fs::read_to_string(&out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()?.get("path")?.as_str().map(str::to_string))
        .collect();
    let todo: Vec<String> = std::fs::read_to_string(&rest[0])?.lines().map(str::trim).filter(|l| !l.is_empty() && !done.contains(*l)).map(str::to_string).collect();
    eprintln!("{} images to fingerprint with {} ({} already done)", todo.len(), l.manifest.version, done.len());
    let file = std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&out)?);
    let n = std::sync::atomic::AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    todo.par_iter().for_each(|path| {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> anyhow::Result<String> {
            let pv = crate::formats::load_preview(Path::new(path), 1024, false)?;
            let v = l.embed(&pv.img)?;
            let tone = crate::brain::tone(&pv.img);
            Ok(serde_json::json!({"path": path, "fp": v.iter().map(|x| (x * 1e5).round() / 1e5).collect::<Vec<_>>(), "tone": tone.to_vec()}).to_string() + "\n")
        }));
        match r {
            Ok(Ok(line)) => {
                let _ = file.lock().unwrap_or_else(|e| e.into_inner()).write_all(line.as_bytes());
                let k = n.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if k % 1000 == 0 {
                    eprintln!("{k}/{} in {:.0} s", todo.len(), t0.elapsed().as_secs_f32());
                }
            }
            Ok(Err(e)) => eprintln!("{path}: {e:#}"),
            Err(_) => eprintln!("{path}: crashed"),
        }
    });
    eprintln!("done: {} in {:.0} s", n.into_inner(), t0.elapsed().as_secs_f32());
    Ok(())
}

fn dataset(rest: &[String]) -> anyhow::Result<()> {
    use rayon::prelude::*;
    use std::io::Write;
    anyhow::ensure!(rest.len() >= 3, "usage: --dataset EXPERTS.jsonl RAW_DIR OUT.jsonl [--size S] [--negs N]");
    let (experts, raws, out) = (PathBuf::from(&rest[0]), PathBuf::from(&rest[1]), PathBuf::from(&rest[2]));
    let mut size = Size::Best;
    let mut negs = 8usize;
    let mut it = rest[3..].iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--size" => size = it.next().and_then(|s| size_arg(s)).ok_or_else(|| anyhow::anyhow!("bad size"))?,
            "--negs" => negs = it.next().and_then(|s| s.parse().ok()).ok_or_else(|| anyhow::anyhow!("bad --negs"))?,
            _ => anyhow::bail!("unknown option {a}"),
        }
    }
    let l = crate::brain::load(size)?;
    let mut by: std::collections::BTreeMap<String, Vec<ExpertLine>> = Default::default();
    for line in std::fs::read_to_string(&experts)?.lines().filter(|l| !l.trim().is_empty()) {
        let e: ExpertLine = serde_json::from_str(line)?;
        by.entry(e.name.clone()).or_default().push(e);
    }
    let done: std::collections::HashSet<String> = std::fs::read_to_string(&out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()?.get("name")?.as_str().map(str::to_string))
        .collect();
    let source = |n: &str, ex: &[ExpertLine]| raws.join(ex.first().and_then(|e| e.file.clone()).unwrap_or_else(|| format!("{n}.dng")));
    let todo: Vec<(&String, &Vec<ExpertLine>)> = by.iter().filter(|(n, ex)| !done.contains(*n) && source(n, ex).exists()).collect();
    eprintln!("{} photos with expert values, {} already done, {} to render now", by.len(), done.len(), todo.len());
    let file = std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&out)?);
    let count = std::sync::atomic::AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    // full RAW decodes are big: a few at a time, the renders inside use all cores
    let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build()?;
    pool.install(|| {
        todo.par_iter().for_each(|(name, exps)| {
            // a RAW the decoder cannot handle (it panics on some sensor layouts) skips that photo only
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> anyhow::Result<PhotoLine> {
                let (lin, is_raw) = crate::formats::load_linear(&source(name, exps))?;
                let small = lin.downscaled(crate::editmodel::SEARCH_EDGE);
                drop(lin);
                let base = crate::edits::Edits::default();
                let render = |s: &crate::training::Sliders| {
                    let mut e = base.clone();
                    s.apply_to(&mut e);
                    crate::pipeline::to_rgb8(&crate::pipeline::render(&small, is_raw, &e, &crate::pipeline::AiMasks::default()))
                };
                let neutral = render(&crate::training::Sliders::default());
                let fp = l.embed(&neutral)?;
                let tone = crate::brain::tone(&neutral).to_vec();
                let mut seed = blake3::hash(name.as_bytes()).as_bytes()[..8].iter().fold(1u64, |a, b| a.wrapping_mul(31).wrapping_add(*b as u64)) | 1;
                let mut rnd = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed % 1_000_000) as f32 / 1_000_000.0
                };
                let mut experts_v = Vec::new();
                let mut negs_v = Vec::new();
                for ex in exps.iter() {
                    let mut s = crate::training::Sliders(ex.sliders);
                    // a white balance we could not map stays as shot, or is matched to the finished photo
                    for (k, knob) in crate::auto::Knob::ALL.iter().enumerate() {
                        if ex.unknown.iter().any(|u| u == knob.name()) {
                            s.0[k] = 0.0;
                        }
                    }
                    if let Some(t) = &ex.target
                        && ex.unknown.iter().any(|u| u == "Temperature" || u == "Tint")
                    {
                        let target = image::open(raws.join(t))?.to_rgb8();
                        let target = image::imageops::thumbnail(&target, 256, 256);
                        let (temp, tint) = fit_white_balance(&target, &|t, i| {
                            let mut w = s;
                            w.0[6] = t;
                            w.0[7] = i;
                            image::imageops::thumbnail(&render(&w), 256, 256)
                        });
                        s.0[6] = temp;
                        s.0[7] = tint;
                    }
                    experts_v.push(Version { expert: ex.expert.clone(), sliders: s.0, feats: crate::editmodel::describe(&render(&s)), dist: 0.0 });
                    for j in 0..negs {
                        let mut w = s;
                        let n_knobs = if j % 4 == 3 { 10 } else { 1 + (rnd() * 3.0) as usize };
                        for _ in 0..n_knobs {
                            let k = if n_knobs == 10 { (rnd() * 10.0) as usize % 10 } else { (rnd() * 10.0) as usize % 10 };
                            let steps = (1.0 + rnd() * 3.0) * if rnd() < 0.5 { -1.0 } else { 1.0 };
                            w.0[k] += steps * crate::profiles::small_step(k) / if k == 0 { 20.0 } else { 1.0 };
                        }
                        let mut w2 = crate::training::Sliders::default();
                        for (k, knob) in crate::auto::Knob::ALL.iter().enumerate() {
                            let (lo, hi) = knob.range();
                            w2.0[k] = w.0[k].clamp(lo, hi);
                        }
                        let dist = w2.scaled().iter().zip(s.scaled()).enumerate().map(|(k, (a, b))| ((a - b) / crate::profiles::small_step(k)).powi(2)).sum::<f32>().sqrt();
                        if dist < 0.5 {
                            continue;
                        }
                        negs_v.push(Version { expert: ex.expert.clone(), sliders: w2.0, feats: crate::editmodel::describe(&render(&w2)), dist });
                    }
                }
                Ok(PhotoLine { name: (*name).clone(), fp, tone, neutral: crate::editmodel::describe(&neutral), experts: experts_v, negs: negs_v })
            }))
            .unwrap_or_else(|_| Err(anyhow::anyhow!("the RAW decoder crashed on this file")));
            match r {
                Ok(line) => {
                    let text = serde_json::to_string(&line).unwrap_or_default() + "\n";
                    let _ = file.lock().unwrap_or_else(|e| e.into_inner()).write_all(text.as_bytes());
                    let k = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if k % 10 == 0 {
                        eprintln!("{k}/{} photos, {:.1} s each", todo.len(), t0.elapsed().as_secs_f32() / k as f32);
                    }
                }
                Err(e) => eprintln!("{name}: {e:#}"),
            }
        });
    });
    eprintln!("done: {} photos in {:.0} s", count.into_inner(), t0.elapsed().as_secs_f32());
    Ok(())
}
