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

use std::path::PathBuf;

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
    let todo: Vec<(&String, &Vec<ExpertLine>)> = by.iter().filter(|(n, _)| !done.contains(*n) && raws.join(format!("{n}.dng")).exists()).collect();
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
                let (lin, is_raw) = crate::formats::load_linear(&raws.join(format!("{name}.dng")))?;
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
                    // a white balance we could not map stays as shot
                    for (k, knob) in crate::auto::Knob::ALL.iter().enumerate() {
                        if ex.unknown.iter().any(|u| u == knob.name()) {
                            s.0[k] = 0.0;
                        }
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
