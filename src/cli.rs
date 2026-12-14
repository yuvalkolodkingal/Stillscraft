//! Headless commands for the personal models (no window opens):
//!
//! ```text
//! stillscraft --import-history DIR...            add past edits and flags under DIR to the history
//! stillscraft --train-profile NAME [--size S] [--folder DIR]...
//!                                                train or refit a profile from the history
//! stillscraft --history-stats                    what the history holds
//! ```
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
