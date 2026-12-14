//! Photo management: move to trash, move or copy to another folder, rename, new folder.
//!
//! A photo always travels with its companion JPEG, its `.ps.json` sidecars (and their backups) and
//! its `.xmp`, so edits, ratings and Lightroom metadata are never left behind. The work runs on a
//! background thread; the app applies the result when it arrives.

use std::path::{Path, PathBuf};

use crate::library::Entry;
use crate::process::Move;

/// Every file that belongs with a photo (photo, companion, sidecars, backups, XMP), existing only.
pub fn files_of(e: &Entry) -> Vec<PathBuf> {
    crate::process::bundle(e)
}

/// One photo's files and where they go.
#[derive(Clone, Debug)]
pub struct Plan {
    pub id: usize,
    pub moves: Vec<Move>,
}

pub enum Op {
    Trash(Vec<(usize, Vec<PathBuf>)>),
    Transfer { plans: Vec<Plan>, copy: bool },
}

pub enum Outcome {
    Trashed { ids: Vec<usize>, errors: Vec<String> },
    Moved { done: Vec<Plan>, errors: Vec<String> },
    Copied { dest_dirs: Vec<PathBuf>, n: usize, errors: Vec<String> },
}

/// Plan moving or copying photos into `dest`. A photo whose files would overwrite something is
/// skipped with an error, never overwritten.
pub fn plan_transfer(entries: &[&Entry], dest: &Path) -> (Vec<Plan>, Vec<String>) {
    let mut plans = Vec::new();
    let mut errors = Vec::new();
    let mut taken = std::collections::HashSet::new();
    for e in entries {
        if e.primary.parent() == Some(dest) {
            continue;
        }
        let moves: Vec<Move> = files_of(e).into_iter().map(|from| Move { to: dest.join(from.file_name().unwrap_or_default()), from }).collect();
        if moves.is_empty() {
            errors.push(format!("{}: file not found", e.name));
            continue;
        }
        if let Some(m) = moves.iter().find(|m| m.to.exists() || taken.contains(&m.to)) {
            errors.push(format!("{}: {} already exists", e.name, m.to.display()));
            continue;
        }
        taken.extend(moves.iter().map(|m| m.to.clone()));
        plans.push(Plan { id: e.id, moves });
    }
    (plans, errors)
}

/// Plan renaming a photo: every file that starts with the photo's base name gets `new_stem` instead.
pub fn plan_rename(e: &Entry, new_stem: &str) -> anyhow::Result<Plan> {
    let new_stem = new_stem.trim();
    if new_stem.is_empty() || new_stem.contains(['/', '\\']) || new_stem == "." || new_stem == ".." {
        anyhow::bail!("not a valid file name");
    }
    let old_stem = e.primary.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut moves = Vec::new();
    for f in files_of(e) {
        let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        // the companion may differ in case only (IMG_1.CR3 + img_1.jpg)
        // `get` instead of slicing: a cut inside a multi-byte letter (é, ü, emoji) used to crash the app
        let rest = match (name.get(..old_stem.len()), name.get(old_stem.len()..)) {
            (Some(head), Some(rest)) if head.eq_ignore_ascii_case(&old_stem) => rest.to_string(),
            _ => continue,
        };
        let to = f.with_file_name(format!("{new_stem}{rest}"));
        if to != f {
            moves.push(Move { from: f, to });
        }
    }
    let same_files = |m: &Move| m.to.to_string_lossy().eq_ignore_ascii_case(&m.from.to_string_lossy());
    if let Some(m) = moves.iter().find(|m| m.to.exists() && !same_files(m)) {
        anyhow::bail!("{} already exists", m.to.display());
    }
    Ok(Plan { id: e.id, moves })
}

/// A file appeared at the destination after the plan was made (another app, a sync client, a second
/// move started meanwhile). Refuse instead of silently replacing it. A rename that only changes the
/// case of the name points at the same file on Windows and macOS, so that one is let through.
fn refuse_overwrite(from: &Path, to: &Path) -> std::io::Result<()> {
    let case_only = from.to_string_lossy().eq_ignore_ascii_case(&to.to_string_lossy());
    if to.exists() && !case_only {
        return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, format!("{} already exists", to.display())));
    }
    Ok(())
}

/// Rename, falling back to copy + delete across drives.
fn move_file(from: &Path, to: &Path) -> std::io::Result<()> {
    if let Some(p) = to.parent() {
        std::fs::create_dir_all(p)?;
    }
    refuse_overwrite(from, to)?;
    match std::fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(_) if from.exists() && !to.exists() => {
            std::fs::copy(from, to)?;
            std::fs::remove_file(from).inspect_err(|_| {
                let _ = std::fs::remove_file(to);
            })
        }
        Err(e) => Err(e),
    }
}

fn copy_file(from: &Path, to: &Path) -> std::io::Result<()> {
    if let Some(p) = to.parent() {
        std::fs::create_dir_all(p)?;
    }
    refuse_overwrite(from, to)?;
    std::fs::copy(from, to).map(|_| ())
}

/// Do the work. Runs on a background thread.
pub fn run(op: Op) -> Outcome {
    // ratings and edits still waiting to be written must land before files move
    crate::sidecar::flush();
    match op {
        Op::Trash(items) => {
            let mut ids = Vec::new();
            let mut errors = Vec::new();
            for (id, files) in items {
                match trash::delete_all(&files) {
                    Ok(()) => ids.push(id),
                    Err(e) => {
                        let name = files.first().and_then(|f| f.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        errors.push(format!("{name}: {e}"));
                    }
                }
            }
            Outcome::Trashed { ids, errors }
        }
        Op::Transfer { plans, copy: false } => {
            let mut done = Vec::new();
            let mut errors = Vec::new();
            for p in plans {
                let mut ok: Vec<Move> = Vec::new();
                let mut failed = None;
                for m in &p.moves {
                    match move_file(&m.from, &m.to) {
                        Ok(()) => ok.push(m.clone()),
                        Err(e) => {
                            failed = Some(format!("{}: {e}", m.from.display()));
                            break;
                        }
                    }
                }
                match failed {
                    // put back what already moved, so a photo is never split from its sidecar
                    Some(err) => {
                        for b in ok.iter().rev() {
                            let _ = move_file(&b.to, &b.from);
                        }
                        errors.push(err);
                    }
                    None => done.push(Plan { id: p.id, moves: ok }),
                }
            }
            Outcome::Moved { done, errors }
        }
        Op::Transfer { plans, copy: true } => {
            let mut n = 0;
            let mut errors = Vec::new();
            let mut dest_dirs = Vec::new();
            for p in plans {
                let mut made: Vec<&Move> = Vec::new();
                let mut failed = None;
                for m in &p.moves {
                    match copy_file(&m.from, &m.to) {
                        Ok(()) => made.push(m),
                        Err(e) => {
                            failed = Some(format!("{}: {e}", m.from.display()));
                            break;
                        }
                    }
                }
                match failed {
                    Some(err) => {
                        for m in made {
                            let _ = std::fs::remove_file(&m.to);
                        }
                        errors.push(err);
                    }
                    None => {
                        n += 1;
                        if let Some(d) = p.moves.first().and_then(|m| m.to.parent()) {
                            if !dest_dirs.iter().any(|x: &PathBuf| x == d) {
                                dest_dirs.push(d.to_path_buf());
                            }
                        }
                    }
                }
            }
            Outcome::Copied { dest_dirs, n, errors }
        }
    }
}

/// Open a folder (or the folder of a file) in the system file manager.
pub fn reveal(path: &Path) {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    #[cfg(windows)]
    let r = if path.is_file() {
        std::process::Command::new("explorer").arg(format!("/select,{}", path.display())).spawn()
    } else {
        std::process::Command::new("explorer").arg(&dir).spawn()
    };
    #[cfg(not(windows))]
    let r = std::process::Command::new("xdg-open").arg(&dir).spawn();
    if let Err(e) = r {
        log::warn!("could not open {}: {e}", dir.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lib_with(dir: &Path, names: &[&str]) -> crate::library::Library {
        std::fs::create_dir_all(dir).unwrap();
        for n in names {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let mut lib = crate::library::Library::default();
        lib.add_files(crate::library::scan_folder(dir));
        lib
    }

    #[test]
    fn rename_takes_companion_sidecars_and_xmp_along() {
        let dir = std::env::temp_dir().join(format!("stillscraft-manage-r-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = lib_with(&dir, &["IMG_1.CR3", "IMG_1.JPG", "IMG_1.CR3.ps.json", "IMG_1.xmp", "IMG_10.JPG"]);
        let e = lib.entries.iter().find(|e| e.companion.is_some()).unwrap();
        let p = plan_rename(e, "Beach").unwrap();
        let mut to: Vec<String> = p.moves.iter().map(|m| m.to.file_name().unwrap().to_string_lossy().into_owned()).collect();
        to.sort();
        assert_eq!(to, ["Beach.CR3", "Beach.CR3.ps.json", "Beach.JPG", "Beach.xmp"]);
        match run(Op::Transfer { plans: vec![], copy: false }) {
            Outcome::Moved { done, .. } => assert!(done.is_empty()),
            _ => unreachable!(),
        }
        assert!(plan_rename(e, "IMG_10").is_err(), "would overwrite IMG_10.JPG");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rename_with_non_ascii_names_does_not_crash() {
        let dir = std::env::temp_dir().join(format!("stillscraft-manage-u-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // "é" is two bytes: cutting "éa.jpg" at the length of "ab" lands inside it
        let lib = lib_with(&dir, &["ab.jpg", "éa.jpg", "ab.jpg.ps.json"]);
        for e in &lib.entries {
            let p = plan_rename(e, "Trip ✈").unwrap();
            assert!(!p.moves.is_empty());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn move_refuses_a_file_that_appeared_after_planning() {
        let dir = std::env::temp_dir().join(format!("stillscraft-manage-race-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.jpg"), dir.join("b.jpg"));
        std::fs::write(&a, b"mine").unwrap();
        std::fs::write(&b, b"theirs").unwrap();
        assert!(move_file(&a, &b).is_err());
        assert!(copy_file(&a, &b).is_err());
        assert_eq!(std::fs::read(&b).unwrap(), b"theirs");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn move_and_copy_keep_files_together() {
        let dir = std::env::temp_dir().join(format!("stillscraft-manage-m-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = lib_with(&dir.join("a"), &["P.jpg", "P.jpg.ps.json", "Q.jpg"]);
        let entries: Vec<&Entry> = lib.entries.iter().collect();
        let (plans, errs) = plan_transfer(&entries, &dir.join("b"));
        assert!(errs.is_empty());
        let Outcome::Copied { n, errors, .. } = run(Op::Transfer { plans: plans.clone(), copy: true }) else { unreachable!() };
        assert_eq!((n, errors.len()), (2, 0));
        assert!(dir.join("b/P.jpg.ps.json").exists() && dir.join("a/P.jpg").exists());
        // copying again would overwrite: refused
        let (again, errs) = plan_transfer(&entries, &dir.join("b"));
        assert!(again.is_empty() && errs.len() == 2);
        let Outcome::Moved { done, errors } = run(Op::Transfer { plans: plan_transfer(&entries, &dir.join("c")).0, copy: false }) else { unreachable!() };
        assert_eq!((done.len(), errors.len()), (2, 0));
        assert!(dir.join("c/P.jpg.ps.json").exists() && !dir.join("a/P.jpg").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
