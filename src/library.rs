//! The library: folders the user added, the photos found in them, and their ratings and flags.
//!
//! A RAW and a JPEG with the same name in the same folder are one photo (the camera's RAW+JPEG
//! pair): the JPEG gives the instant preview, the RAW is what gets edited, and ratings, flags and
//! labels are written to both sidecars so photo-studio sees the same thing on either file.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::cull::Metrics;
use crate::formats::{Kind, is_jpeg, kind_of};
use crate::meta::Meta;
use crate::sidecar::{Flag, Label, Sidecar};

#[derive(Clone, Debug)]
pub struct Entry {
    pub id: usize,
    /// The file that is developed and exported (the RAW of a pair).
    pub primary: PathBuf,
    /// The camera JPEG of a RAW+JPEG pair.
    pub companion: Option<PathBuf>,
    pub kind: Kind,
    pub folder: PathBuf,
    pub name: String,
    pub mtime: i64,
    pub size: u64,
    pub rating: u8,
    pub flag: Flag,
    pub flag_source: Option<String>,
    pub label: Label,
    pub edited: bool,
    pub meta: Option<Meta>,
    pub metrics: Option<Metrics>,
    pub burst: usize,
    pub suggestion: Option<crate::cull::Suggestion>,
    /// Verdict from the AI cull, if it has been run on this photo.
    pub ai: Option<crate::ai_cull::Verdict>,
}

impl Entry {
    /// The file to show while culling: the camera JPEG when there is one.
    pub fn preview_source(&self) -> &Path {
        self.companion.as_deref().unwrap_or(&self.primary)
    }
    pub fn files(&self) -> Vec<&Path> {
        let mut v = vec![self.primary.as_path()];
        if let Some(c) = &self.companion {
            v.push(c);
        }
        v
    }
    pub fn time_key(&self) -> i64 {
        self.meta.as_ref().and_then(|m| m.time_ms).unwrap_or(self.mtime * 1000)
    }
}

const SKIP_DIRS: &[&str] = &["_rejects", "exports", ".photostudio", "@eaDir", "$RECYCLE.BIN", "System Volume Information"];

/// Every photo under `root` (recursively), hidden folders and export folders excluded.
pub fn scan_folder(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_dir() {
                if !SKIP_DIRS.iter().any(|s| s.eq_ignore_ascii_case(&name)) {
                    stack.push(p);
                }
            } else if kind_of(&p).is_some() {
                out.push(p);
            }
        }
    }
    out
}

fn file_info(p: &Path) -> (i64, u64) {
    std::fs::metadata(p)
        .map(|m| {
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs() as i64).unwrap_or(0);
            (t, m.len())
        })
        .unwrap_or((0, 0))
}

/// Build entries from a list of files: pair RAW+JPEG, read sidecars.
pub fn build_entries(files: Vec<PathBuf>, first_id: usize) -> Vec<Entry> {
    let mut groups: BTreeMap<(PathBuf, String), Vec<PathBuf>> = BTreeMap::new();
    for f in files {
        let dir = f.parent().map(Path::to_path_buf).unwrap_or_default();
        let stem = f.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        groups.entry((dir, stem)).or_default().push(f);
    }
    let mut out = Vec::new();
    for ((dir, _), mut files) in groups {
        files.sort();
        let raws: Vec<_> = files.iter().filter(|f| kind_of(f) == Some(Kind::Raw)).cloned().collect();
        let jpgs: Vec<_> = files.iter().filter(|f| is_jpeg(f)).cloned().collect();
        let mut used: Vec<PathBuf> = Vec::new();
        let push = |primary: PathBuf, companion: Option<PathBuf>, out: &mut Vec<Entry>| {
            let sc = Sidecar::load(&primary).unwrap_or_else(|_| Sidecar::new_default(&primary));
            let (mtime, size) = file_info(&primary);
            let edited = !crate::edits::Edits::from_stack(&sc.stack()).0.is_default();
            out.push(Entry {
                id: 0,
                kind: kind_of(&primary).unwrap_or(Kind::Raster),
                folder: dir.clone(),
                name: primary.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                primary,
                companion,
                mtime,
                size,
                rating: sc.rating(),
                flag: sc.flag(),
                flag_source: sc.flag_source().map(str::to_string),
                label: sc.label(),
                edited,
                meta: None,
                metrics: None,
                burst: 0,
                suggestion: None,
                ai: crate::ai_cull::read_stored(&sc),
            });
        };
        if raws.len() == 1 && jpgs.len() == 1 {
            push(raws[0].clone(), Some(jpgs[0].clone()), &mut out);
            used.push(raws[0].clone());
            used.push(jpgs[0].clone());
        }
        for f in files {
            if !used.contains(&f) {
                push(f, None, &mut out);
            }
        }
    }
    for (i, e) in out.iter_mut().enumerate() {
        e.id = first_id + i;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortBy {
    CaptureTime,
    Name,
    Rating,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlagFilter {
    All,
    Picks,
    Unflagged,
    NotRejected,
    Rejects,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Filter {
    pub flag: FlagFilter,
    pub min_rating: u8,
    pub label: Option<Label>,
    pub folder: Option<PathBuf>,
    pub text: String,
    pub edited_only: bool,
}

impl Default for Filter {
    fn default() -> Self {
        Filter { flag: FlagFilter::All, min_rating: 0, label: None, folder: None, text: String::new(), edited_only: false }
    }
}

impl Filter {
    pub fn matches(&self, e: &Entry) -> bool {
        let flag_ok = match self.flag {
            FlagFilter::All => true,
            FlagFilter::Picks => e.flag == Flag::Pick,
            FlagFilter::Unflagged => e.flag == Flag::None,
            FlagFilter::NotRejected => e.flag != Flag::Reject,
            FlagFilter::Rejects => e.flag == Flag::Reject,
        };
        flag_ok
            && e.rating >= self.min_rating
            && self.label.is_none_or(|l| e.label == l)
            && self.folder.as_ref().is_none_or(|f| e.primary.starts_with(f))
            && (!self.edited_only || e.edited)
            && (self.text.is_empty() || e.name.to_lowercase().contains(&self.text.to_lowercase()))
    }
}

/// Undo record for one key press (rating, flag or label change on some photos).
#[derive(Clone, Debug)]
pub struct Change {
    pub id: usize,
    pub rating: u8,
    pub flag: Flag,
    pub flag_source: Option<String>,
    pub label: Label,
}

#[derive(Default)]
pub struct Library {
    pub folders: Vec<PathBuf>,
    pub entries: Vec<Entry>,
    by_id: HashMap<usize, usize>,
    next_id: usize,
}

impl Library {
    pub fn reindex(&mut self) {
        self.by_id = self.entries.iter().enumerate().map(|(i, e)| (e.id, i)).collect();
    }
    pub fn get(&self, id: usize) -> Option<&Entry> {
        self.by_id.get(&id).and_then(|&i| self.entries.get(i))
    }
    pub fn get_mut(&mut self, id: usize) -> Option<&mut Entry> {
        let i = *self.by_id.get(&id)?;
        self.entries.get_mut(i)
    }

    /// Add scanned entries (from a background scan), skipping files already present.
    pub fn add_files(&mut self, files: Vec<PathBuf>) -> usize {
        let known: std::collections::HashSet<PathBuf> =
            self.entries.iter().flat_map(|e| e.files().into_iter().map(Path::to_path_buf)).collect();
        let files: Vec<PathBuf> = files.into_iter().filter(|f| !known.contains(f)).collect();
        let new = build_entries(files, self.next_id);
        self.next_id += new.len();
        let n = new.len();
        self.entries.extend(new);
        self.reindex();
        n
    }

    pub fn remove_folder(&mut self, folder: &Path) {
        self.folders.retain(|f| f != folder);
        self.entries.retain(|e| !e.primary.starts_with(folder));
        self.reindex();
    }

    pub fn sort(&mut self, by: SortBy) {
        match by {
            SortBy::CaptureTime => self.entries.sort_by(|a, b| a.time_key().cmp(&b.time_key()).then_with(|| a.name.cmp(&b.name))),
            SortBy::Name => self.entries.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase())),
            SortBy::Rating => self.entries.sort_by(|a, b| b.rating.cmp(&a.rating).then_with(|| a.time_key().cmp(&b.time_key()))),
        }
        self.reindex();
        self.regroup();
    }

    /// Recompute bursts (1 s gap) and reject suggestions in the current order.
    pub fn regroup(&mut self) {
        let times: Vec<Option<i64>> = self.entries.iter().map(|e| e.meta.as_ref().and_then(|m| m.time_ms)).collect();
        let groups = crate::cull::bursts(&times, 1000);
        let metrics: Vec<Option<Metrics>> = self.entries.iter().map(|e| e.metrics).collect();
        let sugg = crate::cull::suggest(&metrics, &groups);
        for ((e, g), s) in self.entries.iter_mut().zip(groups).zip(sugg) {
            e.burst = g;
            e.suggestion = s;
        }
    }

    /// Burst position (1-based) and size, when the photo is part of a burst.
    pub fn burst_of(&self, id: usize) -> Option<(usize, usize)> {
        let e = self.get(id)?;
        let members: Vec<usize> = self.entries.iter().filter(|o| o.burst == e.burst).map(|o| o.id).collect();
        if members.len() < 2 {
            return None;
        }
        Some((members.iter().position(|&i| i == id)? + 1, members.len()))
    }

    fn snapshot(&self, id: usize) -> Option<Change> {
        let e = self.get(id)?;
        Some(Change { id, rating: e.rating, flag: e.flag, flag_source: e.flag_source.clone(), label: e.label })
    }

    /// Change rating, flag and/or label of photos and write their sidecars. Returns the undo record.
    pub fn apply(
        &mut self,
        ids: &[usize],
        rating: Option<u8>,
        flag: Option<(Flag, &str)>,
        label: Option<Label>,
    ) -> (Vec<Change>, Vec<String>) {
        let mut undo = Vec::new();
        let mut errors = Vec::new();
        for &id in ids {
            let Some(before) = self.snapshot(id) else { continue };
            let Some(e) = self.get_mut(id) else { continue };
            if let Some(r) = rating {
                e.rating = r;
            }
            if let Some((f, src)) = flag {
                e.flag = f;
                e.flag_source = if f == Flag::None { None } else { Some(src.to_string()) };
            }
            if let Some(l) = label {
                e.label = l;
            }
            let e = e.clone();
            if let Err(err) = write_state(&e) {
                errors.push(format!("{}: {err}", e.name));
            }
            undo.push(before);
        }
        (undo, errors)
    }

    pub fn restore(&mut self, changes: &[Change]) -> Vec<String> {
        let mut errors = Vec::new();
        for c in changes {
            if let Some(e) = self.get_mut(c.id) {
                e.rating = c.rating;
                e.flag = c.flag;
                e.flag_source = c.flag_source.clone();
                e.label = c.label;
                let e = e.clone();
                if let Err(err) = write_state(&e) {
                    errors.push(format!("{}: {err}", e.name));
                }
            }
        }
        errors
    }
}

/// Write rating, flag and label into the sidecar of every file of the photo.
pub fn write_state(e: &Entry) -> anyhow::Result<()> {
    for f in e.files() {
        let mut sc = Sidecar::load(f)?;
        sc.set_rating(e.rating);
        sc.set_flag(e.flag, e.flag_source.as_deref().unwrap_or("user"));
        sc.set_label(e.label);
        sc.save(f)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_raw_and_jpeg_and_writes_both_sidecars() {
        let dir = std::env::temp_dir().join(format!("stillscraft-lib-{}", std::process::id()));
        let sub = dir.join("day1");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(dir.join("exports")).unwrap();
        for f in ["IMG_0001.CR3", "IMG_0001.JPG", "IMG_0002.JPG", "notes.txt"] {
            std::fs::write(sub.join(f), b"x").unwrap();
        }
        std::fs::write(dir.join("exports/IMG_0001.jpg"), b"x").unwrap();
        let files = scan_folder(&dir);
        assert_eq!(files.len(), 3);
        let mut lib = Library::default();
        assert_eq!(lib.add_files(files.clone()), 2);
        assert_eq!(lib.add_files(files), 0, "re-adding a folder adds nothing");
        let pair = lib.entries.iter().find(|e| e.companion.is_some()).unwrap().clone();
        assert!(pair.primary.ends_with("IMG_0001.CR3"));
        let (undo, errs) = lib.apply(&[pair.id], Some(4), Some((Flag::Pick, "user")), None);
        assert!(errs.is_empty());
        for f in pair.files() {
            let sc = Sidecar::load(f).unwrap();
            assert_eq!(sc.rating(), 4);
            assert_eq!(sc.flag(), Flag::Pick);
        }
        lib.restore(&undo);
        assert_eq!(Sidecar::load(&pair.primary).unwrap().rating(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
