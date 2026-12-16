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
    /// Smart cull assessment (score, group, problems).
    pub assess: Option<crate::cull::Assessment>,
    /// People in this photo (ids into `Library::people`).
    pub people: Vec<usize>,
    /// Keywords (shared with photo-studio's `tags`).
    pub keywords: Vec<String>,
    /// Fingerprint for the personal models, when a model is installed.
    pub fp: Option<std::sync::Arc<crate::brain::Fp>>,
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
    /// Capture day as "YYYY-MM-DD" (local time of the camera).
    pub fn day(&self) -> String {
        chrono::DateTime::from_timestamp_millis(self.time_key()).map(|t| t.naive_utc().format("%Y-%m-%d").to_string()).unwrap_or_default()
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
            let had_sidecar = crate::sidecar::sidecar_path(&primary).exists();
            let mut sc = Sidecar::load(&primary).unwrap_or_else(|_| Sidecar::new_default(&primary));
            // first time we see a RAW that Lightroom / Capture One rated: take over their rating
            if !had_sidecar
                && kind_of(&primary) == Some(Kind::Raw)
                && let Some((r, label, kw)) = crate::xmp::read(&primary)
            {
                if r < 0 {
                    sc.set_flag(Flag::Reject, "user");
                } else {
                    sc.set_rating(r.min(5) as u8);
                }
                if let Some(l) = label.and_then(|l| Label::ALL.into_iter().find(|x| x.name().is_some_and(|n| n.eq_ignore_ascii_case(&l)))) {
                    sc.set_label(l);
                }
                sc.set_tags(&kw);
            }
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
                assess: None,
                people: Vec::new(),
                keywords: sc.tags(),
                fp: None,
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
    /// capture time, newest first
    Newest,
    Name,
    Rating,
    /// grouped by the main person in the photo
    Person,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FlagFilter {
    All,
    Picks,
    Unflagged,
    NotRejected,
    Rejects,
}

/// Aftershoot-style buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Bucket {
    All,
    Selected,
    Highlights,
    ClosedEyes,
    Blurry,
    Duplicates,
    People,
}

impl Bucket {
    pub const ALL: [Bucket; 7] = [Bucket::All, Bucket::Selected, Bucket::Highlights, Bucket::ClosedEyes, Bucket::Blurry, Bucket::Duplicates, Bucket::People];
    pub fn name(self) -> &'static str {
        match self {
            Bucket::All => "All",
            Bucket::Selected => "Selected",
            Bucket::Highlights => "Highlights",
            Bucket::ClosedEyes => "Closed eyes",
            Bucket::Blurry => "Blurry",
            Bucket::Duplicates => "Duplicates",
            Bucket::People => "People",
        }
    }
    pub fn matches(self, e: &Entry) -> bool {
        let a = e.assess.as_ref();
        match self {
            Bucket::All => true,
            Bucket::Selected => e.flag == Flag::Pick,
            Bucket::Highlights => e.flag == Flag::Pick && e.rating == 5,
            Bucket::ClosedEyes => a.is_some_and(|a| a.closed_eyes),
            Bucket::Blurry => a.is_some_and(|a| a.blurry),
            Bucket::Duplicates => a.is_some_and(|a| a.duplicate()),
            Bucket::People => e.metrics.as_ref().is_some_and(|m| !m.faces.is_empty()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Filter {
    pub flag: FlagFilter,
    pub min_rating: u8,
    pub label: Option<Label>,
    pub folder: Option<PathBuf>,
    pub text: String,
    pub edited_only: bool,
    pub bucket: Bucket,
    /// only photos with this person (by name when named, so merged people match too)
    pub person: Option<(usize, Option<String>)>,
    /// only photos with this keyword or category
    pub keyword: Option<String>,
    /// only photos taken on this day ("YYYY-MM-DD") or in this month ("YYYY-MM") or year ("YYYY")
    pub date: Option<String>,
    /// only photos in this collection (primary file paths)
    pub collection: Option<std::sync::Arc<std::collections::HashSet<PathBuf>>>,
}

impl Default for Filter {
    fn default() -> Self {
        Filter { flag: FlagFilter::All, min_rating: 0, label: None, folder: None, text: String::new(), edited_only: false, bucket: Bucket::All, person: None, keyword: None, date: None, collection: None }
    }
}

impl Filter {
    pub fn matches(&self, e: &Entry) -> bool {
        self.matches_with(e, &[])
    }

    pub fn matches_with(&self, e: &Entry, people: &[crate::people::Person]) -> bool {
        if let Some((id, name)) = &self.person {
            let hit = e.people.iter().any(|p| {
                *p == *id || name.is_some() && people.get(*p).is_some_and(|pp| pp.name.is_some() && pp.name == *name)
            });
            if !hit {
                return false;
            }
        }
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
            && self.bucket.matches(e)
            && self.collection.as_ref().is_none_or(|c| c.contains(&e.primary))
            && self.date.as_ref().is_none_or(|d| e.day().starts_with(d.as_str()))
            && self.keyword.as_ref().is_none_or(|k| e.keywords.iter().any(|x| x.eq_ignore_ascii_case(k)))
            && (self.text.is_empty() || {
                let t = self.text.to_lowercase();
                e.name.to_lowercase().contains(&t) || e.keywords.iter().any(|k| k.to_lowercase().contains(&t))
            })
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
    pub keywords: Vec<String>,
}

#[derive(Default)]
pub struct Library {
    pub folders: Vec<PathBuf>,
    pub entries: Vec<Entry>,
    by_id: HashMap<usize, usize>,
    next_id: usize,
    /// What was learned from your own picks and rejects.
    pub style: crate::cull::Style,
    /// Your personal culling layer and how strongly it counts (0..1), when a profile is active.
    pub cull_layer: Option<(std::sync::Arc<crate::profiles::CullHead>, f32)>,
    /// with no profile: the general culling model (photographers' ratings) and how much it counts
    pub general_cull: Option<(std::sync::Arc<crate::editmodel::Mlp>, f32)>,
    /// with no profile: rate with the aesthetic model where photos have its score (how much it counts)
    pub aesthetic: Option<f32>,
    pub people: Vec<crate::people::Person>,
    pub people_db: crate::people::PeopleDb,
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
    /// Add entries built off the UI thread (see `build_entries`); photos already known are skipped.
    pub fn add_entries(&mut self, built: Vec<Entry>) -> usize {
        let known: std::collections::HashSet<PathBuf> =
            self.entries.iter().flat_map(|e| e.files().into_iter().map(Path::to_path_buf)).collect();
        let mut n = 0;
        for mut e in built {
            if e.files().iter().any(|f| known.contains(*f)) {
                continue;
            }
            e.id = self.next_id;
            self.next_id += 1;
            self.entries.push(e);
            n += 1;
        }
        self.reindex();
        n
    }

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

    /// Forget photos (after they were moved to the trash).
    pub fn remove_ids(&mut self, ids: &std::collections::HashSet<usize>) {
        self.entries.retain(|e| !ids.contains(&e.id));
        self.reindex();
    }

    pub fn remove_folder(&mut self, folder: &Path) {
        self.folders.retain(|f| f != folder);
        self.entries.retain(|e| !e.primary.starts_with(folder));
        self.reindex();
    }

    /// Sort, and regroup only when the order really changed (regrouping is the slow part).
    pub fn sort(&mut self, by: SortBy) {
        if self.sort_only(by) {
            self.regroup();
        }
    }

    /// Sort without regrouping; true when the order changed.
    pub fn sort_only(&mut self, by: SortBy) -> bool {
        let before: Vec<usize> = self.entries.iter().map(|e| e.id).collect();
        match by {
            SortBy::CaptureTime | SortBy::Newest => self.entries.sort_by(|a, b| a.time_key().cmp(&b.time_key()).then_with(|| a.name.cmp(&b.name))),
            SortBy::Name => self.entries.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase())),
            SortBy::Rating => self.entries.sort_by(|a, b| b.rating.cmp(&a.rating).then_with(|| a.time_key().cmp(&b.time_key()))),
            SortBy::Person => {
                self.update_people();
                // most photographed people first, photos without people last, then by time
                self.entries.sort_by(|a, b| {
                    let ka = a.people.first().copied().unwrap_or(usize::MAX);
                    let kb = b.people.first().copied().unwrap_or(usize::MAX);
                    ka.cmp(&kb).then_with(|| a.time_key().cmp(&b.time_key()))
                })
            }
        }
        self.reindex();
        self.entries.iter().map(|e| e.id).ne(before.iter().copied())
    }

    /// Recompute bursts (1 s gap) and reject suggestions in the current order.
    pub fn regroup(&mut self) {
        let times: Vec<Option<i64>> = self.entries.iter().map(|e| e.meta.as_ref().and_then(|m| m.time_ms)).collect();
        let metrics: Vec<Option<Metrics>> = self.entries.iter().map(|e| e.metrics.clone()).collect();
        let assess = match &self.cull_layer {
            // your personal layer where the photo has a fingerprint; the hand-made score elsewhere
            Some((head, strength)) => {
                let fps: Vec<Option<std::sync::Arc<crate::brain::Fp>>> = self.entries.iter().map(|e| e.fp.clone()).collect();
                let s = *strength;
                crate::cull::assess_with(&metrics, &times, &|i, m, rel, typical, formula| {
                    let fp = fps[i].as_ref()?;
                    let p = head.predict(&crate::profiles::cull_input(&fp.v, &crate::cull::features(m, rel, typical)));
                    Some((1.0 - s) * formula + s * 100.0 * p)
                })
            }
            None => match (&self.general_cull, self.aesthetic) {
                // photographers' rating, as a percentile among the photos with a fingerprint, blended
                // with the hand-made score; its hard rules (blur, closed eyes) still apply. The
                // aesthetic model's score where photos have one, else the general model's.
                (Some(_), _) | (None, Some(_)) => {
                    let use_aesthetic = self.aesthetic.is_some() && self.entries.iter().any(|e| e.fp.as_ref().is_some_and(|f| f.aesthetic.is_some()));
                    let strength = if use_aesthetic { self.aesthetic.unwrap_or(0.5) } else { self.general_cull.as_ref().map(|g| g.1).unwrap_or(0.5) };
                    let raw: Vec<Option<f32>> = self
                        .entries
                        .iter()
                        .map(|e| {
                            let fp = e.fp.as_ref()?;
                            if use_aesthetic {
                                return fp.aesthetic;
                            }
                            let net = &self.general_cull.as_ref()?.0;
                            let x: Vec<f32> = fp.v.iter().chain(fp.tone.iter()).copied().collect();
                            net.run(&x).first().copied().filter(|v| v.is_finite())
                        })
                        .collect();
                    let mut sorted: Vec<f32> = raw.iter().flatten().copied().collect();
                    sorted.sort_by(f32::total_cmp);
                    let pct: Vec<Option<f32>> = raw
                        .iter()
                        .map(|r| r.map(|v| 100.0 * sorted.partition_point(|x| *x < v) as f32 / sorted.len().saturating_sub(1).max(1) as f32))
                        .collect();
                    let s = strength;
                    crate::cull::assess_with(&metrics, &times, &|i, _m, _rel, _typical, formula| Some((1.0 - s) * formula + s * pct[i]?))
                }
                (None, None) => crate::cull::assess(&metrics, &times, &self.style),
            },
        };
        let fallback = crate::cull::bursts(&times, 1000);
        for ((e, a), g) in self.entries.iter_mut().zip(assess).zip(fallback) {
            e.burst = a.as_ref().map(|a| a.group).unwrap_or(1_000_000 + g);
            e.suggestion = a.as_ref().filter(|a| a.reject()).map(|a| crate::cull::Suggestion { reject: true, reason: a.reasons.join("; ") });
            e.assess = a;
        }
        self.update_people();
    }

    /// Recognise people across the library (faces from the thumbnail analysis).
    pub fn update_people(&mut self) {
        let mut faces: Vec<(usize, usize, &[f32], f32)> = Vec::new();
        for e in &self.entries {
            if let Some(m) = &e.metrics {
                for (i, f) in m.faces.iter().enumerate() {
                    if !f.embed.is_empty() {
                        faces.push((e.id, i, f.embed.as_slice(), f.area()));
                    }
                }
            }
        }
        let (people, assign) = crate::people::cluster(&faces, &self.people_db);
        let mut per: HashMap<usize, Vec<usize>> = HashMap::new();
        for ((eid, ..), a) in faces.iter().zip(assign) {
            if let Some(k) = a {
                let v = per.entry(*eid).or_default();
                if !v.contains(&k) {
                    v.push(k);
                }
            }
        }
        for e in &mut self.entries {
            e.people = per.remove(&e.id).unwrap_or_default();
        }
        self.people = people;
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

    pub fn snapshot(&self, id: usize) -> Option<Change> {
        let e = self.get(id)?;
        Some(Change { id, rating: e.rating, flag: e.flag, flag_source: e.flag_source.clone(), label: e.label, keywords: e.keywords.clone() })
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

    /// Add and/or remove a keyword on photos (written to sidecars and XMP). Returns the undo record.
    pub fn edit_keywords(&mut self, ids: &[usize], add: Option<&str>, remove: Option<&str>) -> (Vec<Change>, Vec<String>) {
        let mut undo = Vec::new();
        let mut errors = Vec::new();
        for &id in ids {
            let Some(before) = self.snapshot(id) else { continue };
            let Some(e) = self.get_mut(id) else { continue };
            let old = e.keywords.clone();
            if let Some(k) = remove {
                e.keywords.retain(|x| !x.eq_ignore_ascii_case(k));
            }
            if let Some(k) = add.map(str::trim).filter(|k| !k.is_empty())
                && !e.keywords.iter().any(|x| x.eq_ignore_ascii_case(k))
            {
                e.keywords.push(k.to_string());
            }
            if e.keywords == old {
                continue;
            }
            let e = e.clone();
            if let Err(err) = write_state(&e) {
                errors.push(format!("{}: {err}", e.name));
            }
            undo.push(before);
        }
        (undo, errors)
    }

    /// Every keyword in the library with its photo count, most used first.
    pub fn all_keywords(&self) -> Vec<(String, usize)> {
        let mut m: std::collections::BTreeMap<String, usize> = Default::default();
        for e in &self.entries {
            for k in &e.keywords {
                *m.entry(k.clone()).or_default() += 1;
            }
        }
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    pub fn restore(&mut self, changes: &[Change]) -> Vec<String> {
        let mut errors = Vec::new();
        for c in changes {
            if let Some(e) = self.get_mut(c.id) {
                e.rating = c.rating;
                e.flag = c.flag;
                e.flag_source = c.flag_source.clone();
                e.label = c.label;
                e.keywords = c.keywords.clone();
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
/// Also write ratings, labels and rejects to `.xmp` sidecars next to RAW files, which Lightroom,
/// Capture One, darktable and Bridge read.
pub static WRITE_XMP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Save rating, flag, label and keywords to the sidecars (and XMP). The write happens in the
/// background so the UI never waits on the disk; errors show up via `sidecar::take_errors`.
pub fn write_state(e: &Entry) -> anyhow::Result<()> {
    let files: Vec<PathBuf> = e.files().into_iter().map(Path::to_path_buf).collect();
    let (rating, flag, label, keywords) = (e.rating, e.flag, e.label, e.keywords.clone());
    let source = e.flag_source.clone().unwrap_or_else(|| "user".into());
    let xmp = (WRITE_XMP.load(std::sync::atomic::Ordering::Relaxed) && e.kind == Kind::Raw).then(|| e.primary.clone());
    crate::sidecar::queue_op(move || {
        for f in &files {
            crate::sidecar::update(f, |sc| {
                sc.set_rating(rating);
                sc.set_flag(flag, &source);
                sc.set_label(label);
                sc.set_tags(&keywords);
            })?;
        }
        if let Some(p) = xmp {
            crate::xmp::write(&p, rating, flag, label, &keywords)?;
        }
        Ok(())
    });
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
        crate::sidecar::flush();
        for f in pair.files() {
            let sc = Sidecar::load(f).unwrap();
            assert_eq!(sc.rating(), 4);
            assert_eq!(sc.flag(), Flag::Pick);
        }
        lib.restore(&undo);
        crate::sidecar::flush();
        assert_eq!(Sidecar::load(&pair.primary).unwrap().rating(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
