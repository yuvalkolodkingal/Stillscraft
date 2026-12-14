//! Counts shown in the library panel and status bar. They used to be recomputed on every frame
//! with about fifteen passes over the whole library (a path copied and a date formatted per photo),
//! at full frame rate while thumbnails stream in. Now one pass, at most a few times a second.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::StillscraftApp;
use crate::library::Bucket;
use crate::sidecar::Flag;

#[derive(Default)]
pub struct PanelStats {
    pub picks: usize,
    pub rejects: usize,
    /// photos you flagged yourself
    pub mine: usize,
    pub buckets: [usize; Bucket::ALL.len()],
    /// photos directly in each folder
    pub folders: BTreeMap<PathBuf, usize>,
    /// photos per day (within the folder filter)
    pub days: BTreeMap<String, usize>,
    pub keywords: Vec<(String, usize)>,
    built: Option<(Instant, usize, Option<PathBuf>)>,
}

impl PanelStats {
    /// Recount on the next frame.
    pub fn invalidate(&mut self) {
        self.built = None;
    }
}

const REFRESH: Duration = Duration::from_millis(400);

impl StillscraftApp {
    /// Bring the counts up to date when the library or folder filter changed, or now and then.
    pub(super) fn refresh_stats(&mut self) {
        let n = self.lib.entries.len();
        let folder = self.filter.folder.clone();
        let fresh = self.stats.built.as_ref().is_some_and(|(t, len, f)| t.elapsed() < REFRESH && *len == n && *f == folder);
        if fresh && !self.order_dirty {
            return;
        }
        let mut s = PanelStats::default();
        let mut keywords: BTreeMap<&str, usize> = BTreeMap::new();
        for e in &self.lib.entries {
            match e.flag {
                Flag::Pick => s.picks += 1,
                Flag::Reject => s.rejects += 1,
                _ => {}
            }
            if e.flag != Flag::None && e.flag_source.as_deref().is_none_or(|src| src == "user") {
                s.mine += 1;
            }
            for (i, b) in Bucket::ALL.iter().enumerate() {
                if b.matches(e) {
                    s.buckets[i] += 1;
                }
            }
            match s.folders.get_mut(&e.folder) {
                Some(c) => *c += 1,
                None => {
                    s.folders.insert(e.folder.clone(), 1);
                }
            }
            if folder.as_ref().is_none_or(|f| e.primary.starts_with(f)) {
                *s.days.entry(e.day()).or_default() += 1;
            }
            for k in &e.keywords {
                *keywords.entry(k.as_str()).or_default() += 1;
            }
        }
        s.keywords = keywords.into_iter().map(|(k, n)| (k.to_string(), n)).collect();
        s.keywords.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        s.built = Some((Instant::now(), n, folder));
        self.stats = s;
    }
}
