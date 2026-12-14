//! Collections (a hand-picked set of photos) and smart collections (a saved filter), like
//! Lightroom Classic's. Stored in the config folder, so they cover every library folder.

use std::collections::HashSet;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::library::{Bucket, Filter, FlagFilter};
use crate::sidecar::Label;

/// Missing fields take their defaults, so a file saved by an older or newer version still loads.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Rules {
    pub flag: FlagFilter,
    pub min_rating: u8,
    pub label: Option<Label>,
    pub text: String,
    pub keyword: Option<String>,
    pub date: Option<String>,
    pub bucket: Bucket,
    pub edited_only: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Rules::from_filter(&Filter::default())
    }
}

impl Rules {
    pub fn from_filter(f: &Filter) -> Rules {
        Rules {
            flag: f.flag,
            min_rating: f.min_rating,
            label: f.label,
            text: f.text.clone(),
            keyword: f.keyword.clone(),
            date: f.date.clone(),
            bucket: f.bucket,
            edited_only: f.edited_only,
        }
    }

    /// The filter this smart collection shows (folder and person are cleared).
    pub fn to_filter(&self) -> Filter {
        Filter {
            flag: self.flag,
            min_rating: self.min_rating,
            label: self.label,
            text: self.text.clone(),
            keyword: self.keyword.clone(),
            date: self.date.clone(),
            bucket: self.bucket,
            edited_only: self.edited_only,
            ..Filter::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        *self == Rules::from_filter(&Filter::default())
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Kind {
    Photos(Vec<PathBuf>),
    Smart(Rules),
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Collection {
    pub name: String,
    pub kind: Kind,
}

impl Collection {
    pub fn paths(&self) -> Option<HashSet<PathBuf>> {
        match &self.kind {
            Kind::Photos(p) => Some(p.iter().cloned().collect()),
            Kind::Smart(_) => None,
        }
    }
}

fn path() -> PathBuf {
    if let Some(d) = std::env::var_os("STILLSCRAFT_COLLECTIONS") {
        return PathBuf::from(d);
    }
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("collections.json")
}

pub fn load() -> Vec<Collection> {
    crate::userdata::load(&path())
}

pub fn save(list: &[Collection]) -> anyhow::Result<()> {
    crate::userdata::save(&path(), list)
}

/// Add photos to a collection (no duplicates). Returns how many were new.
pub fn add(c: &mut Collection, files: &[PathBuf]) -> usize {
    let Kind::Photos(list) = &mut c.kind else { return 0 };
    let mut n = 0;
    for f in files {
        if !list.contains(f) {
            list.push(f.clone());
            n += 1;
        }
    }
    n
}

pub fn remove(c: &mut Collection, files: &[PathBuf]) {
    if let Kind::Photos(list) = &mut c.kind {
        list.retain(|f| !files.contains(f));
    }
}

/// Keep collections pointing at photos that were moved (e.g. sorted into date folders).
pub fn relocate(list: &mut [Collection], from: &std::path::Path, to: &std::path::Path) -> bool {
    let mut changed = false;
    for c in list {
        if let Kind::Photos(p) = &mut c.kind {
            for f in p.iter_mut() {
                if f == from {
                    *f = to.to_path_buf();
                    changed = true;
                }
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_rules_round_trip_and_photos_dedupe() {
        let f = Filter { min_rating: 3, flag: FlagFilter::Picks, keyword: Some("beach".into()), ..Filter::default() };
        let r = Rules::from_filter(&f);
        let back = r.to_filter();
        assert_eq!((back.min_rating, back.flag, back.keyword.as_deref()), (3, FlagFilter::Picks, Some("beach")));
        let json = serde_json::to_string(&Collection { name: "Best".into(), kind: Kind::Smart(r) }).unwrap();
        assert!(serde_json::from_str::<Collection>(&json).is_ok());
        let mut c = Collection { name: "Trip".into(), kind: Kind::Photos(vec![]) };
        assert_eq!(add(&mut c, &[PathBuf::from("/a.jpg"), PathBuf::from("/a.jpg"), PathBuf::from("/b.jpg")]), 2);
        let mut list = vec![c];
        assert!(relocate(&mut list, std::path::Path::new("/a.jpg"), std::path::Path::new("/2026/a.jpg")));
        assert!(list[0].paths().unwrap().contains(&PathBuf::from("/2026/a.jpg")));
    }
}
