//! Reading and writing the small JSON files the app keeps in its config folder (presets,
//! collections, people). A file that can't be read must never be quietly replaced by an empty
//! list on the next save, and a crash halfway through a save must never leave a cut-short file.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

/// Load `path`. A missing file gives the default. A damaged one is kept aside as `<file>.broken`
/// (so the next save can't destroy what was in it) and the last good copy, `<file>.bak`, is used.
pub fn load<T: DeserializeOwned + Default>(path: &Path) -> T {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return T::default(),
        Err(e) => {
            log::warn!("{}: {e}", path.display());
            return from_backup(path).unwrap_or_default();
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            log::warn!("{}: can't be read ({e}); keeping it as .broken and using the backup", path.display());
            let broken = with_suffix(path, ".broken");
            if !broken.exists() {
                let _ = std::fs::write(&broken, &bytes);
            }
            from_backup(path).unwrap_or_default()
        }
    }
}

fn from_backup<T: DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&std::fs::read(with_suffix(path, ".bak")).ok()?).ok()
}

/// Save `value` to `path` through a temporary file, keeping the previous good version as `.bak`.
pub fn save<T: Serialize + ?Sized>(path: &Path, value: &T) -> anyhow::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let bytes = serde_json::to_vec_pretty(value)?;
    let tmp = with_suffix(path, ".tmp");
    std::fs::write(&tmp, &bytes)?;
    if let Ok(old) = std::fs::read(path)
        && serde_json::from_slice::<serde::de::IgnoredAny>(&old).is_ok()
    {
        let _ = std::fs::write(with_suffix(path, ".bak"), old);
    }
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damaged_file_is_kept_and_backup_used() {
        let dir = std::env::temp_dir().join(format!("stillscraft-userdata-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("list.json");
        assert!(load::<Vec<String>>(&p).is_empty());
        save(&p, &vec!["a".to_string()]).unwrap();
        save(&p, &vec!["a".to_string(), "b".to_string()]).unwrap();
        assert_eq!(load::<Vec<String>>(&p), ["a", "b"]);
        std::fs::write(&p, b"[\"a\", \"b").unwrap();
        assert_eq!(load::<Vec<String>>(&p), ["a"], "falls back to the last good save");
        assert_eq!(std::fs::read(dir.join("list.json.broken")).unwrap(), b"[\"a\", \"b");
        save(&p, &vec!["c".to_string()]).unwrap();
        assert_eq!(load::<Vec<String>>(&p), ["c"]);
        assert_eq!(load::<Vec<String>>(&dir.join("list.json.bak")), ["a"], "a damaged file never becomes the backup");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
