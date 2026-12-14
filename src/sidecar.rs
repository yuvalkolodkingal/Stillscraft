//! `<image filename>.ps.json` sidecars, the same format photo-studio writes.
//!
//! The document is kept as raw JSON so keys this app does not understand (versions, snapshots,
//! masks, looks written by photo-studio) survive a round trip untouched. Writes are atomic: a temp
//! file is written, the previous file is kept as `.bak`, then the temp file replaces it.
//!
//! Every read-modify-write goes through [`update`], which holds one lock so two threads never lose
//! each other's changes. The UI thread uses [`queue`]: the write happens on a background thread, so a
//! slow disk never freezes the app.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

pub const SUFFIX: &str = ".ps.json";
pub const SCHEMA: i64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Flag {
    #[default]
    None,
    Pick,
    Reject,
}

impl Flag {
    pub fn from_json(v: &Value) -> Flag {
        match v.as_str() {
            Some("pick") => Flag::Pick,
            Some("reject") => Flag::Reject,
            _ => Flag::None,
        }
    }
    pub fn to_json(self) -> Value {
        match self {
            Flag::None => Value::Null,
            Flag::Pick => json!("pick"),
            Flag::Reject => json!("reject"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum Label {
    #[default]
    None,
    Red,
    Yellow,
    Green,
    Blue,
    Purple,
}

impl Label {
    pub const ALL: [Label; 5] = [Label::Red, Label::Yellow, Label::Green, Label::Blue, Label::Purple];
    pub fn name(self) -> Option<&'static str> {
        Some(match self {
            Label::None => return None,
            Label::Red => "red",
            Label::Yellow => "yellow",
            Label::Green => "green",
            Label::Blue => "blue",
            Label::Purple => "purple",
        })
    }
    pub fn from_json(v: &Value) -> Label {
        match v.as_str() {
            Some("red") => Label::Red,
            Some("yellow") => Label::Yellow,
            Some("green") => Label::Green,
            Some("blue") => Label::Blue,
            Some("purple") => Label::Purple,
            _ => Label::None,
        }
    }
    pub fn rgb(self) -> [u8; 3] {
        match self {
            Label::None => [0, 0, 0],
            Label::Red => [214, 69, 65],
            Label::Yellow => [230, 190, 50],
            Label::Green => [76, 175, 80],
            Label::Blue => [66, 133, 244],
            Label::Purple => [156, 39, 176],
        }
    }
}

pub fn sidecar_path(image: &Path) -> PathBuf {
    let mut name = image.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(SUFFIX);
    image.with_file_name(name)
}

fn bak_path(sidecar: &Path) -> PathBuf {
    let mut bak = sidecar.as_os_str().to_os_string();
    bak.push(".bak");
    PathBuf::from(bak)
}

fn now() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%.3f").to_string()
}

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The photo a write was meant for is gone (moved, renamed or put in the Trash after the write was
/// queued). The write is dropped instead of leaving a stray sidecar where the photo used to be.
#[derive(Debug)]
pub struct Gone(pub PathBuf);

impl std::fmt::Display for Gone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} no longer exists", self.0.display())
    }
}

impl std::error::Error for Gone {}

/// Load, change and save the sidecar of `image` without racing other writers.
pub fn update<T>(image: &Path, f: impl FnOnce(&mut Sidecar) -> T) -> anyhow::Result<T> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !image.exists() {
        return Err(Gone(image.to_path_buf()).into());
    }
    let mut sc = Sidecar::load(image)?;
    let out = f(&mut sc);
    sc.save(image)?;
    Ok(out)
}

type Op = Box<dyn FnOnce() -> anyhow::Result<()> + Send>;

struct Writer {
    tx: crossbeam_channel::Sender<Op>,
    pending: std::sync::Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>,
    errors: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

fn writer() -> &'static Writer {
    static W: std::sync::OnceLock<Writer> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let (tx, rx) = crossbeam_channel::unbounded::<Op>();
        let pending = std::sync::Arc::new((std::sync::Mutex::new(0usize), std::sync::Condvar::new()));
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let (p, e) = (pending.clone(), errors.clone());
        std::thread::Builder::new()
            .name("stillscraft-sidecars".into())
            .spawn(move || {
                for op in rx {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(op));
                    let err = match r {
                        Ok(Ok(())) => None,
                        Ok(Err(err)) if err.downcast_ref::<Gone>().is_some() => {
                            log::info!("dropped a write: {err}");
                            None
                        }
                        Ok(Err(err)) => Some(format!("{err:#}")),
                        Err(_) => Some("internal error while saving".to_string()),
                    };
                    if let Some(err) = err {
                        log::warn!("sidecar write failed: {err}");
                        e.lock().unwrap_or_else(|x| x.into_inner()).push(err);
                    }
                    let mut n = p.0.lock().unwrap_or_else(|x| x.into_inner());
                    *n = n.saturating_sub(1);
                    if *n == 0 {
                        p.1.notify_all();
                    }
                }
            })
            .expect("spawn sidecar writer");
        Writer { tx, pending, errors }
    })
}

/// Run a write in the background, in order with every other queued write.
pub fn queue_op(op: impl FnOnce() -> anyhow::Result<()> + Send + 'static) {
    let w = writer();
    *w.pending.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    if w.tx.send(Box::new(op)).is_err() {
        let mut n = w.pending.0.lock().unwrap_or_else(|e| e.into_inner());
        *n = n.saturating_sub(1);
    }
}

/// Change the sidecar of `image` in the background.
pub fn queue(image: &Path, f: impl FnOnce(&mut Sidecar) + Send + 'static) {
    let image = image.to_path_buf();
    queue_op(move || update(&image, f));
}

/// Wait until every queued write is on disk (before moving files, and on exit).
pub fn flush() {
    let w = writer();
    let mut n = w.pending.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        let (g, _) = w.pending.1.wait_timeout(n, std::time::Duration::from_millis(200)).unwrap_or_else(|e| e.into_inner());
        n = g;
    }
}

/// Report a write error that happened elsewhere, so it is shown like a background write error.
pub fn report_error(err: String) {
    writer().errors.lock().unwrap_or_else(|e| e.into_inner()).push(err);
}

/// Background write errors since the last call (shown to the user).
pub fn take_errors() -> Vec<String> {
    std::mem::take(&mut *writer().errors.lock().unwrap_or_else(|e| e.into_inner()))
}

/// One image's sidecar document.
#[derive(Clone, Debug)]
pub struct Sidecar {
    pub doc: Map<String, Value>,
}

impl Sidecar {
    pub fn new_default(image: &Path) -> Sidecar {
        let t = now();
        let source = image.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let doc = json!({
            "schema": SCHEMA, "source": source, "active": "default",
            "versions": {"default": {"mode": null, "art": null, "stack": [], "created": t, "modified": t}},
            "snapshots": [], "rating": 0, "flag": null, "label": null, "tags": [], "notes": ""
        });
        let Value::Object(doc) = doc else { unreachable!() };
        Sidecar { doc }
    }

    /// Load the sidecar next to `image`, or a default in-memory document when none exists.
    pub fn load(image: &Path) -> anyhow::Result<Sidecar> {
        let sp = sidecar_path(image);
        let mut sc = Sidecar::new_default(image);
        if !sp.exists() {
            return Ok(sc);
        }
        let text = fs::read_to_string(&sp)?;
        let v: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            // a damaged sidecar (cut short by a crash or a sync conflict) would make the photo
            // impossible to rate or edit: fall back to the backup kept by the last good save
            Err(e) => match fs::read_to_string(bak_path(&sp)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
                Some(v) => {
                    log::warn!("{}: invalid JSON ({e}), using the backup", sp.display());
                    v
                }
                None => anyhow::bail!("{}: invalid JSON ({e}) and no usable backup", sp.display()),
            },
        };
        if let Value::Object(map) = v {
            for (k, v) in map {
                sc.doc.insert(k, v);
            }
        }
        sc.fix();
        Ok(sc)
    }

    fn fix(&mut self) {
        let versions_ok = self.doc.get("versions").and_then(|v| v.as_object()).is_some_and(|m| !m.is_empty());
        if !versions_ok {
            let t = now();
            self.doc.insert(
                "versions".into(),
                json!({"default": {"mode": null, "art": null, "stack": [], "created": t, "modified": t}}),
            );
        }
        let active = self.active_name();
        let has = self.doc["versions"].as_object().is_some_and(|m| m.contains_key(&active));
        if !has {
            let first = self.doc["versions"].as_object().and_then(|m| m.keys().next().cloned()).unwrap_or_default();
            self.doc.insert("active".into(), json!(first));
        }
    }

    pub fn save(&self, image: &Path) -> anyhow::Result<PathBuf> {
        let sp = sidecar_path(image);
        let text = serde_json::to_string_pretty(&Value::Object(self.doc.clone()))? + "\n";
        let dir = sp.parent().unwrap_or(Path::new("."));
        let tmp = dir.join(format!(".{}.{}.tmp", sp.file_name().unwrap().to_string_lossy(), std::process::id()));
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(text.as_bytes())?;
        }
        // keep the previous version as the backup, but never replace a good backup with a damaged file
        if let Ok(old) = fs::read_to_string(&sp)
            && serde_json::from_str::<Value>(&old).is_ok()
        {
            let _ = fs::write(bak_path(&sp), old);
        }
        fs::rename(&tmp, &sp).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })?;
        Ok(sp)
    }

    pub fn rating(&self) -> u8 {
        self.doc.get("rating").and_then(|v| v.as_i64()).unwrap_or(0).clamp(0, 5) as u8
    }
    pub fn set_rating(&mut self, r: u8) {
        self.doc.insert("rating".into(), json!(r.min(5)));
    }
    pub fn flag(&self) -> Flag {
        self.doc.get("flag").map(Flag::from_json).unwrap_or_default()
    }
    /// `source` is `user` for a key press and `cull` for a suggestion (photo-studio keeps user flags).
    pub fn set_flag(&mut self, f: Flag, source: &str) {
        self.doc.insert("flag".into(), f.to_json());
        if f == Flag::None {
            self.doc.remove("flag_source");
        } else {
            self.doc.insert("flag_source".into(), json!(source));
        }
    }
    pub fn flag_source(&self) -> Option<&str> {
        self.doc.get("flag_source").and_then(|v| v.as_str())
    }
    pub fn label(&self) -> Label {
        self.doc.get("label").map(Label::from_json).unwrap_or_default()
    }
    pub fn set_label(&mut self, l: Label) {
        self.doc.insert("label".into(), l.name().map(|n| json!(n)).unwrap_or(Value::Null));
    }

    /// Keywords (photo-studio calls them tags).
    pub fn tags(&self) -> Vec<String> {
        self.doc.get("tags").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect()).unwrap_or_default()
    }
    pub fn set_tags(&mut self, tags: &[String]) {
        self.doc.insert("tags".into(), json!(tags));
    }

    pub fn active_name(&self) -> String {
        self.doc.get("active").and_then(|v| v.as_str()).unwrap_or("default").to_string()
    }

    /// The active version's edit stack.
    pub fn stack(&self) -> Vec<Value> {
        let a = self.active_name();
        self.doc
            .get("versions")
            .and_then(|v| v.get(&a))
            .and_then(|v| v.get("stack"))
            .and_then(|s| s.as_array())
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_stack(&mut self, stack: Vec<Value>) {
        let a = self.active_name();
        let t = now();
        let versions = self.doc.entry("versions").or_insert_with(|| json!({}));
        if !versions.is_object() {
            *versions = json!({});
        }
        let ver = versions.as_object_mut().unwrap().entry(a).or_insert_with(|| json!({"created": t.clone()}));
        if let Some(obj) = ver.as_object_mut() {
            obj.insert("stack".into(), Value::Array(stack));
            obj.insert("modified".into(), json!(t));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_unknown_keys() {
        let dir = std::env::temp_dir().join(format!("stillscraft-sc-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let img = dir.join("IMG_0001.CR3");
        fs::write(
            sidecar_path(&img),
            r#"{"schema":1,"source":"IMG_0001.CR3","active":"film","versions":{"film":{"stack":[{"op":"grain","params":{}}]}},"custom":{"a":1},"rating":2}"#,
        )
        .unwrap();
        let mut sc = Sidecar::load(&img).unwrap();
        assert_eq!(sc.rating(), 2);
        assert_eq!(sc.stack().len(), 1);
        sc.set_rating(5);
        sc.set_flag(Flag::Pick, "user");
        sc.save(&img).unwrap();
        let back = Sidecar::load(&img).unwrap();
        assert_eq!(back.rating(), 5);
        assert_eq!(back.flag(), Flag::Pick);
        assert_eq!(back.flag_source(), Some("user"));
        assert_eq!(back.doc["custom"]["a"], 1);
        assert_eq!(back.active_name(), "film");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn damaged_sidecar_falls_back_to_backup_and_missing_photo_is_not_written() {
        let dir = std::env::temp_dir().join(format!("stillscraft-sc-bak-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let img = dir.join("A.jpg");
        fs::write(&img, b"x").unwrap();
        update(&img, |sc| sc.set_rating(3)).unwrap();
        update(&img, |sc| sc.set_rating(4)).unwrap();
        // cut short by a crash
        fs::write(sidecar_path(&img), b"{\"rating\": 4, \"fl").unwrap();
        assert_eq!(Sidecar::load(&img).unwrap().rating(), 3, "the backup is used");
        update(&img, |sc| sc.set_rating(5)).unwrap();
        assert_eq!(Sidecar::load(&img).unwrap().rating(), 5);
        assert_eq!(serde_json::from_str::<Value>(&fs::read_to_string(bak_path(&sidecar_path(&img))).unwrap()).unwrap()["rating"], 3, "a damaged file never replaces the backup");
        // the photo was moved away: no stray sidecar is created
        let gone = dir.join("B.jpg");
        let err = update(&gone, |sc| sc.set_rating(1)).unwrap_err();
        assert!(err.downcast_ref::<Gone>().is_some());
        assert!(!sidecar_path(&gone).exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
