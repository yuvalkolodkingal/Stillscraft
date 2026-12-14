//! AI cull: ask a vision model you have an API key for (Google Gemini, or any OpenAI-compatible
//! service: OpenAI, OpenRouter, a local Ollama or LM Studio) to judge photos, or TypeSafe's Jev
//! decision model, which answers fixed questions (verdict, quality, best frame) with probabilities.
//!
//! Each burst is sent together so the model picks the best frame instead of scoring frames in
//! isolation. Images are downscaled (1024 px by default) before upload. Verdicts are stored in the
//! sidecar under `ai_cull` and are only turned into flags when you press Apply; flags you set by
//! hand are never changed.
//!
//! Keys are kept in `<config dir>/stillscraft/ai.json` (readable only by you on Linux) or read
//! from the `GEMINI_API_KEY` / `OPENAI_API_KEY` environment variables.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Provider {
    Gemini,
    OpenAi,
    /// TypeSafe Jev (System 1 decision model).
    Jev,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AiSettings {
    pub provider: Provider,
    #[serde(default)]
    pub gemini_key: String,
    #[serde(default)]
    pub openai_key: String,
    pub gemini_model: String,
    pub openai_model: String,
    /// OpenAI-compatible endpoint, e.g. https://api.openai.com/v1, https://openrouter.ai/api/v1,
    /// http://localhost:11434/v1 (Ollama).
    pub openai_base: String,
    #[serde(default)]
    pub jev_key: String,
    #[serde(default = "default_jev_model")]
    pub jev_model: String,
    #[serde(default = "default_jev_base")]
    pub jev_base: String,
    /// Where Jev requests go: TypeSafe's own API or OpenRouter.
    #[serde(default)]
    pub jev_host: JevHost,
    #[serde(default)]
    pub openrouter_key: String,
    #[serde(default = "default_jev_or_model")]
    pub jev_or_model: String,
    /// What you care about, added to the instructions ("I like moody, dark landscapes").
    #[serde(default)]
    pub taste: String,
    pub image_edge: u32,
    pub parallel: usize,
    /// Bumped when defaults change, so old settings files get the faster ones.
    #[serde(default)]
    pub rev: u32,
}

fn default_jev_model() -> String {
    "jev-latest".into()
}

fn default_jev_or_model() -> String {
    "typesafe/jev-1.14".into()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum JevHost {
    #[default]
    TypeSafe,
    OpenRouter,
}

fn default_jev_base() -> String {
    "https://api.typesafe.ai/v1".into()
}

impl Default for AiSettings {
    fn default() -> Self {
        AiSettings {
            provider: Provider::Gemini,
            gemini_key: String::new(),
            openai_key: String::new(),
            gemini_model: "gemini-2.5-flash".into(),
            openai_model: "gpt-4.1-mini".into(),
            openai_base: "https://api.openai.com/v1".into(),
            jev_key: String::new(),
            jev_model: default_jev_model(),
            jev_base: default_jev_base(),
            jev_host: JevHost::TypeSafe,
            openrouter_key: String::new(),
            jev_or_model: default_jev_or_model(),
            taste: String::new(),
            image_edge: 768,
            parallel: 6,
            rev: 1,
        }
    }
}

fn settings_path() -> PathBuf {
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("ai.json")
}

impl AiSettings {
    pub fn load() -> AiSettings {
        let mut s: AiSettings = std::fs::read_to_string(settings_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        if s.rev < 1 {
            // 0.4.0 and earlier sent 2 requests at a time with 1024 px photos: slow. Models judge
            // just as well at 768 px (one image tile for Gemini), and providers take 6 at once.
            if s.parallel <= 2 {
                s.parallel = 6;
            }
            if s.image_edge == 1024 {
                s.image_edge = 768;
            }
            s.rev = 1;
        }
        if s.gemini_key.is_empty()
            && let Ok(k) = std::env::var("GEMINI_API_KEY").or_else(|_| std::env::var("GOOGLE_API_KEY"))
        {
            s.gemini_key = k;
        }
        if s.openai_key.is_empty()
            && let Ok(k) = std::env::var("OPENAI_API_KEY")
        {
            s.openai_key = k;
        }
        if s.jev_key.is_empty()
            && let Ok(k) = std::env::var("JEV_API_KEY").or_else(|_| std::env::var("TYPESAFE_API_KEY"))
        {
            s.jev_key = k;
        }
        if s.openrouter_key.is_empty()
            && let Ok(k) = std::env::var("OPENROUTER_API_KEY")
        {
            s.openrouter_key = k;
        }
        s
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let p = settings_path();
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(&p, serde_json::to_string_pretty(self)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    }

    pub fn key(&self) -> &str {
        match self.provider {
            Provider::Gemini => &self.gemini_key,
            Provider::OpenAi => &self.openai_key,
            Provider::Jev => match self.jev_host {
                JevHost::TypeSafe => &self.jev_key,
                JevHost::OpenRouter => &self.openrouter_key,
            },
        }
    }

    pub fn model(&self) -> &str {
        match self.provider {
            Provider::Gemini => &self.gemini_model,
            Provider::OpenAi => &self.openai_model,
            Provider::Jev => self.jev_model_for_host(),
        }
    }

    pub fn jev_model_for_host(&self) -> &str {
        match self.jev_host {
            JevHost::TypeSafe => &self.jev_model,
            JevHost::OpenRouter => &self.jev_or_model,
        }
    }

    /// Jev can also drive auto edit.
    pub fn jev_ready(&self) -> bool {
        let key = match self.jev_host {
            JevHost::TypeSafe => &self.jev_key,
            JevHost::OpenRouter => &self.openrouter_key,
        };
        !key.trim().is_empty() && !self.jev_model_for_host().trim().is_empty()
    }

    /// Ready for "Auto with AI" with the provider chosen in settings.
    pub fn edit_ready(&self) -> bool {
        self.ready()
    }

    /// Short name of the provider and model, for buttons and notes.
    pub fn label(&self) -> String {
        let e = effective(self);
        match e.provider {
            Provider::Gemini => "Gemini".into(),
            Provider::OpenAi => e.openai_model.trim().to_string(),
            Provider::Jev => "Jev".into(),
        }
    }

    /// Local OpenAI-compatible servers (Ollama, LM Studio) need no key.
    pub fn ready(&self) -> bool {
        !self.model().trim().is_empty()
            && (!self.key().trim().is_empty() || (self.provider == Provider::OpenAi && (self.openai_base.contains("localhost") || self.openai_base.contains("127.0.0.1"))))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    /// 0..100
    pub score: u8,
    /// "pick", "maybe" or "reject"
    pub verdict: String,
    pub reason: String,
    #[serde(default)]
    pub model: String,
}

impl Verdict {
    pub fn flag(&self) -> Option<crate::sidecar::Flag> {
        match self.verdict.as_str() {
            "pick" => Some(crate::sidecar::Flag::Pick),
            "reject" => Some(crate::sidecar::Flag::Reject),
            _ => None,
        }
    }
    /// Star rating suggested by the score.
    pub fn stars(&self) -> u8 {
        match self.score {
            90.. => 5,
            75..=89 => 4,
            60..=74 => 3,
            40..=59 => 2,
            _ => 1,
        }
    }
}

const INSTRUCTIONS: &str = "You are an expert photo editor culling a photographer's shoot. \
Judge each photo on technical quality (focus on the subject, motion blur, exposure, noise, closed eyes, \
awkward expressions, tilted horizon, distracting elements) and on impact (composition, light, moment, emotion). \
When several photos are given they are a burst or near-duplicates: compare them and pick only the best one or two; \
mark clearly worse duplicates as reject. Be decisive: most shoots keep 10 to 30 percent. \
Answer with JSON only: {\"photos\": [{\"index\": 1, \"score\": 0-100, \"verdict\": \"pick\"|\"maybe\"|\"reject\", \
\"reason\": \"one short sentence\"}]} with one entry per photo, index starting at 1 in the order given.";

fn prompt(n: usize, taste: &str) -> String {
    let mut p = INSTRUCTIONS.to_string();
    if n > 1 {
        p.push_str(&format!(" There are {n} photos, given in order."));
    }
    if !taste.trim().is_empty() {
        p.push_str(" The photographer's own preferences: ");
        p.push_str(taste.trim());
    }
    p
}

/// JPEG bytes of the photo's camera preview, downscaled for upload.
pub fn upload_jpeg(path: &Path, edge: u32) -> anyhow::Result<Vec<u8>> {
    let pv = crate::formats::load_preview(path, edge, false)?;
    let mut buf = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(Cursor::new(&mut buf), 85).encode_image(&pv.img)?;
    Ok(buf)
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(120))).http_status_as_error(false).build().into()
}

/// The provider refused for lack of credits or quota; the whole batch should stop.
#[derive(Debug)]
pub struct OutOfCredits(pub String);

impl std::fmt::Display for OutOfCredits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for OutOfCredits {}

/// The user pressed Stop while a request was waiting to be retried.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "stopped")
    }
}

impl std::error::Error for Cancelled {}

/// The service could not be reached at all (no connection, wrong address, server down), even after
/// retrying.
#[derive(Debug)]
pub struct Unreachable(pub String);

impl std::fmt::Display for Unreachable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for Unreachable {}

thread_local! {
    static CANCEL: std::cell::RefCell<Option<Arc<AtomicBool>>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` with `cancel` as the Stop button for every request it makes on this thread, so a press of
/// Stop also ends waits between retries (which could otherwise run for most of a minute).
pub fn with_cancel<T>(cancel: &Arc<AtomicBool>, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<Arc<AtomicBool>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            let prev = self.0.take();
            CANCEL.with(|c| *c.borrow_mut() = prev);
        }
    }
    let _reset = Reset(CANCEL.with(|c| c.borrow_mut().replace(cancel.clone())));
    f()
}

fn cancelled() -> bool {
    CANCEL.with(|c| c.borrow().as_ref().is_some_and(|c| c.load(Ordering::Relaxed)))
}

/// Sleep, waking early when Stop is pressed.
fn pause(secs: u64) -> anyhow::Result<()> {
    let end = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    while std::time::Instant::now() < end {
        if cancelled() {
            return Err(Cancelled.into());
        }
        std::thread::sleep(std::time::Duration::from_millis(200).min(end.saturating_duration_since(std::time::Instant::now())));
    }
    Ok(())
}

/// POST with retries: 429 (rate limit), 402 (credits held by requests in flight), 5xx and
/// network errors are retried with growing waits (honouring Retry-After). A 402 that persists
/// becomes `OutOfCredits` so the caller can stop instead of failing every photo.
fn post(url: &str, headers: &[(&str, String)], body: &Value) -> anyhow::Result<Value> {
    let waits = [2u64, 5, 12, 25];
    let mut attempt = 0;
    loop {
        if cancelled() {
            return Err(Cancelled.into());
        }
        let mut req = agent().post(url);
        for (k, v) in headers {
            req = req.header(*k, v);
        }
        let (status, v, retry_after) = match req.send_json(body) {
            Ok(mut resp) => {
                let status = resp.status();
                let retry_after = resp.headers().get("retry-after").and_then(|h| h.to_str().ok()).and_then(|t| t.trim().parse::<u64>().ok());
                let v: Value = resp.body_mut().read_json().unwrap_or(Value::Null);
                (status.as_u16(), v, retry_after)
            }
            Err(e) => {
                if attempt < waits.len() {
                    pause(waits[attempt])?;
                    attempt += 1;
                    continue;
                }
                return Err(Unreachable(format!("can't reach {}: {e}", host_of(url))).into());
            }
        };
        if (200..300).contains(&status) {
            return Ok(v);
        }
        let msg = error_text(&v);
        let retry = matches!(status, 402 | 408 | 429 | 500 | 502 | 503 | 504 | 529);
        if retry && attempt < waits.len() {
            let wait = retry_after.unwrap_or(waits[attempt]).min(60);
            pause(wait)?;
            attempt += 1;
            continue;
        }
        // Gemini's free tier answers a per-minute limit with "quota" too: that one passes on its own,
        // so it must not stop the whole batch as if the credits were gone
        let lower = msg.to_lowercase();
        let per_minute = lower.contains("per minute") || lower.contains("perminute") || lower.contains("per_minute");
        if status == 402 || (status == 429 && lower.contains("quota") && !per_minute) {
            return Err(OutOfCredits(format!("HTTP {status}: {msg}")).into());
        }
        anyhow::bail!("HTTP {status}: {msg}");
    }
}

fn host_of(url: &str) -> &str {
    url.split("://").nth(1).unwrap_or(url).split('/').next().unwrap_or(url)
}

fn get(url: &str, headers: &[(&str, String)]) -> anyhow::Result<Value> {
    let mut req = agent().get(url);
    for (k, v) in headers {
        req = req.header(*k, v);
    }
    let mut resp = req.call()?;
    let status = resp.status();
    let v: Value = resp.body_mut().read_json().unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = error_text(&v);
        anyhow::bail!("HTTP {status}: {msg}");
    }
    Ok(v)
}

fn error_text(v: &Value) -> String {
    if let Some(m) = v.pointer("/error/message").and_then(|m| m.as_str()) {
        return m.to_string();
    }
    match v.get("detail") {
        Some(Value::String(d)) => d.clone(),
        Some(Value::Array(a)) => a.iter().filter_map(|e| e["msg"].as_str()).collect::<Vec<_>>().join("; "),
        Some(d) => d.to_string(),
        None => v.to_string(),
    }
}

const GEMINI: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Model names the key can use (so you never have to guess the current names).
pub fn list_models(s: &AiSettings) -> anyhow::Result<Vec<String>> {
    let s = &effective(s);
    match s.provider {
        Provider::Gemini => {
            let v = get(&format!("{GEMINI}/models?pageSize=200"), &[("x-goog-api-key", s.gemini_key.trim().to_string())])?;
            let mut out: Vec<String> = v["models"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|m| m["supportedGenerationMethods"].as_array().is_some_and(|a| a.iter().any(|x| x == "generateContent")))
                .filter_map(|m| m["name"].as_str().map(|n| n.trim_start_matches("models/").to_string()))
                .collect();
            out.sort();
            Ok(out)
        }
        Provider::OpenAi => {
            let base = s.openai_base.trim_end_matches('/');
            let v = get(&format!("{base}/models"), &[("Authorization", format!("Bearer {}", s.openai_key.trim()))])?;
            let mut out: Vec<String> = v["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(str::to_string)).collect();
            out.sort();
            Ok(out)
        }
        Provider::Jev if s.jev_host == JevHost::OpenRouter => {
            // decision models are listed separately from chat models
            let auth = [("Authorization", format!("Bearer {}", s.openrouter_key.trim()))];
            let v = get("https://openrouter.ai/api/v1/models?output_modalities=decisions", &auth)
                .or_else(|_| get("https://openrouter.ai/api/v1/models", &auth))?;
            let mut out: Vec<String> = v["data"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|m| m["id"].as_str())
                .filter(|id| id.trim_start_matches('~').starts_with("typesafe/"))
                .map(str::to_string)
                .collect();
            for m in OPENROUTER_JEV_MODELS {
                if !out.iter().any(|x| x == m) {
                    out.push(m.to_string());
                }
            }
            // 1.13 is text only and cannot see photos
            out.retain(|m| !m.contains("jev-1.13"));
            out.sort();
            out.dedup();
            Ok(out)
        }
        Provider::Jev => {
            let base = s.jev_base.trim_end_matches('/');
            let v = get(&format!("{base}/models"), &[("Authorization", format!("Bearer {}", s.jev_key.trim()))])?;
            // accept {"data": [{"id"}]}, {"models": [...]} or a bare list
            let list = v.get("data").or_else(|| v.get("models")).unwrap_or(&v);
            let mut out: Vec<String> = list
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|m| m.as_str().or_else(|| m["id"].as_str()).or_else(|| m["name"].as_str()).map(str::to_string))
                .collect();
            out.sort();
            Ok(out)
        }
    }
}

fn extract_json(text: &str) -> anyhow::Result<Value> {
    let t = text.trim();
    let t = t.strip_prefix("```json").or_else(|| t.strip_prefix("```")).unwrap_or(t);
    let t = t.strip_suffix("```").unwrap_or(t).trim();
    if let Ok(v) = serde_json::from_str(t) {
        return Ok(v);
    }
    // models sometimes wrap the object in prose
    let (a, b) = (t.find('{'), t.rfind('}'));
    match (a, b) {
        (Some(a), Some(b)) if b > a => Ok(serde_json::from_str(&t[a..=b])?),
        _ => anyhow::bail!("the model did not answer with JSON: {}", t.chars().take(200).collect::<String>()),
    }
}

/// Parse `{"photos": [...]}` into one verdict per photo (missing entries become errors).
pub fn parse_verdicts(v: &Value, n: usize, model: &str) -> Vec<Option<Verdict>> {
    let mut out = vec![None; n];
    let arr = v.get("photos").and_then(|p| p.as_array()).cloned().or_else(|| v.as_array().cloned()).unwrap_or_default();
    // some models count from 0: then every verdict would land on the next photo and the last be lost
    let zero_based = arr.iter().any(|item| item.get("index").and_then(|i| i.as_u64()) == Some(0));
    for (pos, item) in arr.iter().enumerate() {
        let idx = item.get("index").and_then(|i| i.as_u64()).map(|i| i as usize + usize::from(zero_based)).unwrap_or(pos + 1);
        if idx == 0 || idx > n {
            continue;
        }
        let score = item.get("score").and_then(|s| s.as_f64()).unwrap_or(50.0).clamp(0.0, 100.0) as u8;
        let verdict = item.get("verdict").and_then(|s| s.as_str()).unwrap_or("maybe").to_lowercase();
        let verdict = if ["pick", "maybe", "reject"].contains(&verdict.as_str()) { verdict } else { "maybe".into() };
        let reason = item.get("reason").and_then(|s| s.as_str()).unwrap_or("").to_string();
        out[idx - 1] = Some(Verdict { score, verdict, reason, model: model.to_string() });
    }
    out
}

/// Judge one group of photos (a burst, or a single photo) in one request.
pub fn judge(s: &AiSettings, images: &[Vec<u8>]) -> anyhow::Result<Vec<Option<Verdict>>> {
    let s = &effective(s);
    if s.provider == Provider::Jev {
        return judge_jev(s, images);
    }
    let text = prompt(images.len(), &s.taste);
    let imgs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let answer = ask_vision(s, &text, &imgs, images.len() > 1)?;
    let v = extract_json(&answer)?;
    Ok(parse_verdicts(&v, images.len(), s.model()))
}

/// The lowest thinking setting a Gemini model accepts, if it thinks by default.
fn gemini_fast_thinking(model: &str) -> Option<Value> {
    let m = model.to_lowercase();
    if m.starts_with("gemini-2.5-flash") {
        Some(json!({"thinkingBudget": 0}))
    } else if m.starts_with("gemini-2.5-pro") {
        Some(json!({"thinkingBudget": 128}))
    } else if m.starts_with("gemini-") && !m.starts_with("gemini-1") && !m.starts_with("gemini-2") {
        Some(json!({"thinkingLevel": "low"}))
    } else {
        None
    }
}

/// Send a prompt and photos to Gemini or an OpenAI-compatible model and return its text answer
/// (asked for as JSON).
fn ask_vision(s: &AiSettings, text: &str, images: &[&[u8]], label_photos: bool) -> anyhow::Result<String> {
    let b64 = base64::engine::general_purpose::STANDARD;
    match s.provider {
        Provider::Gemini => {
            let mut parts = vec![json!({"text": text})];
            for (i, img) in images.iter().enumerate() {
                if label_photos {
                    parts.push(json!({"text": format!("Photo {}:", i + 1)}));
                }
                parts.push(json!({"inline_data": {"mime_type": "image/jpeg", "data": b64.encode(img)}}));
            }
            let model = s.gemini_model.trim().trim_start_matches("models/");
            let mut body = json!({
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}
            });
            // judging a photo needs no long reasoning; thinking makes each answer several times slower
            let thinking = gemini_fast_thinking(model);
            if let Some(t) = &thinking {
                body["generationConfig"]["thinkingConfig"] = t.clone();
            }
            let url = format!("{GEMINI}/models/{model}:generateContent");
            let headers = [("x-goog-api-key", s.gemini_key.trim().to_string())];
            let v = match post(&url, &headers, &body) {
                Err(e) if thinking.is_some() && format!("{e:#}").to_lowercase().contains("think") => {
                    body["generationConfig"].as_object_mut().map(|g| g.remove("thinkingConfig"));
                    post(&url, &headers, &body)?
                }
                r => r?,
            };
            v.pointer("/candidates/0/content/parts")
                .and_then(|p| p.as_array())
                .map(|parts| parts.iter().filter_map(|p| p["text"].as_str()).collect::<String>())
                .filter(|t| !t.is_empty())
                .ok_or_else(|| anyhow::anyhow!("empty answer: {}", v.pointer("/promptFeedback").unwrap_or(&Value::Null)))
        }
        Provider::OpenAi => {
            let mut content = vec![json!({"type": "text", "text": text})];
            for (i, img) in images.iter().enumerate() {
                if label_photos {
                    content.push(json!({"type": "text", "text": format!("Photo {}:", i + 1)}));
                }
                content.push(json!({"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{}", b64.encode(img))}}));
            }
            let body = json!({
                "model": s.openai_model.trim(),
                "messages": [{"role": "user", "content": content}],
                "response_format": {"type": "json_object"}
            });
            let base = s.openai_base.trim_end_matches('/');
            let mut headers = vec![];
            if !s.openai_key.trim().is_empty() {
                headers.push(("Authorization", format!("Bearer {}", s.openai_key.trim())));
            }
            let v = post(&format!("{base}/chat/completions"), &headers, &body)?;
            v.pointer("/choices/0/message/content").and_then(|c| c.as_str()).map(str::to_string).ok_or_else(|| anyhow::anyhow!("empty answer"))
        }
        Provider::Jev => anyhow::bail!("Jev takes questions, not a prompt"),
    }
}

/// Things Jev is asked about for content tags (Jev answers fixed questions, so it needs a list).
const CONTENT_VOCAB: [&str; 36] = [
    "person", "child", "group of people", "animal", "dog", "cat", "bird", "flower", "tree", "forest", "mountain", "beach",
    "sea", "lake or river", "sky", "clouds", "sunset or sunrise", "night sky", "stars", "moon", "city", "street", "building",
    "architecture", "car", "food", "interior", "snow", "rain", "desert", "park", "plant", "water", "road", "sport", "event",
];

/// What is in the photo, as short lowercase tags (like Lightroom's content keywords).
pub fn content_tags(s: &AiSettings, jpeg: &[u8]) -> anyhow::Result<Vec<String>> {
    let s = &effective(s);
    let mut tags: Vec<String> = if s.provider == Provider::Jev {
        let mut q = serde_json::Map::new();
        for (i, t) in CONTENT_VOCAB.iter().enumerate() {
            q.insert(
                format!("t{i}"),
                json!({"type": "noul", "instructions": format!("Does this photo clearly show {t}?"), "criteria": {"true": format!("{t} is clearly visible"), "false": format!("no {t}, or only a tiny unimportant part")}}),
            );
        }
        let (answers, _) = jev_ask(s, &[Part::Jpeg(jpeg)], Value::Object(q))?;
        CONTENT_VOCAB
            .iter()
            .enumerate()
            .filter(|(i, _)| answers[format!("t{i}")]["noul"].as_f64().is_some_and(|p| p >= 0.6))
            .map(|(_, t)| t.to_string())
            .collect()
    } else {
        let text = "List what is in this photo as 3 to 12 short lowercase English tags: main subjects, objects, scene, \
                    setting, activity, season, weather and time of day. Use common words (\"dog\", \"beach\", \"night sky\"). \
                    Answer with JSON only: {\"tags\": [\"...\"]}";
        let v = extract_json(&ask_vision(s, text, &[jpeg], false)?)?;
        v["tags"].as_array().into_iter().flatten().filter_map(|t| t.as_str()).map(|t| t.trim().to_lowercase()).collect()
    };
    tags.retain(|t| !t.is_empty() && t.len() <= 40);
    tags.dedup();
    tags.truncate(15);
    Ok(tags)
}

/// Check the key and model with a tiny request (no photos). Returns what answered.
pub fn test_connection(s: &AiSettings) -> anyhow::Result<String> {
    let s = &effective(s);
    match s.provider {
        Provider::Jev => {
            let q = json!({"ok": {"type": "noul", "instructions": "Is this a greeting?", "criteria": {"true": "It greets someone", "false": "It does not"}}});
            let (_, used) = jev_ask(s, &[Part::Text("Hello there".into())], q)?;
            Ok(used)
        }
        _ => {
            ask_vision(s, "Reply with this JSON and nothing else: {\"ok\": true}", &[], false)?;
            Ok(s.model().trim().to_string())
        }
    }
}

/// Which way each setting should move, from the AI chosen in settings (Gemini, an OpenAI-compatible
/// model, or Jev). The algorithms then decide how far.
pub fn edit_directions(s: &AiSettings, jpeg: &[u8]) -> anyhow::Result<Vec<(crate::auto::Knob, crate::auto::Dir, f32)>> {
    let s = &effective(s);
    if s.provider == Provider::Jev {
        return jev_edit_directions(s, jpeg);
    }
    let mut text = String::from(
        "You are an expert photo editor. Look at this photo and decide, for each setting below, whether it should go up, \
         go down, or stay as it is to make the photo look its best while staying natural. Answer with JSON only, in this form: \
         {\"exposure\": {\"dir\": \"up\", \"confidence\": 0.8}, ...} where dir is \"up\", \"down\" or \"keep\" and confidence is 0 to 1.\nSettings:\n",
    );
    for (k, q, up, down) in EDIT_QUESTIONS.iter() {
        text.push_str(&format!("- {}: {q} up = {up}; down = {down}\n", k.name().to_lowercase()));
    }
    if !s.taste.trim().is_empty() {
        text.push_str(&format!("The photographer's preferences: {}\n", s.taste.trim()));
    }
    let answer = ask_vision(s, &text, &[jpeg], false)?;
    let v = extract_json(&answer)?;
    let out = parse_edit_directions(&v);
    if out.is_empty() {
        anyhow::bail!("the model gave no usable answer");
    }
    Ok(out)
}

fn parse_edit_directions(v: &Value) -> Vec<(crate::auto::Knob, crate::auto::Dir, f32)> {
    use crate::auto::Dir;
    let mut out = Vec::new();
    for (k, ..) in EDIT_QUESTIONS.iter() {
        let key = k.name().to_lowercase();
        let Some(a) = v.get(&key).or_else(|| v.get(k.name())) else { continue };
        let (dir, conf) = match a {
            Value::String(d) => (d.as_str(), 0.7),
            _ => (a["dir"].as_str().or(a["direction"].as_str()).unwrap_or("keep"), a["confidence"].as_f64().unwrap_or(0.7)),
        };
        let dir = match dir.to_lowercase().as_str() {
            "up" | "increase" | "more" => Dir::Up,
            "down" | "decrease" | "less" => Dir::Down,
            _ => Dir::Keep,
        };
        out.push((*k, dir, conf.clamp(0.0, 1.0) as f32));
    }
    out
}

// ---------------------------------------------------------------- Jev (TypeSafe decision model)

/// Quality levels for Jev's score question, worst to best; the expected level maps to 0..100.
const JEV_LEVELS: [&str; 5] = [
    "Unusable: badly out of focus, heavy motion blur, or exposure ruined",
    "Weak: technical flaws or no clear subject",
    "Acceptable: fine but unremarkable",
    "Good: sharp, well exposed, pleasing composition",
    "Excellent: a portfolio shot with strong light, moment or emotion",
];

/// One piece of what Jev looks at.
pub enum Part<'a> {
    Text(String),
    Jpeg(&'a [u8]),
}

/// Placeholder for image `i` (TypeSafe API); unlikely to occur in any text, as it is substituted everywhere.
fn jev_key(i: usize) -> String {
    format!("stillscraft-photo-{}-{:08x}", i + 1, 0x5f3759dfu32.wrapping_mul(i as u32 + 1))
}

/// Ask Jev `questions` about `parts`, through TypeSafe's own API or OpenRouter; returns `answers`.
pub fn jev_ask(s: &AiSettings, parts: &[Part], questions: Value) -> anyhow::Result<(Value, String)> {
    let b64 = base64::engine::general_purpose::STANDARD;
    let model = s.jev_model_for_host().to_string();
    let v = match s.jev_host {
        JevHost::TypeSafe => {
            let mut state = Vec::new();
            let mut assets = serde_json::Map::new();
            let mut n = 0;
            for p in parts {
                match p {
                    Part::Text(t) => state.push(Value::String(t.clone())),
                    Part::Jpeg(img) => {
                        let k = jev_key(n);
                        n += 1;
                        assets.insert(k.clone(), json!({"type": "image", "format": "jpeg", "data_base64": b64.encode(img)}));
                        state.push(Value::String(k));
                    }
                }
            }
            let state = if state.len() == 1 { state.pop().unwrap() } else { Value::Array(state) };
            let body = json!({"model": model, "state": state, "questions": questions, "assets": assets});
            let base = s.jev_base.trim_end_matches('/');
            post(
                &format!("{base}/systemone"),
                &[("Authorization", format!("Bearer {}", s.jev_key.trim())), ("TypeSafe-Danger-Zone-Images", "true".into())],
                &body,
            )?
        }
        JevHost::OpenRouter => {
            let state: Vec<Value> = parts
                .iter()
                .map(|p| match p {
                    Part::Text(t) => Value::String(t.clone()),
                    Part::Jpeg(img) => json!({"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{}", b64.encode(img))}}),
                })
                .collect();
            let first = openrouter_jev_model(&model);
            let mut candidates = vec![first.clone()];
            for m in OPENROUTER_JEV_MODELS {
                if !candidates.iter().any(|c| c == m) {
                    candidates.push(m.to_string());
                }
            }
            let mut answer = None;
            let mut last = None;
            for m in &candidates {
                let body = json!({"model": m, "state": state, "questions": questions});
                match post(OPENROUTER_DECISIONS, &[("Authorization", format!("Bearer {}", s.openrouter_key.trim()))], &body) {
                    Ok(v) => {
                        answer = Some(v);
                        break;
                    }
                    // a wrong or retired model name: try the current Jev release before giving up
                    Err(e) if is_model_error(&e) => last = Some(e.context(format!("OpenRouter has no Jev model “{m}”"))),
                    Err(e) => return Err(e.context(format!("Jev ({m}) on OpenRouter"))),
                }
            }
            match answer {
                Some(v) => v,
                None => return Err(last.unwrap_or_else(|| anyhow::anyhow!("no Jev model answered"))),
            }
        }
    };
    let used = v["model"].as_str().unwrap_or(&model).to_string();
    Ok((v["answers"].clone(), used))
}

/// Jev models on OpenRouter carry the maker prefix (`typesafe/jev-1.14`); accept the short forms
/// people type (`jev-1.14`, `1.14`, `jev-latest`).
pub fn openrouter_jev_model(m: &str) -> String {
    let m = m.trim().trim_matches('"');
    if m.is_empty() {
        return default_jev_or_model();
    }
    if m.contains('/') {
        return m.to_string();
    }
    let short = m.trim_start_matches('~');
    if short == "jev-latest" || short == "latest" {
        "~typesafe/jev-latest".into()
    } else if short.starts_with("jev") {
        format!("typesafe/{short}")
    } else {
        format!("typesafe/jev-{short}")
    }
}

fn is_jev_model(m: &str) -> bool {
    let m = m.trim().to_lowercase();
    m.contains("typesafe/") || m.starts_with("jev") || m.starts_with("~typesafe")
}

/// Settings as they will actually be used: a Jev model picked under "OpenAI-compatible" (Jev is not
/// a chat model, so OpenRouter answers "model does not exist" there) goes to the Decisions API.
pub fn effective(s: &AiSettings) -> AiSettings {
    let mut e = s.clone();
    if e.provider == Provider::OpenAi && is_jev_model(&e.openai_model) {
        e.provider = Provider::Jev;
        e.jev_host = JevHost::OpenRouter;
        if !e.openai_key.trim().is_empty() {
            e.openrouter_key = e.openai_key.clone();
        }
        e.jev_or_model = e.openai_model.clone();
    }
    if e.provider == Provider::Jev && e.jev_host == JevHost::OpenRouter {
        e.jev_or_model = openrouter_jev_model(&e.jev_or_model);
    }
    e
}

/// Errors that mean "this model name is wrong here", as opposed to a bad key or no credits.
fn is_model_error(e: &anyhow::Error) -> bool {
    let m = format!("{e:#}").to_lowercase();
    m.contains("http 404")
        || (m.contains("model")
            && ["not exist", "does not exist", "not found", "not a valid", "invalid model", "unknown model", "no endpoints", "not available"]
                .iter()
                .any(|k| m.contains(k)))
}

/// Known Jev releases on OpenRouter that accept images, newest first.
const OPENROUTER_JEV_MODELS: [&str; 2] = ["typesafe/jev-1.14", "~typesafe/jev-latest"];

const OPENROUTER_DECISIONS: &str = "https://openrouter.ai/api/alpha/decisions";

fn jev_taste(taste: &str) -> String {
    if taste.trim().is_empty() { String::new() } else { format!(" The photographer's preferences: {}", taste.trim()) }
}

/// Turn a Jev answer for one photo into a verdict.
pub fn jev_verdict(answers: &Value, model: &str) -> Option<Verdict> {
    let choice = answers.pointer("/verdict/choice").and_then(|c| c.as_str())?.to_lowercase();
    let conf = answers.pointer("/verdict/confidence").and_then(|c| c.as_f64());
    let level = answers.pointer("/quality/score").and_then(|c| c.as_f64());
    let score = match level {
        Some(l) => (l / (JEV_LEVELS.len() - 1) as f64 * 100.0).round().clamp(0.0, 100.0) as u8,
        None => match choice.as_str() {
            "pick" => 80,
            "reject" => 20,
            _ => 50,
        },
    };
    let verdict = if ["pick", "maybe", "reject"].contains(&choice.as_str()) { choice } else { "maybe".into() };
    let mut reason = String::new();
    if let Some(l) = level {
        reason.push_str(JEV_LEVELS[(l.round() as usize).min(JEV_LEVELS.len() - 1)].split(':').next().unwrap_or(""));
    }
    if let Some(c) = conf {
        if !reason.is_empty() {
            reason.push_str(", ");
        }
        reason.push_str(&format!("{:.0}% sure", c * 100.0));
    }
    Some(Verdict { score, verdict, reason, model: model.to_string() })
}

/// Jev takes fixed questions instead of a prompt: each photo gets a verdict (choice) and a quality
/// level (score). For a burst, one more request asks which frame is best; only that one stays a pick.
fn judge_jev(s: &AiSettings, images: &[Vec<u8>]) -> anyhow::Result<Vec<Option<Verdict>>> {
    let taste = jev_taste(&s.taste);
    // one request per photo, all at once (a burst used to be sent one photo after another)
    let ask_one = |img: &Vec<u8>| -> anyhow::Result<Option<Verdict>> {
        let questions = json!({
            "verdict": {
                "type": "choice",
                "instructions": format!("You are culling a photo shoot. Should this photo be kept?{taste}"),
                "criteria": {
                    "pick": "Keep: in focus, well exposed and worth showing",
                    "maybe": "Usable but not special",
                    "reject": "Discard: blurry, missed focus, badly exposed, eyes closed or a failed shot"
                }
            },
            "quality": {
                "type": "score",
                "instructions": format!("Rate the overall technical and artistic quality of this photo.{taste}"),
                "criteria": JEV_LEVELS
            }
        });
        let (answers, used) = jev_ask(s, &[Part::Jpeg(img)], questions)?;
        Ok(jev_verdict(&answers, &used))
    };
    // a few at a time: the batch already runs several bursts side by side, and a long burst used to
    // open one connection per frame on top of that
    let mut answers: Vec<anyhow::Result<Option<Verdict>>> = Vec::with_capacity(images.len());
    for chunk in images.chunks(4) {
        std::thread::scope(|sc| {
            let cancel = CANCEL.with(|c| c.borrow().clone());
            let hs: Vec<_> = chunk
                .iter()
                .map(|img| {
                    let cancel = cancel.clone();
                    sc.spawn(move || match &cancel {
                        Some(c) => with_cancel(c, || ask_one(img)),
                        None => ask_one(img),
                    })
                })
                .collect();
            answers.extend(hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("internal error")))));
        });
    }
    // one failed frame used to throw away the verdicts of the whole burst; keep the ones that came back
    // (but a stop, missing credits or a dead service still ends the whole group)
    let stops = |e: &anyhow::Error| e.is::<OutOfCredits>() || e.is::<Cancelled>() || e.is::<Unreachable>();
    if let Some(pos) = answers.iter().position(|a| a.as_ref().is_err_and(stops)) {
        return Err(answers.swap_remove(pos).unwrap_err());
    }
    if answers.iter().all(Result::is_err) {
        return Err(answers.swap_remove(0).unwrap_err());
    }
    let mut out: Vec<Option<Verdict>> = answers
        .into_iter()
        .map(|a| a.unwrap_or_else(|e| {
            log::warn!("Jev: one frame of a burst failed: {e:#}");
            None
        }))
        .collect();
    if images.len() > 1 {
        let mut parts = Vec::new();
        let mut criteria = serde_json::Map::new();
        for (i, img) in images.iter().enumerate() {
            parts.push(Part::Text(format!("Photo {}:", i + 1)));
            parts.push(Part::Jpeg(img));
            criteria.insert(format!("photo_{}", i + 1), Value::String(format!("Photo {}", i + 1)));
        }
        let questions = json!({
            "best": {
                "type": "choice",
                "instructions": format!("These photos are a burst of the same scene. Which one is the best frame (sharpest subject, best moment and expression)?{taste}"),
                "criteria": criteria
            }
        });
        // without an answer here the frames keep their own verdicts
        let answers = match jev_ask(s, &parts, questions) {
            Ok((answers, _)) => answers,
            Err(e) if e.is::<OutOfCredits>() || e.is::<Cancelled>() => return Err(e),
            Err(e) => {
                log::warn!("Jev: best-frame question failed: {e:#}");
                Value::Null
            }
        };
        if let Some(best) = answers.pointer("/best/choice").and_then(|c| c.as_str()).and_then(|c| c.strip_prefix("photo_")).and_then(|n| n.parse::<usize>().ok()) {
            for (i, o) in out.iter_mut().enumerate() {
                let Some(o) = o else { continue };
                if i + 1 == best {
                    if o.verdict != "reject" {
                        o.verdict = "pick".into();
                    }
                    o.reason = format!("Best frame of the burst. {}", o.reason);
                } else if o.verdict == "pick" {
                    o.verdict = "maybe".into();
                    o.reason = format!("Not the best frame of the burst. {}", o.reason);
                }
            }
        }
    }
    Ok(out)
}

/// The questions Jev answers for a guided auto edit: which way each setting should move.
const EDIT_QUESTIONS: [(crate::auto::Knob, &str, &str, &str); 9] = {
    use crate::auto::Knob::*;
    [
        (Exposure, "Should the overall brightness of this photo change?", "Brighter: the photo looks too dark", "Darker: the photo looks too bright or washed out"),
        (Contrast, "Should the contrast of this photo change?", "More contrast: it looks flat or hazy", "Less contrast: it looks harsh"),
        (Highlights, "Should the brightest areas (sky, lights, bright skin) change?", "Brighter: highlights look dull", "Recover: bright areas are blown out or too bright"),
        (Shadows, "Should the dark areas change?", "Lift: detail is lost in dark areas", "Deepen: shadows look grey and weak"),
        (Whites, "Should the white point change?", "Brighter whites: the brightest tones look grey", "Lower whites: whites are clipping"),
        (Blacks, "Should the black point change?", "Lift blacks: for a softer, faded look", "Deeper blacks: blacks look milky"),
        (Temperature, "Should the colour temperature change?", "Warmer: the photo looks too blue or cold", "Cooler: the photo looks too yellow or orange"),
        (Vibrance, "Should the colours be more or less intense?", "More vivid: colours look dull", "More muted: colours look oversaturated"),
        (Clarity, "Should mid-tone local contrast (clarity) change?", "More clarity: textures and edges look soft", "Less clarity: it looks crunchy or over-processed"),
    ]
};

/// Ask Jev which way each setting should go for this rendered photo (JPEG).
pub fn jev_edit_directions(s: &AiSettings, jpeg: &[u8]) -> anyhow::Result<Vec<(crate::auto::Knob, crate::auto::Dir, f32)>> {
    use crate::auto::Dir;
    let taste = jev_taste(&s.taste);
    let mut questions = serde_json::Map::new();
    for (i, (_, q, up, down)) in EDIT_QUESTIONS.iter().enumerate() {
        questions.insert(
            format!("k{i}"),
            json!({
                "type": "choice",
                "instructions": format!("You are a photo editor improving this photo. {q}{taste}"),
                "criteria": {"up": up, "down": down, "keep": "Keep: it already looks right"}
            }),
        );
    }
    let (answers, _) = jev_ask(s, &[Part::Jpeg(jpeg)], Value::Object(questions))?;
    let mut out = Vec::new();
    for (i, (k, ..)) in EDIT_QUESTIONS.iter().enumerate() {
        let a = &answers[format!("k{i}")];
        let dir = match a["choice"].as_str() {
            Some("up") => Dir::Up,
            Some("down") => Dir::Down,
            Some(_) => Dir::Keep,
            None => continue,
        };
        let conf = a["confidence"].as_f64().unwrap_or(0.7) as f32;
        out.push((*k, dir, conf));
    }
    if out.is_empty() {
        anyhow::bail!("Jev gave no answers");
    }
    Ok(out)
}

pub fn store(primary: &Path, v: &Verdict) -> anyhow::Result<()> {
    let val = json!({"score": v.score, "verdict": v.verdict, "reason": v.reason, "model": v.model, "time": chrono::Local::now().to_rfc3339()});
    crate::sidecar::queue(primary, move |sc| {
        sc.doc.insert("ai_cull".into(), val);
    });
    Ok(())
}

pub fn read_stored(sc: &crate::sidecar::Sidecar) -> Option<Verdict> {
    serde_json::from_value(sc.doc.get("ai_cull")?.clone()).ok()
}

#[derive(Clone, Debug)]
pub struct Item {
    pub id: usize,
    pub primary: PathBuf,
    pub preview_src: PathBuf,
}

#[derive(Default)]
pub struct Progress {
    pub total: usize,
    pub done: usize,
    pub results: Vec<(usize, Verdict)>,
    pub errors: Vec<String>,
    /// Why the run stopped early (out of credits).
    pub stopped: Option<String>,
    pub finished: bool,
}

/// Judge `groups` (bursts of items) in the background.
pub fn spawn(groups: Vec<Vec<Item>>, s: AiSettings, progress: Arc<Mutex<Progress>>, cancel: Arc<AtomicBool>, repaint: impl Fn() + Send + Sync + 'static) {
    {
        let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
        *p = Progress { total: groups.iter().map(Vec::len).sum(), ..Default::default() };
    }
    std::thread::spawn(move || {
        let pool = match rayon::ThreadPoolBuilder::new().num_threads(s.parallel.clamp(1, 12)).build() {
            Ok(p) => p,
            Err(e) => {
                let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                p.stopped = Some(format!("Could not start: {e}"));
                p.finished = true;
                drop(p);
                repaint();
                return;
            }
        };
        // groups in a row that could not reach the service at all; past a few, the rest are not sent
        let unreachable_in_a_row = std::sync::atomic::AtomicUsize::new(0);
        pool.scope(|scope| {
            for group in &groups {
                let (progress, cancel, s, repaint, unreachable_in_a_row) = (progress.clone(), cancel.clone(), &s, &repaint, &unreachable_in_a_row);
                scope.spawn(move |_| {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> anyhow::Result<Vec<Option<Verdict>>> {
                        with_cancel(&cancel, || {
                            let imgs = group.iter().map(|it| upload_jpeg(&it.preview_src, s.image_edge)).collect::<anyhow::Result<Vec<_>>>()?;
                            judge(s, &imgs)
                        })
                    }))
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("internal error (details in {})", crate::crash_log_path().display())));
                    if res.as_ref().is_err_and(|e| e.is::<Cancelled>()) {
                        return;
                    }
                    if res.as_ref().is_err_and(|e| e.is::<Unreachable>()) {
                        unreachable_in_a_row.fetch_add(1, Ordering::SeqCst);
                    } else {
                        unreachable_in_a_row.store(0, Ordering::SeqCst);
                    }
                    let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                    p.done += group.len();
                    match res {
                        Ok(vs) => {
                            for (it, v) in group.iter().zip(vs) {
                                match v {
                                    // stored by the app on the UI thread, so it never races other sidecar writes
                                    Some(v) => p.results.push((it.id, v)),
                                    None => p.errors.push(format!("{}: no verdict in the answer", it.primary.display())),
                                }
                            }
                        }
                        Err(e) => {
                            if let Some(c) = e.downcast_ref::<OutOfCredits>() {
                                // one clear message, and stop sending the rest
                                if !cancel.swap(true, Ordering::Relaxed) {
                                    p.stopped = Some(format!("Stopped: the provider says you are out of credits or quota ({c}). Photos judged so far are kept."));
                                }
                            } else {
                                if e.is::<Unreachable>() && unreachable_in_a_row.load(Ordering::SeqCst) >= 3 && !cancel.swap(true, Ordering::Relaxed) {
                                    p.stopped = Some(format!("Stopped: the AI service can't be reached ({e}). Check the connection and the address in settings. Photos judged so far are kept."));
                                }
                                p.errors.push(format!("{}: {e:#}", group[0].primary.display()));
                            }
                        }
                    }
                    drop(p);
                    repaint();
                });
            }
        });
        progress.lock().unwrap_or_else(|e| e.into_inner()).finished = true;
        repaint();
    });
}

#[cfg(test)]
mod tests {

    #[test]
    fn verdict_indexes_from_zero_are_not_shifted() {
        use serde_json::json;
        let one = super::parse_verdicts(&json!({"photos": [{"index": 1, "verdict": "pick"}, {"index": 2, "verdict": "reject"}]}), 2, "m");
        let zero = super::parse_verdicts(&json!({"photos": [{"index": 0, "verdict": "pick"}, {"index": 1, "verdict": "reject"}]}), 2, "m");
        for v in [one, zero] {
            assert_eq!(v[0].as_ref().unwrap().verdict, "pick");
            assert_eq!(v[1].as_ref().unwrap().verdict, "reject");
        }
    }

    #[test]
    fn stop_ends_a_wait_between_retries() {
        let c = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let t = std::time::Instant::now();
        let r = super::with_cancel(&c, || super::pause(30));
        assert!(r.unwrap_err().is::<super::Cancelled>());
        assert!(t.elapsed() < std::time::Duration::from_secs(2));
        assert!(!super::cancelled(), "the flag only applies inside with_cancel");
    }

    #[test]
    fn openrouter_jev_names_are_fixed_up() {
        assert_eq!(openrouter_jev_model("typesafe/jev-1.14"), "typesafe/jev-1.14");
        assert_eq!(openrouter_jev_model(" jev-1.14 "), "typesafe/jev-1.14");
        assert_eq!(openrouter_jev_model("1.14"), "typesafe/jev-1.14");
        assert_eq!(openrouter_jev_model("jev-latest"), "~typesafe/jev-latest");
        assert_eq!(openrouter_jev_model(""), "typesafe/jev-1.14");
    }

    #[test]
    fn jev_under_openai_compatible_goes_to_decisions() {
        let s = AiSettings { provider: Provider::OpenAi, openai_model: "typesafe/jev-1.14".into(), openai_key: "sk-or-x".into(), ..Default::default() };
        let e = effective(&s);
        assert_eq!(e.provider, Provider::Jev);
        assert_eq!(e.jev_host, JevHost::OpenRouter);
        assert_eq!(e.openrouter_key, "sk-or-x");
        let g = AiSettings { provider: Provider::OpenAi, openai_model: "gpt-5.5".into(), ..Default::default() };
        assert_eq!(effective(&g).provider, Provider::OpenAi);
    }

    #[test]
    fn model_errors_are_recognised() {
        assert!(is_model_error(&anyhow::anyhow!("HTTP 400: Model typesafe/jev does not exist")));
        assert!(is_model_error(&anyhow::anyhow!("HTTP 404: Not Found")));
        assert!(!is_model_error(&anyhow::anyhow!("HTTP 401: invalid api key")));
    }

    #[test]
    fn edit_directions_from_json() {
        let v = json!({"exposure": {"dir": "up", "confidence": 0.9}, "contrast": "down", "highlights": {"dir": "keep"}});
        let d = parse_edit_directions(&v);
        assert_eq!(d.len(), 3);
        assert_eq!(d[0].1, crate::auto::Dir::Up);
        assert_eq!(d[1].1, crate::auto::Dir::Down);
    }

    use super::*;

    #[test]
    fn parses_answers_with_fences_and_missing_entries() {
        let v = extract_json("```json\n{\"photos\":[{\"index\":2,\"score\":91,\"verdict\":\"Pick\",\"reason\":\"sharp eyes\"}]}\n```").unwrap();
        let out = parse_verdicts(&v, 3, "m");
        assert!(out[0].is_none() && out[2].is_none());
        let p = out[1].as_ref().unwrap();
        assert_eq!((p.score, p.verdict.as_str(), p.stars()), (91, "pick", 5));
        let v2 = extract_json("Sure! {\"photos\": [{\"score\": 20, \"verdict\": \"reject\", \"reason\": \"blurry\"}]} hope this helps").unwrap();
        assert_eq!(parse_verdicts(&v2, 1, "m")[0].as_ref().unwrap().flag(), Some(crate::sidecar::Flag::Reject));
    }

    #[test]
    fn jev_answers_become_verdicts() {
        let a = json!({
            "verdict": {"type": "choice", "choice": "reject", "confidence": 0.91, "probabilities": {}},
            "quality": {"type": "score", "score": 0.6, "confidence": 0.8, "legend": [], "probabilities": []}
        });
        let v = jev_verdict(&a, "jev-1.14").unwrap();
        assert_eq!((v.verdict.as_str(), v.score), ("reject", 15));
        assert!(v.reason.contains("91% sure") && v.reason.starts_with("Weak"));
        assert!(jev_verdict(&json!({}), "m").is_none());
    }

    #[test]
    fn prompt_mentions_count_and_taste() {
        let p = prompt(4, "I love silhouettes");
        assert!(p.contains("4 photos") && p.contains("silhouettes"));
    }

    /// One-request local OpenAI-compatible server answering `content`; returns the base URL.
    fn one_shot(content: &'static str) -> String {
        use std::io::{BufRead, BufReader, Read, Write};
        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut r = BufReader::new(sock.try_clone().unwrap());
            let (mut len, mut line) = (0usize, String::new());
            loop {
                line.clear();
                r.read_line(&mut line).unwrap();
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; len];
            r.read_exact(&mut body).unwrap();
            let resp = json!({"choices": [{"message": {"content": content}}]}).to_string();
            write!(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len()).unwrap();
        });
        format!("http://127.0.0.1:{port}/v1")
    }

    #[test]
    fn content_tags_and_auto_edit_with_a_vision_model() {
        let s = |base| AiSettings { provider: Provider::OpenAi, openai_base: base, openai_model: "vision-x".into(), openai_key: "k".into(), ..Default::default() };
        let tags = content_tags(&s(one_shot(r#"{"tags": ["Dog", "beach", "sunset"]}"#)), &[0xFF, 0xD8]).unwrap();
        assert_eq!(tags, vec!["dog", "beach", "sunset"]);
        let d = edit_directions(&s(one_shot(r#"{"exposure": {"dir": "up", "confidence": 0.8}, "vibrance": {"dir": "keep"}}"#)), &[0xFF, 0xD8]).unwrap();
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].1, crate::auto::Dir::Up);
    }

    /// End-to-end request against a tiny local OpenAI-compatible server.
    #[test]
    fn judges_through_openai_compatible_server() {
        use std::io::{BufRead, BufReader, Read, Write};
        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut r = BufReader::new(sock.try_clone().unwrap());
            let (mut len, mut line, mut auth) = (0usize, String::new(), String::new());
            loop {
                line.clear();
                r.read_line(&mut line).unwrap();
                let l = line.to_ascii_lowercase();
                if let Some(v) = l.strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
                if l.starts_with("authorization:") {
                    auth = line.trim().to_ascii_lowercase();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; len];
            r.read_exact(&mut body).unwrap();
            let req: Value = serde_json::from_slice(&body).unwrap();
            let images = req["messages"][0]["content"].as_array().unwrap().iter().filter(|c| c["type"] == "image_url").count();
            let content = r#"{"photos":[{"index":1,"score":30,"verdict":"reject","reason":"soft"},{"index":2,"score":88,"verdict":"pick","reason":"sharp"}]}"#;
            let resp = json!({"choices": [{"message": {"content": content}}]}).to_string();
            write!(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len()).unwrap();
            (images, auth, req["model"].as_str().unwrap().to_string())
        });
        let s = AiSettings {
            provider: Provider::OpenAi,
            openai_key: "sk-test".into(),
            openai_base: format!("http://127.0.0.1:{port}/v1"),
            openai_model: "vision-x".into(),
            ..Default::default()
        };
        let img = vec![0xFFu8, 0xD8, 0xFF, 0xD9];
        let out = judge(&s, &[img.clone(), img]).unwrap();
        let (images, auth, model) = server.join().unwrap();
        assert_eq!((images, auth.as_str(), model.as_str()), (2, "authorization: bearer sk-test", "vision-x"));
        assert_eq!(out[0].as_ref().unwrap().flag(), Some(crate::sidecar::Flag::Reject));
        assert_eq!(out[1].as_ref().unwrap().stars(), 4);
    }

    /// Jev edit directions through a local stand-in for TypeSafe's API.
    #[test]
    fn jev_edit_directions_parse() {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut r = BufReader::new(sock.try_clone().unwrap());
            let (mut len, mut line, mut images_header) = (0usize, String::new(), false);
            loop {
                line.clear();
                r.read_line(&mut line).unwrap();
                let l = line.to_ascii_lowercase();
                if let Some(v) = l.strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
                images_header |= l.starts_with("typesafe-danger-zone-images: true");
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; len];
            r.read_exact(&mut body).unwrap();
            let req: Value = serde_json::from_slice(&body).unwrap();
            let key = req["state"].as_str().unwrap().to_string();
            assert!(req["assets"][&key]["data_base64"].is_string());
            let n = req["questions"].as_object().unwrap().len();
            let resp = json!({"model": "jev-1.14.0", "answers": {
                "k0": {"type": "choice", "choice": "up", "confidence": 0.8},
                "k6": {"type": "choice", "choice": "down", "confidence": 0.6},
                "k7": {"type": "choice", "choice": "keep", "confidence": 0.9}
            }})
            .to_string();
            write!(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len()).unwrap();
            (images_header, n)
        });
        let s = AiSettings { provider: Provider::Jev, jev_key: "k".into(), jev_base: format!("http://127.0.0.1:{port}/v1"), ..Default::default() };
        let dirs = jev_edit_directions(&s, &[0xFF, 0xD8, 0xFF, 0xD9]).unwrap();
        let (hdr, n) = server.join().unwrap();
        assert!(hdr && n == 9);
        use crate::auto::{Dir, Knob};
        assert_eq!(dirs.len(), 3);
        assert_eq!((dirs[0].0, dirs[0].1), (Knob::Exposure, Dir::Up));
        assert_eq!((dirs[1].0, dirs[1].1), (Knob::Temperature, Dir::Down));
        assert_eq!(dirs[2].1, Dir::Keep);
    }
}
