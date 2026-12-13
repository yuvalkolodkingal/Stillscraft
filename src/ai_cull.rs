//! AI cull: ask a vision model you have an API key for (Google Gemini, or any OpenAI-compatible
//! service: OpenAI, OpenRouter, a local Ollama or LM Studio) to judge photos.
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
    /// What you care about, added to the instructions ("I like moody, dark landscapes").
    #[serde(default)]
    pub taste: String,
    pub image_edge: u32,
    pub parallel: usize,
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
            taste: String::new(),
            image_edge: 1024,
            parallel: 3,
        }
    }
}

fn settings_path() -> PathBuf {
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("ai.json")
}

impl AiSettings {
    pub fn load() -> AiSettings {
        let mut s: AiSettings = std::fs::read_to_string(settings_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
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
        }
    }

    pub fn model(&self) -> &str {
        match self.provider {
            Provider::Gemini => &self.gemini_model,
            Provider::OpenAi => &self.openai_model,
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

fn post(url: &str, headers: &[(&str, String)], body: &Value) -> anyhow::Result<Value> {
    let mut req = agent().post(url);
    for (k, v) in headers {
        req = req.header(*k, v);
    }
    let mut resp = req.send_json(body)?;
    let status = resp.status();
    let v: Value = resp.body_mut().read_json().unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = v.pointer("/error/message").and_then(|m| m.as_str()).map(str::to_string).unwrap_or_else(|| v.to_string());
        anyhow::bail!("HTTP {status}: {msg}");
    }
    Ok(v)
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
        let msg = v.pointer("/error/message").and_then(|m| m.as_str()).map(str::to_string).unwrap_or_else(|| v.to_string());
        anyhow::bail!("HTTP {status}: {msg}");
    }
    Ok(v)
}

const GEMINI: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Model names the key can use (so you never have to guess the current names).
pub fn list_models(s: &AiSettings) -> anyhow::Result<Vec<String>> {
    match s.provider {
        Provider::Gemini => {
            let v = get(&format!("{GEMINI}/models?pageSize=200"), &[("x-goog-api-key", s.gemini_key.clone())])?;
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
            let v = get(&format!("{base}/models"), &[("Authorization", format!("Bearer {}", s.openai_key))])?;
            let mut out: Vec<String> = v["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(str::to_string)).collect();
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
    for (pos, item) in arr.iter().enumerate() {
        let idx = item.get("index").and_then(|i| i.as_u64()).map(|i| i as usize).unwrap_or(pos + 1);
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
    let b64 = base64::engine::general_purpose::STANDARD;
    let text = prompt(images.len(), &s.taste);
    let answer = match s.provider {
        Provider::Gemini => {
            let mut parts = vec![json!({"text": text})];
            for (i, img) in images.iter().enumerate() {
                parts.push(json!({"text": format!("Photo {}:", i + 1)}));
                parts.push(json!({"inline_data": {"mime_type": "image/jpeg", "data": b64.encode(img)}}));
            }
            let body = json!({
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}
            });
            let url = format!("{GEMINI}/models/{}:generateContent", s.gemini_model.trim());
            let v = post(&url, &[("x-goog-api-key", s.gemini_key.clone())], &body)?;
            v.pointer("/candidates/0/content/parts")
                .and_then(|p| p.as_array())
                .map(|parts| parts.iter().filter_map(|p| p["text"].as_str()).collect::<String>())
                .filter(|t| !t.is_empty())
                .ok_or_else(|| anyhow::anyhow!("empty answer: {}", v.pointer("/promptFeedback").unwrap_or(&Value::Null)))?
        }
        Provider::OpenAi => {
            let mut content = vec![json!({"type": "text", "text": text})];
            for (i, img) in images.iter().enumerate() {
                content.push(json!({"type": "text", "text": format!("Photo {}:", i + 1)}));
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
            v.pointer("/choices/0/message/content").and_then(|c| c.as_str()).map(str::to_string).ok_or_else(|| anyhow::anyhow!("empty answer"))?
        }
    };
    let v = extract_json(&answer)?;
    Ok(parse_verdicts(&v, images.len(), s.model()))
}

pub fn store(primary: &Path, v: &Verdict) -> anyhow::Result<()> {
    let mut sc = crate::sidecar::Sidecar::load(primary)?;
    sc.doc.insert(
        "ai_cull".into(),
        json!({"score": v.score, "verdict": v.verdict, "reason": v.reason, "model": v.model, "time": chrono::Local::now().to_rfc3339()}),
    );
    sc.save(primary)?;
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
    pub finished: bool,
}

/// Judge `groups` (bursts of items) in the background.
pub fn spawn(groups: Vec<Vec<Item>>, s: AiSettings, progress: Arc<Mutex<Progress>>, cancel: Arc<AtomicBool>, repaint: impl Fn() + Send + Sync + 'static) {
    {
        let mut p = progress.lock().unwrap();
        *p = Progress { total: groups.iter().map(Vec::len).sum(), ..Default::default() };
    }
    std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(s.parallel.clamp(1, 8)).build().expect("ai pool");
        pool.scope(|scope| {
            for group in &groups {
                let (progress, cancel, s, repaint) = (progress.clone(), cancel.clone(), &s, &repaint);
                scope.spawn(move |_| {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let res = (|| -> anyhow::Result<Vec<Option<Verdict>>> {
                        let imgs = group.iter().map(|it| upload_jpeg(&it.preview_src, s.image_edge)).collect::<anyhow::Result<Vec<_>>>()?;
                        judge(s, &imgs)
                    })();
                    let mut p = progress.lock().unwrap();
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
                        Err(e) => p.errors.push(format!("{}: {e:#}", group[0].primary.display())),
                    }
                    drop(p);
                    repaint();
                });
            }
        });
        progress.lock().unwrap().finished = true;
        repaint();
    });
}

#[cfg(test)]
mod tests {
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
    fn prompt_mentions_count_and_taste() {
        let p = prompt(4, "I love silhouettes");
        assert!(p.contains("4 photos") && p.contains("silhouettes"));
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
}
