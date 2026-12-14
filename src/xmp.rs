//! XMP sidecars (`IMG_0001.xmp` next to `IMG_0001.CR3`) so Lightroom Classic, Capture One,
//! darktable and Bridge see the ratings, colour labels, rejects and keywords set here.
//!
//! An existing sidecar is updated in place (only `xmp:Rating`, `xmp:Label` and `dc:subject` are
//! touched), so develop settings other apps stored there are kept.

use std::path::{Path, PathBuf};

use crate::sidecar::{Flag, Label};

pub fn path_for(raw: &Path) -> PathBuf {
    raw.with_extension("xmp")
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Lightroom stores a reject as rating -1.
fn rating_value(rating: u8, flag: Flag) -> i32 {
    if flag == Flag::Reject { -1 } else { rating.min(5) as i32 }
}

fn subject_block(keywords: &[String]) -> String {
    if keywords.is_empty() {
        return String::new();
    }
    let items: String = keywords.iter().map(|k| format!("      <rdf:li>{}</rdf:li>\n", esc(k))).collect();
    format!("   <dc:subject>\n    <rdf:Bag>\n{items}    </rdf:Bag>\n   </dc:subject>\n")
}

fn fresh(rating: i32, label: &str, keywords: &[String]) -> String {
    let label_attr = if label.is_empty() { String::new() } else { format!("\n    xmp:Label=\"{}\"", esc(label)) };
    format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Stillscraft\">\n <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n  <rdf:Description rdf:about=\"\"\n    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n    xmp:Rating=\"{rating}\"{label_attr}>\n{}  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n",
        subject_block(keywords)
    )
}

/// Replace or insert an attribute on the first rdf:Description.
fn set_attr(doc: &str, name: &str, value: Option<&str>) -> String {
    let pat = format!("{name}=\"");
    if let Some(i) = doc.find(&pat) {
        let start = i;
        let vstart = i + pat.len();
        let Some(len) = doc[vstart..].find('"') else { return doc.to_string() };
        let end = vstart + len + 1;
        return match value {
            Some(v) => format!("{}{name}=\"{}\"{}", &doc[..start], esc(v), &doc[end..]),
            None => format!("{}{}", doc[..start].trim_end(), &doc[end..]),
        };
    }
    let Some(v) = value else { return doc.to_string() };
    match doc.find("<rdf:Description") {
        Some(i) => {
            let at = i + "<rdf:Description".len();
            format!("{} {name}=\"{}\"{}", &doc[..at], esc(v), &doc[at..])
        }
        None => doc.to_string(),
    }
}

fn set_subject(doc: &str, keywords: &[String]) -> String {
    let mut d = doc.to_string();
    if let (Some(a), Some(b)) = (d.find("<dc:subject>"), d.find("</dc:subject>")) {
        let end = b + "</dc:subject>".len();
        let end = if d[end..].starts_with('\n') { end + 1 } else { end };
        d.replace_range(a..end, "");
    }
    if keywords.is_empty() {
        return d;
    }
    if !d.contains("xmlns:dc=") {
        d = set_attr(&d, "xmlns:dc", Some("http://purl.org/dc/elements/1.1/"));
    }
    match d.find("</rdf:Description>") {
        Some(i) => format!("{}{}{}", &d[..i], subject_block(keywords), &d[i..]),
        None => {
            // self-closing description: open it up
            match d.find("<rdf:Description").and_then(|i| d[i..].find("/>").map(|j| i + j)) {
                Some(j) => format!("{}>\n{}  </rdf:Description>{}", &d[..j], subject_block(keywords), &d[j + 2..]),
                None => d,
            }
        }
    }
}

pub fn write(raw: &Path, rating: u8, flag: Flag, label: Label, keywords: &[String]) -> anyhow::Result<()> {
    let p = path_for(raw);
    let r = rating_value(rating, flag).to_string();
    // Lightroom's label names are capitalised ("Red")
    let l: String = label.name().map(|n| {
        let mut c = n.chars();
        c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
    }).unwrap_or_default();
    let l = l.as_str();
    let doc = match std::fs::read_to_string(&p) {
        Ok(old) if old.contains("<rdf:Description") => {
            let d = set_attr(&old, "xmp:Rating", Some(&r));
            let d = if !d.contains("xmlns:xmp=") { set_attr(&d, "xmlns:xmp", Some("http://ns.adobe.com/xap/1.0/")) } else { d };
            let d = set_attr(&d, "xmp:Label", if l.is_empty() { None } else { Some(l) });
            set_subject(&d, keywords)
        }
        // only start a new file when there is none: a file that is locked, not UTF-8 or in a layout
        // we don't know belongs to another app (Lightroom, Capture One) and must not be replaced
        Ok(old) if old.trim().is_empty() => fresh(rating_value(rating, flag), l, keywords),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => fresh(rating_value(rating, flag), l, keywords),
        Ok(_) => anyhow::bail!("{}: not a layout Stillscraft can update, left as it is", p.display()),
        Err(e) => anyhow::bail!("{}: {e}; left as it is", p.display()),
    };
    let tmp = p.with_extension("xmp.part");
    std::fs::write(&tmp, doc)?;
    std::fs::rename(&tmp, &p)?;
    Ok(())
}

/// Rating, reject and label from an existing sidecar (for importing what Lightroom set).
pub fn read(raw: &Path) -> Option<(i32, Option<String>, Vec<String>)> {
    let d = std::fs::read_to_string(path_for(raw)).ok()?;
    let attr = |name: &str| {
        let pat = format!("{name}=\"");
        d.find(&pat).and_then(|i| d[i + pat.len()..].split('"').next().map(str::to_string))
    };
    let rating = attr("xmp:Rating").and_then(|v| v.parse().ok()).unwrap_or(0);
    let label = attr("xmp:Label");
    let kw = match (d.find("<dc:subject>"), d.find("</dc:subject>")) {
        (Some(a), Some(b)) => d[a..b].split("<rdf:li>").skip(1).filter_map(|x| x.split("</rdf:li>").next()).map(|s| s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")).collect(),
        _ => Vec::new(),
    };
    Some((rating, label, kw))
}

/// Develop settings Lightroom Classic or Camera Raw stored in an XMP sidecar (`crs:` values).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrsDevelop {
    /// numeric `crs:` values by name without the prefix (`Exposure2012` → 0.35)
    pub values: std::collections::BTreeMap<String, f32>,
    /// `As Shot`, `Auto`, `Custom`, ...
    pub white_balance: Option<String>,
    /// `xmp:Rating` (-1 = reject)
    pub rating: Option<i32>,
}

impl CrsDevelop {
    /// Whether any of the main develop sliders is set.
    pub fn has_develop(&self) -> bool {
        const MAIN: [&str; 14] = [
            "Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012", "Vibrance", "Clarity2012",
            "IncrementalTemperature", "IncrementalTint", "Exposure", "Contrast", "Clarity", "Temperature",
        ];
        MAIN.iter().any(|k| self.values.get(*k).is_some_and(|v| *v != 0.0)) || self.white_balance.as_deref().is_some_and(|w| !w.eq_ignore_ascii_case("As Shot"))
    }
}

/// Parse `crs:` develop values in both XMP layouts: attributes (`crs:Exposure2012="+0.35"`) and
/// elements (`<crs:Exposure2012>+0.35</crs:Exposure2012>`).
pub fn parse_develop(d: &str) -> CrsDevelop {
    let mut out = CrsDevelop::default();
    let mut put = |name: &str, val: &str| {
        let val = val.trim();
        if name == "WhiteBalance" {
            out.white_balance = Some(val.to_string());
        } else if let Ok(v) = val.trim_start_matches('+').parse::<f32>() {
            out.values.entry(name.to_string()).or_insert(v);
        }
    };
    let mut rest = d;
    while let Some(i) = rest.find("crs:") {
        let after = &rest[i + 4..];
        let name: String = after.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
        let tail = &after[name.len()..];
        let is_open_tag = rest[..i].ends_with('<');
        if let Some(v) = tail.strip_prefix("=\"") {
            if let Some(end) = v.find('"') {
                put(&name, &v[..end]);
            }
        } else if is_open_tag && let Some(v) = tail.strip_prefix('>') {
            if let Some(end) = v.find('<') {
                put(&name, &v[..end]);
            }
        }
        rest = &after[name.len()..];
    }
    let rating = {
        let pat = "xmp:Rating=\"";
        d.find(pat).and_then(|i| d[i + pat.len()..].split('"').next()).or_else(|| d.find("<xmp:Rating>").and_then(|i| d[i + 12..].split('<').next()))
    };
    out.rating = rating.and_then(|r| r.trim().parse().ok());
    out
}

/// Develop settings and rating from the XMP next to `raw`, if there is one.
pub fn read_develop(raw: &Path) -> Option<CrsDevelop> {
    let d = std::fs::read_to_string(path_for(raw)).ok()?;
    Some(parse_develop(&d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lightroom_develop_values_in_both_layouts() {
        let a = parse_develop("<rdf:Description crs:Exposure2012=\"+0.35\" crs:WhiteBalance=\"As Shot\" crs:Highlights2012=\"-40\" xmp:Rating=\"3\"/>");
        assert_eq!(a.values["Exposure2012"], 0.35);
        assert_eq!(a.values["Highlights2012"], -40.0);
        assert_eq!(a.white_balance.as_deref(), Some("As Shot"));
        assert_eq!(a.rating, Some(3));
        assert!(a.has_develop());
        let b = parse_develop("<rdf:Description><crs:Shadows2012>+25</crs:Shadows2012><crs:ToneCurveName2012>Linear</crs:ToneCurveName2012><xmp:Rating>-1</xmp:Rating></rdf:Description>");
        assert_eq!(b.values["Shadows2012"], 25.0);
        assert!(!b.values.contains_key("ToneCurveName2012"));
        assert_eq!(b.rating, Some(-1));
        assert!(!parse_develop("<x xmp:Rating=\"2\"/>").has_develop());
    }

    #[test]
    fn unreadable_xmp_from_another_app_is_not_replaced() {
        let dir = std::env::temp_dir().join(format!("stillscraft-xmp-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("A.CR3");
        // not UTF-8: reading it as text fails
        let theirs: &[u8] = b"<x:xmpmeta>\xff\xfe Lightroom develop settings";
        std::fs::write(path_for(&raw), theirs).unwrap();
        assert!(write(&raw, 3, Flag::None, Label::None, &[]).is_err());
        assert_eq!(std::fs::read(path_for(&raw)).unwrap(), theirs);
        // no file yet: a new one is made
        let raw2 = dir.join("B.CR3");
        write(&raw2, 3, Flag::None, Label::None, &[]).unwrap();
        assert_eq!(read(&raw2).unwrap().0, 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn writes_and_updates_keeping_other_data() {
        let dir = std::env::temp_dir().join(format!("stillscraft-xmp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("IMG_0001.CR3");
        write(&raw, 4, Flag::Pick, Label::Red, &["beach".into(), "R&D".into()]).unwrap();
        assert_eq!(read(&raw).unwrap(), (4, Some("Red".into()), vec!["beach".to_string(), "R&D".to_string()]));
        // another app's sidecar with develop settings
        std::fs::write(
            path_for(&raw),
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\" xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\" xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" crs:Exposure2012=\"+0.50\" xmp:Rating=\"2\" xmp:Label=\"Blue\"/></rdf:RDF></x:xmpmeta>",
        )
        .unwrap();
        write(&raw, 0, Flag::Reject, Label::None, &["x".into()]).unwrap();
        let d = std::fs::read_to_string(path_for(&raw)).unwrap();
        assert!(d.contains("crs:Exposure2012=\"+0.50\""), "{d}");
        assert_eq!(read(&raw).unwrap(), (-1, None, vec!["x".to_string()]));
        std::fs::remove_dir_all(&dir).ok();
    }
}
