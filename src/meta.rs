//! Capture metadata (time, camera, lens, exposure) read from the file header only.
//!
//! JPEG, TIFF-based raws (CR2, NEF, ARW, DNG, ...), HEIF, PNG and WebP go through kamadak-exif.
//! Canon CR3 keeps its EXIF in `CMT1`/`CMT2` boxes near the start of the file; those are read
//! directly so a library of CR3s can be sorted without reading the sensor data.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use chrono::NaiveDateTime;
use exif::{In, Value};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Meta {
    /// Capture time as local milliseconds since the epoch (for sorting and bursts).
    pub time_ms: Option<i64>,
    pub time_text: Option<String>,
    pub camera: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub shutter: Option<f64>,
    pub aperture: Option<f64>,
    pub focal: Option<f64>,
    pub orientation: Option<u16>,
}

impl Meta {
    pub fn exposure_line(&self) -> String {
        let mut parts = Vec::new();
        if let Some(s) = self.shutter {
            parts.push(if s >= 1.0 { format!("{s:.1}s").replace(".0s", "s") } else { format!("1/{:.0}s", 1.0 / s) });
        }
        if let Some(a) = self.aperture {
            parts.push(format!("f/{a:.1}"));
        }
        if let Some(i) = self.iso {
            parts.push(format!("ISO {i}"));
        }
        if let Some(f) = self.focal {
            parts.push(format!("{f:.0}mm"));
        }
        parts.join("  ")
    }
}

fn rational(v: &Value) -> Option<f64> {
    match v {
        Value::Rational(r) => r.first().map(|r| r.to_f64()),
        Value::SRational(r) => r.first().map(|r| r.to_f64()),
        Value::Short(s) => s.first().map(|&s| s as f64),
        Value::Long(s) => s.first().map(|&s| s as f64),
        _ => None,
    }
}

fn uint(v: &Value) -> Option<u32> {
    match v {
        Value::Short(s) => s.first().map(|&s| s as u32),
        Value::Long(s) => s.first().copied(),
        _ => None,
    }
}

fn ascii(v: &Value) -> Option<String> {
    match v {
        Value::Ascii(a) => a.first().map(|s| String::from_utf8_lossy(s).trim_matches(char::from(0)).trim().to_string()),
        _ => None,
    }
    .filter(|s| !s.is_empty())
}

fn parse_time(s: &str, subsec: Option<&str>) -> Option<i64> {
    let t = NaiveDateTime::parse_from_str(s.trim(), "%Y:%m:%d %H:%M:%S").ok()?;
    let mut ms = t.and_utc().timestamp_millis();
    if let Some(ss) = subsec {
        let digits: String = ss.chars().filter(|c| c.is_ascii_digit()).take(3).collect();
        if !digits.is_empty() {
            let v: i64 = digits.parse().unwrap_or(0);
            ms += v * 10i64.pow(3 - digits.len() as u32);
        }
    }
    Some(ms)
}

/// Fill `m` from EXIF fields matched by tag number (works for IFD0, the Exif IFD and CR3 boxes).
fn absorb(m: &mut Meta, fields: &[exif::Field]) {
    let mut make = None;
    let mut model = None;
    let mut dto = None;
    let mut sub = None;
    for f in fields {
        match f.tag.number() {
            0x010f => make = ascii(&f.value),
            0x0110 => model = ascii(&f.value),
            0x0112 if f.ifd_num == In::PRIMARY => m.orientation = uint(&f.value).map(|v| v as u16),
            0x9003 => dto = ascii(&f.value),
            0x9291 => sub = ascii(&f.value),
            0x0132 if dto.is_none() => dto = ascii(&f.value),
            0x829a => m.shutter = rational(&f.value),
            0x829d => m.aperture = rational(&f.value),
            0x8827 => m.iso = uint(&f.value),
            0x920a => m.focal = rational(&f.value),
            0xa434 => m.lens = ascii(&f.value),
            _ => {}
        }
    }
    if let Some(d) = dto {
        m.time_ms = parse_time(&d, sub.as_deref());
        m.time_text = Some(d.replacen(':', "-", 2));
    }
    if model.is_some() || make.is_some() {
        let make = make.unwrap_or_default();
        let model = model.unwrap_or_default();
        // "Canon" + "Canon EOS R50" -> "Canon EOS R50"
        m.camera = Some(if model.to_lowercase().starts_with(&make.to_lowercase()) || make.is_empty() {
            model
        } else {
            format!("{make} {model}")
        });
    }
}

fn find_box<'a>(buf: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let pos = buf.windows(4).position(|w| w == tag)?;
    if pos < 4 {
        return None;
    }
    let size = u32::from_be_bytes(buf[pos - 4..pos].try_into().ok()?) as usize;
    let start = pos + 4;
    let end = (pos - 4).checked_add(size)?;
    buf.get(start..end)
}

fn read_cr3(path: &Path) -> anyhow::Result<Meta> {
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; 512 * 1024];
    let n = f.read(&mut buf)?;
    buf.truncate(n);
    let mut m = Meta::default();
    let reader = exif::Reader::new();
    let mut fields = Vec::new();
    for tag in [b"CMT1", b"CMT2"] {
        if let Some(tiff) = find_box(&buf, tag)
            && let Ok(ex) = reader.read_raw(tiff.to_vec())
        {
            fields.extend(ex.fields().cloned());
        }
    }
    absorb(&mut m, &fields);
    Ok(m)
}

pub fn read(path: &Path) -> Meta {
    let is_cr3 = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("cr3"));
    let res = if is_cr3 {
        read_cr3(path)
    } else {
        (|| -> anyhow::Result<Meta> {
            let f = File::open(path)?;
            let ex = exif::Reader::new().read_from_container(&mut BufReader::new(f))?;
            let mut m = Meta::default();
            let fields: Vec<_> = ex.fields().cloned().collect();
            absorb(&mut m, &fields);
            Ok(m)
        })()
    };
    res.unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_parsing() {
        let a = parse_time("2026:11:26 21:03:04", Some("25")).unwrap();
        let b = parse_time("2026:11:26 21:03:04", None).unwrap();
        assert_eq!(a - b, 250);
    }

    #[test]
    fn exposure_line() {
        let m = Meta { shutter: Some(1.0 / 250.0), aperture: Some(3.5), iso: Some(400), focal: Some(18.0), ..Default::default() };
        assert_eq!(m.exposure_line(), "1/250s  f/3.5  ISO 400  18mm");
        let n = Meta { shutter: Some(10.0), ..Default::default() };
        assert_eq!(n.exposure_line(), "10s");
    }
}
