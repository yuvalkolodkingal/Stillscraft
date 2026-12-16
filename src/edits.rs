//! Develop settings and their mapping to photo-studio stack entries.
//!
//! Each setting is stored as the photo-studio op of the same meaning (`exposure`, `temperature`,
//! `highlights_shadows`, `contrast`, `local_contrast`, `vibrance`, `saturation`, `sharpen`,
//! `vignette`, `crop`, `flip`, `rotate`), so a photo edited here opens with the same values in
//! photo-studio and the other way round. Entries for ops Stillscraft does not implement yet are
//! kept in the sidecar untouched and reported in the UI.

use serde_json::{Value, json};

use crate::masks::{LocalAdj, MaskLayer, parts_from_json, parts_to_json};

#[derive(Clone, Debug, PartialEq)]
pub struct Edits {
    pub exposure: f32,    // EV, -5..5
    pub temperature: f32, // -100..100, + warmer
    pub tint: f32,        // -100..100, + magenta
    pub contrast: f32,    // -100..100 (UI); stored as photo-studio power-law amount
    pub highlights: f32,  // -100..100
    pub shadows: f32,     // -100..100
    pub whites: f32,      // -100..100
    pub blacks: f32,      // -100..100
    pub clarity: f32,     // -100..100
    pub texture: f32,     // -100..100
    pub vibrance: f32,    // -100..100
    pub saturation: f32,  // -100..100
    pub sharpen: f32,     // 0..150 (UI percent of photo-studio amount 1.0)
    pub vignette: f32,    // -100..100
    pub turns: u8,        // 90-degree clockwise turns, 0..3
    pub angle: f32,       // straighten, degrees, -45..45
    /// Normalised crop rectangle [x, y, w, h] of the rotated image, None = full frame.
    pub crop: Option<[f32; 4]>,
    /// Local adjustments, applied in order.
    pub masks: Vec<MaskLayer>,
    pub dehaze: f32,     // -100..100
    pub nr_luma: f32,    // 0..100
    pub nr_chroma: f32,  // 0..100
    /// Automatic noise reduction: cleans the photo by as much noise as it finds (on by default).
    pub nr_auto: bool,
    /// Tone curve points on display values, empty = straight line.
    pub curve: Vec<[f32; 2]>,
    /// HSL mixer, [hue, sat, lum] per band (red, orange, yellow, green, aqua, blue, purple, magenta).
    pub hsl: [[f32; 3]; 8],
    /// Colour grading: shadow hue, shadow sat, highlight hue, highlight sat, balance.
    pub grade: [f32; 5],
    /// Black and white (the HSL luminance values become the B&W mix).
    pub mono: bool,
    pub grain: f32,      // 0..100
    pub grain_size: f32, // px at 2000 px, 0.5..4
}

impl Default for Edits {
    fn default() -> Self {
        Edits {
            exposure: 0.0,
            temperature: 0.0,
            tint: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            clarity: 0.0,
            texture: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            sharpen: 0.0,
            vignette: 0.0,
            turns: 0,
            angle: 0.0,
            crop: None,
            masks: Vec::new(),
            dehaze: 0.0,
            nr_luma: 0.0,
            nr_chroma: 0.0,
            nr_auto: true,
            curve: Vec::new(),
            hsl: [[0.0; 3]; 8],
            grade: [220.0, 0.0, 40.0, 0.0, 0.0],
            mono: false,
            grain: 0.0,
            grain_size: 1.0,
        }
    }
}

/// Ops this module reads and writes.
const KNOWN: &[&str] = &[
    "exposure",
    "temperature",
    "highlights_shadows",
    "contrast",
    "local_contrast",
    "vibrance",
    "saturation",
    "sharpen",
    "vignette",
    "crop",
    "flip",
    "rotate",
    "dehaze",
    "denoise",
    "tone_curve",
    "hsl_mixer",
    "split_tone",
    "monochrome",
    "grain",
];

/// photo-studio contrast is `Y' = f (Y/f)^(1+c)`; the slider's ±100 maps to c = ±0.5.
const CONTRAST_SCALE: f32 = 0.005;

fn entry(op: &str, params: Value) -> Value {
    json!({"op": op, "params": params, "enabled": true, "mask": null, "blend": "normal", "opacity": 1.0, "v": 1})
}

fn f(params: &Value, k: &str) -> Option<f32> {
    params.get(k).and_then(|v| v.as_f64()).map(|v| v as f32)
}

/// `mask:<layer id>:<op>` entries are Stillscraft local adjustments.
fn mask_layer_id(e: &Value) -> Option<String> {
    let id = e.get("id")?.as_str()?;
    let rest = id.strip_prefix("mask:")?;
    let (layer, _op) = rest.rsplit_once(':')?;
    Some(layer.to_string())
}

fn is_plain(e: &Value) -> bool {
    // masked or disabled instances are not the global slider value
    e.get("mask").is_none_or(|m| m.is_null()) && e.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true)
}

impl Edits {
    pub fn is_default(&self) -> bool {
        *self == Edits::default()
    }

    /// Read settings from a stack; returns them plus the op names that were not understood.
    pub fn from_stack(stack: &[Value]) -> (Edits, Vec<String>) {
        let mut e = Edits::default();
        let mut unknown = Vec::new();
        for entry in stack {
            let op = entry.get("op").and_then(|v| v.as_str()).unwrap_or("");
            let p = entry.get("params").cloned().unwrap_or(json!({}));
            if let Some(id) = mask_layer_id(entry) {
                let layer = match e.masks.iter().position(|l| l.id == id) {
                    Some(i) => &mut e.masks[i],
                    None => {
                        let parts = parts_from_json(entry.get("mask").unwrap_or(&Value::Null));
                        e.masks.push(MaskLayer {
                            id: id.clone(),
                            name: entry.get("label").and_then(|v| v.as_str()).unwrap_or("Mask").to_string(),
                            enabled: entry.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
                            opacity: entry.get("opacity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                            parts,
                            adj: LocalAdj::default(),
                        });
                        e.masks.last_mut().unwrap()
                    }
                };
                let a = &mut layer.adj;
                match op {
                    "exposure" => a.exposure = f(&p, "ev").unwrap_or(0.0),
                    "contrast" => a.contrast = f(&p, "contrast").unwrap_or(0.0) / CONTRAST_SCALE,
                    "highlights_shadows" => {
                        a.highlights = f(&p, "highlights").unwrap_or(0.0);
                        a.shadows = f(&p, "shadows").unwrap_or(0.0);
                    }
                    "temperature" => {
                        a.temperature = f(&p, "temperature").unwrap_or(0.0);
                        a.tint = f(&p, "tint").unwrap_or(0.0);
                    }
                    "saturation" => a.saturation = f(&p, "amount").unwrap_or(0.0),
                    "local_contrast" => a.clarity = f(&p, "clarity").unwrap_or(0.0),
                    _ => {}
                }
                continue;
            }
            if !KNOWN.contains(&op) || !is_plain(entry) {
                if is_plain(entry) || entry.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true) {
                    unknown.push(op.to_string());
                }
                continue;
            }
            match op {
                "exposure" => e.exposure = f(&p, "ev").unwrap_or(0.0),
                "temperature" => {
                    e.temperature = f(&p, "temperature").unwrap_or(0.0);
                    e.tint = f(&p, "tint").unwrap_or(0.0);
                }
                "highlights_shadows" => {
                    e.highlights = f(&p, "highlights").unwrap_or(0.0);
                    e.shadows = f(&p, "shadows").unwrap_or(0.0);
                    e.whites = f(&p, "whites").unwrap_or(0.0);
                    e.blacks = f(&p, "blacks").unwrap_or(0.0);
                }
                "contrast" => e.contrast = f(&p, "contrast").unwrap_or(0.0) / CONTRAST_SCALE,
                "local_contrast" => {
                    e.clarity = f(&p, "clarity").unwrap_or(0.0);
                    e.texture = f(&p, "texture").unwrap_or(0.0);
                }
                "vibrance" => e.vibrance = f(&p, "amount").unwrap_or(0.0),
                "saturation" => e.saturation = f(&p, "amount").unwrap_or(0.0),
                "sharpen" => e.sharpen = f(&p, "amount").unwrap_or(0.0) * 100.0,
                "vignette" => e.vignette = f(&p, "amount").unwrap_or(0.0) * 100.0,
                "dehaze" => e.dehaze = (f(&p, "strength").unwrap_or(0.0) * 1e4).round() / 100.0,
                "denoise" => {
                    e.nr_luma = f(&p, "luma").unwrap_or(0.0);
                    e.nr_chroma = f(&p, "chroma").unwrap_or(0.0);
                    e.nr_auto = p.get("auto").and_then(|v| v.as_bool()).unwrap_or(true);
                }
                "tone_curve" => {
                    e.curve = p
                        .get("points")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|q| q.as_array().filter(|q| q.len() == 2).map(|q| [q[0].as_f64().unwrap_or(0.0) as f32, q[1].as_f64().unwrap_or(0.0) as f32]))
                                .collect()
                        })
                        .unwrap_or_default();
                    if crate::looks::is_identity(&e.curve) {
                        e.curve.clear();
                    }
                }
                "hsl_mixer" => {
                    for (i, b) in crate::looks::BANDS.iter().enumerate() {
                        for (j, q) in ["hue", "sat", "lum"].iter().enumerate() {
                            e.hsl[i][j] = f(&p, &format!("{b}_{q}")).unwrap_or(0.0);
                        }
                    }
                }
                "split_tone" => {
                    e.grade = [
                        f(&p, "shadow_hue").unwrap_or(220.0),
                        f(&p, "shadow_sat").unwrap_or(0.0),
                        f(&p, "highlight_hue").unwrap_or(40.0),
                        f(&p, "highlight_sat").unwrap_or(0.0),
                        f(&p, "balance").unwrap_or(0.0),
                    ]
                }
                "monochrome" => e.mono = f(&p, "amount").unwrap_or(1.0) > 0.5,
                "grain" => {
                    e.grain = (f(&p, "amount").unwrap_or(0.0) / 0.0009 * 100.0).round() / 100.0;
                    e.grain_size = f(&p, "size").unwrap_or(1.0);
                }
                "flip" => e.turns = (p.get("turns").and_then(|v| v.as_i64()).unwrap_or(0).rem_euclid(4)) as u8,
                "rotate" => e.angle = f(&p, "angle").unwrap_or(0.0),
                "crop" => {
                    if let Some(r) = p.get("rect").and_then(|v| v.as_array())
                        && r.len() == 4
                    {
                        let v: Vec<f32> = r.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
                        e.crop = Some([v[0], v[1], v[2], v[3]]);
                    }
                }
                _ => {}
            }
        }
        unknown.sort();
        unknown.dedup();
        (e, unknown)
    }

    /// Write these settings into `stack`: known plain entries are replaced, everything else is kept
    /// in place.
    pub fn to_stack(&self, stack: &[Value]) -> Vec<Value> {
        let mut out: Vec<Value> = stack
            .iter()
            .filter(|e| {
                let op = e.get("op").and_then(|v| v.as_str()).unwrap_or("");
                !(KNOWN.contains(&op) && is_plain(e)) && mask_layer_id(e).is_none()
            })
            .cloned()
            .collect();
        let d = Edits::default();
        if self.turns != 0 {
            out.push(entry("flip", json!({"horizontal": false, "vertical": false, "turns": self.turns})));
        }
        if self.angle != 0.0 {
            out.push(entry("rotate", json!({"angle": self.angle, "mode": "crop"})));
        }
        if let Some(r) = self.crop {
            out.push(entry("crop", json!({"rect": r})));
        }
        if self.exposure != d.exposure {
            out.push(entry("exposure", json!({"ev": self.exposure})));
        }
        if self.temperature != 0.0 || self.tint != 0.0 {
            out.push(entry("temperature", json!({"temperature": self.temperature, "tint": self.tint})));
        }
        if self.highlights != 0.0 || self.shadows != 0.0 || self.whites != 0.0 || self.blacks != 0.0 {
            out.push(entry(
                "highlights_shadows",
                json!({"highlights": self.highlights, "shadows": self.shadows, "whites": self.whites, "blacks": self.blacks}),
            ));
        }
        if self.contrast != 0.0 {
            out.push(entry("contrast", json!({"contrast": self.contrast * CONTRAST_SCALE})));
        }
        if self.clarity != 0.0 || self.texture != 0.0 {
            out.push(entry("local_contrast", json!({"clarity": self.clarity, "texture": self.texture})));
        }
        if self.vibrance != 0.0 {
            out.push(entry("vibrance", json!({"amount": self.vibrance})));
        }
        if self.saturation != 0.0 {
            out.push(entry("saturation", json!({"amount": self.saturation})));
        }
        if self.sharpen != 0.0 {
            out.push(entry("sharpen", json!({"amount": self.sharpen / 100.0, "radius": 1.0})));
        }
        if self.vignette != 0.0 {
            out.push(entry("vignette", json!({"amount": self.vignette / 100.0})));
        }
        if self.nr_luma != 0.0 || self.nr_chroma != 0.0 || !self.nr_auto {
            out.push(entry("denoise", json!({"luma": self.nr_luma, "chroma": self.nr_chroma, "auto": self.nr_auto})));
        }
        if self.dehaze != 0.0 {
            out.push(entry("dehaze", json!({"strength": self.dehaze / 100.0})));
        }
        if self.hsl != [[0.0; 3]; 8] {
            let mut m = serde_json::Map::new();
            for (i, b) in crate::looks::BANDS.iter().enumerate() {
                for (j, q) in ["hue", "sat", "lum"].iter().enumerate() {
                    m.insert(format!("{b}_{q}"), json!(self.hsl[i][j]));
                }
            }
            out.push(entry("hsl_mixer", Value::Object(m)));
        }
        if self.mono {
            out.push(entry("monochrome", json!({"filter": "neutral", "amount": 1.0})));
        }
        if !crate::looks::is_identity(&self.curve) {
            out.push(entry("tone_curve", json!({"points": self.curve, "mode": "rgb"})));
        }
        if self.grade[1] != 0.0 || self.grade[3] != 0.0 {
            let g = self.grade;
            out.push(entry("split_tone", json!({"shadow_hue": g[0], "shadow_sat": g[1], "highlight_hue": g[2], "highlight_sat": g[3], "balance": g[4]})));
        }
        if self.grain != 0.0 {
            // photo-studio's amount is a standard deviation in display units
            out.push(entry("grain", json!({"amount": self.grain * 0.0009, "size": self.grain_size})));
        }
        for layer in &self.masks {
            let spec = parts_to_json(&layer.parts);
            let a = &layer.adj;
            let mut ops: Vec<(&str, Value)> = Vec::new();
            if a.exposure != 0.0 { ops.push(("exposure", json!({"ev": a.exposure}))); }
            if a.temperature != 0.0 || a.tint != 0.0 { ops.push(("temperature", json!({"temperature": a.temperature, "tint": a.tint}))); }
            if a.highlights != 0.0 || a.shadows != 0.0 { ops.push(("highlights_shadows", json!({"highlights": a.highlights, "shadows": a.shadows}))); }
            if a.contrast != 0.0 { ops.push(("contrast", json!({"contrast": a.contrast * CONTRAST_SCALE}))); }
            if a.saturation != 0.0 { ops.push(("saturation", json!({"amount": a.saturation}))); }
            if a.clarity != 0.0 { ops.push(("local_contrast", json!({"clarity": a.clarity}))); }
            // a layer with no adjustment yet still keeps its shape
            if ops.is_empty() { ops.push(("exposure", json!({"ev": 0.0}))); }
            for (op, params) in ops {
                let mut e = entry(op, params);
                e["mask"] = spec.clone();
                e["id"] = json!(format!("mask:{}:{}", layer.id, op));
                e["label"] = json!(layer.name);
                e["enabled"] = json!(layer.enabled);
                e["opacity"] = json!(layer.opacity);
                out.push(e);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn auto_noise_reduction_is_saved() {
        assert!(Edits::default().nr_auto);
        assert!(!Edits::default().to_stack(&[]).iter().any(|e| e["op"] == "denoise"), "the default writes no denoise entry");
        let off = Edits { nr_auto: false, ..Default::default() };
        let (back, unknown) = Edits::from_stack(&off.to_stack(&[]));
        assert!(unknown.is_empty());
        assert_eq!(back, off);
        let (old, _) = Edits::from_stack(&[serde_json::json!({"op": "denoise", "params": {"luma": 20.0, "chroma": 0.0}})]);
        assert!(old.nr_auto && old.nr_luma == 20.0, "older sidecars keep auto on");
    }

    use super::*;

    #[test]
    fn round_trip_and_keeps_foreign_ops() {
        let foreign = entry("lut3d", json!({"path": "film.cube"}));
        let e = Edits { exposure: 0.7, shadows: 30.0, contrast: 20.0, turns: 1, crop: Some([0.1, 0.1, 0.8, 0.8]), ..Default::default() };
        let stack = e.to_stack(&[foreign.clone()]);
        let (back, unknown) = Edits::from_stack(&stack);
        assert!((back.contrast - 20.0).abs() < 1e-3);
        assert_eq!(back.exposure, 0.7);
        assert_eq!(back.turns, 1);
        assert_eq!(back.crop, e.crop);
        assert_eq!(unknown, vec!["lut3d".to_string()]);
        assert!(stack.contains(&foreign));
    }

    #[test]
    fn lightroom_tools_round_trip() {
        let mut e = Edits { dehaze: 30.0, nr_luma: 40.0, nr_chroma: 60.0, mono: true, grain: 25.0, grain_size: 1.5, ..Default::default() };
        e.curve = vec![[0.0, 0.05], [0.5, 0.55], [1.0, 1.0]];
        e.hsl[5] = [10.0, -20.0, 15.0];
        e.grade = [210.0, 30.0, 45.0, 20.0, -10.0];
        let (back, unknown) = Edits::from_stack(&e.to_stack(&[]));
        assert!(unknown.is_empty());
        assert_eq!(back, e);
    }

    #[test]
    fn mask_layers_round_trip() {
        use crate::masks::{MaskLayer, Shape};
        let mut layer = MaskLayer::new("a1".into(), Shape::Sky);
        layer.adj.exposure = -0.5;
        layer.adj.saturation = 20.0;
        let empty = MaskLayer::new("b2".into(), Shape::Linear { p0: [0.5, 0.0], p1: [0.5, 0.4] });
        let e = Edits { masks: vec![layer, empty], ..Default::default() };
        let stack = e.to_stack(&[]);
        let (back, unknown) = Edits::from_stack(&stack);
        assert!(unknown.is_empty());
        assert_eq!(back.masks, e.masks);
    }
}
