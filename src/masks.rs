//! Local adjustments: mask shapes, how they combine, and how they are drawn into a coverage plane.
//!
//! Coordinates are normalised 0..1 of the image after rotation and crop, and pixel sizes (brush
//! radius) are given at a 2000 px long edge, the same conventions as photo-studio's mask specs, so
//! the JSON written here is the photo-studio mask vocabulary (`brush`, `linear`, `radial`,
//! `luminosity`, `color_range`, `ai_subject`, `ai_sky`, `combine`).

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::imgbuf::{Plane, RgbF, luma};

#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    pub points: Vec<[f32; 2]>,
    /// Radius in px at a 2000 px long edge.
    pub radius: f32,
    pub hardness: f32,
    pub flow: f32,
    pub erase: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Brush { strokes: Vec<Stroke> },
    /// Full effect at `p0`, fading to none at `p1`.
    Linear { p0: [f32; 2], p1: [f32; 2] },
    /// Ellipse; `radii` are fractions of width and height, `feather` 0..1 of the radius.
    Radial { center: [f32; 2], radii: [f32; 2], rotation: f32, feather: f32 },
    /// Display lightness 0..1 between `lo` and `hi`, with soft edges.
    Luminance { lo: f32, hi: f32, softness: f32 },
    /// Colours close to `color` (display sRGB 0..1).
    ColorRange { color: [f32; 3], tolerance: f32 },
    Subject,
    Sky,
}

impl Shape {
    pub fn name(&self) -> &'static str {
        match self {
            Shape::Brush { .. } => "Brush",
            Shape::Linear { .. } => "Linear gradient",
            Shape::Radial { .. } => "Radial gradient",
            Shape::Luminance { .. } => "Luminance range",
            Shape::ColorRange { .. } => "Colour range",
            Shape::Subject => "Subject",
            Shape::Sky => "Sky",
        }
    }
    pub fn needs_ai(&self) -> bool {
        matches!(self, Shape::Subject | Shape::Sky)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    Add,
    Subtract,
    Intersect,
}

impl Combine {
    fn json(self) -> &'static str {
        match self {
            Combine::Add => "union",
            Combine::Subtract => "subtract",
            Combine::Intersect => "intersect",
        }
    }
    fn parse(s: &str) -> Combine {
        match s {
            "subtract" | "exclude" => Combine::Subtract,
            "intersect" => Combine::Intersect,
            _ => Combine::Add,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaskPart {
    pub shape: Shape,
    pub mode: Combine,
    pub invert: bool,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct LocalAdj {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub clarity: f32,
}

impl LocalAdj {
    pub fn is_zero(&self) -> bool {
        *self == LocalAdj::default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaskLayer {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub opacity: f32,
    pub parts: Vec<MaskPart>,
    pub adj: LocalAdj,
}

impl MaskLayer {
    pub fn new(id: String, shape: Shape) -> MaskLayer {
        let name = shape.name().to_string();
        MaskLayer {
            id,
            name,
            enabled: true,
            opacity: 1.0,
            parts: vec![MaskPart { shape, mode: Combine::Add, invert: false }],
            adj: LocalAdj { exposure: 0.0, ..Default::default() },
        }
    }
    pub fn needs_ai(&self) -> bool {
        self.parts.iter().any(|p| p.shape.needs_ai())
    }
}

// ------------------------------------------------------------------ JSON (photo-studio mask specs)

fn pt(v: &Value) -> Option<[f32; 2]> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32])
}

fn num(v: &Value, k: &str, d: f32) -> f32 {
    v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d)
}

pub fn shape_to_json(s: &Shape) -> Value {
    match s {
        Shape::Brush { strokes } => json!({
            "type": "brush", "radius": 30.0, "hardness": 0.5, "flow": 1.0,
            "strokes": strokes.iter().map(|st| json!({
                "points": st.points, "radius": st.radius, "hardness": st.hardness, "flow": st.flow, "erase": st.erase
            })).collect::<Vec<_>>()
        }),
        Shape::Linear { p0, p1 } => json!({"type": "linear", "p0": p0, "p1": p1, "feather": 0.0}),
        Shape::Radial { center, radii, rotation, feather } => json!({
            "type": "radial", "center": center, "radii": radii, "rotation": rotation,
            // photo-studio feathers outward in px@2000; `softness` keeps the exact value for us
            "feather": feather * radii[0].min(radii[1]) * 2000.0, "feather_mode": "in", "softness": feather
        }),
        Shape::Luminance { lo, hi, softness } => json!({"type": "luminosity", "range": [lo, hi], "softness": softness}),
        Shape::ColorRange { color, tolerance } => json!({"type": "color_range", "colors": [color], "tolerance": tolerance, "space": "srgb"}),
        Shape::Subject => json!({"type": "ai_subject"}),
        Shape::Sky => json!({"type": "ai_sky"}),
    }
}

pub fn shape_from_json(v: &Value) -> Option<Shape> {
    let t = v.get("type")?.as_str()?;
    Some(match t {
        "brush" => {
            let dr = num(v, "radius", 30.0);
            let dh = num(v, "hardness", 0.5);
            let df = num(v, "flow", 1.0);
            let strokes = v
                .get("strokes")
                .and_then(|s| s.as_array())
                .map(|arr| {
                    arr.iter()
                        .map(|st| Stroke {
                            points: st
                                .get("points")
                                .and_then(|p| p.as_array())
                                .map(|p| p.iter().filter_map(pt).collect())
                                .unwrap_or_default(),
                            radius: num(st, "radius", dr),
                            hardness: num(st, "hardness", dh),
                            flow: num(st, "flow", df),
                            erase: st.get("erase").and_then(|e| e.as_bool()).unwrap_or(false),
                        })
                        .collect()
                })
                .unwrap_or_default();
            Shape::Brush { strokes }
        }
        "linear" => Shape::Linear {
            p0: v.get("p0").and_then(pt).unwrap_or([0.5, 0.0]),
            p1: v.get("p1").and_then(pt).unwrap_or([0.5, 0.5]),
        },
        "radial" => {
            let radii = match v.get("radii") {
                Some(r) if r.is_array() => pt(r).unwrap_or([0.25, 0.25]),
                Some(r) => {
                    let f = r.as_f64().unwrap_or(0.25) as f32;
                    [f, f]
                }
                None => [0.25, 0.25],
            };
            let feather = v
                .get("softness")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or_else(|| (num(v, "feather", 0.0) / (radii[0].min(radii[1]) * 2000.0)).clamp(0.0, 1.0));
            Shape::Radial {
                center: v.get("center").and_then(pt).unwrap_or([0.5, 0.5]),
                radii,
                rotation: num(v, "rotation", 0.0),
                feather,
            }
        }
        "luminosity" => {
            let r = v.get("range").and_then(pt).unwrap_or([0.5, 1.0]);
            Shape::Luminance { lo: r[0], hi: r[1], softness: num(v, "softness", 0.1) }
        }
        "color_range" => {
            let c = v
                .get("colors")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c| c.as_array())
                .map(|c| {
                    let g = |i: usize| c.get(i).and_then(|x| x.as_f64()).unwrap_or(0.5) as f32;
                    [g(0), g(1), g(2)]
                })
                .unwrap_or([0.5, 0.5, 0.5]);
            Shape::ColorRange { color: c, tolerance: num(v, "tolerance", 10.0) }
        }
        "ai_subject" => Shape::Subject,
        "ai_sky" => Shape::Sky,
        _ => return None,
    })
}

fn part_json(p: &MaskPart) -> Value {
    let mut v = shape_to_json(&p.shape);
    if p.invert {
        v["invert"] = json!(true);
    }
    v
}

/// The layer's parts as one photo-studio mask spec (a left-deep tree of `combine` nodes).
pub fn parts_to_json(parts: &[MaskPart]) -> Value {
    let mut it = parts.iter();
    let Some(first) = it.next() else { return Value::Null };
    let mut acc = part_json(first);
    for p in it {
        acc = json!({"type": "combine", "mode": p.mode.json(), "masks": [acc, part_json(p)]});
    }
    acc
}

pub fn parts_from_json(v: &Value) -> Vec<MaskPart> {
    if v.get("type").and_then(|t| t.as_str()) == Some("combine") {
        let mode = Combine::parse(v.get("mode").and_then(|m| m.as_str()).unwrap_or("union"));
        let kids = v.get("masks").and_then(|m| m.as_array()).cloned().unwrap_or_default();
        let mut out = Vec::new();
        for (i, k) in kids.iter().enumerate() {
            let mut sub = parts_from_json(k);
            if i > 0 {
                if let Some(first) = sub.first_mut() {
                    first.mode = mode;
                }
            }
            out.append(&mut sub);
        }
        return out;
    }
    match shape_from_json(v) {
        Some(shape) => vec![MaskPart {
            shape,
            mode: Combine::Add,
            invert: v.get("invert").and_then(|i| i.as_bool()).unwrap_or(false),
        }],
        None => vec![],
    }
}

// ------------------------------------------------------------------ rasterising

/// What masks may look at while being drawn.
pub struct MaskInputs<'a> {
    pub w: usize,
    pub h: usize,
    /// Display-encoded lightness 0..1 of the image before local adjustments.
    pub lightness: &'a Plane,
    /// The working image (linear) for colour range.
    pub linear: &'a RgbF,
    pub subject: Option<&'a Plane>,
    pub sky: Option<&'a Plane>,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn draw_shape(shape: &Shape, inp: &MaskInputs) -> Plane {
    let (w, h) = (inp.w, inp.h);
    let mut m = Plane::new(w, h, 0.0);
    let long = w.max(h) as f32;
    match shape {
        Shape::Linear { p0, p1 } => {
            let (x0, y0) = (p0[0] * w as f32, p0[1] * h as f32);
            let (dx, dy) = (p1[0] * w as f32 - x0, p1[1] * h as f32 - y0);
            let l2 = (dx * dx + dy * dy).max(1.0);
            m.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                for (x, v) in row.iter_mut().enumerate() {
                    let t = ((x as f32 + 0.5 - x0) * dx + (y as f32 + 0.5 - y0) * dy) / l2;
                    *v = 1.0 - smoothstep(0.0, 1.0, t);
                }
            });
        }
        Shape::Radial { center, radii, rotation, feather } => {
            let (cx, cy) = (center[0] * w as f32, center[1] * h as f32);
            let a = (radii[0] * w as f32).max(0.5);
            let b = (radii[1] * h as f32).max(0.5);
            let (s, c) = rotation.to_radians().sin_cos();
            let inner = (1.0 - feather.clamp(0.0, 1.0)).max(0.0);
            m.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                for (x, v) in row.iter_mut().enumerate() {
                    let dx = x as f32 + 0.5 - cx;
                    let dy = y as f32 + 0.5 - cy;
                    let u = dx * c + dy * s;
                    let vv = -dx * s + dy * c;
                    let q = ((u / a).powi(2) + (vv / b).powi(2)).sqrt();
                    *v = if inner >= 1.0 { if q <= 1.0 { 1.0 } else { 0.0 } } else { 1.0 - smoothstep(inner, 1.0, q) };
                }
            });
        }
        Shape::Brush { strokes } => {
            for st in strokes {
                let s = stroke_alpha(st, w, h, long);
                if st.erase {
                    m.data.par_iter_mut().zip(s.data.par_iter()).for_each(|(m, s)| *m *= 1.0 - s);
                } else {
                    m.data.par_iter_mut().zip(s.data.par_iter()).for_each(|(m, s)| *m = *m + s * (1.0 - *m));
                }
            }
        }
        Shape::Luminance { lo, hi, softness } => {
            let s = softness.max(0.005);
            m.data.par_iter_mut().zip(inp.lightness.data.par_iter()).for_each(|(v, &l)| {
                *v = smoothstep(lo - s, lo + s * 0.01, l) * (1.0 - smoothstep(hi - s * 0.01, hi + s, l));
            });
        }
        Shape::ColorRange { color, tolerance } => {
            let target = oklab_from_srgb(*color);
            let tol = (tolerance / 100.0).max(0.01) * 0.35;
            m.data.par_iter_mut().zip(inp.linear.data.par_chunks(3)).for_each(|(v, p)| {
                let lab = oklab_from_linear([p[0], p[1], p[2]]);
                // hue and chroma matter more than lightness for "this colour"
                let d = ((lab[0] - target[0]) * 0.5).powi(2) + (lab[1] - target[1]).powi(2) + (lab[2] - target[2]).powi(2);
                *v = 1.0 - smoothstep(tol * 0.5, tol, d.sqrt());
            });
        }
        Shape::Subject => {
            if let Some(p) = inp.subject {
                m = p.resized(w, h);
            }
        }
        Shape::Sky => {
            if let Some(p) = inp.sky {
                m = p.resized(w, h);
            }
        }
    }
    m
}

fn stroke_alpha(st: &Stroke, w: usize, h: usize, long: f32) -> Plane {
    let mut out = Plane::new(w, h, 0.0);
    let r = (st.radius * long / 2000.0).max(0.5);
    let hard = st.hardness.clamp(0.0, 0.99);
    // resample the polyline so stamps overlap (every quarter radius)
    let mut stamps: Vec<[f32; 2]> = Vec::new();
    let pts: Vec<[f32; 2]> = st.points.iter().map(|p| [p[0] * w as f32, p[1] * h as f32]).collect();
    if let Some(first) = pts.first() {
        stamps.push(*first);
    }
    for seg in pts.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let n = (len / (r * 0.25).max(0.5)).ceil() as usize;
        for i in 1..=n {
            let t = i as f32 / n as f32;
            stamps.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    // a stroke is the max of its stamps (no build-up inside one stroke)
    for s in stamps {
        let x0 = ((s[0] - r).floor().max(0.0)) as usize;
        let x1 = ((s[0] + r).ceil() as usize).min(w);
        let y0 = ((s[1] - r).floor().max(0.0)) as usize;
        let y1 = ((s[1] + r).ceil() as usize).min(h);
        for y in y0..y1 {
            for x in x0..x1 {
                let d = ((x as f32 + 0.5 - s[0]).powi(2) + (y as f32 + 0.5 - s[1]).powi(2)).sqrt() / r;
                if d < 1.0 {
                    let a = 1.0 - smoothstep(hard, 1.0, d);
                    let o = &mut out.data[y * w + x];
                    if a > *o {
                        *o = a;
                    }
                }
            }
        }
    }
    if st.flow < 1.0 {
        out.data.iter_mut().for_each(|v| *v *= st.flow.max(0.0));
    }
    out
}

/// Draw a whole layer (parts combined in order), at the input size, scaled by its opacity.
pub fn draw_layer(layer: &MaskLayer, inp: &MaskInputs) -> Plane {
    let mut acc: Option<Plane> = None;
    for part in &layer.parts {
        let mut m = draw_shape(&part.shape, inp);
        if part.invert {
            m.data.par_iter_mut().for_each(|v| *v = 1.0 - *v);
        }
        acc = Some(match acc {
            None => m,
            Some(mut a) => {
                a.data.par_iter_mut().zip(m.data.par_iter()).for_each(|(a, &b)| {
                    *a = match part.mode {
                        Combine::Add => a.max(b),
                        Combine::Subtract => *a * (1.0 - b),
                        Combine::Intersect => *a * b,
                    }
                });
                a
            }
        });
    }
    let mut m = acc.unwrap_or_else(|| Plane::new(inp.w, inp.h, 0.0));
    if layer.opacity < 1.0 {
        m.data.par_iter_mut().for_each(|v| *v *= layer.opacity.max(0.0));
    }
    m
}

// ------------------------------------------------------------------ Oklab (for colour range)

pub fn oklab_from_linear(c: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;
    let (l, m, s) = (l.cbrt(), m.cbrt(), s.cbrt());
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

pub fn oklab_from_srgb(c: [f32; 3]) -> [f32; 3] {
    use crate::imgbuf::srgb_to_linear;
    oklab_from_linear([srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2])])
}

/// Display lightness (sRGB-encoded luminance) of a linear image.
pub fn display_lightness(img: &RgbF) -> Plane {
    let mut p = Plane::new(img.w, img.h, 0.0);
    p.data
        .par_iter_mut()
        .zip(img.data.par_chunks(3))
        .for_each(|(o, c)| *o = crate::imgbuf::linear_to_srgb(luma(c[0], c[1], c[2]).clamp(0.0, 1.0)));
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip_with_combine() {
        let parts = vec![
            MaskPart { shape: Shape::Subject, mode: Combine::Add, invert: false },
            MaskPart {
                shape: Shape::Radial { center: [0.3, 0.4], radii: [0.2, 0.1], rotation: 10.0, feather: 0.5 },
                mode: Combine::Subtract,
                invert: true,
            },
            MaskPart { shape: Shape::Luminance { lo: 0.2, hi: 0.8, softness: 0.1 }, mode: Combine::Intersect, invert: false },
        ];
        let v = parts_to_json(&parts);
        assert_eq!(v["type"], "combine");
        assert_eq!(parts_from_json(&v), parts);
    }

    #[test]
    fn radial_inside_is_one() {
        let lin = RgbF::new(100, 80);
        let l = Plane::new(100, 80, 0.5);
        let inp = MaskInputs { w: 100, h: 80, lightness: &l, linear: &lin, subject: None, sky: None };
        let m = draw_shape(&Shape::Radial { center: [0.5, 0.5], radii: [0.3, 0.3], rotation: 0.0, feather: 0.3 }, &inp);
        assert!(m.at(50, 40) > 0.99);
        assert!(m.at(2, 2) < 0.01);
        let g = draw_shape(&Shape::Linear { p0: [0.5, 0.0], p1: [0.5, 1.0] }, &inp);
        assert!(g.at(50, 0) > 0.95 && g.at(50, 79) < 0.05);
    }

    #[test]
    fn brush_paints_and_erases() {
        let lin = RgbF::new(200, 100);
        let l = Plane::new(200, 100, 0.5);
        let inp = MaskInputs { w: 200, h: 100, lightness: &l, linear: &lin, subject: None, sky: None };
        let paint = Stroke { points: vec![[0.1, 0.5], [0.9, 0.5]], radius: 100.0, hardness: 0.8, flow: 1.0, erase: false };
        let erase = Stroke { points: vec![[0.5, 0.5]], radius: 100.0, hardness: 0.8, flow: 1.0, erase: true };
        let m = draw_shape(&Shape::Brush { strokes: vec![paint.clone()] }, &inp);
        assert!(m.at(100, 50) > 0.99);
        let m2 = draw_shape(&Shape::Brush { strokes: vec![paint, erase] }, &inp);
        assert!(m2.at(100, 50) < 0.01 && m2.at(30, 50) > 0.99);
    }
}
