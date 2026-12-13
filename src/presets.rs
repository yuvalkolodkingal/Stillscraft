//! Develop presets: a few built in, plus your own saved from the Develop view. A preset holds the
//! look (tone, colour, effects) and never the crop, rotation or masks of the photo it came from.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::edits::Edits;

#[derive(Clone)]
pub struct Preset {
    pub name: String,
    pub edits: Edits,
    pub builtin: bool,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    name: String,
    stack: Vec<Value>,
}

fn path() -> std::path::PathBuf {
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("presets.json")
}

fn look_only(mut e: Edits) -> Edits {
    let d = Edits::default();
    e.turns = d.turns;
    e.angle = d.angle;
    e.crop = d.crop;
    e.masks.clear();
    e
}

/// Apply a preset's look to a photo. Sliders the preset leaves at zero keep the photo's own value
/// (so exposure and white balance from an auto edit survive); curve, colour mixer, grading, B&W and
/// grain come from the preset. Crop, rotation and masks are never touched.
pub fn apply(preset: &Edits, current: &Edits) -> Edits {
    let mut e = current.clone();
    let d = Edits::default();
    macro_rules! take {
        ($($f:ident),*) => { $( if preset.$f != d.$f { e.$f = preset.$f; } )* };
    }
    take!(exposure, temperature, tint, contrast, highlights, shadows, whites, blacks, clarity, texture, vibrance, saturation, sharpen, vignette, dehaze, nr_luma, nr_chroma);
    e.curve = preset.curve.clone();
    e.hsl = preset.hsl;
    e.grade = preset.grade;
    e.mono = preset.mono;
    e.grain = preset.grain;
    e.grain_size = preset.grain_size;
    e
}

pub fn builtin() -> Vec<Preset> {
    let s_curve = vec![[0.0, 0.0], [0.25, 0.2], [0.75, 0.82], [1.0, 1.0]];
    let mut list: Vec<(&str, Edits)> = vec![
        ("Natural", Edits { contrast: 8.0, clarity: 8.0, vibrance: 15.0, ..Default::default() }),
        ("Vivid", Edits { contrast: 18.0, clarity: 12.0, vibrance: 35.0, saturation: 8.0, dehaze: 8.0, ..Default::default() }),
        (
            "Matte film",
            Edits {
                curve: vec![[0.0, 0.08], [0.25, 0.25], [0.75, 0.78], [1.0, 0.95]],
                saturation: -10.0,
                grain: 25.0,
                grade: [210.0, 12.0, 40.0, 10.0, 0.0],
                ..Default::default()
            },
        ),
        ("Warm sunset", Edits { temperature: 18.0, vibrance: 20.0, grade: [260.0, 10.0, 35.0, 25.0, 0.0], ..Default::default() }),
        ("Cool blue", Edits { temperature: -15.0, vibrance: 10.0, grade: [210.0, 20.0, 40.0, 0.0, 0.0], ..Default::default() }),
        ("B&W contrast", Edits { mono: true, contrast: 30.0, clarity: 15.0, curve: s_curve.clone(), ..Default::default() }),
        ("B&W soft", Edits { mono: true, contrast: -10.0, grain: 20.0, ..Default::default() }),
        (
            "Night sky",
            Edits { temperature: -10.0, dehaze: 25.0, clarity: 20.0, contrast: 15.0, blacks: -15.0, nr_luma: 30.0, nr_chroma: 60.0, ..Default::default() },
        ),
        ("Portrait soft", Edits { texture: -20.0, clarity: -10.0, vibrance: 10.0, ..Default::default() }),
    ];
    // portrait: brighter, slightly less saturated skin tones
    list[8].1.hsl[1] = [0.0, -5.0, 10.0];
    list.into_iter().map(|(n, e)| Preset { name: n.to_string(), edits: e, builtin: true }).collect()
}

pub fn load_user() -> Vec<Preset> {
    let Ok(bytes) = std::fs::read(path()) else { return Vec::new() };
    let stored: Vec<Stored> = serde_json::from_slice(&bytes).unwrap_or_default();
    stored.into_iter().map(|s| Preset { name: s.name, edits: Edits::from_stack(&s.stack).0, builtin: false }).collect()
}

fn save_user(list: &[Preset]) -> anyhow::Result<()> {
    let stored: Vec<Stored> = list.iter().filter(|p| !p.builtin).map(|p| Stored { name: p.name.clone(), stack: p.edits.to_stack(&[]) }).collect();
    let p = path();
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(p, serde_json::to_vec_pretty(&stored)?)?;
    Ok(())
}

/// Save the look of `edits` under `name` (replacing a preset of the same name).
pub fn save(name: &str, edits: &Edits) -> anyhow::Result<()> {
    let mut list = load_user();
    list.retain(|p| p.name != name);
    list.push(Preset { name: name.to_string(), edits: look_only(edits.clone()), builtin: false });
    save_user(&list)
}

pub fn delete(name: &str) -> anyhow::Result<()> {
    let mut list = load_user();
    list.retain(|p| p.name != name);
    save_user(&list)
}

pub fn all() -> Vec<Preset> {
    let mut v = builtin();
    v.extend(load_user());
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_keeps_the_photos_crop() {
        let p = &builtin()[0].edits;
        let cur = Edits { exposure: 1.0, crop: Some([0.1, 0.1, 0.5, 0.5]), turns: 1, ..Default::default() };
        let out = apply(p, &cur);
        assert_eq!(out.crop, cur.crop);
        assert_eq!(out.turns, 1);
        assert_eq!(out.vibrance, 15.0);
        assert_eq!(out.exposure, 1.0, "exposure the preset does not set is kept");
    }
}
