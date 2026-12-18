"""Read the five experts' develop settings from the FiveK Lightroom catalog and map them onto
Stillscraft's 10 main sliders.

    python -I fivek_experts.py fivek.lrcat experts.jsonl

The catalog keeps each expert's edit as a virtual copy in the collections A..E, and the starting
point (Lightroom 2, "Process 2010", everything zeroed, white balance as shot) in InputAsShotZeroed.
Process 2010 sliders do not match Stillscraft's one to one; the mapping below is approximate and
documented per slider. White balance is mapped exactly in the sense of colour science: the change
from the as-shot Kelvin to the expert's Kelvin becomes the red/blue gain ratio that Stillscraft's
temperature slider applies.
"""

import json
import math
import re
import sqlite3
import sys


def kv(text):
    return {k: v.strip('"') for k, v in re.findall(r"(\w+) = (\"[^\"]*\"|[-0-9.]+)", text or "")}


def num(d, k, default=0.0):
    try:
        v = float(d.get(k, default))
    except ValueError:
        return default
    return default if v <= -99999 else v


def cct_to_xy(t):
    """Planckian locus (Kim et al. cubic spline), 1667..25000 K."""
    t = max(1667.0, min(25000.0, t))
    if t <= 4000:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    return x, y


def ln_rb(t):
    """ln(R/B) of a blackbody of temperature t in linear sRGB."""
    x, y = cct_to_xy(t)
    X, Y, Z = x / y, 1.0, (1 - x - y) / y
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z
    return math.log(max(r, 1e-4) / max(b, 1e-4))


def temperature(k_expert, k_shot):
    # Lightroom: correcting for a warmer light (higher K) makes the photo warmer. The gain change
    # is ln_rb(shot) - ln_rb(expert); Stillscraft's temperature t applies ln(R/B) gain 0.56 * t / 100.
    d = ln_rb(k_shot) - ln_rb(k_expert)
    return max(-100.0, min(100.0, 100.0 * d / 0.56))


EXPOSURE_OFFSET = -0.6


def clamp(v, lo=-100.0, hi=100.0):
    return max(lo, min(hi, v))


def sliders(e, zero):
    k0, t0 = num(zero, "Temperature", 5500), num(zero, "Tint", 0)
    # Brightness is a midtone lift (~0.8 EV per 100). EXPOSURE_OFFSET calibrates Lightroom 2's zeroed
    # render (darker) against Stillscraft's neutral render: without it the experts' versions render
    # with a median luminance of 0.57 in Stillscraft instead of ~0.45.
    exposure = num(e, "Exposure") + 0.008 * num(e, "Brightness") + EXPOSURE_OFFSET
    contrast = 0.6 * num(e, "Contrast")  # Process 2010 contrast is a stronger S-curve
    highlights = -0.8 * num(e, "HighlightRecovery") + 0.5 * num(e, "ParametricHighlights")
    shadows = 0.8 * num(e, "FillLight") + 0.5 * num(e, "ParametricShadows")
    whites = 0.4 * num(e, "ParametricLights")
    blacks = -1.5 * num(e, "Shadows") + 0.4 * num(e, "ParametricDarks")  # LR2 "Blacks" was named Shadows
    temp = temperature(num(e, "Temperature", k0), k0) if e.get("WhiteBalance", "As Shot") != "As Shot" else 0.0
    tint = 0.8 * (num(e, "Tint", t0) - t0) if e.get("WhiteBalance", "As Shot") != "As Shot" else 0.0
    vibrance = num(e, "Vibrance") + 0.5 * num(e, "Saturation")
    clarity = num(e, "Clarity")
    return [
        round(clamp(exposure, -5, 5), 2),
        round(clamp(contrast)),
        round(clamp(highlights)),
        round(clamp(shadows)),
        round(clamp(whites)),
        round(clamp(blacks)),
        round(clamp(temp)),
        round(clamp(tint)),
        round(clamp(vibrance)),
        round(clamp(clarity)),
    ]


def main(cat, out):
    c = sqlite3.connect(f"file:{cat}?mode=ro", uri=True)
    q = """select f.baseName, col.name, d.text from Adobe_images i
           join AgLibraryFile f on f.id_local = i.rootFile
           join AgLibraryCollectionImage ci on ci.image = i.id_local
           join AgLibraryCollection col on col.id_local = ci.collection
           join Adobe_imageDevelopSettings d on d.image = i.id_local
           where col.name in ('A','B','C','D','E','InputAsShotZeroed') and length(d.text) > 0"""
    by = {}
    for name, col, text in c.execute(q):
        by.setdefault(name, {})[col] = kv(text)
    n = 0
    with open(out, "w") as f:
        for name, cols in sorted(by.items()):
            zero = cols.get("InputAsShotZeroed")
            if zero is None:
                continue
            for ex in "ABCDE":
                if ex in cols:
                    e = cols[ex]
                    extra = {k: num(e, k) for k in ["Temperature", "Tint", "Saturation", "Brightness", "Contrast", "Shadows"] if k in e}
                    f.write(json.dumps({"name": name, "expert": ex.lower(), "sliders": sliders(e, zero), "unknown": [], "extra": extra}) + "\n")
                    n += 1
    print(n, "expert edits for", len(by), "photos")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
