"""PPR10K retouchers' Lightroom settings (config.xmp, Process 2012) -> experts.jsonl for `stillscraft --dataset`.

    python -I ppr10k_experts.py DATA_DIR OUT.jsonl

DATA_DIR is the MMArt-PPR10k download (global/<name>/{before.jpg,processed.jpg,config.xmp}).
before.jpg is the photo with Lightroom's defaults; the XMP values are the retoucher's changes to it.
The as-shot white balance is not in the XMP (only the retoucher's absolute Kelvin), so temperature
and tint are listed as unknown and `--dataset` matches them to the colour of processed.jpg.
"""

import json
import re
import sys
from pathlib import Path

ATTR = re.compile(r'crs:(\w+)="([^"]*)"')
ELEM = re.compile(r"<crs:(\w+)>([^<]*)</crs:\1>")


def num(v):
    try:
        return float(v.replace("+", ""))
    except ValueError:
        return None


def sliders(c):
    g = lambda k: c.get(k) or 0.0
    s = [
        g("Exposure2012"),
        g("Contrast2012"),
        g("Highlights2012") + 0.5 * g("ParametricHighlights"),
        g("Shadows2012") + 0.5 * g("ParametricShadows"),
        g("Whites2012") + 0.4 * g("ParametricLights"),
        g("Blacks2012") + 0.4 * g("ParametricDarks"),
        0.0,
        0.0,
        g("Vibrance") + 0.5 * g("Saturation"),
        g("Clarity2012"),
    ]
    lim = [5, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    return [max(-l, min(l, v)) for v, l in zip(s, lim)]


if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    n = skipped = 0
    with open(out, "w") as f:
        for d in sorted((root / "global").iterdir()):
            x, b, p = d / "config.xmp", d / "before.jpg", d / "processed.jpg"
            if not (x.exists() and b.exists() and p.exists()):
                skipped += 1
                continue
            text = x.read_text(errors="replace")
            c = {k: num(v) for k, v in ATTR.findall(text) + ELEM.findall(text)}
            if c.get("Exposure2012") is None and c.get("Contrast2012") is None:
                skipped += 1  # not Process 2012
                continue
            rel = lambda q: str(q.relative_to(root))
            f.write(json.dumps({"name": "ppr-" + d.name, "expert": "ppr10k", "sliders": sliders(c), "unknown": ["Temperature", "Tint"], "file": rel(b), "target": rel(p)}) + "\n")
            n += 1
    print(n, "edits written,", skipped, "folders skipped (incomplete or not Process 2012)")
