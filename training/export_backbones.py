"""Export the three fingerprint models (Fast, Balanced, Best) to ONNX for Stillscraft.

Each model takes a 1x3x224x224 float tensor, already normalised with ImageNet mean/std
(Stillscraft does the resize and normalisation in Rust), and returns one pooled feature
vector per image: the photo's fingerprint.

    .venv/bin/python -I scripts/export_backbones.py out_dir

Writes <size>.onnx and <size>.json (manifest the app reads) for fast, balanced and best.
"""

import json
import sys
from pathlib import Path

import timm
import torch

SIZES = {
    # name: (timm id, licence of the weights' code release, note)
    "fast": "mobilenetv4_conv_small.e2400_r224_in1k",
    "balanced": "mobilenetv4_conv_medium.e500_r224_in1k",
    "best": "vit_small_patch14_dinov2.lvd142m",
}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class Pooled(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.forward_features(x)
        f = self.m.forward_head(f, pre_logits=True)
        return torch.nn.functional.normalize(f, dim=-1)


def export(name: str, timm_id: str, out: Path, weights: Path | None = None):
    kw = {"img_size": 224} if "dinov2" in timm_id else {}
    m = timm.create_model(timm_id, pretrained=weights is None, num_classes=0, **kw)
    if weights is not None:
        sd = torch.load(weights, map_location="cpu")
        m.load_state_dict(sd, strict=False)
    m.eval()
    net = Pooled(m)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        dim = net(x).shape[-1]
    path = out / f"{name}.onnx"
    torch.onnx.export(net, x, path, input_names=["image"], output_names=["fingerprint"], opset_version=17, dynamo=False)
    manifest = {
        "name": name,
        "timm_id": timm_id,
        "version": f"{timm_id}#{'base' if weights is None else weights.stem}",
        "side": 224,
        "dim": int(dim),
        "mean": MEAN,
        "std": STD,
    }
    (out / f"{name}.json").write_text(json.dumps(manifest, indent=1))
    print(name, timm_id, "dim", dim, path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2:] or list(SIZES)
    for n in only:
        export(n, SIZES[n], out)
