"""Step 3: tune DINOv2 on your picks, then teach Balanced and Fast to copy it (distillation).

    python -I distill.py FLAGS.jsonl PHOTOS_DIR OUT_DIR

1. Fine-tunes the last 2 blocks of DINOv2 ViT-S/14 on all your picks and rejects (the 5-fold
   check in finetune_cull.py showed this beats the frozen model) -> OUT_DIR/best.onnx
2. Trains MobileNetV4-Conv-Medium and -Small to give the same fingerprint as the tuned DINOv2 on
   your own photos (no labels needed) -> OUT_DIR/balanced.onnx, OUT_DIR/fast.onnx
Each with its .json manifest. Reports how closely each student copies the teacher on held-out photos.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from finetune_cull import MEAN, STD, finetune, load_flags, tensor  # noqa: E402

dev = "cuda"


class Pooled(torch.nn.Module):
    def __init__(self, m, proj=None):
        super().__init__()
        self.m = m
        self.proj = proj

    def forward(self, x):
        f = self.m(x)
        if self.proj is not None:
            f = self.proj(f)
        return torch.nn.functional.normalize(f, dim=-1)


def export(net, out, name, timm_id, version, dim):
    net = net.float().cpu().eval()
    torch.onnx.export(net, torch.randn(1, 3, 224, 224), out / f"{name}.onnx", input_names=["image"], output_names=["fingerprint"], opset_version=17, dynamo=False)
    (out / f"{name}.json").write_text(json.dumps({"name": name, "timm_id": timm_id, "version": version, "side": 224, "dim": dim, "mean": MEAN, "std": STD}, indent=1))


def photos(root: Path):
    exts = {".jpg", ".jpeg"}
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts and not any(part.startswith(".") for part in p.relative_to(root).parts))


def load_small(p):
    im = Image.open(p)
    im.draft("RGB", (448, 448))
    return im.convert("RGB").copy()


if __name__ == "__main__":
    flags, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    data = load_flags(flags)
    imgs = [load_small(p) for p, _ in data]
    ys = [y for _, y in data]
    idx = list(range(len(data)))
    version = "vit_small_patch14_dinov2.lvd142m#tuned-on-your-flags"
    if (out / "teacher.pt").exists():
        teacher = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224)
        teacher.load_state_dict(torch.load(out / "teacher.pt", map_location="cpu"))
    else:
        teacher, _ = finetune(imgs, ys, idx, idx[:1], dev)
        torch.save(teacher.state_dict(), out / "teacher.pt")
        export(Pooled(teacher), out, "best", "vit_small_patch14_dinov2.lvd142m", version, 384)
    teacher = teacher.to(dev).eval()

    files = photos(root)
    print(len(files), "photos for distillation", flush=True)
    pool = [load_small(p) for p in files]
    held = [i for i, p in enumerate(files) if int(hashlib.sha1(str(p).encode()).hexdigest(), 16) % 10 == 0]
    train = [i for i in range(len(files)) if i not in set(held)]
    report = {}
    for name, timm_id in [("balanced", "mobilenetv4_conv_medium.e500_r224_in1k"), ("fast", "mobilenetv4_conv_small.e2400_r224_in1k")]:
        torch.manual_seed(0)
        np.random.seed(0)
        body = timm.create_model(timm_id, pretrained=True, num_classes=0).to(dev)
        with torch.no_grad():
            width = body(torch.zeros(1, 3, 224, 224, device=dev)).shape[-1]
        proj = torch.nn.Linear(width, 384).to(dev)
        opt = torch.optim.AdamW([{"params": body.parameters(), "lr": 3e-4}, {"params": proj.parameters(), "lr": 1e-3}], weight_decay=0.01)
        epochs = 30
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        scaler = torch.amp.GradScaler()
        for ep in range(epochs):
            body.train()
            order = np.random.permutation(train)
            for i in range(0, len(order), 32):
                b = order[i : i + 32]
                x = torch.stack([tensor(pool[j], True) for j in b]).to(dev)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
                    t = torch.nn.functional.normalize(teacher(x).float(), dim=-1)
                with torch.autocast(dev, dtype=torch.float16):
                    s = torch.nn.functional.normalize(proj(body(x)).float(), dim=-1)
                    loss = (1 - (s * t).sum(-1)).mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()
        body.eval()
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
            cs = []
            for i in range(0, len(held), 32):
                x = torch.stack([tensor(pool[j], False) for j in held[i : i + 32]]).to(dev)
                t = torch.nn.functional.normalize(teacher(x).float(), dim=-1)
                s = torch.nn.functional.normalize(proj(body(x)).float(), dim=-1)
                cs.append((s * t).sum(-1).cpu())
        cos = float(torch.cat(cs).mean())
        report[name] = {"held_out_photos": len(held), "agreement_with_best (cosine)": round(cos, 3)}
        print(name, report[name], flush=True)
        export(Pooled(body, proj), out, name, timm_id, f"{timm_id}#distilled-from-{version}", 384)
    (out / "distill-report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
