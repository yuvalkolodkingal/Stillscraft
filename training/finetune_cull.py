"""Step 3 experiment: does fine-tuning DINOv2 on your own picks and rejects beat the frozen model?

    python -I finetune_cull.py FLAGS.jsonl OUT_DIR

Compares, with 5-fold cross-validation over shoots' photos (same folds for both):
  frozen:    DINOv2 ViT-S/14 fingerprints + a logistic layer (what the app does today)
  finetuned: the last 2 transformer blocks trained together with the layer (GPU, mixed precision)
and reports the mean held-out AUC of each. When fine-tuning wins clearly, it exports the tuned
model as OUT_DIR/best.onnx (+ best.json) so it can be installed as the Best size.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageOps

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
RAW = {".cr3", ".cr2", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2"}


def preview_for(p: Path):
    if p.suffix.lower() in RAW:
        for ext in ["JPG", "jpg", "jpeg", "JPEG"]:
            q = p.with_suffix("." + ext)
            if q.exists():
                return q
        return None
    return p


def load_flags(path):
    latest = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        old = latest.get(r["photo"])
        if old and old.get("source") == "user" and r.get("source") != "user":
            continue
        latest[r["photo"]] = r
    out = []
    for r in latest.values():
        if r["flag"] in ("pick", "reject") or r["rating"] >= 4:
            q = preview_for(Path(r["photo"]))
            if q is not None and q.exists():
                out.append((q, 1 if (r["flag"] == "pick" or (r["flag"] == "none" and r["rating"] >= 4)) else 0))
    return out


def tensor(img, train):
    img = ImageOps.exif_transpose(img).convert("RGB")
    if train:
        w, h = img.size
        s = np.random.uniform(0.85, 1.0)
        cw, ch = int(w * s), int(h * s)
        x, y = np.random.randint(0, w - cw + 1), np.random.randint(0, h - ch + 1)
        img = img.crop((x, y, x + cw, y + ch))
        if np.random.rand() < 0.5:
            img = ImageOps.mirror(img)
    img = img.resize((224, 224), Image.BILINEAR)
    a = (np.asarray(img, np.float32) / 255 - MEAN) / STD
    return torch.tensor(a.transpose(2, 0, 1), dtype=torch.float32)


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def fold_of(p):
    return int(hashlib.sha1(str(p).encode()).hexdigest(), 16) % 5


def model(dev):
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    return m.to(dev)


def embed_all(m, imgs, dev):
    m.eval()
    out = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
        for i in range(0, len(imgs), 32):
            x = torch.stack([tensor(im, False) for im in imgs[i : i + 32]]).to(dev)
            out.append(torch.nn.functional.normalize(m(x).float(), dim=-1).cpu())
    return torch.cat(out)


def logistic(xtr, ytr, xte, wd=1e-2):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-4
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    w = torch.zeros(xtr.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)
    yt = torch.tensor(ytr, dtype=torch.float32)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xtr @ w + b, yt) + wd * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (xte @ w + b).detach().numpy()


def finetune(imgs, ys, tr, te, dev, epochs=12):
    torch.manual_seed(0)
    np.random.seed(0)
    m = model(dev)
    for p in m.parameters():
        p.requires_grad = False
    for blk in m.blocks[-2:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in m.norm.parameters():
        p.requires_grad = True
    head = torch.nn.Linear(m.num_features, 1).to(dev)
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if p.requires_grad], "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    scaler = torch.amp.GradScaler()
    pos = sum(ys[i] for i in tr)
    pw = torch.tensor([(len(tr) - pos) / max(pos, 1)], device=dev)
    for ep in range(epochs):
        m.train()
        order = np.random.permutation(tr)
        for i in range(0, len(order), 16):
            b = order[i : i + 16]
            x = torch.stack([tensor(imgs[j], True) for j in b]).to(dev)
            y = torch.tensor([ys[j] for j in b], dtype=torch.float32, device=dev)
            with torch.autocast(dev, dtype=torch.float16):
                logit = head(torch.nn.functional.normalize(m(x), dim=-1) * 10).squeeze(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    m.eval()
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
        s = []
        for i in range(0, len(te), 32):
            x = torch.stack([tensor(imgs[j], False) for j in te[i : i + 32]]).to(dev)
            s.append(head(torch.nn.functional.normalize(m(x), dim=-1) * 10).float().squeeze(1).cpu())
    return m, torch.cat(s).numpy()


if __name__ == "__main__":
    flags, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_flags(flags)
    print(len(data), "flagged photos with a readable preview,", sum(y for _, y in data), "picks")
    imgs = []
    for p, _ in data:
        im = Image.open(p)
        im.draft("RGB", (448, 448))
        imgs.append(im.convert("RGB").copy())
    ys = [y for _, y in data]
    folds = [fold_of(p) for p, _ in data]
    base = model(dev)
    emb = embed_all(base, imgs, dev)
    del base
    res = {"frozen": [], "finetuned": []}
    for f in range(5):
        tr = [i for i in range(len(data)) if folds[i] != f]
        te = [i for i in range(len(data)) if folds[i] == f]
        yte = [ys[i] for i in te]
        s_frozen = logistic(emb[tr], [ys[i] for i in tr], emb[te])
        _, s_ft = finetune(imgs, ys, tr, te, dev)
        res["frozen"].append(auc(s_frozen, yte))
        res["finetuned"].append(auc(s_ft, yte))
        print(f"fold {f}: frozen AUC {res['frozen'][-1]:.3f}, fine-tuned {res['finetuned'][-1]:.3f}", flush=True)
    rep = {k: {"mean_auc": float(np.mean(v)), "folds": v} for k, v in res.items()}
    rep["photos"] = len(data)
    gain = rep["finetuned"]["mean_auc"] - rep["frozen"]["mean_auc"]
    rep["verdict"] = "fine-tuning helps" if gain > 0.03 else "fine-tuning does not help enough yet (keep the frozen model)"
    if gain > 0.03:
        all_idx = list(range(len(data)))
        m, _ = finetune(imgs, ys, all_idx, all_idx[:1], dev)
        m = m.float().cpu().eval()

        class Pooled(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return torch.nn.functional.normalize(self.m(x), dim=-1)

        torch.onnx.export(Pooled(m), torch.randn(1, 3, 224, 224), out / "best.onnx", input_names=["image"], output_names=["fingerprint"], opset_version=17, dynamo=False)
        (out / "best.json").write_text(json.dumps({"name": "best", "timm_id": "vit_small_patch14_dinov2.lvd142m", "version": "vit_small_patch14_dinov2.lvd142m#finetuned-on-your-flags", "side": 224, "dim": m.num_features, "mean": MEAN, "std": STD}, indent=1))
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
