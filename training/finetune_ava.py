"""Fine-tune DINOv2 ViT-S/14 end to end on AVA (photographers' mean scores) as Stillscraft's
aesthetic model, for Smart cull without a profile. Several training variants compete on validation
photos (1 in 10 of AVA's training photos); the winner is checked once on AVA's test photos and
exported as OUT_DIR/aesthetic.onnx + aesthetic.json (input: the photo squashed to 224x224, as the app
does; output: one score).

    python -I finetune_ava.py AVA_DIR OUT_DIR [--variants N] [--hours H]
"""

import hashlib
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SIDE = 224
DEV = "cuda"


def squash(path):
    try:
        im = Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.BILINEAR)
        return np.asarray(im, np.uint8)
    except Exception:
        return None


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def pair_acc(pred, y, n=200_000, gap=0.5):
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(y), n), rng.integers(0, len(y), n)
    keep = np.abs(y[i] - y[j]) >= gap
    i, j = i[keep], j[keep]
    return float(((pred[i] > pred[j]) == (y[i] > y[j])).mean())


def load(ava):
    cache = ava / "sq224.npy"
    meta_p = ava / "sq224.json"
    if cache.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        X = np.load(cache, mmap_mode="r")
        if len(meta["keep"]) != len(X):  # photos that could not be read are left out
            X = np.ascontiguousarray(X[np.array(meta["keep"])])
        return X, np.array(meta["y"], np.float32), np.array(meta["split"])
    rows, seen = [], set()
    for l in open(ava / "scores.jsonl"):
        r = json.loads(l)
        if r["path"] not in seen:
            seen.add(r["path"])
            rows.append(r)
    print("squashing", len(rows), "photos", flush=True)
    # straight into a file on disk: 25 000 photos do not fit in memory twice
    X = np.lib.format.open_memmap(cache, mode="w+", dtype=np.uint8, shape=(len(rows), SIDE, SIDE, 3))
    ok = np.zeros(len(rows), bool)
    with Pool(6) as p:
        for i, im in enumerate(p.imap(squash, [r["path"] for r in rows], chunksize=32)):
            if im is not None:
                X[i] = im
                ok[i] = True
    X.flush()
    del X
    keep = [i for i in range(len(rows)) if ok[i]]
    hid = lambda p: int(hashlib.sha1(Path(p).stem.encode()).hexdigest(), 16)
    # the same split as the frozen-fingerprint model: AVA's validation is the test, 1 in 10 training photos validate
    split = ["test" if rows[i]["split"] != "train" else ("val" if hid(rows[i]["path"]) % 10 == 0 else "train") for i in keep]
    y = [rows[i]["score"] for i in keep]
    meta_p.write_text(json.dumps({"y": y, "split": split, "keep": keep}))
    return load(ava)


class Net(torch.nn.Module):
    def __init__(self, drop_path):
        super().__init__()
        self.body = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=SIDE, drop_path_rate=drop_path)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(self.body.num_features, 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer("y_mean", torch.tensor(0.0))
        self.register_buffer("y_std", torch.tensor(1.0))

    def forward(self, x):  # x already normalised (the app does it)
        return self.head(self.body(x)).squeeze(1) * self.y_std + self.y_mean


def batches(X, idx, bs, train, mean, std):
    for i in range(0, len(idx), bs):
        b = np.sort(idx[i : i + bs])
        x = torch.from_numpy(np.ascontiguousarray(X[b])).to(DEV, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
        if train:
            flip = torch.rand(len(b), device=DEV) < 0.5
            x[flip] = x[flip].flip(3)
        yield b, (x - mean) / std


def predict(net, X, idx, mean, std):
    net.eval()
    out = np.zeros(len(idx), np.float32)
    pos = {v: k for k, v in enumerate(idx)}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b, x in batches(X, np.array(idx), 128, False, mean, std):
            p = net(x).float().cpu().numpy()
            for j, v in zip(b, p):
                out[pos[j]] = v
    return out


def train(X, y, split, cfg, log):
    torch.manual_seed(cfg["seed"])
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    net = Net(cfg["drop_path"]).to(DEV)
    net.y_mean.fill_(float(y[tr].mean()))
    net.y_std.fill_(float(y[tr].std()))
    mean, std = net.mean, net.std
    # layer-wise learning rates: lower for the early blocks
    blocks = list(net.body.blocks)
    groups = [{"params": list(net.head.parameters()), "lr": cfg["lr_head"]}]
    n = len(blocks)
    for i, blk in enumerate(blocks):
        groups.append({"params": list(blk.parameters()), "lr": cfg["lr"] * cfg["decay"] ** (n - 1 - i)})
    rest = [p for name, p in net.body.named_parameters() if not name.startswith("blocks.")]
    groups.append({"params": rest, "lr": cfg["lr"] * cfg["decay"] ** n})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["wd"])
    steps = cfg["epochs"] * (len(tr) // cfg["bs"] + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    yt = torch.tensor((y - y[tr].mean()) / y[tr].std(), device=DEV)
    best, state = -1.0, None
    for ep in range(cfg["epochs"]):
        net.train()
        t0 = time.time()
        perm = np.random.default_rng(cfg["seed"] + ep).permutation(tr)
        for b, x in batches(X, perm, cfg["bs"], True, mean, std):
            with torch.autocast("cuda", dtype=torch.float16):
                p = net.head(net.body(x)).squeeze(1).float()
            t = yt[torch.from_numpy(b).to(DEV)]
            loss = torch.nn.functional.mse_loss(p, t)
            if cfg["rank"] > 0:  # pairs inside the batch: the better photo should score higher
                d = (p[:, None] - p[None, :])
                s = torch.sign(t[:, None] - t[None, :])
                m = (t[:, None] - t[None, :]).abs() > 0.3
                loss = loss + cfg["rank"] * (torch.nn.functional.softplus(-s * d)[m]).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        pv = predict(net, X, va, mean, std)
        sr = spearman(pv, y[va])
        log(f"  epoch {ep + 1}/{cfg['epochs']}: validation Spearman {sr:.3f}, pairs {pair_acc(pv, y[va]):.3f} ({time.time() - t0:.0f} s)")
        if sr > best:
            best, state = sr, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, best


def export(net, out, cfg, rep):
    net = net.float().cpu().eval()

    class Score(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x).view(1, 1)

    torch.onnx.export(Score(net), torch.randn(1, 3, SIDE, SIDE), out / "aesthetic.onnx", input_names=["image"], output_names=["score"], opset_version=17, dynamo=False)
    ver = "aesthetic-ava-" + hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    (out / "aesthetic.json").write_text(json.dumps({"name": "aesthetic", "timm_id": "vit_small_patch14_dinov2.lvd142m", "version": ver, "side": SIDE, "dim": 1, "mean": MEAN, "std": STD, "test": rep}, indent=1))


def main():
    ava, out = Path(sys.argv[1]), Path(sys.argv[2])
    variants = int(sys.argv[sys.argv.index("--variants") + 1]) if "--variants" in sys.argv else 5
    hours = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else 4.0
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    X, y, split = load(ava)
    log(f"{len(y)} photos: " + ", ".join(f"{k} {int((split == k).sum())}" for k in ("train", "val", "test")))
    rng = random.Random(7)
    base = {"lr": 3e-5, "lr_head": 1e-3, "decay": 0.75, "wd": 0.05, "epochs": 6, "bs": 48, "drop_path": 0.1, "rank": 0.0, "seed": 0}
    cfgs = [base, {**base, "rank": 0.5}]
    while len(cfgs) < variants:
        cfgs.append({**base, "lr": rng.choice([1.5e-5, 3e-5, 6e-5]), "decay": rng.choice([0.65, 0.75, 0.85]), "rank": rng.choice([0.0, 0.3, 1.0]), "drop_path": rng.choice([0.0, 0.1, 0.2]), "epochs": rng.choice([5, 6, 8]), "seed": len(cfgs)})
    t_start = time.time()
    results = []
    best = None
    for i, cfg in enumerate(cfgs):
        if time.time() - t_start > hours * 3600:
            break
        log(f"variant {i}: {cfg}")
        net, val = train(X, y, split, cfg, log)
        results.append({"cfg": cfg, "val_spearman": val})
        log(f"variant {i}: best validation Spearman {val:.3f}")
        if best is None or val > best[0]:
            best = (val, cfg)
            torch.save(net.state_dict(), out / "winner.pt")
        del net
        torch.cuda.empty_cache()
    val, cfg = best
    net = Net(cfg["drop_path"]).to(DEV)
    net.load_state_dict(torch.load(out / "winner.pt"))
    te = np.where(split == "test")[0]
    pt = predict(net, X, te, net.mean, net.std)
    rep = {"test_photos": int(len(te)), "spearman": round(spearman(pt, y[te]), 3), "better_photo_first": round(pair_acc(pt, y[te]), 3), "validation_spearman": round(val, 3), "cfg": cfg}
    log("winner on the test photos: " + json.dumps(rep))
    export(net, out, cfg, rep)
    (out / "report.json").write_text(json.dumps({"winner": rep, "variants": results}, indent=1))


if __name__ == "__main__":
    main()
