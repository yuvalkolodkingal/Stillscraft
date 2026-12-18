"""Open/closed eye classifier for Smart cull, from MichalMlodawski/closed-open-eyes (ODC-By).

    python -I train_eyes.py PARQUET_DIR OUT_DIR

The app crops a square of 0.5 x the distance between the eyes around each eye (from its face
landmarks), squashes it to 32x32 and asks the network; it answers the chance the eye is open.
Training crops the same way from the dataset's eye boxes, with heavy augmentation for real shoots:
coloured and dim light, blur, noise, low resolution. Writes OUT_DIR/eyes.onnx + eyes.json.
"""

import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

SIDE = 32
BASE = 48  # stored crop: 0.8 x eye distance, cropped again while training
MEAN = [0.5, 0.5, 0.5]
STD = [0.25, 0.25, 0.25]
DEV = "cuda"


def crops(files):
    X, Y, G = [], [], []
    for fi, f in enumerate(files):
        for r in pq.read_table(f).to_pylist():
            try:
                im = Image.open(io.BytesIO(r["Image_data"]["file"])).convert("RGB")
            except Exception:
                continue
            boxes = [r["Left_eye_react"], r["Right_eye_react"]]
            c = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b in boxes]
            d = ((c[0][0] - c[1][0]) ** 2 + (c[0][1] - c[1][1]) ** 2) ** 0.5
            if d < 10:
                continue
            for cx, cy in c:
                h = 0.4 * d
                X.append(np.asarray(im.crop((int(cx - h), int(cy - h), int(cx + h), int(cy + h))).resize((BASE, BASE), Image.BILINEAR), np.uint8))
                Y.append(1.0 if r["Label"] == "open_eyes" else 0.0)
                G.append(fi)
    return np.stack(X), np.array(Y, np.float32), np.array(G)


def augment(x):
    """x: N,3,BASE,BASE in 0..1 on the GPU -> N,3,SIDE,SIDE."""
    n = x.shape[0]
    # crop 0.5 x eye distance (x0.8..1.25), off centre by up to 0.08 x distance
    scale = torch.empty(n, device=DEV).uniform_(0.8, 1.25) * 0.5 / 0.8
    shift = torch.empty(n, 2, device=DEV).uniform_(-0.1, 0.1)
    theta = torch.zeros(n, 2, 3, device=DEV)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, :, 2] = shift
    flip = torch.rand(n, device=DEV) < 0.5
    theta[flip, 0, 0] *= -1
    grid = torch.nn.functional.affine_grid(theta, (n, 3, SIDE, SIDE), align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, align_corners=False, padding_mode="border")
    # low resolution: down to 8..20 px and back
    lowres = torch.rand(n, device=DEV) < 0.4
    if lowres.any():
        s = int(np.random.randint(8, 21))
        x[lowres] = torch.nn.functional.interpolate(torch.nn.functional.interpolate(x[lowres], size=(s, s), mode="area"), size=(SIDE, SIDE), mode="bilinear", align_corners=False)
    # light: exposure (gamma, gain), coloured casts (stage light), desaturation
    gain = torch.exp(torch.empty(n, 1, 1, 1, device=DEV).uniform_(-1.2, 0.5))
    gamma = torch.exp(torch.empty(n, 1, 1, 1, device=DEV).uniform_(-0.4, 0.4))
    cast = torch.exp(torch.empty(n, 3, 1, 1, device=DEV).uniform_(-0.6, 0.6))
    x = (x.clamp(1e-4, 1) ** gamma) * gain * cast
    grey = x.mean(1, keepdim=True)
    sat = torch.empty(n, 1, 1, 1, device=DEV).uniform_(0.0, 1.5)
    x = grey + (x - grey) * sat
    # blur and noise
    blur = torch.rand(n, device=DEV) < 0.3
    if blur.any():
        k = torch.tensor([1.0, 2.0, 1.0], device=DEV)
        k = (k[:, None] * k[None, :] / 16).expand(3, 1, 3, 3)
        x[blur] = torch.nn.functional.conv2d(torch.nn.functional.pad(x[blur], (1, 1, 1, 1), mode="replicate"), k, groups=3)
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=DEV).uniform_(0, 0.06)
    return x.clamp(0, 1)


def centre(x):
    """The crop the app makes (no augmentation)."""
    n = x.shape[0]
    theta = torch.zeros(n, 2, 3, device=DEV)
    theta[:, 0, 0] = 0.5 / 0.8
    theta[:, 1, 1] = 0.5 / 0.8
    grid = torch.nn.functional.affine_grid(theta, (n, 3, SIDE, SIDE), align_corners=False)
    return torch.nn.functional.grid_sample(x, grid, align_corners=False, padding_mode="border")


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return [torch.nn.Conv2d(i, o, 3, padding=1), torch.nn.BatchNorm2d(o), torch.nn.ReLU(), torch.nn.Conv2d(o, o, 3, padding=1), torch.nn.BatchNorm2d(o), torch.nn.ReLU(), torch.nn.MaxPool2d(2)]

        self.f = torch.nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Dropout(0.3), torch.nn.Linear(128, 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):  # normalised input
        return self.f(x).squeeze(1)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(src / "**/*.parquet"), recursive=True))
    X, Y, G = crops(files)
    print(len(Y), "eyes,", int(Y.sum()), "open", flush=True)
    # split by file (one file never on both sides)
    te = G % 10 == 0
    va = G % 10 == 1
    tr = ~(te | va)
    t = lambda a: torch.from_numpy(a).to(DEV).permute(0, 3, 1, 2).float().div(255)
    torch.manual_seed(0)
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    epochs = 25
    steps = epochs * (tr.sum() // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=int(steps))
    idx = np.where(tr)[0]
    yt = torch.from_numpy(Y).to(DEV)
    pos_weight = torch.tensor(float((Y[tr] == 0).sum() / max((Y[tr] == 1).sum(), 1)), device=DEV)  # as many open eyes as closed

    def acc(mask, aug):
        net.eval()
        ii = np.where(mask)[0]
        right = 0
        with torch.no_grad():
            for i in range(0, len(ii), 1024):
                b = ii[i : i + 1024]
                x = t(X[b])
                x = augment(x) if aug else centre(x)
                p = net((x - net.mean) / net.std)
                right += ((p > 0).float() == yt[b]).sum().item()
        return right / max(len(ii), 1)

    best, state = 0, None
    for ep in range(epochs):
        net.train()
        np.random.shuffle(idx)
        for i in range(0, len(idx), 256):
            b = idx[i : i + 256]
            x = augment(t(X[b]))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net((x - net.mean) / net.std), yt[b], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        v = (acc(va, False) + acc(va, True)) / 2
        print(f"epoch {ep + 1}: validation {acc(va, False):.3f} clean, {acc(va, True):.3f} in bad light", flush=True)
        if v > best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    rep = {"eyes": int(len(Y)), "test_clean": round(acc(te, False), 4), "test_bad_light": round(acc(te, True), 4)}
    print("test:", rep, flush=True)
    net = net.cpu().eval()

    class Prob(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return torch.sigmoid(self.m(x)).view(1, 1)

    torch.onnx.export(Prob(net), torch.randn(1, 3, SIDE, SIDE), out / "eyes.onnx", input_names=["image"], output_names=["open"], opset_version=17, dynamo=False)
    (out / "eyes.json").write_text(json.dumps({"name": "eyes", "version": "eyes-1", "side": SIDE, "dim": 1, "mean": MEAN, "std": STD, "test": rep}, indent=1))


if __name__ == "__main__":
    main()
