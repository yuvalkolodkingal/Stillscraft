"""Train the edit guesser and the edit rater from `stillscraft --dataset` output.

    python -I train_edit_models.py DATASET.jsonl MODELS_DIR OUT_DIR

Writes OUT_DIR/edit-guesser.json and OUT_DIR/edit-rater.json in the format Stillscraft reads
(src/editmodel.rs), plus report.json with the held-out results.

* Guesser: fingerprint + tone summary of the neutral render (+ which expert, one-hot) -> the 10
  sliders. Loss counts each slider in "small steps" (0.25 EV, 8 temperature/tint, 10 the rest).
* Rater: fingerprint + description of a rendered version -> score. Trained so each expert's own
  version scores above shifted versions of it (pairwise), harder the further they are shifted.

DATASET may be several files separated by commas. Photos are split 80/10/10 by name (PPR10K: by session); nothing from the test photos is seen in training.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

STEP = np.array([0.25 * 20, 10, 10, 10, 10, 10, 8, 8, 10, 10], dtype=np.float32)
KNOBS = ["Exposure", "Contrast", "Highlights", "Shadows", "Whites", "Blacks", "Temperature", "Tint", "Vibrance", "Clarity"]


def group(name):
    # PPR10K photos of one session share a number (ppr-1001_3): keep a session on one side of the split
    return name.rsplit("_", 1)[0] if name.startswith("ppr-") else name


def split(name):
    h = int(hashlib.sha1(group(name).encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def scaled(s):
    s = np.array(s, dtype=np.float32)
    s[0] *= 20
    return s


def load(paths):
    photos = [json.loads(l) for path in str(paths).split(",") for l in open(path) if l.strip()]
    styles = sorted({e["expert"] for p in photos for e in p["experts"]})
    return photos, styles


def mlp(i, hidden, o, drop=0.2):
    return torch.nn.Sequential(torch.nn.Linear(i, hidden), torch.nn.ReLU(), torch.nn.Dropout(drop), torch.nn.Linear(hidden, o))


def export(net, mean, std, path, fingerprint, version, styles=(), default_style=0, note=""):
    layers = []
    for m in net:
        if isinstance(m, torch.nn.Linear):
            layers.append({"w": m.weight.detach().cpu().numpy().round(6).tolist(), "b": m.bias.detach().cpu().numpy().round(6).tolist()})
    doc = {
        "fingerprint": fingerprint,
        "fingerprint_version": version,
        "fingerprint_file": "edit-fingerprint",
        "norm": {"mean": mean.tolist(), "std": std.tolist()},
        "layers": layers,
        "styles": list(styles),
        "default_style": default_style,
        "note": note,
    }
    Path(path).write_text(json.dumps(doc))


def train_guesser(photos, styles, dev):
    rows = {"train": [], "val": [], "test": []}
    for p in photos:
        base = np.concatenate([p["fp"], p["tone"]]).astype(np.float32)
        for e in p["experts"]:
            oh = np.zeros(len(styles), np.float32)
            oh[styles.index(e["expert"])] = 1
            rows[split(p["name"])].append((base, oh, scaled(e["sliders"])))
    X = {k: np.stack([r[0] for r in v]) for k, v in rows.items() if v}
    O = {k: np.stack([r[1] for r in v]) for k, v in rows.items() if v}
    Y = {k: np.stack([r[2] for r in v]) for k, v in rows.items() if v}
    mean, std = X["train"].mean(0), X["train"].std(0) + 1e-4
    t = lambda a: torch.tensor(a, device=dev)
    xin = {k: t(np.concatenate([(X[k] - mean) / std, O[k]], 1)) for k in X}
    yt = {k: t(Y[k] / STEP) for k in Y}
    best = None
    for hidden, wd in [(256, 1e-3), (512, 1e-2), (128, 1e-3)]:
        torch.manual_seed(0)
        net = mlp(xin["train"].shape[1], hidden, 10).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=wd)
        bad, best_val, state = 0, 1e9, None
        for ep in range(400):
            net.train()
            perm = torch.randperm(len(xin["train"]), device=dev)
            for i in range(0, len(perm), 128):
                b = perm[i : i + 128]
                loss = torch.nn.functional.huber_loss(net(xin["train"][b]), yt["train"][b], delta=2.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = torch.nn.functional.huber_loss(net(xin["val"]), yt["val"], delta=2.0).item()
            if v < best_val - 1e-4:
                best_val, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad > 30:
                    break
        net.load_state_dict(state)
        if best is None or best_val < best[0]:
            best = (best_val, hidden, wd, net)
    _, hidden, wd, net = best
    net.eval()
    with torch.no_grad():
        pred = net(xin["test"]).cpu().numpy() * STEP
    err = np.abs(pred - Y["test"]) / STEP
    within = float((err <= 1).mean())
    avg = Y["train"].mean(0)
    base_within = float((np.abs(avg - Y["test"]) / STEP <= 1).mean())
    mae = (np.abs(pred - Y["test"]).mean(0) / np.array([20] + [1] * 9)).round(2).tolist()
    base_mae = (np.abs(avg - Y["test"]).mean(0) / np.array([20] + [1] * 9)).round(2).tolist()
    rep = {"held_out_versions": int(len(Y["test"])), "within_small_step": within, "average_edit_within": base_within, "mae": dict(zip(KNOBS, mae)), "average_edit_mae": dict(zip(KNOBS, base_mae)), "hidden": hidden, "weight_decay": wd}
    return net, mean, std, rep


def train_rater(photos, dev):
    def pairs(part):
        P, N, W = [], [], []
        for p in photos:
            if split(p["name"]) != part:
                continue
            fp = np.array(p["fp"], np.float32)
            exp = {e["expert"]: np.concatenate([fp, e["feats"]]) for e in p["experts"]}
            for n in p["negs"]:
                if n["expert"] in exp:
                    P.append(exp[n["expert"]])
                    N.append(np.concatenate([fp, n["feats"]]))
                    W.append(min(n["dist"], 4.0))
            # the neutral render is a weak version of every expert edit
            for e in exp.values():
                P.append(e)
                N.append(np.concatenate([fp, p["neutral"]]))
                W.append(2.0)
        return np.stack(P).astype(np.float32), np.stack(N).astype(np.float32), np.array(W, np.float32)

    Ptr, Ntr, Wtr = pairs("train")
    Pva, Nva, Wva = pairs("val")
    Pte, Nte, _ = pairs("test")
    allx = np.concatenate([Ptr, Ntr])
    mean, std = allx.mean(0), allx.std(0) + 1e-4
    t = lambda a: torch.tensor((a - mean) / std, device=dev)
    ptr, ntr, wtr = t(Ptr), t(Ntr), torch.tensor(Wtr, device=dev)
    pva, nva = t(Pva), t(Nva)
    torch.manual_seed(0)
    net = mlp(ptr.shape[1], 256, 1, 0.1).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    bad, best_val, state = 0, -1, None
    for ep in range(300):
        net.train()
        perm = torch.randperm(len(ptr), device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i : i + 512]
            margin = net(ptr[b]).squeeze(1) - net(ntr[b]).squeeze(1)
            loss = (torch.nn.functional.softplus(0.5 * wtr[b] - margin)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(pva).squeeze(1) > net(nva).squeeze(1)).float().mean().item()
        if acc > best_val + 1e-4:
            best_val, bad, state = acc, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad > 25:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        acc = (net(t(Pte)).squeeze(1) > net(t(Nte)).squeeze(1)).float().mean().item()
    return net, mean, std, {"held_out_pairs": int(len(Pte)), "prefers_expert_version": acc}


if __name__ == "__main__":
    data, models, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    photos, styles = load(data)
    man = json.loads((models / "best.json").read_text())
    print(len(photos), "photos,", styles)
    g, gm, gs, grep = train_guesser(photos, styles, dev)
    default = styles.index("c") if "c" in styles else 0
    note = f"within a small step on {grep['within_small_step'] * 10:.0f} of 10 sliders (average edit: {grep['average_edit_within'] * 10:.0f})"
    # the network predicts small steps: fold the step sizes into its last layer so it outputs sliders
    with torch.no_grad():
        last = [m for m in g if isinstance(m, torch.nn.Linear)][-1]
        last.weight.mul_(torch.tensor(STEP, device=last.weight.device)[:, None])
        last.bias.mul_(torch.tensor(STEP, device=last.bias.device))
    export(g.cpu(), gm, gs, out / "edit-guesser.json", "Best", man["version"], styles, default, note)
    r, rm, rs, rrep = train_rater(photos, dev)
    export(r.cpu(), rm, rs, out / "edit-rater.json", "Best", man["version"], note=f"prefers the expert's version in {rrep['prefers_expert_version'] * 100:.0f}% of held-out pairs")
    report = {"photos": len(photos), "styles": styles, "guesser": grep, "rater": rrep}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
