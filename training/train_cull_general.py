"""General culling model from AVA: how photographers rate a photo (DPChallenge votes), for when you
have not trained a profile yet.

    python -I train_cull_general.py AVA_DIR MODELS_DIR OUT_DIR

For each size with fingerprints in AVA_DIR/fp-<size>.jsonl: a small network from fingerprint + tone
summary to the photo's mean score, trained on AVA's train split, chosen on validation, and checked on
AVA's validation photos (Spearman rank correlation, and how often it puts the better of two photos first).
Writes OUT_DIR/cull-general-<size>.json (the format of src/editmodel.rs) and cull-report.json.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_edit_models import export, mlp  # noqa: E402


def hash_id(path):
    return int(hashlib.sha1(Path(path).stem.encode()).hexdigest(), 16)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def pair_acc(pred, y, n=200_000, gap=0.5):
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(y), n), rng.integers(0, len(y), n)
    keep = np.abs(y[i] - y[j]) >= gap
    i, j = i[keep], j[keep]
    return float(((pred[i] > pred[j]) == (y[i] > y[j])).mean())


if __name__ == "__main__":
    ava, models, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = {json.loads(l)["path"]: json.loads(l) for l in open(ava / "scores.jsonl")}
    report = {}
    for size, name in [("fast", "Fast"), ("balanced", "Balanced"), ("best", "Best")]:
        f = ava / f"fp-{size}.jsonl"
        if not f.exists():
            continue
        X, Y, S, P = [], [], [], []
        seen = set()
        for l in open(f):
            r = json.loads(l)
            m = meta.get(r["path"])
            if m and r["path"] not in seen:
                seen.add(r["path"])
                X.append(np.concatenate([r["fp"], r["tone"]]))
                Y.append(m["score"])
                S.append(m["split"])
                P.append(r["path"])
        # this copy's "test" files repeat its "validation" photos: validation becomes the final test,
        # and 1 in 10 training photos (by id) choose the network size
        S = ["test" if s != "train" else ("validation" if hash_id(p) % 10 == 0 else "train") for s, p in zip(S, P)]
        X, Y, S = np.array(X, np.float32), np.array(Y, np.float32), np.array(S)
        part = {k: S == k for k in ["train", "validation", "test"]}
        if part["test"].sum() < 100:
            continue
        mean, std = X[part["train"]].mean(0), X[part["train"]].std(0) + 1e-4
        ym, ys = Y[part["train"]].mean(), Y[part["train"]].std()
        t = lambda a: torch.tensor(a, device=dev)
        xs = {k: t((X[v] - mean) / std) for k, v in part.items()}
        yt = {k: t((Y[v] - ym) / ys) for k, v in part.items()}
        best = None
        for hidden, wd, drop in [(256, 1e-2, 0.3), (512, 5e-2, 0.5), (128, 1e-2, 0.2)]:
            torch.manual_seed(0)
            net = mlp(X.shape[1], hidden, 1, drop).to(dev)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=wd)
            bad, best_val, state = 0, -1.0, None
            for ep in range(200):
                net.train()
                perm = torch.randperm(len(xs["train"]), device=dev)
                for i in range(0, len(perm), 256):
                    b = perm[i : i + 256]
                    loss = torch.nn.functional.mse_loss(net(xs["train"][b]).squeeze(1), yt["train"][b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = spearman(net(xs["validation"]).squeeze(1).cpu().numpy(), Y[part["validation"]])
                if v > best_val + 1e-4:
                    best_val, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
                else:
                    bad += 1
                    if bad > 20:
                        break
            net.load_state_dict(state)
            if best is None or best_val > best[0]:
                best = (best_val, hidden, net)
        _, hidden, net = best
        net.eval()
        with torch.no_grad():
            pred = net(xs["test"]).squeeze(1).cpu().numpy()
        yte = Y[part["test"]]
        # the same check for the tone summary alone (brightness, contrast, clipping), as a baseline
        tone_only = X[:, -16:]
        tm, tsd = tone_only[part["train"]].mean(0), tone_only[part["train"]].std(0) + 1e-4
        w = np.linalg.lstsq(np.c_[(tone_only[part["train"]] - tm) / tsd, np.ones(part["train"].sum())], Y[part["train"]], rcond=None)[0]
        tpred = np.c_[(tone_only[part["test"]] - tm) / tsd, np.ones(part["test"].sum())] @ w
        rep = {
            "test_photos": int(part["test"].sum()),
            "spearman": round(spearman(pred, yte), 3),
            "better_photo_first": round(pair_acc(pred, yte), 3),
            "tone_only_spearman": round(spearman(tpred, yte), 3),
            "tone_only_better_photo_first": round(pair_acc(tpred, yte), 3),
            "hidden": hidden,
        }
        report[size] = rep
        print(size, rep, flush=True)
        man = json.loads((models / f"{size}.json").read_text())
        note = f"AVA photographers' scores: puts the better of two photos first {rep['better_photo_first'] * 100:.0f}% of the time"
        export(net.cpu(), mean, std, out / f"cull-general-{size}.json", name, man["version"], note=note)
        doc = json.loads((out / f"cull-general-{size}.json").read_text())
        doc["fingerprint_file"] = size
        (out / f"cull-general-{size}.json").write_text(json.dumps(doc))
    (out / "cull-report.json").write_text(json.dumps(report, indent=1))
