"""Evolve Stillscraft's Pro edit: a population of versions (guesser, white balance network, rater and
search settings) is trained, each one edits the validation photos in Stillscraft itself, and its edits
are compared with the professionals' (mean ΔE of the rendered photo, plus the colour cast). Versions
fight in tournaments; winners are crossed and mutated into the next generation; the best few always
survive. Test photos are never used here (only for the final report).

    python -I evolve.py DATASETS OUT_DIR [--hours H] [--pop N]

DATASETS: comma-separated `stillscraft --dataset` files (with colour statistics).
OUT_DIR/log.jsonl has every version tried, OUT_DIR/best/ the best set of networks so far.
"""

import copy
import hashlib
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
BIN = ROOT / "bin" / "stillscraft-serve"
MODELS = Path.home() / ".local/share/stillscraft/models"
STEP = np.array([5, 10, 10, 10, 10, 10, 8, 8, 10, 10], dtype=np.float32)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

sys.path.insert(0, str(HERE))
from train_edit_models import split  # noqa: E402  same split as before: the test photos stay unseen

# ------------------------------------------------------------------ genome

CHOICES = {
    "g_inputs": [["fp", "tone"], ["fp", "tone", "neutral"], ["fp", "tone", "colour"], ["fp", "tone", "neutral", "colour"], ["tone", "neutral", "colour"]],
    "g_hidden": [128, 256, 512, 1024],
    "g_depth": [1, 2, 3],
    "wb_on": [False, True],
    "wb_inputs": [["colour"], ["tone", "neutral", "colour"], ["fp", "tone", "neutral", "colour"], ["fp", "colour"]],
    "wb_hidden": [64, 128, 256, 512],
    "wb_depth": [1, 2, 3],
    "r_inputs": [["fp", "cand"], ["fp", "cand", "cand_colour"], ["fp", "colour", "cand", "cand_colour"], ["fp", "tone", "neutral", "colour", "cand", "cand_colour"]],
    "r_hidden": [128, 256, 512],
    "r_depth": [1, 2],
    "budget": [64, 96, 128, 192],
    "search_on": [True, False],
}
RANGES = {  # (low, high, log scale)
    "g_drop": (0.0, 0.5, False),
    "g_lr": (2e-4, 3e-3, True),
    "g_wd": (1e-4, 1e-1, True),
    "g_delta": (0.5, 4.0, True),
    "g_wb_weight": (0.5, 3.0, True),
    "wb_drop": (0.0, 0.5, False),
    "wb_lr": (2e-4, 3e-3, True),
    "wb_wd": (1e-4, 1e-1, True),
    "wb_delta": (0.5, 4.0, True),
    "r_drop": (0.0, 0.4, False),
    "r_lr": (2e-4, 3e-3, True),
    "r_wd": (1e-4, 1e-1, True),
    "r_margin": (0.2, 1.5, True),
    "r_neutral_w": (0.5, 4.0, True),
    "pull": (0.0, 0.4, False),
    "scale": (0.25, 1.5, True),
    "wb_scale": (0.0, 1.0, False),
    "move_chance": (0.15, 0.7, False),
}


def baseline():
    """Like the networks shipped before tonight (with the scale fixed)."""
    return {
        "g_inputs": ["fp", "tone"], "g_hidden": 512, "g_depth": 1, "g_drop": 0.2, "g_lr": 1e-3, "g_wd": 1e-2, "g_delta": 2.0, "g_wb_weight": 1.0,
        "wb_on": False, "wb_inputs": ["fp", "tone", "neutral", "colour"], "wb_hidden": 256, "wb_depth": 2, "wb_drop": 0.2, "wb_lr": 1e-3, "wb_wd": 1e-2, "wb_delta": 1.0,
        "r_inputs": ["fp", "cand"], "r_hidden": 256, "r_depth": 1, "r_drop": 0.1, "r_lr": 1e-3, "r_wd": 1e-3, "r_margin": 0.5, "r_neutral_w": 2.0,
        "search_on": True, "pull": 0.03, "budget": 128, "scale": 1.0, "wb_scale": 1.0, "move_chance": 0.4,
    }


def rand_gene(k, rng):
    if k in CHOICES:
        return copy.deepcopy(rng.choice(CHOICES[k]))
    lo, hi, log = RANGES[k]
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if log else rng.uniform(lo, hi)


def random_genome(rng):
    return {k: rand_gene(k, rng) for k in baseline()}


def mutate(g, rng, rate=0.25):
    g = copy.deepcopy(g)
    for k in g:
        if rng.random() < rate:
            if k in CHOICES or rng.random() < 0.3:
                g[k] = rand_gene(k, rng)
            else:  # nudge a number
                lo, hi, log = RANGES[k]
                if log:
                    g[k] = float(np.clip(g[k] * np.exp(rng.gauss(0, 0.4)), lo, hi))
                else:
                    g[k] = float(np.clip(g[k] + rng.gauss(0, 0.15 * (hi - lo)), lo, hi))
    return g


def cross(a, b, rng):
    # genes travel in groups (one network's settings stay together half of the time)
    out = {}
    groups = {"g_": rng.random(), "wb_": rng.random(), "r_": rng.random(), "s": rng.random()}
    for k in a:
        grp = next((p for p in ("g_", "wb_", "r_") if k.startswith(p)), "s")
        pick = groups[grp] if rng.random() < 0.5 else rng.random()
        out[k] = copy.deepcopy(a[k] if pick < 0.5 else b[k])
    return out


def key(g, prefix):
    part = {k: v for k, v in g.items() if k.startswith(prefix)}
    return hashlib.sha1(json.dumps(part, sort_keys=True).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ data

class Data:
    def __init__(self, paths):
        self.photos = []
        for path in paths.split(","):
            for l in open(path):
                try:
                    self.photos.append(json.loads(l))
                except json.JSONDecodeError:
                    pass  # a line still being written
        self.photos = [p for p in self.photos if "colour" in p]
        self.styles = sorted({e["expert"] for p in self.photos for e in p["experts"]})
        self.part = [split(p["name"]) for p in self.photos]
        print(len(self.photos), "photos", self.styles, {s: self.part.count(s) for s in ("train", "val", "test")}, flush=True)

    def block(self, p, b, cand=None):
        if b == "cand":
            return np.asarray(cand["feats"] if cand is not None else p["neutral"], np.float32)
        if b == "cand_colour":
            return np.asarray(cand["colour"] if cand is not None else p["colour"], np.float32)
        return np.asarray(p[b], np.float32)

    def rows(self, inputs, part, target):
        X, S, Y = [], [], []
        for p, pt in zip(self.photos, self.part):
            if pt != part:
                continue
            x = np.concatenate([self.block(p, b) for b in inputs])
            for e in p["experts"]:
                oh = np.zeros(len(self.styles), np.float32)
                oh[self.styles.index(e["expert"])] = 1
                s = np.array(e["sliders"], np.float32)
                s[0] *= 20
                X.append(x)
                S.append(oh)
                Y.append(s[6:8] if target == "wb" else s)
        return np.stack(X), np.stack(S), np.stack(Y)


# ------------------------------------------------------------------ training

def mlp(i, hidden, depth, o, drop):
    layers, d = [], i
    for _ in range(depth):
        layers += [torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Dropout(drop)]
        d = hidden
    layers.append(torch.nn.Linear(d, o))
    return torch.nn.Sequential(*layers)


def norm_stats(X):
    return X.mean(0), X.std(0) + 1e-4


def fit_regressor(data, inputs, target, hidden, depth, drop, lr, wd, delta, weights, seed=0):
    """Regression in small steps; returns (net, mean, std) with mean/std covering the style columns."""
    Xtr, Str, Ytr = data.rows(inputs, "train", target)
    Xva, Sva, Yva = data.rows(inputs, "val", target)
    mean, std = norm_stats(Xtr)
    steps = STEP[6:8] if target == "wb" else STEP
    t = lambda a: torch.tensor(a, device=DEV, dtype=torch.float32)
    xtr, xva = t(np.concatenate([(Xtr - mean) / std, Str], 1)), t(np.concatenate([(Xva - mean) / std, Sva], 1))
    ytr, yva = t(Ytr / steps), t(Yva / steps)
    w = t(weights)
    torch.manual_seed(seed)
    net = mlp(xtr.shape[1], hidden, depth, len(steps), drop).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    best, bad, state = 1e9, 0, None
    for ep in range(500):
        net.train()
        perm = torch.randperm(len(xtr), device=DEV)
        for i in range(0, len(perm), 128):
            b = perm[i : i + 128]
            loss = (torch.nn.functional.huber_loss(net(xtr[b]), ytr[b], delta=delta, reduction="none") * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = (torch.nn.functional.huber_loss(net(xva), yva, delta=1.0, reduction="none") * w).mean().item()
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad > 30:
                break
    net.load_state_dict(state)
    net.eval()
    # output sliders, not small steps
    with torch.no_grad():
        last = [m for m in net if isinstance(m, torch.nn.Linear)][-1]
        last.weight.mul_(t(steps)[:, None])
        last.bias.mul_(t(steps))
    full_mean = np.concatenate([mean, np.zeros(len(data.styles), np.float32)])
    full_std = np.concatenate([std, np.ones(len(data.styles), np.float32)])
    return net, full_mean, full_std, best


def fit_rater(data, inputs, hidden, depth, drop, lr, wd, margin, neutral_w, seed=0):
    def pairs(part):
        P, N, W = [], [], []
        for p, pt in zip(data.photos, data.part):
            if pt != part:
                continue
            vec = lambda c: np.concatenate([data.block(p, b, c) for b in inputs])
            exp = {e["expert"]: vec(e) for e in p["experts"]}
            for n in p["negs"]:
                if n["expert"] in exp:
                    P.append(exp[n["expert"]])
                    N.append(vec(n))
                    W.append(min(n["dist"], 4.0))
            for e in exp.values():
                P.append(e)
                N.append(vec(None))
                W.append(neutral_w)
        return np.stack(P).astype(np.float32), np.stack(N).astype(np.float32), np.array(W, np.float32)

    Ptr, Ntr, Wtr = pairs("train")
    Pva, Nva, _ = pairs("val")
    mean, std = norm_stats(np.concatenate([Ptr, Ntr]))
    t = lambda a: torch.tensor((a - mean) / std, device=DEV, dtype=torch.float32)
    ptr, ntr, wtr = t(Ptr), t(Ntr), torch.tensor(Wtr, device=DEV)
    pva, nva = t(Pva), t(Nva)
    torch.manual_seed(seed)
    net = mlp(ptr.shape[1], hidden, depth, 1, drop).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    best, bad, state = -1, 0, None
    for ep in range(200):
        net.train()
        perm = torch.randperm(len(ptr), device=DEV)
        for i in range(0, len(perm), 1024):
            b = perm[i : i + 1024]
            m = net(ptr[b]).squeeze(1) - net(ntr[b]).squeeze(1)
            loss = torch.nn.functional.softplus(margin * wtr[b] - m).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(pva).squeeze(1) > net(nva).squeeze(1)).float().mean().item()
        if acc > best + 1e-4:
            best, bad, state = acc, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad > 15:
                break
    net.load_state_dict(state)
    return net.eval(), mean, std, best


def export(net, mean, std, path, inputs, version, styles=(), default_style=0, note="", search=None):
    layers = [{"w": m.weight.detach().cpu().numpy().round(6).tolist(), "b": m.bias.detach().cpu().numpy().round(6).tolist()} for m in net if isinstance(m, torch.nn.Linear)]
    doc = {
        "fingerprint": "Best", "fingerprint_version": version, "fingerprint_file": "edit-fingerprint",
        "norm": {"mean": np.asarray(mean).tolist(), "std": np.asarray(std).tolist()}, "layers": layers,
        "styles": list(styles), "default_style": default_style, "note": note, "inputs": list(inputs),
    }
    if search is not None:
        doc["search"] = search
    Path(path).write_text(json.dumps(doc))


def merge(nets):
    """Average of several networks of the same shape, as one network: hidden layers side by side
    (block-diagonal), the outputs averaged. Exact, so the app runs it like any other."""
    k = len(nets)
    lins = [[m for m in n if isinstance(m, torch.nn.Linear)] for n in nets]
    layers = []
    for li in range(len(lins[0])):
        ws = [l[li].weight.detach().cpu() for l in lins]
        bs = [l[li].bias.detach().cpu() for l in lins]
        last = li == len(lins[0]) - 1
        if li == 0:
            w = torch.cat(ws, 0)
            b = torch.cat(bs, 0)
        elif last:
            w = torch.cat(ws, 1) / k
            b = torch.stack(bs).mean(0)
        else:
            w = torch.block_diag(*ws)
            b = torch.cat(bs, 0)
        if last and li == 0:  # no hidden layer
            w = torch.stack(ws).mean(0)
            b = torch.stack(bs).mean(0)
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        if not last:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


# ------------------------------------------------------------------ one version

class Lab:
    def __init__(self, data, out):
        self.data, self.out = data, out
        self.cache = out / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.version = json.loads((MODELS / "edit-fingerprint.json").read_text())["version"]
        self.default = self.data.styles.index("c") if "c" in self.data.styles else 0

    def guesser(self, g):
        p = self.cache / f"guesser-{key(g, 'g_')}{'-x%d' % g['seeds'] if g.get('seeds', 1) > 1 else ''}.json"
        if not p.exists():
            w = np.ones(10, np.float32)
            w[6:8] = g["g_wb_weight"]
            nets = [fit_regressor(self.data, g["g_inputs"], "all", g["g_hidden"], g["g_depth"], g["g_drop"], g["g_lr"], g["g_wd"], g["g_delta"], w, seed=i) for i in range(g.get("seeds", 1))]
            _, m, s, v = nets[0]
            net = merge([n[0] for n in nets]) if len(nets) > 1 else nets[0][0]
            export(net, m, s, p, g["g_inputs"] + ["style"], self.version, self.data.styles, self.default, note=f"val loss {v:.4f}")
        return p

    def wb(self, g):
        p = self.cache / f"wb-{key(g, 'wb_')}{'-x%d' % g['seeds'] if g.get('seeds', 1) > 1 else ''}.json"
        if not p.exists():
            nets = [fit_regressor(self.data, g["wb_inputs"], "wb", g["wb_hidden"], g["wb_depth"], g["wb_drop"], g["wb_lr"], g["wb_wd"], g["wb_delta"], np.ones(2, np.float32), seed=i) for i in range(g.get("seeds", 1))]
            _, m, s, v = nets[0]
            net = merge([n[0] for n in nets]) if len(nets) > 1 else nets[0][0]
            export(net, m, s, p, g["wb_inputs"] + ["style"], self.version, self.data.styles, self.default, note=f"val loss {v:.4f}")
        return p

    def rater(self, g):
        p = self.cache / f"rater-{key(g, 'r_')}.json"
        if not p.exists():
            net, m, s, acc = fit_rater(self.data, g["r_inputs"], g["r_hidden"], g["r_depth"], g["r_drop"], g["r_lr"], g["r_wd"], g["r_margin"], g["r_neutral_w"])
            export(net, m, s, p, g["r_inputs"], self.version, note=f"prefers the expert's version in {acc * 100:.0f}% of validation pairs")
        return p

    def assemble(self, g, d):
        """Folder with this version's networks (the search settings go into the rater)."""
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.json"):
            f.unlink()
        (d / "edit-guesser.json").write_bytes(self.guesser(g).read_bytes())
        if g["wb_on"]:
            (d / "edit-wb.json").write_bytes(self.wb(g).read_bytes())
        if g["search_on"]:
            r = json.loads(self.rater(g).read_text())
            r["search"] = {"pull": g["pull"], "pull_style": max(g["pull"], 0.15), "budget": g["budget"], "scale": g["scale"], "wb_scale": g["wb_scale"], "move_chance": g["move_chance"]}
            (d / "edit-rater.json").write_text(json.dumps(r))
        return d


class Judge:
    """One `stillscraft --eval-edit ... --serve` per validation set: the photos are prepared once."""

    def __init__(self, sets, out):
        self.procs = {}
        for label, (experts, dataset, imgs, names) in sets.items():
            cmd = [str(BIN), "--eval-edit", str(experts), str(dataset), str(imgs), str(names), "--serve"]
            err = open(out / f"judge-{label}.log", "a")
            self.procs[label] = subprocess.Popen(cmd, cwd=DATA, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)

    def __call__(self, d):
        d = Path(d).resolve()
        for p in self.procs.values():
            p.stdin.write(json.dumps({"models": str(d)}) + "\n")
            p.stdin.flush()
        res = {}
        for label, p in self.procs.items():
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(f"the {label} judge stopped (see judge-{label}.log)")
            res[label] = json.loads(line)
        return res


def evaluate(d, names_by_set, quick=True):
    d = Path(d).resolve()
    """ΔE and colour cast of this version's edits on the photos named, through Stillscraft itself."""
    res = {}
    for label, (experts, dataset, imgs, names) in names_by_set.items():
        out = d / f"eval-{label}.json"
        cmd = [str(BIN), "--eval-edit", str(experts), str(dataset), str(imgs), str(names), "--models", str(d), "--json", str(out)]
        if quick:
            cmd.append("--quick")
        subprocess.run(cmd, cwd=DATA, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=7200)
        res[label] = json.loads(out.read_text())
    return res


def fitness(res, search_on):
    """Lower is better: ΔE plus half the colour cast, weighted by photos (portraits and FiveK)."""
    row = "Pro edit (guess + rater)" if search_on else "Pro edit, guess only"
    tot, n = 0.0, 0
    for r in res.values():
        x = r[row]
        tot += (x["delta_e"] + 0.5 * x["cast"]) * x["photos"]
        n += x["photos"]
    return tot / max(n, 1)


# ------------------------------------------------------------------ the loop

def main():
    datasets, out = sys.argv[1], Path(sys.argv[2]).resolve()
    hours = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else 8.0
    pop_n = int(sys.argv[sys.argv.index("--pop") + 1]) if "--pop" in sys.argv else 10
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1215)
    data = Data(datasets)
    lab = Lab(data, out)
    # validation names per source
    sets = {}
    for label, experts, imgs in [("ppr", DATA / "ppr10k_experts.jsonl", DATA / "ppr10k"), ("fivek", DATA / "fivek/experts.jsonl", DATA / "fivek/dng")]:
        names = [p["name"] for p, pt in zip(data.photos, data.part) if pt == "val" and p["name"].startswith("ppr-") == (label == "ppr")]

        if names:
            f = out / f"val_{label}.txt"
            f.write_text("\n".join(names) + "\n")
            ds = next(x for x in datasets.split(",") if ("ppr" in Path(x).name) == (label == "ppr"))
            sets[label] = (experts, Path(ds).resolve(), imgs, f)
    print("validation:", {k: len(v[3].read_text().split()) for k, v in sets.items()}, flush=True)

    log = out / "log.jsonl"
    seen = {}
    if log.exists():
        for l in log.read_text().splitlines():
            r = json.loads(l)
            seen[json.dumps(r["genome"], sort_keys=True)] = r
    start = time.time()

    judge = Judge(sets, out)

    def score(g, tag):
        k = json.dumps(g, sort_keys=True)
        if k in seen:
            return seen[k]["fitness"]
        t0 = time.time()
        d = lab.assemble(g, out / "work" / tag)
        res = judge(d)
        f = fitness(res, g["search_on"])
        r = {"tag": tag, "genome": g, "fitness": f, "results": res, "seconds": round(time.time() - t0)}
        seen[k] = r
        with open(log, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"{tag:>10}  fitness {f:6.3f}  " + "  ".join(f"{s}: ΔE {v['Pro edit (guess + rater)' if g['search_on'] else 'Pro edit, guess only']['delta_e']:.2f} cast {v['Pro edit (guess + rater)' if g['search_on'] else 'Pro edit, guess only']['cast']:.2f}" for s, v in res.items()) + f"  ({r['seconds']} s)", flush=True)
        return f

    no_search = "--no-search" in sys.argv

    def run_all(genomes, gen):
        if no_search:
            for g in genomes:
                g["search_on"] = False
        # train on the GPU one at a time, judge two at a time (Stillscraft uses the CPU)
        for g in genomes:
            lab.guesser(g)
            if g["wb_on"]:
                lab.wb(g)
            if g["search_on"]:
                lab.rater(g)
        # the judges use every core for one version at a time
        return [score(g, f"g{gen}-{i}") for i, g in enumerate(genomes)]

    # generation 0: the old settings, a few sensible variants, and strangers
    b = baseline()
    pop = [b, {**b, "search_on": False}, {**b, "wb_scale": 0.0}, {**b, "wb_on": True, "wb_scale": 0.0},
           {**b, "g_inputs": ["fp", "tone", "neutral", "colour"], "wb_on": True, "r_inputs": ["fp", "tone", "neutral", "colour", "cand", "cand_colour"], "pull": 0.1, "wb_scale": 0.3}]
    pop += [random_genome(rng) for _ in range(pop_n - len(pop))]
    gen = 0
    while True:
        fits = run_all(pop, gen)
        ranked = sorted(zip(fits, pop), key=lambda x: x[0])
        best_f, best_g = ranked[0]
        # keep the overall best (from every generation) in best/
        overall = min(seen.values(), key=lambda r: r["fitness"])
        lab.assemble(overall["genome"], out / "best")
        (out / "best" / "genome.json").write_text(json.dumps(overall, indent=1))
        print(f"== generation {gen}: best {best_f:.3f}, best ever {overall['fitness']:.3f} ({overall['tag']}), {(time.time() - start) / 3600:.1f} h", flush=True)
        if time.time() - start > hours * 3600:
            break
        # next generation: the best 3 survive; the rest are children of tournament winners
        elite = [g for _, g in ranked[:3]]
        if overall["genome"] not in elite:
            elite[-1] = overall["genome"]

        def fight():
            a, b2, c = rng.sample(ranked, 3)
            return min((a, b2, c), key=lambda x: x[0])[1]

        children = []
        while len(children) < pop_n - len(elite) - 1:
            child = mutate(cross(fight(), fight(), rng), rng)
            if json.dumps(child, sort_keys=True) not in seen:
                children.append(child)
        pop = elite + children + [random_genome(rng)]  # one stranger per generation keeps it exploring
        gen += 1


if __name__ == "__main__":
    main()
