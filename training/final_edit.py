"""Take the best Pro edit version found by evolve.py (over several runs), retrain it on the datasets
given, and judge it against the shipped networks on the TEST photos (never used while evolving),
with every method of `stillscraft --eval-edit`.

    python -I final_edit.py DATASETS OUT_DIR RUN_DIR [RUN_DIR...]

Writes OUT_DIR/models/ (ready to install), OUT_DIR/genome.json and OUT_DIR/report.txt.
"""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve as E  # noqa: E402


def main():
    datasets, out, runs = sys.argv[1], Path(sys.argv[2]).resolve(), [Path(r) for r in sys.argv[3:]]
    out.mkdir(parents=True, exist_ok=True)
    tried = [json.loads(l) for r in runs for l in (r / "log.jsonl").read_text().splitlines()]
    tried.sort(key=lambda r: r["fitness"])
    print("best five on validation:")
    for r in tried[:5]:
        print(f"  {r['fitness']:.3f}  {r['tag']}  search {'on' if r['genome']['search_on'] else 'off'}  wb {'on' if r['genome']['wb_on'] else 'off'}")
    best = tried[0]
    data = E.Data(datasets)
    lab = E.Lab(data, out)
    # the winner retrained on these datasets, alone and as an average of 5 (judged on validation)
    sets = {}
    for src, experts, imgs in [("ppr", E.DATA / "ppr10k_experts.jsonl", E.DATA / "ppr10k"), ("fivek", E.DATA / "fivek/experts.jsonl", E.DATA / "fivek/dng")]:
        names = [p["name"] for p, pt in zip(data.photos, data.part) if pt == "val" and p["name"].startswith("ppr-") == (src == "ppr")]
        f = out / f"val_{src}.txt"
        f.write_text("\n".join(names) + "\n")
        ds = next(x for x in datasets.split(",") if ("ppr" in Path(x).name) == (src == "ppr"))
        sets[src] = (experts, Path(ds).resolve(), imgs, f)
    judge = E.Judge(sets, out)
    scored = []
    for seeds in (1, 5):
        g = {**best["genome"], "seeds": seeds}
        d = lab.assemble(g, out / f"seeds{seeds}")
        f = E.fitness(judge(d), g["search_on"])
        print(f"retrained, {seeds} seed(s): validation fitness {f:.3f}", flush=True)
        scored.append((f, seeds, d, g))
    f, seeds, d, g = min(scored, key=lambda x: x[0])
    models = lab.assemble(g, out / "models")
    (out / "genome.json").write_text(json.dumps({**best, "genome": g, "retrained_validation_fitness": f}, indent=1))
    # test names per source, from the same split
    report = []
    for label, experts, imgs, src in [("PPR10K portraits", E.DATA / "ppr10k_experts.jsonl", E.DATA / "ppr10k", "ppr"), ("FiveK", E.DATA / "fivek/experts.jsonl", E.DATA / "fivek/dng", "fivek")]:
        names = [p["name"] for p, pt in zip(data.photos, data.part) if pt == "test" and p["name"].startswith("ppr-") == (src == "ppr")]
        f = out / f"test_{src}.txt"
        f.write_text("\n".join(names) + "\n")
        ds = next(x for x in datasets.split(",") if ("ppr" in Path(x).name) == (src == "ppr"))
        for title, mdir in [("networks as shipped yesterday", E.ROOT / "models/backup-2026-12-15"), ("yesterday's networks with the guesser scale fixed", E.ROOT / "evolve/fixed0"), ("tonight's winner", models)]:
            r = subprocess.run([str(E.BIN), "--eval-edit", str(experts), str(Path(ds).resolve()), str(imgs), str(f), "--models", str(mdir)], cwd=E.DATA, capture_output=True, text=True)
            block = f"== {label}, {len(names)} test photos: {title}\n" + r.stdout
            print(block, flush=True)
            report.append(block)
    (out / "report.txt").write_text("\n".join(report))


if __name__ == "__main__":
    main()
