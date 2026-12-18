"""Download one byte range of the FiveK tar (e.g. the Lightroom catalog) in parallel chunks.

    python -I range_fetch.py OFFSET SIZE OUT WORKERS
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fivek_fetch import TAR, conn, get  # noqa: E402

off, size, out, workers = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
parts = out.with_suffix(".parts")
parts.mkdir(exist_ok=True)
step = 2 << 20
chunks = [(i, a, min(a + step, off + size) - 1) for i, a in enumerate(range(off, off + size, step))]


def one(c):
    i, a, b = c
    p = parts / f"{i:05d}"
    if p.exists() and p.stat().st_size == b - a + 1:
        return 0
    cn = conn()
    try:
        _, body = get(cn, TAR, (a, b))
    finally:
        cn.close()
    assert len(body) == b - a + 1, (len(body), b - a + 1)
    tmp = parts / f"{i:05d}.tmp"
    tmp.write_bytes(body)
    tmp.rename(p)
    return len(body)


t0 = time.time()
tot = 0
n = 0
with ThreadPoolExecutor(workers) as ex:
    for k in ex.map(one, chunks):
        tot += k
        n += 1
        if n % 20 == 0:
            print(f"{n}/{len(chunks)} chunks, {tot / 1e6 / (time.time() - t0):.2f} MB/s", flush=True)
with open(out, "wb") as f:
    for i, _, _ in chunks:
        f.write((parts / f"{i:05d}").read_bytes())
print("done", out, out.stat().st_size)
