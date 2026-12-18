"""Fetch MIT-Adobe FiveK pieces without the 50 GB archive (the server gives ~50 KB/s per connection).

    python -I fivek_fetch.py dngs  DATA_DIR COUNT WORKERS   # a seeded random sample of DNGs, in parallel
    python -I fivek_fetch.py index DATA_DIR                 # walk the tar's headers, find and fetch the .lrcat

Licence: research use only (see LicenseAdobe.txt next to the data); do not redistribute the photos.
"""

import http.client
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "data.csail.mit.edu"
TAR = "/graphics/fivek/fivek_dataset.tar"


def conn():
    return http.client.HTTPSConnection(HOST, timeout=120)


def get(c, path, rng=None):
    h = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
    for attempt in range(6):
        try:
            c.request("GET", path, headers=h)
            r = c.getresponse()
            data = r.read()
            if "Content-Length" in r.headers and len(data) != int(r.headers["Content-Length"]):
                raise IOError("short read")
            if r.status in (200, 206):
                return c, data
            raise IOError(f"HTTP {r.status}")
        except Exception as e:  # reconnect and retry
            time.sleep(2 * (attempt + 1))
            c.close()
            c = conn()
            err = e
    raise err


def dngs(data: Path, count: int, workers: int):
    items = []
    for f in ["training", "validation", "testing"]:
        for k, v in json.load(open(data / f"{f}.json")).items():
            items.append((k, v["urls"]["dng"].split("data.csail.mit.edu")[1]))
    items.sort()
    random.Random(7).shuffle(items)
    items = items[:count]
    out = data / "dng"
    out.mkdir(exist_ok=True)

    def one(it):
        name, path = it
        dst = out / f"{name}.dng"
        if dst.exists():
            return 0
        c = conn()
        try:
            _, body = get(c, path)
        except Exception as e:  # one broken transfer must not stop the rest; a rerun fetches it
            print("skipped", name, e, flush=True)
            return 0
        finally:
            c.close()
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.rename(dst)
        return len(body)

    t0 = time.time()
    done = 0
    total = 0
    with ThreadPoolExecutor(workers) as ex:
        for n in ex.map(one, items):
            done += 1
            total += n
            if done % 25 == 0:
                print(f"{done}/{len(items)} files, {total / 1e9:.2f} GB, {total / 1e6 / (time.time() - t0):.2f} MB/s", flush=True)
    print("done", done)


def octal(b):
    b = b.split(b"\0")[0].strip()
    return int(b, 8) if b else 0


def index(data: Path):
    """Walk the tar header by header (512-byte range requests) and fetch the Lightroom catalog."""
    c = conn()
    off = 0
    log = open(data / "tar_index.tsv", "a")
    found = []
    longname = None
    while True:
        c, h = get(c, TAR, (off, off + 511))
        if h == b"\0" * 512 or len(h) < 512:
            break
        name = h[0:100].split(b"\0")[0].decode("utf-8", "replace")
        prefix = h[345:500].split(b"\0")[0].decode("utf-8", "replace")
        if prefix:
            name = prefix + "/" + name
        if longname:
            name, longname = longname, None
        size = octal(h[124:136])
        typ = h[156:157]
        data_off = off + 512
        if typ == b"L":  # GNU long name: the next header's name is in this entry's data
            c, body = get(c, TAR, (data_off, data_off + size - 1))
            longname = body.split(b"\0")[0].decode("utf-8", "replace")
        else:
            log.write(f"{data_off}\t{size}\t{name}\n")
            log.flush()
            if name.endswith(".lrcat") or name.endswith(".lrcat-journal"):
                found.append((name, data_off, size))
                print("found", name, size, flush=True)
                c2 = conn()
                buf = bytearray()
                step = 8 << 20
                for a in range(data_off, data_off + size, step):
                    c2, part = get(c2, TAR, (a, min(a + step, data_off + size) - 1))
                    buf += part
                (data / Path(name).name).write_bytes(bytes(buf))
                print("saved", Path(name).name, flush=True)
                if name.endswith(".lrcat"):
                    break
        off = data_off + ((size + 511) // 512) * 512
    print("index done", found)


if __name__ == "__main__":
    cmd, data = sys.argv[1], Path(sys.argv[2])
    if cmd == "dngs":
        dngs(data, int(sys.argv[3]), int(sys.argv[4]))
    else:
        index(data)
