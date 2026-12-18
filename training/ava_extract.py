"""AVA parquet -> image files + scores.

    python -I ava_extract.py AVA_DIR

Writes AVA_DIR/img/<image_id>.jpg, AVA_DIR/list.txt (one path per line, for `stillscraft --embed`)
and AVA_DIR/scores.jsonl ({path, score, votes, split}). The photos keep the split they were given.
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

root = Path(sys.argv[1])
img = root / "img"
img.mkdir(exist_ok=True)
n = 0
with open(root / "scores.jsonl", "w") as sc, open(root / "list.txt", "w") as lst:
    for f in sorted((root / "data").glob("*.parquet")):
        split = f.name.split("-")[0]
        t = pq.read_table(f, columns=["image_id", "image", "mean_score", "total_votes"])
        for row in t.to_pylist():
            data = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
            ext = ".png" if data[:4] == b"\x89PNG" else ".jpg"
            p = img / f"{row['image_id']}{ext}"
            if not p.exists():
                p.write_bytes(data)
            lst.write(str(p.resolve()) + "\n")
            sc.write(json.dumps({"path": str(p.resolve()), "score": row["mean_score"], "votes": row["total_votes"], "split": split}) + "\n")
            n += 1
print(n, "photos")
