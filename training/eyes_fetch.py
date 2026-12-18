"""Download part of MichalMlodawski/closed-open-eyes (ODC-By): N parquet files into OUT."""
import sys
from huggingface_hub import hf_hub_download
out, n = sys.argv[1], int(sys.argv[2])
for i in range(1, 1267, max(1, 1266 // n)):
    for k in range(3):
        try:
            hf_hub_download("MichalMlodawski/closed-open-eyes", f"data/dataset_{i:03d}.parquet", repo_type="dataset", local_dir=out)
            break
        except Exception as e:
            print("retry", i, e, flush=True)
print("done", flush=True)
