"""Fetch the AVA aesthetics subset (DPChallenge photos with photographers' mean scores). Research data (non-commercial use)."""
import sys
from huggingface_hub import snapshot_download

snapshot_download("trojblue/AVA-aesthetics-10pct-min50-10bins", repo_type="dataset", local_dir=sys.argv[1], max_workers=8)
print("done")
