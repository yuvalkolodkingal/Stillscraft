"""Fetch the PPR10K retouching pairs (before.jpg, processed.jpg, config.xmp) from the MMArt-PPR10k
mirror on Hugging Face. Research data (non-commercial use)."""
import sys
from huggingface_hub import snapshot_download

out = sys.argv[1]
snapshot_download(
    "JarvisArt/MMArt-PPR10k",
    repo_type="dataset",
    local_dir=out,
    allow_patterns=["global/*/before.jpg", "global/*/processed.jpg", "global/*/config.xmp", "README.md"],
    max_workers=48,
)
print("done")
