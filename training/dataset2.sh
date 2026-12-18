#!/bin/bash
# rebuild the edit datasets with colour statistics and white balance negatives
cd "$(dirname "$0")/../data"
B=../bin/stillscraft-night
$B --dataset ppr10k_experts.jsonl ppr10k ppr10k_dataset2.jsonl --negs 12 > ppr10k_dataset2.log 2>&1
$B --dataset fivek/experts.jsonl fivek/dng fivek_dataset2.jsonl --negs 12 > fivek_dataset2.log 2>&1
echo done > dataset2.done
