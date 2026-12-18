# How Stillscraft's models were trained

This folder has the scripts that made every model in `../models/ai/`. They are in the order they were run
below. Photos and datasets are not included: each fetch script downloads its own dataset from the source.

## Datasets and licences

| Dataset | What it gives | Licence | Used for |
|---|---|---|---|
| [AVA](https://github.com/imfing/ava_downloader) (10% subset, `trojblue/AVA-aesthetics-10pct-min50-10bins`) | 30 657 DPChallenge photos with photographers' mean scores (≥ 50 votes each) | research use | `aesthetic.onnx`, `cull-general-*.json` |
| [MIT-Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/) | RAW photos with the Lightroom edits of 5 retouchers (A–E) | research use only (Adobe licence) | `edit-guesser.json`, `edit-wb.json` |
| [PPR10K](https://github.com/csjliang/PPR10K) (`JarvisArt/MMArt-PPR10k` mirror) | 4 055 portrait shots with a retoucher's Lightroom settings and result | non-commercial research | `edit-guesser.json`, `edit-wb.json` |
| [closed-open-eyes](https://huggingface.co/datasets/MichalMlodawski/closed-open-eyes) | eye crops labelled open or closed | ODC-By | `eyes.onnx` |

The backbones are [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) (Apache-2.0) and
[MobileNetV4](https://huggingface.co/timm) Conv-Small and Conv-Medium (timm, Apache-2.0), with their published
ImageNet / LVD-142M weights. Because AVA, FiveK and PPR10K are for non-commercial research use, the models
trained on them are shared for non-commercial use only.

## Setup

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # an NVIDIA GPU is needed for the fine-tuning steps
cargo build --release                                                 # the scripts call the app for rendering and fingerprints
```

The scripts expect a work folder laid out as `WORK/scripts` (this folder), `WORK/data`, `WORK/models` and
`WORK/bin/` holding copies of `stillscraft` (`stillscraft-night`, `stillscraft-serve`). Run every script with
`python -I`. Several steps call hidden command-line modes of the app: `--embed` (fingerprints),
`--dataset` (render each photo with each edit and record the statistics), `--eval-edit` (edit test photos and
compare with the retouchers) and `--serve` (keep photos prepared between evaluations).

## 1. Image models (Fast, Balanced, Best)

`export_backbones.py OUT` exports the three backbones to ONNX: a 224×224 photo in, one L2-normalised feature
vector ("fingerprint") out. These are the stock weights (`#base` in their `.json`), not tuned on anyone's photos.
`edit-fingerprint.onnx` is a copy of `best.onnx` that the edit models keep, so they still work when you change
the model size.

`finetune_cull.py` and `distill.py` are the optional step for a *personal* Best model (fine-tuning DINOv2 on your
own picks and rejects, then distilling it into Balanced and Fast). They were not used for the shipped models.

## 2. Aesthetic model (Smart cull without a profile)

1. `ava_fetch.py data/ava`, then `ava_extract.py data/ava`: images, `scores.jsonl` and AVA's own train/test split.
2. `finetune_ava.py data/ava OUT --variants N --hours H`: DINOv2 ViT-S/14 is fine-tuned end to end to predict the
   mean score (layer-wise learning-rate decay 0.75, lr 3e-5 body / 1e-3 head, weight decay 0.05, batch 48,
   mixed precision). Several variants (epochs, drop-path, a pairwise ranking loss, seeds) competed on a
   validation set of 1 in 10 training photos. The winner (5 epochs, no ranking loss, seed 5) was checked
   once on the 5 110 test photos.

**Result:** Spearman 0.672 on test, and it puts the better-rated of two photos first **83.2%** of the time.

## 3. General culling model (fallback when `aesthetic.onnx` is missing)

1. `ava_embed.sh` writes fingerprints of every AVA photo with each model size (`STILLSCRAFT=path/to/stillscraft`).
2. `train_cull_general.py data/ava MODELS OUT`: a small network from fingerprint plus a tone summary to the
   mean score, one per size.

| Size | Spearman | Better photo first |
|---|---|---|
| Fast | 0.459 | 71.9% |
| Balanced | 0.480 | 73.1% |
| Best | 0.579 | 78.1% |

## 4. Pro edit (edit guesser and white balance network)

1. **FiveK:** `fivek_fetch.py index data/fivek` finds and downloads only the Lightroom catalog from the 50 GB
   tar (`range_fetch.py` fetches a byte range in parallel). `fivek_fetch.py dngs data/fivek 3000 16` fetches a
   seeded random sample of 2 987 DNGs (`fetch_loop.sh` keeps retrying). `fivek_experts.py fivek.lrcat
   experts.jsonl` reads the five experts' settings (25 000 edits). It maps Lightroom's Process 2010 sliders onto
   Stillscraft's 10 main sliders and turns white balance into the exact red/blue gain change from the as-shot
   Kelvin.
2. **PPR10K:** `ppr10k_fetch.py data/ppr10k` (`ppr10k_run.sh` retries), then `ppr10k_experts.py`: the
   retoucher's Process 2012 settings for 4 055 photos. Temperature and tint are matched later to the colour
   of the retoucher's result.
3. `dataset2.sh`: `stillscraft --dataset` renders every photo with the expert's edit and with 12 shifted
   versions, and records colour and tone statistics.
4. `train_edit_models.py` trains the first guesser and rater: fingerprint + tone summary (+ which retoucher)
   to the 10 sliders. The loss counts slider error in small steps (0.25 EV, 8 temperature/tint, 10 for the rest).
   Photos are split 80/10/10 by name, with PPR10K split by session.
5. `evolve.py DATASETS OUT --hours H --pop N`: an evolutionary search over versions of Pro edit. Each version has
   its own guesser, white balance network, rater, network sizes, inputs, learning rates and search settings.
   Each version is trained, then edits the validation photos *in Stillscraft itself*. It is scored by mean ΔE
   against the retouchers' result plus half the colour-cast error. Versions compete in tournaments, and the
   winners are crossed and mutated, with the best few always kept. 1 316 versions were tried over four runs.
6. `final_edit.py`: the winner (`g77-7`) was retrained, as an average of 5 seeds, and judged once on test photos
   the search never saw. The rater search did not help, so the winner uses the guess directly, with its own
   white balance network.

**Results on test photos** (ΔE to the retoucher's result, lower is better):

| | PPR10K portraits (443) | FiveK (64) |
|---|---|---|
| no edit | 15.6 | 11.2 |
| algorithmic Auto | 14.7 | 13.9 |
| Pro edit before evolving | 11.2 | 12.4 |
| **Pro edit, evolved** | **7.3** | **9.1** |

## 5. Eye model (closed eyes in Smart cull)

`eyes_fetch.py data/eyes N`, then `train_eyes.py data/eyes OUT`: a small CNN on 32×32 eye crops, cropped the way
the app does from face landmarks (0.5 × the distance between the eyes). Training uses heavy augmentation for
real shoots: coloured and dim light, blur, noise and low resolution.

**Result:** 99.5% correct on 28 600 test eyes, and 99.4% in bad light.

## Using newer models

Put a retrained file with the same name in `~/.local/share/stillscraft/models/`. The app uses it in place of the
one that comes with Stillscraft.
