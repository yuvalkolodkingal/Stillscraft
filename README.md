# Stillscraft

A fast photo culling and editing app for Linux and Windows, written in Rust.

Stillscraft is the native successor to [photo-studio](https://github.com/yuvalkolodkingal/photo-studio).
It reads and writes the same `.ps.json` sidecars, so ratings, flags, labels and edits carry over in both directions.

## Features

**Culling, built for speed**
- Add whole folders (or drop them on the window); RAW+JPEG pairs from the camera are shown as one photo.
- Grid, loupe and compare views. Previews come from the JPEG embedded in RAW files, so even a 24 MP CR3 shows instantly.
- Lightroom-style keys: `0`–`5` stars, `P`/`X`/`U` flags, `6`–`9` colour labels, `Shift` to apply and advance.
- Burst detection, focus check (detail relative to the sharpest frame in the burst) and clipping stats.
- Cull assist marks soft burst frames, blurred, blown out and black frames as suggested rejects. Your own flags are never touched.
- **Smart cull** (no AI, no internet): groups similar shots and bursts, keeps the best frame of each, marks highlights, and rejects blurry, closed-eye, badly exposed and duplicate frames. Choose *Keep about N photos* or a lenient–strict slider, and *Learn from my picks* to tune it to your taste.
- **Faces and people**: on-device face detection and recognition. Faces are grouped into people you can name; click a person to show only their photos, or sort by person. The info panel zooms in on every face and shows whether the eyes are open.
- **Buckets**: Selected, Highlights, Closed eyes, Blurry, Duplicates and People, each with a count.
- **Spray can** (`B` in the grid): drag across thumbnails to paint a flag, rating, label or keyword.
- **Keywords and categories**, shown in the library panel as filters.
- **Dates**: photos grouped by month and day. Click a day to cull, edit or process just that day. Sort oldest or newest first.
- **Collections** of hand-picked photos and **smart collections** (a saved filter), like Lightroom Classic.
- **Lightroom and Capture One sync**: ratings, rejects, labels and keywords go into `.xmp` files next to RAW photos (can be turned off), and existing XMP ratings are read on import.
- **Stillscraft's own AI**, all on your computer with no account or key: Smart cull ranks with a model of how photographers rate photos, or with your own profile once it has learned how you cull (see *My style* below).

**Process folder, in one click**
- Auto cull, categorize (People, Portrait, Group, Landscape, Nature, Sunset, Night, Astro, Indoor, Monochrome, Close-up), auto edit every photo (algorithmic, *Pro edit*, or in your style), and sort the files into `Year/Year-Month-Day` folders.
- Sorting into folders moves each photo with its sidecars, and can be undone, even after a restart.

**Photo management**
- Right-click a photo to rename it, move or copy it to another folder, show it in your file manager, or move it to the Trash. `Delete` moves the selection to the Trash after asking; *Delete N rejected* clears out a culled shoot.
- A photo always travels with its RAW+JPEG partner, sidecars and XMP, and nothing is ever overwritten. Deleted photos go to the system Trash, so they can be restored.
- Folder tree with subfolders; right-click a folder to open it, create a folder inside it, or move the selected photos into it.

**Opens almost anything**
- RAW from all major cameras via [rawler](https://github.com/dnglab/dnglab) (Canon CR3/CR2, Nikon, Sony, Fuji, Olympus, Panasonic, Pentax, DNG, …).
- HEIF / HEIC, JPEG, PNG, TIFF (8/16-bit), WebP, AVIF, GIF, BMP, OpenEXR.

**Editing**
- Scene-linear float pipeline: white balance, exposure, contrast, highlights, shadows, whites, blacks, texture, clarity, dehaze, vibrance, saturation.
- Tone curve, colour mixer (hue, saturation and luminance for 8 colours), black and white with a B&W mix, colour grading of shadows and highlights.
- Sharpening, vignette and film grain.
- **Auto noise reduction**, on for every photo: Stillscraft measures the noise in each photo (per brightness, on the
  full-size file, in about 0.1 s) and cleans it with a wavelet denoiser by as much as it finds. Clean low-ISO photos
  are left untouched, high-ISO ones are cleaned, shadows more than highlights; edges and texture stay. The *Noise*
  and *Color noise* sliders add more, and it can be switched off per photo.
- Crop with aspect presets, straighten, auto straighten, rotate.
- Presets: nine built in (Natural, Vivid, Matte film, Warm sunset, Cool blue, two B&W, Night sky, Portrait soft) plus your own. Apply one to many photos from the library.
- Masks: brush, linear and radial gradients, luminance range, colour range, **subject** and **sky**, combined with add / subtract / intersect, each with its own local adjustments.
- Subject detection runs on-device with a bundled U²-Net model; sky detection is a fast colour and gradient flood fill.
- **Auto edit**: fully algorithmic, or *Pro edit*: Stillscraft's own model, learned from professional retouchers' edits, guesses the settings from the photo and its colour statistics, with a separate white balance network. With a profile it becomes *My style* and edits like you. No key, no internet.
- Before/after split view, unlimited undo, copy and paste settings across photos. Edits are non-destructive.

**Export**
- Many photos at once to JPEG, PNG, TIFF (8 or 16-bit), WebP, AVIF and BMP, several formats in one go.
- Resize to a long edge, file name templates (`{name}`, `{seq}`, `{date}`, `{rating}`, `{camera}`), keep or strip metadata.

## Keyboard

| Key | Action |
| --- | --- |
| `←` `→` (`↑` `↓` in grid) | Previous / next photo |
| `0`–`5` | Star rating |
| `P` / `X` / `U` | Pick / reject / unflag |
| `Backspace` | Reject |
| `Delete` | Move to Trash (asks first) |
| `` ` `` | Cycle flag |
| `6` `7` `8` `9` | Red / yellow / green / blue label |
| `Shift` + any of the above | Apply and go to the next photo |
| `G` / `E` / `C` / `D` | Library / loupe / compare / develop |
| `B` (grid) | Spray can on / off |
| `Z`, `Space`, double-click | Toggle 100 % zoom |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo |
| `Ctrl+A` | Select all shown |
| `Ctrl+Shift+C` / `V` | Copy / paste edit settings |
| `Ctrl+E` | Export |
| `Ctrl+O` | Add folders |
| `\` | Develop: before / after |
| `R` / `B` / `M` | Develop: crop / brush / masks |
| `F11` | Full screen |
| `F1` | All shortcuts |

## My style (personal models, on your computer)

Stillscraft can learn how *you* cull and edit. Everything runs and stays on your computer; nothing is uploaded.

- **History.** Develop records what auto edit suggested next to what you kept, and every pick, reject and rating
  you set yourself is recorded with its burst (`~/.local/share/stillscraft/training/`, `%APPDATA%\stillscraft\training\`).
  Smart cull, batch auto edit and pasted settings are never recorded. *Import past work* adds older
  `.ps.json` edits and Lightroom / Camera Raw XMP develop settings and ratings from the library's folders.
- **Image models.** The trained models come with Stillscraft (`models/ai/`, installed to
  `/usr/share/stillscraft/models/`). A file with the same name in `~/.local/share/stillscraft/models/` is used
  instead, so newer or your own models go there (`STILLSCRAFT_MODELS_DIR` uses only that folder). *Model size: Auto* runs a two-second
  speed test once and picks the biggest size your computer keeps up with. Without a model, everything works as before.
- **Profiles.** *Train* fits a small personal layer in seconds on the CPU, checks it on 1 in 5 held-back photos and
  says how close it gets. Smart cull then ranks with your culling layer (the hard rules and their reasons stay), and
  *My style* in Develop and in Process folder edits like you. *Strength* blends your style with the baseline;
  profiles can be exported and imported, and refit themselves when the model size changes.
- **Without a profile** the models still work:
  - *Smart cull* ranks with `aesthetic.onnx`, DINOv2 fine-tuned on how photographers rated the AVA photo-contest set
    (puts the better-rated of two test photos first 83% of the time), or `cull-general-<size>.json` without it.
    `eyes.onnx` (trained on an open/closed eyes set) warns about closed eyes; closed eyes lower a photo's score but do
    not reject it on their own.
  - *Pro edit* uses `edit-guesser.json` and `edit-wb.json` (with `edit-fingerprint.onnx`), learned from professional
    retouchers' edits in MIT-Adobe FiveK and PPR10K. Their settings were chosen by an evolutionary search: 1,311 trained
    versions, each judged by how close its edits came to the retouchers' on held-back photos. On test photos never used
    while choosing, it is ΔE 7.3 from the retouchers' portraits (no edit: 15.6, algorithmic Auto: 14.7) and 9.1 on FiveK
    (no edit: 11.2, algorithmic Auto: 13.9). An optional `edit-rater.json` renders variations and keeps the best rated.
  - With a profile, *My style* learns your corrections to Pro edit (or to the algorithmic Auto, whichever matches your
    held-back edits better).
- **Licences.** FiveK, PPR10K and AVA are for non-commercial research. Models trained on them are not part of this
  repository or its releases; they stay on the computer that trained them.

Headless helpers: `stillscraft --import-history DIR…`, `--train-profile NAME [--size fast|balanced|best]`,
`--history-stats`, `--try-auto PHOTO [PROFILE]`, `--noise PHOTO…` (noise measured and how much auto noise reduction
cleans), `--try-denoise PHOTO OUT.jpg [X Y]` (before and after at 100%), `--dataset` (renders training data for the edit models), `--eval-edit`
(how close the edit models get to the retouchers; `--serve` answers many trained versions quickly) and `--cull-check`
(how Smart cull agrees with your own picks and rejects).

## Let an AI assistant run it (MCP and command line)

Stillscraft has an [MCP](https://modelcontextprotocol.io) server, so an assistant like Claude can cull, rate, edit,
export and organise your photos for you, and look at them while it works. Add it to Claude Code with

```sh
claude mcp add --scope user stillscraft -- /path/to/stillscraft --mcp
```

and ask, for example, *"cull ~/Pictures/2026-12-13 down to about 40 photos, Pro-edit the picks and export them for Instagram"*.

The same tools work from the command line, with JSON output (`stillscraft ctl` lists them):

```sh
stillscraft ctl list_photos ~/Pictures/shoot --flag pick
stillscraft ctl smart_cull ~/Pictures/shoot --keep 40 --apply false
stillscraft ctl auto_edit ~/Pictures/shoot --mode pro --skip-edited true
stillscraft ctl edit_photos IMG_0001.CR3 --settings '{"exposure": 0.3, "shadows": 20}'
stillscraft ctl view_photo IMG_0001.CR3 --out look.jpg
stillscraft ctl export_photos ~/Pictures/shoot --long-edge 2048 --folder ~/Pictures/out
```

Tools: `list_photos`, `photo_info`, `view_photo`, `set_photos` (rating, flag, label, keywords), `edit_photos`, `auto_edit`
(pro, my_style or auto), `list_presets`, `apply_preset`, `smart_cull`, `rate_photos`, `export_photos`, `categorize`,
`organize_folder` / `undo_organize`, `move_photos`, `trash_photos` (to the system Trash), `list_profiles`, `train_profile`
and `import_history`. Edits are non-destructive and your own picks and rejects are never changed by a cull. The tools write
the same sidecars as the app: close the folder in the app while an assistant works on it, and open it again afterwards.

## Download

Every [release](https://github.com/yuvalkolodkingal/Stillscraft/releases) has:

- **Windows:** `stillscraft-windows-x86_64.zip`. Unzip it and run `stillscraft.exe`.
- **Fedora / openSUSE / RHEL:** the `.rpm`. Install it with `sudo dnf install ./stillscraft-*.x86_64.rpm`.
- **Ubuntu / Debian / Mint:** the `.deb`. Install it with `sudo apt install ./stillscraft_*_amd64.deb`.
- **Any Linux:** `stillscraft-linux-x86_64.tar.gz` (a single binary).

The Linux builds need glibc 2.39 or newer (Fedora 40+, Ubuntu 24.04+).

## Build from source

Requires Rust 1.88 or newer.

```sh
# Linux: dialog and windowing libraries
sudo apt install libxkbcommon-dev

cargo build --release
./target/release/stillscraft ~/Pictures/trip
```

On Windows, `cargo build --release` produces `target\release\stillscraft.exe`.

## Licence

Stillscraft is licensed under the GNU AGPL v3.0 or later (see [LICENSE](LICENSE)).

Third-party parts: RAW decoding by rawler (LGPL-2.1), subject detection model U²-Net
(Qin et al., Apache-2.0, `models/u2netp.onnx`), face detection model YuNet (OpenCV Zoo, MIT, `models/yunet.onnx`),
face recognition model SFace (OpenCV Zoo, Apache-2.0, `models/sface.onnx`), GUI by egui/eframe (MIT/Apache-2.0).
The image models in `models/ai/` start from DINOv2 (Meta, Apache-2.0) and MobileNetV4 (timm, Apache-2.0). The
aesthetic and general culling models were trained on ratings from the AVA dataset, and the Pro edit models on
retouchers' edits from MIT-Adobe FiveK and PPR10K. Those datasets are for non-commercial research use, so these
trained weights are shared for non-commercial use only.
Ideas for the culling workflow came from LightCraft (MIT/Apache-2.0).
