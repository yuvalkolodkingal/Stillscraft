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
- **Keywords and categories**, shown in the library panel as filters. **Content tags** (dog, beach, night sky…) from the AI you choose.
- **Dates**: photos grouped by month and day. Click a day to cull, edit or process just that day. Sort oldest or newest first.
- **Collections** of hand-picked photos and **smart collections** (a saved filter), like Lightroom Classic.
- **Lightroom and Capture One sync**: ratings, rejects, labels and keywords go into `.xmp` files next to RAW photos (can be turned off), and existing XMP ratings are read on import.
- **AI cull** with your own API key: Google Gemini, TypeSafe's Jev decision model (directly or through OpenRouter), or any OpenAI-compatible service (OpenAI, OpenRouter, or a local Ollama / LM Studio).
  Bursts are sent together so the model picks the best frame. Verdicts are stored in the sidecar and only become flags when you press *Apply*.

**Process folder, in one click**
- Auto cull, AI content tags, categorize (People, Portrait, Group, Landscape, Nature, Sunset, Night, Astro, Indoor, Monochrome, Close-up), auto edit every photo (no AI, or with Jev), and sort the files into `Year/Year-Month-Day` folders.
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
- Sharpening, noise reduction (luminance and colour), vignette and film grain.
- Crop with aspect presets, straighten, auto straighten, rotate.
- Presets: nine built in (Natural, Vivid, Matte film, Warm sunset, Cool blue, two B&W, Night sky, Portrait soft) plus your own. Apply one to many photos from the library.
- Masks: brush, linear and radial gradients, luminance range, colour range, **subject** and **sky**, combined with add / subtract / intersect, each with its own local adjustments.
- Subject detection runs on-device with a bundled U²-Net model; sky detection is a fast colour and gradient flood fill.
- **Auto edit**: fully algorithmic (no key, no internet), or *Auto with AI*, where the AI you chose (Gemini, an OpenAI-compatible model, or Jev) decides which settings to change and which way and the algorithms set the amounts.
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

## AI cull

Open *AI cull → Settings* in the library panel, choose a provider, paste your key and press *List models for this key* to pick a model.
Keys are stored only on your computer (`~/.config/stillscraft/ai.json` on Linux, `%APPDATA%\stillscraft\ai.json` on Windows),
or read from `GEMINI_API_KEY` / `JEV_API_KEY` / `OPENROUTER_API_KEY` / `OPENAI_API_KEY`. Downscaled copies (1024 px by default) of the photos you judge are uploaded to that provider.

*Test connection* checks the key and model with one tiny request. On OpenRouter, use `typesafe/jev-1.14` (1.13 cannot see photos);
short names like `jev-1.14` are fixed up, and a Jev model picked under *OpenAI-compatible* is sent to OpenRouter's Decisions API automatically.

With Jev, each photo gets a keep/maybe/reject decision and a quality level with confidence, and for a burst Jev also picks the best frame;
image input uses Jev's image mode (`TypeSafe-Danger-Zone-Images`).

## My style (personal models, on your computer)

Stillscraft can learn how *you* cull and edit. Everything runs and stays on your computer; nothing is uploaded.

- **History.** Develop records what auto edit suggested next to what you kept, and every pick, reject and rating
  you set yourself is recorded with its burst (`~/.local/share/stillscraft/training/`, `%APPDATA%\stillscraft\training\`).
  Smart cull, the AI cull, batch auto edit and pasted settings are never recorded. *Import past work* adds older
  `.ps.json` edits and Lightroom / Camera Raw XMP develop settings and ratings from the library's folders.
- **Image models.** Put `fast.onnx`, `balanced.onnx` and/or `best.onnx` with their `.json` manifests in
  `~/.local/share/stillscraft/models/` (`STILLSCRAFT_MODELS_DIR` overrides it). *Model size: Auto* runs a two-second
  speed test once and picks the biggest size your computer keeps up with. Without a model, everything works as before.
- **Profiles.** *Train* fits a small personal layer in seconds on the CPU, checks it on 1 in 5 held-back photos and
  says how close it gets. Smart cull then ranks with your culling layer (the hard rules and their reasons stay), and
  *My style* in Develop and in Process folder edits like you. *Strength* blends your style with the baseline;
  profiles can be exported and imported, and refit themselves when the model size changes.
- **Expert edit models** (optional): `edit-guesser.json` and `edit-rater.json` in the same folder give *My style* a
  first guess from expert edits and a rater that renders small variations and keeps the best-looking one.

Headless helpers: `stillscraft --import-history DIR…`, `--train-profile NAME [--size fast|balanced|best]`,
`--history-stats`, `--try-auto PHOTO [PROFILE]`, and `--dataset` (renders training data for the edit models).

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
Ideas for the culling workflow came from LightCraft (MIT/Apache-2.0).
