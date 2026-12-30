---
name: upscale-4k
description: Production workflow for upscaling SDR videos to 1080p, 1440p, or 4K (2160p), refining fine texture (hair, eyes, fabric), interpolating frame rates (2x, 48, 50, 60 fps), and running 1:1 visual QA. Automatically routes between local NVIDIA GPU neural reconstruction (ReCaVSR 5B, RIFE 4.26, SPEED), cross-platform local CPU refinement (macOS/Windows/Linux via FFmpeg), and optional user-approved cloud hero-frame enhancement. Use when the user asks to upscale, sharpen, interpolate, batch-enhance, or visually QA local video clips.
license: MIT
compatibility: Cross-platform via Python 3.10+ and FFmpeg/ffprobe (libx264). Local CPU refinement and FFmpeg MCI interpolation work on Linux, macOS, and Windows. Local neural AI modes (ReCaVSR 5B, RIFE 4.26, SPEED) additionally require Linux x86-64, a BF16-capable NVIDIA GPU (12-16+ GiB VRAM), CUDA 13 driver, and official Hugging Face weights (~10.6 GB, not bundled).
metadata:
  author: vaiorett
  version: "1.0.0"
  repository: "https://github.com/vaiorett/upscale-4K"
---

# upscale-4K — Agent Video Upscaling, Refinement & QA Workflow

This skill turns any coding agent into a disciplined video finishing assistant that preserves original color metadata, audio tracks, and source files while choosing the right local (or optional cloud-assisted) pipeline for the host machine.

## Core Guardrails

1. **Always run `scripts/preflight.py` first.** Never guess GPU availability, HDR status, VFR drift, or free scratch disk space.
2. **Never overwrite source footage.** Every export writes to an atomic temp file and reserves a unique filename inside the output directory (`<source_dir>/upscale/` by default).
3. **Never auto-download large model weights without explicit user approval.** Official ReCaVSR + RIFE + SPEED weights total ~10.6 GB. Report missing weights and ask before running `setup-temporal.sh` or `download_models.py`.
4. **Never invoke paid cloud tools without explicit user cost approval.** If optional hybrid cloud enhancement (e.g., Agensi image/video tools) is offered, state clearly that it incurs a per-call charge and wait for confirmation.
5. **Enforce SDR-only safety.** If preflight flags HDR (`smpte2084` / `arib-std-b67`), BT.2020/P3 wide gamut, or non-square pixels (`SAR != 1:1`), stop and inform the user to tone-map or normalize first.
6. **Preview before batch.** Always generate a 3-second preview and inspect a 1:1 crop before running a full 4K render or multi-clip queue.

---

## Step 1: Preflight Audit (Hardware, Media & Scratch Space)

Run the bundled read-only preflight script (standard library only):

```bash
python3 -B scripts/preflight.py "<input_file_or_folder>" --height 2160 --model auto --fps none
```

Check the JSON output:
- **`blocking_issues` non-empty**: Stop and explain the exact blocker (missing `ffmpeg`, HDR footage, insufficient scratch disk, or non-square pixels).
- **`warnings` non-empty**: Surface VFR warnings or VRAM limits to the user.
- **`tier`**: Use the routing matrix below.

---

## Step 2: Three-Tier Execution Routing

### Tier 1 — Local NVIDIA GPU Ready (`tier1_local_gpu_ready`)
Best for **Linux x86-64 + BF16 NVIDIA GPU (≥12–16 GiB VRAM)** with `upscale-4K` installed and official weights verified. Zero per-video API fees, 100% private offline inference, and shared single-load `ModelBatch` across multi-clip native-FPS queues.

Select the mode from the footage type:

| Footage / Goal | `--model` | Starting `--mix` | Notes |
| --- | --- | --- | --- |
| 720p / 1080p human / realistic video | `fine` | `85` | ReCaVSR 5B + multiscale luma detail restoration. Drop to `60–75` if hair flickers or skin looks overly crisp. |
| Close-up with soft hair strands or eyelashes | `fine-plus` | `85` | Oversamples up to 4/3 per axis (max 4x source; e.g., 16:9 720p → 5120×2880) before antialiased reduction to 4K. Slower; test on 3s preview first. |
| Already-4K finished video (detail polish only) | `refine` | `85` | CPU multiscale luma refinement; keeps existing frame rate (`--fps` omitted for 48 fps masters). |
| Baseline comparison against stock ReCaVSR | `recavsr` | `100` | Original ReCaVSR reconstruction and CRF 15 fast encoding. |
| Frame interpolation only (keep native size) | `refine` | `0` | Pass `--height 0 --fps 2x --method rife` (or `speed` for 2x diffusion VFI; `ffmpeg` for CPU). |

If `tier` is `tier1_local_gpu_needs_setup`:
- Inform the user that a compatible NVIDIA GPU is available, explain the one-time setup (`git clone https://github.com/vaiorett/upscale-4K.git`, `sh setup-temporal.sh`, ~10.6 GB official Hugging Face weights), and ask whether they want to set up Tier 1 now or proceed immediately with Tier 2 CPU refinement.

### Tier 2 — Cross-Platform Local CPU Pipeline (`tier2_local_cpu_only`)
Works immediately on **macOS, Windows, and CPU-only Linux** with only Python 3.10+ and `ffmpeg` / `ffprobe` (zero GPU, zero 10 GB download, zero cloud cost).

- If inside a local `upscale-4K` repo with `temporal/.venv` (OpenCV + NumPy): run `engine.py` with `--model refine` (and optional `--fps 2x --method ffmpeg`).
- Otherwise, run the bundled standalone script directly:
  ```bash
  # 3-second side-by-side split preview at 4K
  python3 -B scripts/cpu_upscale.py "<input>" --height 2160 --mix 85 --preview

  # Full export (preserves SDR color tags and copies AAC audio)
  python3 -B scripts/cpu_upscale.py "<input>" --height 2160 --mix 85
  ```
- Be transparent with the user: CPU refinement sharpens existing edges cleanly without color shift or halos, but cannot hallucinate missing high-frequency hair strands the way a neural diffusion upscaler does.

### Tier 3 — Optional Hybrid Cloud Workflow (User-Approved Per-Call Tools)
When the host runs inside an agent marketplace (such as Agensi) with managed cloud image/video tools available, offer two strictly opt-in hybrid workflows:

1. **4K Hero Still / Cover / Reference Frame Synthesis**:
   - Extract clean lossless PNG frames from the source or upscaled video:
     ```bash
     python3 -B scripts/qa_frames.py extract "<video>" --times 0.5 1.5 --out-dir "<out_dir>/hero_frames"
     ```
   - Ask the user for explicit approval of any per-call tool cost before sending the extracted PNG to a cloud image/upscaler model (e.g., Flux, GPT Image, Nano Banana, or a cloud image upscaler) to produce a razor-sharp thumbnail, poster, or clean reference frame.
2. **Cloud Neural Video Upscaling Fallback (No-GPU Hosts)**:
   - If a macOS/Windows/CPU-only user explicitly needs generative neural detail reconstruction (e.g., severely blurred 720p AI video hair) beyond Tier 2 CPU refinement, explain the hardware limit, check whether a cloud video upscaling tool is available in the active agent session, disclose estimated per-call pricing, and run it only after explicit user approval.

---

## Step 3: Preview-First Visual QA Loop

Always run a 3-second preview before full export:

```bash
# Tier 1 (inside upscale-4K repo)
python3 -B "<repo>/engine.py" "<input>" --model fine --height 2160 --mix 85 --preview

# Tier 2 (standalone cross-platform CPU)
python3 -B scripts/cpu_upscale.py "<input>" --height 2160 --mix 85 --preview
```

Then generate a 1:1 native-pixel comparison crop (Left = Bicubic baseline, Right = Enhanced) for visual inspection:

```bash
python3 -B scripts/qa_frames.py compare "<input>" "<preview_mp4>" --time 1.2 --crop-width 960 --crop-height 540 --out "<out_dir>/qa_compare.png"
```

Inspect `<out_dir>/qa_compare.png` (using vision if available, or present the path to the user):
- Check **hairlines, eyes, fabric weaves, and backlit contours**.
- If textures look crunchy, waxy, or rim-haloed: lower `--mix` to `60`–`75` and re-preview.
- If hair/eyelashes on a close-up remain soft on Tier 1: test `--model fine-plus --mix 85` on the 3-second preview.
- Keep native frame rate until spatial quality is approved; add `--fps 2x` (`--method rife` on GPU or `ffmpeg` on CPU) as the final step.

---

## Step 4: Full Export & Integrity Verification

Once the user approves the preview settings, run full export (or batch folder export):

```bash
# Tier 1 single clip or folder (shared ModelBatch keeps ReCaVSR loaded across clips at native FPS)
python3 -B "<repo>/engine.py" "<input_or_folder>" --model fine --height 2160 --mix 85 --out-dir "<out_dir>"

# Tier 2 standalone CPU
python3 -B scripts/cpu_upscale.py "<input_or_folder>" --height 2160 --mix 85 --out-dir "<out_dir>"
```

Verify every exported clip against its source:

```bash
python3 -B scripts/qa_frames.py verify "<source>" "<exported_mp4>" --expected-height 2160
```

Report a concise summary to the user:
- Output path(s) and execution tier used (`Tier 1 GPU`, `Tier 2 CPU`, or `Tier 3 Hybrid`)
- Verified resolution, FPS, frame count, SDR color metadata, and audio stream status
- Any recommended next-step adjustments (e.g., trying `--mix 70` or adding `--fps 2x`).

---

## Additional References

Read [references/cli-reference.md](references/cli-reference.md) on demand for:
- Complete `engine.py` / `download_models.py` CLI flags and scratch-space budgets
- Official Hugging Face download URLs and SHA-256 checksums for ReCaVSR 5B, RIFE 4.26, and SPEED
- 16 GB VRAM troubleshooting and third-party license notices (MIT + Apache-2.0).
