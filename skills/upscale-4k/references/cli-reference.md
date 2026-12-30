# upscale-4K CLI, Model & Troubleshooting Reference

Load this reference when installing the full local GPU backend, checking official Hugging Face model URLs/checksums, or troubleshooting encoding/VRAM/color issues.

## 1. Local GPU Installation (Linux x86-64 + NVIDIA BF16 GPU)

Only run after explicit user approval (downloads ~10.6 GB of official weights):

```bash
git clone https://github.com/vaiorett/upscale-4K.git
cd upscale-4K
sh setup-temporal.sh
```

Individual model management via `download_models.py`:

```bash
# Verify local weights without downloading
temporal/.venv/bin/python -B download_models.py --verify

# Download specific groups (recavsr | rife | speed | all)
temporal/.venv/bin/python -B download_models.py --only recavsr
temporal/.venv/bin/python -B download_models.py --only rife
temporal/.venv/bin/python -B download_models.py --only speed
```

## 2. Official Upstream Model Weights (Not Bundled)

| Model | License | Size | Official Hugging Face URL | Target Path | SHA-256 |
| --- | --- | ---: | --- | --- | --- |
| ReCaVSR 5B Transformer | Apache-2.0 | 9.88 GiB | `https://huggingface.co/kopper/ReCaVSR/resolve/9c874580eedeea516f31ee1f7c562a311dbf9cf7/transformer.safetensors` | `temporal/checkpoints/transformer.safetensors` | `a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae` |
| ReCaVSR 5B FlashDecoder | Apache-2.0 | 218 MiB | `https://huggingface.co/kopper/ReCaVSR/resolve/9c874580eedeea516f31ee1f7c562a311dbf9cf7/flashdecoder.safetensors` | `temporal/checkpoints/flashdecoder.safetensors` | `f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8` |
| ReCaVSR 5B Prompt | Apache-2.0 | 4.0 MiB | `https://huggingface.co/kopper/ReCaVSR/resolve/9c874580eedeea516f31ee1f7c562a311dbf9cf7/prompt.safetensors` | `temporal/checkpoints/prompt.safetensors` | `325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5` |
| Practical-RIFE 4.26 | MIT | 21.6 MiB | `https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/aa7009be4d1471ea0bac91d6fe4d7e4b637cbbfc/frame_interpolation/rife_v4.26.safetensors` | `models/rife.safetensors` | `151874592c877740e5db11522f4514df569eeafb0a0fcb2696f16e9e8d317c94` |
| SPEED (2x diffusion VFI) | Apache-2.0 | 447 MiB | `https://huggingface.co/bbldCVer-hf/SPEED/resolve/06525dc071b4f18e822cf55d25ed6bfa858d4544/speed.pt` | Converted to `models/speed.safetensors` by `download_models.py --only speed` | `abd078f6a1135a84e13f0003e996d121d4adc2c41adf5f67d933c76c958243cd` (`speed.pt`) |

## 3. Complete `engine.py` CLI Reference

```bash
python3 -B engine.py <inputs...> \
  --model {fine,fine-plus,refine,recavsr} \
  --height {0,1080,1440,2160} \
  --mix 0..100 \
  [--fps {2x,48,50,60}] \
  [--method {rife,ffmpeg,speed}] \
  [--preview] \
  [--out-dir <path>]
```

Key technical behaviors:
- **Short edge sizing**: `--height` sets the short edge (portrait 720×1280 with `--height 2160` outputs 2160×3840). `--height 0` preserves original resolution (requires `--fps`).
- **Batch efficiency**: Passing multiple files or a folder at native FPS shares a single loaded ReCaVSR 5B process (`ModelBatch`) while resetting temporal state per clip and per tile. When `--fps` is enabled, the upscaler releases VRAM before running AI interpolation.
- **Encoding**: `fine`, `fine-plus`, and `refine` encode H.264 `CRF 12`, `-preset medium -tune film`, TV-range `yuv420p`, preserving BT.709/source SDR tags. Classic `recavsr` uses `CRF 15` (or `14` with interpolation), `-preset fast`. Full exports stream-copy AAC audio; non-AAC audio and previews transcode to 192 kbps AAC.
- **Scratch budgets**:
  - 8s 24fps 720p → 4K `fine`: ~1.98 GiB temporary scratch (RGB input + gray luma output).
  - 4K 48fps CPU `refine`: ~0.37 GiB per second of video.
  - AI frame interpolation (`rife` / `speed`) buffers uncompressed 4:2:0 frames (~224 MB/s at 1080p 24→48 fps; ~4x at 4K).

## 4. Troubleshooting Quick Table

| Symptom / Error | Cause | Resolution |
| --- | --- | --- |
| `HDR 或廣色域素材` / HDR blocked | Input uses PQ/HLG transfer or BT.2020/P3 primaries | Ask user to tone-map to BT.709 SDR before running. |
| `影格數和片長不一致` | Variable frame rate (VFR) capture | Re-encode source to CFR (`-vsync cfr` / `-fps_mode cfr`) first. |
| `顯存剩餘 < 11.8 GiB` / CUDA OOM | Other GPU apps or oversized tile | Close desktop GPU apps, prefer `fine` over `fine-plus`, or fall back to CPU `refine`. |
| Hair shimmering or harsh skin texture | `--mix` too high for noisy/soft source | Lower `--mix` from `85`/`100` to `60–75` and verify via `qa_frames.py compare`. |
| `SPEED 只支援兩倍幀率` | Non-2x target FPS chosen with `--method speed` | Use `--fps 2x` or switch `--method rife` / `ffmpeg`. |
| Offline regression check | Verify installation without GPU weights | Run `temporal/.venv/bin/python -B check_detail.py`. |

## 5. Third-Party Licenses & Attribution

- **upscale-4K / skill scripts**: MIT License (`vaiorett` and FlowBlend contributors)
- **ReCaVSR** (`kopperx/ReCaVSR`): Apache License 2.0
- **Practical-RIFE 4.26** (`hzwer/Practical-RIFE`, adapted via `LocalSR`): MIT License (see `NOTICE.md`)
- **SPEED** (`bbldCVer/SPEED`): Apache License 2.0
- **FFmpeg / libx264**: External system binaries invoked via CLI (not bundled).
