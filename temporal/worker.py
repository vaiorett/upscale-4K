"""FlowBlend's local ReCaVSR adapter. The original runtime is in recavsr_infer/."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "checkpoints"
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  PYTORCH_ALLOC_CONF="expandable_segments:True",
                  TRITON_CACHE_DIR=str(ROOT / ".runtime" / "triton"),
                  TORCHINDUCTOR_CACHE_DIR=str(ROOT / ".runtime" / "torch"))
os.environ.pop("PYTHONPATH", None)


def status(value, text):
    print(f"progress={value:.6f} {text}", flush=True)


def aligned(n):
    return (n + 31) // 32 * 32


def slices(length, limit):
    """Return aligned tile starts and ends, plus overlap with the previous tile."""
    if length <= limit:
        return [(0, length, 0)]
    overlap = 128
    count = math.ceil((length - overlap) / (limit - overlap))
    stride = aligned(math.ceil((length - overlap) / count))
    total = aligned(length)
    width = min(limit, stride + overlap)
    starts = [min(i * stride, total - width) for i in range(count)]
    return [(x, min(x + width, length), starts[i - 1] + width - x if i else 0)
            for i, x in enumerate(starts)]


def edge(n):
    return 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32))


def feather(coverage, overlap):
    h, w = coverage.shape
    dy, dx, bottom, right = overlap
    # Normalise a separable cosine window against all tiles already written.
    # This also handles four tiles meeting at a single corner.
    y, x = np.ones((h, 1), np.float32), np.ones((1, w), np.float32)
    y[:dy, 0], x[0, :dx] = edge(dy), edge(dx)
    y[h-bottom:, 0] *= edge(bottom)[::-1]
    x[0, w-right:] *= edge(right)[::-1]
    amount = x * y
    coverage += amount
    return np.divide(amount, coverage, out=np.zeros_like(amount), where=coverage>0)


def luma(frame, coeff):
    return cv2.transform(frame.astype(np.float32), coeff)


def match_light(pred, guide):
    # Return the source's very low frequencies. No unsharp mask or edge enhancement.
    delta = guide - pred
    for _ in range(4):
        delta = cv2.pyrDown(delta)
    return pred + cv2.resize(delta, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_LINEAR)


def resize_tile(frame, bounds, shape, interpolation):
    """Crop before integer enlargement, keeping the full frame's pixel grid.

    Include two source pixels on each side for the cubic filter. Never stretch
    an arbitrary crop to a tile's size: that would shift the overlapping pixels.
    """
    top, bottom, left, right = bounds
    h, w = shape
    sh, sw = frame.shape[:2]
    scale = w // sw
    if (h, w) == (sh, sw):
        return frame[top:bottom, left:right]
    if scale >= 2 and (sh * scale, sw * scale) == (h, w):
        y = max(0, top // scale - 2)
        x = max(0, left // scale - 2)
        y2 = min(sh, (bottom + scale - 1) // scale + 2)
        x2 = min(sw, (right + scale - 1) // scale + 2)
        frame = frame[y:y2, x:x2]
        h, w = (y2-y) * scale, (x2-x) * scale
        top, bottom = top - y*scale, bottom - y*scale
        left, right = left - x*scale, right - x*scale
    enlarged = cv2.resize(frame, (w, h), interpolation=interpolation)
    return enlarged[top:bottom, left:right]


def input_block(source, bounds, shape, padded, block, device):
    ph, pw = padded
    batch = np.empty((block, ph, pw, 3), np.uint8)
    for i, frame in enumerate(source):
        tile = resize_tile(frame, bounds, shape, cv2.INTER_LINEAR)
        if tile.shape[:2] != (ph, pw):
            tile = cv2.copyMakeBorder(tile, 0, ph-tile.shape[0], 0, pw-tile.shape[1],
                                      cv2.BORDER_REFLECT_101)
        batch[i] = tile
    batch[len(source):] = batch[len(source)-1]
    return (torch.from_numpy(batch).permute(3, 0, 1, 2).unsqueeze(0)
            .to(device=device, dtype=torch.float32).div_(127.5).sub_(1))


def tile_pass(transformer, vae, frames, output, args, rect, alpha, progress, device):
    from recavsr_infer.runtime.decoder import create_decoder_session
    from recavsr_infer.runtime.flashdecoder import decode_block
    from recavsr_infer.video import block_schedule, rgb_uint8
    top, bottom, left, right = rect
    height, width = bottom-top, right-left
    ph, pw = transformer.height, transformer.width
    h, w = args.dest
    coefficients = [0.2126, 0.7152, 0.0722] if args.matrix == "bt709" else [0.299, 0.587, 0.114]
    coeff = np.array([coefficients], np.float32)
    decoder = create_decoder_session(vae)
    for start, valid, padded in block_schedule(len(frames)):
        x = input_block(frames[start:start+valid], rect, args.dest, (ph, pw), padded, device)
        # Shared noise at the same global coordinates also in overlapping areas.
        noise = torch.randn((1, transformer.model.config.in_channels, 6 if not start else 2,
                             aligned(h)//16, aligned(w)//16), generator=transformer.generator,
                            dtype=torch.float32, device=device)
        noise = noise[..., top//16:top//16+ph//16, left//16:left//16+pw//16].contiguous()
        latent = transformer.step(x, noise=noise)
        n = start
        for decoded in decode_block(decoder, latent, x):
            take = min(start + valid - n, decoded.shape[2])
            if not take:
                break
            if args.frame < 0 or n <= args.frame < n + take:
                first = n if args.frame < 0 else args.frame
                chunk = decoded[:, :, :take] if args.frame < 0 else decoded[:, :, first-n:first-n+1]
                rgb = rgb_uint8(chunk, height, width)
                del chunk
                for i, image in enumerate(rgb, first):
                    ref = resize_tile(frames[i], rect, args.dest, cv2.INTER_CUBIC)
                    y = match_light(luma(image, coeff), luma(ref, coeff))
                    pixels = 16.0 + y * (219.0 / 255.0)
                    dst = output[i if args.frame < 0 else 0, top:bottom, left:right]
                    if top or left:
                        pixels = pixels * alpha + dst * (1-alpha)
                    dst[:] = np.clip(np.rint(pixels), 16, 235).astype(np.uint8)
                if args.frame >= 0:
                    progress(len(frames))
                    return
            n += take
        if n != start+valid:
            raise RuntimeError("解碼器回傳的影格不足。")
        progress(n)
        del x, noise, latent, decoded


def run(models, frames, output, args, size, device):
    from recavsr_infer.runtime.transformer import TransformerSession
    model, vae, prompt = models
    transformer = None
    h, w = args.dest
    mh, mw = size if w >= h else size[::-1]
    rows, cols = slices(h, mh), slices(w, mw)
    total = len(rows)*len(cols)
    coverage = np.zeros((h, w), dtype=np.float32)
    for iy, (top, bottom, dy) in enumerate(rows):
        for ix, (left, right, dx) in enumerate(cols):
            index = iy * len(cols) + ix
            def update(n):
                part = f"區塊 {index+1}/{total}　" if total > 1 else ""
                status(.10 + .88 * (index + n / len(frames)) / total,
                       f"ReCaVSR 5B 已載入　{part}影格 {n}/{len(frames)}")
            update(0)
            overlap = (dy, dx, rows[iy+1][2] if iy+1<len(rows) else 0,
                       cols[ix+1][2] if ix+1<len(cols) else 0)
            alpha = feather(coverage[top:bottom, left:right], overlap)
            shape = aligned(bottom-top), aligned(right-left)
            if transformer is None or shape != (transformer.height, transformer.width):
                # Free the old geometry before allocating a different one.
                transformer = None
                transformer = TransformerSession(model, prompt, *shape, seed=42,
                                                 chunk_lq=args.chunk_lq)
            else:
                transformer.reset_state(seed=42)
            tile_pass(transformer, vae, frames, output, args, (top, bottom, left, right),
                      alpha, update, device)


def parse_job(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--src", nargs=2, type=int, required=True)
    parser.add_argument("--dest", nargs=2, type=int, required=True)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--frame", type=int, default=-1)
    parser.add_argument("--luma-only", action="store_true")
    parser.add_argument("--prefer-six", action="store_true")
    return parser.parse_args(argv)


def load_runtime():
    status(0, "正在啟動本機 ReCaVSR 5B…")
    global cv2, np, torch
    import cv2
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from recavsr_infer.runtime.decoder import load_decoder
    from recavsr_infer.weights import load_model
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("ReCaVSR 需要支援 BF16 的 NVIDIA 顯卡和相容的 CUDA 驅動。")
    device = torch.device("cuda:0")
    with torch.inference_mode(), torch.cuda.device(device):
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free < 11.8:
            raise RuntimeError(f"顯存剩餘 {free:.1f} GiB。請先關閉其他佔用顯卡的程式。")
        status(.02, f"載入 10.84 GB 模型　{torch.cuda.get_device_name(device)}")
        model = load_model(WEIGHTS, device=device)
        vae = load_decoder(WEIGHTS, device=device, decoder="flashdecoder",
                           checkpoint_path=WEIGHTS / "flashdecoder.safetensors")
        prompt = load_file(WEIGHTS / "prompt.safetensors")["positive"]
    return (model, vae, prompt), device


SIZES = [(1184, 1920), (1088, 1056), (704, 1024), (512, 704), (384, 512)]
_six_failed = False  # A queued process remembers only its own allocation failure.


def plans(args, free, gpu, failed):
    """Preserve normal plans except for the measured 720p to UHD Fine route."""
    first = 0 if free >= 14.75 else 1 if free >= 13.4 else 2 if free >= 12.6 else 3
    eligible = (getattr(args, "prefer_six", False) and "RTX 3080 Laptop" in gpu and
                tuple(args.src) == (720, 1280) and tuple(args.dest) == (2160, 3840))
    if eligible:
        first = max(1, first)
    regular = [(SIZES[first], False)] + [(s, True) for s in SIZES[first:]]
    # The probe peaked at 13.43 GiB reserved. Keep roughly 1 GiB of margin.
    if eligible and not failed and free >= 14.4:
        return [(SIZES[0], False)] + regular
    return regular


def run_job(models, device, args):
    global _six_failed
    started = time.perf_counter()
    count, rem = divmod(args.source.stat().st_size, math.prod(args.src)*3)
    if not count or rem or args.frame >= count:
        raise ValueError("這個位置沒有完整影格。請往前調整預覽時間。")
    frames = np.memmap(args.source, dtype=np.uint8, mode="r", shape=(count, *args.src, 3))
    h, w = args.dest
    # The GUI needs only studio-range Y. Keep the legacy standalone I420 stride.
    output = np.memmap(args.output, dtype=np.uint8, mode="w+",
                       shape=(count if args.frame < 0 else 1, h if args.luma_only else h*3//2, w))
    with torch.inference_mode(), torch.cuda.device(device):
        torch.cuda.reset_peak_memory_stats(device)
        # Include the model itself and reusable allocator blocks when comparing
        # with the original pre-load thresholds, also for a warm batch.
        free = (torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)) / 2**30
        attempts = plans(args, free, torch.cuda.get_device_name(device), _six_failed)
        for attempt, (size, chunk_lq) in enumerate(attempts):
            args.chunk_lq = chunk_lq
            try:
                run(models, frames, output, args, size, device)
                break
            except torch.cuda.OutOfMemoryError:
                next_plan = attempts[attempt+1] if attempt+1 < len(attempts) else None
                if size == SIZES[0] and next_plan == (SIZES[1], False):
                    _six_failed = True
                    status(.08, "6 區塊顯存不足，改用 12 區塊重新處理。")
                elif next_plan:
                    status(.08, "顯存不足，降低輸入投影峰值並重試…" if not chunk_lq else
                           "顯存不足，改用更小的重疊區塊重新處理…")
            gc.collect()
            torch.cuda.empty_cache()
        else:
            raise RuntimeError("顯存不足。請釋放顯存後重新試一次。")
        output.flush()
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        elapsed = time.perf_counter() - started
        mh, mw = size if w >= h else size[::-1]
        tiles = len(slices(h, mh)) * len(slices(w, mw))
        speed = f" · {count/elapsed:.3f} fps" if args.frame < 0 and elapsed > 0 else ""
        retry = f" · 重試 {attempt} 次" if attempt else ""
        status(1, f"重建 {tiles} 區塊 · {elapsed:.1f} 秒{speed} · PyTorch 峰值 {peak:.2f} GiB{retry}")


def main():
    if sys.argv[1:] != ["--batch"]:
        args = parse_job(sys.argv[1:])
        models, device = load_runtime()
        run_job(models, device, args)
        return

    # stdin is a private pipe from the queue. No server, no persistent cache.
    # Keep only frozen weights. All mutable video state is built per tile.
    models = None
    for line in sys.stdin:
        args = parse_job(json.loads(line))
        if models is None:
            models, device = load_runtime()
        else:
            status(.02, "沿用已載入的 ReCaVSR 5B，重新建立影格狀態…")
        run_job(models, device, args)
        print("job_done", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"{type(exc).__name__}　{exc}", file=sys.stderr, flush=True)
        raise

