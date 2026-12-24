#!/usr/bin/env python3
"""Download and verify all official model checkpoints for upscale-4K.

No model weights are bundled in this Git repository. All files are fetched
directly from their upstream Hugging Face repositories and verified by SHA-256.
"""
import argparse
import concurrent.futures as futures
import hashlib
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
TEMPORAL_DIR = ROOT / "temporal" / "checkpoints"
MODELS_DIR = ROOT / "models"

RECAVSR_REV = "9c874580eedeea516f31ee1f7c562a311dbf9cf7"
RECAVSR_BASE = f"https://huggingface.co/kopper/ReCaVSR/resolve/{RECAVSR_REV}/"
RECAVSR_FILES = {
    "prompt.safetensors": (
        RECAVSR_BASE + "prompt.safetensors",
        4194392,
        "325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5",
    ),
    "flashdecoder.safetensors": (
        RECAVSR_BASE + "flashdecoder.safetensors",
        228723776,
        "f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8",
    ),
    "transformer.safetensors": (
        RECAVSR_BASE + "transformer.safetensors",
        10603673624,
        "a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae",
    ),
}

RIFE_REV = "aa7009be4d1471ea0bac91d6fe4d7e4b637cbbfc"
RIFE_SPEC = (
    f"https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/{RIFE_REV}/frame_interpolation/rife_v4.26.safetensors",
    22674688,
    "151874592c877740e5db11522f4514df569eeafb0a0fcb2696f16e9e8d317c94",
)

SPEED_REV = "06525dc071b4f18e822cf55d25ed6bfa858d4544"
SPEED_PT_SPEC = (
    f"https://huggingface.co/bbldCVer-hf/SPEED/resolve/{SPEED_REV}/speed.pt",
    468610980,
    "abd078f6a1135a84e13f0003e996d121d4adc2c41adf5f67d933c76c958243cd",
)
SPEED_SAFETENSORS_SHA = "bbc6c4e46f3d65d43ba63b46e131567d111330f4d69351538f3e4a09682e1eea"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(dest: Path, url: str, size: int, expected_sha: str, chunk: int = 64 * 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == expected_sha:
        print(f"OK      {dest.relative_to(ROOT)}", flush=True)
        return
    partial = dest.with_name(dest.name + ".partial")
    parts = dest.with_name(dest.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)

    def get(start: int) -> Path:
        end = min(start + chunk, size) - 1
        part = parts / str(start)
        target = end - start + 1
        for attempt in range(16):
            pos = part.stat().st_size if part.exists() else 0
            if pos == target:
                return part
            if pos > target:
                raise ValueError(f"Invalid range size: {part}")
            cmd = [
                "curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
                "--connect-timeout", "25", "--max-time", "300",
                "--speed-limit", "2048", "--speed-time", "45",
                "--range", f"{start + pos}-{end}", url,
            ]
            with part.open("ab") as f:
                code = subprocess.call(cmd, stdout=f)
            if not code and part.stat().st_size == target:
                return part
            time.sleep(min(12, 1 + attempt * 2))
        raise RuntimeError(f"Download failed for {dest.name} at offset {start}")

    offsets = list(range(0, size, chunk))
    t0 = time.monotonic()
    with futures.ThreadPoolExecutor(max_workers=min(10, len(offsets))) as pool:
        jobs = [pool.submit(get, x) for x in offsets]
        for i, job in enumerate(futures.as_completed(jobs), 1):
            job.result()
            if i <= 3 or i % 8 == 0 or i == len(offsets):
                print(f"FETCH   {dest.name}  {i}/{len(offsets)}  ({time.monotonic() - t0:.1f}s)", flush=True)

    with partial.open("wb") as dst:
        for off in offsets:
            with (parts / str(off)).open("rb") as src:
                while block := src.read(4 * 1024 * 1024):
                    dst.write(block)
    if sha256(partial) != expected_sha:
        raise ValueError(f"{dest.name} SHA-256 mismatch")
    os.replace(partial, dest)
    for off in offsets:
        (parts / str(off)).unlink()
    parts.rmdir()
    print(f"SAVED   {dest.relative_to(ROOT)}", flush=True)


class _Metadata:
    pass


def verify_speed_safetensors(path: Path) -> bool:
    if not path.is_file():
        return False
    if sha256(path) == SPEED_SAFETENSORS_SHA:
        return True
    try:
        import torch
        from safetensors.torch import load_file
        from speed_vfi import SpeedDiT

        state = load_file(str(path))
        with torch.device("meta"):
            model = SpeedDiT()
        model.load_state_dict(state, strict=True, assign=True)
        return True
    except Exception:
        return False


def convert_speed(src_pt: Path, dst_safetensors: Path, keep_pt: bool) -> None:
    if sha256(src_pt) != SPEED_PT_SPEC[2]:
        raise ValueError("SPEED speed.pt SHA-256 mismatch")
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError(
            "Converting speed.pt to speed.safetensors requires torch and safetensors.\n"
            "Run with: temporal/.venv/bin/python -B download_models.py --only speed"
        ) from exc
    sys.path.insert(0, str(ROOT))
    from speed_vfi import SpeedDiT

    config_types = [
        "base.Metadata",
        "base.ContainerMetadata",
        "nodes.AnyNode",
        "dictconfig.DictConfig",
        "listconfig.ListConfig",
    ]
    safe = [list, dict, int, defaultdict, Any] + [(_Metadata, "omegaconf." + n) for n in config_types]
    with torch.serialization.safe_globals(safe):
        data = torch.load(src_pt, map_location="cpu", weights_only=True, mmap=True)
    state = {k.removeprefix("module."): v for k, v in data.get("model", data).items()}
    with torch.device("meta"):
        model = SpeedDiT()
    model.load_state_dict(state, strict=True, assign=True)
    tmp = dst_safetensors.with_name(dst_safetensors.name + ".partial")
    save_file(state, str(tmp))
    os.replace(tmp, dst_safetensors)
    if not keep_pt:
        src_pt.unlink(missing_ok=True)
    print(f"SAVED   {dst_safetensors.relative_to(ROOT)} ({len(state)} tensors)", flush=True)


def run_verify(targets: set[str]) -> int:
    missing = 0
    if "recavsr" in targets:
        for name, (_, size, expected_sha) in RECAVSR_FILES.items():
            p = TEMPORAL_DIR / name
            ok = p.is_file() and p.stat().st_size == size and sha256(p) == expected_sha
            print(f"{'OK     ' if ok else 'MISSING'} {p.relative_to(ROOT)}", flush=True)
            missing += int(not ok)
    if "rife" in targets:
        p = MODELS_DIR / "rife.safetensors"
        _, size, expected_sha = RIFE_SPEC
        ok = p.is_file() and p.stat().st_size == size and sha256(p) == expected_sha
        print(f"{'OK     ' if ok else 'MISSING'} {p.relative_to(ROOT)}", flush=True)
        missing += int(not ok)
    if "speed" in targets:
        p = MODELS_DIR / "speed.safetensors"
        ok = verify_speed_safetensors(p)
        print(f"{'OK     ' if ok else 'MISSING'} {p.relative_to(ROOT)}", flush=True)
        missing += int(not ok)
    return int(bool(missing))


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official model weights for upscale-4K.")
    parser.add_argument(
        "--only",
        choices=("all", "recavsr", "rife", "speed"),
        default="all",
        help="Which model group to download/verify (default: all).",
    )
    parser.add_argument("--verify", action="store_true", help="Verify local weights without downloading.")
    parser.add_argument("--keep-pt", action="store_true", help="Keep models/speed.pt after converting to safetensors.")
    args = parser.parse_args()

    targets = {"recavsr", "rife", "speed"} if args.only == "all" else {args.only}
    if args.verify:
        return run_verify(targets)

    if "recavsr" in targets:
        with futures.ThreadPoolExecutor(max_workers=3) as group:
            jobs = [
                group.submit(fetch, TEMPORAL_DIR / name, url, size, digest)
                for name, (url, size, digest) in RECAVSR_FILES.items()
            ]
            for job in jobs:
                job.result()

    if "rife" in targets:
        url, size, digest = RIFE_SPEC
        fetch(MODELS_DIR / "rife.safetensors", url, size, digest, chunk=8 * 1024 * 1024)

    if "speed" in targets:
        dst = MODELS_DIR / "speed.safetensors"
        if verify_speed_safetensors(dst):
            print(f"OK      {dst.relative_to(ROOT)}", flush=True)
        else:
            url, size, digest = SPEED_PT_SPEC
            src_pt = MODELS_DIR / "speed.pt"
            fetch(src_pt, url, size, digest, chunk=16 * 1024 * 1024)
            convert_speed(src_pt, dst, keep_pt=args.keep_pt)

    return 0


if __name__ == "__main__":
    sys.exit(main())
