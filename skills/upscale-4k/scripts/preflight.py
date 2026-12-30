#!/usr/bin/env python3
"""Read-only environment, GPU, media, and scratch-space preflight for upscale-4K.

Uses Python standard library only. Never modifies input videos or downloads weights.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess as sp
import sys
from fractions import Fraction
from pathlib import Path

FORMATS = {".mp4", ".mov", ".mkv", ".m4v", ".webm"}
HEIGHTS = (0, 1080, 1440, 2160)

EXPECTED_WEIGHTS = {
    "recavsr": {
        "temporal/checkpoints/transformer.safetensors": 10603673624,
        "temporal/checkpoints/flashdecoder.safetensors": 228723776,
        "temporal/checkpoints/prompt.safetensors": 4194392,
    },
    "rife": {
        "models/rife.safetensors": 22674688,
    },
    "speed": {
        "models/speed.safetensors": 468549616,
    },
}

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}
WIDE_PRIMARIES = {"bt2020", "smpte432", "smpte431"}


def find_repo(explicit: Path | None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(explicit.expanduser().resolve())
    env_root = os.environ.get("UPSCALE_4K_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    here = Path(__file__).resolve()
    candidates.extend([here.parents[3] if len(here.parents) > 3 else here.parent, Path.cwd()])
    for cand in candidates:
        if (cand / "engine.py").is_file() and (cand / "detail.py").is_file():
            return cand
    return None


def probe_gpu() -> dict:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        res = sp.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
    if res.returncode != 0 or not res.stdout.strip():
        return {"available": False, "reason": (res.stderr or res.stdout).strip()[:240]}
    gpus = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            total_mib = float(parts[1])
            free_mib = float(parts[2])
        except ValueError:
            continue
        name = parts[0]
        bf16_likely = any(
            token in name.upper()
            for token in ("RTX 30", "RTX 40", "RTX 50", "A100", "A10", "A40", "A6000", "L4", "L40", "H100", "H200", "RTX A", "RTX PRO")
        )
        gpus.append(
            {
                "name": name,
                "vram_total_gib": round(total_mib / 1024.0, 2),
                "vram_free_gib": round(free_mib / 1024.0, 2),
                "driver_version": parts[3],
                "bf16_likely": bf16_likely,
            }
        )
    if not gpus:
        return {"available": False, "reason": "No parseable NVIDIA GPU reported"}
    best = max(gpus, key=lambda g: g["vram_free_gib"])
    return {"available": True, "primary": best, "gpus": gpus}


def check_repo_assets(repo: Path | None) -> dict:
    if repo is None:
        return {
            "found": False,
            "path": None,
            "venv_ready": False,
            "weights": {"recavsr": False, "rife": False, "speed": False},
            "missing_files": [],
        }
    venv_py = repo / "temporal" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    weights_ok: dict[str, bool] = {}
    missing: list[str] = []
    for group, mapping in EXPECTED_WEIGHTS.items():
        group_ok = True
        for rel, expected_size in mapping.items():
            p = repo / rel
            if not p.is_file():
                group_ok = False
                missing.append(rel)
            elif group != "speed" and p.stat().st_size != expected_size:
                group_ok = False
                missing.append(f"{rel} (size mismatch: {p.stat().st_size} != {expected_size})")
        weights_ok[group] = group_ok
    return {
        "found": True,
        "path": str(repo),
        "venv_ready": venv_py.is_file(),
        "weights": weights_ok,
        "missing_files": missing,
    }


def target_size(w: int, h: int, height: int) -> tuple[int, int]:
    if height == 0:
        return w, h
    k = height / min(w, h)
    return tuple(2 * round(x * k / 2) for x in (w, h))


def oversample_size(w: int, h: int, height: int) -> tuple[int, int]:
    dw, dh = target_size(w, h, height)
    if not height:
        return dw, dh
    scale = max(1.0, min(4 / 3, 4 * w / dw, 4 * h / dh, 6144 / max(dw, dh)))
    return tuple(2 * round(v * scale / 2) for v in (dw, dh))


def collect_inputs(items: list[str]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for item in items:
        p = Path(item).expanduser().resolve()
        files = sorted(p.iterdir()) if p.is_dir() else [p]
        for f in files:
            if f.is_file() and f.suffix.lower() in FORMATS and f not in seen:
                if p.is_dir() and (f.name.startswith(".") or ".upscale-" in f.name):
                    continue
                seen.add(f)
                out.append(f)
    return out


def probe_media(path: Path, height: int, fps_opt: str | None) -> dict:
    info: dict = {"path": str(path), "name": path.name, "ok": True, "blocking": [], "warnings": []}
    if not path.is_file():
        info["ok"] = False
        info["blocking"].append(f"File not found: {path}")
        return info
    res = sp.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=25,
    )
    if res.returncode != 0:
        info["ok"] = False
        info["blocking"].append((res.stderr or "ffprobe failed").strip()[-300:])
        return info
    data = json.loads(res.stdout)
    vids = [
        s for s in data.get("streams", [])
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    if not vids:
        info["ok"] = False
        info["blocking"].append("No video stream found.")
        return info
    v = vids[0]
    w, h = int(v["width"]), int(v["height"])
    for side in v.get("side_data_list", []):
        if abs(int(side.get("rotation", 0))) % 180 == 90:
            w, h = h, w
    sar = v.get("sample_aspect_ratio", "1:1")
    if sar not in {"1:1", "0:1", "N/A"}:
        info["ok"] = False
        info["blocking"].append(f"Non-square pixels (SAR={sar}); convert to 1:1 before upscaling.")
    cs = v.get("color_space", "bt709")
    trc = v.get("color_transfer", "")
    prim = v.get("color_primaries", "")
    if trc in HDR_TRANSFERS or "2020" in cs or prim in WIDE_PRIMARIES:
        info["ok"] = False
        info["blocking"].append(
            f"HDR or wide-gamut input detected (space={cs}, transfer={trc}, primaries={prim}). "
            "upscale-4K is SDR-only; tone-map to BT.709 SDR first."
        )
    avg_raw = v.get("avg_frame_rate", "0/0")
    r_raw = v.get("r_frame_rate", "24/1")
    rate = Fraction(avg_raw if avg_raw not in {"0/0", "0/1"} else r_raw)
    r_rate = Fraction(r_raw) if r_raw not in {"0/0", "0/1"} else rate
    if rate > 0 and r_rate > 0 and abs(float(rate - r_rate)) / float(rate) > 0.02:
        info["warnings"].append(
            f"Possible variable frame rate (avg={float(rate):.3f} fps vs r_frame_rate={float(r_rate):.3f} fps). "
            "Convert to CFR if frame-count verification fails."
        )
    duration = float(v.get("duration") or data.get("format", {}).get("duration") or 0.0)
    frames = int(v.get("nb_frames") or round(duration * float(rate)) or 0)
    audio = next((s.get("codec_name", "") for s in data.get("streams", []) if s.get("codec_type") == "audio"), "")
    dw, dh = target_size(w, h, height)
    if max(dw, dh) > 8192:
        info["ok"] = False
        info["blocking"].append(f"Target dimensions {dw}x{dh} exceed 8192px safety limit.")
    sw, sh = oversample_size(w, h, height)
    # Latest engine.py stores RGB input + gray luma output for AI modes, and gray luma in-place for refine.
    ai_scratch_bytes = frames * (w * h * 3 + dw * dh)
    plus_scratch_bytes = frames * max(w * h * 3 + sw * sh, sw * sh + dw * dh)
    refine_scratch_bytes = frames * dw * dh
    vfi_extra_bytes = 0
    target_fps = None
    if fps_opt and fps_opt != "none":
        target_fps = rate * 2 if fps_opt == "2x" else Fraction(fps_opt)
        if target_fps <= rate:
            info["warnings"].append(f"Requested fps ({float(target_fps):g}) is not higher than source ({float(rate):g}).")
        else:
            out_frames = round(frames * target_fps / rate)
            vfi_extra_bytes = (frames + out_frames) * dw * dh * 3 // 2
    info.update(
        {
            "width": w,
            "height": h,
            "target_size": [dw, dh],
            "oversample_size": [sw, sh],
            "fps": round(float(rate), 3),
            "duration_sec": round(duration, 2),
            "frames": frames,
            "audio": audio or "none",
            "color": {"space": cs, "transfer": trc or "unknown", "primaries": prim or "unknown"},
            "scratch_estimate_gib": {
                "ai_fine": round((ai_scratch_bytes + vfi_extra_bytes) / 2**30, 2),
                "ai_fine_plus": round((plus_scratch_bytes + vfi_extra_bytes) / 2**30, 2),
                "cpu_refine": round((refine_scratch_bytes + vfi_extra_bytes) / 2**30, 2),
            },
        }
    )
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight check for upscale-4K Agent Skill.")
    parser.add_argument("inputs", nargs="*", help="Optional input video files or folders.")
    parser.add_argument("--repo", type=Path, help="Path to local upscale-4K repository.")
    parser.add_argument("--height", type=int, choices=HEIGHTS, default=2160)
    parser.add_argument("--model", choices=("auto", "fine", "fine-plus", "refine", "recavsr"), default="auto")
    parser.add_argument("--fps", choices=("none", "2x", "48", "50", "60"), default="none")
    parser.add_argument("--out-dir", type=Path, help="Intended output directory (for disk space check).")
    args = parser.parse_args()

    sys_name = platform.system()
    arch = platform.machine()
    tools = {name: bool(shutil.which(name)) for name in ("ffmpeg", "ffprobe", "uv", "curl")}
    gpu = probe_gpu()
    repo_path = find_repo(args.repo)
    repo = check_repo_assets(repo_path)

    blocking: list[str] = []
    warnings: list[str] = []
    if not tools["ffmpeg"] or not tools["ffprobe"]:
        blocking.append("Missing ffmpeg or ffprobe in PATH. Install FFmpeg with libx264 first.")

    # Determine execution tier
    linux_x64 = sys_name == "Linux" and arch in {"x86_64", "amd64"}
    vram_free = gpu.get("primary", {}).get("vram_free_gib", 0.0) if gpu.get("available") else 0.0
    bf16_ok = gpu.get("primary", {}).get("bf16_likely", False) if gpu.get("available") else False

    gpu_capable = linux_x64 and gpu.get("available") and bf16_ok and vram_free >= 11.8
    if gpu_capable and repo["found"] and repo["venv_ready"] and repo["weights"]["recavsr"]:
        tier = "tier1_local_gpu_ready"
    elif gpu_capable:
        tier = "tier1_local_gpu_needs_setup"
        warnings.append(
            "Compatible NVIDIA GPU detected, but local upscale-4K runtime or ReCaVSR weights (~10.6 GB) "
            "are not installed yet. Ask the user before running setup-temporal.sh or download_models.py."
        )
    else:
        tier = "tier2_local_cpu_only"
        if sys_name != "Linux":
            warnings.append(
                f"Host OS is {sys_name} ({arch}). Local ReCaVSR 5B CUDA inference requires Linux x86-64 + "
                "NVIDIA BF16 GPU (>=12-16 GiB VRAM). Use bundled cross-platform CPU refinement (scripts/cpu_upscale.py) "
                "or optional user-approved cloud tools."
            )
        elif not gpu.get("available"):
            warnings.append("No NVIDIA GPU detected. Use local CPU refinement (--model refine / cpu_upscale.py) or optional cloud tools.")
        elif vram_free < 11.8:
            warnings.append(
                f"Free VRAM is {vram_free:.2f} GiB (< 11.8 GiB minimum for ReCaVSR 5B). "
                "Close GPU apps or fall back to CPU refinement."
            )

    media_list: list[dict] = []
    if args.inputs and tools["ffprobe"]:
        paths = collect_inputs(args.inputs)
        if not paths:
            blocking.append("No supported video files found in inputs (mp4, mov, mkv, m4v, webm).")
        for p in paths:
            m = probe_media(p, args.height, args.fps)
            media_list.append(m)
            if not m["ok"]:
                blocking.extend(f"{m['name']}: {err}" for err in m["blocking"])
            warnings.extend(f"{m['name']}: {w}" for w in m["warnings"])

    disk_target = args.out_dir.expanduser().resolve() if args.out_dir else (
        Path(media_list[0]["path"]).parent if media_list else Path.cwd()
    )
    disk_probe_path = disk_target if disk_target.exists() else disk_target.parent
    disk_free_gib = round(shutil.disk_usage(disk_probe_path).free / 2**30, 2) if disk_probe_path.exists() else None

    # Model recommendation
    ok_short_edges = [min(m.get("width", 0), m.get("height", 0)) for m in media_list if m.get("ok")]
    if args.model != "auto":
        rec_model = args.model
    elif tier == "tier1_local_gpu_ready":
        if ok_short_edges and min(ok_short_edges) >= 2160:
            rec_model = "refine"
        else:
            rec_model = "fine"
    else:
        rec_model = "refine"

    if args.fps != "none":
        if tier == "tier1_local_gpu_ready" and repo["weights"].get("rife"):
            rec_method = "rife"
        else:
            rec_method = "ffmpeg"
    else:
        rec_method = None

    if disk_free_gib is not None and media_list:
        key = "ai_fine_plus" if rec_model == "fine-plus" else ("ai_fine" if rec_model in {"fine", "recavsr"} else "cpu_refine")
        peak_need = max((m.get("scratch_estimate_gib", {}).get(key, 0.0) for m in media_list if m.get("ok")), default=0.0)
        if peak_need > disk_free_gib * 0.90:
            blocking.append(
                f"Insufficient free disk space at {disk_probe_path}: need ~{peak_need:.2f} GiB scratch, "
                f"only {disk_free_gib:.2f} GiB free."
            )

    report = {
        "ok": len(blocking) == 0,
        "tier": tier,
        "platform": {"os": sys_name, "arch": arch, "python": platform.python_version()},
        "tools": tools,
        "gpu": gpu,
        "repo": repo,
        "disk": {"path": str(disk_probe_path), "free_gib": disk_free_gib},
        "recommendation": {
            "model": rec_model,
            "height": args.height,
            "mix": 85 if rec_model in {"fine", "fine-plus", "refine"} else 100,
            "fps": None if args.fps == "none" else args.fps,
            "method": rec_method,
            "workflow": "Always run a 3-second preview first, inspect 1:1 crops via qa_frames.py, then run full export.",
        },
        "media": media_list,
        "warnings": warnings,
        "blocking_issues": blocking,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
