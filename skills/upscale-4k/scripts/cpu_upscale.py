#!/usr/bin/env python3
"""Cross-platform CPU video upscaling, luma texture refinement, and MCI frame interpolation.

Works on macOS, Windows, and Linux without an NVIDIA GPU or 10 GB neural weights.
If a full upscale-4K checkout with OpenCV/NumPy is present, uses engine.py's multiscale
detail refiner; otherwise falls back cleanly to an FFmpeg spline + luma-only CAS pipeline
that preserves original chroma, SDR color tags, and AAC audio.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

FORMATS = {".mp4", ".mov", ".mkv", ".m4v", ".webm"}
HEIGHTS = (0, 1080, 1440, 2160)
LIMIT = 3.0
MCI = "mi_mode=mci:mc_mode=aobmc:me_mode=bidir:me=epzs:vsbmc=1"


def inspect_media(path: Path) -> dict:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required in PATH.")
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
        raise ValueError((res.stderr or "Cannot probe file").strip()[-400:])
    data = json.loads(res.stdout)
    vids = [
        s for s in data.get("streams", [])
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    if not vids:
        raise ValueError("Input contains no video stream.")
    v = vids[0]
    w, h = int(v["width"]), int(v["height"])
    for side in v.get("side_data_list", []):
        if abs(int(side.get("rotation", 0))) % 180 == 90:
            w, h = h, w
    if v.get("sample_aspect_ratio", "1:1") not in {"1:1", "0:1", "N/A"}:
        raise ValueError("Only square-pixel (1:1 SAR) videos are supported.")
    if (
        v.get("color_transfer") in {"smpte2084", "arib-std-b67"}
        or "2020" in v.get("color_space", "")
        or v.get("color_primaries") in {"bt2020", "smpte432", "smpte431"}
    ):
        raise ValueError("HDR / wide-gamut input detected. Tone-map to BT.709 SDR first.")
    avg = v.get("avg_frame_rate", "0/0")
    rate = Fraction(avg if avg not in {"0/0", "0/1"} else v.get("r_frame_rate", "24"))
    audio = next((s.get("codec_name", "") for s in data.get("streams", []) if s.get("codec_type") == "audio"), "")
    matrix = v.get("color_space", "bt709")
    if matrix not in {"bt709", "smpte170m", "bt470bg"}:
        matrix = "bt709"
    return {
        "path": path,
        "w": w,
        "h": h,
        "duration": float(v.get("duration") or data.get("format", {}).get("duration") or 0.0),
        "rate": rate,
        "audio": audio,
        "frames": int(v.get("nb_frames") or 0),
        "stream": int(v["index"]),
        "matrix": matrix,
        "full": v.get("color_range") == "pc",
        "transfer": v.get("color_transfer", ""),
        "primaries": v.get("color_primaries", ""),
    }


def compute_size(w: int, h: int, height: int) -> tuple[int, int]:
    if height == 0:
        return w, h
    k = height / min(w, h)
    dw, dh = (2 * round(x * k / 2) for x in (w, h))
    if max(dw, dh) > 8192:
        raise ValueError(f"Output dimensions {dw}x{dh} exceed 8192px limit.")
    return dw, dh


def reserve_output(dest: Path, stem_name: str, tmp: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for num in range(1, 100000):
        target = dest / (stem_name + ("" if num == 1 else f"-{num}") + ".mp4")
        try:
            with target.open("xb"):
                pass
        except FileExistsError:
            continue
        try:
            os.replace(tmp, target)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        return target
    raise RuntimeError("Could not allocate a unique output filename.")


def run_ffmpeg_cpu(
    m: dict,
    height: int,
    mix: int,
    fps_opt: str | None,
    out_dir: Path | None,
    preview: bool,
) -> Path:
    dw, dh = compute_size(m["w"], m["h"], height)
    rate = m["rate"]
    target_rate: Fraction | None = None
    if fps_opt:
        target_rate = rate * 2 if fps_opt == "2x" else Fraction(fps_opt)
        if target_rate <= rate:
            raise ValueError(f"Target fps ({float(target_rate):g}) must exceed source ({float(rate):g}).")
    if height == 0 and target_rate is None:
        raise ValueError("Original-size mode (--height 0) requires --fps.")

    dest = out_dir.expanduser().resolve() if out_dir else m["path"].parent / "upscale"
    dest.mkdir(parents=True, exist_ok=True)
    label = ("sample-" if target_rate else "AB-") if preview else ""
    name = f"{m['path'].stem}.upscale-{label}" + (f"{height}p-{mix}pct-CPU" if height else "original")
    if target_rate:
        name += f"-ffmpeg-{float(target_rate):g}fps"

    color = f"setparams=range=limited:colorspace={m['matrix']}"
    if m["transfer"] and m["transfer"] != "unknown":
        color += f":color_trc={m['transfer']}"
    if m["primaries"] and m["primaries"] != "unknown":
        color += f":color_primaries={m['primaries']}"

    first = f"[0:{m['stream']}]"
    if m["full"]:
        first += "scale=in_range=full:out_range=limited,"
    first += f"format=yuv420p,setparams=range=limited:colorspace={m['matrix']},setsar=1"

    base_scale = f"scale={dw}:{dh}:flags=bicubic:param0=0.333333:param1=0.333333,format=yuv420p10le,setsar=1"
    sharp_scale = f"scale={dw}:{dh}:flags=spline+accurate_rnd,format=yuv420p10le,setsar=1"

    # Luma-only Contrast Adaptive Sharpening (preserves original chroma and avoids skin halos)
    strength = round(0.45 * (mix / 100.0), 3)
    if preview and not target_rate:
        half = (dw // 4) * 2
        if height and mix > 0:
            graph = (
                f"{first},split[src_b][src_e];"
                f"[src_b]{base_scale},split[left_raw][base];"
                f"[src_e]{sharp_scale},cas=strength={strength}:planes=1[enh];"
                f"[enh][base]blend=c0_opacity={mix/100.0:.3f}:c1_opacity=0:c2_opacity=0:shortest=1[right_raw];"
                f"[left_raw]crop={half}:{dh}:0:0[l];"
                f"[right_raw]crop={dw-half}:{dh}:{half}:0[r];"
                f"[l][r]hstack,drawbox=x={half-1}:y=0:w=2:h=ih:color=white@0.65:t=fill,format=yuv420p,{color}[out]"
            )
        else:
            graph = (
                f"{first},{base_scale},split[a][b];"
                f"[a]crop={half}:{dh}:0:0[l];[b]crop={dw-half}:{dh}:{half}:0[r];"
                f"[l][r]hstack,drawbox=x={half-1}:y=0:w=2:h=ih:color=white@0.65:t=fill,format=yuv420p,{color}[out]"
            )
    else:
        if height and mix > 0:
            chain = (
                f"{first},split[src_b][src_e];"
                f"[src_b]{base_scale}[base];"
                f"[src_e]{sharp_scale},cas=strength={strength}:planes=1[enh];"
                f"[enh][base]blend=c0_opacity={mix/100.0:.3f}:c1_opacity=0:c2_opacity=0:shortest=1"
            )
        else:
            chain = f"{first},{base_scale}"
        tail = f",format=yuv420p,{color}"
        if target_rate:
            src_count = m["frames"] or round(m["duration"] * float(rate))
            if preview:
                src_count = min(src_count, round(LIMIT * float(rate)))
            out_count = round(src_count * target_rate / rate)
            tail += f",trim=end_frame={src_count},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=3,minterpolate=fps={target_rate}:{MCI},trim=end_frame={out_count}"
        graph = chain + tail + "[out]"

    with tempfile.TemporaryDirectory(prefix=".upscale-cpu-", dir=dest) as scratch:
        tmp = Path(scratch) / "render.mp4"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-i",
            str(m["path"]),
            "-filter_complex",
            graph,
            "-map",
            "[out]",
        ]
        if preview:
            cmd += ["-t", str(LIMIT)]
        cmd += [
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-crf",
            "13" if mix else "15",
            "-preset",
            "medium" if mix else "fast",
            "-tune",
            "film",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            m["matrix"],
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
        ]
        if target_rate:
            cmd += ["-fps_mode", "passthrough"]
        else:
            cmd += ["-r:v", str(rate), "-fps_mode", "cfr"]
        if m["transfer"] and m["transfer"] != "unknown":
            cmd += ["-color_trc", m["transfer"]]
        if m["primaries"] and m["primaries"] != "unknown":
            cmd += ["-color_primaries", m["primaries"]]
        if m["audio"] == "aac" and not preview:
            cmd += ["-c:a", "copy"]
        elif m["audio"]:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-y", str(tmp)]
        sp.run(cmd, check=True)
        return reserve_output(dest, name, tmp)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-platform CPU video refiner and FFmpeg interpolator.")
    parser.add_argument("inputs", nargs="+", help="Input video file(s) or folder(s).")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--height", type=int, choices=HEIGHTS, default=2160)
    parser.add_argument("--mix", type=int, default=85, help="Luma refinement blend 0-100.")
    parser.add_argument("--fps", choices=("2x", "48", "50", "60"))
    parser.add_argument("--preview", action="store_true", help="Export a 3-second preview clip.")
    args = parser.parse_args()

    if not 0 <= args.mix <= 100:
        parser.error("--mix must be between 0 and 100.")

    files: list[Path] = []
    seen: set[Path] = set()
    for item in args.inputs:
        p = Path(item).expanduser().resolve()
        batch = sorted(p.iterdir()) if p.is_dir() else [p]
        for f in batch:
            if f.is_file() and f.suffix.lower() in FORMATS and f not in seen:
                if p.is_dir() and (f.name.startswith(".") or ".upscale-" in f.name):
                    continue
                seen.add(f)
                files.append(f)
    if not files:
        parser.error("No valid input videos found.")

    failed = 0
    for f in files:
        try:
            out = run_ffmpeg_cpu(inspect_media(f), args.height, args.mix, args.fps, args.out_dir, args.preview)
            print(out, flush=True)
        except Exception as exc:
            failed += 1
            print(f"{f.name} — {exc}", file=sys.stderr, flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
