#!/usr/bin/env python3
"""Visual QA, 1:1 crop comparison, hero-frame extraction, and export verification.

Pure Python standard library + ffmpeg/ffprobe. Works on Linux, macOS, and Windows.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess as sp
import sys
from fractions import Fraction
from pathlib import Path


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required in PATH.")


def probe(path: Path) -> dict:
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
        raise RuntimeError((res.stderr or "ffprobe failed").strip()[-300:])
    data = json.loads(res.stdout)
    vids = [
        s for s in data.get("streams", [])
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    if not vids:
        raise RuntimeError(f"No video stream in {path}")
    v = vids[0]
    w, h = int(v["width"]), int(v["height"])
    for side in v.get("side_data_list", []):
        if abs(int(side.get("rotation", 0))) % 180 == 90:
            w, h = h, w
    avg = v.get("avg_frame_rate", "0/0")
    rate = Fraction(avg if avg not in {"0/0", "0/1"} else v.get("r_frame_rate", "24/1"))
    audio = next((s.get("codec_name", "") for s in data.get("streams", []) if s.get("codec_type") == "audio"), "")
    return {
        "width": w,
        "height": h,
        "rate": rate,
        "fps": round(float(rate), 3),
        "duration": float(v.get("duration") or data.get("format", {}).get("duration") or 0.0),
        "frames": int(v.get("nb_frames") or 0),
        "audio": audio,
        "colorspace": v.get("color_space", ""),
        "transfer": v.get("color_transfer", ""),
        "primaries": v.get("color_primaries", ""),
        "range": v.get("color_range", ""),
        "stream": int(v["index"]),
    }


def cmd_extract(args: argparse.Namespace) -> int:
    src = args.video.expanduser().resolve()
    info = probe(src)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    times = args.times or [round(min(info["duration"] / 2.0, 1.5), 3)]
    saved = []
    for t in times:
        clamped = max(0.0, min(t, max(0.0, info["duration"] - 0.05)))
        out_path = out_dir / f"{src.stem}_t{clamped:.2f}s.png"
        sp.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-ss",
                f"{clamped:.6f}",
                "-protocol_whitelist",
                "file",
                "-i",
                str(src),
                "-map",
                f"0:{info['stream']}",
                "-frames:v",
                "1",
                "-y",
                str(out_path),
            ],
            check=True,
        )
        saved.append({"time_sec": clamped, "path": str(out_path)})
    print(json.dumps({"ok": True, "source": str(src), "frames": saved}, indent=2, ensure_ascii=False))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    src = args.source.expanduser().resolve()
    enh = args.enhanced.expanduser().resolve()
    s_info = probe(src)
    e_info = probe(enh)
    ew, eh = e_info["width"], e_info["height"]
    t = args.time if args.time is not None else min(e_info["duration"] / 2.0, 1.5)
    t = max(0.0, min(t, max(0.0, min(s_info["duration"], e_info["duration"]) - 0.05)))

    if args.crop:
        parts = [int(p) for p in args.crop.split(":")]
        if len(parts) != 4:
            raise ValueError("--crop must be x:y:w:h")
        cx, cy, cw, ch = parts
    else:
        cw = min(args.crop_width, ew)
        ch = min(args.crop_height, eh)
        cx = max(0, (ew - cw) // 2)
        cy = max(0, (eh - ch) // 2)
    cw = max(2, min(cw, ew - cx))
    ch = max(2, min(ch, eh - cy))

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Build pixel-aligned 1:1 side-by-side PNG: Left = Bicubic baseline, Right = Enhanced output
    fc = (
        f"[0:{s_info['stream']}]scale={ew}:{eh}:flags=bicubic:param0=0.333333:param1=0.333333,"
        f"crop={cw}:{ch}:{cx}:{cy}[l];"
        f"[1:{e_info['stream']}]crop={cw}:{ch}:{cx}:{cy}[r];"
        f"[l][r]hstack,drawbox=x={cw - 1}:y=0:w=2:h=ih:color=white@0.8:t=fill[out]"
    )
    sp.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-ss",
            f"{t:.6f}",
            "-protocol_whitelist",
            "file",
            "-i",
            str(src),
            "-ss",
            f"{t:.6f}",
            "-protocol_whitelist",
            "file",
            "-i",
            str(enh),
            "-filter_complex",
            fc,
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-y",
            str(out_path),
        ],
        check=True,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "time_sec": round(t, 3),
                "crop_box": {"x": cx, "y": cy, "w": cw, "h": ch},
                "layout": "Left = Bicubic baseline | Right = Enhanced (1:1 native pixels)",
                "output": str(out_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    src = args.source.expanduser().resolve()
    out = args.output.expanduser().resolve()
    s = probe(src)
    o = probe(out)
    issues: list[str] = []

    if args.expected_height is not None:
        if args.expected_height == 0:
            exp_w, exp_h = s["width"], s["height"]
        else:
            k = args.expected_height / min(s["width"], s["height"])
            exp_w, exp_h = (2 * round(v * k / 2) for v in (s["width"], s["height"]))
        if (o["width"], o["height"]) != (exp_w, exp_h):
            issues.append(f"Dimensions mismatch: expected {exp_w}x{exp_h}, got {o['width']}x{o['height']}")

    if bool(s["audio"]) != bool(o["audio"]):
        issues.append(f"Audio stream mismatch: source={s['audio'] or 'none'}, output={o['audio'] or 'none'}")

    if args.expected_fps:
        exp_rate = s["rate"] * 2 if args.expected_fps == "2x" else Fraction(args.expected_fps)
    else:
        exp_rate = s["rate"]
    if abs(float(o["rate"] - exp_rate)) > 0.05:
        issues.append(f"Frame rate mismatch: expected {float(exp_rate):.3f}, got {float(o['rate']):.3f}")

    if not args.preview and not args.expected_fps and s["frames"] and o["frames"] and s["frames"] != o["frames"]:
        issues.append(f"Frame count mismatch: source={s['frames']}, output={o['frames']}")

    for key in ("colorspace", "transfer", "primaries"):
        if s[key] and s[key] != "unknown" and o[key] and o[key] != "unknown" and s[key] != o[key]:
            issues.append(f"Color {key} changed: {s[key]} -> {o[key]}")

    passed = len(issues) == 0
    print(
        json.dumps(
            {
                "passed": passed,
                "source": {k: v for k, v in s.items() if k != "rate"},
                "output": {k: v for k, v in o.items() if k != "rate"},
                "issues": issues,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if passed else 1


def main() -> int:
    require_ffmpeg()
    parser = argparse.ArgumentParser(description="Visual QA and verification helper for upscale-4K.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract lossless PNG hero frames.")
    p_ext.add_argument("video", type=Path)
    p_ext.add_argument("--times", nargs="+", type=float, help="Timestamps in seconds.")
    p_ext.add_argument("--out-dir", type=Path, required=True)
    p_ext.set_defaults(func=cmd_extract)

    p_cmp = sub.add_parser("compare", help="Create a 1:1 side-by-side comparison PNG.")
    p_cmp.add_argument("source", type=Path)
    p_cmp.add_argument("enhanced", type=Path)
    p_cmp.add_argument("--time", type=float, help="Timestamp in seconds.")
    p_cmp.add_argument("--crop", help="Optional x:y:w:h in enhanced pixel coordinates.")
    p_cmp.add_argument("--crop-width", type=int, default=960)
    p_cmp.add_argument("--crop-height", type=int, default=540)
    p_cmp.add_argument("--out", type=Path, required=True)
    p_cmp.set_defaults(func=cmd_compare)

    p_ver = sub.add_parser("verify", help="Verify output video dimensions, FPS, color tags, and audio.")
    p_ver.add_argument("source", type=Path)
    p_ver.add_argument("output", type=Path)
    p_ver.add_argument("--expected-height", type=int)
    p_ver.add_argument("--expected-fps", help="Expected fps (e.g. 2x, 48, 50, 60).")
    p_ver.add_argument("--preview", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
