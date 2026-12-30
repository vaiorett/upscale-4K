#!/usr/bin/env python3
"""Build and security-audit a portable Agent Skill archive for Agensi.io and agentskills.io.

Outputs dist/upscale-4k-skill.zip by default. Fails hard if any schema, license,
path-leak, weight-file, or security check fails.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skills" / "upscale-4k"
SKILL_NAME = "upscale-4k"

FORBIDDEN_SUFFIXES = {".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".onnx", ".gguf", ".pkl", ".mp4", ".mov", ".mkv"}
FORBIDDEN_NAMES = {"COPYING", "COPYING.LESSER", ".DS_Store"}

SECURITY_PATTERNS = [
    (re.compile(r"/home/[a-zA-Z0-9._-]+"), "Hardcoded Linux home path"),
    (re.compile(r"/Users/[a-zA-Z0-9._-]+"), "Hardcoded macOS home path"),
    (re.compile(r"C:\\\\Users\\\\"), "Hardcoded Windows home path"),
    (re.compile(r"\b(gho_|ghp_|sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})"), "Possible secret or API token"),
    (re.compile(r"shell\s*=\s*True"), "subprocess shell=True"),
    (re.compile(r"\bos\.system\s*\("), "os.system() call"),
    (re.compile(r"\b(eval|exec)\s*\("), "Dynamic eval/exec call"),
    (re.compile(r"curl[^\n]*\|\s*(ba)?sh"), "Piped remote shell execution"),
]


def parse_frontmatter(text: str) -> dict[str, object]:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if not m:
        raise ValueError("SKILL.md is missing YAML frontmatter delimited by ---.")
    raw = m.group(1)
    result: dict[str, object] = {}
    current_map: dict[str, str] | None = None
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("  ") and current_map is not None:
            k, _, v = line.strip().partition(":")
            current_map[k.strip()] = v.strip().strip('"').strip("'")
        else:
            k, _, v = line.partition(":")
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if val == "":
                current_map = {}
                result[key] = current_map
            else:
                current_map = None
                result[key] = val
    return result


def validate_frontmatter(fm: dict[str, object]) -> None:
    name = str(fm.get("name", ""))
    desc = str(fm.get("description", ""))
    compat = str(fm.get("compatibility", ""))
    meta = fm.get("metadata") if isinstance(fm.get("metadata"), dict) else {}

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}[a-z0-9]?", name):
        raise ValueError(f"Invalid skill name in frontmatter: {name!r}")
    if name != SKILL_NAME:
        raise ValueError(f"Skill name {name!r} must match folder name {SKILL_NAME!r}.")
    if not desc or len(desc) > 1024:
        raise ValueError(f"Description must be 1..1024 chars (got {len(desc)}).")
    if len(compat) > 500:
        raise ValueError(f"Compatibility must be <= 500 chars (got {len(compat)}).")
    if meta.get("author") != "vaiorett":
        raise ValueError(f"Expected metadata.author == 'vaiorett', got {meta.get('author')!r}.")


def collect_files() -> list[tuple[Path, str]]:
    if not SKILL_DIR.is_dir():
        raise FileNotFoundError(f"Skill directory not found: {SKILL_DIR}")
    entries: list[tuple[Path, str]] = []
    for path in sorted(SKILL_DIR.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        rel = path.relative_to(SKILL_DIR).as_posix()
        entries.append((path, f"{SKILL_NAME}/{rel}"))
    for legal in ("LICENSE", "NOTICE.md"):
        src = ROOT / legal
        if not src.is_file():
            raise FileNotFoundError(f"Required license file missing: {src}")
        entries.append((src, f"{SKILL_NAME}/{legal}"))
    return entries


def audit_entries(entries: list[tuple[Path, str]]) -> None:
    issues: list[str] = []
    arcnames = {arc for _, arc in entries}
    if f"{SKILL_NAME}/SKILL.md" not in arcnames:
        issues.append("Missing required SKILL.md")

    total_bytes = 0
    for src, arc in entries:
        total_bytes += src.stat().st_size
        if src.suffix.lower() in FORBIDDEN_SUFFIXES:
            issues.append(f"Forbidden binary/weight file: {arc}")
        if src.name in FORBIDDEN_NAMES:
            issues.append(f"Forbidden legacy file: {arc}")
        text = src.read_text(encoding="utf-8")
        if arc == f"{SKILL_NAME}/SKILL.md":
            try:
                validate_frontmatter(parse_frontmatter(text))
            except Exception as exc:
                issues.append(f"Frontmatter error: {exc}")
        if src.suffix == ".py":
            try:
                ast.parse(text, filename=arc)
            except SyntaxError as exc:
                issues.append(f"Python syntax error in {arc}: {exc}")
        for pat, label in SECURITY_PATTERNS:
            if pat.search(text):
                issues.append(f"Security/privacy check failed ({label}) in {arc}")

    if total_bytes > 200 * 1024:
        issues.append(f"Archive source payload too large ({total_bytes} bytes > 200 KiB)")

    if issues:
        raise RuntimeError("Skill packaging audit failed:\n- " + "\n- ".join(issues))


def build_zip(out_path: Path) -> None:
    entries = collect_files()
    audit_entries(entries)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in entries:
            info = zipfile.ZipInfo(arc)
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if src.suffix == ".py" else 0o644
            info.external_attr = (0o100000 | mode) << 16
            zf.writestr(info, src.read_bytes())
    print(f"PASS  Audited {len(entries)} files -> {out_path} ({out_path.stat().st_size:,} bytes)")
    for _, arc in entries:
        print(f"  - {arc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and build the upscale-4K Agent Skill zip.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dist" / "upscale-4k-skill.zip",
        help="Destination zip path (default: dist/upscale-4k-skill.zip).",
    )
    args = parser.parse_args()
    build_zip(args.out.expanduser().resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
