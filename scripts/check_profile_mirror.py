#!/usr/bin/env python3
"""Lightweight structural mirror & governance guard for .github org profiles."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE_RE = re.compile(r"^\s*(```|~~~)")
HEADING_RE = re.compile(r"^(#{1,6})\s+\S")
TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def _extract_structure(md_path: Path) -> tuple[list[int], list[int]]:
    """Return heading levels and per-table data-row counts outside fenced code blocks."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    headings: list[int] = []
    tables: list[int] = []
    in_fence = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if FENCE_RE.match(line):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence:
            i += 1
            continue
        hm = HEADING_RE.match(line)
        if hm:
            headings.append(len(hm.group(1)))
            i += 1
            continue
        if "|" in line and i + 1 < len(lines) and TABLE_SEP_RE.match(lines[i + 1]):
            i += 2
            rows = 0
            while i < len(lines) and "|" in lines[i] and lines[i].strip() and not FENCE_RE.match(lines[i]):
                rows += 1
                i += 1
            tables.append(rows)
            continue
        i += 1
    return headings, tables


def main() -> int:
    errors: list[str] = []
    zh = ROOT / "profile/README.md"
    en = ROOT / "profile/README_EN.md"
    for p in (zh, en):
        if not p.exists():
            errors.append(f"missing profile file: {p.relative_to(ROOT)}")

    if not errors:
        zh_h, zh_t = _extract_structure(zh)
        en_h, en_t = _extract_structure(en)
        if zh_h != en_h:
            errors.append(f"heading level mismatch: README.md={zh_h} vs README_EN.md={en_h}")
        if zh_t != en_t:
            errors.append(f"table count/row mismatch: README.md={zh_t} vs README_EN.md={en_t}")

    agents = ROOT / "AGENTS.md"
    claude = ROOT / "CLAUDE.md"
    if not agents.exists():
        errors.append("missing AGENTS.md")
    else:
        size = agents.stat().st_size
        if size > 4096:
            errors.append(f"AGENTS.md exceeds 4096 B cap ({size} B)")
        if "git rev-parse --show-superproject-working-tree" not in agents.read_text(encoding="utf-8"):
            errors.append("AGENTS.md missing upward superproject check")
    if not claude.is_symlink() or claude.resolve() != agents.resolve():
        errors.append("CLAUDE.md must be a symlink to AGENTS.md")

    if errors:
        print("FAIL:\n- " + "\n- ".join(errors), file=sys.stderr)
        return 1

    print(
        f"OK: profile/README.md & profile/README_EN.md mirrored "
        f"({len(zh_h)} headings, {len(zh_t)} tables, rows={zh_t})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
