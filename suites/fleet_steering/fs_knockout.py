#!/usr/bin/env python3
"""Knockout copies of the steering: every copy of one rule removed.

A rule that the steering states in several files cannot be tested by deleting
one copy: the others still steer, so the score does not move. A knockout copy
removes the rule from every markdown file under every root, so a case that
depends on that rule alone has nothing left to follow. `behave/rules.json`
holds each rule's text patterns:

- `lines`: a line that matches is dropped whole (a numbered rule heading, a
  section title).
- `sentences`: a sentence that matches is dropped from its line; a line left
  empty is dropped.
- `keep`: a sentence that matches is never dropped, so a pattern cannot take a
  neighbouring rule with it.

Only `*.md` files are edited: those are the files an agent loads. The rest of
each root is copied unchanged.

    python3 fs_behave.py knockout at-handle --root fleet=<dir> --root plugin=<dir> --out-dir <new dir>
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RULES_FILE = Path(__file__).resolve().parent / "behave" / "rules.json"
SENTENCE_END = re.compile(r"(?<=[.!?])(?:\*\*)?\s+")
BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv"}


@dataclass
class Removal:
    path: str
    lines: int = 0
    sentences: int = 0


def load_rules(path: Path = RULES_FILE) -> dict[str, dict[str, Any]]:
    rules = json.loads(path.read_text(encoding="utf-8"))
    for rule_id, rule in rules.items():
        for key in ("lines", "sentences", "keep"):
            for pattern in rule.get(key, []):
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise SystemExit(
                        f"rule {rule_id}: {key} pattern {pattern!r} does not compile: {exc}"
                    ) from exc
        if not rule.get("lines") and not rule.get("sentences"):
            raise SystemExit(f"rule {rule_id} has no patterns, so it would remove nothing")
    return rules


def knock_out_text(text: str, rule: dict[str, Any]) -> tuple[str, int, int]:
    """The text without the rule, plus how many lines and sentences went."""
    line_res = [re.compile(p, re.IGNORECASE) for p in rule.get("lines", [])]
    sent_res = [re.compile(p, re.IGNORECASE) for p in rule.get("sentences", [])]
    keep_res = [re.compile(p, re.IGNORECASE) for p in rule.get("keep", [])]
    out: list[str] = []
    lines_gone = sentences_gone = 0
    for line in text.split("\n"):
        if any(r.search(line) for r in line_res):
            lines_gone += 1
            continue
        bullet = BULLET.match(line)
        prefix = bullet.group(0) if bullet else ""
        parts = SENTENCE_END.split(line[len(prefix) :]) if line.strip() else [line]
        kept = [
            part
            for part in parts
            if not (any(r.search(part) for r in sent_res) and not any(k.search(part) for k in keep_res))
        ]
        if len(kept) == len(parts):
            out.append(line)
            continue
        sentences_gone += len(parts) - len(kept)
        if kept:
            out.append(prefix + " ".join(kept))
        else:
            lines_gone += 1
    return "\n".join(out), lines_gone, sentences_gone


def knock_out_tree(src: Path, dest: Path, rule: dict[str, Any]) -> list[Removal]:
    """Copy `src` to `dest`, removing the rule from every markdown file."""
    if dest.exists():
        raise SystemExit(f"{dest} already exists; a knockout copy is built fresh")
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns(*SKIP_DIRS), symlinks=True)
    removals: list[Removal] = []
    for path in sorted(dest.rglob("*.md")):
        if not path.is_file() or path.is_symlink():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        new, lines, sentences = knock_out_text(text, rule)
        if new != text:
            path.write_text(new, encoding="utf-8")
            removals.append(Removal(str(path.relative_to(dest)), lines, sentences))
    return removals


def knockout(rule_id: str, roots: dict[str, Path], out_dir: Path) -> dict[str, list[Removal]]:
    rules = load_rules()
    if rule_id not in rules:
        raise SystemExit(f"unknown rule {rule_id!r}; known: {sorted(rules)}")
    return {name: knock_out_tree(src, out_dir / name, rules[rule_id]) for name, src in roots.items()}


def report(done: dict[str, list[Removal]]) -> str:
    lines = []
    for name, removals in done.items():
        files = len(removals)
        gone = sum(r.lines + r.sentences for r in removals)
        lines.append(f"{name}: {gone} removals in {files} files")
        lines.extend(f"  {r.path}: {r.lines} lines, {r.sentences} sentences" for r in removals)
    return "\n".join(lines)
