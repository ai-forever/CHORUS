"""Shared logic of the vLLM patches: finding site-packages, check / apply / revert with a .orig backup."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Replacements = Dict[str, List[Tuple[str, str]]]


def site_packages(override: Optional[str]) -> Path:
    if override:
        return Path(override)
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("vllm not found in the current python, pass --site-packages")
    return Path(list(spec.submodule_search_locations)[0]).parent


def state(text: str, reps: List[Tuple[str, str]], upstream_marker: Optional[str]) -> str:
    """'patched' / 'clean' / 'upstream' / 'unknown'."""
    if upstream_marker and upstream_marker in text:
        return "upstream"
    old = sum(text.count(o) for o, _ in reps)
    new = sum(text.count(n) for _, n in reps)
    if old == len(reps) and new == 0:
        return "clean"
    if old == 0 and new == len(reps):
        return "patched"
    return "unknown"


def run(description: str, replacements: Replacements, upstream: Dict[str, str]) -> int:
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--apply", action="store_true", help="apply the patch (idempotent, with a .orig backup)")
    g.add_argument("--check", action="store_true", help="show the state of the files")
    g.add_argument("--revert", action="store_true", help="restore the files from the .orig backup")
    ap.add_argument("--site-packages", default=None,
                    help="site-packages directory with vllm (defaults to the current python's)")
    args = ap.parse_args()

    sp = site_packages(args.site_packages)
    targets = []
    for rel, reps in replacements.items():
        path = sp / rel
        if not path.exists():
            raise SystemExit(f"no file {path}: a different vLLM version?")
        targets.append((path, reps, upstream.get(rel)))

    if args.revert:
        for path, _, _ in targets:
            backup = path.with_suffix(path.suffix + ".orig")
            if backup.exists():
                shutil.copy2(backup, path)
                print(f"reverted: {path}")
            else:
                print(f"no backup, skipping: {path}")
        return 0

    states = [(path, reps, state(path.read_text(), reps, up)) for path, reps, up in targets]
    if args.check:
        for path, _, st in states:
            print(f"{st:8} {path}")
        return 0 if all(st in ("patched", "upstream") for _, _, st in states) else 1

    if any(st == "upstream" for _, _, st in states):
        print("this vLLM version has the bug fixed, the patch is not needed")
        return 0
    for path, reps, st in states:
        if st == "patched":
            print(f"already patched: {path}")
            continue
        if st != "clean":
            print(f"unexpected content, leaving it alone: {path}", file=sys.stderr)
            return 1
        text = path.read_text()
        backup = path.with_suffix(path.suffix + ".orig")
        if not backup.exists():
            shutil.copy2(path, backup)
        for old, new in reps:
            text = text.replace(old, new, 1)
        path.write_text(text)
        print(f"patched: {path}")
    return 0
