#!/usr/bin/env python3
"""Smoke-check every repository Python script.

Argparse-based scripts are invoked with --help. Other scripts are imported.
Matplotlib is forced onto the Agg backend so the checks stay headless.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".git", ".venv", "__pycache__", ".mplconfig"}


def iter_scripts() -> list[Path]:
    scripts = []
    for path in ROOT.rglob("*.py"):
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        scripts.append(path)
    return sorted(scripts)


def uses_argparse(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == "argparse" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "argparse":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "ArgumentParser":
            return True
    return False


def import_command(script: Path) -> list[str]:
    module_dir = str(script.parent)
    loader = (
        "import importlib.util, sys; "
        f"sys.path.insert(0, {module_dir!r}); "
        f"spec = importlib.util.spec_from_file_location('ci_smoke_mod', {str(script)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "assert spec.loader is not None; "
        "spec.loader.exec_module(mod)"
    )
    return [sys.executable, "-c", loader]


def main() -> int:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    scripts = iter_scripts()
    if not scripts:
        print("no Python scripts found", file=sys.stderr)
        return 1

    failures: list[tuple[Path, str, str, str]] = []
    for script in scripts:
        rel = script.relative_to(ROOT)
        if uses_argparse(script):
            cmd = [sys.executable, str(script), "--help"]
            kind = "help"
        else:
            cmd = import_command(script)
            kind = "import"
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        status = "ok" if result.returncode == 0 else "FAIL"
        print(f"{status:4} {kind:6} {rel}")
        if result.returncode != 0:
            failures.append((rel, kind, result.stdout, result.stderr))

    if failures:
        print(f"\n{len(failures)} script(s) failed:", file=sys.stderr)
        for rel, kind, stdout, stderr in failures:
            print(f"--- {rel} ({kind}) ---", file=sys.stderr)
            if stdout:
                print(stdout, file=sys.stderr)
            if stderr:
                print(stderr, file=sys.stderr)
        return 1

    print(f"all {len(scripts)} scripts passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
