#!/usr/bin/env python
"""Release-time checks that need neither the corpus nor network access.

    python scripts/97_release_check.py

Checks version metadata, the published evidence package and the set of tracked
files. It deliberately refuses to publish SEALED labels, test predictions or
corpus arrays.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skillseg.evidence import verify_all  # noqa: E402

FORBIDDEN_SUFFIXES = {".npz", ".npy", ".h5", ".hdf5"}
FORBIDDEN_NAMES = re.compile(r"^(sealed_|pred_seed\d+\.npz$)")


def _version_from(path: Path, pattern: str) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return match.group(1) if match else ""


def main() -> int:
    problems = []
    pyproject_version = _version_from(ROOT / "pyproject.toml", r'^version\s*=\s*"([^"]+)"')
    cff_version = _version_from(ROOT / "CITATION.cff", r'^version:\s*"([^"]+)"')
    if not pyproject_version or pyproject_version != cff_version:
        problems.append(f"version mismatch: pyproject={pyproject_version}, CITATION={cff_version}")

    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    for rel in tracked:
        path = Path(rel)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or FORBIDDEN_NAMES.match(path.name):
            problems.append(f"restricted data tracked: {rel}")

    evidence = verify_all(ROOT)
    if not evidence["ok"]:
        problems.append("evidence verification failed")
    if evidence["frozen"]["redacted_artifacts"] != sorted([
        "pred_seed0.npz", "pred_seed1.npz", "pred_seed2.npz",
        "sealed_features.npz", "sealed_labels.npz", "sealed_segments.npz",
    ]):
        problems.append("redacted-artifact list changed")

    report = {
        "version": pyproject_version,
        "tracked_files": len(tracked),
        "evidence_files": evidence["manifest"]["n_checked"],
        "redacted_artifacts": evidence["frozen"]["redacted_artifacts"],
        "problems": problems,
        "ok": not problems,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
