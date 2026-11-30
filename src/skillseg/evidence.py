"""Verification helpers for the score-side evidence package.

The helpers in this module read only published files. They neither open the
REASSEMBLE corpus nor touch SEALED artefacts, and they do not reconstruct
predictions. Their purpose is to let a reviewer check that the evidence
shipped with the repository is complete and internally consistent.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REDACTED = (
    "sealed_features.npz",
    "sealed_labels.npz",
    "sealed_segments.npz",
    "pred_seed0.npz",
    "pred_seed1.npz",
    "pred_seed2.npz",
)


def sha256_file(path: Path) -> str:
    """Stream a file through SHA-256; no loading of array payloads."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def verify_manifest(root: Path) -> dict:
    """Check every file listed in ``evidence/MANIFEST.json``."""
    root = Path(root)
    manifest = _load_json(root / "evidence" / "MANIFEST.json")
    checked = []
    problems = []
    for entry in manifest["files"]:
        rel = entry["path"]
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
            continue
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != entry["bytes"] or digest != entry["sha256"]:
            problems.append(f"hash/size mismatch: {rel}")
        checked.append(rel)
    return {
        "n_listed": len(manifest["files"]),
        "n_checked": len(checked),
        "problems": problems,
        "ok": not problems,
    }


def verify_frozen_consistency(root: Path) -> dict:
    """Cross-check published frozen files against the freeze manifest.

    Only score-side artefacts are expected to be published; the six redacted
    SEALED/prediction arrays are reported as such, not as failures.
    """
    root = Path(root)
    frozen_dir = root / "evidence" / "frozen"
    freeze = _load_json(frozen_dir / "H9_FREEZE.json")
    scores = _load_json(frozen_dir / "h9_scores.json")
    problems = []

    if scores["spec_sha256"] != freeze["spec"]["sha256"]:
        problems.append("h9_scores.spec_sha256 != H9_FREEZE.spec.sha256")
    for name, expected in freeze["scripts"].items():
        path = frozen_dir / name if name.endswith((".md", ".sha256")) else frozen_dir / "scripts" / name
        if not path.is_file():
            problems.append(f"missing frozen script/spec: {name}")
        elif sha256_file(path) != expected:
            problems.append(f"hash mismatch: {name}")
    published = []
    redacted_found = []
    for name, info in freeze["artifacts"].items():
        path = frozen_dir / name
        if not path.is_file():
            if name in REDACTED:
                redacted_found.append(name)
            else:
                problems.append(f"missing frozen artefact: {name}")
            continue
        if sha256_file(path) != info["sha256"]:
            problems.append(f"hash mismatch: {name}")
        elif path.stat().st_size != info["bytes"]:
            problems.append(f"size mismatch: {name}")
        else:
            published.append(name)

    per_ep = _load_json(root / "evidence" / "per_episode" / "per_episode_statistics.json")
    episodes = scores["paired"]["episodes"]
    if per_ep["n_episodes"] != len(episodes) or len(per_ep["rows"]) != 37:
        problems.append("per_episode row count mismatch")
    else:
        max_diff = 0.0
        for row, a, p, delta in zip(
            per_ep["rows"],
            scores["paired"]["A"],
            scores["paired"]["P"],
            scores["paired"]["delta"],
        ):
            max_diff = max(max_diff, abs(row["A"] - a), abs(row["P"] - p),
                           abs(row["delta_PmA"] - delta))
        if max_diff > 1e-12:
            problems.append(f"per_episode values differ from paired arrays: {max_diff}")
    all_seed = sum(row["improved_all_seeds"] for row in per_ep["rows"])
    if all_seed != 24:
        problems.append(f"all-seed improvement count {all_seed} != 24")

    return {
        "freeze_scripts_checked": len(freeze["scripts"]),
        "frozen_artifacts_checked": len(published),
        "redacted_artifacts": sorted(redacted_found),
        "per_episode_rows": len(per_ep["rows"]),
        "improved_all_seeds": all_seed,
        "problems": problems,
        "ok": not problems,
    }


def verify_all(root: Path) -> dict:
    """Run both verification layers and return a single serialisable report."""
    manifest = verify_manifest(root)
    frozen = verify_frozen_consistency(root)
    return {
        "manifest": manifest,
        "frozen": frozen,
        "ok": bool(manifest["ok"] and frozen["ok"]),
    }
