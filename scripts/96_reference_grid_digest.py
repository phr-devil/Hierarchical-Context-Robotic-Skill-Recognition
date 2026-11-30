#!/usr/bin/env python
"""Compute or check a digest of the development reference grid.

The frozen grid is not redistributed. This script lets a reader who obtained
the REASSEMBLE corpus build the grid locally and compare canonical array
digests with ``evidence/grid/REFERENCE_GRID_MANIFEST.json``. It never reads the
test split and never writes new predictions.

    # print a manifest entry for a local grid
    python scripts/96_reference_grid_digest.py --reference /path/to/grid.npz

    # compare a local grid with the published manifest
    python scripts/96_reference_grid_digest.py --reference /path/to/grid.npz \
        --check evidence/grid/REFERENCE_GRID_MANIFEST.json

    # create the manifest in the original frozen workspace (maintainers only)
    python scripts/96_reference_grid_digest.py --reference /path/to/grid.npz \
        --write evidence/grid/REFERENCE_GRID_MANIFEST.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

KEYS = ("grid_ep", "grid_t", "grid_label", "is_bg", "ALL")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_digest(array: np.ndarray) -> str:
    """Hash dtype, shape and raw bytes in a deterministic C-order layout."""
    array = np.ascontiguousarray(array)
    header = f"{array.dtype.str}|{','.join(str(x) for x in array.shape)}".encode("ascii")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(array.tobytes())
    return digest.hexdigest()


def digest_grid(path: Path) -> dict:
    path = Path(path)
    with np.load(path, allow_pickle=True) as grid:
        missing = [key for key in KEYS if key not in grid.files]
        if missing:
            raise SystemExit(f"reference grid missing keys: {missing}")
        arrays = {key: grid[key] for key in KEYS}
    ep = arrays["grid_ep"]
    label = arrays["grid_label"]
    bg = arrays["is_bg"]
    times = arrays["grid_t"]
    report = {
        "reference_file": path.name,
        "bytes": path.stat().st_size,
        "file_sha256": _file_sha256(path),
        "array_digests": {key: _array_digest(arrays[key]) for key in KEYS},
        "summary": {
            "frames": int(len(times)),
            "episodes": int(len(set(str(x) for x in ep))),
            "annotated_frames": int(np.count_nonzero(label >= 0)),
            "background_frames": int(np.count_nonzero(bg)),
            "all_shape": list(arrays["ALL"].shape),
            "all_dtype": str(arrays["ALL"].dtype),
            "label_counts": {str(k): int(v) for k, v in zip(*np.unique(label, return_counts=True))},
        },
        "canonical_array_rule": "sha256(dtype.str|shape + C-order raw bytes) for " + ", ".join(KEYS),
        "note": "The file digest is container-specific; array digests are the portable comparison.",
    }
    return report


def check(report: dict, manifest_path: Path) -> dict:
    with open(manifest_path, encoding="utf-8") as handle:
        expected = json.load(handle)
    problems = []
    for field in ("bytes", "file_sha256"):
        if report[field] != expected[field]:
            problems.append(f"{field} mismatch")
    for key, value in expected["array_digests"].items():
        if report["array_digests"].get(key) != value:
            problems.append(f"array digest mismatch: {key}")
    return {"ok": not problems, "problems": problems}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="local .npz grid to digest")
    parser.add_argument("--check", help="compare with this manifest JSON")
    parser.add_argument("--write", help="write the generated manifest to this path")
    args = parser.parse_args()

    report = digest_grid(Path(args.reference))
    if args.write:
        out = Path(args.write)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.check:
        report["check"] = check(report, Path(args.check))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("check", {"ok": True})["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
