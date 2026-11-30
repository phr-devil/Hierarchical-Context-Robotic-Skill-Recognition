#!/usr/bin/env python
"""Verify the published score-side evidence package without using the corpus.

    python scripts/95_verify_evidence.py

Exit code 0 means every listed file matches its SHA-256 and the frozen
score-side artefacts are internally consistent. The six SEALED/prediction
arrays named by the freeze manifest are intentionally absent and are listed
under ``redacted_artifacts``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skillseg.evidence import verify_all  # noqa: E402


def main() -> int:
    report = verify_all(ROOT)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
