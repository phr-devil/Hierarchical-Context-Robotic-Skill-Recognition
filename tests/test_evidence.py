"""Automated checks for the published score-side evidence package."""
import json
from pathlib import Path

import pytest

from skillseg.evidence import verify_all

ROOT = Path(__file__).resolve().parents[1]


def test_evidence_manifest_and_frozen_files_are_consistent():
    report = verify_all(ROOT)
    assert report["manifest"]["problems"] == []
    assert report["frozen"]["problems"] == []
    assert report["ok"] is True
    assert report["manifest"]["n_listed"] == report["manifest"]["n_checked"]
    assert report["frozen"]["per_episode_rows"] == 37
    assert report["frozen"]["improved_all_seeds"] == 24


def test_redacted_artifacts_are_not_published():
    frozen = ROOT / "evidence" / "frozen"
    forbidden = ("sealed_features.npz", "sealed_labels.npz", "sealed_segments.npz",
                 "pred_seed0.npz", "pred_seed1.npz", "pred_seed2.npz")
    for name in forbidden:
        assert not (frozen / name).exists()
    for path in (ROOT / "evidence").rglob("*"):
        if path.is_file():
            assert path.suffix not in (".npz", ".npy", ".h5", ".hdf5")


def test_pooled_counts_use_one_rounding_rule():
    scores = json.loads((ROOT / "evidence/frozen/h9_scores.json").read_text(encoding="utf-8"))
    paper = json.loads((ROOT / "results/paper_results.json").read_text(encoding="utf-8"))
    pooled = paper["confirmation"]["pooled"]
    for arm in ("A", "P", "S"):
        seeds = [scores["per_seed"][seed][arm]["pooled"] for seed in ("0", "1", "2")]
        for key in ("tp", "fp", "fn"):
            expected = round(sum(row[key] for row in seeds) / len(seeds))
            assert pooled[arm][key] == expected, (arm, key)
        mean_f1 = sum(row["f1"] for row in seeds) / len(seeds)
        assert pooled[arm]["f1"] == pytest.approx(mean_f1, abs=5e-5)


def test_prediction_hashes_reference_redacted_arrays():
    frozen = ROOT / "evidence" / "frozen"
    freeze = json.loads((frozen / "H9_FREEZE.json").read_text(encoding="utf-8"))
    scores = json.loads((frozen / "h9_scores.json").read_text(encoding="utf-8"))
    for seed, digest in scores["pred_sha256"].items():
        name = f"pred_seed{seed}.npz"
        assert freeze["artifacts"][name]["sha256"] == digest
