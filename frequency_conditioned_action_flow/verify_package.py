#!/usr/bin/env python3
"""Cross-check artifacts for the frequency-conditioned action-flow toy."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUTS = BASE / "outputs"
DOCS = BASE / "docs"
METHODS = {
    "time_domain_baseline",
    "plain_dct",
    "dct_matched_source",
    "dct_psd_balanced",
    "frequency_balanced_conditioned",
}
NUMERIC_METRICS = (
    "overall_rmse",
    "transport_rmse",
    "insertion_rmse",
    "endpoint_error",
    "low_band_rmse",
    "high_band_rmse",
    "high_energy_ratio",
    "success",
)


def require(path: Path, minimum_size: int = 1) -> None:
    if not path.is_file() or path.stat().st_size < minimum_size:
        raise AssertionError(f"missing or undersized artifact: {path}")


def close(a: float, b: float, tolerance: float = 1e-10) -> bool:
    return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)


def main() -> None:
    required = [
        OUTPUTS / "metrics.json",
        OUTPUTS / "sanity_checks.json",
        OUTPUTS / "summary_metrics.csv",
        OUTPUTS / "trial_metrics.csv",
        OUTPUTS / "ablations.csv",
        OUTPUTS / "path_spectrum.csv",
        OUTPUTS / "source_spread.csv",
        DOCS / "frequency_conditioned_action_flow_report.tex",
        DOCS / "frequency_conditioned_action_flow_report.pdf",
    ]
    for path in required:
        require(path)
    for filename in (
        "method_comparison.png",
        "frequency_diagnostics.png",
        "context_robustness.png",
        "representative_action_chunk.png",
        "path_spectrum_distortion.png",
    ):
        require(OUTPUTS / filename, 10_000)
    require(DOCS / "frequency_conditioned_action_flow_report.pdf", 100_000)

    metrics = json.loads((OUTPUTS / "metrics.json").read_text())
    standalone_sanity = json.loads((OUTPUTS / "sanity_checks.json").read_text())
    sanity = metrics["sanity_checks"]
    assert standalone_sanity == sanity
    assert metrics["source"]["submitted"] == "2026-09-09"
    assert set(metrics["default_metrics"]) == METHODS

    assert sanity["dct_orthogonality_max_abs_error"] < 1e-12
    assert sanity["dct_round_trip_max_abs_error"] < 1e-12
    assert sanity["time_vs_plain_dct_max_prediction_gap"] < 1e-10
    assert sanity["matched_source_reduces_path_distortion"] is True
    assert sanity["all_metrics_finite"] is True

    with (OUTPUTS / "summary_metrics.csv").open(newline="") as handle:
        summary_rows = list(csv.DictReader(handle))
    with (OUTPUTS / "trial_metrics.csv").open(newline="") as handle:
        trial_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 20
    assert len(trial_rows) == metrics["config"]["test_samples"] * 5 * 4
    assert {row["method"] for row in summary_rows} == METHODS

    grouped: dict[tuple[str, float], list[dict[str, str]]] = defaultdict(list)
    for row in trial_rows:
        grouped[(row["method"], float(row["context_noise"]))].append(row)
    for row in summary_rows:
        key = (row["method"], float(row["context_noise"]))
        trials = grouped[key]
        assert len(trials) == metrics["config"]["test_samples"]
        for field in NUMERIC_METRICS:
            recomputed = sum(float(item[field]) for item in trials) / len(trials)
            assert close(recomputed, float(row[field])), (key, field, recomputed, row[field])
            assert math.isfinite(float(row[field]))
        if key[1] == 0.0:
            saved = metrics["default_metrics"][key[0]]
            for field in NUMERIC_METRICS:
                assert close(float(row[field]), float(saved[field]))

    for method, allocation in metrics["band_ranks"].items():
        assert all(int(rank) >= 1 for rank in allocation.values()), (method, allocation)
        if method == "frequency_balanced_conditioned":
            assert sum(int(rank) for rank in allocation.values()) == metrics["config"]["rank_budget"]

    plain = metrics["default_metrics"]["plain_dct"]
    matched = metrics["default_metrics"]["dct_matched_source"]
    assert matched["insertion_rmse"] < plain["insertion_rmse"]
    assert matched["high_band_rmse"] < plain["high_band_rmse"]
    assert matched["path_spectrum_distortion"] < plain["path_spectrum_distortion"]

    paired = metrics["paired_full_vs_matched"]
    by_method_trial = {
        (row["method"], int(row["trial"])): row
        for row in trial_rows
        if float(row["context_noise"]) == 0.0
    }
    for field, recorded in paired.items():
        differences = [
            float(by_method_trial[("frequency_balanced_conditioned", trial)][field])
            - float(by_method_trial[("dct_matched_source", trial)][field])
            for trial in range(metrics["config"]["test_samples"])
        ]
        mean_delta = sum(differences) / len(differences)
        assert close(mean_delta, recorded["mean_delta"])
        assert recorded["paired_samples"] == len(differences)

    print(
        "verified: regenerated JSON/CSV aggregates, paired comparisons, positive rank "
        f"allocations, {len(trial_rows)} trial rows, five PNGs, and rendered PDF"
    )


if __name__ == "__main__":
    main()
