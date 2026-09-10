#!/usr/bin/env python3
"""Deterministic flow-matching toy inspired by FreqFM (arXiv:2609.10405).

The experiment learns fixed-random-feature, reduced-rank conditional velocity
fields on synthetic action chunks.  It is intentionally small: no VLA,
transformer, image/language encoder, robot simulator, or neural-network
optimizer.  The controlled mechanisms are the horizon-axis DCT, a
spectrum-matched Gaussian source, PSD-normalized regression, and an explicit
frequency-band capacity allocation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import shlex
from dataclasses import asdict, dataclass
from typing import Any

BASE_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mplconfig"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


METHOD_ORDER = [
    "time_domain_baseline",
    "plain_dct",
    "dct_matched_source",
    "dct_psd_balanced",
    "frequency_balanced_conditioned",
]
LABELS = {
    "time_domain_baseline": "Time-domain baseline",
    "plain_dct": "Plain DCT",
    "dct_matched_source": "DCT + matched source",
    "dct_psd_balanced": "DCT + PSD-balanced loss",
    "frequency_balanced_conditioned": "Frequency-balanced + conditioned",
}
SHORT_LABELS = {
    "time_domain_baseline": "Time\ndomain",
    "plain_dct": "Plain\nDCT",
    "dct_matched_source": "Matched\nsource",
    "dct_psd_balanced": "PSD\nbalanced",
    "frequency_balanced_conditioned": "Balanced +\nconditioned",
}
COLORS = {
    "time_domain_baseline": "#4c78a8",
    "plain_dct": "#f58518",
    "dct_matched_source": "#eeca3b",
    "dct_psd_balanced": "#54a24b",
    "frequency_balanced_conditioned": "#b279a2",
}


@dataclass(frozen=True)
class Config:
    seed: int = 10405
    train_samples: int = 900
    test_samples: int = 360
    horizon: int = 32
    action_dim: int = 2
    flow_samples_per_action: int = 3
    inference_sources: int = 3
    ode_steps: int = 12
    random_features: int = 112
    state_projection_dim: int = 18
    rank_budget: int = 12
    ridge: float = 2.5e-3
    psd_rho: float = 0.25
    power_floor_fraction: float = 2.0e-4
    demo_noise: float = 0.014
    train_context_noise: float = 0.018
    success_insertion_rmse: float = 0.10
    success_endpoint_error: float = 0.08


@dataclass(frozen=True)
class MethodSpec:
    name: str
    representation: str
    matched_source: bool
    psd_rho: float
    band_conditioned: bool


METHOD_SPECS = {
    "time_domain_baseline": MethodSpec("time_domain_baseline", "time", False, 0.0, False),
    "plain_dct": MethodSpec("plain_dct", "dct", False, 0.0, False),
    "dct_matched_source": MethodSpec("dct_matched_source", "dct", True, 0.0, False),
    "dct_psd_balanced": MethodSpec("dct_psd_balanced", "dct", True, 0.25, False),
    "frequency_balanced_conditioned": MethodSpec(
        "frequency_balanced_conditioned", "dct", True, 0.25, True
    ),
}


@dataclass
class FeatureMap:
    state_projection_frequency: np.ndarray
    hidden_weights: np.ndarray
    hidden_bias: np.ndarray


@dataclass
class FittedFlow:
    spec: MethodSpec
    weights: np.ndarray
    output_scale: np.ndarray
    feature_map: FeatureMap
    transform: np.ndarray
    source_power_frequency: np.ndarray
    band_ranks: dict[str, int]
    retained_parameters: int


def stable_seed(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") % (2**32 - 1)


def dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, None]
    t = np.arange(n, dtype=np.float64)[None, :]
    matrix = np.sqrt(2.0 / n) * np.cos(np.pi * (t + 0.5) * k / n)
    matrix[0] /= np.sqrt(2.0)
    return matrix


def build_transform(cfg: Config) -> np.ndarray:
    return np.kron(dct_matrix(cfg.horizon), np.eye(cfg.action_dim))


def sample_contexts(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    contexts = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, count),  # transport x
            rng.uniform(-0.9, 0.9, count),  # transport y
            rng.uniform(-1.0, 1.0, count),  # curvature
            rng.uniform(-1.0, 1.0, count),  # endpoint correction direction x
            rng.uniform(-1.0, 1.0, count),  # endpoint correction direction y
            rng.uniform(0.65, 1.35, count),  # insertion stiffness/amplitude
            rng.uniform(-np.pi, np.pi, count),  # insertion phase
            rng.uniform(-1.0, 1.0, count),  # contact asymmetry
        ]
    )
    return contexts.astype(np.float64)


def context_features(contexts: np.ndarray) -> np.ndarray:
    x = contexts
    return np.column_stack(
        [
            x,
            x[:, 0] * x[:, 2],
            x[:, 1] * x[:, 2],
            x[:, 3] * x[:, 5],
            x[:, 4] * x[:, 5],
            np.sin(x[:, 6]),
            np.cos(x[:, 6]),
            x[:, 7] * x[:, 5],
            x[:, 3] * np.cos(x[:, 6]),
            x[:, 4] * np.sin(x[:, 6]),
            x[:, 2] ** 2,
            x[:, 5] ** 2,
        ]
    )


def synthesize_actions(contexts: np.ndarray, cfg: Config, noisy: bool, seed: int) -> np.ndarray:
    """Build smooth transport plus low-energy terminal insertion corrections."""
    count = len(contexts)
    tau = np.linspace(0.0, 1.0, cfg.horizon)
    actions = np.zeros((count, cfg.horizon, cfg.action_dim), dtype=np.float64)
    for index, c in enumerate(contexts):
        vx, vy, curve, dx, dy, stiffness, phase, asym = c
        transport_x = (
            0.62 * vx
            + 0.34 * curve * np.sin(np.pi * tau)
            + 0.12 * vy * np.sin(2.0 * np.pi * tau)
            - 0.10 * dx * tau
        )
        transport_y = (
            0.58 * vy
            - 0.30 * curve * np.sin(np.pi * tau)
            + 0.11 * vx * np.cos(2.0 * np.pi * tau)
            - 0.10 * dy * tau
        )

        contact_phase = np.clip((tau - 0.62) / 0.38, 0.0, 1.0)
        envelope = np.sin(np.pi * contact_phase) ** 2
        gate = (tau >= 0.62).astype(np.float64)
        frequency = 7.5 + 1.4 * asym
        carrier = np.sin(2.0 * np.pi * frequency * contact_phase + phase)
        quadrature = np.cos(2.0 * np.pi * (frequency + 0.8) * contact_phase + 0.7 * phase)
        terminal_pulse = np.exp(-0.5 * ((tau - 0.91) / 0.045) ** 2)
        correction_x = gate * (
            0.105 * stiffness * envelope * carrier
            + 0.070 * dx * terminal_pulse
            + 0.030 * dy * envelope * quadrature
        )
        correction_y = gate * (
            0.105 * stiffness * envelope * quadrature
            + 0.070 * dy * terminal_pulse
            - 0.030 * dx * envelope * carrier
        )
        actions[index, :, 0] = transport_x + correction_x
        actions[index, :, 1] = transport_y + correction_y

    if noisy:
        rng = np.random.default_rng(seed)
        white = rng.normal(0.0, cfg.demo_noise, size=actions.shape)
        # Small temporally correlated demonstration noise.
        for step in range(1, cfg.horizon):
            white[:, step] = 0.35 * white[:, step - 1] + 0.65 * white[:, step]
        actions += white
    return actions


def build_feature_map(cfg: Config, transform: np.ndarray) -> FeatureMap:
    rng = np.random.default_rng(stable_seed(cfg.seed, "feature-map"))
    projection_freq = rng.normal(
        0.0, 1.0 / np.sqrt(cfg.horizon * cfg.action_dim),
        size=(cfg.horizon * cfg.action_dim, cfg.state_projection_dim),
    )
    raw_dim = context_features(np.zeros((1, 8))).shape[1] + 5 + 2 * cfg.state_projection_dim
    hidden_weights = rng.normal(
        0.0, 1.0 / np.sqrt(raw_dim), size=(raw_dim, cfg.random_features)
    )
    hidden_bias = rng.uniform(-0.8, 0.8, size=cfg.random_features)
    return FeatureMap(projection_freq, hidden_weights, hidden_bias)


def make_features(
    contexts: np.ndarray,
    states: np.ndarray,
    times: np.ndarray,
    representation: str,
    feature_map: FeatureMap,
    transform: np.ndarray,
) -> np.ndarray:
    context_part = context_features(contexts)
    if representation == "time":
        # Choose the corresponding temporal projection so plain DCT is an
        # orthonormal reparameterization under the same random features.
        projected = states @ transform.T @ feature_map.state_projection_frequency
    else:
        projected = states @ feature_map.state_projection_frequency
    time_part = np.column_stack(
        [
            times,
            times**2,
            np.sin(np.pi * times),
            np.cos(np.pi * times),
            np.ones_like(times),
        ]
    )
    raw = np.column_stack([context_part, time_part, projected, projected * times[:, None]])
    hidden = np.tanh(raw @ feature_map.hidden_weights + feature_map.hidden_bias)
    return np.column_stack([np.ones(len(raw)), raw, hidden])


def frequency_bands(cfg: Config) -> dict[str, np.ndarray]:
    bins = np.arange(cfg.horizon)
    return {
        "low": np.flatnonzero(np.repeat(bins < 5, cfg.action_dim)),
        "mid": np.flatnonzero(np.repeat((bins >= 5) & (bins < 13), cfg.action_dim)),
        "high": np.flatnonzero(np.repeat(bins >= 13, cfg.action_dim)),
    }


def fitted_response_projection(
    features: np.ndarray,
    weights: np.ndarray,
    rank: int,
) -> np.ndarray:
    """Compress predictions in fitted-response space, not coefficient space."""
    fitted = features @ weights
    _, _, vt = np.linalg.svd(fitted, full_matrices=False)
    rank = max(1, min(rank, len(vt)))
    output_projection = vt[:rank].T @ vt[:rank]
    return weights @ output_projection


def band_rank_allocation(rank_budget: int) -> dict[str, int]:
    if rank_budget < 3:
        raise ValueError("rank_budget must be at least 3 for low/mid/high allocation")
    low = max(1, int(round(0.50 * rank_budget)))
    mid = max(1, int(round(0.25 * rank_budget)))
    high = rank_budget - low - mid
    if high < 1:
        high = 1
        if low >= mid and low > 1:
            low -= 1
        else:
            mid -= 1
    return {"low": low, "mid": mid, "high": high}


def fit_reduced_rank(
    features: np.ndarray,
    targets: np.ndarray,
    output_scale: np.ndarray,
    cfg: Config,
    band_conditioned: bool,
) -> tuple[np.ndarray, dict[str, int], int]:
    scaled_targets = targets * output_scale[None, :]
    gram = features.T @ features
    regularizer = cfg.ridge * np.eye(gram.shape[0])
    regularizer[0, 0] = cfg.ridge * 0.01
    full = np.linalg.solve(gram + regularizer, features.T @ scaled_targets)

    if not band_conditioned:
        reduced = fitted_response_projection(features, full, cfg.rank_budget)
        ranks = {"global": cfg.rank_budget}
    else:
        bands = frequency_bands(cfg)
        # Same total rank budget as the global models, but frequency statistics
        # explicitly condition where the bottleneck capacity is spent.
        ranks = band_rank_allocation(cfg.rank_budget)
        reduced = np.zeros_like(full)
        for band, indices in bands.items():
            reduced[:, indices] = fitted_response_projection(
                features, full[:, indices], ranks[band]
            )
    retained = int(sum(rank * (features.shape[1] + len(indices)) for rank, indices in (
        [(cfg.rank_budget, np.arange(targets.shape[1]))]
        if not band_conditioned
        else [(ranks[name], frequency_bands(cfg)[name]) for name in ("low", "mid", "high")]
    )))
    return reduced, ranks, retained


def make_flow_training_rows(
    actions_time: np.ndarray,
    contexts: np.ndarray,
    spec: MethodSpec,
    action_power_frequency: np.ndarray,
    feature_map: FeatureMap,
    transform: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    target_time = actions_time.reshape(len(actions_time), -1)
    target = target_time if spec.representation == "time" else target_time @ transform.T
    all_contexts: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_times: list[np.ndarray] = []
    all_velocities: list[np.ndarray] = []

    for repeat in range(cfg.flow_samples_per_action):
        # All methods share the same standard-normal draw; matched-source rows
        # differ only by frequency-wise scaling of that paired draw.
        rng = np.random.default_rng(stable_seed(cfg.seed, "paired", "train-source", repeat))
        eps_time = rng.normal(size=target_time.shape)
        eps_frequency = eps_time @ transform.T
        if spec.matched_source:
            source_frequency = eps_frequency * np.sqrt(action_power_frequency)[None, :]
            source = source_frequency
        elif spec.representation == "dct":
            source = eps_frequency
        else:
            source = eps_time
        times = rng.uniform(0.02, 0.98, size=len(target))
        state = (1.0 - times[:, None]) * source + times[:, None] * target
        velocity = target - source
        context_rng = np.random.default_rng(stable_seed(cfg.seed, "paired", "context-noise", repeat))
        noisy_context = contexts + context_rng.normal(
            0.0, cfg.train_context_noise, size=contexts.shape
        )
        all_contexts.append(noisy_context)
        all_states.append(state)
        all_times.append(times)
        all_velocities.append(velocity)

    stacked_contexts = np.concatenate(all_contexts)
    stacked_states = np.concatenate(all_states)
    stacked_times = np.concatenate(all_times)
    velocities = np.concatenate(all_velocities)
    features = make_features(
        stacked_contexts,
        stacked_states,
        stacked_times,
        spec.representation,
        feature_map,
        transform,
    )
    return features, velocities


def fit_method(
    actions_time: np.ndarray,
    contexts: np.ndarray,
    action_power_frequency: np.ndarray,
    spec: MethodSpec,
    feature_map: FeatureMap,
    transform: np.ndarray,
    cfg: Config,
) -> FittedFlow:
    features, velocities = make_flow_training_rows(
        actions_time,
        contexts,
        spec,
        action_power_frequency,
        feature_map,
        transform,
        cfg,
    )
    floor = cfg.power_floor_fraction * float(np.max(action_power_frequency))
    if spec.representation == "dct" and spec.psd_rho > 0:
        output_scale = (action_power_frequency + floor) ** (-0.5 * spec.psd_rho)
    else:
        output_scale = np.ones_like(action_power_frequency)
    weights, ranks, retained = fit_reduced_rank(
        features, velocities, output_scale, cfg, spec.band_conditioned
    )
    source_power_frequency = (
        action_power_frequency.copy() if spec.matched_source else np.ones_like(action_power_frequency)
    )
    return FittedFlow(
        spec=spec,
        weights=weights,
        output_scale=output_scale,
        feature_map=feature_map,
        transform=transform,
        source_power_frequency=source_power_frequency,
        band_ranks=ranks,
        retained_parameters=retained,
    )


def predict_velocity(model: FittedFlow, contexts: np.ndarray, states: np.ndarray, times: np.ndarray) -> np.ndarray:
    features = make_features(
        contexts,
        states,
        times,
        model.spec.representation,
        model.feature_map,
        model.transform,
    )
    scaled = features @ model.weights
    return scaled / model.output_scale[None, :]


def integrate_model(
    model: FittedFlow,
    contexts: np.ndarray,
    cfg: Config,
    context_noise: float,
) -> tuple[np.ndarray, np.ndarray]:
    predictions: list[np.ndarray] = []
    per_source: list[np.ndarray] = []
    for source_index in range(cfg.inference_sources):
        # Use one paired base draw for every ablation; matched-source methods
        # change only its spectrum.
        rng = np.random.default_rng(stable_seed(cfg.seed, "paired", "test-source", source_index))
        eps_time = rng.normal(size=(len(contexts), cfg.horizon * cfg.action_dim))
        eps_frequency = eps_time @ model.transform.T
        if model.spec.matched_source:
            states = eps_frequency * np.sqrt(model.source_power_frequency)[None, :]
        elif model.spec.representation == "dct":
            states = eps_frequency
        else:
            states = eps_time

        condition_rng = np.random.default_rng(
            stable_seed(cfg.seed, "paired", "test-context", source_index, context_noise)
        )
        conditioned = contexts + condition_rng.normal(0.0, context_noise, size=contexts.shape)
        dt = 1.0 / cfg.ode_steps
        for step in range(cfg.ode_steps):
            time_value = (step + 0.5) * dt
            times = np.full(len(contexts), time_value)
            velocity = predict_velocity(model, conditioned, states, times)
            states = states + dt * velocity
        if model.spec.representation == "dct":
            action_flat = states @ model.transform
        else:
            action_flat = states
        actions = action_flat.reshape(len(contexts), cfg.horizon, cfg.action_dim)
        per_source.append(actions)
    stacked = np.stack(per_source, axis=0)
    predictions = np.mean(stacked, axis=0)
    return predictions, stacked


def row_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    transform: np.ndarray,
    cfg: Config,
) -> dict[str, np.ndarray]:
    error = prediction - truth
    insertion_start = int(math.floor(0.62 * cfg.horizon))
    truth_freq = truth.reshape(len(truth), -1) @ transform.T
    pred_freq = prediction.reshape(len(prediction), -1) @ transform.T
    freq_error = pred_freq - truth_freq
    bands = frequency_bands(cfg)
    endpoint_truth = np.mean(truth[:, -5:, :], axis=1)
    endpoint_pred = np.mean(prediction[:, -5:, :], axis=1)
    endpoint_error = np.linalg.norm(endpoint_pred - endpoint_truth, axis=1)
    insertion_rmse = np.sqrt(np.mean(error[:, insertion_start:, :] ** 2, axis=(1, 2)))
    low_rmse = np.sqrt(np.mean(freq_error[:, bands["low"]] ** 2, axis=1))
    high_rmse = np.sqrt(np.mean(freq_error[:, bands["high"]] ** 2, axis=1))
    high_true_energy = np.mean(truth_freq[:, bands["high"]] ** 2, axis=1)
    high_pred_energy = np.mean(pred_freq[:, bands["high"]] ** 2, axis=1)
    return {
        "overall_rmse": np.sqrt(np.mean(error**2, axis=(1, 2))),
        "transport_rmse": np.sqrt(np.mean(error[:, :insertion_start, :] ** 2, axis=(1, 2))),
        "insertion_rmse": insertion_rmse,
        "endpoint_error": endpoint_error,
        "low_band_rmse": low_rmse,
        "high_band_rmse": high_rmse,
        "high_energy_ratio": high_pred_energy / np.maximum(high_true_energy, 1e-12),
        "success": (
            (insertion_rmse < cfg.success_insertion_rmse)
            & (endpoint_error < cfg.success_endpoint_error)
        ).astype(np.float64),
    }


def aggregate_metrics(values: dict[str, np.ndarray]) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, array in values.items():
        result[name] = float(np.mean(array))
        result[f"{name}_sem"] = float(np.std(array, ddof=1) / np.sqrt(len(array)))
    return result


def paired_comparison(
    trial_rows: list[dict[str, Any]],
    method_a: str,
    method_b: str,
    metric: str,
) -> dict[str, float]:
    rows = {
        (row["method"], int(row["trial"])): float(row[metric])
        for row in trial_rows
        if row["context_noise"] == 0.0 and row["method"] in (method_a, method_b)
    }
    trials = sorted(trial for method, trial in rows if method == method_a)
    differences = np.array(
        [rows[(method_a, trial)] - rows[(method_b, trial)] for trial in trials],
        dtype=np.float64,
    )
    mean_delta = float(np.mean(differences))
    sem = float(np.std(differences, ddof=1) / np.sqrt(len(differences)))
    return {
        "mean_delta": mean_delta,
        "sem": sem,
        "normal_95ci_low": mean_delta - 1.96 * sem,
        "normal_95ci_high": mean_delta + 1.96 * sem,
        "paired_samples": len(differences),
    }


def path_spectrum_distortion(
    source_power: np.ndarray, target_power: np.ndarray, cfg: Config
) -> tuple[float, list[dict[str, float]]]:
    rows: list[dict[str, float]] = []
    target_by_bin = target_power.reshape(cfg.horizon, cfg.action_dim).mean(axis=1)
    target_shape = target_by_bin / np.maximum(np.sum(target_by_bin), 1e-12)
    for time_value in (0.0, 0.25, 0.5, 0.75):
        path_power = (1.0 - time_value) ** 2 * source_power + time_value**2 * target_power
        by_bin = path_power.reshape(cfg.horizon, cfg.action_dim).mean(axis=1)
        shape = by_bin / np.maximum(np.sum(by_bin), 1e-12)
        log_error = np.mean(
            np.abs(
                np.log10(np.maximum(shape, 1e-12))
                - np.log10(np.maximum(target_shape, 1e-12))
            )
        )
        rows.append({"flow_time": time_value, "mean_abs_log10_shape_error": float(log_error)})
    return float(np.mean([row["mean_abs_log10_shape_error"] for row in rows])), rows


def write_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_method_comparison(summary_rows: list[dict[str, Any]], output_dir: pathlib.Path) -> None:
    by_method = {row["method"]: row for row in summary_rows if row["context_noise"] == 0.0}
    methods = METHOD_ORDER
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.7))
    metrics = [
        ("success", "Success rate", 100.0),
        ("insertion_rmse", "Insertion-window RMSE", 1.0),
        ("high_band_rmse", "High-band DCT RMSE", 1.0),
        ("endpoint_error", "Terminal correction error", 1.0),
    ]
    for axis, (metric, title, scale) in zip(axes, metrics):
        values = [by_method[m][metric] * scale for m in methods]
        errors = [by_method[m][f"{metric}_sem"] * scale for m in methods]
        axis.bar(
            np.arange(len(methods)), values, yerr=errors,
            color=[COLORS[m] for m in methods], capsize=3,
        )
        axis.set_xticks(np.arange(len(methods)), [SHORT_LABELS[m] for m in methods], fontsize=8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        if metric == "success":
            axis.set_ylabel("percent")
            axis.set_ylim(0, 105)
    fig.suptitle("Transport + insertion action-chunk reconstruction", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "method_comparison.png", dpi=180)
    plt.close(fig)


def plot_spectrum(
    power: np.ndarray,
    summary_rows: list[dict[str, Any]],
    output_dir: pathlib.Path,
    cfg: Config,
) -> None:
    by_method = {row["method"]: row for row in summary_rows if row["context_noise"] == 0.0}
    power_bins = power.reshape(cfg.horizon, cfg.action_dim).mean(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].semilogy(np.arange(cfg.horizon), power_bins / power_bins.max(), marker="o", ms=3)
    axes[0].axvspan(13, cfg.horizon - 1, alpha=0.12, color="#d62728", label="high band")
    axes[0].set_xlabel("DCT bin")
    axes[0].set_ylabel("normalized action power")
    axes[0].set_title("Training action spectrum")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    low = [by_method[m]["low_band_rmse"] for m in METHOD_ORDER]
    high = [by_method[m]["high_band_rmse"] for m in METHOD_ORDER]
    x = np.arange(len(METHOD_ORDER))
    width = 0.38
    axes[1].bar(x - width / 2, low, width, label="low-band RMSE", color="#4c78a8")
    axes[1].bar(x + width / 2, high, width, label="high-band RMSE", color="#e45756")
    axes[1].set_xticks(x, [SHORT_LABELS[m] for m in METHOD_ORDER], fontsize=8)
    axes[1].set_title("Frequency-resolved error")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "frequency_diagnostics.png", dpi=180)
    plt.close(fig)


def plot_robustness(summary_rows: list[dict[str, Any]], output_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for method in METHOD_ORDER:
        rows = sorted(
            [row for row in summary_rows if row["method"] == method],
            key=lambda row: row["context_noise"],
        )
        noise = [row["context_noise"] for row in rows]
        axes[0].plot(noise, [100.0 * row["success"] for row in rows], marker="o", label=SHORT_LABELS[method].replace("\n", " "), color=COLORS[method])
        axes[1].plot(noise, [row["insertion_rmse"] for row in rows], marker="o", color=COLORS[method])
    axes[0].set_ylabel("success (%)")
    axes[1].set_ylabel("insertion-window RMSE")
    for axis in axes:
        axis.set_xlabel("context perturbation std")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    axes[0].set_title("Robust success")
    axes[1].set_title("Fine-correction error")
    fig.tight_layout()
    fig.savefig(output_dir / "context_robustness.png", dpi=180)
    plt.close(fig)


def plot_representative(
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    output_dir: pathlib.Path,
    cfg: Config,
) -> None:
    sample = 7
    steps = np.arange(cfg.horizon)
    fig, axes = plt.subplots(cfg.action_dim, 1, figsize=(10.5, 6.3), sharex=True)
    for dim, axis in enumerate(axes):
        axis.plot(steps, truth[sample, :, dim], color="black", linewidth=2.3, label="ground truth")
        for method in METHOD_ORDER:
            axis.plot(
                steps,
                predictions[method][sample, :, dim],
                color=COLORS[method],
                linewidth=1.2,
                label=LABELS[method],
            )
        axis.axvspan(math.floor(0.62 * cfg.horizon), cfg.horizon - 1, color="#d62728", alpha=0.08)
        axis.set_ylabel(f"action dim {dim}")
        axis.grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("chunk step")
    fig.suptitle("Representative low-frequency transport with terminal high-frequency corrections", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "representative_action_chunk.png", dpi=180)
    plt.close(fig)


def plot_path_distortion(path_rows: list[dict[str, Any]], output_dir: pathlib.Path) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 4.0))
    for method in METHOD_ORDER:
        rows = [row for row in path_rows if row["method"] == method]
        axis.plot(
            [row["flow_time"] for row in rows],
            [row["mean_abs_log10_shape_error"] for row in rows],
            marker="o", color=COLORS[method], label=LABELS[method],
        )
    axis.set_xlabel("flow interpolation time")
    axis.set_ylabel("mean |log10 spectrum-shape error|")
    axis.set_title("Reference-path spectral distortion")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "path_spectrum_distortion.png", dpi=180)
    plt.close(fig)


def run(cfg: Config, output_dir: pathlib.Path, command: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    transform = build_transform(cfg)
    train_contexts = sample_contexts(cfg.train_samples, stable_seed(cfg.seed, "train-context"))
    test_contexts = sample_contexts(cfg.test_samples, stable_seed(cfg.seed, "test-context"))
    train_actions = synthesize_actions(
        train_contexts, cfg, noisy=True, seed=stable_seed(cfg.seed, "train-actions")
    )
    test_actions = synthesize_actions(
        test_contexts, cfg, noisy=False, seed=stable_seed(cfg.seed, "test-actions")
    )
    train_frequency = train_actions.reshape(cfg.train_samples, -1) @ transform.T
    action_power = np.mean(train_frequency**2, axis=0)
    feature_map = build_feature_map(cfg, transform)

    models: dict[str, FittedFlow] = {}
    for method in METHOD_ORDER:
        spec = METHOD_SPECS[method]
        if spec.psd_rho > 0 and spec.psd_rho != cfg.psd_rho:
            spec = MethodSpec(
                spec.name, spec.representation, spec.matched_source, cfg.psd_rho, spec.band_conditioned
            )
        models[method] = fit_method(
            train_actions, train_contexts, action_power, spec, feature_map, transform, cfg
        )

    summary_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    default_predictions: dict[str, np.ndarray] = {}
    source_spread_rows: list[dict[str, Any]] = []
    for context_noise in (0.0, 0.04, 0.08, 0.14):
        for method in METHOD_ORDER:
            prediction, source_predictions = integrate_model(
                models[method], test_contexts, cfg, context_noise
            )
            values = row_metrics(test_actions, prediction, transform, cfg)
            aggregates = aggregate_metrics(values)
            path_distortion, _ = path_spectrum_distortion(
                models[method].source_power_frequency, action_power, cfg
            )
            summary_rows.append(
                {
                    "method": method,
                    "label": LABELS[method],
                    "context_noise": context_noise,
                    **aggregates,
                    "path_spectrum_distortion": path_distortion,
                    "rank_budget": cfg.rank_budget,
                    "retained_parameter_proxy": models[method].retained_parameters,
                }
            )
            for trial in range(cfg.test_samples):
                trial_rows.append(
                    {
                        "method": method,
                        "context_noise": context_noise,
                        "trial": trial,
                        **{name: float(array[trial]) for name, array in values.items()},
                    }
                )
            source_spread_rows.append(
                {
                    "method": method,
                    "context_noise": context_noise,
                    "mean_source_prediction_std": float(np.mean(np.std(source_predictions, axis=0))),
                }
            )
            if context_noise == 0.0:
                default_predictions[method] = prediction

    path_rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        _, rows = path_spectrum_distortion(
            models[method].source_power_frequency, action_power, cfg
        )
        for row in rows:
            path_rows.append({"method": method, **row})

    default_by_method = {
        row["method"]: row for row in summary_rows if row["context_noise"] == 0.0
    }
    paired_full_vs_matched = {
        metric: paired_comparison(
            trial_rows,
            "frequency_balanced_conditioned",
            "dct_matched_source",
            metric,
        )
        for metric in ("success", "insertion_rmse", "high_band_rmse")
    }
    ablation_rows: list[dict[str, Any]] = []
    full = default_by_method["frequency_balanced_conditioned"]
    for method in METHOD_ORDER:
        row = default_by_method[method]
        ablation_rows.append(
            {
                "method": method,
                "removed_from_full": {
                    "time_domain_baseline": "DCT, matched source, PSD balance, band conditioning",
                    "plain_dct": "matched source, PSD balance, band conditioning",
                    "dct_matched_source": "PSD balance, band conditioning",
                    "dct_psd_balanced": "band conditioning",
                    "frequency_balanced_conditioned": "none (full toy variant)",
                }[method],
                "success": row["success"],
                "insertion_rmse": row["insertion_rmse"],
                "high_band_rmse": row["high_band_rmse"],
                "endpoint_error": row["endpoint_error"],
                "success_delta_vs_full_pp": 100.0 * (row["success"] - full["success"]),
                "insertion_rmse_delta_vs_full": row["insertion_rmse"] - full["insertion_rmse"],
                "high_band_rmse_delta_vs_full": row["high_band_rmse"] - full["high_band_rmse"],
            }
        )

    orthogonality_error = float(np.max(np.abs(transform @ transform.T - np.eye(transform.shape[0]))))
    reconstruction = train_actions.reshape(cfg.train_samples, -1) @ transform.T @ transform
    dct_reconstruction_error = float(
        np.max(np.abs(reconstruction - train_actions.reshape(cfg.train_samples, -1)))
    )
    time_plain_prediction_gap = float(
        np.max(
            np.abs(
                default_predictions["time_domain_baseline"]
                - default_predictions["plain_dct"]
            )
        )
    )
    power_bins = action_power.reshape(cfg.horizon, cfg.action_dim).mean(axis=1)
    dynamic_range_decades = float(
        np.log10(np.max(power_bins) / np.maximum(np.min(power_bins), 1e-14))
    )
    matched_distortion = default_by_method["dct_matched_source"]["path_spectrum_distortion"]
    white_distortion = default_by_method["plain_dct"]["path_spectrum_distortion"]
    sanity = {
        "dct_orthogonality_max_abs_error": orthogonality_error,
        "dct_round_trip_max_abs_error": dct_reconstruction_error,
        "time_vs_plain_dct_max_prediction_gap": time_plain_prediction_gap,
        "action_spectrum_dynamic_range_decades": dynamic_range_decades,
        "matched_source_reduces_path_distortion": bool(matched_distortion < white_distortion),
        "full_variant_improves_high_band_rmse_over_plain_dct": bool(
            full["high_band_rmse"] < default_by_method["plain_dct"]["high_band_rmse"]
        ),
        "full_variant_improves_insertion_rmse_over_plain_dct": bool(
            full["insertion_rmse"] < default_by_method["plain_dct"]["insertion_rmse"]
        ),
        "all_metrics_finite": bool(
            all(
                np.isfinite(value)
                for row in summary_rows
                for key, value in row.items()
                if isinstance(value, float)
            )
        ),
    }

    write_csv(output_dir / "summary_metrics.csv", list(summary_rows[0].keys()), summary_rows)
    write_csv(output_dir / "trial_metrics.csv", list(trial_rows[0].keys()), trial_rows)
    write_csv(output_dir / "ablations.csv", list(ablation_rows[0].keys()), ablation_rows)
    write_csv(output_dir / "path_spectrum.csv", list(path_rows[0].keys()), path_rows)
    write_csv(
        output_dir / "source_spread.csv",
        list(source_spread_rows[0].keys()),
        source_spread_rows,
    )

    plot_method_comparison(summary_rows, output_dir)
    plot_spectrum(action_power, summary_rows, output_dir, cfg)
    plot_robustness(summary_rows, output_dir)
    plot_representative(test_actions, default_predictions, output_dir, cfg)
    plot_path_distortion(path_rows, output_dir)

    metrics = {
        "experiment": "frequency_conditioned_action_flow",
        "source": {
            "paper": "Frequency-Conditioned Flow Matching for VLA Models",
            "arxiv": "2609.10405",
            "submitted": "2026-09-09",
        },
        "command": command,
        "config": asdict(cfg),
        "method_specs": {name: asdict(models[name].spec) for name in METHOD_ORDER},
        "band_ranks": {name: models[name].band_ranks for name in METHOD_ORDER},
        "default_metrics": default_by_method,
        "paired_full_vs_matched": paired_full_vs_matched,
        "sanity_checks": sanity,
        "claim_boundary": [
            "The model is random-feature ridge regression with fitted-response low-rank compression, not a VLA or trained neural action expert.",
            "The full toy variant uses explicit frequency-band rank allocation as a spectral-conditioning surrogate.",
            "No classifier-free guidance module or real robot success rate is reproduced.",
            "DCT alone is expected to be numerically equivalent to the time baseline under the paired orthonormal setup.",
        ],
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "sanity_checks.json").write_text(json.dumps(sanity, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--train-samples", type=int, default=Config.train_samples)
    parser.add_argument("--test-samples", type=int, default=Config.test_samples)
    parser.add_argument("--flow-samples-per-action", type=int, default=Config.flow_samples_per_action)
    parser.add_argument("--inference-sources", type=int, default=Config.inference_sources)
    parser.add_argument("--ode-steps", type=int, default=Config.ode_steps)
    parser.add_argument("--rank-budget", type=int, default=Config.rank_budget)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--smoke", action="store_true", help="Use a tiny verification configuration.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        seed=args.seed,
        train_samples=120 if args.smoke else args.train_samples,
        test_samples=48 if args.smoke else args.test_samples,
        flow_samples_per_action=1 if args.smoke else args.flow_samples_per_action,
        inference_sources=1 if args.smoke else args.inference_sources,
        ode_steps=6 if args.smoke else args.ode_steps,
        rank_budget=args.rank_budget,
    )
    command = " ".join(shlex.quote(part) for part in ["python", *os.sys.argv])
    metrics = run(cfg, args.output_dir.resolve(), command)
    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()),
        "default_metrics": {
            method: {
                "success": metrics["default_metrics"][method]["success"],
                "insertion_rmse": metrics["default_metrics"][method]["insertion_rmse"],
                "high_band_rmse": metrics["default_metrics"][method]["high_band_rmse"],
            }
            for method in METHOD_ORDER
        },
        "sanity_checks": metrics["sanity_checks"],
    }, indent=2))


if __name__ == "__main__":
    main()
