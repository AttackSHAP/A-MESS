"""Exact AttackSHAP and project-specific attribution helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .masks import mask_to_subset, popcount


TOPK_DEFAULT = (1, 3, 5, 7, 9)


@dataclass(frozen=True)
class AttributionMetrics:
    phi_mse: float
    phi_mae: float
    pearson: float
    spearman: float
    topk_overlap: dict[int, float]

    def as_flat_dict(self) -> dict[str, float]:
        metrics = {
            "phi_mse": self.phi_mse,
            "phi_mae": self.phi_mae,
            "pearson": self.pearson,
            "spearman": self.spearman,
        }
        metrics.update({f"top{k}_overlap": value for k, value in self.topk_overlap.items()})
        return metrics


def shapley_weights(n: int) -> np.ndarray:
    weights = np.zeros(n, dtype=np.float64)
    denominator = math.factorial(n)
    for size in range(n):
        weights[size] = (
            math.factorial(size) * math.factorial(n - size - 1) / denominator
        )
    return weights


def exact_shapley_from_values(
    values: np.ndarray,
    n: int,
    sizes: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact AttackSHAP from ``values[mask] = v(S_mask)``."""

    values = np.asarray(values, dtype=np.float64)
    if values.shape[0] != (1 << n):
        raise ValueError(f"Expected {1 << n} values for n={n}, got {values.shape[0]}")
    if sizes is None:
        sizes = np.fromiter((popcount(mask) for mask in range(1 << n)), dtype=np.int16)

    weights = shapley_weights(n)
    masks = np.arange(1 << n, dtype=np.uint32)
    phi = np.zeros(n, dtype=np.float64)
    for player in range(n):
        bit = np.uint32(1 << player)
        without_player = masks[(masks & bit) == 0]
        phi[player] = np.sum(
            weights[sizes[without_player]]
            * (values[without_player | bit] - values[without_player])
        )
    return phi


def topk_indices(scores: np.ndarray, k: int) -> list[int]:
    return np.argsort(np.asarray(scores))[::-1][:k].astype(int).tolist()


def topk_overlap(reference: np.ndarray, candidate: np.ndarray, k: int) -> float:
    expected = set(topk_indices(reference, k))
    predicted = set(topk_indices(candidate, k))
    return len(expected & predicted) / float(k)


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Average tied ranks for Spearman correlation without SciPy."""

    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def safe_pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def compare_attribution(
    phi_true: np.ndarray,
    phi_pred: np.ndarray,
    topk: Iterable[int] = TOPK_DEFAULT,
) -> AttributionMetrics:
    phi_true = np.asarray(phi_true, dtype=np.float64)
    phi_pred = np.asarray(phi_pred, dtype=np.float64)
    return AttributionMetrics(
        phi_mse=float(np.mean((phi_true - phi_pred) ** 2)),
        phi_mae=float(np.mean(np.abs(phi_true - phi_pred))),
        pearson=safe_pearson(phi_true, phi_pred),
        spearman=safe_pearson(rankdata_average(phi_true), rankdata_average(phi_pred)),
        topk_overlap={k: topk_overlap(phi_true, phi_pred, k) for k in topk},
    )


def singleton_scores(values: np.ndarray, n: int) -> np.ndarray:
    """Attack-only-one (AOO) contributions."""

    return np.asarray([values[1 << i] - values[0] for i in range(n)], dtype=np.float64)


def leave_one_out_scores(values: np.ndarray, n: int) -> np.ndarray:
    """Leave-one-out (LOO) contributions."""

    grand = (1 << n) - 1
    return np.asarray(
        [values[grand] - values[grand ^ (1 << i)] for i in range(n)],
        dtype=np.float64,
    )


def subset_values_from_game(game, n: int) -> np.ndarray:
    values = np.empty(1 << n, dtype=np.float64)
    for mask in range(1 << n):
        values[mask] = game.evaluate(mask_to_subset(mask, n))
    return values
