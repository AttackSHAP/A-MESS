"""Minimal effective attack-subset selection methods and metrics."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .masks import subset_to_mask
from .shapley import leave_one_out_scores, singleton_scores, topk_indices


@dataclass(frozen=True)
class SelectionResult:
    method: str
    k: int
    subset: tuple[int, ...]
    utility: float
    random_mean: float
    random_std: float
    oracle_utility: float
    normalized_gain: float
    extra: dict[str, float | int | str | bool]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "method": self.method,
            "k": self.k,
            "subset": ",".join(map(str, self.subset)),
            "utility": self.utility,
            "random_mean": self.random_mean,
            "random_std": self.random_std,
            "oracle_utility": self.oracle_utility,
            "normalized_gain": self.normalized_gain,
        }
        out.update(self.extra)
        return out


def value_of_subset(values: np.ndarray, subset: Iterable[int]) -> float:
    return float(values[subset_to_mask(subset)])


def brute_force_best_subset(values: np.ndarray, n: int, k: int) -> tuple[tuple[int, ...], float]:
    best_subset: tuple[int, ...] | None = None
    best_value = -float("inf")
    for subset in itertools.combinations(range(n), k):
        value = value_of_subset(values, subset)
        if value > best_value:
            best_subset = tuple(int(x) for x in subset)
            best_value = value
    assert best_subset is not None
    return best_subset, float(best_value)


def greedy_subset(values: np.ndarray, n: int, k: int) -> tuple[int, ...]:
    chosen: list[int] = []
    remaining = set(range(n))
    for _ in range(k):
        best_player = None
        best_value = -float("inf")
        for player in remaining:
            candidate = chosen + [player]
            value = value_of_subset(values, candidate)
            if value > best_value:
                best_player = player
                best_value = value
        assert best_player is not None
        chosen.append(int(best_player))
        remaining.remove(best_player)
    return tuple(chosen)


def random_subset_stats(values: np.ndarray, n: int, k: int, num_trials: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    utilities = []
    for _ in range(num_trials):
        subset = tuple(rng.choice(n, size=k, replace=False).astype(int).tolist())
        utilities.append(value_of_subset(values, subset))
    return float(np.mean(utilities)), float(np.std(utilities)) if len(utilities) > 1 else 0.0


def normalized_gain(method_value: float, random_value: float, oracle_value: float, eps: float = 1e-12) -> float:
    denom = oracle_value - random_value
    if abs(denom) <= eps:
        return float("nan")
    return float((method_value - random_value) / denom)


def evaluate_selection_methods(
    true_values: np.ndarray,
    n: int,
    k_values: Iterable[int],
    phi_true: np.ndarray,
    phi_pred: np.ndarray | None = None,
    pred_values: np.ndarray | None = None,
    random_trials: int = 100,
    seed: int = 2026,
) -> list[SelectionResult]:
    """Evaluate attribution- and search-based subset selection methods."""

    results: list[SelectionResult] = []
    scores_aoo = singleton_scores(true_values, n)
    scores_loo = leave_one_out_scores(true_values, n)

    for k in k_values:
        random_mean, random_std = random_subset_stats(true_values, n, k, random_trials, seed + k)
        oracle_subset, oracle_value = brute_force_best_subset(true_values, n, k)

        method_subsets: list[tuple[str, tuple[int, ...], dict[str, float | int | str | bool]]] = [
            ("TopK-Shapley-Oracle", tuple(topk_indices(phi_true, k)), {}),
            ("TopK-AOO", tuple(topk_indices(scores_aoo, k)), {}),
            ("TopK-LOO", tuple(topk_indices(scores_loo, k)), {}),
            ("A-MESS-Greedy", greedy_subset(true_values, n, k), {}),
            ("OracleSearch", oracle_subset, {"is_upper_bound": True}),
        ]

        if phi_pred is not None:
            method_subsets.append(("TopK-AttackSHAP", tuple(topk_indices(phi_pred, k)), {}))
        if pred_values is not None:
            pred_best, pred_best_vhat = brute_force_best_subset(pred_values, n, k)
            method_subsets.append(("A-MESS-Surrogate", pred_best, {"vhat_utility": pred_best_vhat}))

        for method, subset, extra in method_subsets:
            utility = value_of_subset(true_values, subset)
            results.append(
                SelectionResult(
                    method=method,
                    k=k,
                    subset=tuple(int(x) for x in subset),
                    utility=utility,
                    random_mean=random_mean,
                    random_std=random_std,
                    oracle_utility=oracle_value,
                    normalized_gain=normalized_gain(utility, random_mean, oracle_value),
                    extra=extra,
                )
            )

        results.append(
            SelectionResult(
                method="Random",
                k=k,
                subset=(),
                utility=random_mean,
                random_mean=random_mean,
                random_std=random_std,
                oracle_utility=oracle_value,
                normalized_gain=0.0,
                extra={"num_random_trials": random_trials},
            )
        )

    return results


def evaluate_subset_quality_wide(
    true_values: np.ndarray,
    pred_values: np.ndarray,
    phi_true: np.ndarray,
    phi_pred: np.ndarray,
    k_values: Iterable[int] = (1, 3, 5, 7, 9),
    n: int = 20,
    num_random: int = 100,
    seed: int = 2026,
) -> dict[str, object]:
    """Return selection metrics for every requested subset size."""

    rng = np.random.default_rng(seed)
    results: dict[str, object] = {}

    for k in k_values:
        s_shap_gt = tuple(topk_indices(phi_true, k))
        v_shap_gt = value_of_subset(true_values, s_shap_gt)

        s_shap_pred = tuple(topk_indices(phi_pred, k))
        v_shap_pred = value_of_subset(true_values, s_shap_pred)
        vhat_shap_pred = value_of_subset(pred_values, s_shap_pred)

        s_oracle, v_oracle = brute_force_best_subset(true_values, n, k)
        scores_aoo = singleton_scores(true_values, n)
        scores_loo = leave_one_out_scores(true_values, n)
        s_aoo = tuple(topk_indices(scores_aoo, k))
        s_loo = tuple(topk_indices(scores_loo, k))
        s_greedy = greedy_subset(true_values, n, k)
        s_pred_greedy = greedy_subset(pred_values, n, k)
        s_learned_oracle, vhat_learned_oracle = brute_force_best_subset(pred_values, n, k)

        v_aoo = value_of_subset(true_values, s_aoo)
        v_loo = value_of_subset(true_values, s_loo)
        v_greedy = value_of_subset(true_values, s_greedy)
        v_pred_greedy = value_of_subset(true_values, s_pred_greedy)
        vhat_pred_greedy = value_of_subset(pred_values, s_pred_greedy)
        v_learned_oracle = value_of_subset(true_values, s_learned_oracle)

        random_values = []
        random_subsets = []
        for _ in range(num_random):
            subset = tuple(rng.choice(n, size=k, replace=False).astype(int).tolist())
            random_subsets.append(subset)
            random_values.append(value_of_subset(true_values, subset))
        v_random = float(np.mean(random_values))
        v_random_std = float(np.std(random_values))

        results[f"subset_oracle_top{k}"] = ",".join(map(str, s_oracle))
        results[f"subset_shap_gt_top{k}"] = ",".join(map(str, s_shap_gt))
        results[f"subset_shap_pred_top{k}"] = ",".join(map(str, s_shap_pred))
        results[f"subset_aoo_top{k}"] = ",".join(map(str, s_aoo))
        results[f"subset_loo_top{k}"] = ",".join(map(str, s_loo))
        results[f"subset_greedy_top{k}"] = ",".join(map(str, s_greedy))
        results[f"subset_pred_greedy_top{k}"] = ",".join(map(str, s_pred_greedy))
        results[f"subset_learned_oracle_top{k}"] = ",".join(map(str, s_learned_oracle))

        results[f"v_oracle_top{k}"] = v_oracle
        results[f"v_shap_gt_top{k}"] = v_shap_gt
        results[f"v_shap_pred_top{k}"] = v_shap_pred
        results[f"v_random_top{k}"] = v_random
        results[f"v_random_std_top{k}"] = v_random_std
        results[f"v_aoo_top{k}"] = v_aoo
        results[f"v_loo_top{k}"] = v_loo
        results[f"v_greedy_top{k}"] = v_greedy
        results[f"v_pred_greedy_top{k}"] = v_pred_greedy
        results[f"v_learned_oracle_top{k}"] = v_learned_oracle

        results[f"vhat_pred_greedy_top{k}"] = vhat_pred_greedy
        results[f"vhat_learned_oracle_top{k}"] = vhat_learned_oracle
        results[f"vhat_shap_pred_top{k}"] = vhat_shap_pred
        results[f"pred_greedy_optimism_gap_top{k}"] = float(vhat_pred_greedy - v_pred_greedy)
        results[f"learned_oracle_optimism_gap_top{k}"] = float(vhat_learned_oracle - v_learned_oracle)

        results[f"oracle_gain_shap_gt_vs_random_top{k}"] = normalized_gain(v_shap_gt, v_random, v_oracle, eps=1e-8)
        results[f"oracle_gain_shap_pred_vs_random_top{k}"] = normalized_gain(v_shap_pred, v_random, v_oracle, eps=1e-8)
        results[f"oracle_gain_aoo_vs_random_top{k}"] = normalized_gain(v_aoo, v_random, v_oracle, eps=1e-8)
        results[f"oracle_gain_loo_vs_random_top{k}"] = normalized_gain(v_loo, v_random, v_oracle, eps=1e-8)
        results[f"oracle_gain_greedy_gt_vs_random_top{k}"] = normalized_gain(v_greedy, v_random, v_oracle, eps=1e-8)
        results[f"oracle_gain_greedy_pred_vs_random_top{k}"] = normalized_gain(v_pred_greedy, v_random, v_oracle, eps=1e-8)
        results[f"oracle_gain_learned_oracle_vs_random_top{k}"] = normalized_gain(v_learned_oracle, v_random, v_oracle, eps=1e-8)

    return results
