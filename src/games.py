"""Synthetic cooperative-game value functions for attack-subset experiments."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class ValueConfig:
    """Configurable knobs for the synthetic utility landscape."""

    output_scale: float = 1.0
    max_exact_n: int = 24
    base_transform: str = "log1p"
    base_weight: float = 1.0
    family_size: int = 4
    family_bonus_weight: float = 0.20
    family_bonus_transform: str = "sqrt"
    interaction_weight: float = 0.05
    interaction_low: float = -1.0
    interaction_high: float = 1.0
    random_noise_scale: float = 0.25

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any] | None = None) -> "ValueConfig":
        data = {}
        if config:
            nested = config.get("value_config", config.get("utility_config", {})) or {}
            for key in cls.__dataclass_fields__:
                if key in config:
                    data[key] = config[key]
                if key in nested:
                    data[key] = nested[key]
        return cls(**data)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class AggregatorFactory:
    @staticmethod
    def linear(ws: np.ndarray) -> float:
        return float(np.sum(ws))

    @staticmethod
    def wood_bucket(ws: np.ndarray) -> float:
        return float(np.min(ws)) if len(ws) else 0.0

    @staticmethod
    def superstar(ws: np.ndarray) -> float:
        return float(np.max(ws)) if len(ws) else 0.0

    @staticmethod
    def synergy_sqrt(ws: np.ndarray) -> float:
        return float(np.sum(ws) * np.sqrt(len(ws))) if len(ws) else 0.0


def stable_uint32_seed(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


class BaseValueFunction(ABC):
    """Base class for deterministic subset value functions."""

    def __init__(
        self,
        n_methods: int,
        seed: int,
        value_config: ValueConfig | Mapping[str, Any] | None = None,
        task_config: Mapping[str, Any] | None = None,
    ):
        if n_methods is None or seed is None:
            raise ValueError("n_methods and seed are required")
        self.n_methods = int(n_methods)
        self.seed = int(seed)
        if isinstance(value_config, ValueConfig):
            self.cfg = value_config
        else:
            merged = dict(task_config or {})
            if value_config:
                merged["value_config"] = value_config
            self.cfg = ValueConfig.from_mapping(merged)

        self.rng = np.random.default_rng(self.seed)
        self.cache: dict[frozenset[int], float] = {}
        self.real_eval_count = 0

        self._normalization_fitted = False
        self._latent_min = 0.0
        self._latent_max = 0.0

        raw_m = self.rng.uniform(
            self.cfg.interaction_low,
            self.cfg.interaction_high,
            (self.n_methods, self.n_methods),
        )
        self.matrix = (raw_m + raw_m.T) / 2.0
        np.fill_diagonal(self.matrix, 0.0)

    def evaluate(self, subset: Iterable[int]) -> float:
        subset_key = frozenset(int(x) for x in subset)
        if not subset_key:
            return 0.0
        if subset_key in self.cache:
            return self.cache[subset_key]

        self.real_eval_count += 1
        value = self._transform_output(self.evaluate_latent(subset_key))
        self.cache[subset_key] = value
        return value

    def evaluate_latent(self, subset: Iterable[int]) -> float:
        idx = sorted(int(x) for x in subset)
        if not idx:
            return 0.0
        return self._compute_latent_from_idx(idx)

    def reset_eval_stats(self) -> None:
        self.cache = {}
        self.real_eval_count = 0

    def get_normalization_stats(self) -> dict[str, float]:
        self._ensure_normalization_fitted()
        return {
            "latent_min": float(self._latent_min),
            "latent_max": float(self._latent_max),
            "output_scale": float(self.cfg.output_scale),
        }

    def _compute_latent_from_idx(self, idx: list[int]) -> float:
        raw_base = max(0.0, float(self._compute_base(idx)))
        base_term = self._transform_base(raw_base) * self.cfg.base_weight
        family_term = self._compute_family_bonus(idx)
        interaction_term = self._compute_pairwise_interaction(idx)
        return max(0.0, base_term + family_term + interaction_term)

    def _transform_base(self, raw_base: float) -> float:
        if self.cfg.base_transform == "log1p":
            return float(np.log1p(raw_base))
        if self.cfg.base_transform == "sqrt":
            return float(np.sqrt(raw_base))
        if self.cfg.base_transform == "identity":
            return float(raw_base)
        raise ValueError(f"Unknown base_transform={self.cfg.base_transform!r}")

    def _compute_family_bonus(self, idx: list[int]) -> float:
        if self.cfg.family_bonus_transform == "none" or self.cfg.family_bonus_weight == 0.0:
            return 0.0
        if self.cfg.family_size <= 0:
            raise ValueError("family_size must be positive")

        n_families = len({i // self.cfg.family_size for i in idx})
        if self.cfg.family_bonus_transform == "count":
            bonus = float(n_families)
        elif self.cfg.family_bonus_transform == "sqrt":
            bonus = float(np.sqrt(n_families))
        elif self.cfg.family_bonus_transform == "log1p":
            bonus = float(np.log1p(n_families))
        else:
            raise ValueError(f"Unknown family_bonus_transform={self.cfg.family_bonus_transform!r}")
        return self.cfg.family_bonus_weight * bonus

    def _compute_pairwise_interaction(self, idx: list[int]) -> float:
        if self.cfg.interaction_weight == 0.0 or len(idx) < 2:
            return 0.0
        sub_m = self.matrix[np.ix_(idx, idx)]
        return float(self.cfg.interaction_weight * np.sum(np.triu(sub_m, k=1)))

    def _transform_output(self, latent: float) -> float:
        self._ensure_normalization_fitted()
        denom = self._latent_max - self._latent_min
        if denom <= 1e-12:
            return 0.0
        value = self.cfg.output_scale * (latent - self._latent_min) / denom
        return float(np.clip(value, 0.0, self.cfg.output_scale))

    def _ensure_normalization_fitted(self) -> None:
        if self._normalization_fitted:
            return
        if self.n_methods > self.cfg.max_exact_n:
            raise ValueError(
                "Exact normalization enumerates all 2^N subsets. "
                f"n_methods={self.n_methods} exceeds max_exact_n={self.cfg.max_exact_n}."
            )

        latent_min = 0.0
        latent_max = 0.0
        for mask in range(1, 1 << self.n_methods):
            latent = self._compute_latent_from_idx(mask_to_subset(mask, self.n_methods))
            latent_min = min(latent_min, latent)
            latent_max = max(latent_max, latent)
        self._latent_min = float(latent_min)
        self._latent_max = float(latent_max)
        self._normalization_fitted = True

    @abstractmethod
    def _compute_base(self, subset: list[int]) -> float:
        raise NotImplementedError


class ScalarFunction(BaseValueFunction):
    def __init__(
        self,
        n_methods: int | None = None,
        seed: int | None = None,
        init_type: str = "Normal",
        agg_name: str = "linear",
        config: Mapping[str, Any] | None = None,
    ):
        if config:
            n_methods = config.get("n", n_methods)
            seed = config.get("seed", seed)
            init_type = config.get("init", init_type)
            agg_name = config.get("agg", agg_name)
        super().__init__(n_methods, seed, task_config=config)
        self.init_type = init_type
        self.agg_name = agg_name

        if init_type == "Normal":
            self.weights = self.rng.normal(1.0, 0.2, self.n_methods)
        elif init_type == "Pareto":
            self.weights = self.rng.pareto(2.0, self.n_methods)
        elif init_type == "Default":
            self.weights = self.rng.uniform(0.1, 1.0, self.n_methods)
        else:
            raise ValueError(f"Unknown scalar init_type={init_type!r}")

    def _compute_base(self, subset: list[int]) -> float:
        agg = getattr(AggregatorFactory, self.agg_name, None)
        if agg is None:
            raise ValueError(f"Unknown scalar aggregator={self.agg_name!r}")
        return max(0.0, agg(self.weights[subset]))


class VectorFunction(BaseValueFunction):
    def __init__(
        self,
        n_methods: int | None = None,
        seed: int | None = None,
        dim: int = 10,
        config: Mapping[str, Any] | None = None,
    ):
        if config:
            n_methods = config.get("n", n_methods)
            seed = config.get("seed", seed)
            dim = config.get("dim", dim)
        super().__init__(n_methods, seed, task_config=config)
        self.dim = int(dim)
        self.magnitudes = self.rng.uniform(1.0, 5.0, self.n_methods)
        raw_dirs = self.rng.normal(0.0, 1.0, (self.n_methods, self.dim))
        norms = np.maximum(np.linalg.norm(raw_dirs, axis=1, keepdims=True), 1e-12)
        self.vectors = raw_dirs / norms * self.magnitudes[:, None]

    def _compute_base(self, subset: list[int]) -> float:
        return float(np.linalg.norm(np.sum(self.vectors[subset], axis=0)))


class RandomFunction(BaseValueFunction):
    def __init__(
        self,
        n_methods: int | None = None,
        seed: int | None = None,
        config: Mapping[str, Any] | None = None,
    ):
        if config:
            n_methods = config.get("n", n_methods)
            seed = config.get("seed", seed)
        super().__init__(n_methods, seed, task_config=config)
        self.base_potentials = self.rng.uniform(0.1, 0.5, self.n_methods)

    def _compute_base(self, subset: list[int]) -> float:
        base_sum = sum(float(self.base_potentials[i]) for i in subset)
        if self.cfg.random_noise_scale == 0.0:
            return max(0.0, base_sum)

        local_seed = stable_uint32_seed("random_base_noise", self.seed, ",".join(map(str, subset)))
        local_rng = np.random.default_rng(local_seed)
        noise = float(local_rng.normal(0.0, self.cfg.random_noise_scale))
        return max(0.0, base_sum + noise)


def create_game_from_config(config: Mapping[str, Any]) -> BaseValueFunction:
    sim_type = config["type"]
    if sim_type == "scalar":
        return ScalarFunction(config=config)
    if sim_type == "vector":
        return VectorFunction(config=config)
    if sim_type == "random":
        return RandomFunction(config=config)
    raise ValueError(f"Unknown synthetic game type={sim_type!r}")


def create_task_config(
    task_id: int,
    n: int,
    num_tasks: int,
    base_seed: int = 1000,
    scalar_ratio: float = 1 / 3,
    vector_ratio: float = 1 / 3,
) -> dict[str, Any]:
    scalar_aggs = ["linear", "wood_bucket", "superstar", "synergy_sqrt"]
    scalar_inits = ["Normal", "Pareto", "Default"]
    vector_dims = [5, 10, 20]
    num_scalar = int(num_tasks * scalar_ratio)
    num_vector = int(num_tasks * vector_ratio)

    seed = base_seed + task_id
    if task_id < num_scalar:
        return {
            "type": "scalar",
            "n": n,
            "seed": seed,
            "init": scalar_inits[task_id % len(scalar_inits)],
            "agg": scalar_aggs[task_id % len(scalar_aggs)],
        }
    if task_id < num_scalar + num_vector:
        return {
            "type": "vector",
            "n": n,
            "seed": seed,
            "dim": vector_dims[task_id % len(vector_dims)],
        }
    return {"type": "random", "n": n, "seed": seed}


def mask_to_subset(mask: int, n: int) -> list[int]:
    return [i for i in range(n) if (mask >> i) & 1]


def evaluate_all_masks(game: BaseValueFunction, n: int, dtype=np.float64) -> np.ndarray:
    """Enumerate and normalize a complete utility table in one pass."""

    latent = np.empty(1 << n, dtype=np.float64)
    for mask in range(1 << n):
        latent[mask] = game.evaluate_latent(mask_to_subset(mask, n))

    game._latent_min = float(np.min(latent))
    game._latent_max = float(np.max(latent))
    game._normalization_fitted = True
    denom = game._latent_max - game._latent_min
    if denom <= 1e-12:
        values = np.zeros_like(latent)
    else:
        values = game.cfg.output_scale * (latent - game._latent_min) / denom
        values = np.clip(values, 0.0, game.cfg.output_scale)
    values[0] = 0.0
    return values.astype(dtype, copy=False)
