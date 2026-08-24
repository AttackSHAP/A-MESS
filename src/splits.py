"""Deterministic, nested train/validation subset splits."""

from __future__ import annotations

import random

import numpy as np


class SplitCache:
    """Reuse one seeded permutation for every training budget of a task."""

    def __init__(self, num_masks: int, seed: int):
        self.num_masks = int(num_masks)
        self.seed = int(seed)
        self._cache: dict[int, np.ndarray] = {}

    @property
    def label(self) -> str:
        return "task_seed_train_prefix_validation_tail"

    def get(
        self,
        task_id: int,
        train_size: int,
        validation_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if train_size + validation_size > self.num_masks:
            raise ValueError(
                f"train_size + validation_size must fit within {self.num_masks}; "
                f"got {train_size} + {validation_size}"
            )
        task_id = int(task_id)
        if task_id not in self._cache:
            indices = list(range(self.num_masks))
            random.Random(self.seed + task_id).shuffle(indices)
            self._cache[task_id] = np.asarray(indices, dtype=np.uint32)
        permutation = self._cache[task_id]
        return (
            permutation[: int(train_size)].copy(),
            permutation[-int(validation_size) :].copy(),
        )
