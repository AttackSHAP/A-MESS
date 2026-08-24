"""Bit-mask helpers for subset-valued synthetic experiments."""

from __future__ import annotations

import numpy as np


def popcount(mask: int) -> int:
    mask = int(mask)
    if hasattr(mask, "bit_count"):
        return mask.bit_count()
    return bin(mask).count("1")


def all_masks(n: int) -> np.ndarray:
    return np.arange(1 << n, dtype=np.uint32)


def mask_to_subset(mask: int, n: int) -> list[int]:
    return [i for i in range(n) if (int(mask) >> i) & 1]


def subset_to_mask(subset) -> int:
    mask = 0
    for i in subset:
        mask |= 1 << int(i)
    return int(mask)


def masks_to_binary_matrix(masks: np.ndarray, n: int, dtype=np.float32) -> np.ndarray:
    masks = np.asarray(masks, dtype=np.uint32)
    shifts = np.arange(n, dtype=np.uint32)
    return ((masks[:, None] >> shifts) & 1).astype(dtype, copy=False)


def subset_sizes(n: int) -> np.ndarray:
    return np.fromiter((popcount(mask) for mask in range(1 << n)), dtype=np.int16)
