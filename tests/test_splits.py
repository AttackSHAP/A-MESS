from __future__ import annotations

import numpy as np

from src.splits import SplitCache


def test_clean_split_is_nested_and_held_out() -> None:
    cache = SplitCache(
        num_masks=1 << 12,
        seed=2026,
    )
    train100, val100 = cache.get(3, 100, 500)
    train300, val300 = cache.get(3, 300, 500)
    np.testing.assert_array_equal(train100, train300[:100])
    np.testing.assert_array_equal(val100, val300)
    assert set(train300).isdisjoint(set(val300))
