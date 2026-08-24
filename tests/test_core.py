from __future__ import annotations

import numpy as np

from src.games import create_game_from_config, create_task_config, evaluate_all_masks
from src.selection import normalized_gain
from src.shapley import exact_shapley_from_values


def test_fast_enumeration_matches_direct_evaluate_path() -> None:
    config = create_task_config(0, n=8, num_tasks=9)
    fast_game = create_game_from_config(config)
    fast = evaluate_all_masks(fast_game, 8)

    direct_game = create_game_from_config(config)
    direct = np.asarray(
        [
            direct_game.evaluate([i for i in range(8) if (mask >> i) & 1])
            for mask in range(1 << 8)
        ]
    )
    np.testing.assert_allclose(fast, direct, rtol=0.0, atol=1e-14)


def test_exact_shapley_efficiency() -> None:
    config = create_task_config(7, n=8, num_tasks=9)
    values = evaluate_all_masks(create_game_from_config(config), 8)
    phi = exact_shapley_from_values(values, 8)
    assert abs(phi.sum() - (values[-1] - values[0])) < 1e-12


def test_normalized_gain_contract() -> None:
    assert np.isclose(normalized_gain(0.7, 0.3, 0.8), 0.8)
