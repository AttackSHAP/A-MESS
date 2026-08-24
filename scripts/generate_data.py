#!/usr/bin/env python3
"""Generate synthetic utility arrays and exact AttackSHAP ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.games import (
    create_game_from_config,
    create_task_config,
    evaluate_all_masks,
)
from src.shapley import exact_shapley_from_values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--num-tasks", type=int, default=90)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--scalar-ratio", type=float, default=1 / 3)
    parser.add_argument("--vector-ratio", type=float, default=1 / 3)
    parser.add_argument("--value-dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel task-generation workers.")
    parser.add_argument(
        "--write-value-csv",
        action="store_true",
        help="Also write a per-task CSV with mask, subset, value. Large for n=20.",
    )
    return parser.parse_args()


def generate_one_task(
    task_id: int,
    n: int,
    num_tasks: int,
    base_seed: int,
    scalar_ratio: float,
    vector_ratio: float,
    value_dtype: str,
    out_dir_text: str,
    write_value_csv: bool,
) -> dict[str, object]:
    out_dir = Path(out_dir_text)
    value_dir = out_dir / "subset_values"
    task_log_dir = out_dir / "task_logs"
    csv_dir = out_dir / "subset_values_csv"
    dtype = np.float32 if value_dtype == "float32" else np.float64
    config = create_task_config(
        task_id=task_id,
        n=n,
        num_tasks=num_tasks,
        base_seed=base_seed,
        scalar_ratio=scalar_ratio,
        vector_ratio=vector_ratio,
    )
    game = create_game_from_config(config)
    values = evaluate_all_masks(game, n, dtype=dtype)
    value_path = value_dir / f"task_{task_id:03d}_{config['type']}_values.npy"
    np.save(value_path, values)
    csv_path = None
    if write_value_csv:
        csv_path = csv_dir / f"task_{task_id:03d}_{config['type']}_values.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["mask", "subset", "value"])
            writer.writeheader()
            for mask, value in enumerate(values):
                subset = [i for i in range(n) if (mask >> i) & 1]
                writer.writerow({"mask": mask, "subset": json.dumps(subset, separators=(",", ":")), "value": f"{float(value):.17g}"})

    phi = exact_shapley_from_values(values, n)
    task_record = {
        "task_id": task_id,
        "task_type": config["type"],
        "base_type": config["type"].capitalize(),
        "config": config,
        "exact_phi": phi.tolist(),
        "true_rank": np.argsort(phi)[::-1].astype(int).tolist(),
        "subset_value_file": str(value_path.relative_to(out_dir)),
        "subset_value_csv_file": str(csv_path.relative_to(out_dir)) if csv_path else None,
        "sanity": {
            "empty_value": float(values[0]),
            "grand_value": float(values[-1]),
            "phi_sum": float(np.sum(phi)),
            "efficiency_error": float(abs(np.sum(phi) - (values[-1] - values[0]))),
        },
    }
    (task_log_dir / f"task_{task_id:03d}.json").write_text(json.dumps(task_record, indent=2), encoding="utf-8")
    return task_record


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    value_dir = out_dir / "subset_values"
    task_log_dir = out_dir / "task_logs"
    csv_dir = out_dir / "subset_values_csv"
    value_dir.mkdir(parents=True, exist_ok=True)
    task_log_dir.mkdir(parents=True, exist_ok=True)
    if args.write_value_csv:
        csv_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    if args.jobs <= 1:
        for task_id in tqdm(range(args.num_tasks), desc="Generate synthetic tasks"):
            tasks.append(
                generate_one_task(
                    task_id,
                    args.n,
                    args.num_tasks,
                    args.base_seed,
                    args.scalar_ratio,
                    args.vector_ratio,
                    args.value_dtype,
                    str(out_dir),
                    args.write_value_csv,
                )
            )
    else:
        futures = []
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for task_id in range(args.num_tasks):
                futures.append(
                    pool.submit(
                        generate_one_task,
                        task_id,
                        args.n,
                        args.num_tasks,
                        args.base_seed,
                        args.scalar_ratio,
                        args.vector_ratio,
                        args.value_dtype,
                        str(out_dir),
                        args.write_value_csv,
                    )
                )
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generate synthetic tasks"):
                tasks.append(future.result())
    tasks.sort(key=lambda x: int(x["task_id"]))

    truth = {
        "N": args.n,
        "num_tasks": args.num_tasks,
        "base_seed": args.base_seed,
        "task_mix": {
            "scalar": int(args.num_tasks * args.scalar_ratio),
            "vector": int(args.num_tasks * args.vector_ratio),
            "random": args.num_tasks - int(args.num_tasks * args.scalar_ratio) - int(args.num_tasks * args.vector_ratio),
        },
        "utility_range": [0.0, 1.0],
        "subset_value_format": "npy_values_indexed_by_mask",
        "subset_value_contract": "For every task, subset_values/task_XXX_type_values.npy stores values[mask] = v(S_mask).",
        "write_value_csv": bool(args.write_value_csv),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "tasks": tasks,
    }
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(f"Saved truth and subset values under {out_dir}")


if __name__ == "__main__":
    main()
