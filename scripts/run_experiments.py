#!/usr/bin/env python3
"""Run AttackSHAP and A-MESS methods on the synthetic benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch

from src.selection import evaluate_selection_methods, evaluate_subset_quality_wide
from src.shapley import (
    compare_attribution,
    exact_shapley_from_values,
    leave_one_out_scores,
    singleton_scores,
)
from src.splits import SplitCache
from src.surrogate import (
    MODEL_ORDER,
    fit_surrogate,
    predict_all_values,
    value_fit_metrics,
)


TRAIN_SIZES = [100, 300, 500, 700, 900]
LEARNING_RATES = [5e-4, 1e-3, 3e-3, 5e-3]
SEED = 2026


def parse_int_list(text: str) -> list[int]:
    if ":" in text:
        start, stop, step = [int(value) for value in text.split(":")]
        return list(range(start, stop + 1, step))
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def parse_float_list(text: str) -> list[float]:
    return [float(value.strip()) for value in text.split(",") if value.strip()]


def parse_str_list(text: str) -> list[str]:
    return [value.strip() for value in text.split(",") if value.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def resolve_value_path(task: dict[str, Any], truth_path: Path) -> Path:
    relative = Path(task["subset_value_file"])
    candidates = [truth_path.parent / relative, truth_path.parent.parent / relative]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve utility table for task {task['task_id']}")


def attribution_row(
    dataset: str,
    task: dict[str, Any],
    method: str,
    phi_true: np.ndarray,
    phi_pred: np.ndarray,
    **extra: Any,
) -> dict[str, Any]:
    metrics = compare_attribution(phi_true, phi_pred).as_flat_dict()
    return {
        "dataset": dataset,
        "task_id": int(task["task_id"]),
        "task_type": task["task_type"],
        "method": method,
        **extra,
        **metrics,
        "sum_phi_true": float(np.sum(phi_true)),
        "sum_phi_pred": float(np.sum(phi_pred)),
        "efficiency_gap": float(np.sum(phi_pred) - np.sum(phi_true)),
    }


def select_tasks(
    tasks: list[dict[str, Any]], task_ids: list[int] | None, task_limit: int | None
) -> list[dict[str, Any]]:
    if task_ids is not None:
        keep = set(task_ids)
        tasks = [task for task in tasks if int(task["task_id"]) in keep]
    return tasks[:task_limit] if task_limit is not None else tasks


def run_task(
    task: dict[str, Any],
    truth_path: Path,
    dataset: str,
    n: int,
    split_cache: SplitCache,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    task_id = int(task["task_id"])
    value_path = resolve_value_path(task, truth_path)
    values = np.asarray(np.load(value_path, mmap_mode="r"), dtype=np.float64)
    phi_true = np.asarray(task["exact_phi"], dtype=np.float64)
    if args.recompute_exact_phi:
        phi_true = exact_shapley_from_values(values, n)

    attribution_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    value_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []

    if not args.skip_static_methods:
        attribution_rows.extend(
            [
                attribution_row(
                    dataset,
                    task,
                    "TopK-AOO",
                    phi_true,
                    singleton_scores(values, n),
                    query_budget=n + 1,
                ),
                attribution_row(
                    dataset,
                    task,
                    "TopK-LOO",
                    phi_true,
                    leave_one_out_scores(values, n),
                    query_budget=n + 1,
                ),
            ]
        )

    train_sizes = parse_int_list(args.train_sizes)
    learning_rates = parse_float_list(args.learning_rates)
    models = parse_str_list(args.models)
    k_values = parse_int_list(args.k_values)
    eval_rng = np.random.default_rng(args.seed + 100_000 + task_id)
    eval_masks = eval_rng.choice(
        len(values), size=min(args.value_eval_size, len(values)), replace=False
    ).astype(np.uint32)

    task_log_dir = out_dir / "logs" / f"task_{task_id:03d}"
    write_json(
        task_log_dir / "data_manifest.json",
        {
            "task_id": task_id,
            "task_type": task["task_type"],
            "config": task["config"],
            "value_path": str(value_path),
            "value_contract": "values[mask] = v(S_mask)",
            "num_values": len(values),
            "exact_phi": phi_true.tolist(),
        },
    )

    for train_size in train_sizes:
        best_fit = None
        best_row = None
        for learning_rate in learning_rates:
            train_masks, validation_masks = split_cache.get(
                task_id, train_size, args.validation_size
            )
            for model_index, model_name in enumerate(models):
                started = time.time()
                fit = fit_surrogate(
                    values=values,
                    n=n,
                    train_size=train_size,
                    validation_size=args.validation_size,
                    train_masks=train_masks,
                    validation_masks=validation_masks,
                    seed=(
                        args.seed
                        + task_id * 100_000
                        + train_size * 100
                        + int(round(learning_rate * 1_000_000))
                        + model_index
                    ),
                    model_name=model_name,
                    learning_rate=learning_rate,
                    epochs=args.epochs,
                    patience=args.patience,
                    min_delta=args.min_delta,
                    device=args.device,
                )
                row = {
                    "dataset": dataset,
                    "task_id": task_id,
                    "task_type": task["task_type"],
                    "train_size": train_size,
                    "learning_rate": learning_rate,
                    "model": model_name,
                    "epochs_ran": fit.epochs_ran,
                    "best_loss": fit.best_loss,
                    "validation_mse": fit.validation_mse,
                    "validation_rmse": fit.validation_rmse,
                    "validation_mae": fit.validation_mae,
                    "validation_r2": fit.validation_r2,
                    "baseline_mse": fit.baseline_mse,
                    "baseline_rmse": fit.baseline_rmse,
                    "baseline_r2": fit.baseline_r2,
                    "fit_seconds": time.time() - started,
                    "device": fit.device,
                    "split_policy": split_cache.label,
                    "train_mask_count": len(fit.train_masks),
                    "validation_mask_count": len(fit.validation_masks),
                }
                fit_rows.append(row)
                if best_fit is None or fit.validation_mse < best_fit.validation_mse:
                    best_fit = fit
                    best_row = row

        assert best_fit is not None and best_row is not None
        pred_values = predict_all_values(best_fit, n, batch_size=args.predict_batch_size)
        phi_pred = exact_shapley_from_values(pred_values, n)
        attribution_rows.append(
            attribution_row(
                dataset,
                task,
                "A-MESS-Surrogate",
                phi_true,
                phi_pred,
                train_size=train_size,
                query_budget=train_size,
                selected_by="lowest_validation_mse_across_model_grid",
                best_model=best_row["model"],
                best_learning_rate=best_row["learning_rate"],
                best_epochs_ran=best_row["epochs_ran"],
                best_validation_mse=best_row["validation_mse"],
                best_validation_r2=best_row["validation_r2"],
                best_device=best_row["device"],
            )
        )

        wide = evaluate_subset_quality_wide(
            values,
            pred_values,
            phi_true,
            phi_pred,
            k_values=k_values,
            n=n,
            num_random=args.random_trials,
            seed=args.seed + task_id + train_size,
        )
        value_row = {
            "dataset": dataset,
            "task_id": task_id,
            "task_type": task["task_type"],
            "train_size": train_size,
            "query_budget": train_size,
            **best_row,
            **value_fit_metrics(values, pred_values, eval_masks),
            **wide,
        }
        value_rows.append(value_row)

        for result in evaluate_selection_methods(
            values,
            n,
            k_values,
            phi_true=phi_true,
            phi_pred=phi_pred,
            pred_values=pred_values,
            random_trials=args.random_trials,
            seed=args.seed + task_id + train_size,
        ):
            selection_rows.append(
                {
                    "dataset": dataset,
                    "task_id": task_id,
                    "task_type": task["task_type"],
                    "train_size": train_size,
                    "query_budget": train_size,
                    "selected_surrogate_model": best_row["model"],
                    "selected_learning_rate": best_row["learning_rate"],
                    **result.as_dict(),
                }
            )

        write_json(
            task_log_dir / f"best_surrogate_train{train_size}.json",
            {
                "best_fit": best_row,
                "phi_true": phi_true.tolist(),
                "phi_pred": phi_pred.tolist(),
                "wide_subset_metrics": wide,
            },
        )

    return attribution_rows, selection_rows, value_rows, fit_rows


def runtime_manifest() -> dict[str, Any]:
    cuda_name = None
    if torch.cuda.is_available():
        cuda_name = torch.cuda.get_device_name(torch.cuda.current_device())
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": cuda_name,
    }


def run(args: argparse.Namespace) -> None:
    started = time.time()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Refusing to append to existing run: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    truth = json.loads(args.truth_path.read_text(encoding="utf-8"))
    n = int(truth["N"])
    tasks = select_tasks(truth["tasks"], args.task_ids, args.task_limit)
    dataset = args.dataset_name or args.truth_path.parent.name

    split_cache = SplitCache(num_masks=1 << n, seed=args.seed)
    write_json(
        args.out_dir / "run_meta.json",
        {
            "dataset": dataset,
            "truth_path": str(args.truth_path.resolve()),
            "task_ids": [int(task["task_id"]) for task in tasks],
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "runtime": runtime_manifest(),
        },
    )

    all_rows: tuple[list[dict[str, Any]], ...] = ([], [], [], [])
    for position, task in enumerate(tasks, start=1):
        print(f"[{dataset}] task {position}/{len(tasks)} id={int(task['task_id']):03d}", flush=True)
        rows = run_task(task, args.truth_path, dataset, n, split_cache, args, args.out_dir)
        for destination, source in zip(all_rows, rows):
            destination.extend(source)

    for filename, rows in zip(
        (
            "attribution_results.csv",
            "selection_results.csv",
            "value_learning_results.csv",
            "surrogate_fit_results.csv",
        ),
        all_rows,
    ):
        pd.DataFrame(rows).to_csv(args.out_dir / filename, index=False)
    print(f"Done in {(time.time() - started) / 60:.1f} min: {args.out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth-path", type=Path, required=True)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--task-limit", type=int, default=None)
    parser.add_argument("--task-ids", type=parse_int_list, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--recompute-exact-phi", action="store_true")
    parser.add_argument("--models", default=",".join(MODEL_ORDER))
    parser.add_argument("--train-sizes", default=",".join(map(str, TRAIN_SIZES)))
    parser.add_argument("--learning-rates", default=",".join(map(str, LEARNING_RATES)))
    parser.add_argument("--epochs", type=int, default=9999)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--validation-size", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--predict-batch-size", type=int, default=262144)
    parser.add_argument("--value-eval-size", type=int, default=20000)
    parser.add_argument("--k-values", default="1,3,5,7,9")
    parser.add_argument("--random-trials", type=int, default=100)
    parser.add_argument("--skip-static-methods", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
