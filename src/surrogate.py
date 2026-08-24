"""
MLP surrogate learning for synthetic utility landscapes.

The training loop uses full-batch Adam, no target standardization, a held-out
validation tail of 2,000 masks, ``patience=100``, and ``min_delta=1e-6`` by
default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .masks import masks_to_binary_matrix


class MLP(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class MLPWithDropout(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class MLPBig(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class MLPBigWithDropout(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class MLPSmall(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class MLPSmallWithDropout(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class MLPHuge(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class MLPHugeWithDropout(nn.Module):
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


MODEL_REGISTRY: dict[str, Callable[[int], nn.Module]] = {
    "MLP": MLP,
    "MLP_withDropOut": MLPWithDropout,
    "MLP_big": MLPBig,
    "MLP_big_withDropOut": MLPBigWithDropout,
    "MLP_small": MLPSmall,
    "MLP_small_withDropOut": MLPSmallWithDropout,
    "MLP_huge": MLPHuge,
    "MLP_huge_withDropOut": MLPHugeWithDropout,
}

MODEL_ORDER = [
    "MLP",
    "MLP_withDropOut",
    "MLP_big",
    "MLP_big_withDropOut",
    "MLP_small",
    "MLP_small_withDropOut",
    "MLP_huge",
    "MLP_huge_withDropOut",
]


@dataclass
class SurrogateFit:
    model: nn.Module
    model_name: str
    train_size: int
    seed: int
    learning_rate: float
    epochs_ran: int
    best_loss: float
    validation_mse: float
    validation_rmse: float
    validation_mae: float
    validation_r2: float
    baseline_mse: float
    baseline_rmse: float
    baseline_r2: float
    train_masks: np.ndarray
    validation_masks: np.ndarray
    loss_history: list[float]
    validation_loss_history: list[float]
    device: str


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def pick_device(device: str) -> torch.device:
    if device != "auto":
        if device == "mps":
            if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
                raise RuntimeError(
                    "Requested device=mps, but torch.backends.mps.is_available() is false in this process. "
                    "Run from the local conda environment outside the restricted sandbox, or use --device auto/cpu."
                )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested device=cuda, but torch.cuda.is_available() is false.")
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fit_surrogate(
    values: np.ndarray,
    n: int,
    train_size: int,
    validation_size: int = 2000,
    train_masks: np.ndarray | None = None,
    validation_masks: np.ndarray | None = None,
    seed: int = 2026,
    model_name: str = "MLP_small",
    learning_rate: float = 1e-3,
    epochs: int = 9999,
    patience: int = 100,
    min_delta: float = 1e-6,
    device: str = "auto",
) -> SurrogateFit:
    """Fit a full-batch MLP surrogate with validation-based early stopping."""

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_name={model_name!r}. Available: {sorted(MODEL_REGISTRY)}")
    if train_size <= 0 or train_size > len(values):
        raise ValueError(f"train_size must be in [1, {len(values)}], got {train_size}")

    set_seed(seed)
    if train_masks is None or validation_masks is None:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(values)).astype(np.uint32)
        train_masks = indices[:train_size]
        validation_masks = indices[train_size : train_size + validation_size]
    else:
        train_masks = np.asarray(train_masks, dtype=np.uint32)
        validation_masks = np.asarray(validation_masks, dtype=np.uint32)

    X_train = masks_to_binary_matrix(train_masks, n, dtype=np.float32)
    y_train = np.asarray(values[train_masks], dtype=np.float32)
    X_val = masks_to_binary_matrix(validation_masks, n, dtype=np.float32)
    y_val = np.asarray(values[validation_masks], dtype=np.float32)

    torch_device = pick_device(device)
    model = MODEL_REGISTRY[model_name](n).to(torch_device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    X_t = torch.as_tensor(X_train, dtype=torch.float32, device=torch_device)
    y_t = torch.as_tensor(y_train[:, None], dtype=torch.float32, device=torch_device)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=torch_device)
    y_val_t = torch.as_tensor(y_val[:, None], dtype=torch.float32, device=torch_device)

    best_state = None
    best_loss = float("inf")
    best_loss_mean = float("inf")
    bad_epochs = 0
    loss_history: list[float] = []
    validation_loss_history: list[float] = []

    for epoch in range(int(epochs)):
        model.train()
        pred = model(X_t)
        loss = criterion(pred, y_t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        current_loss = float(loss.detach().cpu().item())
        loss_history.append(current_loss)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t)
        current_val_loss = float(val_loss.detach().cpu().item())
        validation_loss_history.append(current_val_loss)
        current_mean_loss = float(np.mean(validation_loss_history[-50:]))

        if current_val_loss < best_loss - min_delta:
            best_loss = current_val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        elif current_mean_loss < best_loss_mean - min_delta:
            best_loss_mean = current_mean_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        pred_val = model(X_val_t).detach().cpu().numpy().reshape(-1)
    val_mse = float(mean_squared_error(y_val, pred_val))
    baseline_pred = np.full_like(y_val, fill_value=float(np.mean(y_train)), dtype=np.float32)
    baseline_mse = float(mean_squared_error(y_val, baseline_pred))

    return SurrogateFit(
        model=model,
        model_name=model_name,
        train_size=int(train_size),
        seed=int(seed),
        learning_rate=float(learning_rate),
        epochs_ran=epoch + 1,
        best_loss=best_loss,
        validation_mse=val_mse,
        validation_rmse=float(np.sqrt(val_mse)),
        validation_mae=float(mean_absolute_error(y_val, pred_val)),
        validation_r2=float(r2_score(y_val, pred_val)),
        baseline_mse=baseline_mse,
        baseline_rmse=float(np.sqrt(baseline_mse)),
        baseline_r2=float(r2_score(y_val, baseline_pred)),
        train_masks=train_masks,
        validation_masks=validation_masks,
        loss_history=loss_history,
        validation_loss_history=validation_loss_history,
        device=str(torch_device),
    )


def predict_all_values(fit: SurrogateFit, n: int, batch_size: int = 65536) -> np.ndarray:
    num_masks = 1 << n
    out = np.empty(num_masks, dtype=np.float64)
    device = torch.device(fit.device)
    fit.model.to(device)
    fit.model.eval()

    with torch.no_grad():
        for start in range(0, num_masks, batch_size):
            end = min(num_masks, start + batch_size)
            masks = np.arange(start, end, dtype=np.uint32)
            X = masks_to_binary_matrix(masks, n, dtype=np.float32)
            X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
            y = fit.model(X_t).detach().cpu().numpy().reshape(-1)
            out[start:end] = y.astype(np.float64)
    out[0] = 0.0
    return out


def value_fit_metrics(true_values: np.ndarray, pred_values: np.ndarray, eval_masks: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(true_values[eval_masks], dtype=np.float64)
    y_pred = np.asarray(pred_values[eval_masks], dtype=np.float64)
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "value_mse": mse,
        "value_rmse": float(np.sqrt(mse)),
        "value_mae": float(mean_absolute_error(y_true, y_pred)),
        "value_r2": float(r2_score(y_true, y_pred)),
    }
