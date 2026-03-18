"""
Evaluation metrics as defined in the paper:
- RMSE (Eq. 3)
- R² (Eq. 4)
- PCC (Eq. 5)
- MAE (Eq. 6)
"""

import numpy as np
import torch


def compute_metrics(y_true, y_pred):
    """
    Compute all 4 metrics.
    Args:
        y_true: np.array of ground truth values
        y_pred: np.array of predicted values
    Returns:
        dict with RMSE, R2, PCC, MAE
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    n = len(y_true)

    # RMSE
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # PCC (Pearson Correlation Coefficient)
    y_true_centered = y_true - np.mean(y_true)
    y_pred_centered = y_pred - np.mean(y_pred)
    numerator = np.sum(y_true_centered * y_pred_centered)
    denominator = np.sqrt(np.sum(y_true_centered ** 2) * np.sum(y_pred_centered ** 2))
    pcc = numerator / denominator if denominator > 0 else 0.0

    # MAE
    mae = np.mean(np.abs(y_true - y_pred))

    return {
        "RMSE": round(rmse, 2),
        "R2": round(r2, 2),
        "PCC": round(pcc, 2),
        "MAE": round(mae, 2),
    }


@torch.no_grad()
def evaluate_model(model, dataloader, device):
    """
    Run model on a DataLoader, return predictions and ground truth.
    """
    model.eval()
    all_preds = []
    all_targets = []

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        preds = model(X_batch).cpu().numpy().ravel()
        all_preds.append(preds)
        all_targets.append(y_batch.numpy().ravel())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    # Clip predictions: rainfall cannot be negative
    y_pred = np.clip(y_pred, 0, None)
    return y_true, y_pred


def evaluate_on_event(model, test_dataset, event_date, device,
                      batch_size=256, target_scaler=None):
    """
    Evaluate model on a specific date (event).
    Filters test dataset samples that fall on the given date.
    If target_scaler is provided, inverse-transforms predictions and targets
    back to original mm/h scale before computing metrics.
    """
    import pandas as pd

    event_start = pd.Timestamp(event_date, tz="UTC")
    event_end = event_start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    indices = []
    for i in range(len(test_dataset)):
        ts = test_dataset.get_timestamp(i)
        if event_start <= ts <= event_end:
            indices.append(i)

    if len(indices) == 0:
        return None, None, None

    subset = torch.utils.data.Subset(test_dataset, indices)
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)

    y_true, y_pred = evaluate_model(model, loader, device)

    # Inverse transform back to original mm/h scale
    if target_scaler == "log1p":
        y_true = np.expm1(y_true)  # inverse of log1p
        y_pred = np.expm1(y_pred)
        y_pred = np.clip(y_pred, 0, None)

    metrics = compute_metrics(y_true, y_pred)

    return metrics, y_true, y_pred
