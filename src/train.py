"""
Training loop with early stopping, LR scheduler, gradient clipping, and tqdm.
"""

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm


class WeightedMSELoss(nn.Module):
    """
    Weighted Mean Squared Error (WMSE).
    For rainfall estimation, we often weight the squared error by the intensity.
    Since targets are log1p-transformed log(1 + R), we use exp(target) as weights,
    which corresponds to (R + 1).
    """

    def __init__(self):
        super().__init__()

    def forward(self, inputs, targets):
        # inputs, targets are log1p-transformed rainfall intensities
        # weight = exp(target) = R + 1
        weights = torch.exp(targets)
        loss = weights * (inputs - targets) ** 2
        return loss.mean()


def train_model(model, train_loader, val_loader, cfg, device, model_name="Model"):
    """
    Train a model with:
    - Early stopping on validation loss
    - ReduceLROnPlateau scheduler
    - Gradient clipping (max_norm=1.0)
    """
    epochs = cfg["training"]["epochs"]
    lr = cfg["training"]["learning_rate"]
    patience = cfg["training"].get("patience", 20)
    grad_clip = cfg["training"].get("grad_clip", 1.0)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
    )

    # Criterion selection based on config
    loss_name = cfg["training"].get("loss", "mse").lower()
    if loss_name == "wmse":
        criterion = WeightedMSELoss()
    elif loss_name == "huber":
        criterion = nn.HuberLoss(delta=1.0)
    else:
        criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "lr": []}

    epoch_bar = tqdm(range(1, epochs + 1), desc=f"{model_name}", unit="epoch")

    for epoch in epoch_bar:
        # --- Train ---
        model.train()
        train_losses = []
        train_bar = tqdm(train_loader, desc="  Train", leave=False, unit="batch")
        for X_batch, y_batch in train_bar:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            train_losses.append(loss.item())
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = np.mean(train_losses)

        # --- Validate ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                val_losses.append(loss.item())

        avg_val_loss = np.mean(val_losses)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["lr"].append(current_lr)

        # Step scheduler
        scheduler.step(avg_val_loss)

        # --- Early stopping ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        epoch_bar.set_postfix(
            train=f"{avg_train_loss:.5f}",
            val=f"{avg_val_loss:.5f}",
            best=f"{best_val_loss:.5f}(e{best_epoch})",
            lr=f"{current_lr:.1e}",
            pat=f"{patience_counter}/{patience}",
        )

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    return model, history
