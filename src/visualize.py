"""
Visualization utilities:
1. Training loss curves
2. Prediction vs ground truth time series (per event)
3. Scatter plot (predicted vs actual)
4. Comparison bar chart across models (paper vs ours)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_training_curves(histories, save_dir, site):
    """
    Plot train/val loss curves for all models on one figure.
    histories: dict of {model_name: {"train_loss": [...], "val_loss": [...]}}
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, h in histories.items():
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(epochs, h["train_loss"], label=name)
        axes[1].plot(epochs, h["val_loss"], label=name)

    axes[0].set_title(f"Training Loss — {site}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title(f"Validation Loss — {site}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"loss_curves_{site}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_event_predictions(predictions, timestamps, event_date, site, save_dir):
    """
    Plot rainfall time series: ground truth vs all model predictions for one event.
    predictions: dict of {model_name: (y_true, y_pred)}
    timestamps: array of datetime for the event
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    # Plot ground truth (same for all models)
    first_key = next(iter(predictions))
    y_true = predictions[first_key][0]
    ax.plot(timestamps, y_true, "k-", linewidth=2, label="Ground Truth", zorder=10)

    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
    for i, (name, (_, y_pred)) in enumerate(predictions.items()):
        ax.plot(timestamps, y_pred, color=colors[i % len(colors)],
                linewidth=1.2, alpha=0.8, label=name)

    ax.set_title(f"Rainfall Estimation — {site}, {event_date}")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Rainfall Intensity (mm/h)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    fig.autofmt_xdate()

    plt.tight_layout()
    path = os.path.join(save_dir, f"event_{site}_{event_date}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_scatter(predictions, event_date, site, save_dir):
    """
    Scatter plots: predicted vs actual for each model (subplots).
    """
    n = len(predictions)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows), squeeze=False)

    for i, (name, (y_true, y_pred)) in enumerate(predictions.items()):
        ax = axes[i // cols][i % cols]
        ax.scatter(y_true, y_pred, s=8, alpha=0.4, edgecolors="none")

        # Perfect prediction line
        lims = [0, max(y_true.max(), y_pred.max()) * 1.1]
        ax.plot(lims, lims, "r--", linewidth=1, alpha=0.7)

        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Actual (mm/h)")
        ax.set_ylabel("Predicted (mm/h)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for j in range(i + 1, rows * cols):
        axes[j // cols][j % cols].set_visible(False)

    fig.suptitle(f"Scatter — {site}, {event_date}", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, f"scatter_{site}_{event_date}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_comparison_bars(our_results, paper_results, table_name, event_info, save_dir):
    """
    Grouped bar chart: our metrics vs paper metrics for each model.
    """
    model_names = list(our_results.keys())
    metrics = ["RMSE", "R2", "PCC", "MAE"]
    labels_display = ["RMSE", "R²", "PCC", "MAE"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    x = np.arange(len(model_names))
    width = 0.35

    for i, (metric, label) in enumerate(zip(metrics, labels_display)):
        ours = [our_results[m].get(metric, 0) for m in model_names]
        paper = [paper_results.get(m, {}).get(metric, 0) for m in model_names]

        bars1 = axes[i].bar(x - width / 2, ours, width, label="Ours", color="#3498db", alpha=0.85)
        bars2 = axes[i].bar(x + width / 2, paper, width, label="Paper", color="#e74c3c", alpha=0.85)

        axes[i].set_title(label, fontsize=12)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(model_names, rotation=30, ha="right", fontsize=9)
        axes[i].legend(fontsize=9)
        axes[i].grid(True, axis="y", alpha=0.3)

        # Add value labels
        for bar in bars1:
            h = bar.get_height()
            axes[i].annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=7)
        for bar in bars2:
            h = bar.get_height()
            axes[i].annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=7)

    site = event_info["site"]
    date = event_info["date"]
    fig.suptitle(f"{table_name}: {site}, {date} — Ours vs Paper", fontsize=14)
    plt.tight_layout()
    path = os.path.join(save_dir, f"comparison_{table_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
