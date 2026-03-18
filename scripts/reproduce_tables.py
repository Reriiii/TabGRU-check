"""
Load saved checkpoints and reproduce TABLE VIII & IX without retraining.

Usage:
    python scripts/reproduce_tables.py
    python scripts/reproduce_tables.py --config configs/default.yaml
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import yaml
import torch
import numpy as np
from tabulate import tabulate

from src.preprocessing import build_site_dataset
from src.dataset import CMLRainfallDataset
from src.evaluate import evaluate_on_event
from src.models import MODEL_REGISTRY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = list(MODEL_REGISTRY.keys())

    events = {
        "TABLE_VIII": cfg["data"]["events"]["table_viii"],
        "TABLE_IX": cfg["data"]["events"]["table_ix"],
    }

    sites_needed = set(ev["site"] for ev in events.values())

    # Build datasets
    site_datasets = {}
    for site in sites_needed:
        data = build_site_dataset(cfg, site)
        window_size = cfg["model"]["window_size"]
        test_ds = CMLRainfallDataset(data["test_X"], data["test_y"], window_size)
        site_datasets[site] = {
            "test_ds": test_ds,
            "input_size": len(data["feature_cols"]),
            "target_scaler": data.get("target_scaler"),
        }

    for table_name, event_info in events.items():
        site = event_info["site"]
        print(f"\n{'='*70}")
        print(f"  {table_name}: {site} site, {event_info['date']}")
        print(f"{'='*70}")

        rows = []
        for model_name in model_names:
            ckpt_path = f"outputs/checkpoints/{model_name}_{site}.pt"
            if not os.path.exists(ckpt_path):
                print(f"  Checkpoint not found: {ckpt_path}, skipping {model_name}")
                continue

            input_size = site_datasets[site]["input_size"]
            model = MODEL_REGISTRY[model_name](input_size, cfg)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device)

            target_scaler = site_datasets[site].get("target_scaler")
            metrics, _, _ = evaluate_on_event(
                model, site_datasets[site]["test_ds"], event_info["date"], device,
                target_scaler=target_scaler,
            )

            if metrics:
                rows.append([model_name, metrics["RMSE"], metrics["R2"], metrics["PCC"], metrics["MAE"]])

        headers = ["Model", "RMSE", "R²", "PCC", "MAE"]
        print(tabulate(rows, headers=headers, tablefmt="grid"))


if __name__ == "__main__":
    main()
