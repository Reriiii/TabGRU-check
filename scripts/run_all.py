"""
Main script: Train all 6 models on both sites, evaluate on TABLE VIII & IX events.

Usage:
    python scripts/run_all.py
    python scripts/run_all.py --config configs/default.yaml
    python scripts/run_all.py --models TabGRU BiGRU  # run specific models only
"""

import sys
import os
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
import numpy as np
import pandas as pd
from tabulate import tabulate

from src.preprocessing import build_site_dataset
from src.dataset import create_dataloaders, CMLRainfallDataset
from src.train import train_model
from src.evaluate import compute_metrics, evaluate_on_event
from src.models import MODEL_REGISTRY
from src.visualize import (
    plot_training_curves,
    plot_event_predictions,
    plot_scatter,
    plot_comparison_bars,
)


def get_device(cfg):
    if cfg["training"]["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg["training"]["device"])


def run_experiment(cfg, model_names=None):
    device = get_device(cfg)
    print(f"Using device: {device}")

    if model_names is None:
        model_names = list(MODEL_REGISTRY.keys())

    vis_dir = "outputs/results"
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs("outputs/checkpoints", exist_ok=True)

    events = {
        "TABLE_VIII": cfg["data"]["events"]["table_viii"],
        "TABLE_IX": cfg["data"]["events"]["table_ix"],
    }

    paper_results = {
        "TABLE_VIII": {
            "RNN":       {"RMSE": 0.14, "R2": 0.54, "PCC": 0.89, "MAE": 0.05},
            "Transformer": {"RMSE": 0.16, "R2": 0.36, "PCC": 0.68, "MAE": 0.06},
            "GRU":       {"RMSE": 0.12, "R2": 0.64, "PCC": 0.81, "MAE": 0.04},
            "BiGRU":     {"RMSE": 0.11, "R2": 0.60, "PCC": 0.80, "MAE": 0.04},
            "Trans-GRU": {"RMSE": 0.18, "R2": 0.22, "PCC": 0.52, "MAE": 0.06},
            "TabGRU":    {"RMSE": 0.11, "R2": 0.65, "PCC": 0.80, "MAE": 0.04},
        },
        "TABLE_IX": {
            "RNN":       {"RMSE": 1.32, "R2": 0.67, "PCC": 0.89, "MAE": 0.44},
            "Transformer": {"RMSE": 1.37, "R2": 0.64, "PCC": 0.83, "MAE": 0.49},
            "GRU":       {"RMSE": 1.09, "R2": 0.76, "PCC": 0.90, "MAE": 0.38},
            "BiGRU":     {"RMSE": 0.79, "R2": 0.86, "PCC": 0.96, "MAE": 0.30},
            "Trans-GRU": {"RMSE": 1.03, "R2": 0.76, "PCC": 0.90, "MAE": 0.38},
            "TabGRU":    {"RMSE": 0.66, "R2": 0.87, "PCC": 0.98, "MAE": 0.26},
        },
    }

    # Determine which sites we need
    sites_needed = set()
    for ev in events.values():
        sites_needed.add(ev["site"])

    # Preprocess each site
    site_data = {}
    site_loaders = {}
    for site in sites_needed:
        data = build_site_dataset(cfg, site)
        site_data[site] = data
        train_loader, val_loader, test_loader, test_ds = create_dataloaders(data, cfg)
        site_loaders[site] = {
            "train": train_loader,
            "val": val_loader,
            "test": test_loader,
            "test_ds": test_ds,
        }

    # Storage for visualization
    all_results = {}
    # {site: {model_name: history}}
    all_histories = {site: {} for site in sites_needed}
    # {table_name: {model_name: (y_true, y_pred)}}
    all_predictions = {t: {} for t in events}
    # {table_name: {model_name: timestamps}}
    all_timestamps = {t: None for t in events}

    # =========================================================================
    # Train and evaluate
    # =========================================================================
    for model_name in model_names:
        print(f"\n{'#'*60}")
        print(f"# Model: {model_name}")
        print(f"{'#'*60}")

        ModelClass = MODEL_REGISTRY[model_name]

        for site in sites_needed:
            print(f"\n--- Site: {site} ---")
            input_size = len(site_data[site]["feature_cols"])

            torch.manual_seed(42)
            np.random.seed(42)

            model = ModelClass(input_size, cfg)
            param_count = sum(p.numel() for p in model.parameters())
            print(f"  Parameters: {param_count:,}")

            loaders = site_loaders[site]

            model, history = train_model(
                model, loaders["train"], loaders["val"], cfg, device,
                model_name=f"{model_name}/{site}",
            )
            all_histories[site][model_name] = history

            # Save checkpoint
            ckpt_path = f"outputs/checkpoints/{model_name}_{site}.pt"
            torch.save(model.state_dict(), ckpt_path)

            # Evaluate on relevant events
            for table_name, event_info in events.items():
                if event_info["site"] != site:
                    continue

                target_scaler = site_data[site].get("target_scaler")
                metrics, y_true, y_pred = evaluate_on_event(
                    model, loaders["test_ds"], event_info["date"], device,
                    target_scaler=target_scaler,
                )

                if metrics is None:
                    print(f"  WARNING: No data for event {event_info['date']} at {site}")
                    continue

                key = f"{table_name}_{model_name}"
                all_results[key] = {
                    "table": table_name,
                    "model": model_name,
                    "site": site,
                    "date": event_info["date"],
                    "metrics": metrics,
                    "n_samples": len(y_true),
                }
                all_predictions[table_name][model_name] = (y_true, y_pred)

                # Build timestamps for the event (once per table)
                if all_timestamps[table_name] is None:
                    test_ds = loaders["test_ds"]
                    event_start = pd.Timestamp(event_info["date"], tz="UTC")
                    event_end = event_start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
                    ts_list = []
                    for i in range(len(test_ds)):
                        t = test_ds.get_timestamp(i)
                        if event_start <= t <= event_end:
                            ts_list.append(t)
                    all_timestamps[table_name] = ts_list

                print(f"  {table_name} ({event_info['date']}): {metrics}")

    # =========================================================================
    # Print comparison tables
    # =========================================================================
    for table_name in events:
        print(f"\n{'='*70}")
        print(f"  {table_name}: {events[table_name]['site']} site, {events[table_name]['date']}")
        print(f"  {events[table_name]['description']}")
        print(f"{'='*70}")

        rows = []
        for model_name in model_names:
            key = f"{table_name}_{model_name}"
            if key in all_results:
                m = all_results[key]["metrics"]
                p = paper_results.get(table_name, {}).get(model_name, {})
                rows.append([
                    model_name,
                    m["RMSE"], p.get("RMSE", ""),
                    m["R2"], p.get("R2", ""),
                    m["PCC"], p.get("PCC", ""),
                    m["MAE"], p.get("MAE", ""),
                ])

        headers = [
            "Model",
            "RMSE(ours)", "RMSE(paper)",
            "R²(ours)", "R²(paper)",
            "PCC(ours)", "PCC(paper)",
            "MAE(ours)", "MAE(paper)",
        ]
        print(tabulate(rows, headers=headers, tablefmt="grid"))

    # =========================================================================
    # Visualization
    # =========================================================================
    print(f"\n{'='*60}")
    print("Generating visualizations...")
    print(f"{'='*60}")

    # 1. Training loss curves per site
    for site in sites_needed:
        if all_histories[site]:
            plot_training_curves(all_histories[site], vis_dir, site)

    # 2. Event prediction time series + scatter
    for table_name, event_info in events.items():
        preds = all_predictions[table_name]
        if not preds:
            continue

        timestamps = all_timestamps[table_name]
        if timestamps:
            ts_arr = pd.to_datetime(timestamps)
            plot_event_predictions(
                preds, ts_arr,
                event_info["date"], event_info["site"], vis_dir,
            )
            plot_scatter(
                preds, event_info["date"], event_info["site"], vis_dir,
            )

    # 3. Comparison bar charts (ours vs paper)
    for table_name, event_info in events.items():
        our_metrics = {}
        for model_name in model_names:
            key = f"{table_name}_{model_name}"
            if key in all_results:
                our_metrics[model_name] = all_results[key]["metrics"]
        if our_metrics:
            plot_comparison_bars(
                our_metrics, paper_results.get(table_name, {}),
                table_name, event_info, vis_dir,
            )

    # Save results JSON
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable = {}
    for k, v in all_results.items():
        serializable[k] = {
            "table": v["table"],
            "model": v["model"],
            "site": v["site"],
            "date": v["date"],
            "metrics": {mk: convert(mv) for mk, mv in v["metrics"].items()},
            "n_samples": v["n_samples"],
        }

    results_path = "outputs/results/experiment_results.json"
    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {results_path}")


def main():
    parser = argparse.ArgumentParser(description="TabGRU reproduction experiment")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Specific models to run (e.g. TabGRU BiGRU)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_experiment(cfg, args.models)


if __name__ == "__main__":
    main()
