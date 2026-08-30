"""Train one model at one horizon and write everything needed to reproduce it.

The loop is deliberately the same for both architectures. Same optimiser, same
learning rate, same batch size, same stopping rule — if the Transformer needed a
warmup schedule and the LSTM did not, any difference in the results would be a
difference between two training recipes rather than between two models.

The loss is computed in the scaled space, where a bad hour in the Bronx weighs
as much as a bad hour in Manhattan. Selection is on validation MAE in that same
space; the conversion back to pickup counts happens in the evaluator.

    uv run python -m taxi_demand.train --model lstm --horizon 24
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from taxi_demand.aggregate import MODELLED_BOROUGHS
from taxi_demand.dataset import LOOKBACK, SPLITS, build_datasets
from taxi_demand.features import DemandScaler
from taxi_demand.models import build_model, count_parameters

DATA_PATH = "data/hourly_demand_raw.csv"
RUNS_DIR = "runs"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_series(path=DATA_PATH):
    return pd.read_csv(path, index_col="hour", parse_dates=["hour"])


def run_epoch(model, loader, criterion, optimiser=None):
    """One pass over a loader. Trains when given an optimiser, otherwise scores.

    Returns mean loss and mean absolute error, both in scaled space, weighted by
    batch size so a short final batch does not count as much as a full one.
    """
    training = optimiser is not None
    model.train(training)
    totals = {"loss": 0.0, "mae": 0.0, "n": 0}

    with torch.set_grad_enabled(training):
        for x, y in loader:
            predicted = model(x)
            loss = criterion(predicted, y)
            if training:
                optimiser.zero_grad()
                loss.backward()
                # Long sequences and recurrence make exploding gradients a real
                # possibility; clipping costs nothing and removes the failure mode.
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            batch = len(x)
            totals["loss"] += loss.item() * batch
            totals["mae"] += (predicted - y).abs().mean().item() * batch
            totals["n"] += batch

    return totals["loss"] / totals["n"], totals["mae"] / totals["n"]


def train(model_name, horizon, epochs=100, batch_size=64, lr=1e-3, patience=8,
          seed=42, data_path=DATA_PATH, runs_dir=RUNS_DIR, limit_months=None):
    set_seed(seed)
    torch.set_num_threads(torch.get_num_threads())

    series = load_series(data_path)
    splits = SPLITS
    if limit_months:
        # Sanity-run mode: shorten the training split so a smoke test finishes in
        # seconds. Validation and test are left alone so the shapes stay honest.
        start, end = SPLITS["train"]
        shortened = (pd.Timestamp(start) + pd.DateOffset(months=limit_months)).strftime("%Y-%m-%d")
        splits = {**SPLITS, "train": (start, shortened)}

    scaler = DemandScaler()
    datasets, feature_names = build_datasets(series, scaler, horizon, LOOKBACK, splits)
    loaders = {
        name: DataLoader(dataset, batch_size=batch_size, shuffle=(name == "train"))
        for name, dataset in datasets.items()
    }

    model = build_model(model_name, len(feature_names), horizon, len(MODELLED_BOROUGHS))
    criterion = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    # Halve the learning rate when validation stops improving, before giving up
    # on it entirely — often worth another epoch or two of progress.
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=3)

    run_dir = Path(runs_dir) / f"{model_name}_{horizon}h"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": model_name, "horizon": horizon, "lookback": LOOKBACK,
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "patience": patience,
        "seed": seed, "parameters": count_parameters(model),
        "features": feature_names, "boroughs": MODELLED_BOROUGHS,
        "splits": {k: list(v) for k, v in splits.items()},
        "windows": {k: len(d) for k, d in datasets.items()},
        "scaler": scaler.to_dict(),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    print(f"{model_name} H={horizon}  {config['parameters']:,} params  "
          f"{len(datasets['train']):,} train / {len(datasets['val']):,} val windows")

    history, best_val, best_epoch = [], float("inf"), -1
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_loss, train_mae = run_epoch(model, loaders["train"], criterion, optimiser)
        val_loss, val_mae = run_epoch(model, loaders["val"], criterion)
        schedule.step(val_mae)

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_mae": train_mae,
            "val_loss": val_loss, "val_mae": val_mae,
            "lr": optimiser.param_groups[0]["lr"], "seconds": time.time() - started,
        })

        improved = val_mae < best_val
        if improved:
            best_val, best_epoch = val_mae, epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"  epoch {epoch:3d}  train {train_loss:.4f}  val_mae {val_mae:.4f}"
              f"  {history[-1]['seconds']:.0f}s{'  *' if improved else ''}")

        # Early stopping on validation MAE, not training loss: the training loss
        # will keep falling long after the model has stopped generalising.
        if epoch - best_epoch >= patience:
            print(f"  stopping: no improvement in {patience} epochs")
            break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    config["best_epoch"], config["best_val_mae"] = best_epoch, best_val
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"  best val MAE {best_val:.4f} at epoch {best_epoch} -> {run_dir}")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lstm", "transformer"], required=True)
    parser.add_argument("--horizon", type=int, choices=[1, 24], required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--runs-dir", default=RUNS_DIR)
    parser.add_argument("--limit-months", type=int, default=None,
                        help="shorten the training split, for smoke tests")
    args = parser.parse_args()

    train(args.model, args.horizon, epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, patience=args.patience, seed=args.seed, data_path=args.data,
          runs_dir=args.runs_dir, limit_months=args.limit_months)


if __name__ == "__main__":
    main()
