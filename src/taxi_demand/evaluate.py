"""Score forecasts, in pickup counts, per borough.

Everything here works in count space, never in the scaled space the loss is
computed in. An error of 0.1 standard deviations is not a quantity anyone can
act on; forty missed pickups in an hour is.

Four measures, because no single one is honest on its own:

- **MAE** and **RMSE** are the headline, but they are in counts, so Manhattan's
  errors are two orders of magnitude larger than the Bronx's and an average
  across boroughs is really just Manhattan.
- **MASE** divides by how well seasonal naive does on the training period, which
  puts every borough on the same footing. Below 1 beats that bar, above 1 loses
  to it. The baseline's own MASE is reported alongside so the bar is visible.
- **sMAPE** rather than MAPE, because the Bronx has hours with zero pickups and
  MAPE divides by them.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from taxi_demand.aggregate import MODELLED_BOROUGHS
from taxi_demand.baselines import SEASON, RidgeLags, persistence, seasonal_naive, window_targets
from taxi_demand.dataset import LOOKBACK, SPLITS, WindowDataset, split_frames, window_starts
from taxi_demand.features import DemandScaler, build_features
from taxi_demand.models import build_model
from taxi_demand.plotting import (
    BOROUGH_COLOURS, GRID, INK, MODEL_COLOURS, MODEL_LABELS, MUTED, SURFACE,
    thousands, use_house_style,
)


def mae(actual, predicted, axis=None):
    return np.abs(actual - predicted).mean(axis=axis)


def rmse(actual, predicted, axis=None):
    return np.sqrt(((actual - predicted) ** 2).mean(axis=axis))


def smape(actual, predicted, axis=None):
    """Symmetric MAPE as a percentage, 0-200.

    Hours where both the actual and the forecast are zero score 0 rather than
    NaN: predicting no demand when there was none is correct, not undefined.
    """
    denominator = (np.abs(actual) + np.abs(predicted)) / 2
    ratio = np.divide(np.abs(actual - predicted), denominator,
                      out=np.zeros_like(denominator, dtype=np.float64),
                      where=denominator > 0)
    return 100 * ratio.mean(axis=axis)


def mase_scale(train_counts, season=SEASON):
    """Per-borough denominator for MASE: in-sample seasonal-naive MAE.

    Taken from the training split only, so the scale is a fixed property of the
    dataset rather than something that shifts with whatever is being scored.
    """
    return np.abs(train_counts[season:] - train_counts[:-season]).mean(axis=0)


def score(actual, predicted, scale, boroughs, mask=None):
    """Per-borough metrics for one set of forecasts.

    actual and predicted are (n_windows, horizon, n_boroughs). mask, if given,
    is a (n_windows, horizon) boolean selecting which predicted hours count —
    used to keep the doubled fall-back DST hours out of the score.
    """
    actual, predicted = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if mask is not None:
        actual, predicted = actual[mask], predicted[mask]
    else:
        actual, predicted = actual.reshape(-1, actual.shape[-1]), predicted.reshape(-1, predicted.shape[-1])

    errors = mae(actual, predicted, axis=0)
    return pd.DataFrame({
        "borough": list(boroughs),
        "MAE": errors,
        "RMSE": rmse(actual, predicted, axis=0),
        "MASE": errors / scale,
        "sMAPE": smape(actual, predicted, axis=0),
        "mean_actual": actual.mean(axis=0),
    })


def score_by_step(actual, predicted, scale, boroughs):
    """The same metrics broken out by how far ahead the hour is.

    Only interesting for the 24-hour horizon, where the question is how fast
    accuracy decays as the forecast reaches further out.
    """
    actual, predicted = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    frames = []
    for step in range(actual.shape[1]):
        frame = score(actual[:, step:step + 1], predicted[:, step:step + 1], scale, boroughs)
        frame.insert(0, "step", step + 1)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarise(scored):
    """One row per model: the borough-averaged MASE and sMAPE.

    MAE is deliberately not averaged across boroughs — in counts that average is
    dominated by Manhattan and says almost nothing about the other three.
    """
    return pd.Series({
        "MASE": scored["MASE"].mean(),
        "sMAPE": scored["sMAPE"].mean(),
        "worst_borough": scored.loc[scored["MASE"].idxmax(), "borough"],
        "worst_MASE": scored["MASE"].max(),
    })


def scoring_mask(index, starts, lookback, horizon, dst_artifact):
    """(n_windows, horizon) mask that drops DST-artifact target hours.

    The November fall-back hour holds two real hours of trips stacked into one
    label. No forecast should be graded against it.
    """
    rows = starts[:, None] + lookback + np.arange(horizon)[None, :]
    return ~np.asarray(dst_artifact, dtype=bool)[rows]


# --------------------------------------------------------------------------
# Running the comparison: load each trained run, forecast the test split, and
# score it against the same windows the baselines are scored on.
# --------------------------------------------------------------------------

DATA_PATH = "data/hourly_demand_raw.csv"
RUNS_DIR = "runs"
RESULTS_DIR = "results"
BASELINE_NAMES = ["persistence", "seasonal_naive", "ridge_lags"]


def load_run(run_dir):
    """Rebuild a trained model and its scaler from what training wrote out.

    The scaler comes from config.json rather than being refit, so evaluation
    inverts predictions with exactly the numbers training used.
    """
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    model = build_model(config["model"], len(config["features"]), config["horizon"],
                        len(config["boroughs"]))
    model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=True))
    model.eval()
    return model, DemandScaler.from_dict(config["scaler"]), config


def predict(model, dataset, scaler, batch_size=256):
    """Forecast a whole split and convert back to pickup counts."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        scaled = torch.cat([model(x) for x, _ in loader]).numpy()
    return scaler.inverse_transform(scaled)


def test_windows(series, horizon, splits=SPLITS, boroughs=MODELLED_BOROUGHS):
    """Everything needed to score one horizon, computed once.

    The window starts here are the same ones build_datasets produces, so models
    and baselines are graded on an identical set of hours.
    """
    frames = split_frames(series, splits)
    counts = {name: frame[boroughs].to_numpy(dtype=np.float64) for name, frame in frames.items()}
    starts = {
        name: window_starts(len(frame), LOOKBACK, horizon,
                            frame["is_outage"].to_numpy(dtype=bool))
        for name, frame in frames.items()
    }
    return frames, counts, starts


def baseline_predictions(frames, counts, starts, horizon, boroughs=MODELLED_BOROUGHS):
    """Forecasts from all three baselines on the test split.

    The ridge is fit on the training windows here rather than being loaded, so
    the whole baseline set is reproducible from the series alone.
    """
    ridge = RidgeLags(horizon, boroughs).fit(counts["train"], frames["train"].index, starts["train"])
    return {
        "persistence": persistence(counts["test"], starts["test"], LOOKBACK, horizon),
        "seasonal_naive": seasonal_naive(counts["test"], starts["test"], LOOKBACK, horizon),
        "ridge_lags": ridge.predict(counts["test"], frames["test"].index, starts["test"]),
    }


def model_predictions(series, frames, starts, horizon, runs_dir=RUNS_DIR,
                      boroughs=MODELLED_BOROUGHS):
    """Forecasts from every trained run at this horizon."""
    predictions, configs = {}, {}
    for name in ("lstm", "transformer"):
        run_dir = Path(runs_dir) / f"{name}_{horizon}h"
        if not (run_dir / "best.pt").exists():
            continue
        model, scaler, config = load_run(run_dir)
        frame = frames["test"]
        features, _ = build_features(frame, scaler, boroughs)
        dataset = WindowDataset(features, features[:, :len(boroughs)],
                                starts["test"], LOOKBACK, horizon)
        predictions[name] = predict(model, dataset, scaler)
        configs[name] = config
    return predictions, configs


def collect(series=None, horizons=(1, 24), data_path=DATA_PATH, runs_dir=RUNS_DIR,
            boroughs=MODELLED_BOROUGHS):
    """Score every predictor at every horizon.

    Returns the per-borough table, the per-horizon-step table, and the raw
    forecasts, so the results notebook can plot without recomputing any of it.
    """
    series = pd.read_csv(data_path, index_col="hour", parse_dates=["hour"]) if series is None else series
    per_borough, per_step, forecasts = [], [], {}

    for horizon in horizons:
        frames, counts, starts = test_windows(series, horizon)
        scale = mase_scale(counts["train"])
        actual = window_targets(counts["test"], starts["test"], LOOKBACK, horizon)
        mask = scoring_mask(frames["test"].index, starts["test"], LOOKBACK, horizon,
                            frames["test"]["is_dst_artifact"])

        predictions = baseline_predictions(frames, counts, starts, horizon, boroughs)
        models, _ = model_predictions(series, frames, starts, horizon, runs_dir, boroughs)
        predictions.update(models)
        forecasts[horizon] = {"actual": actual, "starts": starts["test"],
                              "index": frames["test"].index, "predictions": predictions}

        for name, predicted in predictions.items():
            scored = score(actual, predicted, scale, boroughs, mask)
            scored.insert(0, "horizon", horizon)
            scored.insert(1, "predictor", name)
            per_borough.append(scored)
            if horizon > 1:
                stepped = score_by_step(actual, predicted, scale, boroughs)
                stepped.insert(0, "horizon", horizon)
                stepped.insert(1, "predictor", name)
                per_step.append(stepped)

    return (pd.concat(per_borough, ignore_index=True),
            pd.concat(per_step, ignore_index=True) if per_step else pd.DataFrame(),
            forecasts)


def main():
    use_house_style()
    results = Path(RESULTS_DIR)
    results.mkdir(parents=True, exist_ok=True)
    per_borough, per_step, forecasts = collect()
    per_borough.to_csv(results / "metrics.csv", index=False)
    if not per_step.empty:
        per_step.to_csv(results / "metrics_by_step.csv", index=False)

    for horizon, group in per_borough.groupby("horizon"):
        print(f"\n=== test split, {horizon}h ahead — MASE by borough ===")
        print(group.pivot(index="predictor", columns="borough", values="MASE")
              .reindex(columns=MODELLED_BOROUGHS).round(3).to_string())
    written = save_figures(per_borough, per_step, forecasts, results, RUNS_DIR)
    print(f"\nwritten to {results}/: metrics.csv, metrics_by_step.csv, "
          f"and {len(written)} figures")



# --------------------------------------------------------------------------
# Figures. Defined here rather than in the notebook so the images written by
# the CLI and the ones rendered in 02_results.ipynb are the same figures.
# --------------------------------------------------------------------------


def _titles(fig, title, subtitle):
    """Title and standfirst above the axes, left-aligned to the figure.

    Placed with fig.text after tight_layout so a long subtitle never lands on
    top of a panel title, which suptitle cannot promise.
    """
    fig.tight_layout()
    fig.text(0, 1.05, title, fontsize=13, weight="bold", color=INK, ha="left", va="bottom")
    fig.text(0, 1.01, subtitle, fontsize=9.5, color=MUTED, ha="left", va="bottom")


def plot_training_curves(runs_dir=RUNS_DIR, boroughs=MODELLED_BOROUGHS):
    """Validation MAE per epoch, one panel per run.

    Scaled space, not counts — this is the quantity early stopping watched, and
    showing anything else would misrepresent how the models were selected.
    """
    runs = sorted(Path(runs_dir).glob("*/history.csv"))
    fig, axes = plt.subplots(1, len(runs), figsize=(3.2 * len(runs), 2.8), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, path in zip(axes, runs):
        history = pd.read_csv(path)
        name, horizon = path.parent.name.rsplit("_", 1)
        colour = MODEL_COLOURS[name]
        # A mid grey, not the grid colour, or the train line disappears into the
        # gridlines it crosses.
        ax.plot(history["epoch"], history["train_mae"], color="#b4b2a8", linewidth=2, label="train")
        ax.plot(history["epoch"], history["val_mae"], color=colour, linewidth=2, label="validation")
        best = history.loc[history["val_mae"].idxmin()]
        ax.scatter([best["epoch"]], [best["val_mae"]], s=44, color=colour, zorder=4,
                   edgecolor=SURFACE, linewidth=2)
        ax.annotate(f"best {best['val_mae']:.3f}", (best["epoch"], best["val_mae"]),
                    textcoords="offset points", xytext=(8, -16), fontsize=8, color=colour,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5), zorder=5)
        ax.set_title(f"{MODEL_LABELS[name]}, {horizon} ahead")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("MAE (scaled)")
    axes[0].legend(loc="upper right")
    axes[0].margins(y=0.12)

    _titles(fig, "Both models stop improving early",
            "Validation MAE per epoch. The marked point is the checkpoint kept for testing.")
    return fig


def plot_mase_by_borough(per_borough, horizon, boroughs=MODELLED_BOROUGHS):
    """Every predictor against the seasonal-naive bar, one panel per borough.

    Faceting by borough rather than grouping into one axis keeps the MASE scale
    comparable across panels while letting each borough's ordering be read on
    its own.
    """
    frame = per_borough[per_borough["horizon"] == horizon]
    order = [p for p in (*BASELINE_NAMES, "lstm", "transformer")
             if p in set(frame["predictor"])]
    fig, axes = plt.subplots(1, len(boroughs), figsize=(3.0 * len(boroughs), 3.0), sharex=True)

    for ax, borough in zip(np.atleast_1d(axes), boroughs):
        rows = frame[frame["borough"] == borough].set_index("predictor").reindex(order)
        positions = np.arange(len(order))[::-1]
        ax.barh(positions, rows["MASE"], height=0.62,
                color=[MODEL_COLOURS[p] for p in order])
        ax.axvline(1.0, color=INK, linewidth=1, linestyle="--", zorder=3)
        for pos, value in zip(positions, rows["MASE"]):
            # A surface-coloured backing keeps the reference line from running
            # through labels on bars that land near 1.0.
            ax.text(value + 0.04, pos, f"{value:.2f}", va="center", fontsize=8, color=MUTED,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2))
        ax.set_yticks(positions, [MODEL_LABELS[p] for p in order], fontsize=8)
        ax.set_xlim(0, max(1.15, frame["MASE"].max() * 1.18))
        ax.set_title(borough, color=BOROUGH_COLOURS[borough])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("MASE")

    _titles(fig, f"Test-split accuracy, {horizon} hour{'s' if horizon > 1 else ''} ahead",
            "MASE against the training-period seasonal-naive error. "
            "The dashed line is that bar: left of it beats repeating last week.")
    return fig


def plot_forecast_window(forecasts, horizon, borough, start=None, hours=168,
                         boroughs=MODELLED_BOROUGHS):
    """Actual demand against each model's forecast over one test week."""
    bundle = forecasts[horizon]
    index, starts = bundle["index"], bundle["starts"]
    target_hours = starts + LOOKBACK
    column = list(boroughs).index(borough)

    first = 0 if start is None else int(np.searchsorted(target_hours, index.get_loc(start)))
    window = slice(first, first + hours)
    when = index[target_hours[window]]

    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(when, bundle["actual"][window, 0, column], color=INK, linewidth=1.6, label="actual")
    for name in ("seasonal_naive", "lstm", "transformer"):
        if name in bundle["predictions"]:
            ax.plot(when, bundle["predictions"][name][window, 0, column],
                    color=MODEL_COLOURS[name], linewidth=1.4, alpha=0.9,
                    label=MODEL_LABELS[name])
    thousands(ax)
    ax.set_ylabel("pickups per hour")
    ax.legend(loc="upper left", ncol=4)

    step = "the next hour" if horizon == 1 else "the first hour of each 24-hour forecast"
    _titles(fig, f"{borough}: one week of the test split",
            f"Forecasts of {step}, against what actually happened.")
    return fig


def plot_error_by_step(per_step, horizon=24, boroughs=MODELLED_BOROUGHS):
    """How fast accuracy decays across the 24-hour horizon."""
    # Persistence is left out: a day ahead it is five times worse than anything
    # else and its curve alone sets a y-scale that flattens the real comparison.
    frame = per_step[(per_step["horizon"] == horizon) & (per_step["predictor"] != "persistence")]
    order = [p for p in (*BASELINE_NAMES, "lstm", "transformer") if p in set(frame["predictor"])]
    fig, axes = plt.subplots(1, len(boroughs), figsize=(3.0 * len(boroughs), 2.9), sharex=True)

    for ax, borough in zip(np.atleast_1d(axes), boroughs):
        rows = frame[frame["borough"] == borough]
        for name in order:
            series = rows[rows["predictor"] == name]
            ax.plot(series["step"], series["MASE"], color=MODEL_COLOURS[name],
                    linewidth=1.8, label=MODEL_LABELS[name])
        ax.axhline(1.0, color=INK, linewidth=1, linestyle="--", zorder=3)
        ax.set_title(borough, color=BOROUGH_COLOURS[borough])
        ax.set_xlabel("hours ahead")
        ax.set_xticks([1, 6, 12, 18, 24])
    np.atleast_1d(axes)[0].set_ylabel("MASE")
    np.atleast_1d(axes)[-1].legend(loc="lower right", fontsize=8)

    _titles(fig, "Accuracy across the 24-hour horizon",
            "MASE at each step, persistence omitted. A flat line means the forecast is no worse "
            "a day out than an hour out.")
    return fig


def plot_residual_by_hour(forecasts, horizon, boroughs=MODELLED_BOROUGHS):
    """Signed bias by hour of day, as a share of that hour's demand.

    Signed, not absolute: the question is not how big the errors are but whether
    they lean consistently one way. As a percentage rather than in counts,
    because a 5% wobble in Manhattan is 300 pickups and a 30% shortfall in the
    Bronx is 5, and in counts the smaller number looks like the smaller problem.
    Sharing one axis then makes the four boroughs directly comparable.
    """
    bundle = forecasts[horizon]
    hours_of_day = bundle["index"][bundle["starts"] + LOOKBACK].hour
    fig, axes = plt.subplots(1, len(boroughs), figsize=(3.0 * len(boroughs), 2.9), sharey=True)

    for ax, borough in zip(np.atleast_1d(axes), boroughs):
        column = list(boroughs).index(borough)
        actual = pd.Series(bundle["actual"][:, 0, column]).groupby(hours_of_day).mean()
        for name in ("seasonal_naive", "lstm", "transformer"):
            if name not in bundle["predictions"]:
                continue
            predicted = pd.Series(bundle["predictions"][name][:, 0, column])
            profile = 100 * (predicted.groupby(hours_of_day).mean() - actual) / actual
            ax.plot(profile.index, profile.to_numpy(), color=MODEL_COLOURS[name],
                    linewidth=1.8, label=MODEL_LABELS[name])
        ax.axhline(0, color=INK, linewidth=1, zorder=3)
        ax.set_title(borough, color=BOROUGH_COLOURS[borough])
        ax.set_xlabel("hour of day")
        ax.set_xticks([0, 6, 12, 18, 23])
    np.atleast_1d(axes)[0].set_ylabel("bias (% of demand)")
    # Manhattan is the only panel with empty space at the bottom of the shared axis.
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize=8)

    _titles(fig, "The models are not mistimed, they are too low",
            "Mean signed error by hour of day, as a share of that hour's demand. "
            "Above zero is over-forecasting, below is under.")
    return fig


def save_figures(per_borough, per_step, forecasts, results_dir=RESULTS_DIR,
                 runs_dir=RUNS_DIR):
    results = Path(results_dir)
    results.mkdir(parents=True, exist_ok=True)
    figures = {
        "training_curves": plot_training_curves(runs_dir),
        "mase_1h": plot_mase_by_borough(per_borough, 1),
        "mase_24h": plot_mase_by_borough(per_borough, 24),
        "forecast_week_manhattan": plot_forecast_window(forecasts, 1, "Manhattan"),
        "forecast_week_brooklyn": plot_forecast_window(forecasts, 1, "Brooklyn"),
        "error_by_step": plot_error_by_step(per_step),
        "residual_by_hour": plot_residual_by_hour(forecasts, 1),
    }
    for name, fig in figures.items():
        fig.savefig(results / f"{name}.png", dpi=150)
        plt.close(fig)
    return sorted(figures)


if __name__ == "__main__":
    main()
