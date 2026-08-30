"""Slice the hourly series into training windows.

A sample is 168 consecutive hours of history paired with the next H hours of
demand. The whole file exists to make two guarantees about those slices.

First, no window may straddle a split boundary. The splits are chronological, so
a window that started in December 2023 and ended in January 2024 would put
validation hours into a training input. Every split therefore owns only the
window starts for which the entire lookback *and* the entire target land inside
that split's own rows.

Second, no window may touch a recording outage. The 112 hours in the two TLC feed
failures are not low demand, they are absent data, and a model asked to fit them
would learn to predict a collapse that never happened. Those windows are dropped
outright rather than imputed, because there is no honest value to impute.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from taxi_demand.aggregate import MODELLED_BOROUGHS

LOOKBACK = 168  # one week, so the model can see both the daily and weekly cycle

SPLITS = {
    "train": ("2022-07-01", "2023-12-31"),
    "val": ("2024-01-01", "2024-03-31"),
    "test": ("2024-04-01", "2024-06-30"),
}


def split_frames(series, splits=SPLITS):
    """Cut the series into its three chronological pieces."""
    return {name: series.loc[start:end] for name, (start, end) in splits.items()}


def window_starts(n_rows, lookback, horizon, blocked=None):
    """Window start offsets that fit inside n_rows and avoid blocked hours.

    blocked is a boolean array over the same rows: True marks an hour that must
    not appear anywhere in the window, input or target.
    """
    last_start = n_rows - lookback - horizon
    if last_start < 0:
        return np.empty(0, dtype=np.int64)
    starts = np.arange(last_start + 1, dtype=np.int64)
    if blocked is None or not blocked.any():
        return starts
    # A window is clean when the count of blocked hours over its full span is
    # zero; a cumulative sum answers that for every window at once.
    span = lookback + horizon
    cumulative = np.concatenate([[0], np.cumsum(blocked.astype(np.int64))])
    return starts[(cumulative[starts + span] - cumulative[starts]) == 0]


class WindowDataset(Dataset):
    """(lookback, n_features) history -> (horizon, n_boroughs) future.

    Both tensors are in the scaled space the loss is computed in. Converting
    back to pickup counts is the evaluator's job, not the loader's.
    """

    def __init__(self, features, targets, starts, lookback=LOOKBACK, horizon=1):
        self.features = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        self.targets = torch.from_numpy(np.ascontiguousarray(targets, dtype=np.float32))
        self.starts = np.asarray(starts, dtype=np.int64)
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        start = self.starts[i]
        cut = start + self.lookback
        return self.features[start:cut], self.targets[cut:cut + self.horizon]

    @property
    def target_hours(self):
        """Positional index of the first predicted hour of each window.

        The evaluator needs this to line forecasts back up with timestamps.
        """
        return self.starts + self.lookback


def build_datasets(series, scaler, horizon, lookback=LOOKBACK, splits=SPLITS,
                   boroughs=MODELLED_BOROUGHS):
    """Fit the scaler on train, then window every split with it.

    The scaler is fit here and only here, on the training rows alone, so the
    ordering that keeps validation and test statistics out of the model is a
    property of this function rather than of whoever calls it.
    """
    from taxi_demand.features import build_features

    frames = split_frames(series, splits)
    scaler.fit(frames["train"])

    datasets, feature_names = {}, None
    for name, frame in frames.items():
        features, feature_names = build_features(frame, scaler, boroughs)
        targets = features[:, :len(boroughs)]  # the scaled boroughs lead the matrix
        blocked = frame["is_outage"].to_numpy(dtype=bool) if "is_outage" in frame else None
        starts = window_starts(len(frame), lookback, horizon, blocked)
        datasets[name] = WindowDataset(features, targets, starts, lookback, horizon)
    return datasets, feature_names


def split_report(series, horizon, lookback=LOOKBACK, splits=SPLITS):
    """Per-split hour and window counts, including what the outages cost."""
    rows = []
    for name, frame in split_frames(series, splits).items():
        blocked = frame["is_outage"].to_numpy(dtype=bool)
        rows.append({
            "split": name,
            "start": frame.index[0],
            "end": frame.index[-1],
            "hours": len(frame),
            "outage_hours": int(blocked.sum()),
            "windows": len(window_starts(len(frame), lookback, horizon, blocked)),
            "windows_before_outage_drop": len(window_starts(len(frame), lookback, horizon)),
        })
    return rows
