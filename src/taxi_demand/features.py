"""Turn the hourly demand table into model input.

Two transformations happen here, and they are kept apart deliberately.

The counts are compressed and rescaled, because Manhattan averages 3,957
pickups an hour and the Bronx averages 8.6. Trained on raw counts, a squared
loss would be almost entirely Manhattan's, and the other three boroughs would be
rounding error in the gradient. log1p pulls the levels together and damps the
long right tail of the evening peaks; standardising afterwards puts every
borough on a comparable footing, so an hour mispredicted in the Bronx counts for
as much as an hour mispredicted in Manhattan.

The calendar features encode what a clock and a calendar know: the hour of the
day, the day of the week, the month, whether it is a weekend, whether it is a
holiday. Cyclical quantities go in as a sine and cosine pair rather than as an
integer, so that hour 23 sits next to hour 0 instead of 23 units away from it.
"""

import holidays
import numpy as np
import pandas as pd

from taxi_demand.aggregate import MODELLED_BOROUGHS

# Named so the feature matrix stays self-describing when it reaches a model.
CALENDAR_FEATURES = [
    "hour_sin", "hour_cos",
    "dayofweek_sin", "dayofweek_cos",
    "month_sin", "month_cos",
    "is_weekend", "is_holiday", "is_dst_artifact",
]


def _cyclical(values, period):
    """Encode a wrapping integer as a point on a circle."""
    angle = 2 * np.pi * values / period
    return np.sin(angle), np.cos(angle)


def calendar_features(index, dst_artifact=None):
    """Build the per-hour calendar block for a DatetimeIndex.

    dst_artifact is the is_dst_artifact column from the series. It is passed
    through as a feature so a model can tell that the doubled November hour is a
    clock artefact rather than a genuine surge it should learn to anticipate.
    """
    frame = pd.DataFrame(index=index)
    frame["hour_sin"], frame["hour_cos"] = _cyclical(index.hour, 24)
    frame["dayofweek_sin"], frame["dayofweek_cos"] = _cyclical(index.dayofweek, 7)
    frame["month_sin"], frame["month_cos"] = _cyclical(index.month - 1, 12)
    frame["is_weekend"] = (index.dayofweek >= 5).astype(float)

    # New York State observances, not only the federal list: Lincoln's birthday
    # and election day change traffic here even where they do not nationally.
    calendar = holidays.US(subdiv="NY", years=range(index.year.min(), index.year.max() + 1))
    frame["is_holiday"] = pd.Series(index.date, index=index).isin(calendar).astype(float)

    frame["is_dst_artifact"] = (
        np.zeros(len(index)) if dst_artifact is None else np.asarray(dst_artifact, dtype=float)
    )
    return frame[CALENDAR_FEATURES]


class DemandScaler:
    """log1p, then standardise each borough on its own statistics.

    Fitted on the training rows only. Every later split is transformed with
    those same numbers, so nothing a model sees at training time carries
    information from the validation or test period.
    """

    def __init__(self, boroughs=MODELLED_BOROUGHS):
        self.boroughs = list(boroughs)
        self.mean_ = None
        self.scale_ = None

    def fit(self, counts):
        logged = np.log1p(counts[self.boroughs].to_numpy(dtype=np.float64))
        self.mean_ = logged.mean(axis=0)
        # Guard the degenerate case; a constant borough would divide by zero.
        self.scale_ = np.where(logged.std(axis=0) > 0, logged.std(axis=0), 1.0)
        return self

    def transform(self, counts):
        self._check_fitted()
        logged = np.log1p(counts[self.boroughs].to_numpy(dtype=np.float64))
        return ((logged - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, counts):
        return self.fit(counts).transform(counts)

    def inverse_transform(self, scaled):
        """Back to pickup counts, for reporting errors in units people use.

        Shapes of (..., n_boroughs) are all accepted, so a batch of 24-hour
        forecasts inverts as readily as a single row.
        """
        self._check_fitted()
        counts = np.expm1(np.asarray(scaled, dtype=np.float64) * self.scale_ + self.mean_)
        # log1p of a count is never negative, so neither is its inverse.
        return np.clip(counts, 0.0, None)

    def _check_fitted(self):
        if self.mean_ is None:
            raise RuntimeError("DemandScaler must be fit on the training split first")

    def to_dict(self):
        return {"boroughs": self.boroughs, "mean": self.mean_.tolist(), "scale": self.scale_.tolist()}

    @classmethod
    def from_dict(cls, state):
        scaler = cls(state["boroughs"])
        scaler.mean_ = np.asarray(state["mean"])
        scaler.scale_ = np.asarray(state["scale"])
        return scaler


def build_features(series, scaler, boroughs=MODELLED_BOROUGHS):
    """Assemble the (n_hours, n_features) input matrix.

    The scaled borough values lead, so the first len(boroughs) columns line up
    with the target columns and a model can be pointed at either.
    """
    scaled = scaler.transform(series)
    calendar = calendar_features(series.index, series.get("is_dst_artifact"))
    matrix = np.concatenate([scaled, calendar.to_numpy(dtype=np.float32)], axis=1)
    return matrix.astype(np.float32), list(boroughs) + CALENDAR_FEATURES
