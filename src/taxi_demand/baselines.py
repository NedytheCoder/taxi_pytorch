"""The bar a neural network has to clear.

Hourly taxi demand is strongly periodic, and periodic series flatter models.
A network that reports a low MAE has proved nothing until that number is set
beside what you get from simply repeating last week, which is why these three
predictors are built before any model exists.

All of them see exactly what a model sees: the 168 hours of lookback ending at
the forecast origin, and nothing after it. That constraint is what makes the
comparison mean anything.
"""

import numpy as np
from sklearn.linear_model import Ridge

from taxi_demand.dataset import LOOKBACK
from taxi_demand.features import calendar_features

SEASON = 168  # a week; demand rhymes weekly far more than it rhymes daily

# Offsets back from the hour being predicted: the three hours before it, the
# same hour yesterday, and the same hour last week. Counting back from the
# target rather than from the forecast origin is what keeps the weekly lag
# pointing at the same hour last week for every step of the horizon.
TARGET_LAGS = [1, 2, 3, 24, 25, 168, 169]


def window_targets(counts, starts, lookback=LOOKBACK, horizon=1):
    """The actual counts each window is asked to predict, (n_windows, H, n_boroughs)."""
    rows = starts[:, None] + lookback + np.arange(horizon)[None, :]
    return counts[rows]


def seasonal_naive(counts, starts, lookback=LOOKBACK, horizon=1, season=SEASON):
    """Repeat the same hour one week earlier.

    With a 168-hour lookback and a horizon of at most 24, every hour this reaches
    for is inside the window's own history, so it stays a fair comparison.
    """
    rows = starts[:, None] + lookback + np.arange(horizon)[None, :] - season
    return counts[rows]


def persistence(counts, starts, lookback=LOOKBACK, horizon=1):
    """Hold the last observed hour flat across the horizon.

    Sensible one hour ahead, deliberately naive a day ahead — it is there to show
    how much of the 24-hour task is the daily shape that this ignores entirely.
    """
    last = counts[starts + lookback - 1]
    return np.repeat(last[:, None, :], horizon, axis=1)


class RidgeLags:
    """Linear regression on a handful of lags plus the calendar.

    One fit per (borough, horizon step): a separate model for "one hour ahead"
    and "twenty-four hours ahead" rather than one model rolled forward, matching
    how the networks are trained. Each fit sees the lags of all four boroughs,
    so it can borrow across them the way a multivariate model can.

    This is the baseline that matters most. It is the cheapest thing that uses
    the same information as the networks, and if a network cannot beat it, the
    extra capacity is not buying anything.
    """

    def __init__(self, horizon, boroughs, lookback=LOOKBACK, alpha=1.0):
        self.horizon = horizon
        self.boroughs = list(boroughs)
        self.lookback = lookback
        self.alpha = alpha
        self.models_ = None

    def _usable_lags(self, step):
        """Which lags this step is allowed to use.

        A lag is only usable when the hour it points at is genuinely in the past
        at forecast time and inside the window's own lookback. Twenty-four hours
        ahead, the previous hour is not known yet, so lags 1 to 3 drop out and
        the model leans on yesterday and last week instead.
        """
        return [k for k in TARGET_LAGS if step + 1 <= k <= self.lookback + step]

    def _design(self, counts, index, starts, step):
        """Lag block from the window's history, calendar block from the target hour."""
        targets = starts + self.lookback + step
        lags = np.stack([counts[targets - k] for k in self._usable_lags(step)], axis=1)
        lags = np.log1p(lags).reshape(len(starts), -1)  # same compression the models train on
        calendar = calendar_features(index[targets]).to_numpy(dtype=np.float64)
        return np.concatenate([lags, calendar], axis=1)

    def fit(self, counts, index, starts):
        targets = np.log1p(window_targets(counts, starts, self.lookback, self.horizon))
        self.models_ = []
        for step in range(self.horizon):
            design = self._design(counts, index, starts, step)
            per_borough = [
                Ridge(alpha=self.alpha).fit(design, targets[:, step, b])
                for b in range(len(self.boroughs))
            ]
            self.models_.append(per_borough)
        return self

    def predict(self, counts, index, starts):
        if self.models_ is None:
            raise RuntimeError("RidgeLags must be fit on the training split first")
        out = np.empty((len(starts), self.horizon, len(self.boroughs)))
        for step, per_borough in enumerate(self.models_):
            design = self._design(counts, index, starts, step)
            for b, model in enumerate(per_borough):
                out[:, step, b] = model.predict(design)
        return np.clip(np.expm1(out), 0.0, None)
