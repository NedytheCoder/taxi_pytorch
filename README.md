# Hourly taxi demand per borough — LSTM vs Transformer

Forecasting how many yellow-taxi pickups each New York borough will see in the next hour, and in
the next twenty-four, from two years of NYC TLC trip records. Two architectures, two horizons,
three baselines, one test period they never saw.

**The short version:** the networks beat the naive baselines on Manhattan and Queens — 98% of all
pickups — and lose to them on Brooklyn and the Bronx. At a one-hour horizon a ridge regression on
six lags, fit in under a second, beats both networks in three boroughs out of four. The reason the
networks fail where they fail is not seasonality, which they learn well: Brooklyn and the Bronx
more than doubled in volume between the training period and the test period, and a model trained
on standardised counts carries the old level with it.

Full results: [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb).
How the data was built and what is wrong with it: [`notebooks/01_demand_eda.ipynb`](notebooks/01_demand_eda.ipynb).

---

## The data

24 months of TLC yellow-taxi trips, July 2022 through June 2024, aggregated into **17,544 hourly
pickup counts per borough**. Demand is defined as pickups, attributed to a borough through
`PULocationID` and the TLC zone lookup.

### Four boroughs, and why the rest are not here

Nothing was dropped quietly. `aggregate.py` measures every borough across the full 24 months and
writes `data/borough_exclusion_report.csv`; these are its numbers.

| Borough | Total pickups | Share | Mean/hour | Zero hours | Decision |
|---|---:|---:|---:|---:|---|
| Manhattan | 69,418,181 | 88.5% | 3,957 | 0.0% | **modelled** |
| Queens | 7,438,057 | 9.5% | 424 | 0.0% | **modelled** |
| Brooklyn | 679,990 | 0.87% | 38.8 | 0.1% | **modelled** |
| Bronx | 151,250 | 0.19% | 8.6 | 5.3% | **modelled** |
| Unknown (zone 264) | 697,874 | 0.89% | 39.8 | 1.7% | excluded — no geography recorded |
| N/A (zone 265) | 75,687 | 0.10% | 4.3 | 11.1% | excluded — "outside of NYC", no geography |
| EWR | 13,411 | 0.02% | 0.77 | 60.6% | excluded — degenerate, and Newark is not a NYC borough |
| Staten Island | 5,059 | 0.006% | 0.29 | 76.8% | excluded — degenerate, near-constant zero |

Staten Island averages one pickup every three and a half hours and is zero for three quarters of
them. There is no series there to forecast. Zones 264 and 265 are real trips but have no
location, so a "borough" model of them would be modelling a data-entry artefact.

### The cleaning trap

The repo already contained `parquet_to_csv.py`, a two-pass cleaner that applies IQR bounds to
trip distance and duration. It is correct for the trip-level analysis it was written for. It is
**destructive for demand forecasting**, because long trips are not outliers of demand — in the
outer boroughs they *are* the demand.

Share of pickups surviving the trip-level cleaning, over the full 24 months:

| Manhattan | Queens | Brooklyn | Bronx |
|---:|---:|---:|---:|
| 82.2% | **6.5%** | 33.9% | 26.3% |

Queens loses 93.5% of its pickups, because Queens demand is largely JFK and LaGuardia runs and
airport runs are long by nature. Training on the cleaned data would have produced a Manhattan
model with three channels of noise attached.

Both series are built and compared in the EDA notebook. Only the raw-derived one feeds the models.

### Three traps handled explicitly

**Daylight saving.** TLC timestamps are naive local wall-clock time. Spring-forward has a 02:00
hour that never happened; fall-back has an hour that happened twice and arrives as one doubled
count. The two missing hours are linearly interpolated, the two doubled ones are left untouched
and flagged in `is_dst_artifact`, and no forecast is graded against a flagged hour.

**TLC recording outages.** Two windows — 2022-09-17 15:00 to 09-18 22:00 (32 hours) and
2023-09-21 14:00 to 09-24 21:00 (80 hours) — where the feed logged a few percent of normal trips
with every optional field null. They look like a demand collapse and are a systems failure. They
are detected by null share (100% against a 4% baseline), flagged, and **any training window whose
lookback or target overlaps one is dropped** — 448 windows at the 1-hour horizon, 494 at 24 hours.
The values are never imputed, because there is no honest value to impute.

**Non-stationarity.** Brooklyn and the Bronx run at **2.21x their training mean** in the test
split, with the rise arriving after February 2024. Manhattan and Queens sit at 1.12x and 1.07x.
The chronological split was deliberately left where it is — moving it to make the numbers look
better would hide a real forecasting condition — and MASE is reported per borough so the effect
is visible instead of averaged away. This turned out to be the single biggest driver of the
results.

---

## The setup

**Framing.** Multivariate to multivariate: all four boroughs are input channels *and* output
targets of one model. Counts are `log1p`-transformed and standardised per borough on
**training-split statistics only**; the loss is computed in that space and every reported metric
is inverted back to pickup counts first.

**Windows.** 168 hours of lookback — a full week, so both the daily and the weekly cycle are
visible — mapping to the next H hours, direct multi-step. The 24-hour models emit all 24 hours in
one forward pass rather than being rolled forward on their own predictions.

**Features** (13 per timestep): the 4 scaled borough counts, plus `hour`, `dayofweek` and `month`
as sine/cosine pairs, `is_weekend`, `is_holiday` (New York State observances), and
`is_dst_artifact`. Cyclical quantities go in as sin/cos so hour 23 sits next to hour 0 rather
than 23 units away from it.

**Splits**, chronological, with no window allowed to straddle a boundary:

| Split | Range | Hours | Windows (H=1 / H=24) |
|---|---|---:|---:|
| Train | 2022-07-01 → 2023-12-31 | 13,176 | 12,560 / 12,491 |
| Validation | 2024-01-01 → 2024-03-31 | 2,184 | 2,016 / 1,993 |
| Test | 2024-04-01 → 2024-06-30 | 2,184 | 2,016 / 1,993 |

**Architectures**, both `(batch, 168, 13) → (batch, H, 4)`:

- **LSTM** — 2 layers, hidden 128, dropout 0.2, final hidden state → `Linear(128, H*4)`. ~206k
  parameters at H=1.
- **Transformer** — encoder-only, `Linear(13, 128)` + fixed sinusoidal positional encoding, 3
  pre-norm encoder layers (`d_model` 128, 4 heads, feed-forward 256, dropout 0.1), mean-pooled
  over time → `Linear(128, H*4)`. ~400k parameters at H=1. No causal mask: the whole lookback is
  history that already happened, so every hour may legitimately attend to every other.

**Training**, identical for both: Adam at `1e-3`, batch 64, MSE in scaled space, gradient clipping
at 1.0, `ReduceLROnPlateau`, early stopping on validation MAE with patience 8, seeded, CPU only.
Neither model was tuned individually — a gap produced by two different recipes would not be a
gap between two architectures.

**Baselines.** Seasonal naive (`ŷ[t+h] = y[t+h−168]`), persistence (`ŷ[t+h] = y[t]`), and ridge
regression on lags {1, 2, 3, 24, 25, 168, 169} of all four boroughs plus the calendar, fit
separately for each borough and each step of the horizon. Lags are counted back from the hour
being predicted, and a lag is only used when the hour it points at is genuinely in the past at
forecast time and inside the window's own lookback — so twenty-four hours ahead the model loses
lags 1 to 3 and leans on yesterday and last week instead. Every baseline sees exactly what the
networks see: the 168 hours ending at the forecast origin, and nothing after it.

**Metrics**, in pickup counts, per borough: MAE and RMSE as the headline, **MASE** against the
training-period seasonal-naive error as the scale-free comparison, and **sMAPE** rather than MAPE
because the Bronx has zero-demand hours and MAPE divides by them.

---

## Results

Test split, April–June 2024, never seen during training or model selection. **MASE** against the
training-period seasonal-naive error: below 1 beats repeating last week. Best in each borough in
bold.

### One hour ahead

| Predictor | Manhattan | Queens | Brooklyn | Bronx |
|---|---:|---:|---:|---:|
| Persistence | 1.351 | 1.120 | 1.941 | 1.681 |
| Seasonal naive | 1.046 | 0.894 | 1.993 | 1.867 |
| Ridge on lags | **0.682** | 0.735 | **1.653** | **1.403** |
| LSTM | 0.731 | 0.876 | 2.314 | 1.987 |
| Transformer | 0.892 | **0.709** | 2.045 | 1.654 |

### Twenty-four hours ahead

| Predictor | Manhattan | Queens | Brooklyn | Bronx |
|---|---:|---:|---:|---:|
| Persistence | 5.173 | 3.697 | 4.136 | 3.492 |
| Seasonal naive | 1.048 | 0.892 | **1.995** | 1.870 |
| Ridge on lags | 1.023 | 0.870 | 2.398 | **1.716** |
| LSTM | **0.982** | **0.829** | 3.220 | 2.306 |
| Transformer | 1.120 | 0.970 | 2.391 | 1.865 |

The same one-hour results in pickups per hour (MAE): Manhattan ranges from 362 for the ridge to
717 for persistence against a mean of 4,350; Brooklyn from 18.4 to 25.8 against a mean of 72.

### What the numbers say

**The networks work where the series is stationary.** On Manhattan and Queens, which are 98% of
all pickups, at least one network beats both naive baselines at both horizons. The two lowest MASE
figures anywhere in the project are the LSTM's day-ahead forecasts of Manhattan (0.98) and Queens
(0.83).

**A linear model is hard to beat.** At one hour, ridge on six lags wins three boroughs out of
four; only the Transformer on Queens edges past it. On a series this strongly periodic most of the
predictable signal is linear in a handful of lags, and 168 hours of history plus a quarter of a
million parameters mostly do not add to it. Reporting that is the point — a project that compared
two neural networks only to each other would have made both look far more impressive than they
are.

**The failure mode is a level shift, not a seasonality failure.** Plotted as a share of demand the
bias is flat: Manhattan and Queens wobble within ±10% with no consistent sign, while Brooklyn and
the Bronx sit 20–50% low at *every* hour of the day. A mistimed model would cross zero twice a
day; these never cross it. The LSTM under-forecasts Brooklyn by 22 pickups an hour against a test
mean of 72 — about a third short, which is the size of the 2.21x shift. Seasonal naive has near
zero bias there, not because it is smarter but because it copies the current level for free and
never had to learn one.

Per-borough standardisation caused this and was still the right call: without it a squared loss
would have been almost entirely Manhattan's, and the other three boroughs would have been rounding
error in the gradient. But it bakes the training-period mean into the model.

**A day ahead is barely harder than an hour ahead.** For every predictor except persistence, MASE
is nearly flat across the 24-step horizon. The problem is dominated by calendar position, not by
recent momentum.

**LSTM against Transformer: a split decision.** The Transformer is the better one-hour model
(mean MASE 1.33 against 1.48) and the only network to beat the naive baselines in three boroughs.
The LSTM is the better day-ahead model on the two boroughs that carry the volume. Neither
dominates, both gaps are smaller than the gap to the ridge, and the Transformer costs about four
times as much per epoch on CPU. On a problem this periodic with ~12,500 training windows,
architecture is not what determines the outcome.

### What I would do next

Give the models a **level-relative target** — predict the change from the last observed hour
rather than the absolute count. That makes the level shift something the model never has to learn,
and it is the single change most likely to fix Brooklyn and the Bronx. It was not tried here.

---

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) and the TLC parquet files in `parquet/`. Everything runs
on CPU; the four training runs took about two hours total on six threads.

```bash
uv sync

# Build both hourly series (raw is what the models use, cleaned is for comparison)
uv run python -m taxi_demand.aggregate --source parquet
uv run python -m taxi_demand.aggregate --source csv

# Four runs: {lstm, transformer} x {1h, 24h}
uv run python -m taxi_demand.train --model lstm        --horizon 1
uv run python -m taxi_demand.train --model lstm        --horizon 24
uv run python -m taxi_demand.train --model transformer --horizon 1
uv run python -m taxi_demand.train --model transformer --horizon 24

# Metrics and figures -> results/
uv run python -m taxi_demand.evaluate
```

Adding `--limit-months 1 --epochs 2` to a training command gives a smoke test that finishes in
seconds.

## Layout

```
src/taxi_demand/
  aggregate.py   parquet/csv -> hourly counts per borough, DST and outage handling,
                 exclusion report
  features.py    calendar features, log1p + per-borough scaling fit on train only
  dataset.py     sliding windows, chronological splits, outage-overlap dropping
  models.py      LSTMForecaster, TransformerForecaster
  baselines.py   seasonal naive, persistence, ridge on lags
  train.py       training loop and CLI
  evaluate.py    metrics, comparison table, figures
  plotting.py    shared house style
notebooks/
  01_demand_eda.ipynb   the data, the cleaning trap, the exclusions, the traps
  02_results.ipynb      the results above, with the figures
parquet_to_csv.py       pre-existing trip-level cleaner - imported, never edited
```

`data/`, `runs/`, `results/`, `parquet/` and `csv/` are gitignored. The two raw data directories
are about 11 GB together, and everything else is regenerated by the commands above.

## A note on the cleaner

`parquet_to_csv.py` was already in this repo and is left exactly as it was. It is correct for the
trip-level work it was written for, and its output is needed for the raw-versus-cleaned comparison
in the EDA notebook. The demand pipeline imports `load_raw` and `period_from_filename` from it
rather than reimplementing the month-boundary filter — the raw files contain pickups dated as far
off as 2001 and 2026, which would otherwise create spurious index entries.
