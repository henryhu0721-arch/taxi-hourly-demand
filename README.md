# Hourly taxi demand: how much of the accuracy is real?

[![CI](https://github.com/henryhu0721-arch/taxi-hourly-demand/actions/workflows/ci.yml/badge.svg)](https://github.com/henryhu0721-arch/taxi-hourly-demand/actions/workflows/ci.yml)

A gradient-boosted model that predicts the number of taxi trips in each hour of a year for a large U.S. city, from the calendar and the weather. The model is ordinary. The point of this repository is how it is validated, and what that does to the numbers.

**The short version.** My first version scored an RMSE of 629 trips per hour in shuffled five-fold cross-validation, against 1,852 for an hour-of-week average. That number was too good. Hours within a day move together, and with random hours held out the model had already seen the neighbours of every hour it was tested on. Holding out whole weeks instead, the same model scores 1,287. The prediction intervals had the same problem: the raw 10% to 90% band contained 52% of held-out actuals, not 80%, until it was recalibrated on whole weeks.

![Error by validation scheme, and one held-out week with its calibrated band](docs/figures/summary.png)

*(a) Out-of-fold RMSE of the same model under three ways of holding data out. The benchmark barely moves; the model's error doubles. (b) One week that the model never saw: actual hourly trips, the median forecast and the calibrated 80% band.*

## Results

One year of hourly data, 6,089 labelled hours, five folds. Mean demand is 11,698 trips per hour.

| Held out during training | Hour-of-week average, RMSE | Model, RMSE | Model, WAPE |
|---|---:|---:|---:|
| Random hours | 1,852 | 632 | 3.7% |
| Whole days | 1,845 | 1,049 | 5.7% |
| Whole weeks | 1,846 | 1,287 | 7.1% |

Which row is the right one depends on the question. If the job is to fill in missing hours in a year you mostly observed, the first row is honest. If the job is to forecast a week before it happens, only the last row is.

Prediction intervals, scored on held-out weeks (nominal coverage 80%):

| Band | Actuals inside | Width, share of mean demand |
|---|---:|---:|
| Raw quantile models (P10 to P90) | 51.5% | 18% |
| Calibrated on random hours | 69.0% | 23% |
| Calibrated on whole weeks | 78.5% | 28% |

The calibration step is conformalized quantile regression: measure how far outside the band the actuals fall on data the quantile models did not train on, and widen the band by the right quantile of those misses. It only works if the calibration data is held out the same way the forecast will be. Calibrating on random hours repeats the original mistake and stops at 69%.

### Where it fails

| Hours | Share of data | WAPE | Inside the calibrated band |
|---|---:|---:|---:|
| On a federal holiday | 3% | 27.4% | 49% |
| On or within one day of a holiday | 8% | 20.5% | 55% |
| All other hours | 92% | 6.1% | 81% |

One year of data contains each holiday once. When its week is held out, the model has never seen that holiday, and both the forecast and the band are wrong there. The 80% is an average over the year, not a promise for every hour. More years of history are the fix; no feature engineering on a single year will do it.

### Two things I expected and did not find

- I expected the features that identify the calendar day (day of year, month, day of month) to be the source of the leak. They are not. With them the three rows read 625, 1,022 and 1,244; without them 632, 1,049 and 1,287. The gap comes from what is held out, not from which features are used. The default feature set leaves them out and uses a smooth yearly cycle, because a day number learned from one year has no meaning in the next.
- A log target changed the whole-week RMSE by less than 2%. The model predicts trips directly.

## Method

- **Features** (`src/taxi_demand/features.py`). Hour, day of week and hour of week; a smooth yearly cycle; U.S. federal holidays computed from rules, with the day before and after and the distance to the nearest one; daily rain, snow and temperature summaries. Hours from midnight to 5 a.m. are assigned to the previous evening, since 1 a.m. on Saturday is Friday night. There are no lagged-demand features: on a week the model has not seen, last hour's demand is not available.
- **Cleaning** (`data.py`). Two hours a year are artifacts of the clock change. When clocks spring forward the 2 a.m. hour does not exist and has almost no trips; when they fall back the 1 a.m. hour happens twice and has double. Both are found by rule and dropped.
- **Model** (`model.py`). LightGBM with squared error for the point forecast, and pinball loss at 10%, 50% and 90% for the band.
- **Validation** (`validate.py`). Five-fold, three ways: random hours, whole days, whole Monday-to-Sunday weeks. The benchmark is the training mean for each hour of the week.
- **Intervals** (`intervals.py`). Conformalized quantile regression (Romano, Patterson and Candès, 2019) with whole weeks as the calibration set.

More detail, including what I would not use this model for, is in [docs/model_card.md](docs/model_card.md).

## Run it

```bash
pip install -e ".[dev]"
pytest                                   # 30 tests
python -m taxi_demand backtest           # the tables above, on the bundled sample
python -m taxi_demand forecast --data my_hours.csv --out forecast.csv
python scripts/make_figures.py           # the figure, on the bundled sample
```

`forecast` trains on the rows that have a trip count and predicts the rows where it is missing, writing the expected trips, the median and the calibrated band for each hour.

Input is one row per hour:

| Column | Meaning |
|---|---|
| `timestamp` | Local time, start of the hour |
| `trips` | Trips that started in the hour; empty for hours to forecast |
| `temp_f`, `wet_bulb_f` | Dry-bulb and wet-bulb temperature, °F |
| `rel_humidity` | Relative humidity, % |
| `precip_in` | Precipitation in the hour, inches |

## Data

The numbers in this README come from the original competition data, which I do not redistribute. `data/sample_hourly.csv` is a synthetic year with the same columns, written by `python -m taxi_demand make-sample`, so that everything here runs. It was built to have the same structure as the real data (weekday commuting peaks, weekend late nights, holidays, weather effects, and a demand shock shared by all hours of a day), and it shows the same pattern with made-up numbers:

| Held out | Model RMSE |
|---|---:|
| Random hours | 341 |
| Whole days | 627 |
| Whole weeks | 782 |

On the sample, the raw band contains 45.0% of held-out actuals and the band calibrated on whole weeks contains 78.2%.

## Limits and what I would do next

- **One year.** Whole-week holdout still trains on the weeks either side, so it measures a forecast made with the surrounding season already known. A true forward test (train through September, forecast October) cannot be run fairly on a single year, because the model would never have seen autumn. With two or more years I would use a rolling-origin backtest and expect the error to rise again.
- **Weather is taken as known.** The model uses the weather that actually happened. A live forecast would use forecast weather, and the error from that is not in these numbers.
- **Holidays** need more history, as above. With several years I would also model the days around each holiday separately.
- **The band is calibrated on average.** A next step is to calibrate separately for ordinary days and for days near a holiday, so coverage holds within each group and not only overall.
- **No serving.** This is a batch job run from the command line. There is no API or scheduler here.

## Background

This started as a forecasting competition in my supply chain analytics capstone at Washington University in St. Louis. This repository is my later rebuild of that work as a tested package, with the validation redone.
