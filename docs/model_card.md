# Model card

## What it is for

Forecasting the number of taxi trips that start in each hour, for planning at the level of a city and a week: how many vehicles or drivers to have available, and when. It gives an expected value, a median and a band meant to contain the actual value 80% of the time.

## What it is not for

- Forecasting a single zone or street. It was trained on a city-wide total.
- Hours on or next to a public holiday. Error is about four times higher there and the band is too narrow (see below).
- A year that looks different from the training year: a fare change, a new competitor, a transit strike. Nothing in the features can see those.

## Data

One calendar year of hourly trip counts for a large U.S. city, with hourly temperature, wet-bulb temperature, relative humidity and precipitation. 6,089 hours have a trip count; the remaining hours of the year were withheld by the competition. Mean demand is 11,698 trips per hour.

Two hours are removed before training: the spring-forward hour, which does not exist on the clock and has almost no trips, and the fall-back hour, which occurs twice and has double.

## Features

| Group | Features | Why |
|---|---|---|
| Time of week | hour, day of week, hour of week, weekend | The shape of a weekday and of a weekend day are different curves, not one curve shifted |
| Night | night's day of week, hour counted from 5 a.m. | Midnight to 5 a.m. behaves like the end of the previous evening |
| Season | sine and cosine of day of year | A smooth yearly cycle that means the same thing next year |
| Holidays | holiday, day before, day after, days to nearest (capped at 7), the same two flags by night, last week of December | Ten federal holidays from date rules; no lookup table |
| Weather, hourly | temperature, wet-bulb, humidity, precipitation | Rain raises demand within the hour |
| Weather, daily | total precipitation, total snow, mean and minimum temperature | A snow day lowers demand all day, including the dry hours |

Left out on purpose:

- **Lagged demand.** The model is scored on weeks it has not seen. Yesterday's demand is not available a week ahead.
- **Day identifiers** (day of year, month, day of month). They can be switched on with `--day-ids`. They change the whole-week RMSE by about 3% (1,244 with, 1,287 without) and do not explain the gap between validation schemes.

## Model

LightGBM, 1,500 trees, learning rate 0.04, 31 leaves, 80% row sampling. Squared-error loss for the expected value; pinball loss at 0.1, 0.5 and 0.9 for the band (800 trees each). No tuning beyond a few manual settings: the validation question mattered far more than the hyperparameters.

## Validation

Five folds, three ways of forming them.

| Held out | Model RMSE | WAPE | Bias of the total |
|---|---:|---:|---:|
| Random hours | 632 | 3.7% | +0.1% |
| Whole days | 1,049 | 5.7% | +0.2% |
| Whole weeks | 1,287 | 7.1% | -0.1% |

Across the five whole-week folds the RMSE runs from 1,096 to 1,413. The hour-of-week average scores about 1,850 under all three.

Why the rows differ: demand has a component shared by all hours of a day (an event, a storm, a slow Tuesday) and part of it carries over to the following days. A model that has seen 19 of a day's 24 hours can infer that component for the other five. That is interpolation. A forecast made a week ahead cannot do it.

## Intervals

The raw 10% and 90% quantile models are too confident on unseen weeks: 51.5% of actuals fall inside, with 21% below and 28% above. They have the same blind spot as the point model; they describe the spread around days they have seen.

The correction holds out a quarter of the training weeks, fits the quantile models on the rest, and computes for each calibration hour how far the actual falls outside the band. The band is then widened on both sides by the k-th smallest of those distances, with k = ceil((n + 1) x 0.8). After the correction 78.5% of held-out actuals fall inside. The band's average width goes from 18% to 28% of mean demand, which is what honest uncertainty a week ahead costs.

Calibrating on random hours instead of whole weeks gives 69.0%.

## Known failures

| Hours | n | RMSE | WAPE | Inside calibrated band |
|---|---:|---:|---:|---:|
| On a federal holiday | 161 | 3,108 | 27.4% | 49% |
| On or within one day of a holiday | 504 | 2,670 | 20.5% | 55% |
| All other hours | 5,585 | 1,078 | 6.1% | 81% |

The band is also not symmetric in its misses: 8.5% of actuals fall below it and 13.0% above. The correction adds the same amount to both sides; correcting each side separately would fix that.

## Reproducing

`python -m taxi_demand backtest --data <file>` prints the validation and interval tables for any file with the input columns. The numbers on this page are from the original data, which is not in the repository. On the bundled synthetic sample the same command gives 341, 627 and 782 for the three schemes, and coverage of 45.0% before and 78.2% after calibration.
