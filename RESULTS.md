# Model performance and validation

December 16, 2026

Trial 0.2 uses **v8 T1 for mean illuminance, F300 and PV** and **v10 X0 for P10 and FUDI**. The five regressors were fitted on seven development rooms. We selected the method for each output using scores from three additional rooms. These test results describe the rooms used for selection. Independent validation would require new rooms.

[Selected models](#selected-models) · [Test results](#test-results) · [Models by output](#models-by-output) · [December experiments](#december-experiments) · [Development validation](#development-validation) · [Data and code](#data-and-code)

## Test results

The chart compares six configurations on 52,560 simulated records from BM532, BM702 and BMG26. Each bar gives the mean of the three room MAEs. Lower bars indicate smaller average errors. Blue marks the configuration with the lowest mean test MAE among all candidates for that output.

![Mean absolute error and sample standard deviation across three test rooms for six methods and five outputs](results/figures/test_mean_mae_sd_bar.png)

The upper label gives the mean and the lower label gives ±1 sample standard deviation (SD). The SD uses the three room MAEs with a denominator of two. Shorter error bars indicate closer scores across those rooms. An error bar can extend below zero when the SD exceeds the mean, even though every MAE is nonnegative. The bars describe variation between rooms. They provide neither a confidence interval nor a range of hourly errors.

Compare methods within one panel. The chart uses Wh for PV, while the tables use kWh per hourly record. Both display F300 and FUDI errors in percentage points (pp).

## Selected models

We compared unrounded mean test MAEs across all eligible v8–v11 configurations, separately for each output. Worst-room MAE, SD and development scores provide additional context. Only mean test MAE determined the selection.

| Output | Selected method | Model and target | Mean test MAE | Worst-room MAE |
|---|---|---|---:|---:|
|Mean illuminance (lux)|[v8 T1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|F1 · XGBoost with log1p|59.53|97.39|
|P10 (lux)|[v10 X0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|F2 · XGBoost with log1p, direct P10|11.38|22.76|
|F300 (pp)|[v8 T1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|F1 · HistGB on the original scale|5.21|11.32|
|FUDI (pp)|[v10 X0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|F2 · XGBoost with log1p|6.81|12.63|
|PV (kWh per record)|[v8 T1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|F1 · HistGB on the original scale|0.00310|0.00422|

### How trial 0.2 predicts each output

Each output has its own fitted estimator. The three XGBoost models use 150 trees, squared error loss and a learning rate of 0.07. The two histogram gradient boosting (HistGB) models use 150 iterations, a learning rate of 0.07 and up to 15 leaves per tree. All five use the seven development rooms for their final fit.

| Output | Inputs | Fit and prediction |
|---|---|---|
| Mean illuminance | F1, 21 columns | XGBoost at fixed depth 3 fits `log1p(E_mean)`. Apply `expm1` to recover lux and clip negative values to zero. |
| P10 | F2, 24 columns | XGBoost at depth 3 fits `log1p(P10)` directly. Apply `expm1` and a zero lower bound. This regressor works independently of the predicted mean. |
| F300 | F1, 21 columns | HistGB fits the fraction directly. Clip predictions to [0, 1]. |
| FUDI | F2, 24 columns | XGBoost at depth 5 fits `log1p(FUDI)`. Apply `expm1` and clip to [0, 1]. |
| PV | F1, 21 columns | HistGB fits hourly AC energy in kWh directly. Clip negative values to zero. |

For P10 and FUDI, inner validation by room chose between depths 3 and 5. Both models use q as an input and keep the target independent of q scaling. See the [tree parameters](configs/tree_parameters.json) and [training code](scripts/methods.py).

The [trial 0.2 package](models/trial_v0_2) reuses the five fitted estimators. The [verification record](results/trial_v0_2_verification.json) reports zero maximum absolute difference on all 175,200 records compared with the source estimators, and on the 52,560 test records compared with archived predictions. The [prediction guide](docs/trial_v0_2_usage.md) covers both the default interface and the 0.1 fallback.

## Data split

The annual simulations cover 10 representative rooms. For every room, the simulation retained 12 hourly records per day from 07:00 through 18:00 at each of four louver angles (0°, 30°, 60°, 90°). Each row represents one room, hour and angle. The dataset contains 17,520 rows per room and 175,200 rows in total.

| Split | Rooms | Records | Use |
|---|---|---:|---|
| Development | BM223, BM432, BM441, BM522, BM608, LM608, LM703 | 122,640 | Fitting, hyperparameter tuning and grouped cross-validation |
| Test | BM532, BM702, BMG26 | 52,560 | Scoring frozen candidates and choosing a method per output |

- **Leave one room out (LORO).** Train on six development rooms and validate on the seventh. Rotate the validation room through all seven possibilities. Tune parameters only within the six training rooms for that fold.
- **Leave one orientation out (LOO).** Hold out all rooms in one model-axis group. The groups are posX (BM223), negY (BM432, BM441, LM608) and posY (BM522, BM608, LM703). A fold uses six training rooms and one validation room, or four training rooms and three validation rooms.

The split of six training rooms, one validation room and three test rooms describes one LORO fold. For test scoring, each candidate was fitted on all seven development rooms. All hours and angles from a given room stayed together. The three test rooms took no part in fitting, preprocessing or hyperparameter tuning. We reviewed their scores repeatedly during development.

## Inputs and targets

The baseline model uses 13 fields from the combined BIM, simulation and weather data. Starting with v9, some configurations also use annual shaded irradiation. The prediction interface creates the angle field from the four available settings.

| Input | CSV fields | Units or definition |
|---|---|---|
| Room and glass areas | `Room_Area_m2`, `Glass_Area_m2` | m² |
| Orientation | `Orientation_X_model`, `Orientation_Y_model` | Unit vector in the original model coordinates |
| Obstruction | `Solar_Obstruction_Ratio` | Fraction of solar exposure obstructed |
| Annual irradiation | `Annual_Incident_Shaded_kWh_m2` | Annual incident irradiation after shading, kWh/m² |
| Time | `DOY_1based`, `Hour` | Day 1–365 and hour label 7–18 |
| Louver angle | `PVSD_Angle_deg` | 0°, 30°, 60° or 90° |
| Hourly irradiation | `EPW_GHI_Wh_m2`, `EPW_DNI_Wh_m2`, `EPW_DHI_Wh_m2` | Global horizontal, direct normal and diffuse horizontal irradiation in Wh/m² |
| Solar position | `Solar_Altitude_mid_deg`, `Solar_Azimuth_mid_deg` | Altitude and azimuth in degrees |

`Room_ID` is a join key and a grouping variable. The regressors exclude IDs, floor level, window position and room depth. The [feature definitions](METHODS.md#feature-engineering) describe cyclic encoding, solar direction terms and interactions with the louver angle.

| Output | Meaning for one hour and angle | Interpretation |
|---|---|---|
| `E_mean_lux` | Mean illuminance across the room grid | One lux is one lumen per square meter. |
| `E_P10_lux` | 10th percentile of sensor illuminance | Roughly 10% of sensors are at or below this value. P10 is a percentile threshold in lux. |
| `F_300_fraction` | Fraction of sensors reaching at least 300 lux | 0.70 means 70% of grid sensors meet the threshold. |
| `F_UDI_fraction` | Fraction of sensors between 100 and 3,000 lux, inclusive | 0.60 means 60% of sensors fall within the useful range in that hour. |
| `PV_AC_kWh` | AC energy generated by the room's PV shading system | 0.05 kWh equals 50 Wh generated during that hour. |

The daylight fractions describe spatial coverage at a given hour. We use the grid statistics in the source file without reweighting sensor areas. All comparisons use simulated outcomes. Field measurements are unavailable.

## Experiment history

A version identifies an experiment round. A method code identifies one configuration within that round. For example, v8 T1 uses three different estimator families across its five outputs. The plus sign in `v8+` through `v11+` marks the later comparison that filled missing outputs. The [historical table](results/history_mae.csv) preserves the scope of each original study.

| Round | Model families | Main question or change |
|---|---|---|
| v1 | Ridge, HistGB | Compared eight room, time and angle inputs with 13 inputs including weather. |
| v2 | HistGB | Applied log1p to mean illuminance and compared direct, log-transformed and relative P10. |
| v3 | HistGB, random forest, XGBoost | Added nested tuning by room and evaluated angle selection. |
| v4 | HistGB baseline, XGBoost | Compared absolute PV with PV gains relative to a reference angle and selected a switching threshold. |
| v5 | Random forest, XGBoost | Added window-to-floor ratio, window count and mean window area. Compared relative P10 with direct asinh regression. |
| v6 | Random forest | Reused v5 predictions and selected a blend of relative and direct P10 in inner validation. |
| v7 | HistGB, random forest, XGBoost | Varied loss and model settings by output. Compared selection by mean and worst-room error. |
| v8 | Trees, spline Ridge | Added direction interactions, validation by orientation and a direct P10 comparison. |
| v9 | XGBoost with absolute error loss | Added q features and tested target normalization and sample weights. |
| v10 | XGBoost with squared error loss, spline Ridge | Compared `log1p(y)` and `log1p(y/q)` on the same F2 features. |
| v11 | Spline Ridge | Added angle interactions, selection using both validation protocols, and equal-weight blends. |

The original v8 work focused on mean illuminance, P10 and FUDI. The original v9–v11 studies focused mainly on mean illuminance. The extended comparison covers 17 full configurations and one P10-only variant.

## Models by output

Each cell names the estimator and target treatment. RF means random forest. Spline Ridge fits an L2-regularized linear regression on a spline basis. “Raw” means fitting in the original units. A dash marks an output outside that configuration's scope.

| Method | Features | Mean illuminance | P10 | F300 | FUDI | PV |
|---|---|---|---|---|---|---|
|v8 T0|F0|XGBoost · log1p|RF · relative P10|HistGB · raw|HistGB · raw|HistGB · raw|
|v8 T1|F1|XGBoost · log1p|RF · relative P10|HistGB · raw|HistGB · raw|HistGB · raw|
|v8 S0|F0|Spline Ridge · log1p|Spline Ridge · relative P10|Spline Ridge · raw|Spline Ridge · raw|Spline Ridge · raw|
|v8 S1|F1|Spline Ridge · log1p|Spline Ridge · relative P10|Spline Ridge · raw|Spline Ridge · raw|Spline Ridge · raw|
|v8 S1_direct|F1|—|Spline Ridge · asinh|—|—|—|
|v9 A|F1|XGBoost-L1 · raw|XGBoost-L1 · raw|XGBoost-L1 · raw|XGBoost-L1 · raw|XGBoost-L1 · raw|
|v9 B|F2|XGBoost-L1 · raw|XGBoost-L1 · raw|XGBoost-L1 · raw|XGBoost-L1 · raw|XGBoost-L1 · raw|
|v9 C|F2|XGBoost-L1 · weighted y/q|XGBoost-L1 · weighted y/q|XGBoost-L1 · weighted y/q|XGBoost-L1 · weighted y/q|XGBoost-L1 · weighted y/q|
|v10 X0|F2|XGBoost · log1p|XGBoost · log1p|XGBoost · log1p|XGBoost · log1p|XGBoost · log1p|
|v10 Xq|F2|XGBoost · log1p(y/q)|XGBoost · log1p(y/q)|XGBoost · log1p(y/q)|XGBoost · log1p(y/q)|XGBoost · log1p(y/q)|
|v10 S0|F2|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|
|v10 Sq|F2|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|
|v11 A0|F2|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|
|v11 Aq|F2|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|
|v11 B0|B|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|Spline Ridge · log1p|
|v11 Bq|B|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|Spline Ridge · log1p(y/q)|
|v11 CA|F2|Spline Ridge · mean of A0 and Aq|Spline Ridge · mean of A0 and Aq|Spline Ridge · mean of A0 and Aq|Spline Ridge · mean of A0 and Aq|Spline Ridge · mean of A0 and Aq|
|v11 CB|B|Spline Ridge · mean of B0 and Bq|Spline Ridge · mean of B0 and Bq|Spline Ridge · mean of B0 and Bq|Spline Ridge · mean of B0 and Bq|Spline Ridge · mean of B0 and Bq|

**Features.** F0 contains 15 columns after encoding day of year and solar azimuth. F1 adds six direction terms. F2 adds q, q × DHI and q × DNI × cos(altitude). Set B adds six angle interactions, bringing the total to 30. The scale `q = (glass area / floor area) × (annual shaded irradiation / 100)` uses a reference of 100 kWh/m². Only configurations marked with `y/q` or blends containing that branch normalize the target by q.

**P10.** For v8 relative P10, one component estimates mean illuminance and another estimates the ratio of P10 to mean illuminance plus 1 lux. At inference, `P10 = predicted ratio × (companion mean prediction + 1 lux)`. Both components use RF for T0/T1 and spline Ridge for S0/S1. This calculation requires only predictions. All additional P10 fits in v9–v11 use direct regression.

**Training and recovery.** The v8 trees have fixed settings. The v8 splines and v9–v10 methods use inner grouped validation to minimize mean room MAE. Method v9 C weights observations by `q / mean(q)` within the training fold. In v11, tuning uses mean and worst-room MAEs for room and orientation splits. CA and CB average their two branches after restoring units and clipping predictions to valid ranges. The [methods page](METHODS.md#validation-and-parameter-selection) gives the selection formula.

## Error metrics

We compare a prediction with the simulated value for the same room, hour and angle after restoring the original units. Let `e` be the prediction minus the simulation.

| Metric | Calculation | Interpretation |
|---|---|---|
| MAE | `mean(abs(e))` | Average error magnitude in the target's units. Lower is better. |
| RMSE | `sqrt(mean(e²))` | Gives larger errors more weight. Lower is better. |
| R² | `1 − sum(e²) / sum((y − mean(y))²)` | A score of 1 indicates a perfect fit. Zero matches the room-mean baseline and a negative score is worse. Blank for constant targets. |
| Bias | `mean(e)` | Positive values indicate overprediction and negative values indicate underprediction. Opposite errors can cancel. |

An illuminance MAE of 80 lux means the absolute difference averages 80 lux. Individual errors may be larger. For F300, a prediction of 65% against a simulated 70% gives an error of five percentage points. A PV MAE of 0.00310 kWh is 3.10 Wh per hourly record. Annual energy error requires a separate calculation.

### Reading the comparison tables

Each cell gives **mean room MAE / worst-room MAE**. We first compute MAE over all 17,520 rows in each room. We then report the equally weighted mean and the largest of those room scores. The maximum refers to a room average. **Bold** marks the smallest unrounded mean for that output and protocol. The five outputs use different units, so we report them separately.

### All candidates on the three test rooms

Method links open the corresponding implementation. The six methods in the chart are a subset of this table.

| Round | Method | Mean illuminance (lux) | P10 (lux) | F300 (pp) | FUDI (pp) | PV (kWh per record) |
|---|---|---:|---:|---:|---:|---:|
|v8+|[T0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|111.07 / 236.97|18.68 / 43.25|6.53 / 15.43|12.03 / 27.04|0.00767 / 0.01434|
|v8+|[T1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|**59.53** / 97.39|19.72 / 46.47|**5.21** / 11.32|11.28 / 25.78|**0.00310** / 0.00422|
|v8+|[S0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|122.19 / 176.16|19.61 / 31.00|10.28 / 15.15|12.24 / 18.95|0.01211 / 0.01596|
|v8+|[S1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|84.04 / 125.88|18.62 / 28.06|8.80 / 11.62|11.47 / 17.19|0.01160 / 0.01603|
|v8+|[S1_direct](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|—|21.58 / 34.34|—|—|—|
|v9+|[A](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|71.09 / 147.44|12.71 / 24.36|5.69 / 11.41|7.80 / 12.18|0.00390 / 0.00583|
|v9+|[B](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|70.65 / 129.44|13.03 / 24.02|5.22 / 11.12|7.45 / 11.99|0.00360 / 0.00530|
|v9+|[C](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|62.20 / 103.62|13.16 / 24.95|5.67 / 11.37|7.02 / 11.62|0.00539 / 0.00727|
|v10+|[X0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|66.65 / 120.52|**11.38** / 22.76|5.64 / 12.09|**6.81** / 12.63|0.00356 / 0.00572|
|v10+|[Xq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|65.96 / 100.78|11.79 / 25.12|5.72 / 10.16|8.57 / 13.62|0.00951 / 0.01681|
|v10+|[S0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|86.29 / 134.61|24.00 / 42.85|6.46 / 10.89|10.05 / 14.87|0.01119 / 0.01509|
|v10+|[Sq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|92.27 / 151.43|24.82 / 48.13|6.06 / 9.23|9.45 / 15.16|0.02290 / 0.04323|
|v11+|[A0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|105.18 / 152.59|25.61 / 39.06|6.64 / 10.86|12.08 / 17.78|0.01119 / 0.01509|
|v11+|[Aq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|92.27 / 151.43|22.59 / 33.88|6.34 / 10.07|10.19 / 16.11|0.02777 / 0.04750|
|v11+|[B0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|76.48 / 108.05|26.02 / 39.58|6.47 / 10.62|9.02 / 13.49|0.01128 / 0.01499|
|v11+|[Bq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|102.23 / 144.64|23.19 / 34.89|6.29 / 10.14|10.20 / 17.18|0.02805 / 0.04608|
|v11+|[CA](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L257-L259)|83.09 / 113.30|24.07 / 36.39|6.35 / 10.37|9.52 / 14.48|0.01530 / 0.02427|
|v11+|[CB](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L257-L259)|77.89 / 111.33|24.56 / 37.16|6.28 / 10.31|8.78 / 13.75|0.01557 / 0.02401|

## December experiments

The December analysis used the existing simulations and retained the five trial 0.2 models. It examined how errors vary with illuminance, how features and target transforms affect transfer to new rooms, and how predicted performance translates into angle choices.

LORO and LOO use predictions for the held-out development rooms from each validation fold. TEST uses the released 0.2 estimators on the three previously observed test rooms. Each room has equal weight within its protocol.

### Errors at high illuminance

For each room, the high-illuminance group contains records at or above the 90th percentile of simulated mean illuminance. The last column gives the sum of absolute errors in that group divided by the sum across all records in the room.

| Room | Protocol | Overall MAE (lux) | High group MAE (lux) | Other records MAE (lux) | High group's error share |
|---|---|---:|---:|---:|---:|
|BM432|LORO|223.46|997.07|137.50|44.6%|
|LM608|LORO|39.52|181.98|23.69|46.0%|
|BM702|TEST|97.39|486.55|54.15|50.0%|

For BM702, the brightest 10% of records account for half the absolute error. Afternoon predictions tend to be low, with a mean underestimate of 265.39 lux at 16:00. For BM432, MAE remains 137.50 lux even after excluding the brightest 10%. Reducing errors at the brightest hours alone would leave a substantial problem in that room.

The dashed line in the left panels indicates perfect agreement. In the right panels, values below zero indicate underprediction. Shading spans the 10th to 90th percentiles of signed error at each hour.

![Simulated and predicted mean illuminance and hourly signed errors for BM432, LM608 and BM702](results/december/residuals.png)

The [room coverage table](results/december/coverage_by_room.csv) compares each room with its training fold. For BM432, both the obstruction ratio and annual shaded irradiation fell outside the training ranges. LM608 had a floor area outside the training range. No development room shared BM702's orientation. These differences identify where the models extrapolate. Ten simulated rooms offer limited evidence for separating the effects of individual features.

The [error table for all five outputs](results/december/tail_errors.csv) also lists the share of records within the study tolerances. The thresholds were 50 lux for mean illuminance, 10 lux for P10, five percentage points each for F300 and FUDI, and 5 Wh for PV. The CSV stores fractions on a 0–1 scale and energy in kWh. Ties at the percentile threshold can place more than 10% of records in the high group.

### Feature and target ablations

We tested four settings for each of the three XGBoost outputs on the seven development rooms. The first three used `log1p` with F0, F1 or F2. The fourth used the original target scale with the selected feature set, F1 for mean illuminance and F2 for P10 and FUDI. Each cell is the mean room MAE.

| Target | Protocol | F0 + log1p | F1 + log1p | F2 + log1p | Selected features + raw target |
|---|---|---:|---:|---:|---:|
|Mean illuminance (lux)|LORO|82.43|**70.27**|70.46|75.74|
|Mean illuminance (lux)|LOO|110.61|84.03|**75.07**|93.77|
|P10 (lux)|LORO|14.91|14.56|**13.99**|16.45|
|P10 (lux)|LOO|15.02|14.85|**14.74**|18.04|
|FUDI (pp)|LORO|10.15|9.19|**7.91**|7.95|
|FUDI (pp)|LOO|10.12|9.42|8.85|**8.80**|

Adding the q features to F1 reduced mean illuminance MAE by 8.97 lux under orientation validation, but slightly increased the mean under room validation. The room-level changes went in opposite directions. BM432 improved from 223.46 to 219.99 lux, while LM608 went from 39.52 to 88.87 lux.

![Mean room MAE for three XGBoost outputs under four feature and target settings](results/december/ablation.png)

The [ablation summary](results/december/ablation_summary.csv) includes worst-room MAE and the mean of the room RMSEs. We fixed the number of trees at 150 and the maximum depths at 3, 3 and 5 for mean illuminance, P10 and FUDI, respectively. BM223 is the sole positive-X room, so its two protocols share a fit. Nine distinct splits × three targets × four settings gave **108 fits**. The original v10 procedure reselected depth inside each outer split, which can produce different results.

### Hourly angle selection

For each room and hour, a policy selects one of 0°, 30°, 60° and 90°. We score that choice using the simulation for the same room, hour and angle. An hour passes the daylight constraint when at least half the sensors reach 300 lux (`F300 ≥ 0.5`).

The table reports the mean of three test-room results. Energy is the sum over 4,380 daytime hours per room. The pass rate is the percentage of those hours that meet the daylight constraint. Mean FUDI averages the spatial coverage of useful daylight over the same hours.

| Policy | Energy per room (kWh) | Change from fixed 0° (kWh) | Daylight pass rate | Mean FUDI |
|---|---:|---:|---:|---:|
|Fixed 0°|192.57|0.00|19.19%|49.33%|
|Model, PV priority|203.67|+11.09|8.93%|45.39%|
|Model, daylight priority|192.49|−0.08|19.14%|49.18%|
|Model, constrained PV|192.61|+0.03|19.16%|48.98%|
|Oracle, PV priority|205.56|+12.98|7.45%|45.98%|
|Oracle, constrained PV|198.56|+5.98|19.19%|49.06%|

Prioritizing PV gained **11.09 kWh per room** and reduced the daylight pass rate from **19.19% to 8.93%**. The constrained policy kept the pass rate near the fixed 0° baseline but gained just 0.03 kWh. With access to the actual simulation values for all four angles, the same rule gained 5.98 kWh. This gap suggests that the model misses opportunities to increase generation while maintaining daylight. These figures omit actuation energy and wear.

![Energy change relative to fixed zero degrees for three model policies by room and evaluation protocol](results/december/decisions.png)

The [full comparison of 11 policies](results/december/decision_summary.csv) includes four fixed angles, a radiation rule, three model policies and their three oracle counterparts. The oracle uses simulated outcomes to make the choice and serves as a retrospective reference.

- **Radiation rule.** Choose 60° when hourly GHI reaches 200 Wh/m² and 0° otherwise.
- **PV priority.** Choose the angle with the highest PV energy.
- **Daylight priority.** Choose the angle with the highest FUDI. Break ties using PV energy.
- **Constrained PV.** Choose the highest PV energy among angles meeting the daylight constraint. If none qualify, maximize F300 and use PV energy to break ties.

When all relevant values tie, choose the smaller angle.

### Reproduction and inference time

The [study script](scripts/december_study.py) rebuilds development predictions and checks the released models against the original test results. The [scoring code](scripts/december_metrics.py) evaluates residuals and angle choices, and the [plotting code](scripts/december_figures.py) draws the figures from the same run. See the [reproduction commands](README.md#december-experiments).

The original December benchmark used four CPU threads. After model loading, median inference times were 19.9 ms for one room-hour, 25.2 ms for 100 and 429.0 ms for 4,380. Each room-hour returns five outputs at each of four angles. Timing includes input validation and coverage checks. Initial predictor construction took about 1.32 seconds separately. Use `--benchmark` to measure the timing on your machine.

## Development validation

These tables use only the seven development rooms. Each outer validation room was excluded from that fold's training and tuning. We used the development results repeatedly when refining the methods. Each cell shows **mean room MAE / worst-room MAE**.

### Leave one room out

Each of seven folds trains on six rooms and scores the remaining room.

| Round | Method | Mean illuminance (lux) | P10 (lux) | F300 (pp) | FUDI (pp) | PV (kWh per record) |
|---|---|---:|---:|---:|---:|---:|
|v8+|[T0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|82.43 / 231.64|**9.40** / 29.28|7.12 / 15.69|11.04 / 25.47|0.01261 / 0.02381|
|v8+|[T1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|70.27 / 223.46|9.61 / 33.92|6.21 / 13.26|11.35 / 29.03|**0.00896** / 0.01839|
|v8+|[S0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|76.13 / 252.29|11.81 / 41.73|7.43 / 15.05|9.87 / 22.09|0.01869 / 0.03735|
|v8+|[S1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|64.38 / 222.83|14.05 / 43.98|7.36 / 14.62|9.51 / 22.37|0.01759 / 0.03377|
|v8+|[S1_direct](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|—|12.34 / 53.44|—|—|—|
|v9+|[A](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|84.66 / 230.83|15.85 / 46.15|7.26 / 14.51|9.77 / 20.78|0.01332 / 0.03209|
|v9+|[B](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|83.04 / 234.72|15.63 / 44.06|5.88 / 10.78|7.95 / 16.59|0.01394 / 0.03163|
|v9+|[C](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|64.94 / 171.20|13.01 / 48.42|5.83 / 11.94|13.67 / 26.44|0.02030 / 0.04592|
|v10+|[X0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|70.46 / 219.99|13.99 / 40.37|6.14 / 11.16|**7.80** / 15.24|0.01481 / 0.03574|
|v10+|[Xq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|55.01 / 137.00|18.35 / 69.90|5.32 / 8.64|13.50 / 23.88|0.02090 / 0.04528|
|v10+|[S0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|**48.04** / 112.54|13.86 / 57.88|5.75 / 10.12|9.91 / 23.18|0.02007 / 0.03199|
|v10+|[Sq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|61.04 / 178.63|14.21 / 58.49|5.46 / 10.52|8.32 / 16.49|0.02164 / 0.04347|
|v11+|[A0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|66.59 / 194.74|14.90 / 57.88|6.09 / 13.84|11.57 / 28.48|0.02128 / 0.03733|
|v11+|[Aq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|59.95 / 178.63|13.53 / 51.64|**5.20** / 8.63|9.25 / 21.87|0.02223 / 0.04347|
|v11+|[B0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|50.93 / 124.31|14.79 / 57.57|6.00 / 11.17|9.64 / 22.83|0.02172 / 0.03697|
|v11+|[Bq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|61.72 / 185.53|14.89 / 51.10|5.33 / 9.75|9.31 / 21.93|0.02218 / 0.04064|
|v11+|[CA](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L257-L259)|61.49 / 184.57|12.05 / 54.75|5.53 / 10.97|9.50 / 25.15|0.01880 / 0.02882|
|v11+|[CB](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L257-L259)|53.28 / 147.74|13.50 / 54.33|5.50 / 9.56|8.84 / 22.12|0.01866 / 0.03152|

### Leave one orientation out

Each of three folds holds out every room in one orientation group. The summary weights each of the seven rooms equally. A group with three rooms therefore contributes three room scores.

| Round | Method | Mean illuminance (lux) | P10 (lux) | F300 (pp) | FUDI (pp) | PV (kWh per record) |
|---|---|---:|---:|---:|---:|---:|
|v8+|[T0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|110.61 / 252.25|9.45 / 29.31|7.37 / 15.72|11.23 / 24.95|0.01542 / 0.02498|
|v8+|[T1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|84.03 / 224.67|**9.08** / 30.22|7.12 / 17.73|11.49 / 28.71|**0.01099** / 0.02277|
|v8+|[S0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|110.95 / 230.25|10.88 / 43.35|7.58 / 14.25|10.97 / 20.98|0.02272 / 0.03873|
|v8+|[S1](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|91.49 / 198.62|10.73 / 43.76|7.14 / 13.80|10.76 / 21.00|0.02167 / 0.03820|
|v8+|[S1_direct](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L128-L129)|—|12.77 / 55.92|—|—|—|
|v9+|[A](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|90.54 / 232.97|14.74 / 46.15|6.43 / 12.75|9.58 / 20.78|0.01355 / 0.02860|
|v9+|[B](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|82.58 / 239.45|17.19 / 44.06|5.50 / 9.80|**9.41** / 17.06|0.01445 / 0.03103|
|v9+|[C](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L130-L130)|83.37 / 247.45|23.99 / 96.95|6.70 / 12.05|15.19 / 31.49|0.02251 / 0.05318|
|v10+|[X0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|75.07 / 225.78|14.74 / 40.37|6.25 / 11.29|10.19 / 16.15|0.01591 / 0.03702|
|v10+|[Xq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|78.63 / 210.32|21.94 / 92.69|6.82 / 11.48|15.23 / 28.10|0.02319 / 0.05681|
|v10+|[S0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|115.46 / 480.14|51.07 / 289.72|5.51 / 8.07|13.02 / 26.25|0.01979 / 0.03367|
|v10+|[Sq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L131-L131)|68.02 / 209.20|63.75 / 378.98|5.95 / 10.77|11.11 / 21.87|0.02388 / 0.04637|
|v11+|[A0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|70.50 / 198.25|15.14 / 64.09|5.82 / 10.39|13.04 / 25.29|0.01913 / 0.03662|
|v11+|[Aq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|69.22 / 206.36|19.54 / 67.20|5.58 / 8.84|12.66 / 25.15|0.02361 / 0.04637|
|v11+|[B0](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|70.73 / 204.97|17.45 / 63.80|5.84 / 10.32|11.51 / 25.18|0.01919 / 0.03575|
|v11+|[Bq](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L132-L132)|69.40 / 205.97|22.64 / 89.76|5.57 / 8.65|12.75 / 25.13|0.02458 / 0.05632|
|v11+|[CA](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L257-L259)|**66.59** / 193.83|16.99 / 64.94|5.45 / 8.18|12.56 / 23.35|0.01767 / 0.03892|
|v11+|[CB](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L257-L259)|66.87 / 194.43|19.78 / 69.62|**5.45** / 7.97|11.60 / 25.10|0.01753 / 0.04139|

## Data and code

| File | Contents | Units |
|---|---|---|
| [summary_metrics.csv](results/summary_metrics.csv) | 258 results by round, method, target and protocol, including worst-room errors | Original output units, including fractions on [0, 1] |
| [room_metrics.csv](results/room_metrics.csv) | 1,462 room-level results used to verify the summaries | Same as above |
| [history_mae.csv](results/history_mae.csv) | Original v1–v11 studies, historical trial results and the extended comparison | lux, percentage points and kWh |

The provenance field distinguishes archived development results (`archived_experiment_*`), added development fits (`supplement_new_fit`) and frozen candidates fitted on all seven rooms (`supplement_all7_frozen`). Blank historical cells indicate outputs that were outside the scope of an experiment. S1_direct applies only to P10. Compare results within the same evaluation protocol.

Method names in the comparison tables link to a fixed code revision. Methods that share a branch can point to the same lines. CA and CB link to the averaging function.

[Features](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L73-L94) · [Target transforms and recovery](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L134-L164) · [Inner splits](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L166-L174) · [Parameter selection and fitting](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/scripts/methods.py#L192-L236) · [v8 tree settings](https://github.com/DudyLee/project-2026/blob/d9760cf6b4e8e0fa689bdec6c53b6f6200365a34/configs/tree_parameters.json)

### Verification and limitations

The original study checked source and model hashes, parameter choices, the state of each model before test scoring and predictions from saved models. It recomputed 1,098 room-level results from added predictions and reproduced the original mean illuminance results for v11 B0 and CB within floating-point precision. The [table checks](scripts/check_results.py) verify aggregate and room-level results. The December script also reproduces predictions for the five selected methods.

Only ten rooms have simulation outcomes. The development rooms guided repeated model changes, and the three test rooms informed method selection. Performance in other rooms, orientations and buildings remains unverified.
