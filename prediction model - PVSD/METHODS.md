# Modeling methods

The Tower A models approximate annual building simulations. Given one room, one hour and a candidate photovoltaic shading device (PVSD) angle, they estimate four daylight metrics and the AC energy generated in that hour. The reference values come from simulation. We have no measured building data for validation.

[Results](RESULTS.md) · [Prediction guide](docs/trial_v0_2_usage.md) · [Reproduction commands](README.md#reproduce-the-results)

## Data and room splits

Each of 10 representative rooms was simulated at 0°, 30°, 60° and 90°. We retained the 12 hourly records from 07:00 through 18:00 each day. This gives 4,380 hours per angle, 17,520 records per room and 175,200 records in total.

| Split | Room IDs | Records | Use |
|---|---|---:|---|
| Development | BM223, BM432, BM441, BM522, BM608, LM608, LM703 | 122,640 | Training, preprocessing, parameter selection and grouped validation |
| Test | BM532, BM702, BMG26 | 52,560 | Scoring frozen candidates and selecting the method for each trial 0.2 output |

All hours and angles for a room stay together. The three test rooms were excluded from fitting and hyperparameter tuning. Their scores informed the final method choices, so an independent evaluation of trial 0.2 would require new rooms.

### Source fields

The training script reads the [combined CSV](../User%20Interface%20of%20LouverLens/dataset/SEND_ML_BIM_EPW_07-18.csv) locally and verifies its SHA-256 digest against [study.json](configs/study.json).

| Role | CSV fields |
|---|---|
| Room geometry and exposure | `Room_Area_m2`, `Glass_Area_m2`, `Orientation_X_model`, `Orientation_Y_model`, `Solar_Obstruction_Ratio` |
| Time and candidate angle | `DOY_1based`, `Hour`, `PVSD_Angle_deg` |
| Weather and solar position | `EPW_GHI_Wh_m2`, `EPW_DNI_Wh_m2`, `EPW_DHI_Wh_m2`, `Solar_Altitude_mid_deg`, `Solar_Azimuth_mid_deg` |
| Additional field for q, introduced in v9 | `Annual_Incident_Shaded_kWh_m2` |
| Targets | `E_mean_lux`, `E_P10_lux`, `F_300_fraction`, `F_UDI_fraction`, `PV_AC_kWh` |
| Split and indexing metadata | `Room_ID`, `Sample_Role` (`TRAIN` or `TEST`), `Month`, `Day`, `HOY_0based` |

The regressors exclude the metadata and all simulated outcomes from their inputs. Trial 0.2 accepts 13 numeric fields per room-hour and generates the angle internally. The [input guide](docs/trial_v0_2_usage.md#input-fields) lists units and valid ranges.

## Feature engineering

The [feature builder](scripts/methods.py) encodes day of year and solar azimuth with sine and cosine pairs. These two replacements expand the 13 baseline fields, including angle, into 15 columns.

| Set | Columns | Construction |
|---|---:|---|
| F0 | 15 | Baseline after cyclic encoding |
| F1 | 21 | F0 plus u, v and their four products with the two room orientation components |
| F2 | 24 | F1 plus q, q × DHI and q × DNI × cos(altitude) |
| B | 30 | F2 plus six interactions between louver angle and room or radiation features |

DNI is direct normal irradiation, DHI is diffuse horizontal irradiation and GHI is global horizontal irradiation. The direction terms use solar altitude and azimuth in radians.

```text
u = DNI × cos(altitude) × sin(azimuth)
v = DNI × cos(altitude) × cos(azimuth)
r = Glass_Area_m2 / Room_Area_m2
q = r × (Annual_Incident_Shaded_kWh_m2 / 100)
a = PVSD_Angle_deg / 90
B additions = a × r, a² × r, a × q, a² × q, a × DNI, a × DHI
```

The reference irradiation for q is 100 kWh/m². This empirical scale must be finite and positive. A model can use q as a feature, divide the training target by q, or do both. The table below identifies which variants normalize the target.

The original weather file, hourly alignment, model rotation relative to geographic north and louver angle convention still need confirmation. We use the direction terms as statistical features. Interpreting them as physical incidence angles would require those checks.

## Models and target transformations

Each output has its own fitted parameters. Spline models can share a matrix factorization while retaining separate coefficients and losses for each output. The [full configuration table](RESULTS.md#models-by-output) lists the estimator for every output.

| Round | Method | Features, estimator and target |
|---|---|---|
| v8 | T0 / T1 | F0 / F1. XGBoost on log-transformed mean illuminance, paired random forests for relative P10 and separate histogram gradient boosting (HistGB) models for F300, FUDI and PV. |
| v8 | S0 / S1 | F0 / F1. Splines with Ridge regression. Log-transformed mean illuminance, relative P10 and original-scale fractions and PV. |
| v8 | S1_direct | F1. A P10-only spline Ridge comparison using `asinh(P10)`. |
| v9 | A / B / C | XGBoost with absolute error loss. A uses F1 and B uses F2. C uses F2 with `y/q` and sample weights `q / mean(q)` computed on the training fold. |
| v10 | X0 / Xq / S0 / Sq | F2. X uses XGBoost with squared error loss and S uses spline Ridge. Suffix 0 fits `log1p(y)` and suffix q fits `log1p(y/q)`. |
| v11 | A0 / Aq / B0 / Bq | Spline Ridge with F2 for A and angle interactions for B. The target transforms follow v10. Selection considers both room and orientation errors. |
| v11 | CA / CB | Equal-weight averages of A0 and Aq, or B0 and Bq, after restoring units and enforcing bounds. |

**Relative P10.** The v8 relative method learns a companion mean illuminance and a ratio, `P10 / (mean + 1 lux)`. Both components use the same training fold. At inference, the predicted ratio is multiplied by the companion mean prediction plus 1 lux. For spline Ridge, both components use the regularization selected for P10. The separately reported mean model plays no role in this calculation. The additional P10 fits in v9–v11 use direct regression.

**Target recovery.** We invert `log1p` with `expm1` and `asinh` with `sinh`, then multiply by q where target normalization applies. We clip fractions to [0, 1] and impose a lower bound of zero on illuminance and PV. The v11 averages use the bounded predictions in their original units.

**Splines.** The pipeline expands hour, GHI, DNI, DHI, solar altitude and louver angle with cubic splines using four uniform knots, linear extrapolation and no bias term. It standardizes the resulting design matrix. Each fold fits its own preprocessing. [Tree parameters](configs/tree_parameters.json) include the random seed, 2026.

## Validation and parameter selection

### Outer validation

| Protocol | Rooms held out in each fold | Training rooms | Folds |
|---|---|---:|---:|
| Leave one room out (LORO) | Each development room in turn | 6 | 7 |
| Leave one orientation out (LOO) | One model-axis orientation group in turn | 4 or 6 | 3 |

The orientation groups are `posX` (BM223), `negY` (BM432, BM441, LM608) and `posY` (BM522, BM608, LM703). Holding out `posX` uses the same split as holding out BM223. Reusing that fit leaves nine distinct outer splits. The outer validation rooms contribute only to scoring in that fold.

### Inner validation

- **v8–v10.** The v8 tree estimators have fixed parameters. For tunable candidates we run three-fold `GroupKFold` by room inside the outer training set. We choose the lowest equally weighted room MAE in the original units. XGBoost tests depths 3 and 5. Ridge tests λ of 0.01 and 0.1, with `alpha = λ × number of training rows`.
- **v11.** Inner validation holds out one room at a time and also one orientation group when at least two training rooms remain. Ridge tests λ of 0.01, 0.1 and 1. We minimize `max(MR, MD) + 0.25 × max(WR, WD)`. M is mean room MAE and W is worst-room MAE. R and D refer to the room and direction folds. If no direction split is feasible, the score reduces to `MR + 0.25 × WR`.
- **Ties and final fits.** Ties favor the shallower tree or the larger Ridge penalty. We repeat selection using the seven development rooms for the all-room fit and freeze each candidate before scoring the test rooms.

Trial 0.2 reuses the fitted candidate with the lowest observed mean test MAE for each output. The [released interface](docs/trial_v0_2_usage.md) also supports trial 0.1.

## Scoring and scope

We calculate MAE, RMSE, R² and bias separately for each room. Mean MAE gives each room equal weight. Worst-room MAE is the largest room MAE. Orientation results average over the seven individual rooms, so a group with three rooms contributes three times the weight of a group with one room. R² is blank for constant targets.

Illuminance errors use lux. Multiplying a fractional error by 100 gives percentage points. PV errors use kWh per hourly record, with Wh used in the comparison chart. Each output retains its own unit.

The seven development rooms informed multiple rounds of model changes. The three test rooms also informed the final selection. The [December experiments](RESULTS.md#december-experiments) use the same simulations to examine error concentration, feature choices and angle decisions. Evidence for transfer beyond these ten rooms remains limited.
