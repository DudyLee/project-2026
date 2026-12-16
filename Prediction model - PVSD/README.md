# Prediction model - PVSD

For a given room and hour, the Tower A model predicts indoor daylight and photovoltaic (PV) energy at **0°, 30°, 60° and 90°**. Each angle produces five estimates. The default Python interface loads the five fitted regressors in trial 0.2. The [LouverLens workspace](../User%20Interface%20of%20LouverLens/README.md) lets you compare the four angles and apply a preference rule.

[Project overview](../README.md) · [Prediction guide](docs/trial_v0_2_usage.md) · [Methods](METHODS.md) · [Results](RESULTS.md) · [December experiments](RESULTS.md#december-experiments)

## Run a prediction

Open a terminal in the repository root and enter the model folder. All commands and Python examples below use this folder as the working directory.

```bash
cd "Prediction model - PVSD"
```

With Conda installed, create the environment once. If you already have the project environment, skip the first command. The example uses the bundled trial 0.2 models.

```bash
conda env create --prefix ../.conda/envs/pvsd-ml-v1 -f environment.yml
conda activate ../.conda/envs/pvsd-ml-v1
python -m pvsd_trial --input examples/trial_v0_2/input.csv --output outputs/trial_v0_2/my_predictions.csv
```

The example turns seven room-hour inputs into **28 rows**. Compare your file with the [expected output](examples/trial_v0_2/expected_output.csv). The package checks model hashes and library versions when it loads. Keep the versions pinned in [environment.yml](environment.yml) when reusing an existing environment.

On Windows, the PowerShell wrapper uses the Conda environment under the project root. Choose a new output path each time or pass `-Overwrite` to replace an existing file.

```powershell
.\scripts\predict_trial.ps1 -InputPath .\examples\trial_v0_2\input.csv -OutputPath .\outputs\trial_v0_2\windows_predictions.csv
```

### Use your own data

Copy the [CSV template](examples/trial_v0_2/input_template.csv). Each row needs six room properties, two time fields and five weather or solar position fields. Trial 0.2 requires `Annual_Incident_Shaded_kWh_m2`. The interface generates the four angles internally. Supply only the input fields listed in the [prediction guide](docs/trial_v0_2_usage.md#input-fields).

You can also supply `Room_ID` and look up the six room properties in the [BIM table](../User%20Interface%20of%20LouverLens/dataset/SEND_BIM_476Rooms.csv). Include the time and weather fields in the request.

```powershell
.\scripts\predict_trial.ps1 -InputPath .\examples\trial_v0_2\input_lookup.csv -BimPath "..\User Interface of LouverLens\dataset\SEND_BIM_476Rooms.csv" -OutputPath .\outputs\trial_v0_2\my_lookup.csv
```

The command line accepts CSV or JSON. In Python, pass a DataFrame or a list of dictionaries. Load the model once and reuse it for later requests.

```python
import pandas as pd
from pvsd_trial import TrialPredictor

model = TrialPredictor()
conditions = pd.read_csv("examples/trial_v0_2/input.csv")
predictions = model.predict(conditions)
print(predictions.head(4))
```

### Interpret the predictions

| Output | Meaning for one room, hour and angle | Unit | Selected method |
|---|---|---|---|
| `E_mean_lux` | Mean illuminance across the sensor grid | lux | v8 T1 |
| `E_P10_lux` | 10th percentile of grid illuminance | lux | v10 X0 |
| `F_300_fraction` | Share of sensors reaching 300 lux | 0–1 | v8 T1 |
| `F_UDI_fraction` | Share of sensors between 100 and 3,000 lux, inclusive | 0–1 | v10 X0 |
| `PV_AC_kWh` | AC energy generated during the hour | kWh | v8 T1 |

Each output has its own regressor. The prediction API returns all four alternatives. Angle selection is a separate step in the [workspace](../User%20Interface%20of%20LouverLens/README.md) and the [policy evaluation](RESULTS.md#hourly-angle-selection).

The training data cover seven rooms. Scores from three additional simulated rooms informed the choice of methods for trial 0.2. Treat those scores as **observed test results**. The remaining 466 rooms in the BIM catalog have no room-specific simulation benchmark. See [results and limitations](RESULTS.md).

### Run trial 0.1

Use `TrialPredictor(version="0.1")` in Python or run the original example with the PowerShell wrapper.

```powershell
.\scripts\predict_trial.ps1 -ModelVersion 0.1 -InputPath .\examples\trial_v0_1\input.csv -OutputPath .\outputs\trial_v0_1\my_rollback.csv
```

Trial 0.1 retains the 12-field input schema and its restrictions on test room IDs. It rejects the annual irradiation field and BIM lookup. The [usage guide](docs/trial_v0_2_usage.md#run-trial-01) covers the differences.

## Reproduce the results

Run these commands from the model folder with the project environment active. The study used Python 3.11, scikit-learn 1.7.2 and XGBoost 3.1.3.

```bash
conda activate ../.conda/envs/pvsd-ml-v1
python -m unittest discover -s tests
python -m scripts.check_results
```

The tests cover prediction examples, BIM lookup, the 0.1 fallback, room splits and policy scoring. The table check compares [258 summaries](results/summary_metrics.csv) with [1,462 room scores](results/room_metrics.csv) and checks units in the [historical MAE table](results/history_mae.csv). Trial 0.2 reproduced the source estimators on all 175,200 records. See the [verification record](results/trial_v0_2_verification.json).

### December experiments

The December study and training commands use the shared CSV in the adjacent [LouverLens dataset folder](../User%20Interface%20of%20LouverLens/dataset/). The prediction example with complete inputs runs without that dataset.

```bash
python -m scripts.december_study
```

The script verifies the source CSV checksum, rebuilds both development validation protocols and runs 108 ablation fits on the seven development rooms. It scores the three test rooms with the released 0.2 models. It checks 85 room-level MAEs and [four published tables](results/december), then leaves the detailed results in `runs/december/`. The model packages stay unchanged. Use `--output` to choose a fresh directory for each run.

To reproduce the [three figures](RESULTS.md#december-experiments) and time inference locally, use the optional plotting dependency and both flags.

```bash
python -m pip install matplotlib==3.11.2
python -m scripts.december_study --figures --benchmark --output runs/december_figures
```

### Train and evaluate v8–v11

The training code covers 17 five-output configurations and a P10-only comparison. The [historical table](results/history_mae.csv) also records v1–v7. Labels `v8+` through `v11+` identify the November 9, 2026 extension that filled gaps in the original experiments.

Check the [combined dataset](../User%20Interface%20of%20LouverLens/dataset/SEND_ML_BIM_EPW_07-18.csv) before training.

```bash
python -m scripts.train --source "../User Interface of LouverLens/dataset/SEND_ML_BIM_EPW_07-18.csv" --preflight
```

Run both grouped validation protocols and fit the final candidates on all seven development rooms.

```bash
python -m scripts.train --source "../User Interface of LouverLens/dataset/SEND_ML_BIM_EPW_07-18.csv" --output runs/reproduction
```

Add `--versions 8 11` to run only v8 and v11. With `--evaluate-test`, the script freezes all candidates, predicts the three test rooms, then reads their labels for scoring. Use `--save-predictions` to retain hourly predictions locally. Each run requires a new output directory. Generated weights, predictions and logs stay under `runs/`.

## Module contents

| Path | Contents |
|---|---|
| [Python API](pvsd_trial/__init__.py) and [CLI](pvsd_trial/__main__.py) | Shared entry points for both model versions |
| [models](models) and [examples](examples) | Versioned estimators, checksums, input templates and expected outputs |
| [configs/study.json](configs/study.json) and [tree parameters](configs/tree_parameters.json) | Room splits, spline settings, source checksum and tree configurations |
| [scripts/methods.py](scripts/methods.py) and [training script](scripts/train.py) | Feature engineering, target transforms, parameter selection and fitting |
| [December study](scripts/december_study.py), [metrics](scripts/december_metrics.py) and [figures](scripts/december_figures.py) | Residual analysis, feature coverage, ablations and evaluation of 11 angle policies |
| [Result checks](scripts/check_results.py) and [tests](tests) | Aggregate validation, numerical checks and interface tests |
| [LouverLens](../User%20Interface%20of%20LouverLens/README.md) | Interactive comparison, preference rules, export and [datasets](../User%20Interface%20of%20LouverLens/dataset/) |
