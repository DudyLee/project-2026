# PVSD trial 0.2 prediction guide

Give the model one row per room and hour. It returns five predictions for each of four louver angles, in order from 0° to 90° in 30° steps. The API evaluates the alternatives. The [interactive workspace](../../User%20Interface%20of%20LouverLens/README.md) handles preferences and angle recommendations. The API has no direct connection to Revit or Grasshopper.

Trial 0.2 is the default. It loads five existing regressors trained on seven development rooms. Results from three additional rooms informed the choice of method for each output. See [model selection](../RESULTS.md#selected-models) for details.

## Set up the environment

Run these commands from the repository root with Conda installed.

```bash
conda env create --prefix ./.conda/envs/pvsd-ml-v1 -f pvsd_trial/environment.yml
conda activate ./.conda/envs/pvsd-ml-v1
python -m pvsd_trial --input pvsd_trial/examples/trial_v0_2/input.csv --output pvsd_trial/outputs/trial_v0_2/my_predictions.csv
```

Both model packages are included. The interface checks the installed versions of NumPy, pandas, scikit-learn, XGBoost and joblib against the model manifest. If you already have the environment specified in [environment.yml](../environment.yml), activate it and run the last command.

The example contains one hour for each development room. Its 28 output rows let you check the interface against the [expected CSV](../examples/trial_v0_2/expected_output.csv). The example uses rooms seen in training.

## Command-line options

On Windows, the PowerShell wrapper uses the project-local Conda environment.

```powershell
.\pvsd_trial\scripts\predict_trial.ps1 -InputPath .\pvsd_trial\examples\trial_v0_2\input.csv -OutputPath .\pvsd_trial\outputs\trial_v0_2\windows_predictions.csv
```

For JSON, supply an array of objects. Use JSON numbers for numeric fields and strings for identifiers. You can call the Python module directly if the PowerShell wrapper is unavailable.

```bash
python -m pvsd_trial --input pvsd_trial/examples/trial_v0_2/input.json --output pvsd_trial/outputs/trial_v0_2/my_predictions.json
```

Choose a new output path to keep earlier results. Use `--overwrite` in Python or `-Overwrite` in PowerShell to replace an existing file. The Python CLI also accepts `--bim`, `--batch-size` and `--version`. Run `python -m pvsd_trial --help` for the full list.

## Input fields

Start with the [CSV template](../examples/trial_v0_2/input_template.csv). A complete row contains 13 numeric fields. You may add `Room_ID` and `Request_ID` as text identifiers. The interface generates `PVSD_Angle_deg` and rejects supplied angles, target columns and unknown fields.

| Field | Meaning | Accepted values |
|---|---|---|
| `Room_Area_m2` | Room floor area in m² | Greater than zero |
| `Glass_Area_m2` | Glazed area in m² | Greater than zero |
| `Orientation_X_model` | X component of the room orientation | −1 to 1 |
| `Orientation_Y_model` | Y component in the same model coordinate system | −1 to 1 |
| `Solar_Obstruction_Ratio` | Fraction of solar exposure obstructed | 0 to 1 |
| `Annual_Incident_Shaded_kWh_m2` | Annual incident irradiation after shading in kWh/m² | Greater than zero, required in 0.2 |
| `DOY_1based` | Day of year | Integer from 1 to 365 |
| `Hour` | Hour label in the simulation | Integer from 7 to 18 |
| `EPW_GHI_Wh_m2` | Hourly global horizontal irradiation in Wh/m² | Nonnegative |
| `EPW_DNI_Wh_m2` | Hourly direct normal irradiation in Wh/m² | Nonnegative |
| `EPW_DHI_Wh_m2` | Hourly diffuse horizontal irradiation in Wh/m² | Nonnegative |
| `Solar_Altitude_mid_deg` | Solar altitude in degrees | −90 to 90 |
| `Solar_Azimuth_mid_deg` | Solar azimuth in degrees | 0 to 360 |

Supply finite values for every required field. Leave unknown values out of the prediction workflow until you can obtain them. A zero glass area or zero annual shaded irradiation would make the [q feature](../METHODS.md#feature-engineering) invalid.

The X and Y components must form a unit vector in the simulation model's coordinate system. Use the original time convention for weather and solar position. The weather source, time alignment, louver angle definition and rotation relative to true north still need confirmation.

## Look up room properties by ID

The [lookup example](../examples/trial_v0_2/input_lookup.csv) supplies `Room_ID`, the two time fields and five weather or solar position fields. With the BIM option, the interface fills the first six fields in the table above from the [476-room BIM catalog](../../User%20Interface%20of%20LouverLens/dataset/SEND_BIM_476Rooms.csv).

```powershell
.\pvsd_trial\scripts\predict_trial.ps1 -InputPath .\pvsd_trial\examples\trial_v0_2\input_lookup.csv -BimPath ".\User Interface of LouverLens\dataset\SEND_BIM_476Rooms.csv" -OutputPath .\pvsd_trial\outputs\trial_v0_2\lookup_predictions.csv
```

The BIM table must have unique room IDs and contain every requested room. If you provide a room property in both sources, the interface checks that the values agree. A mismatch stops the request. Without a BIM path, `Room_ID` serves only as an identifier. The caller supplies the weather in both modes.

The catalog includes 476 rooms, of which 10 have simulation results. Successful input validation for one of the other 466 rooms gives no information about prediction accuracy there.

## Python examples

Use the project environment and run from the repository root. Load the model once for repeated requests. The interface accepts a pandas DataFrame or a list of dictionaries.

```python
from pathlib import Path

import pandas as pd
from pvsd_trial import TrialPredictor

model = TrialPredictor()
conditions = pd.read_csv("pvsd_trial/examples/trial_v0_2/input.csv")
result = model.predict(conditions)
output = Path("pvsd_trial/outputs/trial_v0_2/python_predictions.csv")
output.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output, index=False)
```

For BIM lookup, pass the catalog path when you create the predictor.

```python
import pandas as pd
from pvsd_trial import TrialPredictor

model = TrialPredictor(bim_path="User Interface of LouverLens/dataset/SEND_BIM_476Rooms.csv")
conditions = pd.read_csv("pvsd_trial/examples/trial_v0_2/input_lookup.csv")
result = model.predict(conditions, batch_size=5000)
```

## Outputs and units

`Input_Row` starts at 1. Each input produces four rows that retain `Room_ID`, `Request_ID`, `DOY_1based` and `Hour` and add `PVSD_Angle_deg`.

| Field | Model | Meaning |
|---|---|---|
| `E_mean_lux` | v8 T1, F1, XGBoost with log1p | Mean illuminance across grid sensors in lux |
| `E_P10_lux` | v10 X0, F2, XGBoost with log1p | 10th percentile of sensor illuminance in lux |
| `F_300_fraction` | v8 T1, F1, HistGB | Fraction of sensors at or above 300 lux |
| `F_UDI_fraction` | v10 X0, F2, XGBoost with log1p | Fraction of sensors between 100 and 3,000 lux, inclusive |
| `PV_AC_kWh` | v8 T1, F1, HistGB | AC energy generated during the hour in kWh |

A fraction of 0.70 means 70% of the grid sensors in that hour. Multiply kWh by 1,000 to obtain Wh. Each regressor works independently. P10 uses a direct model and requires no mean prediction. The interface clips fractions to [0, 1] and keeps illuminance and energy nonnegative. These bounds alone cannot guarantee physical consistency across outputs.

### Version and coverage flags

`Model_Version` is `0.2.0`. `Model_SHA256` identifies the exact package and `Usage_Status` is `RESEARCH_TRIAL_TEST_INFORMED_SELECTION`. The flags in `Coverage_Flags` describe how well the inputs match the development data. They provide no numerical error bounds.

| Flag | Meaning |
|---|---|
| `DEVELOPMENT_ROOM` | The ID belongs to one of the seven training rooms. |
| `OBSERVED_TEST_ROOM` | The ID is BM532, BM702 or BMG26. Trial 0.2 allows predictions for these rooms. |
| `NEW_OR_UNSPECIFIED_ROOM` | The ID is absent or outside the development set. This flag can accompany `OBSERVED_TEST_ROOM`. |
| `UNSEEN_ROOM_FEATURE_COMBINATION` | The room properties form a combination absent from the training data. |
| `UNSEEN_MODEL_ORIENTATION` | The training rooms have no matching orientation. |
| `OUTSIDE_TRAIN_RANGE:<field>` | The value falls outside the observed development range for that field. |
| `ROOM_ID_GEOMETRY_MISMATCH` | The supplied properties disagree with the known development room ID. |
| `PROVENANCE_UNCONFIRMED` | Weather, timing or orientation conventions still need confirmation. |

## Run trial 0.1

The original model package and interface remain available. To use the original 12-field schema, run the [0.1 example](../examples/trial_v0_1/input.csv).

```powershell
.\pvsd_trial\scripts\predict_trial.ps1 -ModelVersion 0.1 -InputPath .\pvsd_trial\examples\trial_v0_1\input.csv -OutputPath .\pvsd_trial\outputs\trial_v0_1\rollback_predictions.csv
```

```python
from pvsd_trial import TrialPredictor

legacy = TrialPredictor(version="0.1")
```

Trial 0.1 retains its original status text and blocks the three test room IDs. It rejects BIM lookup and the annual irradiation field introduced in 0.2. You can also import `pvsd_trial.trial_v0_1.TrialPredictor` directly. Omitting the version in the shared interface selects 0.2.

## Model files and verification

Keep `model.joblib`, `metadata.json` and `manifest.json` together in the [0.2 package](../models/trial_v0_2). Only load trusted joblib files. The [shared entry point](../__init__.py) dispatches to [0.2](../trial_v0_2.py) or [0.1](../trial_v0_1.py). Both can run offline with complete input rows. Lookup mode additionally needs the BIM file.

The [verification record](../results/trial_v0_2_verification.json) reports a maximum absolute prediction difference of zero for all five outputs against the source models on 175,200 records and against archived predictions on 52,560 test records. The checks covered CSV, JSON, batch sizes, BIM lookup and the 0.1 example. Model fitting was disabled during verification.

Run the [interface tests](../tests/test_trial.py) from the repository root with `python -m unittest discover -s pvsd_trial/tests -p test_trial.py`.
