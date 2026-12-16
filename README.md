# Tower A | Choosing photovoltaic louver angles

**[Final Project Submission](Group%2003%20Final%20Project%20Submission/)** · [Project report (PDF)](Group%2003%20Final%20Project%20Submission/Project%20Report.pdf) · [Presentation slides (PPTX)](Group%2003%20Final%20Project%20Submission/Presentation%20Slides.pptx) · [LouverLens demo (MP4)](Group%2003%20Final%20Project%20Submission/Demo%20Video%20of%20LouverLens.mp4)

LouverLens compares indoor daylight and photovoltaic energy for a room at a given hour. It evaluates four louver angles (0°, 30°, 60° and 90°) and ranks them according to the designer's priorities.

## Project modules

| Module | What you can do |
|---|---|
| [PVSD prediction models](pvsd_trial/README.md) | Run the five regressors, inspect the [methods](pvsd_trial/METHODS.md) and [results](pvsd_trial/RESULTS.md), or [reproduce the experiments](pvsd_trial/README.md#reproduce-the-results). |
| [LouverLens interface](User%20Interface%20of%20LouverLens/README.md) | Start the application, find a room, compare angles, change the decision rule and export predictions. |

The modules share the [BIM and hourly simulation data](User%20Interface%20of%20LouverLens/dataset/). The catalog lists 476 rooms. Ten have simulation records, seven for model development and three for test scoring and method selection.

## Run the model example

From the repository root, use Conda to set up the Python environment. The example loads the released trial 0.2 models and returns 28 rows for seven room-hour inputs.

```bash
conda env create --prefix ./.conda/envs/pvsd-ml-v1 -f pvsd_trial/environment.yml
conda activate ./.conda/envs/pvsd-ml-v1
python -m pvsd_trial --input pvsd_trial/examples/trial_v0_2/input.csv --output pvsd_trial/outputs/example.csv
```

See the [prediction guide](pvsd_trial/docs/trial_v0_2_usage.md) for input fields, BIM lookup, Python examples and the trial 0.1 fallback. For the web application, follow the [LouverLens setup guide](User%20Interface%20of%20LouverLens/README.md#run-locally).
