"""Replay the December study from the shared CSV and the released 0.2 package.

Run python -m scripts.december_study from the prediction model - PVSD folder.
Only the seven development rooms participate in any fit.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from pvsd_trial.trial_v0_2 import INPUT_FEATURES, TrialPredictor
from . import december_metrics as metrics
from . import methods as M

SOURCE = M.ROOT.parent / "User Interface of LouverLens" / "dataset" / "SEND_ML_BIM_EPW_07-18.csv"
REFERENCE = M.ROOT / "results/december"
DEV = M.STUDY["development_rooms"]
TEST = M.STUDY["excluded_test_rooms"]
COLUMNS = list(dict.fromkeys(M.META + M.RAW + M.TARGETS))
METHODS = {
    (8, "T1"): ["E_mean_lux", "F_300_fraction", "PV_AC_kWh"],
    (10, "v10_X0"): ["E_P10_lux", "F_UDI_fraction"],
}
PROTOCOLS = {"LeaveOneRoomOut": "LORO", "LeaveOneOrientationOut": "LOO", "Holdout3Rooms": "TEST"}
ABLATION = {"E_mean_lux": ("F1", 3), "E_P10_lux": ("F2", 3), "F_UDI_fraction": ("F2", 5)}


def validate_split(fit, held):
    if not fit or not held or set(fit) & set(held) or set(fit) | set(held) != set(DEV):
        raise ValueError("Each outer split must partition the seven development rooms")


def ablate(d, features, job, models):
    """Fix the deployed hyperparameters, fit fresh trees in each outer fold."""
    train = M.idx(d, job["fit_rooms"])
    held = M.idx(d, job["held_rooms"])
    for target, (selected, depth) in ABLATION.items():
        params = models[target]["estimators"]["value"].get_params()
        assert params["max_depth"] == depth and params["n_estimators"] == 150
        y = d.loc[train, target].to_numpy()
        for cell in ["F0_log", "F1_log", "F2_log", "selected_identity"]:
            direct = cell == "selected_identity"
            x = features[selected if direct else cell[:2]]
            estimator = XGBRegressor(**params)
            estimator.fit(x.loc[train], y if direct else np.log1p(y))
            native = estimator.predict(x.loc[held])
            yield target, cell, M.bound(native if direct else np.expm1(native), target)


def development(source, models, out):
    d = M.load_data(source, "TRAIN", COLUMNS)
    features, q = M.features(d)
    jobs, splits = M.outer_splits()
    predictions, scores = [], []
    fit_count = 0
    M.START = perf_counter()
    M.SELECT.clear()
    for job in jobs:
        validate_split(job["fit_rooms"], job["held_rooms"])
        print(f"Development fold {job['id']}", flush=True)
        held = M.idx(d, job["held_rooms"])
        vx = {k: x.loc[held] for k, x in features.items()}
        frame = d.loc[held, M.KEYS].copy()
        cells = []
        for target, cell, pred in ablate(d, features, job, models):
            fit_count += 1
            # The archived v8 T1 development predictions used native float32 expm1.
            # F1_log is that exact fit. The released trial uses float64 on TEST.
            if target == "E_mean_lux" and cell == "F1_log":
                frame["pred__E_mean_lux"] = pred.astype(float)
            for room in job["held_rooms"]:
                mask = frame.Room_ID.eq(room).to_numpy()
                truth = d.loc[held[mask], target].to_numpy()
                cells.append(
                    dict(room=room, target=target, cell=cell, **metrics.errors(truth, pred[mask]))
                )
        # Rebuild the other four outputs. v10 selects depth inside the outer fold.
        for (version, method), outputs in METHODS.items():
            targets = [t for t in outputs if t != "E_mean_lux"]
            spec = M.specs(version)[method]
            bundle = M.train_cell(d, features, q, version, method, spec, targets, job)
            for t, (prediction, _) in M.predict_cell(bundle, vx, q[held]).items():
                frame["pred__" + t] = prediction.astype(float)
        # BM223 is the only +X room. Its two protocols share one fitted fold.
        for split in splits:
            if split["job_id"] == job["id"]:
                protocol = PROTOCOLS[split["protocol"]]
                predictions.append(frame.assign(protocol=protocol))
                scores.extend(dict(protocol=protocol, **row) for row in cells)
    scores = pd.DataFrame(scores)
    assert fit_count == 108 and len(scores) == 168
    scores.to_csv(out / "ablation_room_metrics.csv", index=False)
    scores.groupby(["protocol", "target", "cell"]).agg(
        macro_mae=("mae", "mean"), worst_mae=("mae", "max"), macro_rmse=("rmse", "mean")
    ).to_csv(out / "ablation_summary.csv")
    return predictions


def assemble(source, model, predictions):
    """Join by room, day, hour and angle. The trial API needs one input per hour."""
    test = M.load_data(source, "TEST", list(dict.fromkeys(M.KEYS + INPUT_FEATURES)))
    hours = test.loc[test.PVSD_Angle_deg == 0, ["Room_ID"] + INPUT_FEATURES]
    pred = model.predict(hours)[M.KEYS + M.TARGETS]
    pred = pred.rename(columns={t: "pred__" + t for t in M.TARGETS})
    predictions.append(pred.assign(protocol="TEST"))
    raw = pd.read_csv(source, usecols=COLUMNS)
    data = pd.concat(predictions, ignore_index=True)
    if data.duplicated(["protocol"] + M.KEYS).any():
        raise ValueError("Duplicate hourly predictions within a protocol")
    joined = data.merge(raw, on=M.KEYS, validate="many_to_one", how="left")
    if joined.isna().any().any() or len(joined) != 17 * M.STUDY["rows_per_room"]:
        raise ValueError("Incomplete join between simulations and predictions")
    return joined.sort_values(["protocol"] + M.KEYS).reset_index(drop=True)


def check_maes(scores):
    history = pd.read_csv(M.ROOT / "results/room_metrics.csv")
    selected = pd.concat(
        [
            history[
                (history.version == v) & (history.method == method) & history.target.isin(targets)
            ]
            for (v, method), targets in METHODS.items()
        ]
    ).copy()
    selected["protocol"] = selected.protocol.map(PROTOCOLS)
    keys = ["protocol", "room", "target"]
    comparison = selected.merge(scores, on=keys, validate="one_to_one", suffixes=("_old", "_new"))
    if len(comparison) != 85 or len(scores) != 85:
        raise ValueError("Expected 85 room-level MAEs")
    np.testing.assert_allclose(comparison.mae_new, comparison.mae_old, atol=1e-9, rtol=1e-9)


def verify_tables(out):
    for name in ["ablation_summary", "tail_errors", "coverage_by_room", "decision_summary"]:
        actual = pd.read_csv(out / f"{name}.csv")
        expected = pd.read_csv(REFERENCE / f"{name}.csv")
        pd.testing.assert_frame_equal(actual, expected, atol=1e-9, rtol=1e-9, obj=name)


def benchmark(model, data, out):
    hours = data.loc[
        (data.protocol == "LORO") & (data.Room_ID == "BM223") & (data.PVSD_Angle_deg == 0),
        ["Room_ID"] + INPUT_FEATURES,
    ].reset_index(drop=True)
    rows = []
    for n, reps in [(1, 10), (100, 5), (4380, 3)]:
        batch = hours.iloc[:n]
        model.predict(batch)
        for rep in range(reps):
            start = perf_counter()
            pred = model.predict(batch)
            rows.append(
                {
                    "input_hours": n,
                    "output_angle_rows": len(pred),
                    "repetition": rep,
                    "seconds": perf_counter() - start,
                }
            )
    sample = hours.iloc[:36]
    np.testing.assert_array_equal(
        model.predict(sample, batch_size=1)[M.TARGETS],
        model.predict(sample, batch_size=5000)[M.TARGETS],
    )
    times = pd.DataFrame(rows)
    times.to_csv(out / "timing_repetitions.csv", index=False)
    print(
        "Median warm inference (ms):",
        (1000 * times.groupby("input_hours").seconds.median()).round(2).to_dict(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=M.ROOT / "runs/december")
    parser.add_argument(
        "--figures", action="store_true", help="Render the three figures with matplotlib"
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Time the trial API on this machine"
    )
    args = parser.parse_args()
    if M.sha(args.source) != M.STUDY["source_sha256"]:
        raise ValueError(f"Expected the original study CSV at {args.source}")
    out = args.output.resolve()
    if out.is_relative_to((M.ROOT / "results").resolve()) or out.exists():
        raise ValueError("Choose a new local output directory outside results/")
    out.mkdir(parents=True)
    with threadpool_limits(limits=M.STUDY["thread_limit"]):
        start = perf_counter()
        model = TrialPredictor()
        if args.benchmark:
            print(f"First constructor after imports: {perf_counter() - start:.3f} s")
        predictions = development(args.source, model.bundle["models"], out)
        data = assemble(args.source, model, predictions)
    scores = metrics.residuals(data, out)
    check_maes(scores)
    metrics.coverage(data, out)
    metrics.decisions(data, out)
    verify_tables(out)
    print("Verified 85 room MAEs, 108 ablation fits and all four published tables.", flush=True)
    if args.benchmark:
        benchmark(model, data, out)
    if args.figures:
        from .december_figures import render

        render(data, out)


if __name__ == "__main__":
    main()
