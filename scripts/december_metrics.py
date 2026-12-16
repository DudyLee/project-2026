"""Residuals, room coverage and retrospective four-angle policy scoring."""

import numpy as np
import pandas as pd

from scripts.methods import STUDY, TARGETS

TOLERANCE = dict(zip(TARGETS, [50, 10, 0.05, 0.05, 0.005]))
STATIC = [
    "Room_Area_m2",
    "Glass_Area_m2",
    "Orientation_X_model",
    "Orientation_Y_model",
    "Solar_Obstruction_Ratio",
    "Annual_Incident_Shaded_kWh_m2",
]


def errors(y, p):
    y = np.asarray(y)
    e = np.asarray(p) - y
    den = np.square(y - y.mean()).sum()
    return {
        "n": len(y),
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt(np.square(e).mean())),
        "bias": float(e.mean()),
        "p90_abs": float(np.quantile(np.abs(e), 0.9)),
        "r2": float(1 - np.square(e).sum() / den) if den > 0 else np.nan,
    }


def choose_angles(pv, f300, fudi, rule):
    """Rows are hours, columns are sorted 0/30/60/90 degrees. Exact ties -> low angle."""
    if rule == "pv":
        return np.argmax(pv, axis=1)
    if rule == "daylight":
        best = fudi == fudi.max(axis=1, keepdims=True)
        return np.argmax(np.where(best, pv, -np.inf), axis=1)
    if rule != "constrained":
        raise ValueError(rule)
    feasible = f300 >= 0.5
    eligible = np.where(
        feasible.any(axis=1, keepdims=True), feasible, f300 == f300.max(axis=1, keepdims=True)
    )
    return np.argmax(np.where(eligible, pv, -np.inf), axis=1)


def score_choices(pv, f300, fudi, pred_f300, choice):
    k = np.arange(len(choice))
    energy = pv[k, choice]
    f = f300[k, choice]
    u = fudi[k, choice]
    pass_pred = pred_f300[k, choice] >= 0.5
    possible = (f300 >= 0.5).any(axis=1)
    both = possible & (f >= 0.5)
    oracle = np.max(np.where(f300 >= 0.5, pv, -np.inf), axis=1)
    return {
        "n_hours": len(choice),
        "predicted_pass_hours": int(pass_pred.sum()),
        "false_pass_hours": int(((f < 0.5) & pass_pred).sum()),
        "oracle_feasible_hours": int(possible.sum()),
        "avoidable_violation_hours": int((possible & (f < 0.5)).sum()),
        "pv_kWh": float(energy.sum()),
        "mean_f300": float(f.mean()),
        "mean_fudi": float(u.mean()),
        "constraint_met_fraction": float((f >= 0.5).mean()),
        "predicted_pass_fraction": float(pass_pred.mean()),
        "false_pass_fraction": float(((f < 0.5) & pass_pred).sum() / pass_pred.sum())
        if pass_pred.any()
        else np.nan,
        "oracle_feasible_fraction": float(possible.mean()),
        "avoidable_violation_fraction": float((possible & (f < 0.5)).sum() / possible.sum())
        if possible.any()
        else np.nan,
        "feasible_pv_regret_Wh": float((oracle[both] - energy[both]).mean() * 1000)
        if both.any()
        else np.nan,
        "feasible_regret_hours": int(both.sum()),
        "pv_regret_Wh": float((pv.max(axis=1) - energy).mean() * 1000),
        "udi_regret_pp": float((fudi.max(axis=1) - u).mean() * 100),
        "angle_nonzero_fraction": float((choice != 0).mean()),
    }


def residuals(data, out):
    scores, tails, strata = [], [], []
    data = data.assign(
        DNI_band=pd.cut(
            data.EPW_DNI_Wh_m2,
            [-1, 0, 200, 500, np.inf],
            labels=["zero", "0-200", "200-500", ">500"],
        )
    )
    for (protocol, room), g in data.groupby(["protocol", "Room_ID"]):
        for t in TARGETS:
            identity = {"protocol": protocol, "room": room, "target": t}
            pred = "pred__" + t
            scores.append({**identity, **errors(g[t], g[pred])})
            abs_e = (g[pred] - g[t]).abs()
            threshold = g[t].quantile(0.9)
            peak = g[t] >= threshold
            tails.append(
                dict(
                    **identity,
                    peak_threshold=threshold,
                    peak_row_fraction=peak.mean(),
                    peak_abs_error_share=abs_e[peak].sum() / abs_e.sum() if abs_e.sum() else 0,
                    peak_mae=abs_e[peak].mean(),
                    nonpeak_mae=abs_e[~peak].mean(),
                    tolerance=TOLERANCE[t],
                    within_tolerance=(abs_e <= TOLERANCE[t]).mean(),
                )
            )
            for axis in ["Month", "Hour", "PVSD_Angle_deg", "DNI_band"]:
                for label, h in g.groupby(axis, observed=True):
                    strata.append(
                        dict(**identity, axis=axis, group=str(label), **errors(h[t], h[pred]))
                    )
    pd.DataFrame(strata).to_csv(out / "stratified_errors.csv", index=False)
    pd.DataFrame(tails).to_csv(out / "tail_errors.csv", index=False)
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "room_metrics.csv", index=False)
    return scores


def coverage(data, out):
    """Compare room descriptors only to rooms used to fit that fold."""
    rows = []
    profiles = data[["Room_ID"] + STATIC].drop_duplicates().set_index("Room_ID")
    if not profiles.index.is_unique:
        raise ValueError("Room descriptors must be constant across hours and angles")
    groups = STUDY["orientation_groups"].values()
    for protocol, room in data.groupby(["protocol", "Room_ID"]).groups:
        held = next(group for group in groups if room in group) if protocol == "LOO" else [room]
        fit = [r for r in STUDY["development_rooms"] if r not in held]
        train = profiles.loc[fit]
        p = profiles.loc[room]
        outside = [
            c for c in STATIC if p[c] < train[c].min() - 1e-9 or p[c] > train[c].max() + 1e-9
        ]
        seen = (
            (train.Orientation_X_model == p.Orientation_X_model)
            & (train.Orientation_Y_model == p.Orientation_Y_model)
        ).any()
        rows.append(
            {
                "protocol": protocol,
                "room": room,
                "fit_rooms": "|".join(fit),
                "unseen_orientation": not seen,
                "outside_count": len(outside),
                "outside_features": "|".join(outside),
            }
        )
    pd.DataFrame(rows).to_csv(out / "coverage_by_room.csv", index=False)


def decisions(data, out):
    """Choose on predictions, then score at the same hour and angle in the simulation."""
    summaries = []
    angles = STUDY["angles"]
    targets = ["PV_AC_kWh", "F_300_fraction", "F_UDI_fraction"]
    for (protocol, room), g in data.groupby(["protocol", "Room_ID"]):
        g = g.sort_values(["DOY_1based", "Hour", "PVSD_Angle_deg"])
        if (
            len(g) != STUDY["rows_per_room"]
            or not g.groupby(["DOY_1based", "Hour"]).size().eq(4).all()
        ):
            raise ValueError(f"Incomplete hour in {protocol} {room}")
        if not (g.PVSD_Angle_deg.to_numpy().reshape(-1, 4) == angles).all():
            raise ValueError(f"Missing or duplicated angle in {protocol} {room}")
        pv, f, u = [g[t].to_numpy().reshape(-1, 4) for t in targets]
        pp, pf, pu = [g["pred__" + t].to_numpy().reshape(-1, 4) for t in targets]
        day = g.DOY_1based.to_numpy()[::4]
        policies = {f"Fixed {angle}": np.full(len(pv), i) for i, angle in enumerate(angles)}
        policies["Radiation rule"] = np.where(g.EPW_GHI_Wh_m2.to_numpy()[::4] >= 200, 2, 0)
        for rule in ["pv", "daylight", "constrained"]:
            policies["Model " + rule] = choose_angles(pp, pf, pu, rule)
            policies["Oracle " + rule] = choose_angles(pv, f, u, rule)
        for name, choice in policies.items():
            s = score_choices(pv, f, u, pf, choice)
            s["pv_gain_vs_zero_kWh"] = s["pv_kWh"] - float(pv[:, 0].sum())
            s["within_day_switches"] = int(
                ((choice[1:] != choice[:-1]) & (day[1:] == day[:-1])).sum()
            )
            if name == "Oracle pv":
                assert s["pv_regret_Wh"] == 0
            if name == "Oracle constrained":
                assert s["avoidable_violation_hours"] == 0
            summaries.append(dict(protocol=protocol, room=room, policy=name, **s))
    scores = pd.DataFrame(summaries)
    assert scores.n_hours.sum() == 819060
    scores.to_csv(out / "decision_by_room.csv", index=False)
    scores.groupby(["protocol", "policy"]).mean(numeric_only=True).to_csv(
        out / "decision_summary.csv"
    )
