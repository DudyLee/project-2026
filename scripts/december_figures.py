"""Regenerate the December figures from the evaluated fold results (optional matplotlib)."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.methods import STUDY

DEV, TEST = STUDY["development_rooms"], STUDY["excluded_test_rooms"]
SHORT = {
    "E_mean_lux": "Mean illuminance",
    "E_P10_lux": "P10 illuminance",
    "F_UDI_fraction": "Useful daylight fraction",
}
SCALE = {"E_mean_lux": 1, "E_P10_lux": 1, "F_UDI_fraction": 100}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
BLUE = "#276387"
GOLD = "#b47b37"
TEAL = "#3a8c7e"
GRAY = "#8b9baa"


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def residual_plot(d, out):
    fig, axes = plt.subplots(3, 2, figsize=(8.8, 6.6), layout="constrained")
    for row, (room, protocol) in enumerate(
        [("BM432", "LORO"), ("LM608", "LORO"), ("BM702", "TEST")]
    ):
        g = d[(d.Room_ID == room) & (d.protocol == protocol)]
        ax = axes[row, 0]
        lim = max(g.E_mean_lux.max(), g.pred__E_mean_lux.max()) * 1.02
        im = ax.hexbin(
            g.E_mean_lux,
            g.pred__E_mean_lux,
            gridsize=40,
            bins="log",
            mincnt=1,
            cmap="Blues",
            extent=(0, lim, 0, lim),
        )
        ax.plot([0, lim], [0, lim], color=GOLD, ls="--", lw=1)
        ax.set(
            xlabel="Simulated mean illuminance (lux)",
            ylabel="Predicted (lux)",
            title=f"{room} ({protocol})",
            xlim=(0, lim),
            ylim=(0, lim),
        )
        fig.colorbar(im, ax=ax, label="Records", fraction=0.04, pad=0.02)
        ax = axes[row, 1]
        z = g.assign(error=g.pred__E_mean_lux - g.E_mean_lux).groupby("Hour").error
        ax.plot(z.mean().index, z.mean(), color=BLUE, marker="o", label="Mean signed error")
        ax.fill_between(
            z.mean().index,
            z.quantile(0.1),
            z.quantile(0.9),
            color=BLUE,
            alpha=0.15,
            label="10th–90th percentile error",
        )
        ax.axhline(0, color=GRAY, lw=1)
        ax.set(
            xlabel="Hour of day",
            ylabel="Signed error (lux)",
            title=f"{room}: time-of-day errors",
            xticks=[7, 9, 11, 13, 15, 18],
        )
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=8)
    save(fig, out, "residuals")


def ablation_plot(out):
    d = pd.read_csv(out / "ablation_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), layout="constrained")
    cells = ["F0_log", "F1_log", "F2_log", "selected_identity"]
    for ax, t in zip(axes, ["E_mean_lux", "E_P10_lux", "F_UDI_fraction"]):
        for p, col, mark in [("LORO", BLUE, "o"), ("LOO", GOLD, "s")]:
            v = d[(d.target == t) & (d.protocol == p)].set_index("cell").loc[cells]
            ax.plot(range(4), v.macro_mae * SCALE[t], label=p, marker=mark, color=col, lw=1.4)
        selected = "F1" if t == "E_mean_lux" else "F2"
        ax.set(
            title=SHORT[t],
            ylabel="Room-macro MAE (" + ("pp" if t.startswith("F_") else "lux") + ")",
            xticks=range(4),
            xticklabels=["F0\nlog1p", "F1\nlog1p", "F2\nlog1p", f"{selected}\nidentity"],
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    save(fig, out, "ablation")


def decision_plot(out):
    d = pd.read_csv(out / "decision_by_room.csv")
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 5.6), layout="constrained")
    policy_specs = [
        ("Model pv", "PV priority", BLUE),
        ("Model daylight", "Daylight priority", TEAL),
        ("Model constrained", "Constrained PV", GOLD),
    ]
    for ax, protocol in zip(axes, ["LORO", "LOO", "TEST"]):
        rooms = DEV if protocol != "TEST" else TEST
        for k, (pol, lbl, col) in enumerate(policy_specs):
            z = d[(d.protocol == protocol) & (d.policy == pol)].set_index("room").loc[rooms]
            ax.bar(
                np.arange(len(rooms)) + (k - 1) * 0.23,
                z.pv_gain_vs_zero_kWh,
                width=0.22,
                label=lbl,
                color=col,
            )
        ax.axhline(0, color="#333333", lw=0.7)
        ax.set(
            xticks=range(len(rooms)),
            xticklabels=rooms,
            ylabel="PV gain vs. 0° (kWh)",
            title=f"{protocol} — 4,380 simulated daytime hours per room",
        )
        ax.grid(axis="y", alpha=0.15)
    axes[0].legend(ncol=3, fontsize=8)
    save(fig, out, "decisions")


def render(data, out):
    residual_plot(data, out)
    ablation_plot(out)
    decision_plot(out)
