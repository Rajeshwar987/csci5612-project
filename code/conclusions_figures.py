"""
conclusions_figures.py  --  CSCI 5612 Project, Module 5 Part 5
Plain-language figures for the Conclusions tab. The Conclusions are written for
a general reader, so these charts avoid technical vocabulary entirely and are
built from results already produced elsewhere in the project.

Outputs: figures/concl_*.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "figures"

INK, INK_SOFT, GRID, SURFACE = "#16212e", "#46586c", "#e4e8ee", "#ffffff"
BLUE, RED, GREY = "#2a78d6", "#c8102e", "#b9c4d0"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelcolor": INK_SOFT, "axes.edgecolor": GRID,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
    "legend.frameon": False, "grid.color": GRID,
})


def frame(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"    {name}")


def fig_stars():
    my = pd.read_csv(CLEAN / "vehicle_model_year.csv")
    stars = my["OverallRating"]
    top = (stars >= 4.5).mean()
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bins = ["Below 4", "4 to 4.5", "4.5 to 5", "Exactly 5"]
    counts = [(stars < 4).sum(), ((stars >= 4) & (stars < 4.5)).sum(),
              ((stars >= 4.5) & (stars < 5)).sum(), (stars == 5).sum()]
    ax.bar(bins, counts, color=[GREY, GREY, BLUE, BLUE], width=0.62)
    for i, c in enumerate(counts):
        ax.text(i, c + 2, f"{c}", ha="center", fontsize=11, color=INK)
    ax.set_title(f"{top:.0%} of the vehicles studied hold 4.5 stars or more")
    ax.set_ylabel("Number of vehicles (make, model and year)")
    ax.set_xlabel("Government crash-test star rating")
    frame(ax)
    save(fig, "concl_stars.png")


def fig_words_vs_specs():
    cmp_ = pd.read_csv(CLEAN / "model_comparison.csv", index_col=0)
    words = cmp_[cmp_["inputs"] == "narrative text"].sort_values("f1_crash").iloc[-1]
    specs = cmp_[cmp_["inputs"] == "vehicle attributes"].sort_values("f1_crash").iloc[-1]
    labels = ["Crash reports\ncorrectly picked out", "Flagged reports that\nreally were crashes"]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(2)
    w = 0.36
    for i, (row, col, name) in enumerate(((words, RED, "Reading what the owner wrote"),
                                         (specs, BLUE, "Knowing only the car and its specifications"))):
        vals = [row["recall_crash"] * 100, row["precision_crash"] * 100]
        ax.bar(x + (i - 0.5) * w, vals, w, color=col, label=name)
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v + 1.5, f"{v:.0f} in 100", ha="center", fontsize=10.5, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Out of every 100")
    ax.set_title("An owner's own words reveal a crash far better than the car's details")
    ax.legend(loc="upper left", ncol=1)
    frame(ax)
    save(fig, "concl_words_vs_specs.png")


def fig_when():
    c = pd.read_csv(CLEAN / "complaints_clean.csv.gz", usecols=["vehicle_age_at_incident"])
    s = c["vehicle_age_at_incident"].clip(upper=8).value_counts(normalize=True).sort_index() * 100
    labels = [str(int(a)) for a in s.index[:-1]] + ["8+"]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(labels, s.values, color=[BLUE if a <= 2 else GREY for a in s.index], width=0.66)
    ax.set_title(f"{s.loc[:2].sum():.0f}% of reported problems arrive by a vehicle's third year")
    ax.set_xlabel("Age of the vehicle when the problem happened (years)")
    ax.set_ylabel("Share of all reported problems (%)")
    frame(ax)
    save(fig, "concl_when.png")


def fig_parts():
    c = pd.read_csv(CLEAN / "complaints_clean.csv.gz", usecols=["component_primary", "crash"])
    g = c.groupby("component_primary").agg(n=("crash", "size"), crash=("crash", "mean"))
    g = g[g["n"] >= 400].sort_values("crash").tail(8)
    nice = {"AIR BAGS": "Airbags", "VEHICLE SPEED CONTROL": "Speed control / acceleration",
            "SERVICE BRAKES": "Brakes", "LANE DEPARTURE": "Lane-keeping assistance",
            "FORWARD COLLISION AVOIDANCE": "Automatic emergency braking",
            "STEERING": "Steering", "VISIBILITY/WIPER": "Visibility and wipers",
            "SUSPENSION": "Suspension", "TIRES": "Tyres", "WHEELS": "Wheels",
            "POWER TRAIN": "Transmission", "ENGINE": "Engine",
            "BACK OVER PREVENTION": "Reversing camera and sensors", "SEAT BELTS": "Seat belts",
            "SEATS": "Seats", "LATCHES/LOCKS/LINKAGES": "Door latches and locks",
            "EXTERIOR LIGHTING": "Exterior lights", "ELECTRICAL SYSTEM": "Electrical system"}
    names = [nice.get(i, i.title()) for i in g.index]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.barh(names, g["crash"] * 100, color=[RED if v == g["crash"].max() else BLUE for v in g["crash"]],
            height=0.66)
    for i, v in enumerate(g["crash"] * 100):
        ax.text(v + 0.6, i, f"{v:.0f}%", va="center", fontsize=10.5, color=INK)
    ax.set_title("Which kinds of fault most often end in a crash")
    ax.set_xlabel("Share of owners' reports about this part that describe a crash (%)")
    frame(ax, axis="x")
    save(fig, "concl_parts.png")


if __name__ == "__main__":
    print("conclusions figures:")
    fig_stars()
    fig_when()
    fig_parts()
    fig_words_vs_specs()
    print("done.")
