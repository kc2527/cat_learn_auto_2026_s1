"""Flat plotting script for the separate whole-day DBM analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from dbm_results import load_best_dbm_fits


# Configuration ---------------------------------------------------------------
base_dir = Path(__file__).resolve().parent.parent
figure_dir = base_dir / "figures" / "whole_days"
figure_dir.mkdir(parents=True, exist_ok=True)
family_order = ["guessing", "rule-based", "procedural"]
family_labels = {"guessing": "Guessing", "rule-based": "Rule-based", "procedural": "Procedural"}
family_colours = {"guessing": "#7F7F7F", "rule-based": "#377EB8", "procedural": "#E41A1C"}
condition_order = ["90", "180"]
lab_days = {1: 1, 2: 6, 3: 11, 4: 16, 5: 21}
home_days = {session: day for session, day in enumerate(
    [2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20], start=1
)}


# Load whole-day best fits ----------------------------------------------------
lab_path = base_dir / "dbm_fits" / "dbm_results_lab_days.csv"
home_path = base_dir / "dbm_fits" / "dbm_results_home_days.csv"
lab_best = load_best_dbm_fits(path=str(lab_path), context="lab")
home_best = load_best_dbm_fits(path=str(home_path), context="home")
lab_best["probe_condition"] = lab_best["probe_condition"].astype(str)
home_best["probe_condition"] = home_best["probe_condition"].astype(str)
lab_best["timeline_day"] = lab_best["session"].map(lab_days)
home_best["timeline_day"] = home_best["session"].map(home_days)
whole_days = pd.concat([lab_best, home_best], ignore_index=True)
active_days = list(range(1, int(whole_days["timeline_day"].max()) + 1))
active_lab_days = [day for day in lab_days.values() if day in active_days]

raw_lab = pd.read_csv(lab_path)
raw_home = pd.read_csv(home_path)
raw_days = pd.concat([raw_lab, raw_home], ignore_index=True)
raw_days["probe_condition"] = raw_days["probe_condition"].astype(str)
group_cols = ["context", "subject", "session", "phase", "block", "probe_condition"]
n_trials = raw_days.groupby(group_cols, as_index=False)["n_trials"].first()
whole_days = whole_days.merge(n_trials, on=group_cols, how="left")
whole_days["best_bic_per_trial"] = whole_days["best_bic"] / whole_days["n_trials"]


# Figure: best BIC across experiment days ------------------------------------
# BIC is divided by trial count because lab and home whole-day fits contain
# different numbers of observations (550 versus 300); raw BIC is not directly
# comparable between those session types.
bic_day = (whole_days.groupby("timeline_day", as_index=False)
           .agg(mean_bic_per_trial=("best_bic_per_trial", "mean"),
                sem_bic_per_trial=("best_bic_per_trial", "sem"),
                n_participants=("subject", "nunique")))
fig, ax = plt.subplots(figsize=(12, 4.8))
for day in active_lab_days:
    ax.axvspan(day - 0.5, day + 0.5, color="#F2F2F2", zorder=0)
ax.errorbar(bic_day["timeline_day"], bic_day["mean_bic_per_trial"],
            yerr=bic_day["sem_bic_per_trial"].fillna(0), marker="o",
            color="#333333", linewidth=2, capsize=4)
ax.set(xlabel="Experiment day (grey = lab day)", ylabel="Best BIC per trial",
       xticks=active_days, xlim=(0.5, max(active_days) + 0.5))
ax.grid(axis="y", alpha=0.25)
ax.set_title("Mean best-fitting DBM BIC across whole-day sessions")
fig.tight_layout()
fig.savefig(figure_dir / "dbm_best_bic_per_trial_by_day.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)


# Figure: winning DBM family across days -------------------------------------
# All participants are included together; this does not split by probe
# condition, because these fits describe normal training sessions.
counts = (whole_days.groupby(["timeline_day", "best_model_class"]).size()
          .rename("n").reset_index())
totals = whole_days.groupby("timeline_day").size().rename("total").reset_index()
counts = counts.merge(totals, on="timeline_day")
counts["proportion"] = counts["n"] / counts["total"]
fig, ax = plt.subplots(figsize=(12, 4.8))
for day in active_lab_days:
    ax.axvspan(day - 0.5, day + 0.5, color="#F2F2F2", zorder=0)
for family in family_order:
    values = (counts.loc[counts["best_model_class"].eq(family)]
              .set_index("timeline_day")["proportion"]
              .reindex(active_days, fill_value=0))
    ax.plot(active_days, values, marker="o", linewidth=2,
            color=family_colours[family], label=family_labels[family])
ax.set(xlabel="Experiment day (grey = lab day)",
       ylabel="Proportion of participants", ylim=(0, 1),
       xlim=(0.5, max(active_days) + 0.5), xticks=active_days)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, title="Winning family")
ax.set_title("Whole-day DBM family winners across training")
fig.tight_layout()
fig.savefig(figure_dir / "dbm_family_by_day.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)


# Figure: lab-only winning DBM family ----------------------------------------
lab_counts = (lab_best.groupby(["timeline_day", "best_model_class"]).size()
              .rename("n").reset_index())
lab_totals = lab_best.groupby("timeline_day").size().rename("total").reset_index()
lab_counts = lab_counts.merge(lab_totals, on="timeline_day")
lab_counts["proportion"] = lab_counts["n"] / lab_counts["total"]
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for family in family_order:
    values = (lab_counts.loc[lab_counts["best_model_class"].eq(family)]
              .set_index("timeline_day")["proportion"]
              .reindex(active_lab_days, fill_value=0))
    ax.plot(active_lab_days, values, marker="o", linewidth=2.4,
            color=family_colours[family], label=family_labels[family])
ax.set(xlabel="Lab day", ylabel="Proportion of participants", ylim=(0, 1),
       xticks=active_lab_days)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, title="Winning family")
ax.set_title("Whole-day DBM family winners across lab days")
fig.tight_layout()
fig.savefig(figure_dir / "dbm_lab_family_by_day.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)


# Figure: participant-day winning DBM family ---------------------------------
subjects = sorted(whole_days["subject"].unique())
family_code = {"guessing": 0, "rule-based": 1, "procedural": 2}
family_grid = np.full((len(subjects), len(active_days)), np.nan)
for row_index, subject in enumerate(subjects):
    for column_index, day in enumerate(active_days):
        fit = whole_days.loc[
            whole_days["subject"].eq(subject) & whole_days["timeline_day"].eq(day),
            "best_model_class",
        ]
        if len(fit) == 1:
            family_grid[row_index, column_index] = family_code[str(fit.iloc[0])]
        elif len(fit) > 1:
            raise ValueError(f"More than one whole-day fit for subject={subject}, day={day}")
colour_map = ListedColormap([family_colours["guessing"],
                              family_colours["rule-based"],
                              family_colours["procedural"]])
colour_map.set_bad("white")
fig, ax = plt.subplots(figsize=(max(12, len(active_days) * 0.7),
                                max(5, len(subjects) * 0.45)))
ax.imshow(family_grid, aspect="auto", interpolation="none", cmap=colour_map,
          vmin=0, vmax=2)
for day in active_lab_days:
    column_index = active_days.index(day)
    ax.add_patch(Rectangle((column_index - 0.5, -0.5), 1, len(subjects),
                           fill=False, edgecolor="black", linewidth=1.2))
ax.set(xlabel="Experiment day (black outlines = lab day)", ylabel="Participant")
ax.set_xticks(range(len(active_days)), active_days)
ax.set_yticks(range(len(subjects)), subjects)
ax.legend(handles=[
    Patch(facecolor=family_colours["guessing"], label="Guessing"),
    Patch(facecolor=family_colours["rule-based"], label="Rule-based"),
    Patch(facecolor=family_colours["procedural"], label="Procedural"),
], frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
ax.set_title("Participant-day winning DBM family: whole-day fits")
fig.tight_layout()
fig.savefig(figure_dir / "dbm_family_by_participant.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)


# Figure: lab-day participant winning-family counts --------------------------
lab_table = (lab_best.groupby(["timeline_day", "best_model_class"]).size()
             .unstack(fill_value=0).reindex(index=active_lab_days,
             columns=family_order, fill_value=0))
lab_table.columns = ["Guessing", "Rule-based", "Procedural"]
lab_table["Total"] = lab_table.sum(axis=1)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.axis("off")
table = ax.table(cellText=lab_table.to_numpy(),
                 rowLabels=[f"Day {day}" for day in lab_table.index],
                 colLabels=lab_table.columns, cellLoc="center",
                 rowLoc="center", loc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.55)
ax.set_title("Lab days: winning whole-day DBM family", pad=14)
fig.tight_layout()
fig.savefig(figure_dir / "dbm_lab_participant_family_counts_table.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)


