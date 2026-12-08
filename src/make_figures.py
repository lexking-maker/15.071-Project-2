"""Figures for the deck/README, drawn from results/*.json|csv (nothing hand-typed)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import RES

INK, MUTED, GRID = "#1F2933", "#6B7280", "#E5E7EB"
RED, GOLD, GRAY = "#C8102E", "#B8860B", "#9AA5B1"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def fig_backtest():
    s = json.load(open(RES / "backtest_summary.json"))
    df = pd.read_csv(RES / "backtest_picks.csv")
    a = s["all"]
    labels = ["Random pick from\nthe top-10 window", "Chiefs' actual pick", "Agent's pick", "Best possible\n(hindsight)"]
    vals = [a["random_top_k"]["mean_av_norm"], a["chiefs_actual"]["mean_av_norm"],
            a["agent"]["mean_av_norm"], a["oracle_top_k"]["mean_av_norm"]]
    cols = [GRAY, INK, RED, "#D1D5DB"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(vals))[::-1]
    ax1.barh(y, vals, color=cols, height=0.62)
    for yi, v in zip(y, vals):
        ax1.text(v + 0.04, yi, f"{v:.2f}", va="center", color=INK, fontsize=11, fontweight="bold")
    ax1.axvline(1.0, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax1.text(1.03, -0.62, "dashed line = class-average draftee (1.0)", color=MUTED, fontsize=8.5, ha="left")
    ax1.set_ylim(-0.8, len(vals) - 0.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10, color=INK)
    ax1.set_xlim(0, 3)
    ax1.set_xlabel("Mean career value vs. class average, 35 picks (2019-23)")
    ax1.set_title("Where the picks land", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax1.grid(axis="x", color=GRID)
    ax1.set_axisbelow(True)

    # paired difference with bootstrap CI
    def _lab(name, blk):
        d = blk["agent_minus_actual"]
        return f"{name}\n{d['wins']} better / {d['ties']} same / {d['losses']} worse"
    rows = [(_lab("All 35 picks", s["all"]), s["all"]),
            (_lab("2019-21 (18 picks, mature)", s["primary_2019_2021"]), s["primary_2019_2021"]),
            (_lab("2022-23 (17 picks, immature)", s["secondary_2022_2023"]), s["secondary_2022_2023"])]
    yy = np.arange(len(rows))[::-1]
    for yi, (lab, blk) in zip(yy, rows):
        d = blk["agent_minus_actual"]
        ax2.plot(d["ci95"], [yi, yi], color=RED, lw=3, solid_capstyle="round")
        ax2.plot(d["mean_diff"], yi, "o", color=RED, ms=9, mec="white", mew=2)
        ax2.text(d["mean_diff"], yi + 0.2, f"{d['mean_diff']:+.2f}", color=INK, fontsize=10.5,
                 fontweight="bold", ha="center")
    ax2.axvline(0, color=INK, lw=1.2)
    ax2.set_yticks(yy)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=9.5, color=INK)
    ax2.set_xlim(-0.6, 0.6)
    ax2.set_ylim(-0.6, len(rows) - 0.4)
    ax2.set_xlabel("Agent minus Chiefs pick, 95% interval")
    ax2.set_title("Real difference? Not detectable", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax2.grid(axis="x", color=GRID)
    ax2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "fig_backtest.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_picks():
    df = pd.read_csv(RES / "backtest_picks.csv")
    d = df[df["agent_deviates"]].copy()
    d["delta"] = d["av_agent"] - d["av_actual"]
    d = d.sort_values("delta")
    labels = [f"{r.season} #{r.slot}: {r.chiefs_pick} -> {r.agent_pick}" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    y = np.arange(len(d))
    ax.barh(y, d["delta"], color=[RED if v < 0 else INK for v in d["delta"]], height=0.62)
    ax.axvline(0, color=INK, lw=1)
    for yi, v in zip(y, d["delta"]):
        ax.text(v + (0.05 if v >= 0 else -0.05), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8, color=INK)
    ax.set_xlim(-2.3, 3.0)
    ax.set_xlabel("Agent's pick minus Chiefs' pick (career value vs. class average)")
    ax.set_title("The 11 picks where the agent disagreed (red = agent worse)", loc="left",
                 color=INK, fontsize=12, fontweight="bold")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "fig_deviations.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_live():
    j = json.load(open(RES / "live_2027_tool_outputs.json"))
    r = pd.DataFrame(j["ranked_top10"]).head(10)[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    y = np.arange(len(r))
    parts = [("board_score", "Board position", INK, 0.60), ("need", "Roster need", GOLD, 0.20),
             ("value_score", "Value model", GRAY, 0.10), ("news_adj", "News adjustment", RED, 1.0)]
    left_pos = np.zeros(len(r))
    left_neg = np.zeros(len(r))
    for key, lab, col, w in parts:
        v = (r[key] * w).values
        pos = np.where(v > 0, v, 0)
        neg = np.where(v < 0, v, 0)
        ax.barh(y, pos, left=left_pos, color=col, height=0.62, label=lab, edgecolor="white", linewidth=1.5)
        ax.barh(y, neg, left=left_neg, color=col, height=0.62, edgecolor="white", linewidth=1.5)
        left_pos += pos
        left_neg += neg
    for yi, s_, lp in zip(y, r["score"], left_pos):
        ax.text(max(lp, 0) + 0.015, yi, f"{s_:.2f}", va="center", fontsize=10,
                fontweight="bold", color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(r["label"], fontsize=9.5, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Agent score at pick #26 (weighted components)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), frameon=False, fontsize=9, ncol=4)
    ax.set_xlim(-0.2, 0.72)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Live 2027 shortlist at an assumed pick #26", loc="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES / "fig_live_shortlist.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_backtest(); fig_picks(); fig_live()
    print("figures written to results/")
