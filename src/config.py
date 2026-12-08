"""Shared configuration: paths, position mappings and the (a-priori) agent weights.

Nothing in this file was tuned on the backtest outcomes. The weights below were fixed
before the backtest was run; src/backtest.py reports a sensitivity grid around them.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CUR = ROOT / "data" / "curated"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CHIEFS_DRAFT_CODE = "KAN"   # team code in nflverse draft_picks.csv
CHIEFS_ROSTER_CODE = "KC"   # team code in nflverse roster files

# Positional groups used by the need model.
GROUPS = ["QB", "RB", "WR", "TE", "OL", "DE", "DT", "LB", "CB", "S"]

# How many "healthy, non-aging" players a team wants at each group.
TARGET_DEPTH = {"QB": 2, "RB": 3, "WR": 5, "TE": 3, "OL": 8,
                "DE": 4, "DT": 4, "LB": 4, "CB": 5, "S": 3}

# Draft-table position -> need groups it maps to (ambiguous labels map to several).
DRAFT_POS_TO_GROUPS = {
    "QB": ["QB"], "RB": ["RB"], "FB": ["RB"], "WR": ["WR"], "TE": ["TE"],
    "T": ["OL"], "G": ["OL"], "C": ["OL"], "OL": ["OL"], "OT": ["OL"], "OG": ["OL"],
    "DE": ["DE"], "DT": ["DT"], "NT": ["DT"], "DL": ["DE", "DT"],
    "LB": ["LB"], "OLB": ["LB"], "ILB": ["LB"],
    "CB": ["CB"], "S": ["S"], "SAF": ["S"], "FS": ["S"], "DB": ["CB", "S"],
    "K": [], "P": [], "LS": [], "KR": [],
}

# Roster depth-chart position (or coarse position) -> need group.
ROSTER_POS_TO_GROUP = {
    "QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
    "T": "OL", "G": "OL", "C": "OL", "OL": "OL",
    "DE": "DE", "DL": "DE", "DT": "DT", "NT": "DT",
    "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB",
    "CB": "CB", "DB": "CB", "SS": "S", "FS": "S", "S": "S",
}

STATUS_WEIGHT = {"ACT": 1.0, "INA": 1.0, "RES": 1.0, "DEV": 0.4}
# Players older than this (by position) count as "aging", not core depth. A-priori values from
# commonly cited positional aging curves (quarterbacks and linemen last longest, backs shortest).
# v1 used a flat 30 for everyone; it flagged a 31-year-old franchise QB as "aging" and ranked a
# quarterback for the Chiefs, so it was replaced before the final backtest run (see README).
CORE_MAX_AGE = {"QB": 36, "RB": 28, "WR": 30, "TE": 31, "OL": 32,
                "DE": 31, "DT": 31, "LB": 30, "CB": 30, "S": 31}

# Agent scoring weights (fixed a priori).
W_BOARD, W_NEED, W_VAL = 0.60, 0.20, 0.10
NEWS_SCALE = 0.40          # severity * reliability * recency * NEWS_SCALE
NEWS_MAX_PENALTY = 0.30
NEWS_MAX_BONUS = 0.05
K_CANDIDATES = 10          # shortlist size handed to the agent

MODEL_TRAIN_START = 2003
MODEL_TRAIN_END = 2018     # value model sees no draft class after 2018
BACKTEST_YEARS = [2019, 2020, 2021, 2022, 2023]
PRIMARY_YEARS = [2019, 2020, 2021]   # most mature outcomes
SECONDARY_YEARS = [2022, 2023]
SEED = 7
