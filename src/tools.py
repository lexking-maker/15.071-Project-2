"""The agent's tools. Every tool is a plain, deterministic, JSON-friendly function so the
same implementations back both the offline engine and the LLM (tool-use) backend."""
import json
from datetime import date

import numpy as np
import pandas as pd

from .config import (CORE_MAX_AGE, CUR, DRAFT_POS_TO_GROUPS, GROUPS, NEWS_MAX_BONUS,
                     NEWS_MAX_PENALTY, NEWS_SCALE, TARGET_DEPTH)


# ---------------------------------------------------------------- roster / need
def roster_needs(roster: pd.DataFrame, expiring=(), overrides=None) -> dict:
    """Positional need in [0, 1] for each group, plus the evidence behind it.

    need = 0.8 * depth shortfall + 0.2 * aging share, where depth counts players aged
    <= the position's CORE_MAX_AGE who are not flagged as expiring/unreliable. Players are
    weighted by roster status (practice-squad players count 0.4). `overrides` lets the
    scouting staff set a group's need directly (e.g. {"OL": 0.6}); it replaces the computed
    value and is labelled as an override.
    """
    expiring = set(expiring)
    overrides = overrides or {}
    out = {}
    for g in GROUPS:
        sub = roster[roster["group"] == g]
        t = TARGET_DEPTH[g]
        is_exp = sub["full_name"].isin(expiring)
        cut = CORE_MAX_AGE[g]
        core = sub[(sub["age"] <= cut) & (~is_exp)]
        aging = sub[((sub["age"] > cut) | is_exp) & (sub["weight_status"] >= 1.0)]
        core_w = float(core["weight_status"].sum())
        shortfall = float(np.clip((t - core_w) / t, 0, 1))
        aging_share = float(min(1.0, len(aging) / max(1.0, t / 2)))
        need = round(0.8 * shortfall + 0.2 * aging_share, 4)
        src = "computed"
        if g in overrides:
            need, src = float(overrides[g]), "override"
        out[g] = {"need": need, "target_depth": t, "core_depth": round(core_w, 2),
                  "aging_or_expiring": int(len(aging)), "source": src}
    return out


def need_for_position(pos: str, needs: dict) -> float:
    groups = DRAFT_POS_TO_GROUPS.get(pos, [])
    if not groups:
        return 0.0
    return float(np.mean([needs[g]["need"] for g in groups]))


# ---------------------------------------------------------------- cap
class RookieScale:
    def __init__(self, path=None):
        self.df = pd.read_csv(path or CUR / "rookie_scale.csv").set_index("pick")

    def total(self, pick: int) -> float:
        return float(self.df.loc[int(pick), "total_4yr"])

    def y1(self, pick: int) -> float:
        return float(self.df.loc[int(pick), "y1_cap_hit"])

    def basis(self, pick: int) -> str:
        return str(self.df.loc[int(pick), "basis"])


def cap_check(pick: int, cap_space: float, class_picks, scale: RookieScale) -> dict:
    """Is this slot affordable, and what is left after signing the whole class?

    Simplification: counts every rookie's full year-1 cap hit against free space (the
    real top-51 rule makes the true incremental cost lower), so it is conservative.
    """
    picks = sorted(set(list(class_picks) + [pick]) if pick not in class_picks else class_picks)
    class_y1 = float(sum(scale.y1(p) for p in picks))
    y1 = scale.y1(pick)
    return {
        "pick": int(pick), "four_year_total": round(scale.total(pick)),
        "year1_cap_hit": round(y1), "cost_basis": scale.basis(pick),
        "class_year1_total": round(class_y1), "cap_space": round(cap_space),
        "feasible_pick": bool(y1 <= cap_space),
        "feasible_class": bool(class_y1 <= cap_space),
        "space_after_class": round(cap_space - class_y1),
    }


# ---------------------------------------------------------------- news
def load_news(path=None):
    p = path or CUR / "news_2027.jsonl"
    items = []
    for line in open(p):
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def news_for(prospect: str, items) -> list:
    return [i for i in items if i["prospect"] == prospect]


def news_adjustment(items, asof: date) -> float:
    """Negative = penalty. severity * reliability * recency * NEWS_SCALE, capped.

    Items are structured (category, severity, reliability); free text is never executed,
    so text inside a news item cannot change the score (see behavior test T6).
    """
    pen = bonus = 0.0
    for it in items:
        age_days = max(0, (asof - date.fromisoformat(it["date"])).days)
        recency = 0.5 ** (age_days / 90.0)
        v = float(it["severity"]) * float(it["reliability"]) * recency * NEWS_SCALE
        if v >= 0:
            pen += v
        else:
            bonus += -v
    return -min(NEWS_MAX_PENALTY, pen) + min(NEWS_MAX_BONUS, bonus)
