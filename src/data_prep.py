"""Data loading and the anonymised candidate-pool builder."""
import numpy as np
import pandas as pd

from .config import (CHIEFS_ROSTER_CODE, RAW, ROSTER_POS_TO_GROUP, STATUS_WEIGHT)

POS_CAT = {
    "QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
    "T": "OL", "G": "OL", "C": "OL", "OL": "OL", "OT": "OL", "OG": "OL",
    "DE": "DE", "DT": "DT", "NT": "DT", "DL": "DL",
    "LB": "LB", "OLB": "LB", "ILB": "LB",
    "CB": "CB", "S": "S", "SAF": "S", "FS": "S", "DB": "DB",
    "K": "ST", "P": "ST", "LS": "ST", "KR": "ST",
}
POS_CATS = ["QB", "RB", "WR", "TE", "OL", "DE", "DT", "LB", "CB", "S", "DB", "DL", "ST"]

# The only fields an agent is allowed to see about a historical candidate.
ANON_FIELDS = ["cand_id", "pos", "age", "height_in", "weight_lb", "forty", "vertical",
               "broad_jump", "cone", "shuttle", "bench", "board_rank"]


def _ht_to_in(s):
    try:
        f, i = str(s).split("-")
        return int(f) * 12 + int(i)
    except Exception:
        return np.nan


def load_draft_table() -> pd.DataFrame:
    """Draft picks joined to combine measurables, with a class-relative outcome.

    av_norm = weighted career AV / mean weighted career AV of the same draft class.
    Players with no recorded AV never played and are scored 0.
    """
    d = pd.read_csv(RAW / "draft_picks.csv")
    c = pd.read_csv(RAW / "combine.csv").dropna(subset=["pfr_id"]).drop_duplicates("pfr_id", keep="last")
    c = c.assign(ht_in=c["ht"].map(_ht_to_in))
    keep = ["pfr_id", "ht_in", "wt", "forty", "bench", "vertical", "broad_jump", "cone", "shuttle"]
    d = d.merge(c[keep], how="left", left_on="pfr_player_id", right_on="pfr_id")
    d["pos_cat"] = d["position"].map(POS_CAT).fillna("ST")
    d["w_av0"] = d["w_av"].fillna(0.0)
    d["class_mean_av"] = d.groupby("season")["w_av0"].transform("mean")
    d["av_norm"] = d["w_av0"] / d["class_mean_av"]
    return d


def roster_group(depth_pos, pos):
    g = ROSTER_POS_TO_GROUP.get(depth_pos)
    if g is None:
        g = ROSTER_POS_TO_GROUP.get(pos)
    return g


def chiefs_roster(season: int, asof: str, drop_rookies_of_season: bool) -> pd.DataFrame:
    """Chiefs roster snapshot with age at `asof` and need group.

    For historical backtests rookies of `season` are dropped, which approximates the
    pre-draft roster (veterans plus free-agent signings). The nflverse roster file is a
    season snapshot, so a few later veteran additions can leak in; see README limitations.
    """
    r = pd.read_csv(RAW / f"roster_{season}.csv")
    r = r[r["team"] == CHIEFS_ROSTER_CODE].copy()
    r = r.sort_values("week").drop_duplicates(subset=["full_name", "birth_date"], keep="last")
    if drop_rookies_of_season:
        ey = pd.to_numeric(r["entry_year"], errors="coerce")
        ry = pd.to_numeric(r["rookie_year"], errors="coerce")
        r = r[~((ey == season) | (ry == season))]
    bd = pd.to_datetime(r["birth_date"], errors="coerce")
    r["age"] = (pd.Timestamp(asof) - bd).dt.days / 365.25
    r["group"] = [roster_group(a, b) for a, b in zip(r["depth_chart_position"], r["position"])]
    r["weight_status"] = r["status"].map(STATUS_WEIGHT).fillna(0.0)
    return r


def build_pool(draft: pd.DataFrame, season: int, pick: int) -> pd.DataFrame:
    """Everyone still on the board at `pick`, ordered by the eventual draft order.

    Draft order is used as the consensus-board proxy (the same proxy used by the
    'follow the board' baseline). It is a mild look-ahead, shared by every strategy.
    """
    pool = draft[(draft["season"] == season) & (draft["pick"] >= pick)].sort_values("pick").copy()
    pool["board_rank"] = np.arange(1, len(pool) + 1)
    return pool


def anonymise(cands: pd.DataFrame) -> pd.DataFrame:
    """Strip names, schools, draft slot and outcomes; keep measurables + board rank."""
    out = pd.DataFrame({
        "cand_id": [f"C{i:02d}" for i in range(1, len(cands) + 1)],
        "pos": cands["position"].values,
        "age": cands["age"].values,
        "height_in": cands["ht_in"].values,
        "weight_lb": cands["wt"].values,
        "forty": cands["forty"].values,
        "vertical": cands["vertical"].values,
        "broad_jump": cands["broad_jump"].values,
        "cone": cands["cone"].values,
        "shuttle": cands["shuttle"].values,
        "bench": cands["bench"].values,
        "board_rank": cands["board_rank"].values,
    })
    assert list(out.columns) == ANON_FIELDS
    return out
