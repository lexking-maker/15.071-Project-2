"""Live 2027 case: the Chiefs' real roster/cap/news context and two public 2027 big boards.

    python -m src.live_demo                      # offline rules engine, writes results/live_2027_*
    python -m src.live_demo --backend anthropic  # LLM orchestrates the same tools (needs a key)
"""
import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from .agent import DraftAgent, render_briefing
from .config import CUR, K_CANDIDATES, RES
from .data_prep import chiefs_roster
from .prospect_model import fit
from .tools import RookieScale, load_news, news_for, roster_needs

ASOF = date(2026, 12, 8)


def _ht(s):
    try:
        f, i = str(s).split("-")
        return int(f) * 12 + int(i)
    except Exception:
        return np.nan


def load_prospects() -> pd.DataFrame:
    """Merge the two boards into one consensus order.

    Missing ranks are imputed (Kiper lists only a top 25, Rang a top 50): a player absent
    from a board is assigned 30 (Kiper) or 55 (Rang). Consensus = mean of the two."""
    df = pd.read_csv(CUR / "prospects_2027.csv")
    df["consensus"] = (df["rang_rank"].fillna(55) + df["kiper_rank"].fillna(30)) / 2
    df = df.sort_values(["consensus", "rang_rank"]).reset_index(drop=True)
    df["consensus_rank"] = np.arange(1, len(df) + 1)
    df["ht_in"] = df["height"].map(_ht)
    return df


def build_context(pick=None, cap_space=None, k=K_CANDIDATES, news_items=None, roster=None,
                  expiring=None, model=None, scale=None, need_overrides=None) -> dict:
    cj = json.load(open(CUR / "chiefs_context_2027.json"))
    pick = int(pick or cj["assumed_pick_slot"])
    cap_space = float(cap_space if cap_space is not None else cj["cap"]["chiefs_cap_space_2027"])
    class_picks = [pick] + [p for p in cj["assumed_class_picks"] if p != cj["assumed_pick_slot"]]
    # keep later-round slots consistent with the chosen first-round slot
    offset = pick - cj["assumed_pick_slot"]
    class_picks = [pick] + [p + offset for p in cj["assumed_class_picks"][1:]]
    expiring = list(expiring if expiring is not None else cj["expiring_or_unreliable_vets"].keys())
    roster = roster if roster is not None else chiefs_roster(2026, "2027-04-25", drop_rookies_of_season=False)
    needs = roster_needs(roster, expiring=expiring, overrides=need_overrides)
    pros = load_prospects()
    pool = pros[pros["consensus_rank"] >= pick].head(k).reset_index(drop=True)
    news_items = news_items if news_items is not None else load_news()
    cands = pd.DataFrame({
        "cand_id": [f"P{i:02d}" for i in range(1, len(pool) + 1)],
        "name": pool["name"], "pos": pool["position"], "position": pool["position"],
        "school": pool["school"], "age": np.nan, "ht_in": pool["ht_in"], "wt": pool["weight"],
        "forty": np.nan, "vertical": np.nan, "broad_jump": np.nan, "cone": np.nan,
        "shuttle": np.nan, "bench": np.nan,
        "board_rank": np.arange(1, len(pool) + 1), "consensus_rank": pool["consensus_rank"],
    })
    labels = {r.cand_id: f"{r.name} ({r.pos}, {r.school})" for r in cands.itertuples()}
    news_by_id = {r.cand_id: news_for(r.name, news_items) for r in cands.itertuples()}
    model = model or fit()
    return {"pick": pick, "cap_space": cap_space, "class_picks": class_picks, "asof": ASOF,
            "cands": cands, "labels": labels, "needs": needs, "news_by_id": news_by_id,
            "roster": roster, "expiring": expiring, "model": model,
            "blocked_groups": list(cj.get("blocked_groups", [])),
            "agent": DraftAgent(model, scale or RookieScale(), k=k), "context_json": cj}


def run_rules(ctx: dict) -> dict:
    rec = ctx["agent"].recommend(ctx["cands"], ctx["needs"], ctx["news_by_id"], ctx["pick"],
                                 ctx["cap_space"], ctx["class_picks"], ctx["asof"],
                                 ctx["blocked_groups"])
    rec["briefing"] = render_briefing(rec, ctx["labels"], ctx["needs"], ctx["news_by_id"])
    return rec


def _rows(rec, ctx):
    r = rec["ranked"].copy()
    r["label"] = r["cand_id"].map(ctx["labels"])
    r["consensus_rank"] = r["cand_id"].map(dict(zip(ctx["cands"]["cand_id"], ctx["cands"]["consensus_rank"])))
    keep = ["label", "pos", "consensus_rank", "board_rank", "board_score", "need",
            "value_score", "news_adj", "score"]
    return r[keep].round(4).to_dict(orient="records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", type=int, default=None)
    ap.add_argument("--cap-space", type=float, default=None)
    ap.add_argument("--backend", choices=["rules", "anthropic"], default="rules")
    a = ap.parse_args()
    model = fit()
    ctx = build_context(a.pick, a.cap_space, model=model)
    if a.backend == "anthropic":
        from .llm_anthropic import run_llm_agent
        out = run_llm_agent(ctx)
        (RES / "live_2027_briefing_llm.md").write_text(out["text"])
        print(out["text"])
        return
    rec = run_rules(ctx)
    print(rec["briefing"])
    base = {"pick": ctx["pick"], "cap_space": ctx["cap_space"], "class_picks": ctx["class_picks"],
            "needs": ctx["needs"], "ranked_top10": _rows(rec, ctx), "cap": rec["cap"],
            "trace": rec["trace"]}
    # pick-slot sensitivity: the shortlist and winner at other plausible slots
    sens = {}
    for p in [16, 20, 26, 30]:
        c2 = build_context(p, a.cap_space, model=model, roster=ctx["roster"])
        r2 = run_rules(c2)
        sens[str(p)] = {"top3": [c2["labels"][i] for i in r2["ranked"]["cand_id"].head(3)],
                        "cap": r2["cap"]}
    base["pick_sensitivity"] = sens
    (RES / "live_2027_tool_outputs.json").write_text(json.dumps(base, indent=2, default=str))
    (RES / "live_2027_briefing_rules.md").write_text(rec["briefing"])


if __name__ == "__main__":
    main()
