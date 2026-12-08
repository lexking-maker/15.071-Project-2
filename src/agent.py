"""The draft agent.

Two interchangeable backends share the same tools:
  * backend="rules"      : deterministic scoring engine (runs offline; used for every result
                           reported in results/).
  * backend="anthropic"  : an LLM orchestrates the tools via tool use and writes the briefing
                           (src/llm_anthropic.py; needs ANTHROPIC_API_KEY).
"""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .config import DRAFT_POS_TO_GROUPS, K_CANDIDATES, NEWS_MAX_PENALTY, W_BOARD, W_NEED, W_VAL
from .data_prep import POS_CAT
from .tools import RookieScale, cap_check, need_for_position, news_adjustment


@dataclass
class Weights:
    board: float = W_BOARD
    need: float = W_NEED
    val: float = W_VAL


def _board_score(rank, k):
    return 1.0 - (rank - 1) / max(1, k - 1)


BLOCK_PENALTY = 1.0


def score_candidates(cands: pd.DataFrame, needs: dict, value_pred, pred_std: float,
                     news_by_id: dict, asof: date, w: Weights, k: int,
                     blocked_groups=()) -> pd.DataFrame:
    """cands: anonymised-or-live frame with cand_id, pos, board_rank.

    blocked_groups: need groups the staff will not draft at (e.g. {"QB"} when a franchise
    quarterback is under contract); candidates there are pushed to the bottom and flagged.
    Returns the frame with component columns and a final score, sorted best-first."""
    out = cands.copy().reset_index(drop=True)
    out["board_score"] = [_board_score(r, k) for r in out["board_rank"]]
    out["need"] = [need_for_position(p, needs) for p in out["pos"]]
    vp = np.asarray(value_pred, dtype=float)
    vc = vp - vp.mean()
    out["value_score"] = np.clip(vc / max(pred_std, 1e-9), -1, 1)
    out["news_adj"] = [news_adjustment(news_by_id.get(c, []), asof) for c in out["cand_id"]]
    blocked = set(blocked_groups)
    out["blocked"] = [bool(blocked & set(DRAFT_POS_TO_GROUPS.get(p, []))) for p in out["pos"]]
    out["score"] = (w.board * out["board_score"] + w.need * out["need"]
                    + w.val * out["value_score"] + out["news_adj"]
                    - BLOCK_PENALTY * out["blocked"].astype(float))
    return out.sort_values(["score", "board_rank"], ascending=[False, True]).reset_index(drop=True)


class DraftAgent:
    def __init__(self, model, scale: RookieScale | None = None, weights: Weights | None = None,
                 k: int = K_CANDIDATES):
        self.model = model
        self.scale = scale or RookieScale()
        self.w = weights or Weights()
        self.k = k

    def value_predictions(self, cands: pd.DataFrame) -> np.ndarray:
        """cands needs: position, age, ht_in, wt, forty, vertical, broad_jump, cone,
        shuttle, bench (NaN allowed)."""
        df = cands.copy()
        df["pos_cat"] = df["position"].map(POS_CAT).fillna("ST")
        return self.model.predict(df)

    def recommend(self, cands: pd.DataFrame, needs: dict, news_by_id: dict, pick: int,
                  cap_space: float | None, class_picks, asof: date, blocked_groups=()) -> dict:
        """Run the full tool chain and return ranked candidates plus a call trace."""
        trace = []
        vp = self.value_predictions(cands)
        trace.append({"tool": "value_estimates", "n": int(len(cands))})
        scored = score_candidates(cands, needs, vp, self.model.pred_std, news_by_id, asof,
                                  self.w, self.k, blocked_groups)
        trace.append({"tool": "score_candidates", "weights": vars(self.w)})
        cap = None
        if cap_space is not None:
            cap = cap_check(pick, cap_space, class_picks, self.scale)
            trace.append({"tool": "cap_check", **cap})
        return {"pick": pick, "ranked": scored, "cap": cap, "trace": trace}


def render_briefing(rec: dict, labels: dict, needs: dict, news_by_id: dict, top_n=5) -> str:
    """Deterministic text briefing (what the offline backend emits)."""
    r = rec["ranked"]
    lines = [f"DRAFT BRIEFING - pick #{rec['pick']}", ""]
    if rec["cap"]:
        c = rec["cap"]
        lines.append(f"Cap: slot costs ~${c['year1_cap_hit']/1e6:.2f}M in year 1 "
                     f"(4-yr ${c['four_year_total']/1e6:.1f}M). Whole class ~${c['class_year1_total']/1e6:.1f}M "
                     f"vs ${c['cap_space']/1e6:.1f}M space -> ${c['space_after_class']/1e6:.1f}M left. "
                     f"Feasible: {'yes' if c['feasible_class'] else 'NO'}.")
        lines.append("")
    top_need = sorted(needs.items(), key=lambda kv: -kv[1]["need"])[:4]
    lines.append("Highest roster needs: " + ", ".join(f"{g} ({v['need']:.2f})" for g, v in top_need))
    lines.append("")
    for i, row in r.head(top_n).iterrows():
        lab = labels[row["cand_id"]]
        items = news_by_id.get(row["cand_id"], [])
        flag = "; ".join(f"{it['category']}: {it['summary']}" for it in items) or "no flagged news"
        if bool(row.get("blocked", False)):
            flag = "BLOCKED (franchise player at this position under contract); " + flag
        lines.append(f"{i+1}. {lab} (board #{int(row['board_rank'])}) score {row['score']:.3f} "
                     f"[board {row['board_score']:.2f}, need {row['need']:.2f}, "
                     f"value {row['value_score']:+.2f}, news {row['news_adj']:+.2f}] - {flag}")
    return "\n".join(lines)
