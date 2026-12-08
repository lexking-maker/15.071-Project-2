"""Historical backtest on every Chiefs pick from 2019-2023 (35 picks).

Design (read this before interpreting the numbers):
  * At each Chiefs slot the pool is everyone still available (drafted at or after the slot).
    The agent sees only the first K of them, anonymised (no names/schools/slot/outcomes).
  * The consensus board is proxied by the realised draft order. That makes board #1 the
    player the Chiefs actually took, so the benchmark is the Chiefs' own pick and the test is
    "does the agent's second opinion improve on it?". Ranks 2..K are a look-ahead (realised
    order after the slot); the same look-ahead is available to every strategy.
  * Outcome = av_norm: weighted career AV / mean AV of the same draft class (1.0 = average
    draftee of that class). Players with no AV count as 0. Each pick is evaluated
    independently (no sequential re-simulation of the draft).
  * Weights are fixed a priori in config.py; the sensitivity grid is reported, not selected on.
  * Historical news/injury text is not available, so the news tool is exercised by the
    behaviour tests and the live demo, not by this backtest.
"""
import json
from datetime import date

import numpy as np
import pandas as pd

from .agent import Weights, score_candidates
from .config import (BACKTEST_YEARS, CHIEFS_DRAFT_CODE, K_CANDIDATES, PRIMARY_YEARS, RES,
                     SECONDARY_YEARS, SEED, W_BOARD, W_NEED, W_VAL)
from .data_prep import anonymise, build_pool, chiefs_roster, load_draft_table
from .prospect_model import fit, validate
from .tools import roster_needs


def prepare():
    draft = load_draft_table()
    model = fit()
    needs = {y: roster_needs(chiefs_roster(y, f"{y}-04-25", drop_rookies_of_season=True))
             for y in BACKTEST_YEARS}
    picks = draft[(draft["team"] == CHIEFS_DRAFT_CODE) & (draft["season"].isin(BACKTEST_YEARS))]
    return draft, model, needs, picks.sort_values(["season", "pick"])


def agent_choice(cands: pd.DataFrame, needs: dict, model, w: Weights, k: int, season: int) -> int:
    anon = anonymise(cands)
    scored = score_candidates(anon, needs, model.predict(cands), model.pred_std, {},
                              date(season, 4, 25), w, k)
    return int(scored.iloc[0]["cand_id"][1:]) - 1


def evaluate(draft, model, needs, picks, w: Weights, k: int) -> pd.DataFrame:
    rows = []
    for _, pk in picks.iterrows():
        pool = build_pool(draft, int(pk["season"]), int(pk["pick"]))
        cands = pool.head(k).reset_index(drop=True)
        idx_agent = agent_choice(cands, needs[int(pk["season"])], model, w, k, int(pk["season"]))
        idx_need = agent_choice(cands, needs[int(pk["season"])], model, Weights(w.board, w.need, 0.0), k, int(pk["season"]))
        idx_val = agent_choice(cands, needs[int(pk["season"])], model, Weights(w.board, 0.0, w.val), k, int(pk["season"]))
        av = cands["av_norm"].values
        def at(i, col):
            return cands.iloc[i][col]
        rows.append({
            "season": int(pk["season"]), "slot": int(pk["pick"]),
            "chiefs_pick": at(0, "pfr_player_name"), "chiefs_pos": at(0, "position"),
            "agent_pick": at(idx_agent, "pfr_player_name"), "agent_pos": at(idx_agent, "position"),
            "agent_board_rank": int(idx_agent + 1),
            "av_actual": av[0], "av_agent": av[idx_agent],
            "av_need_only": av[idx_need], "av_value_only": av[idx_val],
            "av_random": float(av.mean()), "av_oracle": float(av.max()),
            "wav_actual": at(0, "w_av0"), "wav_agent": at(idx_agent, "w_av0"),
            "agent_deviates": bool(idx_agent != 0),
            "need_only_deviates": bool(idx_need != 0), "value_only_deviates": bool(idx_val != 0),
        })
    return pd.DataFrame(rows)


def boot_ci(x, B=10000, seed=SEED):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(df: pd.DataFrame) -> dict:
    out = {"n_picks": int(len(df))}
    for key, col in [("chiefs_actual", "av_actual"), ("agent", "av_agent"),
                     ("agent_need_only", "av_need_only"), ("agent_value_only", "av_value_only"),
                     ("random_top_k", "av_random"), ("oracle_top_k", "av_oracle")]:
        out[key] = {"mean_av_norm": float(df[col].mean()),
                    "share_at_or_above_class_avg": float((df[col] >= 1.0).mean())}
    d = (df["av_agent"] - df["av_actual"]).values
    lo, hi = boot_ci(d)
    out["agent_minus_actual"] = {
        "mean_diff": float(d.mean()), "ci95": [lo, hi],
        "wins": int((d > 1e-9).sum()), "ties": int((np.abs(d) <= 1e-9).sum()),
        "losses": int((d < -1e-9).sum()),
        "deviations": int(df["agent_deviates"].sum()),
    }
    dev = df[df["agent_deviates"]]
    out["agent_minus_actual"]["mean_diff_on_deviations"] = (
        float((dev["av_agent"] - dev["av_actual"]).mean()) if len(dev) else None)
    return out


def sensitivity(draft, model, needs, picks) -> pd.DataFrame:
    rows = []
    for wn in [0.0, 0.1, 0.2, 0.3, 0.4]:
        for wv in [0.0, 0.1, 0.2]:
            df = evaluate(draft, model, needs, picks, Weights(W_BOARD, wn, wv), K_CANDIDATES)
            d = df["av_agent"] - df["av_actual"]
            rows.append({"w_need": wn, "w_val": wv, "mean_diff_vs_actual": d.mean(),
                         "deviations": int(df["agent_deviates"].sum()),
                         "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum())})
    for k in [5, 10, 15]:
        df = evaluate(draft, model, needs, picks, Weights(), k)
        d = df["av_agent"] - df["av_actual"]
        rows.append({"w_need": W_NEED, "w_val": W_VAL, "k": k, "mean_diff_vs_actual": d.mean(),
                     "deviations": int(df["agent_deviates"].sum()),
                     "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum())})
    return pd.DataFrame(rows)


def main():
    draft, model, needs, picks = prepare()
    val = validate()
    df = evaluate(draft, model, needs, picks, Weights(), K_CANDIDATES)
    df.to_csv(RES / "backtest_picks.csv", index=False)
    summary = {
        "settings": {"k": K_CANDIDATES, "weights": vars(Weights()), "years": BACKTEST_YEARS,
                     "bootstrap_resamples": 10000, "seed": SEED},
        "value_model_validation": val,
        "all": summarise(df),
        "primary_2019_2021": summarise(df[df["season"].isin(PRIMARY_YEARS)]),
        "secondary_2022_2023": summarise(df[df["season"].isin(SECONDARY_YEARS)]),
        "needs_by_year": {str(y): {g: v["need"] for g, v in n.items()} for y, n in needs.items()},
    }
    (RES / "backtest_summary.json").write_text(json.dumps(summary, indent=2))
    sens = sensitivity(draft, model, needs, picks)
    sens.to_csv(RES / "backtest_sensitivity.csv", index=False)
    print(json.dumps({k: summary[k] for k in ["all", "primary_2019_2021", "secondary_2022_2023"]}, indent=2))
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
