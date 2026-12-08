# Chiefs Draft War Room Agent

15.071 Project 2 (Generative / agentic AI). A decision-support agent for the Kansas City Chiefs' GM and personnel staff. The decision is "we're on the clock at pick N: who do we take, can we afford it, and what's the risk?"

**Audience for this README:** a data scientist / ML engineer at the club. **Status: research prototype.** Read "What was and was not run" before relying on any result.

## What it does
The agent calls five tools and returns a ranked shortlist with a cap check, flagged risks and sources:

| Tool | What it does | Where |
|---|---|---|
| `roster_needs` | Positional need (0-1) from roster depth, age and expiring contracts; staff can override | `src/tools.py` |
| board | Shortlist still available at the pick (consensus of two public 2027 boards) | `src/live_demo.py` |
| `value_estimates` | Gradient-boosted estimate of career value beyond draft slot from position + measurables | `src/prospect_model.py` |
| `news` | Structured injury / medical / performance / positive items with source, reliability, recency | `data/curated/news_2027.jsonl` |
| `cap_check` | Rookie slot cost, whole-class cost and remaining 2027 cap space | `src/tools.py` |

Score = 0.60 × board position + 0.20 × need + 0.10 × value estimate + news adjustment (capped), with a gate that stops it drafting a quarterback while a franchise QB is under contract. Weights are fixed a priori in `src/config.py`.

Two backends share the same tools:
* **`rules`** (default): deterministic, offline. Every number in `results/` comes from this backend.
* **`anthropic`**: an LLM orchestrates the tools via tool use and writes the briefing (`src/llm_anthropic.py`, system prompt in `prompts/system_prompt.md`). The harness forces a `cap_check` call before it will accept a final answer.

## Setup and usage
```bash
pip install -r requirements.txt          # pandas, numpy, scikit-learn, matplotlib
./run_all.sh                             # rebuilds every result, test and figure (~30 s, no key)
python -m src.live_demo --pick 26        # live 2027 briefing (offline engine)
pip install anthropic && export ANTHROPIC_API_KEY=...
python -m src.live_demo --backend anthropic   # LLM-written briefing from the same tools
python -m src.fetch_data                 # optional: re-download the nflverse files in data/raw
```
Layout: `src/` code, `data/raw` nflverse draft/combine/roster files, `data/curated` hand-built inputs (cap, boards, news), `results/` outputs, `tests/` loop test, `prompts/`.

## Results
**Backtest** (`results/backtest_summary.json`): all 35 Chiefs picks, 2019-2023. At each slot the agent sees the next 10 available players, anonymised (position, age, measurables, board rank only). Outcome = career weighted AV relative to the draft class (1.0 = class average).

| Strategy | Mean outcome |
|---|---|
| Random pick from the 10-player window | 0.99 |
| Chiefs' actual pick | 1.26 |
| **Agent** | **1.32** |
| Best possible (hindsight) | 2.55 |

Agent minus Chiefs' actual: **+0.06, 95% bootstrap interval [-0.17, +0.30]**; better on 5 picks, same on 24, worse on 6 (it disagreed on 11). Mature classes 2019-21: +0.07 [-0.17, +0.34]; immature classes 2022-23: +0.04 [-0.34, +0.44]. **This is not a detectable improvement.** The honest reading: the agent's second opinion did no harm in this sample, and 35 picks cannot show more than that. The Chiefs' own picks beat a random pick from the same window (1.26 vs 0.99). `results/fig_deviations.png` lists all 11 disagreements, including the three costliest (Chenal, Karlaftis, Sneed) and the three biggest gains (To'oTo'o over Thompson, Allen over Thornhill, Bonitto over Cook).

**Value model** (`results/value_model_validation.json`): trained 2003-2014, tested out-of-sample on 2015-2018: R² 1.0% against a zero-residual baseline, correlation 0.15. It is a weak signal and is weighted accordingly.

**Behaviour tests** (`results/behavior_tests.md`): 7 of 7 pass (cap arithmetic, news severity/reliability/recency ordering, need response, anonymisation, determinism, instruction text in news, franchise-QB gate).

**Live 2027 case** (`results/live_2027_*`): Chiefs 9-3. At an assumed pick #26 the slot costs about $3.29M in year one (4-year $19.3M); an assumed 7-pick class costs about $9.1M against $11.69M of 2027 space, leaving about $2.5M. Top of the shortlist: Xavier Gilliam (DT, Tennessee), A'Mauri Washington (DT, Oregon), Boubacar Traore (DE, Notre Dame). Trevor Goosby (OT, Texas) falls from board #9 to last on a season-ending knee injury and medical history.

## What was and was not run
* **The LLM backend was not run against the live API.** The build environment had no API key. Its loop is tested with a scripted fake client (`tests/test_llm_loop_mock.py`: tool dispatch, result ids, forced cap check, unknown-tool handling). Model quality, repeat-run variance and prompt-injection resistance of the LLM layer are untested.
* No plain-LLM baseline was run for the same reason. `src/backtest.py` is structured so one can be added.
* `results/live_2027_briefing_llm_sample.md` was composed by Claude in the build session from the tool outputs, to show the intended format. It is not API output.

## Limitations you should know
1. **No pre-draft board exists in public data**, so the backtest proxies the consensus board with the realised draft order. That makes board #1 the Chiefs' actual pick (the benchmark), and ranks 2-10 are a look-ahead. The question tested is "does a second opinion beat the Chiefs' own pick?", not "does the agent beat the market".
2. **Small, noisy sample** (35 picks). It is also fragile. The first version of the need model (flat age cutoff of 30) gave +0.002 [-0.25, +0.26], 5 better / 23 same / 7 worse. I changed it to position-specific cutoffs because the live case ranked a quarterback for a team with a 31-year-old franchise QB, not because of backtest results, yet the point estimate still moved. Both versions are statistically indistinguishable from zero.
3. **Need model is crude.** It counts depth and age; it ignores starter quality, contracts and scheme. For the 2026 roster it reports low need everywhere (max 0.13), while media-reported needs (WR, OT, EDGE) differ. Use the `need_overrides` input. Rosters come from season snapshots, so a few later signings can leak into historical needs.
4. **Cap inputs are partly assumed.** Cap space is from a stored Spotrac copy and will change with extensions and cuts. Slots 1-33 of the rookie scale are published figures; slots 34-257 are interpolated. The class-cost check ignores the top-51 rule (conservative). The pick slot (#26) and the seven-pick class are assumptions; Spotrac still shows stale placeholders (R1 #16).
5. **News is thin.** Thirteen structured items, paraphrased from two public boards. "No flagged news" does not mean clean. No pre-draft news exists for the historical backtest, so the news tool is tested by the behaviour tests and live demo only. NFL in-season injury reports were not used.
6. **2027 prospects have no combine data yet** (it happens in February), so the value model leans on position and size only.
7. Each backtest pick is evaluated independently; the draft is not re-simulated sequentially.

## Data and sources
nflverse draft picks, combine and rosters (github.com/nflverse/nflverse-data). Cap: [Spotrac Chiefs 2027](https://www.spotrac.com/nfl/kansas-city-chiefs/overview/_/year/2027). Rookie scale: SI and Pro Football Network (2026 class). 2027 boards: [Fox Sports / Rob Rang, Oct 30 2026](https://www.foxnews.com/sports/2027-nfl-draft-big-board-6-qbs-rank-among-top-50-overall-prospects.print) and [ESPN / Mel Kiper via SportsGrid, Nov 18 2026](https://www.sportsgrid.com/ncaaf/article/espns-mel-kiper-ranks-the-top-25-nfl-draft-prospects-2027-big-board-2). Team context: NFL.com, CBS, FantasyPros, SI (URLs in `data/curated/chiefs_context_2027.json`). Boards are merged by averaging ranks; a player missing from a board is imputed at 30 (Kiper's top 25) or 55 (Rang's top 50).

## Adoption path (summary)
Use as a second-opinion brief in draft prep, not as the decision maker: scouts own the board, staff override needs, and the cap number comes from the club's own system. Next steps: replace the proxy board with the club's own board, load real contracts, run the LLM backend with repeat-run variance tests, and log every recommendation against the eventual outcome.
