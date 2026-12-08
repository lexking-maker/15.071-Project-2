> **Provenance:** composed by Claude in the build session from `results/live_2027_tool_outputs.json` and `data/curated/news_2027.jsonl`, using the rules in `prompts/system_prompt.md`. It shows the intended briefing format. It is **not** output from the API backend, which was not run (no key in the build environment). Regenerate with `python -m src.live_demo --backend anthropic`.

# Draft briefing: Chiefs at pick #26 (assumed), 2027 draft

**Cap first.** The #26 slot costs about $3.29M against the cap in year one (4-year value about $19.3M, published scale). A full seven-pick class is about $9.1M (estimate, conservative) against $11.69M of 2027 space (Spotrac, stored copy). That leaves about **$2.5M**, which is feasible but tight before any extension, such as Rashee Rice's. Moving up to #16 adds about $0.4M in year one and leaves about $1.9M.

**Needs.** The roster-count model finds low need everywhere (TE 0.13, DT 0.10, LB 0.10, CB 0.08, WR 0.08). That conflicts with media-reported needs at WR, OT and edge, because counting players ignores starter quality and contracts. Staff should set overrides before relying on need.

**Shortlist (board order, 1 = best available)**
1. **Xavier Gilliam, DT, Tennessee.** Top of the remaining board. Chris Jones carries a $38.1M 2027 hit at age 32, so DT is the one group with an aging flag. Rang describes a quick first step and strong penetration in a breakout season. *Caution:* one board only (he is not in Kiper's top 25), and no news was flagged, which is not the same as clean.
2. **A'Mauri Washington, DT, Oregon.** 6-3, 330. Rang notes limited stats but a strong pass-breakup record. The value model likes him (+0.31), but that model explains about 1% of outcomes out of sample, so treat it as a tiebreaker only.
3. **Boubacar Traore, DE, Notre Dame.** A polished rusher with strong career production (Rang). Need is 0.00 here, so he is a pure value pick.

**If the two DTs are gone:** Traore, then Yhonzae Pierre (DE, Alabama).

**Risk flags.** Trevor Goosby (OT, Texas) drops from board #9 to last because of a season-ending knee injury and medical history (Rang / Fox Sports, Oct 30, reliability 0.8). Kewan Lacy (RB, Ole Miss) is marked down for an injury-hampered season.

**Uncertainty.** The pick slot is assumed, the boards are two public lists merged by averaging, and the Chiefs' contract commitments will move. Draft outcomes are noisy; in our backtest of 35 picks, the engine's picks were not detectably different from the Chiefs' actual picks.
