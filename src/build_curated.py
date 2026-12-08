"""Builds data/curated/rookie_scale.csv.

Picks 1-32: exact 4-year totals for the 2026 class (SI / Spotrac, see README).
Pick 33: $12,937,488 (Pro Football Network).
Picks 34-257: INTERPOLATED (not published figures): an exponential decay from pick 33
down to an assumed floor of $4.4M (about four years at the 2026 minimum salary of $885K).
Year-1 cap hit is an approximation calibrated on the 2025 #32 pick
(cap number $2.668M on a $14.675M, ~50% signing-bonus deal).
"""
import numpy as np
import pandas as pd

from .config import CUR

FIRST_ROUND = [57271500, 54675584, 53023666, 51135704, 47831802, 41931992, 37212138,
               32492288, 32256026, 30958330, 28952410, 26120482, 25412508, 24232552,
               23760590, 22344604, 21872616, 21282642, 20928640, 20810658, 20692654,
               20456656, 20220666, 19748678, 19512698, 19276668, 19040710, 18922710,
               17975848, 17474424, 17054400, 16783950]
PICK_33 = 12937488
FLOOR = 4_400_000
LAMBDA = 0.0279
MIN_SALARY = 885_000


def build() -> pd.DataFrame:
    rows = []
    for i, tot in enumerate(FIRST_ROUND, start=1):
        rows.append((i, tot, "published"))
    for p in range(33, 258):
        tot = FLOOR + (PICK_33 - FLOOR) * np.exp(-LAMBDA * (p - 33)) if p > 33 else PICK_33
        rows.append((p, float(tot), "published" if p == 33 else "interpolated"))
    df = pd.DataFrame(rows, columns=["pick", "total_4yr", "basis"])
    share = np.clip(0.5 * (df["total_4yr"] - FLOOR) / (FIRST_ROUND[-1] - FLOOR), 0, 0.5)
    share = np.where(df["pick"] <= 32, 0.5, share)
    df["y1_cap_hit"] = MIN_SALARY + share * df["total_4yr"] / 4
    df.to_csv(CUR / "rookie_scale.csv", index=False)
    return df


if __name__ == "__main__":
    out = build()
    print(out.iloc[[0, 15, 25, 31, 32, 57, 89, 121, 256]].round(0).to_string(index=False))
