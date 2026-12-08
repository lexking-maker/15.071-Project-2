"""Re-download the nflverse files this repo uses into data/raw (public, no key needed)."""
import urllib.request

from .config import RAW

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
FILES = ["draft_picks/draft_picks.csv", "combine/combine.csv"] + \
        [f"rosters/roster_{y}.csv" for y in (2019, 2020, 2021, 2022, 2023, 2026)]

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = RAW / f.split("/")[-1]
        print("fetching", f)
        urllib.request.urlretrieve(f"{BASE}/{f}", dest)
