"""Download ACS 1-Year PUMS (CA, TX) for 2014-2023 (2020 missing) via folktables."""
import sys
from pathlib import Path

from folktables import ACSDataSource

ROOT = Path(__file__).resolve().parents[1] / "data"
ROOT.mkdir(exist_ok=True)

YEARS = [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023]
STATES = ["CA", "TX"]

for year in YEARS:
    for st in STATES:
        try:
            src = ACSDataSource(survey_year=str(year), horizon="1-Year",
                                survey="person", root_dir=str(ROOT))
            df = src.get_data(states=[st], download=True)
            print(f"[ok] {year} {st}: {len(df)} rows", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {year} {st}: {type(e).__name__}: {e}", flush=True)
print("done")
