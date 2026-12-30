"""E8b: COVID window rerun with N=1000/quarter calibration mass.

E8 at N=300 abstains at k=1 by a finite-sample hair (top-1% survival 35/36,
CP UB 12.6% > 10%). A lender calibrates on far more than 300 issuances per
quarter; this rerun asks whether the mild-regime window becomes certifiable
with realistic calibration mass, contrasting the GFC window where the margin
signal itself is dead (top-1% survival 71% at k=1 -- no N rescues that).
"""
import json, time
from common import RESULTS
import expiry.freddie as fr
import e8_freddie as e8

e8.PARTS = RESULTS / "e8_covid_n1000_parts"
avail = sorted(fr.available_quarters())
qs = [q for q in avail if 2019 * 4 <= q <= 2022 * 4 + 3]
out = {"experiment": "e8_covid_n1000", "alpha": e8.ALPHA,
       "n_per_q": 1000, "windows": {}}
t0 = time.time()
e8.run_window("covid", qs, 1000, out)
out["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "e8_covid_n1000.json").write_text(json.dumps(out, indent=2))
print("E8b done ->", "e8_covid_n1000.json")
