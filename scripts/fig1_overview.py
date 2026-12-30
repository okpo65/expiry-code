"""Figure 1 (overview) fully code-generated from experiment data.

Panel (a): a REAL denied applicant's recourse score trajectory across the
deployed model sequence (baseline regime), crossing the moving cutoff during
the execution window.
Panel (b): measured survival curves per generator (E1 records).
Panel (c): per-quarter certified coverage (k=1) — holds through the real 2016
shock on the base stream (e1ext + RCPS q), collapses under the engineered
cutoff switch (u1 records + pre-break q), with the monitor alarm marked.

Output: figures/fig1_overview.pdf  (spans both columns, ~7in wide)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, cached_sequence  # noqa: E402
from expiry.harness import make_ctx, sample_rejected  # noqa: E402
from expiry.generators import generate  # noqa: E402
from expiry.lc import lc_spec, load_stream, qlabel  # noqa: E402
from expiry.retrain import Regime, score  # noqa: E402

FIGS = Path(__file__).resolve().parents[1] / "figures"
FIGS.mkdir(exist_ok=True)
SEED = 42
J = 2014 * 4 + 3          # issuance 2014Q4
KS = list(range(0, 9))
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))

plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.labelsize": 7,
    "legend.fontsize": 6.2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3,
    "legend.frameon": False, "pdf.fonttype": 42,
})
C = {"tweak": "#D55E00", "nice": "#E69F00", "roar": "#009E73",
     "dice": "#0072B2"}
LBL = {"tweak": "Min-cost (tweak)", "nice": "NICE", "roar": "ROAR",
       "dice": "DiCE"}

# ---- panel (a): real trajectory ---------------------------------------------
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

X0 = sample_rejected(stream, models, J, n=60, seed=SEED)
ctx = make_ctx(stream, models, J, spec, seed=SEED)
xp = generate("tweak", models[J].model, models[J].tau, X0, ctx)
okrow = xp.notna().all(axis=1)
Xok = xp[okrow]

# score paths under m_{J}..m_{J+8} and the deployed cutoffs
paths, taus = [], []
for k in KS:
    m = models[J + k]
    paths.append(score(m.model, Xok))
    taus.append(m.tau)
paths = np.vstack(paths)          # (9, n)
taus = np.array(taus)

# pick an illustrative point: valid at issue, dies at k in [3, 6], stays dead
valid = paths >= taus[:, None]
cand = []
for i in range(paths.shape[1]):
    v = valid[:, i]
    death = np.argmin(v) if (~v).any() else None
    if death is not None and 3 <= death <= 6 and v[:death].all():
        cand.append((abs(paths[0, i] - taus[0] - 0.04), i, death))
cand.sort()
_, idx, death = cand[0]
traj = paths[:, idx]

fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 1.78),
                              width_ratios=[1.05, 0.9, 1.05])

a.step(KS, traj, where="post", color="#0072B2", lw=1.4)
a.step(KS, taus, where="post", color="black", ls="--", lw=0.9)
a.annotate("score of $x'$ under $m_{j+k}$", (4.7, traj[4]),
           textcoords="offset points", xytext=(0, -9), color="#0072B2",
           ha="center", fontsize=6.3)
a.annotate(r"deployed cutoff $\tau_{j+k}$", (4.6, taus[4]),
           textcoords="offset points", xytext=(0, -13), color="black",
           ha="center", fontsize=6.3)
a.scatter([0], [traj[0]], color="#0072B2", zorder=4)
a.annotate(r"issued, margin $\mu$", (0, traj[0]),
           textcoords="offset points", xytext=(4, 7), color="#0072B2")
a.scatter([death], [traj[death]], color="#B22222", zorder=4)
a.annotate("invalid", (death, traj[death]), textcoords="offset points",
           xytext=(5, -9), color="#B22222")
a.axvspan(0, 4, color="#009E73", alpha=0.10, lw=0)
a.annotate("applicant executes recourse\n(6--12 months)".replace("--", "–"),
           (2.0, min(traj.min(), taus.min()) + 0.002), ha="center",
           color="#00694d", fontsize=6)
a.set_xlabel("quarters since issuance $k$ (model $m_{j+k}$)")
a.set_ylabel("model score")
a.set_xlim(-0.1, 8.1)
a.grid(alpha=0.25, lw=0.4)
a.set_title(f"(a) A real recourse expires (issued {qlabel(J)})",
            fontsize=7, loc="left")

# ---- panel (b): survival curves ---------------------------------------------
rec = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
ok = rec[rec["ok"]]
for g in ("dice", "roar", "nice", "tweak"):
    gg = ok[ok["generator"] == g]
    s = [1.0] + [gg[f"Vreg_{k}"].mean() for k in range(1, 9)]
    b.plot(range(9), s, marker="o", color=C[g], label=LBL[g])
b.set_xlabel("quarters since issuance $k$")
b.set_ylabel("survival $S(k)$")
b.set_ylim(0.0, 1.02)
b.set_xlim(-0.15, 8.15)
b.grid(alpha=0.25, lw=0.4)
b.legend(ncol=2, loc="lower left", columnspacing=1.0, handlelength=1.6)
b.set_title("(b) Measured survival of recourse validity", fontsize=7,
            loc="left")

# ---- panel (c): certified coverage through shock vs engineered break --------
import json  # noqa: E402
e3b = json.loads((RESULTS / "e3b_lc.json").read_text())
q_base = float(e3b["methods"]["survival_rcps"]["1"]["q"])       # 0.0468
u1js = json.loads((RESULTS / "u1_break_lc.json").read_text())
q_brk = float(u1js["q_prebreak"]["1"])              
SWITCH = 2016 * 4 + 2

ext = pd.read_parquet(RESULTS / "e1ext_lc_records.parquet")
ext = ext[ext["ok"] & (ext["j"] >= 2015 * 4 + 2)]
base_ser = {int(j): float(g.loc[g["margin"] >= q_base, "Vreg_1"].mean())
            for j, g in ext.groupby("j")}

u1 = pd.read_parquet(RESULTS / "u1_break_records.parquet")
brk_ser = {int(j): float(g.loc[g["margin"] >= q_brk, "VswapB_1"].mean())
           for j, g in u1.groupby("j")}

js = sorted(base_ser)
x = np.arange(len(js))
c.axhline(0.9, color="gray", ls=":", lw=0.8)
c.annotate("target $1-\\alpha$", (0.1, 0.877), color="gray", fontsize=6)
c.axvspan(js.index(2016 * 4 + 1) + 0.5, len(js) - 0.5, color="gray",
          alpha=0.10, lw=0)
c.annotate("2016 governance shock", (js.index(2016 * 4 + 2) + 2.3, 0.575),
           color="#555555", fontsize=6, ha="center")
c.plot(x, [base_ser[j] for j in js], marker="o", color="#0072B2")
c.annotate("deployed pipeline\n(real shock)", (len(js) - 3.1, 1.0),
           color="#0072B2", fontsize=6, ha="center", va="bottom")
xb = [i for i, j in enumerate(js) if j in brk_ser]
c.plot(xb, [brk_ser[js[i]] for i in xb], marker="s", ms=2.6, color="#B22222")
c.annotate("engineered\ncutoff switch", (len(js) - 1.4, 0.72),
           color="#B22222", fontsize=6, ha="center", va="bottom")
ia = js.index(SWITCH - 1)   # first alarmed cohort (k=1, delay 0)
c.scatter([ia], [brk_ser[js[ia]]], marker="v", s=26, color="black", zorder=5)
c.annotate("monitor alarms", (ia, brk_ser[js[ia]]),
           textcoords="offset points", xytext=(-30, -14), ha="center",
           fontsize=6, color="black",
           arrowprops=dict(arrowstyle="-", lw=0.5, color="black"))
c.set_xticks(x[::2])
c.set_xticklabels([qlabel(j) for j in js[::2]], rotation=45, fontsize=5.6)
c.set_ylabel("certified coverage ($k{=}1$)")
c.set_ylim(0.55, 1.10)
c.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
c.grid(alpha=0.25, lw=0.4)
c.set_title("(c) Hold, break, and alarm", fontsize=7, loc="left")

fig.tight_layout(pad=0.4, w_pad=1.4)
fig.savefig(FIGS / "fig1_overview.pdf")
print("chose instance", idx, "death at k =", death,
      "| issue margin =", round(traj[0] - taus[0], 4))
print("wrote", FIGS / "fig1_overview.pdf")
