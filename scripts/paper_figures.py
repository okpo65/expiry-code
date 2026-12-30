"""Paper figures (sized for acmart columns).

Outputs (figures/):
  fig1b_survival.pdf   panel (b) of Figure 1  — measured survival curves (E1)
  fig_frontier.pdf     cost-longevity frontier scatter (E4/E4b)
  fig_reason.pdf       reason-code expiry: Jaccard churn + TR decay (E5)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "legend.fontsize": 6.2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})
# Okabe-Ito colorblind-safe
C = {"tweak": "#D55E00", "nice": "#E69F00", "roar": "#009E73",
     "dice": "#0072B2", "expiry": "#0072B2", "betarce": "#CC79A7",
     "std": "#666666"}
LBL = {"tweak": "Min-cost (tweak)", "nice": "NICE", "roar": "ROAR",
       "dice": "DiCE"}
KS = list(range(1, 9))

# ---------------------------------------------------------------- fig1b survival
rec = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
ok = rec[rec["ok"]]
fig, ax = plt.subplots(figsize=(3.6, 1.6))
for g in ("dice", "roar", "nice", "tweak"):
    gg = ok[ok["generator"] == g]
    s = [1.0] + [gg[f"Vreg_{k}"].mean() for k in KS]
    ax.plot(range(9), s, marker="o", color=C[g], label=LBL[g])
ax.set_xlabel("quarters since issuance $k$")
ax.set_ylabel("survival $S(k)$")
ax.set_ylim(0.0, 1.02)
ax.set_xlim(-0.15, 8.15)
ax.grid(alpha=0.25, lw=0.4)
ax.legend(ncol=2, loc="lower left", columnspacing=1.0, handlelength=1.6)
fig.tight_layout(pad=0.3)
fig.savefig(FIGS / "fig1b_survival.pdf")
plt.close(fig)

# ---------------------------------------------------------------- frontier
tab = pd.read_csv(RESULTS / "e4_lc_frontier.csv")

def pick(arm, col):
    r = tab[tab["arm"] == arm].iloc[0]
    return float(r["median_cost"]), 100 * float(r[col])

fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.6), sharey=True)
for ax, col, hz in zip(axes, ("valid@4", "valid@8"), (4, 8)):
    ax.scatter(*pick("tweak_std", col), color=C["std"], zorder=3,
               label="min-cost")
    ax.scatter(*pick("betarce_d85", col), color=C["betarce"], zorder=3,
               marker="s", label="BetaRCE-style")
    roar = [pick(a, col) for a in ("roar_r05", "roar_r10", "roar_r20")]
    ax.scatter(*zip(*roar), color=C["roar"], zorder=3, marker="^",
               label=r"ROAR $\rho$-sweep")
    exp = [pick(a, col) for a in ("expiry_k2", "expiry_k4", "expiry_k8")]
    ax.plot(*zip(*exp), color=C["expiry"], marker="D", ms=3.5, zorder=4,
            label="EXPIRY (proposed)")
    for (x, y), k in zip(exp, (2, 4, 8)):
        ax.annotate(f"{k}", (x, y), textcoords="offset points",
                    xytext=(-1, 5), color=C["expiry"], fontsize=6,
                    ha="center")
    ax.set_title(f"validity at $k{{=}}{hz}$", fontsize=7)
    ax.set_xlabel(r"median cost (MAD-$\ell_1$)")
    ax.set_xlim(0.15, 1.9)
    ax.set_xticks([0.5, 1.0, 1.5])
    ax.grid(alpha=0.25, lw=0.4)
axes[0].set_ylabel("validity (%)")
axes[0].set_ylim(25, 100)
handles, labels = axes[0].get_legend_handles_labels()
order = [3, 2, 1, 0]
fig.legend([handles[i] for i in order], [labels[i] for i in order],
           loc="upper center", ncol=4, fontsize=5.5, columnspacing=0.7,
           handletextpad=0.3, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(pad=0.35, w_pad=0.8, rect=(0, 0, 1, 0.91))
fig.savefig(FIGS / "fig_frontier.pdf")
plt.close(fig)

# ---------------------------------------------------------------- reason expiry
e5 = json.loads((RESULTS / "e5_lc.json").read_text())
jac = {int(k): v for k, v in e5["jaccard_top3"].items()}
tr = e5["temporal_responsiveness"]
FEAT_LBL = {"fico_n": "credit score", "dti_n": "DTI", "revenue": "income",
            "loan_amnt": "loan amount"}
FEAT_C = {"fico_n": "#0072B2", "dti_n": "#D55E00", "revenue": "#009E73",
          "loan_amnt": "#CC79A7"}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.35, 1.38))
ks = sorted(jac)
a1.plot(ks, [jac[k] for k in ks], marker="o", color="#0072B2")
a1.set_xlabel("$k$ (quarters)")
a1.set_ylabel("reason Jaccard@3")
a1.grid(alpha=0.25, lw=0.4)
for f, curve in tr.items():
    pts = {int(k.split("@")[1]): v for k, v in curve.items() if k.startswith("TR@")}
    kk = sorted(pts)
    a2.plot(kk, [pts[k] for k in kk], marker="o", ms=2.4,
            color=FEAT_C[f], label=FEAT_LBL[f])
a2.set_xlabel("$k$ (quarters)")
a2.set_ylabel(r"$\mathrm{TR}_f(k)$")
a2.grid(alpha=0.25, lw=0.4)
handles, labels = a2.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=5.6,
           columnspacing=0.9, handlelength=1.2, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.9))
fig.savefig(FIGS / "fig_reason.pdf")
plt.close(fig)

print("wrote:", [p.name for p in FIGS.glob("fig*.pdf")])
