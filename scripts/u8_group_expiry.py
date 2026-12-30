"""U8: group-disaggregated recourse expiry on ACS (WHOSE recourse expires
faster?).

Prior fairness-of-recourse work studies cost/availability at issuance; this
asks whether recourse DURABILITY is distributed unequally. On the E6 ACS
income task (CA+TX, yearly retraining, issuance 2015-2019) we disaggregate by
SEX and coarsened RAC1P:
  (a) invalidation I@k (k=1..4) and first-passage lifetime (j=2015 complete
      grid only), per generator,
  (b) certification rate AND group-conditional coverage at the E6 conformal
      operating point (per-state per-k q, alpha=0.1 from results/e6_acs.json;
      marginal conformal does not promise group-conditional coverage),
  (c) the price of durability: U6-style certificate-constrained tweak
      (target_margin = q_k*) -> attainability + median cost per group.

Plumbing: E6's flatten_records drops group columns, but sample_rejected is
deterministic given (stream, cached model sequence, j, seed) and records keep
i = positional index into X0, so we rebuild X0 and JOIN labels onto the
existing e6_acs_{ST}_records.parquet (verified by regenerating a slice and
matching margins/costs exactly). SEX/RAC1P stay model features exactly as in
E6 (immutable to all generators); we only add passthrough columns. Existing
outputs are not modified. Small n: issuance years pooled; cluster bootstrap
(B=1000) over (state, issuance-year) clusters for headline gaps.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from common import RESULTS, cached_sequence, flatten_records
from expiry.acs import acs_spec, load_stream
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.retrain import Regime

N = 300
SEED = 42
KS = [1, 2, 3, 4]
ALPHA = 0.1
STATES = ["CA", "TX"]
JS = [2015, 2016, 2017, 2018, 2019]
KSTARS = [2, 4]
B_BOOT = 1000
MIN_N = 20          # suppress point estimates below this
RACE_TOP = 3        # largest RAC1P codes kept, rest -> "other"

RACE_NAMES = {1: "white", 2: "black", 3: "amind", 4: "alaska", 5: "amind_ak",
              6: "asian", 7: "nhpi", 8: "other_single_race", 9: "two_or_more"}
SEX_NAMES = {1: "male", 2: "female"}


def ks_for(j):
    return [k for k in KS if j + k <= 2023 and j + k != 2020]


# --------------------------------------------------------------- group stats
def i_at_k(d, k):
    s = d[f"Vreg_{k}"].dropna()
    return (round(1 - float(s.mean()), 4), int(len(s)))


def median_lifetime_fp(d):
    """First-passage lifetime, rows with the complete k=1..4 grid (j=2015)."""
    cols = [f"Vreg_{k}" for k in KS]
    sub = d.dropna(subset=cols)
    if len(sub) < MIN_N:
        return None, int(len(sub))
    V = sub[cols].to_numpy()
    dead = (V == 0)
    L = np.where(dead.any(1), np.asarray(KS)[dead.argmax(1)], np.inf)
    med = float(np.median(L))
    return (">4" if np.isinf(med) else med), int(len(sub))


def group_table(ok, groups=("sex", "race")):
    out = {}
    for gcol in groups:
        for gval, d in ok.groupby(gcol, observed=True):
            row = {"n_ok": int(len(d)),
                   "median_margin": round(float(d["margin"].median()), 4),
                   "median_cost": round(float(d["cost"].median()), 3)}
            for k in KS:
                ik, nk = i_at_k(d, k)
                if nk >= MIN_N:
                    row[f"I@{k}"] = ik
                    row[f"n@{k}"] = nk
            lt, nlt = median_lifetime_fp(d)
            if lt is not None:
                row["median_lifetime_2015cohort"] = lt
                row["n_lifetime"] = nlt
            for k in KS:
                cc = d[f"cert_{k}"]
                row[f"cert_rate@{k}"] = round(float(cc.mean()), 4)
            sel = d[d["cert_4"] & d["Vreg_4"].notna()]
            if len(sel) >= MIN_N:
                row["coverage@4"] = round(float(sel["Vreg_4"].mean()), 4)
                row["n_cert4_eval"] = int(len(sel))
            out[f"{gcol}:{gval}"] = row
    return out


# ------------------------------------------------------------- bootstrap CIs
def cluster_boot_gap(df, stat_fn, ga, gb, gcol, B=B_BOOT, seed=0):
    """90% percentile CI for stat(group a) - stat(group b), resampling
    (state, j) clusters with replacement."""
    parts = {c: g for c, g in df.groupby("cluster")}
    keys = list(parts)
    rng = np.random.default_rng(seed)
    est = _gap(df, stat_fn, ga, gb, gcol)
    boots = []
    for _ in range(B):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        bs = pd.concat([parts[keys[p]] for p in pick], ignore_index=True)
        boots.append(_gap(bs, stat_fn, ga, gb, gcol))
    boots = np.array(boots, float)
    boots = boots[~np.isnan(boots)]
    if est is None or np.isnan(est) or len(boots) < B // 2:
        return None
    return {"est": round(est, 4),
            "ci90": [round(float(np.nanquantile(boots, q)), 4)
                     for q in (0.05, 0.95)],
            "n_boot_valid": int(len(boots))}


def _gap(df, stat_fn, ga, gb, gcol):
    a = stat_fn(df[df[gcol] == ga])
    b = stat_fn(df[df[gcol] == gb])
    if a is None or b is None:
        return float("nan")
    return a - b


def s_i4(d):
    s = d["Vreg_4"].dropna()
    return 1 - float(s.mean()) if len(s) >= MIN_N else None


def s_cert4(d):
    return float(d["cert_4"].mean()) if len(d) >= MIN_N else None


def s_cov4(d):
    sel = d[d["cert_4"] & d["Vreg_4"].notna()]
    return float(sel["Vreg_4"].mean()) if len(sel) >= MIN_N else None


def s_medcost(d):
    return float(d["cost"].median()) if len(d) >= MIN_N else None


def s_attain(d):
    return float(d["attain"].mean()) if len(d) >= MIN_N else None


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--verify-n", type=int, default=40)
    args = ap.parse_args()
    t0 = time.time()

    e6 = json.loads((RESULTS / "e6_acs.json").read_text())
    q_op = {st: {int(k): v["q"]
                 for k, v in e6["states"][st]["conformal_stress"].items()}
            for st in STATES}
    print("E6 operating point q(state,k):", q_op, flush=True)

    spec = acs_spec()
    regime = Regime(cadence=1, window="sliding4", cutoff="rate",
                    maturity_lag=0)
    deploy = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]

    label_rows, ctxs = [], {}
    for st in STATES:
        stream = load_stream(state=st, max_rows=40000, seed=SEED)
        models = cached_sequence(f"acs_{st}", stream, spec, regime, deploy,
                                 SEED)
        for j in JS:
            X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
            ctxs[(st, j)] = (stream, models, X0)
            for i in range(len(X0)):
                label_rows.append({"state": st, "j": j, "i": i,
                                   "SEX": int(X0["SEX"].iloc[i]),
                                   "RAC1P": int(X0["RAC1P"].iloc[i])})
        print(f"[{st}] stream + X0 rebuilt ({time.time()-t0:.0f}s)",
              flush=True)
    labels = pd.DataFrame(label_rows)

    # ---- verify the deterministic join: regenerate a tweak slice and match
    if not args.skip_verify:
        st, j = "CA", 2015
        stream, models, X0 = ctxs[(st, j)]
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        res = run_portfolio(["tweak"], models, j, X0.head(args.verify_n),
                            ctx, ks_for(j))
        fresh = pd.DataFrame(flatten_records(res, j, ks_for(j)))
        stored = pd.read_parquet(RESULTS / f"e6_acs_{st}_records.parquet")
        stored = stored[(stored.generator == "tweak") & (stored.j == j)
                        & (stored.i < args.verify_n)].sort_values("i")
        fresh = fresh.sort_values("i")
        for col in ["ok", "margin", "cost", "Vreg_4"]:
            a = fresh[col].to_numpy(float)
            b = stored[col].to_numpy(float)
            same = np.isclose(a, b, atol=1e-8, equal_nan=True).all()
            if not same:
                raise SystemExit(f"VERIFY FAILED on {col}: stored E6 records "
                                 "do not match deterministic regeneration - "
                                 "index join is unsafe, rerun E6 with "
                                 "passthrough instead.")
        print(f"verify OK: {args.verify_n} regenerated tweak rows match "
              f"stored E6 records exactly ({time.time()-t0:.0f}s)",
              flush=True)

    # ---- join labels onto existing E6 records (read-only)
    recs = []
    for st in STATES:
        r = pd.read_parquet(RESULTS / f"e6_acs_{st}_records.parquet")
        r["state"] = st
        recs.append(r)
    rec = pd.concat(recs, ignore_index=True).merge(labels, on=["state", "j",
                                                               "i"])
    assert len(rec) == sum(len(pd.read_parquet(
        RESULTS / f"e6_acs_{s}_records.parquet")) for s in STATES)

    # group coarsening from the DENIED sample (the recourse population)
    rc_counts = labels["RAC1P"].value_counts()
    top = list(rc_counts.index[:RACE_TOP])
    race_map = {c: RACE_NAMES.get(c, str(c)) if c in top else "other"
                for c in rc_counts.index}
    print("RAC1P counts (denied sample):", rc_counts.to_dict(),
          "-> kept:", {c: race_map[c] for c in top}, flush=True)

    def add_groups(df):
        df["sex"] = df["SEX"].map(SEX_NAMES)
        df["race"] = df["RAC1P"].map(race_map)
        df["cluster"] = df["state"] + df["j"].astype(str)
        return df

    rec = add_groups(rec)
    for k in KS:
        rec[f"cert_{k}"] = rec["margin"] >= rec["state"].map(
            {s: q_op[s][k] for s in STATES})
    ok = rec[rec["ok"]].copy()

    group_sizes = {
        "denied_sample": {f"sex:{v}": int(c) for v, c in
                          labels["SEX"].map(SEX_NAMES).value_counts().items()}
        | {f"race:{v}": int(c) for v, c in
           labels["RAC1P"].map(race_map).value_counts().items()},
        "rac1p_counts": {int(k): int(v) for k, v in rc_counts.items()},
    }

    # ---- (a)+(b) descriptive tables, per generator, pooled + per state
    by_group = {}
    for gen, d in ok.groupby("generator"):
        by_group[gen] = {"pooled": group_table(d)}
        for st, ds in d.groupby("state"):
            by_group[gen][st] = group_table(ds)
    # generation success (recourse found at all) by group
    gen_ok = {}
    for gen, d in rec.groupby("generator"):
        gen_ok[gen] = {}
        for gcol in ("sex", "race"):
            for gval, dd in d.groupby(gcol, observed=True):
                gen_ok[gen][f"{gcol}:{gval}"] = round(float(dd["ok"].mean()),
                                                      4)

    # ---- (c) certificate-constrained generation (U6-style price schedule)
    cert_pq = RESULTS / "u8_certifiable_records.parquet"
    if cert_pq.exists():
        crec = pd.read_parquet(cert_pq)
        print(f"reusing {cert_pq.name} ({len(crec)} rows)", flush=True)
    else:
        crows = []
        for st in STATES:
            for j in JS:
                stream, models, X0 = ctxs[(st, j)]
                ctx = make_ctx(stream, models, j, spec, seed=SEED)
                for kstar in KSTARS:
                    tm = q_op[st][kstar]
                    res = run_portfolio(["tweak"], models, j, X0, ctx,
                                        ks_for(j),
                                        target_margins={"tweak": tm})
                    for r in flatten_records(res, j, ks_for(j)):
                        r.update(state=st, arm=f"cert_k{kstar}", target_q=tm)
                        crows.append(r)
                print(f"[{st} {j}] constrained arms done "
                      f"({time.time()-t0:.0f}s)", flush=True)
        crec = pd.DataFrame(crows)
        crec.to_parquet(cert_pq)
    crec = crec.merge(labels, on=["state", "j", "i"])
    crec = add_groups(crec)
    crec["attain"] = crec["ok"] & (crec["margin"] >= crec["target_q"] - 1e-9)

    certifiable = {}
    for arm, d in crec.groupby("arm"):
        kstar = int(arm.split("_k")[1])
        certifiable[arm] = {}
        for gcol in ("sex", "race"):
            for gval, dd in d.groupby(gcol, observed=True):
                att = dd[dd["attain"]]
                std_cost = ok[(ok.generator == "tweak")
                              & (ok[gcol] == gval)]["cost"].median()
                row = {"n": int(len(dd)),
                       "attainability": round(float(dd["attain"].mean()), 4),
                       "median_cost": round(float(att["cost"].median()), 3)
                       if len(att) >= MIN_N else None,
                       "cost_ratio_vs_own_std_tweak":
                       round(float(att["cost"].median() / std_cost), 2)
                       if len(att) >= MIN_N else None}
                s = att[f"Vreg_{kstar}"].dropna()
                if len(s) >= MIN_N:
                    row[f"valid@{kstar}_marginal"] = round(float(s.mean()), 4)
                certifiable[arm][f"{gcol}:{gval}"] = row

    # ---- headline gaps with cluster bootstrap CIs
    races = sorted(set(race_map.values()) - {"white"})
    contrasts = [("sex", "female", "male")] + [("race", r, "white")
                                               for r in races]
    tw = ok[ok.generator == "tweak"]
    gaps = {}
    for gcol, ga, gb in contrasts:
        tag = f"{ga}_minus_{gb}"
        gaps[f"I@4_tweak_{tag}"] = cluster_boot_gap(tw, s_i4, ga, gb, gcol)
        gaps[f"cert_rate@4_tweak_{tag}"] = cluster_boot_gap(
            tw, s_cert4, ga, gb, gcol)
        gaps[f"coverage@4_pooledgen_{tag}"] = cluster_boot_gap(
            ok, s_cov4, ga, gb, gcol)
        d4 = crec[(crec.arm == "cert_k4") & crec.attain]
        gaps[f"certcost_k4_{tag}"] = cluster_boot_gap(
            d4, s_medcost, ga, gb, gcol)
        gaps[f"attain_k4_{tag}"] = cluster_boot_gap(
            crec[crec.arm == "cert_k4"], s_attain, ga, gb, gcol)
        print(f"gaps [{tag}] done ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "experiment": "U8",
        "based_on": "E6 records (read-only join by deterministic index) + "
                    "E6 conformal operating point (alpha=0.1, per-state "
                    "per-k q) + U6-style constrained tweak arms",
        "alpha": ALPHA, "q_operating_point": q_op,
        "group_defs": {"sex": SEX_NAMES,
                       "race": {int(c): n for c, n in race_map.items()}},
        "group_sizes": group_sizes,
        "gen_success_by_group": gen_ok,
        "by_group": by_group,
        "certifiable": certifiable,
        "headline_gaps_ci90": gaps,
        "bootstrap": {"B": B_BOOT, "clusters": "(state, issuance year)",
                      "n_clusters": int(ok["cluster"].nunique())},
        "caveats": [
            "ACS income task is not a credit decision; groups are census "
            "protected attributes, decision is a simulated approve/deny.",
            "SEX and RAC1P are model features (as in E6) and immutable to "
            "generators; gaps conflate group-conditional model drift with "
            "position relative to the moving boundary.",
            "k is in YEARS (max 4; 2020 PUMS missing) - no k=8 on ACS.",
            "nice has low generation success (~25%), so nice group cells "
            "are thin; tweak is the primary generator for gaps.",
            "first-passage lifetime uses only the j=2015 cohort (complete "
            "k grid); with I@4<50% medians are right-censored (>4).",
            "conformal q is marginal (generator-pooled, per state); "
            "group-conditional coverage is NOT guaranteed by construction - "
            "that is the point being tested.",
        ],
        "wall_s": round(time.time() - t0, 1),
    }
    (RESULTS / "u8_group_expiry.json").write_text(json.dumps(out, indent=2))

    # readable summary
    print("\n=== U8 summary (pooled CA+TX) ===")
    for gen in by_group:
        print(f"-- {gen}")
        for g, row in by_group[gen]["pooled"].items():
            print(f"  {g:28s} n={row['n_ok']:4d} I@1={row.get('I@1')} "
                  f"I@4={row.get('I@4')} cert@4={row.get('cert_rate@4')} "
                  f"cov@4={row.get('coverage@4')} "
                  f"cost={row.get('median_cost')} "
                  f"margin={row.get('median_margin')}")
    print("-- certifiable (price of durability)")
    for arm in certifiable:
        for g, row in certifiable[arm].items():
            print(f"  {arm} {g:28s} attain={row['attainability']} "
                  f"cost={row['median_cost']} "
                  f"ratio={row['cost_ratio_vs_own_std_tweak']}")
    print("-- headline gaps (90% cluster-bootstrap CI)")
    for name, v in gaps.items():
        if v:
            print(f"  {name:44s} {v['est']:+.4f}  CI90={v['ci90']}")
        else:
            print(f"  {name:44s} suppressed (small n)")
    print(f"U8 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
