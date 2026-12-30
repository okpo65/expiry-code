"""Shared runner utilities: model-sequence cache + record flattening."""
import pickle
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

RESULTS = EXP / "results"
CACHE = RESULTS / "cache"
RESULTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)


def cached_sequence(tag, stream, spec, regime, deploy, seed):
    from expiry.retrain import build_sequence
    f = CACHE / f"{tag}_{regime.key}_s{seed}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    models = build_sequence(stream, spec, regime, deploy, seed=seed)
    f.write_bytes(pickle.dumps(models))
    return models


def flatten_records(res: dict, j: int, ks: list[int]) -> list[dict]:
    """Per-instance rows: generator, j, margin, cost, V_fix/V_reg at each k."""
    rows = []
    for kind, r in res.items():
        for i in r["xp"].index:
            if not r["xp"].loc[i].notna().all():
                rows.append({"generator": kind, "j": j, "i": int(i),
                             "ok": False})
                continue
            row = {"generator": kind, "j": j, "i": int(i), "ok": True,
                   "margin": float(r["margins"].loc[i]),
                   "cost": float(r["costs"].loc[i])}
            for k in ks:
                for d in ("fix", "reg"):
                    V = r[f"V_{d}"]
                    if k in V.columns:
                        row[f"V{d}_{k}"] = float(V.loc[i, k])
            rows.append(row)
    return rows
