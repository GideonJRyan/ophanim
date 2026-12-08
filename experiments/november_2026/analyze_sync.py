"""Pre-set predictions for the shared-driver synchrony task.

P1  ophanim beats single_q24 (whole design vs matched single stream)
P2  ophanim beats ophanim_const (z-driven rates matter)
P3  the advantage in P1 and P2 is larger with a shared driver than with independent drivers
    (interaction = coupled difference minus independent difference, paired by seed)
Extra: ophanim vs split_morequeries (rotation vs plain query diversity inside the split).
"""
import json
import numpy as np
import analyze


def load(task):
    by = {}
    for line in open(f"results_{task}_extra.jsonl"):
        r = json.loads(line)
        by.setdefault(r["kind"], {})[r["seed"]] = r["test_mse"]
    return by


def vec(by, kind, seeds):
    return np.array([by[kind][s] for s in seeds])


def verdict(m, lo, hi):
    if lo > 0 or hi < 0:
        return "better" if m < 0 else "worse"
    return "no clear difference"


cond = {"shared driver": load("sync_coupled"), "independent drivers": load("sync_indep")}
seeds = sorted(set.intersection(*[set(b[k]) for b in cond.values() for k in b]))
print(f"{len(seeds)} paired seeds")
for name, by in cond.items():
    print(f"\n== {name} ==")
    for k in ["single_fixed", "single_q24", "split_morequeries", "ophanim_const", "ophanim"]:
        v = vec(by, k, seeds)
        print(f"   {k:18s} mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}")
    for label, a, b in [("P1 ophanim - single_q24", "ophanim", "single_q24"),
                        ("P2 ophanim - ophanim_const", "ophanim", "ophanim_const"),
                        ("extra ophanim - split_morequeries", "ophanim", "split_morequeries")]:
        m, lo, hi, frac = analyze.paired(vec(by, a, seeds), vec(by, b, seeds), True)
        print(f"   {label:36s} {m:+.4f} CI [{lo:+.4f},{hi:+.4f}] first better in {frac*100:.0f}% -> {verdict(m, lo, hi)}")

print("\n== P3 interaction: (shared-driver difference) minus (independent-drivers difference) ==")
for label, a, b in [("ophanim - single_q24", "ophanim", "single_q24"),
                    ("ophanim - ophanim_const", "ophanim", "ophanim_const")]:
    d_shared = vec(cond["shared driver"], a, seeds) - vec(cond["shared driver"], b, seeds)
    d_indep = vec(cond["independent drivers"], a, seeds) - vec(cond["independent drivers"], b, seeds)
    diff = d_shared - d_indep
    n = len(diff)
    from scipy import stats
    h = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    m = diff.mean()
    # negative = Ophanim's advantage is larger with a shared driver
    print(f"   {label:28s} {m:+.4f} CI [{m-h:+.4f},{m+h:+.4f}] -> "
          f"{'larger advantage with shared driver' if m + h < 0 else ('smaller advantage with shared driver' if m - h > 0 else 'no clear difference')}")
