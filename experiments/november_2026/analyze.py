"""Paired analysis of results_*.jsonl. Contrasts were fixed before looking at results."""
import json
import sys
import numpy as np
from scipy import stats

KINDS = ["single_fixed", "single_rot", "split_fixed", "ophanim"]
CONTRASTS = [
    ("split effect (hard split, fixed queries)", "split_fixed", "single_fixed"),
    ("rotation effect, single stream", "single_rot", "single_fixed"),
    ("rotation effect, split streams", "ophanim", "split_fixed"),
    ("whole Ophanim vs plain single stream", "ophanim", "single_fixed"),
]


def load(task):
    rows = [json.loads(l) for l in open(f"results_{task}.jsonl")]
    by = {k: {} for k in KINDS}
    for r in rows:
        by[r["kind"]][r["seed"]] = r
    seeds = sorted(set.intersection(*[set(by[k]) for k in KINDS]))
    return by, seeds


def vec(by, seeds, kind, key):
    return np.array([by[kind][s][key] for s in seeds])


def paired(a, b, lower_better):
    d = a - b            # a minus b
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    better = (d < 0).mean() if lower_better else (d > 0).mean()
    return m, m - h, m + h, better


def report(task, keys):
    by, seeds = load(task)
    print(f"\n=== {task}  ({len(seeds)} seeds) ===")
    for key, lower in keys:
        print(f"-- {key} ({'lower' if lower else 'higher'} is better)")
        for k in KINDS:
            v = vec(by, seeds, k, key)
            print(f"   {k:13s} mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}  "
                  f"params {by[k][seeds[0]]['n_params']}")
        for name, a, b in CONTRASTS:
            m, lo, hi, frac = paired(vec(by, seeds, a, key), vec(by, seeds, b, key), lower)
            verdict = ("better" if (m < 0) == lower else "worse") if (lo > 0 or hi < 0) else "no clear difference"
            print(f"   {name:42s} {a} - {b}: {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
                  f"first better in {frac*100:.0f}% of seeds -> {verdict}")


if __name__ == "__main__":
    report("twofactor", [("test_mse", True), ("mse_A", True), ("mse_B", True)])
    report("sine", [("test_mse", True), ("test_mse_low", True), ("test_mse_high", True)])
    report("tracking", [("test_mse", True)])
    report("digits", [("test_accuracy", False)])
    by, seeds = load("twofactor")
    print("\n=== twofactor: does the hard split separate the factors? (ridge probe R^2 on test) ===")
    for k in ("split_fixed", "ophanim"):
        for key in ("probe_r2_A_from_HA", "probe_r2_B_from_HA", "probe_r2_A_from_HB", "probe_r2_B_from_HB"):
            v = vec(by, seeds, k, key)
            print(f"   {k:12s} {key:20s} mean {v.mean():.3f} sd {v.std(ddof=1):.3f}")
    ref = {}
    for task in ("twofactor", "sine", "tracking", "digits"):
        by, seeds = load(task)
        ref[task] = by["ophanim"][seeds[0]]["ref"]
        lf = vec(by, seeds, "ophanim", "train_loss_first100").mean()
        ll = {k: vec(by, seeds, k, "train_loss_last100").mean() for k in KINDS}
        print(f"\n{task}: reference {ref[task]}; train loss first100 (ophanim) {lf:.4f}; last100 {ll}")
