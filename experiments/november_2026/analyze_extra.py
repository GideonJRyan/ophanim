"""Control contrasts (fixed before looking at control results)."""
import json
import numpy as np
import analyze

CONTROL_CONTRASTS = [
    ("rotation vs plain query diversity, split streams", "ophanim", "split_morequeries"),
    ("rotation vs plain query diversity, single stream", "single_rot", "single_morequeries"),
    ("z-driven rotation vs constant-rate rotation", "ophanim", "ophanim_const"),
    ("split effect with matched query count (24 vs 24)", "split_morequeries", "single_q24"),
    ("whole Ophanim vs single stream with 24 fixed queries", "ophanim", "single_q24"),
]


def load_all(task):
    by = {}
    for path in (f"results_{task}.jsonl", f"results_{task}_extra.jsonl"):
        try:
            for line in open(path):
                r = json.loads(line)
                by.setdefault(r["kind"], {})[r["seed"]] = r
        except FileNotFoundError:
            pass
    return by


def report(task, keys):
    by = load_all(task)
    print(f"\n=== {task} controls ===")
    for key, lower in keys:
        print(f"-- {key} ({'lower' if lower else 'higher'} is better)")
        for name, a, b in CONTROL_CONTRASTS:
            if a not in by or b not in by:
                continue
            seeds = sorted(set(by[a]) & set(by[b]))
            if len(seeds) < 3:
                continue
            va = np.array([by[a][s][key] for s in seeds])
            vb = np.array([by[b][s][key] for s in seeds])
            m, lo, hi, frac = analyze.paired(va, vb, lower)
            verdict = ("better" if (m < 0) == lower else "worse") if (lo > 0 or hi < 0) else "no clear difference"
            print(f"   {name:55s} {m:+.4f} CI [{lo:+.4f},{hi:+.4f}] first better in {frac*100:.0f}% of {len(seeds)} seeds -> {verdict}")
        for k in ("single_fixed", "single_rot", "split_fixed", "ophanim",
                  "single_morequeries", "split_morequeries", "ophanim_const", "single_q24"):
            if k in by and by[k]:
                seeds = sorted(by[k])
                v = np.array([by[k][s][key] for s in seeds])
                print(f"   {k:20s} mean {v.mean():.4f} (n={len(v)}, params {by[k][seeds[0]]['n_params']})")


if __name__ == "__main__":
    report("twofactor", [("test_mse", True)])
    report("sine", [("test_mse", True), ("test_mse_high", True)])
    report("tracking", [("test_mse", True)])
    report("digits", [("test_accuracy", False)])
