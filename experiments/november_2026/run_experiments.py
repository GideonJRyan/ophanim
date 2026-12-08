"""Usage: python3 run_experiments.py TASK SEED_START SEED_END [STEPS_OVERRIDE]
Appends one JSON line per (kind, seed) to results_TASK.jsonl."""
import json
import sys
import time
import numpy as np
import nanograd as ng
from models import Model
from tasks import TASKS, STEPS

import os
EXTRA = os.environ.get("KINDS")
KINDS = EXTRA.split(",") if EXTRA else ["single_fixed", "single_rot", "split_fixed", "ophanim"]


def predict(model, X, bs=500):
    outs, Hs = [], []
    for s in range(0, len(X), bs):
        o, H = model.forward(X[s:s + bs])
        outs.append(o.d)
        Hs.append([h.d for h in H])
    pred = np.concatenate(outs)
    H = [np.concatenate([h[i] for h in Hs]) for i in range(len(Hs[0]))]
    return pred, H


def ridge_r2(Htr, Ytr, Hte, Yte, lam=1e-2):
    A = np.concatenate([Htr, np.ones((len(Htr), 1))], 1)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ytr)
    P = np.concatenate([Hte, np.ones((len(Hte), 1))], 1) @ W
    return float(1 - ((P - Yte) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum())


def run_one(task, kind, seed, steps, bs=64, lr=3e-3):
    data = TASKS[task](seed)
    model = Model(kind, data["d_in"], data["out_dim"], seed=100 + seed,
                  separate_heads=data["separate"])
    opt = ng.Adam(model.params(), lr=lr)
    rng = np.random.default_rng(777 + seed)
    Xtr, Ytr = data["Xtr"], data["Ytr"]
    losses = []
    for it in range(steps):
        idx = rng.integers(0, len(Xtr), bs)
        pred, _ = model.forward(Xtr[idx])
        loss = ng.cross_entropy(pred, Ytr[idx]) if data["kind"] == "cls" else ng.mse(pred, Ytr[idx])
        loss.backward()
        opt.step()
        losses.append(float(loss.d))
    pred, H = predict(model, data["Xte"])
    res = {"task": task, "kind": kind, "seed": seed, "steps": steps,
           "n_params": model.n_params(), "train_loss_last100": float(np.mean(losses[-100:])),
           "train_loss_first100": float(np.mean(losses[:100]))}
    Yte = data["Yte"]
    if data["kind"] == "cls":
        res["test_accuracy"] = float((pred.argmax(1) == Yte).mean())
    else:
        err = (pred - Yte) ** 2
        res["test_mse"] = float(err.mean())
        if task == "sine":
            g = data["groups"]
            res["test_mse_low"], res["test_mse_high"] = float(err[g == 0].mean()), float(err[g == 1].mean())
        if task == "twofactor":
            res["mse_A"], res["mse_B"] = float(err[:, :2].mean()), float(err[:, 2:].mean())
            if len(H) == 2:
                ptr, Htr = predict(model, Xtr[:2000])
                Ytr2 = Ytr[:2000]
                res["probe_r2_A_from_HA"] = ridge_r2(Htr[0], Ytr2[:, :2], H[0], Yte[:, :2])
                res["probe_r2_B_from_HA"] = ridge_r2(Htr[0], Ytr2[:, 2:], H[0], Yte[:, 2:])
                res["probe_r2_A_from_HB"] = ridge_r2(Htr[1], Ytr2[:, :2], H[1], Yte[:, :2])
                res["probe_r2_B_from_HB"] = ridge_r2(Htr[1], Ytr2[:, 2:], H[1], Yte[:, 2:])
    res["ref"] = data["ref"]
    return res


if __name__ == "__main__":
    task, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else STEPS[task]
    path = f"results_{task}_extra.jsonl" if EXTRA else f"results_{task}.jsonl"
    for seed in range(s0, s1):
        for kind in KINDS:
            t0 = time.time()
            r = run_one(task, kind, seed, steps)
            r["seconds"] = round(time.time() - t0, 1)
            with open(path, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            key = "test_accuracy" if "test_accuracy" in r else "test_mse"
            print(task, kind, seed, key, round(r[key], 4), f"{r['seconds']}s", flush=True)
