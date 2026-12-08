"""Check autodiff gradients against central finite differences for every model kind."""
import numpy as np
import nanograd as ng
from models import Model

rng = np.random.default_rng(0)
X = rng.standard_normal((5, 7, 4))
Y = rng.standard_normal((5, 4))
for kind in ["single_fixed", "single_rot", "split_fixed", "ophanim"]:
    m = Model(kind, d_in=4, out_dim=4, seed=3, d=8, m=5, heads=2, steps=3,
              separate_heads=(2, 2) if "split" in kind or kind == "ophanim" else None)
    ps = m.params()

    def loss():
        pred, _ = m.forward(X)
        return ng.mse(pred, Y)

    L = loss()
    L.backward()
    worst = 0.0
    for p in ps:
        g = p.g.copy() if p.g is not None else np.zeros_like(p.d)
        flat = p.d.reshape(-1)
        idxs = rng.choice(flat.size, size=min(6, flat.size), replace=False)
        for i in idxs:
            old = flat[i]
            h = 1e-6
            flat[i] = old + h
            lp = loss().d
            flat[i] = old - h
            lm = loss().d
            flat[i] = old
            num = (lp - lm) / (2 * h)
            ana = g.reshape(-1)[i]
            worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-8))
    print(f"{kind:13s} params={m.n_params():5d}  worst relative gradient error = {worst:.2e}")
