"""Task generators. Each returns a dict with Xtr, Ytr, Xte, Yte (+ extras)."""
import numpy as np
from scipy.ndimage import rotate as ndrotate
from sklearn.datasets import load_digits


def pos_feats(N):
    j = np.arange(N)
    return np.stack([np.sin(2 * np.pi * j / N), np.cos(2 * np.pi * j / N)], -1)


def twofactor(seed, n_train=4000, n_test=1000, N=10, d_in=6):
    """Two hidden angles a, b. Every token is a nonlinear mixture of both (entangled)."""
    rng = np.random.default_rng(1000 + seed)
    n = n_train + n_test
    a, b = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    s = np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], 1)
    M = rng.standard_normal((N, d_in, 4)) * 0.8
    X = np.tanh(np.einsum("jik,nk->nji", M, s)) + 0.3 * rng.standard_normal((n, N, d_in))
    return dict(kind="reg", out_dim=4, d_in=d_in, separate=(2, 2),
                Xtr=X[:n_train], Ytr=s[:n_train], Xte=X[n_train:], Yte=s[n_train:],
                ref={"predict_zero_mse": float((s[n_train:] ** 2).mean())})


def sine(seed, L=16, total=3000, f1=0.04, f2=0.12, noise=0.05):
    """Frequency shifts halfway. Test windows come after a gap, from the end of each half."""
    rng = np.random.default_rng(2000 + seed)
    t = np.arange(total)
    half = total // 2
    ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
    clean = np.where(t < half, np.sin(2 * np.pi * f1 * t + ph1),
                     np.sin(2 * np.pi * f2 * (t - half) + ph2))
    obs = clean + noise * rng.standard_normal(total)
    pf = pos_feats(L)

    def windows(lo, hi):
        starts = np.arange(lo, hi - L)
        X = np.stack([np.concatenate([obs[s:s + L, None], pf], 1) for s in starts])
        Y = np.array([clean[s + L] for s in starts])[:, None]
        return X, Y

    segs = {}
    for name, (h0, h1) in {"low": (0, half), "high": (half, total)}.items():
        cut = h0 + int(0.7 * (h1 - h0))
        segs[name] = (windows(h0, cut), windows(cut, h1))
    Xtr = np.concatenate([segs["low"][0][0], segs["high"][0][0]])
    Ytr = np.concatenate([segs["low"][0][1], segs["high"][0][1]])
    Xte = np.concatenate([segs["low"][1][0], segs["high"][1][0]])
    Yte = np.concatenate([segs["low"][1][1], segs["high"][1][1]])
    grp = np.array([0] * len(segs["low"][1][0]) + [1] * len(segs["high"][1][0]))
    last = Xte[:, -1, 0:1]
    return dict(kind="reg", out_dim=1, d_in=3, separate=None, Xtr=Xtr, Ytr=Ytr, Xte=Xte,
                Yte=Yte, groups=grp,
                ref={"predict_last_value_mse": float(((last - Yte) ** 2).mean())})


def tracking(seed, N=12, n_traj=400, T=60, sigma=0.15):
    """Point on a circle with drifting angular velocity; predict next position from noisy window."""
    rng = np.random.default_rng(3000 + seed)
    pf = pos_feats(N)
    Xs, Ys, tid = [], [], []
    for k in range(n_traj):
        w = rng.uniform(0.05, 0.8)
        ph = rng.uniform(0, 2 * np.pi)
        phis = []
        for _ in range(T):
            phis.append(ph)
            w = np.clip(w + 0.03 * rng.standard_normal(), 0.05, 0.9)
            ph += w
        phis = np.array(phis)
        obs = np.stack([np.cos(phis), np.sin(phis)], 1) + sigma * rng.standard_normal((T, 2))
        for s in range(T - N - 1):
            Xs.append(np.concatenate([obs[s:s + N], pf], 1))
            Ys.append([np.cos(phis[s + N]), np.sin(phis[s + N])])
            tid.append(k)
    X, Y, tid = np.array(Xs), np.array(Ys), np.array(tid)
    tr = tid < int(0.8 * n_traj)
    last = X[~tr][:, -1, :2]
    return dict(kind="reg", out_dim=2, d_in=4, separate=None, Xtr=X[tr], Ytr=Y[tr],
                Xte=X[~tr], Yte=Y[~tr],
                ref={"predict_last_obs_mse": float(((last - Y[~tr]) ** 2).mean())})


def digits(seed, reps_train=3, reps_test=2):
    """Rotated 8x8 digits (scikit-learn bundled data; stand-in for rotated MNIST)."""
    rng = np.random.default_rng(4000 + seed)
    D = load_digits()
    imgs, labels = D.images / 16.0, D.target
    perm = rng.permutation(len(imgs))
    ntr = int(0.8 * len(imgs))
    pf = pos_feats(8)

    def build(idx, reps):
        X, Y = [], []
        for _ in range(reps):
            for i in idx:
                im = ndrotate(imgs[i], rng.uniform(0, 360), reshape=False, order=1, mode="constant")
                X.append(np.concatenate([im, pf], 1))
                Y.append(labels[i])
        return np.array(X), np.array(Y)

    Xtr, Ytr = build(perm[:ntr], reps_train)
    Xte, Yte = build(perm[ntr:], reps_test)
    return dict(kind="cls", out_dim=10, d_in=10, separate=None, Xtr=Xtr, Ytr=Ytr, Xte=Xte,
                Yte=Yte, ref={"chance_accuracy": 0.1})


def synchrony(seed, coupled=True, N=12, n_traj=400, T=60, sigma=0.15):
    """Two wheels whose angular speeds are set by a hidden 'spirit' driver.

    coupled=True : both wheels follow the SAME driver s_t (speeds move in opposite directions).
    coupled=False: wheel B follows its own independent driver (control: no shared spirit).
    Input: noisy (cos, sin) of both wheels over N steps. Target: next noise-free state of both.
    """
    rng = np.random.default_rng(5000 + seed)
    pf = pos_feats(N)
    sig = lambda x: 1 / (1 + np.exp(-x))
    Xs, Ys, tid = [], [], []
    for k in range(n_traj):
        sA, sB = rng.standard_normal(), rng.standard_normal()
        phA, phB = rng.uniform(0, 2 * np.pi, 2)
        pa, pb = [], []
        for _ in range(T):
            pa.append(phA)
            pb.append(phB)
            sA = 0.95 * sA + 0.3 * rng.standard_normal()
            sB_next = 0.95 * sB + 0.3 * rng.standard_normal()
            driver_B = sA if coupled else sB_next
            sB = sB_next
            phA += 0.1 + 0.5 * sig(1.5 * sA)
            phB += 0.1 + 0.5 * sig(-1.5 * driver_B)
        pa, pb = np.array(pa), np.array(pb)
        clean = np.stack([np.cos(pa), np.sin(pa), np.cos(pb), np.sin(pb)], 1)
        obs = clean + sigma * rng.standard_normal(clean.shape)
        for s in range(T - N - 1):
            Xs.append(np.concatenate([obs[s:s + N], pf], 1))
            Ys.append(clean[s + N])
            tid.append(k)
    X, Y, tid = np.array(Xs), np.array(Ys), np.array(tid)
    tr = tid < int(0.8 * n_traj)
    last = X[~tr][:, -1, :4]
    return dict(kind="reg", out_dim=4, d_in=6, separate=None, Xtr=X[tr], Ytr=Y[tr],
                Xte=X[~tr], Yte=Y[~tr],
                ref={"predict_last_obs_mse": float(((last - Y[~tr]) ** 2).mean())})


TASKS = {"twofactor": twofactor, "sine": sine, "tracking": tracking, "digits": digits,
         "sync_coupled": lambda seed: synchrony(seed, True),
         "sync_indep": lambda seed: synchrony(seed, False)}
STEPS = {"twofactor": 1500, "sine": 1500, "tracking": 2000, "digits": 2000,
         "sync_coupled": 2000, "sync_indep": 2000}
