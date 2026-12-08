"""2x2 ablation: {one stream, two streams with hard split} x {fixed queries, rotating queries}.

'ophanim' = two streams (hard split) + rotating queries with phase driven by z.
Rotation uses the same angle in every 2D plane of a stream, so each wheel angle
is a true circle (the audit showed the sum-over-all-pairs generator is not).
"""
import numpy as np
import nanograd as ng
from nanograd import T

PHI = (1 + 5 ** 0.5) / 2


def glorot(rng, fan_in, fan_out, shape=None):
    shape = shape or (fan_in, fan_out)
    return T(rng.standard_normal(shape) * np.sqrt(1.0 / fan_in), req=True)


def zeros(*shape):
    return T(np.zeros(shape), req=True)


def rotate(q, c, s):
    h = q.shape[-1] // 2
    qx, qy = ng.getitem(q, (Ellipsis, slice(0, h))), ng.getitem(q, (Ellipsis, slice(h, None)))
    return ng.cat([c * qx - s * qy, s * qx + c * qy], axis=-1)


class Stream:
    def __init__(self, rng, p, m, heads):
        self.p, self.heads = p, heads
        self.Wk, self.Wv = glorot(rng, p, p), glorot(rng, p, p)
        self.q0 = T(rng.standard_normal((heads, p)) * 0.5, req=True)
        self.Wz = glorot(rng, m, p)

    def params(self):
        return [self.Wk, self.Wv, self.q0, self.Wz]

    def forward(self, E, z, thetas):
        """E: (B,N,p) tokens in this stream's subspace. z: (B,m). thetas: list of (B,1,1) or None."""
        B = E.shape[0]
        share = ng.reshape(z @ self.Wz, (B, 1, self.p))      # z's share for this stream
        tok = ng.cat([E, share], axis=1)
        K, V = tok @ self.Wk, tok @ self.Wv
        Kt = ng.swap(K)
        acc = None
        for th in thetas:
            if th is None:
                Q = self.q0
            else:
                Q = rotate(self.q0, ng.cos(th), ng.sin(th))
            S = (Q @ Kt) * (1.0 / np.sqrt(self.p))
            Hk = ng.softmax(S) @ V
            acc = Hk if acc is None else acc + Hk
        return ng.sum_(acc, axis=1) * (1.0 / (self.heads * len(thetas)))


class Model:
    def __init__(self, kind, d_in, out_dim, seed, d=16, m=8, heads=4, steps=3,
                 separate_heads=None, rates=(0.6, 0.6 * PHI)):
        rng = np.random.default_rng(seed)
        if kind.endswith("morequeries"):
            heads, steps = heads * steps, 1   # same number of distinct queries, but fixed
        elif kind == "single_q24":
            heads, steps = heads * steps * 2, 1   # one stream, as many fixed queries as Ophanim has
        self.kind, self.steps, self.d, self.m = kind, steps, d, m
        self.split = kind in ("split_fixed", "ophanim", "split_morequeries", "ophanim_const")
        self.rot = kind in ("single_rot", "ophanim", "ophanim_const")
        self.const_rate = kind == "ophanim_const"  # rotation rate does not depend on z
        self.We, self.be = glorot(rng, d_in, d), zeros(d)
        self.Wz, self.bz = glorot(rng, d_in, m), zeros(m)
        self.separate = separate_heads  # e.g. (2,2): stream A -> 2 outputs, stream B -> 2 outputs
        if self.split:
            p = d // 2
            self.streams = [Stream(rng, p, m, heads), Stream(rng, d - p, m, heads)]
            self.p = p
        else:
            self.streams = [Stream(rng, d, m, heads)]
        if self.rot:
            n = len(self.streams)
            self.wrate = [T(rng.standard_normal((m, 1)) * 0.05, req=True) for _ in range(n)]
            self.brate = [T(np.array([rates[i]]), req=True) for i in range(n)]
        if separate_heads and self.split:
            self.heads_out = [glorot(rng, d // 2, separate_heads[0]), glorot(rng, d - d // 2, separate_heads[1])]
            self.bo = [zeros(separate_heads[0]), zeros(separate_heads[1])]
        else:
            self.Wo, self.bo1 = glorot(rng, d, out_dim), zeros(out_dim)

    def params(self):
        ps = [self.We, self.be, self.Wz, self.bz]
        for s in self.streams:
            ps += s.params()
        if self.rot:
            ps += self.wrate + self.brate
        if self.separate and self.split:
            ps += self.heads_out + self.bo
        else:
            ps += [self.Wo, self.bo1]
        return ps

    def n_params(self):
        return int(sum(p.d.size for p in self.params()))

    def forward(self, X):
        X = ng._w(X)
        B = X.shape[0]
        E = X @ self.We + self.be
        z = ng.tanh(ng.mean_(X, axis=1) @ self.Wz + self.bz)
        Hs = []
        for i, s in enumerate(self.streams):
            if self.split:
                lo, hi = (0, self.p) if i == 0 else (self.p, self.d)
                Ei = ng.getitem(E, (Ellipsis, slice(lo, hi)))
            else:
                Ei = E
            if self.rot:
                zin = z @ self.wrate[i]
                if self.const_rate:
                    zin = zin * 0.0
                w = ng.reshape(zin + self.brate[i], (B, 1, 1))
                thetas = [w * float(t) for t in range(self.steps)]
            else:
                thetas = [None] * self.steps
            Hs.append(s.forward(Ei, z, thetas))
        if self.separate and self.split:
            outs = [Hs[i] @ self.heads_out[i] + self.bo[i] for i in range(2)]
            return ng.cat(outs, axis=-1), Hs
        H = ng.cat(Hs, axis=-1) if len(Hs) > 1 else Hs[0]
        return H @ self.Wo + self.bo1, Hs
