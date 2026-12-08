"""Minimal reverse-mode autodiff in NumPy (float64). Enough for small attention models."""
import numpy as np


class T:
    __slots__ = ("d", "g", "parents", "back", "req")

    def __init__(self, data, req=False, parents=(), back=None):
        self.d = np.asarray(data, dtype=np.float64)
        self.g = None
        self.parents = parents
        self.back = back
        self.req = req or any(p.req for p in parents)

    @property
    def shape(self):
        return self.d.shape

    def backward(self):
        order, seen = [], set()

        def visit(n):
            if id(n) in seen or not n.req:
                return
            seen.add(id(n))
            for p in n.parents:
                visit(p)
            order.append(n)

        visit(self)
        for n in order:
            n.g = None
        self.g = np.ones_like(self.d)
        for n in reversed(order):
            if n.back is None or n.g is None:
                continue
            gs = n.back(n.g)
            for p, g in zip(n.parents, gs):
                if p.req and g is not None:
                    p.g = g if p.g is None else p.g + g

    # operator sugar
    def __add__(self, o): return add(self, o)
    __radd__ = __add__
    def __sub__(self, o): return add(self, mul(_w(o), -1.0))
    def __rsub__(self, o): return add(_w(o), mul(self, -1.0))
    def __mul__(self, o): return mul(self, o)
    __rmul__ = __mul__
    def __matmul__(self, o): return matmul(self, o)
    def __neg__(self): return mul(self, -1.0)


def _w(x):
    return x if isinstance(x, T) else T(x)


def unb(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def add(a, b):
    a, b = _w(a), _w(b)
    return T(a.d + b.d, parents=(a, b),
             back=lambda g: (unb(g, a.d.shape), unb(g, b.d.shape)))


def mul(a, b):
    a, b = _w(a), _w(b)
    return T(a.d * b.d, parents=(a, b),
             back=lambda g: (unb(g * b.d, a.d.shape), unb(g * a.d, b.d.shape)))


def matmul(a, b):
    a, b = _w(a), _w(b)

    def back(g):
        ga = np.matmul(g, np.swapaxes(b.d, -1, -2))
        gb = np.matmul(np.swapaxes(a.d, -1, -2), g)
        return unb(ga, a.d.shape), unb(gb, b.d.shape)
    return T(np.matmul(a.d, b.d), parents=(a, b), back=back)


def tanh(a):
    t = np.tanh(a.d)
    return T(t, parents=(a,), back=lambda g: (g * (1 - t * t),))


def relu(a):
    m = a.d > 0
    return T(a.d * m, parents=(a,), back=lambda g: (g * m,))


def softplus(a):
    out = np.logaddexp(0, a.d)
    sig = 1 / (1 + np.exp(-a.d))
    return T(out, parents=(a,), back=lambda g: (g * sig,))


def cos(a):
    return T(np.cos(a.d), parents=(a,), back=lambda g: (-g * np.sin(a.d),))


def sin(a):
    return T(np.sin(a.d), parents=(a,), back=lambda g: (g * np.cos(a.d),))


def softmax(a, axis=-1):
    x = a.d - a.d.max(axis=axis, keepdims=True)
    e = np.exp(x)
    s = e / e.sum(axis=axis, keepdims=True)
    return T(s, parents=(a,),
             back=lambda g: (s * (g - (g * s).sum(axis=axis, keepdims=True)),))


def sum_(a, axis=None, keepdims=False):
    out = a.d.sum(axis=axis, keepdims=keepdims)

    def back(g):
        if axis is not None and not keepdims:
            g = np.expand_dims(g, axis)
        return (np.broadcast_to(g, a.d.shape).copy(),)
    return T(out, parents=(a,), back=back)


def mean_(a, axis=None, keepdims=False):
    n = a.d.size if axis is None else np.prod(
        [a.d.shape[i] for i in (axis if isinstance(axis, tuple) else (axis,))])
    return mul(sum_(a, axis, keepdims), 1.0 / n)


def swap(a):
    return T(np.swapaxes(a.d, -1, -2), parents=(a,),
             back=lambda g: (np.swapaxes(g, -1, -2),))


def reshape(a, shape):
    return T(a.d.reshape(shape), parents=(a,), back=lambda g: (g.reshape(a.d.shape),))


def getitem(a, idx):
    def back(g):
        z = np.zeros_like(a.d)
        z[idx] += g
        return (z,)
    return T(a.d[idx], parents=(a,), back=back)


def cat(ts, axis=-1):
    sizes = [t.d.shape[axis] for t in ts]

    def back(g):
        return tuple(np.split(g, np.cumsum(sizes)[:-1], axis=axis))
    return T(np.concatenate([t.d for t in ts], axis=axis), parents=tuple(ts), back=back)


def mse(pred, target):
    diff = pred - _w(target)
    return mean_(mul(diff, diff))


def cross_entropy(logits, labels):
    x = logits.d - logits.d.max(axis=-1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(axis=-1, keepdims=True)
    n = len(labels)
    loss = -np.log(p[np.arange(n), labels] + 1e-12).mean()

    def back(g):
        gr = p.copy()
        gr[np.arange(n), labels] -= 1
        return (gr * (g / n),)
    return T(loss, parents=(logits,), back=back)


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, clip=5.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.clip = params, lr, b1, b2, eps, clip
        self.m = [np.zeros_like(p.d) for p in params]
        self.v = [np.zeros_like(p.d) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        tot = np.sqrt(sum((p.g ** 2).sum() for p in self.p if p.g is not None))
        k = min(1.0, self.clip / (tot + 1e-12))
        for i, p in enumerate(self.p):
            if p.g is None:
                continue
            g = p.g * k
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.d -= self.lr * mh / (np.sqrt(vh) + self.eps)
            p.g = None
