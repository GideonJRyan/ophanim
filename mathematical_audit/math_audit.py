"""Ophanim math audit: every claim gets a test, a counterexample, or a proof check.

Claims (from the extraction file):
 C1  hard split: <v_A, v_B> = 0 when U_A^T U_B = 0, whatever z contains
 C2  generators G_A, G_B commute when A is perpendicular to B, so exponentials factor
 C3  each wheel angle lives on a circle, so (theta_A, theta_B) is a point on a torus
 C4  irrational rate ratio gives dense coverage of the torus (and finite-time rate)
 C5  leakage when the split is only approximate: bound in terms of overlap delta
 C6  non-commutation when the split is only approximate: bound in terms of delta
 C7  I(x) = I(P_A x) + I(P_B x): orthogonality gives independence / zero redundancy
 C8  linear merge f makes the output rotation-equivariant
 C9  projecting gradients onto A keeps the split valid "by construction"
 C10 Cayley updates keep U orthogonal; drift bound versus steps and reprojection interval

Run with: python3 -I math_audit.py
"""
import json
import math
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(12345)
out = {}


def opn(M):
    return np.linalg.norm(M, 2)


def rand_orth(d):
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))


def rand_skew(n, scale=1.0):
    M = rng.standard_normal((n, n))
    return scale * (M - M.T) / 2


# ---------------------------------------------------------------- C1
d, p = 10, 4
Q = rand_orth(d)
UA, UB = Q[:, :p], Q[:, p:]
worst = 0.0
for _ in range(1000):
    z = rng.standard_normal(7) * rng.uniform(0.1, 100)
    WA, WB = rng.standard_normal((p, 7)), rng.standard_normal((d - p, 7))
    worst = max(worst, abs((UA @ (WA @ z)) @ (UB @ (WB @ z))))
out["C1_max_inner_product"] = worst

# ---------------------------------------------------------------- C2
def sum_pairs_generator(U):
    n = U.shape[1]
    S = np.sign(np.subtract.outer(np.arange(n), np.arange(n))).astype(float)
    S = -S  # S[i,j] = +1 for i<j, -1 for i>j
    return U @ S @ U.T

GA, GB = sum_pairs_generator(UA), sum_pairs_generator(UB)
th, ph = 1.7, -0.9
out["C2_commutator_norm"] = opn(GA @ GB - GB @ GA)
out["C2_expm_factor_error"] = opn(
    expm(th * GA + ph * GB) - expm(th * GA) @ expm(ph * GB)
)

# ---------------------------------------------------------------- C3
def sign_matrix(n):
    return -np.sign(np.subtract.outer(np.arange(n), np.arange(n))).astype(float)

def is_rational(r, maxq=2000, tol=1e-9):
    for q in range(1, maxq):
        if abs(r * q - round(r * q)) < tol:
            return True, q
    return False, None

rows = []
for n in range(2, 9):
    S = sign_matrix(n)
    freqs = np.sort(np.unique(np.round(np.abs(np.linalg.eigvals(S).imag), 9)))
    freqs = [f for f in freqs if f > 1e-9]
    ratios = [freqs[-1] / f for f in freqs]
    closed = all(is_rational(r)[0] for r in ratios)
    rows.append({
        "p": n,
        "nonzero_frequencies": [round(float(f), 5) for f in freqs],
        "return_to_identity_after_2pi": float(opn(expm(2 * math.pi * S) - np.eye(n))),
        "orbit_is_a_circle": bool(closed),
    })
out["C3_sum_pairs_generator"] = rows

J = np.kron(np.eye(4), np.array([[0, -1], [1, 0]]))  # equal-frequency blocks, p = 8
out["C3_equal_frequency_return_after_2pi"] = float(opn(expm(2 * math.pi * J) - np.eye(8)))

# ---------------------------------------------------------------- C4
def covering_radius(wa, wb, T, grid=48):
    k = np.arange(1, T + 1)
    pts = np.stack([(k * wa) % (2 * np.pi), (k * wb) % (2 * np.pi)], 1)
    g = np.linspace(0, 2 * np.pi, grid, endpoint=False)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    worst = 0.0
    for s in range(0, len(G), 256):
        diff = np.abs(G[s:s + 256, None, :] - pts[None, :, :])
        diff = np.minimum(diff, 2 * np.pi - diff)
        dist = np.sqrt((diff ** 2).sum(-1)).min(1)
        worst = max(worst, dist.max())
    return float(worst)

phi_g = (1 + math.sqrt(5)) / 2
cov = {}
for name, (wa, wb) in {
    "golden_ratio": (1.0, phi_g),
    "sqrt2": (1.0, math.sqrt(2)),
    "rational_7_5": (1.0, 7 / 5),
    "equal_rates": (1.0, 1.0),
}.items():
    cov[name] = {T: covering_radius(wa, wb, T) for T in (100, 1000, 5000)}
out["C4_covering_radius"] = cov

# ---------------------------------------------------------------- C5 / C6
def tilted_pair(d, p, q, t):
    Q = rand_orth(d)
    UA = Q[:, :p]
    UBperp = Q[:, p:p + q]
    K = rng.standard_normal((p, q))
    M = UBperp + t * (UA @ K)
    UBt, _ = np.linalg.qr(M)
    return UA, UBt


leak_rows, comm_rows = [], []
viol_leak = viol_comm = viol_rot = 0
max_leak_ratio = max_comm_ratio = max_rot_ratio = 0.0
for trial in range(600):
    d = int(rng.integers(6, 16))
    p = int(rng.integers(2, d // 2 + 1))
    q = int(rng.integers(2, d - p + 1))
    t = float(rng.choice([0.0, 0.01, 0.05, 0.2, 0.5, 1.0, 3.0]))
    UA, UBt = tilted_pair(d, p, q, t)
    delta = opn(UBt.T @ UA)
    OmA, OmB = rand_skew(p), rand_skew(q)
    GA, GB = UA @ OmA @ UA.T, UBt @ OmB @ UBt.T
    GA /= opn(GA)
    GB /= opn(GB)
    theta = float(rng.uniform(-6, 6))
    phi = float(rng.uniform(-6, 6))
    RA = expm(theta * GA)
    RB = expm(phi * GB)
    leak = opn(UBt.T @ (RA - np.eye(d)))
    comm = opn(GA @ GB - GB @ GA)
    rot = opn(RA @ RB - RB @ RA)
    if delta > 1e-12:
        max_leak_ratio = max(max_leak_ratio, leak / (2 * delta))
        max_comm_ratio = max(max_comm_ratio, comm / (2 * delta))
    viol_leak += leak > 2 * delta + 1e-10
    viol_comm += comm > 2 * delta + 1e-10
    viol_rot += rot > abs(theta) * abs(phi) * comm + 1e-10
    if abs(theta * phi) * comm > 1e-9:
        max_rot_ratio = max(max_rot_ratio, rot / (abs(theta * phi) * comm))
out["C5_leakage_bound_violations_of_600"] = int(viol_leak)
out["C5_max_ratio_leak_over_2delta"] = float(max_leak_ratio)
out["C6_commutator_bound_violations_of_600"] = int(viol_comm)
out["C6_max_ratio_comm_over_2delta"] = float(max_comm_ratio)
out["C6_rotation_commutation_bound_violations_of_600"] = int(viol_rot)
out["C6_max_ratio_rot_over_theta_phi_comm"] = float(max_rot_ratio)

# ---------------------------------------------------------------- C7
def gaussian_mi(Sigma, UA, UB):
    Saa, Sbb, Sab = UA.T @ Sigma @ UA, UB.T @ Sigma @ UB, UA.T @ Sigma @ UB
    La = np.linalg.cholesky(Saa)
    Lb = np.linalg.cholesky(Sbb)
    C = np.linalg.solve(La, Sab) @ np.linalg.inv(Lb).T
    s = np.linalg.svd(C, compute_uv=False)
    return float(-0.5 * np.sum(np.log(1 - s ** 2)))

d, p = 6, 3
L = rng.standard_normal((d, d))
Sigma = L @ L.T + 0.1 * np.eye(d)
Q = rand_orth(d)
mi_random = gaussian_mi(Sigma, Q[:, :p], Q[:, p:])
evals, evecs = np.linalg.eigh(Sigma)
mi_eig = gaussian_mi(Sigma, evecs[:, :p], evecs[:, p:])
out["C7_gaussian_MI_orthogonal_random_split_nats"] = mi_random
out["C7_gaussian_MI_orthogonal_eigenbasis_split_nats"] = mi_eig

# ---------------------------------------------------------------- C8
def commutant_dim(d):
    gens = []
    for i in range(d):
        for j in range(i + 1, d):
            E = np.zeros((d, d))
            E[i, j], E[j, i] = 1, -1
            gens.append(E)
    # f commutes with all generators: f G - G f = 0, f is d*d unknowns
    rows = []
    for G in gens:
        rows.append(np.kron(np.eye(d), G.T) - np.kron(G, np.eye(d)))
    A = np.vstack(rows)
    s = np.linalg.svd(A, compute_uv=False)
    return int(d * d - np.sum(s > 1e-9))

out["C8_dim_of_linear_maps_commuting_with_all_rotations"] = {
    str(n): commutant_dim(n) for n in range(2, 7)
}
d = 5
f = rng.standard_normal((d, d))
R = expm(rand_skew(d))
out["C8_random_linear_f_equivariance_error"] = opn(f @ R - R @ f)
out["C8_scalar_f_equivariance_error"] = opn(2.5 * np.eye(d) @ R - R @ (2.5 * np.eye(d)))

# ---------------------------------------------------------------- C9
d, p = 8, 4
Q = rand_orth(d)
UA, UB = Q[:, :p].copy(), Q[:, p:].copy()
PA = UA @ UA.T
UA0 = UA.copy()
for _ in range(200):
    g = rng.standard_normal((d, p))
    UA = UA - 0.05 * (PA @ g)
out["C9_projected_step_cross_orthogonality_UA_UB"] = opn(UA.T @ UB)
out["C9_projected_step_span_change"] = opn((np.eye(d) - PA) @ UA)
out["C9_projected_step_orthonormality_defect"] = opn(UA.T @ UA - np.eye(p))
UA = UA0.copy()
for _ in range(200):
    UA = UA - 0.05 * rng.standard_normal((d, p))
out["C9_unprojected_step_cross_orthogonality_UA_UB"] = opn(UA.T @ UB)

# ---------------------------------------------------------------- C10
def cayley(A, dtype):
    n = A.shape[0]
    I = np.eye(n, dtype=dtype)
    return np.linalg.solve((I + A).astype(dtype), (I - A).astype(dtype))


def run_drift(dtype, steps=10000, d=32, scale=0.05, reproject_every=None, seed=7,
              nonskew=0.0):
    """Track D_k = ||U^T U - I|| and the proven recurrence B_{k+1} = (1+e_k) B_k + eps_k.

    e_k   = ||Q_k^T Q_k - I||                       (how far the update is from orthogonal)
    eps_k = ||D_{k+1}-matrix - Q^T D_k-matrix Q||    (new defect created by this step,
                                                      including float rounding in the product)
    Identity: Dmat_{k+1} = Q^T Dmat_k Q + E_k, so D_{k+1} <= ||Q||^2 D_k + eps_k.
    """
    r = np.random.default_rng(seed)
    U = np.eye(d, dtype=dtype)
    Bk = 0.0
    worst_e = worst_eps = 0.0
    violations = 0
    Dk = 0.0
    D1000 = None
    for k in range(1, steps + 1):
        M = r.standard_normal((d, d))
        A = scale * (M - M.T) / 2
        if nonskew:
            N = r.standard_normal((d, d))
            A = A + nonskew * (N + N.T) / 2
        A = A.astype(dtype)
        Qm = cayley(A, dtype)
        Q64 = Qm.astype(np.float64)
        U64 = U.astype(np.float64)
        Dmat_old = U64.T @ U64 - np.eye(d)
        Unew = (U @ Qm).astype(dtype)
        e = opn(Q64.T @ Q64 - np.eye(d))
        Un64 = Unew.astype(np.float64)
        Dmat_new = Un64.T @ Un64 - np.eye(d)
        eps = opn(Dmat_new - Q64.T @ Dmat_old @ Q64)
        Bk = (1 + e) * Bk + eps
        U = Unew
        if reproject_every and k % reproject_every == 0:
            Qr, Rr = np.linalg.qr(U.astype(np.float64))
            U = (Qr * np.sign(np.diag(Rr))).astype(dtype)
            U64 = U.astype(np.float64)
            Bk = opn(U64.T @ U64 - np.eye(d))
        U64 = U.astype(np.float64)
        Dk = opn(U64.T @ U64 - np.eye(d))
        worst_e = max(worst_e, e)
        worst_eps = max(worst_eps, eps)
        if Dk > Bk + 1e-15:
            violations += 1
        if k == 1000:
            D1000 = Dk
    eta = max(worst_e, worst_eps)
    return {"final_defect": float(Dk), "defect_at_1000": float(D1000),
            "max_e": float(worst_e), "max_eps": float(worst_eps),
            "recurrence_bound_at_end": float(Bk),
            "closed_form_bound_(1+eta)^K-1": float((1 + eta) ** steps - 1),
            "bound_violations": int(violations)}

out["C10_float32_no_reprojection"] = run_drift(np.float32)
out["C10_float64_no_reprojection"] = run_drift(np.float64)
out["C10_float32_reproject_every_100"] = run_drift(np.float32, reproject_every=100)
out["C10_float32_nonskew_1e-5"] = run_drift(np.float32, nonskew=1e-5)
out["C10_float32_nonskew_1e-5_reproject_100"] = run_drift(np.float32, nonskew=1e-5, reproject_every=100)

print(json.dumps(out, indent=2))
with open("/home/claude/ophanim_audit/math_audit_results.json", "w") as fh:
    json.dump(out, fh, indent=2)
