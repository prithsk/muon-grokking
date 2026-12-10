"""Numpy port of NoahAmsel/PolarExpress (ICLR 2026). Check vs exact SVD polar factor."""
from itertools import repeat
import numpy as np
from coeffs import optimal_composition

PE_COEFFS = optimal_composition(l=1e-3, num_iters=10, degree=5, safety_factor_eps=1e-2, cushion=0.02)
JORDAN = (3.4445, -4.7750, 2.0315)  # Newton-Schulz quintic from Muon (Jordan et al. 2024)


def _iterate(G, coeffs, dtype=np.float32):
    X = G.astype(dtype)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    X = X / (np.linalg.norm(X) * 1.01 + 1e-7)
    for a, b, c in coeffs:
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if tr else X


def polar_express(G, steps):
    hs = PE_COEFFS[:steps] + list(repeat(PE_COEFFS[-1], max(0, steps - len(PE_COEFFS))))
    return _iterate(G, hs)


def newton_schulz(G, steps):
    return _iterate(G, [JORDAN] * steps)


def exact_polar(G):
    U, _, Vt = np.linalg.svd(G.astype(np.float64), full_matrices=False)
    return U @ Vt


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # gradient-like matrices: heavy-tailed spectrum (low-rank + noise), as in the paper's GPT-2 gradients
    shapes = [(256, 256), (512, 128), (768, 3072)]
    print("steps | shape | rel. error PolarExpress | rel. error Newton-Schulz(Jordan)")
    for m, n in shapes:
        k = min(m, n)
        U, _ = np.linalg.qr(rng.standard_normal((m, k)))
        V, _ = np.linalg.qr(rng.standard_normal((n, k)))
        s = np.logspace(0, -3, k)  # condition number 1e3, matches l=1e-3 design point
        G = (U * s) @ V.T
        P = exact_polar(G)
        for steps in [3, 5, 7, 10]:
            e_pe = np.linalg.norm(polar_express(G, steps) - P, 2)
            e_ns = np.linalg.norm(newton_schulz(G, steps) - P, 2)
            print(f"{steps:5d} | {m}x{n} | {e_pe:.4f} | {e_ns:.4f}")
