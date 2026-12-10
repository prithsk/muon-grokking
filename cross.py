"""Cross experiment: Muon (Newton-Schulz vs Polar Express vs exact SVD) on the
'To Grok Grokking' ridge setup, made multi-output so the weight is a matrix.

Prediction written BEFORE running:
  - The gradient G = Phi^T R / n lives in the row space of Phi. Any odd matrix
    polynomial G q(G^T G) stays there too. So with DECOUPLED weight decay,
    the null-space part of Theta shrinks only by (1 - eta_wd*lam)^t in every arm,
    and t2 (grokking time) should match plain GD for NS, PE and SVD alike.
  - With COUPLED weight decay (orthogonalize G + lam*Theta), the null-space part
    enters the polar step and gets inflated toward singular value 1.
    t2 should drop, and more so for methods that inflate tiny singular values
    harder: SVD > Polar Express > Newton-Schulz.
"""
import numpy as np
from polar import polar_express, newton_schulz, exact_polar

ORTH = {"NS": lambda G: newton_schulz(G, 5), "PE": lambda G: polar_express(G, 5), "SVD": exact_polar}


def run(opt, wd="decoupled", n=100, m=1000, k=16, lam=1e-4, eta_gd=1.0, eta0=0.1, eta_min=1e-4,
        tau=50, eps=0.01, c=0.01, seed=0, T=40000):
    rng = np.random.default_rng(seed)
    Phi = rng.standard_normal((n, m)) / np.sqrt(m)
    Ts = rng.standard_normal((m, k)); Ts /= np.linalg.norm(Ts, axis=0)
    Y = Phi @ Ts
    Th = rng.standard_normal((m, k))
    t1, t2 = None, None
    for t in range(T):
        R = Phi @ Th - Y
        Ln = 0.5 * np.mean(R ** 2)
        L = 0.5 * np.sum((Th - Ts) ** 2) / (m * k)
        if Ln >= eps:
            t1 = t
        if L <= c:
            t2 = t
            break
        G = Phi.T @ R / n
        if opt == "GD":
            Th -= eta_gd * (G + lam * Th)
            continue
        lr = max(eta0 * 0.5 ** (t / tau), eta_min)
        if wd == "decoupled":
            Th = (1 - eta_gd * lam) * Th - lr * ORTH[opt](G)  # null-space decay matched to GD
        else:  # coupled: weight decay goes through the orthogonalizer
            Th = Th - lr * ORTH[opt](G + lam * Th)
    return t1, t2


if __name__ == "__main__":
    print("arm | weight decay | t1 (train fit) | t2 (test fit = grokked)")
    for opt in ["GD", "NS", "PE", "SVD"]:
        for wd in (["decoupled"] if opt == "GD" else ["decoupled", "coupled"]):
            res = [run(opt, wd, seed=s) for s in range(3)]
            print(f"{opt:3s} | {wd:9s} | {[r[0] for r in res]} | {[r[1] for r in res]}", flush=True)
