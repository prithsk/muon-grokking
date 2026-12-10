"""Reproduce Sec 5.1 of 'To Grok Grokking' (ICML 2026 honorable mention).
Defaults: n=100, m=1000, phi ~ N(0, I/m), ||theta*||=1, nu^2=1, lambda=1e-4, eta=1, eps=c=0.01.
GD with weight decay on L_n. Test loss for Gaussian features is exact: ||theta-theta*||^2/m.
"""
import sys
import numpy as np


def run(n=100, m=1000, lam=1e-4, eta=1.0, nu2=1.0, eps=0.01, c=0.01, half=True, seed=0, T=200000):
    rng = np.random.default_rng(seed)
    Phi = rng.standard_normal((n, m)) / np.sqrt(m)
    ts = rng.standard_normal(m); ts /= np.linalg.norm(ts)
    y = Phi @ ts
    th = rng.standard_normal(m) * np.sqrt(nu2)
    k = 0.5 if half else 1.0
    t1, t2 = None, None
    for t in range(T):
        r = Phi @ th - y
        Ln = k * np.mean(r ** 2)
        L = k * np.sum((th - ts) ** 2) / m
        if Ln >= eps:
            t1 = t
        if t2 is None and L <= c:
            t2 = t
            break
        g = (2 * k / n) * Phi.T @ r + lam * th
        th -= eta * g
    lmin = np.linalg.eigvalsh(Phi @ Phi.T).min()
    b_t2 = np.log((m - n) * nu2 / (8 * m * eps)) / (2.02 * eta * lam)
    b_t1 = n * np.log(14 * m * nu2 / eps) / (2 * eta * lam + lmin)
    return t1, t2, b_t1, b_t2


if __name__ == "__main__":
    for half in [True, False]:
        print(f"loss convention: {'1/2 MSE' if half else 'MSE'}")
        for lam in [1e-3, 3e-4, 1e-4]:
            rows = [run(lam=lam, half=half, seed=s) for s in range(3)]
            for t1, t2, bt1, bt2 in rows:
                ok = (t1 is not None and t1 <= bt1) and (t2 is not None and t2 >= bt2)
                print(f"  lam={lam:g}  t1={t1}  (bound <= {bt1:.0f})  t2={t2}  (bound >= {bt2:.0f})  holds={ok}")
