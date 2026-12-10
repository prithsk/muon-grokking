"""Next step 2: Section 5.3 of 'To Grok Grokking' (two-layer ReLU, both layers trained),
then Muon (Polar Express) on the hidden weight matrix W.

Paper setup: zero teacher, d=50, n=50, m=1000, nu^2=1, lambda=0.05, eta=1e-4,
a_j ~ N(0,1/m), w_j ~ N(0, nu^2/d I). Input distribution unspecified -> x ~ N(0, I_d).
Loss convention unspecified -> 1/2 mean squared error. Zero teacher => test loss = E[N(x)^2]/2,
estimated on 2000 fresh points.

Verification first: GD must show t1 << t2 and t2 should scale ~ 1/lambda (paper Fig 4).

Prediction for Muon on W, written before running: here n = d = 50, so the train inputs span
all of R^50 and W has no data null space. Grokking comes from the output weights a and W
shrinking under weight decay after the train fit. With decoupled decay, Muon keeps adding a
fixed-size step to W even when the train gradient is tiny, which holds ||W|| up. So Muon
should SLOW grokking unless its lr decays well below eta*lambda*||W||.
Numeric version (written after the GD runs, before any Muon run): GD t2 = 117,800 at lambda=0.05.
If Muon holds ||W|| flat, only a decays, so output ~ (1-eta*lam)^t instead of (1-eta*lam)^2t and
t2 should come out near 2x GD, about 235,000. Floor 1e-6 should land close to GD.
Usage: python3 relu_grok.py <opt> <lam> [eta_muon_floor] [seed]
"""
import sys
import numpy as np
from polar import polar_express


def run(opt="GD", lam=0.05, eta=1e-4, muon_lr0=1e-2, muon_floor=1e-5, tau=200,
        d=50, n=50, m=1000, nu2=1.0, eps=0.01, c=0.01, seed=0, T=2_000_000, every=200):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    Xt = rng.standard_normal((2000, d))
    W = rng.standard_normal((m, d)) * np.sqrt(nu2 / d)
    a = rng.standard_normal(m) / np.sqrt(m)
    t1, t2 = None, None
    for t in range(T):
        H = X @ W.T                      # n x m
        Z = np.maximum(H, 0)
        r = Z @ a                        # zero teacher: residual = output
        if t % every == 0:
            Ln = 0.5 * np.mean(r ** 2)
            Lt = 0.5 * np.mean((np.maximum(Xt @ W.T, 0) @ a) ** 2)
            if Ln >= eps:
                t1 = t
            if Lt <= c:
                t2 = t
                break
        ga = Z.T @ r / n
        gW = ((r[:, None] * (H > 0)) * a[None, :]).T @ X / n   # m x d
        a -= eta * (ga + lam * a)
        if opt == "GD":
            W -= eta * (gW + lam * W)
        else:
            lr = max(muon_lr0 * 0.5 ** (t / tau), muon_floor)
            W = (1 - eta * lam) * W - lr * polar_express(gW, 5)
    return t1, t2


if __name__ == "__main__":
    opt, lam = sys.argv[1], float(sys.argv[2])
    floor = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    print(opt, lam, floor, seed, run(opt, lam, muon_floor=floor, seed=seed), flush=True)
