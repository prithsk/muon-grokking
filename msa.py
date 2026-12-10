"""NeurIPS 2026 best paper: Metric Similarity Analysis (Cayco-Gajic & Pellegrino, arXiv 2603.28764).
No code released and no exact settings in the text, so this is built from the formulas:
  G(p) = J(p)^T J(p), J = Jacobian of the hidden map x -> tanh(W1 x) on M = [-1,1]^2
  d_SR(G, G') = 1 - sqrt(lambda_min / lambda_max), generalized eigenvalues of (G', G)
  MSA = mean of d_SR over a grid of M;  similarity = 1 - MSA
Checks (known answers from the paper's own propositions): MSA(net, rotated net) = 0, MSA(net, scaled net) = 0.
Reproduction target (qualitative, Sec 3.1): Procrustes calls rich and lazy nets near-identical,
MSA calls them different, and same-regime nets across seeds similar.

Cross with Polar Express / Muon. Prediction written before running: Muon's update has spectral
norm lr no matter how small the gradient, so from a small (rich-regime) init it leaves the small-
weight region in a few steps. Its learned geometry should sit closer to the lazy nets than GD's
rich nets do: MSA-sim(Muon, lazy) > MSA-sim(GD-rich, lazy).
"""
import numpy as np
from polar import polar_express

K, H = 6, 100


def data(n, rng):
    X = rng.uniform(-1, 1, (n, 2))
    ang = np.arctan2(X[:, 1], X[:, 0])
    y = ((ang + np.pi) / (2 * np.pi) * K).astype(int) % K
    return X, y


def train(regime, opt, seed, steps=20000):
    rng = np.random.default_rng(seed)
    X, y = data(2000, rng)
    # rich: small init, alpha = 1.  lazy: centered output scaling f = alpha*(net - net_at_init),
    # alpha = 30, lr / alpha^2 (Chizat et al. 2019); W1 moves ~0.5% (checked in a probe).
    alpha = 1.0 if regime == "rich" else 30.0
    s = 0.01 if regime == "rich" else 1.0
    W1 = rng.standard_normal((H, 2)) * s
    W2 = rng.standard_normal((K, H)) * (s if regime == "rich" else 1.0 / np.sqrt(H))
    W1_0 = W1.copy()
    F0 = 0.0 if regime == "rich" else np.tanh(X @ W1.T) @ W2.T
    Y = np.eye(K)[y]
    for t in range(steps):
        Z = np.tanh(X @ W1.T)
        L = alpha * (Z @ W2.T - F0)
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        dL = alpha * (P - Y) / len(X)
        g2 = dL.T @ Z
        g1 = ((dL @ W2) * (1 - Z ** 2)).T @ X
        if opt == "GD":
            W1 -= 0.5 / alpha ** 2 * g1; W2 -= 0.5 / alpha ** 2 * g2
        else:
            lr = max(0.05 * 0.5 ** (t / 2000), 1e-3)
            W1 -= lr * polar_express(g1, 5); W2 -= lr * polar_express(g2, 5)
    Z = np.tanh(X @ W1.T); acc = ((alpha * (Z @ W2.T - F0)).argmax(1) == y).mean()
    move = np.linalg.norm(W1 - W1_0) / np.linalg.norm(W1_0)
    return W1, acc, move


g = np.linspace(-1, 1, 40)
GRID = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)


def metrics(W1):
    D = 1 - np.tanh(GRID @ W1.T) ** 2                 # P x H
    J = D[:, :, None] * W1[None, :, :]                  # P x H x 2
    return np.einsum("phi,phj->pij", J, J) + 1e-12 * np.eye(2)


def msa_sim(W1a, W1b):
    Ga, Gb = metrics(W1a), metrics(W1b)
    lam = np.linalg.eigvals(np.linalg.solve(Ga, Gb)).real
    lam = np.sort(np.clip(lam, 1e-15, None), 1)
    return 1 - np.mean(1 - np.sqrt(lam[:, 0] / lam[:, 1]))


def procrustes_sim(W1a, W1b):
    A = np.tanh(GRID @ W1a.T); B = np.tanh(GRID @ W1b.T)
    A = A - A.mean(0); B = B - B.mean(0)
    return np.linalg.svd(A.T @ B, compute_uv=False).sum() / (np.linalg.norm(A) * np.linalg.norm(B))


if __name__ == "__main__":
    rng = np.random.default_rng(99)
    W = rng.standard_normal((H, 2))
    Q, _ = np.linalg.qr(rng.standard_normal((H, H)))
    # rotation check: hidden map tanh(W1 x) rotated by Q has the same metric; test on the metric directly
    Ga = metrics(W); Gr = np.einsum("phi,phj->pij", *(2 * [np.einsum("hk,pki->phi", Q, (1 - np.tanh(GRID @ W.T) ** 2)[:, :, None] * W[None])]))
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(Ga, Gr)).real, 1)
    print("check rotation  MSA =", round(float(np.mean(1 - np.sqrt(lam[:, 0] / lam[:, 1]))), 6))
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(Ga, 9 * Ga)).real, 1)
    print("check scale x3  MSA =", round(float(np.mean(1 - np.sqrt(lam[:, 0] / lam[:, 1]))), 6))

    nets = {}
    for name, regime, opt in [("GD-rich", "rich", "GD"), ("GD-lazy", "lazy", "GD"), ("Muon-rich-init", "rich", "MUON")]:
        for s in range(3):
            W1, acc, move = train(regime, opt, s)
            nets[(name, s)] = W1
            print(f"{name} seed{s}: train acc {acc:.3f}, relative W1 change {move:.2f}", flush=True)
    names = ["GD-rich", "GD-lazy", "Muon-rich-init"]
    print("\nmean similarity (within group = across seeds, between = all pairs)")
    for i, a in enumerate(names):
        for b in names[i:]:
            pairs = [(x, y) for x in range(3) for y in range(3) if a != b or x < y]
            m = np.mean([msa_sim(nets[(a, x)], nets[(b, y)]) for x, y in pairs])
            p = np.mean([procrustes_sim(nets[(a, x)], nets[(b, y)]) for x, y in pairs])
            print(f"  {a:15s} vs {b:15s}  MSA-sim {m:.3f}   Procrustes-sim {p:.3f}")
