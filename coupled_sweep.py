"""Next step 1: does ANY coupled-decay setting grok? Grid over lr floor and lambda.
Prediction before running: coupled decay only works when lr_floor is big enough to move the
~120-norm null-space part within 40k steps (lr_floor >= ~1e-3) AND lambda*Theta dominates G.
Then t2 might beat GD's 19,297. Too big a floor may keep test loss noisy above 0.01.
Usage: python3 coupled_sweep.py <method> <eta_min> <lam>
"""
import sys
from cross import run

method, eta_min, lam = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
t1, t2 = run(method, "coupled", lam=lam, eta_min=eta_min, seed=0, T=40000)
print(f"{method} eta_min={eta_min:g} lam={lam:g} t1={t1} t2={t2}", flush=True)
