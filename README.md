# muon-grokking

Muon groks on the same step as plain GD in ridge regression when weight decay stays out of the Muon step. The Muon update stays in the row space of the data, so only weight decay can shrink the rest of the weights. Weight decay inside the Muon step cuts the grokking time to about 2,200 steps, and the train and test fits land within 20 steps of each other.

This repo crosses three 2026 award papers and checks each paper's own numbers before any new test.

- [The Polar Express](https://arxiv.org/abs/2505.16932), ICLR 2026 honorable mention
- [To Grok Grokking](https://arxiv.org/abs/2601.19791), ICML 2026 honorable mention
- [Geometry-Aware Similarity Metrics](https://arxiv.org/abs/2603.28764), NeurIPS 2026 best paper

All code runs in numpy on 2 CPUs. Each cross-experiment script states its prediction in its header, and I wrote each one before the run.

## Checks against each paper

**Polar Express** (`polar.py`). Polar Express reaches the exact SVD polar factor by step 10 on three test matrices. The Newton-Schulz quintic from Muon stalls near 0.32 error.

| Steps | 256x256 PE | 256x256 NS | 512x128 PE | 512x128 NS | 768x3072 PE | 768x3072 NS |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 0.970 | 0.991 | 0.958 | 0.987 | 0.983 | 0.995 |
| 5 | 0.774 | 0.890 | 0.687 | 0.846 | 0.868 | 0.936 |
| 7 | 0.319 | 0.318 | 0.162 | 0.318 | 0.563 | 0.318 |
| 10 | 0.000 | 0.318 | 0.000 | 0.318 | 0.000 | 0.318 |

**Ridge grokking** (`ridge_grok.py`). My 18 runs land inside the paper's Eq. 8 bounds, and grokking time scales with 1/λ. Setup from Section 5.1, 3 seeds per row, ½ MSE.

| λ | Train fit t1 | t1 upper bound | Grokked t2 | t2 lower bound |
| --- | --- | --- | --- | --- |
| 0.001 | 198 | ~2,900 | 1,937 | 1,198 |
| 0.0003 | 216 | ~2,900 | 6,459 | 3,994 |
| 0.0001 | 222 | ~2,900 | 19,379 | 11,982 |

**Metric similarity analysis** (`msa.py`). The authors released no code, so I built MSA from the formulas. MSA scores a rotated copy and a scaled copy of a net at exactly 0, as the paper's propositions require. Procrustes rates rich and lazy tanh nets at 0.991, and MSA splits them at 0.657, the same direction as the paper's Sec. 3.1.

## Muon on the grokking setup

**Ridge, 16 outputs** (`cross.py`, `coupled_sweep.py`). Steps are means over 3 seeds.

| Optimizer | Weight decay | Train fit t1 | Grokked t2 |
| --- | --- | --- | --- |
| GD | decoupled | 212 | 19,297 |
| Muon, Newton-Schulz | decoupled | 7,527 | 19,298 |
| Muon, Polar Express | decoupled | 5,710 | 19,297 |
| Muon, exact SVD | decoupled | 6,039 | 19,298 |
| Muon, Newton-Schulz | coupled, floor 0.01, λ = 1 | 3,158 | 3,168 |
| Muon, Polar Express | coupled, floor 0.01, λ = 1 | 2,193 | 2,206 |
| Muon, exact SVD | coupled, floor 0.01, λ = 1 | 2,274 | 2,290 |

With coupled decay, the learning rate floor sets grokking time at about 20 divided by the floor. A floor of 0.0001 does not grok within 40,000 steps. Raw sweep output sits in `results/sweep.out`.

**Two-layer ReLU net** (`relu_grok.py`). Section 5.3 setup, 1 seed per run. Muon on the hidden layer fits the train set at least 12 times faster than GD, but it groks about 30% later at any floor I tried.

| Run | λ | Muon lr floor | t1 | t2 |
| --- | --- | --- | --- | --- |
| GD | 0.1 | n/a | 2,400 | 59,000 |
| GD | 0.05 | n/a | 2,400 | 117,800 |
| Muon on W | 0.05 | 0.000001 | under 200 | 153,400 |
| Muon on W | 0.05 | 0.00001 | under 200 | 153,600 |
| Muon on W | 0.05 | 0.0001 | under 200 | 153,200 |

**MSA on Muon nets** (`msa.py`). Muon nets from small init land in their own geometry, apart from both rich and lazy GD nets. Procrustes rates every pair above 0.98 and misses it.

| Pair | MSA similarity | Procrustes similarity |
| --- | --- | --- |
| GD rich vs GD rich | 0.911 | 0.999 |
| GD lazy vs GD lazy | 0.849 | 0.996 |
| Muon vs Muon | 0.783 | 0.995 |
| GD rich vs Muon | 0.747 | 0.995 |
| GD rich vs GD lazy | 0.657 | 0.991 |
| GD lazy vs Muon | 0.613 | 0.981 |

## Run it

```
pip install numpy
python3 polar.py
python3 ridge_grok.py
python3 cross.py
python3 coupled_sweep.py PE 0.01 1
python3 relu_grok.py GD 0.05
python3 msa.py
```

`cross.py` takes about 5 minutes on 2 CPUs. Each `relu_grok.py` run takes 2 to 25 minutes.

## Credits

`coeffs.py` comes from [NoahAmsel/PolarExpress](https://github.com/NoahAmsel/PolarExpress) under the MIT license, with the torch import removed. `polar.py` ports that repo's iteration to numpy.
