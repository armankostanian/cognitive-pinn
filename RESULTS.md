# Results

This file records the **verified** results after a full battery of controls. Earlier claims that
did not survive those controls are listed as **refuted** at the bottom; they must not be used.

## 1. Synthetic validation (theory holds under excitation)

| Test | Result |
|---|---|
| K=2 closed-form parameter recovery (zero noise) | relative error <= 1e-15 |
| K=5 prerequisite-graph recovery | F1 = 1.0 |
| K=5 predictive AUC | 0.717 = oracle ceiling (0.720) |

Under a practice schedule satisfying the excitation conditions of Theorem 1, parameters and
coupling structure are recovered exactly. This confirms the theory numerically.

## 2. Clean real-data accuracy (documented trade-off)

Matched student-level folds; identical keys across models; DeLong significance.

| Dataset | CPINN | DKT | BKT |
|---|---|---|---|
| ASSISTments-2009 | 0.682 | 0.758 | 0.717 |
| ASSISTments-2015 | 0.695 | 0.730 | 0.691 |
| ASSISTments-2017 | 0.607 | 0.697 | 0.627 |

All pairwise differences are statistically significant (DeLong, p ~ 0). Cognitive-PINN is the
weakest predictor — a deliberate cost of the structural constraints that buy identifiability.
Accuracy is **not** a contribution of this work.

## 3. Observational data (Junyi): identifiability degenerates

Cognitive-PINN was trained on a 25k-student subsample of Junyi-2015 (K = 39 topics) **without any
expert prior** (Q_prior = 1), and the recovered parameters were tested against external references.
Unless stated otherwise: fold 0, batched solver, `lambda_ode = 0`, `lambda_l1 = lambda_l2 = 0`,
25 fixed epochs (no early stopping).

### 3.1 The apparent result and why it does not hold

Recovered forgetting rates Lambda correlate strongly with independently measured topic difficulty
(error rate): Spearman rho = 0.83 +- 0.01 across five seeds (partial rho | observation count =
0.78 +- 0.01). Taken alone this looks like successful parameter recovery. **Four controls show it
is not evidence of recovering forgetting.**

| # | Control | Result | Reading |
|---|---|---|---|
| C1 | Shuffle interaction order within student (destroys temporal structure, preserves per-topic frequencies) | rho = 0.829 (vs 0.845 unshuffled) | correlation survives -> Lambda tracks error frequency, not dynamics |
| C2 | Same correlation for a standard BKT baseline | slip: rho = 0.795; guess: rho = -0.699 | a 1994 model reproduces it -> not a property of our model |
| C3 | Retrain on **real elapsed time** (log-compressed, quantised) and correlate Lambda with empirical per-topic forgetting slope | rho = 0.49 +- 0.01, while rho vs difficulty stays 0.79 | Lambda still tracks difficulty first |
| C4 | Same, with real time switched off (interaction index) | rho = 0.504 — **not lower** | real timestamps give no gain |

### 3.2 Structural recovery across seeds

Transfer matrix A vs the expert prerequisite graph e1 (52 edges), edge-AUC over five seeds:
0.534 / 0.552 / 0.576 / 0.581 / 0.609 — **mean 0.567, sd 0.026**. Marginal, seed-sensitive; the
sparse graph e2 gives no significant signal.

### 3.3 Why this happens (structural explanation)

At the practice steady state the model implies, element-wise,

```
k*  ~  A phi / (A phi + Lambda)
```

so Lambda directly sets the predicted response probability per topic. Minimising the data term
therefore *forces* Lambda to absorb the observed per-topic error rate: the correlation with
difficulty is a property of the model's stationary structure, not a discovery about the data.
The genuine forgetting signal does exist in Junyi — accuracy drops from 0.751 (gaps < 1 h) to
0.589 (gaps > 30 days), topic-controlled, Spearman rho = -0.176 within topics — but it lives in
the 2.4% of interactions separated by a day or more and is dominated in the loss by the remaining
97%.

This is exactly what Theorem 1 predicts: without the excitation conditions (rest / single-concept
practice / cross practice), the parameters are not separately identifiable. Observational logs do
not provide that excitation.

## 4. Engineering

| Item | Result |
|---|---|
| Training speedup (architecture iterations) | ~400x |
| Batched solver vs per-student path | predictions bit-exact; gradients ~1e-10; ~245x faster on large data |

## 5. Methodological implication

The standard practice of validating an "interpretable" knowledge-tracing model by correlating a
learned parameter with an external property is **not sufficient evidence of recovery**: here such
a correlation (rho = 0.83) survives destroying the temporal structure of the data and is matched
by a classical BKT baseline. We recommend reporting, at minimum, (i) a shuffle control and
(ii) a simple-baseline control before claiming parameter interpretability.

## Refuted claims (do not use)

- "AUC ~0.82 on ASSISTments-2009" — came from a contaminated preprocessing path (duplicated rows,
  Xiong et al. 2016). Superseded by Section 2.
- "Lambda recovers concept difficulty (rho = 0.92), demonstrating identifiability on real data" —
  the single-run figure was 0.92, the five-seed figure 0.83, and controls C1-C4 show the
  correlation does not evidence recovery of forgetting. Superseded by Section 3.
- "Structure recovery is significant (edge-AUC 0.58, p = 0.025)" — that was a favourable seed;
  across seeds 0.567 +- 0.026, i.e. marginal. Superseded by Section 3.2.

## Reproducibility notes

- ASSISTments-2009 duplicated rows removed before all runs.
- Junyi: 25k-student subsample, seed 42, fold 0; `integrator_step = 0.25`.
- Real-time variant: node times `cumsum(log1p(dt_hours))` quantised to a 0.25 grid with strict
  monotonicity; this keeps the batched solver on a common integer grid.

## Appendix A. Article 3 parallel-scan results

Таблицы ниже воспроизводят сохранённые агрегаты; повторных замеров при подготовке этого раздела не выполняли. GPU-строки относятся к NVIDIA GeForce RTX 5060, PyTorch 2.11.0+cu128. В synthetic spread CSV для e2, e3_L, e3_K и e4 сохранён полный размах min–max, а не IQR.

### Синтетика и алгоритмы scan (GPU, V2)

Источник: [results_gpu_v2.jsonl](parallel_scan/results_gpu_v2.jsonl). Время и размах — агрегаты из исходного файла.

| Опыт | Конфигурация | Метод | Медиана, с | Размах min–max, с | Пик, МБ |
|---|---|---|---:|---:|---:|
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | seq_padded | 0.00352149992 | 0.000717700226 | 25.8779297 |
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | scan_segmented | 0.00365119986 | 0.00340729998 | 42.1386719 |
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | scan_chunked | 0.00520189991 | 0.000715800095 | 50.6845703 |
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | rk4_padded | 2.0369676 | 0.0409698999 | 30.3100586 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | seq_padded | 0.00355579983 | 0.00382800004 | 250.409668 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | scan_segmented | 0.0347217999 | 4.72001266e-05 | 403.760254 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | scan_chunked | 0.00876790006 | 0.00208070013 | 491.819824 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | rk4_padded | 2.3090889 | 0.147975 | 294.701172 |
| e2 | N=100000, K=10, T=10000000, L_max=100, L_mean=100.0 | seq_padded | 0.0205075 | 0.000224700198 | 2498.92041 |
| e2 | N=100000, K=10, T=10000000, L_max=100, L_mean=100.0 | scan_segmented | 0.4092251 | 0.000794399995 | 4034.5542 |
| e2 | N=100000, K=10, T=10000000, L_max=100, L_mean=100.0 | scan_chunked | 0.0826238 | 0.000751500018 | 4890.22119 |
| e3_L | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | seq_padded | 0.00407700008 | 0.00275069987 | 250.409668 |
| e3_L | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | scan_segmented | 0.0347351001 | 0.000238800189 | 403.760254 |
| e3_L | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | scan_chunked | 0.00816789991 | 0.00184030016 | 491.819824 |
| e3_L | N=1000, K=10, T=1000000, L_max=1000, L_mean=1000.0 | seq_padded | 0.0439241 | 0.0256919998 | 249.036621 |
| e3_L | N=1000, K=10, T=1000000, L_max=1000, L_mean=1000.0 | scan_segmented | 0.0354096 | 0.000390199944 | 403.416992 |
| e3_L | N=1000, K=10, T=1000000, L_max=1000, L_mean=1000.0 | scan_chunked | 0.00852939999 | 0.00543310028 | 491.476562 |
| e3_L | N=100, K=10, T=1000000, L_max=10000, L_mean=10000.0 | seq_padded | 0.392123 | 0.0545385999 | 248.897949 |
| e3_L | N=100, K=10, T=1000000, L_max=10000, L_mean=10000.0 | scan_segmented | 0.0360560999 | 0.000194899738 | 403.382324 |
| e3_L | N=100, K=10, T=1000000, L_max=10000, L_mean=10000.0 | scan_chunked | 0.00857149996 | 0.00398220029 | 491.441895 |
| e3_K | N=1000, K=2, T=500000, L_max=500, L_mean=500.0 | seq_padded | 0.0219928999 | 0.00960320001 | 32.4589844 |
| e3_K | N=1000, K=2, T=500000, L_max=500, L_mean=500.0 | scan_segmented | 0.00287209987 | 0.000320499996 | 49.574707 |
| e3_K | N=1000, K=2, T=500000, L_max=500, L_mean=500.0 | scan_chunked | 0.00585980015 | 0.00041930005 | 59.8320312 |
| e3_K | N=1000, K=10, T=500000, L_max=500, L_mean=500.0 | seq_padded | 0.0227345999 | 0.00576719991 | 129.692383 |
| e3_K | N=1000, K=10, T=500000, L_max=500, L_mean=500.0 | scan_segmented | 0.0162191 | 0.00021489989 | 210.530762 |
| e3_K | N=1000, K=10, T=500000, L_max=500, L_mean=500.0 | scan_chunked | 0.00649649999 | 0.00127399992 | 255.092285 |
| e3_K | N=1000, K=50, T=500000, L_max=500, L_mean=500.0 | seq_padded | 0.0199793 | 0.0185073002 | 586.301758 |
| e3_K | N=1000, K=50, T=500000, L_max=500, L_mean=500.0 | scan_segmented | 0.0832128001 | 3.89998313e-05 | 970.683105 |
| e3_K | N=1000, K=50, T=500000, L_max=500, L_mean=500.0 | scan_chunked | 0.0114332 | 0.000432499917 | 1181.55029 |
| e3_K | N=1000, K=100, T=500000, L_max=500, L_mean=500.0 | seq_padded | 0.0179475001 | 0.00562960003 | 1155.47461 |
| e3_K | N=1000, K=100, T=500000, L_max=500, L_mean=500.0 | scan_segmented | 0.1664704 | 0.000357500045 | 1918.22217 |
| e3_K | N=1000, K=100, T=500000, L_max=500, L_mean=500.0 | scan_chunked | 0.0215128998 | 0.000261300243 | 2336.44238 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | seq_padded | 0.0365631001 | 0.0150256001 | 125.368652 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | scan_padded | 0.0338247002 | 0.000281999819 | 273.260742 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | scan_segmented | 0.00311679998 | 0.00126970024 | 101.524902 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | scan_chunked | 0.00753819989 | 0.00473110005 | 107.142578 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | seq_padded | 0.0957565999 | 0.00901439996 | 3159.04199 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | scan_padded | 5.6597804 | 0.1135404 | 7045.89648 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | scan_segmented | 0.0229717998 | 0.000245000003 | 2329.19043 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | scan_chunked | 0.00725389994 | 0.00298269978 | 2387.38086 |
| e5 | N=1000, K=10 | adjoint_hillis | 0.0746334 | 0.000114999944 | 624.698242 |
| e5 | N=1000, K=10 | adjoint_chunked | 0.0197925998 | 0.00555959996 | 712.757812 |
| e5 | N=1000, K=10 | autograd_hillis | 0.163681 | 0.000215000007 | 1937.91504 |
| e5 | N=10000, K=10 | adjoint_hillis | 8.8616805 | 0.0364913999 | 6256.36523 |
| e5 | N=10000, K=10 | adjoint_chunked | 0.3594227 | 0.000959600089 | 7111.02783 |
| e5 | N=10000 | hillis | НЕ ЗАПИСАНО | — | — |
| e9 | T=1000000, B=8, case=uniform_L100 |  | 0.00821249979 | 0.000364299864 | — |
| e9 | T=1000000, B=16, case=uniform_L100 |  | 0.00769510004 | 0.00110280025 | — |
| e9 | T=1000000, B=32, case=uniform_L100 |  | 0.00816219999 | 0.003914 | — |
| e9 | T=1000000, B=64, case=uniform_L100 |  | 0.0111373998 | 0.00159629993 | — |
| e9 | T=1000000, B=128, case=uniform_L100 |  | 0.0176436 | 0.00474200002 | — |
| e9 | T=1000000, B=256, case=uniform_L100 |  | 0.0324591999 | 0.0107038999 | — |
| e9 | T=1000000, B=8, case=uniform_L1000 |  | 0.00802049995 | 0.0002925999 | — |
| e9 | T=1000000, B=16, case=uniform_L1000 |  | 0.00757030002 | 0.000509500038 | — |
| e9 | T=1000000, B=32, case=uniform_L1000 |  | 0.00917930016 | 0.00150110014 | — |
| e9 | T=1000000, B=64, case=uniform_L1000 |  | 0.0113192999 | 0.00161679997 | — |
| e9 | T=1000000, B=128, case=uniform_L1000 |  | 0.0175067999 | 0.00115039991 | — |
| e9 | T=1000000, B=256, case=uniform_L1000 |  | 0.0296455 | 0.00408160011 | — |
| e9 | T=689362, B=8, case=lognormal |  | 0.0057465001 | 0.00202169991 | — |
| e9 | T=689362, B=16, case=lognormal |  | 0.00613650004 | 0.000899000093 | — |
| e9 | T=689362, B=32, case=lognormal |  | 0.00754210004 | 0.000855799997 | — |
| e9 | T=689362, B=64, case=lognormal |  | 0.0105834 | 0.00174360001 | — |
| e9 | T=689362, B=128, case=lognormal |  | 0.0168719999 | 0.00639600004 | — |
| e9 | T=689362, B=256, case=lognormal |  | 0.0291211 | 0.00242109993 | — |

### Синтетика и алгоритмы scan (CPU)

Источник: [results_cpu_v2.jsonl](parallel_scan/results_cpu_v2.jsonl). Время и размах — агрегаты из исходного файла.

| Опыт | Конфигурация | Метод | Медиана, с | Размах min–max, с |
|---|---|---|---:|---:|
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | seq_padded | 0.00754699996 | 0.00214509969 |
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | scan_segmented | 0.0296658 | 0.0011599001 |
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | scan_chunked | 0.0212719 | 0.00452450011 |
| e2 | N=1000, K=10, T=100000, L_max=100, L_mean=100.0 | rk4_padded | 1.4944695 | 0.0172105001 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | seq_padded | 0.0367381999 | 0.011858 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | scan_segmented | 0.5736749 | 0.00924360007 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | scan_chunked | 0.1512289 | 0.0072168 |
| e2 | N=10000, K=10, T=1000000, L_max=100, L_mean=100.0 | rk4_padded | 5.5292245 | 0.1480987 |
| e2 | N=100000, K=10, T=10000000, L_max=100, L_mean=100.0 | seq_padded | 0.4986597 | 0.0146172999 |
| e2 | N=100000, K=10, T=10000000, L_max=100, L_mean=100.0 | scan_segmented | 6.6081304 | 0.0483432999 |
| e2 | N=100000, K=10, T=10000000, L_max=100, L_mean=100.0 | scan_chunked | 2.0747043 | 0.0205715001 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | seq_padded | 0.0655377002 | 0.0307443 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | scan_padded | 0.5662989 | 0.0299351998 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | scan_segmented | 0.0195418 | 0.00170940021 |
| e4 | N=1000, K=10, T=65688, L_max=958, L_mean=65.688 | scan_chunked | 0.0149927 | 0.00134199997 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | seq_padded | 1.1678138 | 0.2394905 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | scan_padded | 17.2137068 | 0.2590643 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | scan_segmented | 0.3933677 | 0.00754320016 |
| e4 | N=10000, K=10, T=678301, L_max=2515, L_mean=67.8301 | scan_chunked | 0.090629 | 0.0119091 |
| e5 | N=1000, K=10 | adjoint_hillis | 1.2639514 | 0.0648331 |
| e5 | N=1000, K=10 | adjoint_chunked | 0.3640303 | 0.00507290009 |
| e5 | N=1000, K=10 | autograd_hillis | 2.7596646 | 0.0160826 |
| e5 | N=10000, K=10 | adjoint_hillis | 14.5740633 | 1.3296379 |
| e5 | N=10000, K=10 | adjoint_chunked | 4.5228303 | 0.0771077999 |
| e5 | N=10000, K=10 | autograd_hillis | 70.2145593 | 3.5811169 |
| e9 | T=1000000, B=8, case=uniform_L100 |  | 0.1905162 | 0.00549770007 |
| e9 | T=1000000, B=16, case=uniform_L100 |  | 0.1713778 | 0.00843709987 |
| e9 | T=1000000, B=32, case=uniform_L100 |  | 0.1468141 | 0.0074765 |
| e9 | T=1000000, B=64, case=uniform_L100 |  | 0.1321229 | 0.00818239991 |
| e9 | T=1000000, B=128, case=uniform_L100 |  | 0.16955 | 0.0163113 |
| e9 | T=1000000, B=256, case=uniform_L100 |  | 0.2040473 | 0.0250094999 |
| e9 | T=1000000, B=8, case=uniform_L1000 |  | 0.2017551 | 0.00429079984 |
| e9 | T=1000000, B=16, case=uniform_L1000 |  | 0.1871739 | 0.0125341001 |
| e9 | T=1000000, B=32, case=uniform_L1000 |  | 0.1599678 | 0.0110245 |
| e9 | T=1000000, B=64, case=uniform_L1000 |  | 0.140296 | 0.00728990021 |
| e9 | T=1000000, B=128, case=uniform_L1000 |  | 0.190792 | 0.0198263999 |
| e9 | T=1000000, B=256, case=uniform_L1000 |  | 0.2337302 | 0.0210265 |
| e9 | T=689362, B=8, case=lognormal |  | 0.1269015 | 0.00455010007 |
| e9 | T=689362, B=16, case=lognormal |  | 0.1205062 | 0.00620259973 |
| e9 | T=689362, B=32, case=lognormal |  | 0.0979746999 | 0.0101084001 |
| e9 | T=689362, B=64, case=lognormal |  | 0.0995290999 | 0.00384890009 |
| e9 | T=689362, B=128, case=lognormal |  | 0.1331473 | 0.0208804999 |
| e9 | T=689362, B=256, case=lognormal |  | 0.1930063 | 0.0163666999 |

### e6: прямая оценка по узлам квадратуры (GPU)

Источник: [results_gpu.jsonl](parallel_scan/results_gpu.jsonl). Время и размах — агрегаты из исходного файла.

| Опыт | Конфигурация | Метод | Медиана, с | Размах min–max, с | Пик, МБ |
|---|---|---|---:|---:|---:|
| e6 | N=100, Q=9, T_per_learner=20 |  | 0.00253170007 | 0.000204100041 | 1.59130859 |
| e6 | N=100, Q=81, T_per_learner=20 |  | 0.00322040007 | 0.000142100034 | 14.2802734 |
| e6 | N=100, Q=625, T_per_learner=20 |  | 0.00689129997 | 5.49000688e-05 | 113.857422 |
| e6 | N=1000, Q=9, T_per_learner=20 |  | 0.00296259997 | 0.000412299763 | 16.2260742 |
| e6 | N=1000, Q=81, T_per_learner=20 |  | 0.0103823999 | 5.87999821e-05 | 142.757324 |
| e6 | N=1000, Q=625, T_per_learner=20 |  | 0.1100178 | 0.000615300145 | 1108.76904 |
| e6 | N=10000, Q=9, T_per_learner=20 |  | 0.0120323 | 5.35999425e-05 | 159.68457 |
| e6 | N=10000, Q=81, T_per_learner=20 |  | 0.1444131 | 0.000666700071 | 1432.26758 |

### Junyi: агрегированные времена и память

Источник: [junyi_v2_summary.csv](parallel_scan/junyi_v2_summary.csv). Время и размах — агрегаты из исходного файла.

| Метод | Проход | Медиана, с | IQR, с | Пиковая память, МБ |
|---|---|---:|---:|---:|
| rk4 | forward | 17.1003424 | 0.0530876999 | 775.408203 |
| rk4 | forward_backward | 32.1149398 | 0.0749492999 | 5513.82275 |
| seq_i | forward | 0.0479741001 | 0.00296159997 | 1610.34619 |
| seq_i | forward_backward | 0.9080142 | 0.00329470006 | 2542.96289 |
| seq_ii | forward | 0.0399235 | 0.000214600004 | 3463.97314 |
| seq_ii | forward_backward | 5.458413 | 0.00116070034 | 4889.11621 |
| hillis | forward | 0.1492171 | 6.29993156e-06 | 1612.26123 |
| hillis | forward_backward | 0.4751942 | 0.000820600195 | 3117.05615 |
| chunked_B16 | forward | 0.0382627998 | 9.07001086e-05 | 1970.30518 |
| chunked_B16 | forward_backward | 0.2539821 | 0.000835699961 | 3475.75635 |
| chunked_B32 | forward | 0.0325481002 | 3.34999058e-05 | 1942.25146 |
| chunked_B32 | forward_backward | 0.2424566 | 0.000147799961 | 3447.04639 |
| chunked_B64 | forward | 0.0317879 | 0.00023330003 | 1928.22021 |
| chunked_B64 | forward_backward | 0.2393235 | 0.00275280024 | 3433.64014 |

e6 измеряет прямую оценку целевой функции на заданном Q; в этом замере нет поиска моды и построения гессиана. `junyi_v2_summary.csv` содержит только агрегированные строки по методу и проходу, без записей учащихся; протокол исходного запуска — один прогрев и пять замеренных повторов. Исходная таблица повторов не включена.
