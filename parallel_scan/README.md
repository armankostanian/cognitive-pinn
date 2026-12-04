# Parallel scan for dissipative learning dynamics

This directory contains the parallel prefix algorithms and aggregated results prepared for Article 3.

## What is implemented

- A segmented parallel scan for the affine recurrence that represents exact discrete-time state updates.
- A hybrid blocked scan: sequential work inside blocks and a parallel scan across block summaries.
- A memory-efficient adjoint backward pass.
- NumPy reference implementations and small CPU/GPU correctness tests.

The implementation is in scan_torch.py; reference implementations are in ref_numpy.py and chunked_ref.py.

## Reproduce the lightweight checks

Install the requirements listed in requirements.txt, then run:

    python -m pytest -q tests/

Run a small synthetic CPU benchmark with:

    python bench.py --exp e2 --device cpu --out results_cpu_local.jsonl

The complete GPU benchmark is intended for a CUDA device:

    python bench.py --exp e2,e3_L,e3_K,e4 --device cuda --out results_gpu_local.jsonl

These commands create new output files in the current directory. Junyi learner data are not included. Источник набора данных: Junyi Academy Math Practicing Log (to Jan. 2015), PSLC DataShop, https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198; описание: Chang H.-S., Hsu H.-J., Chen K.-T. Modeling Exercise Relationships in E-Learning: A Unified Approach. Proceedings of EDM 2015, pp. 532–535. Данные в репозиторий не включены.

## Versions and provenance

- The lightweight CPU tests passed with Python 3.12.13, PyTorch 2.8.0, NumPy 2.0.2, and pytest 9.2.0. The test log is kept outside this publication tree.
- Saved GPU aggregates were produced on an NVIDIA GeForce RTX 5060 with PyTorch 2.11.0+cu128.
- GPU aggregates are historical results from that machine; they were not rerun here.
- Junyi timing uses one warmup and five measured repetitions according to the saved Junyi benchmark script. junyi_v2_summary.csv contains aggregated values only.
- Synthetic spread_s values are min–max ranges, not interquartile ranges.
- The e6 timing measures a direct quadrature-node objective only. It does not include mode search or Hessian construction.
- The device fine-tuning experiment used the Hillis–Steele scan with one CPU thread on an Intel Core i5-12400F and a history length of 200. The block parameter does not apply to that scan path.

The GPU and device experiment details above are transcribed from the saved result aggregates and experiment code/configuration. See results_gpu_v2.jsonl, results_cpu_v2.jsonl, results_gpu.jsonl, synth_spread.csv, and junyi_v2_summary.csv.
