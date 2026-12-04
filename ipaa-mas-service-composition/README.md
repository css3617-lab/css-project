# Pheromone-retaining multi-agent QoS-aware service composition (IPAA)

Repository folder: https://github.com/css3617-lab/css-project/tree/main/ipaa-mas-service-composition

Code, data pointers and complete result files for the manuscript

> S. Cho, Y. Lee and W.-S. Kim, *Pheromone-Retaining Multi-Agent Adaptation for QoS-Aware Service Composition:
> Evaluation on Real QoS Traces With Exact Bounds*, submitted to *IEEE Access*.

The repository contains

* `ipaa/` – composition model (sequential and structured workflows, synthetic and WS-DREAM QoS), fifteen optimizers
  under a common evaluation budget (RS, GA, DE, SA, PSO, GWO, WOA, MMAS, PSO–ACO relay, IPAA, and the restart
  variants PSO-R, GWO-R, WOA-R, Ant Colony System and Artificial Bee Colony), exhaustive enumeration, a mixed-integer
  linear model (`ipaa/mip.py`), resumable parallel runner and WS-DREAM loaders;
* `e1_e2_benchmark.py` … `e9_mip.py` – the experiments of the paper;
* `results/` – the raw JSON-lines output of every run reported in the paper;
* `analysis/make_tables_figures.py` – regenerates all statistics, LaTeX tables and figures from `results/`.

## Experiments

| Script | Paper | Content |
|---|---|---|
| `e1_e2_benchmark.py` | E1, E2 | synthetic and WS-DREAM #1 QoS, n ∈ {10,20,30,50}, m ∈ {20,50,100}, 30 instances; modes `syn`, `ws1` (core methods, 20,000 evaluations), `extra` (five additional baselines), `5k` (all methods, independent runs with 5,000 evaluations) |
| `e3_exact.py` | E3 | comparison with exact optima obtained by enumerating all mⁿ plans (up to 1.68 × 10⁷) |
| `e4_structured.py` | E4 | random series–parallel workflows with exclusive choices and loops |
| `e5_sensitivity.py` | E5 | one-at-a-time sensitivity and ablation of IPAA; mode `5k` re-runs the ablation with an independent 5,000-evaluation budget |
| `e6_largescale.py` | E6 | up to 100 tasks × 1,000 candidates, 50,000 evaluations, run time |
| `e7_dynamic.py` | E7 | runtime adaptation (synthetic drift/failures/bursts, failure-rate sweep, trace-driven WS-DREAM #2 replay) with eight strategies, including warm-started MMAS and re-optimization seeded only with the current plan |
| `e7_mip.py` | E7 | centralized re-optimization with the MIP solver (10 s per event) on the E7a/E7c traces |
| `e7c_diagnostics.py` | E7c | failure-episode lengths and the effect of transient failures on local repair |
| `e8_negotiation.py` | E8 | concurrent requests with capacity-limited services (selfish, FCFS, loss bids, slack bids, centralized joint) |
| `e9_mip.py` | E9 | MIP upper bounds and solutions (HiGHS via SciPy, 60 s limit) on 10 E1/E2 instances per size |

## Running

```bash
pip install -r requirements.txt
python download_data.py          # WS-DREAM dataset #2 from Zenodo (needed only for E7c)
bash run_all.sh                  # or run_all.bat on Windows; every experiment resumes if interrupted
python analysis/make_tables_figures.py out results
```

Run all commands from inside this folder. `e9_mip.py` and `e7_mip.py` need SciPy ≥ 1.11 (`scipy.optimize.milp`).
Environment variables: `IPAA_WORKERS` (number of processes, default CPU count − 1) and `IPAA_QUICK=1`
(a few-minute smoke test with tiny settings; its results are not those of the paper).
All instances and runs are seeded. The results in `results/` were produced on an Ubuntu 22.04 virtual machine with
2 vCPUs and 3 GB RAM (Python 3.10, NumPy 2.2; SciPy 1.18 under Python 3.13 for E9) using two worker processes; the
MIP re-optimization runs of `e7_mip.py` were executed on a cloud virtual machine with 2 vCPUs. Run times are
comparable only between methods.

## Data

* **WS-DREAM dataset #1** (339 users × 5,825 services; response time and throughput) is included in
  `data/wsdream1/` under its MIT License.
* **WS-DREAM dataset #2** (142 users × 4,500 services × 64 time slices) is not redistributed because of its size;
  `download_data.py` fetches it from Zenodo (record 1133476), or place `rtdata.txt` and `tpdata.txt` in `data/wsdream2/`.
* Please cite Z. Zheng, Y. Zhang and M. R. Lyu, "Investigating QoS of real-world Web services",
  *IEEE Transactions on Services Computing* 7(1):32–39, 2014, when using the WS-DREAM data.
* WS-DREAM contains no prices; costs are synthetic and correlated with observed quality (see the paper).

## License

Code: MIT (see `LICENSE`). WS-DREAM data: MIT, © 2016 WS-DREAM, CUHK.
