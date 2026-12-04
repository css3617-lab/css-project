"""E1 (synthetic) and E2 (WS-DREAM #1 real QoS): ten algorithms, 12 sizes, 30 instances, equal budgets.
Usage: python e1_e2_benchmark.py [syn|ws1|all|extra|5k]
  extra : five additional baselines (PSO-R, GWO-R, WOA-R, ACS, ABC) at 20,000 evaluations (appended to E1/E2)
  5k    : all fifteen methods run independently with a budget of 5,000 evaluations (E1_*_5k / E2_*_5k)"""
import sys
from ipaa.runner import run_jobs, QUICK
from ipaa.common import run_alg
from ipaa.algorithms import ALG_ORDER, EXTRA_ORDER

BUDGET, STEP = (2000, 250) if QUICK else (20000, 250)
INST = 2 if QUICK else 30
SIZES = [(10, 20), (30, 100)] if QUICK else [(n, m) for n in (10, 20, 30, 50) for m in (20, 50, 100)]


def jobs_for(src, algs=ALG_ORDER, budget=BUDGET):
    return [dict(spec=dict(src=src, n=n, m=m, seed=1000 + s), alg=a, budget=budget, step=STEP,
                 run_seed=5000 + s) for (n, m) in SIZES for s in range(INST) for a in algs]


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("syn", "all"):
        run_jobs("E1_synthetic", jobs_for("syn"), run_alg)
    if which in ("ws1", "all"):
        run_jobs("E2_wsdream1", jobs_for("ws1"), run_alg)
    if which in ("extra", "all"):
        run_jobs("E1_synthetic", jobs_for("syn", EXTRA_ORDER), run_alg)
        run_jobs("E2_wsdream1", jobs_for("ws1", EXTRA_ORDER), run_alg)
    if which in ("5k", "all"):
        b5 = 1000 if QUICK else 5000
        run_jobs("E1_synthetic_5k", jobs_for("syn", ALG_ORDER + EXTRA_ORDER, b5), run_alg)
        run_jobs("E2_wsdream1_5k", jobs_for("ws1", ALG_ORDER + EXTRA_ORDER, b5), run_alg)
