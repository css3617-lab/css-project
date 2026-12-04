"""E7 reference strategy: centralized re-optimization with a MIP solver (HiGHS via SciPy, 10 s limit per event).

Same traces, seeds, triggers and initial plan as e7_dynamic.py; results go to results/E7_mip_reopt.jsonl.
Each trace can take several minutes (up to 10 s per adaptation event).
"""
from e7_dynamic import simulate
from ipaa.runner import run_jobs, QUICK

if __name__ == "__main__":
    R = 2 if QUICK else 30
    jobs = [dict(env="syn", seed=s, strategy="Centralized MIP re-opt.") for s in range(R)]
    jobs += [dict(env="ws2", seed=s, strategy="Centralized MIP re-opt.") for s in range(R)]
    run_jobs("E7_mip_reopt", jobs, simulate)
