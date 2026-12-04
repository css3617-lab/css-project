"""E9: comparison with a mixed-integer linear programming solver (HiGHS via SciPy) on E1/E2 instances.

The MIP replaces exp(.) of the probabilistic aggregates by its piecewise-linear interpolation (64 segments); its
optimum or dual bound is therefore an upper bound on the true optimum, and the returned plan, re-evaluated with the
true fitness, is a feasible solution. Needs SciPy >= 1.11 (scipy.optimize.milp).
Usage: python e9_mip.py [time_limit_seconds]
"""
import sys
from ipaa.runner import run_jobs, QUICK
from ipaa.common import make_problem

INST = 2 if QUICK else 10
SIZES = [(10, 20), (30, 100)] if QUICK else [(n, m) for n in (10, 20, 30, 50) for m in (20, 50, 100)]


def mip_job(job):
    from ipaa import mip
    p = make_problem(job["spec"])
    return mip.solve(p, segments=job["segments"], time_limit=job["time_limit"], threads=1)


if __name__ == "__main__":
    tl = float(sys.argv[1]) if len(sys.argv) > 1 else (10.0 if QUICK else 60.0)
    jobs = [dict(spec=dict(src=src, n=n, m=m, seed=1000 + s), segments=64, time_limit=tl)
            for src in ("syn", "ws1") for (n, m) in SIZES for s in range(INST)]
    run_jobs("E9_mip", jobs, mip_job)
