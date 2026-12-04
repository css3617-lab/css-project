"""Mixed-integer linear model of the sequential composition problem (E9), solved with HiGHS via SciPy.

Linear parts are exact: response time and cost (sums), throughput (bottleneck: t <= sum_j tp_ij x_ij for every
task) and the SLA violation terms ([.]^+ via slack variables). Probabilistic attributes are products; with
L = sum_ij log(a_ij) x_ij their aggregate is exp(L), which enters the objective with a positive weight. exp is
replaced by its piecewise-linear interpolation on S segments (lambda/SOS2 formulation with binaries). Because exp
is convex, the interpolation lies above it, so the MIP optimum (and HiGHS' dual bound) is an UPPER bound on the
true optimum; the returned plan, re-evaluated with the true fitness, is a feasible LOWER bound.
"""
import time
import numpy as np


def solve(prob, segments=64, time_limit=60.0, threads=1):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    assert prob.workflow is None, "sequential workflows only"
    n, m, K = prob.n, prob.m, len(prob.attrs)
    rng_ = np.maximum(prob.hi - prob.lo, 1e-12)
    nx = n * m
    var = {"x": (0, nx)}
    cur = nx
    pw = {}                                    # prob attributes -> (lam start, z start, breakpoints)
    for k, a in enumerate(prob.attrs):
        if a.kind == "prob":
            lg = np.log(a.v)
            b = np.linspace(lg.min(1).sum(), lg.max(1).sum(), segments + 1)
            pw[k] = (cur, cur + segments + 1, b)
            cur += (segments + 1) + segments
    tvar = {}
    for k, a in enumerate(prob.attrs):
        if a.kind == "bottleneck":
            tvar[k] = cur; cur += 1
    svar = {}
    for k, ub in prob.cons:
        svar[k] = cur; cur += 1
    N = cur
    c = np.zeros(N)                            # milp minimizes -> use negative objective
    const = 0.0
    lb, ubv = np.zeros(N), np.ones(N)
    integ = np.zeros(N)
    integ[:nx] = 1
    dead = ~np.asarray(prob.alive, bool).reshape(-1)
    if dead.any():                              # failed candidates cannot be bound (unless a task has none left)
        ok_task = (~dead.reshape(n, m)).any(1)
        ubv[:nx][dead & np.repeat(ok_task, m)] = 0
    for k, (ls, zs, b) in pw.items():
        integ[zs:zs + segments] = 1
    rows, lo_r, hi_r = [], [], []
    A = lil_matrix((n + 3 * len(pw) + sum(n for _ in tvar) + len(svar) + sum(segments + 1 for _ in pw), N))
    r = 0
    for i in range(n):                         # one candidate per task
        A[r, i * m:(i + 1) * m] = 1; lo_r.append(1); hi_r.append(1); r += 1
    for k, a in enumerate(prob.attrs):
        w, sg = prob.w[k], a.sign
        if a.kind in ("time", "additive"):
            coef = a.v.reshape(-1)             # Q = sum v x
            # N = (Q-lo)/rng ; utility term w*(1-N) if lower better else w*N
            if sg < 0:
                c[:nx] += w * coef / rng_[k]; const += w * (1 + prob.lo[k] / rng_[k])
            else:
                c[:nx] -= w * coef / rng_[k]; const -= w * prob.lo[k] / rng_[k]
        elif a.kind == "bottleneck":
            t = tvar[k]
            lb[t], ubv[t] = a.v.min(), a.v.max()
            for i in range(n):                 # t - sum_j tp_ij x_ij <= 0
                A[r, t] = 1; A[r, i * m:(i + 1) * m] = -a.v[i]; lo_r.append(-np.inf); hi_r.append(0); r += 1
            if sg > 0:
                c[t] -= w / rng_[k]; const -= w * prob.lo[k] / rng_[k]
            else:
                c[t] += w / rng_[k]; const += w * (1 + prob.lo[k] / rng_[k])
        elif a.kind == "prob":
            ls, zs, b = pw[k]
            S = segments
            A[r, ls:ls + S + 1] = 1; lo_r.append(1); hi_r.append(1); r += 1          # sum lambda = 1
            A[r, zs:zs + S] = 1; lo_r.append(1); hi_r.append(1); r += 1              # one active segment
            A[r, ls:ls + S + 1] = b; A[r, :nx] = -np.log(a.v).reshape(-1)            # sum lambda b = L
            lo_r.append(0); hi_r.append(0); r += 1
            for s in range(S + 1):             # lambda_s <= z_{s-1} + z_s
                A[r, ls + s] = 1
                if s - 1 >= 0: A[r, zs + s - 1] = -1
                if s < S: A[r, zs + s] = -1
                lo_r.append(-np.inf); hi_r.append(0); r += 1
            val = np.exp(b)                    # aggregated value at breakpoints
            if sg > 0:
                c[ls:ls + S + 1] -= w * val / rng_[k]; const -= w * prob.lo[k] / rng_[k]
            else:
                c[ls:ls + S + 1] += w * val / rng_[k]; const += w * (1 + prob.lo[k] / rng_[k])
    for k, ub in prob.cons:                    # s >= (Q - ub)/rng, s >= 0 ; objective -lam_c * s
        s = svar[k]
        ubv[s] = np.inf
        a = prob.attrs[k]
        A[r, s] = rng_[k]; A[r, :nx] = -a.v.reshape(-1); lo_r.append(-ub); hi_r.append(np.inf); r += 1
        c[s] += prob.lam_c
    A = A[:r].tocsr()
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, lo_r, hi_r), integrality=integ, bounds=Bounds(lb, ubv),
               options=dict(time_limit=time_limit, disp=False, mip_rel_gap=1e-6))
    dt = time.perf_counter() - t0
    out = dict(status=int(res.status), time=dt, message=str(res.message))
    # objective of the (upper-bounding) MIP = const - c.x ; dual bound likewise
    dual = getattr(res, "mip_dual_bound", None)
    out["ub"] = float(const - dual) if dual is not None and np.isfinite(dual) else None
    if res.x is not None:
        x = res.x[:nx].reshape(n, m).argmax(1)
        saved = prob.evals
        out["fit"] = float(prob.fitness(x[None])[0]); prob.evals = saved
        out["mip_obj"] = float(const - res.fun)
        out["x"] = x.tolist()
    return out
