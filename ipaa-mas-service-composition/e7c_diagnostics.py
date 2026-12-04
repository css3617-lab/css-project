"""Diagnostics for E7c (WS-DREAM #2 replay): why can local repair or a cold restart end below the static plan?

For every trace it reports (i) how long failures of the services in the pool last (missing or timed-out
measurements), (ii) the cause of every non-compliant slice of the static plan (failed service vs. SLA bound), and
(iii) for local repair, the slices in which the repaired plan is non-compliant while the original plan would have
been compliant ("regret slices"), i.e. the cost of permanently replacing a service after a transient failure.
"""
import json, os
import numpy as np
from e7_dynamic import env_ws2, opt, apply, ok, B_FULL
from ipaa.runner import RES, QUICK


def runs(alive):
    """lengths of consecutive failure runs along the time axis, pooled over services"""
    out = []
    a = ~alive                                         # (T, n, m) failure indicator
    T = a.shape[0]
    flat = a.reshape(T, -1)
    for j in range(flat.shape[1]):
        c = 0
        for t in range(T):
            if flat[t, j]:
                c += 1
            elif c:
                out.append(c); c = 0
        if c:
            out.append(c)
    return out


def diag(seed):
    rng = np.random.default_rng(9000 + seed)
    p, traj = env_ws2(seed)
    apply(p, traj[0])
    x0 = opt(p, B_FULL, rng).bx.copy()
    alive = np.stack([st["alive"] for st in traj])
    bound = alive[:, np.arange(p.n), x0]                  # (T, n) for the static plan's services
    rl_all = runs(alive)
    stat = dict(dead=0, sla=0, ok=0)
    x = x0.copy(); regret = 0; repairs = 0; transient_repairs = 0
    for t, st in enumerate(traj):
        apply(p, st)
        f0, _ = ok(p, x0)
        u, v, d = p.utility(x0[None])
        if f0: stat["ok"] += 1
        elif d[0]: stat["dead"] += 1
        else: stat["sla"] += 1
        feas, _ = ok(p, x)
        if not feas:                                     # local repair (stage 1 only), as in E7
            for i in np.where(~p.alive[np.arange(p.n), x])[0]:
                repairs += 1
                orig = x[i]
                back = t + 1 < len(traj) and traj[t + 1]["alive"][i, orig]
                transient_repairs += int(back)
                Y = np.repeat(x[None], p.m, 0); Y[:, i] = np.arange(p.m)
                x = Y[int(np.argmax(p.fitness(Y)))].copy()
            feas, _ = ok(p, x)
        regret += int((not feas) and f0)
    return dict(seed=seed, runs=np.bincount(np.minimum(rl_all, 10), minlength=11).tolist(),
                static=stat, repairs=repairs, transient_repairs=transient_repairs, regret=regret, T=len(traj))


if __name__ == "__main__":
    out = [diag(s) for s in range(2 if QUICK else 30)]
    with open(os.path.join(RES, "E7c_diagnostics.json"), "w") as fh:
        json.dump(out, fh)
    rl = np.sum([o["runs"] for o in out], 0)
    print("failure-run length histogram (1..9, >=10):", rl[1:].tolist(), " share of 1-slice failures:", rl[1] / rl[1:].sum())
    print("static non-compliant slices: dead", sum(o["static"]["dead"] for o in out), " SLA", sum(o["static"]["sla"] for o in out))
    print("local repairs", sum(o["repairs"] for o in out), " of which the failed service was back in the next slice",
          sum(o["transient_repairs"] for o in out), " regret slices", sum(o["regret"] for o in out))
