"""Statistics, LaTeX tables and figures of the revised manuscript (IEEE Access version).

Usage: python make_tables_figures.py OUTDIR [RESULTS_DIR]
Reads results/*.jsonl written by the experiment scripts and writes tab_*.tex, fig_*.pdf and numbers.json.
Effect size: paired probability of superiority PS = P(IPAA > X) + 0.5 P(tie) over matched instances
(0.5 = no effect; Vargha-Delaney thresholds 0.56 / 0.64 / 0.71 for small / medium / large).
"""
import json, collections, os, sys
import numpy as np
from scipy.stats import wilcoxon, rankdata, friedmanchisquare, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
RES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
CORE = ["RS", "GA", "DE", "SA", "PSO", "GWO", "WOA", "ACO", "PSO-ACO", "IPAA"]
EXTRA = ["PSO-R", "GWO-R", "WOA-R", "ACS", "ABC"]
LAB = {"ACO": "MMAS"}
lab = lambda a: LAB.get(a, a)
STEP = 250
NUM = {}


def load(n):
    return [json.loads(l) for l in open(os.path.join(RES, n + ".jsonl")) if l.strip()]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps)
    adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj


def wil(a, b):
    return 1.0 if np.allclose(a, b) else float(wilcoxon(a, b).pvalue)


def ps_eff(a, b):
    return float(np.mean(a > b + 1e-12) + 0.5 * np.mean(np.abs(a - b) <= 1e-12))


def marks(M, ctrl=-1):
    c = M[:, ctrl]; ps, dirs = [], []
    for i in range(M.shape[1] - 1):
        ps.append(wil(c, M[:, i])); dirs.append(np.sign(c.mean() - M[:, i].mean()))
    adj = holm(ps)
    return ["$\\approx$" if p >= 0.05 else ("$+$" if d > 0 else "$-$") for p, d in zip(adj, dirs)], adj


def friedman_holm(Mall):
    N, k = Mall.shape
    R = np.array([rankdata(-row) for row in Mall]).mean(0)
    se = np.sqrt(k * (k + 1) / (6 * N))
    z = (R[:-1] - R[-1]) / se
    p = 2 * (1 - norm.cdf(np.abs(z)))
    return R, holm(p), friedmanchisquare(*Mall.T).pvalue


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def matrices(R, algs, idx=-1, key=("n", "m")):
    D = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in R:
        j = r["_job"]; s = j["spec"]
        if j["alg"] in algs:
            D[tuple(s[k] for k in key)][j["alg"]][s["seed"]] = r["curve"][idx] if idx is not None else r["fit"]
    out = {}
    for sz in sorted(D):
        seeds = sorted(D[sz]["IPAA"])
        out[sz] = np.array([[D[sz][a][s] for a in algs] for s in seeds])
    return out


def block(lines, Ms, algs, title):
    lines.append(f"\\multicolumn{{{len(algs)+1}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
    wins = collections.Counter()
    for sz, M in Ms.items():
        mu = M.mean(0); best = mu.max(); mk, _ = marks(M)
        cells = []
        for i, a in enumerate(algs):
            s = f"{mu[i]:.4f}"
            if abs(mu[i] - best) < 5e-5:
                s = "\\textbf{" + s + "}"
            if i < len(algs) - 1:
                s += mk[i]; wins[(a, mk[i])] += 1
            cells.append(s)
        lines.append(f"{sz[0]}$\\times${sz[1]} & " + " & ".join(cells) + " \\\\")
    Mall = np.concatenate(list(Ms.values()))
    Rk, ph, pf = friedman_holm(Mall)
    PS = [ps_eff(Mall[:, -1], Mall[:, i]) for i in range(len(algs) - 1)]
    lines.append("\\cmidrule(l){2-" + str(len(algs) + 1) + "}")
    lines.append("$+/\\approx/-$ & " + " & ".join(f"{wins[(a,'$+$')]}/{wins[(a,'$\\approx$')]}/{wins[(a,'$-$')]}" for a in algs[:-1]) + " & -- \\\\")
    lines.append("Avg.\\ rank & " + " & ".join(f"{x:.2f}" for x in Rk) + " \\\\")
    lines.append("Holm $p$ & " + " & ".join(fp(p) for p in ph) + " & -- \\\\")
    lines.append("PS & " + " & ".join(f"{x:.2f}" for x in PS) + " & -- \\\\")
    return dict(rank=dict(zip(algs, Rk.round(3).tolist())), holm=dict(zip(algs[:-1], ph.tolist())), friedman_p=pf,
                ps=dict(zip(algs[:-1], PS)), wins={f"{a}{t}": c for (a, t), c in wins.items()},
                means={f"{k[0]}x{k[1]}": dict(zip(algs, M.mean(0).round(4).tolist())) for k, M in Ms.items()},
                grand=dict(zip(algs, Mall.mean(0).round(4).tolist())))


NOTE = ("Mean best penalized fitness over 30 instances; bold: best mean in the row. Marks: Wilcoxon signed-rank test of "
        "IPAA against each method with Holm correction ($\\alpha=0.05$); $+$ IPAA significantly better, $\\approx$ no "
        "significant difference, $-$ IPAA significantly worse. Avg.\\ rank and Holm $p$: Friedman ranks over all 360 "
        "instances and Holm-adjusted post-hoc $p$-values with IPAA as control. PS: probability that IPAA beats the method "
        "on a paired instance (0.5 = no effect; 0.56/0.64/0.71 = small/medium/large). The 5{,}000-evaluation rows are "
        "independent runs with a budget of 5{,}000.")


def bench_table(name, title, label, R20, R5):
    lines = ["\\begin{table*}[!t]\\centering\\scriptsize", f"\\caption{{{title}}}\\label{{{label}}}",
             "\\setlength{\\tabcolsep}{2.4pt}", "\\begin{tabular}{@{}l" + "r" * len(CORE) + "@{}}\\toprule",
             "$n\\times m$ & " + " & ".join(lab(a) for a in CORE) + " \\\\\\midrule"]
    summ = {}
    summ[5000] = block(lines, matrices(R5, CORE), CORE, "Budget 5{,}000 evaluations (independent runs)")
    lines.append("\\midrule")
    summ[20000] = block(lines, matrices(R20, CORE), CORE, "Budget 20{,}000 evaluations")
    lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize " + NOTE + "}", "\\end{table*}"]
    open(f"{OUT}/{name}.tex", "w").write("\n".join(lines))
    return summ


E1, E2 = load("E1_synthetic"), load("E2_wsdream1")
E1k, E2k = load("E1_synthetic_5k"), load("E2_wsdream1_5k")
NUM["E1"] = bench_table("tab_e1", "Synthetic benchmark (E1): sequential workflows, correlated synthetic QoS.", "tab:e1", E1, E1k)
NUM["E2"] = bench_table("tab_e2", "Real-QoS benchmark (E2): sequential workflows on WS-DREAM dataset \\#1.", "tab:e2", E2, E2k)

# ------------------------------------------------------------------ additional baselines (compact)
ADD = EXTRA + ["ACO", "IPAA"]
lines = ["\\begin{table}[!t]\\centering\\scriptsize",
         "\\caption{Additional baselines on the E1/E2 instances: restart variants of the encoding-based swarms, Ant Colony "
         "System and Artificial Bee Colony, compared with MMAS and IPAA (360 instances per block).}\\label{tab:extra}",
         "\\setlength{\\tabcolsep}{2.2pt}", "\\begin{tabular}{@{}l" + "r" * len(ADD) + "@{}}\\toprule",
         " & " + " & ".join(lab(a) for a in ADD) + " \\\\\\midrule"]
ex = {}
for src, R5, R20, tit in (("syn", E1k, E1, "Synthetic"), ("ws1", E2k, E2, "WS-DREAM \\#1")):
    for b, R in ((5000, R5), (20000, R20)):
        Ms = matrices(R, ADD)
        Mall = np.concatenate(list(Ms.values()))
        Rk, ph, _ = friedman_holm(Mall)
        wins = collections.Counter()
        for M in Ms.values():
            mk, _ = marks(M)
            for a, k in zip(ADD[:-1], mk):
                wins[(a, k)] += 1
        PS = [ps_eff(Mall[:, -1], Mall[:, i]) for i in range(len(ADD) - 1)]
        lines.append(f"\\multicolumn{{{len(ADD)+1}}}{{@{{}}l}}{{\\textit{{{tit}, {b:,} evaluations}}}} \\\\".replace(",", "{,}", 1) if False else
                     f"\\multicolumn{{{len(ADD)+1}}}{{@{{}}l}}{{\\textit{{{tit}, {b//1000}k evaluations}}}} \\\\")
        mu = Mall.mean(0); best = mu.max()
        lines.append("Mean & " + " & ".join(("\\textbf{%.4f}" if abs(x - best) < 5e-5 else "%.4f") % x for x in mu) + " \\\\")
        lines.append("Avg.\\ rank & " + " & ".join(f"{x:.2f}" for x in Rk) + " \\\\")
        lines.append("$+/\\approx/-$ & " + " & ".join(f"{wins[(a,'$+$')]}/{wins[(a,'$\\approx$')]}/{wins[(a,'$-$')]}" for a in ADD[:-1]) + " & -- \\\\")
        lines.append("PS & " + " & ".join(f"{x:.2f}" for x in PS) + " & -- \\\\")
        ex[f"{src}|{b}"] = dict(mean=dict(zip(ADD, mu.round(4).tolist())), rank=dict(zip(ADD, Rk.round(3).tolist())),
                                holm=dict(zip(ADD[:-1], ph.tolist())), ps=dict(zip(ADD[:-1], PS)),
                                wins={f"{a}{t}": c for (a, t), c in wins.items()})
        if not (src == "ws1" and b == 20000):
            lines.append("\\midrule")
lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\linewidth}{\\scriptsize Avg.\\ rank: Friedman ranks among the seven methods. "
          "$+/\\approx/-$: number of the 12 sizes on which IPAA is significantly better / not different / worse (Wilcoxon, Holm). PS as in Table~\\ref{tab:e1}.}",
          "\\end{table}"]
open(f"{OUT}/tab_extra.tex", "w").write("\n".join(lines))
NUM["extra"] = ex

# feasibility, hand-over point, run time
for nm, R in (("E1", E1), ("E2", E2), ("E1_5k", E1k), ("E2_5k", E2k)):
    fe = collections.defaultdict(list); sw = []; tm = collections.defaultdict(list)
    for r in R:
        j = r["_job"]; fe[j["alg"]].append(r["feasible"]); tm[j["alg"]].append(r["time"])
        if j["alg"] == "IPAA":
            sw.append(r["switch"])
    sw = np.array(sw, float); B = R[0]["_job"]["budget"]
    NUM[nm + "_feas"] = {a: float(np.mean(v)) for a, v in fe.items()}
    NUM[nm + "_time"] = {a: float(np.mean(v)) for a, v in tm.items()}
    NUM[nm + "_switch"] = dict(mean=float(sw.mean()), median=float(np.median(sw)), max=float(sw.max()), share=float(sw.mean() / B))

# ------------------------------------------------------------------ figures: convergence
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300})
COL = {"RS": "#9e9e9e", "GA": "#e69f00", "DE": "#8c564b", "SA": "#7f7f7f", "PSO": "#56b4e9", "GWO": "#0072b2",
       "WOA": "#17becf", "ACO": "#009e73", "PSO-ACO": "#cc79a7", "IPAA": "#d55e00", "ACS": "#000000"}
LS = {"GA": "-.", "DE": ":", "SA": ":", "PSO": "--", "GWO": "-", "WOA": "--", "ACO": "-", "PSO-ACO": (0, (5, 1, 1, 1)), "IPAA": "-", "ACS": ":"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, (R, tt) in zip(axes, ((E1, "Synthetic, $n=50$, $m=100$"), (E2, "WS-DREAM #1, $n=50$, $m=100$"))):
    for a in CORE[1:] + ["ACS"]:
        C = np.array([r["curve"] for r in R if r["_job"]["alg"] == a and r["_job"]["spec"]["n"] == 50 and r["_job"]["spec"]["m"] == 100])
        x = np.arange(1, C.shape[1] + 1) * STEP
        ax.plot(x, C.mean(0), color=COL[a], ls=LS[a], lw=1.7 if a == "IPAA" else 1.0, label=lab(a))
    ax.set_title(tt, fontsize=8); ax.set_xlabel("Fitness evaluations"); ax.grid(alpha=0.25, lw=0.4)
    ax.set_xticks([0, 5000, 10000, 15000, 20000]); ax.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
axes[0].set_ylabel("Best fitness (mean of 30)")
axes[0].set_ylim(0.25, None); axes[1].set_ylim(0.55, None)
axes[1].legend(ncol=3, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_convergence.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ E3 exact optimum (unchanged experiment)
OPT = {(r["_job"]["spec"]["src"], r["_job"]["spec"]["n"], r["_job"]["spec"]["m"], r["_job"]["spec"]["seed"]): r for r in load("E3_optimum")}
E3 = collections.defaultdict(lambda: collections.defaultdict(list))
for r in load("E3_algorithms"):
    s = r["_job"]["spec"]; k = (s["src"], s["n"], s["m"], s["seed"]); opt = OPT[k]["opt"]
    for b in (2000, 5000):
        f = r["curve"][b // STEP - 1]
        E3[(s["src"], s["n"], s["m"], b)][r["_job"]["alg"]].append((abs(f - opt) < 2e-6, (opt - f) / abs(opt) * 100))
A3L = CORE[1:]
lines = ["\\begin{table*}[!t]\\centering\\scriptsize",
         "\\caption{Comparison with the exact optimum obtained by exhaustive enumeration (E3): share of runs that found the optimal composition (\\%) and, in parentheses, mean gap to the optimum (\\%) after 5{,}000 evaluations.}\\label{tab:e3}",
         "\\setlength{\\tabcolsep}{2.2pt}", "\\begin{tabular}{@{}llr" + "c" * len(A3L) + "@{}}\\toprule",
         "QoS & $n\\times m$ & $m^n$ & " + " & ".join(lab(a) for a in A3L) + " \\\\\\midrule"]
e3num = {}
for src, tit in (("syn", "Synthetic"), ("ws1", "WS-DREAM")):
    first = True
    for (n, m) in [(5, 12), (6, 10), (6, 15), (7, 10), (8, 8)]:
        d = E3[(src, n, m, 5000)]
        hit = {a: 100 * np.mean([h for h, _ in d[a]]) for a in A3L}
        gap = {a: np.mean([g for _, g in d[a]]) for a in A3L}
        besth = max(hit.values())
        cells = [("\\textbf{%s}" if abs(hit[a] - besth) < 1e-9 else "%s") % f"{hit[a]:.0f} ({gap[a]:.2f})" for a in A3L]
        lines.append((tit if first else "") + f" & {n}$\\times${m} & {m**n:,} & ".replace(",", "{,}") + " & ".join(cells) + " \\\\")
        first = False
        e3num[f"{src}|{n}x{m}"] = dict(hit=hit, gap=gap, hit2k={a: 100 * np.mean([h for h, _ in E3[(src, n, m, 2000)][a]]) for a in A3L})
    if src == "syn":
        lines.append("\\midrule")
lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize Bold: highest share of optimal runs in the row.}", "\\end{table*}"]
open(f"{OUT}/tab_e3.tex", "w").write("\n".join(lines))
pool = {a: (np.mean([e3num[k]["hit"][a] for k in e3num]), np.mean([e3num[k]["gap"][a] for k in e3num]),
            np.mean([e3num[k]["hit2k"][a] for k in e3num])) for a in A3L}
NUM["E3"] = dict(by=e3num, pooled={a: dict(hit5k=v[0], gap5k=v[1], hit2k=v[2]) for a, v in pool.items()},
                 opt_feasible=float(np.mean([r["feasible"] for r in OPT.values()])))

# ------------------------------------------------------------------ E9 MIP bounds
E9 = load("E9_mip")
FIT = collections.defaultdict(dict)
for b, R in (("20k", E1 + E2), ("5k", E1k + E2k)):
    for r in R:
        s = r["_job"]["spec"]; FIT[(s["src"], s["n"], s["m"], s["seed"])][(b, r["_job"]["alg"])] = r["fit"]
MA = ["GA", "GWO", "ACS", "ACO", "IPAA"]
G9 = collections.defaultdict(list)
for r in E9:
    s = r["_job"]["spec"]; k = (s["src"], s["n"], s["m"], s["seed"]); ub = r["ub"]
    row = dict(time=r["time"], opt=r["status"] == 0, mip=(ub - r["fit"]) / ub * 100, valid=r["fit"] <= ub + 1e-9)
    for a in MA:
        row[a] = (ub - FIT[k][("20k", a)]) / ub * 100
        row[a + "_beats_mip"] = FIT[k][("20k", a)] > r["fit"] + 1e-9
        row[a + "_ties_mip"] = abs(FIT[k][("20k", a)] - r["fit"]) <= 1e-9
    G9[(s["src"], s["n"])].append(row)
lines = ["\\begin{table*}[!t]\\centering\\scriptsize",
         "\\caption{Comparison with a MIP solver (E9, HiGHS, 60 s limit) on 10 E1/E2 instances per size: mean solve time, share "
         "of instances solved to optimality, and mean gap (\\%) to the MIP upper bound of the MIP solution and of the metaheuristics after "
         "20{,}000 evaluations (aggregated over $m\\in\\{20,50,100\\}$).}\\label{tab:mip}",
         "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}llrrr" + "r" * len(MA) + "r@{}}\\toprule",
         "QoS & $n$ & Time (s) & Optimal (\\%) & MIP & " + " & ".join(lab(a) for a in MA) + " & IPAA $\\geq$ MIP (\\%) \\\\\\midrule"]
e9 = {}
for src, tit in (("syn", "Synthetic"), ("ws1", "WS-DREAM \\#1")):
    first = True
    for n in (10, 20, 30, 50):
        v = G9[(src, n)]
        f = lambda c: float(np.mean([x[c] for x in v]))
        gaps = {a: f(a) for a in MA}
        best = min(gaps.values())
        lines.append((tit if first else "") + f" & {n} & {f('time'):.1f} & {100*f('opt'):.0f} & {f('mip'):.2f} & " +
                     " & ".join(("\\textbf{%.2f}" if abs(gaps[a] - best) < 5e-3 else "%.2f") % gaps[a] for a in MA) +
                     f" & {100*np.mean([x['IPAA_beats_mip'] or x['IPAA_ties_mip'] for x in v]):.0f} \\\\")
        first = False
        e9[f"{src}|{n}"] = dict(time=f("time"), tmax=float(np.max([x["time"] for x in v])), opt=f("opt"), mip=f("mip"), gaps=gaps,
                                ipaa_ge=float(np.mean([x["IPAA_beats_mip"] or x["IPAA_ties_mip"] for x in v])),
                                ipaa_gt=float(np.mean([x["IPAA_beats_mip"] for x in v])))
    if src == "syn":
        lines.append("\\midrule")
lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize The MIP replaces $\\exp(\\cdot)$ of the "
          "probabilistic aggregates by a 64-segment piecewise-linear interpolation, which over-estimates it; its optimum or dual bound is "
          "therefore an upper bound on the true optimum, and its plan is re-evaluated with the true fitness. Bold: smallest gap among the "
          "metaheuristics. Last column: share of instances on which IPAA matched or exceeded the MIP plan.}", "\\end{table*}"]
open(f"{OUT}/tab_mip.tex", "w").write("\n".join(lines))
NUM["E9"] = dict(by=e9, all_valid=bool(all(x["valid"] for v in G9.values() for x in v)),
                 opt_share=float(np.mean([x["opt"] for v in G9.values() for x in v])),
                 time_mean=float(np.mean([x["time"] for v in G9.values() for x in v])),
                 time_max=float(np.max([x["time"] for v in G9.values() for x in v])))

# ------------------------------------------------------------------ E4 structured (unchanged experiment)
E4 = load("E4_structured")
lines = ["\\begin{table*}[!t]\\centering\\scriptsize",
         "\\caption{Structured workflows (E4): random series-parallel workflows with exclusive choices and loops, budget 20{,}000 evaluations.}\\label{tab:e4}",
         "\\setlength{\\tabcolsep}{2.4pt}", "\\begin{tabular}{@{}l" + "r" * len(CORE) + "@{}}\\toprule",
         "$n\\times m$ & " + " & ".join(lab(a) for a in CORE) + " \\\\\\midrule"]
e4 = {}
for src, tit in (("syn", "Synthetic QoS"), ("ws1", "WS-DREAM \\#1 QoS")):
    R = [r for r in E4 if r["_job"]["spec"]["src"] == src]
    e4[src] = block(lines, matrices(R, CORE), CORE, tit)
    if src == "syn":
        lines.append("\\midrule")
lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize Notation as in Table~\\ref{tab:e1} (30 instances per size).}", "\\end{table*}"]
open(f"{OUT}/tab_e4.tex", "w").write("\n".join(lines))
NUM["E4"] = e4

# ------------------------------------------------------------------ E5 ablation (20k from E5, 5k independent)
E5 = load("E5_sensitivity"); E5k = load("E5_ablation_5k")
S20 = collections.defaultdict(dict); S5 = collections.defaultdict(dict)
for r in E5:
    s = r["_job"]["spec"]; S20[r["_job"]["label"]][(s["src"], s["n"], s["m"], s["seed"])] = r["curve"][-1]
for r in E5k:
    s = r["_job"]["spec"]; S5[r["_job"]["label"]][(s["src"], s["n"], s["m"], s["seed"])] = r["fit"]
keys = sorted(S20["default"])
vec = lambda S, l: np.array([S[l][k] for k in keys])
abl = ["default", "fixed switch 50%", "no elite seeding", "no seeding + fixed switch", "no PSO phase (MMAS + recombination)",
       "no elite recombination", "previous IPAA design (Cho et al., 2025)"]
ABN = {"default": "Full IPAA", "fixed switch 50%": "Fixed hand-over at 50\\%", "no elite seeding": "No elite seeding",
       "no seeding + fixed switch": "Fixed hand-over, no seeding", "no PSO phase (MMAS + recombination)": "No PSO phase (MMAS + recomb.)",
       "no elite recombination": "No elite recombination", "previous IPAA design (Cho et al., 2025)": "Previous IPAA design~\\cite{cho2025}"}
lines = ["\\begin{table}[!t]\\centering\\scriptsize",
         "\\caption{Ablation (E5): mean best fitness over 80 instances (synthetic and WS-DREAM, $n\\in\\{30,50\\}$, $m=100$, 20 each), "
         "independent runs with budgets of 5{,}000 and 20{,}000 evaluations. $p$: Wilcoxon signed-rank test against full IPAA.}\\label{tab:ablation}",
         "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lrrrr@{}}\\toprule", "Variant & 5k & $p$ & 20k & $p$ \\\\\\midrule"]
ab = {}
for a in abl:
    v5, v20 = vec(S5, a), vec(S20, a)
    p5 = None if a == "default" else wil(vec(S5, "default"), v5)
    p20 = None if a == "default" else wil(vec(S20, "default"), v20)
    f_ = lambda p: "--" if p is None else fp(p)
    lines.append(f"{ABN[a]} & {v5.mean():.4f} & {f_(p5)} & {v20.mean():.4f} & {f_(p20)} \\\\")
    ab[a] = dict(m5=float(v5.mean()), p5=p5, m20=float(v20.mean()), p20=p20)
lines += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open(f"{OUT}/tab_ablation.tex", "w").write("\n".join(lines))
NUM["E5_ablation"] = ab
# sensitivity figure (20k-budget runs; the 5k curve point is a snapshot of the same runs)
S = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in E5:
    j = r["_job"]; s = j["spec"]
    S[j["label"]][(s["src"], s["n"], s["m"])][s["seed"]] = (r["curve"][5000 // STEP - 1], r["curve"][-1])
cells = sorted(S["default"])
svec = lambda label, which: np.array([S[label][c][sd][which] for c in cells for sd in sorted(S["default"][c])])
params = [("window", "Stagnation window $W$"), ("div_min", "Diversity threshold $\\delta$"), ("min_pso", "Minimum PSO share $\\beta_{\\min}$"),
          ("elite", "Elite archive size $E$"), ("seed_gain", "Seeding gain $\\gamma$"), ("rho", "Evaporation $\\rho$"),
          ("beta", "Heuristic exponent $\\beta$"), ("xover", "Recombination share $q$"), ("pop", "Population size")]
DEF = dict(window=8, div_min=0.02, min_pso=0.05, elite=10, seed_gain=0.2, rho=0.2, beta=2.5, xover=0.5, pop=40)
fig, axes = plt.subplots(3, 3, figsize=(7.0, 5.6))
sens = {}
for ax, (p, t) in zip(axes.ravel(), params):
    vals = sorted([l for l in S if l.startswith(p + "=")], key=lambda l: float(l.split("=")[1]))
    xs = [float(l.split("=")[1]) for l in vals]
    for which, c, nm in ((0, "#0072b2", "5k"), (1, "#d55e00", "20k")):
        ys = [svec(l, which).mean() for l in vals]
        ax.plot(range(len(xs)), ys, marker="o", ms=3, color=c, label=nm)
        sens[f"{p}|{nm}"] = dict(zip([str(x) for x in xs], [round(y, 4) for y in ys]))
    k = [i for i, x in enumerate(xs) if abs(x - DEF[p]) < 1e-9]
    if k:
        ax.axvline(k[0], color="#999", lw=0.6, ls=":")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([("%g" % x) for x in xs], fontsize=7)
    ax.set_title(t, fontsize=8); ax.grid(alpha=0.25, lw=0.4)
axes[0, 0].legend(fontsize=7)
for a in axes[:, 0]:
    a.set_ylabel("Mean best fitness")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_sensitivity.pdf", bbox_inches="tight"); plt.close(fig)
NUM["E5_sens"] = sens

# ------------------------------------------------------------------ E6 large scale (Holm-corrected tests)
E6 = load("E6_largescale")
A6 = ["GA", "DE", "SA", "PSO", "GWO", "WOA", "ACS", "ACO", "PSO-ACO", "IPAA"]
G = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in E6:
    s = r["_job"]["spec"]; G[(s["n"], s["m"])][r["_job"]["alg"]][s["seed"]] = (r["fit"], r["time"])
lines = ["\\begin{table*}[!t]\\centering\\scriptsize",
         "\\caption{Large-scale instances (E6): mean best fitness after 50{,}000 evaluations (10 instances each) and mean wall-clock time per run in seconds.}\\label{tab:e6}",
         "\\setlength{\\tabcolsep}{2.6pt}", "\\begin{tabular}{@{}l" + "r" * len(A6) + "@{}}\\toprule",
         "$n\\times m$ & " + " & ".join(lab(a) for a in A6) + " \\\\\\midrule"]
e6 = {}
for sz in sorted(G):
    seeds = sorted(G[sz]["IPAA"])
    M = np.array([[G[sz][a][s][0] for a in A6] for s in seeds])
    mk, adj = marks(M)
    mu = M.mean(0); best = mu.max()
    cells = []
    for i, a in enumerate(A6):
        c = ("\\textbf{%.4f}" if abs(mu[i] - best) < 5e-5 else "%.4f") % mu[i]
        if i < len(A6) - 1:
            c += mk[i]
        cells.append(c)
    lines.append(f"{sz[0]}$\\times${sz[1]} & " + " & ".join(cells) + " \\\\")
    extra = {a: float(np.mean([G[sz][a][s][0] for s in seeds])) for a in EXTRA}
    e6[f"{sz[0]}x{sz[1]}"] = dict(fit=dict(zip(A6, mu.tolist())), holm=dict(zip(A6[:-1], adj.tolist())),
                                  time={a: float(np.mean([G[sz][a][s][1] for s in seeds])) for a in A6 + EXTRA}, extra=extra)
lines.append("\\midrule")
for sz in sorted(G):
    lines.append(f"Time {sz[0]}$\\times${sz[1]} & " + " & ".join(f"{e6[f'{sz[0]}x{sz[1]}']['time'][a]:.2f}" for a in A6) + " \\\\")
lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize Marks as in Table~\\ref{tab:e1} "
          "(Wilcoxon over the 10 paired instances with Holm correction across the nine comparisons of each size). Bold: best mean.}", "\\end{table*}"]
open(f"{OUT}/tab_e6.tex", "w").write("\n".join(lines))
NUM["E6"] = e6

# ------------------------------------------------------------------ E7 runtime adaptation
STR = ["Static", "Centralized re-opt.", "Centralized MIP re-opt.", "MAS local repair only", "MAS-IPAA (cold start)",
       "MAS-GA (incumbent seed)", "MAS-IPAA (incumbent seed)", "MAS-MMAS (warm start)", "MAS-IPAA (warm start)"]
SLB = {"Static": "Static plan", "Centralized re-opt.": "Centralized IPAA re-optimization", "Centralized MIP re-opt.": "Centralized MIP re-optimization",
       "MAS local repair only": "Local repair only", "MAS-IPAA (cold start)": "Escalation, cold IPAA",
       "MAS-GA (incumbent seed)": "Escalation, GA seeded with plan", "MAS-IPAA (incumbent seed)": "Escalation, colony seeded with plan",
       "MAS-MMAS (warm start)": "Escalation, warm MMAS", "MAS-IPAA (warm start)": "Escalation, warm IPAA"}
E7a, E7b, E7c = load("E7a_dynamic_synthetic"), load("E7b_failure_sweep"), load("E7c_dynamic_wsdream2")
if os.path.exists(os.path.join(RES, "E7_mip_reopt.jsonl")):          # MIP reference strategy (e7_mip.py)
    for r in load("E7_mip_reopt"):
        (E7a if r["_job"]["env"] == "syn" else E7c).append(r)


def dyn_rows(R, strats):
    out = {}
    for s in strats:
        rr = sorted([r for r in R if r["_job"]["strategy"] == s], key=lambda r: r["_job"]["seed"])
        if rr:
            out[s] = {f: np.array([r[f] for r in rr], float) for f in ("sla", "util", "adapt", "evals", "cpu")}
    return out


da, dc = dyn_rows(E7a, STR), dyn_rows(E7c, STR)
lines = ["\\begin{table*}[!t]\\centering\\scriptsize",
         "\\caption{Runtime adaptation (E7). Left: synthetic drift, failures and load bursts (300 steps, 30 traces). Right: trace-driven "
         "replay of real response time and throughput from WS-DREAM dataset \\#2 (64 slices of 15 min, 30 traces). Evals and CPU: "
         "totals per trace spent on re-optimization.}\\label{tab:e7}",
         "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule",
         "& \\multicolumn{4}{c}{Synthetic (E7a)} & \\multicolumn{4}{c}{WS-DREAM \\#2 (E7c)} \\\\\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "Strategy & SLA (\\%) & Utility & Evals & CPU (s) & SLA (\\%) & Utility & Evals & CPU (s) \\\\\\midrule"]
for s in STR:
    a, c = da.get(s), dc.get(s)
    def cols(d):
        if d is None:
            return "-- & -- & -- & --"
        ev = "--" if "MIP" in s else f"{d['evals'].mean():,.0f}".replace(",", "{,}")
        return f"{d['sla'].mean()*100:.2f} & {d['util'].mean():.4f} & {ev} & {d['cpu'].mean():.3f}"
    lines.append(f"{SLB[s]} & {cols(a)} & {cols(c)} \\\\")
    if s in ("Centralized MIP re-opt.", "MAS-IPAA (cold start)"):
        lines.append("\\midrule")
lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize All escalation strategies first apply local "
          "repair and then re-optimize with $B_w=2{,}000$ evaluations; they differ only in how the second stage is started: from "
          "scratch (cold), from the current plan (seeded GA or a colony seeded with the plan by Eq.~(\\ref{eq:seed})), or from the "
          "pheromone field stored with the plan (warm, with or without elite recombination). The MIP re-optimization uses a 10 s "
          "limit per event and was run on a cloud virtual machine with 2 vCPUs; evaluations are not applicable.}", "\\end{table*}"]
open(f"{OUT}/tab_e7.tex", "w").write("\n".join(lines))
for nm, D in (("E7a", da), ("E7c", dc)):
    NUM[nm] = {s: {f: float(v.mean()) for f, v in D[s].items()} for s in D}
    ref = "MAS-IPAA (warm start)"
    NUM[nm + "_p"] = {f"{f}|{ref}|{o}": wil(D[ref][f], D[o][f]) for f in ("sla", "util", "evals", "cpu") for o in D if o != ref}
    NUM[nm + "_p"].update({f"{f}|MAS-MMAS (warm start)|{o}": wil(D["MAS-MMAS (warm start)"][f], D[o][f])
                           for f in ("sla", "util") for o in D if o != "MAS-MMAS (warm start)"})

# E7b failure sweep figure
pfs = sorted({r["_job"]["pf"] for r in E7b})
S7b = ["Centralized re-opt.", "MAS local repair only", "MAS-IPAA (cold start)", "MAS-GA (incumbent seed)",
       "MAS-IPAA (incumbent seed)", "MAS-MMAS (warm start)", "MAS-IPAA (warm start)"]
C2 = {"Centralized re-opt.": "#0072b2", "MAS local repair only": "#9e9e9e", "MAS-IPAA (cold start)": "#e69f00",
      "MAS-GA (incumbent seed)": "#cc79a7", "MAS-IPAA (incumbent seed)": "#56b4e9", "MAS-MMAS (warm start)": "#009e73",
      "MAS-IPAA (warm start)": "#d55e00", "Static": "#cccccc", "Centralized MIP re-opt.": "#000000"}
L2 = {"Static": ":", "Centralized re-opt.": "--", "MAS local repair only": ":", "MAS-IPAA (cold start)": "-.",
      "MAS-GA (incumbent seed)": (0, (3, 1, 1, 1)), "MAS-IPAA (incumbent seed)": "--", "MAS-MMAS (warm start)": "-",
      "MAS-IPAA (warm start)": "-", "Centralized MIP re-opt.": (0, (1, 1))}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
e7b = {}
for s in S7b:
    sel = lambda pf: [r for r in E7b if r["_job"]["pf"] == pf and r["_job"]["strategy"] == s]
    sla = [np.mean([r["sla"] for r in sel(pf)]) * 100 for pf in pfs]
    ut = [np.mean([r["util"] for r in sel(pf)]) for pf in pfs]
    ev = [np.mean([r["evals"] for r in sel(pf)]) for pf in pfs]
    e7b[s] = dict(sla=sla, util=ut, evals=ev)
    for ax, y in zip(axes, (sla, ut, ev)):
        ax.plot(pfs, y, marker="o", ms=2.5, color=C2[s], ls=L2[s], lw=1.4 if "warm" in s else 0.9, label=SLB[s])
for ax, t in zip(axes, ("SLA compliance (%)", "Delivered utility", "Optimization evaluations")):
    ax.set_xscale("log"); ax.set_xticks(pfs); ax.set_xticklabels([f"{p:g}" for p in pfs], fontsize=7); ax.minorticks_off()
    ax.set_xlabel("Failure probability per step"); ax.set_title(t, fontsize=8); ax.grid(alpha=0.25, lw=0.4)
axes[2].set_yscale("log")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.08))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_failure_sweep.pdf", bbox_inches="tight"); plt.close(fig)
p7b = {}
for pf in pfs:
    g = lambda s, f: np.array([r[f] for r in sorted([r for r in E7b if r["_job"]["pf"] == pf and r["_job"]["strategy"] == s], key=lambda r: r["_job"]["seed"])])
    for o in S7b:
        if o != "MAS-IPAA (warm start)":
            p7b[f"{pf}|sla|{o}"] = wil(g("MAS-IPAA (warm start)", "sla"), g(o, "sla"))
NUM["E7b"] = dict(pfs=pfs, data=e7b, p=p7b)

# E7a trace figure
fig, ax = plt.subplots(figsize=(7.0, 2.3))
for s in ["Static", "Centralized re-opt.", "Centralized MIP re-opt.", "MAS local repair only", "MAS-IPAA (cold start)",
          "MAS-GA (incumbent seed)", "MAS-IPAA (warm start)"]:
    T = [r["trace"] for r in E7a if r["_job"]["strategy"] == s]
    if not T:
        continue
    U = np.array(T).mean(0)
    U = np.array([U[max(0, i - 2): i + 3].mean() for i in range(len(U))])
    ax.plot(U, color=C2[s], ls=L2[s], lw=1.5 if "warm" in s else 0.9, label=SLB[s])
for a_, b_ in ((100, 150), (200, 250)):
    ax.axvspan(a_, b_, color="k", alpha=0.06, lw=0)
ax.set_xlim(0, 299); ax.set_ylim(0, 0.85); ax.set_xlabel("Time step"); ax.set_ylabel("Delivered utility")
ax.grid(alpha=0.25, lw=0.4); ax.legend(ncol=4, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.28))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_dynamic.pdf", bbox_inches="tight"); plt.close(fig)

# E7c diagnostics
dg = json.load(open(os.path.join(RES, "E7c_diagnostics.json")))
rl = np.sum([o["runs"] for o in dg], 0)
NUM["E7c_diag"] = dict(one_slice_share=float(rl[1] / rl[1:].sum()), runs=rl.tolist(),
                       static_dead=int(sum(o["static"]["dead"] for o in dg)), static_sla=int(sum(o["static"]["sla"] for o in dg)),
                       static_ok=int(sum(o["static"]["ok"] for o in dg)),
                       repairs=int(sum(o["repairs"] for o in dg)), transient=int(sum(o["transient_repairs"] for o in dg)),
                       regret=int(sum(o["regret"] for o in dg)), slices=int(sum(o["T"] for o in dg)))

# re-planning latency per event under an evaluation cost
lines = ["\\begin{table}[!t]\\centering\\scriptsize",
         "\\caption{Optimization effort per adaptation event in E7a and the resulting re-planning latency when one fitness "
         "evaluation costs $c$ (e.g., a call to a QoS predictor or simulator). Evals and CPU: evaluations and measured CPU time per event with the closed-form fitness of this study.}\\label{tab:latency}",
         "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}lrrrrr@{}}\\toprule",
         "Strategy & Evals & CPU (ms) & $c=1$ ms & $c=10$ ms & $c=100$ ms \\\\\\midrule"]
lat = {}
SHORT = {"Centralized re-opt.": "Centralized IPAA", "Centralized MIP re-opt.": "Centralized MIP", "MAS-IPAA (cold start)": "Cold IPAA",
         "MAS-GA (incumbent seed)": "Seeded GA", "MAS-MMAS (warm start)": "Warm MMAS", "MAS-IPAA (warm start)": "Warm IPAA"}
for s in ["Centralized re-opt.", "Centralized MIP re-opt.", "MAS-IPAA (cold start)", "MAS-GA (incumbent seed)", "MAS-MMAS (warm start)", "MAS-IPAA (warm start)"]:
    d = da.get(s)
    if d is None:
        continue
    ad = np.maximum(d["adapt"], 1)
    epe = float(np.sum(d["evals"]) / np.sum(d["adapt"])); cpe = float(np.sum(d["cpu"]) / np.sum(d["adapt"])) * 1000
    lat[s] = dict(evals_per_event=epe, cpu_ms_per_event=cpe)
    if "MIP" in s:
        lines.append(f"{SHORT[s]} & -- & {cpe:,.0f} & n/a & n/a & n/a \\\\".replace(",", "{,}"))
    else:
        f_ = lambda c: (f"{epe*c/1000:.1f} s")
        lines.append(f"{SHORT[s]} & {epe:,.0f} & {cpe:.1f} & {f_(1)} & {f_(10)} & {f_(100)} \\\\".replace(",", "{,}"))
lines += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\parbox{\\linewidth}{\\scriptsize n/a: the MIP needs the closed-form, linearizable QoS model and cannot use a black-box evaluator.}", "\\end{table}"]
open(f"{OUT}/tab_latency.tex", "w").write("\n".join(lines))
NUM["latency"] = lat

# ------------------------------------------------------------------ E8 negotiation (unchanged experiment)
E8 = load("E8_negotiation")
POL = ["Selfish", "FCFS", "Negotiation", "Negotiation-SLA", "Joint"]
PLB = {"Selfish": "Selfish", "FCFS": "FCFS", "Negotiation": "Negotiation (loss bids)", "Negotiation-SLA": "Negotiation (slack bids)",
       "Joint": "Centralized joint IPAA$^{\\dagger}$"}
lines = ["\\begin{table}[!t]\\centering\\scriptsize",
         "\\caption{Concurrent requests sharing capacity-limited services (E8), capacity 2 per service, mean of 30 episodes. Jain's index is reported only when all utilities are non-negative.}\\label{tab:e8}",
         "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}clrrrrr@{}}\\toprule",
         "$K$ & Policy & Mean $U$ & Min $U$ & Jain & SLA (\\%) & Msgs \\\\\\midrule"]
e8 = {}
for K in (10, 20, 30):
    for p in POL:
        rr = sorted([r for r in E8 if r["_job"]["K"] == K and r["_job"]["policy"] == p], key=lambda r: r["_job"]["seed"])
        v = {f: np.array([r[f] for r in rr]) for f in ("mean", "min", "jain", "sla", "msgs", "overload")}
        e8[f"{K}|{p}"] = {f: float(x.mean()) for f, x in v.items()}
        jain = "--" if (v["min"] < 0).any() else f"{v['jain'].mean():.3f}"
        lines.append((f"\\multirow{{5}}{{*}}{{{K}}}" if p == "Selfish" else "") +
                     f" & {PLB[p]} & {v['mean'].mean():.3f} & {v['min'].mean():.3f} & {jain} & {v['sla'].mean()*100:.1f} & {v['msgs'].mean():.0f} \\\\")
    if K != 30:
        lines.append("\\midrule")
lines += ["\\bottomrule\\end{tabular}",
          "\\par\\smallskip\\parbox{\\linewidth}{\\scriptsize $^{\\dagger}$Reference that optimizes all $K$ plans jointly with $K$ times the evaluation budget of one request.}",
          "\\end{table}"]
open(f"{OUT}/tab_e8.tex", "w").write("\n".join(lines))
for K in (10, 20, 30):
    for f in ("mean", "min", "sla"):
        for a_, b_ in (("Negotiation", "FCFS"), ("Negotiation-SLA", "FCFS"), ("Negotiation-SLA", "Negotiation"), ("Joint", "Negotiation")):
            x = np.array([r[f] for r in sorted([r for r in E8 if r["_job"]["K"] == K and r["_job"]["policy"] == a_], key=lambda r: r["_job"]["seed"])])
            y = np.array([r[f] for r in sorted([r for r in E8 if r["_job"]["K"] == K and r["_job"]["policy"] == b_], key=lambda r: r["_job"]["seed"])])
            e8[f"p|{K}|{f}|{a_}_vs_{b_}"] = wil(x, y)
NUM["E8"] = e8

json.dump(NUM, open(f"{OUT}/numbers.json", "w"), indent=1, default=float)
print("ok")
