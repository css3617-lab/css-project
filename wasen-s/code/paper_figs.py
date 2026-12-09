"""Figures 1, 3, 4, 6 and 7 of the revised manuscript (Fig. 2 is unchanged; Fig. 5 is qual_maps.py)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve, roc_auc_score
from common import RESULTS
import evaluate as E

OUT = os.path.join(RESULTS, 'paper_figures'); os.makedirs(OUT, exist_ok=True)
BB = [('mbv2', 'MobileNetV2'), ('wrn50', 'WideResNet50-2'), ('dino', 'DINO ViT-S/8')]
COL = {'mbv2': '#2a78d6', 'wrn50': '#eb6834', 'dino': '#1baf7a'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True})
S = json.load(open(os.path.join(RESULTS, 'eval_scene.json')))
P = json.load(open(os.path.join(RESULTS, 'eval_pooled.json')))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, name + '.tif'), dpi=1000, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def dots(ax, labels, getter, ylab, chance=True, ylim=(0.4, 1.0)):
    w = 0.22
    for i, (b, n) in enumerate(BB):
        mu, sd = zip(*[getter(b, m) for m in labels])
        x = np.arange(len(labels)) + (i - 1) * w
        ax.errorbar(x, mu, yerr=sd, fmt='o', ms=5, color=COL[b], mec='white', mew=0.7, elinewidth=1.1, capsize=0, label=n)
    if chance:
        ax.axhline(0.5, color=INK2, ls='--', lw=0.8)
    ax.set_xlim(-0.5, len(labels) - 0.5); ax.set_ylim(*ylim); ax.set_ylabel(ylab)


# ---------------- Fig. 1: schematic ----------------
fig, ax = plt.subplots(figsize=(6.4, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')
BW, GAP = 14.2, 2.8
boxes = [('Frame', 'fixed\ncamera,\n1,024 px', '#2a78d6'),
         ('Backbone', 'frozen\nMBv2,\nWRN50-2\nor DINO', '#6250d6'),
         ('Fusion', 'multi-\nscale\ntokens,\nstride 8', '#008300'),
         ('Attention', 'linear,\nparameter-\nfree', '#eb6834'),
         ('PCA', '64 dims,\nfitted on\nhistory', '#8a8984'),
         ('Cell scores', 'Mahal. +\nkNN to\nhistory\n(±1 cell)', '#e34948')]
xs = [0.5 + i * (BW + GAP) for i in range(6)]
for x, (title, body, c) in zip(xs, boxes):
    ax.add_patch(FancyBboxPatch((x, 21), BW, 17, boxstyle='round,pad=0.2,rounding_size=1.2', fc=c + '1f', ec=c, lw=1.3))
    ax.text(x + BW / 2, 35.3, title, ha='center', va='center', fontsize=8, weight='bold', color=INK)
    ax.text(x + BW / 2, 27.4, body, ha='center', va='center', fontsize=8, color=INK, linespacing=1.15)
for x in xs[:-1]:
    ax.annotate('', xy=(x + BW + GAP - 0.3, 29.5), xytext=(x + BW + 0.3, 29.5), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.1))
bot = [(46, 'Camera history', 'same camera, other\ndays (≤ 40 frames),\nsmoke boxes masked', '#2a78d6'),
       (74, 'Decision', 'robust z per frame;\nwindow maximum;\n5% FPR threshold', '#0b0b0b')]
for x, title, body, c in bot:
    ax.add_patch(FancyBboxPatch((x, 0.8), 25.5, 15, boxstyle='round,pad=0.2,rounding_size=1.2', fc=c + '14', ec=c, lw=1.3))
    ax.text(x + 12.75, 13.0, title, ha='center', va='center', fontsize=8, weight='bold', color=INK)
    ax.text(x + 12.75, 6.2, body, ha='center', va='center', fontsize=8, color=INK, linespacing=1.25)
ax.annotate('', xy=(xs[5] + 3, 20.7), xytext=(60, 16.3), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.1))
ax.annotate('', xy=(xs[5] + BW - 3, 16.3), xytext=(xs[5] + BW - 3, 20.7), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.1))
ax.text(0.5, 8, 'Validation cameras set w and\nthe global threshold; the\ncamera history sets the camera\nthreshold. No test label is used.', fontsize=8, style='italic', color=INK2, va='center')
save(fig, 'fig1_wasen_s')

# ---------------- Fig. 3: pooled vs scene-specific ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
pm = ['WASEN embedding', 'PatchCore', 'PaDiM', 'Gaussian-AD', 'Supervised LR (labels)']
dots(axes[0], pm, lambda b, m: P[b]['E'][m]['auroc'], 'AUROC (mean ± SD)', ylim=(0.35, 1.0))
axes[0].set_xticks(range(len(pm))); axes[0].set_xticklabels(['WASEN emb.', 'PatchCore', 'PaDiM', 'Gaussian-AD', 'Supervised*'], rotation=30, ha='right')
axes[0].set_title('(a) Pooled normal model, event-disjoint', fontsize=8, loc='left')
sm = ['full', 'patchcore_z', 'padim_z']
dots(axes[1], sm, lambda b, m: S[b]['methods'][m]['summary']['auroc'], '', ylim=(0.35, 1.0))
pd = S['mbv2']['methods']['pixdiff']['summary']['auroc'][0]
axes[1].axhline(pd, color='#8a8984', ls=':', lw=1); axes[1].text(2.45, pd + 0.012, 'pixel diff.', fontsize=8, color=INK2, ha='right')
axes[1].set_xticks(range(len(sm))); axes[1].set_xticklabels(['WASEN-S', 'PatchCore-S', 'PaDiM-S'], rotation=30, ha='right')
axes[1].set_title('(b) Scene-specific normal model', fontsize=8, loc='left')
axes[0].legend(frameon=False, loc='upper left', fontsize=8)
fig.tight_layout(); save(fig, 'fig3_pooled_vs_scene')

# ---------------- Fig. 4: ROC (partition 1) and ablation ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), gridspec_kw=dict(width_ratios=[1, 1.55]))
ax = axes[0]
Ds = {b: E.load(b) for b, _ in BB}
for b, n in BB:
    D = Ds[b]; cams = sorted(np.unique(D['cam'])); parts = E.partitions(cams)
    vm, tm = np.isin(D['cam'], parts[0][0]), np.isin(D['cam'], parts[0][1])
    s, _ = E.method_scores(D, 'full', vm)
    fpr, tpr, _ = roc_curve(D['label'][tm], s[tm]); ax.plot(fpr, tpr, color=COL[b], lw=1.8, label=f'{n.split()[0]} ({roc_auc_score(D["label"][tm], s[tm]):.3f})')
D = Ds['mbv2']; s = D['s_pixdiff']; fpr, tpr, _ = roc_curve(D['label'][tm], s[tm])
ax.plot(fpr, tpr, color='#8a8984', lw=1.3, ls='--', label=f'Pixel diff. ({roc_auc_score(D["label"][tm], s[tm]):.3f})')
ax.plot([0, 1], [0, 1], color='#c3c2b7', lw=0.8); ax.axvline(0.05, color=INK2, ls=':', lw=0.8)
ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.legend(frameon=False, loc='lower right', fontsize=8, handlelength=1.2, borderaxespad=0.1)
ax.set_title('(a) WASEN-S, partition 1', fontsize=8, loc='left'); ax.grid(axis='both')
am = ['full', 'noattn', 'single', 'full:w1', 'full:w0', 'full:nonorm', 'full_tmean']
dots(axes[1], am, lambda b, m: S[b]['methods'][m]['summary']['auroc'], 'AUROC (mean ± SD)', chance=False, ylim=(0.62, 0.84))
axes[1].set_xticks(range(len(am))); axes[1].set_xticklabels(['WASEN-S', 'No attention', 'Single scale', 'Mahal. only', 'kNN only', 'No frame norm.', 'Temporal mean'], fontsize=8, rotation=35, ha='right')
axes[1].set_title('(b) Ablation (colours as in a)', fontsize=8, loc='left')
fig.tight_layout(); save(fig, 'fig4_roc_ablation')

# ---------------- Fig. 6: per camera and plume size ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), gridspec_kw=dict(width_ratios=[2.6, 1]))
cams = sorted(S['mbv2']['methods']['full']['per_camera'])
mean_c = [np.mean([S[b]['methods']['full']['per_camera'][c] for b, _ in BB]) for c in cams]
order = np.argsort(mean_c)
for i, (b, n) in enumerate(BB):
    v = [S[b]['methods']['full']['per_camera'][cams[j]] for j in order]
    axes[0].plot(np.arange(len(cams)) + (i - 1) * 0.2, v, 'o', ms=4, color=COL[b], label=n, mec='white', mew=0.5)
axes[0].axhline(0.5, color=INK2, ls='--', lw=0.8)
axes[0].set_xticks(np.arange(len(cams))); axes[0].set_xticklabels([cams[j].replace('-mobo-c', '') for j in order], rotation=60, ha='right', fontsize=8)
axes[0].set_ylabel('AUROC'); axes[0].set_ylim(0.3, 1.02); axes[0].set_title('(a) WASEN-S per camera', fontsize=8, loc='left')
axes[0].legend(frameon=False, loc='lower right', fontsize=8, ncol=3)
for i, (b, n) in enumerate(BB):
    t = S[b]['methods']['full']['part1']['tertiles']
    axes[1].plot(np.arange(3) + (i - 1) * 0.2, t, 'o', ms=5, color=COL[b], mec='white', mew=0.6)
q = S['mbv2']['methods']['full']['part1']['tertile_edges']
axes[1].set_xticks(range(3)); axes[1].set_xticklabels([f'small\n<{100*q[0]:.1f}%', f'medium', f'large\n>{100*q[1]:.1f}%'], fontsize=8)
axes[1].set_ylim(0.5, 1.0); axes[1].set_xlim(-0.5, 2.5); axes[1].set_title('(b) By plume width', fontsize=8, loc='left')
fig.tight_layout(); save(fig, 'fig6_camera_plume')

# ---------------- Fig. 7: time to detection ----------------
fig, ax = plt.subplots(figsize=(4.2, 3.0))
t = np.arange(0, 31)
for b, n in BB:
    ev = S[b]['methods']['full']['part1']['events_cam']
    d = np.array([e['delay'] if e['detected'] else np.inf for e in ev])
    ax.step(t, [100 * np.mean(d <= x) for x in t], where='post', color=COL[b], lw=1.8, label=n)
# global threshold for DINO, partition 1
D = Ds['dino']; cams = sorted(np.unique(D['cam'])); parts = E.partitions(cams)
vm, tm = np.isin(D['cam'], parts[0][0]), np.isin(D['cam'], parts[0][1])
s, _ = E.method_scores(D, 'full', vm); thr = np.percentile(s[vm & (D['label'] == 0)], 95)
eg = E.event_stats(D, s, tm, lambda ev: thr)
d = np.array([e['delay'] if e['detected'] else np.inf for e in eg])
ax.step(t, [100 * np.mean(d <= x) for x in t], where='post', color=COL['dino'], lw=1.3, ls='--', label='DINO ViT-S/8, global thr.')
ax.set_xlabel('Minutes after first annotated smoke frame'); ax.set_ylabel('Test events detected (%)'); ax.set_ylim(0, 100)
ax.legend(frameon=False, loc='upper left', fontsize=8)
save(fig, 'fig7_time_to_detection')
print('ok', len(S['dino']['methods']['full']['part1']['events_cam']), 'events in partition 1')

# ---------------- Fig. 8: label efficiency of supervised transfer ----------------
RV = json.load(open(os.path.join(RESULTS, 'eval_revision.json')))
fig, ax = plt.subplots(figsize=(4.6, 3.2))
Ks = [1, 2, 4, 8, 12, 16]
for b, n in BB:
    cur = RV['label_curve'][b]
    mu = [np.mean(cur[str(k)]) for k in Ks]; lo = [np.min(cur[str(k)]) for k in Ks]; hi = [np.max(cur[str(k)]) for k in Ks]
    ax.fill_between(Ks, lo, hi, color=COL[b], alpha=0.15, lw=0)
    ax.plot(Ks, mu, '-o', color=COL[b], ms=4, lw=1.8, mec='white', mew=0.6, label=f'Supervised, {n}')
    best = max(S[b]['methods'][m]['summary']['auroc'][0] for m in ['full', 'patchcore_z', 'padim_z'])
    ax.axhline(best, color=COL[b], ls='--', lw=1.1)
ax.text(16.3, 0.735, 'dashed: best label-free\nscene-specific detector', fontsize=8, color=INK2, ha='right', va='bottom')
ax.set_xscale('log', base=2); ax.set_xticks(Ks); ax.set_xticklabels([str(k) for k in Ks])
ax.set_xlabel('Labelled sites used for training (test site excluded)'); ax.set_ylabel('AUROC on scene windows')
ax.set_ylim(0.62, 0.96); ax.legend(frameon=False, loc='lower right', fontsize=8); ax.grid(axis='both')
save(fig, 'fig8_label_efficiency')
