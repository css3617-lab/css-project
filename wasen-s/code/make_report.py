"""Tables (Markdown + CSV) and figures (PNG 300 dpi + PDF) from results/eval_*.json and scene npz files."""
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from common import RESULTS
import evaluate as E

OUT = os.path.join(RESULTS, 'report'); os.makedirs(OUT, exist_ok=True)
BB = [('mbv2', 'MobileNetV2'), ('wrn50', 'WideResNet50-2'), ('dino', 'DINO ViT-S/8')]
COL = {'mbv2': '#2a78d6', 'wrn50': '#eb6834', 'dino': '#1baf7a'}   # validated categorical slots 1-3
GREY = '#8a8984'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#e4e3df', 'grid.linewidth': 0.6, 'axes.axisbelow': True})

S = json.load(open(os.path.join(RESULTS, 'eval_scene.json')))
P = json.load(open(os.path.join(RESULTS, 'eval_pooled.json'))) if os.path.exists(os.path.join(RESULTS, 'eval_pooled.json')) else {}
bbs = [(b, n) for b, n in BB if b in S]

NAMES = {'full': 'WASEN-S', 'noattn': 'WASEN-S, no attention', 'single': 'Single scale (last layer)',
         'full:w1': 'Mahalanobis only (w = 1)', 'full:w0': 'kNN only (w = 0)', 'full:nonorm': 'No per-frame normalisation',
         'noattn:nonorm': 'No attention, no per-frame norm.', 'full_tmean': 'WASEN-S + temporal mean (3 frames)',
         'full_tmin': 'WASEN-S + temporal min (3 frames)', 'noattn_tmean': 'No attention + temporal mean',
         'noattn_tmin': 'No attention + temporal min', 'patchcore': 'PatchCore-S (raw)', 'patchcore_z': 'PatchCore-S + per-frame norm.',
         'padim': 'PaDiM-S (raw)', 'padim_z': 'PaDiM-S + per-frame norm.', 'pixdiff': 'Pixel difference'}


def fp(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def f3(ms):
    return f'{ms[0]:.3f} ± {ms[1]:.3f}'


def write_table(name, header, rows, caption):
    with open(os.path.join(OUT, name + '.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    md = [f'**{caption}**', '', '| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    md += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(md) + '\n'


md = ['# Results — WASEN-S open benchmark, three frozen backbones\n']
# Table 1: scene-specific main comparison across backbones
main = ['full', 'noattn', 'patchcore', 'patchcore_z', 'padim', 'padim_z', 'pixdiff']
rows = []
for m in main:
    for b, n in bbs:
        if m not in S[b]['methods']:
            continue
        r = S[b]['methods'][m]; s = r['summary']; p1 = r['part1']
        rows.append([NAMES[m], n, f3(s['auroc']), f3(s['ap']), f"{100*s['tpr'][0]:.1f}", f"{100*s['fpr'][0]:.1f}",
                     f"{p1['auroc']:.3f} ({p1['boot']['ci_a'][0]:.3f}–{p1['boot']['ci_a'][1]:.3f})"])
md.append(write_table('table_scene_main', ['Method', 'Backbone', 'AUROC', 'AP', 'TPR %', 'FPR %', 'AUROC p1 (95% CI)'], rows,
                      'Table A. Scene-specific detection (19 cameras, 54 events, 3,879 windows). Mean ± SD over five camera partitions '
                      '(5 validation / 14 test cameras). TPR/FPR at the global threshold (95th percentile of validation normal windows).'))
# Table 2: ablation per backbone with paired bootstrap vs WASEN-S of the same backbone
abl = ['full', 'noattn', 'single', 'full:w1', 'full:w0', 'full:nonorm', 'full_tmean', 'full_tmin', 'noattn_tmean']
rows = []
for b, n in bbs:
    for m in abl:
        r = S[b]['methods'][m]; s = r['summary']; bs = r['part1']['boot']
        d = '—' if m == 'full' else f"{bs['diff']:+.3f} ({bs['ci_diff'][0]:+.3f} to {bs['ci_diff'][1]:+.3f}), {fp(bs['p'])}"
        rows.append([n, NAMES[m], f3(s['auroc']), f3(s['ap']), d])
md.append(write_table('table_ablation', ['Backbone', 'Variant', 'AUROC', 'AP', 'Δ AUROC vs WASEN-S, partition 1 (95% CI)'], rows,
                      'Table B. Ablations and temporal variants (event-clustered bootstrap, 2,000 resamples).'))
# Table 3: operating points
rows = []
for b, n in bbs:
    for m in ['full', 'noattn', 'patchcore_z', 'padim_z'] + (['pixdiff'] if 'pixdiff' in S[b]['methods'] else []):
        s = S[b]['methods'][m]['summary']
        rows.append([n, NAMES[m], 'Global', f"{100*s['tpr'][0]:.1f}", f"{100*s['fpr'][0]:.1f}", f"{100*s['g_events'][0]:.1f}", f"{100*s['g_first'][0]:.1f}", f"{s['g_delay'][0]:.1f}", '—'])
        rows.append([n, NAMES[m], 'Camera', f"{100*s['c_tpr'][0]:.1f}", f"{100*s['c_fpr'][0]:.1f}", f"{100*s['c_events'][0]:.1f}", f"{100*s['c_first'][0]:.1f}", f"{s['delay_median_of_medians']:.1f}", f"{100*s['c_fa_events'][0]:.1f}"])
md.append(write_table('table_operating', ['Backbone', 'Method', 'Threshold', 'TPR %', 'FPR %', 'Events detected %', 'Detected in first frame %', 'Median delay (min)', 'Events with a false-alarm window %'], rows,
                      'Table C. Operating points: global threshold vs camera-specific threshold (95th percentile of the camera\'s other events). Mean over five partitions.'))
# Table 4: pooled
if P:
    rows = []
    for b, n in bbs:
        if b not in P:
            continue
        for m in P[b]['E']:
            e, c = P[b]['E'][m], P[b]['C'][m]
            rows.append([n, m, f3(e['auroc']), f3(e['ap']), f"{100*e['tpr'][0]:.1f}", f3(c['auroc']), f3(c['ap']), f"{100*c['tpr'][0]:.1f}"])
    md.append(write_table('table_pooled', ['Backbone', 'Method', 'AUROC (E)', 'AP (E)', 'TPR % (E)', 'AUROC (C)', 'AP (C)', 'TPR % (C)'], rows,
                          'Table D. Pooled normal model (all 36 cameras, 4,983 windows) under event-disjoint (E) and camera-disjoint (C) splits; mean ± SD over five partitions. The supervised LR uses smoke labels.'))

# cross-backbone paired comparison (same windows in every backbone)
Ds = {b: E.load(b) for b, _ in bbs}
ref_b = 'mbv2'
if len(bbs) > 1:
    rows = []
    D0 = Ds[ref_b]
    cams = sorted(np.unique(D0['cam'])); parts = E.partitions(cams)
    vm, tm = np.isin(D0['cam'], parts[0][0]), np.isin(D0['cam'], parts[0][1])
    for m in ['full', 'noattn', 'patchcore_z', 'padim_z']:
        s_ref, _ = E.method_scores(D0, m, vm)
        for b, n in bbs:
            if b == ref_b:
                continue
            D = Ds[b]
            assert (D['frame_file'] == D0['frame_file']).all() and (D['label'] == D0['label']).all()
            s, _ = E.method_scores(D, m, vm)
            bs = E.bootstrap(D, s, s_ref, tm)
            rows.append([NAMES[m], f'{n} − MobileNetV2', f"{bs['diff']:+.3f}", f"{bs['ci_diff'][0]:+.3f} to {bs['ci_diff'][1]:+.3f}", fp(bs['p'])])
    md.append(write_table('table_backbone_diff', ['Method', 'Comparison', 'Δ AUROC (partition 1)', '95% CI', 'p'], rows,
                          'Table E. Paired event-clustered bootstrap of the AUROC difference between backbones on identical windows.'))
open(os.path.join(OUT, 'RESULTS.md'), 'w').write('\n'.join(md))

# ---------- figures ----------
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300, bbox_inches='tight'); fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight'); plt.close(fig)

# Fig 1: AUROC by method and backbone
mm = ['full', 'noattn', 'patchcore_z', 'padim_z', 'single', 'full:nonorm']
fig, ax = plt.subplots(figsize=(7.0, 2.8))
wbar = 0.8 / len(bbs)
for i, (b, n) in enumerate(bbs):
    mu = [S[b]['methods'][m]['summary']['auroc'][0] for m in mm]; sd = [S[b]['methods'][m]['summary']['auroc'][1] for m in mm]
    x = np.arange(len(mm)) + (i - (len(bbs) - 1) / 2) * wbar
    ax.errorbar(x, mu, yerr=sd, fmt='o', ms=6, color=COL[b], mec='white', mew=0.8, elinewidth=1.2, capsize=0, label=n)
if 'pixdiff' in S['mbv2']['methods']:
    ax.axhline(S['mbv2']['methods']['pixdiff']['summary']['auroc'][0], color=GREY, ls=':', lw=1)
    ax.text(-0.45, S['mbv2']['methods']['pixdiff']['summary']['auroc'][0] + 0.006, 'pixel difference', color='#52514e', ha='left', va='bottom', fontsize=7)
    ax.text(-0.45, 0.506, 'chance', color='#52514e', ha='left', va='bottom', fontsize=7)
ax.axhline(0.5, color='#52514e', ls='--', lw=0.8)
ax.set_xticks(np.arange(len(mm))); ax.set_xticklabels([NAMES[m].replace(' + per-frame norm.', '').replace('WASEN-S, no attention', 'WASEN-S,\nno attention').replace('No per-frame normalisation', 'No per-frame\nnormalisation').replace('Single scale (last layer)', 'Single scale') for m in mm])
ax.set_xlim(-0.5, len(mm) - 0.5); ax.set_ylim(0.45, 0.95); ax.set_ylabel('AUROC (mean ± SD, 5 partitions)'); ax.legend(frameon=False, ncol=3, loc='upper right')
save(fig, 'fig_auroc_by_backbone')

# Fig 2: ROC curves, partition 1, WASEN-S (no attention) per backbone + pixel difference
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for b, n in bbs:
    D = Ds[b]; cams = sorted(np.unique(D['cam'])); parts = E.partitions(cams)
    vm, tm = np.isin(D['cam'], parts[0][0]), np.isin(D['cam'], parts[0][1])
    s, _ = E.method_scores(D, 'noattn', vm)
    fpr, tpr, _ = roc_curve(D['label'][tm], s[tm])
    ax.plot(fpr, tpr, color=COL[b], lw=2, label=f'{n} [{roc_auc_score(D["label"][tm], s[tm]):.3f}]')
D = Ds['mbv2']; s = D['s_pixdiff']
fpr, tpr, _ = roc_curve(D['label'][tm], s[tm]); ax.plot(fpr, tpr, color=GREY, lw=1.5, ls='--', label=f'Pixel difference [{roc_auc_score(D["label"][tm], s[tm]):.3f}]')
ax.plot([0, 1], [0, 1], color='#c3c2b7', lw=0.8); ax.axvline(0.05, color='#52514e', ls=':', lw=0.8)
ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.legend(frameon=False, loc='lower right', fontsize=7)
ax.set_title('Scene-specific, no attention, partition 1', fontsize=8)
save(fig, 'fig_roc_partition1')

# Fig 3: cumulative share of events detected vs delay (camera threshold, partition 1)
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for b, n in bbs:
    ev = S[b]['methods']['noattn']['part1']['events_cam']
    delays = np.array([e['delay'] if e['detected'] else np.inf for e in ev])
    t = np.arange(0, 31)
    ax.step(t, [100 * np.mean(delays <= x) for x in t], where='post', color=COL[b], lw=2, label=n)
ax.set_xlabel('Minutes after first annotated smoke frame'); ax.set_ylabel('Events detected (%)'); ax.set_ylim(0, 100)
ax.legend(frameon=False, loc='lower right'); ax.set_title('Camera-specific threshold, partition 1', fontsize=8)
save(fig, 'fig_time_to_detection')

# Fig 4: per-camera AUROC (no attention)
cams = sorted(S[bbs[0][0]]['methods']['noattn']['per_camera'])
order = np.argsort([S[bbs[-1][0]]['methods']['noattn']['per_camera'][c] for c in cams])
fig, ax = plt.subplots(figsize=(7.0, 2.6))
for i, (b, n) in enumerate(bbs):
    v = [S[b]['methods']['noattn']['per_camera'][cams[j]] for j in order]
    ax.plot(np.arange(len(cams)) + (i - 1) * 0.18, v, 'o', ms=4.5, color=COL[b], label=n, mec='white', mew=0.6)
ax.axhline(0.5, color='#52514e', ls='--', lw=0.8)
ax.set_xticks(np.arange(len(cams))); ax.set_xticklabels([cams[j].replace('-mobo-c', '') for j in order], rotation=60, ha='right')
ax.set_ylabel('AUROC per camera'); ax.legend(frameon=False, ncol=3, loc='lower right'); ax.set_ylim(0.3, 1.02)
save(fig, 'fig_per_camera')

# Fig 5: plume-size tertiles
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for i, (b, n) in enumerate(bbs):
    t = S[b]['methods']['noattn']['part1']['tertiles']
    ax.plot(np.arange(3) + (i - (len(bbs) - 1) / 2) * wbar, t, 'o', ms=6, color=COL[b], mec='white', mew=0.8, label=n)
q = S[bbs[0][0]]['methods']['noattn']['part1']['tertile_edges']
ax.set_xticks(range(3)); ax.set_xticklabels([f'small\n(<{100*q[0]:.1f}%)', f'medium\n({100*q[0]:.1f}–{100*q[1]:.1f}%)', f'large\n(>{100*q[1]:.1f}%)'])
ax.set_ylim(0.5, 1.0); ax.set_ylabel('AUROC'); ax.set_xlabel('Plume width (% of image width)'); ax.legend(frameon=False, fontsize=7)
save(fig, 'fig_plume_size')
print(open(os.path.join(OUT, 'RESULTS.md')).read())
