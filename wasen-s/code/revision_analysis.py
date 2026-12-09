"""Analyses added for the CMES revision.

1. History calibration (new component, label-free): every window score of an event is standardised with the scores
   of the normal windows of the same camera's OTHER events (mean and SD), so that scores become comparable across
   cameras. Applied to every scorer.
2. Ensembles: calibrated WASEN-S + PatchCore-S + PaDiM-S of one backbone (ENS-S), and of all three backbones (ENS-S3).
3. Supervised reference on identical windows (leave-one-camera-out LR) and a hybrid of calibrated supervised and
   calibrated label-free scores, with the mixing weight chosen on validation cameras.
4. AnomalyDINO-S (DINO) from frame_level.py.
5. Statistics over all five partitions: event-clustered bootstrap within every partition, mean paired difference over
   partitions, Holm-Bonferroni correction over the family of comparisons.
6. Label-noise check: normal windows that overlap the likely extent of a plume whose box covers only its base
   (box widened by half its width and raised by two heights) are removed.
python revision_analysis.py -> results/eval_revision.json
"""
import os, json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from common import RESULTS, CACHE
import evaluate as E

B = 2000
W_GRID = E.W_GRID
BB = ['mbv2', 'wrn50', 'dino']


def calibrate(D, s):
    """(s - mean_n) / sd_n with normal windows of the camera's other events; s may be (N,) or (N, k)."""
    out = np.empty_like(s, dtype=np.float64)
    y = D['label']
    for ev in np.unique(D['event']):
        m = D['event'] == ev
        cam = D['cam'][m][0]
        ref = (D['cam'] == cam) & (D['event'] != ev) & (y == 0)
        mu, sd = s[ref].mean(0), s[ref].std(0) + 1e-9
        out[m] = (s[m] - mu) / sd
    return out


def fast_auc(y, s):
    o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def all_partition_test(D, sa, sb, parts, seed=0):
    """Mean over partitions of AUROC(a)-AUROC(b) on test cameras; event-clustered bootstrap within each partition."""
    y = D['label']; rng = np.random.default_rng(seed)
    per, idxs = [], []
    for vc, tc in parts:
        tm = np.isin(D['cam'], tc)
        evs = np.unique(D['event'][tm]); idx_of = [np.where(tm & (D['event'] == e))[0] for e in evs]
        idxs.append(idx_of)
        per.append(fast_auc(y[tm], sa[tm]) - fast_auc(y[tm], sb[tm]))
    boots = np.zeros(B)
    for b in range(B):
        d = []
        for idx_of in idxs:
            sel = np.concatenate([idx_of[i] for i in rng.integers(0, len(idx_of), len(idx_of))])
            d.append(fast_auc(y[sel], sa[sel]) - fast_auc(y[sel], sb[sel]))
        boots[b] = np.mean(d)
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return dict(diff=float(np.mean(per)), per_partition=[float(v) for v in per], ci=np.percentile(boots, [2.5, 97.5]).tolist(), p=float(max(p, 1 / B)))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def per_partition_scores(D, m, parts):
    """Score vector per partition (w selected on that partition's validation cameras)."""
    out = []
    for vc, tc in parts:
        s, _ = E.method_scores(D, m, np.isin(D['cam'], vc)); out.append(s)
    return out


def main():
    Ds = {b: E.load(b) for b in BB}
    cams = sorted(np.unique(Ds['mbv2']['cam'])); parts = E.partitions(cams)
    sup = np.load(os.path.join(RESULTS, 'supervised_scene_scores.npz'))
    fd = np.load(os.path.join(RESULTS, 'frame_dino.npz')) if os.path.exists(os.path.join(RESULTS, 'frame_dino.npz')) else None
    for b in BB:
        D = Ds[b]
        assert (sup['frame_file'] == D['frame_file']).all()
        D['s_full_cal'] = calibrate(D, D['s_full'])
        D['s_patchcore_z_cal'] = calibrate(D, D['s_patchcore_z'])
        D['s_padim_z_cal'] = calibrate(D, D['s_padim_z'])
        D['s_ens'] = D['s_full_cal'] + D['s_patchcore_z_cal'][:, None] + D['s_padim_z_cal'][:, None]
        D['s_sup'] = sup[b]
        D['s_sup_cal'] = calibrate(D, sup[b])
        lf = D['s_ens'][:, 5] / 3.0  # label-free ensemble at w = 0.5 (no selection)
        D['s_hybrid'] = np.stack([a * D['s_sup_cal'] + (1 - a) * lf for a in W_GRID], 1)
        if b == 'dino' and fd is not None:
            D['s_adino'] = fd['win_adino']; D['s_adino_z'] = fd['win_adino_z']; D['s_adino_z_cal'] = calibrate(D, fd['win_adino_z'])
    # multi-backbone ensemble (same windows in every backbone)
    for b in BB:
        Ds[b]['s_ens3'] = sum(Ds[x]['s_ens'] for x in BB)
    methods = ['full', 'full_cal', 'padim_z', 'padim_z_cal', 'patchcore_z_cal', 'ens', 'ens3', 'sup', 'sup_cal', 'hybrid', 'adino', 'adino_z', 'adino_z_cal']
    res = {}
    for b in BB:
        D = Ds[b]; res[b] = {}
        for m in methods:
            if 's_' + m not in D:
                continue
            rows = E.evaluate_method(D, m, parts)
            keys = ['auroc', 'ap', 'tpr', 'fpr', 'g_events', 'c_tpr', 'c_fpr', 'c_events', 'c_first', 'c_fa_events']
            res[b][m] = {k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))] for k in keys}
            res[b][m]['c_delay'] = float(np.nanmedian([r['c_delay'] for r in rows])); res[b][m]['w'] = [r['w'] for r in rows]
            print(f"{b:6s} {m:16s} AUROC {res[b][m]['auroc'][0]:.3f}±{res[b][m]['auroc'][1]:.3f} AP {res[b][m]['ap'][0]:.3f} "
                  f"TPR {100*res[b][m]['tpr'][0]:.1f}/FPR {100*res[b][m]['fpr'][0]:.1f} glob-ev {100*res[b][m]['g_events'][0]:.1f} | "
                  f"cam TPR {100*res[b][m]['c_tpr'][0]:.1f} FPR {100*res[b][m]['c_fpr'][0]:.1f} ev {100*res[b][m]['c_events'][0]:.1f} FA {100*res[b][m]['c_fa_events'][0]:.1f}", flush=True)
    # ---------------- all-partition statistics with Holm correction
    comps = []
    for b in BB:
        for m in ['noattn', 'single', 'full:w1', 'full:w0', 'full:nonorm', 'full_tmean', 'patchcore_z', 'padim_z', 'full_cal', 'ens', 'ens3', 'sup', 'hybrid'] + \
                 (['pixdiff'] if b == 'mbv2' else []) + (['adino_z'] if b == 'dino' else []):
            comps.append((b, m, b, 'full'))
        comps.append((b, 'hybrid', b, 'sup'))
        comps.append((b, 'ens', b, 'sup'))
    for m in ['full', 'padim_z']:
        comps += [('wrn50', m, 'mbv2', m), ('dino', m, 'mbv2', m)]
    stats = []
    for ba, ma, bb_, mb in comps:
        if 's_' + ma.split(':')[0] not in Ds[ba] and ma.split(':')[0] not in ('full',):
            continue
        sa_p, sb_p = per_partition_scores(Ds[ba], ma, parts), per_partition_scores(Ds[bb_], mb, parts)
        # combine: within each partition the test cameras differ; build one vector per partition
        y = Ds['mbv2']['label']; rng = np.random.default_rng(1)
        per, idxs = [], []
        for (vc, tc), sa, sb in zip(parts, sa_p, sb_p):
            tm = np.isin(Ds['mbv2']['cam'], tc)
            evs = np.unique(Ds['mbv2']['event'][tm]); idxs.append([np.where(tm & (Ds['mbv2']['event'] == e))[0] for e in evs])
            per.append(fast_auc(y[tm], sa[tm]) - fast_auc(y[tm], sb[tm]))
        boots = np.zeros(B)
        for k in range(B):
            d = []
            for (sa, sb), idx_of in zip(zip(sa_p, sb_p), idxs):
                sel = np.concatenate([idx_of[i] for i in rng.integers(0, len(idx_of), len(idx_of))])
                d.append(fast_auc(y[sel], sa[sel]) - fast_auc(y[sel], sb[sel]))
            boots[k] = np.mean(d)
        p = max(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())), 1 / B)
        stats.append(dict(a=f'{ba}:{ma}', b=f'{bb_}:{mb}', diff=float(np.mean(per)), per_partition=[round(float(v), 4) for v in per],
                          ci=np.percentile(boots, [2.5, 97.5]).tolist(), p=float(p)))
        print(f"{ba}:{ma} - {bb_}:{mb}: {np.mean(per):+.3f} [{stats[-1]['ci'][0]:+.3f},{stats[-1]['ci'][1]:+.3f}] p={p:.4f} parts={stats[-1]['per_partition']}", flush=True)
    adj = holm([s['p'] for s in stats])
    for s, a in zip(stats, adj):
        s['p_holm'] = float(a)
    # ---------------- label-noise robustness
    wins = json.load(open(os.path.join(CACHE, 'scene_windows.json')))
    keep = np.ones(len(wins), bool)
    for i, w in enumerate(wins):
        if w['label'] == 0:
            x0, y0, x1, y1 = w['box']; bw, bh = x1 - x0, y1 - y0
            ex0, ex1, ey0, ey1 = x0 - 0.5 * bw, x1 + 0.5 * bw, y0 - 2 * bh, y1
            if not (w['x'] + w['s'] <= ex0 or w['x'] >= ex1 or w['y'] + w['s'] <= ey0 or w['y'] >= ey1):
                keep[i] = False
    noise = dict(removed_normal=int((~keep).sum()), total_normal=int(sum(1 for w in wins if w['label'] == 0)), auroc={})
    for b in BB:
        D = Ds[b]; noise['auroc'][b] = {}
        for m in ['full', 'padim_z', 'ens']:
            vals_all, vals_keep = [], []
            for (vc, tc), s in zip(parts, per_partition_scores(D, m, parts)):
                tm = np.isin(D['cam'], tc)
                vals_all.append(roc_auc_score(D['label'][tm], s[tm])); vals_keep.append(roc_auc_score(D['label'][tm & keep], s[tm & keep]))
            noise['auroc'][b][m] = dict(all=[float(np.mean(vals_all)), float(np.std(vals_all))], cleaned=[float(np.mean(vals_keep)), float(np.std(vals_keep))])
    print('label noise', json.dumps(noise), flush=True)
    json.dump(dict(methods=res, stats=stats, label_noise=noise), open(os.path.join(RESULTS, 'eval_revision.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
