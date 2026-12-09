"""Evaluate the scene-specific protocol: 5 camera partitions (5 validation / 14 test cameras).

python evaluate.py  -> results/eval_scene.json, results/tables_scene.md
"""
import os, glob, json, sys
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from common import RESULTS

N_PART, N_VAL, N_BOOT = 5, 5, 2000
W_GRID = np.round(np.arange(0, 1.01, 0.1), 1)


def load(bb):
    files = sorted(glob.glob(os.path.join(RESULTS, f'scene_{bb}_*.npz')))
    if not files:
        return None
    D = {}
    for fn in files:
        d = np.load(fn, allow_pickle=False)
        cam = os.path.basename(fn)[len(f'scene_{bb}_'):-4]
        n = len(d['label'])
        for k in d.files:
            D.setdefault(k, []).append(d[k])
        D.setdefault('cam', []).append(np.array([cam] * n))
    return {k: np.concatenate(v, 0) for k, v in D.items()}


def partitions(cams):
    out = []
    for p in range(N_PART):
        perm = np.random.default_rng(p).permutation(cams)
        out.append((sorted(perm[:N_VAL]), sorted(perm[N_VAL:])))
    return out


def method_scores(D, m, val_mask):
    """Return (score vector over all windows, chosen w or None) for method m, selecting on validation."""
    y = D['label']
    if m.endswith(':nonorm'):
        pre = 's_nonorm_' if m.startswith('full') else 's_noattn_nonorm_'
        a, b = D[pre + 'maha'], D[pre + 'knn']
        vn = val_mask & (y == 0)
        za = (a - a[vn].mean()) / (a[vn].std() + 1e-9)
        zb = (b - b[vn].mean()) / (b[vn].std() + 1e-9)
        cols = np.stack([w * za + (1 - w) * zb for w in W_GRID], 1)
    elif m.endswith(':w1') or m.endswith(':w0'):
        cols = D['s_' + m.split(':')[0]][:, [10 if m.endswith('w1') else 0]]
    else:
        cols = D['s_' + m]
    if cols.ndim == 1:
        return cols, None
    if cols.shape[1] == 1:
        return cols[:, 0], None
    aps = [average_precision_score(y[val_mask], cols[val_mask, j]) for j in range(cols.shape[1])]
    j = int(np.argmax(aps))
    return cols[:, j], float(W_GRID[j])


def event_stats(D, s, test_mask, thr_of_event):
    """Event-level detection with a threshold per event (global or camera-specific)."""
    res = []
    for ev in np.unique(D['event'][test_mask]):
        m = test_mask & (D['event'] == ev)
        thr = thr_of_event(ev)
        sm = m & (D['label'] == 1)
        times = D['time'][sm].astype('datetime64[s]')
        order = np.argsort(times)
        hit = s[sm][order] >= thr
        t0 = times[order][0]
        det = hit.any()
        delay = float((times[order][np.argmax(hit)] - t0) / np.timedelta64(60, 's')) if det else np.nan
        fa = (s[m & (D['label'] == 0)] >= thr).any()
        res.append(dict(event=ev, detected=bool(det), first=bool(hit[0]), delay=delay, false_alarm=bool(fa),
                        tpr=float(hit.mean()), fpr=float((s[m & (D['label'] == 0)] >= thr).mean())))
    return res


def evaluate_method(D, m, parts):
    y = D['label']
    rows = []
    for pi, (vc, tc) in enumerate(parts):
        vm, tm = np.isin(D['cam'], vc), np.isin(D['cam'], tc)
        s, w = method_scores(D, m, vm)
        thr = np.percentile(s[vm & (y == 0)], 95)
        r = dict(part=pi, w=w, auroc=roc_auc_score(y[tm], s[tm]), ap=average_precision_score(y[tm], s[tm]),
                 tpr=float((s[tm & (y == 1)] >= thr).mean()), fpr=float((s[tm & (y == 0)] >= thr).mean()))
        eg = event_stats(D, s, tm, lambda ev: thr)
        # camera-specific threshold: 95th percentile of normal windows of the camera's other events
        def cam_thr(ev):
            cam = D['cam'][D['event'] == ev][0]
            mm = (D['cam'] == cam) & (D['event'] != ev) & (y == 0)
            return np.percentile(s[mm], 95)
        thr_cam = {ev: cam_thr(ev) for ev in np.unique(D['event'][tm])}
        ec = event_stats(D, s, tm, lambda ev: thr_cam[ev])
        thr_vec = np.array([thr_cam.get(ev, np.nan) for ev in D['event']])
        r.update(g_events=np.mean([e['detected'] for e in eg]), g_first=np.mean([e['first'] for e in eg]),
                 g_delay=float(np.nanmedian([e['delay'] for e in eg])) if any(e['detected'] for e in eg) else np.nan,
                 c_tpr=float((s[tm & (y == 1)] >= thr_vec[tm & (y == 1)]).mean()),
                 c_fpr=float((s[tm & (y == 0)] >= thr_vec[tm & (y == 0)]).mean()),
                 c_events=np.mean([e['detected'] for e in ec]), c_first=np.mean([e['first'] for e in ec]),
                 c_delay=float(np.nanmedian([e['delay'] for e in ec])) if any(e['detected'] for e in ec) else np.nan,
                 c_fa_events=np.mean([e['false_alarm'] for e in ec]), n_test_events=len(ec),
                 c_events_detail=ec)
        rows.append(r)
    return rows


def bootstrap(D, s_a, s_b, test_mask, seed=0):
    """Event-clustered bootstrap of AUROC(a), AUROC(b) and the paired difference a - b."""
    y = D['label']
    evs = np.unique(D['event'][test_mask])
    idx_of = {e: np.where(test_mask & (D['event'] == e))[0] for e in evs}
    rng = np.random.default_rng(seed)
    A, B = [], []
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_of[e] for e in rng.choice(evs, len(evs), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        A.append(roc_auc_score(y[idx], s_a[idx])); B.append(roc_auc_score(y[idx], s_b[idx]) if s_b is not None else 0)
    A, B = np.array(A), np.array(B)
    d = A - B
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return dict(ci_a=np.percentile(A, [2.5, 97.5]).tolist(), diff=float(np.mean(d)),
                ci_diff=np.percentile(d, [2.5, 97.5]).tolist(), p=float(p))


METHODS = ['full', 'noattn', 'single', 'full:w1', 'full:w0', 'full:nonorm', 'noattn:nonorm',
           'full_tmean', 'full_tmin', 'noattn_tmean', 'noattn_tmin',
           'patchcore', 'patchcore_z', 'padim', 'padim_z', 'pixdiff']


def main():
    bbs = sys.argv[1:] or ['mbv2', 'wrn50', 'dino']
    out = {}
    for bb in bbs:
        D = load(bb)
        if D is None:
            continue
        cams = sorted(np.unique(D['cam']))
        parts = partitions(cams)
        y = D['label']
        out[bb] = dict(n_windows=int(len(y)), n_smoke=int(y.sum()), n_events=int(len(np.unique(D['event']))), n_cams=len(cams),
                       partitions=[dict(val=v, test=t) for v, t in parts], methods={})
        vm0, tm0 = np.isin(D['cam'], parts[0][0]), np.isin(D['cam'], parts[0][1])
        ref, _ = method_scores(D, 'full', vm0)
        for m in METHODS:
            if m == 'pixdiff' and 's_pixdiff' not in D:
                continue
            rows = evaluate_method(D, m, parts)
            s0, w0 = method_scores(D, m, vm0)
            bs = bootstrap(D, s0, ref, tm0)
            # per camera (all 19 cameras, partition-1 settings) and plume-size tertiles (partition-1 test)
            percam = {c: float(roc_auc_score(y[D['cam'] == c], s0[D['cam'] == c])) for c in cams}
            sm = tm0 & (y == 1)
            q = np.percentile(D['box_w_frac'][sm], [100 / 3, 200 / 3])
            terc = []
            for lo, hi in [(-1, q[0]), (q[0], q[1]), (q[1], 9)]:
                mm = tm0 & ((y == 0) | ((D['box_w_frac'] > lo) & (D['box_w_frac'] <= hi)))
                terc.append(float(roc_auc_score(y[mm], s0[mm])))
            keys = ['auroc', 'ap', 'tpr', 'fpr', 'g_events', 'g_first', 'g_delay', 'c_tpr', 'c_fpr', 'c_events', 'c_first', 'c_delay', 'c_fa_events']
            summ = {k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))] for k in keys}
            summ['w'] = [r['w'] for r in rows]
            summ['delay_median_of_medians'] = float(np.nanmedian([r['c_delay'] for r in rows]))
            out[bb]['methods'][m] = dict(summary=summ, part1=dict(auroc=rows[0]['auroc'], boot=bs, tertile_edges=q.tolist(), tertiles=terc,
                                                                  events_cam=rows[0]['c_events_detail']),
                                         per_camera=percam, per_part=[{k: v for k, v in r.items() if k != 'c_events_detail'} for r in rows])
            print(f"{bb:6s} {m:15s} AUROC {summ['auroc'][0]:.3f}±{summ['auroc'][1]:.3f} AP {summ['ap'][0]:.3f} "
                  f"TPR {100*summ['tpr'][0]:.1f} FPR {100*summ['fpr'][0]:.1f} | cam-thr TPR {100*summ['c_tpr'][0]:.1f} FPR {100*summ['c_fpr'][0]:.1f} "
                  f"events {100*summ['c_events'][0]:.1f}% | p1 {rows[0]['auroc']:.3f} Δ {bs['diff']:+.3f} p={bs['p']:.3f}", flush=True)
    json.dump(out, open(os.path.join(RESULTS, 'eval_scene.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
