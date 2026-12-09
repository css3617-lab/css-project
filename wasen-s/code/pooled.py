"""Pooled-normal-model protocol (paper Sec. 3.3, 5.1) with three backbones.

All 1,661 frames, 4,983 windows (1 smoke + 2 normal per frame) resized to 224x224.
Splits: event-disjoint (60/15/25 %) and camera-disjoint, five random partitions each.
Methods: PatchCore (coreset 3,000 of 50,000 normal patches), PaDiM (per-position Gaussian, 100 dims),
Gaussian-AD (mean-pooled last-scale embedding), supervised logistic regression (uses labels; reference).
python pooled.py extract BACKBONE  |  python pooled.py eval [BACKBONE ...]
"""
import os, sys, json, time
import numpy as np, cv2
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from common import *

N_PART = 5
EVAL_OUT = os.environ.get('WASEN_EVAL_OUT', 'eval_pooled.json')  # file name in results/
SAVE_SCORES = os.environ.get('WASEN_SAVE_SCORES') == '1'      # also write results/pooled_scores_<bb>.npz


def all_windows():
    frames = load_index()
    wins = []
    for cam in sorted({f['cam'] for f in frames}):
        cf = [f for f in frames if f['cam'] == cam]
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(cam))
        for w in make_windows(cf, seed=seed):
            fr = cf[w['frame']]
            wins.append(dict(file=fr['file'], cam=cam, event=fr['event'], label=w['label'], x=w['x'], y=w['y'], s=w['s']))
    return wins


def extract(bb):
    from extract import Extractor
    ex = Extractor(bb)
    wins = all_windows()
    out = os.path.join(CACHE, f'pooled_{bb}.npy')
    if os.path.exists(out):
        return
    F = None
    t0 = time.time(); last = None
    for i, w in enumerate(wins):
        if w['file'] != last:
            im = cv2.imread(os.path.join(DATA, 'images', w['file']))[:, :, ::-1]; last = w['file']
        x0, y0, s = int(round(w['x'])), int(round(w['y'])), int(round(w['s']))
        crop = cv2.resize(np.ascontiguousarray(im[y0:y0 + s, x0:x0 + s]), (224, 224), interpolation=cv2.INTER_AREA)
        f = ex(crop)  # (28, 28, D)
        if F is None:
            F = np.lib.format.open_memmap(out + '.tmp.npy', mode='w+', dtype=np.float16, shape=(len(wins),) + f.shape)
        F[i] = f
        if (i + 1) % 500 == 0:
            print(f'pooled {bb} {i + 1}/{len(wins)} {(time.time() - t0) / (i + 1):.3f}s/win', flush=True)
    F.flush(); del F
    os.replace(out + '.tmp.npy', out)
    json.dump(wins, open(os.path.join(CACHE, 'pooled_windows.json'), 'w'))


def local_avg(F, chunk=500):  # (N, h, w, d), computed in chunks to bound memory
    out = np.empty_like(F)
    h, w = F.shape[1:3]
    for i in range(0, len(F), chunk):
        p = np.pad(F[i:i + chunk], ((0, 0), (1, 1), (1, 1), (0, 0)), mode='reflect')
        out[i:i + chunk] = sum(p[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)) / 9.0
    return out


def coreset(X, n, rng):
    """Greedy k-center coreset on a random 128-d projection (PatchCore)."""
    P = rng.standard_normal((X.shape[1], 128)).astype(np.float32) / np.sqrt(128)
    Z = X @ P
    sel = [int(rng.integers(len(Z)))]
    d = np.linalg.norm(Z - Z[sel[0]], axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(d)); sel.append(j)
        d = np.minimum(d, np.linalg.norm(Z - Z[j], axis=1))
    return X[sel]


def nn_dist(Q, M, bs=4096):
    Mn = (M ** 2).sum(1)
    out = np.empty(len(Q), np.float32)
    for i in range(0, len(Q), bs):
        q = Q[i:i + bs]
        d2 = (q ** 2).sum(1)[:, None] + Mn[None] - 2 * q @ M.T
        out[i:i + bs] = np.sqrt(np.maximum(d2.min(1), 0))
    return out


def splits(wins, kind, p):
    key = np.array([w['event'] if kind == 'E' else w['cam'] for w in wins])
    u = np.random.default_rng(100 + p).permutation(np.unique(key))
    n = len(u); a, b = int(round(0.6 * n)), int(round(0.75 * n))
    return np.isin(key, u[:a]), np.isin(key, u[a:b]), np.isin(key, u[b:])


def run_methods(F, y, tr, va, te, bb, rng):
    N, h, w, D = F.shape
    last = dict(mbv2=160, wrn50=96, dino=96)[bb]
    res = {}
    # PatchCore
    Fl = local_avg(F)
    trn = np.where(tr & (y == 0))[0]
    R = (rng.standard_normal((D, 128)) / np.sqrt(128)).astype(np.float32)  # random projection for speed
    pats = Fl[trn].reshape(-1, D)
    pats = pats[rng.choice(len(pats), min(50000, len(pats)), replace=False)] @ R
    M = coreset(pats, 3000, rng)
    ev = np.where(va | te)[0]
    sc = np.full(N, np.nan, np.float32)
    sc[ev] = nn_dist(Fl[ev].reshape(-1, D) @ R, M).reshape(len(ev), h * w).max(1)
    res['PatchCore'] = sc
    del Fl
    # PaDiM: per position Gaussian on 100 random dims
    ch = np.sort(rng.choice(D, min(100, D), replace=False))
    X = F[..., ch].reshape(N, h * w, -1)
    mu = X[trn].mean(0)
    sc = np.zeros((N, h * w), np.float32)
    for k in range(h * w):
        lw = LedoitWolf().fit(X[trn, k])
        Pk = np.linalg.inv(lw.covariance_)
        r = X[:, k] - mu[k]
        sc[:, k] = np.sqrt(np.maximum(np.einsum('nd,de,ne->n', r, Pk, r), 0))
    res['PaDiM'] = sc.max(1)
    del X
    # Gaussian-AD on mean-pooled last-scale embedding
    E = F[..., -last:].mean((1, 2))
    lw = LedoitWolf().fit(E[trn]); P = np.linalg.inv(lw.covariance_); r = E - E[trn].mean(0)
    res['Gaussian-AD'] = np.sqrt(np.maximum(np.einsum('nd,de,ne->n', r, P, r), 0))
    # kNN on full mean-pooled embedding (5-NN mean distance)
    Ef = F.mean((1, 2))
    Mn = Ef[trn]
    d2 = (Ef ** 2).sum(1)[:, None] + (Mn ** 2).sum(1)[None] - 2 * Ef @ Mn.T
    d2[trn, np.arange(len(trn))] = np.inf  # a training window is not its own neighbour
    res['kNN-embedding'] = np.sqrt(np.maximum(np.sort(d2, 1)[:, :5], 0)).mean(1)
    # supervised reference
    scl = StandardScaler().fit(Ef[tr])
    lr = LogisticRegression(C=0.1, max_iter=3000).fit(scl.transform(Ef[tr]), y[tr])
    res['Supervised LR (labels)'] = lr.decision_function(scl.transform(Ef))
    out = {}
    for m, s in res.items():
        thr = np.percentile(s[va & (y == 0)], 95)
        out[m] = dict(auroc=roc_auc_score(y[te], s[te]), ap=average_precision_score(y[te], s[te]),
                      tpr=float((s[te & (y == 1)] >= thr).mean()), fpr=float((s[te & (y == 0)] >= thr).mean()))
    out['_scores'] = res
    return out


def evaluate(bbs):
    wins = json.load(open(os.path.join(CACHE, 'pooled_windows.json')))
    y = np.array([w['label'] for w in wins])
    scene_cams = set(f['cam'] for f in scene_frames(load_index()))
    fn_out = os.path.join(RESULTS, EVAL_OUT)
    allres = json.load(open(fn_out)) if os.path.exists(fn_out) else {}
    for bb in bbs:
        fn = os.path.join(CACHE, f'pooled_{bb}.npy')
        if not os.path.exists(fn):
            continue
        F16 = np.load(fn, mmap_mode='r')
        # 2x2 average pooling to the 14x14 (stride-16) grid of the pooled setting (paper Sec. 4.3)
        F = np.empty((F16.shape[0], 14, 14, F16.shape[3]), np.float32)
        for i in range(0, len(F16), 500):
            a = np.asarray(F16[i:i + 500], np.float32)
            F[i:i + 500] = a.reshape(len(a), 14, 2, 14, 2, -1).mean((2, 4))
        del F16
        allres[bb] = {}
        saved = {'label': y}
        for kind in 'EC':
            rows = []
            for p in range(N_PART):
                tr, va, te = splits(wins, kind, p)
                rows.append(run_methods(F, y, tr, va, te, bb, np.random.default_rng(p)))
                for m, s in rows[-1].pop('_scores').items():
                    saved[f'{kind}{p + 1}|{m}'] = np.asarray(s, np.float32)
                print(bb, kind, p, {m: round(v['auroc'], 3) for m, v in rows[-1].items()}, flush=True)
            allres[bb][kind] = {m: {k: [float(np.mean([r[m][k] for r in rows])), float(np.std([r[m][k] for r in rows]))]
                                    for k in ['auroc', 'ap', 'tpr', 'fpr']} for m in rows[0]}
        json.dump(allres, open(fn_out, 'w'), indent=1)
        if SAVE_SCORES:
            np.savez_compressed(os.path.join(RESULTS, f'pooled_scores_{bb}.npz'), **saved)
    return allres


if __name__ == '__main__':
    if sys.argv[1] == 'extract':
        extract(sys.argv[2])
    else:
        evaluate(sys.argv[2:] or ['mbv2', 'wrn50', 'dino'])
