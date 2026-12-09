"""Pooled setting: WASEN embedding (with / without parameter-free linear attention), as in the original WASEN.

Each 224x224 window -> 14x14 fused tokens -> (attention) -> mean-pooled embedding. Scored by the Mahalanobis
distance to the normal training embeddings and the mean distance to their five nearest neighbours, each
standardised with the validation normal windows and combined with w chosen on validation AP.
Also reports AUROC restricted to the test windows of the 19 scene cameras (partition 1).
Results are merged into results/eval_pooled.json.
"""
import os, sys, json
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from common import *
from pooled import splits, N_PART, EVAL_OUT, SAVE_SCORES

W_GRID = np.round(np.arange(0, 1.01, 0.1), 1)


def load_tokens(bb):
    F16 = np.load(os.path.join(CACHE, f'pooled_{bb}.npy'), mmap_mode='r')
    F = np.empty((F16.shape[0], 196, F16.shape[3]), np.float32)
    for i in range(0, len(F16), 500):
        a = np.asarray(F16[i:i + 500], np.float32)
        F[i:i + 500] = a.reshape(len(a), 14, 2, 14, 2, -1).mean((2, 4)).reshape(len(a), 196, -1)
    return F


def attended_embedding(F, mu, sd):
    Xs = (F - mu) / sd
    phi = np.where(Xs > 0, Xs + 1, np.exp(np.minimum(Xs, 0)))
    out = np.empty((len(F), F.shape[2]), np.float32)
    for i in range(0, len(F), 256):  # batched matmuls (BLAS) in chunks
        ph, f = phi[i:i + 256], F[i:i + 256]
        KV = np.matmul(ph.transpose(0, 2, 1), f)
        Z = ph.sum(1)
        A = np.matmul(ph, KV) / np.matmul(ph, Z[..., None])
        out[i:i + 256] = (f + A).mean(1)
    return out


def score_embedding(E, y, tr, va):
    trn = np.where(tr & (y == 0))[0]
    lw = LedoitWolf().fit(E[trn]); P = np.linalg.inv(lw.covariance_); r = E - E[trn].mean(0)
    maha = np.sqrt(np.maximum(np.einsum('nd,de,ne->n', r, P, r), 0))
    M = E[trn]
    d2 = (E ** 2).sum(1)[:, None] + (M ** 2).sum(1)[None] - 2 * E @ M.T
    d2[trn, np.arange(len(trn))] = np.inf
    knn = np.sqrt(np.maximum(np.sort(d2, 1)[:, :5], 0)).mean(1)
    vn = va & (y == 0)
    za = (maha - maha[vn].mean()) / maha[vn].std(); zb = (knn - knn[vn].mean()) / knn[vn].std()
    cols = [w * za + (1 - w) * zb for w in W_GRID]
    j = int(np.argmax([average_precision_score(y[va], c[va]) for c in cols]))
    return cols[j], float(W_GRID[j])


def main(bbs):
    wins = json.load(open(os.path.join(CACHE, 'pooled_windows.json')))
    y = np.array([w['label'] for w in wins]); cam = np.array([w['cam'] for w in wins])
    scene_cams = sorted({f['cam'] for f in scene_frames(load_index())})
    fn_out = os.path.join(RESULTS, EVAL_OUT)
    allres = json.load(open(fn_out))
    for bb in bbs:
        F = load_tokens(bb)
        restricted = {}
        saved = {'label': y}
        for kind in 'EC':
            rows = []
            for p in range(N_PART):
                tr, va, te = splits(wins, kind, p)
                trn = tr & (y == 0)
                mu = F[trn].reshape(-1, F.shape[2]).mean(0); sd = F[trn].reshape(-1, F.shape[2]).std(0) + 1e-6
                Ea = attended_embedding(F, mu, sd); En = F.mean(1)
                res = {}
                res['WASEN embedding'], wa = score_embedding(Ea, y, tr, va)
                res['WASEN embedding, no attention'], wn = score_embedding(En, y, tr, va)
                scl = StandardScaler().fit(Ea[tr])
                res['Supervised LR, attended (labels)'] = LogisticRegression(C=0.1, max_iter=3000).fit(scl.transform(Ea[tr]), y[tr]).decision_function(scl.transform(Ea))
                for m, s in res.items():
                    saved[f'{kind}{p + 1}|{m}'] = np.asarray(s, np.float32)
                out = {}
                for m, s in res.items():
                    thr = np.percentile(s[va & (y == 0)], 95)
                    out[m] = dict(auroc=roc_auc_score(y[te], s[te]), ap=average_precision_score(y[te], s[te]),
                                  tpr=float((s[te & (y == 1)] >= thr).mean()), fpr=float((s[te & (y == 0)] >= thr).mean()))
                    if p == 0:
                        tm = te & np.isin(cam, scene_cams)
                        restricted.setdefault(kind, {})[m] = dict(auroc=float(roc_auc_score(y[tm], s[tm])), n=int(tm.sum()))
                rows.append(out)
                print(bb, kind, p, {m: round(v['auroc'], 3) for m, v in out.items()}, 'w', wa, wn, flush=True)
            for m in rows[0]:
                allres[bb][kind][m] = {k: [float(np.mean([r[m][k] for r in rows])), float(np.std([r[m][k] for r in rows]))] for k in ['auroc', 'ap', 'tpr', 'fpr']}
        allres[bb]['restricted_19cams_p1'] = restricted
        json.dump(allres, open(fn_out, 'w'), indent=1)
        if SAVE_SCORES:
            np.savez_compressed(os.path.join(RESULTS, f'pooled_wasen_scores_{bb}.npz'), **saved)


if __name__ == '__main__':
    main(sys.argv[1:] or ['mbv2', 'wrn50', 'dino'])
