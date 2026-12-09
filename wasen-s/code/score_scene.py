"""Scene-specific scoring: every event is compared with the history of its own camera.

For each window, the script stores the scores of WASEN-S, its ablations, temporal variants,
PatchCore-S, PaDiM-S and pixel differencing. No smoke label of a test event is used; the only
label use is masking the smoke boxes of *history* frames (paper Sec. 3.3).
Usage: python score_scene.py BACKBONE [cam ...]  -> results/scene_<BACKBONE>_<cam>.npz
"""
import os, sys, time
import numpy as np, cv2
from sklearn.covariance import LedoitWolf
from common import *

N_HIST = 40
PCA_D = 64
W_GRID = np.round(np.arange(0, 1.01, 0.1), 1)
TEMP_K = 3            # frames fused by the temporal variants
TEMP_GAP_MIN = 10     # frames further apart than this are not fused
RNG = np.random.default_rng(0)


def scales_of(bb):
    return dict(mbv2=[32, 96, 160], wrn50=[96, 96], dino=[96, 96], dinov2=[96, 96], dinov2b=[96, 96])[bb]


def load_feat(bb, fr, last_only=False):
    f = np.load(os.path.join(CACHE, bb, fr['file'].replace('.jpg', '.npy'))).astype(np.float32)
    if last_only:
        f = f[..., -scales_of(bb)[-1]:]
    return f


def attend(x):
    """Parameter-free linear self-attention over all cells (paper Eq. 1). x: (h, w, d)."""
    h, w, d = x.shape
    X = x.reshape(-1, d)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    phi = np.where(Xs > 0, Xs + 1, np.exp(np.minimum(Xs, 0)))  # ELU + 1
    KV = phi.T @ X
    Z = phi.sum(0)
    A = (phi @ KV) / (phi @ Z)[:, None]
    return (X + A).reshape(h, w, d)


def robust_z(m):
    med = np.median(m)
    mad = np.median(np.abs(m - med)) * 1.4826 + 1e-6
    return (m - med) / mad


def knn_map(t, H, Hmask):
    """min over history frames and 3x3 neighbourhood of ||t_i - h||. t: (h,w,d); H: (F,h,w,d)."""
    F, gh, gw, d = H.shape
    Hp = np.pad(H, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='edge')
    Mp = np.pad(Hmask, ((0, 0), (1, 1), (1, 1)), constant_values=True)
    Hn = np.einsum('fhwd,fhwd->fhw', Hp, Hp)
    tn = np.einsum('hwd,hwd->hw', t, t)
    best = np.full((gh, gw), np.inf, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            Hs = Hp[:, 1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw]
            d2 = tn[None] + Hn[:, 1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw] - 2 * np.einsum('hwd,fhwd->fhw', t, Hs)
            d2[Mp[:, 1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw]] = np.inf
            best = np.minimum(best, d2.min(0))
    best[~np.isfinite(best)] = np.nanmax(best[np.isfinite(best)])
    return np.sqrt(np.maximum(best, 0))


class GaussModel:
    """Per-cell mean, covariance pooled over cells (Ledoit-Wolf)."""
    def __init__(self, H, Hmask):
        valid = ~Hmask
        cnt = valid.sum(0)
        mu = (H * valid[..., None]).sum(0) / np.maximum(cnt, 1)[..., None]
        glob = H[valid].mean(0)
        mu[cnt == 0] = glob
        self.mu = mu
        R = (H - mu[None])[valid]
        idx = RNG.choice(len(R), min(len(R), 40000), replace=False)
        lw = LedoitWolf().fit(R[idx])
        self.P = np.linalg.inv(lw.covariance_).astype(np.float32)

    def __call__(self, t):
        r = t - self.mu
        return np.sqrt(np.maximum(np.einsum('hwd,de,hwe->hw', r, self.P, r), 0))


def window_max(m, wins_cells):
    return np.array([m[r0:r1, c0:c1].max() for (r0, r1, c0, c1) in wins_cells], np.float32)


def local_avg(f):
    p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode='reflect')
    h, w = f.shape[:2]
    return sum(p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)) / 9.0


class WasenModel:
    """PCA(64) on history tokens, then Mahalanobis (per-cell mean, pooled LW covariance) and kNN maps."""
    def __init__(self, H_tok, Hmask):
        Hv = H_tok[~Hmask]
        idx = RNG.choice(len(Hv), min(len(Hv), 30000), replace=False)
        S = Hv[idx]
        self.mean = S.mean(0)
        U, s, Vt = np.linalg.svd(S - self.mean, full_matrices=False)
        self.P = Vt[:PCA_D].T.astype(np.float32)
        self.Hp = ((H_tok - self.mean) @ self.P).astype(np.float32)
        self.Hmask = Hmask
        self.gm = GaussModel(self.Hp, Hmask)

    def __call__(self, t):
        tp = ((t - self.mean) @ self.P).astype(np.float32)
        return self.gm(tp), knn_map(tp, self.Hp, self.Hmask)


def main():
    bb = sys.argv[1]
    frames = load_index()
    sfr = scene_frames(frames)
    cams = sys.argv[2:] or sorted({f['cam'] for f in sfr})
    os.makedirs(RESULTS, exist_ok=True)
    for cam in cams:
        outfn = os.path.join(RESULTS, f'scene_{bb}_{cam}.npz')
        if os.path.exists(outfn):
            continue
        t0 = time.time()
        cf = [f for f in sfr if f['cam'] == cam]
        events = sorted({f['event'] for f in cf})
        gh, gw, _ = grid_shape(cf[0]['W'], cf[0]['H'])
        # deterministic per-camera windows: seed derived from camera name
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(cam))
        wins = make_windows(cf, seed=seed)
        rec = {k: [] for k in ['frame_file', 'event', 'label', 'time', 'box_w_frac', 'win_frac']}
        S = {}

        def put(key, vals):
            S.setdefault(key, []).append(vals)

        for ev in events:
            global RNG
            RNG = np.random.default_rng(sum(ord(c) * (i + 1) for i, c in enumerate(ev)))  # reproducible per event
            test = [f for f in cf if f['event'] == ev]
            hist_all = [f for f in cf if f['event'] != ev]
            hidx = np.unique(np.linspace(0, len(hist_all) - 1, min(N_HIST, len(hist_all))).round().astype(int))
            hist = [hist_all[i] for i in hidx]
            Hmask = np.stack([box_mask(f, gh, gw) for f in hist])
            Hraw = np.stack([load_feat(bb, f) for f in hist])
            ev_wins = [[w for w in wins if cf[w['frame']]['file'] == f['file']] for f in test]
            ev_cells = [[window_cells(w, f) for w in ws] for ws, f in zip(ev_wins, test)]
            for f, ws in zip(test, ev_wins):
                for w in ws:
                    rec['frame_file'].append(f['file']); rec['event'].append(ev); rec['label'].append(w['label'])
                    rec['time'].append(f['time']); rec['box_w_frac'].append(f['box_w_frac']); rec['win_frac'].append(w['s'] / f['W'])

            ls = scales_of(bb)[-1]
            models = {}
            models['full'] = WasenModel(np.stack([attend(h) for h in Hraw]), Hmask)
            models['noattn'] = WasenModel(Hraw, Hmask)
            models['single'] = WasenModel(np.stack([attend(h[..., -ls:]) for h in Hraw]), Hmask)
            tok = dict(full=lambda t: attend(t), noattn=lambda t: t, single=lambda t: attend(t[..., -ls:]))
            Hpc = np.stack([local_avg(h) for h in Hraw])
            D = Hraw.shape[-1]
            ch = np.sort(np.random.default_rng(7).choice(D, min(100, D), replace=False))
            gm_padim = GaussModel(Hraw[..., ch], Hmask)
            del Hraw
            if bb == 'mbv2':
                Hg = np.stack([read_frame(f, gray=True).astype(np.float32) for f in hist])
                med = np.median(Hg, 0); del Hg
            zc = {k: [] for k in models}
            for f, cells in zip(test, ev_cells):
                t = load_feat(bb, f)
                for name, mdl in models.items():
                    mm, mk = mdl(tok[name](t))
                    zm, zk = robust_z(mm), robust_z(mk)
                    comb = np.stack([w * zm + (1 - w) * zk for w in W_GRID]).astype(np.float32)
                    zc[name].append(comb)
                    put(name, np.stack([window_max(c, cells) for c in comb], 1))
                    if name in ('full', 'noattn'):
                        pre = 'nonorm' if name == 'full' else 'noattn_nonorm'
                        put(pre + '_maha', window_max(mm, cells)); put(pre + '_knn', window_max(mk, cells))
                m = knn_map(local_avg(t), Hpc, Hmask)
                put('patchcore', window_max(m, cells)); put('patchcore_z', window_max(robust_z(m), cells))
                m = gm_padim(t[..., ch])
                put('padim', window_max(m, cells)); put('padim_z', window_max(robust_z(m), cells))
                if bb == 'mbv2':
                    g = read_frame(f, gray=True).astype(np.float32)
                    g *= np.median(med) / max(np.median(g), 1)
                    d = np.abs(g - med)
                    d = np.pad(d, ((0, gh * STRIDE - d.shape[0]), (0, 0)), mode='edge')
                    put('pixdiff', window_max(d.reshape(gh, STRIDE, gw, STRIDE).mean((1, 3)), cells))
            del models, Hpc
            # temporal fusion (causal): mean / min over the last TEMP_K frames of the event
            times = [np.datetime64(f['time']) for f in test]
            for name in zc:
                for i, cells in enumerate(ev_cells):
                    j = i
                    while j > 0 and i - (j - 1) < TEMP_K and (times[i] - times[j - 1]) / np.timedelta64(1, 'm') <= TEMP_GAP_MIN:
                        j -= 1
                    stack = np.stack(zc[name][j:i + 1])
                    put(f'{name}_tmean', np.stack([window_max(c, cells) for c in stack.mean(0)], 1))
                    put(f'{name}_tmin', np.stack([window_max(c, cells) for c in stack.min(0)], 1))
                    put(f'{name}_tlen', np.full(len(cells), i - j + 1, np.float32))
            del zc
            print(f'  {cam} {ev}: {len(test)} frames, {len(hist)} history', flush=True)
        out = {k: np.array(v) for k, v in rec.items()}
        for k, v in S.items():
            out['s_' + k] = np.concatenate(v, 0)
        np.savez_compressed(outfn, **out)
        print(f'{bb} {cam}: {len(cf)} frames {len(rec["label"])} windows {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
