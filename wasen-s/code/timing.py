"""Run time per frame (median over 15 frames of camera om-s, 2 CPU threads)."""
import time, json, os, numpy as np
from common import *
import score_scene as SS
from extract import Extractor
fr = [f for f in scene_frames(load_index()) if f['cam'] == 'om-s-mobo-c']
ev = sorted({f['event'] for f in fr})[0]
test = [f for f in fr if f['event'] == ev][:15]
hist_all = [f for f in fr if f['event'] != ev]
hist = [hist_all[i] for i in np.unique(np.linspace(0, len(hist_all) - 1, 40).round().astype(int))]
out = {}
for bb in ['mbv2', 'wrn50', 'dino']:
    ex = Extractor(bb); gh, gw, _ = grid_shape(fr[0]['W'], fr[0]['H'])
    Hmask = np.stack([box_mask(f, gh, gw) for f in hist]); Hraw = np.stack([SS.load_feat(bb, f) for f in hist])
    SS.RNG = np.random.default_rng(0)
    m_full = SS.WasenModel(np.stack([SS.attend(h) for h in Hraw]), Hmask)
    Hpc = np.stack([SS.local_avg(h) for h in Hraw]); D = Hraw.shape[-1]
    ch = np.sort(np.random.default_rng(7).choice(D, min(100, D), replace=False)); gp = SS.GaussModel(Hraw[..., ch], Hmask)
    T = {k: [] for k in ['read', 'backbone', 'attn_pca', 'maha', 'knn', 'norm', 'patchcore', 'padim']}
    for f in test:
        t = time.perf_counter(); rgb = read_frame(f); T['read'].append(time.perf_counter() - t)
        t = time.perf_counter(); feat = ex(rgb).astype(np.float32); T['backbone'].append(time.perf_counter() - t)
        t = time.perf_counter(); tok = SS.attend(feat); tp = ((tok - m_full.mean) @ m_full.P).astype(np.float32); T['attn_pca'].append(time.perf_counter() - t)
        t = time.perf_counter(); mm = m_full.gm(tp); T['maha'].append(time.perf_counter() - t)
        t = time.perf_counter(); mk = SS.knn_map(tp, m_full.Hp, Hmask); T['knn'].append(time.perf_counter() - t)
        t = time.perf_counter(); z = 0.5 * SS.robust_z(mm) + 0.5 * SS.robust_z(mk); T['norm'].append(time.perf_counter() - t)
        t = time.perf_counter(); SS.robust_z(SS.knn_map(SS.local_avg(feat), Hpc, Hmask)); T['patchcore'].append(time.perf_counter() - t)
        t = time.perf_counter(); SS.robust_z(gp(feat[..., ch])); T['padim'].append(time.perf_counter() - t)
    out[bb] = {k: float(np.median(v) * 1000) for k, v in T.items()}
    print(bb, {k: round(v) for k, v in out[bb].items()}, flush=True)
json.dump(out, open(os.path.join(RESULTS, 'timing.json'), 'w'), indent=1)
