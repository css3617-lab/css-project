"""Frame-level evaluation (reviewer point 2) and an AnomalyDINO-style baseline (reviewer point 4).

For every scene frame the full anomaly map is computed (WASEN-S for the w grid and PaDiM-S with per-frame
normalisation; for DINO also AnomalyDINO-S). We store
  S_in  = maximum over the cells of the annotated smoke box (dilated by one cell), and
  S_out = maximum over the cells outside a generous smoke region (box widened by one box width on each side,
          raised by two box heights and lowered by one), i.e. the part of the frame that should not alarm.
A frame alarm at threshold t is a correct detection if S_in >= t and contains a false alarm if S_out >= t.
AnomalyDINO-S: cosine distance of each cell token to its nearest neighbour in a memory of 20,000 unmasked history
tokens (any position), as in AnomalyDINO (Damm et al., 2025) but with DINO ViT-S/8 instead of DINOv2.
python frame_level.py BACKBONE  -> results/frame_<BACKBONE>.npz
"""
import os, sys, time
import numpy as np
from common import *
import score_scene as SS

W_GRID = SS.W_GRID


def regions(fr, gh, gw):
    sc = FRAME_W / fr['W']
    x0, y0, x1, y1 = [v * sc / STRIDE for v in fr['box']]
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    inside = box_mask(fr, gh, gw, pad_cells=1)
    ex = np.zeros((gh, gw), bool)
    ex[max(int(y0 - 2 * bh) - 1, 0):int(np.ceil(y1 + bh)) + 1, max(int(x0 - bw) - 1, 0):int(np.ceil(x1 + bw)) + 1] = True
    return inside, ~ex


def adino_map(t, M):
    q = t.reshape(-1, t.shape[-1]); q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    best = np.empty(len(q), np.float32)
    for i in range(0, len(q), 2048):
        best[i:i + 2048] = (q[i:i + 2048] @ M.T).max(1)
    return (1 - best).reshape(t.shape[:2])


def main():
    bb = sys.argv[1]
    frames = load_index(); sfr = scene_frames(frames)
    rec = {k: [] for k in ['frame_file', 'cam', 'event', 'time', 'wasen_in', 'wasen_out', 'padim_in', 'padim_out',
                           'adino_in', 'adino_out', 'out_cells']}
    win_adino, win_adino_z = [], []
    t0 = time.time()
    for cam in sorted({f['cam'] for f in sfr}):
        cf = [f for f in sfr if f['cam'] == cam]
        gh, gw, _ = grid_shape(cf[0]['W'], cf[0]['H'])
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(cam))
        wins = make_windows(cf, seed=seed)
        for ev in sorted({f['event'] for f in cf}):
            SS.RNG = np.random.default_rng(sum(ord(c) * (i + 1) for i, c in enumerate(ev)))
            test = [f for f in cf if f['event'] == ev]
            hist_all = [f for f in cf if f['event'] != ev]
            hist = [hist_all[i] for i in np.unique(np.linspace(0, len(hist_all) - 1, min(SS.N_HIST, len(hist_all))).round().astype(int))]
            Hmask = np.stack([box_mask(f, gh, gw) for f in hist])
            Hraw = np.stack([SS.load_feat(bb, f) for f in hist])
            mdl = SS.WasenModel(np.stack([SS.attend(h) for h in Hraw]), Hmask)
            D = Hraw.shape[-1]
            ch = np.sort(np.random.default_rng(7).choice(D, min(100, D), replace=False)); gp = SS.GaussModel(Hraw[..., ch], Hmask)
            if bb == 'dino':
                V = Hraw[~Hmask]; V = V[np.random.default_rng(11).choice(len(V), min(20000, len(V)), replace=False)]
                M = (V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
            del Hraw
            for f in test:
                feat = SS.load_feat(bb, f)
                inside, outside = regions(f, gh, gw)
                mm, mk = mdl(SS.attend(feat)); zm, zk = SS.robust_z(mm), SS.robust_z(mk)
                comb = np.stack([w * zm + (1 - w) * zk for w in W_GRID])
                pd = SS.robust_z(gp(feat[..., ch]))
                rec['frame_file'].append(f['file']); rec['cam'].append(cam); rec['event'].append(ev); rec['time'].append(f['time'])
                rec['wasen_in'].append(comb[:, inside].max(1)); rec['wasen_out'].append(comb[:, outside].max(1))
                rec['padim_in'].append(pd[inside].max()); rec['padim_out'].append(pd[outside].max())
                rec['out_cells'].append(int(outside.sum()))
                if bb == 'dino':
                    am = adino_map(feat, M); az = SS.robust_z(am)
                    rec['adino_in'].append(az[inside].max()); rec['adino_out'].append(az[outside].max())
                    cells = [window_cells(w, f) for w in wins if cf[w['frame']]['file'] == f['file']]
                    win_adino.append(SS.window_max(am, cells)); win_adino_z.append(SS.window_max(az, cells))
            print(f'{bb} {cam} {ev} {len(test)} frames, {time.time() - t0:.0f}s', flush=True)
    out = {k: np.array(v) for k, v in rec.items() if len(v)}
    if bb == 'dino':
        out['win_adino'] = np.concatenate(win_adino); out['win_adino_z'] = np.concatenate(win_adino_z)
    np.savez_compressed(os.path.join(RESULTS, f'frame_{bb}.npz'), **out)
    print('saved', bb, flush=True)


if __name__ == '__main__':
    main()
