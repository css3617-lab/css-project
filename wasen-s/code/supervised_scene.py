"""Supervised reference under the scene protocol (reviewer point 1).

The scene windows (same order as score_scene.py) are cropped, resized to 224 x 224 and encoded by the same
frozen backbone; the mean-pooled embedding is classified by a logistic regression trained, for every test
camera, on the labelled pooled windows of all OTHER cameras (leave-one-camera-out, 35 cameras). The scores are
therefore camera-disjoint and directly comparable with the label-free scene-specific scores on identical windows.
Also stores the window geometry (for the label-noise check).
python supervised_scene.py extract BACKBONE | python supervised_scene.py score
"""
import os, sys, json, time
import numpy as np, cv2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import *


def scene_windows():
    """Reproduce the window order of score_scene.py exactly."""
    frames = load_index(); sfr = scene_frames(frames)
    out = []
    for cam in sorted({f['cam'] for f in sfr}):
        cf = [f for f in sfr if f['cam'] == cam]
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(cam))
        wins = make_windows(cf, seed=seed)
        for ev in sorted({f['event'] for f in cf}):
            for f in [f for f in cf if f['event'] == ev]:
                for w in wins:
                    if cf[w['frame']]['file'] == f['file']:
                        out.append(dict(cam=cam, event=ev, file=f['file'], label=w['label'], x=w['x'], y=w['y'], s=w['s'],
                                        W=f['W'], H=f['H'], box=f['box']))
    return out


def extract(bb):
    from extract import Extractor
    fn = os.path.join(CACHE, f'scenewin_{bb}.npy')
    if os.path.exists(fn):
        return
    ex = Extractor(bb); wins = scene_windows()
    E = np.zeros((len(wins), sum(dict(mbv2=[288], wrn50=[192], dino=[192])[bb])), np.float32)
    last = None; t0 = time.time()
    for i, w in enumerate(wins):
        if w['file'] != last:
            im = cv2.imread(os.path.join(DATA, 'images', w['file']))[:, :, ::-1]; last = w['file']
        x0, y0, s = int(round(w['x'])), int(round(w['y'])), int(round(w['s']))
        crop = cv2.resize(np.ascontiguousarray(im[y0:y0 + s, x0:x0 + s]), (224, 224), interpolation=cv2.INTER_AREA)
        E[i] = ex(crop).astype(np.float32).mean((0, 1))
        if (i + 1) % 500 == 0:
            print(f'scenewin {bb} {i + 1}/{len(wins)} {(time.time() - t0) / (i + 1):.3f}s/win', flush=True)
    np.save(fn, E)
    json.dump(wins, open(os.path.join(CACHE, 'scene_windows.json'), 'w'))


def pooled_embeddings(bb):
    F = np.load(os.path.join(CACHE, f'pooled_{bb}.npy'), mmap_mode='r')
    E = np.zeros((F.shape[0], F.shape[3]), np.float32)
    for i in range(0, len(F), 500):
        E[i:i + 500] = np.asarray(F[i:i + 500], np.float32).mean((1, 2))
    return E


def site(cam):
    return cam.split('-')[0]


def score():
    """LOCO (other cameras), LOSO (other sites: all cameras on the same mountain removed) and a label-efficiency
    curve: LR trained on K randomly drawn other sites (10 draws per K)."""
    wins = json.load(open(os.path.join(CACHE, 'scene_windows.json')))
    pw = json.load(open(os.path.join(CACHE, 'pooled_windows.json')))
    pcam = np.array([w['cam'] for w in pw]); py = np.array([w['label'] for w in pw]); psite = np.array([site(c) for c in pcam])
    scam = np.array([w['cam'] for w in wins]); ssite = np.array([site(c) for c in scam])
    out, curve = {}, {}
    Ks = [1, 2, 4, 8, 12, 16]
    for bb in ['mbv2', 'wrn50', 'dino']:
        Es = np.load(os.path.join(CACHE, f'scenewin_{bb}.npy')); Ep = pooled_embeddings(bb)

        def fit_predict(tr, m):
            scl = StandardScaler().fit(Ep[tr])
            lr = LogisticRegression(C=0.1, max_iter=3000).fit(scl.transform(Ep[tr]), py[tr])
            return lr.decision_function(scl.transform(Es[m]))
        s1 = np.zeros(len(wins), np.float32); s2 = np.zeros(len(wins), np.float32)
        for cam in np.unique(scam):
            m = scam == cam
            s1[m] = fit_predict(pcam != cam, m)
            s2[m] = fit_predict(psite != site(cam), m)
        out[bb] = s1; out[bb + '_loso'] = s2
        # label-efficiency curve (scores per K and draw, LOSO-style exclusion of the test site)
        rng = np.random.default_rng(5)
        for K in Ks:
            for d in range(10):
                s = np.zeros(len(wins), np.float32)
                for st in np.unique(ssite):
                    others = np.array(sorted(set(psite) - {st}))
                    pick = rng.choice(others, min(K, len(others)), replace=False)
                    tr = np.isin(psite, pick)
                    if py[tr].min() == py[tr].max():
                        continue
                    m = ssite == st
                    s[m] = fit_predict(tr, m)
                out[f'{bb}_K{K}_d{d}'] = s
        print(bb, 'done', flush=True)
    np.savez(os.path.join(RESULTS, 'supervised_scene_scores.npz'), **out,
             frame_file=np.array([w['file'] for w in wins]), label=np.array([w['label'] for w in wins]))


if __name__ == '__main__':
    if sys.argv[1] == 'extract':
        extract(sys.argv[2])
    else:
        score()
