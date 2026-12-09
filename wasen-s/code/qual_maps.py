"""Qualitative anomaly maps (WASEN-S without attention, w = 0.5) for one frame of four cameras, three backbones."""
import os, sys
import numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
import score_scene as SS

CAMS = ['om-s-mobo-c', 'lp-s-mobo-c', 'rm-w-mobo-c', 'smer-tcs9-mobo-c']
BBS = [('mbv2', 'MobileNetV2'), ('wrn50', 'WideResNet50-2'), ('dino', 'DINO ViT-S/8')]


def frame_map(bb, fr, cf):
    gh, gw, _ = grid_shape(fr['W'], fr['H'])
    hist_all = [f for f in cf if f['event'] != fr['event']]
    hidx = np.unique(np.linspace(0, len(hist_all) - 1, min(SS.N_HIST, len(hist_all))).round().astype(int))
    hist = [hist_all[i] for i in hidx]
    SS.RNG = np.random.default_rng(0)
    Hmask = np.stack([box_mask(f, gh, gw) for f in hist])
    mdl = SS.WasenModel(np.stack([SS.attend(SS.load_feat(bb, f)) for f in hist]), Hmask)
    mm, mk = mdl(SS.attend(SS.load_feat(bb, fr)))
    return 0.5 * SS.robust_z(mm) + 0.5 * SS.robust_z(mk)


def main():
    sfr = scene_frames(load_index())
    bbs = [(b, n) for b, n in BBS if os.path.isdir(os.path.join(CACHE, b))]
    fig, axes = plt.subplots(len(CAMS), len(bbs) + 1, figsize=(1.6 * (len(bbs) + 1), 0.86 * len(CAMS)))
    for r, cam in enumerate(CAMS):
        cf = [f for f in sfr if f['cam'] == cam]
        ev = sorted({f['event'] for f in cf})[0]
        evf = [f for f in cf if f['event'] == ev]
        fr = evf[len(evf) // 2]
        rgb = read_frame(fr)
        sc = FRAME_W / fr['W']
        x0, y0, x1, y1 = [v * sc for v in fr['box']]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(80, 1.6 * max(x1 - x0, y1 - y0))
        cx0, cy0 = int(max(cx - 2 * half, 0)), int(max(cy - half, 0))
        cx1, cy1 = int(min(cx + 2 * half, rgb.shape[1])), int(min(cy + half, rgb.shape[0]))
        ax = axes[r, 0]; ax.imshow(rgb[cy0:cy1, cx0:cx1]); ax.set_ylabel(cam.replace('-mobo-c', ''), fontsize=8)
        for c, (bb, name) in enumerate(bbs):
            m = frame_map(bb, fr, cf)
            up = cv2.resize(m.astype(np.float32), (m.shape[1] * STRIDE, m.shape[0] * STRIDE), interpolation=cv2.INTER_NEAREST)[:rgb.shape[0]]
            axes[r, c + 1].imshow(np.clip(up[cy0:cy1, cx0:cx1], 0, 8), cmap='magma', vmin=0, vmax=8)
            if r == 0:
                axes[r, c + 1].set_title(name, fontsize=8)
        if r == 0:
            axes[r, 0].set_title('Frame (crop)', fontsize=8)
        for c in range(len(bbs) + 1):
            axes[r, c].add_patch(plt.Rectangle((x0 - cx0, y0 - cy0), x1 - x0, y1 - y0, fill=False, ec='cyan', lw=0.8))
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            for s in axes[r, c].spines.values():
                s.set_visible(False)
    out = os.path.join(RESULTS, 'report'); os.makedirs(out, exist_ok=True)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, 'fig_anomaly_maps.png'), dpi=300); fig.savefig(os.path.join(out, 'fig_anomaly_maps.pdf'))
    pf = os.path.join(RESULTS, 'paper_figures'); os.makedirs(pf, exist_ok=True)
    fig.savefig(os.path.join(pf, 'fig5_anomaly_maps.png'), dpi=300); fig.savefig(os.path.join(pf, 'fig5_anomaly_maps.pdf'))
    fig.savefig(os.path.join(pf, 'fig5_anomaly_maps.tif'), dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    print('saved')


if __name__ == '__main__':
    main()
