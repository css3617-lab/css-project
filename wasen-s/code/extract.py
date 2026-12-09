"""Extract stride-8 cell features of full frames for one backbone and cache them as float16.

Backbones (all frozen, ImageNet / self-supervised pretrained, run with ONNX Runtime on CPU):
  mbv2  : MobileNetV2 (torchvision)   s8(32) + s16(96) + s32(160)  -> 288-d, no projection
  wrn50 : WideResNet50-2 (torchvision) layer2(512,s8) + layer3(1024,s16) -> 96+96 random projection
  dino  : DINO ViT-S/8 (self-supervised) blocks 9 & 12 tokens (384 each) -> 96+96 random projection
          sliding 224x224 tiles (28x28 tokens) over the frame, overlapping tokens averaged
Each scale is divided by its RMS before projection so that scales contribute equally.
Usage: python extract.py BACKBONE [cam1 cam2 ...]
"""
import os, sys, time
import numpy as np, cv2, onnxruntime as ort
from common import *

WEIGHTS = os.environ.get('WASEN_WEIGHTS', os.path.join(ROOT, 'weights'))
PROJ_D = 96


def rms_norm(f):  # f: (C, h, w)
    return f / (np.sqrt(np.mean(f.astype(np.float64) ** 2)) + 1e-8)


def proj_matrix(cin, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((cin, PROJ_D)) / np.sqrt(PROJ_D)).astype(np.float32)


class Extractor:
    def __init__(self, name):
        self.name = name
        so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get('OMP_NUM_THREADS', 2))
        fn = dict(mbv2='mbv2_feat.onnx', wrn50='wrn50_feat.onnx', dino='dino_s8_feat.onnx')[name]
        self.sess = ort.InferenceSession(os.path.join(WEIGHTS, fn), so, providers=['CPUExecutionProvider'])
        if name == 'wrn50':
            self.P = [proj_matrix(512, 1), proj_matrix(1024, 2)]
        if name == 'dino':
            self.P = [proj_matrix(384, 3), proj_matrix(384, 4)]

    def __call__(self, rgb):
        gh, gw = int(np.ceil(rgb.shape[0] / STRIDE)), rgb.shape[1] // STRIDE
        x = ((rgb.astype(np.float32) / 255 - IMNET_MEAN) / IMNET_STD).transpose(2, 0, 1)[None]
        if self.name in ('mbv2', 'wrn50'):
            outs = self.sess.run(None, {'x': x})
            maps = []
            for i, o in enumerate(outs):
                o = rms_norm(o[0])
                if self.name == 'wrn50':
                    o = np.tensordot(self.P[i].T, o, axes=1)  # (96, h, w)
                    o = rms_norm(o)
                up = np.stack([cv2.resize(c, (gw, gh), interpolation=cv2.INTER_LINEAR) for c in o])
                maps.append(up)
            return np.concatenate(maps, 0).transpose(1, 2, 0).astype(np.float16)
        # DINO ViT-S/8 sliding tiles
        T = 28
        Hp = gh * STRIDE
        if Hp > x.shape[2]:
            x = np.pad(x, ((0, 0), (0, 0), (0, Hp - x.shape[2]), (0, 0)), mode='reflect')
        rows = np.unique(np.linspace(0, gh - T, int(np.ceil(gh / T))).round().astype(int))
        cols = np.unique(np.linspace(0, gw - T, int(np.ceil(gw / T))).round().astype(int))
        acc = np.zeros((2, 384, gh, gw), np.float32); cnt = np.zeros((gh, gw), np.float32)
        for r in rows:
            for c in cols:
                tile = x[:, :, r * STRIDE:(r + T) * STRIDE, c * STRIDE:(c + T) * STRIDE]
                o8, o11 = self.sess.run(None, {'x': np.ascontiguousarray(tile)})
                for li, o in enumerate((o8, o11)):
                    acc[li, :, r:r + T, c:c + T] += o[0, 1:].T.reshape(384, T, T)
                cnt[r:r + T, c:c + T] += 1
        acc /= cnt
        maps = []
        for li in range(2):
            o = rms_norm(acc[li])
            o = rms_norm(np.tensordot(self.P[li].T, o, axes=1))
            maps.append(o)
        return np.concatenate(maps, 0).transpose(1, 2, 0).astype(np.float16)


def main():
    bb = sys.argv[1]
    frames = load_index()
    cams = sys.argv[2:] or scene_cameras(frames)
    ex = Extractor(bb)
    out = os.path.join(CACHE, bb); os.makedirs(out, exist_ok=True)
    todo = [fr for fr in scene_frames(frames) if fr["cam"] in cams]
    if os.environ.get("REVERSE"):
        todo = todo[::-1]
    t0 = time.time(); n = 0
    for fr in todo:
        fn = os.path.join(out, fr['file'].replace('.jpg', '.npy'))
        if os.path.exists(fn):
            continue
        feat = ex(read_frame(fr))
        np.save(fn + '.tmp.npy', feat); os.replace(fn + '.tmp.npy', fn)
        n += 1
        if n % 25 == 0:
            print(f'{bb} {n}/{len(todo)} {(time.time() - t0) / n:.2f}s/frame', flush=True)
    print(f'{bb} done {n} new frames in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
