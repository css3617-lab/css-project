"""Shared data handling for the WASEN-S open benchmark (HPWREN / Open Climate Tech 2019a)."""
import os, re, json, datetime
import numpy as np

ROOT = os.environ.get('WASEN_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get('WASEN_DATA', os.path.join(ROOT, 'data', 'open-climate-tech-2019a'))
CACHE = os.environ.get('WASEN_CACHE', os.path.join(ROOT, 'cache'))
RESULTS = os.path.join(ROOT, 'results')
FRAME_W = 1024          # frames resized to this width (paper Sec. 4.2)
STRIDE = 8              # cell size in resized pixels
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def parse_name(fname):
    stem = fname.rsplit('.', 1)[0]
    cam, ts = stem.split('__')
    t = datetime.datetime.strptime(ts, '%Y-%m-%dT%H;%M;%S')
    return cam, t


def load_index():
    """Return list of frame dicts sorted by camera, time."""
    cache = os.path.join(CACHE, 'index.json')
    if os.path.exists(cache):
        return json.load(open(cache))
    import cv2
    frames = []
    sizes = {}
    for f in sorted(os.listdir(os.path.join(DATA, 'images'))):
        cam, t = parse_name(f)
        lab = open(os.path.join(DATA, 'labels', f.rsplit('.', 1)[0] + '.txt')).read().split()
        _, cx, cy, bw, bh = map(float, lab[:5])
        key = f
        im = cv2.imread(os.path.join(DATA, 'images', f), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        W, H = im.shape[1] * 8, im.shape[0] * 8
        x0, y0 = (cx - bw / 2) * W, (cy - bh / 2) * H
        frames.append(dict(file=f, cam=cam, event=f"{cam}__{t:%Y-%m-%d}", time=t.isoformat(),
                           W=W, H=H, box=[x0, y0, x0 + bw * W, y0 + bh * H], box_w_frac=bw))
    frames.sort(key=lambda d: (d['cam'], d['time']))
    os.makedirs(CACHE, exist_ok=True)
    json.dump(frames, open(cache, 'w'))
    return frames


def grid_shape(W, H):
    h = int(round(FRAME_W * H / W))
    return int(np.ceil(h / STRIDE)), FRAME_W // STRIDE, h


def make_windows(frames, seed=0):
    """One smoke + two normal square windows per frame (paper Sec. 3.2), in original pixels."""
    rng = np.random.default_rng(seed)
    wins = []
    for k, fr in enumerate(frames):
        W, H = fr['W'], fr['H']
        x0, y0, x1, y1 = fr['box']
        bw, bh = x1 - x0, y1 - y0
        side = max(0.10 * W, 1.25 * max(bw, bh))
        side = min(side, H - 1)
        # smoke window containing the box, random offset up to 20 % of side
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for _ in range(100):
            ox, oy = rng.uniform(-0.2, 0.2, 2) * side
            sx, sy = cx - side / 2 + ox, cy - side / 2 + oy
            sx = min(max(sx, x1 - side), x0); sy = min(max(sy, y1 - side), y0)
            sx = min(max(sx, 0), W - side); sy = min(max(sy, 0), H - side)
            break
        wins.append(dict(frame=k, label=1, x=sx, y=sy, s=side))
        # normal windows: same band, no overlap with box expanded by side/2
        ex0, ey0, ex1, ey1 = x0 - side / 2, y0 - side / 2, x1 + side / 2, y1 + side / 2
        got = 0
        for _ in range(2000):
            nx = rng.uniform(0, W - side)
            ncy = cy + rng.uniform(-side, side)
            ny = min(max(ncy - side / 2, 0), H - side)
            if nx + side <= ex0 or nx >= ex1 or ny + side <= ey0 or ny >= ey1:
                wins.append(dict(frame=k, label=0, x=nx, y=ny, s=side)); got += 1
                if got == 2:
                    break
        if got < 2:  # relax the band constraint if the frame is too crowded
            for _ in range(5000):
                nx, ny = rng.uniform(0, W - side), rng.uniform(0, H - side)
                if nx + side <= ex0 or nx >= ex1 or ny + side <= ey0 or ny >= ey1:
                    wins.append(dict(frame=k, label=0, x=nx, y=ny, s=side)); got += 1
                    if got == 2:
                        break
    return wins


def window_cells(win, fr):
    """Cell index ranges (r0, r1, c0, c1) of a window on the stride-8 grid of the resized frame."""
    sc = FRAME_W / fr['W']
    r0 = int(np.floor(win['y'] * sc / STRIDE)); r1 = int(np.ceil((win['y'] + win['s']) * sc / STRIDE))
    c0 = int(np.floor(win['x'] * sc / STRIDE)); c1 = int(np.ceil((win['x'] + win['s']) * sc / STRIDE))
    return r0, max(r1, r0 + 1), c0, max(c1, c0 + 1)


def box_mask(fr, gh, gw, pad_cells=1):
    sc = FRAME_W / fr['W']
    x0, y0, x1, y1 = [v * sc / STRIDE for v in fr['box']]
    m = np.zeros((gh, gw), bool)
    m[max(int(y0) - pad_cells, 0):int(np.ceil(y1)) + pad_cells, max(int(x0) - pad_cells, 0):int(np.ceil(x1)) + pad_cells] = True
    return m


def scene_cameras(frames):
    """Cameras with >= 2 events at the same resolution (paper Sec. 3.3)."""
    from collections import defaultdict
    ev = defaultdict(set)
    for fr in frames:
        ev[(fr['cam'], fr['W'], fr['H'])].add(fr['event'])
    cams = sorted({c for (c, W, H), e in ev.items() if len(e) >= 2})
    return cams


def scene_frames(frames):
    """Frames of the scene-specific subset: (camera, resolution) groups with >= 2 events."""
    from collections import defaultdict
    ev = defaultdict(set)
    for fr in frames:
        ev[(fr['cam'], fr['W'], fr['H'])].add(fr['event'])
    keep = {k for k, e in ev.items() if len(e) >= 2}
    return [fr for fr in frames if (fr['cam'], fr['W'], fr['H']) in keep]


def read_frame(fr, gray=False):
    import cv2
    p = os.path.join(DATA, 'images', fr['file'])
    flag = cv2.IMREAD_REDUCED_GRAYSCALE_2 if gray else cv2.IMREAD_REDUCED_COLOR_2
    im = cv2.imread(p, flag)
    gh, gw, h = grid_shape(fr['W'], fr['H'])
    im = cv2.resize(im, (FRAME_W, h), interpolation=cv2.INTER_AREA)
    if not gray:
        im = im[:, :, ::-1]
    return im  # RGB uint8 (h, 1024, 3)
