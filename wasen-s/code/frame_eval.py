"""Frame-level metrics from results/frame_<bb>.npz (reviewer point 2).

For every test event, the camera threshold is the 95th percentile of S_out over all frames of the same camera's
other events (no label of the test event is used). Per frame:
  detection   S_in  >= t   (the annotated plume region reaches the threshold)
  false alarm S_out >= t   (some cell clearly outside the plume reaches the threshold)
  pointing    S_in  >  S_out (the frame maximum lies on the plume)
Reported per partition (test cameras) and averaged; false alarms per hour assume one frame per minute.
The WASEN-S weight w is the one selected on the validation cameras of the window-level protocol.
"""
import os, json
import numpy as np
from sklearn.metrics import roc_auc_score
from common import RESULTS
import evaluate as E

W_GRID = E.W_GRID


def metrics(F, s_in, s_out, test_cams):
    cam, ev = F['cam'], F['event']
    tm = np.isin(cam, test_cams)
    det, fa, point, evdet, evfa, first, delays = [], [], [], [], [], [], []
    for e in np.unique(ev[tm]):
        m = ev == e; c = cam[m][0]
        ref = (cam == c) & (ev != e)
        t = np.percentile(s_out[ref], 95)
        d = s_in[m] >= t; f = s_out[m] >= t
        det.append(d); fa.append(f); point.append(s_in[m] > s_out[m])
        times = F['time'][m].astype('datetime64[s]'); o = np.argsort(times); dd = d[o]
        evdet.append(dd.any()); evfa.append(f.any()); first.append(bool(dd[0]))
        if dd.any():
            delays.append(float((times[o][np.argmax(dd)] - times[o][0]) / np.timedelta64(60, 's')))
    det, fa, point = np.concatenate(det), np.concatenate(fa), np.concatenate(point)
    y = np.r_[np.ones(tm.sum()), np.zeros(tm.sum())]
    return dict(frame_det=float(det.mean()), frame_fa=float(fa.mean()), fa_per_hour=float(60 * fa.mean()), pointing=float(point.mean()),
                loc_auroc=float(roc_auc_score(y, np.r_[s_in[tm], s_out[tm]])), events_det=float(np.mean(evdet)),
                events_fa=float(np.mean(evfa)), first=float(np.mean(first)), delay=float(np.median(delays)) if delays else float('nan'),
                n_frames=int(tm.sum()), n_events=len(evdet))


def main():
    out = {}
    for bb in ['mbv2', 'wrn50', 'dino']:
        fn = os.path.join(RESULTS, f'frame_{bb}.npz')
        if not os.path.exists(fn):
            continue
        F = dict(np.load(fn)); D = E.load(bb)
        cams = sorted(np.unique(D['cam'])); parts = E.partitions(cams)
        res = {}
        for m in ['wasen', 'padim', 'adino']:
            if f'{m}_in' not in F or len(F[f'{m}_in']) == 0:
                continue
            rows = []
            for vc, tc in parts:
                if m == 'wasen':
                    _, w = E.method_scores(D, 'full', np.isin(D['cam'], vc)); j = int(np.argmin(np.abs(W_GRID - w)))
                    si, so = F['wasen_in'][:, j], F['wasen_out'][:, j]
                else:
                    si, so = F[f'{m}_in'], F[f'{m}_out']
                rows.append(metrics(F, si, so, tc))
            res[m] = {k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))] for k in rows[0]}
            r = res[m]
            print(f"{bb:6s} {m:6s} frame-det {100*r['frame_det'][0]:.1f}% frame-FA {100*r['frame_fa'][0]:.1f}% ({r['fa_per_hour'][0]:.1f}/h) "
                  f"pointing {100*r['pointing'][0]:.1f}% locAUROC {r['loc_auroc'][0]:.3f} events {100*r['events_det'][0]:.1f}% "
                  f"evFA {100*r['events_fa'][0]:.1f}% first {100*r['first'][0]:.1f}% delay {r['delay'][0]:.1f}", flush=True)
        out[bb] = res
    json.dump(out, open(os.path.join(RESULTS, 'eval_frame.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
