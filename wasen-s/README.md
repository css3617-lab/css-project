# WASEN-S: label-free versus supervised wildfire smoke detection on open HPWREN data

Code, splits, and per-window scores for the article

> S. Cho, Y. Lee, and C. W. Nam, "What Should a Wildfire Camera Regard as Normal? Label-Free Anomaly Detection versus Supervised Transfer on Open HPWREN Data," *Computer Modeling in Engineering & Sciences*, 2026 (submitted).

Repository folder: https://github.com/css3617-lab/css-project/tree/main/wasen-s

Everything runs on a CPU with NumPy, OpenCV, scikit-learn, and ONNX Runtime. No deep-learning framework or GPU is needed.

## Contents

| Path | Contents |
|---|---|
| `code/common.py` | Data index, smoke and normal windows (Sec. 3.2), cell grid, box masks |
| `code/onnx_edit.py`, `code/make_feature_models.py`, `code/extract.py` | Expose intermediate layers of the ONNX backbones (no `onnx` package needed); extract frozen cell features (Sec. 4.1) |
| `code/score_scene.py` | WASEN-S, its ablations, PatchCore-S, PaDiM-S, and pixel difference in the scene-specific setting (Secs. 4.2, 4.4) |
| `code/evaluate.py` | Scene-specific protocol: five camera partitions, operating points, event-clustered bootstrap (Secs. 3.3, 4.5, 5.2) |
| `code/pooled.py`, `code/pooled_wasen.py` | Pooled normal model: PatchCore, PaDiM, Gaussian AD, WASEN embedding, and the supervised reference (Secs. 4.3, 5.1) |
| `code/supervised_scene.py` | Supervised transfer on the scene windows: leave-one-camera-out, leave-one-site-out, and the label-efficiency curve (Sec. 5.7) |
| `code/frame_level.py`, `code/frame_eval.py` | Frame-level evaluation and AnomalyDINO-S (Sec. 5.8) |
| `code/revision_analysis.py` | Statistics over all partitions with Holm–Bonferroni correction, calibration and ensembles, hybrid scores, label-noise check (Tables 2, 3, 5) |
| `code/make_report.py`, `code/paper_figs.py`, `code/qual_maps.py`, `code/timing.py` | Tables, Figs. 3–8, and run time (Table 7) |
| `splits/scene_windows.csv` | The 3,879 windows of the scene-specific setting (19 cameras, 54 events), in the row order of all score files |
| `splits/scene_partitions.json` | The five partitions into 5 validation and 14 test cameras |
| `splits/pooled_windows.csv` | The 4,983 windows of the pooled setting (36 cameras, 72 events) |
| `splits/pooled_splits.json` | Event-disjoint (E) and camera-disjoint (C) training/validation/test splits, five partitions each |
| `scores/scene/scene_<backbone>_<camera>.npz` | Per-window scores of every label-free method and ablation, one file per backbone and camera |
| `scores/supervised_scene_scores.npz` | Per-window scores of the supervised classifiers on the same windows |
| `scores/frame_<backbone>.npz` | Per-frame maxima inside and outside the plume (frame-level protocol) and AnomalyDINO-S window scores |
| `scores/pooled/pooled_scores_<backbone>.npz`, `scores/pooled/pooled_wasen_scores_<backbone>.npz` | Per-window scores of every method in the pooled setting, for each split and partition |
| `scores/eval_*.json`, `scores/timing.json` | Aggregated results behind the tables of the article |

## Score files

Backbones: `mbv2` (MobileNetV2), `wrn50` (WideResNet50-2), `dino` (DINO ViT-S/8).

`scores/scene/scene_<backbone>_<camera>.npz`: one row per window, in the order of `splits/scene_windows.csv` restricted to that camera. Concatenating the files in sorted camera order gives the 3,879 rows of `scene_windows.csv`.

* `label` 1 = smoke, 0 = normal; `frame_file`, `event`, `time`; `box_w_frac` plume width as a fraction of the image width.
* `s_full` WASEN-S; `s_noattn` without attention; `s_single` deepest map only. Each has 11 columns, one per score weight w = 0, 0.1, …, 1.0: column 10 is the Mahalanobis score alone and column 0 the kNN score alone. In the article, w is chosen on the validation cameras.
* `s_nonorm_maha`, `s_nonorm_knn` (and the `s_noattn_` versions): scores without per-frame normalisation.
* `s_*_tmean`, `s_*_tmin`: temporal mean and minimum over the current and up to two preceding frames.
* `s_patchcore`, `s_padim` (and `_z`, normalised per frame): PatchCore-S and PaDiM-S. `s_pixdiff` (in the `mbv2` files only): pixel difference.

`scores/supervised_scene_scores.npz`: arrays of length 3,879 in the order of `scene_windows.csv`.

* `<backbone>`: leave-one-camera-out.
* `<backbone>_loso`: leave-one-site-out.
* `<backbone>_K<k>_d<d>`: trained on k randomly drawn sites (draw d = 0–9).

`scores/pooled/`: arrays of length 4,983 in the order of `splits/pooled_windows.csv`. `label` 1 = smoke, 0 = normal.

* Keys are `<split><partition>|<method>`, for example `E1|PaDiM` or `C5|WASEN embedding`. `E` is event-disjoint, `C` camera-disjoint, and the partitions 1–5 are those of `splits/pooled_splits.json`.
* `pooled_scores_<backbone>.npz`: `PatchCore`, `PaDiM`, `Gaussian-AD`, `kNN-embedding`, and `Supervised LR (labels)`. PatchCore scores only validation and test windows, so its training windows are NaN.
* `pooled_wasen_scores_<backbone>.npz`: `WASEN embedding` and `WASEN embedding, no attention`, each with w chosen on validation AP, and `Supervised LR, attended (labels)`.

Recomputing the AUROCs from these files reproduces `scores/eval_pooled.json` exactly. To write the files again, run `WASEN_SAVE_SCORES=1 OMP_NUM_THREADS=1 python pooled.py eval` and then `WASEN_SAVE_SCORES=1 OMP_NUM_THREADS=1 python pooled_wasen.py`, one after the other. Together they need about 4 GB of memory and take about 1 hour on a CPU. With one BLAS thread the output is bit-identical. With more threads, the TPR and FPR of the attended supervised reference can differ in the fourth decimal.

## Reproducing the results

Data and weights are not redistributed here:

| Item | Source | Licence |
|---|---|---|
| 1,661 HPWREN images with YOLO boxes (Open Climate Tech 2019a) | GitHub `MattDorling/wildfire-dataset`, folder `open-climate-tech-2019a` | CC BY-NC-SA 4.0 |
| MobileNetV2, WideResNet50-2 (torchvision, ImageNet) | ONNX Model Zoo, `mobilenet_v2_Opset18_torch_hub`, `wide_resnet50_2_Opset18_torch_hub` | BSD-3-Clause |
| DINO ViT-S/8 | ONNX Model Zoo, `vit_small_patch8_224_dino_Opset18_timm` | Apache-2.0 |

`python make_feature_models.py ZOO_DIR ROOT/weights` writes the feature models `mbv2_feat.onnx`, `wrn50_feat.onnx`, and `dino_s8_feat.onnx` from the three zoo files. `SHA256SUMS.txt` lists the SHA-256 sums of the zoo files and of the feature models, so you can check that your copies are byte-identical.

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, OpenCV 5.0, ONNX Runtime 1.29, and Matplotlib 3.11 (`requirements.txt`).

```
ROOT/
  data/open-climate-tech-2019a/{images,labels}
  weights/{mbv2_feat,wrn50_feat,dino_s8_feat}.onnx
  code/        (this folder's code/)
  cache/       features, created by the scripts
  results/     score files, created by the scripts
```

```bash
export WASEN_ROOT=/path/to/ROOT
cd $WASEN_ROOT/code
for b in mbv2 wrn50 dino; do python extract.py $b; python score_scene.py $b; done
python evaluate.py                                   # scene-specific protocol
for b in mbv2 wrn50 dino; do python pooled.py extract $b; done
python pooled.py eval; python pooled_wasen.py        # pooled normal model
python supervised_scene.py extract mbv2 && python supervised_scene.py extract wrn50 && python supervised_scene.py extract dino
python supervised_scene.py score                     # supervised transfer
python frame_level.py mbv2 && python frame_level.py wrn50 && python frame_level.py dino && python frame_eval.py
python revision_analysis.py                          # statistics over all partitions, Holm correction
python paper_figs.py; python qual_maps.py; python timing.py
```

To recompute the statistics without the images and features, copy `scores/scene/*.npz` and the other `scores/*.npz` files into `ROOT/results/`, then run `evaluate.py`, `frame_eval.py`, and `revision_analysis.py`.


All random choices use fixed seeds: windows are seeded by the camera name, scene partitions by `default_rng(p)`, pooled splits by `default_rng(100 + p)`, and the bootstrap by `default_rng(0)`. Run times depend on the machine. All other numbers are deterministic.

## Licence

* Code: MIT License (see `LICENSE` at the repository root).
* Splits and scores: derived from the CC BY-NC-SA 4.0 annotations of Open Climate Tech, so they are released under CC BY-NC-SA 4.0.

The images were recorded by the HPWREN camera network (University of California San Diego) and annotated by Open Climate Tech.
