# Camera trajectory from monocular endoscopy video under low light

Five pose estimators, three datasets, four light levels. Every method gets the same frames and the known intrinsics; its trajectory is compared to the ground truth after a similarity (Sim(3)) alignment, since monocular video has no metric scale.

## Methods

| Tag | Method | Script |
|---|---|---|
| `droid` | [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM): learned dense optical flow + bundle adjustment over a frame graph, every frame | `droid_poses.py` |
| `mast3r-slam` | [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM): 3D point-map prior from MASt3R, key frames only | `mast3r_slam_poses.py` |
| `vggt` | [VGGT-1B](https://github.com/facebookresearch/vggt): feed-forward network, all frames at once (at most 300, evenly spaced) | `vggt_poses.py` |
| `colmap` | [COLMAP](https://github.com/colmap/colmap) incremental SfM (pycolmap), SIFT, sequential matching, offline | `colmap_poses.py` |
| `xfeat-lg`, `xfeat-lg_ba` | classical key-frame VO: XFeat + LighterGlue matches, essential matrix start, PnP + RANSAC per frame; `_ba` adds bundle adjustment over key frames (Ceres via pycolmap, multi-view tracks, Cauchy loss) | `vo.py`, `ba.py` |

Light levels (`clean`, `dim`, `dark`, `darker`) are applied to every frame before the method sees it: gain, Poisson shot noise, read noise and vignette, as in [feature_matching](../feature_matching#metrics). A tag suffix names the level, e.g. `droid_dark`.

## Metrics

- **ATE %**: RMSE of camera positions after Sim(3) alignment, as % of the ground-truth path length.
- **tracked**: share of frames with a pose. A frame where `vo.py` lost track (it repeats the last pose) or that COLMAP did not register counts as not tracked. Under 50 % tracked the run is a **fail**; VGGT is exempt, it is given every k-th frame by design.
- **static**: the ATE of a camera that never moves, placed at the mean position. A method near this value tracks nothing, whatever its ATE. Counted as **tracking** below: not failed and ATE under half of static.
- **drift**: mean ATE in mm over non-overlapping windows of L frames, each window aligned on its own; the window's path length is given next to it.

## Run

```
python data/prepare_c3vd.py; python data/prepare_simcol.py; python data/prepare_c3vdv2.py c1_full_t1_v1 c2_full_t1_v1
python odometry/droid_poses.py --seqs trans_t1_a --level dark             # needs a DROID-SLAM checkout (--droid) with droid.pth
python odometry/vo.py --seqs trans_t1_a --method xfeat-lg --level dark --ba             # --enhance: auto-exposure + denoise first
python odometry/colmap_poses.py --seqs trans_t1_a
python odometry/vggt_poses.py --seqs trans_t1_a
python odometry/mast3r_slam_poses.py --seqs trans_t1_a                    # needs a MASt3R-SLAM checkout (--repo) with its checkpoints
python odometry/evaluate.py --root data/prepared/c3vd --out odometry/results/poses_c3vd.jsonl > odometry/results/c3vd.md
python odometry/evaluate.py --root data/prepared/simcol --windows 300 1200 --out odometry/results/poses_simcol.jsonl > odometry/results/simcol.md
python odometry/evaluate.py --root data/prepared/c3vdv2 --windows 300 1000 3000 --out odometry/results/poses_c3vdv2.jsonl > odometry/results/c3vdv2.md
python odometry/ba.py                                                     # BA self-check on a synthetic tube
python odometry/plot.py                                                   # figures below
```

Each script writes `data/prepared/<dataset>/<seq>/poses_<tag>.npy`: (N, 4, 4) camera-to-world, NaN where the method gave no pose.

### ROCm notes

Both SLAM systems target CUDA; on AMD (ROCm, hipify at build time) they needed:

- DROID-SLAM: drop the hard-coded `-gencode` flags in `setup.py`; in lietorch write `X.Matrix4x4().template block<3,3>`; `torch_scatter` does not build, so `scatter_sum` / `scatter_mean` in `droid_slam/geom/ba.py` and `droid_net.py` are replaced by `torch.Tensor.index_add_`.
- MASt3R-SLAM backends: `<cuda/std/limits>` → `<limits>`, `torch::linalg::linalg_norm(x)` → `x.norm()`, `x.type()` → `x.scalar_type()` in `AT_DISPATCH`; build the `asmk` Cython extension in place; make the `pyrealsense2` and viewer (`imgui`) imports optional and run with `--no-viz`. `mast3r_slam_poses.py` sets `PYTHONPATH` to the bundled mast3r / dust3r and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, since the official checkpoints are full pickles.

## Results

![trajectories](results/trajectories.png)

![errors](results/errors.png)

Full per-sequence tables: [c3vd.md](results/c3vd.md), [simcol.md](results/simcol.md), [c3vdv2.md](results/c3vdv2.md); one row per run in `results/poses_*.jsonl`.

### C3VD: 9 short sequences (12-77 mm path), real phantom video

Median ATE % over the 9 sequences, and in how many of them the method is tracking.

| method | clean | dim | dark | darker |
|---|---|---|---|---|
| static | 22.2 | | | |
| colmap | 0.87, 5/9 | | | |
| vggt | 7.4, 5/9 | | | |
| mast3r-slam | fail 9/9 | | | |
| xfeat-lg | 7.0, 5/9 | | | |
| xfeat-lg + BA | 3.1, 6/9 | 3.2, 7/9 | 7.1, 5/9 | 7.8, 4/9 |
| **droid** | **0.81, 9/9** | **0.80, 9/9** | **1.10, 9/9** | **1.63, 8/9** |

### SimCol3D: 13 synthetic trajectories, about 1 m each

| method | median ATE % | tracking | drift, 300 frames (≈270 mm) | drift, 1200 frames (≈1070 mm) |
|---|---|---|---|---|
| static | 9.8 | | 51 mm | 103 mm |
| colmap | fail 13/13 | 0/13 | | |
| vggt | 9.8 | 0/13 | 50 mm | 102 mm |
| mast3r-slam (3 runs) | fail 3/3 | 0/3 | | |
| xfeat-lg + BA | 9.3 | 0/13 | 21 mm | 98 mm |
| xfeat-lg + BA, dark (12 runs) | fail | 0/12 | 36 mm | |
| **droid** | **0.38** | **13/13** | **0.8 mm** | **5.8 mm** |
| droid, dim | 1.68 | 13/13 | 3.4 mm | 22 mm |
| droid, dark | 8.3 | 2/13 | 19 mm | 92 mm |

### C3VDv2: two full screening videos, 5500 frames and 7.7-8.5 m each, real phantom video

| method | c1 ATE % | c2 ATE % | drift, 300 frames (≈0.45 m) | 1000 (≈1.4 m) | 3000 (≈4.1 m) |
|---|---|---|---|---|---|
| static | 1.85 | 1.73 | 22 mm | 43 mm | 68 mm |
| mast3r-slam | fail | fail | | | |
| xfeat-lg + BA | fail (1 % tracked) | fail (2 %) | | | |
| **droid** | 1.75 | **0.56** | **9 mm** | **20 mm** | **27 mm** |
| droid, dark (c1 only) | 1.79 | | 12 mm | 25 mm | 34 mm |

The video goes in and out of the colon, so the static camera is already close: ATE % of an 8 m path looks small even for a lost track. Drift in mm is the fairer number here.

### Does cheap preprocessing bring tracking back?

`--enhance` (`feature_matching/degrade.py: enhance`): after darkening, auto-exposure (scale the 99th brightness percentile to mid-grey) and non-local-means denoising with strength proportional to the gain; about 0.3 s per frame on the CPU.

| run | without | with `--enhance` |
|---|---|---|
| DROID-SLAM, SimCol `dark`: median ATE %, tracking, drift per ≈1.07 m | 8.3 %, 2/13, 92 mm | 5.9 %, 4/13, 67 mm |
| DROID-SLAM, C3VD `darker`: median ATE %, tracking | 1.6 %, 8/9 | 3.0 %, 6/9 |
| XFeat-LG VO + BA, C3VD `darker`: median ATE %, tracking | 7.8 %, 4/9 | 8.9 %, 3/9 |

It helps a little on the synthetic frames and hurts on the real phantom video: denoising strong enough for the amplified noise also wipes the fine wall texture the trackers rely on. Light that does not reach the sensor is not recovered by post-processing; tracking at `dark` needs more light, a better sensor or a learned low-light front end.

### Speed

`sigmoid_t1_a` (700 frames, 800x640), one method at a time on one AMD MI300X.

| method | frames / s | peak GPU memory | note |
|---|---|---|---|
| xfeat-lg | 16.8 | 0.1 GB | Python loop on the CPU is the limit |
| xfeat-lg + BA | 14.0 | 0.1 GB | BA included |
| droid | 26.9 | 15.7 GB | input resized to ~384x512 |
| mast3r-slam | 6.1 | n/a | model load included; separate process |
| vggt | 19.8 | 23.0 GB | 234 of 700 frames in one forward pass |
| colmap | 2.3 | CPU | 487 of 700 frames registered |

## Findings

- DROID-SLAM is the only method that tracks everywhere on clean video and degrades slowly with darkness on short sequences (0.8 → 1.6 % ATE). On the 1 m synthetic trajectories light decides it: drift per metre is 6 mm clean, 22 mm at `dim` (half the light), 92 mm at `dark` (a quarter), where it is no better than a static camera.
- The classical VO (XFeat-LG) is light and fast but loses track on half of the hard sequences; bundle adjustment halves its error where it tracks (7.0 → 3.1 %). It does not survive real screening video (C3VDv2: bubbles, specular highlights, motion blur), since it has no relocalisation.
- COLMAP is the most accurate when it registers the sequence, but registers too little of most endoscopy sequences.
- VGGT and MASt3R-SLAM do not track on this data: VGGT is about as good as a static camera, MASt3R-SLAM creates 1-9 key frames per sequence and stops.
- Auto-exposure plus denoising does not restore tracking: it helps slightly on synthetic frames and hurts on real ones.
- Over 8 m of real video, even DROID drifts about 2-3 cm per 1-4 m of path.
