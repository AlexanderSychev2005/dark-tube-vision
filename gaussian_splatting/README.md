# 3D Gaussian Splatting of endoscopy video under low light

![fly-through](../docs/flythrough.gif)

*3D Gaussian Splatting trained on darkened frames only (`dark` level), with DROID-SLAM poses and a monocular depth prior; C3VD `sigmoid_t1_a`. Left: the input the model saw; middle: its render brightened 4x for display; right: rendered depth.*

A scene is a cloud of 3D Gaussians (position, size, orientation, opacity, colour) optimised so that its renders match the video frames ([gsplat](https://github.com/nerfstudio-project/gsplat)). It runs on the 9 C3VD sequences, which have a ground-truth surface mesh, with camera poses from the ground truth or from [odometry](../odometry), on clean and dark frames.

## Pipeline

```
odometry/*.py       video -> camera poses + sparse depth     (DROID-SLAM, or the XFeat-LG VO)
depth_prior.py      video + poses -> depth maps               Depth-Anything fitted to the sparse depth
train.py            frames, poses, depth -> scene             gsplat; scores held-out frames
render_video.py     scene -> fly-through mp4
report.py           all runs -> one table and plot
```

**Depth prior** (`depth_prior.py`): Depth-Anything-V2-Base predicts relative inverse depth per frame; a robust affine fit to that frame's sparse depth from the pose method (VO: triangulated PnP inliers; DROID-SLAM: its key-frame depth) gives a dense depth map in the scale of the poses.

**Training** (`train.py`): 7000 iterations, loss = 0.8 L1 + 0.2 (1 − SSIM) + 0.1 L1 depth. Test frames are held-out blocks, 8 of every 24 frames, with a 4-frame gap to the training frames. Estimated poses are aligned to the ground truth once (similarity) only so results are in mm. With `--level`, training and test frames are darkened the same way as in [feature_matching](../feature_matching#metrics).

| Option | Values |
|---|---|
| `--inits` | `random` points in the scene box; `depth` back-projected GT depth; `prior` back-projected depth prior; `xfeat` XFeat matches between frames 5 apart, triangulated |
| `--lights` | `none`; `cam` camera-light model: colour = albedo · cos(surface angle)^a · (r0 / distance)^(2b) · cos(angle off the optical axis)^c, with a, b, c learned from 0 |
| `--poses` | `gt` or a pose tag from `odometry` (`droid`, `droid_dark`, `xfeat-lg_ba`, ...) |
| `--depth` | `gt`, `prior`, `none` |
| `--level` | `clean`, `dim`, `dark`, `darker` |

## Metrics

- **depth error**: mean absolute difference between rendered and ground-truth depth on held-out frames, mm.
- **mesh distance**: median distance from the centres of opaque Gaussians (opacity > 0.5) to the nearest vertex of the ground-truth mesh, mm.
- **PSNR, SSIM, LPIPS (AlexNet)** between render and frame on held-out frames. On dark runs the reference is the dark, noisy frame, so these are not comparable across light levels; the geometry metrics are.

## Run

```
python odometry/droid_poses.py --seqs trans_t1_a --level dark
python gaussian_splatting/depth_prior.py --seqs trans_t1_a --method droid_dark --level dark
python gaussian_splatting/train.py --seqs trans_t1_a --poses droid_dark --depth prior --inits prior --lights cam --level dark --out gaussian_splatting/results/dark/droid_dark
python gaussian_splatting/train.py --seqs trans_t1_a --inits random depth xfeat --lights none cam          # ground-truth poses and depth
python gaussian_splatting/gt_sparse.py --seqs trans_t1_a                                                   # then depth_prior / train with --method / --poses gtsparse
python gaussian_splatting/render_video.py gaussian_splatting/results/dark/droid_dark/trans_t1_a_prior_cam_dark
python gaussian_splatting/report.py
```

## Results

From video only: poses from a method, depth from the prior, initialised from the prior, camera light on. Median over sequences.

| poses | frames | sequences | depth error mm | mesh distance mm | PSNR |
|---|---|---|---|---|---|
| ground truth, with GT depth (reference) | clean | 9 | 0.15 | 0.97 | 31.8 |
| ground truth, with GT depth (reference) | dark | 9 | 0.05 | 0.66 | 30.7 |
| ground truth, prior fitted to sparse GT depth (`gtsparse`) | clean | 9 | 3.8 | 3.3 | 31.5 |
| ground truth, prior fitted to sparse GT depth (`gtsparse`) | dark | 9 | 5.1 | 3.3 | 30.8 |
| DROID-SLAM | clean | 9 | 7.7 | 6.2 | 30.7 |
| DROID-SLAM | dark | 9 | 7.4 | 7.1 | 30.4 |
| XFeat-LG VO + BA | clean | 8 | 10.4 | 10.3 | 28.0 |
| XFeat-LG VO + BA | dark | 8 | 10.4 | 11.2 | 29.9 |

XFeat-LG VO lost `trans_t4_b`, so it has 8 sequences. `gtsparse` (`gt_sparse.py`) gives the prior its best case: exact poses and exact sparse depth (16 px grid, every 4th frame, about as dense as DROID-SLAM key-frame depth), so it isolates the error of the prior itself.

Ground-truth poses and depth, clean frames, mean over 9 sequences: initialisation and light model.

| init | light | PSNR | SSIM | LPIPS | depth error mm | mesh distance mm |
|---|---|---|---|---|---|---|
| depth | no | 30.3 | 0.855 | 0.324 | 0.22 | 1.13 |
| depth | yes | 30.5 | 0.856 | 0.324 | 0.20 | 0.95 |
| random | no | 30.8 | 0.861 | 0.342 | 0.44 | 2.99 |
| random | yes | 31.0 | 0.863 | 0.341 | 0.43 | 3.16 |
| xfeat | no | 29.4 | 0.847 | 0.401 | 1.89 | 5.04 |
| xfeat | yes | 30.2 | 0.853 | 0.391 | 1.34 | 5.08 |

Every configuration (mean over sequences): [results/summary/report.md](results/summary/report.md).

## Findings

- Geometry follows pose quality: with DROID-SLAM poses the surface is within about 6 mm, with the classical VO about 10 mm. Of the gap between DROID-SLAM (6.2 mm) and the ground-truth reference (1.0 mm), about 2.3 mm is the depth prior (3.3 mm even with exact poses and sparse depth) and about 3 mm the poses.
- Darkness costs DROID-SLAM + prior about 1 mm of mesh distance on these short sequences. With ground-truth depth, darkness even helps the geometry: the noisy colour term weighs less against the depth term.
- Initialising from depth gives the most accurate surface; the camera-light model lowers the mesh error with depth initialisation.

## Outputs

```
results/dark/<poses>[_<level>][_ba]/   video-only runs by pose tag (droid, droid_dark, xfeat-lg_ba, ...) and gt_<level>
results/gt_poses_gt_depth/             ground-truth initialisation and light ablation
results/summary/                       report.md and summary.png: every configuration, mean over sequences
```

Each run folder holds `metrics.json` (and `test/`, `scene.ply` locally); each `summary.jsonl` has one row per run.
