# 3D Gaussian Splatting of a tube from video alone

![fly-through](../docs/flythrough.gif)

A scene is a cloud of 3D Gaussians (position, size, orientation, opacity, colour) optimised so that its renders match the video frames ([gsplat](https://github.com/nerfstudio-project/gsplat)). Here it runs on the 9 C3VD sequences in three settings, from the most to the least information given:

1. ground-truth camera poses and depth maps;
2. poses estimated from the video, no depth;
3. poses estimated from the video, depth from a pretrained monocular network.

## Pipeline

```
estimate_poses.py   video -> camera poses            matches, triangulation, PnP
depth_prior.py      video + poses -> depth maps      Depth-Anything fitted to the sparse depth of step 1
train.py            frames, poses, depth -> scene    gsplat; scores held-out frames
render_video.py     scene -> fly-through mp4
report.py           all runs -> one table and plot
```

**Poses** (`estimate_poses.py`): key-frame visual odometry. Frame 0 and the first frame with enough motion give a relative pose (essential matrix) and a triangulated sparse depth. Every next frame is matched to the latest key frame, the key frame's depth at the matched pixels gives 3D points, and PnP + RANSAC gives the pose with consistent scale. A frame whose median motion reaches 10 px becomes the next key frame. Matcher: `roma` or `xfeat-lg` (from `feature_matching`).

**Depth prior** (`depth_prior.py`): Depth-Anything-V2-Small predicts relative inverse depth per frame; a robust affine fit to that frame's sparse depth from the pose step gives a dense depth map in the scale of the poses.

**Training** (`train.py`): 7000 iterations, loss = 0.8 L1 + 0.2 (1 − SSIM) + 0.1 L1 depth (when depth is given). Test frames are held-out blocks, 8 of every 24 frames, with a 4-frame gap to the training frames. Estimated poses are aligned to the ground truth once (similarity) only so results are in mm.

| Option | Values |
|---|---|
| `--inits` | `random` points in the scene box; `depth` back-projected GT depth; `prior` back-projected depth prior; `xfeat` XFeat matches between frames 5 apart, triangulated |
| `--lights` | `none`; `cam` camera-light model: colour = albedo · cos(surface angle)^a · (r0 / distance)^(2b) · cos(angle off the optical axis)^c, with a, b, c learned from 0 (light falls off with distance, surface tilt and towards the image edge) |
| `--poses` | `gt` or the matcher that made the poses (`roma`, `xfeat-lg`) |
| `--depth` | `gt`, `prior`, `none` |

## Metrics

- **PSNR, SSIM, LPIPS (AlexNet)** between render and real frame on held-out frames.
- **depth error**: mean absolute difference between rendered and ground-truth depth on held-out frames, mm.
- **mesh distance**: median distance from the centres of opaque Gaussians (opacity > 0.5) to the nearest vertex of the ground-truth mesh, mm.
- **ATE**: RMSE of camera positions after similarity alignment to the ground truth, mm. **rotation error**: median angle after the same alignment.
- **prior AbsRel**: mean |prior − GT depth| / GT depth.

## Run

```
python data/prepare_c3vd.py
python gaussian_splatting/estimate_poses.py --method roma --seqs trans_t1_a
python gaussian_splatting/depth_prior.py --method roma --seqs trans_t1_a
python gaussian_splatting/train.py --seqs trans_t1_a --inits random depth xfeat --lights none cam                                       # setting 1
python gaussian_splatting/train.py --seqs trans_t1_a --poses roma --depth prior --inits prior random --lights none cam --out gaussian_splatting/results/est   # setting 3
python gaussian_splatting/render_video.py gaussian_splatting/results/est/trans_t1_a_prior_cam
python gaussian_splatting/report.py
```

## Results

Estimated poses and depth prior, per sequence:

| sequence | frames | path mm | roma ATE mm | roma rot ° | xfeat-lg ATE mm | xfeat-lg rot ° | prior AbsRel |
|---|---|---|---|---|---|---|---|
| cecum_t1_a | 276 | 55 | 0.93 | 0.59 | 5.16 | 2.37 | 0.23 |
| cecum_t4_a | 465 | 77 | 1.04 | 2.19 | 8.87 | 6.03 | 0.39 |
| desc_t4_a | 148 | 25 | 0.19 | 0.59 | 1.84 | 1.50 | 0.17 |
| sigmoid_t1_a | 700 | 53 | 0.42 | 0.44 | 7.54 | 2.71 | 0.12 |
| sigmoid_t2_a | 514 | 44 | 0.67 | 0.22 | 0.61 | 0.42 | 0.16 |
| trans_t1_a | 61 | 28 | 0.22 | 0.08 | 0.31 | 0.34 | 0.17 |
| trans_t2_a | 194 | 52 | 1.12 | 0.22 | 0.48 | 0.33 | 0.14 |
| trans_t3_a | 250 | 12 | 0.20 | 0.14 | 0.66 | 0.70 | 0.10 |
| trans_t4_b | 597 | 22 | 0.22 | 0.71 | failed | failed | 0.18 |

3DGS, mean over the 9 sequences, held-out frames:

| poses | depth | init | light | PSNR | SSIM | LPIPS | depth error mm | mesh distance mm |
|---|---|---|---|---|---|---|---|---|
| gt | gt | depth | no | 30.3 | 0.855 | 0.324 | 0.22 | 1.13 |
| gt | gt | depth | yes | 30.5 | 0.856 | 0.324 | 0.20 | 0.95 |
| gt | gt | random | no | 30.8 | 0.861 | 0.342 | 0.44 | 2.99 |
| gt | gt | random | yes | 31.0 | 0.863 | 0.341 | 0.43 | 3.16 |
| gt | gt | xfeat | no | 29.4 | 0.847 | 0.401 | 1.89 | 5.04 |
| gt | gt | xfeat | yes | 30.2 | 0.853 | 0.391 | 1.34 | 5.08 |
| roma | none | random | no | 25.6 | 0.808 | 0.486 | 20.8 | 5.22 |
| roma | none | random | yes | 25.7 | 0.807 | 0.466 | 20.3 | 4.62 |
| roma | none | xfeat | no | 24.7 | 0.790 | 0.507 | 21.5 | 4.58 |
| roma | none | xfeat | yes | 24.3 | 0.784 | 0.501 | 21.4 | 4.00 |
| xfeat-lg | none | random | no | 25.1 | 0.796 | 0.538 | 22.5 | 7.04 |
| xfeat-lg | none | random | yes | 24.2 | 0.790 | 0.528 | 22.5 | 6.76 |
| roma | prior | prior | no | 30.5 | 0.866 | 0.356 | 5.85 | 4.54 |
| roma | prior | prior | yes | 31.4 | 0.867 | 0.351 | 5.97 | 4.54 |
| roma | prior | random | no | 30.9 | 0.884 | 0.310 | 5.61 | 3.94 |

Without depth the images are 5 dB worse and the depth error is 20 mm; with the prior the images match the ground-truth-pose runs and the depth error drops to about 6 mm. Ground-truth depth gives 0.2 mm.

## Outputs

```
results/gt_poses_gt_depth/        setting 1, 54 runs
results/est_poses_no_depth/       setting 2, roma/ and xfeat-lg/
results/est_poses_depth_prior/    setting 3, with fly-through videos of three scenes
results/showcase/                 12 setting-1 scenes with flythrough.mp4 (real | render | depth) and scene.ply for a splat viewer
results/poses/                    estimated camera poses per sequence (poses_roma.npy, poses_xfeat-lg.npy: (N, 4, 4) camera-to-world, arbitrary scale) and the error log
results/summary/                  report.md and summary.png: every configuration, mean over sequences
```

Each run folder holds `metrics.json` and `test/` (real | render for held-out frames); each `summary.jsonl` has one row per run.
