# Feature matching on smooth, dark frames

![matches](../docs/matching.jpg)

Nine matchers, one pair list per dataset, one metric per dataset kind. Image pairs from C3VD (smooth tube wall, camera motion) and HPatches (planar scenes with illumination or viewpoint change), each also at three simulated darkness levels.

## Methods

| Name | Idea |
|---|---|
| `sift` | DoG blob detector, 128-D gradient-histogram descriptor, nearest neighbour with ratio test 0.8 |
| `orb` | FAST corners, rotated binary BRIEF descriptor, mutual nearest neighbour on Hamming distance |
| `xfeat` | small CNN predicting keypoints and 64-D descriptors, mutual nearest neighbour |
| `xfeat-lg` | XFeat features matched by LighterGlue, an attention network that reasons over all keypoints jointly |
| `superpoint-lg` | SuperPoint CNN keypoints, matched by LightGlue (transformer matcher that stops early on easy pairs) |
| `disk-lg` | DISK CNN features (trained with a match-based reward), LightGlue |
| `aliked-lg` | ALIKED lightweight keypoints with deformable descriptors, LightGlue |
| `loftr` | detector-free: transformer matches coarse feature maps of both images, then refines to pixels |
| `roma` | dense matcher: frozen DINOv2 features give a coarse warp, CNNs refine it; matches are sampled where the network is certain |

Feature-based methods use 2048 keypoints per image.

## Metrics

- **AUC@5/10/20°** (C3VD): relative pose from the matches (essential matrix, RANSAC); error = larger of rotation error and translation-direction error; AUC = area under the share-of-pairs-below-threshold curve up to 5/10/20°.
- **MHA@1/3/5px** (HPatches): homography fitted to the matches; a pair counts as correct if the mean error of the four image corners is below the threshold.
- **precision**: share of matches that agree with the ground truth (homography reprojection or epipolar distance below 3 px).
- **matches**: mean number per pair. **ms / pair**, **GPU MB**: matching time and peak memory on an idle MI300X, 50 pairs.

Darkness levels, applied to the frames before matching: darkening gain, Poisson shot noise (photons at full white), Gaussian read noise, vignette.

| level | gain | shot | read | vignette |
|---|---|---|---|---|
| clean | 1 | - | 0 | 0 |
| dim | 0.5 | 500 | 0.01 | 0.2 |
| dark | 0.25 | 200 | 0.015 | 0.4 |
| darker | 0.12 | 100 | 0.02 | 0.5 |

## Run

```
python data/prepare_c3vd.py
python feature_matching/make_pairs.py c3vd                    # gaps 5, 10, 20 frames
python feature_matching/make_pairs.py hpatches --split i      # i = illumination, v = viewpoint
python feature_matching/evaluate.py --pairs feature_matching/pairs/*.json --levels clean dim dark darker --max-pairs 200 --out-dir feature_matching/results/benchmark
python feature_matching/report.py feature_matching/results/benchmark
```

`check_env.py` loads every method on a synthetic pair; `geometry.py` runs the pose-metric self-check.

## Results

C3VD, 10-frame gap, clean frames:

| method | AUC@5° | AUC@10° | AUC@20° | precision | matches |
|---|---|---|---|---|---|
| sift | 0.06 | 0.13 | 0.23 | 0.80 | 142 |
| orb | 0.04 | 0.14 | 0.30 | 0.82 | 443 |
| xfeat | 0.06 | 0.15 | 0.30 | 0.72 | 1191 |
| xfeat-lg | 0.07 | 0.17 | 0.33 | 0.86 | 1004 |
| superpoint-lg | 0.12 | 0.25 | 0.41 | 0.90 | 309 |
| disk-lg | 0.09 | 0.20 | 0.36 | 0.91 | 1171 |
| aliked-lg | 0.11 | 0.27 | 0.45 | 0.92 | 744 |
| loftr | 0.15 | 0.29 | 0.46 | 0.94 | 3731 |
| roma | 0.21 | 0.37 | 0.55 | 0.96 | 2048 |

Darkness: C3VD AUC@10° (10-frame gap) and HPatches illumination MHA@3px.

| method | C3VD clean | dim | dark | darker | HPatches clean | dim | dark | darker |
|---|---|---|---|---|---|---|---|---|
| sift | 0.13 | 0.02 | 0.00 | 0.00 | 0.85 | 0.70 | 0.28 | 0.00 |
| orb | 0.14 | 0.04 | 0.03 | 0.00 | 0.72 | 0.69 | 0.40 | 0.03 |
| xfeat | 0.15 | 0.08 | 0.07 | 0.01 | 0.93 | 0.91 | 0.86 | 0.74 |
| xfeat-lg | 0.17 | 0.13 | 0.08 | 0.01 | 0.94 | 0.92 | 0.92 | 0.71 |
| superpoint-lg | 0.25 | 0.13 | 0.05 | 0.01 | 0.94 | 0.94 | 0.86 | 0.66 |
| disk-lg | 0.20 | 0.11 | 0.01 | 0.00 | 0.92 | 0.85 | 0.66 | 0.31 |
| aliked-lg | 0.27 | 0.20 | 0.09 | 0.01 | 0.94 | 0.92 | 0.81 | 0.48 |
| loftr | 0.29 | 0.23 | 0.12 | 0.02 | 0.95 | 0.95 | 0.94 | 0.90 |
| roma | 0.37 | 0.33 | 0.21 | 0.07 | 0.94 | 0.94 | 0.94 | 0.85 |

HPatches, clean:

| method | illumination MHA@1px | @3px | @5px | viewpoint MHA@1px | @3px | @5px |
|---|---|---|---|---|---|---|
| sift | 0.54 | 0.85 | 0.91 | 0.38 | 0.70 | 0.81 |
| orb | 0.36 | 0.72 | 0.83 | 0.23 | 0.64 | 0.74 |
| xfeat | 0.52 | 0.93 | 0.97 | 0.23 | 0.68 | 0.80 |
| xfeat-lg | 0.63 | 0.94 | 0.97 | 0.37 | 0.70 | 0.79 |
| superpoint-lg | 0.76 | 0.94 | 0.98 | 0.50 | 0.80 | 0.85 |
| disk-lg | 0.58 | 0.92 | 0.97 | 0.33 | 0.67 | 0.81 |
| aliked-lg | 0.65 | 0.94 | 0.97 | 0.45 | 0.74 | 0.82 |
| loftr | 0.77 | 0.95 | 0.98 | 0.39 | 0.71 | 0.82 |
| roma | 0.73 | 0.94 | 0.97 | 0.43 | 0.78 | 0.86 |

Speed and memory (C3VD frames, idle MI300X):

| method | ms / pair | GPU MB |
|---|---|---|
| sift | 23 | 0 |
| orb | 9 | 0 |
| xfeat | 9 | 119 |
| xfeat-lg | 18 | 107 |
| superpoint-lg | 27 | 737 |
| disk-lg | 45 | 1371 |
| aliked-lg | 37 | 1357 |
| loftr | 37 | 1780 |
| roma | 1076 | 39874 |

The other C3VD gaps (5, 20) and per-pair errors are in `results/benchmark/report.md`.

## Outputs

```
results/benchmark/   summary.jsonl, pairs.jsonl (error of every pair), report.md, plots/ (metric vs darkness, error CDF, speed vs accuracy),
                     viz/ (matches drawn on the pair, green = correct, red = wrong)
results/timing/      the same for an idle machine, used for the speed table
```
