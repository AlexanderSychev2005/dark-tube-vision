# lowlight-endoscopy-bench

Feature matching, visual odometry / SLAM and 3D Gaussian Splatting under low light, on endoscopy video: a camera that carries its own light through a narrow, smooth-walled tube with no GPS. The same conditions hold for pipe and tunnel inspection, which is what this benchmark prepares for.

Low light is simulated on top of the real frames at four levels (`clean`, `dim`, `dark`, `darker`: gain, shot noise, read noise, vignette), so every method sees the same images with a known ground truth.

| Part | Question | Main result |
|---|---|---|
| [feature_matching](feature_matching) | Which matcher keeps working on dark, smooth frames, and at what cost? | RoMa and LoFTR hold up best; SIFT and ORB fail from `dark` on |
| [odometry](odometry) | Which method gives a usable camera trajectory, how fast does it drift, how fast does it run, does low-light preprocessing help? | DROID-SLAM tracks all 9 short sequences down to `dark` and 8 of 9 at `darker` (0.8 → 1.6 % ATE); on 1 m trajectories drift grows from 6 mm (clean) to 22 mm (`dim`) per metre and tracking breaks at `dark`; auto-exposure + denoising does not fix it |
| [gaussian_splatting](gaussian_splatting) | Can the wall be reconstructed in 3D from the video alone? | With DROID-SLAM poses and a monocular depth prior the surface is within about 6-7 mm, clean or dark |

![matches](docs/matching.jpg)
*Same frame pair, clean and dark: SIFT finds almost nothing, RoMa keeps most matches correct (green = correct, red = wrong).*

![fly-through](docs/flythrough.gif)
*3D Gaussian Splatting trained on darkened frames only (`dark` level), with DROID-SLAM poses and a monocular depth prior; C3VD `sigmoid_t1_a`. Left: the input the model saw; middle: its render brightened 4x for display; right: rendered depth.*

## Results at a glance

![trajectories](odometry/results/trajectories.png)

Camera trajectory, median ATE as % of path length after Sim(3) alignment; in brackets, the sequences tracked where not all are; `fail` = none tracked ([details](odometry#results)):

| | C3VD clean | C3VD darker | SimCol (≈1 m) clean | SimCol dim | SimCol dark | C3VDv2 (≈8 m) drift per 1.4 m | speed, MI300X |
|---|---|---|---|---|---|---|---|
| a camera that never moves | 22.2 | 22.2 | 9.8 | 9.8 | 9.8 | 43 mm | |
| COLMAP | 0.87 (5/9) | | fail | | | | 2.3 fps, CPU |
| VGGT-1B | 7.4 (5/9) | | fail | | | | 20 fps, 23 GB |
| MASt3R-SLAM | fail | | fail | | | | 6 fps |
| XFeat-LG VO + BA | 3.1 (6/9) | 7.8 (4/9) | fail | | fail | fail | 14 fps, 0.1 GB |
| **DROID-SLAM** | **0.81** | **1.63** (8/9) | **0.38** | **1.68** | 8.3 (2/13) | **20 mm** | 27 fps, 16 GB |

3D reconstruction from video only, median distance of the surface to the ground-truth mesh ([details](gaussian_splatting#results)): DROID-SLAM poses 6.2 mm clean / 7.1 mm dark; classical VO 10.3 / 11.2 mm; ground-truth poses with the same depth prior 3.3 mm; ground-truth poses and depth 1.0 mm. Poses and the monocular depth prior each cost about half of the gap.

## Data

Download into `data/raw/`, then run the matching `data/prepare_*.py`.

| Dataset | What | Used for | Link |
|---|---|---|---|
| C3VD v1 | 9 real videos of a silicone colon phantom, 61-700 frames, GT poses, depth, surface mesh | all parts | https://durrlab.github.io/C3VD/ |
| SimCol3D | synthetic colon (Unity), 13 trajectories of 601-1201 frames, ≈1 m each, GT poses and depth | odometry | https://doi.org/10.5522/04/24077763 (CC BY-NC-SA) |
| C3VDv2 | 2 full screening videos of the phantom (`c1_full_t1_v1`, `c2_full_t1_v1`), 11000 frames each, EM-tracker poses, no depth | odometry | https://archive.data.jhu.edu/dataset.xhtml?persistentId=doi:10.7281/T1/JC64MK |
| HPatches | planar scenes with illumination change | feature_matching | https://github.com/hpatches/hpatches-dataset |

```
data/raw/c3vd/<seq>.zip                            as downloaded
data/raw/simcol/SyntheticColon_{I,II,III}/
data/raw/c3vdv2/<video>.zip
data/raw/hpatches/hpatches-sequences-release/
```

Every video dataset is converted to one pinhole format (C3VD and C3VDv2 from their omnidirectional camera to a 90°, 800x640 pinhole; C3VDv2 keeps every 2nd frame):

```
data/prepared/<dataset>/<seq>/
  rgb/NNNN.png            8-bit RGB
  depth/NNNN.png          uint16, 0.01 mm, 0 = no surface (not for C3VDv2)
  poses.npy               (N, 4, 4) camera-to-world, mm, x right / y down / z forward
  camera.json             K (3x3), width, height
  coverage_mesh.obj       ground-truth surface (C3VD only)
```

## Setup

```
uv venv --system-site-packages && uv pip install -e .      # reuses the installed torch; run scripts with plain python
```

- gsplat: `pip install gsplat` on NVIDIA; on AMD build https://github.com/ROCm/gsplat (`apt install libglm-dev`, then replace `c10::hip::HIPCachingAllocator::get()` with `c10::GetAllocator(c10::DeviceType::CUDA)` in `gsplat/{cuda,hip}/include/Common.cuh`).
- DROID-SLAM and MASt3R-SLAM are separate checkouts; their ROCm build fixes are listed in [odometry](odometry#rocm-notes).
- Containers without libGL: use `opencv-python-headless`.

All results were produced on one AMD MI300X (ROCm, PyTorch 2.15, Python 3.14).

## Limitations

- Low light is simulated (gain and noise on well-lit frames), not recorded; real low light also brings motion blur and auto-exposure changes.
- Endoscopy is a stand-in: colon tissue, not concrete or metal; one monocular camera, no IMU.
- C3VDv2 has no depth, so it is used for trajectories only. Its EM-tracker poses are less precise than the C3VD ground truth.
- Each method runs with its published defaults; none was tuned or retrained for endoscopy.

## Built on

| Used for | Repository |
|---|---|
| XFeat, LighterGlue | https://github.com/verlab/accelerated_features |
| LightGlue with SuperPoint, DISK, ALIKED | https://github.com/cvg/LightGlue |
| RoMa | https://github.com/Parskatt/RoMa |
| LoFTR, SSIM | https://github.com/kornia/kornia |
| SIFT, ORB, RANSAC, PnP | https://github.com/opencv/opencv |
| DROID-SLAM | https://github.com/princeton-vl/DROID-SLAM |
| MASt3R-SLAM | https://github.com/rmurai0610/MASt3R-SLAM |
| VGGT | https://github.com/facebookresearch/vggt |
| COLMAP, bundle adjustment (pycolmap, Ceres) | https://github.com/colmap/colmap |
| 3D Gaussian Splatting rasteriser (CUDA / ROCm build) | https://github.com/nerfstudio-project/gsplat, https://github.com/ROCm/gsplat |
| monocular depth (Depth-Anything-V2-Base) | https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf |
| LPIPS | https://github.com/richzhang/PerceptualSimilarity |
