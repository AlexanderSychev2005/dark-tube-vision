# Learned features and 3D Gaussian Splatting in dark tubes

Two projects on the C3VD colonoscopy phantom: a dark tube lit by the camera's own light, a stand-in for tunnels and sewers.

| Project | Question |
|---|---|
| [feature_matching](feature_matching) | Which local-feature matcher works on smooth, dark frames, and how fast is it? |
| [gaussian_splatting](gaussian_splatting) | Can the tube be reconstructed in 3D from the video alone? |

![matches](docs/matching.jpg)
*Same frame pair, clean and dark: SIFT finds almost nothing, RoMa keeps most matches correct (green = correct, red = wrong).*

![fly-through](docs/flythrough.gif)
*3D Gaussian Splatting built from the video only (poses from matching, depth from a pretrained network); camera path through the real recording.*

## Data

Download into `data/raw/`.

| Dataset | Used by | Link |
|---|---|---|
| C3VD v1, 9 sequences: `cecum_t1_a cecum_t4_a desc_t4_a sigmoid_t1_a sigmoid_t2_a trans_t1_a trans_t2_a trans_t3_a trans_t4_b` | both | https://durrlab.github.io/C3VD/ |
| HPatches sequences | feature_matching | https://github.com/hpatches/hpatches-dataset (zip: https://huggingface.co/datasets/vbalnt/hpatches) |

### Format

```
data/raw/c3vd/<seq>.zip                 as downloaded (color, depth, pose.txt, coverage_mesh.obj)
data/raw/hpatches/hpatches-sequences-release/
```

`python data/prepare_c3vd.py` converts C3VD (omnidirectional camera) to a 90° pinhole camera, 800x640:

```
data/prepared/c3vd/<seq>/
  rgb/NNNN.png            8-bit RGB
  depth/NNNN.png          uint16, units of 0.01 mm, 0 = no surface
  poses.npy               (N, 4, 4) camera-to-world, mm, x right / y down / z forward
  camera.json             K (3x3), width, height
  coverage_mesh.obj       ground-truth surface
```

`feature_matching/make_pairs.py` writes pair lists for every dataset in one JSON format, which is what `evaluate.py` reads:

```
{"id", "ds", "img0", "img1", "H"}                           planar pair, H maps img0 to img1 (HPatches)
{"id", "ds", "img0", "img1", "K0", "K1", "R", "t"}          relative pose img0 to img1 (C3VD)
```

## Setup

```
uv venv --system-site-packages && uv pip install -e .      # reuses the installed torch; run scripts with plain python
```

`gaussian_splatting` also needs gsplat: `pip install gsplat` on NVIDIA; on AMD build https://github.com/ROCm/gsplat (`apt install libglm-dev`, then replace `c10::hip::HIPCachingAllocator::get()` with `c10::GetAllocator(c10::DeviceType::CUDA)` in `gsplat/{cuda,hip}/include/Common.cuh`).
Containers without libGL: use `opencv-python-headless`.

## Built on

| Used for | Repository |
|---|---|
| XFeat, LighterGlue | https://github.com/verlab/accelerated_features |
| LightGlue with SuperPoint, DISK, ALIKED | https://github.com/cvg/LightGlue |
| RoMa | https://github.com/Parskatt/RoMa |
| LoFTR, SSIM | https://github.com/kornia/kornia |
| SIFT, ORB, RANSAC, PnP | https://github.com/opencv/opencv |
| 3D Gaussian Splatting rasteriser (CUDA / ROCm build) | https://github.com/nerfstudio-project/gsplat, https://github.com/ROCm/gsplat |
| monocular depth (Depth-Anything-V2-Small) | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf |
| LPIPS | https://github.com/richzhang/PerceptualSimilarity |
