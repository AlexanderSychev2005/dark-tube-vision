| run | sequences | psnr | ssim | lpips | depth_err_mm | mesh_dist_mm | gaussians |
|---|---|---|---|---|---|---|---|
| poses gt, depth gt, init depth, no light, clean | 9 | 30.3 | 0.855 | 0.324 | 0.223 | 1.13 | 3.12e+05 |
| poses gt, depth gt, init depth, light, clean | 9 | 30.5 | 0.856 | 0.324 | 0.199 | 0.949 | 2.61e+05 |
| poses gt, depth gt, init depth, light, dark | 9 | 30.6 | 0.564 | 0.645 | 0.0756 | 0.658 | 1.07e+05 |
| poses gt, depth gt, init random, no light, clean | 9 | 30.8 | 0.861 | 0.342 | 0.436 | 2.99 | 2.01e+05 |
| poses gt, depth gt, init random, light, clean | 9 | 31 | 0.863 | 0.341 | 0.427 | 3.16 | 1.86e+05 |
| poses gt, depth gt, init xfeat, no light, clean | 9 | 29.4 | 0.847 | 0.401 | 1.89 | 5.04 | 9.15e+04 |
| poses gt, depth gt, init xfeat, light, clean | 9 | 30.2 | 0.853 | 0.391 | 1.34 | 5.08 | 9.04e+04 |
| poses droid, depth prior, init prior, light, clean | 9 | 30.2 | 0.851 | 0.409 | 7.76 | 5.65 | 1.93e+05 |
| poses droid_dark, depth prior, init prior, light, dark | 9 | 30.7 | 0.565 | 0.665 | 8.9 | 8.28 | 1.11e+05 |
| poses gtsparse, depth prior, init prior, light, clean | 9 | 30.3 | 0.847 | 0.391 | 5 | 3.32 | 1.89e+05 |
| poses gtsparse, depth prior, init prior, light, dark | 9 | 30.6 | 0.565 | 0.668 | 6 | 3.69 | 1.05e+05 |
| poses xfeat-lg, depth prior, init prior, light, clean | 8 | 26.6 | 0.833 | 0.49 | 15 | 11.3 | 1.6e+05 |
| poses xfeat-lg_ba, depth prior, init prior, light, clean | 8 | 27.3 | 0.828 | 0.478 | 13.5 | 10.6 | 8.42e+05 |
| poses xfeat-lg_dark, depth prior, init prior, light, dark | 8 | 30 | 0.553 | 0.67 | 20.1 | 16 | 9.89e+04 |
| poses xfeat-lg_dark_ba, depth prior, init prior, light, dark | 8 | 30.2 | 0.555 | 0.672 | 18.5 | 55.5 | 1.11e+05 |