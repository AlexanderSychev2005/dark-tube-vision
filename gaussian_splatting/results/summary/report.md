| run | sequences | psnr | ssim | lpips | depth_err_mm | mesh_dist_mm | gaussians |
|---|---|---|---|---|---|---|---|
| poses gt, depth gt, init depth, no light | 9 | 30.3 | 0.855 | 0.324 | 0.223 | 1.13 | 3.12e+05 |
| poses gt, depth gt, init depth, light | 9 | 30.5 | 0.856 | 0.324 | 0.199 | 0.949 | 2.61e+05 |
| poses gt, depth gt, init random, no light | 9 | 30.8 | 0.861 | 0.342 | 0.436 | 2.99 | 2.01e+05 |
| poses gt, depth gt, init random, light | 9 | 31 | 0.863 | 0.341 | 0.427 | 3.16 | 1.86e+05 |
| poses gt, depth gt, init xfeat, no light | 9 | 29.4 | 0.847 | 0.401 | 1.89 | 5.04 | 9.15e+04 |
| poses gt, depth gt, init xfeat, light | 9 | 30.2 | 0.853 | 0.391 | 1.34 | 5.08 | 9.04e+04 |
| poses roma, depth none, init random, no light | 9 | 25.6 | 0.808 | 0.486 | 20.8 | 5.22 | 1.6e+05 |
| poses roma, depth none, init random, light | 9 | 25.7 | 0.807 | 0.466 | 20.3 | 4.62 | 1.7e+05 |
| poses roma, depth none, init xfeat, no light | 9 | 24.7 | 0.79 | 0.507 | 21.5 | 4.58 | 8.41e+04 |
| poses roma, depth none, init xfeat, light | 9 | 24.3 | 0.784 | 0.501 | 21.4 | 4 | 8.96e+04 |
| poses roma, depth prior, init prior, no light | 9 | 30.5 | 0.866 | 0.356 | 5.85 | 4.54 | 2.39e+05 |
| poses roma, depth prior, init prior, light | 9 | 31.4 | 0.867 | 0.351 | 5.97 | 4.54 | 2.28e+05 |
| poses roma, depth prior, init random, no light | 9 | 30.9 | 0.884 | 0.31 | 5.61 | 3.94 | 2.03e+05 |
| poses xfeat-lg, depth none, init random, no light | 9 | 25.1 | 0.796 | 0.538 | 22.5 | 7.04 | 1.46e+05 |
| poses xfeat-lg, depth none, init random, light | 9 | 24.2 | 0.79 | 0.528 | 22.5 | 6.76 | 1.48e+05 |