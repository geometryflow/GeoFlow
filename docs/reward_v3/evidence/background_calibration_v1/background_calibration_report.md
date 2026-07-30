# MonST3R background calibration: development result

Oracle rendered masks; each variant normalized by its own static deformation margin. Gate: all nuisance ratios <= 0.25x, retained valid >= 95%, positive static margins >= 80%, severity rho >= 0.80.

| Backbone / variant / cue | Rigid / static | Moving / static | 4 px / static | Retained | Positive margins | Severity rho | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| monst3r_global_100 / raw / structure | 4.40x | 0.81x | 0.70x | 98.9% | 80% | 0.80 | FAIL |
| monst3r_global_100 / raw / structure_centered | 6.81x | 1.06x | 0.52x | 98.9% | 80% | 0.80 | FAIL |
| monst3r_global_100 / depth_scale / structure | 6.46x | 1.01x | 0.75x | 98.9% | 80% | 0.80 | FAIL |
| monst3r_global_100 / depth_scale / structure_centered | 6.70x | 1.04x | 0.70x | 98.9% | 80% | 0.80 | FAIL |
| monst3r_global_100 / static_pnp / structure | 5.03x | 0.35x | 0.16x | 98.9% | 67% | 1.00 | FAIL |
| monst3r_global_100 / static_pnp / structure_centered | 5.34x | 0.44x | 0.47x | 98.9% | 80% | 0.80 | FAIL |
| monst3r_global_100 / static_pnp_depth_scale / structure | 5.06x | 0.40x | 0.29x | 98.9% | 73% | 0.80 | FAIL |
| monst3r_global_100 / static_pnp_depth_scale / structure_centered | 5.47x | 0.45x | 0.48x | 98.9% | 80% | 0.80 | FAIL |

monst3r_global_100 calibration: PnP success 100%, median inliers 4998.0, depth-scale median 1.0003501658087641, median 0.01s/pair.

| monst3r_global_300 / raw / structure | 2.85x | 0.50x | 0.38x | 98.9% | 60% | 0.40 | FAIL |
| monst3r_global_300 / raw / structure_centered | 4.68x | 0.82x | 0.51x | 98.9% | 80% | 0.40 | FAIL |
| monst3r_global_300 / depth_scale / structure | 4.88x | 0.85x | 0.56x | 98.9% | 80% | 0.40 | FAIL |
| monst3r_global_300 / depth_scale / structure_centered | 4.52x | 0.78x | 0.51x | 98.9% | 80% | 0.40 | FAIL |
| monst3r_global_300 / static_pnp / structure | 5.70x | 0.46x | 0.69x | 98.9% | 60% | 0.80 | FAIL |
| monst3r_global_300 / static_pnp / structure_centered | 3.79x | 0.26x | 0.32x | 98.9% | 73% | 0.80 | FAIL |
| monst3r_global_300 / static_pnp_depth_scale / structure | 3.59x | 0.25x | 0.31x | 98.9% | 73% | 0.80 | FAIL |
| monst3r_global_300 / static_pnp_depth_scale / structure_centered | 3.76x | 0.28x | 0.32x | 98.9% | 73% | 0.80 | FAIL |

monst3r_global_300 calibration: PnP success 100%, median inliers 4998.0, depth-scale median 1.0003442045917397, median 0.01s/pair.
