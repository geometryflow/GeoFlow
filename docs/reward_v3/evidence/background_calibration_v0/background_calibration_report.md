# MonST3R background calibration: development result

Oracle rendered masks; each variant normalized by its own static deformation margin. Gate: all nuisance ratios <= 0.25x, retained valid >= 95%, positive static margins >= 80%, severity rho >= 0.80.

| Backbone / variant / cue | Rigid / static | Moving / static | 4 px / static | Retained | Positive margins | Severity rho | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| monst3r_global_100 / raw / structure | 1.01x | 0.32x | 0.25x | 100.0% | 80% | 1.00 | FAIL |
| monst3r_global_100 / raw / structure_centered | 1.25x | 0.38x | 0.34x | 100.0% | 80% | 0.80 | FAIL |
| monst3r_global_100 / depth_scale / structure | 1.27x | 0.44x | 0.32x | 100.0% | 80% | 0.80 | FAIL |
| monst3r_global_100 / depth_scale / structure_centered | 1.38x | 0.46x | 0.34x | 100.0% | 80% | 0.80 | FAIL |
| monst3r_global_100 / static_pnp / structure | 1.53x | 0.66x | 0.53x | 100.0% | 73% | 0.80 | FAIL |
| monst3r_global_100 / static_pnp / structure_centered | 2.06x | 1.08x | 0.83x | 100.0% | 67% | 0.00 | FAIL |
| monst3r_global_100 / static_pnp_depth_scale / structure | 2.16x | 1.11x | 1.07x | 100.0% | 67% | 0.00 | FAIL |
| monst3r_global_100 / static_pnp_depth_scale / structure_centered | 2.16x | 1.11x | 1.07x | 100.0% | 67% | 0.00 | FAIL |

monst3r_global_100 calibration: PnP success 100%, median inliers 2885.0, depth-scale median 0.9608673012848336, median 0.02s/pair.

| monst3r_global_300 / raw / structure | 1.37x | 0.31x | 0.27x | 100.0% | 100% | 1.00 | FAIL |
| monst3r_global_300 / raw / structure_centered | 1.01x | 0.36x | 0.29x | 100.0% | 100% | 1.00 | FAIL |
| monst3r_global_300 / depth_scale / structure | 1.04x | 0.31x | 0.28x | 100.0% | 100% | 1.00 | FAIL |
| monst3r_global_300 / depth_scale / structure_centered | 1.00x | 0.31x | 0.28x | 100.0% | 100% | 1.00 | FAIL |
| monst3r_global_300 / static_pnp / structure | 2.41x | 0.55x | 0.34x | 100.0% | 80% | 0.80 | FAIL |
| monst3r_global_300 / static_pnp / structure_centered | 1.12x | 1.37x | 0.79x | 100.0% | 67% | -0.20 | FAIL |
| monst3r_global_300 / static_pnp_depth_scale / structure | 1.74x | 1.57x | 0.74x | 100.0% | 67% | -0.20 | FAIL |
| monst3r_global_300 / static_pnp_depth_scale / structure_centered | 1.74x | 1.57x | 0.74x | 100.0% | 67% | -0.20 | FAIL |

monst3r_global_300 calibration: PnP success 100%, median inliers 2885.0, depth-scale median 0.9605401125343783, median 0.02s/pair.
