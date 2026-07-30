# Dynamic geometry backbone bakeoff

Oracle object masks are used for the mixed-scene rows. Lower nuisance ratios are better; a useful static signal should have positive margins and positive severity correlation.

| Backbone / cue | Rigid / static | Moving / static | 4 px / static | Positive margins | Severity rho | Geometry time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page4d_nomask / structure | 6.98x | 2.07x | 2.91x | 53% | 0.40 | 0.19s |
| page4d_nomask / structure_centered | 5.98x | 1.81x | 2.08x | 53% | 0.20 | 0.19s |
| page4d_mask / structure | 1.69x | 1.14x | 0.81x | 67% | 0.80 | 0.19s |
| page4d_mask / structure_centered | 1.73x | 0.64x | 0.54x | 67% | 0.80 | 0.19s |
| da3_large / structure | 1.36x | 0.56x | 0.38x | 53% | 0.20 | 0.17s |
| da3_large / structure_centered | 1.61x | 0.74x | 0.65x | 40% | 0.20 | 0.17s |
| monst3r_global_100 / structure | 1.01x | 0.32x | 0.25x | 80% | 1.00 | 5.81s |
| monst3r_global_100 / structure_centered | 1.25x | 0.38x | 0.34x | 80% | 0.80 | 5.81s |
| monst3r_global_300 / structure | 1.37x | 0.31x | 0.27x | 100% | 1.00 | 9.42s |
| monst3r_global_300 / structure_centered | 1.01x | 0.36x | 0.29x | 100% | 1.00 | 9.42s |

A backbone would need nuisance ratios well below `1x` before masking can be considered an effective isolation mechanism. The previous GeCo gate used `0.25x`.
