# Synthetic validation backends

## Priority

1. **BlenderProc procedural rooms**: primary controlled evaluation.
2. **Kubric**: secondary implementation comparison.
3. **Infinigen Indoors**: later realism and domain-gap stress test.

Habitat is excluded because its renderer does not provide the full desired
RGB/depth/normals/segmentation/bidirectional-flow contract. Isaac Sim is
excluded from the current H100/A100 deployment target.

## First benchmark

The first BlenderProc benchmark uses explicit floor and wall meshes, a moving
camera, and either:

- a persisted rigid-body simulation, or
- a controlled fixed-topology deformation.

For each clean sequence, generate severity-controlled perturbations and compare
the reward's ordering against exact geometry-derived targets. Keep the clean
scene state, camera intrinsics/extrinsics, metric depth, normals, instance IDs,
and forward/backward flow so every reward term can be audited independently.

See `tools/blenderproc/README.md` for the executable setup.

## Backend status

The primary BlenderProc path is validated end to end on an H100 with Cycles
CUDA. The test writes four frames of RGB, metric depth, normals, instance and
class segmentation, forward and backward flow, camera calibration, and the
complete Blender scene. CUDA compilation is expensive once, so the launcher
persists the GPU kernel cache across containers.

OptiX currently discovers the H100 but fails when creating its render context
with the host's driver/container combination. CUDA is therefore the operational
default until an OptiX render, rather than only a device probe, succeeds.
