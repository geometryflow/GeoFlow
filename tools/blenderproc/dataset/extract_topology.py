import blenderproc  # noqa: F401  (must be first for blenderproc run)
"""Extract target-mesh loop triangles from retained .blend files (D1 step 1).

Runs under Blender's python (docker image, `blender --background --python`).
For each unique target topology (object mesh matching the geometry_gt vertex
count), exports triangle vertex indices and verifies that the evaluated
frame-0 world vertices match geometry_gt.npz world_vertices[0].

Usage (host):
  docker run --rm --user $(id -u):$(id -g) -v $REPO:/workspace -w /workspace \
    --entrypoint blender geoflow-blenderproc:4.2.1 --background \
    --python tools/blenderproc/dataset/extract_topology.py -- \
    <sequence_dir> <out_npz>
"""
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
seq_dir, out_npz = argv[-2], argv[-1]

gt = np.load(f"{seq_dir}/geometry_gt.npz")
n_target = gt["world_vertices"].shape[1]

bpy.ops.wm.open_mainfile(filepath=f"{seq_dir}/scene.blend")
scene = bpy.context.scene
scene.frame_set(scene.frame_start)
deps = bpy.context.evaluated_depsgraph_get()

best = None
for obj in bpy.data.objects:
    if obj.type != "MESH":
        continue
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    if len(mesh.vertices) != n_target:
        ev.to_mesh_clear()
        continue
    verts = np.array([obj.matrix_world @ v.co for v in mesh.vertices],
                     dtype=np.float64)
    err = np.abs(verts - gt["world_vertices"][0]).max()
    mesh.calc_loop_triangles()
    tris = np.array([lt.vertices[:] for lt in mesh.loop_triangles],
                    dtype=np.int32)
    if best is None or err < best["err"]:
        best = {"err": err, "tris": tris, "name": obj.name,
                "n_verts": len(mesh.vertices)}
    ev.to_mesh_clear()

if best is None:
    raise SystemExit(f"no mesh with {n_target} vertices found")
print(f"target object '{best['name']}': {best['n_verts']} verts, "
      f"{len(best['tris'])} loop tris, frame-0 world-vertex max err {best['err']:.2e}")
if best["err"] > 1e-4:
    raise SystemExit("vertex order/position mismatch vs geometry_gt — refusing to export")
np.savez_compressed(out_npz, triangles=best["tris"],
                    n_vertices=best["n_verts"], frame0_err=best["err"])
print(f"saved {out_npz}")
