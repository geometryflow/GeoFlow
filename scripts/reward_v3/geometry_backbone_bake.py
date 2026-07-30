#!/usr/bin/env python
"""Bake geometry predictions for dynamic-backbone comparisons."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET = Path(os.environ.get(
    "BP_DATASET", REPO / "artifacts/reward_v3/blenderproc_dataset_v0"
))
OUTPUT = Path(os.environ.get(
    "BP_GEOMETRY_ROOT", REPO / "artifacts/reward_v3/geometry_backbones"
))
PAGE4D = Path("/home/janackermann/Code/PAGE4D")
PAGE4D_CHECKPOINTS = (
    Path.home()
    / ".cache/huggingface/hub/datasets--zhouk777--PAGE4D"
    / "snapshots/69c86f898829ae9365469aa8e9f34b386844a4b5"
)
DA3 = REPO / "third_party/Depth-Anything-3"
MONST3R = REPO / "third_party/monst3r"
FRAME_INDICES = (0, 20, 39, 40, 60, 79)
BACKBONES = (
    "page4d_nomask",
    "page4d_mask",
    "da3_large",
    "monst3r_global_100",
    "monst3r_global_300",
)

sys.path.insert(0, str(SCRIPT_DIR))

from geco_static_eval import load_rgb_paths, selected_row  # noqa: E402
from motion_mask_benchmark import load_rows  # noqa: E402


def resize_geometry(
    depth: torch.Tensor,
    confidence: torch.Tensor,
    intrinsics: torch.Tensor,
    output_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resize dense predictions and their pixel-space intrinsics together."""
    source_hw = tuple(int(value) for value in depth.shape[1:3])
    if source_hw == output_hw:
        return depth, confidence, intrinsics
    output_h, output_w = output_hw
    source_h, source_w = source_hw
    depth = F.interpolate(
        depth.permute(0, 3, 1, 2).float(),
        size=output_hw,
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    confidence = F.interpolate(
        confidence.permute(0, 3, 1, 2).float(),
        size=output_hw,
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    intrinsics = intrinsics.float().clone()
    intrinsics[:, 0, :] *= output_w / source_w
    intrinsics[:, 1, :] *= output_h / source_h
    return depth, confidence, intrinsics


def normalize_geometry(
    depth: torch.Tensor,
    confidence: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    output_hw: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Validate and move one backbone's geometry into a shared CPU schema."""
    if depth.ndim == 3:
        depth = depth[..., None]
    if confidence.ndim == 3:
        confidence = confidence[..., None]
    depth, confidence, intrinsics = resize_geometry(
        depth, confidence, intrinsics, output_hw
    )
    extrinsics = extrinsics[..., :3, :4]
    expected_frames = len(FRAME_INDICES)
    if not (
        depth.shape[0]
        == confidence.shape[0]
        == intrinsics.shape[0]
        == extrinsics.shape[0]
        == expected_frames
    ):
        raise ValueError(
            "Backbone returned inconsistent frame counts: "
            f"{depth.shape}, {confidence.shape}, "
            f"{intrinsics.shape}, {extrinsics.shape}"
        )
    arrays = {
        "depth_map": depth.float().cpu().numpy(),
        "confidence": confidence.float().cpu().numpy(),
        "intrinsic": intrinsics.float().cpu().numpy(),
        "extrinsic": extrinsics.float().cpu().numpy(),
    }
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {name}")
    if np.any(arrays["depth_map"] <= 0):
        raise ValueError("Backbone returned non-positive depth")
    return arrays


class GeometryBackbone(ABC):
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.compute_dtype = (
            torch.bfloat16
            if device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8
            else torch.float16
        )

    @abstractmethod
    def infer(
        self,
        paths: list[str],
        output_hw: tuple[int, int],
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError


class Page4DBackbone(GeometryBackbone):
    def __init__(self, device: torch.device, checkpoint_name: str) -> None:
        super().__init__(device)
        sys.path.insert(0, str(PAGE4D / "model"))
        from page.models.vggt import VGGT

        checkpoint_path = PAGE4D_CHECKPOINTS / checkpoint_name
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        model = VGGT(enable_track=False)
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        incompatible = model.load_state_dict(
            checkpoint["model"],
            strict=False,
            assign=True,
        )
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"PAGE-4D checkpoint mismatch: {incompatible}")
        self.model = model.to(device).eval()
        del checkpoint
        gc.collect()

    @torch.inference_mode()
    def infer(
        self,
        paths: list[str],
        output_hw: tuple[int, int],
    ) -> dict[str, np.ndarray]:
        from page.utils.load_fn import load_and_preprocess_images
        from page.utils.pose_enc import pose_encoding_to_extri_intri

        images = load_and_preprocess_images(paths, mode="crop")
        images = images.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.compute_dtype,
        ):
            prediction = self.model(images)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            prediction["pose_enc"].float(),
            images.shape[-2:],
        )
        return normalize_geometry(
            prediction["depth"][0],
            prediction["depth_conf"][0],
            intrinsics[0],
            extrinsics[0],
            output_hw,
        )


class DA3Backbone(GeometryBackbone):
    def __init__(self, device: torch.device) -> None:
        super().__init__(device)
        sys.path.insert(0, str(DA3 / "src"))
        from depth_anything_3.api import DepthAnything3

        self.model = (
            DepthAnything3.from_pretrained(
                "depth-anything/DA3-LARGE-1.1",
                local_files_only=True,
            )
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def infer(
        self,
        paths: list[str],
        output_hw: tuple[int, int],
    ) -> dict[str, np.ndarray]:
        prediction = self.model.inference(
            paths,
            process_res=504,
            process_res_method="upper_bound_resize",
            ref_view_strategy="saddle_balanced",
        )
        depth = torch.from_numpy(prediction.depth).to(self.device)
        confidence = torch.from_numpy(prediction.conf).to(self.device)
        intrinsics = torch.from_numpy(prediction.intrinsics).to(self.device)
        extrinsics = torch.from_numpy(prediction.extrinsics).to(self.device)
        return normalize_geometry(
            depth,
            confidence,
            intrinsics,
            extrinsics,
            output_hw,
        )


class MonST3RGlobalBackbone(GeometryBackbone):
    """MonST3R pointmaps plus its dynamic-aware global alignment."""

    def __init__(self, device: torch.device, iterations: int = 100) -> None:
        super().__init__(device)
        if not MONST3R.is_dir():
            raise FileNotFoundError(MONST3R)
        os.chdir(MONST3R)
        sys.path.insert(0, str(REPO))
        raft_core = MONST3R / "third_party/RAFT/core"
        sys.path.insert(0, str(raft_core))
        for module_name in list(sys.modules):
            if module_name == "utils" or module_name.startswith("utils."):
                del sys.modules[module_name]
        from geoflow.monst3r_met3r_scorer import load_monst3r_backbone

        self.model = load_monst3r_backbone(str(device))
        self.iterations = iterations

    def infer(
        self,
        paths: list[str],
        output_hw: tuple[int, int],
    ) -> dict[str, np.ndarray]:
        from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
        from dust3r.image_pairs import make_pairs
        from dust3r.inference import inference
        from dust3r.utils.image import load_images

        images = load_images(paths, size=512, verbose=False, crop=True)
        pairs = make_pairs(
            images,
            scene_graph="complete",
            prefilter=None,
            symmetrize=True,
        )
        with torch.no_grad():
            output = inference(
                pairs,
                self.model,
                str(self.device),
                batch_size=1,
                verbose=False,
            )
        with torch.enable_grad():
            scene = global_aligner(
                output,
                device=str(self.device),
                mode=GlobalAlignerMode.PointCloudOptimizer,
                verbose=False,
                shared_focal=True,
                temporal_smoothing_weight=0.01,
                translation_weight=1.0,
                flow_loss_weight=0.01,
                flow_loss_start_epoch=0.1,
                flow_loss_thre=25,
                use_self_mask=True,
                sam2_mask_refine=False,
                num_total_iter=self.iterations,
                batchify=True,
            )
            scene.compute_global_alignment(
                init="mst",
                niter=self.iterations,
                schedule="linear",
                lr=0.01,
            )
        depth = torch.stack(scene.get_depthmaps())
        confidence = torch.stack(list(scene.im_conf))
        intrinsics = scene.get_intrinsics()
        camera_to_world = scene.get_im_poses()
        extrinsics = torch.linalg.inv(camera_to_world)
        result = normalize_geometry(
            depth.detach(),
            confidence.detach(),
            intrinsics.detach(),
            extrinsics.detach(),
            output_hw,
        )
        del scene, output
        torch.cuda.empty_cache()
        return result


def create_backbone(name: str, device: torch.device) -> GeometryBackbone:
    if name == "page4d_nomask":
        return Page4DBackbone(device, "checkpoint_nomask.pt")
    if name == "page4d_mask":
        return Page4DBackbone(device, "checkpoint_mask.pt")
    if name == "da3_large":
        return DA3Backbone(device)
    if name == "monst3r_global_100":
        return MonST3RGlobalBackbone(device, iterations=100)
    if name == "monst3r_global_300":
        return MonST3RGlobalBackbone(device, iterations=300)
    raise ValueError(name)


def manifest_rows(protocol: str) -> list[dict]:
    if protocol == "mixed":
        return load_rows(DATASET)
    rows = [
        json.loads(line)
        for line in (DATASET / "manifest.jsonl").read_text().splitlines()
    ]
    if protocol == "static":
        return sorted(
            (
                row
                for row in rows
                if row["split"] == "development" and selected_row(row)
            ),
            key=lambda row: row["sequence_id"],
        )
    if protocol == "static_probe":
        return sorted(
            (
                row
                for row in rows
                if row["split"] == "development"
                and selected_row(row)
                and (
                    row["family"] == "clean"
                    or (
                        row["family"] == "bend"
                        and round(float(row["achieved_projected_p90_px"]))
                        in (1, 4, 16)
                    )
                )
            ),
            key=lambda row: row["sequence_id"],
        )
    raise ValueError(protocol)


def write_config(
    output_dir: Path,
    backbone: str,
    protocol: str,
    row_count: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "schema_version": 1,
        "backbone": backbone,
        "protocol": protocol,
        "dataset": str(DATASET.relative_to(REPO)),
        "frame_indices": list(FRAME_INDICES),
        "sequence_count": row_count,
        "output": {
            "depth_map": "float32 [frames,height,width,1]",
            "confidence": "float32 [frames,height,width,1]",
            "intrinsic": "float32 [frames,3,3]",
            "extrinsic": "float32 [frames,3,4], OpenCV world-to-camera",
        },
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument(
        "--protocol",
        choices=("mixed", "static", "static_probe"),
        default="mixed",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SHARD", 0)))
    parser.add_argument(
        "--num-shards",
        type=int,
        default=int(os.environ.get("NSHARD", 1)),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num-shards)")

    all_rows = manifest_rows(args.protocol)
    if args.limit is not None:
        all_rows = all_rows[: args.limit]
    rows = all_rows[args.shard :: args.num_shards]
    output_dir = OUTPUT / args.backbone / args.protocol
    write_config(output_dir, args.backbone, args.protocol, len(all_rows))
    backbone = create_backbone(args.backbone, torch.device(args.device))

    for index, row in enumerate(rows, start=1):
        output_path = output_dir / f"{row['sequence_id']}.npz"
        if output_path.exists() and not args.overwrite:
            print(f"[{index}/{len(rows)}] cached {row['sequence_id']}", flush=True)
            continue
        paths = load_rgb_paths(row)
        first = cv2.imread(paths[0], cv2.IMREAD_COLOR)
        if first is None:
            raise ValueError(f"Could not read {paths[0]}")
        started = time.perf_counter()
        geometry = backbone.infer(paths, first.shape[:2])
        np.savez_compressed(
            output_path,
            **geometry,
            sequence_id=np.asarray(row["sequence_id"]),
            elapsed_seconds=np.asarray(time.perf_counter() - started),
        )
        print(
            f"[{index}/{len(rows)}] {row['sequence_id']} "
            f"{float(geometry['depth_map'].min()):.3f}.."
            f"{float(geometry['depth_map'].max()):.3f} "
            f"{time.perf_counter() - started:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
