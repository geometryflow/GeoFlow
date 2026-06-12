"""Loader for the WAFT optical-flow model (vendored as a git submodule).

WAFT is not pip-installable, so it is imported from third_party/WAFT via
sys.path. Override the location with the GEOFLOW_WAFT_DIR env var.
"""

import argparse
import json
import os
import sys

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAFT_DIR = os.environ.get("GEOFLOW_WAFT_DIR", os.path.join(_REPO_ROOT, "third_party", "WAFT"))


def load_waft(cfg_path, ckpt_path, device):
    """Load WAFT model and return an InferenceWrapper.

    Temporarily changes CWD to the WAFT directory so that WAFT's internal
    relative paths (depth-anything-ckpts/) resolve correctly.
    """
    if not os.path.isdir(WAFT_DIR):
        raise FileNotFoundError(
            f"WAFT not found at {WAFT_DIR}. Run `git submodule update --init --recursive` "
            "or set GEOFLOW_WAFT_DIR."
        )
    if WAFT_DIR not in sys.path:
        sys.path.insert(0, WAFT_DIR)
    from model import fetch_model
    from utils.utils import load_ckpt
    from inference_tools import InferenceWrapper

    # load_ckpt runs after we chdir into WAFT_DIR — resolve user paths first
    ckpt_path = os.path.abspath(ckpt_path)

    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    waft_args = argparse.Namespace(**cfg)

    # On CPU, xformers memory_efficient_attention is not supported.
    # The DAv2 backbone falls back to vanilla PyTorch attention when
    # XFORMERS_AVAILABLE is False, so we monkey-patch it.
    if str(device) == "cpu" or device == torch.device("cpu"):
        try:
            import importlib
            attn_mod = importlib.import_module(
                "thirdparty.DepthAnythingV2.depth_anything_v2.dinov2_layers.attention"
            )
            attn_mod.XFORMERS_AVAILABLE = False
            print("  [CPU mode] Disabled xformers in DAv2 backbone")
        except Exception:
            pass

    # Monkey-patch timm.create_model to gracefully handle download failures —
    # the WAFT checkpoint overwrites all weights anyway, so pretrained weights
    # are optional.  We try the original call first; if it fails we retry
    # with pretrained=False and strip any HF-style model name suffix
    # (e.g. "resnet18.a3_in1k" → "resnet18") for old timm compatibility.
    import timm as _timm
    _orig_create = _timm.create_model
    def _safe_create(*a, **kw):
        try:
            return _orig_create(*a, **kw)
        except Exception as e:
            name = a[0] if a else kw.get("model_name", "")
            print(f"  [WAFT] timm.create_model('{name}') failed: {e!r}")
            # Retry with pretrained=False; strip HF suffix for old timm
            kw["pretrained"] = False
            base_name = name.split(".")[0] if "." in name else name
            new_args = (base_name,) + a[1:] if a else a
            print(f"  [WAFT] Retrying as timm.create_model('{base_name}', pretrained=False)")
            return _orig_create(*new_args, **kw)
    _timm.create_model = _safe_create

    prev_cwd = os.getcwd()
    try:
        os.chdir(WAFT_DIR)
        model = fetch_model(waft_args)
        load_ckpt(model, ckpt_path)
    finally:
        os.chdir(prev_cwd)
        _timm.create_model = _orig_create  # restore
    model = model.to(device).eval()
    wrapper = InferenceWrapper(
        model, scale=0, train_size=waft_args.image_size,
        pad_to_train_size=False, tiling=False,
    )
    return wrapper
