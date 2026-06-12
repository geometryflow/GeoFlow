"""Reward / metric factories used for GeoFlow evaluation.

Each factory returns a function with the signature
``fn(images, prompts, metadata) -> (scores, extras)`` where ``images`` is a
tensor of videos ``(N, T, C, H, W)`` or frames ``(T, C, H, W)`` in ``[0, 1]``.
"""

import cv2
import numpy as np
import torch


def epipolar_score(device):
    from geoflow.epipolar import EpipolarScorer

    scorer = EpipolarScorer(device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            if images.dim() == 4 and images.shape[1] == 3:
                images = images.permute(0, 2, 3, 1)
            elif images.dim() == 5 and images.shape[2] == 3:
                images = images.permute(0, 1, 3, 4, 2)
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        scores, details = scorer(images)
        epipolar_mean_matches = [d["mean_matches"] for d in details]
        return scores, {"epipolar_mean_matches": epipolar_mean_matches}

    return _fn


def met3r_score(device):
    from geoflow.met3r_scorer import MEt3RScorer

    scorer = MEt3RScorer(device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            if images.dim() == 4 and images.shape[1] == 3:
                images = images.permute(0, 2, 3, 1)
            elif images.dim() == 5 and images.shape[2] == 3:
                images = images.permute(0, 1, 3, 4, 2)
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        scores = scorer(images)
        return scores, {}

    return _fn


def raft_flow_score(device):
    from geoflow.raft_flow import RaftFlowScorer

    scorer = RaftFlowScorer(device=device)

    def _fn(images, prompts, metadata):
        # images is either:
        #   - a (N, T, C, H, W) tensor (batch of N videos)
        #   - a list of (T, C, H, W) tensors (one per video)
        #   - a single (T, C, H, W) tensor (one video)
        if isinstance(images, torch.Tensor):
            if images.dim() == 5:
                videos = [images[i] for i in range(images.shape[0])]
            else:
                videos = [images]
        elif isinstance(images, list):
            videos = images
        else:
            videos = [images]

        scores = []
        for vid in videos:
            if isinstance(vid, np.ndarray):
                vid = torch.from_numpy(vid)
            # Ensure (T, C, H, W)
            if vid.dim() == 4 and vid.shape[1] != 3 and vid.shape[0] == 3:
                vid = vid.permute(1, 0, 2, 3)
            # Ensure float [0, 1]
            if vid.dtype == torch.uint8 or vid.max() > 1.0:
                vid = vid.float() / 255.0

            scores.append(scorer.score_video(vid))

        return scores, {}

    return _fn


def geo_score(device):
    """Regime-aware geometric reward using Depth Anything 3 (ours).

    Uses a single DA3 model to score all regimes:
        - Reprojection error for CAMERA_AROUND, SCENE_PAN, FORWARD_MOTION,
          STATIC_SCENE (uses DA3 depth + poses)
        - Depth consistency for OBJECT_TURN, MULTI_OBJECT
        - Depth stability for ARTICULATED
    """
    from geoflow.da3_reward import DA3Scorer
    from geoflow.regime_classifier import classify_regime

    scorer = DA3Scorer(model_name="da3-large", device=device)

    def _fn(images, prompts, metadata):
        import os
        import tempfile

        scores = []
        details = {"regimes": [], "reward_groups": []}

        for i, prompt in enumerate(prompts):
            regime = classify_regime(prompt)
            details["regimes"].append(regime)

            video = images[i] if i < len(images) else None

            if isinstance(video, str):
                video_path = video
                is_temp = False
            elif isinstance(video, torch.Tensor):
                video_np = video
                if video_np.dim() == 4 and video_np.shape[1] == 3:
                    video_np = video_np.permute(0, 2, 3, 1)
                video_np = (video_np * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
                tmpf = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
                h_v, w_v = video_np.shape[1], video_np.shape[2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(tmpf.name, fourcc, 24, (w_v, h_v))
                for frame in video_np:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                writer.release()
                video_path = tmpf.name
                is_temp = True
            else:
                scores.append(-1.0)
                details["reward_groups"].append("unknown")
                continue

            result = scorer.score_video(video_path, regime)
            scores.append(result.score)
            details["reward_groups"].append(result.reward_group)

            if is_temp and os.path.exists(video_path):
                os.unlink(video_path)

        return scores, details

    return _fn


def geo_remote_score(device, server_url=None, fps=None, source_fps=None):
    """Remote GeoFlow reward — sends videos to the standalone reward server
    (``python -m geoflow.reward_server``), which returns mean_R per video.

    Connection settings can be overridden via env vars:
        GEO_REWARD_SERVER_URL (default http://127.0.0.1:18090)
        GEO_REWARD_FPS        (default 8.0)  — target fps for scoring
        GEO_REWARD_SOURCE_FPS (default 16.0) — native fps of the videos

    Frames are subsampled client-side based on source_fps / fps before sending.
    """
    import os
    import pickle

    import requests
    from requests.adapters import HTTPAdapter, Retry

    url = server_url or os.environ.get("GEO_REWARD_SERVER_URL", "http://127.0.0.1:18090")
    fps = fps or float(os.environ.get("GEO_REWARD_FPS", 8.0))
    source_fps = source_fps or float(os.environ.get("GEO_REWARD_SOURCE_FPS", 16.0))

    stride = max(1, int(round(source_fps / fps)))
    sess = requests.Session()
    retries = Retry(
        total=1000, backoff_factor=1, status_forcelist=[500], allowed_methods=False
    )
    sess.mount("http://", HTTPAdapter(max_retries=retries))

    def _encode_video_frames(video) -> list[bytes]:
        """Convert a video tensor (T,C,H,W) float [0,1] to PNG bytes per frame.

        Subsamples by `stride` (computed from source_fps / target fps).
        """
        if isinstance(video, torch.Tensor):
            if video.dim() == 4 and video.shape[1] == 3:
                # (T, C, H, W) → (T, H, W, C)
                video = video.permute(0, 2, 3, 1)
            video = (video * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

        # Subsample frames: take every `stride`-th frame
        video = video[::stride]

        png_list = []
        for frame in video:
            # frame is (H, W, C) uint8 RGB
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            _, buf = cv2.imencode(".png", frame_bgr)
            png_list.append(buf.tobytes())
        return png_list

    def _score_one(encoded_frames):
        """Send a single video to the server and return its result."""
        data = pickle.dumps({"videos": [encoded_frames], "fps": fps})
        response = sess.post(f"{url}/score", data=data, timeout=600)
        result = pickle.loads(response.content)
        return result["scores"][0], result.get("details", [{}])[0]

    def _fn(images, prompts, metadata):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # images is either: list of tensors (T,C,H,W) per video, or a
        # single tensor (N,T,C,H,W) for batch, or (T,C,H,W) for one video.
        if isinstance(images, torch.Tensor):
            if images.dim() == 5:
                videos = [images[i] for i in range(images.shape[0])]
            else:
                videos = [images]
        elif isinstance(images, list):
            videos = images
        else:
            videos = [images]

        # Encode all videos (subsampled by stride)
        encoded = [_encode_video_frames(v) for v in videos]

        # Send each video as a separate request — the server processes them
        # across GPU workers in parallel, and we collect results concurrently.
        scores = [None] * len(encoded)
        details = [None] * len(encoded)
        with ThreadPoolExecutor(max_workers=len(encoded)) as pool:
            future_to_idx = {
                pool.submit(_score_one, enc): idx
                for idx, enc in enumerate(encoded)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                scores[idx], details[idx] = future.result()

        return scores, {}

    return _fn


def gemini_consistency_score(device):
    """Gemini Flash video consistency reward.

    Sends sampled frames to Gemini 2.0 Flash and asks it to rate
    temporal/visual consistency 1-10, normalised to [0, 1].

    Requires GOOGLE_API_KEY env var.
    """
    from geoflow.gemini_reward import gemini_consistency_score as _factory
    return _factory(device)


def gemini_semantic_consistency_score(device):
    """Gemini Flash semantic-consistency reward.

    Sends sampled frames to Gemini 2.0 Flash and asks it to rate
    semantic consistency 0-100, normalised to [0, 1].

    Requires GOOGLE_API_KEY env var.
    """
    from geoflow.gemini_semantic_reward import gemini_semantic_consistency_score as _factory
    return _factory(device)


def gemini_dynamic_degree_score(device):
    """Gemini Flash dynamic-degree reward.

    Sends sampled frames to Gemini 2.0 Flash and asks it to rate
    how dynamic / full of motion the video is, 0-10 normalised to [0, 1].

    Requires GOOGLE_API_KEY env var.
    """
    from geoflow.gemini_dynamic_reward import gemini_dynamic_score as _factory
    return _factory(device)


def multi_score(device, score_dict):
    """Combine several metrics into a single weighted scoring function.

    :param score_dict: Mapping of metric name to weight, e.g. ``{"epipolar": 1.0}``.
    """
    score_functions = {
        "epipolar": epipolar_score,
        "met3r": met3r_score,
        "raft_flow": raft_flow_score,
        "geo": geo_score,
        "geo_remote": geo_remote_score,
        "gemini_consistency": gemini_consistency_score,
        "gemini_semantic": gemini_semantic_consistency_score,
        "gemini_dynamic": gemini_dynamic_degree_score,
    }
    score_fns = {}
    for score_name in score_dict:
        score_fns[score_name] = score_functions[score_name](device)

    def _fn(images, prompts, metadata):
        total_scores = []
        score_details = {}

        for score_name, weight in score_dict.items():
            scores, extras = score_fns[score_name](images, prompts, metadata)
            if isinstance(extras, dict):
                for k, v in extras.items():
                    score_details[k] = v
            score_details[score_name] = scores
            weighted_scores = [weight * score for score in scores]

            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [total + weighted for total, weighted in zip(total_scores, weighted_scores)]

        score_details['avg'] = total_scores
        return score_details, {}

    return _fn
