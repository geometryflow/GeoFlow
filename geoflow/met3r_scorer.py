import numpy as np
import torch
from met3r import MEt3R

IMG_SIZE = (288, 512)  # (H, W) — preserves 16:9 aspect ratio, both divisible by 16 for MASt3R


class MEt3RScorer:
    """MEt3R-based 3D consistency scorer (MASt3R backbone, DINO features).

    The reward is the negative mean MEt3R score over consecutive frame pairs
    (lower multi-view inconsistency = higher reward).
    """

    def __init__(self, device: str = "cuda", backbone: str = "mast3r"):
        if backbone not in {"mast3r", "dust3r", "raft"}:
            raise ValueError(f"unsupported MEt3R backbone: {backbone}")
        self.device = device
        self.backbone = backbone
        self.met3r = MEt3R(
            img_size=None,  # use the input resolution on the fly
            use_norm=True,
            backbone=backbone,
            feature_backbone="dino16",
            feature_backbone_weights="mhamilton723/FeatUp",
            upsampler="featup",
            distance="cosine",
            freeze=True,
        )
        if self.device:
            self.met3r = self.met3r.to(self.device)
        self.frame_interval = 4

    @torch.no_grad()
    def __call__(self, videos: list[np.ndarray]) -> list[float]:
        """
        :param videos: List of videos (each video as np.ndarray of shape [F, H, W, C])
        :return: List of rewards
        """
        rewards = []
        for video in videos:
            assert isinstance(video, np.ndarray) and video.ndim == 4
            sampled_frames = torch.from_numpy(video[::self.frame_interval]).to(torch.float32)
            if self.device:
                sampled_frames = sampled_frames.to(self.device)

            # permute to (F, C, H, W)
            sampled_frames = sampled_frames.permute(0, 3, 1, 2)

            # center-crop to exact 16:9, then resize to 512×288
            _, _, h, w = sampled_frames.shape
            target_h = int(w * 9 / 16)
            if target_h < h:
                crop = (h - target_h) // 2
                sampled_frames = sampled_frames[:, :, crop:crop + target_h, :]
            sampled_frames = torch.nn.functional.interpolate(
                sampled_frames, size=IMG_SIZE, mode="bicubic", align_corners=False
            )

            # normalize video to [-1, 1]
            sampled_frames = (sampled_frames / 127.5) - 1

            video_rewards = []
            for pair in zip(sampled_frames[:-1], sampled_frames[1:]):
                pair = torch.stack(pair)
                score, *_ = self.met3r(
                    images=pair.unsqueeze(0),
                    return_overlap_mask=False,
                    return_score_map=False,
                    return_projections=False,
                )
                video_rewards.append(-1.0 * score.mean().item())
            rewards.append(sum(video_rewards) / len(video_rewards))

        return rewards
