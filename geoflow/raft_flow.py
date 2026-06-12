import torch
import torchvision.transforms.functional as TVF
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large


def load_raft(device):
    """Load pretrained RAFT-Large from torchvision."""
    model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_K_V2, progress=True).to(device)
    model.eval()
    return model


def preprocess_for_raft(img, h, w):
    """Resize and rescale to [-1, 1] for RAFT."""
    return TVF.resize(img * 2.0 - 1.0, [h, w], antialias=True)


@torch.no_grad()
def compute_raft_flow(model, img1, img2, device):
    """img1, img2: [C,H,W] float [0,1]. Returns [2,H,W]."""
    H, W = img1.shape[1], img1.shape[2]
    i1 = preprocess_for_raft(img1, H, W).unsqueeze(0).to(device)
    i2 = preprocess_for_raft(img2, H, W).unsqueeze(0).to(device)
    flows = model(i1, i2)
    return flows[-1][0]


class RaftFlowScorer:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.model = load_raft(self.device)

    @torch.no_grad()
    def score_video(self, video_tensor: torch.Tensor) -> float:
        """
        Computes the average magnitude of optical flow across all adjacent frames.
        video_tensor: [T, C, H, W] float [0, 1]
        """
        video_tensor = video_tensor.to(self.device)
        T = video_tensor.shape[0]
        if T < 2:
            return 0.0
        total_mag = 0.0
        for t in range(T - 1):
            img1 = video_tensor[t]
            img2 = video_tensor[t + 1]
            # compute_raft_flow returns flow [2, H, W]
            flow = compute_raft_flow(self.model, img1, img2, self.device)
            # magnitude: sqrt(u^2 + v^2)
            mag = torch.sqrt(flow[0] ** 2 + flow[1] ** 2).mean().item()
            total_mag += mag
        return total_mag / (T - 1)
