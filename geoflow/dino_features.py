import torch
import torchvision.transforms.functional as TVF


class DinoFeatureExtractor:
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, model_name="facebook/dinov2-base", device="cpu"):
        from transformers import AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.patch_size = getattr(self.model.config, "patch_size", 14)
        self.feat_dim = self.model.config.hidden_size
        self.mean = torch.tensor(self.IMAGENET_MEAN, device=device).view(3, 1, 1)
        self.std = torch.tensor(self.IMAGENET_STD, device=device).view(3, 1, 1)
        n_reg = getattr(self.model.config, "num_register_tokens", 0)
        self._num_prefix_tokens = 1 + n_reg

    def _prepare(self, img):
        _, H, W = img.shape
        h = max(self.patch_size, (H // self.patch_size) * self.patch_size)
        w = max(self.patch_size, (W // self.patch_size) * self.patch_size)
        img = TVF.resize(img, [h, w], antialias=True)
        return ((img - self.mean) / self.std).unsqueeze(0)

    @torch.no_grad()
    def extract(self, img):
        x = self._prepare(img).to(self.device)
        _, _, H, W = x.shape
        ph, pw = H // self.patch_size, W // self.patch_size
        out = self.model(pixel_values=x)
        patches = out.last_hidden_state[0, self._num_prefix_tokens:, :]  # skip CLS + registers
        return patches.reshape(ph, pw, -1), ph, pw
