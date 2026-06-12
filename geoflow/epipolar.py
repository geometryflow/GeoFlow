import cv2
import numpy as np
import torch
from kornia.geometry.epipolar import find_fundamental, sampson_epipolar_distance


class SIFTMatcher:
    """SIFT-based keypoint detection and matching with Lowe's ratio test."""

    def __init__(self, ratio_thresh: float = 0.75, min_matches: int = 20):
        self.ratio_thresh = ratio_thresh
        self.min_matches = min_matches
        self.sift = cv2.SIFT_create()

    def detect_and_compute(self, frame: np.ndarray):
        """Detect SIFT keypoints and compute descriptors."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        return self.sift.detectAndCompute(gray, None)

    def get_matched_points(self, frame1: np.ndarray, frame2: np.ndarray):
        """
        Extract and match SIFT keypoints between two frames.

        Returns:
            Tuple of (pts1, pts2, num_matches) where pts1/pts2 are np.ndarray
            of shape (N, 2) or None if matching failed.
        """
        kp1, desc1 = self.detect_and_compute(frame1)
        kp2, desc2 = self.detect_and_compute(frame2)

        if len(kp1) < 8 or len(kp2) < 8:
            return None, None, 0
        if desc1 is None or desc2 is None:
            return None, None, 0

        # Lowe's ratio test
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(desc1, desc2, k=2)

        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_thresh * n.distance:
                    good_matches.append(m)

        if len(good_matches) < self.min_matches:
            return None, None, len(good_matches)

        pts1 = np.array([kp1[m.queryIdx].pt for m in good_matches], dtype=np.float32)
        pts2 = np.array([kp2[m.trainIdx].pt for m in good_matches], dtype=np.float32)

        return pts1, pts2, len(good_matches)


class EpipolarScorer:
    """
    Computes epipolar consistency reward for videos.

    For each consecutive frame pair, estimates the fundamental matrix via
    Kornia and computes the Sampson epipolar distance. The reward is the
    negative mean Sampson distance (lower geometric error = higher reward).
    """

    def __init__(self, device: str = "cuda", ratio_thresh: float = 0.75,
                 min_matches: int = 20, frame_interval: int = 4):
        self.device = device
        self.matcher = SIFTMatcher(ratio_thresh=ratio_thresh, min_matches=min_matches)
        self.frame_interval = frame_interval

    def _compute_pair_error(self, frame1: np.ndarray, frame2: np.ndarray) -> tuple[float | None, int]:
        """Compute mean Sampson distance for a single frame pair."""
        pts1, pts2, num_matches = self.matcher.get_matched_points(frame1, frame2)

        if pts1 is None or pts2 is None:
            return None, num_matches

        try:
            # Convert to tensors — shape (1, N, 2) for Kornia
            p1 = torch.from_numpy(pts1).float().unsqueeze(0)
            p2 = torch.from_numpy(pts2).float().unsqueeze(0)

            F_matrix = find_fundamental(p1, p2)

            if F_matrix is None or torch.isnan(F_matrix).any():
                return None, num_matches

            sampson_sq = sampson_epipolar_distance(p1, p2, F_matrix, squared=True)
            sampson = torch.sqrt(sampson_sq + 1e-8).squeeze()

            return sampson.mean().item(), num_matches
        except Exception:
            return None, num_matches

    @torch.no_grad()
    def __call__(self, videos: list[np.ndarray]) -> tuple[list[float], list[dict]]:
        """
        Compute epipolar consistency reward for a batch of videos.

        Args:
            videos: List of videos, each as np.ndarray of shape [F, H, W, C] (uint8).

        Returns:
            Tuple containing list of reward scores (one per video) and details dictionary.
        """
        rewards = []
        details = []
        for video in videos:
            assert isinstance(video, np.ndarray) and video.ndim == 4

            # Sub-sample frames
            sampled = video[::self.frame_interval]

            pair_errors = []
            pair_matches = []
            for i in range(len(sampled) - 1):
                error, num_matches = self._compute_pair_error(sampled[i], sampled[i + 1])
                pair_matches.append(num_matches)
                if error is not None:
                    pair_errors.append(error)

            if pair_errors:
                # Negative mean error as reward (same convention as the MEt3R scorer)
                rewards.append(-1.0 * sum(pair_errors) / len(pair_errors))
            else:
                # Fallback when no valid pairs are found
                rewards.append(0.0)

            details.append({
                "num_matches": pair_matches,
                "mean_matches": sum(pair_matches) / len(pair_matches) if pair_matches else 0,
            })

        return rewards, details
