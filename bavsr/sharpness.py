"""Sharpness estimate: variance of the Laplacian (higher = sharper)."""
import torch
import torch.nn.functional as F

_LAP = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


def laplacian_variance(clip):
    """clip: (T,H,W) float [0,1]. Mean over frames of Laplacian variance."""
    x = clip.reshape(-1, 1, *clip.shape[-2:])
    lap = F.conv2d(x, _LAP.to(x.device)[None, None])
    return lap.var(dim=(1, 2, 3)).mean().item()
