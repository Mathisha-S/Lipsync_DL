"""Blur / low-quality degradations for mouth-crop clips.

All functions take x of shape (T, H, W) or (B, T, H, W), float in [0, 1], and return the same shape.
A single kernel is applied to every frame of a clip (focus / camera blur is clip-consistent);
motion blur adds a small per-frame angle jitter.

Severity 0 = clean, 1..5 = increasingly strong. Calibrated for 88x88 mouth crops.
"""
import math
import random

import torch
import torch.nn.functional as F

KINDS = ("gaussian", "motion", "defocus", "lowres")
MAX_SEVERITY = 5
GAUSS_SIGMA = [0.0, 0.8, 1.2, 1.8, 2.5, 3.5]
MOTION_LEN = [1, 3, 5, 7, 9, 13]
DEFOCUS_RADIUS = [0.0, 1.0, 1.5, 2.0, 3.0, 4.0]
LOWRES_FACTOR = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def gaussian_kernel(sigma, device):
    if sigma <= 0:
        return torch.ones(1, 1, device=device)
    r = max(1, int(math.ceil(3 * sigma)))
    ax = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = g[:, None] * g[None, :]
    return k / k.sum()


def motion_kernel(length, angle_deg, device):
    if length <= 1:
        return torch.ones(1, 1, device=device)
    size = int(length) | 1  # odd
    k = torch.zeros(size, size, device=device)
    c = size // 2
    a = math.radians(angle_deg)
    for t in torch.linspace(-length / 2, length / 2, steps=4 * size):
        x = int(round(c + float(t) * math.cos(a)))
        y = int(round(c + float(t) * math.sin(a)))
        if 0 <= x < size and 0 <= y < size:
            k[y, x] = 1.0
    return k / k.sum()


def disk_kernel(radius, device):
    """Soft-edged disk (pixel coverage), so strength grows smoothly with radius."""
    if radius <= 0:
        return torch.ones(1, 1, device=device)
    r = int(math.ceil(radius + 0.5))
    ax = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    d = torch.sqrt(ax[:, None] ** 2 + ax[None, :] ** 2)
    k = (radius + 0.5 - d).clamp(0, 1)
    return k / k.sum()


def _conv(x, k):
    """x: (N,1,H,W), k: (kh,kw) -> same size, reflect padding."""
    kh, kw = k.shape
    if kh == 1 and kw == 1:
        return x
    x = F.pad(x, (kw // 2, kw // 2, kh // 2, kh // 2), mode="reflect")
    return F.conv2d(x, k[None, None])


def _lowres(x, factor):
    if factor <= 1.0:
        return x
    H, W = x.shape[-2:]
    h, w = max(4, int(round(H / factor))), max(4, int(round(W / factor)))
    small = F.interpolate(x, size=(h, w), mode="area")
    return F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)


def degrade_clip(x, kind, severity, rng=random):
    """x: (T,H,W) float [0,1] -> degraded clip, same shape."""
    if severity <= 0:
        return x
    assert 1 <= severity <= MAX_SEVERITY and kind in KINDS
    T, H, W = x.shape
    y = x.reshape(T, 1, H, W)
    dev = x.device
    if kind == "gaussian":
        y = _conv(y, gaussian_kernel(GAUSS_SIGMA[severity], dev))
    elif kind == "defocus":
        y = _conv(y, disk_kernel(DEFOCUS_RADIUS[severity], dev))
    elif kind == "lowres":
        y = _lowres(y, LOWRES_FACTOR[severity])
    elif kind == "motion":
        base = rng.uniform(0, 180)
        L = MOTION_LEN[severity]
        frames = []
        for t in range(T):
            k = motion_kernel(L, base + rng.uniform(-10, 10), dev)
            frames.append(_conv(y[t:t + 1], k))
        y = torch.cat(frames, 0)
    return y.reshape(T, H, W).clamp(0, 1)


def random_degrade(x, lengths, max_severity=MAX_SEVERITY, p_clean=0.0, kinds=KINDS, rng=random):
    """Degrade each clip of a padded batch (B,T,H,W) independently.

    Each clip gets a random kind and severity in 1..max_severity (or stays clean with prob p_clean).
    Mixed chains (e.g. gaussian then lowres) are used 20% of the time. Returns (x_degraded, info).
    """
    out = x.clone()
    info = []
    for b in range(x.size(0)):
        T = int(lengths[b])
        if rng.random() < p_clean:
            info.append("clean")
            continue
        sev = rng.randint(1, max_severity)
        kind = rng.choice(list(kinds))
        clip = degrade_clip(x[b, :T], kind, sev, rng)
        tag = f"{kind}{sev}"
        if rng.random() < 0.2:
            k2 = rng.choice(list(kinds))
            s2 = rng.randint(1, max(1, max_severity // 2))
            clip = degrade_clip(clip, k2, s2, rng)
            tag += f"+{k2}{s2}"
        out[b, :T] = clip
        info.append(tag)
    return out, info
