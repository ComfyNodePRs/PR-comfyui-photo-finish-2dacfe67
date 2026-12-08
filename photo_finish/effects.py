"""Film effects that adapt to the image: halation and grain. Pure torch, no ComfyUI imports.

Sizes are physical (a fraction of the frame, or millimeters on film), never pixels, so a
1 MP preview and a 9 MP final look the same at the same print size.
"""
import math

import torch
import torch.nn.functional as F

from .color import LUMA, linear_to_srgb, oklab_to_srgb, q, srgb_to_linear, srgb_to_oklab, stats_sample

# film formats: short side of the frame in mm
FORMATS = {"35mm": 24.0, "medium format (6x7)": 56.0, "large format (4x5)": 102.0}
# ISO -> (grain amplitude as OKLab L std at midtones, grain clump size in mm on the film)
ISOS = {"100": (0.012, 0.010), "200": (0.016, 0.012), "400": (0.022, 0.015),
        "800": (0.030, 0.019), "1600": (0.040, 0.024)}


def gaussian_blur(x, sigma):
    if sigma < 0.3:
        return x
    r = max(1, math.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[0]
    y = x[None]
    pad_w, pad_h = min(r, x.shape[2] - 1), min(r, x.shape[1] - 1)
    y = F.pad(y, (pad_w, pad_w, 0, 0), mode="reflect" if pad_w == r else "replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    y = F.pad(y, (0, 0, pad_h, pad_h), mode="reflect" if pad_h == r else "replicate")
    y = F.conv2d(y, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return y[0]


def wide_blur(x, sigma):
    """Large-radius blur, done at reduced resolution because the result is smooth anyway."""
    h, w = x.shape[1:]
    f = max(1.0, sigma / 6)
    if f > 1.5:
        small = F.interpolate(x[None], size=(max(1, round(h / f)), max(1, round(w / f))), mode="area")[0]
        small = gaussian_blur(small, sigma / f)
        return F.interpolate(small[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return gaussian_blur(x, sigma)


def halation(img, strength=0.35, radius=0.8, threshold=0.97, floor=0.45, tint=(1.0, 0.28, 0.06)):
    """Red-orange glow that spills from bright highlights into the darker areas around them.

    Sources are the brightest pixels, those above the `threshold` luminance percentile and above an
    absolute `floor` (linear), so a dim photo gets no glow. Only the part of the blurred glow
    that exceeds the source itself is added, so the glow shows past highlight edges, and a
    large blown-out area (sky) adds nothing inside itself.
    """
    lin = srgb_to_linear(img)
    luma = torch.tensor(LUMA, device=img.device, dtype=img.dtype)
    Y = lin @ luma
    thr = max(floor, q(srgb_to_linear(stats_sample(img)) @ luma, threshold))
    knee = max(0.05, (1 - thr) * 0.5)
    src = ((Y - thr) / knee).clamp(0, 1) ** 2 * Y
    sigma = radius / 100 * min(img.shape[:2])
    glow = wide_blur(src[None], sigma)[0]
    spill = (glow - src).clamp(min=0)
    t = torch.tensor(tint, device=img.device, dtype=img.dtype)
    out = linear_to_srgb((lin + strength * spill[..., None] * t).clamp(0, 1))
    coverage = float((src > 0).float().mean())
    return out, {"threshold": thr, "coverage": coverage, "radius_px": sigma,
                 "peak_glow": float(spill.max()) * strength}


def _grain_field(shape, cell_px, generator, device, dtype):
    """Unit-std grain noise [H, W] with clumps about cell_px wide."""
    n = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    if cell_px >= 0.6:
        n = gaussian_blur(n[None], cell_px * 0.5)[0]
        n = n / n.std().clamp(min=1e-6)
    return n


def _hp_std(L, block=32, pct=0.2):
    """Noise level of L: std of its finest detail in the flattest blocks (center crop, full res)."""
    h, w = L.shape
    ch, cw = min(h, 2048), min(w, 2048)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = L[y0:y0 + ch, x0:x0 + cw]
    hp = crop - gaussian_blur(crop[None], 1.0)[0]
    bh, bw = ch // block, cw // block
    blocks = hp[:bh * block, :bw * block].reshape(bh, block, bw, block).permute(0, 2, 1, 3).reshape(bh * bw, -1)
    return q(blocks.std(1), pct)


def grain(img, film_format="35mm", iso="200", amount=1.0, color_amount=0.08, seed=0, account_existing=True):
    """Film grain sized in millimeters on the chosen film format, strongest in the midtones.

    Grain clumps smaller than a pixel average out, so their per-pixel strength drops in
    proportion: the same settings look the same at any output resolution. With
    `account_existing`, the fine noise already in the image's flattest areas is measured and
    only the difference is added (noise adds in variance).
    """
    h, w = img.shape[:2]
    amp, size_mm = ISOS[iso]
    amp *= amount
    cell_px = size_mm / FORMATS[film_format] * min(h, w)
    per_px = amp * min(1.0, cell_px)

    gen = torch.Generator(device=img.device).manual_seed(int(seed) & 0xFFFFFFFFFFFF)
    mono = _grain_field((h, w), cell_px, gen, img.device, img.dtype)

    lab = srgb_to_oklab(img)
    L = lab[..., 0]
    existing = target = 0.0
    scale = 1.0
    if account_existing and per_px > 0:
        existing = _hp_std(L)
        target = _hp_std(0.5 + per_px * mono)  # same measure, applied to the grain alone
        scale = math.sqrt(max(target ** 2 - existing ** 2, 0.0)) / max(target, 1e-9)

    weight = 0.25 + 0.75 * (4 * L * (1 - L)).clamp(0, 1) ** 0.7
    L2 = L + per_px * scale * weight * mono
    a, b = lab[..., 1], lab[..., 2]
    if color_amount > 0:  # dye clouds: larger and weaker than the silver grain
        k = per_px * scale * color_amount * weight
        a = a + k * _grain_field((h, w), cell_px * 2.5, gen, img.device, img.dtype)
        b = b + k * _grain_field((h, w), cell_px * 2.5, gen, img.device, img.dtype)
    out = oklab_to_srgb(torch.stack([L2, a, b], -1))
    return out, {"grain_px": cell_px, "target_noise": target, "existing_noise": existing, "applied": scale}
