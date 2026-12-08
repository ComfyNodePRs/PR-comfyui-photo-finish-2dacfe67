"""Image-adaptive color corrections in OKLab. Pure torch, no ComfyUI imports.

Every function takes and returns one sRGB image as a float tensor [H, W, 3] in 0..1, plus a
dict of what it measured and did. Statistics come from a downsampled copy (~1 MP); the
correction is applied to the full-resolution image.
"""
import math

import torch
import torch.nn.functional as F

STATS_PIXELS = 1_000_000
LUMA = (0.2126, 0.7152, 0.0722)



def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=0) ** (1 / 2.4) - 0.055)


def _mat(rows, ref):
    return torch.tensor(rows, dtype=ref.dtype, device=ref.device)


def linear_to_oklab(rgb):
    lms = rgb @ _mat([[0.4122214708, 0.5363325363, 0.0514459929],
                      [0.2119034982, 0.6806995451, 0.1073969566],
                      [0.0883024619, 0.2817188376, 0.6299787005]], rgb).T
    lms = torch.sign(lms) * lms.abs() ** (1 / 3)
    return lms @ _mat([[0.2104542553, 0.7936177850, -0.0040720468],
                       [1.9779984951, -2.4285922050, 0.4505937099],
                       [0.0259040371, 0.7827717662, -0.8086757660]], rgb).T


def oklab_to_linear(lab):
    lms = lab @ _mat([[1.0, 0.3963377774, 0.2158037573],
                      [1.0, -0.1055613458, -0.0638541728],
                      [1.0, -0.0894841775, -1.2914855480]], lab).T
    lms = lms ** 3
    return lms @ _mat([[4.0767416621, -3.3077115913, 0.2309699292],
                       [-1.2684380046, 2.6097574011, -0.3413193965],
                       [-0.0041960863, -0.7034186147, 1.7076147010]], lab).T


def oklab_to_linear_in_gamut(lab, eps=1e-4):
    """OKLab -> linear sRGB; out-of-gamut pixels keep lightness and hue and lose just enough chroma."""
    L = lab[..., :1].clamp(0, 1)
    ab = lab[..., 1:]
    rgb = oklab_to_linear(torch.cat([L, ab], -1))
    bad = ((rgb < -eps) | (rgb > 1 + eps)).any(-1)
    if bad.any():
        Lb, abb = L[bad], ab[bad]
        lo = torch.zeros_like(Lb)
        hi = torch.ones_like(Lb)
        for _ in range(14):
            mid = (lo + hi) / 2
            t = oklab_to_linear(torch.cat([Lb, abb * mid], -1))
            ok = ((t >= -eps) & (t <= 1 + eps)).all(-1, keepdim=True)
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        rgb[bad] = oklab_to_linear(torch.cat([Lb, abb * lo], -1))
    return rgb.clamp(0, 1)


def srgb_to_oklab(img):
    return linear_to_oklab(srgb_to_linear(img))


def oklab_to_srgb(lab):
    return linear_to_srgb(oklab_to_linear_in_gamut(lab)).clamp(0, 1)



def stats_sample(img):
    h, w, _ = img.shape
    if h * w > STATS_PIXELS:
        f = math.sqrt(h * w / STATS_PIXELS)
        img = F.interpolate(img.permute(2, 0, 1)[None], size=(max(1, round(h / f)), max(1, round(w / f))),
                            mode="area")[0].permute(1, 2, 0)
    return img.reshape(-1, 3)


def q(x, p):
    return float(torch.quantile(x.float(), p)) if x.numel() else 0.0


def chroma(lab):
    return torch.hypot(lab[..., 1], lab[..., 2])


def colorfulness(lab_flat):
    """90th-percentile OKLab chroma over pixels that are neither near-black nor near-white."""
    L, C = lab_flat[:, 0], chroma(lab_flat)
    m = (L > 0.1) & (L < 0.95)
    return q(C[m] if m.sum() > 1000 else C, 0.9)


def smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)



def color_balance(img, strength=0.7, max_gain=1.25):
    """Neutralize a color cast with per-channel gains in linear light (white balance).

    The cast is read from the image's most neutral pixels. If even those are clearly colored
    (a scene full of grass and sky), confidence drops and so does the correction, so a
    colorful scene isn't forced gray.
    """
    s_lin = srgb_to_linear(stats_sample(img))
    luma = torch.tensor(LUMA, device=s_lin.device, dtype=s_lin.dtype)
    full = torch.ones(3, device=s_lin.device, dtype=s_lin.dtype)
    # Under a cast, the least-colored pixels are biased toward the cast's complement, so one
    # pass underestimates it. Each pass corrects, picks the neutral pixels again and estimates again.
    for _ in range(4):
        s_lab = linear_to_oklab(s_lin * full)
        L, C = s_lab[:, 0], chroma(s_lab)
        valid = (L > 0.2) & (L < 0.95)
        if valid.sum() < 1000:
            valid = torch.ones_like(valid)
        thr = max(0.03, q(C[valid], 0.15))
        neutral = valid & (C <= thr)
        mean = (s_lin[neutral] * full).mean(0).clamp(min=1e-4)
        full = (full * (mean * luma).sum() / mean).clamp(1 / max_gain, max_gain)
    confidence = min(1.0, max(0.0, (0.10 - thr) / 0.07))
    gains = full ** (strength * confidence)

    def cast(g):
        m = (s_lin[neutral] * g).mean(0, keepdim=True)
        lab = linear_to_oklab(m)[0]
        return round(float(lab[1]), 4), round(float(lab[2]), 4)

    out = oklab_to_srgb(linear_to_oklab(srgb_to_linear(img) * gains))
    return out, {
        "cast_before": cast(torch.ones_like(gains)),
        "cast_after": cast(gains),
        "gains": tuple(round(float(g), 3) for g in gains),
        "confidence": confidence,
    }


def _soft_range(L, black, white):
    """Identity between black and white; smooth (C1) roll-off into 0 below and 1 above."""
    if white < 1:
        over = L > white
        L = torch.where(over, white + (1 - white) * torch.tanh((L - white) / (1 - white)), L)
    if black > 0:
        under = L < black
        L = torch.where(under, black - black * torch.tanh((black - L) / black), L)
    return L.clamp(0, 1)


def tone(img, strength=0.6, black=0.06, white=0.95, max_stretch=1.4, max_squeeze=0.85):
    """Move the image's black and white points (OKLab L, 0.5th / 99.5th percentile) toward targets."""
    s_lab = srgb_to_oklab(stats_sample(img))
    Ls = s_lab[:, 0]
    lo, hi = q(Ls, 0.005), q(Ls, 0.995)
    t_lo = lo + (black - lo) * strength
    t_hi = hi + (white - hi) * strength
    span = max(hi - lo, 1e-3)
    scale = (t_hi - t_lo) / span
    clamped = min(max(scale, max_squeeze), max_stretch)
    if clamped != scale:  # keep the midpoint where the unclamped mapping put it
        mid = (t_lo + t_hi) / 2
        t_lo, t_hi = mid - clamped * span / 2, mid + clamped * span / 2
        scale = clamped

    lab = srgb_to_oklab(img)
    L = t_lo + (lab[..., 0] - lo) * scale
    # roll-off knees scale with strength, so strength 0 is an exact no-op
    knee_lo, knee_hi = black * strength, 1 - (1 - white) * strength
    lab = torch.cat([_soft_range(L, knee_lo, knee_hi)[..., None], lab[..., 1:]], -1)
    out = oklab_to_srgb(lab)
    after = srgb_to_oklab(stats_sample(out))[:, 0]
    return out, {
        "black_before": lo, "white_before": hi,
        "black_after": q(after, 0.005), "white_after": q(after, 0.995),
        "contrast_scale": scale,
    }


def saturation(img, target=0.12, strength=0.85, min_gain=0.5, max_gain=1.25, vibrance=0.5,
               skin_protect=0.6, mono_threshold=0.035):
    """Scale chroma so the image's 90th-percentile chroma moves toward `target`.

    Per pixel, the change is weighted like a vibrance control: when cutting, vivid pixels lose
    more than muted ones; when boosting, muted pixels gain more and skin tones are held back.
    The 90th-percentile pixel always gets exactly the global gain. Near-monochrome images
    (restored black-and-white, sepia) are left alone.
    """
    s_lab = srgb_to_oklab(stats_sample(img))
    c90 = colorfulness(s_lab)
    if c90 < mono_threshold:
        return img, {"c90_before": c90, "c90_after": c90, "gain": 1.0, "skipped": "near-monochrome"}

    g = min(max((target / c90) ** strength, min_gain), max_gain)
    lab = srgb_to_oklab(img)
    a, b = lab[..., 1], lab[..., 2]
    C = torch.hypot(a, b)
    gamma = max(0.5, 1 - vibrance * abs(1 - g))
    gp = g * (C / c90).clamp(min=1e-4) ** (gamma - 1)
    gp = gp.clamp(0.85 * g, 1.0) if g < 1 else gp.clamp(1.0, g)
    if g > 1 and skin_protect > 0:
        hue = torch.rad2deg(torch.atan2(b, a))
        skin = (1 - smoothstep(20, 35, (hue - 50).abs())) * smoothstep(0.3, 0.45, lab[..., 0])
        gp = 1 + (gp - 1) * (1 - skin_protect * skin)
    lab = torch.stack([lab[..., 0], a * gp, b * gp], -1)
    out = oklab_to_srgb(lab)
    return out, {"c90_before": c90, "c90_after": colorfulness(srgb_to_oklab(stats_sample(out))), "gain": g}
