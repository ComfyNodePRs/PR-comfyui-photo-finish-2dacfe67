"""Color-only restoration: the original's fine detail at full resolution, the colorized result's color.

Fibo's output lines up with its input, which is the original crop scaled (stretched, or scaled
and center-cropped). This finds that frame in the original, refines the alignment by phase
correlation, and builds the image in OKLab from these parts.
- fine lightness detail of the original (facial features, hair, grain: where identity lives),
- broad lightness of the colorized result (exposure, the sky's tone, large stains),
- the colorized result's a/b color, upsampled with a guided filter steered by the original's
  lightness so color edges follow the original's edges instead of bleeding across them.
"""
import torch
import torch.nn.functional as F

from .color import oklab_to_srgb, srgb_to_oklab
from .effects import wide_blur
from .scene import detect_padding


def _resize(x, h, w, mode="area"):
    kw = {} if mode == "area" else {"align_corners": False}
    return F.interpolate(x.permute(2, 0, 1)[None], size=(h, w), mode=mode, **kw)[0].permute(1, 2, 0)


def _box(x, r):
    """Mean over a (2r+1)^2 window of [C, H, W], edge-normalized, via cumulative sums."""
    def along(t, dim):
        n = t.shape[dim]
        c = torch.cumsum(t, dim)
        idx = torch.arange(n, device=t.device)
        hi = (idx + r).clamp(max=n - 1)
        lo = idx - r - 1
        s = c.index_select(dim, hi) - torch.where(
            (lo >= 0).view([-1 if d == dim else 1 for d in range(t.dim())]),
            c.index_select(dim, lo.clamp(min=0)), torch.zeros((), device=t.device, dtype=t.dtype))
        cnt = (hi - lo.clamp(min=-1)).to(t.dtype)
        return s / cnt.view([-1 if d == dim else 1 for d in range(t.dim())])
    return along(along(x, 1), 2)


def guided_upsample(guide_full, guide_low, src_low, r=2, eps=2e-4):
    """Fast guided filter, which fits src ~ a*guide + b locally at low res and applies it at full res.

    guide_full [H, W], guide_low [h, w], src_low [h, w, C] -> [H, W, C].
    """
    I = guide_low[None]
    p = src_low.permute(2, 0, 1)
    mI, mp = _box(I, r), _box(p, r)
    var = _box(I * I, r) - mI * mI
    cov = _box(I * p, r) - mI * mp
    a = cov / (var + eps)
    b = mp - a * mI
    a, b = _box(a, r), _box(b, r)
    H, W = guide_full.shape
    up = lambda t: F.interpolate(t[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    return (up(a) * guide_full[None] + up(b)).permute(1, 2, 0)


EDGE_EPS = 0.02  # guided-filter eps on OKLab L: edges with local variance well above this stay in the base


def _self_guided(I, r, eps):
    """Edge-preserving smoothing of I [H, W] (guided filter with I as its own guide)."""
    x = I[None]
    m = _box(x, r)
    var = _box(x * x, r) - m * m
    a = var / (var + eps)
    b = m - a * m
    return (_box(a, r) * x + _box(b, r))[0]


def _phase_shift(ref, mov, max_frac=0.03):
    """Integer (dy, dx) to move `mov` onto `ref` (both [h, w]), from gradient phase correlation."""
    def grad(t):
        gy = F.pad(t[1:] - t[:-1], (0, 0, 0, 1))
        gx = F.pad(t[:, 1:] - t[:, :-1], (0, 1, 0, 0))
        g = torch.hypot(gx, gy)
        return g - g.mean()
    h, w = ref.shape
    win = torch.outer(torch.hann_window(h, device=ref.device), torch.hann_window(w, device=ref.device))
    A, B = torch.fft.rfft2(grad(ref) * win), torch.fft.rfft2(grad(mov) * win)
    R = A * B.conj()
    corr = torch.fft.irfft2(R / (R.abs() + 1e-9), s=(h, w))
    lim_y, lim_x = max(1, int(h * max_frac)), max(1, int(w * max_frac))
    corr = torch.roll(corr, (lim_y, lim_x), (0, 1))[:2 * lim_y + 1, :2 * lim_x + 1]
    k = int(torch.argmax(corr))
    return k // corr.shape[1] - lim_y, k % corr.shape[1] - lim_x


def color_only(original, colorized, detail_size=0.5, original_detail=1.0):
    """original [H, W, 3] full res, colorized [h, w, 3] aligned with it up to scale + center crop.

    Lightness is split by scale. Broad light and shade (exposure, the sky's tone, stains) come
    from the colorized result, and the original gives the fine detail below `detail_size` percent
    of the short side (facial features, hair, grain). Returns (image at the matched region of
    `original`, info).
    """
    H, W = original.shape[:2]
    h, w = colorized.shape[:2]
    lab_c = srgb_to_oklab(colorized)

    def sample(bx, by, bw, bh):
        return srgb_to_oklab(_resize(original[round(by):round(by + bh), round(bx):round(bx + bw)], h, w))[..., 0]

    def score(a, b):  # normalized correlation of gradient magnitudes
        g = lambda t: torch.hypot(F.pad(t[:, 1:] - t[:, :-1], (0, 1)), F.pad(t[1:] - t[:-1], (0, 0, 0, 1)))
        ga, gb = g(a), g(b)
        ga, gb = ga - ga.mean(), gb - gb.mean()
        return float((ga * gb).sum() / (ga.norm() * gb.norm() + 1e-9))

    # Where the colorizer's frame sits in the original, by how the image was sized for it:
    # stretched to the new size, scaled to cover it and center-cropped, or center-cropped to
    # whole multiples of 16 at the same scale. Keep the best match.
    cover = (H * w / h, H) if W / H > w / h else (W, W * h / w)
    candidates = {"stretch": (0.0, 0.0, W, H), "cover crop": ((W - cover[0]) / 2, (H - cover[1]) / 2, *cover)}
    if 0 <= W - w < 64 and 0 <= H - h < 64:
        candidates["center crop"] = ((W - w) / 2, (H - h) / 2, w, h)
    scored = {k: score(lab_c[..., 0], sample(*v)) for k, v in candidates.items()}
    fit = max(scored, key=scored.get)
    x0, y0, bw, bh = candidates[fit]
    dy, dx = _phase_shift(lab_c[..., 0], sample(x0, y0, bw, bh))
    sx, sy = bw / w, bh / h
    x0 = min(max(0.0, x0 - dx * sx), W - bw)
    y0 = min(max(0.0, y0 - dy * sy), H - bh)
    X0, Y0, X1, Y1 = round(x0), round(y0), round(x0 + bw), round(y0 + bh)
    orig = original[Y0:Y1, X0:X1]
    lab_o = srgb_to_oklab(orig)
    L_full = lab_o[..., 0]
    L_low = srgb_to_oklab(_resize(orig, h, w))[..., 0]

    # color: guided upsampling of a/b steered by the original's lightness
    r = max(1, round(min(h, w) / 400))
    ab = guided_upsample(L_full, L_low, lab_c[..., 1:], r=r)

    # lightness: broad light and shade from the colorized result, fine detail from the original.
    # The split is edge-aware (guided filter): strong edges such as a head against the sky stay
    # with each image's own base, so the original's white-sky edge can't overshoot onto Fibo's
    # blue sky as a halo. Facial features are weaker than that and land in the detail.
    Hh, Ww = L_full.shape
    L_col = F.interpolate(lab_c[..., 0][None, None], size=(Hh, Ww), mode="bicubic", align_corners=False)[0, 0]
    r_px = max(1, round(detail_size / 100 * min(Hh, Ww)))
    base_o, base_c = _self_guided(L_full, r_px, EDGE_EPS), _self_guided(L_col, r_px, EDGE_EPS)
    detail = original_detail * (L_full - base_o) + (1 - original_detail) * (L_col - base_c)
    # where the colorizer changed the broad lightness a lot (a white sky made blue), the original's
    # texture there is paper and stains, so it fades out
    blur = lambda t: wide_blur(t[None], 2 * r_px)[0]
    agree = 1 - ((blur(L_full) - blur(L_col)).abs() - 0.12).clamp(0, 0.2) / 0.2
    L = base_c + agree * detail

    # padded bands have no original content, so the colorized result fills them
    pad = detect_padding(orig)
    if pad:
        Hh, Ww = L.shape
        m = torch.zeros(Hh, Ww, device=L.device)
        s = pad["sides"]
        m[:s.get("top", 0)] = 1
        m[Hh - s.get("bottom", 0):] = 1
        m[:, :s.get("left", 0)] = 1
        m[:, Ww - s.get("right", 0):] = 1
        m = _box(m[None], max(2, round(min(Hh, Ww) * 0.004)))[0]
        full_c = _resize(lab_c, Hh, Ww, "bilinear")
        L = L + m * (full_c[..., 0] - L)
        ab = ab + m[..., None] * (full_c[..., 1:] - ab)

    out = oklab_to_srgb(torch.cat([L[..., None], ab], -1))
    return out, {"region": (X0, Y0, X1 - X0, Y1 - Y0), "shift_px": (dx, dy), "scale": (sx + sy) / 2,
                 "fit": fit, "match": scored[fit], "padding": bool(pad)}
