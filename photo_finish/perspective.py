"""Corner-pin perspective correction. Pure torch, no ComfyUI imports.

Corners are normalized (0..1) image coordinates. The output keeps the photo's resolution, and
its aspect ratio is either recovered from the perspective itself or set to a print size.
"""
import json
import math

import torch
import torch.nn.functional as F

# label -> long/short ratio; orientation follows the corners
ASPECTS = {
    "auto (recover from perspective)": None,
    "auto (average edge lengths)": "edges",
    "1:1 (square)": 1.0,
    "5:4 (4x5, 8x10)": 5 / 4,
    "4:3": 4 / 3,
    "7:5 (5x7)": 7 / 5,
    "10:7 (3.5x5)": 10 / 7,
    "3:2 (4x6)": 3 / 2,
}

FULL = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def parse_corners(text):
    """JSON [[x, y] x4] in 0..1 -> list ordered TL, TR, BR, BL. Empty or invalid -> full frame."""
    try:
        pts = json.loads(text) if text and text.strip() else FULL
        pts = [[float(p[0]), float(p[1])] for p in pts]
        if len(pts) != 4:
            raise ValueError
    except (ValueError, TypeError, IndexError, KeyError):
        pts = FULL
    return order_corners(pts)


def order_corners(pts):
    cx = sum(p[0] for p in pts) / 4
    cy = sum(p[1] for p in pts) / 4
    pts = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))  # clockwise in image coords
    tl = min(range(4), key=lambda i: pts[i][0] + pts[i][1])
    return pts[tl:] + pts[:tl]


def homography(src, dst):
    """3x3 H with dst ~ H @ src for 4 point pairs (float64)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    h = torch.linalg.solve(torch.tensor(A, dtype=torch.float64), torch.tensor(b, dtype=torch.float64))
    return torch.cat([h, torch.ones(1, dtype=torch.float64)]).view(3, 3)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def recover_aspect(quad, width, height):
    """Width/height of the real rectangle photographed as `quad` (pixel coords, TL TR BR BL).

    Zhang & He, "Whiteboard scanning and image enhancement" (2007): assume square pixels and
    the principal point at the image center, solve for the focal length, then measure the
    rectangle's sides in 3D. Falls back to the affine estimate when the view is nearly
    head-on (focal length unobservable) or the solution is implausible.
    Returns (ratio, method).
    """
    cx, cy = width / 2, height / 2
    tl, tr, br, bl = [(p[0] - cx, p[1] - cy, 1.0) for p in quad]
    m1, m2, m3, m4 = tl, tr, bl, br  # paper's order: (0,0) (w,0) (0,h) (w,h)

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    c14 = cross(m1, m4)
    k2 = dot(c14, m3) / dot(cross(m2, m4), m3)
    k3 = dot(c14, m2) / dot(cross(m3, m4), m2)
    n2 = [k2 * m2[i] - m1[i] for i in range(3)]
    n3 = [k3 * m3[i] - m1[i] for i in range(3)]

    affine = math.sqrt((n2[0] ** 2 + n2[1] ** 2) / max(n3[0] ** 2 + n3[1] ** 2, 1e-12))
    denom = n2[2] * n3[2]
    diag = math.hypot(width, height)
    if abs(denom) > 1e-9:
        f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / denom
        if f2 > 0 and 0.3 * diag < math.sqrt(f2) < 6 * diag:
            r = math.sqrt((n2[0] ** 2 + n2[1] ** 2 + f2 * n2[2] ** 2) / (n3[0] ** 2 + n3[1] ** 2 + f2 * n3[2] ** 2))
            return r, f"perspective (focal length ~{math.sqrt(f2) / diag:.2f} x diagonal)"
    return affine, "affine (view nearly head-on)"


def geometry(corners, W, H, aspect="auto (recover from perspective)", margin=0.0):
    """Source quad (pixels), output size and aspect for normalized corners on a W x H image.

    js/corner_pin.js ports this line for line (outputGeometry) so its live preview has
    exactly this size; downstream crop coordinates depend on the two agreeing.
    """
    quad = [[x * W, y * H] for x, y in corners]
    tl, tr, br, bl = quad
    w_edges = (_dist(tl, tr) + _dist(bl, br)) / 2
    h_edges = (_dist(tl, bl) + _dist(tr, br)) / 2
    spec = ASPECTS[aspect]
    if spec is None:
        ratio, method = recover_aspect(quad, W, H)
        # prints come in standard sizes, so the ratio snaps to one when the estimate is within 2.5% of it
        long_short = max(ratio, 1 / ratio)
        label, std = min(((k, v) for k, v in ASPECTS.items() if isinstance(v, float)),
                         key=lambda kv: abs(math.log(long_short / kv[1])))
        if abs(long_short / std - 1) <= 0.025:
            method += f", snapped from {long_short:.3f} to {label}"
            ratio = std if ratio >= 1 else 1 / std
    elif spec == "edges":
        ratio, method = w_edges / h_edges, "average edge lengths"
    else:
        landscape = w_edges >= h_edges
        ratio, method = (spec if landscape else 1 / spec), f"fixed {aspect}"

    # the output keeps the resolution, with as many pixels as the quad's longest edges span
    area = max(_dist(tl, tr), _dist(bl, br)) * max(_dist(tl, bl), _dist(tr, br))
    out_w = max(8, round(math.sqrt(area * ratio) * (1 + 2 * margin)))
    out_h = max(8, round(math.sqrt(area / ratio) * (1 + 2 * margin)))
    return quad, out_w, out_h, ratio, method


def warp(img, corners, aspect="auto (recover from perspective)", margin=0.0):
    """img [H, W, C] float -> rectified [h, w, C] and info. Corners are normalized TL TR BR BL."""
    H, W, C = img.shape
    quad, out_w, out_h, ratio, method = geometry(corners, W, H, aspect, margin)

    Hm = homography([[0, 0], [1, 0], [1, 1], [0, 1]], quad).to(img.device)
    u = (torch.arange(out_w, device=img.device, dtype=torch.float64) + 0.5) / out_w * (1 + 2 * margin) - margin
    v = (torch.arange(out_h, device=img.device, dtype=torch.float64) + 0.5) / out_h * (1 + 2 * margin) - margin
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    pts = torch.stack([uu, vv, torch.ones_like(uu)], -1) @ Hm.T
    xy = pts[..., :2] / pts[..., 2:3]
    grid = torch.stack([xy[..., 0] / W * 2 - 1, xy[..., 1] / H * 2 - 1], -1).to(img.dtype)
    out = F.grid_sample(img.permute(2, 0, 1)[None], grid[None], mode="bicubic", padding_mode="border",
                        align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
    return out, {"size": (out_w, out_h), "ratio": ratio, "method": method}
