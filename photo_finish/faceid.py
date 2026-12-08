"""Checks whether each face in the result still looks like the same person.

Faces are found with YuNet (kornia, pure PyTorch) and compared with FaceNet embeddings
(InceptionResnetV1 trained on VGGFace2). Both images are compared in grayscale, so
colorization itself doesn't count as a change; only the face's structure does.
"""
import hashlib
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS_URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
WEIGHTS_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"
WEIGHTS_NAME = os.path.join("facenet", "facenet_vggface2.pt")


def weights_path():
    import folder_paths
    roots = list(dict.fromkeys(os.path.dirname(p) for p in folder_paths.get_folder_paths("checkpoints")))
    for root in roots:
        path = os.path.join(root, WEIGHTS_NAME)
        if os.path.exists(path):
            return path
    return os.path.join(roots[0] if roots else folder_paths.models_dir, WEIGHTS_NAME)


# InceptionResnetV1, embedding part only, from facenet-pytorch (https://github.com/timesler/facenet-pytorch), MIT License,
# Copyright (c) 2019 Timothy Esler. Layer names match the published state dict.

class BasicConv2d(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=0.001, momentum=0.1, affine=True)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Block35(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(256, 32, 1, 1)
        self.branch1 = nn.Sequential(BasicConv2d(256, 32, 1, 1), BasicConv2d(32, 32, 3, 1, 1))
        self.branch2 = nn.Sequential(BasicConv2d(256, 32, 1, 1), BasicConv2d(32, 32, 3, 1, 1), BasicConv2d(32, 32, 3, 1, 1))
        self.conv2d = nn.Conv2d(96, 256, 1, 1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        out = self.conv2d(torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), 1))
        return self.relu(out * self.scale + x)


class Block17(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(896, 128, 1, 1)
        self.branch1 = nn.Sequential(BasicConv2d(896, 128, 1, 1), BasicConv2d(128, 128, (1, 7), 1, (0, 3)),
                                     BasicConv2d(128, 128, (7, 1), 1, (3, 0)))
        self.conv2d = nn.Conv2d(256, 896, 1, 1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        out = self.conv2d(torch.cat((self.branch0(x), self.branch1(x)), 1))
        return self.relu(out * self.scale + x)


class Block8(nn.Module):
    def __init__(self, scale=1.0, noReLU=False):
        super().__init__()
        self.scale = scale
        self.noReLU = noReLU
        self.branch0 = BasicConv2d(1792, 192, 1, 1)
        self.branch1 = nn.Sequential(BasicConv2d(1792, 192, 1, 1), BasicConv2d(192, 192, (1, 3), 1, (0, 1)),
                                     BasicConv2d(192, 192, (3, 1), 1, (1, 0)))
        self.conv2d = nn.Conv2d(384, 1792, 1, 1)
        if not noReLU:
            self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        out = self.conv2d(torch.cat((self.branch0(x), self.branch1(x)), 1)) * self.scale + x
        return out if self.noReLU else self.relu(out)


class Mixed_6a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = BasicConv2d(256, 384, 3, 2)
        self.branch1 = nn.Sequential(BasicConv2d(256, 192, 1, 1), BasicConv2d(192, 192, 3, 1, 1), BasicConv2d(192, 256, 3, 2))
        self.branch2 = nn.MaxPool2d(3, stride=2)

    def forward(self, x):
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), 1)


class Mixed_7a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = nn.Sequential(BasicConv2d(896, 256, 1, 1), BasicConv2d(256, 384, 3, 2))
        self.branch1 = nn.Sequential(BasicConv2d(896, 256, 1, 1), BasicConv2d(256, 256, 3, 2))
        self.branch2 = nn.Sequential(BasicConv2d(896, 256, 1, 1), BasicConv2d(256, 256, 3, 1, 1), BasicConv2d(256, 256, 3, 2))
        self.branch3 = nn.MaxPool2d(3, stride=2)

    def forward(self, x):
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)), 1)


class InceptionResnetV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d_1a = BasicConv2d(3, 32, 3, 2)
        self.conv2d_2a = BasicConv2d(32, 32, 3, 1)
        self.conv2d_2b = BasicConv2d(32, 64, 3, 1, 1)
        self.maxpool_3a = nn.MaxPool2d(3, stride=2)
        self.conv2d_3b = BasicConv2d(64, 80, 1, 1)
        self.conv2d_4a = BasicConv2d(80, 192, 3, 1)
        self.conv2d_4b = BasicConv2d(192, 256, 3, 2)
        self.repeat_1 = nn.Sequential(*[Block35(0.17) for _ in range(5)])
        self.mixed_6a = Mixed_6a()
        self.repeat_2 = nn.Sequential(*[Block17(0.10) for _ in range(10)])
        self.mixed_7a = Mixed_7a()
        self.repeat_3 = nn.Sequential(*[Block8(0.20) for _ in range(5)])
        self.block8 = Block8(noReLU=True)
        self.avgpool_1a = nn.AdaptiveAvgPool2d(1)
        self.last_linear = nn.Linear(1792, 512, bias=False)
        self.last_bn = nn.BatchNorm1d(512, eps=0.001, momentum=0.1, affine=True)

    def forward(self, x):
        for layer in (self.conv2d_1a, self.conv2d_2a, self.conv2d_2b, self.maxpool_3a, self.conv2d_3b, self.conv2d_4a,
                      self.conv2d_4b, self.repeat_1, self.mixed_6a, self.repeat_2, self.mixed_7a, self.repeat_3, self.block8):
            x = layer(x)
        x = self.last_bn(self.last_linear(self.avgpool_1a(x).flatten(1)))
        return F.normalize(x, p=2, dim=1)



_cache = {}


def _embedder(device):
    if "facenet" not in _cache:
        path = weights_path()
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.hub.download_url_to_file(WEIGHTS_URL, path + ".part", progress=True)
            os.replace(path + ".part", path)
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != WEIGHTS_SHA256:
            raise RuntimeError(f"FaceNet weights at {path} don't match the expected checksum; delete the file to re-download.")
        model = InceptionResnetV1()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("logits.")}, strict=True)
        _cache["facenet"] = model.eval()
    return _cache["facenet"].to(device)


def _detector(device):
    if "yunet" not in _cache:
        from kornia.contrib import FaceDetector
        _cache["yunet"] = FaceDetector(confidence_threshold=0.6).eval()
    return _cache["yunet"].to(device)



def _face_shaped(d):
    """Landmarks laid out like a face: eyes in the upper box, mouth below them. Loose enough for profiles."""
    x0, y0, x1, y1 = d[0:4]
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return False
    (lx, ly), (rx, ry), (nx, ny), (mlx, mly), (mrx, mry) = (d[4:6], d[6:8], d[8:10], d[10:12], d[12:14])
    inside = all(x0 - 0.15 * w <= px <= x1 + 0.15 * w and y0 - 0.15 * h <= py <= y1 + 0.15 * h
                 for px, py in ((lx, ly), (rx, ry), (nx, ny), (mlx, mly), (mrx, mry)))
    eyes_y = (ly + ry) / 2
    mouth_y = (mly + mry) / 2
    return (inside and 0.08 * w < math.hypot(rx - lx, ry - ly) < 0.8 * w
            and y0 + 0.1 * h < eyes_y < y0 + 0.7 * h and eyes_y < mouth_y)


@torch.no_grad()
def detect(img, sides=(1600, 800, 400), min_score=0.9):
    """Faces in img [H, W, 3] (0..1): list of {box: (x0, y0, x1, y1), eyes: ((x, y), (x, y)), score} in img pixels.

    YuNet's anchors stop near 256 px, so it runs at several scales (large faces are found
    on the small ones) and the detections are merged. It runs on the grayscale image: the
    originals are black and white, and the same input path for both sides keeps detection
    consistent between an original and its colorized result.
    """
    from kornia.contrib.face_detection import nms_kornia

    H, W = img.shape[:2]
    img = (img @ torch.tensor([0.299, 0.587, 0.114], device=img.device, dtype=img.dtype))[..., None].expand(H, W, 3)
    found, done = [], set()
    for side in sides:
        s = min(1.0, side / max(H, W))
        h, w = max(32, round(H * s)), max(32, round(W * s))
        if (h, w) in done:
            continue
        done.add((h, w))
        x = F.interpolate(img.permute(2, 0, 1)[None], size=(h, w), mode="area") * 255  # YuNet takes 0..255
        dets = _detector(img.device)(x)[0].detach()
        # boxes far beyond the largest anchor (256 px) are unreliable; smaller scales find those faces
        dets = [d for d in dets.tolist() if max(d[2] - d[0], d[3] - d[1]) <= 280]
        found += [[v * (W / w if k % 2 == 0 else H / h) if k < 14 else v for k, v in enumerate(d)]
                  for d in dets if d[14] >= min_score and _face_shaped(d)]
    if not found:
        return []
    t = torch.tensor(found, device=img.device)
    keep = nms_kornia(t[:, :4], t[:, 14], 0.4)
    return [{"box": tuple(d[0:4]), "eyes": ((d[4], d[5]), (d[6], d[7])), "score": d[14]} for d in t[keep].tolist()]


def crop_geometry(face):
    """(center x, center y, half side, angle) of a face crop: the box plus a small margin, eyes level."""
    x0, y0, x1, y1 = face["box"]
    (lx, ly), (rx, ry) = face["eyes"]
    return (x0 + x1) / 2, (y0 + y1) / 2, 0.62 * max(x1 - x0, y1 - y0), math.atan2(ry - ly, rx - lx)


@torch.no_grad()
def embed(img, geometries, size=160):
    """FaceNet embeddings [N, 512] of grayscale crops at the given (cx, cy, half_side, angle), mirror-averaged."""
    if not geometries:
        return torch.zeros(0, 512, device=img.device)
    H, W = img.shape[:2]
    n = len(geometries)
    gray = (img @ torch.tensor([0.299, 0.587, 0.114], device=img.device, dtype=img.dtype))[None, None].expand(n, 3, H, W)
    thetas = []
    for cx, cy, hs, a in geometries:
        c, s_ = math.cos(a), math.sin(a)
        thetas.append([[2 * hs * c / W, -2 * hs * s_ / W, 2 * cx / W - 1],
                       [2 * hs * s_ / H, 2 * hs * c / H, 2 * cy / H - 1]])
    theta = torch.tensor(thetas, device=img.device, dtype=img.dtype)
    grid = F.affine_grid(theta, (n, 3, size, size), align_corners=False)
    crops = (F.grid_sample(gray, grid, mode="bilinear", padding_mode="border", align_corners=False) * 255 - 127.5) / 128
    e = _embedder(img.device)(torch.cat([crops, crops.flip(-1)]))
    return F.normalize(e[:n] + e[n:], dim=1)


def portrait_check(img, min_largest=0.12, max_faces=3):
    """(is_portrait, n_faces, largest face width / short side) for img [H, W, 3].

    A photo counts as a close portrait when the largest face spans at least min_largest of the short side and
    no more than max_faces faces are visible (faces under 5% of the short side don't count).
    """
    H, W = img.shape[:2]
    short = min(H, W)
    widths = [f["box"][2] - f["box"][0] for f in detect(img)]
    widths = [w for w in widths if w >= 0.05 * short]
    largest = max(widths) / short if widths else 0.0
    return bool(widths) and largest >= min_largest and len(widths) <= max_faces, len(widths), largest


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare(original, result, min_face=48):
    """Match faces between original and result by position, compare each pair.

    Returns a list of {box (in result pixels), similarity or None, note}.
    """
    Ho, Wo = original.shape[:2]
    Hr, Wr = result.shape[:2]
    sx, sy = Wr / Wo, Hr / Ho
    f_o, f_r = detect(original), detect(result)
    norm = lambda b, W, H: (b[0] / W, b[1] / H, b[2] / W, b[3] / H)
    out, used, geo_o, geo_r, matched = [], set(), [], [], []
    small = 0
    for fo in f_o:
        side = max(fo["box"][2] - fo["box"][0], fo["box"][3] - fo["box"][1])
        if side < min_face:
            small += 1
            continue
        bo = norm(fo["box"], Wo, Ho)
        best, best_iou = None, 0.3
        for j, fr in enumerate(f_r):
            if j not in used and (iou := _iou(bo, norm(fr["box"], Wr, Hr))) > best_iou:
                best, best_iou = j, iou
        if best is None:
            out.append({"box": tuple(v * s for v, s in zip(bo, (Wr, Hr, Wr, Hr))), "similarity": None,
                        "note": "face not found in the result"})
            continue
        used.add(best)
        # both sides get the same crop, with size and tilt from the original's landmarks (landmarks jitter on small
        # faces) and position from the result's own detection (which absorbs small offsets)
        cx, cy, hs, a = crop_geometry(fo)
        rx0, ry0, rx1, ry1 = f_r[best]["box"]
        geo_o.append((cx, cy, hs, a))
        geo_r.append(((rx0 + rx1) / 2, (ry0 + ry1) / 2, hs * (sx + sy) / 2, a))
        entry = {"box": f_r[best]["box"], "similarity": None, "note": ""}
        matched.append(entry)
        out.append(entry)
    if matched:
        sims = (embed(original, geo_o) * embed(result, geo_r)).sum(1).tolist()
        for entry, s in zip(matched, sims):
            entry["similarity"] = s
    for j, fr in enumerate(f_r):
        if j not in used and fr["score"] >= 0.97 and max(fr["box"][2] - fr["box"][0], fr["box"][3] - fr["box"][1]) >= min_face * sx:
            out.append({"box": fr["box"], "similarity": None, "note": "face in the result that isn't in the original"})
    return out, small
