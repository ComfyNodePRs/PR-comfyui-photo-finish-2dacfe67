import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image


def qa_key(image, text=None):
    """A short fingerprint of what is being approved. Coarse on purpose (32x32, 4 bits per channel),
    so a re-run that differs by GPU noise keeps its approval, while a new seed or prompt doesn't."""
    small = torch.nn.functional.interpolate(image[:1, ..., :3].movedim(-1, 1).float(), size=(32, 32), mode="area")
    h = hashlib.sha1((small.clamp(0, 1) * 15).round().to(torch.uint8).cpu().numpy().tobytes())
    if text:
        h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def to_pil(image):
    return Image.fromarray((image[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))


def fit(w, h, long_side):
    k = long_side / max(w, h)
    return max(2, round(w * k / 2) * 2), max(2, round(h * k / 2) * 2)


def save_still(im, path, fmt, quality):
    if fmt == "avif":
        im.save(path, "AVIF", quality=quality, speed=6)
    elif fmt == "webp":
        im.save(path, "WEBP", quality=quality, method=5)
    else:
        im.convert("RGB").save(path, "JPEG", quality=quality, optimize=True, progressive=True)


def resolve(output_dir, prefix):
    """'photo_finish/pilot/web/pilot' -> (absolute folder inside output_dir, 'pilot')."""
    parts = [p for p in prefix.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    if not parts:
        parts = ["photo_finish", "web", "photo"]
    folder = os.path.abspath(os.path.join(output_dir, *parts[:-1]))
    if os.path.commonpath([folder, os.path.abspath(output_dir)]) != os.path.abspath(output_dir):
        raise ValueError(f"web export folder is outside the output folder: {prefix}")
    return folder, parts[-1]


def write_manifest(path, data):
    data = dict(data, created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return data
