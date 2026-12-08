import hashlib
import re

import torch

import comfy.model_management
from comfy_api.latest import io
from server import PromptServer

CATEGORY = "image/photo finish"


@io.comfytype(io_type="PHOTOFINISH_CORNER_PIN")
class CornerPin(io.ComfyTypeIO):
    """Four normalized corners as JSON, edited by the draggable widget in js/corner_pin.js."""
    Type = str

    class Input(io.WidgetInput):
        Type = str

        def __init__(self, id: str, display_name: str = None, tooltip: str = None, default: str = ""):
            super().__init__(id, display_name, False, tooltip, None, default, True)


def _run(image, fn):
    device = comfy.model_management.get_torch_device()
    outs, infos = [], []
    for img in image:
        rgb = img[..., :3].to(device, torch.float32)
        out, info = fn(rgb)
        if img.shape[-1] > 3:
            out = torch.cat([out, img[..., 3:].to(device, out.dtype)], -1)
        outs.append(out.to(comfy.model_management.intermediate_device(), image.dtype))
        infos.append(info)
    return torch.stack(outs), infos


def _report(node, lines):
    text = "\n".join(lines)
    if node.hidden.unique_id:
        PromptServer.instance.send_progress_text(text, node.hidden.unique_id)
    return text


def _batch_prefix(i, n):
    return f"[{i + 1}/{n}] " if n > 1 else ""


def _verdict(s, ok_above, check_above):
    return (("same person", (60, 200, 90)) if s >= ok_above else
            ("check", (240, 200, 40)) if s >= check_above else ("likely changed", (235, 60, 50)))


def _face_summary(faces, small, min_face, ok_above, check_above):
    """Report lines and the lowest similarity (0 when a face vanished, 1 when there's nothing to judge)."""
    lines, sims = [], []
    for n, f in enumerate(faces, 1):
        s = f["similarity"]
        if s is not None:
            sims.append(s)
        verdict = f["note"] if s is None else _verdict(s, ok_above, check_above)[0]
        lines.append(f"face {n}: {f'{s:.2f} ' if s is not None else ''}{verdict}")
    if small:
        lines.append(f"{small} face{'s' if small > 1 else ''} too small to judge (under {min_face}px)")
    if not faces:
        lines.insert(0, "no faces large enough to check" if small else "no faces found")
    missing = sum(f["note"] == "face not found in the result" for f in faces)
    extra = sum(f["note"] == "face in the result that isn't in the original" for f in faces)
    lowest = 0.0 if missing else (min(sims) if sims else 1.0)
    if missing:
        lines.insert(0, f"{missing} face{'s' if missing > 1 else ''} from the original not found in the result")
    elif sims:
        lines.insert(0, f"lowest similarity {lowest:.2f}: " + ("all same person" if lowest >= ok_above else
                                                            "check the flagged faces" if lowest >= check_above else "a face likely changed"))
    if extra:
        lines.insert(1, f"{extra} face{'s' if extra > 1 else ''} in the result that the original doesn't have")
    return lines, lowest


def photo_id(name, image=None):
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")[:60]
    if slug:
        return slug
    if image is None:
        return "photo"
    small = torch.nn.functional.interpolate(image[:1, ..., :3].movedim(-1, 1).float(), size=(32, 32), mode="area")
    q = (small.clamp(0, 1) * 15).round().to(torch.uint8).cpu().numpy().tobytes()
    return "photo-" + hashlib.sha1(q).hexdigest()[:8]
