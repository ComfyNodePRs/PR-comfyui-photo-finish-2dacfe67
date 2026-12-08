import json
import os
import re
import torch

from PIL import Image

import comfy.model_management
import comfy.utils
from comfy_api.latest import io, ui

from . import delivery, faceid
from .common import CATEGORY, _report, _face_summary, photo_id


class OutputNames(io.ComfyNode):
    STAGES = [("before", "1_before"), ("after", "2_after"), ("video_frame", "3_video_frame"), ("video", "4_video")]
    WORK = [("fibo", "fibo"), ("hires", "hires")]

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishOutputNames",
            display_name="Output Names (per photo)",
            search_aliases=["filename", "prefix", "output folder", "save names"],
            description="Filename prefixes that keep each photo's outputs together: <folder>/<photo>/<photo>_1_before, _2_after, _3_video_frame, _4_video, _5_video_upscaled, with intermediate passes in <folder>/<photo>/work/ and web-ready files in <folder>/<photo>/web/. Connect each output to a save node's filename_prefix.",
            category=CATEGORY,
            inputs=[
                io.String.Input("photo_name", default="",
                                tooltip="A short name for this photo, e.g. \"maurice-1952\". Lowercased, spaces become dashes. Empty: a short code from the image's content, the same every time for the same photo."),
                io.String.Input("folder", default="photo_finish", tooltip="Folder inside ComfyUI's output folder."),
                io.Image.Input("image", optional=True, tooltip="The original photo, for the automatic name."),
            ],
            outputs=[io.String.Output(display_name=n) for n, _ in cls.STAGES + cls.WORK] + [io.String.Output(display_name="photo_id"),
                                                                                            io.String.Output(display_name="web"),
                                                                                            io.String.Output(display_name="video_upscaled")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, photo_name, folder, image=None) -> io.NodeOutput:
        pid = photo_id(photo_name, image)
        root = "/".join(p for p in re.split(r"[\\/]+", folder.strip()) if p not in ("", ".", "..")) or "photo_finish"
        names = [f"{root}/{pid}/{pid}_{s}" for _, s in cls.STAGES] + [f"{root}/{pid}/work/{pid}_{s}" for _, s in cls.WORK]
        _report(cls, [f"{root}/{pid}/"])
        return io.NodeOutput(*names, pid, f"{root}/{pid}/web/{pid}", f"{root}/{pid}/{pid}_5_video_upscaled")


@io.comfytype(io_type="PHOTOFINISH_QA")
class QAApproval(io.ComfyTypeIO):
    """The approved fingerprint, set by the Approve button in js/qa_gate.js."""
    Type = str

    class Input(io.WidgetInput):
        Type = str

        def __init__(self, id: str, display_name: str = None, tooltip: str = None, default: str = ""):
            super().__init__(id, display_name, False, tooltip, None, default, True)


def _preview_ref(image, cls, long_side=2560, size=None):
    img = image[:1, ..., :3]
    h, w = img.shape[1:3]
    tw, th = size or ((w, h) if max(w, h) <= long_side else delivery.fit(w, h, long_side))
    if (tw, th) != (w, h):
        img = comfy.utils.common_upscale(img.movedim(-1, 1), tw, th, "lanczos", "disabled").movedim(1, -1).clamp(0, 1)
    return ui.PreviewImage(img, cls=cls).values[0], (tw, th)


class QAGate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishQAGate",
            display_name="QA Gate",
            search_aliases=["approve", "approval", "review", "checkpoint", "pause", "gate", "quality check"],
            description="Stops the run here until you approve what came in. Shows the image (with a slider against the original, if connected), face similarity scores and any text. Approve & continue re-runs the workflow: everything before the gate is cached, so only what comes after it runs. New seed & run picks a new seed on the nearest seeded node upstream. Approval belongs to the exact image and text, so a new seed or prompt locks the gate again. Load image… replaces what came in with an image you pick (an earlier take, say) and passes it on. Bypass the node to skip QA.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image", lazy=True, tooltip="What to check. Passed through once approved. Not computed at all while an image is loaded with Load image…, so nothing upstream re-runs."),
                QAApproval.Input("approval", tooltip="Set by the buttons."),
                io.Image.Input("original", optional=True, tooltip="The same frame before this step, for the slider and the face check."),
                io.String.Input("text", optional=True, force_input=True, tooltip="Text to check and pass through, e.g. the video prompt."),
                io.Float.Input("auto_approve_faces", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Pass without asking when every face scores at least this (needs original). 0 always asks."),
                io.Int.Input("min_face", default=96, min=32, max=1024, advanced=True,
                             tooltip="Faces narrower than this (pixels in the original) are counted but not judged."),
            ],
            outputs=[io.Image.Output(display_name="image"), io.String.Output(display_name="text"),
                     io.Image.Output(display_name="take", tooltip="The incoming image whether approved or not, e.g. to save every take. Skipped while an image is loaded."),
                     io.Boolean.Output(display_name="generated", tooltip="True when the image came from upstream, false when it was loaded. Feed it to Run If to skip upstream-only extras, like a prompt preview, when an image is loaded.")],
            hidden=[io.Hidden.unique_id],
            has_intermediate_output=True,   # re-send the panel's data on cached runs, or it stays empty
        )

    @staticmethod
    def _parse(approval):
        """The widget holds the approved fingerprint, or JSON {"approved", "override"} once an image is loaded."""
        if isinstance(approval, str) and approval.startswith("{"):
            try:
                v = json.loads(approval)
                return str(v.get("approved", "")), str(v.get("override", ""))
            except json.JSONDecodeError:
                pass
        return approval or "", ""

    @staticmethod
    def _load(name):
        import numpy as np
        import folder_paths
        from PIL import ImageOps

        path = folder_paths.get_annotated_filepath(name)
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"QA Gate: the loaded image {name!r} isn't in the input folder any more; load it again or clear it")
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255)[None]

    @classmethod
    def check_lazy_status(cls, approval, image=None, **kwargs):
        _, override = cls._parse(approval)
        return [] if override or image is not None else ["image"]

    @classmethod
    def fingerprint_inputs(cls, approval, **kwargs):
        approved, override = cls._parse(approval)
        if override:                                      # re-run when the loaded file changes on disk
            import folder_paths
            path = folder_paths.get_annotated_filepath(override)
            return f"{approval}|{os.path.getmtime(path) if path and os.path.isfile(path) else 'missing'}"
        return approval

    @classmethod
    def execute(cls, approval, image=None, original=None, text=None, auto_approve_faces=0.0, min_face=96) -> io.NodeOutput:
        from comfy_execution.graph_utils import ExecutionBlocker

        approval, override = cls._parse(approval)
        take = ExecutionBlocker(None) if override else image
        if override:
            image = cls._load(override)
        key = delivery.qa_key(image, text)
        res_ref, (pw, ph) = _preview_ref(image, cls)
        info = {"key": key, "result": res_ref, "original": None, "faces": [], "lowest": None, "text": text or "",
                "override": override}
        lines = []
        if original is not None:
            info["original"] = _preview_ref(original, cls, size=(pw, ph))[0]
            device = comfy.model_management.get_torch_device()
            faces, small = faceid.compare(original[0, ..., :3].to(device, torch.float32),
                                          image[0, ..., :3].to(device, torch.float32), min_face)
            H, W = image.shape[1:3]
            info["faces"] = [{"box": [f["box"][0] / W, f["box"][1] / H, f["box"][2] / W, f["box"][3] / H],
                              "s": f["similarity"], "note": f["note"]} for f in faces]
            lines, lowest = _face_summary(faces, small, min_face, 0.80, 0.65)
            judged = any(f["similarity"] is not None for f in faces)
            info["lowest"] = lowest if (judged or lowest == 0.0) else None
        auto = bool(auto_approve_faces > 0 and info["lowest"] is not None and info["lowest"] >= auto_approve_faces)
        approved = bool(override) or approval == key or auto
        info["state"] = "override" if override else "approved" if approval == key else ("auto" if auto else "waiting")
        lines.insert(0, {"override": f"using the loaded image {os.path.basename(override)}",
                         "approved": "approved", "auto": f"auto-approved: every face scores {auto_approve_faces:.2f} or more",
                         "waiting": "waiting for approval: everything after this node is on hold"}[info["state"]])
        info["report"] = lines
        _report(cls, lines)
        if approved:
            return io.NodeOutput(image, text or "", take, not override, ui={"qa": [info]})
        return io.NodeOutput(ExecutionBlocker(None), ExecutionBlocker(None), take, not override, ui={"qa": [info]})


class QAVideoGate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishQAVideoGate",
            display_name="QA Video Gate",
            search_aliases=["approve video", "video approval", "review video", "gate"],
            description="Stops the run here until you approve the video that came in, e.g. before a paid upscale. Plays the clip with its sound. Approve & continue re-runs the workflow: everything before the gate is cached, so only what comes after it runs. New seed & run picks a new seed on the nearest seeded node upstream (the video sampler's noise seed). Approval belongs to that exact clip, so a new take locks the gate again. Bypass the node to skip QA.",
            category=CATEGORY,
            inputs=[
                io.Video.Input("video", lazy=True, tooltip="The clip to check. Passed through once approved."),
                QAApproval.Input("approval", tooltip="Set by the buttons."),
            ],
            outputs=[io.Video.Output(display_name="video")],
            hidden=[io.Hidden.unique_id],
            has_intermediate_output=True,
        )

    @classmethod
    def check_lazy_status(cls, approval, video=None, **kwargs):
        return [] if video is not None else ["video"]

    @classmethod
    def fingerprint_inputs(cls, approval, **kwargs):
        return approval

    @classmethod
    def execute(cls, approval, video=None) -> io.NodeOutput:
        import hashlib
        import folder_paths
        from comfy_execution.graph_utils import ExecutionBlocker
        from . import streamvideo

        approval = QAGate._parse(approval)[0]             # a stray Load-image JSON from the image gate counts as unapproved
        width, height, fps, count = streamvideo.info(video)
        sound = streamvideo.audio(video)
        folder = os.path.join(folder_paths.get_temp_directory(), "photofinish_qa")
        os.makedirs(folder, exist_ok=True)
        part = os.path.join(folder, f"_writing_{os.getpid()}.mp4")
        # the key samples the first, middle and last frames: a new seed changes all three, a cached re-run none
        marks, picked, i = {0, count // 2, max(count - 1, 0)}, [], 0
        writer = streamvideo.Writer(part, width - width % 2, height - height % 2, fps, crf=20, preset="veryfast", audio=sound)
        try:
            for batch in streamvideo.frames(video, batch=16):
                for f in batch:
                    if i in marks:
                        picked.append(delivery.qa_key(f[None]))
                    i += 1
                writer.write(batch[:, :height - height % 2, :width - width % 2])
        finally:
            writer.close()
        h = hashlib.sha1("|".join(picked + [str(i), str(sound is not None)]).encode())
        key = h.hexdigest()[:16]
        name = f"{key}.mp4"
        os.replace(part, os.path.join(folder, name))
        state = "approved" if approval == key else "waiting"
        lines = [{"approved": "approved", "waiting": "waiting for approval: everything after this node is on hold"}[state],
                 f"{width} x {height}, {i} frames, {i / fps:.2f} s at {fps:g} fps, {'with' if sound is not None else 'no'} sound"]
        info = {"key": key, "video": {"filename": name, "subfolder": "photofinish_qa", "type": "temp"},
                "state": state, "report": lines, "faces": [], "text": "", "override": ""}
        _report(cls, lines)
        return io.NodeOutput(video if state == "approved" else ExecutionBlocker(None), ui={"qa": [info]})


class WebExport(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishWebExport",
            display_name="Web Export",
            search_aliases=["web", "export", "avif", "webp", "manifest", "publish", "delivery"],
            description="Writes web-ready files with fixed names, replaced on every run: before and after resized to the same pixel size so they crossfade exactly, the video as H.264 MP4 that starts playing while it downloads, a poster image from the video's first frame, and <name>.json listing it all.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("before", tooltip="The old photo, straightened and cropped."),
                io.Image.Input("after", tooltip="The finished photo."),
                io.String.Input("prefix", default="photo_finish/web/photo", tooltip="Folder and name inside the output folder; connect Output Names' web output."),
                io.Video.Input("video", optional=True, tooltip="The clip. Leave unconnected for photos only."),
                io.String.Input("caption", default="", multiline=True, tooltip="Optional text for the page, e.g. \"Maurice and Jeanne, Lyon, 1952\". Saved in the manifest."),
                io.Int.Input("long_side", default=2048, min=512, max=8192, step=64,
                             tooltip="Long side of before and after, in pixels. Never larger than the after image."),
                io.Combo.Input("image_format", options=["avif", "webp", "jpeg"], default="avif",
                               tooltip="avif is smallest and works in every current browser. webp or jpeg for older ones."),
                io.Int.Input("quality", default=80, min=30, max=100, advanced=True,
                             tooltip="Image quality. avif looks clean from about 70, webp and jpeg from about 85."),
                io.Int.Input("video_long_side", default=1920, min=0, max=8192, step=16,
                             tooltip="Long side of the web video in pixels; larger clips are scaled down. 1920 gives 1080 x 1920 for 9:16, which phones and laptops show sharp. 0 keeps the clip's size."),
                io.Int.Input("video_crf", default=24, min=12, max=35, advanced=True,
                             tooltip="H.264 quality: lower is better and bigger. 24 is about 5 MB for 8 s at H3's size and looks the same as the original; 20 doubles the size."),
            ],
            outputs=[io.String.Output(display_name="manifest")],
            hidden=[io.Hidden.unique_id],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, before, after, prefix, video=None, caption="", long_side=2048, image_format="avif",
                quality=80, video_long_side=1920, video_crf=24) -> io.NodeOutput:
        import folder_paths

        folder, stem = delivery.resolve(folder_paths.get_output_directory(), prefix)
        os.makedirs(folder, exist_ok=True)
        ext = {"avif": "avif", "webp": "webp", "jpeg": "jpg"}[image_format]
        bh, bw = before.shape[1:3]
        ah, aw = after.shape[1:3]
        w, h = delivery.fit(bw, bh, min(long_side, max(aw, ah)))  # the before's true proportions
        files = {}
        for name, img in (("before", before), ("after", after)):
            files[name] = f"{stem}_{name}.{ext}"
            delivery.save_still(delivery.to_pil(img).resize((w, h), Image.LANCZOS), os.path.join(folder, files[name]),
                                image_format, quality)
        manifest = {"id": stem, "caption": caption.strip(), "width": w, "height": h,
                    "before": files["before"], "after": files["after"], "video": None}
        lines = [f"{os.path.relpath(folder, folder_paths.get_output_directory())}/", f"before + after: {w} x {h} {image_format}"]
        if video is not None:
            from . import streamvideo

            vw, vh, fps, count = streamvideo.info(video)
            sound = streamvideo.audio(video)
            vfile, pfile = f"{stem}_video.mp4", f"{stem}_poster.{ext}"
            vpath = os.path.join(folder, vfile)
            if video_long_side and max(vw, vh) > video_long_side:
                # scale a few frames at a time, so a 2x master never sits in RAM whole
                tw, th = delivery.fit(vw, vh, video_long_side)
                writer = streamvideo.Writer(vpath, tw, th, fps, crf=video_crf, preset="medium", audio=sound)
                poster = None
                for batch in streamvideo.frames(video, batch=16):
                    small = comfy.utils.common_upscale(batch.movedim(-1, 1), tw, th, "area", "disabled").movedim(1, -1).clamp(0, 1)
                    if poster is None:
                        poster = small[:1].clone()
                    writer.write(small)
                writer.close()
                lines.append(f"video scaled from {vw} x {vh}")
                vw, vh, count = tw, th, writer.frames
            else:
                video.save_to(vpath, format="mp4", codec="h264", crf=float(video_crf), chroma_subsampling="420", bit_depth=8)
                poster = next(streamvideo.frames(video, batch=1))
            delivery.save_still(delivery.to_pil(poster), os.path.join(folder, pfile), image_format, quality)
            manifest["video"] = {"src": vfile, "poster": pfile, "width": vw, "height": vh,
                                 "duration": round(count / fps, 3), "fps": fps, "audio": sound is not None}
            mb = os.path.getsize(vpath) / 1e6
            lines.append(f"video: {vw} x {vh}, {manifest['video']['duration']:.2f} s, {mb:.1f} MB H.264")
        path = os.path.join(folder, f"{stem}.json")
        delivery.write_manifest(path, manifest)
        sizes = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder) if f.startswith(stem)) / 1e6
        lines.append(f"{len([f for f in os.listdir(folder) if f.startswith(stem)])} files, {sizes:.1f} MB in total")
        _report(cls, lines)
        return io.NodeOutput(path, ui={"text": ["\n".join(lines)]})


class RunIf(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        template = io.MatchType.Template("value")
        return io.Schema(
            node_id="PhotoFinishRunIf",
            display_name="Run If",
            search_aliases=["if", "enable", "toggle", "optional", "skip", "gate"],
            description="Passes value on when condition is on. When it's off, nothing upstream of value runs and every node that uses the output is skipped quietly, save nodes included. Use it to switch a whole branch, like the video upscale, on and off.",
            category=CATEGORY,
            inputs=[
                io.Boolean.Input("condition", default=True),
                io.MatchType.Input("value", template=template, lazy=True, optional=True),
            ],
            outputs=[io.MatchType.Output(template=template, display_name="value")],
        )

    @classmethod
    def check_lazy_status(cls, condition, value=None):
        return ["value"] if condition and value is None else []

    @classmethod
    def execute(cls, condition, value=None) -> io.NodeOutput:
        from comfy_execution.graph_utils import ExecutionBlocker
        return io.NodeOutput(value if condition else ExecutionBlocker(None))


NODES = [OutputNames, QAGate, QAVideoGate, WebExport, RunIf]
