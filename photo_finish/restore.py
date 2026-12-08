import json

import torch

import comfy.model_management
import comfy.utils
from comfy_api.latest import io, ui

from . import caption, claude_llm, faceid, perspective, scene, transfer
from .common import CATEGORY, CornerPin, _report, _batch_prefix, _face_summary, _verdict


class PerspectiveCorrect(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishPerspectiveCorrect",
            display_name="Perspective Correct (Corner Pin)",
            search_aliases=["perspective", "corner pin", "keystone", "warp", "deskew", "rectify", "photo finish"],
            description="Straightens a photo shot at an angle. Drag the four handles onto the print's corners; the output is the print, flat and square-on, at full resolution. Auto aspect recovers the print's real proportions from the perspective and snaps to a standard print size when it's close. Connect it directly to a Load Image node so the editor can show the photo before you run.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                CornerPin.Input("corners", tooltip="Drag the handles onto the four corners of the print. Reset puts them back on the frame corners."),
                io.Combo.Input("aspect_ratio", options=list(perspective.ASPECTS), default="auto (recover from perspective)",
                               tooltip="auto (recover from perspective) solves for the print's true shape. A fixed size forces that ratio; orientation follows the corners."),
                io.Float.Input("margin", default=0.0, min=0.0, max=0.2, step=0.005, advanced=True,
                               tooltip="Extra border to keep outside the corners, as a fraction of each side. Useful when the next node crops precisely."),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, image, corners, aspect_ratio, margin=0.0) -> io.NodeOutput:
        pts = perspective.parse_corners(corners)
        device = comfy.model_management.get_torch_device()
        outs, lines = [], []
        for i, img in enumerate(image):
            out, info = perspective.warp(img.to(device, torch.float32), pts, aspect_ratio, margin)
            outs.append(out.to(comfy.model_management.intermediate_device(), image.dtype))
            w, h = info["size"]
            lines.append(f"{_batch_prefix(i, len(image))}{w}x{h}, aspect {max(info['ratio'], 1 / info['ratio']):.3f} "
                         f"({info['method']})")
        return io.NodeOutput(torch.stack(outs), _report(cls, lines))


class DescribeSceneColors(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishDescribeSceneColors",
            display_name="Describe Scene Colors",
            search_aliases=["scene colors", "describe image", "caption", "vision prompt", "auto prompt", "photo finish"],
            description="Asks a vision model for the natural colors of the photo's setting (\"blue sky, green lawn, clear water\") and never its people or subjects. A filter drops any phrase about people, animals, clothing, painted surfaces or vehicles, and a yes/no check confirms sky, clouds, water and snow before they're kept, since models add those by reflex. It also detects flat padded borders (from Pad Image, for outpainting), describes the photo without them, and adds an instruction to extend the scene into them. Outputs text to append to the prompt, or nothing.",
            category=CATEGORY,
            inputs=[
                io.Clip.Input("clip", tooltip="A vision-language model from Load CLIP, e.g. qwen3.5_9b_w4a8_gptq."),
                io.Image.Input("image", tooltip="The photo as it goes to the restore model (cropped)."),
                io.String.Input("prefix", default="Natural colors of the setting: ",
                                tooltip="Text before the color phrases in the output sentence."),
                io.Boolean.Input("verify", default=True, advanced=True,
                                 tooltip="Confirm sky, clouds, water and snow with a yes/no question before keeping them."),
                io.Float.Input("megapixels", default=0.5, min=0.1, max=2.0, step=0.05, advanced=True,
                               tooltip="Size the photo is shrunk to for the vision model. Colors of large areas don't need more."),
                io.Int.Input("max_phrases", default=6, min=1, max=12, advanced=True),
                io.String.Input("instructions", default=scene.INSTRUCTIONS, multiline=True, advanced=True,
                                tooltip="System prompt for the vision model."),
                io.Boolean.Input("detect_borders", default=True,
                                 tooltip="Find flat padded borders (Pad Image) and add an instruction to extend the scene into them."),
                io.String.Input("outpaint_instruction", default=scene.OUTPAINT, multiline=True, advanced=True,
                                tooltip="Added when padding is found. {color} becomes gray, black, white or solid-colored; {where} becomes 'around all four edges', 'along the top and bottom', and so on."),
            ],
            outputs=[io.String.Output(display_name="scene_prompt"), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, clip, image, prefix, verify=True, megapixels=0.5, max_phrases=6,
                instructions=scene.INSTRUCTIONS, detect_borders=True, outpaint_instruction=scene.OUTPAINT) -> io.NodeOutput:
        from comfy_extras.nodes_textgen import TextGenerateV2

        img = image[:1]
        pad = scene.detect_padding(img[0, ..., :3].float()) if detect_borders else None
        if pad:  # the vision model sees the photo, not the band
            img = scene.crop_padding(img[0], pad)[None]
        h, w = img.shape[1:3]
        scale = min(1.0, (megapixels * 1024 * 1024 / (h * w)) ** 0.5)
        if scale < 1:
            img = comfy.utils.common_upscale(img.movedim(-1, 1), max(28, round(w * scale)), max(28, round(h * scale)),
                                             "area", "disabled").movedim(1, -1)

        def ask(question, system="", max_length=96):
            out = TextGenerateV2.execute(clip=clip, prompt=question, max_length=max_length,
                                         sampling_mode={"sampling_mode": "off"}, images={"image1": img},
                                         thinking=False, use_default_template=True, mtp="auto", system_prompt=system)
            return out.result[0]

        raw = ask(scene.REQUEST, instructions)
        kept, dropped = scene.screen(scene.parse(raw), max_phrases)
        if verify:
            answers = {}
            confirmed = []
            for p in kept:
                checks = scene.needs_check(p)
                for c in checks:
                    if c not in answers:
                        answers[c] = scene.is_yes(ask(scene.VERIFY[c][1], max_length=4))
                failed = [c for c in checks if not answers[c]]
                if failed:
                    dropped.append((p, f"not confirmed: no {failed[0]} in the photo"))
                else:
                    confirmed.append(p)
            kept = confirmed

        text = scene.format_prompt(kept, prefix)
        lines = [f"model: {raw.strip() or '(empty)'}", f"kept: {', '.join(kept) or 'nothing'}"]
        lines += [f"dropped: {p} ({why})" for p, why in dropped]
        if pad:
            text = " ".join(t for t in (text, scene.outpaint_instruction(pad, outpaint_instruction)) if t)
            sides = ", ".join(f"{k} {v}px" for k, v in pad["sides"].items())
            lines.append(f"padding: {scene.color_name(pad['color'])}, {sides} (outpaint instruction added)")
        elif detect_borders:
            lines.append("padding: none found")
        return io.NodeOutput(text, _report(cls, lines))


def _provider_inputs():
    return [
        io.Combo.Input("provider", options=claude_llm.PROVIDERS, default=claude_llm.PROVIDERS[0],
                       tooltip="Who writes the prompt: the local vision model on the clip input, or Claude through the Anthropic API (needs an API key in ComfyUI/user/anthropic_api_key.txt, or the ANTHROPIC_API_KEY environment variable; billed to that key's account)."),
        io.Combo.Input("claude_model", options=claude_llm.MODELS, default=claude_llm.MODELS[0],
                       tooltip="Claude model, when provider is claude. USD per million tokens in / out: opus-5-5 4 / 20, sonnet-5-5 2 / 10, haiku-5-5 0.10 / 0.50, fable-5-2 8 / 40."),
        io.Combo.Input("claude_effort", options=claude_llm.EFFORTS, default="medium",
                       tooltip="How hard Claude thinks before answering. medium suits prompt writing; higher costs more and takes longer."),
        io.String.Input("claude_model_custom", default="", advanced=True,
                        tooltip="Any other Claude model ID; overrides claude_model when filled in."),
    ]


def _claude_session(provider, claude_model, claude_effort, claude_model_custom):
    if provider != "claude":
        return None
    return claude_llm.Session((claude_model_custom or "").strip() or claude_model, claude_effort)


def _need_clip(provider, clip):
    if provider == "claude":
        return []
    return ["clip"] if clip is None else []


class FiboEditPrompt(io.ComfyNode):
    MODES = ["auto", "portrait: describe people", "scene: people undescribed"]

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishFiboEditPrompt",
            display_name="Fibo Edit Prompt",
            search_aliases=["vgl", "structured caption", "fibo prompt", "edit prompt", "caption", "photo finish"],
            description="Writes the prompt in the format Fibo 2 was trained on for edits: a structured (VGL) caption of the finished photo plus a short edit instruction. A vision model writes the caption. Close portraits get full detail on clothing and gear; groups and distant people are only mentioned generically, since detailed descriptions of small figures invite invented people. Sky, clouds, water and snow are confirmed with a yes/no check before they're kept. Padded borders get an outpaint instruction. Connect the output to TextEncodeFibo2's prompt and leave its negative prompt empty.",
            category=CATEGORY,
            inputs=[
                io.Clip.Input("clip", optional=True, lazy=True,
                              tooltip="A vision-language model from Load CLIP, e.g. qwen3.5_9b_w4a8_gptq. Only loaded when provider is local."),
                io.Image.Input("image", tooltip="The photo as it goes to Fibo."),
                io.String.Input("known_facts", default="", multiline=True,
                                tooltip="Anything you know: colors, clothing, the setting. E.g. \"Brown eyes. Sheepskin flight jacket. Clear light blue sky.\" Overrides the vision model's guesses."),
                io.String.Input("instruction", default=caption.INSTRUCTION, multiline=True,
                                tooltip="The edit, as one imperative instruction. The caption describes the result; this says what to do."),
                io.Combo.Input("subject_detail", options=cls.MODES, default="auto",
                               tooltip="auto: portrait when the largest face spans at least 12% of the short side and at most 3 faces are visible."),
                io.Boolean.Input("verify", default=True, advanced=True,
                                 tooltip="Confirm sky, clouds, water and snow with a yes/no question before keeping them, unless known_facts mentions them."),
                io.Boolean.Input("detect_borders", default=True, advanced=True,
                                 tooltip="Find flat padded borders and add an instruction to extend the scene into them."),
                io.Float.Input("megapixels", default=0.6, min=0.1, max=4.0, step=0.05, advanced=True,
                               tooltip="Size the photo is shrunk to for the vision model (1 MP = 1024 x 1024). Qwen improves up to about 2 MP, at the cost of time and VRAM. Claude reads up to about 3.75 MP (2576 px on the long edge); larger values are capped there. Claude's yes/no sky and water checks always use 1 MP."),
                io.String.Input("portrait_instructions", default=caption.PORTRAIT, multiline=True, advanced=True),
                io.String.Input("scene_instructions", default=caption.SCENE, multiline=True, advanced=True),
            ] + _provider_inputs(),
            outputs=[io.String.Output(display_name="prompt"), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def check_lazy_status(cls, provider=claude_llm.PROVIDERS[0], clip=None, **kwargs):
        return _need_clip(provider, clip)

    @classmethod
    def execute(cls, image, known_facts, instruction, subject_detail, verify=True, detect_borders=True,
                megapixels=0.6, portrait_instructions=caption.PORTRAIT, scene_instructions=caption.SCENE, clip=None,
                provider=claude_llm.PROVIDERS[0], claude_model=claude_llm.MODELS[0], claude_effort="medium",
                claude_model_custom="") -> io.NodeOutput:
        import re
        from comfy_extras.nodes_textgen import TextGenerateV2

        bot = _claude_session(provider, claude_model, claude_effort, claude_model_custom)
        if bot is None and clip is None:
            raise ValueError("Fibo Edit Prompt: connect a vision model to clip, or set provider to claude.")

        device = comfy.model_management.get_torch_device()
        img = image[0, ..., :3].to(device, torch.float32)
        lines = []
        pad = scene.detect_padding(img) if detect_borders else None
        if pad:
            img = scene.crop_padding(img, pad)
            instruction = f"{instruction.strip()} {scene.outpaint_instruction(pad)}"
            lines.append(f"padding: {scene.color_name(pad['color'])} on {', '.join(pad['sides'])} (outpaint instruction added)")

        if subject_detail == "auto":
            portrait, n_faces, largest = faceid.portrait_check(img)
            lines.insert(0, f"mode: {'portrait' if portrait else 'scene'} ({n_faces} face{'s' if n_faces != 1 else ''}, "
                            f"largest {largest * 100:.0f}% of the short side)")
        else:
            portrait = subject_detail.startswith("portrait")
            n_faces = None
            lines.insert(0, f"mode: {'portrait' if portrait else 'scene'} (set by hand)")

        h, w = img.shape[:2]
        k = min(1.0, (megapixels * 1024 * 1024 / (h * w)) ** 0.5)
        small = img[None]
        if k < 1:
            small = comfy.utils.common_upscale(small.movedim(-1, 1), max(28, round(w * k)), max(28, round(h * k)),
                                               "area", "disabled").movedim(1, -1)
        small = small.to(comfy.model_management.intermediate_device())

        def ask(question, system="", max_length=1400, schema=None):
            if bot is not None:                           # yes/no checks run at low effort
                yes_no = max_length <= 16
                return bot.ask(system, question, img[None], schema, effort="low" if yes_no else None,
                               megapixels=min(megapixels, 1.0) if yes_no else megapixels)
            return TextGenerateV2.execute(clip=clip, prompt=question, max_length=max_length, sampling_mode={"sampling_mode": "off"},
                                          images={"image1": small}, thinking=False, use_default_template=True, mtp="auto",
                                          system_prompt=system).result[0]

        raw = ask(caption.user_message(known_facts), portrait_instructions if portrait else scene_instructions,
                  schema=claude_llm.FIBO_CAPTION)
        parsed = caption.parse(raw)
        if parsed is None:
            lines.append("the vision model's reply wasn't valid JSON: using a minimal caption")
            parsed = {"short_description": known_facts.strip() or "A natural full-color photograph."}
        cap = caption.sanitize(parsed, portrait, max_people=max(1, n_faces) if (portrait and n_faces) else None)

        if verify:
            text = json.dumps(cap).lower()
            known = known_facts.lower()
            for name, (pattern, question) in scene.VERIFY.items():
                if re.search(pattern, text) and not re.search(pattern, known):
                    if not scene.is_yes(ask(question, max_length=4)):
                        cap = caption.drop_mentions(cap, pattern)
                        lines.append(f"dropped mentions of {name}: not confirmed in the photo")
        people = sum(1 for o in cap.get("objects", []) if "clothing" in o or "pose" in o)
        lines.append(f"caption: {cap.get('short_description', '')}")
        lines.append(f"{len(cap.get('objects', []))} object{'s' if len(cap.get('objects', [])) != 1 else ''} described"
                     + (f", {people} of them people" if portrait else ", people left undescribed"))
        if bot is not None:
            lines.append(bot.summary())
        return io.NodeOutput(caption.build(cap, instruction.strip()), _report(cls, lines))


class ColorOnly(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishColorOnly",
            display_name="Color Only (Keep Original Detail)",
            search_aliases=["color transfer", "keep original", "detail transfer", "colorize only", "photo finish"],
            description="Builds the result from the original's fine detail at full resolution and the colorized image's color and broad light and shade. Faces keep the original's exact features, expressions and grain; the colorizer only decides colors and exposure. Small damage (dust, scratches) stays, so use it for photos in decent condition. Finds where the colorized frame sits in the original by itself, whether the image was stretched or center-cropped for the colorizer.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("original", tooltip="The photo as it went into the colorizer, before any downscaling (e.g. the cropped scan)."),
                io.Image.Input("colorized", tooltip="The colorizer's output (Fibo's VAE Decode)."),
                io.Float.Input("detail_size", default=1.0, min=0.1, max=5.0, step=0.05,
                               tooltip="Detail smaller than this (percent of the short side) comes from the original; broader light and shade from the colorized image. Larger keeps more of the original."),
                io.Float.Input("original_detail", default=1.0, min=0.0, max=1.0, step=0.05, advanced=True,
                               tooltip="1 = all fine detail from the original; 0 = all from the colorized image."),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, original, colorized, detail_size, original_detail=1.0) -> io.NodeOutput:
        device = comfy.model_management.get_torch_device()
        out, info = transfer.color_only(original[0, ..., :3].to(device, torch.float32),
                                        colorized[0, ..., :3].to(device, torch.float32), detail_size, original_detail)
        x, y, w, h = info["region"]
        lines = [f"{w}x{h} from the original at ({x}, {y}); colorized frame fit: {info['fit']} "
                 f"(match {info['match']:.2f}), shift {info['shift_px'][0]:+d},{info['shift_px'][1]:+d} px"]
        if info["padding"]:
            lines.append("padded band filled from the colorized image")
        if original.shape[0] > 1 or colorized.shape[0] > 1:
            lines.append("batch: only the first image was used")
        return io.NodeOutput(out[None].to(comfy.model_management.intermediate_device(), original.dtype), _report(cls, lines))


class FaceIdentityCheck(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishFaceIdentityCheck",
            display_name="Face Identity Check",
            search_aliases=["identity", "face check", "face similarity", "likeness", "drift", "photo finish"],
            description="Compares every face in the result with the same face in the original (FaceNet embeddings, both in grayscale so colorizing doesn't count) and flags faces that drifted toward someone else. Green = same person, yellow = check, red = likely changed. Faces smaller than min_face are counted but not judged; profiles and covered faces may not be found.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("original", tooltip="The photo before restoration (e.g. the cropped scan)."),
                io.Image.Input("result", tooltip="The finished image."),
                io.Int.Input("min_face", default=96, min=32, max=1024, advanced=True,
                             tooltip="Faces narrower than this (pixels in the original) are too small to judge reliably."),
                io.Float.Input("ok_above", default=0.80, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Similarity at or above this is the same person. Harmless changes (JPEG, blur, noise) score 0.82 to 1.0 on faces this size; different people scored at most 0.58 in testing."),
                io.Float.Input("check_above", default=0.65, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Between this and ok_above: worth a look. Below: likely changed."),
            ],
            outputs=[io.Image.Output(display_name="annotated"), io.Float.Output(display_name="lowest_similarity"),
                     io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, original, result, min_face=96, ok_above=0.80, check_above=0.65) -> io.NodeOutput:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        device = comfy.model_management.get_torch_device()
        faces, small = faceid.compare(original[0, ..., :3].to(device, torch.float32),
                                      result[0, ..., :3].to(device, torch.float32), min_face)
        res = result[0, ..., :3].clamp(0, 1).cpu().numpy()
        H, W = res.shape[:2]
        k = min(1.0, 1600 / max(H, W))
        im = Image.fromarray((res * 255).round().astype(np.uint8)).resize((max(1, round(W * k)), max(1, round(H * k))), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=max(14, round(im.width / 45)))
        for n, f in enumerate(faces, 1):
            s = f["similarity"]
            colr = _verdict(s, ok_above, check_above)[1] if s is not None else (230, 230, 230)
            box = [v * k for v in f["box"]]
            draw.rectangle(box, outline=colr, width=max(2, round(im.width / 400)))
            label = f"{n}: {s:.2f}" if s is not None else f"{n}: ?"
            draw.text((box[0], max(0, box[1] - font.size - 4)), label, fill=colr, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        lines, lowest = _face_summary(faces, small, min_face, ok_above, check_above)
        annotated = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255)[None]
        return io.NodeOutput(annotated, lowest, _report(cls, lines), ui=ui.PreviewImage(annotated, cls=cls))


NODES = [PerspectiveCorrect, DescribeSceneColors, FiboEditPrompt, ColorOnly, FaceIdentityCheck]
