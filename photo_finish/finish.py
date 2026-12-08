import torch

import comfy.model_management
from comfy_api.latest import io

from . import color, effects
from .common import CATEGORY, _run, _report, _batch_prefix


class SmartColorBalance(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishSmartColorBalance",
            display_name="Smart Color Balance",
            search_aliases=["white balance", "color cast", "auto color", "neutralize", "photo finish"],
            description="Removes a color cast. Reads the tint of the image's most neutral pixels and corrects it with white-balance gains in linear light. When even the most neutral pixels are clearly colored (a scene full of grass and sky), it lowers its confidence and corrects less.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("strength", default=0.7, min=0.0, max=1.0, step=0.05,
                               tooltip="How much of the measured cast to remove. 0 = off, 1 = fully neutral."),
                io.Float.Input("max_gain", default=1.25, min=1.0, max=2.0, step=0.05, advanced=True,
                               tooltip="Limit on any one channel's gain, so a misread cast can't swing colors far."),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, image, strength, max_gain) -> io.NodeOutput:
        out, infos = _run(image, lambda im: color.color_balance(im, strength, max_gain))
        lines = [f"{_batch_prefix(i, len(infos))}cast a/b {r['cast_before'][0]:+.3f} {r['cast_before'][1]:+.3f} -> "
                 f"{r['cast_after'][0]:+.3f} {r['cast_after'][1]:+.3f}\n"
                 f"confidence {r['confidence']:.2f}, RGB gains {r['gains'][0]:.3f} {r['gains'][1]:.3f} {r['gains'][2]:.3f}"
                 for i, r in enumerate(infos)]
        return io.NodeOutput(out, _report(cls, lines))


class SmartTone(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishSmartTone",
            display_name="Smart Tone",
            search_aliases=["levels", "auto levels", "black point", "white point", "contrast", "photo finish"],
            description="Moves the image's black and white points (0.5th and 99.5th percentile of OKLab lightness) toward targets, with smooth roll-off at both ends instead of clipping. Hue and chroma are kept.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("strength", default=0.6, min=0.0, max=1.0, step=0.05,
                               tooltip="How far to move the black and white points toward the targets."),
                io.Float.Input("black_point", default=0.06, min=0.0, max=0.3, step=0.01,
                               tooltip="Target OKLab lightness for the darkest 0.5% of the image. 0 = pure black; 0.06 is a deep black that keeps shadow detail."),
                io.Float.Input("white_point", default=0.95, min=0.7, max=1.0, step=0.01,
                               tooltip="Target OKLab lightness for the brightest 0.5%. 1.0 = pure white; 0.95 keeps highlight texture."),
                io.Float.Input("max_stretch", default=1.4, min=1.0, max=3.0, step=0.05, advanced=True,
                               tooltip="Limit on how much contrast can be added, so a foggy photo isn't stretched into noise."),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, image, strength, black_point, white_point, max_stretch) -> io.NodeOutput:
        out, infos = _run(image, lambda im: color.tone(im, strength, black_point, white_point, max_stretch))
        lines = [f"{_batch_prefix(i, len(infos))}black {r['black_before']:.3f} -> {r['black_after']:.3f}, "
                 f"white {r['white_before']:.3f} -> {r['white_after']:.3f}\ncontrast x{r['contrast_scale']:.2f}"
                 for i, r in enumerate(infos)]
        return io.NodeOutput(out, _report(cls, lines))


class SmartSaturation(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishSmartSaturation",
            display_name="Smart Saturation",
            search_aliases=["auto saturation", "vibrance", "desaturate", "colorfulness", "chroma", "photo finish"],
            description="Moves the image's colorfulness (90th-percentile OKLab chroma) toward a target, so vivid and dull photos end up alike. Works like vibrance: cuts hit vivid colors hardest, boosts lift muted colors most and hold back skin. Near-monochrome images are left alone. Connect a reference image to match its colorfulness instead of the target.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("target", default=0.12, min=0.02, max=0.3, step=0.005,
                               tooltip="Target colorfulness (90th-percentile OKLab chroma). About 0.08 = muted, 0.12 = natural color print, 0.16 = vivid. Ignored when a reference is connected."),
                io.Float.Input("strength", default=0.85, min=0.0, max=1.0, step=0.05,
                               tooltip="How far toward the target to go. 1 = all the way."),
                io.Image.Input("reference", optional=True,
                               tooltip="Optional: a finished photo whose colorfulness to match, for a consistent album."),
                io.Float.Input("max_boost", default=1.25, min=1.0, max=2.0, step=0.05, advanced=True,
                               tooltip="Limit on boosting. Kept low on purpose: boosting a dull colorization mostly amplifies the model's guesses."),
                io.Float.Input("max_cut", default=0.5, min=0.1, max=1.0, step=0.05, advanced=True,
                               tooltip="Lowest allowed chroma gain (0.5 = at most halve the colorfulness)."),
                io.Float.Input("vibrance", default=0.5, min=0.0, max=1.0, step=0.05, advanced=True,
                               tooltip="0 = uniform saturation change. Higher = the change concentrates on vivid colors (cuts) or muted colors (boosts)."),
                io.Float.Input("skin_protect", default=0.6, min=0.0, max=1.0, step=0.05, advanced=True,
                               tooltip="When boosting, how much to hold back skin tones."),
                io.Float.Input("mono_threshold", default=0.035, min=0.0, max=0.1, step=0.005, advanced=True,
                               tooltip="Images less colorful than this are treated as black-and-white and left alone."),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, image, target, strength, reference=None, max_boost=1.25, max_cut=0.5, vibrance=0.5,
                skin_protect=0.6, mono_threshold=0.035) -> io.NodeOutput:
        header = []
        if reference is not None:
            ref = reference[0, ..., :3].to(comfy.model_management.get_torch_device(), torch.float32)
            target = color.colorfulness(color.srgb_to_oklab(color.stats_sample(ref)))
            header = [f"target from reference: {target:.3f}"]
        out, infos = _run(image, lambda im: color.saturation(im, target, strength, max_cut, max_boost, vibrance,
                                                             skin_protect, mono_threshold))
        lines = header + [
            f"{_batch_prefix(i, len(infos))}colorfulness {r['c90_before']:.3f} -> {r['c90_after']:.3f}"
            + (f" (left alone: {r['skipped']})" if r.get("skipped") else f", gain x{r['gain']:.2f}")
            for i, r in enumerate(infos)]
        return io.NodeOutput(out, _report(cls, lines))


class SmartHalation(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishSmartHalation",
            display_name="Smart Halation",
            search_aliases=["halation", "film glow", "red glow", "highlight glow", "photo finish"],
            description="Film halation: a red-orange glow that spills from bright highlights into the darker areas around them. Light sources are the image's own brightest pixels, the radius is a share of the frame, and only glow past a highlight's edge is added, so a large blown-out sky doesn't turn orange. A photo with no bright highlights gets no glow.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("strength", default=0.35, min=0.0, max=2.0, step=0.05,
                               tooltip="Glow intensity. 0 = off."),
                io.Float.Input("radius", default=0.8, min=0.1, max=5.0, step=0.1,
                               tooltip="Glow spread as a percent of the image's short side (resolution-independent). 0.8 is typical for 35mm."),
                io.Float.Input("threshold", default=0.97, min=0.8, max=0.999, step=0.005, advanced=True,
                               tooltip="Luminance percentile above which pixels emit glow. Higher = only the very brightest highlights."),
                io.Float.Input("floor", default=0.45, min=0.1, max=0.95, step=0.05, advanced=True,
                               tooltip="Absolute minimum brightness (linear) for a glow source, so dim photos don't glow."),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, image, strength, radius, threshold, floor) -> io.NodeOutput:
        out, infos = _run(image, lambda im: effects.halation(im, strength, radius, threshold, floor))
        lines = [f"{_batch_prefix(i, len(infos))}sources {r['coverage'] * 100:.1f}% of frame (luminance > {r['threshold']:.2f}), "
                 f"radius {r['radius_px']:.0f}px, peak glow {r['peak_glow']:.3f}"
                 for i, r in enumerate(infos)]
        return io.NodeOutput(out, _report(cls, lines))


class SmartGrain(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PhotoFinishSmartGrain",
            display_name="Smart Grain",
            search_aliases=["film grain", "grain", "noise", "film look", "photo finish"],
            description="Film grain sized in millimeters on the chosen film format, so it looks the same at any output resolution, and strongest in the midtones like real film. It measures the fine texture already in the image's flattest areas and adds only the difference. Put it last, after any resizing.",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("film_format", options=list(effects.FORMATS), default="35mm",
                               tooltip="Larger formats have finer grain relative to the frame."),
                io.Combo.Input("iso", options=list(effects.ISOS), default="200",
                               tooltip="Film speed: higher = stronger, larger grain."),
                io.Float.Input("amount", default=1.0, min=0.0, max=3.0, step=0.05,
                               tooltip="Multiplier on the ISO's grain strength. 0 = off."),
                io.Float.Input("color_amount", default=0.08, min=0.0, max=1.0, step=0.01,
                               tooltip="Color (dye cloud) grain relative to the monochrome grain. Keep low; high values look like digital noise."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFF, control_after_generate=True),
                io.Boolean.Input("account_for_existing", default=True, advanced=True,
                                 tooltip="Measure the noise already in the image and add only what's missing."),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, image, film_format, iso, amount, color_amount, seed, account_for_existing) -> io.NodeOutput:
        outs, lines = [], []
        n = image.shape[0]
        for i in range(n):
            out, (r,) = _run(image[i:i + 1], lambda im: effects.grain(im, film_format, iso, amount, color_amount,
                                                                        seed + i, account_for_existing))
            outs.append(out)
            note = (f", existing noise {r['existing_noise']:.4f} vs target {r['target_noise']:.4f}: adding {r['applied'] * 100:.0f}%"
                    if account_for_existing else "")
            lines.append(f"{_batch_prefix(i, n)}grain {r['grain_px']:.2f}px{note}")
        return io.NodeOutput(torch.cat(outs), _report(cls, lines))


NODES = [SmartColorBalance, SmartTone, SmartSaturation, SmartHalation, SmartGrain]
