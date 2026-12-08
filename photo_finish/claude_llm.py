"""No key is stored in the workflow, so keys never end up in the metadata of saved images."""
import base64
import io
import json
import os

import numpy as np

PROVIDERS = ["local (Qwen via clip)", "claude"]
MODELS = [
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-opus-4-8",
]
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
PRICES = {  # USD per million tokens (in, out)
    "claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.1, 0.5),
    "claude-fable-5-2": (8, 40), "claude-opus-5": (5, 25), "claude-sonnet-5": (2, 10), "claude-opus-4-8": (5, 25),
}
# models that accept server-side refusal fallbacks in "default" mode
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}
# Claude 4.7 and later read images up to 2576 px on the long edge (older models 1568) and 4784 visual tokens, one
# per 28 x 28 px patch (about 3.75 MP)
LONG_SIDE = 2576
MAX_PATCHES = 4784


class ClaudeError(RuntimeError):
    pass


def _windows_key():
    """A program only sees the environment variables that existed when it started. Reading the saved value lets a key
    that was set later work without restarting ComfyUI.
    """
    import os
    if os.name != "nt":
        return None
    import winreg
    for root, path in ((winreg.HKEY_CURRENT_USER, "Environment"),
                       (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
        try:
            with winreg.OpenKey(root, path) as k:
                value, _ = winreg.QueryValueEx(k, "ANTHROPIC_API_KEY")
            if value and str(value).strip():
                return str(value).strip()
        except OSError:
            continue
    return None


KEY_FILE = "anthropic_api_key.txt"


def key_file_path():
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), KEY_FILE)


def _file_key():
    """The key in ComfyUI/user/anthropic_api_key.txt. Only ComfyUI reads it, unlike ANTHROPIC_API_KEY or an
    `ant auth login` sign-in, which every program using Anthropic's SDK picks up and bills to."""
    try:
        with open(key_file_path(), encoding="utf-8-sig") as f:
            key = f.read().strip()
    except OSError:
        return None
    return key or None


def client():
    """The key file, the environment, then Windows' saved settings; without any, the SDK falls back to `ant auth login`."""
    import anthropic
    key = _file_key()
    if key:
        return anthropic.Anthropic(api_key=key)
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        key = _windows_key()
        if key:
            return anthropic.Anthropic(api_key=key)
    return anthropic.Anthropic()


def fit(width, height, megapixels=None):
    """The size that Claude gets, at most `megapixels` (1 MP = 1024 x 1024), 2576 px on the long edge and 4784
    visual tokens. Larger images would only be shrunk again on Anthropic's side."""
    k = 1.0
    if megapixels:
        k = min(k, (megapixels * 1024 * 1024 / (width * height)) ** 0.5)
    k = min(k, LONG_SIDE / max(width, height))
    w, h = max(28, round(width * k)), max(28, round(height * k))
    while -(-w // 28) * -(-h // 28) > MAX_PATCHES:
        w, h = max(28, int(w * 0.99)), max(28, int(h * 0.99))
    return w, h


def image_block(image, megapixels=None):
    from PIL import Image

    arr = (image[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    im = Image.fromarray(arr)
    size = fit(im.width, im.height, megapixels)
    if size != im.size:
        im = im.resize(size, Image.LANCZOS)
    image_block.last = im.size
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}


def ask(system, user, image=None, model="claude-opus-5-5", effort="medium", schema=None, max_tokens=32000,
        megapixels=None):
    """One question to Claude; returns the reply text (JSON text when a schema is given)."""
    try:
        import anthropic
    except ImportError as e:
        raise ClaudeError("The anthropic package isn't installed in ComfyUI's Python: pip install anthropic") from e

    content = ([image_block(image, megapixels)] if image is not None else []) + [{"type": "text", "text": user}]
    output_config = {"effort": effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    request = dict(model=model, max_tokens=max_tokens, output_config=output_config,
                   messages=[{"role": "user", "content": content}])
    if system:
        request["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    if model in FALLBACK_MODELS:
        request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    else:
        request.update(betas=[])
    try:
        with client().beta.messages.stream(**request) as stream:
            msg = stream.get_final_message()
    except anthropic.AuthenticationError as e:
        raise ClaudeError(f"Claude rejected the API key. Check the key in {key_file_path()} (or ANTHROPIC_API_KEY, if "
                          "you use that); it may have been revoked or mistyped.") from e
    except anthropic.PermissionDeniedError as e:
        raise ClaudeError(f"Claude: this key can't use {model}: {e.message}") from e
    except anthropic.NotFoundError as e:
        raise ClaudeError(f"Claude: unknown model {model!r}: {e.message}") from e
    except anthropic.RateLimitError as e:
        raise ClaudeError(f"Claude rate limit reached; try again shortly: {e.message}") from e
    except anthropic.BadRequestError as e:
        raise ClaudeError(f"Claude rejected the request: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise ClaudeError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise ClaudeError("Couldn't reach the Claude API; check the internet connection.") from e
    except TypeError as e:  # the client can't be built without any credentials
        raise ClaudeError(f"No Claude credentials found. Paste an API key into {key_file_path()} (only ComfyUI reads "
                          "it), or set the ANTHROPIC_API_KEY environment variable, which other programs on this PC "
                          "may also use.") from e

    if msg.stop_reason == "refusal":
        why = getattr(getattr(msg, "stop_details", None), "explanation", None)
        raise ClaudeError(f"Claude declined this request{': ' + why if why else ''}. Switch the provider to local for this photo.")
    if msg.stop_reason == "max_tokens":
        raise ClaudeError(f"Claude ran out of room ({max_tokens} tokens); lower the effort and try again.")
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    if not text:
        raise ClaudeError("Claude returned an empty reply.")
    usage = getattr(msg, "usage", None)
    ask.last = {"model": getattr(msg, "model", model), "input": getattr(usage, "input_tokens", 0),
                "cached": getattr(usage, "cache_read_input_tokens", 0) or 0, "output": getattr(usage, "output_tokens", 0)}
    return text


ask.last = {}


class Session:

    def __init__(self, model, effort):
        self.model, self.effort = model, effort
        self.calls = self.tokens_in = self.tokens_out = 0
        self.image_size = None

    def ask(self, system, user, image=None, schema=None, effort=None, megapixels=None):
        text = ask(system, user, image, self.model, effort or self.effort, schema, megapixels=megapixels)
        if image is not None:
            self.image_size = image_block.last
        self.calls += 1
        self.tokens_in += ask.last.get("input", 0) + ask.last.get("cached", 0)
        self.tokens_out += ask.last.get("output", 0)
        return text

    def summary(self):
        price = PRICES.get(self.model)
        cost = f", about ${(self.tokens_in * price[0] + self.tokens_out * price[1]) / 1e6:.3f}" if price else ""
        seen = f", image sent at {self.image_size[0]} x {self.image_size[1]}" if self.image_size else ""
        return (f"Claude {self.model} ({self.effort} effort): {self.calls} call{'s' if self.calls != 1 else ''}, "
                f"{self.tokens_in} tokens in / {self.tokens_out} out{cost}{seen}")


def _strict(props, required=None):
    return {"type": "object", "properties": props, "required": list(required if required is not None else props),
            "additionalProperties": False}


S = {"type": "string"}
FIBO_CAPTION = _strict({
    "short_description": S,
    "objects": {"type": "array", "items": _strict(
        {k: S for k in ("description", "location", "relative_size", "shape_and_color", "texture", "appearance_details",
                        "relationship", "orientation", "pose", "expression", "clothing", "action", "gender",
                        "skin_tone_and_texture")},
        required=["description", "location", "shape_and_color", "texture"])},
    "background_setting": S,
    "lighting": _strict({"conditions": S, "direction": S, "shadows": S}),
    "aesthetics": _strict({"composition": S, "color_scheme": S, "mood_atmosphere": S}),
    "photographic_characteristics": _strict({"depth_of_field": S, "focus": S, "camera_angle": S, "lens_focal_length": S}),
    "context": S,
})


def parse(text):
    try:
        v = json.loads(text)
        return v if isinstance(v, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


image_block.last = None
