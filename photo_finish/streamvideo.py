"""Write and read video a few frames at a time, so long or large clips never sit in RAM whole.

Frames are encoded the way ComfyUI's own Save Video encodes them (H.264 yuv420p, BT.709 tags,
AAC sound), so the files behave the same downstream.
"""
import math
from fractions import Fraction

import av
import numpy as np
import torch

from comfy_api.latest._input_impl import video_types as vt


class Writer:
    """MP4 writer: write(frames) takes float [T, H, W, 3] in 0..1; close() adds the sound and finishes."""

    def __init__(self, path, width, height, fps, crf=16, preset="medium", audio=None):
        self.out = av.open(path, mode="w", format="mp4", options={"movflags": "use_metadata_tags+faststart"})
        self.rate = Fraction(round(float(fps) * 1000), 1000)
        self.video = self.out.add_stream("libx264", rate=self.rate)
        self.video.width, self.video.height = width, height
        self.video.pix_fmt = "yuv420p"
        self.video.options = vt.video_encoder_options(vt.VideoCodec.H264, crf, preset, "yuv420p")
        vt.set_video_color_properties(self.video.codec_context, "sRGB")
        self.audio, self.audio_stream, self.frames = audio, None, 0
        if audio is not None and audio.get("waveform") is not None:
            layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(audio["waveform"].shape[1], "stereo")
            self.layout = layout
            self.audio_stream = self.out.add_stream("aac", rate=int(audio["sample_rate"]), layout=layout)

    def write(self, frames):
        for f in frames:
            img = (f[..., :3] * 255).clamp(0, 255).byte().cpu().numpy()
            frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p", dst_colorspace=vt.BT709_NCL)
            vt.set_video_color_properties(frame, "sRGB")
            self.out.mux(self.video.encode(frame))
            self.frames += 1

    def close(self):
        self.out.mux(self.video.encode(None))
        if self.audio_stream is not None:
            sr = int(self.audio["sample_rate"])
            wave = self.audio["waveform"][0, :, :math.ceil(sr / self.rate * self.frames)]
            frame = av.AudioFrame.from_ndarray(wave.float().cpu().contiguous().numpy(), format="fltp", layout=self.layout)
            frame.sample_rate, frame.pts = sr, 0
            self.out.mux(self.audio_stream.encode(frame))
            self.out.mux(self.audio_stream.encode(None))
        self.out.close()


def _source(video):
    """The file behind a VIDEO when there is one (decoded lazily), else None."""
    get = getattr(video, "get_stream_source", None)
    if get is None:
        return None
    try:                                                  # ComfyUI decodes a trimmed or cropped video itself, which applies both
        start, duration = video.get_active_trim_window()
        if start or duration or video.get_active_crop_rect() is not None:
            return None
    except AttributeError:
        pass
    try:
        src = get()
    except Exception:
        return None
    if hasattr(src, "seek"):
        src.seek(0)
    return src


def info(video):
    """(width, height, fps, frame count) without decoding every frame."""
    src = _source(video)
    if src is None:
        c = video.get_components()
        return c.images.shape[2], c.images.shape[1], float(c.frame_rate), c.images.shape[0]
    with av.open(src) as container:
        s = container.streams.video[0]
        n = s.frames or sum(1 for _ in container.decode(video=0))
        return s.codec_context.width, s.codec_context.height, float(s.average_rate or s.guessed_rate), n


def frames(video, batch=8):
    src = _source(video)
    if src is None:
        imgs = video.get_components().images
        for i in range(0, imgs.shape[0], batch):
            yield imgs[i:i + batch, ..., :3]
        return
    with av.open(src) as container:
        buf = []
        for f in container.decode(video=0):
            buf.append(torch.from_numpy(f.to_ndarray(format="rgb24")))
            if len(buf) == batch:
                yield torch.stack(buf).float() / 255
                buf = []
        if buf:
            yield torch.stack(buf).float() / 255


def audio(video):
    """{'waveform': [1, C, L], 'sample_rate'} or None."""
    src = _source(video)
    if src is None:
        return video.get_components().audio
    with av.open(src) as container:
        if not container.streams.audio:
            return None
        s = container.streams.audio[0]
        chunks, sr = [], s.codec_context.sample_rate
        for f in container.decode(audio=0):
            a = f.to_ndarray()
            if f.format.is_packed:
                a = a.reshape(-1, len(f.layout.channels)).T
            chunks.append(a.astype(np.float32))
        if not chunks:
            return None
        return {"waveform": torch.from_numpy(np.concatenate(chunks, axis=1))[None], "sample_rate": sr}
