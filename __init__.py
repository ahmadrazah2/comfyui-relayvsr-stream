"""Streaming RelayVSR video upscale for ComfyUI: read the video from disk, write every upscaled frame straight
into ffmpeg.

ComfyUI's stock RelayVSR chain passes the whole video between nodes (load -> VSR decode -> save), so every input
and output frame sits in RAM as float32: a 15 s 2560x1440 -> 2x upscale needs about 64 GB. These two nodes keep
the same model maths (RelayVSRConditioning + the RelayFlash decode loop of comfy/ldm/wan/model_vsr.py) but hold
only the keyframes and one window of frames at a time:

  RelayVSRStreamKeyframes(model, video from core Load Video) -> positive, latent, frames, path   (KSampler: 1 step, cfg 1)
  RelayVSRStreamSave(vae, samples, path, frame_count, ...)   -> mp4 with the source's sound, in the output folder
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid

import numpy as np
import torch
import torch.nn.functional as F

import comfy.ldm.wan.model_vsr as model_vsr
import comfy.model_management as mm
import comfy.utils
import folder_paths


def _ffmpeg() -> str:
    path = os.environ.get("VHS_FORCE_FFMPEG_PATH") or shutil.which("ffmpeg")
    if not path:
        from imageio_ffmpeg import get_ffmpeg_exe
        path = get_ffmpeg_exe()
    return path


def _video_file(path) -> str:
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ValueError("RelayVSR stream needs a video file on disk (connect ComfyUI's Load Video node)")
    return path


FIT_BOX = (3840, 2160)


def _fit(width: int, height: int, box: tuple[int, int]) -> tuple[int, int]:
    """Largest size with this shape inside the box (either orientation), even numbers."""
    long_box, short_box = max(box), min(box)
    box_w, box_h = (long_box, short_box) if width >= height else (short_box, long_box)
    if abs((width / height) / (box_w / box_h) - 1) < 0.01:   # 1920x1088 and the like: land on the exact box
        return box_w, box_h
    k = min(box_w / width, box_h / height)
    return int(width * k) // 2 * 2, int(height * k) // 2 * 2


def _probe(path: str) -> tuple[int, int, float]:
    """(width, height, fps) of the first video stream, from ffmpeg's own banner (no ffprobe in every runtime)."""
    out = subprocess.run([_ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    for line in out.splitlines():
        if "Video:" in line:
            size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line)
            fps = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
            if size:
                return int(size.group(1)), int(size.group(2)), float(fps.group(1)) if fps else 24.0
    raise ValueError(f"No video stream in {os.path.basename(path)}")


class _Frames:
    """The video's frames in order as float [0,1] tensors (H, W, 3), decoded by ffmpeg one at a time."""

    def __init__(self, path: str):
        self.width, self.height, self.fps = _probe(path)
        self.size = self.width * self.height * 3
        self.proc = subprocess.Popen([_ffmpeg(), "-v", "error", "-i", path, "-map", "0:v:0", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def __iter__(self):
        while True:
            raw = self.proc.stdout.read(self.size)
            if len(raw) < self.size:
                return
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
            yield torch.from_numpy(frame.copy()).float().div_(255.0)

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


class RelayVSRStreamKeyframes:
    """RelayVSRConditioning from a video file: reads the video once and keeps only the keyframes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
                             "video": ("VIDEO", {"tooltip": "from ComfyUI's Load Video node (only its file is read, frame by frame)"})}}

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", "STRING")
    RETURN_NAMES = ("positive", "latent", "frames", "path")
    FUNCTION = "run"
    CATEGORY = "video/upscale"

    def run(self, model, video):
        # reads the whole file: a trim set on the VIDEO is ignored (core Load Video never sets one)
        path = _video_file(video.get_stream_source())
        frames = _Frames(path)
        kept, count, last = {}, 0, None
        try:
            for i, frame in enumerate(frames):
                if i % model_vsr.RELAY_KEYFRAME_INTERVAL == 0:
                    kept[i] = frame
                last, count = frame, i + 1
        finally:
            frames.close()
        if count == 0:
            raise ValueError(f"Could not read any frame of {video}")
        kept[count - 1] = last
        keyframes = model_vsr.relay_keyframes(count)
        images = torch.stack([kept[i] for i in keyframes])
        diffusion_model = model.model.diffusion_model
        positive = [[diffusion_model.positive_conditioning.unsqueeze(0).clone(), {"lq_images": images}]]
        latent_size = model_vsr.relay_latent_size(frames.height, frames.width, diffusion_model.latent_stride)
        latent = torch.zeros([1, model.model.latent_format.latent_channels, len(keyframes), *latent_size],
                             device=mm.intermediate_device())
        return (positive, {"samples": latent}, count, path)


class RelayVSRStreamSave:
    """VSR Decode + save in one: each upscaled frame is resized (optional) and piped into ffmpeg right away."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "samples": ("LATENT",),
            "path": ("STRING", {"forceInput": True, "tooltip": "the keyframes node's path output"}),
            "frame_count": ("INT", {"forceInput": True, "tooltip": "the keyframes node's frames output"}),
            "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "size": (["fit 4K", "model size", "custom"], {"tooltip": "fit 4K: as large as fits in 3840x2160, same shape. model size: exactly 2x or 4x. custom: width x height below"}),
            "width": ("INT", {"default": 3840, "min": 16, "max": 16384, "tooltip": "used only with size = custom"}),
            "height": ("INT", {"default": 2160, "min": 16, "max": 16384}),
            "crf": ("INT", {"default": 17, "min": 0, "max": 51}),
            "filename_prefix": ("STRING", {"default": "upscale/relayvsr"}),
        }}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "video/upscale"

    def run(self, vae, samples, path, frame_count, detail, size, width, height, crf, filename_prefix):
        source = _video_file(path)
        decoder = vae.first_stage_model
        if not hasattr(decoder, "prepare_condition"):
            raise ValueError("This VAE is not a RelayVSR Flash decoder.")
        mm.load_models_gpu([vae.patcher])
        device = vae.device
        x = samples["samples"].to(device=device, dtype=vae.vae_dtype)
        b, _, n_key, lat_h, lat_w = x.shape

        frames = _Frames(source)
        native_w, native_h = frames.width * decoder.upscale_factor, frames.height * decoder.upscale_factor
        if size == "custom":
            out_w, out_h = width, height
        elif size == "fit 4K":
            out_w, out_h = _fit(native_w, native_h, FIT_BOX)
        else:
            out_w, out_h = native_w, native_h
        out_w, out_h = out_w // 2 * 2, out_h // 2 * 2   # yuv420p

        out_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        filename = f"{name}_{counter:05}_.mp4"
        final = os.path.join(out_dir, filename)
        partial = os.path.join(out_dir, f".{uuid.uuid4().hex}.partial.mp4")
        encoder = subprocess.Popen(
            [_ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}",
             "-r", f"{frames.fps}", "-i", "-", "-i", source, "-map", "0:v", "-map", "1:a?",
             "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", partial],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        keyframes = model_vsr.relay_keyframes(frame_count)
        if len(keyframes) != n_key:
            raise ValueError(f"The latent has {n_key} keyframes, a {frame_count}-frame video needs {len(keyframes)}.")
        written = 0
        try:
            reader = iter(frames)
            freqs = decoder.grid_rope(0, lat_h, lat_w, device)
            freqs_past = decoder.grid_rope(-1, lat_h, lat_w, device)
            depth = len(decoder.backbone.blocks)
            pbar = comfy.utils.ProgressBar(frame_count)
            window_frames = [next(reader)]          # frames first..last of the current window, float [0,1] (H, W, 3)
            with torch.inference_mode():
                start = decoder.prepare_condition(x[:, :, 0], freqs)
                # the same windows and order as RelayFlash.decode (comfy/ldm/wan/model_vsr.py)
                for window, (first, last) in enumerate(zip(keyframes, keyframes[1:] or keyframes)):
                    mm.throw_exception_if_processing_interrupted()
                    while len(window_frames) < last - first + 1:
                        window_frames.append(next(reader))
                    end = decoder.prepare_condition(x[:, :, min(window + 1, n_key - 1)], freqs)
                    condition = list(zip(start, end))
                    history = [None] * depth
                    lq = torch.stack(window_frames).to(device=device).movedim(-1, 1) * 2.0 - 1.0
                    lq = F.pad(lq, (0, lat_w * decoder.latent_stride - frames.width, 0, lat_h * decoder.latent_stride - frames.height), mode="replicate")
                    for i in range(len(window_frames)):
                        decoded, history = decoder.decode_frame(lq[i:i + 1].expand(b, -1, -1, -1), x.dtype, freqs, freqs_past, condition, history, detail)
                        if window == 0 or i > 0:   # the shared first frame was written by the window before
                            frame = decoded[:, :, :native_h, :native_w].add(1.0).div_(2.0).clamp_(0.0, 1.0).float()
                            if (out_w, out_h) != (native_w, native_h):
                                frame = F.interpolate(frame, size=(out_h, out_w), mode="bicubic", antialias=True, align_corners=False).clamp_(0.0, 1.0)
                            pixels = frame[0].mul(255.0).round_().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
                            encoder.stdin.write(pixels.tobytes())
                            written += 1
                            pbar.update(1)
                    start = end
                    window_frames = window_frames[-1:]   # this window's last frame opens the next one
            if written != frame_count:
                raise RuntimeError(f"Wrote {written} of {frame_count} frames")
            encoder.stdin.close()
            err = encoder.stderr.read().decode(errors="ignore")
            if encoder.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {err[-500:]}")
            os.replace(partial, final)
        except BaseException:
            if encoder.poll() is None:
                encoder.kill()
            encoder.wait()
            if os.path.exists(partial):
                os.remove(partial)
            raise
        finally:
            frames.close()
        # the shape core SaveVideo returns, so the node shows the finished video
        return {"ui": {"images": [{"filename": filename, "subfolder": subfolder, "type": "output"}], "animated": (True,)}}


NODE_CLASS_MAPPINGS = {
    "RelayVSRStreamKeyframes": RelayVSRStreamKeyframes,
    "RelayVSRStreamSave": RelayVSRStreamSave,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RelayVSRStreamKeyframes": "RelayVSR Keyframes (streaming)",
    "RelayVSRStreamSave": "RelayVSR Decode + Save (streaming)",
}
