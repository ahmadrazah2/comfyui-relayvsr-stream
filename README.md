# RelayVSR Stream for ComfyUI

Upscale a video 2x or 4x with RelayVSR **without keeping the video in RAM**.

ComfyUI's stock RelayVSR chain (load video → VSR conditioning → KSampler → VSR decode → save) passes every
frame between nodes as a float32 tensor, so the whole input and the whole upscaled output sit in RAM.
A 15 second 2560×1440 video upscaled 2x needs about **64 GB of RAM**.

These two nodes run the same model maths but read the input frame by frame from the file and pipe every
upscaled frame straight into ffmpeg. Only the keyframes and one window of frames are held at a time.

## Results

**"Neon in My Veins", 480p → 4K (4x)**: left the 480p input simply stretched, right RelayVSR 4x (zoomed in)

![Neon in My Veins, 480p to 4K, 4x](examples/neon_480p_to_4k_x4.gif)

Full 15 s split-screen video (left half input, right half upscaled, with sound): [neon_480p_to_4k_x4.mp4](examples/neon_480p_to_4k_x4.mp4)

**YUJA POP, 720p → 4K (4x)**: left the 720p input simply stretched, right RelayVSR 4x (zoomed in)

![YUJA POP, 720p to 4K, 4x](examples/yuja_720p_to_4k_x4.gif)

Full 15 s split-screen video (left half input, right half upscaled, with sound): [yuja_720p_to_4k_x4.mp4](examples/yuja_720p_to_4k_x4.mp4)

**1080p → 4K (2x)**: left the 1080p input simply stretched, right RelayVSR 2x (zoomed in)

![1080p to 4K, 2x](examples/ahmad_1080p_to_4k_x2.gif)

Full 5 s split-screen video (left half input, right half upscaled, with sound): [ahmad_1080p_to_4k_x2.mp4](examples/ahmad_1080p_to_4k_x2.mp4)

## Measured (RTX 4090 48 GB, Windows, ComfyUI 0.46)

| Input (15 s, 24 fps) | Scale | Output | Time | ComfyUI RAM peak |
|---|---|---|---|---|
| 864×480 | 4x | 3840×2132 | 44 s | 3.6 GB |
| 1920×1088 | 2x | 3840×2160 | 61 s | 5.2 GB |
| 2560×1440 | 2x | 3840×2160 | 101 s | 6.9 GB |

(ComfyUI itself idles at about 2.7 GB.)

## Nodes

**RelayVSR Keyframes (streaming)**: `model` + `video` (from core **Load Video**) →
`positive`, `latent`, `frames`, `path`. Reads the video once and keeps only the keyframes.

**RelayVSR Decode + Save (streaming)**: `vae` + `samples` (from the KSampler) + `path` + `frame_count`
→ an mp4 in the output folder, shown in the node.

- `size`: **fit 4K** (as large as fits in 3840×2160 with the same shape; a video within 1% of 16:9,
  such as 1920×1088, lands on exact 3840×2160), **model size** (exactly 2x or 4x), or **custom** (`width` × `height`)
- `detail`: the RelayVSR decode detail strength (1.0 = full)
- `crf`: x264 quality (17 = visually lossless for most videos)
- The source's sound is copied in (re-encoded to AAC).

Between the two nodes put a **KSampler with 1 step, cfg 1, euler, simple** (the RelayVSR setting).

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```
cd ComfyUI/custom_nodes
git clone https://github.com/ahmadrazah2/comfyui-relayvsr-stream
```

Needs a ComfyUI with the core RelayVSR support (`comfy/ldm/wan/model_vsr.py`; tested on 0.46) and ffmpeg
(found through `VHS_FORCE_FFMPEG_PATH`, then `PATH`, then the `imageio-ffmpeg` package).

## Models

The same RelayVSR files the stock RelayVSR workflow uses: a RelayVSR diffusion model (`models/diffusion_models`)
and the matching RelayFlash VAE (`models/vae`), both for the same factor. The examples use
`relayvsr_x2_lightx2v_int8_convrot` + `relayvsr_flash_vae_x2_fp32` (2x) and `relayvsr_x4_int8_convrot` +
`relayvsr_flash_vae_x4_fp32` (4x); rename them in the loaders if yours differ.

## Example workflows

`example_workflows/relayvsr_stream_2x.json` and `relayvsr_stream_4x.json`: drag one into ComfyUI and upload
your video in **Load Video**.

## Limits

- The input must be a file on disk (core **Load Video**). A trim set on the VIDEO is ignored.
- Output is H.264 (libx264) mp4 only.

## License

GPL-3.0, the same as ComfyUI.
