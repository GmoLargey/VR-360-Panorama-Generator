"""Free local 360 panorama generation on an NVIDIA GPU.

FLUX.1-dev (4-bit, fits 12 GB VRAM) + an equirectangular 360 LoRA, with tricks
to make the left/right edges wrap seamlessly, then Real-ESRGAN 4x upscaling.
Models live in ./models (delete that folder to reclaim the disk space).
"""
import os
import threading
from pathlib import Path

HERE = Path(__file__).parent
MODELS = HERE / "models"
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))

import torch
import torch.nn.functional as F
from PIL import Image

BASE = "diffusers/FLUX.1-dev-bnb-4bit"
LORA = ("MultiTrickFox/Flux-LoRA-Equirectangular-v3", "equirectangular_flux_lora_v3_000003072.safetensors")
TRIGGER = "equirectangular 360 degree panorama"
UPSCALER = MODELS / "RealESRGAN_x4plus.pth"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

progress = {"stage": "idle", "step": 0, "total": 0}
_lock = threading.Lock()
_pipe = None
_upscaler = None


def _wrap_conv_horizontally(module):
    """Make every padded Conv2d wrap around left/right (circular) while keeping
    normal zero padding top/bottom: the decoded image then has no edge seam."""
    for conv in module.modules():
        if isinstance(conv, torch.nn.Conv2d) and conv.padding != (0, 0) and conv.padding != "valid":
            ph, pw = conv.padding
            conv.padding = (0, 0)

            def fwd(x, conv=conv, ph=ph, pw=pw):
                x = F.pad(x, (pw, pw, 0, 0), mode="circular")
                x = F.pad(x, (0, 0, ph, ph))
                return conv._conv_forward(x, conv.weight, conv.bias)
            conv.forward = fwd


def _load():
    global _pipe
    if _pipe is None:
        from diffusers import FluxPipeline
        progress.update(stage="Loading FLUX model (first run takes a minute)…")
        pipe = FluxPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
        pipe.load_lora_weights(LORA[0], weight_name=LORA[1], adapter_name="pano")
        pipe.enable_model_cpu_offload()
        _wrap_conv_horizontally(pipe.vae.decoder)
        _pipe = pipe
    return _pipe


def _roll_callback(width, height, total):
    """Each step, rotate the panorama a quarter turn. A 360 image rotated is
    still a valid 360 image, so the model keeps 'repairing' the old edge until
    it's seamless."""
    gw = width // 16

    def cb(pipe, i, t, kw):
        progress.update(step=i + 1, total=total)
        lat = kw["latents"]  # (batch, tokens, 64), tokens laid out row-major on an (h/16, w/16) grid
        b, n, c = lat.shape
        lat = lat.view(b, n // gw, gw, c).roll(gw // 4, dims=2).reshape(b, n, c)
        return {"latents": lat}
    return cb


def _upscale(img, tile=384, pad=16):
    """Real-ESRGAN 4x, in tiles (to fit VRAM), wrapping horizontally for no seam."""
    global _upscaler
    if _upscaler is None:
        from spandrel import ModelLoader
        if not UPSCALER.exists():
            import urllib.request
            progress.update(stage="Downloading Real-ESRGAN model (64 MB, first run only)…")
            MODELS.mkdir(exist_ok=True)
            urllib.request.urlretrieve(UPSCALER_URL, UPSCALER)
        _upscaler = ModelLoader().load_from_file(str(UPSCALER)).model.eval().half()
    model = _upscaler.cuda()
    x = torch.from_numpy(__import__("numpy").asarray(img.convert("RGB"))).permute(2, 0, 1)[None].half().cuda() / 255
    _, _, H, W = x.shape
    x = F.pad(x, (pad, pad, 0, 0), mode="circular")
    x = F.pad(x, (0, 0, pad, pad), mode="replicate")
    out = torch.zeros(1, 3, H * 4, W * 4, dtype=torch.half, device="cuda")
    ys, xs = range(0, H, tile), range(0, W, tile)
    n, done = len(ys) * len(xs), 0
    with torch.inference_mode():
        for y in ys:
            for x0 in xs:
                th, tw = min(tile, H - y), min(tile, W - x0)
                patch = x[:, :, y:y + th + 2 * pad, x0:x0 + tw + 2 * pad]
                up = model(patch)[:, :, pad * 4:(pad + th) * 4, pad * 4:(pad + tw) * 4]
                out[:, :, y * 4:(y + th) * 4, x0 * 4:(x0 + tw) * 4] = up
                done += 1
                progress.update(stage="Upscaling 4×…", step=done, total=n)
    model.cpu()
    torch.cuda.empty_cache()
    arr = (out[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def generate(prompt, width=1408, height=704, steps=28, guidance=2.5, seed=None, upscale=True):
    """Returns a list of PIL images: [base] or [base, upscaled]."""
    with _lock:
        try:
            pipe = _load()
            if TRIGGER not in prompt.lower():
                prompt = f"{TRIGGER}, {prompt}"
            gen = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
            progress.update(stage="Generating…", step=0, total=steps)
            img = pipe(prompt, width=width, height=height, num_inference_steps=steps,
                       guidance_scale=guidance, generator=gen,
                       callback_on_step_end=_roll_callback(width, height, steps),
                       callback_on_step_end_tensor_inputs=["latents"]).images[0]
            torch.cuda.empty_cache()
            images = [img]
            if upscale:
                images.append(_upscale(img))
            return images
        finally:
            progress.update(stage="idle", step=0, total=0)
