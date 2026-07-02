# -*- coding: utf-8 -*-
"""
image_generator.py
Pick the best real product photo among candidates and produce an AI-enhanced
"clean studio product shot" using local Stable Diffusion img2img (no APIs).

Heavy libraries (torch, diffusers, transformers) are imported lazily inside the
functions/methods that need them, so photo scoring and downloading work without
the full install.
"""

import io
import os

import numpy as np
import requests
from PIL import Image

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# lazy CLIP state
_clip_state = {"model": None, "processor": None, "failed": False}


def download_image(url, timeout=20):
    """Fetch an image URL and return an RGB PIL.Image, or None on any failure."""
    if not url or not isinstance(url, str) or not url.startswith("http"):
        return None
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception:
        return None


def _resolution(img):
    w, h = img.size
    return float(w * h)


def _sharpness(img):
    """Variance of a 4-neighbour Laplacian (NumPy only) — higher = sharper."""
    gray = np.asarray(img.convert("L"), dtype=np.float64)
    lap = (
        -4.0 * gray
        + np.roll(gray, 1, axis=0)
        + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1)
        + np.roll(gray, -1, axis=1)
    )
    return float(lap.var())


def _normalize(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _clip_similarities(images, query):
    """CLIP image<->text similarity for each image; zeros if CLIP unavailable."""
    if _clip_state["failed"] or not query:
        return [0.0] * len(images)
    try:
        if _clip_state["model"] is None:
            from transformers import CLIPModel, CLIPProcessor

            name = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch32")
            _clip_state["model"] = CLIPModel.from_pretrained(name)
            _clip_state["processor"] = CLIPProcessor.from_pretrained(name)
        import torch

        proc = _clip_state["processor"]
        model = _clip_state["model"]
        inputs = proc(text=[query], images=list(images), return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(**inputs)
        return out.logits_per_image[:, 0].tolist()
    except Exception:
        _clip_state["failed"] = True
        return [0.0] * len(images)


def score_images(images, query=None, use_clip=True):
    """Return a score per image from resolution + sharpness (+ CLIP if enabled)."""
    if not images:
        return []
    res_n = _normalize([_resolution(im) for im in images])
    shp_n = _normalize([_sharpness(im) for im in images])
    if use_clip and query:
        clip_n = _normalize(_clip_similarities(images, query))
        score = 0.3 * res_n + 0.3 * shp_n + 0.4 * clip_n
    else:
        score = 0.5 * res_n + 0.5 * shp_n
    return score.tolist()


def choose_best_image(images, query=None, use_clip=True):
    """Pick the highest-scoring non-None image. Returns (index_in_filtered, image)."""
    imgs = [im for im in images if im is not None]
    if not imgs:
        return -1, None
    scores = score_images(imgs, query, use_clip=use_clip)
    best = int(np.argmax(scores))
    return best, imgs[best]


def _resize_long_side(img, target=640):
    """Resize so the long side ~= target, with both dims multiples of 8 (SD-friendly)."""
    w, h = img.size
    scale = target / float(max(w, h))
    nw = max(8, int(round(w * scale)))
    nh = max(8, int(round(h * scale)))
    nw -= nw % 8
    nh -= nh % 8
    return img.resize((max(8, nw), max(8, nh)), Image.LANCZOS)


class ProductImageEnhancer:
    """Loads Stable Diffusion 1.5 img2img once and turns a product photo into a
    clean studio product shot. All heavy imports happen inside load()."""

    def __init__(self, model_id=None):
        self.model_id = model_id or os.environ.get(
            "SD_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5"
        )
        self.pipe = None
        self.device = "cpu"

    def load(self):
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        kwargs = dict(torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
        try:
            # fp16 variant is ~half the download and fits 6 GB VRAM better
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.model_id, variant="fp16", **kwargs)
        except Exception:
            # fall back to the default (fp32) weights if no fp16 variant exists
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.model_id, **kwargs)
        self.pipe = self.pipe.to(self.device)
        self.pipe.enable_attention_slicing()
        return self

    def enhance(self, image, product_title, strength=0.45, guidance_scale=7.5, steps=30):
        if self.pipe is None:
            self.load()
        init = _resize_long_side(image.convert("RGB"), 640)
        title = (product_title or "product").strip()[:120]
        prompt = (
            f"professional studio product photograph of {title}, clean white "
            "background, soft professional lighting, high detail, sharp focus, "
            "commercial product shot"
        )
        negative = (
            "blurry, low quality, watermark, text, logo, deformed, "
            "cluttered background, people"
        )
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=init,
            strength=strength,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
        )
        return result.images[0]
