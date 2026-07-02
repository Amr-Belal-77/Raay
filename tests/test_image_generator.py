import numpy as np
from PIL import Image
from image_generator import download_image, score_images, choose_best_image


def _solid(size, color=(128, 128, 128)):
    return Image.new("RGB", size, color)


def _noisy(size):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (size[1], size[0], 3)).astype("uint8")
    return Image.fromarray(arr, "RGB")


def test_score_images_empty():
    assert score_images([]) == []


def test_download_image_guards():
    assert download_image(None) is None
    assert download_image("") is None
    assert download_image("not-a-url") is None


def test_choose_best_prefers_sharper_and_larger():
    small_blurry = _solid((64, 64))
    large_sharp = _noisy((256, 256))
    idx, best = choose_best_image([small_blurry, large_sharp], use_clip=False)
    assert idx == 1
    assert best.size == (256, 256)


def test_choose_best_skips_none():
    img = _noisy((128, 128))
    idx, best = choose_best_image([None, img, None], use_clip=False)
    assert best is not None
    assert best.size == (128, 128)


def test_module_imports_without_heavy_libs():
    # importing image_generator must not require torch/diffusers/transformers
    import importlib
    mod = importlib.import_module("image_generator")
    assert hasattr(mod, "ProductImageEnhancer")
