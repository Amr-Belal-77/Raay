from PIL import Image
from poster_generator import generate_marketing_poster, poster_to_png_bytes, positive_percentage


def _product():
    return {
        "product_title": "Apple iPhone 16 (128 GB) - Pink with Face ID | 2 Years Warranty",
        "product_price": "59,386.00",
        "rating": 4.3,
        "positive_count": 8,
        "negative_count": 2,
        "total_reviews": 10,
        "overall_score": 0.8,
        "seller_name": "SAMSUNG.SHOP",
        "product_image": None,
    }


def test_positive_percentage():
    assert positive_percentage({"positive_count": 8, "total_reviews": 10}) == 80.0
    assert positive_percentage({"positive_count": 0, "total_reviews": 0}) == 0.0


def test_poster_with_provided_image_is_correct_size():
    img = Image.new("RGB", (500, 500), (10, 20, 30))
    poster = generate_marketing_poster(_product(), product_image=img, size=(1080, 1350))
    assert poster.size == (1080, 1350)
    assert poster.mode == "RGB"


def test_poster_without_image_still_renders():
    poster = generate_marketing_poster(_product(), product_image=None, size=(1080, 1350))
    assert poster.size == (1080, 1350)
    assert poster.mode == "RGB"


def test_poster_to_png_bytes():
    poster = generate_marketing_poster(_product(), product_image=Image.new("RGB", (400, 400)))
    data = poster_to_png_bytes(poster)
    assert isinstance(data, (bytes, bytearray))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
