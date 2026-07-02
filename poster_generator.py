"""
poster_generator.py
===================
Pillow-based AI-assisted marketing poster generator.

Composites scraped product data + sentiment into a premium 1080×1350 marketing image.
No GPU, no external API, no heavy models — only Pillow + requests.
"""

import io
import os

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Font loading
# ---------------------------------------------------------------------------

_FONT_CACHE: dict = {}

_BOLD_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
]
_REGULAR_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load a scalable TTF font, falling back gracefully to PIL default."""
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    paths = _BOLD_FONT_PATHS if bold else _REGULAR_FONT_PATHS

    # Try matplotlib bundled fonts as fallback
    try:
        import matplotlib  # noqa: F401

        base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
        if bold:
            paths = paths + [os.path.join(base, "DejaVuSans-Bold.ttf")]
        else:
            paths = paths + [os.path.join(base, "DejaVuSans.ttf")]
    except Exception:
        pass

    font = None
    for path in paths:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                continue

    if font is None:
        font = ImageFont.load_default()

    _FONT_CACHE[key] = font
    return font


# ---------------------------------------------------------------------------
# Arabic text shaping helper
# ---------------------------------------------------------------------------

def _shape_text(s: str) -> str:
    """Reshape Arabic/RTL text if arabic_reshaper and python-bidi are available."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(s))
    except Exception:
        return s


# ---------------------------------------------------------------------------
# Core helper: positive_percentage
# ---------------------------------------------------------------------------

def positive_percentage(product: dict) -> float:
    """Return positive_count / total_reviews * 100, rounded to 1 decimal.

    Returns 0.0 if total_reviews is 0, missing, or None.
    """
    try:
        total = int(product.get("total_reviews") or 0)
        if total == 0:
            return 0.0
        positive = int(product.get("positive_count") or 0)
        return round(positive / total * 100, 1)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def _round_corners(img: Image.Image, radius: int) -> Image.Image:
    """Return a copy of img (RGBA) with rounded corners applied via alpha mask."""
    img = img.convert("RGBA")
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([(0, 0), (img.width - 1, img.height - 1)], radius=radius, fill=255)
    img.putalpha(mask)
    return img


def _make_shadow(size: tuple, radius: int = 20, color: tuple = (0, 0, 0, 80)) -> Image.Image:
    """Create a soft drop-shadow image (RGBA) slightly larger than size."""
    offset = radius
    shadow_size = (size[0] + offset * 2, size[1] + offset * 2)
    shadow = Image.new("RGBA", shadow_size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow)
    draw.rounded_rectangle(
        [(offset, offset), (size[0] + offset - 1, size[1] + offset - 1)],
        radius=radius,
        fill=color,
    )
    return shadow.filter(ImageFilter.GaussianBlur(radius // 2))


def _gradient_background(size: tuple, top_color: tuple, bottom_color: tuple) -> Image.Image:
    """Create a vertical linear gradient background."""
    w, h = size
    img = Image.new("RGB", size)
    pixels = img.load()
    for y in range(h):
        t = y / (h - 1)
        r = int(top_color[0] * (1 - t) + bottom_color[0] * t)
        g = int(top_color[1] * (1 - t) + bottom_color[1] * t)
        b = int(top_color[2] * (1 - t) + bottom_color[2] * t)
        for x in range(w):
            pixels[x, y] = (r, g, b)
    return img


def _fetch_image(url: str) -> Image.Image | None:
    """Download an image from a URL.  Returns None on any failure."""
    try:
        resp = requests.get(
            url,
            timeout=15,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                )
            },
        )
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception:
        return None


def _placeholder_image(size: tuple) -> Image.Image:
    """Neutral placeholder when no product image is available."""
    img = Image.new("RGB", size, (220, 220, 228))
    draw = ImageDraw.Draw(img)
    # Draw a simple camera/image icon outline
    cx, cy = size[0] // 2, size[1] // 2
    icon_w, icon_h = size[0] // 3, size[1] // 4
    draw.rounded_rectangle(
        [(cx - icon_w, cy - icon_h), (cx + icon_w, cy + icon_h)],
        radius=12,
        outline=(180, 180, 188),
        width=3,
    )
    draw.ellipse(
        [(cx - icon_w // 3, cy - icon_h // 3), (cx + icon_w // 3, cy + icon_h // 3)],
        outline=(180, 180, 188),
        width=3,
    )
    font = _load_font(max(14, size[1] // 12))
    label = "No image"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(
        (cx - tw // 2, cy + icon_h + 8),
        label,
        font=font,
        fill=(160, 160, 168),
    )
    return img


def _fit_image(img: Image.Image, box: tuple) -> Image.Image:
    """Fit img into box (w, h) preserving aspect ratio (letterbox)."""
    bw, bh = box
    iw, ih = img.size
    scale = min(bw / iw, bh / ih)
    new_w = int(iw * scale)
    new_h = int(ih * scale)
    return img.resize((new_w, new_h), Image.LANCZOS)


def _text_wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    """Word-wrap text to fit within max_width pixels. Returns list of lines."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        test = (current + " " + word).strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _draw_text_centered(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont,
                         y: int, canvas_width: int, color: tuple) -> int:
    """Draw centered text, return the bottom y coordinate."""
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = (canvas_width - tw) // 2
    draw.text((x, y), text, font=font, fill=color)
    return y + (bbox[3] - bbox[1])


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def generate_marketing_poster(
    product: dict,
    product_image: Image.Image | None = None,
    size: tuple = (1080, 1350),
) -> Image.Image:
    """Composite a premium marketing poster from product data.

    Parameters
    ----------
    product:
        Dict with keys such as product_title, product_price, rating,
        positive_count, total_reviews, seller_name, product_image (URL/None).
        Any key may be missing, None, or "N/A".
    product_image:
        Optional PIL.Image to use directly (overrides product["product_image"]).
    size:
        Output image dimensions (width, height). Defaults to (1080, 1350).

    Returns
    -------
    PIL.Image in RGB mode of exactly `size`.
    """
    W, H = size

    # ------------------------------------------------------------------ #
    # 1. Background gradient  #667eea → #764ba2
    # ------------------------------------------------------------------ #
    canvas = _gradient_background(size, (102, 126, 234), (118, 75, 162))

    # ------------------------------------------------------------------ #
    # 2. White card panel with rounded corners and drop shadow
    # ------------------------------------------------------------------ #
    card_margin_x = int(W * 0.06)
    card_margin_top = int(H * 0.04)
    card_margin_bottom = int(H * 0.04)
    card_w = W - 2 * card_margin_x
    card_h = H - card_margin_top - card_margin_bottom
    card_radius = 32

    # Drop shadow
    shadow_offset = 12
    shadow_blur = 18
    shadow_img = Image.new("RGBA", (card_w + shadow_offset * 2, card_h + shadow_offset * 2), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_img)
    shadow_draw.rounded_rectangle(
        [(shadow_offset, shadow_offset),
         (card_w + shadow_offset - 1, card_h + shadow_offset - 1)],
        radius=card_radius,
        fill=(0, 0, 0, 70),
    )
    shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(shadow_blur))
    canvas_rgba = canvas.convert("RGBA")
    canvas_rgba.paste(
        shadow_img,
        (card_margin_x - shadow_offset, card_margin_top - shadow_offset + shadow_offset),
        shadow_img,
    )
    canvas = canvas_rgba.convert("RGB")

    # White card
    card = Image.new("RGBA", (card_w, card_h), (255, 255, 255, 255))
    card_mask = Image.new("L", (card_w, card_h), 0)
    ImageDraw.Draw(card_mask).rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)], radius=card_radius, fill=255
    )
    canvas_rgba = canvas.convert("RGBA")
    canvas_rgba.paste(card, (card_margin_x, card_margin_top), card_mask)
    canvas = canvas_rgba.convert("RGB")

    # Working draw surface
    draw = ImageDraw.Draw(canvas)

    # Coordinate helpers relative to card
    cx = card_margin_x  # card left x
    cy = card_margin_top  # card top y

    inner_pad = int(card_w * 0.06)

    # ------------------------------------------------------------------ #
    # 3. "TOP PICK" ribbon in top-right corner of card
    # ------------------------------------------------------------------ #
    ribbon_font = _load_font(max(16, int(W * 0.018)), bold=True)
    ribbon_text = "★ TOP PICK"
    ribbon_bbox = draw.textbbox((0, 0), ribbon_text, font=ribbon_font)
    ribbon_w = ribbon_bbox[2] - ribbon_bbox[0] + 32
    ribbon_h = ribbon_bbox[3] - ribbon_bbox[1] + 16
    ribbon_x = cx + card_w - ribbon_w - inner_pad // 2
    ribbon_y = cy + inner_pad // 2
    # Gold badge background
    draw.rounded_rectangle(
        [(ribbon_x, ribbon_y), (ribbon_x + ribbon_w, ribbon_y + ribbon_h)],
        radius=ribbon_h // 2,
        fill=(255, 193, 7),
    )
    draw.text(
        (ribbon_x + 16, ribbon_y + 8),
        ribbon_text,
        font=ribbon_font,
        fill=(60, 40, 0),
    )

    # ------------------------------------------------------------------ #
    # 4. Product image area
    # ------------------------------------------------------------------ #
    img_area_x = cx + inner_pad
    img_area_y = cy + inner_pad
    img_area_w = card_w - 2 * inner_pad
    img_area_h = int(card_h * 0.52)   # enlarged: was 0.40
    img_radius = 18

    # Resolve product image
    pil_img: Image.Image | None = None
    if product_image is not None and isinstance(product_image, Image.Image):
        pil_img = product_image.convert("RGB")
    else:
        url = product.get("product_image")
        if url and isinstance(url, str) and url.lower().startswith("http"):
            pil_img = _fetch_image(url)

    if pil_img is None:
        pil_img = _placeholder_image((img_area_w, img_area_h))
    else:
        pil_img = _fit_image(pil_img, (img_area_w, img_area_h))

    # Center fit image within img_area
    fit_x = img_area_x + (img_area_w - pil_img.width) // 2
    fit_y = img_area_y + (img_area_h - pil_img.height) // 2

    # Apply rounded corners to product image
    rounded_img = _round_corners(pil_img, img_radius)

    # Subtle image shadow
    img_shadow = Image.new("RGBA", (pil_img.width + 20, pil_img.height + 20), (0, 0, 0, 0))
    ImageDraw.Draw(img_shadow).rounded_rectangle(
        [(10, 10), (pil_img.width + 9, pil_img.height + 9)],
        radius=img_radius,
        fill=(0, 0, 0, 50),
    )
    img_shadow = img_shadow.filter(ImageFilter.GaussianBlur(6))
    canvas_rgba = canvas.convert("RGBA")
    canvas_rgba.paste(img_shadow, (fit_x - 10, fit_y - 10), img_shadow)
    canvas_rgba.paste(rounded_img, (fit_x, fit_y), rounded_img)
    canvas = canvas_rgba.convert("RGB")
    draw = ImageDraw.Draw(canvas)

    # ------------------------------------------------------------------ #
    # 5. Content area — below the image
    # ------------------------------------------------------------------ #
    content_x = cx + inner_pad
    content_w = card_w - 2 * inner_pad
    content_y = img_area_y + img_area_h + int(card_h * 0.032)

    # ---- Product title ----
    title_raw = product.get("product_title") or "Untitled Product"
    if not isinstance(title_raw, str) or title_raw == "N/A":
        title_raw = "Untitled Product"
    title_text = _shape_text(title_raw)

    title_font = _load_font(max(22, int(W * 0.028)), bold=True)
    lines = _text_wrap(title_text, title_font, content_w, draw)
    # Truncate to 3 lines with ellipsis
    if len(lines) > 3:
        lines = lines[:3]
        # Trim last line to fit with "…"
        last = lines[2]
        while last:
            test = last + "…"
            bbox = draw.textbbox((0, 0), test, font=title_font)
            if bbox[2] - bbox[0] <= content_w:
                lines[2] = test
                break
            last = last[:-1]

    line_spacing = int(W * 0.009)
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        lh = bbox[3] - bbox[1]
        draw.text((content_x, content_y), line, font=title_font, fill=(20, 20, 40))
        content_y += lh + line_spacing
    content_y += int(card_h * 0.022)

    # ---- Horizontal divider ----
    draw.line(
        [(content_x, content_y), (content_x + content_w, content_y)],
        fill=(230, 230, 238),
        width=2,
    )
    content_y += int(card_h * 0.028)

    # ---- Price badge ----
    price_raw = product.get("product_price")
    if price_raw and price_raw != "N/A" and str(price_raw).strip():
        price_str = str(price_raw).strip()
        # Prefix "EGP " only if no alphabetic chars at start
        if price_str[0].isdigit():
            price_str = "EGP " + price_str
        price_font = _load_font(max(28, int(W * 0.034)), bold=True)
        price_bbox = draw.textbbox((0, 0), price_str, font=price_font)
        pw = price_bbox[2] - price_bbox[0]
        ph = price_bbox[3] - price_bbox[1]
        badge_pad_x, badge_pad_y = 20, 10
        badge_w = pw + badge_pad_x * 2
        badge_h = ph + badge_pad_y * 2
        draw.rounded_rectangle(
            [(content_x, content_y), (content_x + badge_w, content_y + badge_h)],
            radius=badge_h // 2,
            fill=(102, 126, 234),
        )
        draw.text(
            (content_x + badge_pad_x, content_y + badge_pad_y),
            price_str,
            font=price_font,
            fill=(255, 255, 255),
        )
        content_y += badge_h + int(card_h * 0.028)

    # ---- Star rating ----
    rating_raw = product.get("rating")
    if rating_raw is not None and rating_raw != "N/A":
        try:
            rating_val = float(rating_raw)
            star_font = _load_font(max(26, int(W * 0.028)), bold=False)
            stars_filled = int(round(rating_val))
            star_str = "★" * stars_filled + "☆" * (5 - stars_filled) + f"  {rating_val:.1f}"
            # Gold stars
            draw.text((content_x, content_y), star_str, font=star_font, fill=(255, 180, 0))
            star_bbox = draw.textbbox((0, 0), star_str, font=star_font)
            content_y += (star_bbox[3] - star_bbox[1]) + int(card_h * 0.025)
        except (ValueError, TypeError):
            pass

    # ---- Positive % pill ----
    pct = positive_percentage(product)
    pos_text = f"{pct}% Positive"
    pos_font = _load_font(max(22, int(W * 0.024)), bold=True)
    pos_bbox = draw.textbbox((0, 0), pos_text, font=pos_font)
    pos_w = pos_bbox[2] - pos_bbox[0]
    pos_h = pos_bbox[3] - pos_bbox[1]
    pill_pad_x, pill_pad_y = 20, 10
    pill_w = pos_w + pill_pad_x * 2
    pill_h = pos_h + pill_pad_y * 2
    draw.rounded_rectangle(
        [(content_x, content_y), (content_x + pill_w, content_y + pill_h)],
        radius=pill_h // 2,
        fill=(34, 197, 94),  # green-500
    )
    draw.text(
        (content_x + pill_pad_x, content_y + pill_pad_y),
        pos_text,
        font=pos_font,
        fill=(255, 255, 255),
    )
    content_y += pill_h + int(card_h * 0.028)

    # ---- Seller line ----
    seller_raw = product.get("seller_name")
    if seller_raw and seller_raw != "N/A":
        seller_text = f"Sold by: {seller_raw}"
        seller_font = _load_font(max(20, int(W * 0.021)), bold=False)
        draw.text((content_x, content_y), seller_text, font=seller_font, fill=(100, 100, 120))
        seller_bbox = draw.textbbox((0, 0), seller_text, font=seller_font)
        content_y += (seller_bbox[3] - seller_bbox[1]) + int(card_h * 0.015)

    # ------------------------------------------------------------------ #
    # 6. Accent band near the bottom of the card (behind footer)
    # ------------------------------------------------------------------ #
    accent_band_h = int(card_h * 0.07)
    accent_band_y = cy + card_h - accent_band_h
    # Draw a soft gradient-like band using two overlapping rectangles
    band_img = Image.new("RGBA", (card_w, accent_band_h), (102, 126, 234, 30))
    # Clip to rounded-bottom of card using a mask
    band_mask = Image.new("L", (card_w, accent_band_h), 0)
    band_mask_draw = ImageDraw.Draw(band_mask)
    # Fill top portion fully, only round the bottom corners
    band_mask_draw.rectangle([(0, 0), (card_w - 1, accent_band_h - card_radius - 1)], fill=255)
    band_mask_draw.rounded_rectangle(
        [(0, accent_band_h - card_radius * 2 - 1), (card_w - 1, accent_band_h - 1)],
        radius=card_radius,
        fill=255,
    )
    canvas_rgba = canvas.convert("RGBA")
    canvas_rgba.paste(band_img, (cx, accent_band_y), band_mask)
    canvas = canvas_rgba.convert("RGB")
    draw = ImageDraw.Draw(canvas)

    # ------------------------------------------------------------------ #
    # 7. Footer caption (inside card, centered in accent band)
    # ------------------------------------------------------------------ #
    footer_text = "AI-assisted marketing creative — generated from scraped data & sentiment"
    footer_font = _load_font(max(13, int(W * 0.014)), bold=False)
    footer_bbox = draw.textbbox((0, 0), footer_text, font=footer_font)
    ftw = footer_bbox[2] - footer_bbox[0]
    fth = footer_bbox[3] - footer_bbox[1]
    footer_x = cx + (card_w - ftw) // 2
    # Vertically center within accent band
    footer_y = accent_band_y + (accent_band_h - fth) // 2
    draw.text((footer_x, footer_y), footer_text, font=footer_font, fill=(120, 100, 155))

    # Final crop/resize to guarantee exact size
    canvas = canvas.convert("RGB")
    if canvas.size != size:
        canvas = canvas.resize(size, Image.LANCZOS)

    return canvas


def poster_to_png_bytes(image: Image.Image) -> bytes:
    """PNG-encode a PIL image and return the raw bytes."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
