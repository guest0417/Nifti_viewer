"""
Drawing utilities for bounding boxes, masks, and labels.
"""
import functools
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Optional


@functools.lru_cache(maxsize=32)
def get_font(size: int = 12) -> ImageFont.FreeTypeFont:
    """Get a font, falling back to default if necessary (cached: loading is slow)."""
    font_options = ["DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttf"]
    for font_name in font_options:
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    # Fallback to default
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_bboxes(draw: ImageDraw.Draw, regions, labels_on: bool,
                names_colors: List[Tuple[str, Tuple[int, int, int]]],
                ignore: List[bool], width: int = 1, label_size: int = 12):
    """
    Draw bounding boxes on image.
    
    Args:
        draw: PIL ImageDraw object
        regions: List of region properties from skimage
        labels_on: Whether to draw labels
        names_colors: List of (name, color) tuples
        ignore: List of booleans indicating which regions to skip
        width: Bbox line width
        label_size: Font size for labels
    """
    if not regions or not names_colors:
        return
    
    font = get_font(label_size) if labels_on else None
    
    for i, (region, (name, color)) in enumerate(zip(regions, names_colors)):
        if ignore and i < len(ignore) and ignore[i]:
            continue
        
        # Get bbox (min_row, min_col, max_row, max_col) -> (x0, y0, x1, y1)
        b = region.bbox
        bbox_pil = (b[1], b[0], b[3], b[2])  # (col, row) order for PIL
        
        if width > 0:
            draw.rectangle(bbox_pil, outline=color, width=width)
        
        if labels_on and font:
            text_bbox = draw.textbbox((0, 0), name, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            
            # Position above bbox
            tx0 = max(0, b[1])
            ty0 = max(0, b[0] - th - 2)
            
            # Draw background
            draw.rectangle((tx0, ty0, tx0 + tw + 4, ty0 + th + 2), fill=color)
            # Draw text
            draw.text((tx0 + 2, ty0), name, fill=(255, 255, 255), font=font)


def draw_masks(draw: ImageDraw.Draw, regions, 
               names_colors: List[Tuple[str, Tuple[int, int, int]]],
               ignore: List[bool], alpha: int = 128):
    """
    Draw segmentation masks as colored overlays.
    
    Args:
        draw: PIL ImageDraw object
        regions: List of region properties
        names_colors: List of (name, color) tuples
        ignore: List of booleans indicating which regions to skip
        alpha: Transparency (0-255)
    """
    if not regions or not names_colors:
        return

    for i, (region, (name, color)) in enumerate(zip(regions, names_colors)):
        if ignore and i < len(ignore) and ignore[i]:
            continue
        # One call per region: flat [x0, y0, x1, y1, ...] (coords are (row, col))
        draw.point(region.coords[:, ::-1].ravel().tolist(), fill=(*color, alpha))


def mask_layer(labels: np.ndarray, regions,
               names_colors: List[Tuple[str, Tuple[int, int, int]]],
               ignore: List[bool], alpha: int = 128,
               background: Tuple[int, int, int, int] = (255, 255, 255, 0)) -> Image.Image:
    """
    RGBA layer with every visible region filled with its colour.

    Vectorised equivalent of drawing `draw_masks` onto a blank layer of colour
    `background`: a colour lookup table is indexed by the connected-component
    label image that `regions` came from.
    """
    lut = np.empty((int(labels.max()) + 1, 4), dtype=np.uint8)
    lut[:] = background
    for i, (region, (_, color)) in enumerate(zip(regions, names_colors)):
        if ignore and i < len(ignore) and ignore[i]:
            continue
        lut[region.label] = (*color, alpha)
    return Image.fromarray(lut[labels], mode="RGBA")


def prepare_layers(img_arr: np.ndarray) -> Tuple[Image.Image, Image.Image, ImageDraw.Draw]:
    """
    Create base image and transparent draw layer.
    
    Args:
        img_arr: Numpy array (H, W) with uint8 values
    
    Returns:
        Tuple of (base_image, draw_layer, draw_object)
    """
    img = Image.fromarray(img_arr, mode="L").convert("RGBA")
    draw_layer = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(draw_layer)
    return img, draw_layer, draw


def composite_image(base: Image.Image, overlay: Image.Image) -> Image.Image:
    """Composite overlay onto base image."""
    return Image.alpha_composite(base, overlay)


def create_checkerboard(size: Tuple[int, int], square_size: int = 10,
                        color1: Tuple[int, int, int] = (100, 100, 100),
                        color2: Tuple[int, int, int] = (150, 150, 150)) -> Image.Image:
    """Create a checkerboard pattern (useful for showing transparency)."""
    img = Image.new("RGB", size, color1)
    draw = ImageDraw.Draw(img)
    
    for y in range(0, size[1], square_size):
        for x in range(0, size[0], square_size):
            if (x // square_size + y // square_size) % 2:
                draw.rectangle([x, y, x + square_size - 1, y + square_size - 1], 
                             fill=color2)
    return img


def draw_crosshair(draw: ImageDraw.Draw, center: Tuple[int, int], 
                   size: int = 20, color: Tuple[int, int, int] = (255, 255, 0),
                   width: int = 1):
    """Draw a crosshair at the specified center."""
    x, y = center
    draw.line([(x - size, y), (x + size, y)], fill=color, width=width)
    draw.line([(x, y - size), (x, y + size)], fill=color, width=width)


def draw_scale_bar(draw: ImageDraw.Draw, position: Tuple[int, int],
                   length_pixels: int, length_mm: float,
                   color: Tuple[int, int, int] = (255, 255, 255)):
    """Draw a scale bar with label."""
    x, y = position
    font = get_font(10)
    
    # Draw bar
    draw.rectangle([x, y, x + length_pixels, y + 3], fill=color)
    
    # Draw label
    label = f"{length_mm:.1f} mm"
    text_bbox = draw.textbbox((0, 0), label, font=font)
    tw = text_bbox[2] - text_bbox[0]
    draw.text((x + (length_pixels - tw) // 2, y + 5), label, fill=color, font=font)
