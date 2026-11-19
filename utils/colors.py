"""
Color utilities for visualization.
"""
import colorsys
import random
from typing import List, Tuple


def prepare_colors(n: int, shuffle: bool = False, seed: int = 417) -> List[Tuple[int, int, int]]:
    """
    Generate n distinct colors using HSV color space.
    
    Args:
        n: Number of colors to generate
        shuffle: Whether to shuffle the colors
        seed: Random seed for shuffling
    
    Returns:
        List of RGB tuples (0-255)
    """
    if n <= 0:
        return []
    
    hsv = [(x / n, 0.9, 0.95) for x in range(n)]
    colors = [tuple(int(c * 255) for c in colorsys.hsv_to_rgb(*h)) for h in hsv]
    
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(colors)
    
    return colors


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert hex color to RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Convert RGB tuple to hex color."""
    return '#{:02x}{:02x}{:02x}'.format(*rgb)


def adjust_brightness(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    """
    Adjust brightness of RGB color.
    
    Args:
        color: RGB tuple
        factor: Brightness factor (>1 = brighter, <1 = darker)
    
    Returns:
        Adjusted RGB tuple
    """
    h, l, s = colorsys.rgb_to_hls(color[0]/255, color[1]/255, color[2]/255)
    l = max(0, min(1, l * factor))
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return (int(r * 255), int(g * 255), int(b * 255))


def get_contrast_color(bg_color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Get black or white depending on background luminance."""
    luminance = (0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]) / 255
    return (0, 0, 0) if luminance > 0.5 else (255, 255, 255)


def blend_colors(color1: Tuple[int, int, int], color2: Tuple[int, int, int], 
                 alpha: float) -> Tuple[int, int, int]:
    """Blend two colors with alpha factor."""
    return tuple(int(c1 * (1 - alpha) + c2 * alpha) for c1, c2 in zip(color1, color2))


# Predefined color palettes
CATEGORY_COLORS = {
    "spatial": "#3B8ED0",     # Blue
    "intensity": "#E07B39",   # Orange
    "noise": "#7B68EE",       # Purple
}

THEME_COLORS = {
    "accent": "#3B8ED0",
    "highlight": "#FF6B6B",
    "success": "#4CAF50",
    "warning": "#FFD93D",
    "error": "#F44336",
    "background_dark": "#1a1a2e",
    "background_light": "#f5f5f5",
    "surface_dark": "#16213e",
    "surface_light": "#ffffff",
}
