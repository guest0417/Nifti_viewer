"""
Configuration constants and default parameters for the NIfTI viewer.
Contains nnU-Net v2 augmentation defaults and UI settings.
"""
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Tuple, List, Dict, Any

# =============================================================================
# Enumerations
# =============================================================================

class ViewPlane(Enum):
    AXIAL = auto()
    SAGITTAL = auto()
    CORONAL = auto()


class NormalizationMethod(Enum):
    MINMAX = auto()
    ZSCORE = auto()
    WINDOW_LEVEL = auto()
    HISTOGRAM_EQ = auto()
    CLAHE = auto()
    PERCENTILE = auto()
    NYUL = auto()


# =============================================================================
# nnU-Net v2 Augmentation Parameters
# =============================================================================

@dataclass
class RotationParams:
    """Rotation augmentation parameters."""
    enabled: bool = True
    probability: float = 0.2
    angle_x: Tuple[float, float] = (-180.0, 180.0)  # degrees
    angle_y: Tuple[float, float] = (-180.0, 180.0)
    angle_z: Tuple[float, float] = (-180.0, 180.0)


@dataclass
class ScalingParams:
    """Scaling augmentation parameters."""
    enabled: bool = True
    probability: float = 0.2
    scale_range: Tuple[float, float] = (0.7, 1.4)
    synchronize_axes: bool = True


@dataclass
class ElasticParams:
    """Elastic deformation parameters (disabled by default in nnU-Net v2)."""
    enabled: bool = False  # Disabled by default in v2!
    probability: float = 0.0
    alpha: Tuple[float, float] = (200.0, 400.0)  # Displacement magnitude
    sigma: Tuple[float, float] = (9.0, 13.0)  # Smoothing


@dataclass
class MirrorParams:
    """Mirroring/flipping parameters."""
    enabled: bool = True
    probability_per_axis: float = 0.5
    axes: Tuple[int, ...] = (0, 1)  # For 2D; use (0,1,2) for 3D


@dataclass
class GaussianNoiseParams:
    """Gaussian noise parameters."""
    enabled: bool = True
    probability: float = 0.1
    variance_range: Tuple[float, float] = (0.0, 0.1)
    synchronize_channels: bool = True


@dataclass
class GaussianBlurParams:
    """Gaussian blur parameters."""
    enabled: bool = True
    probability: float = 0.2
    sigma_range: Tuple[float, float] = (0.5, 1.0)
    probability_per_channel: float = 0.5


@dataclass
class BrightnessParams:
    """Multiplicative brightness parameters."""
    enabled: bool = True
    probability: float = 0.15
    multiplier_range: Tuple[float, float] = (0.75, 1.25)
    synchronize_channels: bool = False


@dataclass
class ContrastParams:
    """Contrast adjustment parameters."""
    enabled: bool = True
    probability: float = 0.15
    factor_range: Tuple[float, float] = (0.75, 1.25)
    preserve_range: bool = True


@dataclass
class GammaParams:
    """Gamma correction parameters."""
    enabled: bool = True
    probability: float = 0.3  # Normal gamma
    probability_inverted: float = 0.1  # Inverted gamma
    gamma_range: Tuple[float, float] = (0.7, 1.5)
    retain_stats: bool = True


@dataclass
class LowResolutionParams:
    """Low resolution simulation parameters."""
    enabled: bool = True
    probability: float = 0.25
    scale_range: Tuple[float, float] = (0.5, 1.0)
    probability_per_channel: float = 0.5
    order_downsample: int = 0  # Nearest neighbor
    order_upsample: int = 3  # Cubic


@dataclass
class AugmentationConfig:
    """Complete augmentation configuration."""
    rotation: RotationParams = field(default_factory=RotationParams)
    scaling: ScalingParams = field(default_factory=ScalingParams)
    elastic: ElasticParams = field(default_factory=ElasticParams)
    mirror: MirrorParams = field(default_factory=MirrorParams)
    gaussian_noise: GaussianNoiseParams = field(default_factory=GaussianNoiseParams)
    gaussian_blur: GaussianBlurParams = field(default_factory=GaussianBlurParams)
    brightness: BrightnessParams = field(default_factory=BrightnessParams)
    contrast: ContrastParams = field(default_factory=ContrastParams)
    gamma: GammaParams = field(default_factory=GammaParams)
    low_resolution: LowResolutionParams = field(default_factory=LowResolutionParams)
    
    # Preview-specific settings
    preview_seed: int = 42  # For reproducible preview
    apply_to_mask: bool = True  # Apply spatial transforms to mask


# =============================================================================
# UI Configuration
# =============================================================================

@dataclass
class UIConfig:
    """UI appearance and behavior settings."""
    # Window
    window_title: str = "Enhanced NIfTI Viewer"
    window_size: Tuple[int, int] = (1400, 900)
    min_window_size: Tuple[int, int] = (1000, 700)
    
    # Theme
    appearance_mode: str = "dark"  # "dark", "light", "system"
    color_theme: str = "blue"  # "blue", "green", "dark-blue"
    
    # Colors
    accent_color: str = "#3B8ED0"
    highlight_color: str = "#FF6B6B"
    blink_color: str = "#FFD93D"
    
    # Image panel
    default_image_size: int = 512
    zoom_step: float = 0.1
    min_zoom: float = 0.25
    max_zoom: float = 4.0
    
    # Sidebar
    sidebar_width: int = 280
    
    # Animation
    blink_duration_ms: int = 150
    blink_count: int = 3
    debounce_delay_ms: int = 100
    
    # Fonts
    font_family: str = "Segoe UI"
    font_size_normal: int = 12
    font_size_small: int = 10
    font_size_large: int = 14
    font_size_title: int = 16


@dataclass
class ExportSettings:
    """Settings for batch export."""
    format: str = "png"
    include_annotations: bool = True
    include_augmentations: bool = False
    selected_labels: List[int] = field(default_factory=list)
    rescale_size: Tuple[int, int] = None
    normalize: bool = True


# =============================================================================
# Default Instances
# =============================================================================

DEFAULT_AUG_CONFIG = AugmentationConfig()
DEFAULT_UI_CONFIG = UIConfig()


# =============================================================================
# Keyboard Shortcuts
# =============================================================================

SHORTCUTS = {
    "Navigation": {
        "← / A": "Previous image",
        "→ / D": "Next image",
        "↑ / W": "Previous layer",
        "↓ / S": "Next layer",
        "Alt+1 / Alt+2 / Alt+3": "Axial / Sagittal / Coronal",
    },
    "View Toggles": {
        "B": "Toggle bounding boxes",
        "L": "Toggle labels",
        "M": "Toggle masks",
        "Space": "Toggle all overlays",
        "P": "Toggle augmentation preview",
    },
    "Augmentation": {
        "R": "Randomize augmentation",
        "Ctrl+R": "Reset augmentation to defaults",
    },
    "Window/Level": {
        "Ctrl+A": "Auto Window/Level",
    },
    "Actions": {
        "Ctrl+S": "Save current image",
        "Ctrl+E": "Export settings",
        "Ctrl+Z": "Undo",
        "Ctrl+Y": "Redo",
        "Ctrl+I": "Show metadata",
        "Ctrl+Q": "Exit",
        "F1": "Show shortcuts",
    },
}