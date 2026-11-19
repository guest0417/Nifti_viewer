"""
Base classes for augmentation transforms.
Provides a consistent interface for all augmentations.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any
import numpy as np


@dataclass
class AugmentationResult:
    """Result of applying an augmentation."""
    image: np.ndarray
    mask: Optional[np.ndarray] = None
    applied: bool = False
    params_used: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.params_used is None:
            self.params_used = {}


class BaseAugmentation(ABC):
    """
    Abstract base class for all augmentations.
    
    Design principles:
    - Each augmentation is independently configurable
    - Supports both random sampling and fixed parameter preview
    - Can apply to both image and mask (with appropriate interpolation)
    - Thread-safe for preview updates
    """
    
    def __init__(self, enabled: bool = True, probability: float = 1.0):
        self.enabled = enabled
        self.probability = probability
        self._rng = np.random.default_rng()
    
    def set_seed(self, seed: int):
        """Set random seed for reproducible augmentations."""
        self._rng = np.random.default_rng(seed)
    
    def should_apply(self) -> bool:
        """Determine if augmentation should be applied based on probability."""
        if not self.enabled:
            return False
        return self._rng.random() < self.probability
    
    @abstractmethod
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        """
        Apply the augmentation.
        
        Args:
            image: Input image (2D or 3D numpy array, float)
            mask: Optional segmentation mask (same shape as image)
            force: If True, ignore probability and always apply
            **override_params: Override sampled parameters with fixed values
        
        Returns:
            AugmentationResult with transformed image/mask and metadata
        """
        pass
    
    @abstractmethod
    def sample_parameters(self) -> Dict[str, Any]:
        """
        Sample random parameters for this augmentation.
        
        Returns:
            Dictionary of parameter names to sampled values
        """
        pass
    
    @abstractmethod
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        """
        Get valid parameter ranges for UI sliders.
        
        Returns:
            Dictionary of parameter names to (min, max) tuples
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for UI display."""
        pass
    
    @property
    def category(self) -> str:
        """Category for grouping in UI (spatial, intensity, noise)."""
        return "other"


class SpatialAugmentation(BaseAugmentation):
    """Base class for spatial augmentations that modify coordinates."""
    
    @property
    def category(self) -> str:
        return "spatial"
    
    def _interpolate(self, image: np.ndarray, coords: np.ndarray, 
                     order: int = 3) -> np.ndarray:
        """
        Interpolate image at given coordinates.
        
        Args:
            image: Input image
            coords: Coordinate array of shape (ndim, *output_shape)
            order: Interpolation order (0=nearest, 1=linear, 3=cubic)
        
        Returns:
            Interpolated image
        """
        from scipy.ndimage import map_coordinates
        return map_coordinates(image, coords, order=order, mode='constant', cval=0)
    
    def _create_coordinate_grid(self, shape: Tuple[int, ...]) -> np.ndarray:
        """Create a coordinate grid for the given shape."""
        coords = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
        return np.array(coords, dtype=np.float32)


class IntensityAugmentation(BaseAugmentation):
    """Base class for intensity augmentations that modify pixel values."""
    
    @property
    def category(self) -> str:
        return "intensity"
    
    def _normalize_to_01(self, image: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Normalize image to [0, 1] range, return original min/max."""
        img_min, img_max = image.min(), image.max()
        if img_max - img_min < 1e-8:
            return np.zeros_like(image), img_min, img_max
        normalized = (image - img_min) / (img_max - img_min)
        return normalized, img_min, img_max
    
    def _denormalize(self, image: np.ndarray, 
                     orig_min: float, orig_max: float) -> np.ndarray:
        """Restore image to original intensity range."""
        return image * (orig_max - orig_min) + orig_min


class NoiseAugmentation(BaseAugmentation):
    """Base class for noise-based augmentations."""
    
    @property
    def category(self) -> str:
        return "noise"


class ComposedAugmentation(BaseAugmentation):
    """
    Compose multiple augmentations into a single transform.
    Useful for creating augmentation pipelines.
    """
    
    def __init__(self, augmentations: list, enabled: bool = True):
        super().__init__(enabled=enabled, probability=1.0)
        self.augmentations = augmentations
    
    @property
    def name(self) -> str:
        return "Composed"
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not self.enabled:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        current_image = image.copy()
        current_mask = mask.copy() if mask is not None else None
        all_params = {}
        any_applied = False
        
        for aug in self.augmentations:
            result = aug.apply(current_image, current_mask, force=force)
            if result.applied:
                current_image = result.image
                current_mask = result.mask
                any_applied = True
                all_params[aug.name] = result.params_used
        
        return AugmentationResult(
            image=current_image,
            mask=current_mask,
            applied=any_applied,
            params_used=all_params
        )
    
    def sample_parameters(self) -> Dict[str, Any]:
        return {aug.name: aug.sample_parameters() for aug in self.augmentations}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        ranges = {}
        for aug in self.augmentations:
            for k, v in aug.get_parameter_ranges().items():
                ranges[f"{aug.name}_{k}"] = v
        return ranges
    
    def set_seed(self, seed: int):
        """Set seed for all child augmentations."""
        super().set_seed(seed)
        for i, aug in enumerate(self.augmentations):
            aug.set_seed(seed + i)
