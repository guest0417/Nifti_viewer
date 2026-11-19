"""
Noise augmentations: Gaussian noise, Gaussian blur, low-resolution simulation.
Implements nnU-Net v2 defaults.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from typing import Dict, Any, Tuple, Optional
from .base import NoiseAugmentation, AugmentationResult


class GaussianNoiseAugmentation(NoiseAugmentation):
    """
    Additive Gaussian noise.
    nnU-Net v2: p=0.1, variance=(0, 0.1), synchronized channels
    
    Formula: output = input + N(0, sqrt(variance))
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.1,
                 variance_range: Tuple[float, float] = (0.0, 0.1)):
        super().__init__(enabled, probability)
        self.variance_range = variance_range
    
    @property
    def name(self) -> str:
        return "Gaussian Noise"
    
    def sample_parameters(self) -> Dict[str, Any]:
        variance = self._rng.uniform(*self.variance_range)
        return {"variance": variance}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"variance": self.variance_range}
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        variance = params["variance"]
        
        if variance <= 0:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        # Scale variance relative to image intensity range
        img_range = image.max() - image.min()
        if img_range < 1e-8:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        std = np.sqrt(variance) * img_range
        noise = self._rng.normal(0, std, image.shape).astype(image.dtype)
        result = image + noise
        
        return AugmentationResult(
            image=result,
            mask=mask,
            applied=True,
            params_used=params
        )


class GaussianBlurAugmentation(NoiseAugmentation):
    """
    Gaussian blur.
    nnU-Net v2: p=0.2, sigma=(0.5, 1.0), p_per_channel=0.5
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.2,
                 sigma_range: Tuple[float, float] = (0.5, 1.0)):
        super().__init__(enabled, probability)
        self.sigma_range = sigma_range
    
    @property
    def name(self) -> str:
        return "Gaussian Blur"
    
    def sample_parameters(self) -> Dict[str, Any]:
        sigma = self._rng.uniform(*self.sigma_range)
        return {"sigma": sigma}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"sigma": self.sigma_range}
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        sigma = params["sigma"]
        
        if sigma <= 0:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        result = gaussian_filter(image.astype(np.float64), sigma=sigma)
        
        return AugmentationResult(
            image=result.astype(image.dtype),
            mask=mask,
            applied=True,
            params_used=params
        )


class LowResolutionAugmentation(NoiseAugmentation):
    """
    Low resolution simulation via downsample then upsample.
    nnU-Net v2: p=0.25, scale=(0.5, 1.0), order_down=0, order_up=3
    
    This creates aliasing artifacts that simulate low-resolution acquisition.
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.25,
                 scale_range: Tuple[float, float] = (0.5, 1.0),
                 order_downsample: int = 0,  # Nearest neighbor
                 order_upsample: int = 3):   # Cubic
        super().__init__(enabled, probability)
        self.scale_range = scale_range
        self.order_down = order_downsample
        self.order_up = order_upsample
    
    @property
    def name(self) -> str:
        return "Low Resolution"
    
    def sample_parameters(self) -> Dict[str, Any]:
        scale = self._rng.uniform(*self.scale_range)
        return {"scale": scale}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"scale": self.scale_range}
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        scale = params["scale"]
        
        # Scale of 1.0 means no downsampling
        if scale >= 0.99:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        original_shape = image.shape
        
        # Downsample
        downsampled = zoom(image.astype(np.float64), scale, 
                          order=self.order_down, mode='nearest')
        
        # Upsample back to original size
        zoom_factor = tuple(o / d for o, d in zip(original_shape, downsampled.shape))
        result = zoom(downsampled, zoom_factor, order=self.order_up, mode='nearest')
        
        # Ensure exact shape match (zoom can be off by 1 pixel)
        if result.shape != original_shape:
            result = self._resize_to_shape(result, original_shape)
        
        return AugmentationResult(
            image=result.astype(image.dtype),
            mask=mask,
            applied=True,
            params_used=params
        )
    
    def _resize_to_shape(self, arr: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        """Resize array to exact target shape by cropping or padding."""
        result = np.zeros(target_shape, dtype=arr.dtype)
        
        # Calculate overlap
        slices_src = []
        slices_dst = []
        for i in range(len(target_shape)):
            size_src = arr.shape[i]
            size_dst = target_shape[i]
            if size_src >= size_dst:
                # Crop source
                start = (size_src - size_dst) // 2
                slices_src.append(slice(start, start + size_dst))
                slices_dst.append(slice(None))
            else:
                # Pad destination
                start = (size_dst - size_src) // 2
                slices_src.append(slice(None))
                slices_dst.append(slice(start, start + size_src))
        
        result[tuple(slices_dst)] = arr[tuple(slices_src)]
        return result


class RicianNoiseAugmentation(NoiseAugmentation):
    """
    Rician noise (common in MRI).
    Not in default nnU-Net, but useful for MRI-specific augmentation.
    
    Rician noise: sqrt((x + n1)^2 + n2^2) where n1, n2 ~ N(0, sigma)
    """
    
    def __init__(self, enabled: bool = False, probability: float = 0.1,
                 noise_variance_range: Tuple[float, float] = (0.0, 0.05)):
        super().__init__(enabled, probability)
        self.variance_range = noise_variance_range
    
    @property
    def name(self) -> str:
        return "Rician Noise"
    
    def sample_parameters(self) -> Dict[str, Any]:
        variance = self._rng.uniform(*self.variance_range)
        return {"variance": variance}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"variance": self.variance_range}
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        variance = params["variance"]
        
        if variance <= 0:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        img_range = image.max() - image.min()
        if img_range < 1e-8:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        std = np.sqrt(variance) * img_range
        
        # Generate two independent noise components
        n1 = self._rng.normal(0, std, image.shape)
        n2 = self._rng.normal(0, std, image.shape)
        
        # Rician noise formula
        result = np.sqrt((image.astype(np.float64) + n1) ** 2 + n2 ** 2)
        
        return AugmentationResult(
            image=result.astype(image.dtype),
            mask=mask,
            applied=True,
            params_used=params
        )
