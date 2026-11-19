"""
Intensity augmentations: gamma, brightness, contrast.
Implements nnU-Net v2 defaults with retain_stats option.
"""
import numpy as np
from typing import Dict, Any, Tuple, Optional
from .base import IntensityAugmentation, AugmentationResult


class GammaAugmentation(IntensityAugmentation):
    """
    Gamma correction with optional stats retention.
    nnU-Net v2: p=0.3 (normal) + p=0.1 (inverted), gamma=(0.7, 1.5), retain_stats=True
    
    Formula: output = ((input - min) / range)^gamma * range + min
    With retain_stats: output normalized to match original mean/std
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.3,
                 gamma_range: Tuple[float, float] = (0.7, 1.5),
                 retain_stats: bool = True,
                 invert_image: bool = False):
        super().__init__(enabled, probability)
        self.gamma_range = gamma_range
        self.retain_stats = retain_stats
        self.invert_image = invert_image
    
    @property
    def name(self) -> str:
        suffix = " (Inverted)" if self.invert_image else ""
        return f"Gamma{suffix}"
    
    def sample_parameters(self) -> Dict[str, Any]:
        gamma = self._rng.uniform(*self.gamma_range)
        return {"gamma": gamma}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"gamma": self.gamma_range}
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        gamma = params["gamma"]
        
        result = image.copy().astype(np.float64)
        
        # Store original stats if needed
        if self.retain_stats:
            orig_mean = result.mean()
            orig_std = result.std()
        
        # Optionally invert
        if self.invert_image:
            img_min, img_max = result.min(), result.max()
            result = img_max - result + img_min
        
        # Normalize to [0, 1], apply gamma, restore range
        img_min = result.min()
        img_range = result.max() - img_min
        
        if img_range > 1e-8:
            result = ((result - img_min) / img_range) ** gamma * img_range + img_min
        
        # Optionally restore original stats
        if self.retain_stats and orig_std > 1e-8:
            result_std = result.std()
            if result_std > 1e-8:
                result = (result - result.mean()) / result_std * orig_std + orig_mean
        
        return AugmentationResult(
            image=result.astype(image.dtype),
            mask=mask,  # Intensity transforms don't affect mask
            applied=True,
            params_used=params
        )


class BrightnessAugmentation(IntensityAugmentation):
    """
    Multiplicative brightness adjustment.
    nnU-Net v2: p=0.15, multiplier=(0.75, 1.25), per-channel
    
    Formula: output = input * multiplier
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.15,
                 multiplier_range: Tuple[float, float] = (0.75, 1.25)):
        super().__init__(enabled, probability)
        self.multiplier_range = multiplier_range
    
    @property
    def name(self) -> str:
        return "Brightness"
    
    def sample_parameters(self) -> Dict[str, Any]:
        multiplier = self._rng.uniform(*self.multiplier_range)
        return {"multiplier": multiplier}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"multiplier": self.multiplier_range}
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        multiplier = params["multiplier"]
        
        result = image.astype(np.float64) * multiplier
        
        return AugmentationResult(
            image=result.astype(image.dtype),
            mask=mask,
            applied=True,
            params_used=params
        )


class ContrastAugmentation(IntensityAugmentation):
    """
    Contrast adjustment preserving mean.
    nnU-Net v2: p=0.15, factor=(0.75, 1.25), preserve_range=True
    
    Formula: output = (input - mean) * factor + mean
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.15,
                 factor_range: Tuple[float, float] = (0.75, 1.25),
                 preserve_range: bool = True):
        super().__init__(enabled, probability)
        self.factor_range = factor_range
        self.preserve_range = preserve_range
    
    @property
    def name(self) -> str:
        return "Contrast"
    
    def sample_parameters(self) -> Dict[str, Any]:
        factor = self._rng.uniform(*self.factor_range)
        return {"factor": factor}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"factor": self.factor_range}
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        factor = params["factor"]
        
        result = image.astype(np.float64)
        mean = result.mean()
        
        result = (result - mean) * factor + mean
        
        if self.preserve_range:
            result = np.clip(result, image.min(), image.max())
        
        return AugmentationResult(
            image=result.astype(image.dtype),
            mask=mask,
            applied=True,
            params_used=params
        )


class AdditiveGammaAugmentation(IntensityAugmentation):
    """
    Combined gamma augmentation with both normal and inverted variants.
    Matches nnU-Net v2 behavior of applying both separately.
    """
    
    def __init__(self, enabled: bool = True,
                 normal_probability: float = 0.3,
                 inverted_probability: float = 0.1,
                 gamma_range: Tuple[float, float] = (0.7, 1.5),
                 retain_stats: bool = True):
        super().__init__(enabled, probability=1.0)
        self.normal_prob = normal_probability
        self.inverted_prob = inverted_probability
        self.gamma_range = gamma_range
        self.retain_stats = retain_stats
        
        self._normal_aug = GammaAugmentation(
            enabled=True, probability=normal_probability,
            gamma_range=gamma_range, retain_stats=retain_stats, invert_image=False
        )
        self._inverted_aug = GammaAugmentation(
            enabled=True, probability=inverted_probability,
            gamma_range=gamma_range, retain_stats=retain_stats, invert_image=True
        )
    
    @property
    def name(self) -> str:
        return "Gamma (Combined)"
    
    def set_seed(self, seed: int):
        super().set_seed(seed)
        self._normal_aug.set_seed(seed)
        self._inverted_aug.set_seed(seed + 1000)
    
    def sample_parameters(self) -> Dict[str, Any]:
        return {
            "normal_gamma": self._normal_aug.sample_parameters()["gamma"],
            "inverted_gamma": self._inverted_aug.sample_parameters()["gamma"],
            "apply_normal": self._rng.random() < self.normal_prob,
            "apply_inverted": self._rng.random() < self.inverted_prob,
        }
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {
            "normal_gamma": self.gamma_range,
            "inverted_gamma": self.gamma_range,
        }
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not self.enabled:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        params = self.sample_parameters()
        params.update(override_params)
        
        current = image.copy()
        any_applied = False
        
        # Apply inverted gamma first (nnU-Net order)
        if params.get("apply_inverted", False) or override_params.get("force_inverted"):
            result = self._inverted_aug.apply(
                current, mask, force=True, 
                gamma=params.get("inverted_gamma", 1.0)
            )
            if result.applied:
                current = result.image
                any_applied = True
        
        # Then normal gamma
        if params.get("apply_normal", False) or override_params.get("force_normal"):
            result = self._normal_aug.apply(
                current, mask, force=True,
                gamma=params.get("normal_gamma", 1.0)
            )
            if result.applied:
                current = result.image
                any_applied = True
        
        return AugmentationResult(
            image=current,
            mask=mask,
            applied=any_applied,
            params_used=params
        )
