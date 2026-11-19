"""
Augmentation pipeline manager.
Orchestrates all augmentations in nnU-Net v2 order with preview support.
"""
import numpy as np
import time
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from .base import BaseAugmentation, AugmentationResult
from .spatial import (
    RotationAugmentation, ScalingAugmentation, 
    ElasticDeformationAugmentation, MirrorAugmentation,
    CombinedSpatialAugmentation
)
from .intensity import (
    GammaAugmentation, BrightnessAugmentation, 
    ContrastAugmentation, AdditiveGammaAugmentation
)
from .noise import (
    GaussianNoiseAugmentation, GaussianBlurAugmentation,
    LowResolutionAugmentation, RicianNoiseAugmentation
)


@dataclass
class AugmentationState:
    """Stores current augmentation parameters for preview."""
    enabled_augmentations: Dict[str, bool] = field(default_factory=dict)
    parameters: Dict[str, Dict[str, float]] = field(default_factory=dict)
    seed: int = 42
    # Track which augmentations should be applied (from should_apply sampling)
    apply_flags: Dict[str, bool] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled_augmentations.copy(),
            "parameters": {k: v.copy() for k, v in self.parameters.items()},
            "seed": self.seed,
            "apply_flags": self.apply_flags.copy()
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'AugmentationState':
        return cls(
            enabled_augmentations=data.get("enabled", {}),
            parameters=data.get("parameters", {}),
            seed=data.get("seed", 42),
            apply_flags=data.get("apply_flags", {})
        )


class AugmentationPipeline:
    """
    Complete nnU-Net v2 augmentation pipeline.
    
    Order of operations (matching nnU-Net v2):
    1. Spatial transforms (rotation, scaling, elastic - single interpolation)
    2. Mirror
    3. Gaussian noise
    4. Gaussian blur
    5. Brightness (multiplicative)
    6. Contrast
    7. Low resolution simulation
    8. Gamma (inverted)
    9. Gamma (normal)
    """
    
    def __init__(self, use_defaults: bool = True):
        self.augmentations: Dict[str, BaseAugmentation] = {}
        self._state = AugmentationState()
        self._is_randomized = False  # Track if randomize has been called
        
        if use_defaults:
            self._init_default_augmentations()
    
    def _init_default_augmentations(self):
        """Initialize augmentations with nnU-Net v2 defaults."""
        
        # Individual spatial (for fine control in UI)
        self.augmentations["rotation"] = RotationAugmentation(
            enabled=True, probability=0.2, angle_range=(-180, 180)
        )
        self.augmentations["scaling"] = ScalingAugmentation(
            enabled=True, probability=0.2, scale_range=(0.7, 1.4)
        )
        self.augmentations["elastic"] = ElasticDeformationAugmentation(
            enabled=False, probability=0.1,  # Disabled by default
            alpha_range=(0, 5), sigma_range=(0, 5)
        )
        self.augmentations["mirror"] = MirrorAugmentation(
            enabled=True, probability_per_axis=0.5, axes=(0, 1)
        )
        
        # Noise
        self.augmentations["gaussian_noise"] = GaussianNoiseAugmentation(
            enabled=True, probability=0.1, variance_range=(0.0, 0.1)
        )
        self.augmentations["gaussian_blur"] = GaussianBlurAugmentation(
            enabled=True, probability=0.2, sigma_range=(0.5, 1.0)
        )
        self.augmentations["low_resolution"] = LowResolutionAugmentation(
            enabled=True, probability=0.25, scale_range=(0.5, 1.0)
        )
        self.augmentations["rician_noise"] = RicianNoiseAugmentation(
            enabled=False, probability=0.1  # Not in default nnU-Net
        )
        
        # Intensity
        self.augmentations["brightness"] = BrightnessAugmentation(
            enabled=True, probability=0.15, multiplier_range=(0.75, 1.25)
        )
        self.augmentations["contrast"] = ContrastAugmentation(
            enabled=True, probability=0.15, factor_range=(0.75, 1.25)
        )
        self.augmentations["gamma"] = GammaAugmentation(
            enabled=True, probability=0.3, gamma_range=(0.7, 1.5),
            retain_stats=True, invert_image=False
        )
        self.augmentations["gamma_inverted"] = GammaAugmentation(
            enabled=True, probability=0.1, gamma_range=(0.7, 1.5),
            retain_stats=True, invert_image=True
        )
        
        # Initialize state
        for name, aug in self.augmentations.items():
            self._state.enabled_augmentations[name] = aug.enabled
            self._state.parameters[name] = {}
            self._state.apply_flags[name] = False  # Not applied until randomized
    
    def set_seed(self, seed: int):
        """Set random seed for all augmentations."""
        self._state.seed = seed
        for i, (name, aug) in enumerate(self.augmentations.items()):
            aug.set_seed(seed + i * 100)
    
    def randomize(self) -> Dict[str, Any]:
        """
        Randomize augmentation parameters and determine which should apply.
        Returns dict with sampled parameters and apply flags for UI update.
        """
        # Generate new seed
        new_seed = int(time.time() * 1000) % 2**31
        self.set_seed(new_seed)
        self._is_randomized = True
        
        result = {}
        
        # For each augmentation, sample parameters and check should_apply
        for aug_name, aug in self.augmentations.items():
            if not aug.enabled:
                self._state.apply_flags[aug_name] = False
                result[aug_name] = {"apply": False, "params": {}}
                continue
            
            # Check if this augmentation should apply based on probability
            should_apply = aug.should_apply()
            self._state.apply_flags[aug_name] = should_apply
            
            # Sample parameters
            sampled_params = aug.sample_parameters()
            
            # CRITICAL FIX: Store parameters in state regardless of should_apply
            # This ensures parameters are available for apply() method
            self._state.parameters[aug_name] = sampled_params.copy()
            
            result[aug_name] = {
                "apply": should_apply,
                "params": sampled_params.copy()
            }
            
            # Update augmentation internal state based on sampled parameters
            if aug_name == "rotation":
                aug._current_angle = sampled_params.get("angle", 0) if should_apply else 0
                    
            elif aug_name == "scaling":
                aug._current_scale = sampled_params.get("scale", 1.0) if should_apply else 1.0
                    
            elif aug_name == "elastic":
                # FIX: Always set elastic parameters when sampled
                if hasattr(aug, '_current_alpha'):
                    aug._current_alpha = sampled_params.get("alpha", 0) if should_apply else 0
                    aug._current_sigma = sampled_params.get("sigma", 5) if should_apply else 5
            
            elif aug_name == "mirror":
                if hasattr(aug, '_current_flip_state'):
                    if should_apply:
                        aug.randomize_flip_state()
                        # Store in params for UI
                        for ax in aug.axes:
                            sampled_params[f"flip_axis_{ax}"] = (
                                1 if aug._current_flip_state.get(ax, False) else 0
                            )
                    else:
                        # No flipping
                        for ax in aug.axes:
                            aug._current_flip_state[ax] = False
                            sampled_params[f"flip_axis_{ax}"] = 0
                    
                    # Update state with flip parameters
                    self._state.parameters[aug_name] = sampled_params.copy()
                    result[aug_name]["params"] = sampled_params.copy()
        
        return result
    
    def get_augmentation(self, name: str) -> Optional[BaseAugmentation]:
        """Get augmentation by name."""
        return self.augmentations.get(name)
    
    def set_enabled(self, name: str, enabled: bool):
        """Enable/disable specific augmentation."""
        if name in self.augmentations:
            self.augmentations[name].enabled = enabled
            self._state.enabled_augmentations[name] = enabled
    
    def set_parameter(self, aug_name: str, param_name: str, value: float):
        """Set a specific parameter for an augmentation."""
        if aug_name not in self._state.parameters:
            self._state.parameters[aug_name] = {}
        
        self._state.parameters[aug_name][param_name] = value
        
        # Update the augmentation's internal state
        aug = self.augmentations.get(aug_name)
        if not aug:
            return
        
        # Update internal state based on augmentation type
        if aug_name == "rotation" and param_name == "angle":
            if hasattr(aug, '_current_angle'):
                aug._current_angle = value
                
        elif aug_name == "scaling" and param_name == "scale":
            if hasattr(aug, '_current_scale'):
                aug._current_scale = value
                
        elif aug_name == "elastic":
            # FIX: Properly handle elastic parameters
            if param_name == "alpha" and hasattr(aug, '_current_alpha'):
                aug._current_alpha = value
            elif param_name == "sigma" and hasattr(aug, '_current_sigma'):
                aug._current_sigma = value
                
        elif aug_name == "mirror" and param_name.startswith("flip_axis_"):
            # Handle mirror flip state
            try:
                axis = int(param_name.split("_")[-1])
                if hasattr(aug, '_current_flip_state'):
                    aug._current_flip_state[axis] = bool(value)
            except (ValueError, IndexError):
                pass
        
    def set_apply_flag(self, aug_name: str, apply: bool):
        """Set whether an augmentation should be applied."""
        self._state.apply_flags[aug_name] = apply
    
    def get_apply_flag(self, aug_name: str) -> bool:
        """Get whether an augmentation should be applied."""
        return self._state.apply_flags.get(aug_name, False)
    
    def get_parameter(self, aug_name: str, param_name: str) -> Optional[float]:
        """Get a specific parameter value."""
        return self._state.parameters.get(aug_name, {}).get(param_name)
    
    def get_state(self) -> AugmentationState:
        """Get current pipeline state."""
        return self._state
    
    def set_state(self, state: AugmentationState):
        """Restore pipeline state."""
        self._state = state
        for name, enabled in state.enabled_augmentations.items():
            if name in self.augmentations:
                self.augmentations[name].enabled = enabled
        self.set_seed(state.seed)
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
          use_fixed_params: bool = True) -> AugmentationResult:
        """
        Apply full augmentation pipeline.
        
        Args:
            image: Input image
            mask: Optional segmentation mask
            use_fixed_params: If True, use stored parameters and apply_flags
        
        Returns:
            AugmentationResult with augmented image and mask
        """
        current_image = image.astype(np.float64)
        current_mask = mask.copy() if mask is not None else None
        all_params = {}
        any_applied = False
        
        # Define pipeline order (nnU-Net v2)
        pipeline_order = [
            # Spatial
            "rotation", "scaling", "elastic", "mirror",
            # Noise (before intensity for nnU-Net)
            "gaussian_noise", "gaussian_blur",
            # Intensity
            "brightness", "contrast", "low_resolution",
            # Gamma last
            "gamma_inverted", "gamma"
        ]
        
        for aug_name in pipeline_order:
            aug = self.augmentations.get(aug_name)
            if aug is None or not aug.enabled:
                continue
            
            # Check if this augmentation should be applied
            if use_fixed_params:
                # Use stored apply flag from randomize() or manual enable
                if not self._state.apply_flags.get(aug_name, False):
                    continue
            
            # CRITICAL FIX: Always pass override parameters from state
            override = {}
            if use_fixed_params and aug_name in self._state.parameters:
                override = self._state.parameters[aug_name].copy()
            
            # Apply augmentation (force=True since we already checked apply_flags)
            result = aug.apply(current_image, current_mask, 
                            force=use_fixed_params, **override)
            
            if result.applied:
                current_image = result.image
                current_mask = result.mask
                any_applied = True
                all_params[aug_name] = result.params_used
        
        return AugmentationResult(
            image=current_image,
            mask=current_mask,
            applied=any_applied,
            params_used=all_params
        )
    
    def preview_single(self, aug_name: str, image: np.ndarray,
                       mask: Optional[np.ndarray] = None,
                       **params) -> AugmentationResult:
        """
        Preview a single augmentation with specific parameters.
        
        Args:
            aug_name: Name of augmentation to preview
            image: Input image
            mask: Optional mask
            **params: Override parameters
        
        Returns:
            AugmentationResult
        """
        aug = self.augmentations.get(aug_name)
        if aug is None:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        return aug.apply(image.astype(np.float64), mask, force=True, **params)
    
    def get_all_parameter_ranges(self) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """Get parameter ranges for all augmentations (for UI sliders)."""
        ranges = {}
        for name, aug in self.augmentations.items():
            ranges[name] = aug.get_parameter_ranges()
        return ranges
    
    def get_augmentation_info(self) -> List[Dict[str, Any]]:
        """Get info about all augmentations for UI display."""
        info = []
        for name, aug in self.augmentations.items():
            info.append({
                "name": name,
                "display_name": aug.name,
                "category": aug.category,
                "enabled": aug.enabled,
                "probability": aug.probability,
                "parameters": aug.get_parameter_ranges()
            })
        return info
    
    def reset_to_defaults(self):
        """Reset all parameters to nnU-Net v2 defaults."""
        self._init_default_augmentations()
        self._state = AugmentationState()
        self._is_randomized = False
        for name, aug in self.augmentations.items():
            self._state.enabled_augmentations[name] = aug.enabled


# Convenience function to create pipeline
def create_nnunet_pipeline() -> AugmentationPipeline:
    """Create pipeline with nnU-Net v2 defaults."""
    return AugmentationPipeline(use_defaults=True)