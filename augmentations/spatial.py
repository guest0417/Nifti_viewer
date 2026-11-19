"""
Spatial augmentations: rotation, scaling, elastic deformation, mirroring.
Implements nnU-Net v2 defaults with coordinate-based transforms.
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from typing import Dict, Any, Tuple, Optional, List
from .base import SpatialAugmentation, AugmentationResult


class RotationAugmentation(SpatialAugmentation):
    """
    2D rotation around center.
    nnU-Net v2 default: p=0.2, range=(-180, 180)
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.2,
                 angle_range: Tuple[float, float] = (-180.0, 180.0)):
        super().__init__(enabled, probability)
        self.angle_range = angle_range
        self._current_angle: float = 0.0
    
    @property
    def name(self) -> str:
        return "Rotation"
    
    def sample_parameters(self) -> Dict[str, Any]:
        angle = self._rng.uniform(*self.angle_range)
        return {"angle": angle}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"angle": self.angle_range}
    
    def randomize_rotation_matrix(self):
        """Randomize rotation angle for deterministic preview."""
        angle = self._rng.uniform(*self.angle_range)
        self._current_angle = angle
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        # Get angle from override, stored state, or sample new
        if "angle" in override_params:
            angle = override_params["angle"]
        elif force:
            angle = self._current_angle
        else:
            angle = self.sample_parameters()["angle"]
            self._current_angle = angle
        
        if abs(angle) < 0.1:  # Skip trivial rotations
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        # Create rotation matrix
        theta = np.deg2rad(angle)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        
        h, w = image.shape[:2]
        cy, cx = h / 2, w / 2
        
        # Create coordinate grid
        coords = self._create_coordinate_grid(image.shape[:2])
        
        # Center coordinates
        coords[0] -= cy
        coords[1] -= cx
        
        # Apply rotation
        new_coords = np.zeros_like(coords)
        new_coords[0] = cos_t * coords[0] + sin_t * coords[1] + cy
        new_coords[1] = -sin_t * coords[0] + cos_t * coords[1] + cx
        
        # Interpolate image with cubic
        rotated_image = self._interpolate(image, new_coords, order=3)
        
        # Interpolate mask with nearest neighbor to preserve labels
        rotated_mask = None
        if mask is not None:
            rotated_mask = self._interpolate(mask.astype(np.float64), new_coords, order=0)
            rotated_mask = np.round(rotated_mask).astype(mask.dtype)
        
        return AugmentationResult(
            image=rotated_image,
            mask=rotated_mask,
            applied=True,
            params_used={"angle": angle}
        )


class ScalingAugmentation(SpatialAugmentation):
    """
    Uniform scaling from center.
    nnU-Net v2 default: p=0.2, range=(0.7, 1.4)
    """
    
    def __init__(self, enabled: bool = True, probability: float = 0.2,
                 scale_range: Tuple[float, float] = (0.7, 1.4)):
        super().__init__(enabled, probability)
        self.scale_range = scale_range
        self._current_scale: float = 1.0
    
    @property
    def name(self) -> str:
        return "Scaling"
    
    def sample_parameters(self) -> Dict[str, Any]:
        scale = self._rng.uniform(*self.scale_range)
        return {"scale": scale}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"scale": self.scale_range}
    
    def randomize_scaling_factor(self):
        """Randomize scaling factor for deterministic preview."""
        scale = self._rng.uniform(*self.scale_range)
        self._current_scale = scale
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        if "scale" in override_params:
            scale = override_params["scale"]
        elif force:
            scale = self._current_scale
        else:
            scale = self.sample_parameters()["scale"]
            self._current_scale = scale
        
        if abs(scale - 1.0) < 0.01:  # Skip trivial scaling
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        h, w = image.shape[:2]
        cy, cx = h / 2, w / 2
        
        coords = self._create_coordinate_grid(image.shape[:2])
        
        # Scale from center
        coords[0] = (coords[0] - cy) / scale + cy
        coords[1] = (coords[1] - cx) / scale + cx
        
        scaled_image = self._interpolate(image, coords, order=3)
        
        # Apply to mask with nearest neighbor
        scaled_mask = None
        if mask is not None:
            scaled_mask = self._interpolate(mask.astype(np.float64), coords, order=0)
            scaled_mask = np.round(scaled_mask).astype(mask.dtype)
        
        return AugmentationResult(
            image=scaled_image,
            mask=scaled_mask,
            applied=True,
            params_used={"scale": scale}
        )


class ElasticDeformationAugmentation(SpatialAugmentation):
    """
    Elastic deformation using random displacement fields.
    nnU-Net v2 default: DISABLED (p=0)
    """
    
    def __init__(self, enabled: bool = False, probability: float = 0.2,
                 alpha_range: Tuple[float, float] = (0, 5),
                 sigma_range: Tuple[float, float] = (0, 5)):
        super().__init__(enabled, probability)
        self.alpha_range = alpha_range
        self.sigma_range = sigma_range
        self._current_alpha: float = 2.5
        self._current_sigma: float = 2.5
        self._cached_displacement: Optional[np.ndarray] = None
    
    @property
    def name(self) -> str:
        return "Elastic"
    
    def sample_parameters(self) -> Dict[str, Any]:
        alpha = self._rng.uniform(*self.alpha_range)
        sigma = self._rng.uniform(*self.sigma_range)
        return {"alpha": alpha, "sigma": sigma}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {"alpha": self.alpha_range, "sigma": self.sigma_range}
    
    def randomize_deformation_field(self):
        """Randomize alpha and sigma for deterministic preview."""
        alpha = self._rng.uniform(*self.alpha_range)
        sigma = self._rng.uniform(*self.sigma_range)
        self._current_alpha = alpha
        self._current_sigma = sigma
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        
        if not force and not self.should_apply():
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        if "alpha" in override_params:
            alpha = override_params["alpha"]
        elif force:
            alpha = self._current_alpha
        else:
            alpha = self.sample_parameters()["alpha"]
            self._current_alpha = alpha
        
        if "sigma" in override_params:
            sigma = override_params["sigma"]
        elif force:
            sigma = self._current_sigma
        else:
            sigma = self.sample_parameters()["sigma"]
            self._current_sigma = sigma
        
        if alpha == 0 or sigma == 0:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        shape = image.shape[:2]
        coords = self._create_coordinate_grid(shape)
        
        # Generate displacement fields
        for d in range(2):
            random_field = self._rng.random(shape).astype(np.float32) * 2 - 1
            smoothed = gaussian_filter(random_field, sigma, mode='constant')
            smoothed = smoothed / (np.abs(smoothed).max() + 1e-8) * alpha
            coords[d] += smoothed
        
        deformed_image = self._interpolate(image, coords, order=3)
        
        # Apply to mask
        deformed_mask = None
        if mask is not None:
            deformed_mask = self._interpolate(mask.astype(np.float64), coords, order=0)
            deformed_mask = np.round(deformed_mask).astype(mask.dtype)
        
        return AugmentationResult(
            image=deformed_image,
            mask=deformed_mask,
            applied=True,
            params_used={"alpha": alpha, "sigma": sigma}
        )


class MirrorAugmentation(SpatialAugmentation):
    """
    Axis mirroring/flipping.
    nnU-Net v2 default: p=0.5 per axis, axes=(0,1) for 2D
    """
    
    def __init__(self, enabled: bool = True, 
                 probability_per_axis: float = 0.5,
                 axes: Tuple[int, ...] = (0, 1)):
        super().__init__(enabled, probability=1.0)
        self.probability_per_axis = probability_per_axis
        self.axes = axes
        # Store flip state for deterministic preview
        self._current_flip_state: Dict[int, bool] = {ax: False for ax in axes}
    
    @property
    def name(self) -> str:
        return "Mirror"
    
    def sample_parameters(self) -> Dict[str, Any]:
        """Sample random flip states for each axis."""
        flip_axes = []
        for ax in self.axes:
            if self._rng.random() < self.probability_per_axis:
                flip_axes.append(ax)
        return {"flip_axes": flip_axes}
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        """Return parameter ranges - flip is binary (0 or 1)."""
        return {f"flip_axis_{ax}": (0, 1) for ax in self.axes}
    
    def set_flip_state(self, axis: int, flip: bool):
        """Set flip state for specific axis (for UI control)."""
        if axis in self._current_flip_state:
            self._current_flip_state[axis] = flip
    
    def get_flip_state(self, axis: int) -> bool:
        """Get current flip state for axis."""
        return self._current_flip_state.get(axis, False)
    
    def randomize_flip_state(self):
        """Randomize flip states using probability."""
        for ax in self.axes:
            self._current_flip_state[ax] = self._rng.random() < self.probability_per_axis
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        if not self.enabled:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        # Determine which axes to flip
        # Priority: override_params > _current_flip_state > random sampling
        if "flip_axes" in override_params:
            flip_axes = override_params["flip_axes"]
        elif any(f"flip_axis_{ax}" in override_params for ax in self.axes):
            # Build from individual axis params
            flip_axes = [
                ax for ax in self.axes 
                if override_params.get(f"flip_axis_{ax}", 0) > 0.5
            ]
        elif force:
            # Use stored state for deterministic preview
            flip_axes = [ax for ax, flip in self._current_flip_state.items() if flip]
        else:
            # Random sampling
            flip_axes = self.sample_parameters()["flip_axes"]
        
        if not flip_axes:
            return AugmentationResult(
                image=image, mask=mask, applied=False,
                params_used={"flip_axes": [], **{f"flip_axis_{ax}": 0 for ax in self.axes}}
            )
        
        # Apply flips to image
        flipped_image = image.copy()
        for ax in flip_axes:
            flipped_image = np.flip(flipped_image, axis=ax)
        flipped_image = np.ascontiguousarray(flipped_image)
        
        # Apply same flips to mask
        flipped_mask = None
        if mask is not None:
            flipped_mask = mask.copy()
            for ax in flip_axes:
                flipped_mask = np.flip(flipped_mask, axis=ax)
            flipped_mask = np.ascontiguousarray(flipped_mask)
        
        # Build params dict
        params_used = {
            "flip_axes": flip_axes,
            **{f"flip_axis_{ax}": (1 if ax in flip_axes else 0) for ax in self.axes}
        }
        
        return AugmentationResult(
            image=flipped_image,
            mask=flipped_mask,
            applied=True,
            params_used=params_used
        )


class CombinedSpatialAugmentation(SpatialAugmentation):
    """
    Combined spatial transform (rotation + scaling + elastic) in single interpolation.
    More efficient than sequential application.
    """
    
    def __init__(self, 
                 rotation_enabled: bool = True,
                 rotation_prob: float = 0.2,
                 rotation_range: Tuple[float, float] = (-180, 180),
                 scaling_enabled: bool = True,
                 scaling_prob: float = 0.2,
                 scale_range: Tuple[float, float] = (0.7, 1.4),
                 elastic_enabled: bool = False,
                 elastic_prob: float = 0.0,
                 alpha_range: Tuple[float, float] = (200, 400),
                 sigma_range: Tuple[float, float] = (9, 13)):
        super().__init__(enabled=True, probability=1.0)
        
        self.rotation_enabled = rotation_enabled
        self.rotation_prob = rotation_prob
        self.rotation_range = rotation_range
        
        self.scaling_enabled = scaling_enabled
        self.scaling_prob = scaling_prob
        self.scale_range = scale_range
        
        self.elastic_enabled = elastic_enabled
        self.elastic_prob = elastic_prob
        self.alpha_range = alpha_range
        self.sigma_range = sigma_range
    
    @property
    def name(self) -> str:
        return "CombinedSpatial"
    
    def sample_parameters(self) -> Dict[str, Any]:
        params = {}
        
        # Sample rotation
        if self.rotation_enabled and self._rng.random() < self.rotation_prob:
            params["angle"] = self._rng.uniform(*self.rotation_range)
        else:
            params["angle"] = 0.0
        
        # Sample scaling
        if self.scaling_enabled and self._rng.random() < self.scaling_prob:
            params["scale"] = self._rng.uniform(*self.scale_range)
        else:
            params["scale"] = 1.0
        
        # Sample elastic
        if self.elastic_enabled and self._rng.random() < self.elastic_prob:
            params["alpha"] = self._rng.uniform(*self.alpha_range)
            params["sigma"] = self._rng.uniform(*self.sigma_range)
            params["do_elastic"] = True
        else:
            params["alpha"] = 0.0
            params["sigma"] = 10.0
            params["do_elastic"] = False
        
        return params
    
    def get_parameter_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {
            "angle": self.rotation_range,
            "scale": self.scale_range,
            "alpha": self.alpha_range,
            "sigma": self.sigma_range,
        }
    
    def apply(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
              force: bool = False, **override_params) -> AugmentationResult:
        params = self.sample_parameters()
        params.update(override_params)
        
        angle = params["angle"]
        scale = params["scale"]
        do_elastic = params.get("do_elastic", False)
        alpha = params.get("alpha", 0)
        sigma = params.get("sigma", 10)
        
        # Check if any transform is actually applied
        if abs(angle) < 0.01 and abs(scale - 1.0) < 0.01 and not do_elastic:
            return AugmentationResult(image=image, mask=mask, applied=False)
        
        h, w = image.shape[:2]
        cy, cx = h / 2, w / 2
        
        # Create base coordinate grid
        coords = self._create_coordinate_grid((h, w))
        
        # Apply elastic deformation first (in nnU-Net order)
        if do_elastic and alpha > 0:
            for d in range(2):
                random_field = self._rng.random((h, w)).astype(np.float32) * 2 - 1
                smoothed = gaussian_filter(random_field, sigma, mode='constant')
                smoothed = smoothed / (np.abs(smoothed).max() + 1e-8) * alpha
                coords[d] += smoothed
        
        # Center for rotation/scaling
        coords[0] -= cy
        coords[1] -= cx
        
        # Apply scaling
        if abs(scale - 1.0) > 0.01:
            coords /= scale
        
        # Apply rotation
        if abs(angle) > 0.01:
            theta = np.deg2rad(angle)
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            new_y = cos_t * coords[0] + sin_t * coords[1]
            new_x = -sin_t * coords[0] + cos_t * coords[1]
            coords[0], coords[1] = new_y, new_x
        
        # Restore center
        coords[0] += cy
        coords[1] += cx
        
        # Single interpolation
        transformed_image = self._interpolate(image, coords, order=3)
        transformed_mask = None
        if mask is not None:
            transformed_mask = self._interpolate(mask.astype(float), coords, order=0)
            transformed_mask = np.round(transformed_mask).astype(mask.dtype)
        
        return AugmentationResult(
            image=transformed_image,
            mask=transformed_mask,
            applied=True,
            params_used=params
        )