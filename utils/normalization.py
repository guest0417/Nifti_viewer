"""
Image normalization methods for medical imaging.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from typing import Tuple, Dict
from config import NormalizationMethod


class ImageNormalizer:
    """Handles various normalization methods for medical images."""
    
    def __init__(self):
        self.histogram_cache = {}
        self.reference_histogram = None
    
    def normalize(self, arr: np.ndarray, method: NormalizationMethod,
                  wc: float = None, ww: float = None,
                  clip_percentile: Tuple[float, float] = (1, 99)) -> np.ndarray:
        """
        Apply normalization method to array.
        
        Args:
            arr: Input array
            method: Normalization method
            wc: Window center (for WINDOW_LEVEL)
            ww: Window width (for WINDOW_LEVEL)
            clip_percentile: Percentile range (for PERCENTILE method)
        
        Returns:
            Normalized uint8 array (0-255)
        """
        if method == NormalizationMethod.MINMAX:
            return self._minmax_normalize(arr)
        elif method == NormalizationMethod.ZSCORE:
            return self._zscore_normalize(arr)
        elif method == NormalizationMethod.WINDOW_LEVEL:
            return self._window_level_normalize(arr, wc, ww)
        elif method == NormalizationMethod.HISTOGRAM_EQ:
            return self._histogram_equalization(arr)
        elif method == NormalizationMethod.CLAHE:
            return self._clahe_normalize(arr)
        elif method == NormalizationMethod.PERCENTILE:
            return self._percentile_normalize(arr, clip_percentile)
        elif method == NormalizationMethod.NYUL:
            return self._nyul_normalize(arr)
        else:
            return self._minmax_normalize(arr)
    
    def _minmax_normalize(self, arr: np.ndarray) -> np.ndarray:
        """Simple min-max normalization to 0-255."""
        arr_min, arr_max = np.min(arr), np.max(arr)
        if arr_max - arr_min < 1e-8:
            return np.zeros_like(arr, dtype=np.uint8)
        return ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)
    
    def _zscore_normalize(self, arr: np.ndarray) -> np.ndarray:
        """Z-score normalization, clip to [-3, 3] std, scale to 0-255."""
        mean, std = np.mean(arr), np.std(arr)
        if std < 1e-8:
            return np.zeros_like(arr, dtype=np.uint8)
        normalized = (arr - mean) / std
        normalized = np.clip(normalized, -3, 3)
        return ((normalized + 3) / 6 * 255).astype(np.uint8)
    
    def _window_level_normalize(self, arr: np.ndarray, 
                                 wc: float = None, ww: float = None) -> np.ndarray:
        """Window/Level normalization for CT/MRI contrast adjustment."""
        if wc is None or ww is None:
            wc, ww = self._auto_window_level(arr)
        
        min_val = wc - ww / 2
        max_val = wc + ww / 2
        arr = np.clip(arr, min_val, max_val)
        
        if max_val - min_val < 1e-8:
            return np.zeros_like(arr, dtype=np.uint8)
        return ((arr - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    
    def _auto_window_level(self, arr: np.ndarray) -> Tuple[float, float]:
        """Auto-calculate optimal window/level from histogram."""
        p1, p99 = np.percentile(arr, [1, 99])
        ww = p99 - p1
        wc = p1 + ww / 2
        return wc, ww
    
    def _histogram_equalization(self, arr: np.ndarray) -> np.ndarray:
        """Standard histogram equalization."""
        flat = arr.flatten()
        hist, bins = np.histogram(flat, bins=256, density=True)
        cdf = hist.cumsum()
        cdf = 255 * cdf / cdf[-1]
        
        arr_normalized = self._minmax_normalize(arr)
        equalized = np.interp(arr_normalized.flatten(), 
                             np.linspace(0, 255, 256), cdf)
        return equalized.reshape(arr.shape).astype(np.uint8)
    
    def _clahe_normalize(self, arr: np.ndarray, clip_limit: float = 2.0,
                         grid_size: int = 8) -> np.ndarray:
        """Contrast Limited Adaptive Histogram Equalization."""
        normalized = self._minmax_normalize(arr)
        
        h, w = normalized.shape
        tile_h = max(1, h // grid_size)
        tile_w = max(1, w // grid_size)
        
        result = np.zeros_like(normalized, dtype=np.float32)
        
        for i in range(0, h, tile_h):
            for j in range(0, w, tile_w):
                tile = normalized[i:min(i+tile_h, h), j:min(j+tile_w, w)]
                
                hist, _ = np.histogram(tile.flatten(), bins=256, range=(0, 255))
                
                clip_val = clip_limit * tile.size / 256
                excess = np.sum(np.maximum(hist - clip_val, 0))
                hist = np.minimum(hist, clip_val)
                hist += excess / 256
                
                cdf = hist.cumsum()
                cdf = 255 * cdf / cdf[-1] if cdf[-1] > 0 else np.arange(256)
                
                result[i:min(i+tile_h, h), j:min(j+tile_w, w)] = \
                    cdf[tile.astype(int)]
        
        return result.astype(np.uint8)
    
    def _percentile_normalize(self, arr: np.ndarray,
                               percentile: Tuple[float, float] = (1, 99)) -> np.ndarray:
        """Percentile-based normalization (robust to outliers)."""
        p_low, p_high = np.percentile(arr, percentile)
        arr_clipped = np.clip(arr, p_low, p_high)
        
        if p_high - p_low < 1e-8:
            return np.zeros_like(arr, dtype=np.uint8)
        return ((arr_clipped - p_low) / (p_high - p_low) * 255).astype(np.uint8)
    
    def _nyul_normalize(self, arr: np.ndarray) -> np.ndarray:
        """Simplified Nyul histogram standardization."""
        landmarks = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
        input_landmarks = np.percentile(arr, landmarks)
        standard_landmarks = np.array([2.55 * l for l in landmarks])
        
        result = np.interp(arr.flatten(), input_landmarks, standard_landmarks)
        result = np.clip(result, 0, 255)
        
        return result.reshape(arr.shape).astype(np.uint8)
    
    def compute_histogram(self, arr: np.ndarray, bins: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """Compute histogram of array."""
        hist, bin_edges = np.histogram(arr.flatten(), bins=bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        return hist, bin_centers
    
    def get_statistics(self, arr: np.ndarray) -> Dict[str, float]:
        """Compute statistics for array."""
        # One percentile pass (a single copy + partition) instead of three.
        p1, median, p99 = np.percentile(arr, [1, 50, 99])
        return {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(median),
            "p1": float(p1),
            "p99": float(p99),
        }
