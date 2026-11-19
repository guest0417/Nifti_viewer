"""
Export functionality for NIfTI viewer.
Handles exporting slices as images or NIfTI files.

Place this file in: utils/export.py
"""
import os
import logging
import numpy as np
import nibabel as nib
from PIL import Image
from typing import List, Optional, Callable, Dict, Any
from dataclasses import dataclass
from pathlib import Path
from skimage.measure import label

from config import ExportSettings, ViewPlane, NormalizationMethod
from utils.regions import regions_from_mask
from utils.drawing import mask_layer

logger = logging.getLogger(__name__)


@dataclass
class ExportResult:
    """Result of export operation."""
    success: bool
    total_exported: int
    failed: List[str]
    output_dir: str
    message: str


class SliceExporter:
    """
    Handles exporting slices from NIfTI data.
    
    Supports:
    - PNG/JPG image export with optional overlays
    - NIfTI volume export with selected labels
    - Batch export across all slices/planes
    """
    
    def __init__(self, data, aug_pipeline=None):
        """
        Args:
            data: Data instance with loaded NIfTI
            aug_pipeline: Optional augmentation pipeline for applying transforms
        """
        self.data = data
        self.aug_pipeline = aug_pipeline
    
    def export_current_slice(
        self,
        output_path: str,
        settings: ExportSettings,
        view_state: Any,
        draw_func: Callable = None
    ) -> bool:
        """
        Export the current slice as displayed.
        
        Args:
            output_path: Full path for output file
            settings: Export settings
            view_state: Current view state for overlays
            draw_func: Optional function to draw overlays
            
        Returns:
            True if successful
        """
        try:
            # Get current slice
            slice_data = self.data.prepare_slice(
                norm_method=NormalizationMethod.WINDOW_LEVEL,
                wc=view_state.window_center,
                ww=view_state.window_width
            )
            
            img_array = slice_data.image.copy()
            
            # Apply augmentation if requested
            if settings.include_augmentations and self.aug_pipeline:
                mask = slice_data.annotation
                result = self.aug_pipeline.apply(img_array, mask, use_fixed_params=True)
                if result.applied:
                    img_array = result.image
            
            # Normalize to uint8
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            
            # Create PIL image
            if img_array.ndim == 2:
                img = Image.fromarray(img_array, mode='L').convert('RGB')
            else:
                img = Image.fromarray(img_array, mode='RGB')
            
            # Resize if specified
            if settings.rescale_size:
                img = img.resize(settings.rescale_size, Image.Resampling.LANCZOS)
            
            # Save based on format
            if settings.format == 'png':
                img.save(output_path, 'PNG')
            elif settings.format == 'jpg':
                img.save(output_path, 'JPEG', quality=95)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to export slice: {e}")
            return False
    
    def export_all_slices(
        self,
        output_dir: str,
        settings: ExportSettings,
        view_state: Any,
        plane: ViewPlane = None,
        progress_callback: Callable[[float, str], None] = None
    ) -> ExportResult:
        """
        Export all slices for current image.
        
        Args:
            output_dir: Output directory
            settings: Export settings
            view_state: Current view state
            plane: Which plane to export (None = current)
            progress_callback: Function to report progress (value 0-1, message)
            
        Returns:
            ExportResult with statistics
        """
        plane = plane or self.data.current_plane
        max_slice = self.data.get_max_slice(plane)
        
        # Create output subdirectory
        case_name = Path(self.data.current_image).stem
        if case_name.endswith('.nii'):
            case_name = case_name[:-4]
        
        case_dir = os.path.join(output_dir, case_name)
        os.makedirs(case_dir, exist_ok=True)
        
        exported = 0
        failed = []

        # Slices are rendered with explicit plane/layer, so the viewer's current
        # position is never touched (this runs on a worker thread).
        ext = 'png' if settings.format == 'png' else 'jpg'
        for i in range(max_slice + 1):
            if progress_callback:
                progress_callback(
                    i / (max_slice + 1),
                    f"Exporting {case_name} slice {i + 1}/{max_slice + 1}"
                )

            filename = f"{case_name}_{plane.name.lower()}_{i:04d}.{ext}"
            output_path = os.path.join(case_dir, filename)

            if self._export_single_slice(output_path, settings, view_state, plane, i):
                exported += 1
            else:
                failed.append(filename)

        if progress_callback:
            progress_callback(1.0, "Export complete!")
        
        return ExportResult(
            success=len(failed) == 0,
            total_exported=exported,
            failed=failed,
            output_dir=case_dir,
            message=f"Exported {exported}/{max_slice + 1} slices to {case_dir}"
        )
    
    def export_all_cases(
        self,
        output_dir: str,
        settings: ExportSettings,
        view_state: Any,
        planes: List[ViewPlane] = None,
        progress_callback: Callable[[float, str], None] = None
    ) -> ExportResult:
        """
        Export all slices for all cases.
        
        Args:
            output_dir: Output directory
            settings: Export settings  
            view_state: Current view state
            planes: List of planes to export (None = current only)
            progress_callback: Progress callback
            
        Returns:
            ExportResult with statistics
        """
        planes = planes or [self.data.current_plane]
        total_cases = self.data.images.max
        
        # Store original state
        original_image_idx = self.data.images.n
        original_layer = self.data.current_layer
        original_plane = self.data.current_plane
        
        total_exported = 0
        all_failed = []
        
        try:
            for case_idx in range(total_cases):
                self.data.goto_image(case_idx)  # loads the case (was: index moved, old arrays kept)
                
                case_name = Path(self.data.current_image).stem
                
                for plane in planes:
                    max_slice = self.data.get_max_slice(plane)
                    
                    for slice_idx in range(max_slice + 1):
                        # Calculate overall progress
                        case_progress = case_idx / total_cases
                        slice_progress = slice_idx / (max_slice + 1) / total_cases
                        overall = case_progress + slice_progress
                        
                        if progress_callback:
                            progress_callback(
                                overall,
                                f"Case {case_idx + 1}/{total_cases}: {case_name} - "
                                f"{plane.name} slice {slice_idx + 1}/{max_slice + 1}"
                            )
                        
                        self.data.current_layer = slice_idx
                        self.data.current_plane = plane
                        
                        # Create directory structure
                        case_dir = os.path.join(output_dir, case_name, plane.name.lower())
                        os.makedirs(case_dir, exist_ok=True)
                        
                        ext = 'png' if settings.format == 'png' else 'jpg'
                        filename = f"{case_name}_{plane.name.lower()}_{slice_idx:04d}.{ext}"
                        output_path = os.path.join(case_dir, filename)
                        
                        if self._export_single_slice(output_path, settings, view_state, plane, slice_idx):
                            total_exported += 1
                        else:
                            all_failed.append(f"{case_name}/{filename}")
            
            if progress_callback:
                progress_callback(1.0, "Export complete!")
                
        finally:
            # Restore original state
            self.data.goto_image(original_image_idx)
            self.data.current_layer = original_layer
            self.data.current_plane = original_plane
        
        return ExportResult(
            success=len(all_failed) == 0,
            total_exported=total_exported,
            failed=all_failed,
            output_dir=output_dir,
            message=f"Exported {total_exported} slices from {total_cases} cases"
        )
    
    def _export_single_slice(
        self,
        output_path: str,
        settings: ExportSettings,
        view_state: Any,
        plane: ViewPlane,
        layer: int
    ) -> bool:
        """Export a single slice to file."""
        try:
            # Get slice data (uncached: export runs on a worker thread and would
            # only evict the viewer's cached slices)
            slice_data = self.data.prepare_slice(
                norm_method=NormalizationMethod.WINDOW_LEVEL,
                wc=view_state.window_center,
                ww=view_state.window_width,
                plane=plane,
                layer=layer,
                use_cache=False
            )

            img_array = slice_data.image
            mask_array = slice_data.annotation
            labels, regions, names_colors = slice_data.labels, slice_data.regions, slice_data.names_colors

            # Apply augmentation if requested
            if settings.include_augmentations and self.aug_pipeline:
                result = self.aug_pipeline.apply(img_array.astype(np.float64), mask_array.copy(),
                                                 use_fixed_params=True)
                if result.applied:
                    img_array = result.image
                    if result.mask is not None:
                        # Outline the augmented mask, not the original one
                        mask_array = result.mask
                        labels, regions, names_colors, _ = regions_from_mask(
                            mask_array, self.data.categories)

            # Normalize to uint8
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)

            # Create base image
            if img_array.ndim == 2:
                img = Image.fromarray(img_array, mode='L').convert('RGBA')
            else:
                img = Image.fromarray(img_array).convert('RGBA')

            # Add annotations if requested
            if settings.include_annotations and mask_array is not None:
                img = self._draw_annotations(
                    img, mask_array, regions, names_colors, settings.selected_labels,
                    alpha=view_state.mask_alpha if hasattr(view_state, 'mask_alpha') else 128,
                    labels=labels
                )
            
            # Convert to RGB for saving
            img = img.convert('RGB')
            
            # Resize if specified
            if settings.rescale_size:
                img = img.resize(settings.rescale_size, Image.Resampling.LANCZOS)
            
            # Save
            if settings.format == 'png':
                # Lossless either way; optimize=True was ~4x slower for ~15% smaller files
                img.save(output_path, 'PNG')
            elif settings.format == 'jpg':
                img.save(output_path, 'JPEG', quality=95)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to export {output_path}: {e}")
            return False
    
    def _draw_annotations(
        self,
        img: Image.Image,
        mask: np.ndarray,
        regions: list,
        names_colors: list,
        selected_labels: List[int],
        alpha: int = 128,
        labels: Optional[np.ndarray] = None
    ) -> Image.Image:
        """Draw annotation overlays on image (filled regions)."""
        if labels is None:  # callers without a label image: label the mask here
            labels = label(np.asarray(mask).astype(int))

        # Category of each region, read from the mask under the region
        label_to_cat = np.zeros(int(labels.max()) + 1, dtype=np.int64)
        label_to_cat[labels.ravel()] = np.asarray(mask).astype(int).ravel()
        ignore = [
            bool(selected_labels) and int(label_to_cat[region.label]) not in selected_labels
            for region in regions
        ]
        overlay = mask_layer(labels, regions, names_colors[:len(regions)], ignore,
                             alpha=alpha, background=(0, 0, 0, 0))
        return Image.alpha_composite(img, overlay)
    
    def export_label_mask(
        self,
        output_path: str,
        label_ids: List[int],
        binary: bool = True
    ) -> bool:
        """
        Export mask for specific labels as NIfTI.
        
        Args:
            output_path: Output NIfTI path
            label_ids: List of label IDs to include
            binary: If True, output binary mask; else preserve label values
            
        Returns:
            True if successful
        """
        try:
            arr = self.data._get_3d_array(self.data.annotation_array)
            
            if binary:
                mask = np.isin(arr, label_ids).astype(np.float32)
            else:
                mask = np.where(np.isin(arr, label_ids), arr, 0).astype(np.float32)
            
            nifti_img = nib.Nifti1Image(mask, self.data.affine, self.data.nifti_header)
            nib.save(nifti_img, output_path)
            
            logger.info(f"Saved mask to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export mask: {e}")
            return False
    
    def export_volume_nifti(
        self,
        output_dir: str,
        include_image: bool = True,
        include_mask: bool = True,
        selected_labels: List[int] = None
    ) -> ExportResult:
        """
        Export current case as NIfTI volume(s).
        
        Args:
            output_dir: Output directory
            include_image: Export image volume
            include_mask: Export annotation mask
            selected_labels: If set, only include these labels in mask
            
        Returns:
            ExportResult
        """
        try:
            case_name = Path(self.data.current_image).stem
            if case_name.endswith('.nii'):
                case_name = case_name[:-4]
            
            exported = 0
            
            if include_image:
                img_path = os.path.join(output_dir, f"{case_name}_image.nii.gz")
                img_data = self.data._get_3d_array(self.data.image_array)
                nifti_img = nib.Nifti1Image(img_data, self.data.affine, self.data.nifti_header)
                nib.save(nifti_img, img_path)
                exported += 1
                logger.info(f"Exported image to {img_path}")
            
            if include_mask:
                mask_path = os.path.join(output_dir, f"{case_name}_mask.nii.gz")
                mask_data = self.data._get_3d_array(self.data.annotation_array)
                
                if selected_labels:
                    mask_data = np.where(np.isin(mask_data, selected_labels), mask_data, 0)
                
                nifti_mask = nib.Nifti1Image(mask_data.astype(np.float32), 
                                             self.data.affine, self.data.nifti_header)
                nib.save(nifti_mask, mask_path)
                exported += 1
                logger.info(f"Exported mask to {mask_path}")
            
            return ExportResult(
                success=True,
                total_exported=exported,
                failed=[],
                output_dir=output_dir,
                message=f"Exported {exported} NIfTI file(s) for {case_name}"
            )
            
        except Exception as e:
            logger.error(f"Failed to export NIfTI: {e}")
            return ExportResult(
                success=False,
                total_exported=0,
                failed=[str(e)],
                output_dir=output_dir,
                message=f"Export failed: {e}"
            )