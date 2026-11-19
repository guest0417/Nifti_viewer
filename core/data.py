"""
Data handling for NIfTI files.

Performance notes:
- Volumes are read once and kept in a small LRU cache (native dtype, so it is cheap);
  the next case is prefetched in a background thread while you look at the current one.
- Per-slice work is split into two caches so that changing window/level only redoes the
  intensity normalisation, and toggling overlays / opacity redoes neither.
- Volume statistics are computed in one percentile pass and cached per case.
"""
import os
import json
import logging
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, Future
import numpy as np
import nibabel as nib
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
from skimage.measure import label, regionprops

from config import ViewPlane, NormalizationMethod, ExportSettings
from utils.colors import prepare_colors
from utils.normalization import ImageNormalizer

logger = logging.getLogger(__name__)

CASE_CACHE_SIZE = 4      # loaded volumes kept in memory (native dtype)
SLICE_CACHE_SIZE = 64    # prepared slices kept per cache


class LRUCache:
    """Small thread-safe LRU cache."""

    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
        return None

    def put(self, key, value):
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self):
        with self._lock:
            self._data.clear()


class ImageList:
    """Handles iterating through images."""

    def __init__(self, images: List[str]):
        self.image_list = sorted(images) if images else []
        self.n = -1
        self.max = len(self.image_list)

    def next(self) -> str:
        self.n = (self.n + 1) % self.max if self.max > 0 else 0
        return self.image_list[self.n] if self.image_list else ""

    def prev(self) -> str:
        self.n = (self.n - 1) % self.max if self.max > 0 else 0
        return self.image_list[self.n] if self.image_list else ""

    def goto(self, index: int) -> str:
        if 0 <= index < self.max:
            self.n = index
        return self.image_list[self.n] if self.image_list else ""

    def current(self) -> str:
        if 0 <= self.n < self.max:
            return self.image_list[self.n]
        return ""

    def peek(self, offset: int) -> str:
        """Path `offset` steps away from the current one (wrapping), without moving."""
        if not self.image_list:
            return ""
        return self.image_list[(self.n + offset) % self.max]


@dataclass
class SliceData:
    """Data for a single slice view."""
    image: np.ndarray
    annotation: np.ndarray
    regions: list
    names_colors: List[Tuple[str, Tuple[int, int, int]]]
    obj_categories: List[int]
    layer_categories: List[int]
    labels: Optional[np.ndarray] = None  # connected-component label image matching `regions`


@dataclass
class _Case:
    """A loaded case. Arrays are in their native on-disk dtype."""
    image_raw: np.ndarray
    annotation: np.ndarray
    header: object
    affine: np.ndarray
    stats: Dict[str, float]


def get_nifti_basename(filepath: str) -> str:
    """
    Extract base name from NIfTI file path.
    Handles both .nii and .nii.gz extensions.

    Examples:
        'case001.nii.gz' -> 'case001'
        'case001.nii' -> 'case001'
        '/path/to/case001.nii.gz' -> 'case001'
    """
    basename = os.path.basename(filepath)
    if basename.endswith('.nii.gz'):
        return basename[:-7]
    elif basename.endswith('.nii'):
        return basename[:-4]
    return basename


def find_common_files(image_dir: str, annotations_dir: str) -> Tuple[List[str], List[str], Set[str]]:
    """
    Find NIfTI files that exist in both directories.

    Returns:
        Tuple of:
            - List of valid image file paths
            - List of corresponding annotation file paths
            - Set of base names that were excluded (only in one directory)
    """
    nifti_extensions = ('.nii', '.nii.gz')

    def index(directory):
        return {get_nifti_basename(f): os.path.join(directory, f)
                for f in os.listdir(directory) if f.endswith(nifti_extensions)}

    image_files = index(image_dir)
    annotation_files = index(annotations_dir)
    common_basenames = image_files.keys() & annotation_files.keys()

    only_in_images = image_files.keys() - common_basenames
    only_in_annotations = annotation_files.keys() - common_basenames
    excluded = only_in_images | only_in_annotations

    if excluded:
        logger.warning(f"Excluded {len(excluded)} files without matching pairs:")
        for name in sorted(excluded)[:10]:  # Show first 10
            location = "images only" if name in only_in_images else "annotations only"
            logger.warning(f"  - {name} ({location})")
        if len(excluded) > 10:
            logger.warning(f"  ... and {len(excluded) - 10} more")

    names = sorted(common_basenames)
    logger.info(f"Found {len(names)} matching image-annotation pairs")
    return [image_files[n] for n in names], [annotation_files[n] for n in names], excluded


def get_3d_array(arr: np.ndarray) -> np.ndarray:
    """Extract 3D array from potentially 2D or 4D+ data."""
    if arr.ndim == 3:
        return arr
    elif arr.ndim > 3:
        while arr.ndim > 3:
            arr = arr[..., 0]
        return arr
    elif arr.ndim == 2:
        return arr[:, :, np.newaxis]
    else:
        raise ValueError(f"Unsupported dimensions: {arr.ndim}")


def unique_labels(arr: np.ndarray) -> Set[int]:
    """Label values present in `arr` (fast O(n) path for small non-negative integers)."""
    if arr.size and np.issubdtype(arr.dtype, np.integer):
        lo, hi = int(arr.min()), int(arr.max())
        if lo >= 0 and hi < 1 << 16:
            return set(np.flatnonzero(np.bincount(arr.ravel(), minlength=hi + 1)).tolist())
    return set(np.unique(arr).astype(int).tolist())


class Data:
    """Handles all data operations."""

    def __init__(self, image_dir: str, annotations_dir: str, config_file: str = None):
        self.image_dir = image_dir
        self.annotations_dir = annotations_dir
        self.normalizer = ImageNormalizer()

        # Find common files between image and annotation directories
        valid_images, valid_annotations, self.excluded_files = find_common_files(
            image_dir, annotations_dir
        )

        if not valid_images:
            raise ValueError(
                f"No matching NIfTI files found between:\n"
                f"  Images: {image_dir}\n"
                f"  Annotations: {annotations_dir}\n"
                f"Ensure files have matching base names (e.g., case001.nii.gz in both)"
            )

        # Store the mapping for quick lookup
        self._image_to_annotation = dict(zip(valid_images, valid_annotations))

        self.images = ImageList(valid_images)

        # Caches
        self._case_cache = LRUCache(CASE_CACHE_SIZE)
        self._image_slice_cache = LRUCache(SLICE_CACHE_SIZE)       # normalised intensities
        self._annotation_slice_cache = LRUCache(SLICE_CACHE_SIZE)  # labels, regions, names
        self._loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nifti-prefetch")
        self._pending: Dict[str, Future] = {}
        self._pending_lock = threading.Lock()

        # Current state
        self.current_layer = 0
        self.current_plane = ViewPlane.AXIAL
        self.image_array = None
        self.annotation_array = None
        self.nifti_header = None
        self.affine = None
        self.current_image = ""
        self.current_annotation = ""
        self.max_layer = 0
        self._current_stats: Dict[str, float] = {}

        # Load or generate categories (before the first image so the label scan
        # and the first load don't compete)
        if config_file and os.path.exists(config_file):
            self.categories = self._load_categories(config_file)
            logger.info(f"Loaded {len(self.categories)} categories from config")
        else:
            self.categories = self._generate_categories()
            logger.info(f"Generated {len(self.categories)} categories from annotations")

        # Load first image
        self.next_image()

    def _load_categories(self, config_file: str) -> Dict[int, List]:
        """Load categories from JSON config."""
        with open(config_file, 'r') as f:
            data = json.load(f)

        categories = data.get("categories", [])
        colors = prepare_colors(len(categories), shuffle=False)

        return {
            cat["id"]: [cat["name"], colors[i]]
            for i, cat in enumerate(categories)
        }

    def _generate_categories(self) -> Dict[int, List]:
        """Generate categories by scanning all annotation files (in parallel)."""
        ann_files = list(self._image_to_annotation.values())
        logger.info(f"Scanning {len(ann_files)} annotation files...")

        def scan(path):
            try:
                return unique_labels(get_3d_array(np.asanyarray(nib.load(path).dataobj)))
            except Exception as e:
                logger.warning(f"Could not read {path}: {e}")
                return set()

        unique = set()
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            for labels_found in pool.map(scan, ann_files):
                unique |= labels_found

        unique.discard(0)  # Remove background
        sorted_labels = sorted(unique) or [1]

        colors = prepare_colors(len(sorted_labels), shuffle=False)
        return {
            label_id: [f"Label_{label_id}", colors[i]]
            for i, label_id in enumerate(sorted_labels)
        }

    def _get_3d_array(self, arr: np.ndarray) -> np.ndarray:
        """Extract 3D array from potentially 4D+ data."""
        return get_3d_array(arr)

    @staticmethod
    def _plane_slice(arr: np.ndarray, plane: ViewPlane, index: int) -> np.ndarray:
        if plane == ViewPlane.AXIAL:
            return arr[:, :, index]
        elif plane == ViewPlane.SAGITTAL:
            return arr[index, :, :]
        return arr[:, index, :]  # CORONAL

    def get_slice(self, plane: ViewPlane, index: int) -> np.ndarray:
        """Get image slice for given plane and index."""
        return self._plane_slice(get_3d_array(self.image_array), plane, index)

    def get_annotation_slice(self, plane: ViewPlane, index: int) -> np.ndarray:
        """Get annotation slice for given plane and index."""
        return self._plane_slice(get_3d_array(self.annotation_array), plane, index)

    def get_max_slice(self, plane: ViewPlane) -> int:
        """Get maximum slice index for given plane."""
        shape = get_3d_array(self.image_array).shape
        if plane == ViewPlane.AXIAL:
            return shape[2] - 1
        elif plane == ViewPlane.SAGITTAL:
            return shape[0] - 1
        return shape[1] - 1  # CORONAL

    def prepare_slice(self, obj_coloring: bool = False,
                      norm_method: NormalizationMethod = NormalizationMethod.PERCENTILE,
                      wc: float = None, ww: float = None,
                      plane: ViewPlane = None, layer: int = None,
                      use_cache: bool = True) -> SliceData:
        """Prepare slice data for display.

        The returned arrays may be shared with the cache: treat them as read-only.
        """
        plane = plane or self.current_plane
        layer = layer if layer is not None else self.current_layer
        case = self.current_image

        # Normalised image (depends on the intensity settings)
        img_key = (case, plane, layer, norm_method, wc, ww)
        image = self._image_slice_cache.get(img_key) if use_cache else None
        if image is None:
            img_slice = self.get_slice(plane, layer)
            # .T == np.flip(np.rot90(x, k=1), axis=0): display rows = original columns
            image = self.normalizer.normalize(img_slice, norm_method, wc, ww).T
            image.flags.writeable = False
            if use_cache:
                self._image_slice_cache.put(img_key, image)

        # Annotation analysis (independent of the intensity settings)
        ann_key = (case, plane, layer, obj_coloring)
        ann = self._annotation_slice_cache.get(ann_key) if use_cache else None
        if ann is None:
            ann = self._analyse_annotation(self.get_annotation_slice(plane, layer), obj_coloring)
            if use_cache:
                self._annotation_slice_cache.put(ann_key, ann)
        annotation, labels, regions, names_colors, obj_cats = ann

        return SliceData(
            image=image,
            annotation=annotation,
            regions=regions,
            names_colors=names_colors,
            obj_categories=obj_cats,
            layer_categories=sorted(set(obj_cats)),
            labels=labels,
        )

    def _analyse_annotation(self, ann_slice: np.ndarray, obj_coloring: bool):
        """Connected objects of one annotation slice, restricted to known categories."""
        annotation = ann_slice.astype(int).T  # same orientation as the image
        annotation.flags.writeable = False
        labels = label(annotation)
        all_regions = regionprops(labels)

        # Category of every connected component (all its pixels share one value)
        label_to_cat = np.zeros(len(all_regions) + 1, dtype=np.int64)
        label_to_cat[labels.ravel()] = annotation.ravel()

        obj_colors = prepare_colors(len(all_regions), shuffle=True)
        regions, names_colors, obj_cats = [], [], []
        for i, region in enumerate(all_regions):
            cat_id = int(label_to_cat[region.label])
            if cat_id in self.categories:  # objects of unknown categories are not shown
                name, cat_color = self.categories[cat_id]
                regions.append(region)
                names_colors.append((name, obj_colors[i] if obj_coloring else cat_color))
                obj_cats.append(cat_id)
        return annotation, labels, regions, names_colors, obj_cats

    # ------------------------------------------------------------------ loading

    def next_image(self) -> str:
        """Load next image."""
        return self._open(self.images.next())

    def previous_image(self) -> str:
        """Load previous image."""
        return self._open(self.images.prev())

    def goto_image(self, index: int) -> str:
        """Load image by index."""
        return self._open(self.images.goto(index))

    def _open(self, image_path: str) -> str:
        self.current_image = image_path
        self.current_annotation = self._image_to_annotation.get(
            image_path, image_path.replace(self.image_dir, self.annotations_dir)
        )
        self._load_arrays()
        # Warm up the next case while the user looks at this one
        self.prefetch(self.images.peek(1))
        return self.current_image

    def _read_case(self, image_path: str) -> _Case:
        """Read a case from disk (runs on the prefetch thread or the UI thread)."""
        ann_path = self._image_to_annotation.get(
            image_path, image_path.replace(self.image_dir, self.annotations_dir))
        nifti_img = nib.load(image_path)
        image_raw = np.asanyarray(nifti_img.dataobj)  # scaled values, native dtype
        annotation = np.asanyarray(nib.load(ann_path).dataobj)
        # float64 copy: same values as before, and avoids integer overflow in percentile
        stats = self.normalizer.get_statistics(get_3d_array(image_raw).astype(np.float64))
        return _Case(image_raw, annotation, nifti_img.header, nifti_img.affine, stats)

    def _get_case(self, image_path: str) -> _Case:
        case = self._case_cache.get(image_path)
        if case is not None:
            return case
        with self._pending_lock:
            future = self._pending.get(image_path)
        if future is not None:
            case = future.result()
        else:
            case = self._case_cache.get(image_path)  # prefetch may have just finished
            if case is None:
                case = self._read_case(image_path)
        self._case_cache.put(image_path, case)
        return case

    def prefetch(self, image_path: str):
        """Start loading `image_path` in the background (no-op if cached / in flight)."""
        if not image_path or self._case_cache.get(image_path) is not None:
            return
        with self._pending_lock:
            if image_path in self._pending:
                return

            def job():
                try:
                    case = self._read_case(image_path)
                    self._case_cache.put(image_path, case)
                    return case
                finally:
                    with self._pending_lock:
                        self._pending.pop(image_path, None)

            self._pending[image_path] = self._loader.submit(job)

    def _load_arrays(self):
        """Activate the current image and annotation arrays."""
        case = self._get_case(self.current_image)
        # float64 like nibabel's get_fdata(), so normalisation results are unchanged
        self.image_array = case.image_raw.astype(np.float64)
        self.annotation_array = case.annotation
        self.nifti_header = case.header
        self.affine = case.affine
        self._current_stats = case.stats
        self.max_layer = self.get_max_slice(self.current_plane)
        self.current_layer = min(self.current_layer, self.max_layer)

    def get_metadata(self) -> Dict[str, str]:
        """Get metadata from NIfTI header."""
        if self.nifti_header is None:
            return {}

        h = self.nifti_header
        return {
            "Original Dimensions": str(self.image_array.shape),
            "Working Dimensions": str(get_3d_array(self.image_array).shape),
            "Voxel Size": str(h.get_zooms()),
            "Data Type": str(h.get_data_dtype()),
            "Units": str(h.get_xyzt_units()),
            "Total Pairs": str(self.images.max),
            "Excluded Files": str(len(self.excluded_files)),
        }

    def get_statistics(self) -> Dict[str, float]:
        """Get image statistics (cached per case)."""
        return dict(self._current_stats)

    def get_histogram(self, bins: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """Get histogram data."""
        return self.normalizer.compute_histogram(get_3d_array(self.image_array), bins)

    def save_categories(self, output_path: str):
        """Save categories to JSON."""
        categories_list = [
            {"id": cat_id, "name": name}
            for cat_id, (name, _) in sorted(self.categories.items())
        ]
        with open(output_path, 'w') as f:
            json.dump({"categories": categories_list}, f, indent=2)
        logger.info(f"Saved categories to {output_path}")

    def export_label_mask(self, label_ids: List[int], output_path: str):
        """Export mask for specific labels."""
        arr = get_3d_array(self.annotation_array)
        mask = np.isin(arr, label_ids).astype(np.float32)
        nifti_img = nib.Nifti1Image(mask, self.affine, self.nifti_header)
        nib.save(nifti_img, output_path)
        logger.info(f"Saved mask to {output_path}")
