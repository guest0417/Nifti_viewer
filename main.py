#!/usr/bin/env python3
"""
NIfTI Viewer with nnU-Net Augmentation Preview

A modern medical image viewer built with CustomTkinter featuring:
- Multi-planar viewing (Axial, Sagittal, Coronal)
- nnU-Net v2 augmentation preview
- Window/Level and normalization controls
- Category/Object visualization
- Export capabilities

Usage:
    python main.py -i /path/to/images -a /path/to/annotations [-c categories.json]
    python main.py  # Opens folder selection dialog

Dedication:
    For Leng Sut, my beloved—whose support and encouragement made this possible.
"""
import argparse
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def check_dependencies():
    """Check that required packages are installed."""
    missing = []
    
    required = {
        'customtkinter': 'customtkinter',
        'nibabel': 'nibabel',
        'numpy': 'numpy',
        'PIL': 'Pillow',
        'scipy': 'scipy',
        'skimage': 'scikit-image',
    }
    
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    
    if missing:
        logger.error(
            f"Missing required packages: {', '.join(missing)}\n"
            f"Install with: pip install {' '.join(missing)}"
        )
        sys.exit(1)


def validate_paths(image_dir: str, annotations_dir: str) -> bool:
    """Validate input directories exist and contain NIfTI files."""
    img_path = Path(image_dir)
    ann_path = Path(annotations_dir)
    
    if not img_path.exists():
        logger.error(f"Image directory does not exist: {image_dir}")
        return False
    
    if not ann_path.exists():
        logger.error(f"Annotations directory does not exist: {annotations_dir}")
        return False
    
    # Check for NIfTI files
    nifti_extensions = ('.nii', '.nii.gz')
    
    img_files = [f for f in img_path.iterdir() 
                 if f.suffix in nifti_extensions or f.name.endswith('.nii.gz')]
    
    if not img_files:
        logger.error(f"No NIfTI files found in: {image_dir}")
        return False
    
    ann_files = [f for f in ann_path.iterdir()
                 if f.suffix in nifti_extensions or f.name.endswith('.nii.gz')]
    
    if not ann_files:
        logger.error(f"No NIfTI files found in: {annotations_dir}")
        return False
    
    logger.info(f"Found {len(img_files)} images and {len(ann_files)} annotations")
    return True


def get_paths_from_dialog():
    """Show startup dialog to get folder paths."""
    # Import here to avoid loading CTk before dependency check
    from ui.dialogs import StartupDialog
    
    result = StartupDialog.get_folders()
    
    if result is None:
        logger.info("User cancelled folder selection")
        return None, None, None
    
    return result


def has_path_arguments(args) -> bool:
    """Check if required path arguments were provided."""
    return args.images is not None and args.annotations is not None


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="NIfTI Viewer with nnU-Net Augmentation Preview",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage with CLI arguments
    python main.py -i ./images -a ./annotations
    
    # With custom categories
    python main.py -i ./images -a ./annotations -c categories.json
    
    # Launch with folder selection dialog (no arguments)
    python main.py
    
    # Verbose logging
    python main.py -i ./images -a ./annotations -v

Keyboard Shortcuts:
    Arrow keys / WASD  - Navigate images and slices
    1 / 2 / 3          - Switch view planes
    B / L / M          - Toggle overlays
    P                  - Toggle augmentation preview
    R                  - Randomize augmentation
    Ctrl+S             - Save current image
    F1                 - Show all shortcuts
        """
    )
    
    parser.add_argument(
        "-i", "--images",
        default=None,
        help="Directory containing NIfTI image files"
    )
    parser.add_argument(
        "-a", "--annotations",
        default=None,
        help="Directory containing NIfTI annotation/segmentation files"
    )
    parser.add_argument(
        "-c", "--categories",
        default=None,
        help="JSON file with category definitions (optional)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--theme",
        choices=["dark", "light", "system"],
        default="dark",
        help="UI theme (default: dark)"
    )
    
    args = parser.parse_args()
    
    # Set log level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check dependencies first
    check_dependencies()
    
    # Determine paths - from CLI or dialog
    if has_path_arguments(args):
        # Use CLI arguments
        image_dir = args.images
        annotations_dir = args.annotations
        categories_file = args.categories
        logger.info("Using paths from command line arguments")
    else:
        # No CLI paths provided - show dialog
        logger.info("No path arguments provided, launching folder selection dialog...")
        image_dir, annotations_dir, categories_file = get_paths_from_dialog()
        
        if image_dir is None:
            # User cancelled
            logger.info("Exiting - no folders selected")
            sys.exit(0)
    
    # Validate paths
    if not validate_paths(image_dir, annotations_dir):
        sys.exit(1)
    
    # Validate categories file if provided
    if categories_file:
        cat_path = Path(categories_file)
        if not cat_path.exists():
            logger.error(f"Categories file not found: {categories_file}")
            sys.exit(1)
    
    # Import after dependency check
    from config import UIConfig
    from ui.app import NiftiViewerApp
    
    # Configure UI
    ui_config = UIConfig(appearance_mode=args.theme)
    
    # Launch application
    logger.info("Starting NIfTI Viewer...")
    logger.info(f"  Images: {image_dir}")
    logger.info(f"  Annotations: {annotations_dir}")
    if categories_file:
        logger.info(f"  Categories: {categories_file}")
    
    try:
        app = NiftiViewerApp(
            image_dir=image_dir,
            annotations_dir=annotations_dir,
            config_file=categories_file,
            ui_config=ui_config
        )
        app.mainloop()
    except Exception as e:
        logger.exception(f"Application error: {e}")
        sys.exit(1)
    
    logger.info("Application closed")


if __name__ == "__main__":
    main()