"""CustomTkinter UI components."""
from .app import NiftiViewerApp
from .image_panel import ImagePanel
from .sidebar import Sidebar
from .controls import AugmentationControlPanel, ViewControlPanel
from .dialogs import MetadataDialog, ShortcutsDialog, ExportDialog
from .statusbar import BlinkingLabel
from .theme import setup_theme

__all__ = [
    "NiftiViewerApp",
    "ImagePanel",
    "Sidebar",
    "AugmentationControlPanel",
    "ViewControlPanel",
    "MetadataDialog",
    "ShortcutsDialog",
    "ExportDialog",
    "setup_theme",
    "BlinkingLabel"
]