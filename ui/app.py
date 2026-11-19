"""
Main application window integrating all components.
Updated to use StatusBar and optimized CategoryObjectPanel.
"""
import os
import copy
import logging
import threading
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageDraw
from tkinter import filedialog, messagebox
from typing import Optional
from dataclasses import dataclass, field
from collections import deque
from typing import Set, Dict

from config import ViewPlane, NormalizationMethod, UIConfig, DEFAULT_UI_CONFIG
from core.data import Data, SliceData, LRUCache
from utils.regions import regions_from_mask
from augmentations.pipeline import create_nnunet_pipeline
from ui.theme import setup_theme
from ui.image_panel import ImagePanel
from ui.sidebar import Sidebar
from ui.statusbar import StatusBar
from ui.dialogs import MetadataDialog, ShortcutsDialog, ExportDialog, ProgressDialog, AboutDialog
from utils.drawing import draw_bboxes, mask_layer
from utils.export import SliceExporter, ExportResult

logger = logging.getLogger(__name__)

NORM_MAP = {
    "minmax": NormalizationMethod.MINMAX,
    "zscore": NormalizationMethod.ZSCORE,
    "window_level": NormalizationMethod.WINDOW_LEVEL,
    "histogram_eq": NormalizationMethod.HISTOGRAM_EQ,
    "clahe": NormalizationMethod.CLAHE,
    "percentile": NormalizationMethod.PERCENTILE,
    "nyul": NormalizationMethod.NYUL,
}


@dataclass
class ViewState:
    """Stores view state for undo/redo."""
    bboxes_on: bool = True
    labels_on: bool = True
    masks_on: bool = True
    mask_alpha: int = 128
    window_center: float = 127.5
    window_width: float = 255.0
    norm_method: str = "window_level"
    plane: ViewPlane = ViewPlane.AXIAL
    layer: int = 0
    aug_preview: bool = False
    hidden_categories: Set[int] = field(default_factory=set)
    hidden_objects_per_slice: Dict[tuple, Set[int]] = field(default_factory=dict)


class UndoRedoManager:
    """Manages undo/redo operations."""
    
    def __init__(self, max_size: int = 50):
        self.undo_stack: deque = deque(maxlen=max_size)
        self.redo_stack: deque = deque(maxlen=max_size)
    
    def save_state(self, state: ViewState):
        self.undo_stack.append(copy.deepcopy(state))
        self.redo_stack.clear()

    def undo(self, current: ViewState) -> Optional[ViewState]:
        if self.undo_stack:
            self.redo_stack.append(copy.deepcopy(current))
            return self.undo_stack.pop()
        return None

    def redo(self, current: ViewState) -> Optional[ViewState]:
        if self.redo_stack:
            self.undo_stack.append(copy.deepcopy(current))
            return self.redo_stack.pop()
        return None


class NiftiViewerApp(ctk.CTk):
    """Main application window."""
    
    def __init__(self, image_dir: str, annotations_dir: str,
                 config_file: str = None, ui_config: UIConfig = None):
        super().__init__()
        
        self.ui_config = ui_config or DEFAULT_UI_CONFIG
        setup_theme(self.ui_config)
        
        self.title(self.ui_config.window_title)
        self.geometry(f"{self.ui_config.window_size[0]}x{self.ui_config.window_size[1]}")
        self.minsize(*self.ui_config.min_window_size)
        
        # State management
        self.view_state = ViewState()
        self.undo_manager = UndoRedoManager()
        self._updating_display = False
        self._render_job = None        # pending after_idle render
        self._pending_blink = False
        self._aug_cache = LRUCache(8)  # augmented slices, keyed by slice + aug settings
        
        # Load data
        try:
            self.data = Data(image_dir, annotations_dir, config_file)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load data: {e}")
            self.destroy()
            return
        
        self.aug_pipeline = create_nnunet_pipeline()
        
        # Initialize exporter
        self.exporter = SliceExporter(self.data, self.aug_pipeline)
        
        # Cache
        self._current_slice: Optional[SliceData] = None
        self._current_image: Optional[Image.Image] = None
        
        # Build UI
        self._create_layout()
        self._create_menu()
        self._bind_shortcuts()
        self._setup_augmentation_controls()
        self._init_window_level()
        self._initial_display()
    
    def _initial_display(self):
        """Initial display after UI is fully constructed."""
        self.view_state.masks_on = True
        self.view_state.bboxes_on = True
        self.view_state.labels_on = True
        
        self.sidebar.view_controls.bbox_var.set(True)
        self.sidebar.view_controls.label_var.set(True)
        self.sidebar.view_controls.mask_var.set(True)
        
        try:
            self.sidebar.view_controls.norm_var.set(self.view_state.norm_method)
        except Exception:
            pass
        
        self._update_display(blink_case=True)
    
    def _create_layout(self):
        """Create main layout with sidebar, image panel, and status bar."""
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        
        # Sidebar
        self.sidebar = Sidebar(self, width=self.ui_config.sidebar_width)
        self.sidebar.grid(row=0, column=0, rowspan=2, sticky="nsw", padx=5, pady=5)
        
        # Connect callbacks
        self.sidebar.navigation.on_navigate = self._handle_navigation
        self.sidebar.view_controls.on_change = self._handle_view_change
        self.sidebar.aug_controls.on_change = self._handle_aug_change
        self.sidebar.objects_panel.on_select = self._handle_select
        self.sidebar.preview_var.trace_add("write", lambda *_: self._toggle_preview())
        self.sidebar.randomize_btn.configure(command=self._randomize_augmentation)
        
        # Main content
        content = ctk.CTkFrame(self)
        content.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=1)
        
        # Image panel
        self.image_panel = ImagePanel(content, on_zoom_change=self._on_zoom_change)
        self.image_panel.grid(row=0, column=0, sticky="nsew")
        
        # Status bar (new component)
        self.status_bar = StatusBar(content, height=32)
        self.status_bar.grid(row=1, column=0, sticky="ew", pady=(5, 0))
    
    def _create_menu(self):
        """Create application menu."""
        import tkinter as tk
        
        menubar = tk.Menu(self)
        self.configure(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Save Image", command=self._save_image, accelerator="Ctrl+S")
        file_menu.add_command(label="Export...", command=self._show_export_dialog, accelerator="Ctrl+E")
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit, accelerator="Ctrl+Q")
        
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Metadata", command=self._show_metadata, accelerator="Ctrl+I")
        view_menu.add_command(label="Reset View", command=self.image_panel.reset_view)
        view_menu.add_command(label="Fit to Window", command=self.image_panel.fit_to_window)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="Shortcuts", command=self._show_shortcuts, accelerator="F1")
        help_menu.add_command(label="About", command=self._show_about)
    
    def _bind_shortcuts(self):
        """Bind keyboard shortcuts."""
        bindings = {
            "<Left>": lambda e: self._handle_navigation("prev_image"),
            "<a>": lambda e: self._handle_navigation("prev_image"),
            "<Right>": lambda e: self._handle_navigation("next_image"),
            "<d>": lambda e: self._handle_navigation("next_image"),
            "<Up>": lambda e: self._handle_navigation("prev_layer"),
            "<w>": lambda e: self._handle_navigation("prev_layer"),
            "<Down>": lambda e: self._handle_navigation("next_layer"),
            "<s>": lambda e: self._handle_navigation("next_layer"),
            "<Alt-Key-1>": lambda e: self._set_plane("axial"),
            "<Alt-Key-2>": lambda e: self._set_plane("sagittal"),
            "<Alt-Key-3>": lambda e: self._set_plane("coronal"),
            "<b>": lambda e: self._toggle_overlay("bbox"),
            "<l>": lambda e: self._toggle_overlay("label"),
            "<m>": lambda e: self._toggle_overlay("mask"),
            "<space>": lambda e: self._toggle_all_overlays(),
            "<p>": lambda e: self._toggle_preview_shortcut(),
            "<r>": lambda e: self._randomize_augmentation(),
            "<Control-r>": lambda e: self._reset_augmentation(),
            "<Control-s>": lambda e: self._save_image(),
            "<Control-e>": lambda e: self._show_export_dialog(),
            "<Control-i>": lambda e: self._show_metadata(),
            "<Control-z>": lambda e: self._undo(),
            "<Control-y>": lambda e: self._redo(),
            "<Control-q>": lambda e: self.quit(),
            "<F1>": lambda e: self._show_shortcuts(),
        }
        for key, cmd in bindings.items():
            self.bind(key, cmd)
    
    def _setup_augmentation_controls(self):
        """Setup augmentation controls from pipeline."""
        self.sidebar.aug_controls.clear()
        self.sidebar.aug_controls.on_change = self._handle_aug_change
        
        aug_info = self.aug_pipeline.get_augmentation_info()
        by_category = {}
        for aug in aug_info:
            cat = aug.get("category", "other")
            by_category.setdefault(cat, []).append(aug)
        
        cat_colors = {
            "spatial": "#3B8ED0", "intensity": "#E07B39",
            "noise": "#7B68EE", "other": "#808080"
        }
        
        for category in ["spatial", "intensity", "noise", "other"]:
            if category not in by_category:
                continue
            
            self.sidebar.aug_controls.add_category(
                category, category.title(), cat_colors.get(category, "#808080")
            )
            
            for aug in by_category[category]:
                defaults = {}
                params = aug.get("parameters", {})
                for param, (min_v, max_v) in params.items():
                    defaults[param] = (min_v + max_v) / 2
                
                self.sidebar.aug_controls.add_augmentation(
                    category=category, aug_name=aug["name"],
                    display_name=aug["display_name"],
                    enabled=aug.get("enabled", True),
                    parameters=params if params else None,
                    defaults=defaults if defaults else None
                )
    
    def _init_window_level(self):
        """Initialize window/level from image statistics."""
        stats = self.data.get_statistics()
        wc = (stats['p1'] + stats['p99']) / 2
        ww = stats['p99'] - stats['p1']
        
        self.sidebar.view_controls.set_wl_range(stats['min'], stats['max'])
        self.sidebar.view_controls.set_wl(wc, ww)
        
        self.view_state.window_center = wc
        self.view_state.window_width = ww
    
    # Event Handlers
    
    def _handle_navigation(self, action: str, value=None):
        """Handle navigation events."""
        self._save_state()
        case_changed = False
        
        if action == "prev_image":
            self.data.previous_image()
            case_changed = True
        elif action == "next_image":
            self.data.next_image()
            case_changed = True
        elif action == "prev_layer":
            if self.data.current_layer > 0:
                self.data.current_layer -= 1
            else:
                self.data.previous_image()
                self.data.current_layer = self.data.max_layer
                case_changed = True
        elif action == "next_layer":
            if self.data.current_layer < self.data.max_layer:
                self.data.current_layer += 1
            else:
                self.data.next_image()
                self.data.current_layer = 0
                case_changed = True
        elif action == "slice":
            self.data.current_layer = int(value)
        elif action == "plane":
            self._set_plane(value)
            return
        
        if case_changed:
            self._init_window_level()
        
        self._update_display(blink_case=case_changed)
    
    def _handle_view_change(self, change_type: str, *args):
        """Handle view control changes."""
        self._save_state()
        
        if change_type == "wl":
            self.view_state.window_center = args[0]
            self.view_state.window_width = args[1]
        elif change_type == "norm":
            self.view_state.norm_method = args[0]
        elif change_type == "overlay":
            settings = args[0]
            self.view_state.bboxes_on = settings["bbox"]
            self.view_state.labels_on = settings["label"]
            self.view_state.masks_on = settings["mask"]
            self.view_state.mask_alpha = settings["alpha"]
        elif change_type == "auto_wl":
            stats = self.data.get_statistics()
            wc = (stats['p1'] + stats['p99']) / 2
            ww = stats['p99'] - stats['p1']
            self.sidebar.view_controls.set_wl(wc, ww)
            self.view_state.window_center = wc
            self.view_state.window_width = ww
        
        self._update_display()
    
    def _handle_aug_change(self, change_type: str, aug_name: str, value):
        """Handle augmentation control changes."""
        if change_type == "enable":
            self.aug_pipeline.set_enabled(aug_name, value)
            if not value:
                # When disabled, clear the apply flag
                self.aug_pipeline.set_apply_flag(aug_name, False)
            else:
                # When enabled, set apply flag so manual params take effect
                self.aug_pipeline.set_apply_flag(aug_name, True)
        
        elif change_type == "param":
            # Set the parameters
            for param_name, param_value in value.items():
                self.aug_pipeline.set_parameter(aug_name, param_name, param_value)
            
            if value and self.aug_pipeline.get_augmentation(aug_name).enabled:
                self.aug_pipeline.set_apply_flag(aug_name, True)
        
        # Update display if preview is on
        if self.view_state.aug_preview:
            self._update_display()
    
    def _on_zoom_change(self, zoom: float):
        """Handle zoom change - update status bar immediately."""
        self.status_bar.update_zoom(zoom)
    
    def _set_plane(self, plane_str: str):
        """Set view plane."""
        self._save_state()
        
        plane_map = {"axial": ViewPlane.AXIAL, "sagittal": ViewPlane.SAGITTAL, "coronal": ViewPlane.CORONAL}
        plane = plane_map.get(plane_str.lower())
        
        if plane:
            self.data.current_plane = plane
            self.data.max_layer = self.data.get_max_slice(plane)
            self.data.current_layer = min(self.data.current_layer, self.data.max_layer)
            self.sidebar.navigation.set_plane(plane_str)
            self._update_display()
    
    def _toggle_overlay(self, overlay_type: str):
        """Toggle specific overlay."""
        self._save_state()
        
        if overlay_type == "bbox":
            self.view_state.bboxes_on = not self.view_state.bboxes_on
            self.sidebar.view_controls.bbox_var.set(self.view_state.bboxes_on)
        elif overlay_type == "label":
            self.view_state.labels_on = not self.view_state.labels_on
            self.sidebar.view_controls.label_var.set(self.view_state.labels_on)
        elif overlay_type == "mask":
            self.view_state.masks_on = not self.view_state.masks_on
            self.sidebar.view_controls.mask_var.set(self.view_state.masks_on)
        
        self._update_display()
    
    def _toggle_all_overlays(self):
        """Toggle all overlays at once."""
        self._save_state()
        
        any_on = self.view_state.bboxes_on or self.view_state.labels_on or self.view_state.masks_on
        new_state = not any_on
        
        self.view_state.bboxes_on = new_state
        self.view_state.labels_on = new_state
        self.view_state.masks_on = new_state
        
        self.sidebar.view_controls.bbox_var.set(new_state)
        self.sidebar.view_controls.label_var.set(new_state)
        self.sidebar.view_controls.mask_var.set(new_state)
        
        self._update_display()
    
    def _toggle_preview_shortcut(self):
        """Toggle augmentation preview via shortcut."""
        self._save_state()
        self.view_state.aug_preview = not self.view_state.aug_preview
        self.sidebar.preview_var.set(self.view_state.aug_preview)
        self._update_display()
    
    def _toggle_preview(self):
        """Toggle augmentation preview."""
        self.view_state.aug_preview = self.sidebar.preview_var.get()
        self._update_display()
    
    def _randomize_augmentation(self):
        """Randomize augmentation parameters."""
        result = self.aug_pipeline.randomize()
        self._update_aug_controls_from_randomize(result)
        if self.view_state.aug_preview:
            self._update_display()
    
    def _update_aug_controls_from_randomize(self, randomize_result: dict):
        """Update UI controls based on randomize result."""
        for aug_name, data in randomize_result.items():
            if aug_name not in self.sidebar.aug_controls.controls:
                continue
            control = self.sidebar.aug_controls.controls[aug_name]
            if data["apply"] and data["params"]:
                for param_name, param_value in data["params"].items():
                    if param_name in control["params"]:
                        control["params"][param_name].set(param_value)
    
    def _reset_augmentation(self):
        """Reset augmentation to defaults."""
        self.aug_pipeline.reset_to_defaults()
        self._setup_augmentation_controls()
        self._update_display()
    
    def _get_slice_key(self) -> tuple:
        """Generate unique key for current slice."""
        case_name = os.path.basename(self.data.current_image)
        return (case_name, self.data.current_layer, self.data.current_plane.name)
    
    def _update_display(self, blink_case: bool = False):
        """Schedule a redraw of the main image.

        Rendering happens when Tk is idle, so a burst of events (slider drag, key
        repeat) produces one render with the final state instead of one per event.
        """
        self._pending_blink = self._pending_blink or blink_case
        if self._render_job is None:
            self._render_job = self.after_idle(self._render)

    def _render(self):
        """Render the current slice with overlays (runs from the idle queue)."""
        self._render_job = None
        blink_case, self._pending_blink = self._pending_blink, False
        if self._updating_display:
            return
        self._updating_display = True

        try:
            norm_method = NORM_MAP.get(self.view_state.norm_method, NormalizationMethod.PERCENTILE)
            slice_data = self.data.prepare_slice(
                obj_coloring=False, norm_method=norm_method,
                wc=self.view_state.window_center, ww=self.view_state.window_width
            )
            self._current_slice = slice_data

            display_img = slice_data.image  # uint8, read-only (cached)
            render_regions = slice_data.regions
            render_names_colors = slice_data.names_colors
            render_categories = slice_data.obj_categories
            render_labels = slice_data.labels

            # Apply augmentation if preview enabled
            if self.view_state.aug_preview and slice_data.annotation is not None:
                augmented = self._augment_slice(slice_data, norm_method)
                if augmented is not None:
                    display_img, render_labels, render_regions, render_names_colors, render_categories = augmented

            base = Image.fromarray(display_img, mode="L").convert("RGBA")

            # Objects hidden via the Objects panel
            slice_key = self._get_slice_key()
            hidden_objects = self.view_state.hidden_objects_per_slice.get(slice_key, set())
            hidden_categories = self.view_state.hidden_categories
            ignore = [cat_id in hidden_categories or i in hidden_objects
                      for i, cat_id in enumerate(render_categories)]

            if self.view_state.masks_on and render_regions:
                layer = mask_layer(render_labels, render_regions, render_names_colors,
                                   ignore, self.view_state.mask_alpha)
            else:
                layer = Image.new("RGBA", base.size, (255, 255, 255, 0))

            if (self.view_state.bboxes_on or self.view_state.labels_on) and render_regions:
                draw_bboxes(ImageDraw.Draw(layer), render_regions, self.view_state.labels_on,
                            render_names_colors, ignore,
                            width=1 if self.view_state.bboxes_on else 0, label_size=12)

            composed = Image.alpha_composite(base, layer)
            self._current_image = composed

            self.image_panel.set_image(composed)
            self._update_sidebar(slice_data)
            self._update_status_bar(blink_case)

        finally:
            self._updating_display = False

    def _augment_slice(self, slice_data: SliceData, norm_method):
        """Augmented (image uint8, labels, regions, names_colors, categories), or None
        if no augmentation applies. Cached per slice + augmentation settings."""
        aug_values = self.sidebar.aug_controls.get_all_values()
        for aug_name, values in aug_values.items():
            self.aug_pipeline.set_enabled(aug_name, values["enabled"])
            for param_name, value in values["params"].items():
                self.aug_pipeline.set_parameter(aug_name, param_name, value)

        state = self.aug_pipeline.get_state()
        key = repr((self.data.current_image, self.data.current_plane, self.data.current_layer,
                    norm_method, self.view_state.window_center, self.view_state.window_width,
                    sorted(state.enabled_augmentations.items()), sorted(state.apply_flags.items()),
                    sorted((k, sorted(v.items())) for k, v in state.parameters.items())))
        cached = self._aug_cache.get(key)
        if cached is not None:
            return cached or None

        result = self.aug_pipeline.apply(slice_data.image.astype(np.float64),
                                         slice_data.annotation.copy(), use_fixed_params=True)
        augmented = ()
        if result.applied:
            image = np.clip(result.image, 0, 255).astype(np.uint8)
            if result.mask is not None:
                labels, regions, names_colors, categories = regions_from_mask(
                    result.mask, self.data.categories)
            else:
                labels, regions, names_colors, categories = (
                    slice_data.labels, slice_data.regions, slice_data.names_colors,
                    slice_data.obj_categories)
            augmented = (image, labels, regions, names_colors, categories)
        self._aug_cache.put(key, augmented)
        return augmented or None
    
    def _update_sidebar(self, slice_data: SliceData):
        """Update sidebar panels."""
        # Navigation counters
        self.sidebar.navigation.update_counters(
            self.data.images.n + 1, self.data.images.max,
            self.data.current_layer + 1, self.data.max_layer + 1
        )
        
        # Categories and objects
        categories = [
            (cat_id, self.data.categories[cat_id][0], self.data.categories[cat_id][1])
            for cat_id in slice_data.layer_categories
            if cat_id in self.data.categories
        ]
        
        objects = [
            (i, slice_data.names_colors[i][0], slice_data.names_colors[i][1])
            for i in range(len(slice_data.names_colors))
        ]
        
        panel = self.sidebar.objects_panel
        saved_callback = panel.on_select
        panel.on_select = None
        
        try:
            panel.set_categories(categories)
            panel.set_objects(objects)
            
            # Apply hidden state
            slice_key = self._get_slice_key()
            hidden_objects = self.view_state.hidden_objects_per_slice.get(slice_key, set())
            panel.apply_hidden_state(self.view_state.hidden_categories, hidden_objects)
            
        finally:
            panel.on_select = saved_callback
    
    def _update_status_bar(self, blink_case: bool = False):
        """Update status bar with current state."""
        case_name = os.path.basename(self.data.current_image)
        
        self.status_bar.update_all(
            case_name=case_name,
            plane=self.data.current_plane.name,
            layer=(self.data.current_layer + 1, self.data.max_layer + 1),
            objects=len(self._current_slice.regions) if self._current_slice else 0,
            wl=(self.view_state.window_width, self.view_state.window_center),
            zoom=self.image_panel.get_zoom(),
            aug_enabled=self.view_state.aug_preview,
            blink_case=blink_case
        )
    
    def _handle_select(self, selected: list):
        """Handle user selection changes."""
        if self._updating_display:
            return
        
        panel = self.sidebar.objects_panel
        
        all_categories = {w["cat_id"] for w in panel._category_widgets}
        selected_categories = set(panel.get_selected_categories())
        
        all_objects = {w["obj_idx"] for w in panel._object_widgets}
        selected_objects = set(panel.get_selected_objects())
        
        self.view_state.hidden_categories = all_categories - selected_categories
        
        slice_key = self._get_slice_key()
        hidden_objects = all_objects - selected_objects
        
        if hidden_objects:
            self.view_state.hidden_objects_per_slice[slice_key] = hidden_objects
        else:
            self.view_state.hidden_objects_per_slice.pop(slice_key, None)
        
        self._save_state()
        self._update_display()
    
    # State Management
    
    def _save_state(self):
        self.undo_manager.save_state(self.view_state)  # save_state deep-copies
    
    def _undo(self):
        state = self.undo_manager.undo(self.view_state)
        if state:
            self._apply_state(state)
    
    def _redo(self):
        state = self.undo_manager.redo(self.view_state)
        if state:
            self._apply_state(state)
    
    def _apply_state(self, state: ViewState):
        self.view_state = state
        
        self.sidebar.view_controls.bbox_var.set(state.bboxes_on)
        self.sidebar.view_controls.label_var.set(state.labels_on)
        self.sidebar.view_controls.mask_var.set(state.masks_on)
        self.sidebar.view_controls.mask_alpha.set(state.mask_alpha)
        self.sidebar.view_controls.set_wl(state.window_center, state.window_width)
        self.sidebar.view_controls.norm_var.set(state.norm_method)
        self.sidebar.preview_var.set(state.aug_preview)
        
        self.data.current_plane = state.plane
        self.data.current_layer = state.layer
        self.sidebar.navigation.set_plane(state.plane.name.lower())
        
        self._update_display()
    
    # Dialogs
    
    def _show_metadata(self):
        MetadataDialog(self, self.data.get_metadata(), self.data.get_statistics())
    
    def _show_shortcuts(self):
        ShortcutsDialog(self)
    
    def _show_about(self):
        AboutDialog(self)
    
    def _show_export_dialog(self):
        def do_export(settings):
            output_dir = filedialog.askdirectory(title="Select Output Directory")
            if output_dir:
                self._run_export(output_dir, settings)
        ExportDialog(self, self.data.categories, do_export)
    
    def _run_export(self, output_dir: str, settings):
        """Run export with progress dialog."""
        progress = ProgressDialog(self, "Exporting...")
        
        def progress_callback(value: float, message: str):
            # Schedule UI update on main thread
            self.after(0, lambda: progress.update_progress(value, message))
        
        def export_thread():
            try:
                if settings.format == 'nifti':
                    # Export as NIfTI volume
                    result = self.exporter.export_volume_nifti(
                        output_dir,
                        include_image=True,
                        include_mask=settings.include_annotations,
                        selected_labels=settings.selected_labels if settings.selected_labels else None
                    )
                else:
                    # Export slices as images
                    result = self.exporter.export_all_slices(
                        output_dir,
                        settings,
                        self.view_state,
                        plane=self.data.current_plane,
                        progress_callback=progress_callback
                    )
                
                # Show completion on main thread
                self.after(0, lambda: self._export_complete(progress, result))
                
            except Exception as e:
                logger.exception(f"Export error: {e}")
                self.after(0, lambda: self._export_error(progress, str(e)))
        
        threading.Thread(target=export_thread, daemon=True).start()
    
    def _export_complete(self, progress: ProgressDialog, result: ExportResult):
        """Handle export completion."""
        if result.success:
            progress.complete(result.message)
            logger.info(result.message)
        else:
            progress.complete(f"Export completed with {len(result.failed)} errors")
            if result.failed:
                logger.warning(f"Failed exports: {result.failed[:10]}")  # Log first 10
    
    def _export_error(self, progress: ProgressDialog, error: str):
        """Handle export error."""
        progress.complete(f"Export failed: {error}")
        messagebox.showerror("Export Error", f"Export failed:\n{error}")
    
    def _export_slices(self, output_dir: str, settings):
        """Legacy method - redirects to _run_export."""
        self._run_export(output_dir, settings)
    
    def _save_image(self):
        if self._current_image is None:
            return
        
        init_name = os.path.basename(self.data.current_image).rsplit('.', 1)[0]
        filename = f"{init_name}_layer{self.data.current_layer}.png"
        
        path = filedialog.asksaveasfilename(
            initialfile=filename,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All", "*.*")],
            defaultextension=".png"
        )
        
        if path:
            self._current_image.save(path)
            logger.info(f"Saved image to {path}")