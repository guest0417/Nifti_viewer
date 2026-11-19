"""
Sidebar panels for category/object selection and augmentation controls.
Optimized version with cleaner architecture and better performance.
"""
import customtkinter as ctk
from typing import Callable, List, Dict, Set, Tuple, Optional
from dataclasses import dataclass, field
from ui.controls import AugmentationControlPanel, ViewControlPanel


@dataclass
class SelectionState:
    """Encapsulates selection state for categories and objects."""
    selected_categories: Set[int] = field(default_factory=set)
    selected_objects: Set[int] = field(default_factory=set)
    category_to_objects: Dict[int, Set[int]] = field(default_factory=dict)
    object_to_category: Dict[int, int] = field(default_factory=dict)
    
    def clear(self):
        """Clear all selections and mappings."""
        self.selected_categories.clear()
        self.selected_objects.clear()
        self.category_to_objects.clear()
        self.object_to_category.clear()
    
    def select_all_categories(self, cat_ids: Set[int]):
        """Select all categories."""
        self.selected_categories = cat_ids.copy()
    
    def select_all_objects(self, obj_ids: Set[int]):
        """Select all objects."""
        self.selected_objects = obj_ids.copy()
    
    def toggle_category(self, cat_id: int) -> bool:
        """Toggle category, return new state (True=selected)."""
        if cat_id in self.selected_categories:
            self.selected_categories.discard(cat_id)
            # Deselect all objects in this category
            for obj_id in self.category_to_objects.get(cat_id, set()):
                self.selected_objects.discard(obj_id)
            return False
        else:
            self.selected_categories.add(cat_id)
            # Select all objects in this category
            for obj_id in self.category_to_objects.get(cat_id, set()):
                self.selected_objects.add(obj_id)
            return True
    
    def toggle_object(self, obj_id: int) -> bool:
        """Toggle object, update parent category, return new state."""
        if obj_id in self.selected_objects:
            self.selected_objects.discard(obj_id)
            selected = False
        else:
            self.selected_objects.add(obj_id)
            selected = True
        
        # Update parent category
        cat_id = self.object_to_category.get(obj_id)
        if cat_id is not None:
            self._sync_category_from_objects(cat_id)
        
        return selected
    
    def _sync_category_from_objects(self, cat_id: int):
        """Sync category selection based on its objects."""
        objects = self.category_to_objects.get(cat_id, set())
        if not objects:
            self.selected_categories.discard(cat_id)
            return
        
        any_selected = any(obj in self.selected_objects for obj in objects)
        if any_selected:
            self.selected_categories.add(cat_id)
        else:
            self.selected_categories.discard(cat_id)
    
    def sync_all_categories(self):
        """Sync all categories based on their objects."""
        for cat_id in self.category_to_objects:
            self._sync_category_from_objects(cat_id)


class CategoryObjectPanel(ctk.CTkFrame):
    """
    Optimized panel for category/object selection.
    
    Design improvements:
    - Separated state management into SelectionState dataclass
    - Reduced widget creation/destruction with pooling concept
    - Cleaner event handling with debouncing
    - More efficient bulk operations
    """
    
    CHECKMARK = "✓"
    EMPTY = " "
    
    def __init__(self, master, on_select: Callable[[List[int]], None] = None, **kwargs):
        super().__init__(master, **kwargs)
        
        self.on_select = on_select
        self.state = SelectionState()

        # Visible rows (the app reads these) and the reusable row pools behind them.
        # Creating/destroying CTk widgets is slow, so rows are reconfigured instead.
        self._category_widgets: List[Dict] = []
        self._object_widgets: List[Dict] = []
        self._category_pool: List[Dict] = []
        self._object_pool: List[Dict] = []

        # Prevent recursive updates
        self._updating = False
        self._pending_notify = False

        # Build UI
        self._build_ui()
    
    def _build_ui(self):
        """Build the panel UI."""
        # Categories section
        cat_header = ctk.CTkFrame(self, fg_color="transparent")
        cat_header.pack(fill="x", padx=5, pady=(5, 2))
        
        ctk.CTkLabel(
            cat_header, text="Categories",
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left")
        
        ctk.CTkButton(
            cat_header, text="All", width=40,
            command=self._select_all_categories
        ).pack(side="right", padx=2)
        
        ctk.CTkButton(
            cat_header, text="None", width=40,
            command=self._deselect_all_categories
        ).pack(side="right", padx=2)
        
        self._category_frame = ctk.CTkScrollableFrame(self, height=150)
        self._category_frame.pack(fill="x", padx=5, pady=5)
        
        # Objects section
        obj_header = ctk.CTkFrame(self, fg_color="transparent")
        obj_header.pack(fill="x", padx=5, pady=(10, 2))
        
        ctk.CTkLabel(
            obj_header, text="Objects",
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left")
        
        ctk.CTkButton(
            obj_header, text="All", width=40,
            command=self._select_all_objects
        ).pack(side="right", padx=2)
        
        ctk.CTkButton(
            obj_header, text="None", width=40,
            command=self._deselect_all_objects
        ).pack(side="right", padx=2)
        
        self._object_frame = ctk.CTkScrollableFrame(self, height=150)
        self._object_frame.pack(fill="x", padx=5, pady=5)
    
    def _create_item_widget(self, parent, click_handler: Callable) -> Dict:
        """Create an (empty) list row; `_fill_row` sets its id, name and colour."""
        row: Dict = {"id": None, "text": None, "hex_color": None, "selected": None}

        frame = ctk.CTkFrame(parent, fg_color="transparent")

        check_label = ctk.CTkLabel(
            frame, text=self.EMPTY, width=20,
            font=ctk.CTkFont(weight="bold", size=14)
        )
        check_label.pack(side="left")

        color_box = ctk.CTkFrame(frame, width=16, height=16)
        color_box.pack(side="left", padx=(0, 5))
        color_box.pack_propagate(False)

        name_label = ctk.CTkLabel(frame, text="", anchor="w", cursor="hand2")
        name_label.pack(side="left", fill="x", expand=True)

        # The row is reused for other items, so look its id up at click time
        name_label.bind("<Button-1>", lambda e, r=row: click_handler(r["id"]))

        row.update(frame=frame, check=check_label, color=color_box, name=name_label)
        return row

    @staticmethod
    def _fill_row(row: Dict, item_id: int, name: str, color: Tuple[int, int, int]):
        """Point a row at a new item, reconfiguring only what changed."""
        hex_color = '#{:02x}{:02x}{:02x}'.format(*color)
        text = f"{item_id}: {name}"
        if row["text"] != text:
            row["name"].configure(text=text)
            row["text"] = text
        if row["hex_color"] != hex_color:
            row["color"].configure(fg_color=hex_color)
            row["hex_color"] = hex_color
        row["id"] = item_id

    def _sync_rows(self, pool: List[Dict], visible: List[Dict], parent,
                   items, click_handler: Callable):
        """Show one pooled row per item (creating rows only when the pool is too small)."""
        n_shown_before = len(visible)
        while len(pool) < len(items):
            pool.append(self._create_item_widget(parent, click_handler))
        for row, (item_id, name, color) in zip(pool, items):
            self._fill_row(row, item_id, name, color)
        # Rows past the old count were hidden (or new): pack them, in order, at the end
        for row in pool[n_shown_before:len(items)]:
            row["frame"].pack(fill="x", pady=1)
        for row in pool[len(items):n_shown_before]:
            row["frame"].pack_forget()
        visible[:] = pool[:len(items)]

    def set_categories(self, categories: List[Tuple[int, str, Tuple[int, int, int]]]):
        """
        Set category list.

        Args:
            categories: List of (cat_id, name, rgb_color) tuples
        """
        self._sync_rows(self._category_pool, self._category_widgets, self._category_frame,
                        categories, self._on_category_click)
        self.state.category_to_objects.clear()
        for row in self._category_widgets:
            row["cat_id"] = row["id"]
            self.state.category_to_objects[row["id"]] = set()

    def set_objects(self, objects: List[Tuple[int, str, Tuple[int, int, int]]]):
        """
        Set object list and build category relationships.

        Args:
            objects: List of (obj_idx, name, rgb_color) tuples
        """
        self._sync_rows(self._object_pool, self._object_widgets, self._object_frame,
                        objects, self._on_object_click)
        self.state.object_to_category.clear()

        # Map object to category via color
        color_to_cat = {w["hex_color"]: w["cat_id"] for w in self._category_widgets}
        for row in self._object_widgets:
            obj_idx = row["id"]
            cat_id = color_to_cat.get(row["hex_color"])
            row["obj_idx"] = obj_idx
            row["cat_id"] = cat_id
            if cat_id is not None:
                self.state.object_to_category[obj_idx] = cat_id
                self.state.category_to_objects[cat_id].add(obj_idx)
    
    def _on_category_click(self, cat_id: int):
        """Handle category click."""
        if self._updating:
            return
        
        self._updating = True
        try:
            self.state.toggle_category(cat_id)
            self._refresh_visuals()
        finally:
            self._updating = False
        
        self._notify()
    
    def _on_object_click(self, obj_idx: int):
        """Handle object click."""
        if self._updating:
            return
        
        self._updating = True
        try:
            self.state.toggle_object(obj_idx)
            self._refresh_visuals()
        finally:
            self._updating = False
        
        self._notify()
    
    def _refresh_visuals(self):
        """Update the check marks; only rows whose state changed are reconfigured."""
        for rows, selected_ids in ((self._category_widgets, self.state.selected_categories),
                                   (self._object_widgets, self.state.selected_objects)):
            for w in rows:
                selected = w["id"] in selected_ids
                if w["selected"] == selected:
                    continue
                w["selected"] = selected
                w["check"].configure(
                    text=self.CHECKMARK if selected else self.EMPTY,
                    text_color="#4CAF50" if selected else "gray50"
                )
                w["name"].configure(
                    text_color=("gray10", "gray90") if selected else ("gray60", "gray40")
                )
    
    def _notify(self):
        """Notify callback of selection change."""
        if self.on_select:
            self.on_select(list(self.state.selected_objects))
    
    def _select_all_categories(self):
        """Select all categories and objects."""
        if self._updating:
            return
        
        self._updating = True
        try:
            all_cats = {w["cat_id"] for w in self._category_widgets}
            all_objs = {w["obj_idx"] for w in self._object_widgets}
            self.state.select_all_categories(all_cats)
            self.state.select_all_objects(all_objs)
            self._refresh_visuals()
        finally:
            self._updating = False
        
        self._notify()
    
    def _deselect_all_categories(self):
        """Deselect all categories and objects."""
        if self._updating:
            return
        
        self._updating = True
        try:
            self.state.selected_categories.clear()
            self.state.selected_objects.clear()
            self._refresh_visuals()
        finally:
            self._updating = False
        
        self._notify()
    
    def _select_all_objects(self):
        """Select all objects and sync categories."""
        if self._updating:
            return
        
        self._updating = True
        try:
            all_objs = {w["obj_idx"] for w in self._object_widgets}
            self.state.select_all_objects(all_objs)
            self.state.sync_all_categories()
            self._refresh_visuals()
        finally:
            self._updating = False
        
        self._notify()
    
    def _deselect_all_objects(self):
        """Deselect all objects and sync categories."""
        if self._updating:
            return
        
        self._updating = True
        try:
            self.state.selected_objects.clear()
            self.state.sync_all_categories()
            self._refresh_visuals()
        finally:
            self._updating = False
        
        self._notify()
    
    # Public API for external state management
    
    def get_selected_categories(self) -> List[int]:
        """Get currently selected category IDs."""
        return list(self.state.selected_categories)
    
    def get_selected_objects(self) -> List[int]:
        """Get currently selected object indices."""
        return list(self.state.selected_objects)
    
    def get_unselected_indices(self) -> List[int]:
        """Get indices of unselected objects."""
        return [w["obj_idx"] for w in self._object_widgets 
                if w["obj_idx"] not in self.state.selected_objects]
    
    def set_selection_state(self, selected_cats: Set[int], selected_objs: Set[int]):
        """
        Restore selection state from external source.
        Used for undo/redo and slice navigation.
        """
        if self._updating:
            return
        
        self._updating = True
        try:
            self.state.selected_categories = selected_cats.copy()
            self.state.selected_objects = selected_objs.copy()
            self._refresh_visuals()
        finally:
            self._updating = False
    
    def apply_hidden_state(self, hidden_categories: Set[int], hidden_objects: Set[int]):
        """
        Apply hidden state - select everything NOT in hidden sets.
        """
        if self._updating:
            return
        
        self._updating = True
        try:
            # Categories: select those not hidden
            all_cats = {w["cat_id"] for w in self._category_widgets}
            self.state.selected_categories = all_cats - hidden_categories
            
            # Objects: select those not hidden AND whose category is not hidden
            self.state.selected_objects.clear()
            for w in self._object_widgets:
                obj_idx = w["obj_idx"]
                cat_id = w.get("cat_id")
                
                cat_visible = cat_id not in hidden_categories if cat_id else True
                obj_visible = obj_idx not in hidden_objects
                
                if cat_visible and obj_visible:
                    self.state.selected_objects.add(obj_idx)
            
            self._refresh_visuals()
        finally:
            self._updating = False


class NavigationPanel(ctk.CTkFrame):
    """Panel for image/slice navigation (simplified - case name moved to StatusBar)."""
    
    def __init__(self, master, on_navigate: Callable = None, **kwargs):
        super().__init__(master, **kwargs)
        
        self.on_navigate = on_navigate
        
        # Image navigation
        img_frame = ctk.CTkFrame(self, fg_color="transparent")
        img_frame.pack(fill="x", padx=5, pady=5)
        
        ctk.CTkButton(
            img_frame, text="◀ Prev",
            width=80,
            command=lambda: self._navigate("prev_image")
        ).pack(side="left", padx=2)
        
        self.image_counter = ctk.CTkLabel(img_frame, text="0 / 0")
        self.image_counter.pack(side="left", expand=True)
        
        ctk.CTkButton(
            img_frame, text="Next ▶",
            width=80,
            command=lambda: self._navigate("next_image")
        ).pack(side="right", padx=2)
        
        # Slice navigation
        slice_frame = ctk.CTkFrame(self, fg_color="transparent")
        slice_frame.pack(fill="x", padx=5, pady=5)
        
        ctk.CTkLabel(slice_frame, text="Slice:").pack(side="left", padx=5)
        
        self.slice_slider = ctk.CTkSlider(
            slice_frame, from_=0, to=100,
            command=self._on_slice_change
        )
        self.slice_slider.pack(side="left", fill="x", expand=True, padx=5)
        
        self.slice_label = ctk.CTkLabel(slice_frame, text="0 / 0", width=60)
        self.slice_label.pack(side="right", padx=5)
        
        # View plane selection
        plane_frame = ctk.CTkFrame(self, fg_color="transparent")
        plane_frame.pack(fill="x", padx=5, pady=5)
        
        ctk.CTkLabel(plane_frame, text="View:").pack(side="left", padx=5)
        
        self.plane_var = ctk.StringVar(value="axial")
        
        for plane in ["Axial", "Sagittal", "Coronal"]:
            ctk.CTkRadioButton(
                plane_frame, text=plane[:3],
                variable=self.plane_var,
                value=plane.lower(),
                command=self._on_plane_change,
                width=65
            ).pack(side="left", padx=5)
    
    def _navigate(self, action: str):
        if self.on_navigate:
            self.on_navigate(action)
    
    def _on_slice_change(self, value):
        if self.on_navigate:
            self.on_navigate("slice", int(value))
    
    def _on_plane_change(self):
        if self.on_navigate:
            self.on_navigate("plane", self.plane_var.get())
    
    def update_counters(self, image_idx: int, image_total: int,
                        slice_idx: int, slice_total: int):
        """Update navigation counters (widgets are only touched when values change)."""
        counters = (image_idx, image_total, slice_idx, slice_total)
        if counters == getattr(self, "_last_counters", None):
            return
        last = getattr(self, "_last_counters", (None,) * 4)
        self._last_counters = counters
        if (image_idx, image_total) != last[:2]:
            self.image_counter.configure(text=f"{image_idx} / {image_total}")
        self.slice_label.configure(text=f"{slice_idx} / {slice_total}")
        if slice_total != last[3]:
            self.slice_slider.configure(to=max(0, slice_total - 1))
        self.slice_slider.set(slice_idx - 1)
    
    def set_plane(self, plane: str):
        self.plane_var.set(plane.lower())


class Sidebar(ctk.CTkFrame):
    """Main sidebar containing all control panels."""
    
    def __init__(self, master, width: int = 300, **kwargs):
        super().__init__(master, width=width, **kwargs)
        self.pack_propagate(False)
        
        # Navigation panel
        self.navigation = NavigationPanel(self)
        self.navigation.pack(fill="x", padx=5, pady=5)
        
        # Separator
        ctk.CTkFrame(self, height=2, fg_color="gray40").pack(fill="x", padx=10, pady=5)
        
        # Tabview
        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.tabview.add("View")
        self.tabview.add("Augment")
        self.tabview.add("Objects")
        
        # View controls
        self.view_controls = ViewControlPanel(self.tabview.tab("View"))
        self.view_controls.pack(fill="both", expand=True)
        
        # Augmentation controls
        self.aug_controls = AugmentationControlPanel(self.tabview.tab("Augment"))
        self.aug_controls.pack(fill="both", expand=True)
        
        # Aug buttons
        aug_btn_frame = ctk.CTkFrame(self.tabview.tab("Augment"), fg_color="transparent")
        aug_btn_frame.pack(fill="x", pady=10)
        
        self.preview_var = ctk.BooleanVar(value=False)
        self.preview_toggle = ctk.CTkSwitch(
            aug_btn_frame, text="Preview",
            variable=self.preview_var
        )
        self.preview_toggle.pack(side="left", padx=10)
        
        self.randomize_btn = ctk.CTkButton(aug_btn_frame, text="Randomize", width=100)
        self.randomize_btn.pack(side="right", padx=5)
        
        # Objects panel
        self.objects_panel = CategoryObjectPanel(self.tabview.tab("Objects"))
        self.objects_panel.pack(fill="both", expand=True)