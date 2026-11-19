"""
Status bar component with blinking case name support.
"""
import customtkinter as ctk
from typing import Dict


class BlinkingLabel(ctk.CTkLabel):
    """Label that can blink to draw attention."""
    
    def __init__(self, master, blink_color: str = "#FFD93D", **kwargs):
        super().__init__(master, **kwargs)
        self._blink_color = blink_color
        self._original_color = kwargs.get("text_color", ("gray90", "gray90"))
        self._blink_job = None
        self._blink_count = 0
    
    def blink(self, count: int = 3, duration_ms: int = 150):
        """Start blinking animation."""
        self._cancel_blink()
        self._blink_count = count * 2  # Each blink = on + off
        self._do_blink(duration_ms)
    
    def _do_blink(self, duration_ms: int):
        """Execute one blink step."""
        if self._blink_count <= 0:
            self.configure(text_color=self._original_color)
            return
        
        # Toggle color
        if self._blink_count % 2 == 0:
            self.configure(text_color=self._blink_color)
        else:
            self.configure(text_color=self._original_color)
        
        self._blink_count -= 1
        self._blink_job = self.after(duration_ms, lambda: self._do_blink(duration_ms))
    
    def _cancel_blink(self):
        """Cancel any pending blink animation."""
        if self._blink_job:
            self.after_cancel(self._blink_job)
            self._blink_job = None
        self._blink_count = 0


class StatusBar(ctk.CTkFrame):
    """
    Status bar with blinking case name and multiple info sections.
    Uses pack layout for reliable rendering.
    
    Layout:
    [Case Name (blinking)] | [Plane] | [Layer] | [Objects] | <spacer> | [W/L] | [Zoom] | [AUG]
    """
    
    def __init__(self, master, height: int = 32, **kwargs):
        super().__init__(master, height=height, **kwargs)
        
        # CRITICAL: Use pack_propagate(False) to enforce height
        # but allow children to pack properly
        self.pack_propagate(False)
        
        self._last_case_name = ""
        self.labels: Dict[str, ctk.CTkLabel] = {}
        self._last_text: Dict[str, str] = {}

        # Use pack layout instead of grid - more reliable for horizontal status bars
        self._build_ui()

    def _set_text(self, key: str, text: str, **kwargs):
        """Configure a label only if its text changed (CTk redraws on every configure)."""
        if self._last_text.get(key) != text:
            self._last_text[key] = text
            self.labels[key].configure(text=text, **kwargs)
    
    def _build_ui(self):
        """Build status bar UI using pack layout."""
        # Left section container
        left_frame = ctk.CTkFrame(self, fg_color="transparent")
        left_frame.pack(side="left", fill="y", padx=(5, 0))
        
        # Case name with blinking (left-most)
        self.case_label = BlinkingLabel(
            left_frame, 
            text="No image loaded",
            font=ctk.CTkFont(size=15, weight="bold"),
            blink_color="#FFD93D"
        )
        self.case_label.pack(side="left", padx=(5, 10), pady=4)
        
        # Separator after case name
        sep1 = ctk.CTkFrame(left_frame, width=2, fg_color="gray50")
        sep1.pack(side="left", fill="y", padx=(0, 10), pady=4)
        
        # Plane label
        self.labels["plane"] = ctk.CTkLabel(
            left_frame, text="Plane: AXIAL",
            font=ctk.CTkFont(size=15)
        )
        self.labels["plane"].pack(side="left", padx=(0, 15), pady=4)
        
        # Layer label
        self.labels["layer"] = ctk.CTkLabel(
            left_frame, text="Layer: 0/0",
            font=ctk.CTkFont(size=15)
        )
        self.labels["layer"].pack(side="left", padx=(0, 15), pady=4)
        
        # Objects label
        self.labels["objects"] = ctk.CTkLabel(
            left_frame, text="Objects: 0",
            font=ctk.CTkFont(size=15)
        )
        self.labels["objects"].pack(side="left", padx=(0, 10), pady=4)
        
        # Right section container (packs from right)
        right_frame = ctk.CTkFrame(self, fg_color="transparent")
        right_frame.pack(side="right", fill="y", padx=(0, 5))
        
        # AUG status (right-most)
        self.labels["aug"] = ctk.CTkLabel(
            right_frame, text="AUG: OFF",
            font=ctk.CTkFont(size=15),
            text_color="gray50"
        )
        self.labels["aug"].pack(side="right", padx=(10, 5), pady=4)
        
        # Zoom
        self.labels["zoom"] = ctk.CTkLabel(
            right_frame, text="Zoom: 1.0x",
            font=ctk.CTkFont(size=15)
        )
        self.labels["zoom"].pack(side="right", padx=(10, 0), pady=4)
        
        # W/L
        self.labels["wl"] = ctk.CTkLabel(
            right_frame, text="W/L: 0/0",
            font=ctk.CTkFont(size=15)
        )
        self.labels["wl"].pack(side="right", padx=(10, 0), pady=4)
    
    def update_case_name(self, name: str, blink: bool = False):
        """Update case name with optional blink effect."""
        should_blink = blink and name != self._last_case_name
        self._last_case_name = name
        
        # Truncate if too long
        display_name = name if len(name) <= 40 else f"...{name[-37:]}"
        if self._last_text.get("case") != display_name:
            self._last_text["case"] = display_name
            self.case_label.configure(text=display_name)

        if should_blink:
            self.case_label.blink(count=3, duration_ms=150)

    def update_plane(self, plane: str):
        """Update plane display."""
        self._set_text("plane", f"Plane: {plane.upper()}")

    def update_layer(self, current: int, total: int):
        """Update layer counter."""
        self._set_text("layer", f"Layer: {current}/{total}")

    def update_objects(self, count: int):
        """Update object count."""
        self._set_text("objects", f"Objects: {count}")

    def update_window_level(self, window: float, level: float):
        """Update window/level display."""
        self._set_text("wl", f"W/L: {window:.0f}/{level:.0f}")

    def update_zoom(self, zoom: float):
        """Update zoom level."""
        self._set_text("zoom", f"Zoom: {zoom:.1f}x")

    def update_aug_status(self, enabled: bool):
        """Update augmentation status."""
        if enabled:
            self._set_text("aug", "AUG: ON", text_color="#4CAF50")
        else:
            self._set_text("aug", "AUG: OFF", text_color="gray50")
    
    def update_all(self, case_name: str = None, plane: str = None,
                   layer: tuple = None, objects: int = None,
                   wl: tuple = None, zoom: float = None,
                   aug_enabled: bool = None, blink_case: bool = False):
        """Batch update all status fields."""
        if case_name is not None:
            self.update_case_name(case_name, blink=blink_case)
        if plane is not None:
            self.update_plane(plane)
        if layer is not None:
            self.update_layer(*layer)
        if objects is not None:
            self.update_objects(objects)
        if wl is not None:
            self.update_window_level(*wl)
        if zoom is not None:
            self.update_zoom(zoom)
        if aug_enabled is not None:
            self.update_aug_status(aug_enabled)