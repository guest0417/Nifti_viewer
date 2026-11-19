"""
Control widgets for augmentation parameters and view settings.
"""
import customtkinter as ctk
from typing import Callable, Dict, Any, Tuple, Optional


class LabeledEntry(ctk.CTkFrame):
    """
    Parameter control with label and entry field.
    Only accepts numeric input (integers and floats).
    """
    
    def __init__(self, master, label: str, from_: float, to: float,
                 default: float = None, callback: Callable = None, 
                 width: int = 200, **kwargs):
        super().__init__(master, fg_color="transparent")
        
        self.callback = callback
        self.from_ = from_
        self.to = to
        self._updating = False
        self._last_valid_value = default if default is not None else from_
        
        # Label
        self.label = ctk.CTkLabel(self, text=label, anchor="w", width=60)
        self.label.pack(side="left", padx=(0, 5))
        
        # Entry field with validation
        self.value_var = ctk.StringVar(value=f"{self._last_valid_value:.2f}")
        
        # Register validation command
        vcmd = (self.register(self._validate_input), '%P', '%S', '%d')
        
        self.entry = ctk.CTkEntry(
            self, textvariable=self.value_var, width=50,
            justify="right",
            validate="key",
            validatecommand=vcmd
        )
        self.entry.pack(side="left", padx=2)
        
        # Range label
        self.range_label = ctk.CTkLabel(
            self, text=f"[{from_:.1f}, {to:.1f}]",
            text_color="gray50", width=90
        )
        self.range_label.pack(side="left", padx=(5, 0))
        
        # Bind events
        self.entry.bind("<Return>", self._on_submit)
        self.entry.bind("<FocusOut>", self._on_submit)
        
        # Set default
        if default is not None:
            self.set(default)
    
    def _validate_input(self, new_value: str, char: str, action: str) -> bool:
        """
        Validate that input is numeric only.
        Allows: digits, single decimal point, minus sign at start.
        """
        if action == '0':  # Delete action
            return True
        
        if new_value == "" or new_value == "-" or new_value == ".":
            return True
        
        # Check if it could be a valid float
        try:
            # Allow partial input that could become valid
            if new_value.endswith('.') or new_value == '-.' :
                # Check the part before decimal
                test_val = new_value.rstrip('.')
                if test_val == '' or test_val == '-':
                    return True
                float(test_val)
                return True
            float(new_value)
            return True
        except ValueError:
            return False
    
    def _on_submit(self, event=None):
        """Handle entry submission."""
        if self._updating:
            return
        
        try:
            text = self.value_var.get().strip()
            if text == "" or text == "-" or text == ".":
                # Reset to last valid value
                self.set(self._last_valid_value)
                return
            
            value = float(text)
            value = max(self.from_, min(self.to, value))
            
            self._updating = True
            self._last_valid_value = value
            self.value_var.set(f"{value:.2f}")
            self._updating = False
            
            if self.callback:
                self.callback(value)
        except ValueError:
            # Reset to last valid value
            self.set(self._last_valid_value)
    
    def get(self) -> float:
        """Get current value."""
        try:
            return float(self.value_var.get())
        except ValueError:
            return self._last_valid_value
    
    def set(self, value: float):
        """Set value programmatically."""
        self._updating = True
        value = max(self.from_, min(self.to, value))
        self._last_valid_value = value
        self.value_var.set(f"{value:.2f}")
        self._updating = False
    
    def configure_range(self, from_: float = None, to: float = None):
        """Update range."""
        if from_ is not None:
            self.from_ = from_
        if to is not None:
            self.to = to
        self.range_label.configure(text=f"[{self.from_:.1f}, {self.to:.1f}]")


class LabeledSlider(ctk.CTkFrame):
    """Slider with label and editable value entry field."""
    
    def __init__(self, master, label: str, from_: float, to: float,
                 default: float = None, resolution: float = None,
                 callback: Callable = None, width: int = 200, **kwargs):
        super().__init__(master, fg_color="transparent")
        
        self.callback = callback
        self.from_ = from_
        self.to = to
        self.resolution = resolution or (to - from_) / 100
        self._updating = False
        
        # Label
        self.label = ctk.CTkLabel(self, text=label, anchor="w", width=100)
        self.label.grid(row=0, column=0, sticky="w", padx=(0, 5))
        
        # Slider
        self.slider = ctk.CTkSlider(
            self, from_=from_, to=to, width=width,
            command=self._on_slider_change
        )
        self.slider.grid(row=0, column=1, sticky="ew", padx=5)
        
        # Editable value entry
        self.value_var = ctk.StringVar(value="0.00")
        self.value_entry = ctk.CTkEntry(
            self, textvariable=self.value_var, width=60,
            justify="right"
        )
        self.value_entry.grid(row=0, column=2, sticky="e", padx=(5, 0))
        
        # Bind entry events
        self.value_entry.bind("<Return>", self._on_entry_submit)
        self.value_entry.bind("<FocusOut>", self._on_entry_submit)
        
        self.columnconfigure(1, weight=1)
        
        if default is not None:
            self.set(default)
    
    def _on_slider_change(self, value):
        """Handle slider drag."""
        if self._updating:
            return
        
        if self.resolution:
            value = round(value / self.resolution) * self.resolution
        
        self._updating = True
        self.value_var.set(f"{value:.2f}")
        self._updating = False
        
        if self.callback:
            self.callback(value)
    
    def _on_entry_submit(self, event=None):
        """Handle manual entry submission."""
        if self._updating:
            return
        
        try:
            value = float(self.value_var.get())
            value = max(self.from_, min(self.to, value))
            if self.resolution:
                value = round(value / self.resolution) * self.resolution
            
            self._updating = True
            self.slider.set(value)
            self.value_var.set(f"{value:.2f}")
            self._updating = False
            
            if self.callback:
                self.callback(value)
        except ValueError:
            self.value_var.set(f"{self.slider.get():.2f}")
    
    def get(self) -> float:
        """Get current value."""
        return self.slider.get()
    
    def set(self, value: float):
        """Set slider value programmatically."""
        self._updating = True
        self.slider.set(value)
        self.value_var.set(f"{value:.2f}")
        self._updating = False
    
    def configure_range(self, from_: float = None, to: float = None):
        """Update slider range."""
        if from_ is not None:
            self.from_ = from_
            self.slider.configure(from_=from_)
        if to is not None:
            self.to = to
            self.slider.configure(to=to)


class AugmentationControlPanel(ctk.CTkScrollableFrame):
    """
    Panel for controlling augmentation parameters.
    Uses entry fields for precise control in compact UI.
    """
    
    def __init__(self, master, on_change: Callable = None, **kwargs):
        super().__init__(master, **kwargs)
        
        self.on_change = on_change
        self.controls: Dict[str, Dict[str, Any]] = {}
        self.enable_vars: Dict[str, ctk.BooleanVar] = {}
        self.categories: Dict[str, Dict[str, Any]] = {}
        self._updating_from_randomize = False
    
    def add_category(self, name: str, display_name: str, color: str = None):
        """Add a category section."""
        frame = ctk.CTkFrame(self)
        frame.pack(fill="x", padx=2, pady=3)
        
        # Header
        header = ctk.CTkFrame(frame, fg_color=color if color else ("gray70", "gray30"))
        header.pack(fill="x")
        
        label = ctk.CTkLabel(
            header, text=display_name,
            font=ctk.CTkFont(weight="bold"),
            anchor="w"
        )
        label.pack(side="left", padx=10, pady=3)
        
        # Content frame
        content = ctk.CTkFrame(frame, fg_color="transparent")
        content.pack(fill="x", padx=3, pady=3)
        
        self.categories[name] = {
            "frame": frame,
            "header": header,
            "content": content
        }
        
        return content
    
    def add_augmentation(self, category: str, aug_name: str,
                         display_name: str, enabled: bool = True,
                         parameters: Dict[str, Tuple[float, float]] = None,
                         defaults: Dict[str, float] = None):
        """Add augmentation controls with entry fields."""
        if category not in self.categories:
            self.add_category(category, category.title())
        
        content = self.categories[category]["content"]
        
        # Augmentation frame
        aug_frame = ctk.CTkFrame(content, fg_color="transparent")
        aug_frame.pack(fill="x", pady=1)
        
        # Enable checkbox
        var = ctk.BooleanVar(value=enabled)
        self.enable_vars[aug_name] = var
        
        checkbox = ctk.CTkCheckBox(
            aug_frame, text=display_name,
            variable=var,
            command=lambda: self._on_enable_change(aug_name),
            checkbox_width=18, checkbox_height=18
        )
        checkbox.pack(anchor="w", padx=3)
        
        self.controls[aug_name] = {
            "enabled_var": var,
            "checkbox": checkbox,
            "frame": aug_frame,
            "params": {}
        }
        
        # Parameter entry fields
        if parameters:
            param_frame = ctk.CTkFrame(aug_frame, fg_color="transparent")
            param_frame.pack(fill="x", padx=(20, 3), pady=(0, 3))
            
            defaults = defaults or {}
            for param_name, (min_val, max_val) in parameters.items():
                default = defaults.get(param_name, (min_val + max_val) / 2)
                
                entry = LabeledEntry(
                    param_frame,
                    label=param_name.replace("_", " ").title()[:12],
                    from_=min_val, to=max_val,
                    default=default,
                    callback=lambda v, a=aug_name, p=param_name:
                        self._on_param_change(a, p, v),
                )
                entry.pack(fill="x", pady=1)
                self.controls[aug_name]["params"][param_name] = entry
    
    def _on_enable_change(self, aug_name: str):
        """Handle enable/disable change."""
        if self._updating_from_randomize:
            return
        if self.on_change:
            enabled = self.enable_vars[aug_name].get()
            self.on_change("enable", aug_name, enabled)
    
    def _on_param_change(self, aug_name: str, param_name: str, value: float):
        """Handle parameter change."""
        if self._updating_from_randomize:
            return
        if self.on_change:
            self.on_change("param", aug_name, {param_name: value})
    
    def get_all_values(self) -> Dict[str, Dict[str, Any]]:
        """Get all current values."""
        values = {}
        for aug_name, control in self.controls.items():
            values[aug_name] = {
                "enabled": control["enabled_var"].get(),
                "params": {
                    name: entry.get()
                    for name, entry in control["params"].items()
                }
            }
        return values
    
    def set_values(self, values: Dict[str, Dict[str, Any]]):
        """Set all values from dict."""
        self._updating_from_randomize = True
        try:
            for aug_name, data in values.items():
                if aug_name in self.controls:
                    control = self.controls[aug_name]
                    if "enabled" in data:
                        control["enabled_var"].set(data["enabled"])
                    if "params" in data:
                        for param_name, value in data["params"].items():
                            if param_name in control["params"]:
                                control["params"][param_name].set(value)
        finally:
            self._updating_from_randomize = False
    
    def update_param_value(self, aug_name: str, param_name: str, value: float):
        """Update a single parameter value without triggering callback."""
        if aug_name in self.controls and param_name in self.controls[aug_name]["params"]:
            self._updating_from_randomize = True
            try:
                self.controls[aug_name]["params"][param_name].set(value)
            finally:
                self._updating_from_randomize = False
    
    def clear(self):
        """Clear all augmentation controls."""
        for category_data in self.categories.values():
            category_data["frame"].destroy()
        self.categories.clear()
        self.controls.clear()
        self.enable_vars.clear()


class ViewControlPanel(ctk.CTkFrame):
    """Panel for view settings."""
    
    def __init__(self, master, on_change: Callable = None, **kwargs):
        super().__init__(master, **kwargs)
        
        self.on_change = on_change
        
        # Window/Level controls
        wl_frame = ctk.CTkFrame(self)
        wl_frame.pack(fill="x", padx=5, pady=5)
        
        ctk.CTkLabel(wl_frame, text="Window/Level",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=5)
        
        self.wc_slider = LabeledSlider(
            wl_frame, "Center", -1000, 3000, 1000,
            callback=lambda v: self._on_wl_change()
        )
        self.wc_slider.pack(fill="x", padx=5, pady=2)
        
        self.ww_slider = LabeledSlider(
            wl_frame, "Width", 1, 4000, 2000,
            callback=lambda v: self._on_wl_change()
        )
        self.ww_slider.pack(fill="x", padx=5, pady=2)
        
        # Auto W/L button
        self.auto_wl_btn = ctk.CTkButton(
            wl_frame, text="Auto W/L",
            command=lambda: self.on_change("auto_wl") if self.on_change else None,
            width=100
        )
        self.auto_wl_btn.pack(pady=5)
        
        # Normalization method
        norm_frame = ctk.CTkFrame(self)
        norm_frame.pack(fill="x", padx=5, pady=5)
        
        ctk.CTkLabel(norm_frame, text="Normalization",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=5)
        
        self.norm_var = ctk.StringVar(value="window_level")
        norm_options = ["minmax", "zscore", "window_level",
                        "histogram_eq", "clahe", "percentile", "nyul"]
        
        self.norm_menu = ctk.CTkOptionMenu(
            norm_frame, values=norm_options,
            variable=self.norm_var,
            command=lambda v: self._on_norm_change()
        )
        self.norm_menu.pack(fill="x", padx=5, pady=5)
        
        # Overlay controls
        overlay_frame = ctk.CTkFrame(self)
        overlay_frame.pack(fill="x", padx=5, pady=5)
        
        ctk.CTkLabel(overlay_frame, text="Overlays",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=5)
        
        self.bbox_var = ctk.BooleanVar(value=True)
        self.label_var = ctk.BooleanVar(value=True)
        self.mask_var = ctk.BooleanVar(value=True)
        
        ctk.CTkCheckBox(
            overlay_frame, text="Bounding Boxes",
            variable=self.bbox_var,
            command=self._on_overlay_change
        ).pack(anchor="w", padx=10)
        
        ctk.CTkCheckBox(
            overlay_frame, text="Labels",
            variable=self.label_var,
            command=self._on_overlay_change
        ).pack(anchor="w", padx=10)
        
        ctk.CTkCheckBox(
            overlay_frame, text="Masks",
            variable=self.mask_var,
            command=self._on_overlay_change
        ).pack(anchor="w", padx=10)
        
        # Mask alpha
        self.mask_alpha = LabeledSlider(
            overlay_frame, "Mask Alpha", 0, 255, 128,
            callback=lambda v: self._on_overlay_change()
        )
        self.mask_alpha.pack(fill="x", padx=5, pady=5)
    
    def _on_wl_change(self):
        if self.on_change:
            self.on_change("wl", self.wc_slider.get(), self.ww_slider.get())
    
    def _on_norm_change(self):
        if self.on_change:
            self.on_change("norm", self.norm_var.get())
    
    def _on_overlay_change(self):
        if self.on_change:
            self.on_change("overlay", {
                "bbox": self.bbox_var.get(),
                "label": self.label_var.get(),
                "mask": self.mask_var.get(),
                "alpha": int(self.mask_alpha.get())
            })
    
    def set_wl_range(self, min_val: float, max_val: float):
        """Update W/L slider ranges."""
        self.wc_slider.configure_range(min_val, max_val)
        self.ww_slider.configure_range(1, max_val - min_val)
    
    def set_wl(self, wc: float, ww: float):
        """Set window/level values."""
        self.wc_slider.set(wc)
        self.ww_slider.set(ww)