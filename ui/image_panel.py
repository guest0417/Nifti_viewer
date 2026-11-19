"""
Image display panel with zoom, pan, and overlay support.
"""
import customtkinter as ctk
import tkinter as tk
import numpy as np
from PIL import Image, ImageTk
from typing import Optional, Tuple, Callable


class ImagePanel(ctk.CTkFrame):
    """
    Image display panel with:
    - Zoom (mouse wheel)
    - Pan (middle mouse drag)
    - Overlay compositing
    - Responsive resizing
    - Real-time zoom status callbacks
    - Centered image by default
    """
    
    def __init__(self, master, width: int = 512, height: int = 512,
                 on_click: Callable = None, on_zoom_change: Callable = None, **kwargs):
        super().__init__(master, **kwargs)
        
        self.display_width = width
        self.display_height = height
        self.on_click = on_click
        self.on_zoom_change = on_zoom_change  # NEW: Callback for zoom changes

        # View state
        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.min_zoom = 0.25
        self.max_zoom = 4.0

        # Image data
        self._original_image: Optional[Image.Image] = None
        self._display_image: Optional[ImageTk.PhotoImage] = None
        self._overlay_image: Optional[Image.Image] = None
        self._canvas_item = None       # canvas image item, moved on pan/resize
        self._scaled_valid = False     # False -> image or zoom changed, re-scale needed
        
        # Drag state
        self._drag_start = None
        self._drag_pan_start = None
        
        # Create canvas
        self.canvas = tk.Canvas(
            self, width=width, height=height,
            bg="#1a1a2e", highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)
        
        # Bind events
        self._bind_events()
        
        # Configure grid
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
    
    def _bind_events(self):
        """Bind mouse and keyboard events."""
        # Zoom with mouse wheel
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<Button-4>", self._on_mousewheel)  # Linux scroll up
        self.canvas.bind("<Button-5>", self._on_mousewheel)  # Linux scroll down
        
        # Pan with middle mouse
        self.canvas.bind("<ButtonPress-2>", self._start_pan)
        self.canvas.bind("<B2-Motion>", self._do_pan)
        self.canvas.bind("<ButtonRelease-2>", self._end_pan)
        
        # Alternative pan with shift+left mouse
        self.canvas.bind("<Shift-ButtonPress-1>", self._start_pan)
        self.canvas.bind("<Shift-B1-Motion>", self._do_pan)
        self.canvas.bind("<Shift-ButtonRelease-1>", self._end_pan)
        
        # Click handler
        self.canvas.bind("<ButtonPress-1>", self._on_click)
        
        # Resize handler
        self.canvas.bind("<Configure>", self._on_resize)
        
        # Focus for keyboard events
        self.canvas.bind("<Enter>", lambda e: self.canvas.focus_set())
    
    def _on_mousewheel(self, event):
        """Handle mouse wheel zoom."""
        # Get zoom direction
        if event.num == 4 or (hasattr(event, 'delta') and event.delta > 0):
            zoom_factor = 1.1
        elif event.num == 5 or (hasattr(event, 'delta') and event.delta < 0):
            zoom_factor = 0.9
        else:
            return
        
        # Calculate new zoom
        old_zoom = self.zoom
        new_zoom = self.zoom * zoom_factor
        new_zoom = max(self.min_zoom, min(self.max_zoom, new_zoom))
        
        if new_zoom != self.zoom:
            # Zoom towards mouse position
            canvas_x = event.x
            canvas_y = event.y
            
            # Calculate the point under cursor in image space before zoom
            img_x = (canvas_x - self.display_width/2 - self.pan_x) / old_zoom
            img_y = (canvas_y - self.display_height/2 - self.pan_y) / old_zoom
            
            self.zoom = new_zoom

            # Adjust pan to keep the same image point under cursor
            self.pan_x = canvas_x - self.display_width/2 - img_x * new_zoom
            self.pan_y = canvas_y - self.display_height/2 - img_y * new_zoom

            self._scaled_valid = False
            self._update_display()
            self._notify_zoom_change()
    
    def _notify_zoom_change(self):
        """Notify listener of zoom change."""
        if self.on_zoom_change:
            self.on_zoom_change(self.zoom)
    
    def _start_pan(self, event):
        """Start panning."""
        self._drag_start = (event.x, event.y)
        self._drag_pan_start = (self.pan_x, self.pan_y)
        self.canvas.config(cursor="fleur")
    
    def _do_pan(self, event):
        """Continue panning."""
        if self._drag_start is None:
            return
        
        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]
        
        self.pan_x = self._drag_pan_start[0] + dx
        self.pan_y = self._drag_pan_start[1] + dy
        
        self._update_display()
    
    def _end_pan(self, event):
        """End panning."""
        self._drag_start = None
        self._drag_pan_start = None
        self.canvas.config(cursor="")
    
    def _on_click(self, event):
        """Handle click on image."""
        if self.on_click and self._original_image:
            # Convert canvas coords to image coords
            img_x = (event.x - self.display_width/2 - self.pan_x) / self.zoom
            img_y = (event.y - self.display_height/2 - self.pan_y) / self.zoom
            
            # Offset to image center
            if self._original_image:
                img_w, img_h = self._original_image.size
                img_x += img_w / 2
                img_y += img_h / 2
            
            self.on_click(int(img_x), int(img_y))
    
    def _on_resize(self, event):
        """Handle canvas resize."""
        self.display_width = event.width
        self.display_height = event.height
        self._update_display()
    
    def set_image(self, image: Image.Image, overlay: Image.Image = None):
        """
        Set the image to display.
        
        Args:
            image: PIL Image (should be RGBA)
            overlay: Optional overlay image (RGBA)
        """
        self._original_image = image
        self._overlay_image = overlay
        self._scaled_valid = False
        self._update_display()
    
    def set_image_from_array(self, arr: np.ndarray, overlay: np.ndarray = None):
        """
        Set image from numpy array.
        
        Args:
            arr: Numpy array (H, W) uint8 or (H, W, 3/4) uint8
            overlay: Optional RGBA overlay array
        """
        if arr.ndim == 2:
            image = Image.fromarray(arr, mode="L").convert("RGBA")
        elif arr.ndim == 3 and arr.shape[2] == 3:
            image = Image.fromarray(arr, mode="RGB").convert("RGBA")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            image = Image.fromarray(arr, mode="RGBA")
        else:
            raise ValueError(f"Unsupported array shape: {arr.shape}")
        
        overlay_img = None
        if overlay is not None:
            overlay_img = Image.fromarray(overlay, mode="RGBA")
        
        self.set_image(image, overlay_img)
    
    def _update_display(self):
        """Update the canvas display with image centered.

        The (expensive) re-scaling only happens when the image or zoom changed;
        pan and window resizes just move the existing canvas item.
        """
        if self._original_image is None:
            return

        cx = self.display_width // 2 + self.pan_x
        cy = self.display_height // 2 + self.pan_y

        if self._scaled_valid and self._canvas_item is not None:
            self.canvas.coords(self._canvas_item, cx, cy)
            return

        # Composite image with overlay
        display = self._original_image
        if self._overlay_image:
            display = Image.alpha_composite(display, self._overlay_image)

        # Calculate scaled size
        orig_w, orig_h = display.size
        scaled_w = int(orig_w * self.zoom)
        scaled_h = int(orig_h * self.zoom)

        # Resize image
        if scaled_w > 0 and scaled_h > 0 and (scaled_w, scaled_h) != display.size:
            resample = Image.Resampling.NEAREST if self.zoom > 2 else Image.Resampling.LANCZOS
            display = display.resize((scaled_w, scaled_h), resample)

        # Reuse the PhotoImage when the size is unchanged (paste is cheaper than re-creating)
        if (self._display_image is not None and self._canvas_item is not None
                and (self._display_image.width(), self._display_image.height()) == display.size):
            self._display_image.paste(display)
            self.canvas.coords(self._canvas_item, cx, cy)
        else:
            self._display_image = ImageTk.PhotoImage(display)
            self.canvas.delete("all")
            # The image anchor is "center": canvas center + pan offset
            self._canvas_item = self.canvas.create_image(
                cx, cy, image=self._display_image, anchor="center")
        self._scaled_valid = True

    def reset_view(self):
        """Reset zoom and pan to defaults - image centered at 1x zoom."""
        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self._scaled_valid = False
        self._update_display()
        self._notify_zoom_change()
    
    def fit_to_window(self):
        """Fit image to window size, centered."""
        if self._original_image is None:
            return
        
        img_w, img_h = self._original_image.size
        
        # Calculate zoom to fit with margin
        zoom_w = (self.display_width * 0.95) / img_w
        zoom_h = (self.display_height * 0.95) / img_h
        self.zoom = min(zoom_w, zoom_h)

        # Reset pan to center
        self.pan_x = 0
        self.pan_y = 0

        self._scaled_valid = False
        self._update_display()
        self._notify_zoom_change()
    
    def get_zoom(self) -> float:
        """Get current zoom level."""
        return self.zoom
    
    def set_zoom(self, zoom: float, center: bool = True):
        """Set zoom level, optionally keeping center."""
        old_zoom = self.zoom
        self.zoom = max(self.min_zoom, min(self.max_zoom, zoom))
        
        if center:
            # Scale pan to maintain center
            if old_zoom > 0:
                scale = self.zoom / old_zoom
                self.pan_x *= scale
                self.pan_y *= scale

        self._scaled_valid = False
        self._update_display()
        self._notify_zoom_change()