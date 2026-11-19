"""
Dialog windows for metadata, export, shortcuts, and settings.
"""
import customtkinter as ctk
from typing import Dict, List, Callable, Optional, Tuple
from tkinter import filedialog
from pathlib import Path
from config import SHORTCUTS, ExportSettings


class MetadataDialog(ctk.CTkToplevel):
    """Dialog showing NIfTI metadata and image statistics."""
    
    def __init__(self, parent, metadata: Dict[str, str], 
                 statistics: Dict[str, float] = None):
        super().__init__(parent)
        
        self.title("Image Metadata")
        self.geometry("500x450")
        self.resizable(False, False)
        
        self.transient(parent)
        self.grab_set()
        
        ctk.CTkLabel(
            self, text="NIfTI Header",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(15, 5))
        
        meta_frame = ctk.CTkScrollableFrame(self, height=180)
        meta_frame.pack(fill="x", padx=20, pady=5)
        
        for key, value in metadata.items():
            row = ctk.CTkFrame(meta_frame, fg_color="transparent")
            row.pack(fill="x", pady=2)
            
            ctk.CTkLabel(
                row, text=f"{key}:",
                font=ctk.CTkFont(weight="bold"),
                width=150, anchor="e"
            ).pack(side="left", padx=(0, 10))
            
            ctk.CTkLabel(row, text=str(value), anchor="w").pack(side="left", fill="x")
        
        if statistics:
            ctk.CTkLabel(
                self, text="Image Statistics",
                font=ctk.CTkFont(size=16, weight="bold")
            ).pack(pady=(15, 5))
            
            stats_frame = ctk.CTkFrame(self)
            stats_frame.pack(fill="x", padx=20, pady=5)
            
            stat_items = list(statistics.items())
            for i in range(0, len(stat_items), 2):
                row = ctk.CTkFrame(stats_frame, fg_color="transparent")
                row.pack(fill="x", pady=2)
                
                for j in range(2):
                    if i + j < len(stat_items):
                        key, value = stat_items[i + j]
                        ctk.CTkLabel(
                            row, text=f"{key}: {value:.4f}",
                            width=200
                        ).pack(side="left", padx=10)
        
        ctk.CTkButton(self, text="Close", command=self.destroy, width=100).pack(pady=20)


class ShortcutsDialog(ctk.CTkToplevel):
    """Dialog showing keyboard shortcuts."""
    
    def __init__(self, parent):
        super().__init__(parent)
        
        self.title("Keyboard Shortcuts")
        self.geometry("450x550")
        self.resizable(False, False)
        
        self.transient(parent)
        self.grab_set()
        
        scroll = ctk.CTkScrollableFrame(self)
        scroll.pack(fill="both", expand=True, padx=10, pady=10)
        
        for category, shortcuts in SHORTCUTS.items():
            ctk.CTkLabel(
                scroll, text=category,
                font=ctk.CTkFont(size=14, weight="bold")
            ).pack(anchor="w", pady=(15, 5))
            
            for key, action in shortcuts.items():
                row = ctk.CTkFrame(scroll, fg_color="transparent")
                row.pack(fill="x", pady=1)
                
                key_label = ctk.CTkLabel(
                    row, text=key,
                    fg_color=("gray80", "gray30"),
                    corner_radius=4,
                    width=100,
                    padx=8, pady=2
                )
                key_label.pack(side="left", padx=(10, 15))
                ctk.CTkLabel(row, text=action, anchor="w").pack(side="left")
        
        ctk.CTkButton(self, text="Close", command=self.destroy, width=100).pack(pady=15)


class ExportDialog(ctk.CTkToplevel):
    """Dialog for configuring export settings."""
    
    def __init__(self, parent, categories: Dict[int, List],
                 on_export: Callable[[ExportSettings], None]):
        super().__init__(parent)
        
        self.title("Export Settings")
        self.geometry("450x520")
        self.resizable(False, False)
        
        self.transient(parent)
        self.grab_set()
        
        self.categories = categories
        self.on_export = on_export
        self._parent = parent  # Store reference to parent
        
        # Use grid layout for better control
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)
        
        # Content frame
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=0, column=0, sticky="nsew", padx=20, pady=(20, 10))
        
        # Format selection
        ctk.CTkLabel(
            content, text="Export Format",
            font=ctk.CTkFont(weight="bold")
        ).pack(anchor="w", pady=(0, 5))
        
        self.format_var = ctk.StringVar(value="png")
        format_frame = ctk.CTkFrame(content, fg_color="transparent")
        format_frame.pack(fill="x", pady=(0, 15))
        
        for fmt in ["png", "jpg", "nifti"]:
            ctk.CTkRadioButton(
                format_frame, text=fmt.upper(),
                variable=self.format_var, value=fmt
            ).pack(side="left", padx=(0, 20))
        
        # Options
        ctk.CTkLabel(
            content, text="Options",
            font=ctk.CTkFont(weight="bold")
        ).pack(anchor="w", pady=(0, 5))
        
        self.annotations_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            content, text="Include Annotations",
            variable=self.annotations_var
        ).pack(anchor="w", padx=10)
        
        self.augmentations_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            content, text="Apply Current Augmentations",
            variable=self.augmentations_var
        ).pack(anchor="w", padx=10, pady=(5, 15))
        
        # Label selection
        ctk.CTkLabel(
            content, text="Select Labels",
            font=ctk.CTkFont(weight="bold")
        ).pack(anchor="w", pady=(0, 5))
        
        self.label_frame = ctk.CTkScrollableFrame(content, height=120)
        self.label_frame.pack(fill="x", pady=(0, 15))
        
        self.label_vars: Dict[int, ctk.BooleanVar] = {}
        for cat_id, (name, color) in categories.items():
            var = ctk.BooleanVar(value=True)
            self.label_vars[cat_id] = var
            
            hex_color = '#{:02x}{:02x}{:02x}'.format(*color)
            ctk.CTkCheckBox(
                self.label_frame,
                text=f"{cat_id}: {name}",
                variable=var,
                fg_color=hex_color
            ).pack(anchor="w", pady=1)
        
        # Size options
        ctk.CTkLabel(
            content, text="Output Size",
            font=ctk.CTkFont(weight="bold")
        ).pack(anchor="w", pady=(0, 5))
        
        size_frame = ctk.CTkFrame(content, fg_color="transparent")
        size_frame.pack(fill="x")
        
        self.width_var = ctk.StringVar(value="512")
        self.height_var = ctk.StringVar(value="512")
        
        ctk.CTkLabel(size_frame, text="Width:").pack(side="left", padx=(0, 5))
        ctk.CTkEntry(size_frame, textvariable=self.width_var, width=70).pack(side="left")
        ctk.CTkLabel(size_frame, text="Height:").pack(side="left", padx=(20, 5))
        ctk.CTkEntry(size_frame, textvariable=self.height_var, width=70).pack(side="left")
        
        # Button frame
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=(10, 20))
        
        btn_inner = ctk.CTkFrame(btn_frame, fg_color="transparent")
        btn_inner.pack(expand=True)
        
        ctk.CTkButton(
            btn_inner, text="Export",
            command=self._do_export,
            width=120
        ).pack(side="left", padx=10)
        
        ctk.CTkButton(
            btn_inner, text="Cancel",
            command=self.destroy,
            fg_color="gray40", hover_color="gray30",
            width=120
        ).pack(side="left", padx=10)
    
    def _collect_settings(self) -> ExportSettings:
        """Collect current settings from UI."""
        selected_labels = [
            cat_id for cat_id, var in self.label_vars.items()
            if var.get()
        ]
        
        try:
            w = int(self.width_var.get())
            h = int(self.height_var.get())
            rescale = (w, h) if w > 0 and h > 0 else None
        except ValueError:
            rescale = None
        
        return ExportSettings(
            format=self.format_var.get(),
            include_annotations=self.annotations_var.get(),
            include_augmentations=self.augmentations_var.get(),
            selected_labels=selected_labels,
            rescale_size=rescale
        )
    
    def _do_export(self):
        """Collect settings, close dialog, then trigger export."""
        # Collect settings BEFORE destroying
        settings = self._collect_settings()
        callback = self.on_export
        parent = self._parent
        
        # Release grab and destroy this dialog first
        try:
            self.grab_release()
        except Exception:
            pass
        
        self.destroy()
        
        # Update parent to ensure dialog is fully gone
        try:
            parent.update_idletasks()
        except Exception:
            pass
        
        # Now trigger the callback (which will open file dialog)
        if callback:
            # Use after to ensure we're completely out of this dialog's context
            parent.after(50, lambda: callback(settings))


class ProgressDialog(ctk.CTkToplevel):
    """Progress dialog for long operations."""
    
    def __init__(self, parent, title: str = "Processing..."):
        super().__init__(parent)
        
        self.title(title)
        self.geometry("350x120")
        self.resizable(False, False)
        
        self.transient(parent)
        self.grab_set()
        
        self.status_label = ctk.CTkLabel(self, text="Initializing...")
        self.status_label.pack(pady=(20, 10))
        
        self.progress = ctk.CTkProgressBar(self, width=280)
        self.progress.pack(pady=10)
        self.progress.set(0)
        
        self.protocol("WM_DELETE_WINDOW", lambda: None)
    
    def update_progress(self, value: float, status: str = None):
        self.progress.set(value)
        if status:
            self.status_label.configure(text=status)
        self.update()
    
    def complete(self, message: str = "Complete!"):
        self.progress.set(1)
        self.status_label.configure(text=message)
        self.update()
        self.after(500, self.destroy)


class AboutDialog(ctk.CTkToplevel):
    """About dialog with application info."""
    
    def __init__(self, parent):
        super().__init__(parent)
        
        self.title("About")
        self.geometry("400x350")
        self.resizable(False, False)
        
        self.transient(parent)
        self.grab_set()
        
        ctk.CTkLabel(
            self, text="Enhanced NIfTI Viewer",
            font=ctk.CTkFont(size=24, weight="bold")
        ).pack(pady=(30, 5))
        
        ctk.CTkLabel(self, text="Version 2.0").pack()
        
        features_frame = ctk.CTkFrame(self, fg_color="transparent")
        features_frame.pack(pady=20)
        
        features = [
            "• Multi-planar viewing (Axial/Sagittal/Coronal)",
            "• nnU-Net v2 augmentation preview",
            "• Window/Level adjustment",
            "• Multiple normalization methods",
            "• Batch export capabilities",
            "• Undo/Redo support",
            "• Modern CustomTkinter UI"
        ]
        
        for feature in features:
            ctk.CTkLabel(features_frame, text=feature, anchor="w").pack(anchor="w", pady=1)
        
        ctk.CTkLabel(self, text="Built with CustomTkinter", text_color="gray50").pack(pady=(20, 5))
        ctk.CTkButton(self, text="Close", command=self.destroy, width=100).pack(pady=20)


class StartupDialog(ctk.CTkToplevel):
    """Dialog for selecting image, annotation, and category folders at startup."""
    
    def __init__(self, parent=None):
        self._temp_root = None
        if parent is None:
            self._temp_root = ctk.CTk()
            self._temp_root.withdraw()
            parent = self._temp_root
        
        super().__init__(parent)
        
        self.title("NIfTI Viewer - Select Folders")
        self.geometry("550x300")
        self.resizable(False, False)
        
        self.result: Optional[Tuple[str, str, Optional[str]]] = None
        self._cancelled = False
        
        self.transient(parent)
        self.grab_set()
        
        # Center on screen
        self.update_idletasks()
        x = (self.winfo_screenwidth() - 550) // 2
        y = (self.winfo_screenheight() - 300) // 2
        self.geometry(f"550x300+{x}+{y}")
        
        # Title
        ctk.CTkLabel(
            self, text="NIfTI Viewer Setup",
            font=ctk.CTkFont(size=20, weight="bold")
        ).pack(pady=(20, 5))
        
        ctk.CTkLabel(
            self, text="Select the folders containing your NIfTI files",
            text_color="gray60"
        ).pack(pady=(0, 15))
        
        # Path variables
        self.image_path = ctk.StringVar()
        self.annotation_path = ctk.StringVar()
        self.category_path = ctk.StringVar()
        
        # Folder rows
        self._create_folder_row("Images Folder*:", self.image_path)
        self._create_folder_row("Annotations Folder*:", self.annotation_path)
        self._create_folder_row("Categories JSON:", self.category_path, is_file=True)
        
        # Info label
        self.info_label = ctk.CTkLabel(
            self, text="* Required fields",
            text_color="gray50", font=ctk.CTkFont(size=11)
        )
        self.info_label.pack(pady=(10, 10))
        
        # Buttons
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=40, pady=(5, 20))
        
        ctk.CTkButton(
            btn_frame, text="Cancel",
            command=self._on_cancel,
            fg_color="gray40", hover_color="gray30",
            width=120
        ).pack(side="left")
        
        ctk.CTkButton(
            btn_frame, text="Start Viewer",
            command=self._on_start,
            width=120
        ).pack(side="right")
        
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.focus_force()
        self.lift()
    
    def _create_folder_row(self, label: str, var: ctk.StringVar, is_file: bool = False):
        """Create a folder/file selection row."""
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="x", padx=30, pady=4)
        
        ctk.CTkLabel(frame, text=label, width=140, anchor="e").pack(side="left", padx=(0, 10))
        ctk.CTkEntry(frame, textvariable=var, width=250).pack(side="left", padx=(0, 10))
        
        if is_file:
            cmd = lambda: self._browse_file(var)
        else:
            cmd = lambda v=var: self._browse_folder(v)
        
        ctk.CTkButton(frame, text="Browse", command=cmd, width=80).pack(side="left")
    
    def _browse_folder(self, var: ctk.StringVar):
        folder = filedialog.askdirectory(title="Select Folder", parent=self)
        if folder:
            var.set(folder)
    
    def _browse_file(self, var: ctk.StringVar):
        file = filedialog.askopenfilename(
            title="Select Categories JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            parent=self
        )
        if file:
            var.set(file)
    
    def _validate(self) -> bool:
        img_path = self.image_path.get().strip()
        ann_path = self.annotation_path.get().strip()
        
        if not img_path:
            self.info_label.configure(text="Images folder is required", text_color="#FF6B6B")
            return False
        if not Path(img_path).exists() or not Path(img_path).is_dir():
            self.info_label.configure(text="Images folder does not exist", text_color="#FF6B6B")
            return False
        
        if not ann_path:
            self.info_label.configure(text="Annotations folder is required", text_color="#FF6B6B")
            return False
        if not Path(ann_path).exists() or not Path(ann_path).is_dir():
            self.info_label.configure(text="Annotations folder does not exist", text_color="#FF6B6B")
            return False
        
        cat_path = self.category_path.get().strip()
        if cat_path and not Path(cat_path).exists():
            self.info_label.configure(text="Categories file does not exist", text_color="#FF6B6B")
            return False
        
        # Check for NIfTI files
        nifti_ext = ('.nii', '.nii.gz')
        img_files = [f for f in Path(img_path).iterdir() 
                     if f.suffix in nifti_ext or f.name.endswith('.nii.gz')]
        
        if not img_files:
            self.info_label.configure(text="No NIfTI files in images folder", text_color="#FF6B6B")
            return False
        
        return True
    
    def _on_start(self):
        if self._validate():
            self.result = (
                self.image_path.get().strip(),
                self.annotation_path.get().strip(),
                self.category_path.get().strip() or None
            )
            self.destroy()
            if self._temp_root:
                self._temp_root.destroy()
    
    def _on_cancel(self):
        self._cancelled = True
        self.result = None
        self.destroy()
        if self._temp_root:
            self._temp_root.destroy()
    
    @classmethod
    def get_folders(cls) -> Optional[Tuple[str, str, Optional[str]]]:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        dialog = cls()
        dialog.wait_window()
        return dialog.result