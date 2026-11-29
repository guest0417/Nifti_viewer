# NIfTI Viewer

A desktop viewer for reviewing NIfTI images alongside their segmentation masks. It shows axial, coronal, and sagittal slices with label overlays.

## Install

Use a desktop environment with Python 3.9 or newer and Tkinter. From the repository root, create a virtual environment and install the dependencies.

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```sh
# macOS or Linux
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## Start the viewer

**Folder picker.** Run the application and choose the image folder and the annotation folder.

```powershell
.\.venv\Scripts\python.exe main.py
```

On macOS or Linux, use `./.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

**Command line.** Supply both folders with `--images` (`-i`) and `--annotations` (`-a`). Quote paths with spaces.

```powershell
.\.venv\Scripts\python.exe main.py -i ".\data\images" -a ".\data\masks"
```

## Pair an image with its mask

Keep images and masks in separate folders. The viewer checks the immediate contents of each folder and matches the exact, case-sensitive filename after stripping `.nii` or `.nii.gz`.

```text
data/
├── images/
│   ├── case001.nii.gz
│   └── case002.nii
└── masks/
    ├── case001.nii
    └── case002.nii.gz
```

- `case001.nii.gz` and `case001.nii` match because both have the base name `case001`. Keep one file per base name in each folder.
- A suffix such as `_0000` or `_seg` is part of the base name. For example, `case001_0000.nii.gz` and `case001.nii.gz` will not pair. Use the same base name for both copies.
- Files without a match are skipped and reported in the startup log. If the viewer reports zero pairs, check that you selected the correct folders and that the base names match.
- Use masks on the same voxel grid as the image, with matching dimensions and NIfTI affine. The viewer pairs by filename and overlays by voxel index. Check alignment before review if the files came from different processing steps.

## Label names

The viewer can infer category IDs from the masks. To show your own names, copy [`categories.json`](categories.json), set the `id` and `name` for each of your mask labels, and pass the file with `-c`.

```powershell
.\.venv\Scripts\python.exe main.py -i ".\data\images" -a ".\data\masks" -c ".\my-categories.json"
```
