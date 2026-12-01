# src/scripts

Stand-alone tools, run by hand. Not imported by the pipelines.

| Script | Purpose |
|---|---|
| `scale_mesh_d435i.py` | Scale a SAM 3D mesh to real size with one D435i view, for FoundationPose (below) |
| `capture_rs.py` | Live colour view; SPACE saves a frame (dataset collection) |
| `get_rs_intrinsic.py` | Print the colour intrinsics and depth scale (for FoundationPose `K`) |
| `edge_detection.py` | Live Canny edges with all depth filters on |
| `data_plot.py` | Plot a control-log CSV from the HC10DTP pipeline: `python src/scripts/data_plot.py <csv>` |
| `export.py` | Export a YOLO model to NCNN |
| `check_cuda.py` | Print whether PyTorch sees the GPU |

## scale_mesh_d435i.py

SAM 3D Objects returns the right shape at an arbitrary scale. This script measures the real object
and writes the mesh at real size, in millimetres, to `assets/<name>/`.

```bash
uv run src/scripts/scale_mesh_d435i.py --mesh assets/eas_cylindrical.glb --name eas_cylindrical
```

1. Live view: put the object 0.3-0.6 m away, large in the image, and press SPACE to freeze. Depth is
   the median of 15 frames.
2. Segment with SAM 2: left click = object, right click or ctrl+click = background, `A` = automatic
   prompt from depth, `U` undo, `R` reset. ENTER accepts.
3. Output: `<name>.obj` + texture, `scale_report.json`, `overlay.png` (green = mask, magenta = fitted
   mesh), and `capture/`.

| Option | Effect |
|---|---|
| `--capture assets/<name>/capture` | Re-fit from the saved capture, no camera (`--resegment` redoes the mask) |
| `--prompt auto` | Start from the object standing on the table nearest the image centre |
| `--prompt auto --yes` | No window at all |
| `--units m` | Metres instead of mm (then `mesh_scale=1.0` in FoundationPose) |
| `--width/--height/--fps` | Camera mode, default 1280x720 at 15 fps |

Check one dimension with calipers the first time. The report says how much 1 px of mask error
moves the scale; above 2 %/px, move closer.

## yolo/

YOLO training and quick tests. Paths are hard-coded and written Windows-style (`\`), so edit them before running on Linux.

| Script | Purpose |
|---|---|
| `train.py` | Fine-tune an OBB model on a dataset in `data/` |
| `train_from_beginning.py` | Train `yolo11n-seg` from the pretrained checkpoint |
| `live_predict.py` / `live_predict_seg.py` | Live detection / segmentation on the RealSense |
| `predict.py` | Predict on a webcam or image |
| `01_detection.py` | Early threaded RealSense + YOLO test |
| `02_model_export_quantize.ipynb`, `03_yolo_model_export.ipynb` | Export and quantisation notebooks |
