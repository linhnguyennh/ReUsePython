# src/vision

Camera capture and everything that turns images into object positions.

## Camera

| File | Contents |
|---|---|
| `realsense_frame.py` | `realsense_init()` starts colour, depth and both IR streams, sets the depth sensor from `config/d435i_config.py`, and builds the optional depth filters. `realsense_get_frame()` returns depth aligned to colour, filtered. |
| `realsense_stream.py` | `RealSenseStream`: the same camera on a background thread. `frame_queue` always holds only the latest frame. Optional `on_frame(color, depth)` callback per frame. |

Pass filter switches as keyword arguments: `enable_spatial`, `enable_temporal`, `enable_decimation`,
`enable_hole_filling`. Filters run on the capture thread and hold the GIL, slowing every other
Python thread. The spatial filter as set up in `realsense_frame.py` (`filter_smooth_alpha` 1) changes
no pixels but costs 15-25 ms per frame, so leave it off unless you change its settings.

## Detection and segmentation (YOLO)

| File | Contents |
|---|---|
| `pipeline_workers.py` | Threads chained by queues: `DetectionWorker` (boxes or OBB + 3D position), `SegmentationWorker` (masks), `DisplayWorker` (drawing) |
| `detection_fn.py` | `detection_xyz` / `detection_xyz_obb`: YOLO boxes → 3D point from depth; drawing helpers |
| `segmentation_fn.py` | `segment_object` (best mask), `segment_all_objects` |
| `visual_controller.py` | Visual servoing: camera → gripper point, PD control step, stability check |
| `object_detection_old.py` | Older single-class detector, superseded by `pipeline_workers.py` |

## Other

| File | Contents |
|---|---|
| `seam_detect.py` | Seam row in a grey ROI from a vertical Sobel profile, plus the debug panels (GP7 cut) |
| `mesh_scaling.py` | Real-world scale of a mesh with unknown scale, e.g. a SAM 3D export, from one RGB-D view. Used by `src/scripts/scale_mesh_d435i.py`. |

### mesh_scaling.py in short

Scaling the object and its distance together leaves the image unchanged, so the mask cannot give
size on its own. The method searches orientations for the best silhouette match, which fixes
orientation, image position and size-to-distance ratio. The median ratio of observed to rendered
depth then gives the absolute scale. Accuracy is mostly limited by the mask outline; the result
reports how much scale each pixel of mask error is worth. Tested in `tests/test_mesh_scaling.py`.

`__init__.py` re-exports the camera functions, `detection_xyz`, `draw_detection` and
`ObjectDetection`, so `import src.vision` loads YOLO and pyrealsense2.
