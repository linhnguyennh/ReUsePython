# src/pose_estimation

FoundationPose 6D pose estimation, run in-process (Linux only). Needs the FoundationPose checkout
at `~/FoundationPose` (weights, `mycpp` built for Python 3.12) and the dependencies in
`pyproject.toml`; see the root README for the CUDA 12.8 build.

| File | Contents |
|---|---|
| `foundationpose_class.py` | `FoundationPoseEstimator`: `register()` on a frame with a mask, then `track()`. `reset()` forgets the object. `mesh_scale` converts mesh units to metres (0.001 for a mesh in mm). Imports `estimater`, so the checkout must be on `sys.path` first; use `load_estimator()`. |
| `tracker.py` | `load_estimator()`: checks the checkout and mesh, puts the checkout on `sys.path`, loads the weights. `PoseTracker`: per-frame logic (below). `PoseEstimationWorker`: runs a tracker on a thread, fed by `SegmentationWorker.mask_queue`, newest pose in `pose_queue`. With a `view_feed`, also reports each pose and status for the live window. A `gpu_lock` shared with the `SegmentationWorker` makes YOLO and FoundationPose take turns. |
| `viewer.py` | Live window at camera rate. `ViewFeed` collects the newest camera frame, YOLO mask, pose and status from their threads; `render_view()` draws the camera image with the mask, pose box and axes (X red, Y green, Z blue) and status, depth and mask below; `PoseViewer` shows it, call `pump()` from the main thread. Mask and pose can trail the image by a frame or two. Enabled with `GP7PoseStation(settings, publish_views=True)`. |

## Speed

Measured 2026-12-02 on the RTX 2000 Ada laptop GPU, tracking, with the live window: about 10 poses/s
(YOLO ~22 ms + tracking ~70 ms per frame), window at 30 fps. What it takes to get there:

- YOLO and FoundationPose take turns (`gpu_lock`) and YOLO only segments a new frame once the
  previous mask was used (`wait_for_consumer`). Running side by side, each took 3-4 times longer.
- No thread may poll a queue in a loop: Python threads share one GIL, so a polling thread slows
  all others down. The same goes for RealSense filters, which hold the GIL while they run (the
  spatial filter cost 15-25 ms per frame, which is why it is off in `config/gp7_6d.yaml`).

## PoseTracker

1. Mask smaller than `min_mask_pixels` → no object. Forget it, register again when it is back.
2. Not registered yet → register (about 5 s). Otherwise track (fast).
3. Every pose is checked: the mesh outline drawn at the pose is compared with the YOLO mask of the
   same frame. IoU below `min_mask_iou` → pose dropped. `max_bad_frames` drops in a row → register
   again. Tracking cannot tell by itself when it has lost the object (e.g. it moved during
   registration); it just keeps returning poses.

Input: RGB (not BGR), depth in mm aligned to colour, camera matrix K of the colour stream.
`PoseEstimationWorker` does the conversion from RealSense frames.

`GP7PoseStation` (`src/stations/gp7_6d.py`) wires it up from the `pose_estimation:` section of
`config/gp7_6d.yaml`. The ROS 2 node `~/ros2_ws/src/reuse_ros/reuse_ros/foundationpose_node.py`
imports `FoundationPoseEstimator` and has its own copy of the tracker logic.
