# src/foundationpose_server

Code that runs inside the FoundationPose docker container, not in this repo's venv. It imports
`estimater` and `ws_color_depth_helper`, which only exist in the FoundationPose checkout
(`~/FoundationPose`), so importing it here fails.

| File | Contents |
|---|---|
| `foundationpose_class.py` | `FoundationPoseEstimator`: register on the first frame with a mask, then track. `reset()` re-registers. `mesh_scale` converts mesh units to metres (0.001 for a mesh in mm). |
| `server_fp.py` | FastAPI websocket server on port 8000: receives frames from `StreamClientWebSocket`, runs the estimator on a worker thread, sends poses back, and shows a debug window |

Also imported by the ROS 2 node `~/ros2_ws/src/reuse_ros/reuse_ros/foundationpose_node.py`.

## Running

In the container, from the FoundationPose checkout, with these files next to `estimater.py`:

```bash
python server_fp.py
```

Before starting, set `K` (colour intrinsics, from `src/scripts/get_rs_intrinsic.py`) and `mesh_file`
in the `__main__` block. Meshes made with `src/scripts/scale_mesh_d435i.py` are in millimetres,
which matches `mesh_scale=0.001`.

## Keep in sync

`~/FoundationPose` has its own copies of both files, and they have diverged from these. Decide which
copy is the source and copy it over the other after changes.
