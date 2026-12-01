# src/pose_math

Geometry on poses and vectors: no camera, no I/O.

| File | Contents |
|---|---|
| `pose_process_fn.py` | 4x4 pose helpers: `transform_pose` (e.g. camera → gripper frame), axis getters, `align_axis` / `rotation_alignment_matrix`, `signed_angle` / `symmetric_angle`, `pre_grasp_xyz`, `is_pointing_away`, Euler angles |
| `vector_helper.py` | `make_3d_vector(start, end)` and `rotate_vector_to_frame(v, R)` (GP7 cut: camera vectors → robot base) |
| `pose_worker.py` | `PoseWorker`: a thread that turns poses from a queue into Euler angles. Not used by the current pipelines. |

Poses are 4x4 homogeneous matrices in metres. Rotations use `scipy.spatial.transform.Rotation`.
