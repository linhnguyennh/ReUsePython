# src/stations

A station is a cell's vision packed into one object that a pipeline can call. It knows nothing
about the PLC: the pipeline decides when to ask and where to send the answer. That keeps vision
testable without the PLC (see `tests/test_gp7_6d_station.py`, `hardware_tests/test_GP7_6D_vision_only.py`).

| File | Contents |
|---|---|
| `gp7_6d.py` | `GP7PoseStation`: camera → YOLO segmentation → FoundationPose → `GraspResult` (pre-grasp, wrist rotation, approach). `compute_grasp()` is the pure math, unit tested. |
| `errors.py` | `StationError` carrying an `ErrorCode`. Codes 1-99 are shared by every station, 100+ are station-specific. |

```python
with GP7PoseStation(settings) as station:      # loads FoundationPose, starts camera and workers
    try:
        result = station.get_6d_pose(timeout_s=0.5)
    except StationError as e:
        if e.code == ErrorCode.TIMEOUT: ...    # no pose yet, ask again
```

Commands raise `StationError` instead of returning `None`, so the caller always knows why one failed.
