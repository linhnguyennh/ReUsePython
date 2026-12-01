# src

The library the pipelines are built from. Import as `src.<package>` from the repo root.

| Package | What it does |
|---|---|
| [`vision/`](vision/README.md) | RealSense capture, YOLO detection/segmentation workers, seam detection, mesh scaling |
| [`communication/`](communication/README.md) | OPC UA (PLC, robot controller), websocket client/server for FoundationPose, HTTP test |
| [`stations/`](stations/README.md) | A cell's vision as one callable unit (`GP7PoseStation`), plus shared error codes |
| [`pose_math/`](pose_math/README.md) | Frame transforms, axis alignment, grasp angles, vector helpers |
| [`foundationpose_server/`](foundationpose_server/README.md) | Code that runs inside the FoundationPose docker container |
| [`calibration/`](calibration/README.md) | Camera intrinsics and hand-eye calibration with a ChArUco board |
| [`scripts/`](scripts/README.md) | Stand-alone tools: capture, mesh scaling, YOLO training/export, plots |
| [`utils/`](utils/README.md) | Small helpers (queues, logging, plots) and RealSense record/playback |
| [`robot_panel/`](robot_panel/README.md) | Panel web UI to start jobs and toggle servo on a YRC1000 (older client) |

How they fit together in the GP7 6D cell:

```
vision.RealSenseStream ─▶ vision.SegmentationWorker (YOLO mask)
          │                          │
          └──── rgb + depth + mask ──┴─▶ communication.ws.StreamClientWebSocket
                                                 │  websocket
                                                 ▼
                                   foundationpose_server (docker) ─▶ 6D pose
                                                 │
stations.GP7PoseStation ◀── pose ────────────────┘
          │  pose_math: camera → gripper, grasp angles
          ▼
pipelines/GP7_6D_battery_vacuum_pnp.py ─▶ communication.opcua ─▶ PLC ─▶ robot
```
