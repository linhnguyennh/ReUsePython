# src/utils

Small helpers used across the repo, plus a few RealSense tools.

## Helpers (imported)

| File | Contents |
|---|---|
| `queue_helper.py` | `put_latest(queue, item)`: drop the old item if the queue is full, so consumers always get the newest frame |
| `logger_helper.py` | `log_title(logger, title)`: centred `=====` banner line |
| `visualise_frame.py` | `draw_depth()`: depth (mm) → colour-mapped image |
| `plotter.py` | Bar charts comparing model metrics and latency |

## Tools (run directly)

| File | Purpose |
|---|---|
| `realsense_record.py` | Record colour + depth to a `.bag` file |
| `realsense_playback.py` | Play a `.bag` file back |
| `realsense_save.py` | Save frames as images for a training dataset (`data/...`) |
| `plot_latency_ncnn_pt.py` | Latency chart, PyTorch vs NCNN (numbers typed in) |
| `check_cuda.py` | Same as `src/scripts/check_cuda.py` |
