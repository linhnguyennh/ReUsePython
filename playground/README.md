# playground

Experiments. Nothing here is imported by the pipelines. Ideas that work move into `src/`.

| File | Experiment |
|---|---|
| `seam_detect.py` | First version of the battery seam detector, with its own main loop. Now `src/vision/seam_detect.py` + `pipelines/GP7_cut_battery.py`. |
| `canny_hough_edge.py` | Canny + Hough lines on an ROI, lines merged and lifted to 3D with depth |
| `contour_to_edge.py` | Edges from contours instead of Hough lines |
| `dexined.py` | DexiNed learned edges (kornia) on a webcam |
| `dexined_line.py` | DexiNed edges → lines → 3D, on the RealSense |
| `da3_rs_claude.py` | Depth Anything 3 monocular depth vs RealSense depth at the image centre |
| `notebooks/depth_anything.ipynb` | Depth Anything on sample images |
| `sample.py` | Hello world |

`dexined*.py` need `kornia`, and `da3_rs_claude.py` needs `depth_anything_3`. Neither is in
`pyproject.toml`; install with `uv add` if needed.
