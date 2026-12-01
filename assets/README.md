# assets

Object meshes for FoundationPose.

```
assets/
  <name>.glb                  mesh from SAM 3D, arbitrary scale (input)
  <name>/
    <name>.obj                real size, millimetres, centred; give this to FoundationPose
    material.mtl, material_0.png
    scale_report.json         scale, size, fit quality, warnings
    overlay.png               green = mask, magenta = fitted mesh; check they match
    capture/                  rgb.png, depth.png (16-bit mm), mask.png, cam_K.txt, meta.json
```

Made with `src/scripts/scale_mesh_d435i.py`. FoundationPose reads the mesh with
`FoundationPoseEstimator(mesh_file="assets/<name>/<name>.obj", mesh_scale=0.001)`.

`capture/` uses FoundationPose's demo-data layout, so the frame can also be used to test pose
registration. Re-run the scaling without the camera:

```bash
uv run src/scripts/scale_mesh_d435i.py --mesh assets/<name>.glb --capture assets/<name>/capture
```
