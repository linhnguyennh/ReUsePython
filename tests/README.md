# tests

pytest unit tests. They need no camera, GPU, PLC or pose server, so they run anywhere.

```bash
uv run pytest
```

| File | Covers |
|---|---|
| `test_gp7_6d_station.py` | `compute_grasp` geometry, PLC array conventions, station error handling |
| `test_opcua_node_map.py` | S7 node id building, `plc_opcua_nodes.yaml` covers every pipeline's `PLCVar`s, reads and writes through a fake client |
| `test_mesh_scaling.py` | Mesh scale recovery on synthetic depth renders; scaled export in mm |

`pyproject.toml` limits collection to this folder and disables the ROS 2 Jazzy pytest plugins,
which break pytest 9 when ROS is sourced. Scripts that need hardware go in `hardware_tests/`.
