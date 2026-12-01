# models

Model weights. `models/` and `*.pt` are gitignored, so copy weights between machines by hand.

| Path | Model | Used by |
|---|---|---|
| `focus1/morrow_segmentation/best.pt` | YOLO segmentation, Morrow battery (Focus1 project) | `config/gp7_6d.yaml` → GP7 6D pipeline |
| `sam/sam2.1_b.pt` | SAM 2.1 base, downloaded on first use | `src/scripts/scale_mesh_d435i.py` |

Training runs (`src/scripts/yolo/train*.py`) write to `models/focus1/retrain_*/`.
