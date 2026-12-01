"""Scale a SAM 3D mesh (.glb) to real size from one D435i RGB-D view, for FoundationPose.

SAM 3D Objects returns the right shape at an arbitrary scale. This script measures the real object
with the D435i and writes the mesh at real size:

  1. A live view opens. Put the object 0.3-0.6 m from the camera, filling a good part of the image,
     and press SPACE to freeze. Depth is the median of a few frames.
  2. Segment the object with SAM 2: left click = object, right click (or ctrl+click) = background,
     or press A for an automatic prompt from depth. ENTER accepts the mask.
  3. The mesh is fitted to the mask and depth, and the result is written to assets/<name>/<name>.obj,
     in millimetres by default to match FoundationPoseEstimator(mesh_scale=0.001).

The capture (rgb, depth, mask, intrinsics) is saved to assets/<name>/capture/, so the fit can be rerun
without the camera, e.g. after editing the mesh in Blender.

Run from the repo root:
    python src/scripts/scale_mesh_d435i.py --mesh ~/Downloads/battery.glb --name battery
    python src/scripts/scale_mesh_d435i.py --mesh battery.glb --capture assets/battery/capture
    python src/scripts/scale_mesh_d435i.py --mesh battery.glb --prompt auto         # auto, confirm with ENTER
    python src/scripts/scale_mesh_d435i.py --mesh battery.glb --prompt auto --yes   # no window at all
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.vision.mesh_scaling import draw_overlay, estimate_scale, export_scaled_mesh, load_mesh  # noqa: E402

WINDOW = "scale mesh (D435i)"
RETAKE = "retake"
_clicks: list[tuple[int, int, int]] = []   # (x, y, label) from the mouse callback


# ---------------------------------------------------------------- segmentation

class Segmenter:
    """SAM 2 via ultralytics. The image is encoded once; each prompt then takes ~15 ms."""

    def __init__(self, weights: Path):
        from ultralytics.models.sam import SAM2Predictor
        weights.parent.mkdir(parents=True, exist_ok=True)  # ultralytics downloads into it if missing
        self.pred = SAM2Predictor(overrides=dict(model=str(weights), task="segment", mode="predict",
                                                 imgsz=1024, conf=0.25, save=False, verbose=False))

    def set_image(self, bgr):
        self.pred.set_image(bgr)

    def __call__(self, points, labels, box=None):
        if not points and box is None:
            return None
        kwargs = {}
        if points:
            kwargs.update(points=[points], labels=[labels])  # one object, several points
        if box is not None:
            kwargs["bboxes"] = [box]
        r = self.pred(**kwargs)[0]
        if r.masks is None:
            return None
        return clean_mask(r.masks.data[0].cpu().numpy() > 0.5, points, labels)


def clean_mask(mask, points, labels):
    """Keep the blobs under the object clicks (else the largest blob) and fill holes."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8))
    if n <= 1:
        return None
    keep = {lab[y, x] for (x, y), l in zip(points, labels) if l == 1 and lab[y, x] > 0}
    if not keep:
        keep = {1 + int(np.argmax(np.bincount(lab.ravel())[1:]))}
    out = np.isin(lab, list(keep)).astype(np.uint8)
    flood = np.pad(out, 1)
    cv2.floodFill(flood, None, (0, 0), 2)
    return flood[1:-1, 1:-1] != 2


def auto_box(depth_m, K, min_height=0.01, max_height=0.4, seed=0):
    """A prompt without clicking: the box around the most central object standing on the dominant
    plane (the table). Returns [x0, y0, x1, y1] or None."""
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W]
    X = np.dstack([(u - K[0, 2]) * depth_m / K[0, 0], (v - K[1, 2]) * depth_m / K[1, 1], depth_m])
    valid = (depth_m > 0.1) & (depth_m < 2.0)
    pts = X[valid][::17]
    if len(pts) < 100:
        return None

    rng = np.random.default_rng(seed)
    best_count, plane = 0, None
    for _ in range(300):  # RANSAC plane
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        count = int((np.abs(pts @ n - n @ a) < 0.006).sum())
        if count > best_count:
            best_count, plane = count, (n, -n @ a)
    n, d = plane
    if d < 0:  # put the camera on the positive side, so things on the table have positive height
        n, d = -n, -d

    h = X @ n + d
    above = (valid & (h > min_height) & (h < max_height)).astype(np.uint8)
    above = cv2.morphologyEx(above, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_lab, _, stats, cents = cv2.connectedComponentsWithStats(above)
    best_i, best_score = None, 0.0
    for i in range(1, n_lab):
        x, y, w, hh, area = stats[i]
        if area < 0.002 * H * W:
            continue
        touches_border = x == 0 or y == 0 or x + w >= W or y + hh >= H
        off_centre = np.hypot(cents[i][0] - W / 2, cents[i][1] - H / 2) / np.hypot(W, H)
        score = area * np.exp(-(off_centre / 0.25) ** 2) * (0.2 if touches_border else 1.0)
        if score > best_score:
            best_i, best_score = i, score
    if best_i is None:
        return None
    x, y, w, hh, _ = stats[best_i]
    return [int(x), int(y), int(x + w), int(y + hh)]


# ---------------------------------------------------------------- UI

def _on_mouse(event, x, y, flags, _):
    if event == cv2.EVENT_LBUTTONDOWN:
        _clicks.append((x, y, 0 if flags & cv2.EVENT_FLAG_CTRLKEY else 1))
    elif event == cv2.EVENT_RBUTTONDOWN:
        _clicks.append((x, y, 0))


def open_window():
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)  # no Qt right-click menu
    cv2.setMouseCallback(WINDOW, _on_mouse)


def put_text(img, lines, bottom=False):
    for i, line in enumerate(lines):
        y = img.shape[0] - 12 - 22 * (len(lines) - 1 - i) if bottom else 25 + 22 * i
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def draw_prompts(bgr, mask, state, help_lines):
    out = bgr.copy()
    if mask is not None:
        out[mask] = (0.5 * out[mask] + 0.5 * np.array([255, 120, 0])).astype(np.uint8)
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (255, 200, 0), 2)
    if state["box"] is not None:
        x0, y0, x1, y1 = state["box"]
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2)
    for (x, y), l in zip(state["points"], state["labels"]):
        cv2.circle(out, (x, y), 6, (0, 220, 0) if l else (0, 0, 255), -1)
        cv2.circle(out, (x, y), 6, (255, 255, 255), 1)
    put_text(out, help_lines, bottom=True)
    return out


def segment(seg: Segmenter, bgr, depth_m, K, prompt: str, interactive: bool, allow_retake: bool):
    """Returns (mask, prompt state), (None, None) on quit, or (RETAKE, None)."""
    seg.set_image(bgr)
    state = {"points": [], "labels": [], "box": None}
    if prompt == "auto":
        state["box"] = auto_box(depth_m, K)
        if state["box"] is None:
            print("Automatic prompt found no object standing on a plane; click it instead.")
    mask = seg(state["points"], state["labels"], state["box"])
    if not interactive:
        return mask, state

    help_lines = ["L-click: object   R-click/ctrl+click: background   A: auto   U: undo   R: reset",
                  "ENTER: accept" + ("   SPACE: retake" if allow_retake else "") + "   Q: quit"]
    _clicks.clear()
    while True:
        cv2.imshow(WINDOW, draw_prompts(bgr, mask, state, help_lines))
        key = cv2.waitKey(20) & 0xFF
        if _clicks:
            for x, y, label in _clicks:
                state["points"].append([x, y])
                state["labels"].append(label)
            _clicks.clear()
            mask = seg(state["points"], state["labels"], state["box"])
        if key in (13, 10) and mask is not None and mask.any():
            return mask, state
        if key == ord("u") and state["points"]:
            state["points"].pop()
            state["labels"].pop()
            mask = seg(state["points"], state["labels"], state["box"])
        elif key == ord("r"):
            state = {"points": [], "labels": [], "box": None}
            mask = None
        elif key == ord("a"):
            state["box"] = auto_box(depth_m, K)
            mask = seg(state["points"], state["labels"], state["box"])
        elif key == 32 and allow_retake:
            return RETAKE, None
        elif key in (ord("q"), 27):
            return None, None


# ---------------------------------------------------------------- camera

def freeze(cfg, realsense_get_frame, n_frames):
    """Colour of the last frame, and the per-pixel median depth (metres) over n_frames. Pixels
    without depth in most frames are set to 0."""
    color, depths = None, []
    while len(depths) < n_frames:
        c, d = realsense_get_frame(cfg)
        if c is None:
            continue
        color = np.asanyarray(c.get_data()).copy()
        depths.append(np.asanyarray(d.get_data()).astype(np.float32))
    stack = np.stack(depths)
    stack[stack == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels
        depth = np.nanmedian(stack, axis=0) * cfg.depth_scale
    depth[np.isnan(stack).mean(0) > 0.5] = 0
    return color, np.nan_to_num(depth)


def capture_from_camera(args):
    from src.vision.realsense_frame import realsense_get_frame, realsense_init

    cfg = realsense_init(args.width, args.height, args.fps, enable_spatial=True, enable_temporal=True)
    ci = cfg.color_intrinsics
    K = np.array([[ci.fx, 0, ci.ppx], [0, ci.fy, ci.ppy], [0, 0, 1.0]])
    seg = Segmenter(args.sam_weights)
    try:
        while True:
            if args.yes:
                for _ in range(30):  # let exposure and the temporal filter settle
                    realsense_get_frame(cfg)
            else:
                open_window()
                while True:
                    c, d = realsense_get_frame(cfg)
                    if c is None:
                        continue
                    view = np.asanyarray(c.get_data()).copy()
                    put_text(view, ["SPACE: freeze frame   Q: quit",
                                    "Object 0.3-0.6 m away, large in the image"], bottom=True)
                    cv2.imshow(WINDOW, view)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 32:
                        break
                    if key in (ord("q"), 27):
                        return None
            print(f"Capturing {args.frames} frames...")
            bgr, depth = freeze(cfg, realsense_get_frame, args.frames)
            mask, state = segment(seg, bgr, depth, K, args.prompt, interactive=not args.yes, allow_retake=True)
            if isinstance(mask, str):  # RETAKE
                continue
            if mask is None:
                return None
            return bgr, depth, K, mask, state
    finally:
        cfg.pipeline.stop()


def save_capture(d: Path, bgr, depth_m, K, mask, meta):
    """Same layout as FoundationPose's demo data (depth as 16-bit PNG in mm, cam_K.txt)."""
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "rgb.png"), bgr)
    cv2.imwrite(str(d / "depth.png"), np.round(depth_m * 1000).astype(np.uint16))
    cv2.imwrite(str(d / "mask.png"), mask.astype(np.uint8) * 255)
    np.savetxt(d / "cam_K.txt", K)
    (d / "meta.json").write_text(json.dumps(meta, indent=2))


def load_capture(d: Path):
    bgr = cv2.imread(str(d / "rgb.png"))
    depth = cv2.imread(str(d / "depth.png"), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise SystemExit(f"{d} needs rgb.png and depth.png")
    m = cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE)
    return bgr, depth.astype(np.float64) / 1000.0, np.loadtxt(d / "cam_K.txt"), (m > 0 if m is not None else None)


# ---------------------------------------------------------------- main

MESH_EXTS = {".glb", ".gltf", ".obj", ".ply", ".stl"}


def resolve_mesh_path(parser, path: Path) -> Path:
    """Accept a mesh file, or a folder holding exactly one mesh."""
    if path.is_dir():
        meshes = sorted(f for f in path.iterdir() if f.suffix.lower() in MESH_EXTS)
        if len(meshes) != 1:
            parser.error(f"{path} holds {len(meshes)} mesh files; pass one: "
                         + ", ".join(m.name for m in meshes))
        return meshes[0]
    if not path.is_file():
        hint = ""
        if "wsl.localhost" in str(path) or ":" in path.name:
            hint = (" It looks like a Windows path; inside WSL use the Linux path, "
                    "e.g. /home/<user>/... or /mnt/c/Users/...")
        parser.error(f"mesh not found: {path}.{hint}")
    return path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mesh", type=Path, required=True, help="mesh from SAM 3D (.glb; .obj/.ply also work)")
    p.add_argument("--name", help="asset name (default: the mesh file name)")
    p.add_argument("--out", type=Path, default=ROOT / "assets", help="output root (default: assets/)")
    p.add_argument("--units", choices=["mm", "m"], default="mm",
                   help="units of the written mesh; mm suits FoundationPoseEstimator(mesh_scale=0.001)")
    p.add_argument("--prompt", choices=["click", "auto"], default="click",
                   help="auto: start from the object standing on the table nearest the image centre")
    p.add_argument("--yes", action="store_true", help="no window: capture, auto-segment and accept (needs --prompt auto)")
    p.add_argument("--capture", type=Path, help="reuse a saved capture folder instead of the camera")
    p.add_argument("--resegment", action="store_true", help="with --capture: segment again instead of reusing mask.png")
    p.add_argument("--frames", type=int, default=15, help="depth frames to take the median of (default 15)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--sam-weights", type=Path, default=ROOT / "models" / "sam" / "sam2.1_b.pt",
                   help="SAM 2 weights; downloaded on first use")
    args = p.parse_args()
    args.mesh = resolve_mesh_path(p, args.mesh)
    if args.yes and args.prompt != "auto":
        p.error("--yes needs --prompt auto (there is nobody to click)")
    return args


def main():
    args = parse_args()
    name = args.name or args.mesh.stem
    out_dir = args.out / name
    mesh = load_mesh(args.mesh)  # fail before opening the camera
    print(f"Loaded {args.mesh}: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    if args.capture:
        bgr, depth, K, mask = load_capture(args.capture)
        if mask is None or args.resegment:
            if not args.yes:
                open_window()
            mask, state = segment(Segmenter(args.sam_weights), bgr, depth, K, args.prompt,
                                  interactive=not args.yes, allow_retake=False)
            if mask is None:
                return 1
            save_capture(args.capture, bgr, depth, K, mask, {"prompt": state, "resegmented": True})
        capture_dir = args.capture
    else:
        got = capture_from_camera(args)
        if got is None:
            return 1
        bgr, depth, K, mask, state = got
        capture_dir = out_dir / "capture"
        save_capture(capture_dir, bgr, depth, K, mask, {
            "time": datetime.now().isoformat(timespec="seconds"), "frames": args.frames,
            "resolution": [args.width, args.height], "prompt": state})
        print(f"Capture saved to {capture_dir}")
    if mask is None or not mask.any():
        raise SystemExit("No object mask")

    print("Fitting the mesh to the mask and depth...")
    res = estimate_scale(mesh, depth, K, mask)
    fit = res.best

    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = out_dir / f"{name}.obj"
    scaled = export_scaled_mesh(mesh, fit.scale, mesh_path, units=args.units)
    size = np.sort(scaled.bounding_box_oriented.primitive.extents)[::-1]
    size_mm = size * (1 if args.units == "mm" else 1000)
    z_med = float(np.median(depth[mask & (depth > 0)]))

    warn = []
    if fit.iou < 0.9:
        warn.append(f"Silhouette match is weak (IoU {fit.iou:.2f}). Check overlay.png: the mask may be wrong, "
                    "or the SAM 3D shape differs from the real object.")
    if res.scale_spread > 0.03:
        warn.append(f"Fits from different orientations disagree on scale by {100 * res.scale_spread:.1f}%. "
                    "Capture from a view that shows more of the object's shape.")
    if res.mask_sensitivity > 0.02:
        warn.append(f"Each pixel of mask error moves the scale by {100 * res.mask_sensitivity:.1f}%. "
                    "Move closer or use a higher resolution so the object covers more pixels.")
    if z_med < 0.28:
        warn.append(f"The object is {z_med:.2f} m away; D435i depth is unreliable below ~0.28 m.")

    report = {
        "mesh_in": str(args.mesh.resolve()), "mesh_out": str(mesh_path.resolve()), "units": args.units,
        "scale_mesh_units_to_m": fit.scale,
        "size_mm_oriented_box": [round(float(x), 1) for x in size_mm],
        "silhouette_iou": round(fit.iou, 4),
        "depth_err_mm": round(fit.depth_err_m * 1000, 2),
        "scale_spread_pct": round(100 * res.scale_spread, 2),
        "scale_pct_per_mask_px": round(100 * res.mask_sensitivity, 2),
        "object_distance_m": round(z_med, 3),
        "capture": str(capture_dir.resolve()),
        "warnings": warn,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "scale_report.json").write_text(json.dumps(report, indent=2))

    lines = [f"Size {size_mm[0]:.1f} x {size_mm[1]:.1f} x {size_mm[2]:.1f} mm",
             f"IoU {fit.iou:.3f}  depth err {fit.depth_err_m * 1000:.1f} mm  "
             f"+/-{100 * res.mask_sensitivity:.1f}% per mask px"]
    overlay = draw_overlay(bgr, mask, mesh, fit, K, lines)
    cv2.imwrite(str(out_dir / "overlay.png"), overlay)

    print(f"\nWrote {mesh_path} ({args.units})")
    print(f"  size (oriented box): {size_mm[0]:.1f} x {size_mm[1]:.1f} x {size_mm[2]:.1f} mm"
          "  <- check one dimension with a caliper")
    print(f"  silhouette IoU {fit.iou:.3f}, depth error {fit.depth_err_m * 1000:.1f} mm, "
          f"{100 * res.mask_sensitivity:.1f}% scale per pixel of mask error")
    for w in warn:
        print(f"  WARNING: {w}")
    print(f"  overlay: {out_dir / 'overlay.png'} (green = mask, magenta = fitted mesh)")
    if args.units == "mm":
        print("  FoundationPoseEstimator(mesh_file=..., mesh_scale=0.001)")
    else:
        print("  FoundationPoseEstimator(mesh_file=..., mesh_scale=1.0)")

    if not args.yes:
        open_window()
        put_text(overlay, ["Any key: close"], bottom=True)
        cv2.imshow(WINDOW, overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
