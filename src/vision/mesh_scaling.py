"""Recover the real-world scale of a mesh with unknown scale (e.g. a SAM 3D export) from one RGB-D view.

The mesh's shape is trusted; its scale and pose are not. The method splits what each sensor knows:

1. Silhouette (colour mask). Scaling the object and its distance by the same factor about the
   camera centre leaves the image unchanged. So the mask fixes the orientation, the image position
   and the size-to-distance ratio, but not the absolute size. These are found by searching
   orientations for the best silhouette match.
2. Depth. With the silhouette matched, each depth pixel and the mesh surface rendered at that pixel
   see the same point. The median ratio of the two depths is the missing factor, giving the scale.

Only the scale is used downstream. For a symmetric object the fitted rotation is ambiguous, but
every good fit agrees on the scale.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


@dataclass
class ScaleFit:
    scale: float          # mesh units -> metres
    R: np.ndarray         # (3, 3) mesh -> camera rotation
    t: np.ndarray         # (3,) camera-frame translation, metres
    iou: float            # projected mesh silhouette vs. object mask
    depth_err_m: float    # median |observed - fitted| surface depth
    score: float          # lower is better


@dataclass
class ScaleResult:
    best: ScaleFit
    fits: list[ScaleFit]   # refined candidate fits, best first
    n_depth_samples: int   # visible mesh samples compared with observed depth
    mask_sensitivity: float  # relative scale change per pixel the mask outline is off by


    @property
    def scale_spread(self) -> float:
        """Relative scale spread among fits nearly as good as the best. Large means the view is ambiguous."""
        close = [f.scale for f in self.fits if f.score <= self.best.score + 0.02]
        return (max(close) - min(close)) / self.best.scale


# ---------------------------------------------------------------- geometry helpers

def load_mesh(path) -> trimesh.Trimesh:
    """Load a GLB/OBJ/PLY as one mesh, applying the scene graph transforms. Keeps UVs and textures."""
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path} has no triangle mesh (a Gaussian-splat .ply is not a mesh)")
    return mesh


def project(X: np.ndarray, K: np.ndarray) -> np.ndarray:
    z = np.maximum(X[:, 2], 1e-6)
    return np.column_stack([K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]])


def cube_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map coordinate axes onto coordinate axes."""
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), perm] = signs
            if np.linalg.det(R) > 0:
                rots.append(R)
    return rots


def pca_frame(X: np.ndarray):
    """Centroid, principal axes (columns, right-handed, largest first) and robust extents along them."""
    c = X.mean(0)
    _, A = np.linalg.eigh(np.cov((X - c).T))
    A = A[:, ::-1].copy()
    if np.linalg.det(A) < 0:
        A[:, 2] *= -1
    ext = np.ptp(np.percentile((X - c) @ A, [2, 98], axis=0), axis=0)
    return c, A, ext


def silhouette(Xc: np.ndarray, K: np.ndarray, shape, close_px: int) -> np.ndarray:
    """Filled image-space footprint of surface samples. Closing bridges the gaps between samples
    without growing the outline, so the silhouette is not biased larger than the object."""
    uv = np.round(project(Xc, K)).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0]) & (Xc[:, 2] > 0)
    img = np.zeros(shape, np.uint8)
    img[uv[ok, 1], uv[ok, 0]] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1,) * 2)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
    flood = np.pad(img, 1)  # fill holes: whatever the border flood cannot reach is inside
    cv2.floodFill(flood, None, (0, 0), 2)
    return flood[1:-1, 1:-1] != 2


def raster_mesh(mesh: trimesh.Trimesh, max_faces=3000):
    """Vertices and faces of a copy of the mesh cut down to about max_faces triangles, for
    rasterising silhouettes. Falls back to the full mesh if open3d is missing (slower, still exact)."""
    if len(mesh.faces) <= max_faces:
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)
    try:
        import open3d as o3d
    except ImportError:
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))
    m = m.merge_close_vertices(1e-9 * mesh.scale).simplify_quadric_decimation(max_faces)
    return np.asarray(m.vertices), np.asarray(m.triangles)


def raster_silhouette(Xv: np.ndarray, F: np.ndarray, K: np.ndarray, shape) -> np.ndarray:
    """Exact silhouette: every triangle filled, which unions them (one cv2.fillPoly call would
    cancel overlaps out). Sub-pixel vertex positions via shift=2."""
    img = np.zeros(shape, np.uint8)
    keep = (Xv[F, 2] > 1e-3).all(axis=1)
    uv = np.clip(project(Xv, K), -1e5, 1e5)
    for tri in np.round(uv[F[keep]] * 4).astype(np.int32):
        cv2.fillConvexPoly(img, tri, 1, lineType=cv2.LINE_8, shift=2)
    return img.astype(bool)


# ---------------------------------------------------------------- fitting

class _Fitter:
    """Silhouette and depth comparisons, done in a crop around the mask."""

    def __init__(self, Q, V, F, depth_m, K, mask, erode_px=3):
        self.Q, self.V, self.F = Q, V, F
        ys, xs = np.nonzero(mask)
        pad = max(np.ptp(xs), np.ptp(ys))
        self.x0, self.y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
        x1, y1 = min(xs.max() + pad + 1, mask.shape[1]), min(ys.max() + pad + 1, mask.shape[0])
        self.mask = mask[self.y0:y1, self.x0:x1]
        self.K = K.copy()
        self.K[0, 2] -= self.x0
        self.K[1, 2] -= self.y0
        self.area = int(self.mask.sum())
        self.centroid_vu = np.argwhere(self.mask).mean(0)

        spacing_px = np.sqrt(self.area / (len(Q) / 2))   # gap between projected front-surface samples
        self.close_px = int(np.clip(np.ceil(1.5 * spacing_px), 1, 15))
        self.cell_px = int(np.clip(np.ceil(3 * spacing_px), 3, 32))

        # Observed depth, only inside the eroded mask: edge pixels mix object and background.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1,) * 2)
        inner = cv2.erode(self.mask.astype(np.uint8), k).astype(bool)
        self.depth = np.where(inner, depth_m[self.y0:y1, self.x0:x1], 0.0)
        n_valid = int((self.depth > 0).sum())
        if n_valid < 50:
            raise ValueError(f"Only {n_valid} valid depth pixels on the object; check the mask and depth range")
        self.z_med = float(np.median(self.depth[self.depth > 0]))
        self.size_m = float(max(np.ptp(xs), np.ptp(ys)) * self.z_med / K[0, 0])

    def _key(self, u, v):
        return (np.asarray(v) // self.cell_px) * 100_000 + np.asarray(u) // self.cell_px

    def _transform(self, s, R, t):
        return s * self.Q @ R.T + t

    def silhouette(self, s, R, t, precise: bool) -> np.ndarray:
        """precise: rasterised triangles. Otherwise splatted samples, which are faster but whose
        outline sits about half a sample spacing inside the true edge (fine for ranking, but it
        would bias the scale by about 1%)."""
        if precise:
            return raster_silhouette(s * self.V @ R.T + t, self.F, self.K, self.mask.shape)
        return silhouette(self._transform(s, R, t), self.K, self.mask.shape, self.close_px)

    def place(self, R, s, t, precise=False, rounds=3):
        """Scale and shift (s, t) so the silhouette has the mask's area and centroid, at fixed depth."""
        for _ in range(rounds):
            sil = self.silhouette(s, R, t, precise)
            if sil.sum() < 10:
                return s, t
            v, u = np.argwhere(sil).mean(0)
            z = t[2]
            t = t + np.array([(self.centroid_vu[1] - u) * z / self.K[0, 0],
                              (self.centroid_vu[0] - v) * z / self.K[1, 1], 0.0])
            s *= float(np.sqrt(self.area / sil.sum()))
        return s, t

    def iou(self, s, R, t, precise=False) -> float:
        sil = self.silhouette(s, R, t, precise)
        return float((sil & self.mask).sum() / max((sil | self.mask).sum(), 1))

    def depth_ratio(self, s, R, t):
        """Median ratio of observed to fitted depth, compared per visible mesh sample at the pixel it
        projects to; the median error after applying it; and how many samples were compared."""
        Xc = self._transform(s, R, t)
        Xc = Xc[Xc[:, 2] > 1e-3]
        uv = project(Xc, self.K)
        u, v = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
        # Visible = within a thin band of the nearest sample in its cell. A sample comparing against
        # its own pixel is unbiased however slanted the surface is; the band only keeps back faces out.
        keys = self._key(u, v)
        uk, inv = np.unique(keys, return_inverse=True)
        zmin = np.full(len(uk), np.inf)
        np.minimum.at(zmin, inv.ravel(), Xc[:, 2])
        band = max(0.002, 0.02 * self.size_m) * t[2] / self.z_med
        vis = Xc[:, 2] <= zmin[inv.ravel()] + band
        inside = vis & (u >= 0) & (u < self.depth.shape[1]) & (v >= 0) & (v < self.depth.shape[0])
        z_obs = np.zeros(len(Xc))
        z_obs[inside] = self.depth[v[inside], u[inside]]
        ok = z_obs > 0
        if ok.sum() < 20:
            return None
        lam = float(np.median(z_obs[ok] / Xc[ok, 2]))
        err = float(np.median(np.abs(z_obs[ok] - lam * Xc[ok, 2])))
        return lam, err, int(ok.sum())

    def finish(self, s, R, t):
        """Apply the depth ratio. Scaling size and distance together keeps the silhouette."""
        r = self.depth_ratio(s, R, t)
        iou = self.iou(s, R, t, precise=True)
        if r is None:
            return ScaleFit(s, R, t, iou, np.inf, np.inf), 0
        lam, err, n = r
        return ScaleFit(lam * s, R, lam * t, iou, err, (1 - iou) + 3 * err / self.size_m), n

    def polish(self, s, R, t, steps=(8.0, 4.0, 2.0, 1.0), tries=12, rng=None):
        """Local random search on rotation, re-placing after each move, to minimise the full score.
        Depth must take part: a thin object's tilt trades against its scale with almost no change
        in silhouette, but its ends then sit at the wrong depths."""
        rng = rng or np.random.default_rng(0)
        s, t = self.place(R, s, t, precise=True)
        best, n = self.finish(s, R, t)
        for sigma in steps:
            for _ in range(tries):
                dR = Rotation.from_rotvec(np.radians(sigma) * rng.normal(size=3)).as_matrix()
                # Rotate about the object centre so the object stays where it is.
                c = best.scale * best.R @ self.Q.mean(0) + best.t
                R2, t2 = dR @ best.R, c - dR @ (c - best.t)
                s2, t2 = self.place(R2, best.scale, t2, precise=True, rounds=2)
                fit, n2 = self.finish(s2, R2, t2)
                if fit.score < best.score:
                    best, n = fit, n2
        return best, n


def estimate_scale(mesh: trimesh.Trimesh, depth_m: np.ndarray, K: np.ndarray, mask: np.ndarray,
                   n_samples=10000, n_random=500, n_polish=8, seed=0) -> ScaleResult:
    """Find the factor that converts `mesh` units to metres, given a depth image aligned to colour
    (metres), the colour intrinsics K and a boolean object mask."""
    mask = mask.astype(bool)
    Q, _ = trimesh.sample.sample_surface_even(mesh, n_samples, seed=seed)
    if len(Q) < n_samples // 2:  # sample_surface_even can under-sample thin meshes
        Q, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
    Q = np.asarray(Q)
    fitter = _Fitter(Q, *raster_mesh(mesh), depth_m, K, mask)

    # Candidate orientations: mesh principal axes onto the observed depth points' axes, in all 24
    # assignments, plus uniform random rotations to cover objects that PCA describes badly.
    # Depth points from the eroded mask, gated around the median depth: a mask that bleeds onto the
    # background would otherwise drag the starting centroid and size off.
    v, u = np.nonzero(fitter.depth > 0)
    z = fitter.depth[v, u]
    near = np.abs(z - fitter.z_med) < max(fitter.size_m, 0.01)
    u, v, z = u[near] + fitter.x0, v[near] + fitter.y0, z[near]
    P = np.column_stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
    c_m, A_m, ext_m = pca_frame(Q)
    c_o, A_o, ext_o = pca_frame(P)
    rotations = [A_o @ C @ A_m.T for C in cube_rotations()]
    rotations += list(Rotation.random(n_random, random_state=seed).as_matrix())

    s0 = float(np.mean(ext_o[:2] / ext_m[:2]))
    ranked = []
    for R in rotations:
        t = c_o - s0 * R @ c_m
        s, t = fitter.place(R, s0, t)
        ranked.append((fitter.iou(s, R, t), s, R, t))
    ranked.sort(key=lambda r: -r[0])

    rng = np.random.default_rng(seed)
    fits, n_cells = [], 0
    for _, s, R, t in ranked[:n_polish]:
        fit, n = fitter.polish(s, R, t, rng=rng)
        fits.append(fit)
        n_cells = max(n_cells, n)
    fits.sort(key=lambda f: f.score)
    # The fitter works in a crop, but only the principal point moved: t is in camera coordinates.
    # Growing the outline by one pixel adds about one perimeter of area, so the linear size moves by
    # about perimeter / (2 * area). Small or thin objects in the image are the most sensitive.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    return ScaleResult(best=fits[0], fits=fits, n_depth_samples=n_cells,
                       mask_sensitivity=float(perimeter / (2 * mask.sum())))


# ---------------------------------------------------------------- output

def export_scaled_mesh(mesh: trimesh.Trimesh, scale_to_m: float, out_path, units="mm", center=True):
    """Write the mesh at real size. units='mm' suits FoundationPoseEstimator(mesh_scale=0.001)."""
    m = mesh.copy()
    m.apply_scale(scale_to_m * {"mm": 1000.0, "m": 1.0}[units])
    if center:
        m.apply_translation(-m.bounds.mean(axis=0))
    m.export(out_path)
    return m


def draw_overlay(bgr, mask, mesh, fit: ScaleFit, K, text_lines=()):
    """Mask outline in green, fitted mesh silhouette in magenta."""
    out = bgr.copy()
    V, F = raster_mesh(mesh, max_faces=20000)
    sil = raster_silhouette(fit.scale * V @ fit.R.T + fit.t, F, K, mask.shape)
    for m, color in ((mask, (0, 255, 0)), (sil, (255, 0, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, color, 2)
    for i, line in enumerate(text_lines):
        cv2.putText(out, line, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, line, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out
