"""Scale recovery for SAM 3D meshes, on synthetic depth renders. Needs no camera or GPU."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from src.vision.mesh_scaling import estimate_scale, export_scaled_mesh

K = np.array([[615.0, 0, 320], [0, 615.0, 240], [0, 0, 1]])
H, W = 480, 640


def render(mesh_m, R, t, noise_m=0.001, seed=0):
    """Depth image (metres) and mask of a mesh seen by K: z-buffered dense surface samples, plus a
    background plane behind it."""
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface(mesh_m, 400_000, seed=seed)
    X = pts @ R.T + t
    u = np.round(K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.full(H * W, np.inf)
    np.minimum.at(depth, v[ok] * W + u[ok], X[ok, 2])
    depth = depth.reshape(H, W)
    mask = np.isfinite(depth)
    depth[mask] += rng.normal(0, noise_m, mask.sum())
    depth[~mask] = 0.6
    return depth, mask


def as_generated(mesh_m, k, seed):
    """What an image-to-3D model hands back: same shape, arbitrary scale, orientation and offset."""
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    T[:3, 3] = [0.3, 0.1, -0.2]
    m = mesh_m.copy()
    m.apply_transform(T)
    m.apply_scale(k)
    return m


@pytest.mark.parametrize("shape, euler", [
    (trimesh.creation.box([0.12, 0.06, 0.03]), [25, -35, 0]),
    (trimesh.creation.cylinder(0.009, 0.065), [35, -35, 15]),
])
def test_recovers_real_scale(shape, euler):
    R = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
    depth, mask = render(shape, R, np.array([0.02, -0.01, 0.42]))
    k = 3.7
    res = estimate_scale(as_generated(shape, k, seed=1), depth, K, mask)

    assert res.best.scale * k == pytest.approx(1.0, abs=0.015)
    assert res.best.iou > 0.95


def test_export_writes_millimetres_centred(tmp_path):
    mesh = trimesh.creation.box([2.0, 1.0, 0.5])
    out = export_scaled_mesh(mesh, scale_to_m=0.05, out_path=tmp_path / "obj.obj", units="mm")

    np.testing.assert_allclose(out.extents, [100, 50, 25])
    np.testing.assert_allclose(out.bounds.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(trimesh.load(tmp_path / "obj.obj").extents, [100, 50, 25], rtol=1e-6)
