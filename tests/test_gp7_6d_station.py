"""GP7 6D station tests that need no camera, GPU, pose server or PLC."""
from queue import Queue

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from config.settings import GP7PnPSettings
from pipelines.GP7_6D_battery_vacuum_pnp import to_gp7_plc_arrays
from src.stations.errors import ErrorCode, StationError
from src.stations.gp7_6d import GP7PoseStation, GraspResult, compute_grasp

ROBOT_Z = np.array([0, 0, 1])
OFFSET_M = 0.120
DEPTH_M = 0.06


def make_pose(rotation: Rotation, position) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rotation.as_matrix()
    pose[:3, 3] = position
    return pose


def test_object_y_already_along_robot_z_needs_no_rotation():
    # Rotating +90 deg about X maps the object's Y axis onto robot Z
    pose = make_pose(Rotation.from_euler("x", 90, degrees=True), [0.1, 0.2, 0.3])

    result = compute_grasp(pose, np.eye(4), ROBOT_Z, OFFSET_M, DEPTH_M)

    np.testing.assert_allclose(result.rotation_deg, [0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(result.pregrasp_m, [0.1, 0.2, 0.3 - OFFSET_M], atol=1e-12)
    np.testing.assert_allclose(result.approach_m, [0, 0, DEPTH_M], atol=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_grasp_geometry_for_random_poses(seed):
    rng = np.random.default_rng(seed)
    pose = make_pose(Rotation.random(random_state=seed), rng.uniform(-0.3, 0.6, 3))
    T_cam_to_gripper = make_pose(Rotation.random(random_state=seed + 100), rng.uniform(-0.1, 0.1, 3))

    result = compute_grasp(pose, T_cam_to_gripper, ROBOT_Z, OFFSET_M, DEPTH_M)

    direction = result.approach_m / np.linalg.norm(result.approach_m)
    object_position = (T_cam_to_gripper @ pose)[:3, 3]
    # approach is gripper depth long and points away from the gripper (along +Z side)
    assert np.linalg.norm(result.approach_m) == pytest.approx(DEPTH_M)
    assert np.dot(direction, ROBOT_Z) >= 0
    # pregrasp sits OFFSET_M back from the object along the approach direction
    np.testing.assert_allclose(result.pregrasp_m, object_position - OFFSET_M * direction, atol=1e-12)


def test_plc_arrays_follow_gp7_program_conventions():
    result = GraspResult(
        pregrasp_m=np.array([0.1, 0.2, 0.3]),
        rotation_deg=np.array([12.5, -3.0, 45.0]),
        approach_m=np.array([0.01, 0.02, 0.05]),
    )

    arrays = to_gp7_plc_arrays(result)

    assert all(len(v) == 8 for v in arrays.values())
    assert arrays["pregrasp"] == pytest.approx([0, 200, 300, 0, 0, 0, 0, 0])      # mm, X zeroed
    assert arrays["wrist_rotation"] == pytest.approx([0, 0, 0, 12.5, 0, 0, 0, 0])  # only RX, at [3]
    assert arrays["approach"] == pytest.approx([0, 0, 50, 0, 0, 0, 0, 0])          # mm, X/Y zeroed
    # input left untouched
    np.testing.assert_array_equal(result.approach_m, [0.01, 0.02, 0.05])


@pytest.fixture
def station():
    settings = GP7PnPSettings.model_validate({"segmentation": {"model_path": "unused.pt"}, "debug_pose": False})
    return GP7PoseStation(settings, T_cam_to_gripper=np.eye(4))  # not started: no hardware


def test_get_6d_pose_before_start_is_not_ready(station):
    with pytest.raises(StationError) as err:
        station.get_6d_pose()
    assert err.value.code == ErrorCode.NOT_READY


def test_get_6d_pose_without_pose_times_out(station):
    station._pose_queue = Queue()
    with pytest.raises(StationError) as err:
        station.get_6d_pose(timeout_s=0.01)
    assert err.value.code == ErrorCode.TIMEOUT


def test_get_6d_pose_returns_one_result_per_pose(station):
    station._pose_queue = Queue()
    station._pose_queue.put(make_pose(Rotation.from_euler("x", 90, degrees=True), [0.1, 0.2, 0.3]))

    result = station.get_6d_pose(timeout_s=0.01)

    np.testing.assert_allclose(result.pregrasp_m, [0.1, 0.2, 0.3 - 0.120], atol=1e-12)
    with pytest.raises(StationError):  # the pose was consumed
        station.get_6d_pose(timeout_s=0.01)


def test_get_6d_pose_wraps_maths_errors(station):
    station._pose_queue = Queue()
    station._pose_queue.put(np.eye(3))  # wrong shape: not a 4x4 pose

    with pytest.raises(StationError) as err:
        station.get_6d_pose(timeout_s=0.01)
    assert err.value.code == ErrorCode.COMPUTE_FAILED
