"""Synthetic correspondences exercise PnP, the axial gauge and reprojection."""

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core import ScaraEyeInHandCalibrator
from core.calibration_patterns import load_pattern_from_json


def pose(angles, xyz):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
    m[:3, 3] = xyz
    return m


def setup(monkeypatch, pivot=False, fixed=False, board=False):
    rng = np.random.default_rng(123)
    pattern = load_pattern_from_json(
        dict(pattern_id="standard_chessboard", parameters=dict(width=8, height=6, square_size=0.01))
    )
    obj = pattern.generate_object_points()
    x = pose([3.08, 0.13, -0.12], [0.013, -0.015, -0.025])
    y = pose([np.pi, -0.02, 0.17], [0.23, 0.045, -0.01])
    k = np.array([[850.0, 0, 480], [0, 850, 360], [0, 0, 1]])
    ends, pixels = [], []
    for theta in np.linspace(-0.6, 0.6, 9):
        offset = np.zeros(3) if pivot else rng.uniform(-0.02, 0.02, 3)
        a = pose([0, 0, theta], [0.25, 0.0, 0.22] + offset)
        ends.append(a)
        b = np.linalg.inv(a @ x) @ y
        pixels.append(cv2.projectPoints(obj, b[:3, :3], b[:3, 3], k, None)[0])
    monkeypatch.setattr(
        pattern, "detect_corners", lambda image: (True, pixels[int(image[0, 0])], None)
    )
    if fixed:
        ends = ends[:1]
    model = ScaraEyeInHandCalibrator(
        images=[np.full((20, 20), i, np.uint8) for i in range(len(ends))],
        end2base_matrices=ends,
        calibration_pattern=pattern,
        camera_matrix=k,
        distortion_coefficients=np.zeros(5),
        datum_source="synthetic",
        **({} if board else {"fixed_target2base": y} if fixed else {"camera_z_m": x[2, 3]}),
    )
    return model, x, y


@pytest.mark.parametrize("fixed", [False, True])
def test_scara_chain_and_persistence(monkeypatch, fixed):
    model, x, y = setup(monkeypatch, fixed=fixed)
    result = model.calibrate()
    np.testing.assert_allclose(result["cam2end_matrix"], x, atol=2e-5)
    np.testing.assert_allclose(result["target2base_matrix"], y, atol=2e-5)
    assert result["rms_error"] < 0.001
    restored = ScaraEyeInHandCalibrator()
    restored.from_json(model.to_json())
    assert restored.scara == result["scara"]
    np.testing.assert_allclose(restored.cam2end_matrix, x, atol=2e-5)


def test_axial_gauge_and_degenerate_motion(monkeypatch):
    model, x, y = setup(monkeypatch)
    model.scara["camera_z_m"] += 0.01
    result = model.calibrate()
    assert result["target2base_matrix"][2, 3] == pytest.approx(y[2, 3] + 0.01, abs=1e-5)
    model.scara["camera_z_m"] = None
    with pytest.raises(ValueError, match="camera_z_m"):
        model.calibrate()
    model, _, _ = setup(monkeypatch, pivot=True)
    with pytest.raises(ValueError, match="independent XY"):
        model.calibrate()
    model.end2base_matrices[0] = pose([0.1, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError, match="yaw-only"):
        model.calibrate()


def test_board_height_moves_only_axial_translation_and_survives_restore(monkeypatch):
    from core.calibration_factory import create_calibrator

    model, x, y = setup(monkeypatch, board=True)
    assert model.board_z == 0
    zero = model.calibrate()
    assert zero["board_z"] == zero["target2base_matrix"][2, 3] == 0
    assert zero["before_opt"]["target2base_matrix"][2, 3] == 0
    result = model.calibrate(board_z=y[2, 3])
    assert result["rms_error"] == pytest.approx(zero["rms_error"], abs=1e-7)
    np.testing.assert_allclose(result["cam2end_matrix"], x, atol=2e-5)
    np.testing.assert_allclose(result["target2base_matrix"], y, atol=2e-5)
    assert result["target2base_matrix"][2, 3] == y[2, 3]
    assert zero["cam2end_matrix"][2, 3] == pytest.approx(x[2, 3] - y[2, 3], abs=2e-5)
    restored = create_calibrator("scara_eye_in_hand")
    restored.from_json(model.to_json())
    assert restored.board_z == restored.target2base_matrix[2, 3] == y[2, 3]
    assert restored.is_eye_in_hand_calibrated()
    assert restored.get_best_method_name() == "SCARA fixed board Z"
    np.testing.assert_allclose(restored.get_transformation_matrix(), x, atol=2e-5)


def test_board_z_validation_and_old_snapshot(monkeypatch):
    for z in (None, False, "0", np.inf, np.nan):
        with pytest.raises(ValueError, match="board_z"):
            ScaraEyeInHandCalibrator(board_z=z)
    with pytest.raises(ValueError, match="board_z"):
        ScaraEyeInHandCalibrator(board_z=0.02, camera_z_m=-0.03)
    model, _, _ = setup(monkeypatch)
    model.calibrate()
    data = model.to_json()
    data.pop("board_z")
    data["scara"].pop("board_z")
    restored = ScaraEyeInHandCalibrator()
    restored.from_json(data)
    assert restored.board_z is None and restored.scara["camera_z_m"] == model.scara["camera_z_m"]
