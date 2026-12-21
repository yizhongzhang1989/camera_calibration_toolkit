"""Permanent HC150/SCARA regression, independent of the temporary capture page."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core import ScaraEyeInHandCalibrator
from core.calibration_patterns import (
    HalconBoard,
    get_pattern_type_configurations,
    load_pattern_from_json,
)
from core.scara_dataset import (
    HALCON_INTRINSIC_DIR,
    SCARA_HAND_EYE_DIR,
    SLOTS,
    calibrate_handeye,
    calibrate_intrinsics,
    scaled_for_sample,
)

SAMPLES = Path(__file__).resolve().parents[2] / "sample_data"


def transform(angles, xyz):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
    pose[:3, 3] = xyz
    return pose


def test_model_orientation_and_missing_key():
    assert "halcon_board" in get_pattern_type_configurations()
    pattern = HalconBoard()
    assert pattern.to_json()["parameters"] == dict(
        width=7, height=7, spacing=0.015, diameter_ratio=0.5
    )
    points = pattern.generate_object_points()
    np.testing.assert_allclose(
        points[[0, 6, 24, 48]],
        [[-0.045, -0.045, 0], [0.045, -0.045, 0], [0, 0, 0], [0.045, 0.045, 0]],
        atol=1e-8,
    )
    image = pattern.generate_pattern_image(pixel_per_square=48)
    # Strong perspective followed by every possible 90-degree image rotation.
    h = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [480, 0], [480, 480], [0, 480]]),
        np.float32([[108, 45], [520, 93], [593, 405], [18, 382]]),
    )
    warped = cv2.warpPerspective(image, h, (640, 440), borderValue=(168, 168, 168))
    ideal = cv2.perspectiveTransform((points[:, :2] * 3200 + 240).reshape(-1, 1, 2), h)
    for n in range(4):
        found, centers, ids = pattern.detect_corners(np.ascontiguousarray(np.rot90(warped, n)))
        assert found and ids is None
        np.testing.assert_allclose(centers, ideal, atol=0.4)
        ideal = np.stack((ideal[..., 1], warped.shape[1 - n % 2] - 1 - ideal[..., 0]), axis=-1)
    image[60:87, 60:87] = 255
    assert not pattern.detect_corners(image)[0]
    assert not pattern.detect_corners(warped[:, 200:])[0]


K = np.array([[510.0, 0, 319.5], [0, 505.0, 179.5], [0, 0, 1]])
CAMERA = transform([np.pi + 0.04, 0.035, -0.1], [0.014, 0.005, -0.026])
BOARD = transform([np.pi, 0, 0], [0.28, 0.09, 0])
TILTS = [(0.32, 0.08), (-0.31, 0.18), (0.04, -0.4), (0.25, -0.22), (-0.3, -0.24), (0.12, 0.36)]
WRIST = [
    (-0.012, -0.006, -0.36),
    (0.013, -0.008, -0.19),
    (0.005, 0.009, 0.1),
    (-0.014, 0.006, 0.33),
    (-0.002, 0.001, 0.42),
    (0.01, 0.002, -0.28),
]


def synthetic_views():
    for i, (rx, ry) in enumerate(TILTS):
        yield (
            "intrinsic",
            i,
            transform(
                [rx, ry, 0.11 * i - 0.27],
                [(i % 3 - 1) * 0.032, (-1) ** i * 0.012, 0.28 + 0.009 * (i % 3)],
            ),
            None,
        )
    for i, (dx, dy, yaw) in enumerate(WRIST):
        end = transform([0, 0, yaw], [0.257 + dx, 0.076 + dy, 0.316 + i % 3 * 0.006])
        yield "handeye", i, np.linalg.inv(end @ CAMERA) @ BOARD, end


def render(texture, pose, spacing):
    proj = K @ pose[:, [0, 1, 3]][:3]
    scale = spacing / 80
    h, w = texture.shape[:2]
    pixels_to_board = np.array(
        [[scale, 0, -w * scale / 2], [0, scale, -h * scale / 2], [0, 0, 1.0]]
    )
    supersample = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1.0]])
    raw = cv2.warpPerspective(
        texture, supersample @ proj @ pixels_to_board, (1280, 720), borderValue=(180, 180, 180)
    )
    return scaled_for_sample(raw)


@pytest.mark.parametrize(
    "pattern", [HalconBoard(), HalconBoard(width=8, height=6, spacing=0.014, diameter_ratio=0.4)]
)
def test_six_plus_six_end_to_end(tmp_path, pattern):
    texture = pattern.generate_pattern_image(pixel_per_square=80)
    (tmp_path / "chessboard_config.json").write_text(json.dumps(pattern.to_json()))
    for group, i, pose, end in synthetic_views():
        path = tmp_path / group / (SLOTS[i] + ".png")
        path.parent.mkdir(exist_ok=True)
        image = render(texture, pose, pattern.spacing)
        assert image.shape == (360, 640, 3)
        assert cv2.imwrite(str(path), image)
        if end is not None:
            path.with_suffix(".json").write_text(json.dumps({"end2base": end.tolist()}))
    camera = calibrate_intrinsics(tmp_path)
    assert camera.rms_error < 0.2
    np.testing.assert_allclose(camera.camera_matrix, K, atol=2)
    hand = calibrate_handeye(tmp_path, camera)
    assert hand.rms_error < 0.4
    np.testing.assert_allclose(hand.cam2end_matrix[:3, 3], CAMERA[:3, 3], atol=0.002)
    np.testing.assert_allclose(hand.cam2end_matrix[:3, :3], CAMERA[:3, :3], atol=0.01)
    assert hand.target2base_matrix[2, 3] == 0
    for model, kind in [(camera, "camera"), (hand, "handeye")]:
        report = model.generate_calibration_report(str(tmp_path / "reports" / kind))
        assert Path(report["html_report"]).is_file()
        saved = json.loads(Path(report["json_data"]).read_text())
        assert saved["calibration_pattern"] == pattern.to_json()
        assert len(saved["image_points"]) == 6
    sidecar = tmp_path / "handeye/01.json"
    bad = json.loads(sidecar.read_text())
    bad["tcp_pose"] = {"position": [0, 0, 0], "orientation": [0, 0, 0, 1]}
    sidecar.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="TCP and end2base"):
        calibrate_handeye(tmp_path, camera)
    for i in SLOTS[1:]:
        (tmp_path / "intrinsic" / (i + ".png")).write_bytes(
            (tmp_path / "intrinsic/01.png").read_bytes()
        )
    with pytest.raises(ValueError, match="tilt diversity"):
        calibrate_intrinsics(tmp_path)


def test_published_halcon_intrinsics():
    camera = calibrate_intrinsics(SAMPLES / HALCON_INTRINSIC_DIR)
    assert isinstance(camera.calibration_pattern, HalconBoard)
    assert camera.is_calibrated() and len(camera.images) == 6
    assert camera.rms_error < 0.5
    assert all(len(points) == 49 for points in camera.image_points)


def test_published_scara_sample_data(tmp_path):
    """Both recorded groups are mandatory, including all six measured pose sidecars."""
    folder = SAMPLES / SCARA_HAND_EYE_DIR
    cfg = json.loads((folder / "chessboard_config.json").read_text(encoding="utf-8"))
    camera = calibrate_intrinsics(SAMPLES / HALCON_INTRINSIC_DIR)
    hand = calibrate_handeye(folder, camera)
    assert hand.calibration_pattern.to_json() == cfg
    assert hand.is_calibrated() and hand.scara["pnp_views"] == 6
    assert hand.image_size == camera.image_size == (640, 360)
    assert hand.rms_error < 1.0
    assert hand.target2base_matrix[2, 3] == 0
    assert len(hand.per_image_errors) == 6 and np.isfinite(hand.per_image_errors).all()

    report = hand.generate_calibration_report(str(tmp_path))
    saved = json.loads(Path(report["json_data"]).read_text(encoding="utf-8"))
    restored = ScaraEyeInHandCalibrator()
    restored.from_json(saved)
    assert restored.calibration_pattern.to_json() == cfg
    assert restored.board_z == 0
    np.testing.assert_allclose(restored.cam2end_matrix, hand.cam2end_matrix, atol=1e-6)
    np.testing.assert_allclose(restored.target2base_matrix, hand.target2base_matrix, atol=1e-6)
    assert [Path(p).stem for p in saved["image_paths"]] == list(SLOTS)
    for slot, matrix in zip(SLOTS, saved["end2base_matrices"]):
        pose = json.loads((folder / f"{slot}.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(matrix, pose["end2base"], atol=1e-7)
        assert (tmp_path / "reprojection" / f"{slot}.jpg").is_file()


def test_recorded_board_z_shifts_only_camera_and_target_height():
    """Changing the height reference must preserve the whole measured optical chain."""
    camera = calibrate_intrinsics(SAMPLES / HALCON_INTRINSIC_DIR)
    folder = SAMPLES / SCARA_HAND_EYE_DIR
    reference = calibrate_handeye(folder, camera)
    for board_z in (-0.032, 0.010, 0.050):
        hand = calibrate_handeye(folder, camera, board_z=board_z)
        assert hand.target2base_matrix[2, 3] == board_z
        for field in ("cam2end_matrix", "target2base_matrix"):
            expected = getattr(reference, field).copy()
            expected[2, 3] += board_z
            np.testing.assert_allclose(getattr(hand, field), expected, rtol=0, atol=1e-6)
        assert hand.rms_error == pytest.approx(reference.rms_error, rel=0, abs=1e-7)
        np.testing.assert_allclose(
            hand.per_image_errors, reference.per_image_errors, rtol=0, atol=1e-5
        )


def test_recorded_wrist_views_predict_omitted_images():
    """Predict each held-out view from its TCP, without fitting PnP on it."""
    camera = calibrate_intrinsics(SAMPLES / HALCON_INTRINSIC_DIR)
    folder = SAMPLES / SCARA_HAND_EYE_DIR
    paths = [folder / f"{slot}.png" for slot in SLOTS]
    for held in paths:
        hand = ScaraEyeInHandCalibrator(
            image_paths=[str(p) for p in paths if p != held],
            calibration_pattern=camera.calibration_pattern,
            camera_matrix=camera.camera_matrix,
            distortion_coefficients=camera.distortion_coefficients,
        )
        hand.calibrate()
        tcp = np.asarray(json.loads(held.with_suffix(".json").read_text())["end2base"])
        predicted = np.linalg.inv(tcp @ hand.cam2end_matrix) @ hand.target2base_matrix
        projected = cv2.projectPoints(
            camera.calibration_pattern.generate_object_points(),
            predicted[:3, :3],
            predicted[:3, 3],
            camera.camera_matrix,
            camera.distortion_coefficients,
        )[0]
        found, observed, _ = camera.calibration_pattern.detect_corners(cv2.imread(str(held)))
        assert found
        rms = np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=-1)))
        # Separate from the full fit: these six recorded holdouts range from 0.7 to 3.1 px.
        assert rms < 3.5, f"{held.name}: {rms:.3f} px held-out RMS"


def test_configurable_halcon_board_and_legacy_pitch():
    schema = get_pattern_type_configurations()["halcon_board"]
    assert schema["name"] == "Halcon Board"
    assert {p["name"] for p in schema["parameters"]} == {
        "width",
        "height",
        "spacing",
        "diameter_ratio",
    }
    legacy = load_pattern_from_json({"pattern_id": "halcon_board", "parameters": {"pitch": 0.022}})
    assert legacy.spacing == 0.022 and legacy.diameter == 0.011
    params = dict(width=8, height=5, spacing=0.02, diameter_ratio=0.4)
    old = load_pattern_from_json(
        {
            "pattern_id": "halcon_board",
            "parameters": {"width": 8, "height": 5, "pitch": 0.02, "diameter": 0.008},
        }
    )
    assert old.to_json()["parameters"] == params
    pattern = HalconBoard(**params)
    assert pattern.diameter == pytest.approx(0.008)
    larger = HalconBoard(width=8, height=5, spacing=0.04, diameter_ratio=0.4)
    assert larger.diameter == pytest.approx(0.016)
    np.testing.assert_array_equal(larger.generate_pattern_image(), pattern.generate_pattern_image())
    assert load_pattern_from_json(pattern.to_json()).to_json()["parameters"] == params
    obj = pattern.generate_object_points()
    np.testing.assert_allclose(
        obj[[0, 7, -1]], [[-0.07, -0.04, 0], [0.07, -0.04, 0], [0.07, 0.04, 0]], atol=1e-8
    )
    image = pattern.generate_pattern_image(pixel_per_square=50)
    assert image.shape[:2] == (400, 550)
    ideal = (obj[:, :2] * 2500 + [275, 200]).reshape(-1, 1, 2)
    for i in range(4):
        rotated = np.ascontiguousarray(np.rot90(image, i))
        ok, points, _ = pattern.detect_corners(rotated)
        assert ok
        np.testing.assert_allclose(points, ideal, atol=0.25)
        ideal = np.stack((ideal[..., 1], rotated.shape[1] - 1 - ideal[..., 0]), axis=-1)
    assert not HalconBoard(width=5, height=8, spacing=0.02, diameter_ratio=0.4).detect_corners(
        image
    )[0]


@pytest.mark.parametrize(
    "params",
    [
        dict(width=2),
        dict(height=4.5),
        dict(spacing=0),
        dict(spacing=np.nan),
        dict(diameter_ratio=0),
        dict(diameter_ratio=1),
        dict(diameter_ratio=True),
        dict(diameter_ratio=np.nan),
        dict(diameter_ratio=np.inf),
        dict(diameter_ratio=0.4, diameter=0.0075),
        dict(diameter=-0.002),
        dict(diameter=0.016),
        dict(spacing=0.015, pitch=0.02),
    ],
)
def test_invalid_halcon_geometry(params):
    with pytest.raises(ValueError):
        HalconBoard(**params)
