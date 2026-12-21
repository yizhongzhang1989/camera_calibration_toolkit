"""Test the two Dashboard eye-in-hand modes on real uploaded file pairs."""

from io import BytesIO
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pytest

from examples.scara_eye_in_hand_calibration_example import demo_inputs
from web import app as dashboard


@pytest.fixture
def client(tmp_path, monkeypatch):
    for key in ("UPLOAD_FOLDER", "RESULTS_FOLDER"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(dashboard, key, str(path))
    monkeypatch.setattr(dashboard, "session_data", {})
    monkeypatch.setattr(dashboard, "console_outputs", {})
    return dashboard.app.test_client()


def upload(client, files, mode="scara_eye_in_hand", endpoint="upload_paired_files"):
    response = client.post(
        "/api/" + endpoint,
        data={
            "session_id": "test",
            "calibration_type": mode,
            "files": [(BytesIO(p.read_bytes()), p.name) for p in files],
        },
    )
    assert response.status_code == 200, response.json


def test_scara_paired_selection_report_and_recalibration(client, tmp_path):
    assert b"Select SCARA Eye-in-Hand" in client.get("/").data
    page = client.get("/scara_eye_in_hand").data
    assert b'name="board_z" value="0"' in page and b"handeye-method" not in page
    assert b'id="board-z"' not in client.get("/eye_in_hand").data
    pairs, pattern, intrinsics = demo_inputs(tmp_path)
    images = sorted(pairs.glob("*.png"))
    # Failed detection in the middle must not shift later images in the report.
    cv2.imwrite(str(images[2]), np.zeros((480, 640, 3), np.uint8))
    upload(client, images + sorted(pairs.glob("*.json"), reverse=True))
    params = dict(
        session_id="test",
        pattern_json=json.loads(pattern.read_text()),
        **json.loads(intrinsics.read_text()),
    )
    body = dict(session_id="test", selected_indices=[5, 2, 0, 4, 1])
    for z in (0.0, -0.032):
        if z:
            params["board_z"] = z
        assert client.post("/api/set_parameters", json=params).status_code == 200
        response = client.post("/api/calibrate", json=body)
        assert response.status_code == 200, response.json
        result = response.json
        assert result["calibration_type"] == "scara_eye_in_hand"
        assert result["board_z"] == result["target2base_matrix"][2][3] == z
        assert result["images_used"] == 4
        np.testing.assert_allclose(
            np.array(result["cam2end_matrix"])[:3, 3], [0.014, 0.005, -0.027 + z], atol=0.001
        )
        assert result["rms_error"] < 0.5
        report = client.get(result["report_url"])
        assert report.status_code == 200 and f"board_z = {z:g} m".encode() in report.data
        assert b"reprojection/pose_1.jpg" in report.data
        assert b"reprojection/pose_2.jpg" not in report.data
        detail = client.get("/api/get_results/test").json
        assert {v["index"] for v in detail["visualization_images"]} == {0, 1, 4, 5}
    with zipfile.ZipFile(BytesIO(client.get("/api/export_results/test").data)) as archive:
        assert "calibration_report.html" in archive.namelist()
        data = json.loads(archive.read("calibration_data.json"))
        assert data["scara"]["board_z"] == -0.032
        assert data["per_image_errors"][1] is None
        assert [Path(p).stem for p in data["image_paths"]] == [
            "pose_5",
            "pose_2",
            "pose_0",
            "pose_4",
            "pose_1",
        ]
        assert "original_images/pose_3.jpg" not in archive.namelist()
        np.testing.assert_allclose(
            data["end2base_matrices"][0],
            json.loads((pairs / "pose_5.json").read_text())["end2base"],
        )
    client.post("/api/clear_session/test")
    assert client.get(result["report_url"]).status_code == 404


def test_scara_separate_upload_and_invalid_inputs(client, tmp_path):
    pairs, pattern, _ = demo_inputs(tmp_path)
    upload(client, sorted(pairs.glob("*.png")), endpoint="upload_images")
    upload(client, sorted(pairs.glob("*.json"), reverse=True), endpoint="upload_poses")
    params = dict(session_id="test", pattern_json=json.loads(pattern.read_text()))
    for bad in [None, True, "NaN", float("inf")]:
        response = client.post("/api/set_parameters", json=dict(params, board_z=bad))
        assert response.status_code == 400 and "board_z" in response.json["error"]
    client.post("/api/set_parameters", json=params)
    body = dict(session_id="test")
    response = client.post("/api/calibrate", json=body)
    assert response.status_code == 400 and "intrinsics" in response.json["error"]
    params.update(camera_matrix_source="manual", fx=490, fy=490, cx=319.5, cy=239.5, board_z=0.012)
    client.post("/api/set_parameters", json=params)
    for indices in [[0, 0, 3], [-1, 2, 3], [0, 1, 6]]:
        assert (
            client.post("/api/calibrate", json=dict(body, selected_indices=indices)).status_code
            == 400
        )
    result = client.post("/api/calibrate", json=body)
    assert result.status_code == 200, result.json
    assert result.json["target2base_matrix"][2][3] == 0.012


def test_standard_handeye_still_uses_existing_dataset_and_intrinsic_fit(client):
    folder = Path(__file__).resolve().parents[2] / "sample_data/eye_in_hand_test_data"
    images = sorted(folder.glob("*.jpg"))
    upload(client, images + [im.with_suffix(".json") for im in images], "eye_in_hand")
    params = dict(
        session_id="test", pattern_json=json.loads((folder / "chessboard_config.json").read_text())
    )
    client.post("/api/set_parameters", json=params)
    response = client.post("/api/calibrate", json={"session_id": "test"})
    assert response.status_code == 200, response.json
    result = response.json
    assert result["calibration_type"] == "eye_in_hand" and "scara" not in result
    assert np.isfinite(result["rms_error"])
    assert result["handeye_transform"] == result["cam2end_matrix"]


def test_remove_pair_then_append_and_replace_without_resurrection(client, tmp_path):
    pairs, pattern, intrinsics = demo_inputs(tmp_path)

    def add(*numbers):
        files = [p for n in numbers for p in pairs.glob(f"pose_{n}.*")]
        upload(client, files)

    add(0, 1, 2, 3)
    body = dict(session_id="test")
    params = dict(
        **body, pattern_json=json.loads(pattern.read_text()), **json.loads(intrinsics.read_text())
    )
    assert client.post("/api/set_parameters", json=params).status_code == 200
    first = client.post("/api/calibrate", json=body).json
    assert first["success"]
    removed = client.post("/api/remove_image", json=dict(**body, name="pose_1.png"))
    assert removed.status_code == 200
    assert [p["name"] for p in removed.json["poses"]] == [
        "pose_0.json",
        "pose_2.json",
        "pose_3.json",
    ]
    assert client.get("/api/image/test/pose_1.png").status_code == 404
    assert not (tmp_path / "UPLOAD_FOLDER/test/poses/pose_1.json").exists()
    assert client.get("/api/export_results/test").status_code == 404
    add(4)
    result = client.post("/api/calibrate", json=body).json
    assert result["images_used"] == 4
    assert (
        client.get(
            result["report_url"].replace("calibration_report.html", "original_images/pose_1.jpg")
        ).status_code
        == 404
    )
    add(1)
    assert client.get("/api/get_results/test").status_code == 404
    result = client.post("/api/calibrate", json=body).json
    assert result["images_used"] == 5
    assert client.post("/api/clear_poses", json=body).status_code == 200
    assert client.post("/api/calibrate", json=body).status_code == 400
    assert client.get("/api/export_results/test").status_code == 404
    upload(client, sorted(pairs.glob("*.json")), endpoint="upload_poses")
    assert client.post("/api/calibrate", json=body).json["images_used"] == 5


def test_report_history_never_becomes_current_after_failure(client, tmp_path):
    pairs, pattern, intrinsics = demo_inputs(tmp_path)
    upload(client, sorted(pairs.iterdir()))
    body = dict(session_id="test")
    params = dict(
        **body, pattern_json=json.loads(pattern.read_text()), **json.loads(intrinsics.read_text())
    )

    def solve(z):
        assert client.post("/api/set_parameters", json=dict(params, board_z=z)).status_code == 200
        assert client.get("/api/get_results/test").status_code == 404
        assert client.get("/api/export_results/test").status_code == 404
        result = client.post("/api/calibrate", json=body)
        assert result.status_code == 200
        return result.json

    old = solve(0.0)
    new = solve(0.025)
    assert old["report_url"] != new["report_url"]
    assert client.get("/api/export_results/test?report_id=" + old["report_id"]).status_code == 404
    assert client.get("/api/export_results/test?report_id=" + new["report_id"]).status_code == 200
    # The previous result is invalid even when the new request fails before fitting.
    assert (
        client.post("/api/calibrate", json=dict(body, selected_indices=[1, 2])).status_code == 400
    )
    assert client.get("/api/get_results/test").status_code == 404
    assert client.get("/api/export_results/test").status_code == 404
    assert (
        client.post(
            "/api/set_parameters", json=dict(params, board_z=-0.102, image_size=[123, 123])
        ).status_code
        == 200
    )
    assert client.post("/api/calibrate", json=body).status_code == 400
    assert client.get("/api/export_results/test").status_code == 404
    for run, z in ((old, 0.0), (new, 0.025)):
        url = run["report_url"]
        assert (
            client.get(url.replace("calibration_report.html", "calibration_data.json")).json[
                "board_z"
            ]
            == z
        )
        assert (
            client.get(
                url.replace("calibration_report.html", "reprojection/pose_0.jpg")
            ).status_code
            == 200
        )
    solve(0.01)
    assert client.post("/api/set_parameters", json=dict(params, board_z="bad")).status_code == 400
    assert client.post("/api/calibrate", json=body).status_code == 400
    assert client.get("/api/export_results/test").status_code == 404
    assert client.post("/api/clear_session/test").status_code == 200
    assert client.get(old["report_url"]).status_code == 404
    assert client.get(new["report_url"]).status_code == 404
    assert not list((tmp_path / "RESULTS_FOLDER").iterdir())


@pytest.mark.parametrize("paired", [True, False])
def test_xyzrpy_poses_in_dashboard_and_sidecars(client, tmp_path, paired):
    from core import ScaraEyeInHandCalibrator
    from core.calibration_patterns import load_pattern_from_json

    pairs, pattern, intrinsics = demo_inputs(tmp_path)
    images = sorted(pairs.glob("*.png"))
    poses = [p.with_suffix(".json") for p in images]
    expected = []
    for path in poses:
        a = np.array(json.loads(path.read_text())["end2base"])
        expected.append(a)
        x, y, z = a[:3, 3]
        pose = dict(x=x, y=y, z=z, rx=0.0, ry=0.0, rz=float(np.arctan2(a[1, 0], a[0, 0])))
        path.write_text(json.dumps({"end_xyzrpy": pose}))
    if paired:
        upload(client, images + poses[::-1])
    else:
        upload(client, images, endpoint="upload_images")
        upload(client, poses[::-1], endpoint="upload_poses")
    config = json.loads(pattern.read_text())
    camera = json.loads(intrinsics.read_text())
    params = dict(session_id="test", pattern_json=config, **camera)
    assert client.post("/api/set_parameters", json=params).status_code == 200
    result = client.post("/api/calibrate", json={"session_id": "test"})
    assert result.status_code == 200, result.json
    np.testing.assert_allclose(
        np.array(result.json["cam2end_matrix"])[:3, 3], [0.014, 0.005, -0.027], atol=0.001
    )
    direct = ScaraEyeInHandCalibrator(
        image_paths=[str(p) for p in images],
        calibration_pattern=load_pattern_from_json(config),
        camera_matrix=camera["camera_matrix"],
        distortion_coefficients=camera["distortion_coefficients"],
    )
    np.testing.assert_allclose(direct.end2base_matrices, expected, atol=1e-10)
    np.testing.assert_allclose(
        direct.calibrate()["cam2end_matrix"], result.json["cam2end_matrix"], atol=1e-7
    )


def test_pose_matrix_precedence_and_malformed_upload(client, tmp_path):
    from core.utils import end2base_from_json
    from scipy.spatial.transform import Rotation

    pose = dict(x=0.1, y=-0.1, z=0.2, rx=0.2, ry=-0.35, rz=0.54)
    actual = end2base_from_json({"end_xyzrpy": pose})
    np.testing.assert_allclose(
        actual[:3, :3], Rotation.from_euler("xyz", [0.2, -0.35, 0.54]).as_matrix()
    )
    np.testing.assert_array_equal(
        end2base_from_json(dict(end2base=np.eye(4).tolist(), end_xyzrpy=pose)), np.eye(4)
    )
    pairs, _, _ = demo_inputs(tmp_path)
    for missing in (dict(x=1), dict(pose, rx="bad"), dict(pose, rz=float("nan"))):
        response = client.post(
            "/api/upload_paired_files",
            data={
                "session_id": "test",
                "files": [
                    (BytesIO((pairs / "pose_0.png").read_bytes()), "test.png"),
                    (BytesIO(json.dumps({"end_xyzrpy": missing}).encode()), "test.json"),
                ],
            },
        )
        assert response.status_code == 400 and "end_xyzrpy" in response.json["error"]
    assert not list((tmp_path / "UPLOAD_FOLDER").rglob("test.png"))


def test_intrinsic_recalibration_and_removal(client):
    folder = Path(__file__).resolve().parents[2] / "sample_data/intrinsic_calib_halcon_test_images"
    upload(client, sorted(folder.glob("*.png")), mode="intrinsic", endpoint="upload_images")
    params = dict(
        session_id="test", pattern_json=json.loads((folder / "chessboard_config.json").read_text())
    )
    assert client.post("/api/set_parameters", json=params).status_code == 200
    response = client.post(
        "/api/calibrate", json=dict(session_id="test", selected_indices=[1, 2, 3, 4, 5])
    )
    assert response.status_code == 200, response.json
    result = response.json
    assert result["corner_images"][0] is None
    assert client.get(result["corner_images"][1]["url"]).status_code == 200
    assert client.get("/api/export_results/test").status_code == 200
    assert (
        client.post("/api/remove_image", json=dict(session_id="test", name="02.png")).status_code
        == 200
    )
    assert client.get("/api/export_results/test").status_code == 404
    assert client.get(result["corner_images"][1]["url"]).status_code == 404
    assert client.get(result["report_url"]).status_code == 200
