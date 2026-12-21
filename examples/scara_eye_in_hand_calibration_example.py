"""Calibrate a wrist camera from the recorded Halcon Board and SCARA samples."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))


def demo_inputs(directory):
    """Create reproducible image/pose pairs for the Python and Dashboard workflows."""
    from core.calibration_patterns import load_pattern_from_json

    pairs = directory / "pairs"
    pairs.mkdir(parents=True, exist_ok=True)
    pattern_file = directory / "chessboard_config.json"
    config = json.loads(
        (ROOT / "sample_data/apriltag_test_images/chessboard_config.json").read_text()
    )
    pattern_file.write_text(json.dumps(config, indent=2))
    pattern = load_pattern_from_json(config)
    texture = pattern.generate_pattern_image(pixels_per_meter=5000, border_pixels=25)
    h, w = texture.shape[:2]
    source = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5
    # The pattern origin is the first cell center. Include border and symmetric padding.
    start = -pattern.marker_size / 2 - pattern.marker_spacing - 25 / 5000
    corners = np.column_stack(((source + 0.5) / 5000 + start, np.zeros(4)))
    k = np.array([[490.0, 0, 319.5], [0, 490.0, 239.5], [0, 0, 1]])
    intrinsic_file = directory / "intrinsics.json"
    intrinsic_file.write_text(
        json.dumps(
            dict(
                camera_matrix=k.tolist(), distortion_coefficients=[0.0] * 5, image_size=[640, 480]
            ),
            indent=2,
        )
    )
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler("xyz", [3.09, 0.08, -0.18]).as_matrix()
    camera[:3, 3] = [0.014, 0.005, -0.027]
    board = np.diag([1.0, -1.0, -1.0, 1.0])
    board[:3, 3] = [0.22, 0.175, 0.0]
    poses = [
        (0, 0, 0),
        (0.02, 0, 0.3),
        (0, -0.02, -0.34),
        (-0.02, 0.01, 0.1),
        (0.01, 0.02, -0.19),
        (-0.01, -0.01, 0.46),
    ]
    for i, (dx, dy, yaw) in enumerate(poses):
        end = np.eye(4)
        end[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        end[:3, 3] = [0.29 + dx, 0.1 + dy, 0.232]
        target = np.linalg.inv(end @ camera) @ board
        pixels = cv2.projectPoints(corners, target[:3, :3], target[:3, 3], k, None)[0]
        warp = cv2.getPerspectiveTransform(source, pixels.astype(np.float32))
        image = cv2.warpPerspective(texture, warp, (640, 480), borderValue=(220, 220, 220))
        if not cv2.imwrite(str(pairs / f"pose_{i}.png"), image):
            raise OSError("Could not write demo image")
        (pairs / f"pose_{i}.json").write_text(json.dumps({"end2base": end.tolist()}))
    return pairs, pattern_file, intrinsic_file


def save_report(model, directory):
    report = model.generate_calibration_report(str(directory))
    if report is None:
        raise RuntimeError(f"Report generation failed: {directory}")
    print(f"RMS: {model.rms_error:.4f} px; report: {report['html_report']}")


def recorded_example(output, board_z):
    from core.scara_dataset import (
        HALCON_INTRINSIC_DIR,
        SCARA_HAND_EYE_DIR,
        calibrate_handeye,
        calibrate_intrinsics,
    )

    samples = ROOT / "sample_data"
    print("Halcon Board: six recorded intrinsic views")
    camera = calibrate_intrinsics(samples / HALCON_INTRINSIC_DIR)
    save_report(camera, output / "intrinsic")

    print(f"SCARA: six recorded TCP/image pairs; board_z = {board_z:g} m")
    hand = calibrate_handeye(samples / SCARA_HAND_EYE_DIR, camera, board_z=board_z)
    print("Camera to end:", hand.cam2end_matrix)
    print("Target to base:", hand.target2base_matrix)
    save_report(hand, output / "handeye")


def main():
    from core import ScaraEyeInHandCalibrator
    from core.calibration_patterns import load_pattern_from_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic", action="store_true", help="Use rendered marker-grid views instead"
    )
    parser.add_argument("--pairs", type=Path, help="Directory of images and same-stem pose JSONs")
    parser.add_argument("--pattern", type=Path)
    parser.add_argument("--intrinsics", type=Path)
    parser.add_argument(
        "--board-z", type=float, default=0.0, help="Board origin Z in robot base (m)"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    custom = (args.pairs, args.pattern, args.intrinsics)
    if args.synthetic and any(custom):
        parser.error("--synthetic cannot be combined with recorded inputs")
    if not args.synthetic and not any(custom):
        output = args.output or ROOT / "data/results/scara_eye_in_hand_example"
        if args.output:
            output.mkdir(parents=True, exist_ok=False)
        recorded_example(output, args.board_z)
        return
    if args.synthetic:
        demo = ROOT / "data/results/scara_synthetic_example"
        pairs, pattern, intrinsics = demo_inputs(demo)
        output = args.output or demo / "report"
        print(f"Synthetic SCARA demo: {pairs}")
    elif not all((args.pairs, args.pattern, args.intrinsics, args.output)):
        parser.error("Supply --pairs, --pattern, --intrinsics and --output together")
    else:
        pairs, pattern, intrinsics, output = args.pairs, args.pattern, args.intrinsics, args.output
        output.mkdir(parents=True, exist_ok=False)

    paths = sorted(
        str(p)
        for p in pairs.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )
    params = json.loads(intrinsics.read_text())
    model = ScaraEyeInHandCalibrator(
        image_paths=paths,
        calibration_pattern=load_pattern_from_json(json.loads(pattern.read_text())),
        camera_matrix=params["camera_matrix"],
        distortion_coefficients=np.asarray(params["distortion_coefficients"]).flatten(),
        board_z=args.board_z,
    )
    if "image_size" in params and tuple(params["image_size"]) != model.image_size:
        raise ValueError("Intrinsics and image resolutions differ")
    result = model.calibrate(verbose=True)
    print("Camera to end:", result["cam2end_matrix"])
    print("Target to base:", result["target2base_matrix"])
    save_report(model, output)


if __name__ == "__main__":
    main()
