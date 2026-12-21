# SCARA Eye-in-Hand

Use a camera rigidly attached to the wrist and a stationary target. The end
frame must rotate only about the robot base Z axis; the camera can be tilted.
All translations are in metres. **board_z** is the signed Z coordinate of the
board's coordinate origin in the robot base, not the optical center, flange
height or board thickness. Only this coordinate is fixed. Board X, Y and
orientation are fitted, including any tilt.

The default `board_z=0.0` sets a reference plane. If the physical height is
unknown, the camera Z is relative to this choice. Increasing `board_z` by
10 mm increases the estimated camera Z by 10 mm without changing the projected
pixels. A small RMS error cannot verify absolute height.

## Dashboard

Start `python web/app.py` and open **SCARA Eye-in-Hand** on the
[home page](http://localhost:5000/) or go to `/scara_eye_in_hand`.

1. Click the target card. Load the board configuration JSON or select and edit
   the pattern. Check dimensions, marker dictionary and corner order.
2. Import `calibration_data.json` from a separate intrinsic calibration or
   enter fx, fy, cx, cy and distortion manually. Use the same focus and image
   size. Do not estimate intrinsics from a parallel SCARA sweep.
3. Set **Board Z in robot base (m)**, for example `-0.032` for a board origin
   32 mm below base zero. Leave zero for a provisional reference.
4. Upload images and matching poses together or separately. Each image, e.g.
   `pose_3.png`, needs a matching `pose_3.json` containing a 4×4
   `end2base` matrix or an [`end_xyzrpy` pose](../README.md#robot-pose-format).
   Keep board and intrinsic JSONs out of this file picker. Removing an image
   removes its same-stem pose too, so you can upload a replacement pair.
5. Select at least three usable pairs with different yaw angles and independent
   XY translations. Pure pivot motion, translation alone and only half turns
   are degenerate. Keep additional poses for independent validation.
6. Start calibration. Inspect the camera→end and target→base matrices, RMS
   and per-image overlays. Open the native HTML report or download the ZIP.
   The report JSON retains the selected pose matrices, intrinsics and board Z.
   Each successful solve has its own report link until the session is cleared.
   Changed inputs and failed recalibrations invalidate the current download.

## Python

```python
from core import ScaraEyeInHandCalibrator

model = ScaraEyeInHandCalibrator(
    image_paths=paths,  # same-stem end2base JSONs are loaded automatically
    calibration_pattern=pattern,
    camera_matrix=K,
    distortion_coefficients=D,
    board_z=0.0,  # optional; default in metres
)
result = model.calibrate(verbose=True)
print(result["cam2end_matrix"], result["target2base_matrix"], result["rms_error"])
files = model.generate_calibration_report(output_directory)
```

The factory key is `scara_eye_in_hand`. As for standard Eye-in-Hand,
`images=arrays, end2base_matrices=poses` works without sidecars. If poses
describe a configured TCP, the camera transform is relative to that TCP.
Use the same class for `from_json`. The SCARA solver raises `ValueError` on
invalid inputs and degenerate geometry. The optional `datum_source` and
`estimated` fields record the height source; by default it is an estimate.

Run `python examples/scara_eye_in_hand_calibration_example.py` to calibrate the
[recorded Halcon Board sample sets](halcon_scara.md). The native HTML and
JSON reports are under `data/results/scara_eye_in_hand_example/intrinsic/` and
`data/results/scara_eye_in_hand_example/handeye/`. The recorded TCP sidecars
preserve the controller's unconfirmed-stop flag. They are observations for
offline regression, not authorization for motion or proof of positioning accuracy.

Use `--synthetic` for the rendered marker-grid demo under
`data/results/scara_synthetic_example/`.
To use your own images, supply a new output directory:

```bash
python examples/scara_eye_in_hand_calibration_example.py \
  --pairs captures --pattern chessboard_config.json \
  --intrinsics calibration_data.json --board-z -0.032 --output new_report
```

## Model

For each view A X B = Y, with A = end→base, X = camera→end,
B = board→camera and Y = board→base. Because A preserves the Z axis,
adding the same vertical translation to X and Y leaves every pixel unchanged.
The solver estimates the spindle direction from relative board rotation,
solves yaw and offsets in complex XY, and initializes camera Z from the fixed
board height. Pixel refinement has 11 free parameters: six for the camera,
five for the board. The board Z is never an optimization variable.

For compatibility, supplying `camera_z_m` or `fixed_target2base` **instead of**
`board_z` selects the corresponding legacy constraint and requires a
`datum_source`. Only a fully specified board transform permits single-view
estimation. A single view cannot verify that external transform.
