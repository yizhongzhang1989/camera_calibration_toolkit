# Halcon Board · SCARA calibration samples

Select **Halcon Board** in the target dialog. Set the number of columns
(`width`) and rows (`height`), the center-to-center `spacing` and the
dimensionless `diameter_ratio` (default 0.5, strictly between 0 and 1).
The circle diameter is `spacing × diameter_ratio`; changing spacing keeps
the ratio fixed. Row and column counts can each be 3 through 25.
The default 7×7 HC150-7.5 example uses 15 mm spacing and 7.5 mm diameter.
The 7.5 marking is not the center spacing.

```python
from core.calibration_patterns import HalconBoard

board = HalconBoard(width=8, height=5, spacing=0.020, diameter_ratio=0.4)
```

Older configurations with `pitch` or an absolute `diameter` remain readable.
New configurations store `width`, `height`, `spacing` (metres) and `diameter_ratio`.
The rendered image uses pixels per spacing; check the physical scale when
printing. Use the same board definition in both calibration directories.

As in [HALCON gen_caltab](https://www.mvtec.com/doc/halcon/2311/en/gen_caltab.html),
the origin is the centroid of all circles, X points right, Y down and Z
into the plate when the triangular key is at top left. Points are ordered
row-major. For even grid dimensions the origin falls between centers.
This is the rectangular keyed plate, not a hexagonal or unmarked symmetric
circle grid. Keep the entire inner frame visible: detection requires every
circle and a unique orientation mark.

## Portable sample layout

```text
sample_data/intrinsic_calib_halcon_test_images/
    chessboard_config.json
    01.png ... 06.png
sample_data/scara_eye_in_hand_test_data/
    chessboard_config.json
    01.png ... 06.png
    01.json ... 06.json
```

Use the same camera, focus and resolution (longest side ≤640 pixels) in
both groups. Save unannotated PNGs. For intrinsics, tilt the plate about
different axes and distribute it across the field. Moving a SCARA above
a fixed horizontal plate normally cannot provide enough tilt variation.
For hand-eye, fix the plate and vary both XY and wrist yaw. Record the
**measured** 4×4 TCP-to-base transform in metres as `end2base` in each
same-stem JSON, using the same configured TCP throughout. See the
[SCARA convention](scara_eye_in_hand.md) for the board Z reference.

From the toolkit directory, run `python examples/scara_eye_in_hand_calibration_example.py`
or use both sets directly:

```python
from pathlib import Path
from core.scara_dataset import calibrate_intrinsics, calibrate_handeye

root = Path("sample_data")
camera = calibrate_intrinsics(root / "intrinsic_calib_halcon_test_images")
camera.generate_calibration_report("data/results/hc150/intrinsic")

# Use the measured wrist poses with the fixed intrinsics:
hand = calibrate_handeye(root / "scara_eye_in_hand_test_data", camera, board_z=0.0)
hand.generate_calibration_report("data/results/hc150/handeye")
```

The normal push workflow runs `python test_runner.py --tests`. The Halcon Board
tests render independent six-view sets, check recovered values against
known geometry, test rotations and missing keys, and generate both reports.
The six recorded intrinsic images are tested independently on each push.
All six recorded hand-eye image/pose pairs are required. Tests check the
board definitions, the full fit, report reload and predictions for each
omitted view using the other five poses. No live camera,
controller, ROS, or temporary acquisition page is required. Keep trial
frames and run reports out of the committed sample set.
