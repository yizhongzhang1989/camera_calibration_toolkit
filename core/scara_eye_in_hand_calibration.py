"""Eye-in-hand calibration with a vertical, yaw-only robot and a fixed target."""

from numbers import Real

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .eye_in_hand_calibration import EyeInHandBaseCalibrator


def _rigid(matrix):
    m = np.asarray(matrix, dtype=float)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-7)
        or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(m[:3, :3]) < 0
    ):
        raise ValueError("Expected a finite rigid transform")
    return m


def _complex_xy(matrix):
    return matrix[:, 0] + 1j * matrix[:, 1]


def _initial(ends, boards):
    """Solve A X B = Y. First align the spindle axis, then solve in complex XY."""
    a, b = np.asarray(ends), np.asarray(boards)
    yaw = _complex_xy(a[:, :3, 0])
    design = np.column_stack((np.ones(len(a)), -yaw))
    if np.std(yaw) < 0.05:
        raise ValueError("Insufficient SCARA yaw variation")

    # A pure pivot (including an offset pivot) cannot determine camera yaw.
    def residual(values):
        return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]

    xy = _complex_xy(a[:, :3, 3])
    baseline = np.linalg.norm(residual(xy)) / np.sqrt(len(xy))
    if baseline < 0.001:
        raise ValueError("Need independent XY translation, not just wrist rotation")

    # B_j B_i^-1 rotates about the camera-frame spindle by yaw_i - yaw_j.
    # Choose the observation pair with the strongest signed sine.
    sine = (yaw[:, None] * yaw.conj()).imag
    i, j = np.unravel_index(np.abs(sine).argmax(), sine.shape)
    if abs(sine[i, j]) < 0.05:
        raise ValueError("Need yaw differences other than zero or a half-turn")
    delta = b[j, :3, :3] @ b[i, :3, :3].T
    axis = Rotation.from_matrix(delta).as_rotvec() * np.sign(sine[i, j])
    if np.linalg.norm(axis) < 0.01:
        raise ValueError("Board rotation does not follow SCARA yaw")
    align = Rotation.align_vectors([[0.0, 0.0, 1.0]], [axis / np.linalg.norm(axis)])[0].as_matrix()
    offset = yaw * _complex_xy(b[:, :3, 3] @ align.T)
    phase = -np.vdot(residual(offset), residual(xy))
    if abs(phase) < 1e-12:
        raise ValueError("Degenerate camera translations")
    phase /= abs(phase)
    _, tool = np.linalg.lstsq(design, xy + phase * offset, rcond=None)[0]
    x = np.eye(4)
    x[:3, :3] = Rotation.from_euler("z", np.angle(phase)).as_matrix() @ align
    x[:2, 3] = [tool.real, tool.imag]
    return x, float(baseline)


class ScaraEyeInHandCalibrator(EyeInHandBaseCalibrator):
    """Eye-in-hand with yaw-only end poses and fixed camera intrinsics.

    board_z fixes only the board origin's Z in the base frame, in metres.
    Zero is a reference convention, not a measured height. The legacy
    camera_z_m and fixed_target2base modes remain available as alternatives.
    """

    def __init__(
        self,
        images=None,
        end2base_matrices=None,
        image_paths=None,
        calibration_pattern=None,
        camera_matrix=None,
        distortion_coefficients=None,
        verbose=False,
        *,
        board_z=0.0,
        camera_z_m=None,
        fixed_target2base=None,
        datum_source=None,
        estimated=True,
    ):
        super().__init__(
            images,
            end2base_matrices,
            image_paths,
            calibration_pattern,
            camera_matrix,
            distortion_coefficients,
            verbose,
        )
        board_z = self.validate_board_z(board_z)
        if camera_z_m is not None or fixed_target2base is not None:
            if board_z != 0 or (camera_z_m is not None and fixed_target2base is not None):
                raise ValueError("Use only one of board_z, camera_z_m or fixed_target2base")
            board_z = None
        elif datum_source is None:
            datum_source = "Board origin Z in robot base"
        self.scara = dict(
            board_z=board_z,
            camera_z_m=camera_z_m,
            datum_source=datum_source,
            estimated=estimated,
            fixed_target2base=None
            if fixed_target2base is None
            else _rigid(fixed_target2base).tolist(),
        )

    @staticmethod
    def validate_board_z(value):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("board_z must be a finite number in metres")
        return float(value)

    @property
    def board_z(self):
        return self.scara.get("board_z")

    def _check_inputs(self):
        z, board = self.scara["camera_z_m"], self.scara["fixed_target2base"]
        if sum(v is not None for v in (self.board_z, z, board)) != 1:
            raise ValueError("Specify exactly one of board_z, camera_z_m or fixed_target2base")
        if self.board_z is not None:
            self.validate_board_z(self.board_z)
        if z is not None and (
            isinstance(z, bool)
            or not isinstance(z, (int, float, np.floating))
            or not np.isfinite(z)
        ):
            raise ValueError("camera_z_m must be finite")
        if z is not None:
            self.scara["camera_z_m"] = float(z)
        source = self.scara["datum_source"]
        if (
            not isinstance(source, str)
            or not source.strip()
            or type(self.scara["estimated"]) is not bool
        ):
            raise ValueError("Specify datum_source and a boolean estimated flag")
        k, d = self.camera_matrix, self.distortion_coefficients
        if (
            k is None
            or d is None
            or not np.isfinite(k).all()
            or not np.isfinite(d).all()
            or d.size not in (4, 5, 8, 12, 14)
            or k[0, 1] != 0
            or k[1, 0] != 0
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise ValueError("SCARA requires fixed camera intrinsics and distortion")
        if (
            not self.images
            or self.end2base_matrices is None
            or len(self.images) != len(self.end2base_matrices)
        ):
            raise ValueError("Need paired images and end poses")
        if any(image.shape[:2] != self.images[0].shape[:2] for image in self.images):
            raise ValueError("SCARA images must use the same resolution")
        for end in self.end2base_matrices:
            if not np.allclose(_rigid(end)[:3, 2], [0, 0, 1], atol=1e-6):
                raise ValueError("SCARA requires yaw-only end poses in base")

    @staticmethod
    def get_available_methods():
        return {-1: "SCARA constrained reprojection"}

    @staticmethod
    def get_method_name(method):
        return ScaraEyeInHandCalibrator.get_available_methods().get(method, "Unknown method")

    def _solve_primary(self, end2base_matrices_valid, target2cam_matrices_valid, method):
        a, b = np.asarray(end2base_matrices_valid), np.asarray(target2cam_matrices_valid)
        fixed = self.scara["fixed_target2base"]
        if fixed is not None:
            return np.linalg.inv(a[0]) @ _rigid(fixed) @ np.linalg.inv(b[0])
        x, baseline = _initial(a, b)
        self.scara["independent_xy_rms_m"] = baseline
        if self.board_z is not None:
            # For yaw-only A, adding dz to X.z adds exactly dz to (A X B).z.
            x[2, 3] = self.board_z - (a @ x @ b)[:, 2, 3].mean()
        else:
            x[2, 3] = self.scara["camera_z_m"]
        return x

    def _calculate_optimal_secondary_matrix(self, primary_4x4, verbose=False):
        fixed = self.scara["fixed_target2base"]
        if fixed is not None:
            return _rigid(fixed)
        candidates = np.array(
            [
                self._compose_secondary_candidate(primary_4x4, a, b)
                for a, b in zip(self.end2base_matrices, self.target2cam_matrices)
                if b is not None
            ]
        )
        y = np.eye(4)
        y[:3, :3] = Rotation.from_matrix(candidates[:, :3, :3]).mean().as_matrix()
        y[:3, 3] = candidates[:, :3, 3].mean(axis=0)
        if self.board_z is not None:
            y[2, 3] = self.board_z
        return y

    def calibrate(self, method=None, verbose=False, *, board_z=None):
        """Return the eye-in-hand result dictionary or raise ValueError for invalid geometry."""
        if method is not None and method != -1:
            raise ValueError("SCARA does not support unconstrained OpenCV methods")
        if board_z is not None:
            if self.board_z is None:
                raise ValueError("board_z conflicts with the configured external constraint")
            self.scara["board_z"] = self.validate_board_z(board_z)
        self.calibration_completed = False
        self.cam2end_matrix = self.target2base_matrix = None
        self.rms_error = self.per_image_errors = None
        self.best_method = self.best_method_name = None
        self.scara.pop("pnp_views", None)
        self.scara.pop("independent_xy_rms_m", None)
        self._check_inputs()
        self.detect_pattern_points(
            verbose=verbose, minimum=1 if self.scara["fixed_target2base"] is not None else 3
        )
        self._calculate_target2cam_matrices(verbose=verbose)
        indices = [i for i, b in enumerate(self.target2cam_matrices) if b is not None]
        ends = [self.end2base_matrices[i] for i in indices]
        boards = [self.target2cam_matrices[i].astype(float) for i in indices]
        fixed = self.scara["fixed_target2base"]
        if not indices or (fixed is None and len(indices) < 3):
            raise ValueError("Insufficient valid SCARA image/pose pairs")
        x = self._solve_primary(ends, boards, -1)
        y = self._calculate_optimal_secondary_matrix(x, verbose)
        self.cam2end_matrix, self.target2base_matrix = x, y
        self.rms_error, self.per_image_errors = self._calculate_reprojection_errors(x, y)
        before = self._build_result_dict(x, y, self.rms_error)
        try:
            self.optimize_calibration(verbose=verbose)
        except Exception:
            self.cam2end_matrix = self.target2base_matrix = None
            self.rms_error = self.per_image_errors = None
            raise
        self.best_method = -1
        self.best_method_name = (
            "SCARA fixed board Z"
            if self.board_z is not None
            else "SCARA fixed board"
            if fixed is not None
            else "SCARA fixed camera Z"
        )
        self.scara["pnp_views"] = len(indices)
        self.calibration_completed = True
        result = self._build_result_dict(
            self.cam2end_matrix, self.target2base_matrix, self.rms_error, before
        )
        result["scara"] = self.scara.copy()
        result["board_z"] = self.board_z
        if verbose:
            print(f"{self.best_method_name}: {self.rms_error:.4f} px RMS; {len(indices)} poses")
        return result

    def optimize_calibration(self, ftol_rel=1e-9, verbose=False):
        """Refine pixels in 11 (one height fixed) or 6 (board fixed) dimensions."""
        x, y = self.cam2end_matrix, self.target2base_matrix
        if x is None or y is None:
            raise ValueError("No SCARA initialization")
        board_fixed = self.scara["fixed_target2base"] is not None
        views = [
            (np.linalg.inv(a), np.asarray(obj, float).reshape(-1, 3), pts.reshape(-1, 2))
            for a, obj, pts in zip(self.end2base_matrices, self.object_points, self.image_points)
            if pts is not None
        ]

        def matrices(p):
            camera, board = x.copy(), y.copy()
            camera[:3, :3] = Rotation.from_rotvec(p[:3]).as_matrix() @ x[:3, :3]
            # Only the unconstrained translations have optimization variables.
            camera[:2, 3] += p[3:5]
            if board_fixed:
                camera[2, 3] += p[5]
            else:
                board[:3, :3] = Rotation.from_rotvec(p[5:8]).as_matrix() @ y[:3, :3]
                board[:2, 3] += p[8:10]
                if self.board_z is not None:
                    camera[2, 3] += p[10]
                else:
                    board[2, 3] += p[10]
            return camera, board

        def errors(p, check_depth=False):
            camera, board = matrices(p)
            inv = np.linalg.inv(camera)
            output = []
            for base, obj, pts in views:
                pose = inv @ base @ board
                if check_depth and np.any(obj @ pose[2, :3] + pose[2, 3] <= 0):
                    raise ValueError("SCARA target behind camera")
                projection = cv2.projectPoints(
                    obj, pose[:3, :3], pose[:3, 3], self.camera_matrix, self.distortion_coefficients
                )[0]
                output.append((projection.reshape(-1, 2) - pts).ravel())
            return np.concatenate(output)

        result = least_squares(
            errors, np.zeros(6 if board_fixed else 11), x_scale="jac", ftol=ftol_rel, max_nfev=300
        )
        if not result.success or np.linalg.matrix_rank(result.jac) < len(result.x):
            raise ValueError("SCARA refinement failed or is underconstrained")
        errors(result.x, check_depth=True)
        initial = self.rms_error
        camera, board = matrices(result.x)
        rms, per_view = self._calculate_reprojection_errors(camera, board)
        if not np.isfinite(rms):
            raise ValueError("Invalid SCARA reprojection")
        self.cam2end_matrix, self.target2base_matrix = camera, board
        self.rms_error, self.per_image_errors = rms, per_view
        return initial, rms

    def to_json(self):
        return dict(
            super().to_json(),
            calibration_type="scara_eye_in_hand",
            board_z=self.board_z,
            scara=self.scara.copy(),
        )

    def from_json(self, data):
        super().from_json(data)
        self.scara = data["scara"].copy()
        self.scara.setdefault("board_z", data.get("board_z"))
        if "board_z" in data and data["board_z"] != self.board_z:
            raise ValueError("Inconsistent saved board_z")
        if self.board_z is not None:
            self.scara["board_z"] = self.validate_board_z(self.board_z)
            if self.target2base_matrix is not None:
                self.target2base_matrix = np.asarray(data["target2base_matrix"], dtype=float)
                if not np.isclose(self.target2base_matrix[2, 3], self.board_z, atol=1e-8, rtol=0):
                    raise ValueError("Saved target2base_matrix conflicts with board_z")

    def report_note(self):
        kind = "ESTIMATED" if self.scara["estimated"] else "external reference"
        z = self.cam2end_matrix[2, 3]
        height = f"board_z = {self.board_z:g} m (base frame) · " if self.board_z is not None else ""
        return (
            f"{self.best_method_name} · {height}{kind} · {self.scara['datum_source']} · "
            f"{self.scara['pnp_views']} views · camera Z in end frame: {z:.6f} m. "
            "Absolute height is not independently verified."
        )
