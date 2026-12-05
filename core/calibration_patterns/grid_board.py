"""
Marker Grid Pattern
===================

Marker grid pattern for camera calibration using ArUco markers
arranged in a regular grid pattern.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any
from .base import CalibrationPattern
from ..drawing import DrawingStyle


class GridBoard(CalibrationPattern):
    """Marker Grid pattern for camera calibration."""
    
    # Pattern information for auto-discovery
    PATTERN_INFO = {
        'id': 'grid_board',
        'name': 'Marker Grid',
        'icon': '🎲',
        'category': 'aruco',
        'metadata': {
            'validation_rules': {
                'parameter_relationships': [
                    {
                        'param1': 'marker_size',
                        'param2': 'marker_spacing', 
                        'constraint': 'greater_than',
                        'fix_values': {
                            'marker_size': 0.04,        # 40mm
                            'marker_spacing': 0.01   # 10mm
                        }
                    }
                ],
                'parameter_ranges': {
                    'dictionary_id': {
                        'min': 0,
                        'max': 20,
                        'default_value': 10
                    },
                    'width': {
                        'min': 1,
                        'max': 20,
                        'default_value': 5
                    },
                    'height': {
                        'min': 1, 
                        'max': 20,
                        'default_value': 7
                    }
                },
                'default_corrections': {
                    'dictionary_id': 10,           # DICT_6X6_250
                    'marker_size': 0.04,
                    'marker_spacing': 0.01
                }
            }
        }
    }
    
    def __init__(self, width: int, height: int, marker_size: float, 
                 marker_spacing: float, dictionary_id: int = cv2.aruco.DICT_6X6_250, 
                 border_bits: int = 1, enable_symm_corners: bool = False,
                 reverse_x: bool = False, reverse_y: bool = False,
                 is_planar: bool = True):
        """
        Initialize Marker Grid.
        
        Args:
            width: Number of markers along X-axis
            height: Number of markers along Y-axis  
            marker_size: Physical size of each marker in meters
            marker_spacing: Physical spacing between markers in meters
            dictionary_id: ArUco dictionary to use
            border_bits: Number of bits for the marker border (default: 1)
            enable_symm_corners: If True, fill corner gap cells with black to create
                symmetric chessboard corners at marker junctions (AprilTag/Kalibr style)
            reverse_x: If True, markers are arranged right-to-left along X-axis
            reverse_y: If True, markers are arranged bottom-to-top along Y-axis
            is_planar: Whether the pattern lies in a plane (True) or has 3D structure (False)
        """
        super().__init__(
            pattern_id="grid_board",
            name="Marker Grid",
            description="Grid of ArUco markers for robust camera calibration",
            is_planar=is_planar
        )
        
        # Use base class validation - allow 1x1 grids
        self.validate_dimensions(width, height, min_size=1)
        self.validate_physical_size(marker_size, "marker_size")
        self.validate_physical_size(marker_spacing, "marker_spacing")
        
        self.width = width
        self.height = height
        self.marker_size = marker_size
        self.marker_spacing = marker_spacing
        self.dictionary_id = dictionary_id
        self.border_bits = border_bits
        self.enable_symm_corners = enable_symm_corners
        self.reverse_x = reverse_x
        self.reverse_y = reverse_y
        
        # Create ArUco dictionary and Grid board
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_id)
        
        # Build custom ID array when reverse_x or reverse_y is set
        ids_array = self._build_ids_array() if (reverse_x or reverse_y) else None
        
        # Try different Grid board creation methods for different OpenCV versions
        try:
            # OpenCV 4.7+ method
            if ids_array is not None:
                self.grid_board = cv2.aruco.GridBoard(
                    (width, height), marker_size, marker_spacing, self.aruco_dict, ids_array
                )
            else:
                self.grid_board = cv2.aruco.GridBoard(
                    (width, height), marker_size, marker_spacing, self.aruco_dict
                )
        except (AttributeError, TypeError):
            try:
                # Older OpenCV method
                self.grid_board = cv2.aruco.GridBoard_create(
                    width, height, marker_size, marker_spacing, self.aruco_dict
                )
            except AttributeError:
                raise ValueError("Marker Grid boards are not supported in this OpenCV version")
        
        # Symmetric board junctions can pull the detector's small subpixel
        # window onto a single edge, away from the saddle point. Start from
        # fitted marker contours; the existing symmetric refinement and
        # quadrant-contrast rejection below still decide which corners pass.
        refinement = (cv2.aruco.CORNER_REFINE_CONTOUR if self.enable_symm_corners
                      else cv2.aruco.CORNER_REFINE_SUBPIX)
        # Detector parameters with corner refinement enabled
        try:
            # OpenCV 4.7+ method
            self.detector_params = cv2.aruco.DetectorParameters()
            # Enable corner refinement for better accuracy
            self.detector_params.cornerRefinementMethod = refinement
        except AttributeError:
            # Older OpenCV method
            self.detector_params = cv2.aruco.DetectorParameters_create()
            try:
                # Enable corner refinement if available
                self.detector_params.cornerRefinementMethod = refinement
            except AttributeError:
                pass  # Corner refinement not available in this OpenCV version
        
        # Set border bits so the detector matches the generated markers
        self.detector_params.markerBorderBits = self.border_bits
    
    def _build_ids_array(self) -> np.ndarray:
        """Build custom marker ID array based on reverse_x/reverse_y settings.
        
        The ID array maps grid position (row-major, top-left origin) to marker ID.
        With reverse_x, columns are mirrored. With reverse_y, rows are mirrored.
        """
        ids = np.zeros(self.width * self.height, dtype=np.int32)
        for row in range(self.height):
            for col in range(self.width):
                # Original ID for this grid position
                orig_col = (self.width - 1 - col) if self.reverse_x else col
                orig_row = (self.height - 1 - row) if self.reverse_y else row
                marker_id = orig_row * self.width + orig_col
                grid_idx = row * self.width + col
                ids[grid_idx] = marker_id
        return ids
    
    def _grid_position_for_id(self, marker_id: int):
        """Return the (col, row) grid position for a given marker ID,
        accounting for reverse_x / reverse_y."""
        orig_col = marker_id % self.width
        orig_row = marker_id // self.width
        col = (self.width - 1 - orig_col) if self.reverse_x else orig_col
        row = (self.height - 1 - orig_row) if self.reverse_y else orig_row
        return col, row
        
    @classmethod
    def get_configuration_schema(cls):
        """
        Get the configuration schema for this pattern type.
        
        Returns:
            Dict containing the pattern configuration schema
        """
        return {
            "name": "Marker Grid",
            "description": "Grid of ArUco markers for robust camera calibration detection",
            "icon": "🎲",
            "parameters": [
                {
                    "name": "width",
                    "label": "Markers (X-axis)",
                    "type": "integer", 
                    "default": 5,
                    "min": 1,
                    "max": 20,
                    "description": "Number of markers along X-axis"
                },
                {
                    "name": "height",
                    "label": "Markers (Y-axis)", 
                    "type": "integer",
                    "default": 7,
                    "min": 1,
                    "max": 20,
                    "description": "Number of markers along Y-axis"
                },
                {
                    "name": "marker_size",
                    "label": "Marker Size (meters)",
                    "type": "float",
                    "default": 0.040,
                    "min": 0.001,
                    "max": 1.0,
                    "step": 0.001,
                    "description": "Physical size of each ArUco marker in meters"
                },
                {
                    "name": "marker_spacing",
                    "label": "Marker Spacing (meters)",
                    "type": "float",
                    "default": 0.010,
                    "min": 0.001,
                    "max": 1.0,
                    "step": 0.001,
                    "description": "Physical spacing between markers in meters"
                },
                {
                    "name": "border_bits",
                    "label": "Border Bits",
                    "type": "integer",
                    "default": 1,
                    "min": 1,
                    "max": 5,
                    "description": "Number of bits for the marker border"
                },
                {
                    "name": "enable_symm_corners",
                    "label": "Enable Symmetric Corners",
                    "type": "boolean",
                    "default": False,
                    "description": "Fill corner gap cells with black to create symmetric chessboard corners (AprilTag/Kalibr style)"
                },
                {
                    "name": "reverse_x",
                    "label": "Reverse X",
                    "type": "boolean",
                    "default": False,
                    "description": "Arrange markers right-to-left along X-axis"
                },
                {
                    "name": "reverse_y",
                    "label": "Reverse Y",
                    "type": "boolean",
                    "default": False,
                    "description": "Arrange markers bottom-to-top along Y-axis"
                },
                {
                    "name": "dictionary_id",
                    "label": "ArUco Dictionary",
                    "type": "integer",
                    "input_type": "select",
                    "default": cv2.aruco.DICT_6X6_250,
                    "options": [
                        {"value": cv2.aruco.DICT_4X4_50, "label": "DICT_4X4_50"},
                        {"value": cv2.aruco.DICT_4X4_100, "label": "DICT_4X4_100"},
                        {"value": cv2.aruco.DICT_4X4_250, "label": "DICT_4X4_250"},
                        {"value": cv2.aruco.DICT_4X4_1000, "label": "DICT_4X4_1000"},
                        {"value": cv2.aruco.DICT_5X5_50, "label": "DICT_5X5_50"},
                        {"value": cv2.aruco.DICT_5X5_100, "label": "DICT_5X5_100"},
                        {"value": cv2.aruco.DICT_5X5_250, "label": "DICT_5X5_250"},
                        {"value": cv2.aruco.DICT_5X5_1000, "label": "DICT_5X5_1000"},
                        {"value": cv2.aruco.DICT_6X6_50, "label": "DICT_6X6_50"},
                        {"value": cv2.aruco.DICT_6X6_100, "label": "DICT_6X6_100"},
                        {"value": cv2.aruco.DICT_6X6_250, "label": "DICT_6X6_250"},
                        {"value": cv2.aruco.DICT_6X6_1000, "label": "DICT_6X6_1000"},
                        {"value": cv2.aruco.DICT_7X7_50, "label": "DICT_7X7_50"},
                        {"value": cv2.aruco.DICT_7X7_100, "label": "DICT_7X7_100"},
                        {"value": cv2.aruco.DICT_7X7_250, "label": "DICT_7X7_250"},
                        {"value": cv2.aruco.DICT_7X7_1000, "label": "DICT_7X7_1000"},
                        {"value": cv2.aruco.DICT_ARUCO_ORIGINAL, "label": "DICT_ARUCO_ORIGINAL"},
                        {"value": cv2.aruco.DICT_APRILTAG_16H5, "label": "DICT_APRILTAG_16H5"},
                        {"value": cv2.aruco.DICT_APRILTAG_25H9, "label": "DICT_APRILTAG_25H9"},
                        {"value": cv2.aruco.DICT_APRILTAG_36H10, "label": "DICT_APRILTAG_36H10"},
                        {"value": cv2.aruco.DICT_APRILTAG_36H11, "label": "DICT_APRILTAG_36H11"},
                        {"value": cv2.aruco.DICT_ARUCO_MIP_36H12, "label": "DICT_ARUCO_MIP_36H12"}
                    ],
                    "description": "ArUco marker dictionary to use"
                }
            ]
        }
        
    def detect_marker_corners(self, image: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """Decode marker boundaries without accepting calibration intersections.

        Returns ``(found, points, ids)`` with points shaped ``(4*N, 2)``
        and sorted marker IDs shaped ``(N,)``. Points retain the decoder's
        corner order and configured contour/subpixel refinement. They have
        not passed symmetric-junction refinement or quadrant-contrast checks.
        Dictionary markers outside this board's ID range may also be decoded;
        callers must resolve board membership and duplicate identities.
        """
        # Use base class utility to convert to grayscale
        gray = self.convert_to_grayscale(image)
            
        # Detect ArUco markers
        try:
            # OpenCV 4.7+ method
            detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.detector_params)
            corners, ids, _ = detector.detectMarkers(gray)
        except AttributeError:
            # Older OpenCV method
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self.aruco_dict, parameters=self.detector_params
            )
        
        if corners is not None and len(corners) > 0 and ids is not None:
            # For grid board, return corners properly organized by marker ID
            # corners is a list of arrays, each array is [1, 4, 2] for one marker's 4 corners
            # ids is [N, 1] array
            
            # Sort by marker ID to ensure consistent order
            sorted_indices = np.argsort(ids.flatten())
            sorted_corners = [corners[i] for i in sorted_indices]
            sorted_ids = ids.flatten()[sorted_indices]
            
            # Convert to proper format: flatten all corners into [N*4, 2] array
            all_corners = []
            for corner_set in sorted_corners:
                # corner_set shape is [1, 4, 2], we want the [4, 2] part
                marker_corners = corner_set[0]  # Remove the first dimension
                for corner in marker_corners:
                    all_corners.append(corner)
            
            image_points = np.array(all_corners, dtype=np.float32)
            
            marker_ids = sorted_ids
            return True, image_points, marker_ids
        
        return False, None, None

    def detect_corners(self, image: np.ndarray, **kwargs) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """Detect calibration corners, retaining the symmetric quality gates."""
        gray = self.convert_to_grayscale(image)
        found, image_points, marker_ids = self.detect_marker_corners(gray)
        if not found:
            return False, None, None
        if self.enable_symm_corners:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            image_points = cv2.cornerSubPix(
                gray, image_points, winSize=(5, 5), zeroZone=(-1, -1), criteria=criteria
            )
            image_points, marker_ids = self._refine_symmetric_corners(gray, image_points, marker_ids)
            if len(marker_ids) == 0:
                return False, None, None
        return True, image_points, marker_ids
    
    def _refine_symmetric_corners(self, gray, points, marker_ids):
        # Scale the search with visible marker size; cap it below the corner gap.
        points = np.array(points, np.float32).reshape(-1, 2).copy()
        edge = np.median(np.linalg.norm(np.roll(points.reshape(-1, 4, 2), 1, axis=1) - points.reshape(-1, 4, 2), axis=2))
        win = int(np.clip(round(edge * 0.05), 5, 31))
        # A partial refinement window biases intersections near the image edge.
        # Missing quadrants are not valid contrast evidence for a physical corner.
        inside = ((points[:, 0] >= win + 1) & (points[:, 1] >= win + 1)
                  & (points[:, 0] < gray.shape[1] - win - 1)
                  & (points[:, 1] < gray.shape[0] - win - 1)).reshape(-1, 4).all(axis=1)
        points = points.reshape(-1, 4, 2)[inside].reshape(-1, 2)
        marker_ids = np.asarray(marker_ids)[inside]
        if not len(points):
            return points, marker_ids
        points = cv2.cornerSubPix(gray, points, (win, win), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.0001))
        valid = []
        scores = []
        for (m, p) in enumerate(points.reshape(-1, 4, 2)):
            if (np.any(p < win + 1) or np.any(p[:, 0] >= gray.shape[1] - win - 1)
                    or np.any(p[:, 1] >= gray.shape[0] - win - 1)):
                continue
            u = (p[1] - p[0] + (p[2] - p[3])) * 0.5
            v = (p[3] - p[0] + (p[2] - p[1])) * 0.5
            u = u / np.linalg.norm(u)
            v = v / np.linalg.norm(v)
            distance = float(np.clip(edge * 0.025, 4, 12))
            quality = []
            for pt in p:
                vals = []
                for (a, b) in [(1, 1), (1, -1), (-1, -1), (-1, 1)]:
                    point = pt + distance * (a * u + b * v)
                    if np.any(point < 2) or point[0] >= gray.shape[1] - 2 or point[1] >= gray.shape[0] - 2:
                        vals.append(127)
                        continue
                    vals.append(float(cv2.getRectSubPix(gray, (3, 3), tuple(point.astype(float))).mean()))
                d0 = np.array(vals)[[0, 2]]
                d1 = np.array(vals)[[1, 3]]
                (bright, dark) = (d0, d1) if d0.mean() > d1.mean() else (d1, d0)
                quality.append(float(bright.min() - dark.max()))
            scores.append(quality)
            if min(quality) > 20:
                valid.extend(range(4 * m, 4 * m + 4))
        return points[valid], np.asarray(marker_ids)[np.asarray(valid[::4], dtype=int) // 4]

    def generate_object_points(self, point_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """Generate 3D object points for Marker Grid."""
        # When reverse is active, OpenCV's getObjPoints doesn't know about the remapping,
        # so always use manual generation which respects _grid_position_for_id.
        if self.reverse_x or self.reverse_y:
            all_objp = self._generate_manual_object_points()
        else:
            # Get Grid board corner positions from OpenCV
            try:
                if hasattr(self.grid_board, 'getObjPoints'):
                    all_objp = self.grid_board.getObjPoints()
                    all_objp = np.array(all_objp, dtype=np.float32)
                elif hasattr(self.grid_board, 'objPoints'):
                    all_objp = self.grid_board.objPoints
                    all_objp = np.array(all_objp, dtype=np.float32)
                else:
                    all_objp = self._generate_manual_object_points()
            except AttributeError:
                all_objp = self._generate_manual_object_points()
        
        # OpenCV returns one (4, 3) array per marker, commonly as a tuple.
        # Flatten the complete collection before indexing individual corners.
        # A tuple is not a (points, metadata) return value: selecting [0]
        # silently drops every marker except the first.
        all_objp = np.asarray(all_objp, dtype=np.float32).reshape(-1, 3)

        # For Grid board, we need to return only the object points corresponding to detected markers
        if point_ids is not None and len(point_ids) > 0:
            # Each ArUco marker has 4 corners, so we need to map marker IDs to corner indices
            corner_indices = []
            for marker_id in point_ids.flatten():
                # Each marker contributes 4 corners (marker_id * 4, marker_id * 4 + 1, ...)
                for i in range(4):
                    corner_indices.append(marker_id * 4 + i)
            
            # Ensure all_objp is a proper numpy array and check bounds
            all_objp = np.array(all_objp, dtype=np.float32)
            if len(all_objp.shape) == 1:
                # Reshape if it's flattened
                total_points = len(all_objp) // 3
                all_objp = all_objp.reshape(total_points, 3)
            
            if len(corner_indices) > 0 and max(corner_indices) < len(all_objp):
                return all_objp[corner_indices]
            else:
                # If indices are out of range, return manual generation
                return self._generate_manual_object_points_for_ids(point_ids)
        else:
            # Return all possible object points
            all_objp = np.array(all_objp, dtype=np.float32)
            if len(all_objp.shape) == 1:
                # Reshape if it's flattened
                total_points = len(all_objp) // 3
                all_objp = all_objp.reshape(total_points, 3)
            return all_objp
    
    def _generate_manual_object_points(self) -> np.ndarray:
        """Generate object points manually for grid board."""
        total_markers = self.width * self.height
        # Each marker has 4 corners
        objp = np.zeros((total_markers * 4, 3), np.float32)
        
        step = self.marker_size + self.marker_spacing
        half_size = self.marker_size / 2
        
        for marker_id in range(total_markers):
            col, row = self._grid_position_for_id(marker_id)
            center_x = col * step
            center_y = row * step
            
            # 4 corners of the marker (clockwise from top-left)
            corners = [
                [center_x - half_size, center_y - half_size, 0],  # top-left
                [center_x + half_size, center_y - half_size, 0],  # top-right
                [center_x + half_size, center_y + half_size, 0],  # bottom-right
                [center_x - half_size, center_y + half_size, 0],  # bottom-left
            ]
            
            for k, corner in enumerate(corners):
                objp[marker_id * 4 + k] = corner
        
        return objp
    
    def _generate_manual_object_points_for_ids(self, point_ids: np.ndarray) -> np.ndarray:
        """Generate object points for specific marker IDs."""
        num_detected = len(point_ids)
        objp = np.zeros((num_detected * 4, 3), np.float32)
        
        step = self.marker_size + self.marker_spacing
        half_size = self.marker_size / 2
        
        for idx, marker_id in enumerate(point_ids.flatten()):
            col, row = self._grid_position_for_id(marker_id)
            center_x = col * step
            center_y = row * step
            
            corners = [
                [center_x - half_size, center_y - half_size, 0],
                [center_x + half_size, center_y - half_size, 0],
                [center_x + half_size, center_y + half_size, 0],
                [center_x - half_size, center_y + half_size, 0],
            ]
            
            for k, corner in enumerate(corners):
                objp[idx * 4 + k] = corner
        
        return objp
    
    def get_pattern_size(self) -> Tuple[int, int]:
        """Get pattern size (number of markers)."""
        return (self.width, self.height)
    
    def draw_corners(self, image: np.ndarray, corners: np.ndarray, 
                    point_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """Draw detected ArUco markers with IDs."""
        if corners is not None and len(corners) > 0:
            # Make a copy of the image to avoid modifying the original
            result_image = image.copy()
            style = DrawingStyle(result_image)
            
            # corners should be in the format [N*4, 2] from detect_corners
            # We need to reshape it back to [N, 4, 2] for ArUco drawing functions
            if len(corners.shape) == 2 and corners.shape[0] % 4 == 0:
                num_markers = corners.shape[0] // 4
                corners_reshaped = corners.reshape(num_markers, 4, 2)
                
                # Convert to the format expected by cv2.aruco.drawDetectedMarkers
                # It expects a list of arrays, each with shape [1, 4, 2]
                corners_list = [corners_reshaped[i:i+1] for i in range(num_markers)]
                
                # Use OpenCV's built-in ArUco marker drawing function
                try:
                    # Ensure point_ids is in the correct format for OpenCV
                    if point_ids is not None:
                        # Convert to numpy array and ensure proper shape
                        ids_array = np.array(point_ids, dtype=np.int32)
                        if len(ids_array.shape) == 1:
                            # Reshape from (N,) to (N, 1)
                            ids_array = ids_array.reshape(-1, 1)
                        style.markers(result_image, corners_list, ids_array)
                    else:
                        style.markers(result_image, corners_list)
                except Exception as e:
                    # Fallback: draw simple circles and lines for corners
                    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]
                    for i, corner_set in enumerate(corners_reshaped):
                        # Draw corners as circles with different colors
                        for j, corner in enumerate(corner_set):
                            if len(corner) >= 2:  # Ensure corner has x, y coordinates
                                x, y = int(corner[0]), int(corner[1])
                                style.circle(result_image, (x, y), 5, colors[j % 4], -1)
                                style.putText(result_image, str(j), (x+style.px(8), y),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[j % 4], 1)
                        
                        # Draw marker outline
                        pts = corner_set.astype(int).reshape((-1, 1, 2))
                        style.polylines(result_image, [pts], True, (255, 255, 255), 2)
                        
                        # Draw marker ID if available
                        if point_ids is not None and i < len(point_ids):
                            center = corner_set.mean(axis=0).astype(int)
                            if len(center) >= 2:  # Ensure center has x, y coordinates
                                style.putText(result_image, str(point_ids[i]),
                                          (int(center[0])-style.px(10), int(center[1])+style.px(5)),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            else:
                # Fallback: just draw all points as circles
                # Handle different corner array shapes
                corners_array = np.array(corners)
                if len(corners_array.shape) == 3:
                    # Shape is (N, 1, 2) - flatten to (N*1, 2)
                    corners_flat = corners_array.reshape(-1, 2)
                elif len(corners_array.shape) == 2:
                    # Shape is already (N, 2)
                    corners_flat = corners_array
                else:
                    # Unexpected shape, try to handle gracefully
                    corners_flat = corners_array.reshape(-1, 2)
                
                for i, corner in enumerate(corners_flat):
                    if len(corner) >= 2:  # Ensure corner has at least x, y coordinates
                        x, y = int(corner[0]), int(corner[1])
                        style.circle(result_image, (x, y), 5, (0, 255, 0), -1)
            
            return result_image
        return image

    def generate_pattern_image(self, pixels_per_meter: int = None, 
                             border_pixels: int = 50, 
                             pixel_per_square: int = None) -> np.ndarray:
        """
        Generate a Marker Grid pattern image.
        
        Args:
            pixels_per_meter: Number of pixels per meter (default: 2000, i.e., 0.5mm = 1px)
            border_pixels: Border size around the pattern in pixels (default: 50)
            pixel_per_square: Web app compatibility - pixels per square unit (overrides pixels_per_meter)
            
        Returns:
            Generated Marker Grid image as numpy array
        """
        # Handle web app compatibility - convert pixel_per_square to pixels_per_meter
        if pixel_per_square is not None:
            # For grid board, pixel_per_square means "pixels per marker"
            # We need to calculate pixels_per_meter based on desired marker size in pixels
            # Formula: pixels_per_meter = desired_marker_pixels / physical_marker_size
            pixels_per_meter = int(pixel_per_square / self.marker_size) if self.marker_size > 0 else 2000
        elif pixels_per_meter is None:
            pixels_per_meter = 2000  # Default value
            
        # Calculate marker size and separation in pixels
        if pixel_per_square is not None:
            # Direct approach: use pixel_per_square directly as marker size in pixels
            marker_size_px = pixel_per_square
            # Scale separation proportionally
            marker_spacing_px = int(self.marker_spacing * pixels_per_meter)
        else:
            # Traditional approach using pixels_per_meter
            marker_size_px = int(self.marker_size * pixels_per_meter)
            marker_spacing_px = int(self.marker_spacing * pixels_per_meter)
        
        # Ensure minimum marker size for OpenCV ArUco generation (at least 20 pixels)
        min_marker_size = 20
        if marker_size_px < min_marker_size:
            print(f"Warning: Marker size {marker_size_px}px too small, using {min_marker_size}px")
            marker_size_px = min_marker_size
        
        # Ensure minimum spacing (at least 2 pixels)
        if marker_spacing_px < 2:
            marker_spacing_px = 2
        
        # Calculate total pattern dimensions
        pattern_width_px = (self.width * marker_size_px + 
                           (self.width - 1) * marker_spacing_px)
        pattern_height_px = (self.height * marker_size_px + 
                            (self.height - 1) * marker_spacing_px)
        
        # When symm corners are enabled, boundary squares extend marker_spacing_px
        # beyond the pattern area on each side. Add padding so they are not clipped.
        symm_padding = marker_spacing_px if self.enable_symm_corners else 0
        effective_border = border_pixels + symm_padding
        
        # Calculate total image dimensions with borders and symm corner padding
        img_width = pattern_width_px + 2 * effective_border
        img_height = pattern_height_px + 2 * effective_border
        
        # Use OpenCV's built-in Grid board generation
        try:
            # Method 1: Try new generateImage() method (OpenCV 4.7+)
            if hasattr(self.grid_board, 'generateImage'):
                # Pass the full image dimensions (including border) to OpenCV
                board_image = self.grid_board.generateImage(
                    (img_width, img_height), 
                    marginSize=effective_border, 
                    borderBits=self.border_bits
                )
            else:
                # Method 2: Try legacy drawPlanarBoard method
                board_image = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
                try:
                    cv2.aruco.drawPlanarBoard(
                        self.grid_board, 
                        (img_width, img_height), 
                        board_image, 
                        marginSize=effective_border, 
                        borderBits=self.border_bits
                    )
                except AttributeError:
                    # Method 3: Manual fallback
                    return self._generate_manual_grid_pattern(pixels_per_meter, border_pixels)
                
        except (AttributeError, TypeError, cv2.error) as e:
            # Method 3: Manual fallback for very old OpenCV versions or parameter issues
            print(f"Warning: Using manual Grid Board generation due to: {e}")
            return self._generate_manual_grid_pattern(pixels_per_meter, border_pixels)
        
        # Convert to 3-channel BGR if needed
        if len(board_image.shape) == 2:
            board_image = cv2.cvtColor(board_image, cv2.COLOR_GRAY2BGR)
        
        if self.enable_symm_corners:
            self._apply_symm_corners(board_image, effective_border, marker_size_px, marker_spacing_px)
        
        return board_image
    
    def _generate_manual_grid_pattern(self, pixels_per_meter: int = 1000, 
                                    border_pixels: int = 50) -> np.ndarray:
        """
        Manual Grid Board pattern generation as fallback for older OpenCV versions.
        """
        # Calculate marker size and separation in pixels
        marker_size_px = int(self.marker_size * pixels_per_meter)
        marker_spacing_px = int(self.marker_spacing * pixels_per_meter)
        
        # Calculate total pattern dimensions
        pattern_width_px = (self.width * marker_size_px + 
                           (self.width - 1) * marker_spacing_px)
        pattern_height_px = (self.height * marker_size_px + 
                            (self.height - 1) * marker_spacing_px)
        
        # When symm corners are enabled, boundary squares extend marker_spacing_px
        # beyond the pattern area on each side. Add padding so they are not clipped.
        symm_padding = marker_spacing_px if self.enable_symm_corners else 0
        effective_border = border_pixels + symm_padding
        
        # Calculate total image dimensions with borders and symm corner padding
        img_width = pattern_width_px + 2 * effective_border
        img_height = pattern_height_px + 2 * effective_border
        
        # Create blank white image
        image = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
        
        # Generate individual markers and place them
        ids_array = self._build_ids_array() if (self.reverse_x or self.reverse_y) else None
        grid_idx = 0
        for j in range(self.height):
            for i in range(self.width):
                marker_id = ids_array[grid_idx] if ids_array is not None else grid_idx
                # Calculate marker position
                x = effective_border + i * (marker_size_px + marker_spacing_px)
                y = effective_border + j * (marker_size_px + marker_spacing_px)
                
                # Generate marker image
                try:
                    marker_img = cv2.aruco.generateImageMarker(
                        self.aruco_dict, marker_id, marker_size_px, borderBits=self.border_bits
                    )
                    # Convert to BGR if needed
                    if len(marker_img.shape) == 2:
                        marker_img = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
                    
                    # Place marker in the image
                    image[y:y+marker_size_px, x:x+marker_size_px] = marker_img
                    
                except Exception as e:
                    # Fallback: draw a simple rectangle with marker ID text
                    cv2.rectangle(image, (x, y), (x+marker_size_px, y+marker_size_px), (0, 0, 0), -1)
                    cv2.rectangle(image, (x+5, y+5), (x+marker_size_px-5, y+marker_size_px-5), (255, 255, 255), -1)
                    cv2.putText(image, str(marker_id), (x+10, y+marker_size_px//2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                
                grid_idx += 1
        
        if self.enable_symm_corners:
            self._apply_symm_corners(image, effective_border, marker_size_px, marker_spacing_px)
        
        return image
    
    def _apply_symm_corners(self, image: np.ndarray, border_pixels: int,
                            marker_size_px: int, marker_spacing_px: int) -> None:
        """Fill corner gap cells with black to create symmetric chessboard corners.
        
        At each marker corner, a marker_spacing x marker_spacing square is placed
        diagonally opposite to the marker. This covers all (W+1)x(H+1) vertex
        positions including boundary corners that extend into the border area,
        creating symmetric chessboard corners (AprilTag/Kalibr style) at every
        marker corner for reliable subpixel refinement.
        """
        step = marker_size_px + marker_spacing_px
        img_h, img_w = image.shape[:2]
        for gj in range(self.height + 1):
            for gi in range(self.width + 1):
                gx = border_pixels + gi * step - marker_spacing_px
                gy = border_pixels + gj * step - marker_spacing_px
                # Clip to image bounds for boundary squares
                x0 = max(0, gx)
                y0 = max(0, gy)
                x1 = min(img_w, gx + marker_spacing_px)
                y1 = min(img_h, gy + marker_spacing_px)
                if x0 < x1 and y0 < y1:
                    image[y0:y1, x0:x1] = 0
    
    def _get_parameters_dict(self) -> Dict[str, Any]:
        """Get pattern parameters for JSON serialization."""
        return {
            'width': self.width,
            'height': self.height,
            'marker_size': self.marker_size,
            'marker_spacing': self.marker_spacing,
            'dictionary_id': self.dictionary_id,
            'border_bits': self.border_bits,
            'enable_symm_corners': self.enable_symm_corners,
            'reverse_x': self.reverse_x,
            'reverse_y': self.reverse_y,
            'total_markers': self.width * self.height
        }
    
    @classmethod
    def from_json(cls, json_data: Dict[str, Any]) -> 'GridBoard':
        """Create GridBoard from JSON data."""
        params = json_data.get('parameters', {})
        return cls(
            width=params.get('width', 5),
            height=params.get('height', 7),
            marker_size=params.get('marker_size', 0.04),
            marker_spacing=params.get('marker_spacing', 0.01),
            dictionary_id=params.get('dictionary_id', cv2.aruco.DICT_6X6_250),
            border_bits=params.get('border_bits', 1),
            enable_symm_corners=params.get('enable_symm_corners', False),
            reverse_x=params.get('reverse_x', False),
            reverse_y=params.get('reverse_y', False)
        )
