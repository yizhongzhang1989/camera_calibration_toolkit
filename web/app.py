"""
Flask Web Application for Camera Calibration
============================================

This module provides a web interface for camera calibration operations.
It includes image upload, parameter configuration, calibration execution,
and result visualization.
"""

import os
from functools import wraps
from threading import Lock
import json
import shutil
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory, url_for
from werkzeug.utils import secure_filename
import numpy as np
import cv2
from datetime import datetime
import zipfile
import tempfile
import base64
import sys

# Import core calibration modules
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from core.intrinsic_calibration import IntrinsicCalibrator
from core.utils import end2base_from_json
from core.calibration_patterns import create_pattern_from_json, get_pattern_type_configurations
from core.calibration_factory import create_calibrator
from core.scara_eye_in_hand_calibration import ScaraEyeInHandCalibrator


app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Template helper for shared components
@app.context_processor
def utility_processor():
    def include_shared_template(template_name):
        """Include a shared template component"""
        try:
            return render_template(f'shared/{template_name}')
        except:
            return f'<!-- Shared template {template_name} not found -->'
    
    return dict(include_shared_template=include_shared_template)

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'data', 'uploads')
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'data', 'results')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}
ALLOWED_POSE_EXTENSIONS = {'json'}

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Session data storage (in production, use proper session management)
session_data = {}

# Console output storage
console_outputs = {}

class ConsoleCapture:
    def __init__(self, session_id):
        self.session_id = session_id
        self.original_stdout = sys.stdout
        if session_id not in console_outputs:
            console_outputs[session_id] = []
    
    def write(self, text):
        self.original_stdout.write(text)
        self.original_stdout.flush()
        if text.strip():
            timestamp = datetime.now().strftime("%H:%M:%S")
            console_outputs[self.session_id].append(f"[{timestamp}] {text.strip()}")
            if len(console_outputs[self.session_id]) > 100:
                console_outputs[self.session_id] = console_outputs[self.session_id][-100:]
    
    def flush(self):
        self.original_stdout.flush()
    
    def __enter__(self):
        sys.stdout = self
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.original_stdout


def allowed_file(filename, extensions=ALLOWED_EXTENSIONS):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in extensions


def get_session_folder(session_id):
    """Get or create session-specific folder."""
    session_folder = os.path.join(UPLOAD_FOLDER, session_id)
    os.makedirs(session_folder, exist_ok=True)
    return session_folder


def image_to_base64(image_path):
    """Convert image to base64 for web display."""
    if not os.path.exists(image_path):
        print(f"�?Image not found: {image_path}")
        return None
    
    try:
        with open(image_path, 'rb') as img_file:
            img_data = img_file.read()
            img_base64 = base64.b64encode(img_data).decode('utf-8')
            # Determine image format
            ext = os.path.splitext(image_path)[1].lower()
            if ext in ['.jpg', '.jpeg']:
                format_str = 'jpeg'
            elif ext == '.png':
                format_str = 'png'
            else:
                format_str = 'jpeg'  # default
            
            result = f"data:image/{format_str};base64,{img_base64}"
            print(f"�?Converted image to base64: {image_path} ({len(img_data)} bytes -> {len(result)} chars)")
            return result
    except Exception as e:
        print(f"�?Failed to convert image to base64: {image_path}, error: {e}")
        return None


@app.route('/')
def index():
    """Main calibration type selection page."""
    return render_template('index.html')


@app.route('/intrinsic')
def intrinsic_calibration():
    """Intrinsic calibration interface."""
    return render_template('intrinsic.html')


@app.route('/eye_in_hand')
def eye_in_hand_calibration():
    """Eye-in-hand calibration interface."""
    return render_template('eye_in_hand.html', calibration_type='eye_in_hand')


@app.route('/scara_eye_in_hand')
def scara_eye_in_hand_calibration():
    return render_template('eye_in_hand.html', calibration_type='scara_eye_in_hand')


@app.route('/api/console/<session_id>')
def get_console_output(session_id):
    output = console_outputs.get(session_id, [])
    return jsonify({'console_output': output})


@app.route('/api/console/<session_id>/clear')
def clear_console_output(session_id):
    if session_id in console_outputs:
        console_outputs[session_id] = []
    return jsonify({'success': True})


@app.route('/api/pattern_configurations')
def get_pattern_configurations():
    """Get available pattern type configurations."""
    try:
        configurations = get_pattern_type_configurations()
        return jsonify({'success': True, 'configurations': configurations})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/default_pattern_config')
def get_default_pattern_config():
    """Get default pattern configuration JSON."""
    try:
        configurations = get_pattern_type_configurations()
        
        # Return the first available pattern as default
        if configurations:
            # Get the first pattern
            first_pattern_id = list(configurations.keys())[0]
            pattern_config = configurations[first_pattern_id]
            
            # Build default parameters
            default_parameters = {}
            if 'parameters' in pattern_config:
                # Handle both list and dict formats
                if isinstance(pattern_config['parameters'], list):
                    for param in pattern_config['parameters']:
                        default_parameters[param['name']] = param.get('default', 0)
                else:
                    for param_name, param_config in pattern_config['parameters'].items():
                        default_parameters[param_name] = param_config.get('default', 0)
            
            # Create the JSON configuration
            default_json = {
                'pattern_id': pattern_config.get('id', first_pattern_id),
                'name': pattern_config.get('name', first_pattern_id),
                'description': pattern_config.get('description', f'{first_pattern_id} calibration pattern'),
                'is_planar': True,
                'parameters': default_parameters
            }
            
            return jsonify({'success': True, 'pattern_config': default_json})
        else:
            return jsonify({'success': False, 'error': 'No pattern configurations available'}), 404
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


def _session_write(view):
    """Do not allow uploads, deletion or another solve to race a running fit."""
    @wraps(view)
    def guarded(*args, **kwargs):
        data = request.get_json(silent=True) if request.is_json else request.form
        if not isinstance(data, dict):
            return jsonify(error="Expected a form or JSON object"), 400
        session_id = kwargs.get("session_id", data.get("session_id", "default"))
        if not isinstance(session_id, str) or not session_id or secure_filename(session_id) != session_id:
            return jsonify(error="Invalid session ID"), 400
        session = session_data.setdefault(session_id, {})
        lock = session.setdefault("write_lock", Lock())
        if not lock.acquire(blocking=False):
            return jsonify(error="Session busy; wait for the current operation"), 409
        try:
            return view(*args, **kwargs)
        finally:
            lock.release()
    return guarded


def _stem(name):
    return os.path.splitext(name)[0]


def _pose_matrix(data, filename):
    try:
        return end2base_from_json(data)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid pose in {filename}: {exc}") from exc


def _uploaded_files(extensions):
    files = {}
    for upload in request.files.getlist("files"):
        if not upload or not allowed_file(upload.filename, extensions):
            continue
        name = secure_filename(upload.filename)
        stem = _stem(name)
        if not stem or not allowed_file(name, extensions) or stem in files:
            raise ValueError("Each file needs a unique base name")
        if extensions == ALLOWED_POSE_EXTENSIONS:
            _pose_matrix(json.load(upload.stream), name)
            upload.stream.seek(0)
        files[stem] = (name, upload)
    if not files:
        raise ValueError("No matching files selected")
    return files


def _save_uploads(session_id, group, files):
    directory = os.path.join(get_session_folder(session_id), group)
    os.makedirs(directory, exist_ok=True)
    records = []
    for name, upload in files:
        path = os.path.join(directory, name)
        upload.save(path)
        record = dict(name=name, path=path)
        if group == "images":
            record["url"] = url_for("get_image", session_id=session_id, filename=name,
                                    version=os.stat(path).st_mtime_ns)
        records.append(record)
    return records


def _upload(group):
    session_id = request.form.get("session_id", "default")
    session = session_data[session_id]
    try:
        images = _uploaded_files(ALLOWED_EXTENSIONS) if group != "poses" else {}
        poses = _uploaded_files(ALLOWED_POSE_EXTENSIONS) if group != "images" else {}
        if group == "paired" and images.keys() != poses.keys():
            raise ValueError("Each image needs a pose JSON with the same base name")
        if any(_stem(item["name"]) in images for item in session.get("images", [])):
            raise ValueError("Remove the existing image before uploading a replacement")
        if group == "paired" and any(_stem(item["name"]) in poses for item in session.get("poses", [])):
            raise ValueError("Remove the existing pose before uploading a replacement")
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 400

    # Validate the whole batch before overwriting any existing pose files.
    session.pop("results", None)
    if images:
        records = _save_uploads(session_id, "images", images.values())
        session.setdefault("images", []).extend(records)
        session["calibration_type"] = request.form.get("calibration_type", "eye_in_hand")
    if poses:
        ordered = [poses[key] for key in images] if images else poses.values()
        records = _save_uploads(session_id, "poses", ordered)
        if group == "poses":
            session["poses"] = records
        else:
            session.setdefault("poses", []).extend(records)
    if group == "paired":
        return jsonify(message=f"Successfully uploaded {len(images)} image-pose pairs",
                       images=session["images"], poses=session["poses"])
    return jsonify(message=f"Successfully uploaded {len(records)} {group}", files=session[group])


@app.route('/api/upload_images', methods=['POST'])
@_session_write
def upload_images():
    return _upload("images")


@app.route('/api/upload_paired_files', methods=['POST'])
@_session_write
def upload_paired_files():
    return _upload("paired")


@app.route('/api/upload_poses', methods=['POST'])
@_session_write
def upload_poses():
    return _upload("poses")


@app.route('/api/remove_image', methods=['POST'])
@_session_write
def remove_image():
    """Remove exactly one uploaded image and any matching pose; never trust a client path."""
    data = request.get_json()
    session = session_data[data.get("session_id", "default")]
    name = data.get("name")
    if not any(item["name"] == name for item in session.get("images", [])):
        return jsonify(error="Image not found"), 404
    session.pop("results", None)
    for group in ("images", "poses"):
        keep = []
        for item in session.get(group, []):
            if _stem(item["name"]) == _stem(name):
                os.remove(item["path"])
            else:
                keep.append(item)
        session[group] = keep
    return jsonify(images=session["images"], poses=session["poses"])


@app.route('/api/clear_poses', methods=['POST'])
@_session_write
def clear_poses():
    session_id = request.get_json().get("session_id", "default")
    session = session_data[session_id]
    session.pop("results", None)
    folder = os.path.join(UPLOAD_FOLDER, session_id, "poses")
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    session["poses"] = []
    return jsonify(poses=[])


@app.route('/api/set_parameters', methods=['POST'])
@_session_write
def set_parameters():
    """Set calibration parameters."""
    try:
        data = request.get_json()
        session_id = data.get('session_id', 'default')
        
        session = session_data[session_id]
        session.pop("results", None)
        session.pop("parameters", None)
        # Extract parameters - modern JSON pattern format only
        parameters = {}
        
        # Pattern JSON (modern format)
        if 'pattern_json' in data:
            pattern_json = data['pattern_json']
            # Store the complete JSON pattern for use with unified pattern system
            parameters['pattern_json'] = pattern_json
            
            # Extract individual parameters for compatibility
            pattern_params = pattern_json.get('parameters', {})
            parameters['pattern_type'] = pattern_json.get('pattern_id', 'standard')
            parameters['chessboard_x'] = pattern_params.get('width', 11)
            parameters['chessboard_y'] = pattern_params.get('height', 8) 
            parameters['square_size'] = pattern_params.get('square_size', 0.02)
            
            # Add ChArUco-specific parameters if present
            if 'marker_size' in pattern_params:
                parameters['marker_size'] = pattern_params['marker_size']
            if 'dictionary_id' in pattern_params:
                parameters['dictionary_id'] = pattern_params['dictionary_id']
                
            print(f'�?Using modern JSON pattern format: {pattern_json}')
        else:
            return jsonify({'error': 'pattern_json parameter is required'}), 400
        
        parameters['distortion_model'] = data.get('distortion_model', 'standard')
        
        for key in ("camera_matrix", "image_size"):
            if key in data:
                parameters[key] = data[key]
        if "board_z" in data:
            try:
                parameters["board_z"] = ScaraEyeInHandCalibrator.validate_board_z(data["board_z"])
            except ValueError as exc:
                return jsonify(error=str(exc)), 400

        # Add eye-in-hand specific parameters
        if data.get('handeye_method'):
            parameters['handeye_method'] = data.get('handeye_method')
        if data.get('camera_matrix_source'):
            parameters['camera_matrix_source'] = data.get('camera_matrix_source')
            
        # Add manual camera parameters if provided
        if data.get('fx') is not None:
            parameters['fx'] = data.get('fx')
        if data.get('fy') is not None:
            parameters['fy'] = data.get('fy')
        if data.get('cx') is not None:
            parameters['cx'] = data.get('cx')
        if data.get('cy') is not None:
            parameters['cy'] = data.get('cy')
        if data.get('distortion_coefficients') is not None:
            parameters['distortion_coefficients'] = data.get('distortion_coefficients')
        
        # Validate required parameters
        required_params = ['chessboard_x', 'chessboard_y', 'square_size']
        for param in required_params:
            if parameters[param] is None:
                return jsonify({'error': f'Missing parameter: {param}'}), 400
        
        session["parameters"] = parameters
        return jsonify({'message': 'Parameters set successfully'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def _handeye_poses(image_paths, poses):
    """Pair selected images by stem, independent of upload or filesystem order."""
    by_name = {}
    for pose in poses:
        stem = os.path.splitext(pose["name"])[0]
        if stem in by_name:
            raise ValueError(f"Duplicate pose for {stem}")
        by_name[stem] = pose["path"]
    if len({os.path.splitext(os.path.basename(path))[0] for path in image_paths}) != len(image_paths):
        raise ValueError("Selected images must have unique base names")
    matrices = []
    for path in image_paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem not in by_name:
            raise ValueError(f"Missing pose for {stem}")
        with open(by_name[stem], encoding="utf-8") as stream:
            data = json.load(stream)
        matrices.append(_pose_matrix(data, os.path.basename(by_name[stem])))
    return matrices


def _handeye_intrinsics(parameters, image_paths, pattern, scara):
    source = parameters.get("camera_matrix_source", "intrinsic")
    if "camera_matrix" in parameters:
        matrix = parameters["camera_matrix"]
    elif source == "manual":
        fx, fy, cx, cy = (parameters[k] for k in ("fx", "fy", "cx", "cy"))
        matrix = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    elif source == "intrinsic" and not scara:
        model = IntrinsicCalibrator(image_paths=image_paths, calibration_pattern=pattern)
        if not model.calibrate(verbose=True):
            raise ValueError("Intrinsic calibration failed")
        return model.get_camera_matrix(), model.get_distortion_coefficients().flatten()
    else:
        raise ValueError("SCARA needs fixed camera intrinsics. Import calibration_data.json or enter values.")
    k = np.asarray(matrix, dtype=float)
    d = np.asarray(parameters.get("distortion_coefficients", [0] * 5), dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or d.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(d).all() or d.ndim > 2 or (d.ndim == 2 and 1 not in d.shape)):
        raise ValueError("Invalid fixed camera matrix or distortion coefficients")
    return k, d.flatten()


def _generate_report(model):
    folder = tempfile.mkdtemp(prefix="calibration-", dir=RESULTS_FOLDER)
    try:
        report = model.generate_calibration_report(folder, verbose=True)
        if not report:
            raise RuntimeError("Could not generate calibration report")
        return report
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _publish_report(session_id, session, report, results):
    """Publish only completed runs. History stays addressable until session clear."""
    folder = os.path.dirname(report["html_report"])
    report_id = os.path.basename(folder)
    results.update(
        report_id=report_id,
        report_url=url_for("calibration_report", session_id=session_id, report_id=report_id,
                           filename="calibration_report.html"),
    )
    response = jsonify(results)
    session.setdefault("reports", {})[report_id] = folder
    session["results"] = results
    return response


def _calibrate_handeye(session_id, session, mode, image_paths, indices):
    params = session["parameters"]
    scara = mode == "scara_eye_in_hand"
    poses = _handeye_poses(image_paths, session.get("poses", []))
    pattern = create_pattern_from_json(params["pattern_json"])
    k, d = _handeye_intrinsics(params, image_paths, pattern, scara)
    options = {"board_z": params.get("board_z", 0.0)} if scara else {}
    model = create_calibrator(mode, image_paths=image_paths, end2base_matrices=poses,
                              calibration_pattern=pattern, camera_matrix=k,
                              distortion_coefficients=d, **options)
    size = tuple(params.get("image_size", model.image_size))
    if any(image.shape[:2][::-1] != size for image in model.images):
        raise ValueError("Images must match the intrinsic calibration resolution")
    result = model.calibrate(verbose=True)
    if result is None:
        raise ValueError("Hand-eye calibration failed. Check pose diversity and target detection.")

    report = _generate_report(model)

    def files(category):
        return [f"{category}/{model.filename_manager.get_unique_filename(i)}.jpg"
                for i in range(len(indices))]

    rms = float(result["rms_error"])
    results = {
        "message": f"Calibration completed. RMS error: {rms:.4f} pixels",
        "success": True,
        "calibration_type": mode,
        "session_id": session_id,
        "selected_indices": indices,
        "images_used": sum(b is not None for b in model.target2cam_matrices),
        "rms_error": rms,
        "reprojection_error": rms,
        "handeye_transform": result["cam2end_matrix"].tolist(),
        "cam2end_matrix": result["cam2end_matrix"].tolist(),
        "target2base_matrix": result["target2base_matrix"].tolist(),
        "camera_matrix": k.tolist(),
        "distortion_coefficients": d.tolist(),
        "corner_detection_images": files("pattern_detection"),
        "undistorted_images": files("undistorted"),
        "reprojection_images": files("reprojection"),
    }
    if scara:
        results.update(board_z=result["board_z"], scara=result["scara"])
    return _publish_report(session_id, session, report, results)


@app.route('/api/reports/<session_id>/<report_id>/<path:filename>')
def calibration_report(session_id, report_id, filename):
    folder = session_data.get(session_id, {}).get("reports", {}).get(report_id)
    if not folder:
        return jsonify(error="Unknown calibration report"), 404
    return send_from_directory(folder, filename)


@app.route('/api/calibrate', methods=['POST'])
@_session_write
def calibrate():
    """Run calibration process."""
    import time
    start_time = time.time()
    
    try:
        session_id = request.json.get('session_id', 'default')
        
        # Initialize console
        console_outputs[session_id] = []
        
        with ConsoleCapture(session_id):
            print("=" * 60)
            print(f"🚀 STARTING CALIBRATION FOR SESSION: {session_id}")
            print(f"�?Start time: {time.strftime('%H:%M:%S')}")
            print("=" * 60)
            
            session_info = session_data[session_id]
            session_info.pop("results", None)
            
            # Debug: Print current session data structure
            print(f"�?DEBUG: Session data keys: {list(session_info.keys())}")
            print(f"�?DEBUG: Has images: {'images' in session_info}")
            print(f"�?DEBUG: Has parameters: {'parameters' in session_info}")
            if 'images' in session_info:
                print(f"�?DEBUG: Number of images: {len(session_info['images'])}")
            if 'parameters' in session_info:
                print(f"�?DEBUG: Parameters keys: {list(session_info['parameters'].keys())}")
            
            # Check required data
            if 'images' not in session_info or 'parameters' not in session_info:
                print("�?ERROR: Missing images or parameters")
                return jsonify({'error': 'Missing images or parameters'}), 400
            
            print(f"�?Session data validated - images: {len(session_info.get('images', []))}")
            
            images = session_info['images']
            parameters = session_info['parameters']
            calibration_type = request.json.get('calibration_type', session_info.get('calibration_type', 'intrinsic'))
            selected_indices = request.json.get('selected_indices', list(range(len(images))))
            
            if (not isinstance(selected_indices, list)
                    or any(type(i) is not int or not 0 <= i < len(images) for i in selected_indices)
                    or len(set(selected_indices)) != len(selected_indices)):
                return jsonify(error="Select distinct valid image indices"), 400
            print(f"📋 Calibration type: {calibration_type}")
            print(f"🖼�?Selected {len(selected_indices)} images for processing")
            
            # Extract basic parameters
            distortion_model = parameters.get('distortion_model', 'standard')
            print(f"📐 Distortion model: {distortion_model}")
            print("-" * 50)
            
            # Get image paths - only selected ones
            image_paths = [images[i]['path'] for i in selected_indices]
            
            if len(image_paths) < 3:
                print("�?ERROR: Need at least 3 selected images for calibration")
                return jsonify({'error': 'Need at least 3 selected images for calibration'}), 400
            
            print(f"📂 Processing image files:")
            for i, path in enumerate(image_paths):
                filename = os.path.basename(path)
                print(f"   {i+1}. {filename}")
            print()
            
            results = {}
            
            if calibration_type == 'intrinsic':
                print("🔧 INTRINSIC CALIBRATION SETUP")
                print("-" * 30)
                
                # Get pattern configuration
                pattern_type = parameters.get('pattern_type', 'standard')
                pattern_params = parameters.get('pattern_parameters', {})
                
                # Create calibration pattern using unified JSON system
                try:
                    # Use the JSON pattern directly (always available since set_parameters requires it)
                    pattern_json = parameters['pattern_json']
                    pattern = create_pattern_from_json(pattern_json)
                    print(f"�?Created pattern from JSON: {pattern_json['pattern_id']}")
                    
                    # Log pattern information
                    pattern_info = pattern.get_info()
                    print(f"📋 Pattern: {pattern.name}")
                    print(f"   Info: {pattern_info}")
                    
                except Exception as e:
                    print(f"�?Error creating calibration pattern: {str(e)}")
                    return jsonify({'error': f'Error creating calibration pattern: {str(e)}'}), 400
                
                print()
                
                # Create new calibrator instance for this session
                calibrator = IntrinsicCalibrator(
                    image_paths=image_paths,
                    calibration_pattern=pattern
                )
                
                print("🎯 PATTERN DETECTION PHASE")
                print("-" * 30)
                
                # Run pattern detection
                detection_success = calibrator.detect_pattern_points(verbose=True)
                    
                if not detection_success:
                    print("�?Pattern detection failed. Check your images and parameters.")
                    return jsonify({'error': 'Pattern detection failed. Check your images and parameters.'}), 400
                
                print()
                print("🧮 CAMERA CALIBRATION PHASE")
                print("-" * 30)
                print("Running OpenCV calibrateCamera...")
                print()
                
                # Calculate calibration flags based on distortion model
                calibration_flags = 0
                if distortion_model == 'rational':
                    calibration_flags = cv2.CALIB_RATIONAL_MODEL
                elif distortion_model == 'thin_prism':
                    calibration_flags = cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_THIN_PRISM_MODEL
                elif distortion_model == 'tilted':
                    calibration_flags = cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_THIN_PRISM_MODEL | cv2.CALIB_TILTED_MODEL
                # 'standard' uses default flags (0)
                
                # Run calibration
                success = calibrator.calibrate(
                    flags=calibration_flags,
                    verbose=True
                )
                
                if success:
                    # Get calibration results 
                    rms_error = calibrator.get_rms_error()
                    
                    # Log RMS error but continue with calibration
                    if rms_error > 10.0:
                        print(f"⚠️ Warning - High RMS error: {rms_error:.4f} pixels (recommended threshold: 0.5)")
                    else:
                        print(f"✅ Calibration successful - RMS error: {rms_error:.4f} pixels")
                    print()
                    print("� GENERATING CALIBRATION REPORT")
                    print("-" * 30)
                    
                    # Get results
                    camera_matrix = calibrator.get_camera_matrix()
                    dist_coeffs = calibrator.get_distortion_coefficients()
                    
                    report_result = _generate_report(calibrator)
                    mapping = calibrator.filename_manager.get_mapping_dict()
                    corner_images = [None] * len(images)
                    undistorted_images = [None] * len(images)
                    for category, endpoint, entries in (
                        ("pattern_detection", "get_corner_image", corner_images),
                        ("undistorted", "get_undistorted_image", undistorted_images),
                    ):
                        directory = report_result["image_dirs"][category]
                        for filename in os.listdir(directory):
                            stem = _stem(filename)
                            if stem not in mapping:
                                continue
                            index = selected_indices[mapping[stem]]
                            entries[index] = dict(
                                name=filename, path=os.path.join(directory, filename),
                                url=url_for(endpoint, session_id=session_id, filename=filename,
                                            report_id=os.path.basename(os.path.dirname(directory))),
                                index=index, original_name=stem,
                            )

                    # Create results dictionary with aligned data
                    successful_detections = sum(1 for pts in calibrator.image_points if pts is not None)
                    
                    results = {
                        'success': True,
                        'calibration_type': 'intrinsic',
                        'total_images': len(image_paths),
                        'images_used': successful_detections,
                        'corner_images': corner_images,
                        'undistorted_images': undistorted_images,
                        'per_image_errors': calibrator.per_image_errors,  # Aligned array with None for failed detections
                        'camera_matrix': camera_matrix.tolist(),
                        'distortion_coefficients': dist_coeffs.tolist(),
                        'distortion_model': distortion_model,
                        'rms_error': float(rms_error),
                        'message': f'Intrinsic calibration completed successfully using {successful_detections} out of {len(image_paths)} images'
                    }
                    
                    # Calculate and display total time
                    total_time = time.time() - start_time
                    print(f"⏱️  Total calibration time: {total_time:.2f} seconds")
                    print()
                    print("🎉 CALIBRATION COMPLETED SUCCESSFULLY!")
                    print("=" * 60)
                    
                    return _publish_report(session_id, session_info, report_result, results)
                else:
                    # Calibration completely failed
                    total_time = time.time() - start_time
                    print("❌ CALIBRATION FAILED")
                    print("-" * 20)
                    print("Possible causes:")
                    print("• Insufficient pattern detections")
                    print("• Poor image quality")
                    print("• Incorrect pattern parameters")
                    print("• Images too similar (lack of variety)")
                    print(f"⏱️  Time elapsed: {total_time:.2f} seconds")
                    print("=" * 60)
                    return jsonify({
                        'success': False,
                        'error': 'Calibration failed - could not compute camera parameters'
                    }), 400
            
            elif calibration_type in ("eye_in_hand", "scara_eye_in_hand"):
                try:
                    return _calibrate_handeye(session_id, session_info, calibration_type,
                                              image_paths, selected_indices)
                except (KeyError, TypeError, ValueError, cv2.error) as exc:
                    print(f"Hand-eye calibration rejected: {exc}")
                    return jsonify(error=str(exc)), 400
            return jsonify(error="Unsupported calibration type"), 400

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/get_results/<session_id>')
def get_results(session_id):
    """Get calibration results and visualization images."""
    try:
        if session_id not in session_data:
            return jsonify({'error': 'Session not found'}), 404
        
        session_info = session_data[session_id]
        
        if 'results' not in session_info:
            return jsonify({'error': 'No calibration results found'}), 404
        
        results = session_info['results'].copy()
        
        folder = _results_folder(session_id)
        if not folder or results["report_id"] != session_info.get("results", {}).get("report_id"):
            return jsonify(error="Calibration changed; refresh the results"), 409
        if results["calibration_type"] == "intrinsic":
            return jsonify(results)
        visualization_images = []
        for key, kind, title in (
            ("corner_detection_images", "corner_detection", "Corner Detection"),
            ("undistorted_images", "undistorted_axes", "Undistorted Axes"),
            ("reprojection_images", "reprojection", "Reprojection"),
        ):
            for index, path in zip(results["selected_indices"], results[key]):
                data = image_to_base64(os.path.join(folder, path))
                if data:
                    visualization_images.append(dict(
                        name=f"{title} - {os.path.basename(path)}", data=data, type=kind, index=index
                    ))

        results['visualization_images'] = visualization_images
        print(f"�?Added {len(visualization_images)} visualization images to results")
        
        # Debug: Print details about the images we're returning
        if len(visualization_images) > 0:
            print("📊 Visualization Images Debug:")
            for i, img in enumerate(visualization_images):
                data_size = len(img['data']) if img['data'] else 0
                print(f"   {i+1}. {img['name']} (type: {img['type']}, data: {data_size} chars)")
        
        # Add original images for comparison
        if 'images' in session_info:
            original_images = []
            for img_info in session_info['images']:
                img_base64 = image_to_base64(img_info['path'])
                if img_base64:
                    original_images.append({
                        'name': img_info['name'],
                        'data': img_base64
                    })
            results['original_images'] = original_images
        
        return jsonify(results)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def _results_folder(session_id):
    session = session_data.get(session_id, {})
    current = session.get("results", {}).get("report_id")
    if not current or request.args.get("report_id", current) != current:
        return None
    return session["reports"][current]


@app.route('/api/export_results/<session_id>')
def export_results(session_id):
    """Export calibration results as a ZIP file."""
    try:
        if session_id not in session_data:
            return jsonify({'error': 'Session not found'}), 404
        
        results_folder = _results_folder(session_id)
        if not results_folder or not os.path.isdir(results_folder):
            return jsonify({'error': 'No results found for this session'}), 404
        
        # Create temporary ZIP file
        temp_zip = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
        with zipfile.ZipFile(temp_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(results_folder):
                for file in files:
                    file_path = os.path.join(root, file)
                    archive_path = os.path.relpath(file_path, results_folder)
                    zipf.write(file_path, archive_path)
        
        temp_zip.seek(0)
        return send_file(temp_zip, as_attachment=True,
                        download_name=f'calibration_results_{session_id}.zip',
                        mimetype='application/zip')
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/image/<session_id>/<filename>')
def get_image(session_id, filename):
    """Serve uploaded images."""
    try:
        session_folder = get_session_folder(session_id)
        image_path = os.path.join(session_folder, 'images', filename)
        
        if not os.path.exists(image_path):
            return jsonify({'error': 'Image not found'}), 404
        
        return send_file(image_path)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/corner_image/<session_id>/<filename>')
def get_corner_image(session_id, filename):
    """Serve corner detection visualization images."""
    try:
        results_folder = _results_folder(session_id)
        if not results_folder:
            return jsonify(error='No current report'), 404
        # Try all naming schemes for backward compatibility
        paths_to_try = [
            os.path.join(results_folder, 'corner_visualizations', filename),
            os.path.join(results_folder, 'corner_detection', filename),
            os.path.join(results_folder, 'pattern_detection', filename)  # New naming from generate_calibration_report
        ]
        
        for image_path in paths_to_try:
            if os.path.exists(image_path):
                return send_file(image_path)
        
        return jsonify({'error': 'Corner image not found'}), 404
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/undistorted_image/<session_id>/<filename>')
def get_undistorted_image(session_id, filename):
    """Serve undistorted images."""
    try:
        results_folder = _results_folder(session_id)
        if not results_folder:
            return jsonify(error='No current report'), 404
        # Try both naming schemes for backward compatibility
        paths_to_try = [
            os.path.join(results_folder, 'undistorted_images', filename),
            os.path.join(results_folder, 'undistorted', filename)
        ]
        
        for image_path in paths_to_try:
            if os.path.exists(image_path):
                return send_file(image_path)
        
        return jsonify({'error': 'Undistorted image not found'}), 404
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/original_image/<session_id>/<filename>')
def get_original_image(session_id, filename):
    """Serve original images from the original directory."""
    try:
        results_folder = _results_folder(session_id)
        if not results_folder:
            return jsonify(error='No current report'), 404
        image_path = os.path.join(results_folder, 'original_images', filename)
        
        if not os.path.exists(image_path):
            return jsonify({'error': 'Original image not found'}), 404
        
        return send_file(image_path)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/visualization_image/<session_id>/<filename>')
def get_visualization_image(session_id, filename):
    """Serve visualization/reprojection images."""
    try:
        results_folder = _results_folder(session_id)
        if not results_folder:
            return jsonify(error='No current report'), 404
        image_path = os.path.join(results_folder, 'reprojection', filename)
        
        if not os.path.exists(image_path):
            return jsonify({'error': 'Visualization image not found'}), 404
        
        return send_file(image_path)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/pattern_image', methods=['GET', 'POST'])
def get_pattern_image():
    """Generate and serve calibration pattern images."""
    try:
        # Get pattern JSON from different sources based on request method
        if request.method == 'POST':
            if request.is_json:
                # Direct JSON body (from JavaScript)
                pattern_json = request.get_json()
            else:
                # Form data
                pattern_json_str = request.form.get('pattern_json')
                if not pattern_json_str:
                    return jsonify({'error': 'pattern_json parameter is required'}), 400
                try:
                    pattern_json = json.loads(pattern_json_str)
                except json.JSONDecodeError:
                    return jsonify({'error': 'Invalid JSON format for pattern_json parameter'}), 400
        else:
            # GET request with query string
            pattern_json_str = request.args.get('pattern_json')
            if not pattern_json_str:
                return jsonify({'error': 'pattern_json parameter is required'}), 400
            try:
                pattern_json = json.loads(pattern_json_str)
            except json.JSONDecodeError:
                return jsonify({'error': 'Invalid JSON format for pattern_json parameter'}), 400
        
        if not pattern_json:
            return jsonify({'error': 'pattern_json parameter is required'}), 400
        
        # Pattern generation parameters
        pixel_per_square = int(request.args.get('pixel_per_square', 100))
        border_pixels = int(request.args.get('border_pixels', 0))
        
        print(f"API: Pattern generation parameters:")
        print(f"  - pixel_per_square: {pixel_per_square}")
        print(f"  - border_pixels: {border_pixels}")
        print(f"API: Creating pattern from JSON: {pattern_json}")
        
        # Create pattern instance using unified JSON system
        try:
            pattern = create_pattern_from_json(pattern_json)
            print(f"�?Created pattern: {pattern.name}")
        except Exception as e:
            return jsonify({'error': f'Failed to create pattern: {str(e)}'}), 400
        
        # Generate pattern image using simplified parameters
        pattern_image = pattern.generate_pattern_image(
            pixel_per_square=pixel_per_square,
            border_pixels=border_pixels
        )
        
        # Convert to bytes for HTTP response
        _, buffer = cv2.imencode('.png', pattern_image)
        
        # Create temporary file to serve
        temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
        temp_file.write(buffer.tobytes())
        temp_file.close()
        
        def remove_file(response):
            try:
                os.unlink(temp_file.name)
            except:
                pass
            return response
        
        response = send_file(temp_file.name, mimetype='image/png')
        response.call_on_close(remove_file)
        return response
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/clear_session/<session_id>', methods=['POST'])
@_session_write
def clear_session(session_id):
    """Clear session data and files."""
    try:
        session = session_data.pop(session_id, {})
        for folder in session.get("reports", {}).values():
            shutil.rmtree(folder, ignore_errors=True)
        console_outputs.pop(session_id, None)
        session_folder = os.path.join(UPLOAD_FOLDER, session_id)
        if os.path.isdir(session_folder):
            shutil.rmtree(session_folder)

        return jsonify({'message': 'Session cleared successfully'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
