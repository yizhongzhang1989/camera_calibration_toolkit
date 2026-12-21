"""
Modular Calibration Pattern System
=================================

This package provides a modular, auto-discoverable calibration pattern system
for the Camera Calibration Toolkit.

Key Features:
- Automatic pattern discovery and registration
- Modular pattern definitions (one file per pattern)
- Dynamic UI generation from pattern schemas
- Backward compatibility with existing APIs

Usage:
    from core.calibration_patterns import get_pattern_manager
    
    manager = get_pattern_manager()
    configurations = manager.get_pattern_configurations()
    pattern = manager.create_pattern('standard_chessboard', width=11, height=8, square_size=0.025)
"""

from typing import Dict, Any

# Import base classes
from .base import CalibrationPattern
from .manager import CalibrationPatternManager, get_pattern_manager

# Import concrete pattern classes for backward compatibility
from .standard_chessboard import StandardChessboard
from .charuco_board import CharucoBoard
from .grid_board import GridBoard
from .halcon_board import HalconBoard

def get_pattern_type_configurations():
    """Get pattern type configurations for the web API (backward compatibility).
    
    Note: This is a legacy function. New code should use:
    manager = get_pattern_manager()
    configurations = manager.get_pattern_configurations()
    """
    manager = get_pattern_manager()
    return manager.get_pattern_configurations()

def create_pattern_from_json(json_data):
    """Create pattern from JSON data (backward compatibility)."""
    manager = get_pattern_manager()
    return manager.from_json(json_data)

def save_pattern_to_json(pattern) -> Dict[str, Any]:
    """Save pattern to JSON format (convenience function)."""
    return pattern.to_json()

def load_pattern_from_json(json_data: Dict[str, Any]):
    """Load pattern from JSON format (convenience function).""" 
    manager = get_pattern_manager()
    return manager.from_json(json_data)

# Export key classes and functions
__all__ = [
    'CalibrationPattern',
    'StandardChessboard',
    'CharucoBoard',
    'GridBoard',
    'HalconBoard',
    'CalibrationPatternManager', 
    'get_pattern_manager',
    'get_pattern_type_configurations',
    'create_pattern_from_json',
    'save_pattern_to_json',
    'load_pattern_from_json',
]
