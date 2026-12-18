"""Compatibility alias for the installed SDA implementation."""
import sys
from sda import detection_pipeline as _implementation
sys.modules[__name__] = _implementation
