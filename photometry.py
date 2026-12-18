"""Compatibility alias for the installed SDA implementation."""
import sys
from sda import photometry as _implementation
sys.modules[__name__] = _implementation
