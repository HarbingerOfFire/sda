"""Compatibility alias for the installed SDA implementation."""
import sys
from sda import kernel as _implementation
sys.modules[__name__] = _implementation
