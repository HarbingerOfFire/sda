"""SDA: independent candidate detection and raw-image stellar PSF photometry."""
from .api import (DetectionConfig, PhotometricCalibration, Star, Proposal,
                  FitAttempt, DetectionResult, detect_stars, detect_fits)

__all__ = ["DetectionConfig","PhotometricCalibration","Star","Proposal",
           "FitAttempt","DetectionResult","detect_stars","detect_fits"]
# Calendar release tag is intentionally distinct from the PEP 440 distribution version.
__version__ = "2026.12.18"
__release_tag__ = "2026.12.18.stable"
