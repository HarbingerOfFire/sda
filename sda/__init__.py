"""SDA: independent candidate detection and raw-image stellar PSF photometry."""
from .api import (DetectionConfig, PhotometricCalibration, Star, Proposal,
                  FitAttempt, DetectionResult, detect_stars, detect_fits)

__all__ = ["DetectionConfig","PhotometricCalibration","Star","Proposal",
           "FitAttempt","DetectionResult","detect_stars","detect_fits"]
__version__ = "0.1.0"
