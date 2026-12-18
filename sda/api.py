"""Public, offline star-detection API for two-dimensional astronomical images."""
from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Optional

import numpy as np

from ._coordinates import points
from ._pipeline import run_pipeline
from ._raw import render
from .photometry import require_integrated_counts, exposure_seconds as header_exposure


def _number(value, name, *, minimum=None, strict=False):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and (value<=minimum if strict else value<minimum):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {minimum}")


def _integer(value,name,minimum):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Integral) or value<minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class DetectionConfig:
    """Validated defaults from PR11; background sigma is in integrated counts.

    Only minimum_snr defaults to the proposed final quality cut (3). None
    exposes all numerically accepted raw fits. With background_sigma=None,
    sigma is estimated from the unmasked background residual via MAD;
    reproducibility of the reference experiment requires its measured sigma.
    """
    gabor_orientations: int = 18
    gabor_threshold: float = .5
    fft_threshold: float = 3.
    psf_fwhm: float = 3.
    psf_beta: float = 3.
    psf_size: int = 15
    match_radius: float = 2.
    matching_method: str = "kdtree"
    edge_margin: int = 0
    fit_max_nfev: int = 500
    aperture_radius_pixels: float = 4.
    minimum_snr: Optional[float] = 3.
    background_sigma: Optional[float] = None
    saturation_level: Optional[float] = None

    def __post_init__(self):
        for name,minimum in (("gabor_orientations",1),("psf_size",3),
                             ("edge_margin",0),("fit_max_nfev",1)):
            _integer(getattr(self,name),name,minimum)
        if self.psf_size%2==0:
            raise ValueError("psf_size must be odd")
        if self.matching_method not in ("kdtree","brute-force"):
            raise ValueError("matching_method must be kdtree or brute-force")
        for name in ("gabor_threshold","fft_threshold","match_radius"):
            _number(getattr(self,name),name,minimum=0)
        for name in ("psf_fwhm","psf_beta","aperture_radius_pixels"):
            _number(getattr(self,name),name,minimum=0,strict=True)
        for name in ("minimum_snr","background_sigma","saturation_level"):
            if getattr(self,name) is not None:
                _number(getattr(self,name),name,minimum=0,strict=True)


@dataclass(frozen=True)
class PhotometricCalibration:
    """Aperture-based V zero point for integrated counts divided by exposure.

    Supply a measured zero point and its random error, with the same aperture
    radius as DetectionConfig. Systematic calibration errors are not modeled.
    """
    exposure_seconds: float
    zero_point: float
    zero_point_random_error_mag: float
    aperture_radius_pixels: float = 4.

    def __post_init__(self):
        _number(self.exposure_seconds,"exposure_seconds",minimum=0,strict=True)
        _number(self.zero_point,"zero_point")
        _number(self.zero_point_random_error_mag,"zero_point_random_error_mag",minimum=0)
        _number(self.aperture_radius_pixels,"aperture_radius_pixels",minimum=0,strict=True)


@dataclass(frozen=True)
class Star:
    """One numerically accepted raw-image model; positions are zero-based x,y."""
    candidate_index: int
    amplitude: float
    fwhm_px: float
    x: float
    y: float
    local_offset: float
    beta: float
    method: str
    gabor_supported: bool
    shift_from_seed_px: float
    total_model_flux_counts: float
    aperture_complete: bool
    aperture_flux_counts: Optional[float]
    aperture_flux_error_conditional: Optional[float]
    aperture_flux_counts_per_second: Optional[float]
    v_model: Optional[float]
    v_error_conditional: Optional[float]
    aperture_flux_5x_counts: Optional[float]
    conditional_snr: Optional[float]
    quality_flag: str
    pass_snr3: bool
    pass_snr5: bool
    pass_snr10: bool


@dataclass(frozen=True)
class Proposal:
    candidate_index: int
    x: float
    y: float
    position_origin: str
    displacement_px: float


@dataclass(frozen=True)
class FitAttempt:
    candidate_index: int
    proposal_x: float
    proposal_y: float
    seed_x: float
    seed_y: float
    gabor_supported: bool
    nearest_proposal_px: Optional[float]
    status: str
    method: str
    n_pixels: int
    attempts: int
    nfev: int
    bound_width: bool
    local_resid_rms: Optional[float]
    covariance_available: bool


@dataclass(frozen=True)
class DetectionResult:
    """Catalog and reproducible run configuration, independent of the input file.

    stars is the selected quality catalog; models contains all numerically
    accepted raw fits. Attempts contain rejected fits too. No array is written
    to disk by detection. Background/candidate arrays are read-only snapshots.
    """
    config: DetectionConfig
    calibration: Optional[PhotometricCalibration]
    exposure_seconds: Optional[float]
    background_sigma: Optional[float]
    background_sigma_source: str
    image_shape: tuple[int,int]
    gabor_candidates: np.ndarray
    fft_candidates: np.ndarray
    proposals: tuple[Proposal,...]
    fit_attempts: tuple[FitAttempt,...]
    models: tuple[Star,...]
    stars: tuple[Star,...]
    background: np.ndarray

    def __len__(self):
        return len(self.stars)

    @property
    def positions(self):
        """Selected zero-based (x,y) positions, shape (N,2), even for N=0."""
        return np.array([(s.x,s.y) for s in self.stars],dtype=float).reshape(-1,2)

    def to_rows(self, *, include_all=False):
        """List of independent plain dictionaries suitable for CSV/DataFrame."""
        return [asdict(s) for s in (self.models if include_all else self.stars)]

    def reconstruct(self, *, include_background=True, include_all=False):
        """New image of summed stellar PSFs, optionally adding sky once.

        Uses accepted fits; by default only quality-selected stars. Local
        fitted offsets are not summed. Finite stamp/edge clipping is retained.
        """
        stellar=render(self.image_shape,self.to_rows(include_all=include_all))
        return stellar+self.background if include_background else stellar


def _readonly(a):
    a.setflags(write=False)
    return a


def detect_stars(image, *, config=None, calibration=None, exposure_seconds=None):
    """Detect stars in a finite 2D array of integrated image counts.

    No FITS file, Gaia, network, display, or output path is required.
    Returns DetectionResult with a default conditional SNR>=3 catalog.
    Without calibration, flux and conditional flux uncertainty are measured
    but v_model/v_error_conditional are None. An optional exposure alone
    enables counts/second. All positions are zero-based (x,column; y,row).
    """
    config=DetectionConfig() if config is None else config
    if not isinstance(config,DetectionConfig):
        raise TypeError("config must be a DetectionConfig")
    if calibration is not None and not isinstance(calibration,PhotometricCalibration):
        raise TypeError("calibration must be a PhotometricCalibration")
    a=np.asarray(image)
    if a.ndim!=2 or min(a.shape,default=0)<config.psf_size or not np.issubdtype(a.dtype,np.number) or np.iscomplexobj(a):
        raise ValueError("image must be a real numeric 2D array at least psf_size pixels in both dimensions")
    a=np.asarray(a,dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("image must contain only finite pixels; masked/nonfinite image support is not implemented")
    if 2*config.edge_margin>=min(a.shape):
        raise ValueError("edge_margin excludes the entire image")
    if exposure_seconds is not None:
        _number(exposure_seconds,"exposure_seconds",minimum=0,strict=True)
    if calibration is not None:
        if not np.isclose(calibration.aperture_radius_pixels,config.aperture_radius_pixels,rtol=0,atol=1e-9):
            raise ValueError("calibration aperture radius differs from detector aperture")
        if exposure_seconds is not None and not np.isclose(exposure_seconds,calibration.exposure_seconds,rtol=0,atol=1e-9):
            raise ValueError("exposure differs from calibration")
        exposure_seconds=calibration.exposure_seconds
    stages,attempts,bg,_,_,sigma=run_pipeline(a,asdict(config),config.edge_margin,
        config.aperture_radius_pixels,sigma=config.background_sigma,saturation=config.saturation_level,
        exptime=exposure_seconds,zp=None if calibration is None else calibration.zero_point,
        zp_error=None if calibration is None else calibration.zero_point_random_error_mag)
    models=tuple(Star(**r) for r in stages["raw"])
    stars=models if config.minimum_snr is None else tuple(
        s for s in models if s.conditional_snr is not None and s.conditional_snr>=config.minimum_snr
        and s.quality_flag not in ("incomplete_aperture","uncertainty_unavailable"))
    return DetectionResult(config,calibration,exposure_seconds,sigma,
        "explicit" if config.background_sigma is not None else ("unavailable" if sigma is None else "background_mad"),
        tuple(a.shape),_readonly(points(stages["gabor"])),_readonly(points(stages["fft"])),
        tuple(Proposal(**r) for r in stages["gate1"]),tuple(FitAttempt(**r) for r in attempts),
        models,stars,_readonly(bg))


def detect_fits(path, *, hdu=None, config=None, calibration=None, exposure_seconds=None):
    """Read a FITS image (requires pmd-sda[fits]) and call detect_stars.

    Default to the first 2D image HDU. A known header saturation level is
    used unless config supplies its own. Header exposure is optional;
    explicit exposure is permitted, and calibration/exposure consistency
    is checked. Rate-valued BUNIT is rejected.
    """
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise ImportError("FITS input requires the optional dependency: pip install 'pmd-sda[fits]'") from exc
    with fits.open(Path(path),memmap=False) as hdul:
        if hdu is None:
            selected=next((x for x in hdul if getattr(x,"data",None) is not None and x.data.ndim==2),None)
            if selected is None:
                raise ValueError("FITS contains no two-dimensional image HDU")
        else:
            selected=hdul[hdu]
            if getattr(selected,"data",None) is None or selected.data.ndim!=2:
                raise ValueError("selected HDU is not a two-dimensional image")
        image=np.array(selected.data,copy=True)
        header=selected.header.copy()
    require_integrated_counts(header)
    config=DetectionConfig() if config is None else config
    if not isinstance(config,DetectionConfig):
        raise TypeError("config must be a DetectionConfig")
    if config.saturation_level is None:
        for key in ("SATURATE","SATLEVEL","SATURATION"):
            try:
                level=float(header[key])
                if np.isfinite(level) and level>0:
                    config=replace(config,saturation_level=level);break
            except (KeyError,TypeError,ValueError):
                pass
    if exposure_seconds is None:
        try:
            exposure_seconds,_=header_exposure(header)
        except ValueError:
            pass
    return detect_stars(image,config=config,calibration=calibration,exposure_seconds=exposure_seconds)
