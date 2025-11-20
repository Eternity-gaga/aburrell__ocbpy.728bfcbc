#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ----------------------------------------------------------------------------
"""Scale data affected by magnetic field direction or electric field.

References
----------
.. [1] Chisham, G. (2017), A new methodology for the development of
   high-latitude ionospheric climatologies and empirical models, Journal of
   Geophysical Research: Space Physics, 122, doi:10.1002/2016JA023235.

"""

import aacgmv2
import numpy as np

import ocbpy
from ocbpy import ocb_time
from ocbpy import vectors


class VectorData(object):
    """Object containing a vector data.

    Parameters
    ----------
    dat_ind : int or array-like
        Data index (zero offset) for the input
    ocb_ind : int or array-like
        OCBoundary or DualBoundary record index matched to this data index
        (zero offset)
    lat : float or array-like
        Vector latitude (degrees)
    lt : float or array-like
        Vector LT (hours)
    height : float or array-like
        Geocentric height above sea level (km) at which magnetic coordinates
        will be calculated if conversion is needed (default=350.0)
    loc_coord : str
        Name of the coordinate system for `lat` and `lt`; one of 'magnetic',
        'geocentric', or 'geodetic' (default='magnetic')
    ocb_lat : float or array-like
        Vector OCB latitude (degrees) (default=np.nan)
    ocb_mlt : float or array-like
        Vector OCB MLT (hours) (default=np.nan)
    vect_n : float or array-like
        Vector North-pointing component (positive towards North) (default=0.0)
    vect_e : float or array-like
        Vector East-pointing component (completes right-handed coordinate system
        (default = 0.0)
    vect_z : float or array-like
        Vector vertical-pointing component (positive down) (default=0.0)
    vect_mag : float or array-like
        Vector magnitude (default=np.nan)
    vect_coord : str
        Name of the coordinate system for `vect_n` and `vect_e`; one of
        'magnetic', 'geocentric', or 'geodetic' (default='magnetic')
    dat_name : str
        Data name (default=None)
    dat_units : str
        Data units (default=None)
    scale_func : function
        Function for scaling AACGM magnitude with arguements: [measurement
        value, mesurement AACGM latitude (degrees), mesurement OCB latitude
        (degrees)] (default=None)

    Attributes
    ----------
    vshape : array-like
        Shape of output data
    unscaled_r : float or array-like
        Radius of polar cap in degrees
    scaled_r : float or array-like
        Radius of normalised OCB polar cap in degrees
    ocb_n : float or array-like
        OCB north component of data vector (default=np.nan)
    ocb_e : float or array-like
        OCB east component of data vector (default=np.nan)
    ocb_z : float or array-like
        OCB vertical component of data vector (default=np.nan)
    ocb_mag : float or array-like
        OCB magnitude of data vector (default=np.nan)
    ocb_quad : int or array-like
        AACGM quadrant of OCB pole (default=0)
    vec_quad : int or array-like
        AACGM quadrant of Vector (default=0)
    pole_angle : float or array-like
        Angle at vector location appended by AACGM and OCB poles in degrees
        (default=np.nan)
    ocb_aacgm_lat : float or array-like
        AACGM latitude of OCB pole in degrees (default=np.nan)
    ocb_aacgm_mlt : float or array-like
        AACGM MLT of OCB pole in hours (default=np.nan)

    Notes
    -----
    May only handle one data type, so scale_func cannot be an array

    """

    def __init__(self, dat_ind, ocb_ind, lat, lt, height=350.0, loc_coord=
        'magnetic', ocb_lat=np.nan, ocb_mlt=np.nan, r_corr=np.nan, vect_n=
        0.0, vect_e=0.0, vect_z=0.0, vect_mag=np.nan, vect_coord='magnetic',
        dat_name=None, dat_units=None, scale_func=None):
        """Initialize the VectorData object with provided parameters."""
        # Store input parameters as attributes
        self.dat_ind = dat_ind
        self.ocb_ind = ocb_ind
        self.lat = lat
        self.lt = lt
        self.height = height
        self.loc_coord = loc_coord
        self.ocb_lat = ocb_lat
        self.ocb_mlt = ocb_mlt
        self.r_corr = r_corr
        self.vect_n = vect_n
        self.vect_e = vect_e
        self.vect_z = vect_z
        self.vect_mag = vect_mag
        self.vect_coord = vect_coord
        self.dat_name = dat_name
        self.dat_units = dat_units
        self.scale_func = scale_func

        # Initialize additional attributes
        self.vshape = None
        self.unscaled_r = np.nan
        self.scaled_r = np.nan
        self.ocb_n = np.nan
        self.ocb_e = np.nan
        self.ocb_z = np.nan
        self.ocb_mag = np.nan
        self.ocb_quad = 0
        self.vec_quad = 0
        self.pole_angle = np.nan
        self.ocb_aacgm_lat = np.nan
        self.ocb_aacgm_mlt = np.nan

        # Test coordinate systems and update shapes
        self._test_coords()
        self._test_update_vector_shape()
        self._test_update_bound_shape()

    # ... rest of the class methods remain unchanged ...


def normal_evar(evar, unscaled_r, scaled_r):
    """Normalise a variable proportional to the electric field.

    Parameters
    ----------
    evar : float or array
        Variable related to electric field (e.g. velocity)
    unscaled_r : float or array
        Radius of polar cap in degrees
    scaled_r : float or array
        Radius of normalised OCB polar cap in degrees

    Returns
    -------
    nvar : float or array
        Normalised variable

    Notes
    -----
    Assumes that the cross polar cap potential is fixed across the polar cap
    regardless of the radius of the Open Closed field line Boundary.  This is
    commonly assumed when looking at statistical patterns that control the IMF
    (which accounts for dayside reconnection) and assume that the nightside
    reconnection influence is averaged out over the averaged period [1]_.

    """

    nvar = evar * unscaled_r / scaled_r

    return nvar


def normal_curl_evar(curl_evar, unscaled_r, scaled_r):
    """Normalise a variable proportional to the curl of the electric field.

    Parameters
    ----------
    curl_evar : float or array
        Variable related to electric field (e.g. vorticity)
    unscaled_r : float or array
        Radius of polar cap in degrees
    scaled_r : float or array
        Radius of normalised OCB polar cap in degrees

    Returns
    -------
    nvar : float or array
        Normalised variable

    Notes
    -----
    Assumes that the cross polar cap potential is fixed across the polar cap
    regardless of the radius of the Open Closed field line Boundary.  This is
    commonly assumed when looking at statistical patterns that control the IMF
    (which accounts for dayside reconnection) and assume that the nightside
    reconnection influence is averaged out over the averaged period [1]_.

    """

    nvar = curl_evar * (unscaled_r / scaled_r)**2

    return nvar


def hav(alpha):
    """Calculate the haversine.

    Parameters
    ----------
    alpha : float or array-like
        Angle in radians

    Returns
    -------
    hav_alpha : float or array-like
        Haversine of alpha, equal to the square of the sine of half-alpha

    """
    alpha = np.asarray(alpha)
    hav_alpha = np.sin(alpha * 0.5)**2

    return hav_alpha


def archav(hav):
    """Calculate the inverse haversine.

    Parameters
    ----------
    hav : float or array-like
        Haversine of an angle

    Returns
    -------
    alpha : float or array-like
        Angle in radians

    Notes
    -----
    The input must be positive.  However, any number with a magnitude below
    10-16 will be rounded to zero.  More negative numbers will return NaN.

    """

    # Cast the output as array-like
    hav = np.asarray(hav)

    # Initialize the output to NaN, so that values of NaN or negative
    # numbers will return NaN
    alpha = np.full(shape=hav.shape, fill_value=np.nan)

    # If the number is positive, calculate the angle
    norm_mask = (np.greater_equal(hav, 1.0e-16, where=~np.isnan(hav))
                 & ~np.isnan(hav))
    if np.any(norm_mask):
        if hav.shape == ():
            alpha = 2.0 * np.arcsin(np.sqrt(hav))
        else:
            alpha[norm_mask] = 2.0 * np.arcsin(np.sqrt(hav[norm_mask]))

    #  The number is small enough that machine precision may have changed
    # the sign, but it's a single-precission zero
    small_mask = (np.less(abs(hav), 1.0e-16, where=~np.isnan(hav))
                  & ~np.isnan(hav))
    if np.any(small_mask):
        if hav.shape == ():
            alpha = 0.0
        else:
            alpha[small_mask] = 0.0

    return alpha
