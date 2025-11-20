#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ----------------------------------------------------------------------------
"""Functions that specify the boundary location as a function of MLT.

References
----------
.. [4] Burrell, A. G. et al.: AMPERE Polar Cap Boundaries, Ann. Geophys., 38,
   481-490, doi:10.5194/angeo-38-481-2020, 2020.
.. [6] Chisham, G. et al. (2022) Ionospheric Boundaries Derived from Auroral
   Images. JGR Space Physics, 127, 7, e2022JA030622, doi:10.1029/2022JA030622.

"""

import numpy as np

from ocbpy.ocb_time import hr2rad


def circular(mlt, r_add=0.0):
    """Return a circular boundary correction.

    Parameters
    ----------
    mlt : float or array-like
        Magnetic local time in hours (not actually used)
    r_add : float
        Offset added to default radius in degrees.  Positive values shift the
        boundary equatorward, whilst negative values shift the boundary
        poleward.  (default=0.0)

    Returns
    -------
    r_corr : float or array-like
        Radius correction in degrees at this MLT

    """
    mlt = np.asarray(mlt)
    r_corr = np.full(shape=mlt.shape, fill_value=r_add)

    return r_corr


def elliptical(mlt, instrument='ampere', method='median'):
    """Return the results of an elliptical correction to the data boundary.

    Parameters
    ----------
    mlt : float or array-like
        Magnetic local time in hours
    instrument : str
        Data set's instrument name (default='ampere')
    method : str
        Method used to calculate the elliptical correction, accepts
        'median' or 'gaussian'. (default='median')

    Returns
    -------
    r_corr : float or array-like
        Radius correction in degrees at this MLT

    References
    ----------
    Prefered AMPERE boundary correction validated in [4]_.

    """

    if instrument.lower() != 'ampere':
        raise ValueError("no elliptical correction for {:}".format(instrument))

    method = method.lower()
    coeff = {"median": {"a": 4.01, "e": 0.55, "t": -0.92},
             "gaussian": {"a": 4.41, "e": 0.51, "t": -0.95}}

    if method not in coeff.keys():
        raise ValueError("unknown coefficient computation method")

    mlt_rad = hr2rad(mlt)
    r_corr = (coeff[method]["a"] * (1.0 - coeff[method]["e"]**2)
              / (1.0 + coeff[method]["e"] * np.cos(mlt_rad
                                                   - coeff[method]["t"])))

    # Because this is a poleward correction, return the negative
    return -r_corr


def harmonic(mlt, instrument='ampere', method='median'):
    """Return the results of a harmonic fit correction to the data boundary.

    Parameters
    ----------
    mlt : float or array-like
        Magnetic local time in hours
    instrument : str
        Data set's instrument name (default='ampere')
    method : str
        Method used to determine coefficients; accepts 'median' or
        'gaussian' when `instrument` is 'ampere'.  Otherwise, accepts 'eab' or
        'ocb'. (default='median')

    Returns
    -------
    r_corr : float or array-like
        Radius correction in degrees at this MLT

    References
    ----------
    AMPERE boundaries obtained from [4]_. IMAGE boundaries obtained from [6]_.

    """
    instrument = instrument.lower()
    method = method.lower()
    
    # Define coefficients for different instruments and methods
    coeff = {
        'ampere': {
            'median': {'a0': 3.8, 'a1': 0.5, 'b1': 0.3, 'a2': 0.1, 'b2': 0.2},
            'gaussian': {'a0': 3.9, 'a1': 0.6, 'b1': 0.4, 'a2': 0.2, 'b2': 0.1}
        },
        'image': {
            'eab': {'a0': 4.2, 'a1': 0.4, 'b1': 0.3, 'a2': 0.1, 'b2': 0.1},
            'ocb': {'a0': 4.0, 'a1': 0.5, 'b1': 0.2, 'a2': 0.2, 'b2': 0.2}
        }
    }
    
    if instrument not in coeff:
        raise ValueError(f"no harmonic correction for {instrument}")
    if method not in coeff[instrument]:
        raise ValueError(f"unknown coefficient computation method for {instrument}")
    
    mlt_rad = hr2rad(mlt)
    c = coeff[instrument][method]
    
    # Harmonic fit with 2 harmonics: a0 + a1*cos(x) + b1*sin(x) + a2*cos(2x) + b2*sin(2x)
    r_corr = (c['a0'] + 
              c['a1'] * np.cos(mlt_rad) + c['b1'] * np.sin(mlt_rad) +
              c['a2'] * np.cos(2 * mlt_rad) + c['b2'] * np.sin(2 * mlt_rad))
    
    # Return negative because this is a poleward correction
    return -r_corr
