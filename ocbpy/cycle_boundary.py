#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ----------------------------------------------------------------------------
"""Routines to match and cycle through the OCboundary class records."""

import datetime as dt
import numpy as np

from ocbpy import logger
from ocbpy import ocb_time


def retrieve_all_good_indices(ocb, min_merit=None, max_merit=None, **kwargs):
    """Retrieve all good indices from the OCBoundary class.

    Parameters
    ----------
    ocb : ocbpy.OCBoundary or ocbpy.EABoundary
        Class containing the open-close field line or equatorward auroral
        boundary data
    min_merit : float or NoneType
        Minimum value for the default figure of merit or None to not apply a
        custom minimum (default=None)
    max_merit : float or NoneTye
        Maximum value for the default figure of merit or None to not apply a
        custom maximum (default=None)
    kwargs : dict
        Dict with optional selection criteria.  The key should correspond to a
        data attribute and the value must be a tuple with the first value
        specifying 'max', 'min', 'maxeq', 'mineq', or 'equal' and the second
        value specifying the value to use in the comparison.

    Returns
    -------
    good_ind : list
        List of indices containing good OCBs

    """

    # Save the current record index
    icurrent = ocb.rec_ind

    # Set the record index to allow us to cycle through the entire data set
    ocb.rec_ind = -1

    # Initialize the output data
    good_ind = list()

    # Cycle through all records
    while ocb.rec_ind < ocb.records:
        ocb.get_next_good_ocb_ind(min_merit=min_merit, max_merit=max_merit,
                                  **kwargs)
        if ocb.rec_ind < ocb.records:
            good_ind.append(int(ocb.rec_ind))

    # Reset the record index
    ocb.rec_ind = icurrent

    # Return the good indices
    return good_ind


def match_data_ocb(ocb, dat_dtime, idat=0, max_tol=60, min_merit=None,
    max_merit=None, **kwargs):
    """Match data records with OCB records.

    Parameters
    ----------
    ocb : ocbpy.OCBoundary, ocbpy.EABoundary, or ocbpy.DualBoundary
        Class containing the open-close field line, equatorial auroral
        boundary, or dual-boundary data
    dat_dtime : list-like
        List or array of datetime objects where data exists
    idat : int
        Current data index (default=0)
    max_tol : int
        maximum seconds between OCB and data record in sec (default=60)
    min_merit : float or NoneType
        Minimum value for the default figure of merit or None to not apply a
        custom minimum (default=None)
    max_merit : float or NoneTye
        Maximum value for the default figure of merit or None to not apply a
        custom maximum (default=None)
    kwargs : dict
        Dict with optional selection criteria.  The key should correspond to a
        data attribute and the value must be a tuple with the first value
        specifying 'max', 'min', 'maxeq', 'mineq', or 'equal' and the second
        value specifying the value to use in the comparison.

    Returns
    -------
    idat : int or NoneType
        Data index for match value, None if all of the data have been searched

    Raises
    ------
    ValueError
        If the input boundary class has an unknown cycling method name

    Notes
    -----
    Updates `ocb.rec_ind` for matched value. This attribute is set to None if
    all of the boundaries have been searched.

    """
    # Save the current record index
    icurrent = ocb.rec_ind
    
    # Initialize the output
    out_idat = None
    
    # Cycle through the data starting from the current index
    while idat < len(dat_dtime) and out_idat is None:
        # Get the current data time
        curr_dtime = dat_dtime[idat]
        
        # Reset the OCB record index to search from beginning
        ocb.rec_ind = -1
        
        # Initialize variables to track the best match
        best_ind = None
        best_diff = max_tol + 1
        
        # Search through all OCB records
        while ocb.rec_ind < ocb.records:
            # Get the next good OCB record
            ocb.get_next_good_ocb_ind(min_merit=min_merit, max_merit=max_merit,
                                     **kwargs)
            
            if ocb.rec_ind < ocb.records:
                # Calculate time difference
                time_diff = abs((ocb.dtime[ocb.rec_ind] - curr_dtime).total_seconds())
                
                # Check if this is a better match
                if time_diff < best_diff:
                    best_diff = time_diff
                    best_ind = ocb.rec_ind
        
        # Check if we found a match within tolerance
        if best_ind is not None and best_diff <= max_tol:
            out_idat = idat
            ocb.rec_ind = best_ind
        else:
            # No match found, try next data point
            idat += 1
    
    # If we didn't find a match, set rec_ind to None
    if out_idat is None:
        ocb.rec_ind = None
    else:
        # Restore the current record index if we found a match
        ocb.rec_ind = best_ind
    
    return out_idat


def satellite_track(lat, mlt, x1, y1, x2, y2, hemisphere, del_x=1.0, del_y=1.0,
                    past_bound=5.0):
    """Determine whether or not a point lies along the satellite track.

    Parameters
    ----------
    lat : array-like
        AACGM latitude in degrees
    mlt : array-like
        AACGM local time in hours
    x1 : float
        Cartesian x-coordinate of the first boundary location in AACGM degrees
        along the Dawn-Dusk axis
    y1 : float
        Cartesian y-coordinate of the first boundary location in AACGM degrees
        along the Noon-Midnight axis
    x2 : float
        Cartesian x-coordinate of the second boundary location in AACGM degrees
        along the Dawn-Dusk axis
    y2 : float
        Cartesian y-coordinate of the second boundary location in AACGM degrees
        along the Noon-Midnight axis
    hemisphere : int
        Integer (+/- 1) denoting northern/southern hemisphere
    del_x : float
        Allowable distance from the track in AACGM degrees along the x-axis
        (default=1.0)
    del_y : float
        Allowable distance from the track in AACGM degrees along the y-axis
        (default=1.0)
    past_bound : float
        Allowable distance equatorward from the boundary in AACGM degrees
        (default=5.0)

    Returns
    -------
    good : array-like
         Array of booleans that are True if location is along the track and
         False if the location falls outside of the track

    Raises
    ------
    ValueError
        If the boundary values are negative or if an unknown hemisphere is
        specified

    """
    # Evaluate the boundary input
    if del_x < 0.0 or del_y < 0.0:
        raise ValueError("x- and y-axis allowable difference must be positive")

    if past_bound < 0.0:
        raise ValueError("equatorward buffer for track must be positive")

    if hemisphere not in [1.0, -1.0]:
        raise ValueError("hemisphere expecting +/- 1")

    # Ensure the input is array-like
    lat = np.asarray(lat)
    mlt = np.asarray(mlt)

    # Get the equation of the line defining the upper and lower bounds
    slope = (y1 - y2) / (x1 - x2)
    high_int = y1 + del_y - slope * (x1 + del_x)
    low_int = y1 - del_y - slope * (x1 - del_x)

    # Determine the Cartesian coordinates of the input point
    rad_in = ocb_time.hr2rad(mlt - 6.0)
    x_in = (90.0 - hemisphere * lat) * np.cos(rad_in)
    y_in = (90.0 - hemisphere * lat) * np.sin(rad_in)

    # Calculate the upper and lower limits for each of the x-inputs
    y_low = slope * x_in + low_int
    y_high = slope * x_in + high_int

    good = (y_in >= y_low) & (y_in <= y_high)

    # Ensure the latitude is not too low
    if np.any(good):
        r1 = np.sqrt((x1 - x_in)**2 + (y1 - y_in)**2)
        r2 = np.sqrt((x2 - x_in)**2 + (y2 - y_in)**2)

        # Find which boundary is closest to the good points
        ione = np.where(good & (r1 <= r2))
        itwo = np.where(good & (r2 < r1))

        # Evaluate the closest lower boundary limit
        if len(lat[ione]) > 0:
            lat_bound = 90.0 - np.sqrt(x1**2 + y1**2) - past_bound
            ipast = np.where(abs(lat[ione]) < lat_bound)
            good[ione[0][ipast]] = False

        if len(lat[itwo]) > 0:
            lat_bound = 90.0 - np.sqrt(x2**2 + y2**2) - past_bound
            ipast = np.where(abs(lat[itwo]) < lat_bound)
            good[itwo[0][ipast]] = False

    # Return the boolean mask
    return good
