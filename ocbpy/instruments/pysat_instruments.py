#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ---------------------------------------------------------------------------
"""Perform OCB gridding for appropriate instrument data loaded in pysat.

Notes
-----
pysat is available at: http://github.com/pysat/pysat or pypi

"""

import datetime as dt
import inspect
import numpy as np
import os

try:
    import pysat
except ImportError as ierr:
    err = ''.join(['unable to load the pysat modules; pysat is available at:',
                   '\nhttps://github.com/pysat/pysat'])
    raise ImportError("{:s}\n{:}".format(err, ierr))

import ocbpy
import ocbpy.ocb_scaling as ocbscal


def add_ocb_to_data(pysat_inst, mlat_name='', mlt_name='', height_name='',
    evar_names=None, curl_evar_names=None, vector_names=None, height=350.0,
    hemisphere=0, ocb=None, ocbfile='ocb', instrument='', max_sdiff=60,
    min_merit=None, max_merit=None, loc_coord='magnetic', vect_coord=
    'magnetic', **kwargs):
    """Covert the location of pysat data into OCB, EAB, or Dual coordinates.

    Parameters
    ----------
    pysat_inst : pysat.Instrument
        pysat.Instrument class object containing magnetic coordinates
    mlat_name : str
        Instrument data key or column for latitudes (default='')
    mlt_name : str
        Instrument data key or column for local times (default='')
    height_name : str
        Instrument data key or column for altitude (default='')
    evar_names : list or NoneType
        List of Instrument data keys or columns pointing to measurements that
        are proportional to the electric field (E); e.g. ion drift
        (default=None)
    curl_evar_names : list or NoneType
        List of Instrument data keys or columns pointing to measurements that
        are proportional to the curl of E; e.g. ion vorticity (default=None)
    vector_names : dict or NoneType
        Dict of Instrument data keys or columns pointing to measurements that
        are vectors that are proportional to either E or the curl of E. The
        key should correspond to one of the values in the evar_names or
        curl_evar_names list.  If this is not done, a scaling function must be
        provided.  The value corresponding to each key must be a dict that
        indicates the names holding data needed to initialise the
        ocbpy.ocb_scaling.VectorData object (default=None)
    height : float or array-like
        Altitude value(s) to use if no height variable is provided by
        `height_name` (default=350.0)
    hemisphere : int
        Hemisphere to process (can only do one at a time).  1=Northern,
        -1=Southern, 0=Determine from data (default=0)
    ocb : ocbpy.OCBoundary, ocbpy.DualBoundary, or NoneType
        OCBoundary or DualBoundary object with data loaded already. If None,
        looks to `ocbfile` and creates an OCBoundary object. (default=None)
    ocbfile : str
        file containing the required OC boundary data sorted by time, ignorned
        if OCBoundary object supplied. To use the default for a boundary type,
        supply the desired boundary type; 'eab', 'ocb', or 'dual'.
        (default='ocb')
    instrument : str
        Instrument providing the OCBoundaries.  Requires 'image' or 'ampere'
        if a file is provided.  If using filename='default', also accepts
        'amp', 'si12', 'si13', 'wic', and '' (default='')
    max_sdiff : int
        maximum seconds between OCB and data record in sec (default=60)
    min_merit : float or NoneType
        Minimum value for the default figure of merit or None to not apply a
        custom minimum (default=None)
    max_merit : float or NoneTye
        Maximum value for the default figure of merit or None to not apply a
        custom maximum (default=None)
    loc_coord : str
        Name of the coordinate system for `mlat_name` and `mlt_name`; one of
        'magnetic', 'geocentric', or 'geodetic'. If not 'magnetic',
        `height_name` or `height` will be used to convert the data to magnetic
        coordinates. (default='magnetic')
    vect_coord : str
        Name of the coordinate system for `vect_n` and `vect_e`; one of
        'magnetic', 'geocentric', or 'geodetic'. If not 'magnetic',
        `height_name` or `height` will be used to convert the data to magnetic
        coordinates. (default='magnetic')
    kwargs : dict
        Dict with optional selection criteria or criteria for initializing a
        DualBoundary class object (in combination with `ocb=None` and
        `ocbfile='dual'`).  For the optional selection criteria, the key should
        correspond to a data attribute and the value must be a tuple with the
        first value specifying 'max', 'min', 'maxeq', 'mineq', or 'equal' and
        the second value specifying the value to use in the comparison.

    Raises
    ------
    ValueError
        If the pysat Instrument doesn't have the necessary data values or
        if the input provided is not a pysat Instrument.

    Notes
    -----
    This may be run on a pysat instrument or as a custom function when loading
    pysat data.

    Examples
    --------
    ::

       # Example vector name input looks like:
       vector_names={'vel': {'vect_n': 'vel_n', 'vect_e': 'vel_e',
                             'dat_name': 'velocity', 'dat_units': 'm/s'},
                      'dat': {'vect_n': 'dat_n', 'vect_e': 'dat_e',
                              'scale_func': local_scale_func}}

    """
    # Test the input
    if not isinstance(pysat_inst, pysat.Instrument):
        raise ValueError('unknown class, expected pysat.Instrument')

    # Initialize the boundary object if needed
    if ocb is None:
        if ocbfile.lower() == 'dual':
            ocb = ocbpy.DualBoundary(filename=ocbfile, instrument=instrument,
                                    hemisphere=hemisphere, **kwargs)
        else:
            ocb = ocbpy.OCBoundary(filename=ocbfile, instrument=instrument,
                                   hemisphere=hemisphere)

    # Get the data coordinates
    if mlat_name not in pysat_inst.data:
        raise ValueError('missing required data: {:s}'.format(mlat_name))
    if mlt_name not in pysat_inst.data:
        raise ValueError('missing required data: {:s}'.format(mlt_name))

    # Get the height data if needed
    if height_name in pysat_inst.data:
        height = pysat_inst[height_name]

    # Convert coordinates to magnetic if needed
    if loc_coord != 'magnetic':
        raise NotImplementedError('Coordinate conversion not yet implemented')

    # Get the hemisphere if not specified
    if hemisphere == 0:
        hemisphere = 1 if np.nanmean(pysat_inst[mlat_name]) > 0 else -1

    # Initialize the scaling object
    scaler = ocbscal.OCBScaling(ocb, hemisphere=hemisphere,
                                max_sdiff=max_sdiff, min_merit=min_merit,
                                max_merit=max_merit)

    # Scale the locations
    mlat = pysat_inst[mlat_name]
    mlt = pysat_inst[mlt_name]
    r_ocb, mlt_ocb = scaler.normalize_coords(mlat, mlt)

    # Store the scaled coordinates
    pysat_inst['r_ocb'] = r_ocb
    pysat_inst['mlt_ocb'] = mlt_ocb

    # Add metadata for the new variables
    add_ocb_to_metadata(pysat_inst, 'r_ocb', mlat_name, notes='Scaled OCB coordinate')
    add_ocb_to_metadata(pysat_inst, 'mlt_ocb', mlt_name, notes='Scaled OCB coordinate')

    # Scale the electric field variables if provided
    if evar_names is not None:
        for var in evar_names:
            if var in pysat_inst.data:
                pysat_inst['{:s}_ocb'.format(var)] = scaler.scale_var(pysat_inst[var])
                add_ocb_to_metadata(pysat_inst, '{:s}_ocb'.format(var), var)

    # Scale the curl of electric field variables if provided
    if curl_evar_names is not None:
        for var in curl_evar_names:
            if var in pysat_inst.data:
                pysat_inst['{:s}_ocb'.format(var)] = scaler.scale_curl_var(pysat_inst[var])
                add_ocb_to_metadata(pysat_inst, '{:s}_ocb'.format(var), var)

    # Scale vector variables if provided
    if vector_names is not None:
        for var in vector_names.keys():
            if var in pysat_inst.data:
                vec_data = ocbscal.VectorData(pysat_inst[vector_names[var]['vect_n']],
                                             pysat_inst[vector_names[var]['vect_e']],
                                             **{k:v for k,v in vector_names[var].items()
                                                if k not in ['vect_n', 'vect_e']})
                vec_ocb = scaler.scale_vector(vec_data)
                pysat_inst['{:s}_n_ocb'.format(var)] = vec_ocb.vect_n
                pysat_inst['{:s}_e_ocb'.format(var)] = vec_ocb.vect_e
                add_ocb_to_metadata(pysat_inst, '{:s}_n_ocb'.format(var),
                                   vector_names[var]['vect_n'], isvector=True)
                add_ocb_to_metadata(pysat_inst, '{:s}_e_ocb'.format(var),
                                   vector_names[var]['vect_e'], isvector=True)

    return


def reshape_pad_mask_flatten(data, mask):
    """Reshape, pad, mask, and flatten data.

    Parameters
    ----------
    data : xr.DataArray
        Data to be reshaped, padded, masked, and flattened for processing.
    mask : xr.DataArray
        Mask with the desired dimensions

    Returns
    -------
    flat : np.array
        Flattened array of good data, as specified by the mask

    """
    if np.all(mask.dims == data.dims):
        if mask.shape == data.shape:
            flat = data.where(mask, drop=True).values.flatten()
        else:
            raise ValueError('different shapes for the same dimesions')
    else:
        # Reshape this data variable for existing dims
        data_dims = [dim for dim in mask.dims if dim in data.dims]
        flat = data.transpose(*data_dims, ...).values

        # Pad by adding the additional dimensions if needed
        if len(data_dims) < len(mask.dims):
            try:
                flat = np.full(shape=tuple(reversed(list(mask.shape))),
                               fill_value=flat.transpose()).transpose()
            except Exception as xerr:
                # Using Exception instead of AssertionError because the
                # catch is not consistent
                raise ValueError(''.join(['vector variables must all have the',
                                          ' same shape, {:}'.format(xerr)]))

        flat = flat[mask.values].flatten()

    return flat


def add_ocb_to_metadata(pysat_inst, ocb_name, pysat_name, overwrite=False,
                        notes='', isvector=False):
    """Update pysat metadata for OCB data.

    Parameters
    ----------
    pysat_inst : pysat.Instrument
        pysat.Instrument class object containing magnetic coordinates
    ocb_name : str
        Data column name for boundary data
    pysat_name : str
        Data column name for non-adaptive boundary version of this data
    overwrite : bool
        Overwrite existing metadata, if present (default=False)
    notes : str)
        Notes about this boundary data (default='')
    isvector : bool
        Is this vector data or not (default=False)

    Raises
    ------
    ValueError
        If input pysat Instrument object is the wrong class

    """
    bound_desc = {"ocb": "Open Closed field-line Boundary",
                  "eab": "Equatorward Auroral Boundary",
                  "dualb": "Dual Boundary", "": ""}

    bname = ""
    for bkey in ocb_name.split("_"):
        if len(bkey) > 0 and bkey in bound_desc.keys():
            bname = bkey
            break

    bextra = "" if len(bname) == 0 else "{:s}_".format(bname.upper())

    # Test the input
    if not isinstance(pysat_inst, pysat.Instrument):
        raise ValueError('unknown class, expected pysat.Instrument')

    if not overwrite and ocb_name in pysat_inst.meta.data.index:
        ocbpy.logger.warning("Boundary data already has metadata")

    else:
        if pysat_name not in pysat_inst.meta.data.index:
            name = (bextra + ocb_name.split("_{:s}".format(bname))[0]).replace(
                "_", " ")
            new_meta = {pysat_inst.meta.labels.fill_val: np.nan,
                        pysat_inst.meta.labels.name: name,
                        pysat_inst.meta.labels.desc: name.replace(
                            bname.upper(), bound_desc[bname]),
                        pysat_inst.meta.labels.min_val: -np.inf,
                        pysat_inst.meta.labels.max_val: np.inf}
        elif isvector:
            name = (bextra + ocb_name.split("_{:s}".format(bname))[0]).replace(
                "_", " ")
            new_meta = {pysat_inst.meta.labels.fill_val: np.nan,
                        pysat_inst.meta.labels.name: name,
                        pysat_inst.meta.labels.desc: "".join([
                            bound_desc[bname], pysat_inst.meta[pysat_name][
                                pysat_inst.meta.labels.desc]]),
                        pysat_inst.meta.labels.units: pysat_inst.meta[
                            pysat_name][pysat_inst.meta.labels.units],
                        pysat_inst.meta.labels.min_val: pysat_inst.meta[
                            pysat_name][pysat_inst.meta.labels.min_val],
                        pysat_inst.meta.labels.max_val: pysat_inst.meta[
                            pysat_name][pysat_inst.meta.labels.max_val]}
        else:
            # Initialize with old values
            labels = [ll for ll in pysat_inst.meta.data.keys()]
            new_meta = {ll: pysat_inst.meta[pysat_name][ll] for ll in labels}

            # Update certain categories with OCB information
            new_meta[pysat_inst.meta.labels.fill_val] = np.nan
            new_meta[pysat_inst.meta.labels.name] = "".join([
                bname.upper(), " ", new_meta[pysat_inst.meta.labels.name]])
            new_meta[pysat_inst.meta.labels.desc] = "".join([
                bound_desc[bname], new_meta[pysat_inst.meta.labels.desc]])

        # Set the notes
        new_meta[pysat_inst.meta.labels.notes] = notes

        # Set new metadata
        pysat_inst.meta[ocb_name] = new_meta

    return
