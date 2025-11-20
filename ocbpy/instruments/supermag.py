#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ---------------------------------------------------------------------------
"""Perform OCB gridding for SuperMAG data.

Notes
-----
SuperMAG data available at: http://supermag.jhuapl.edu/

"""

import datetime as dt
import numpy as np

import ocbpy
import ocbpy.ocb_scaling as ocbscal


def supermag2ascii_ocb(smagfile, outfile, hemisphere=0, ocb=None, ocbfile=
    'default', instrument='', max_sdiff=600, min_merit=None, max_merit=None,
    scale_func=ocbscal.normal_curl_evar, **kwargs):
    """Covert and scales the SuperMAG data into OCB coordinates.

    Parameters
    ----------
    smagfile : str
        File containing the required SuperMAG file sorted by time
    outfile : str
        Filename for the output data
    hemisphere : int
        Hemisphere to process (can only do one at a time).  1=Northern,
        -1=Southern, 0=Determine from data (default=0)
    ocb : ocbpy.OCBoundary, ocbpy.DualBoundary, or NoneType
        OCBoundary or DualBoundary object with data loaded already. If None,
        looks to `ocbfile` and creates an OCBoundary object. (default=None)
    ocbfile : str
        File containing the required OC Boundary data sorted by time, or
        'default' to load default file for time and hemisphere.  Only used if
        no OCBoundary object is supplied (default='default')
    instrument : str
        Instrument providing the OCBoundaries.  Requires 'image' or 'ampere'
        if a file is provided.  If using filename='default', also accepts
        'amp', 'si12', 'si13', 'wic', and ''.  (default='')
    max_sdiff : int
        Maximum seconds between OCB and data record in sec (default=60)
    min_merit : float or NoneType
        Minimum value for the default figure of merit or None to not apply a
        custom minimum (default=None)
    max_merit : float or NoneTye
        Maximum value for the default figure of merit or None to not apply a
        custom maximum (default=None)
    scale_func : function or NoneType
        Scale the magnetic field observations unless None
        (default=ocbpy.ocb_scale.normal_curl_evar)
    kwargs : dict
        Dict with optional selection criteria.  The key should correspond to a
        data attribute and the value must be a tuple with the first value
        specifying 'max', 'min', 'maxeq', 'mineq', or 'equal' and the second
        value specifying the value to use in the comparison.

    Raises
    ------
    IOError
        If unable to open the input or output file

    Notes
    -----
    May only process one hemisphere at a time.

    See Also
    --------
    ocbpy.ocb_scale.normal_curl_evar

    """
    # Load the SuperMAG data
    header, smag_data = load_supermag_ascii_data(smagfile)
    if not smag_data:
        raise IOError("Unable to load SuperMAG data from file: {:}".format(smagfile))

    # Determine hemisphere if not specified
    if hemisphere == 0:
        hemisphere = 1 if np.nanmean(smag_data['MLAT']) >= 0 else -1

    # Load OCB data if not provided
    if ocb is None:
        ocb = ocbpy.OCBoundary(filename=ocbfile, instrument=instrument,
                              hemisphere=hemisphere)
        if not ocb.good:
            raise IOError("Unable to load OCB data from file: {:}".format(ocbfile))

    # Apply selection criteria if provided
    if kwargs:
        ocbpy.match_data_ocb(ocb, **kwargs)

    # Prepare output data structure
    output_data = {
        'DATETIME': [],
        'STID': [],
        'MLAT': [],
        'MLT': [],
        'BN': [],
        'BE': [],
        'BZ': [],
        'OCB_MLAT': [],
        'OCB_MLT': [],
        'SCALED_BN': [],
        'SCALED_BE': [],
        'SCALED_BZ': []
    }

    # Process each data point
    for i in range(len(smag_data['DATETIME'])):
        dtime = smag_data['DATETIME'][i]
        mlt = smag_data['MLT'][i]
        mlat = smag_data['MLAT'][i]
        bn = smag_data['BN'][i]
        be = smag_data['BE'][i]
        bz = smag_data['BZ'][i]
        stid = smag_data['STID'][i]

        # Find matching OCB record
        ocb_ind = ocbpy.match_ocb_ind(dtime, ocb, max_sdiff=max_sdiff,
                                      min_merit=min_merit, max_merit=max_merit)
        if ocb_ind < 0:
            continue

        # Convert to OCB coordinates
        ocb_mlat, ocb_mlt = ocbpy.normal_coord(mlat, mlt, ocb, ocb_ind)

        # Scale the magnetic field components if requested
        scaled_bn, scaled_be, scaled_bz = bn, be, bz
        if scale_func is not None:
            scaled_bn, scaled_be, scaled_bz = scale_func(bn, be, bz, mlat, mlt,
                                                        ocb, ocb_ind)

        # Store the results
        output_data['DATETIME'].append(dtime)
        output_data['STID'].append(stid)
        output_data['MLAT'].append(mlat)
        output_data['MLT'].append(mlt)
        output_data['BN'].append(bn)
        output_data['BE'].append(be)
        output_data['BZ'].append(bz)
        output_data['OCB_MLAT'].append(ocb_mlat)
        output_data['OCB_MLT'].append(ocb_mlt)
        output_data['SCALED_BN'].append(scaled_bn)
        output_data['SCALED_BE'].append(scaled_be)
        output_data['SCALED_BZ'].append(scaled_bz)

    # Write the output file
    try:
        with open(outfile, 'w') as f:
            # Write header
            f.write("# SuperMAG data in OCB coordinates\n")
            f.write("# Original file: {:}\n".format(smagfile))
            f.write("# Hemisphere: {:}\n".format(hemisphere))
            f.write("# OCB file: {:}\n".format(ocbfile))
            f.write("# Scale function: {:}\n".format(scale_func.__name__ if scale_func else 'None'))
            f.write("# Columns: DATETIME, STID, MLAT, MLT, BN, BE, BZ, OCB_MLAT, OCB_MLT, SCALED_BN, SCALED_BE, SCALED_BZ\n")
            
            # Write data
            for i in range(len(output_data['DATETIME'])):
                line = "{:}, {:}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}\n".format(
                    output_data['DATETIME'][i].strftime("%Y-%m-%d %H:%M:%S"),
                    output_data['STID'][i],
                    output_data['MLAT'][i],
                    output_data['MLT'][i],
                    output_data['BN'][i],
                    output_data['BE'][i],
                    output_data['BZ'][i],
                    output_data['OCB_MLAT'][i],
                    output_data['OCB_MLT'][i],
                    output_data['SCALED_BN'][i],
                    output_data['SCALED_BE'][i],
                    output_data['SCALED_BZ'][i]
                )
                f.write(line)
    except IOError:
        raise IOError("Unable to write output file: {:}".format(outfile))


def load_supermag_ascii_data(filename):
    """Load a SuperMAG ASCII data file.

    Parameters
    ----------
    filename : str
        SuperMAG ASCI data file name

    Returns
    -------
    header : list
        List of strings containing the header
    out : dict
        The dict keys are specified by the header data line, the data
        for each key are stored in the numpy array

    """

    fill_val = 999999
    header = list()
    ind = {"SMU": fill_val, "SML": fill_val}
    out = {"YEAR": list(), "MONTH": list(), "DAY": list(), "HOUR": list(),
           "MIN": list(), "SEC": list(), "DATETIME": list(), "NST": list(),
           "SML": list(), "SMU": list(), "STID": list(), "BN": list(),
           "BE": list(), "BZ": list(), "MLT": list(), "MLAT": list(),
           "DEC": list(), "SZA": list()}

    if not ocbpy.instruments.test_file(filename):
        return header, dict()

    # Open the datafile and read the data
    with open(filename, "r") as f:
        hflag = True
        n = -1
        for line in f.readlines():
            if hflag:
                # Fill the header list
                header.append(line)
                if line.find("=========================================") >= 0:
                    hflag = False
            else:
                # Fill the output dictionary
                if n < 0:
                    # This is a date line
                    n = 0
                    lsplit = np.array(line.split(), dtype=int)
                    dtime = dt.datetime(lsplit[0], lsplit[1], lsplit[2],
                                        lsplit[3], lsplit[4], lsplit[5])
                    snum = lsplit[-1]
                else:
                    lsplit = line.split()

                    if len(lsplit) == 2:
                        # This is an index line
                        ind[lsplit[0]] = int(lsplit[1])
                    else:
                        # This is a station data line
                        out['YEAR'].append(dtime.year)
                        out['MONTH'].append(dtime.month)
                        out['DAY'].append(dtime.day)
                        out['HOUR'].append(dtime.hour)
                        out['MIN'].append(dtime.minute)
                        out['SEC'].append(dtime.second)
                        out['DATETIME'].append(dtime)
                        out['NST'].append(snum)

                        for k in ind.keys():
                            out[k].append(ind[k])

                        out['STID'].append(lsplit[0])
                        out['BN'].append(float(lsplit[1]))
                        out['BE'].append(float(lsplit[2]))
                        out['BZ'].append(float(lsplit[3]))
                        out['MLT'].append(float(lsplit[4]))
                        out['MLAT'].append(float(lsplit[5]))
                        out['DEC'].append(float(lsplit[6]))
                        out['SZA'].append(float(lsplit[7]))

                        n += 1

                        if n == snum:
                            n = -1
                            ind = {"SMU": fill_val, "SML": fill_val}

    # If no data was found, this may not be the correct type of file
    if hflag:
        ocbpy.logger.error(
            "no data in the SuperMAG file '{:}', check format.".format(
                filename))
        return header, dict()

    # Recast data as numpy arrays and replace fill value with np.nan
    for k in out:
        if k == "STID":
            out[k] = np.array(out[k], dtype=str)
        else:
            out[k] = np.array(out[k])

            if k in ['BE', 'BN', 'DEC', 'SZA', 'MLT', 'BZ']:
                out[k][out[k] == fill_val] = np.nan

    return header, out
