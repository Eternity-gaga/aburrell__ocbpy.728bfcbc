#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ---------------------------------------------------------------------------
"""General loading routines for data files."""

import numpy as np
from os import path

import ocbpy
import ocbpy.ocb_time as ocbt


def test_file(filename):
    """Test to ensure the file is small enough to load.

    Parameters
    ----------
    filename : str
        Filename to test

    Returns
    -------
    good_flag : bool
        True if good, bad if false

    Notes
    -----
    Python can only allocate 2GB of data without crashing

    """

    if not path.isfile(filename):
        ocbpy.logger.warning("name provided is not a file")
        return False

    fsize = path.getsize(filename)

    if(fsize > 2.0e9):
        ocbpy.logger.warning(
            "File size [{:.2f} GB > 2 GB]".format(fsize * 1e-9))
        return False
    elif(fsize == 0):
        ocbpy.logger.warning("empty file [{:s}]".format(filename))
        return False

    return True


def load_ascii_data(filename, hlines, gft_kwargs=dict(), hsplit=None,
    datetime_cols=None, datetime_fmt=None, int_cols=None, str_cols=None,
    max_str_length=50, header=None):
    """Load an ASCII data file into a dict of numpy arrays.

    Parameters
    ----------
    filename : str
        data file name
    hlines : int
        number of lines in header.  If zero, must include header.
    gft_kwargs : dict
        Dictionary holding optional keyword arguments for the numpy genfromtxt
        routine (default=dict())
    hsplit : str, NoneType
        character seperating data labels in header.  None splits on all
        whitespace characters. (default=None)
    datetime_cols : list, NoneType
        If there are date strings or values that should be converted to a
        datetime object, list them in order here. Not processed as floats.
        NoneType produces an empty list. (default=None)
    datetime_fmt : str, NoneType
        Format needed to convert the datetime_cols entries into a datetime
        object.  Special formats permitted are: 'YEAR SOY', 'SOD'.
        'YEAR SOY' must be used together; 'SOD' indicates seconds of day, and
        may be used with any date format (default=None)
    int_cols : list, NoneType
        Data that should be processed as integers, not floats. NoneType
        produces an empty list. (default=None)
    str_cols : list, NoneType
        Data that should be processed as strings, not floats. NoneType produces
        an empty list. (default=None)
    max_str_length : int
        Maximum allowed string length. (default=50)
    header : list, NoneType
        Header string(s) where the last line contains whitespace separated data
        names. NoneType produces an empty list. (default=None)

    Returns
    -------
    header : list of strings
        Contains all specified header lines
    out : dict of numpy.arrays
        The dict keys are specified by the header data line, the data
        for each key are stored in the numpy array

    Notes
    -----
    Data is assumed to be float unless otherwise stated.

    """
    # Initialize empty lists if None provided
    if datetime_cols is None:
        datetime_cols = []
    if int_cols is None:
        int_cols = []
    if str_cols is None:
        str_cols = []
    if header is None:
        header = []

    # Read the header if hlines > 0
    if hlines > 0:
        with open(filename, 'r') as f:
            header = [f.readline().strip() for _ in range(hlines)]
    
    # Get the column names from the last header line
    if header:
        last_header = header[-1]
        if hsplit is not None:
            names = last_header.split(hsplit)
        else:
            names = last_header.split()
    else:
        names = None

    # Load the data using numpy.genfromtxt
    data = np.genfromtxt(filename, skip_header=hlines, names=names, **gft_kwargs)

    # Create output dictionary
    out = {}
    
    # Process each column
    for name in data.dtype.names:
        col_data = data[name]
        
        # Handle datetime columns
        if name in datetime_cols:
            if datetime_fmt == 'YEAR SOY':
                # Special case: year and seconds of year
                out[name] = ocbt.years_to_datetime(col_data)
            elif datetime_fmt == 'SOD':
                # Special case: seconds of day
                out[name] = ocbt.sod_to_datetime(col_data)
            else:
                # General datetime format
                out[name] = ocbt.datetimes_to_datetime(col_data, datetime_fmt)
        # Handle integer columns
        elif name in int_cols:
            out[name] = col_data.astype(int)
        # Handle string columns
        elif name in str_cols:
            out[name] = np.char.mod(f'%-{max_str_length}s', col_data.astype(str))
        # Default to float
        else:
            out[name] = col_data.astype(float)
    
    return header, out
