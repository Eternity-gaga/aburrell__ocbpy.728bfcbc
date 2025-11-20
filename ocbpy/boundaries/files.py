#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ----------------------------------------------------------------------------
"""Functions that support boundary file selection."""

import datetime as dt
import itertools
import os
import pathlib

import ocbpy


def get_boundary_directory():
    """Get the OCBpy boundary directory.

    Returns
    -------
    boundary_dir : str
        Directory holding the boundary files included in OCBpy

    """

    boundary_dir = os.path.join(str(pathlib.Path(
        ocbpy.boundaries.__file__).resolve().parent))

    if not os.path.isdir(boundary_dir) or boundary_dir.find(
            "ocbpy") < 0 or boundary_dir.find("boundaries") < 0:
        raise OSError("can't find the OCBpy boundary file directory")

    return boundary_dir


def get_boundary_files(bound='ocb'):
    """Get boundary filenames and their spatiotemporal ranges.

    Parameters
    ----------
    bound : str
        String specifying which boundary is desired (OCB or EAB)
        (default='ocb')

    Returns
    -------
    boundary_files : dict
        Dict with keys of boundary files containing dicts specifying the
        hemisphere, instrument, file start time, and file end time

    Notes
    -----
    IMAGE instruments may be separated into WIC, SI12, and SI13. If IMAGE is
    desired, the combined file will be used.

    Unknown instruments should have filenames of the format,
    instrument_hemisphere_%Y%m%d_%Y%m%d.boundary

    """
    hemi = {"north": 1, "south": -1}
    stime = {"amp": dt.datetime(2010, 1, 1),
             "si12": dt.datetime(2000, 5, 4),
             "si13": dt.datetime(2000, 5, 3),
             "wic": dt.datetime(2000, 5, 4),
             "image": dt.datetime(2000, 5, 3),
             "dmsp-ssj": dt.datetime(2010, 1, 1)}
    etime = {"amp": dt.datetime(2022, 1, 1),
             "si12": dt.datetime(2002, 11, 1),
             "si13": dt.datetime(2002, 11, 1),
             "wic": dt.datetime(2002, 11, 1),
             "image": dt.datetime(2002, 11, 1),
             "dmsp-ssj": dt.datetime.today().replace(hour=0, minute=0,
                                                     second=0, microsecond=0)
             + dt.timedelta(days=1)}

    # List all of the files in the OCBpy boundary directory
    boundary_dir = get_boundary_directory()
    file_list = os.listdir(boundary_dir)

    # Add the boundary files to the output dictionary
    boundary_files = dict()
    for bfile in file_list:
        if(os.path.isfile(os.path.join(boundary_dir, bfile))
           and bfile.find(".py") < 0 and bfile.find("README") < 0
           and bfile[-3:].lower() == bound.lower()):
            file_info = bfile.lower()[:-4].split("_")
            boundary_files[bfile] = {"instrument": file_info[0],
                                     "hemisphere": hemi[file_info[1]]}

            if file_info[0] in stime.keys():
                boundary_files[bfile]["stime"] = stime[file_info[0]]
                boundary_files[bfile]["etime"] = etime[file_info[0]]
            else:
                try:
                    boundary_files[bfile]["stime"] = dt.datetime.strptime(
                        file_info[2], '%Y%m%d')
                    boundary_files[bfile]["etime"] = dt.datetime.strptime(
                        file_info[3], '%Y%m%d')
                except ValueError as verr:
                    err = 'Unknown boundary file present: [{:s}]\n{:}'.format(
                        bfile, verr)
                    ocbpy.logger.warning(err)

    return boundary_files


def get_default_file(stime, etime, hemisphere, instrument='', bound='ocb'):
    """Get the default file for a specified time and hemisphere.

    Parameters
    ----------
    stime : dt.datetime or NoneType
        Starting time for which the file is desired; if None, will prioritize
        IMAGE data for the northern and AMERE data for the southern hemisphere
    etime : dt.datetime or NoneType
        Ending time for which the file is desired; if None, will prioritize
        IMAGE data for the northern and AMPERE data for the southern hemisphere
    hemisphere : int
        Hemisphere for which the file is desired (1=north, -1=south)
    instrument : str
        Instrument that provides the data.  This will override the starting
        and ending times.  Accepts 'ampere', 'amp', 'image', 'si12', 'si13',
        'wic', 'dmsp-ssj', and '' (to accept instrument defaults based on time
        range).  Will also accept the instrument name for any instrument whose
        boundary file follows the naming convention
        INST_HEMI_YYYYMMDD_YYYYMMDD_*.BBB, where:
        INST     = instrument name
        HEMI     = north or south
        YYYYMMDD = starting and ending year, month, day
        BBB      = ocb or eab
        (default='')
    bound : str
        String specifying which boundary is desired (OCB or EAB)
        (default='ocb')

    Returns
    -------
    default_file : str or NoneType
        Default filename with full path defined or None if no file was
        available for the specified input constraints
    instrument : str
        Instrument for the default file (either 'ampere', 'image', or
        'dmsp-ssj')

    """
    # Get all boundary files
    boundary_files = get_boundary_files(bound=bound)
    
    # Get the boundary directory
    boundary_dir = get_boundary_directory()
    
    # Determine the hemisphere string
    hemi_str = "north" if hemisphere == 1 else "south"
    
    # If instrument is specified, use it directly
    if instrument:
        # Handle instrument aliases
        if instrument.lower() in ['amp', 'ampere']:
            instrument = 'amp'
        elif instrument.lower() in ['si12', 'si13', 'wic', 'image']:
            instrument = 'image'
            
        # Filter files by instrument and hemisphere
        matching_files = [f for f, info in boundary_files.items() 
                         if info['instrument'] == instrument 
                         and info['hemisphere'] == hemisphere]
    else:
        # No instrument specified - use default priorities
        if hemisphere == 1:
            # Northern hemisphere - prioritize IMAGE
            matching_files = [f for f, info in boundary_files.items() 
                            if info['instrument'] == 'image' 
                            and info['hemisphere'] == hemisphere]
            if not matching_files:
                matching_files = [f for f, info in boundary_files.items() 
                                if info['hemisphere'] == hemisphere]
        else:
            # Southern hemisphere - prioritize AMPERE
            matching_files = [f for f, info in boundary_files.items() 
                            if info['instrument'] == 'amp' 
                            and info['hemisphere'] == hemisphere]
            if not matching_files:
                matching_files = [f for f, info in boundary_files.items() 
                                if info['hemisphere'] == hemisphere]
    
    # If no time constraints, return the first matching file
    if stime is None and etime is None:
        if matching_files:
            return os.path.join(boundary_dir, matching_files[0]), boundary_files[matching_files[0]]['instrument']
        return None, None
    
    # Check time ranges for matching files
    for filename in matching_files:
        file_info = boundary_files[filename]
        file_stime = file_info['stime']
        file_etime = file_info['etime']
        
        # Check if the requested time range overlaps with the file's time range
        if (stime is None or file_etime >= stime) and (etime is None or file_stime <= etime):
            return os.path.join(boundary_dir, filename), file_info['instrument']
    
    # No matching file found
    return None, None
