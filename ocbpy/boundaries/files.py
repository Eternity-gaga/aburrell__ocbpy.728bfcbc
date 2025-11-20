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
    boundary_dir = get_boundary_directory()
    boundary_files = {}
    
    # Get all files in boundary directory with the specified extension
    for filename in os.listdir(boundary_dir):
        if not filename.endswith(f".{bound}"):
            continue
            
        # Split filename into components
        parts = filename.split('_')
        if len(parts) < 4:
            continue  # Skip files that don't match expected format
            
        # Extract instrument name (could be multiple parts)
        instrument = parts[0].lower()
        for part in parts[1:-3]:
            instrument += f"_{part.lower()}"
            
        # Extract hemisphere
        hemisphere_str = parts[-3].lower()
        if hemisphere_str == 'north':
            hemisphere = 1
        elif hemisphere_str == 'south':
            hemisphere = -1
        else:
            continue  # Skip files with invalid hemisphere
            
        # Extract start and end dates
        try:
            stime = dt.datetime.strptime(parts[-2], '%Y%m%d')
            etime = dt.datetime.strptime(parts[-1].split('.')[0], '%Y%m%d')
        except ValueError:
            continue  # Skip files with invalid date format
            
        # Add to dictionary
        boundary_files[filename] = {
            'instrument': instrument,
            'hemisphere': hemisphere,
            'stime': stime,
            'etime': etime
        }
        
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

    # Get the boundary file information
    boundary_dir = get_boundary_directory()
    boundary_files = get_boundary_files(bound=bound)

    # Determine the list of acceptable instruments
    long_to_short = {"ampere": ["amp"],
                     "image": ["image", "si12", "si13", "wic"],
                     "dmsp-ssj": ["dmsp-ssj"]}
    if len(instrument) == 0:
        inst = list(itertools.chain.from_iterable(long_to_short.values()))
    elif instrument in long_to_short.keys():
        inst = long_to_short[instrument]
    else:
        inst = [instrument]

    # Make a list of appropriate boundary files
    good_files = list()
    for bfile, bdict in list(boundary_files.items()):
        # Select by hemisphere
        if bdict['hemisphere'] == hemisphere:
            # Select by instrument
            if bdict['instrument'] in inst:
                # Select by time
                if(stime is None or etime is None
                   or (stime <= bdict['etime'] and etime >= bdict['stime'])):
                    good_files.append(bfile)

    # Get the default file and instrument (returning at most one)
    short_to_long = {"amp": "ampere", "si12": "image", "si13": "image",
                     "wic": "image"}
    if len(good_files) == 0:
        estr = "".join(["no boundary file available for ", ", ".join(inst),
                        " northern" if hemisphere == 1 else " southern",
                        " hemisphere, {:} to {:}".format(stime, etime)])
        ocbpy.logger.info(estr)

        default_file = None
    elif len(good_files) == 1:
        # Rate files by instrument
        default_inst = ['image', 'amp', 'si13', 'si12', 'wic', 'dmsp-ssj']
        ordered_files = {default_inst.index(boundary_files[bb]['instrument']):
                         bb for bb in good_files}
        bfile = ordered_files[min(ordered_files.keys())]
        default_file = os.path.join(boundary_dir, bfile)
        if boundary_files[bfile]['instrument'] in short_to_long.keys():
            instrument = boundary_files[bfile]['instrument']
        else:
            instrument = short_to_long[boundary_files[bfile]['instrument']]
    else:
        default_file = os.path.join(boundary_dir, good_files[0])
        if boundary_files[good_files[0]]['instrument'] in short_to_long.keys():
            instrument = boundary_files[good_files[0]]['instrument']
        else:
            instrument = short_to_long[boundary_files[good_files[0]][
                'instrument']]

    return default_file, instrument
