#!/usr/bin/env python
# -*- coding: utf-8 -*-
# DOI: 10.5281/zenodo.1179230
# Full license can be found in License.md
#
# DISTRIBUTION STATEMENT A: Approved for public release. Distribution is
# unlimited.
# ---------------------------------------------------------------------------
"""Perform OCB gridding for SuperDARN vorticity data.

Notes
-----
Specialised SuperDARN data product, available from: gchi@bas.ac.uk

"""
import datetime as dt
import numpy as np

import ocbpy
import ocbpy.ocb_scaling as ocbscal


def vort2ascii_ocb(vortfile, outfile, hemisphere=0, ocb=None,
                   ocbfile='default', instrument='', max_sdiff=600,
                   save_all=False, min_merit=None, max_merit=None,
                   scale_func=ocbscal.normal_curl_evar, **kwargs):
    """Covert the location of vorticity data from AACGM to OCB coordinates.

    Parameters
    ----------
    vortfile : str
        file containing the required vorticity file sorted by time
    outfile : str
        filename for the output data
    hemisphere : int
        Hemisphere to process (can only do one at a time).  1=Northern,
        -1=Southern, 0=Determine from data (default=0)
    ocb : ocbpy.ocboundary.OCBoundary, ocbpy.DualBoundary, or NoneType
        OCBoundary or DualBoundary object with data loaded already. If None,
        looks to `ocbfile` and creates an OCBoundary object. (default=None)
    ocbfile : str
        File containing the required OC boundary data sorted by time, or
        'default' to load default file for time and hemisphere.  Only used if
        no OCBoundary object is supplied (default='default')
    instrument : str
        Instrument providing the OCBoundaries.  Requires 'image' or 'ampere'
        if a file is provided.  If using filename='default', also accepts
        'amp', 'si12', 'si13', 'wic', and ''.  (default='')
    max_sdiff : int
        maximum seconds between OCB and data record in sec (default=600)
    save_all : bool
        Save all data (True), or only that needed to calcuate OCB and vorticity
        (False). (default=False)
    min_merit : float or NoneType
        Minimum value for the default figure of merit or None to not apply a
        custom minimum (default=None)
    max_merit : float or NoneTye
        Maximum value for the default figure of merit or None to not apply a
        custom maximum (default=None)
    scale_func : function or NoneType
        Scaling function for Vorticity data or None to not scale
        (default=ocbpy.ocb_scale.normal_curl_evar)
    kwargs : dict
        Dict with optional selection criteria for quality boundaries. The key
        should correspond to a data attribute and the value must be a tuple
        with the first value specifying 'max', 'min', 'maxeq', 'mineq', or
        'equal' and the second value specifying the value to use in the
        comparison.

    Raises
    ------
    IOError
        If unable to open input or output file
    ValueError
        If unable to retrieve all necessary data from the input file

    Notes
    -----
    Input header or col_names must include the names in the default string.

    """

    # Test the function inputs
    if not ocbpy.instruments.test_file(vortfile):
        raise IOError("vorticity file cannot be opened [{:s}]".format(
            vortfile))

    if not isinstance(outfile, str):
        raise IOError("output filename is not a string [{:}]".format(outfile))

    # Read the vorticity data
    vdata = load_vorticity_ascii_data(vortfile, save_all=save_all)
    need_keys = ["VORTICITY", "CENTRE_MLAT", "DATETIME", "MLT"]

    if vdata is None or not all([kk in vdata.keys() for kk in need_keys]):
        estr = "unable to load necessary data from [{:s}]".format(vortfile)
        raise ValueError(estr)

    # Load the OCB data
    if ocb is None or (not isinstance(ocb, ocbpy.OCBoundary)
                       and not isinstance(ocb, ocbpy.DualBoundary)):
        vstart = vdata['DATETIME'][0] - dt.timedelta(seconds=max_sdiff + 1)
        vend = vdata['DATETIME'][-1] + dt.timedelta(seconds=max_sdiff + 1)

        # If hemisphere isn't specified, set it here
        if hemisphere == 0:
            hemisphere = np.sign(np.nanmax(vdata['CENTRE_MLAT']))

            # Ensure that all data is in the same hemisphere
            if hemisphere == 0:
                hemisphere = np.sign(np.nanmin(vdata['CENTRE_MLAT']))
            elif hemisphere != np.sign(np.nanmin(vdata['CENTRE_MLAT'])):
                raise ValueError("".join(["cannot process observations from ",
                                          "both hemispheres at the same time;",
                                          " set hemisphere=+/-1 to choose."]))

        # Initialize the OCBoundary object
        ocb = ocbpy.OCBoundary(ocbfile, stime=vstart, etime=vend,
                               instrument=instrument, hemisphere=hemisphere)
    elif hemisphere == 0:
        # If the OCBoundary object is specified and hemisphere isn't use
        # the OCBoundary object to specify the hemisphere
        hemisphere = ocb.hemisphere

    # Test the OCB data
    if ocb.records == 0:
        ocbpy.logger.error("no data in Boundary file(s)")
        return

    # Remove the data from the opposite hemisphere
    igood = np.where(np.sign(vdata['CENTRE_MLAT']) == hemisphere)[0]

    if igood.shape != vdata['CENTRE_MLAT'].shape:
        if len(igood) == 0:
            # Exit with warning if no vorticity data from this hemisphere
            ocbpy.logger.warning("".join(["No ", "north" if hemisphere == 1
                                          else "south",
                                          "ern hemisphere data in file: [",
                                          vortfile, "]"]))
            return

        # Downselect vorticity data
        for k in vdata.keys():
            vdata[k] = vdata[k][igood]

    # Set the reference radius
    if hasattr(ocb, "boundary_lat"):
        ref_r = 90.0 - abs(ocb.boundary_lat)
    else:
        ref_r = 90.0 - abs(ocb.ocb.boundary_lat)

    # Open the output file for writting
    with open(outfile, 'w') as fout:
        # Write header line
        outline = "#DATE TIME"

        if save_all:
            vkeys = [kk for kk in vdata.keys() if kk != "DATETIME"]
            outline = " ".join([outline, " ".join(vkeys)])

        outline = " ".join([outline, "OCB_LAT OCB_MLT NORM_VORT\n"])
        fout.write(outline)

        # Initialise the ocb and vorticity indices
        ivort = 0
        num_vort = vdata['DATETIME'].shape[0]

        # Cycle through the data, matching vorticity and OCB records
        while ivort < num_vort and ocb.rec_ind < ocb.records:
            ivort = ocbpy.match_data_ocb(ocb, vdata['DATETIME'], idat=ivort,
                                         max_tol=max_sdiff, min_merit=min_merit,
                                         max_merit=max_merit, **kwargs)

            if ivort < num_vort and ocb.rec_ind < ocb.records:
                # Use the indexed OCB to convert the AACGM grid coordinate to
                # one related to the OCB
                nout = ocb.normal_coord(vdata['CENTRE_MLAT'][ivort],
                                        vdata['MLT'][ivort])

                if len(nout) == 3:
                    nlat, nmlt, ncor = nout
                    rad = ocb.r[ocb.rec_ind] + ncor
                else:
                    nlat, nmlt, _, ncor = nout
                    rad = ocb.ocb.r[ocb.rec_ind] + ncor

                if scale_func is None:
                    nvort = vdata['VORTICITY'][ivort]
                else:
                    nvort = scale_func(vdata['VORTICITY'][ivort], rad, ref_r)

                # Format the output line
                #    DATE TIME (SAVE_ALL) OCB_LAT OCB_MLT NORM_VORT
                outline = "{:} ".format(vdata['DATETIME'][ivort])

                if save_all:
                    for kk in vkeys:
                        outline += "{:} ".format(vdata[kk][ivort])

                outline += "{:.2f} {:.6f} {:.6f}\n".format(nlat, nmlt, nvort)
                fout.write(outline)

                # Move to next line
                ivort += 1

    return


def load_vorticity_ascii_data(vortfile, save_all=False):
    """Load SuperDARN vorticity data files.

    Parameters
    ----------
    vortfile : str
        SuperDARN vorticity file in block format
    save_all : bool
        Save all data from the file (True), or only data needed to calculate
        the OCB coordinates and normalised vorticity (False). (default=False)

    Returns
    -------
    vdata : dict
        Dictionary of numpy arrays

    """
    import numpy as np
    import datetime as dt
    
    # Initialize the output dictionary
    vdata = {}
    
    try:
        with open(vortfile, 'r') as f:
            # Read the header line
            header = f.readline().strip()
            if header.startswith('#'):
                header = header[1:].strip()
            col_names = header.split()
            
            # Initialize data storage
            data = {name: [] for name in col_names}
            
            # Read data lines
            for line in f:
                if line.strip() == '':
                    continue
                values = line.strip().split()
                for i, name in enumerate(col_names):
                    if i < len(values):
                        data[name].append(values[i])
            
            # Convert lists to numpy arrays with appropriate types
            for name in col_names:
                if name == 'DATETIME':
                    # Convert datetime strings to datetime objects
                    vdata[name] = np.array([dt.datetime.strptime(t, '%Y-%m-%d %H:%M:%S') 
                                           for t in data[name]])
                else:
                    # Convert numeric values to float arrays
                    vdata[name] = np.array([float(x) for x in data[name]])
            
            # If not saving all data, filter to only required fields
            if not save_all:
                required_keys = ["VORTICITY", "CENTRE_MLAT", "DATETIME", "MLT"]
                vdata = {k: vdata[k] for k in required_keys if k in vdata}
            
            return vdata
            
    except Exception as e:
        print(f"Error reading vorticity file: {e}")
        return None
