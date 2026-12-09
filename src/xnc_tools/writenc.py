# Module for writing xarray objects to compressed, CF-attributed NetCDF files
import os, datetime
import numpy as np
import xarray as xr

# Canonical CF attributes for the coordinates produced by read_nc_xr
_CF_COORD_ATTRS = {
    'lon':  {'standard_name': 'longitude', 'long_name': 'longitude', 'units': 'degrees_east', 'axis': 'X'},
    'lat':  {'standard_name': 'latitude', 'long_name': 'latitude', 'units': 'degrees_north', 'axis': 'Y'},
    'time': {'standard_name': 'time', 'long_name': 'time', 'axis': 'T'},
}

# Function to write an xarray object to a compressed, CF-attributed NetCDF file
def write_nc_xr(
    data,
    file,
    var_name=None,
    complevel=5,
    dtype='float32',
    time_units=None,
    calendar=None,
    cf_coords=True,
    attrs=None,
    history=True,
    overwrite=False,
    engine=None,
    verbose=False,
):
    """
    Writes an xarray.Dataset or DataArray to a compressed NetCDF-4 file with CF
    coordinate attributes, the counterpart of read_nc_xr.
    The function performs the following operations:
        1. Convert a DataArray to a Dataset (named var_name, or its own name)
        2. Add CF attributes to the lon/lat/time coordinates (if cf_coords)
        3. Add user-supplied global attributes and a history line (if history)
        4. Build the encoding: zlib compression and an optional dtype for every
           floating-point data variable, no _FillValue on coordinates, and the
           requested time units and calendar
        5. Write the file, streaming dask-backed data chunk by chunk
    :param data: xarray.Dataset or xarray.DataArray to write
    :param file: string representing the output path
    :param var_name: string used as the variable name when data is a DataArray
                     without a name (default None)
    :param complevel: integer from 0 to 9 representing the zlib compression level;
                      0 disables compression (default 5)
    :param dtype: string or None representing the on-disk dtype of floating-point
                  data variables (default 'float32', which halves the size of float64
                  data at a precision sufficient for most climate variables); None
                  keeps the in-memory dtype. Integer and boolean variables are never
                  cast.
    :param time_units: string representing the CF units of the time axis on disk, e.g.
                       'days since 1970-01-01' (default None, chosen by xarray)
    :param calendar: string representing the CF calendar of the time axis on disk
                     (default None, kept from the data)
    :param cf_coords: bool indicating whether to add standard_name, long_name, units and
                      axis attributes to lon, lat and time where they are missing
                      (default True). CDO and GIS tools rely on them to recognise the grid.
    :param attrs: optional dict of global attributes to add or overwrite (default None)
    :param history: bool indicating whether to append a timestamped line to the global
                    'history' attribute, as recommended by the CF conventions (default True)
    :param overwrite: bool indicating whether an existing file may be replaced (default
                      False, which raises FileExistsError)
    :param engine: string or None representing the engine passed to to_netcdf (e.g.
                   'netcdf4', 'h5netcdf'); if None, xarray selects one (default None)
    :param verbose: bool indicating whether to print progress messages (default False)
    :return: returns the output path as a string
    """
    # Validating the inputs
    if not isinstance(data, (xr.Dataset, xr.DataArray)):
        raise TypeError(f"data must be an xarray.Dataset or DataArray; got {type(data).__name__}.")
    if not 0 <= int(complevel) <= 9:
        raise ValueError(f"complevel must be between 0 and 9; got {complevel}.")
    file = os.fspath(file)
    if os.path.exists(file) and not overwrite:
        raise FileExistsError(f"'{file}' already exists. Pass overwrite=True to replace it.")

    # Converting a DataArray to a Dataset
    if isinstance(data, xr.DataArray):
        name = var_name or data.name
        if name is None:
            raise ValueError("data is an unnamed DataArray: pass var_name.")
        ds = data.to_dataset(name=name)
    else:
        ds = data.copy()

    # Adding CF coordinate attributes where they are missing
    if cf_coords:
        for coord, cf_attrs in _CF_COORD_ATTRS.items():
            if coord in ds.coords:
                ds[coord].attrs = {**cf_attrs, **ds[coord].attrs}

    # Adding global attributes and the history line
    if attrs:
        ds.attrs.update(attrs)
    if history:
        from . import __version__
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        line = f"{stamp}: written by xnc-tools {__version__} (write_nc_xr)"
        previous = ds.attrs.get('history')
        ds.attrs['history'] = f"{line}\n{previous}" if previous else line

    # Building the encoding
    encoding = {}
    for name, var in ds.data_vars.items():
        enc = {}
        if complevel > 0:
            enc.update(zlib=True, complevel=int(complevel))
        if dtype is not None and np.issubdtype(var.dtype, np.floating):
            enc['dtype'] = dtype
        encoding[name] = enc
    for name in ds.coords:
        if name in ds.dims or np.issubdtype(ds[name].dtype, np.floating):
            encoding.setdefault(name, {})['_FillValue'] = None
    if 'time' in ds.coords:
        if time_units is not None:
            encoding.setdefault('time', {})['units'] = time_units
        if calendar is not None:
            encoding.setdefault('time', {})['calendar'] = calendar

    # Writing the file
    if verbose: print(f"    ... writing '{file}'")
    if os.path.exists(file):
        os.remove(file)
    ds.to_netcdf(file, mode='w', encoding=encoding, engine=engine)
    if verbose: print(f"    ... '{file}' written")
    return file
