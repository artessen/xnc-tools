# Auxiliary module for reading NetCDF data into a standardised xarray dataset format
import sys, datetime, os, gc, warnings
import numpy as np
import xarray as xr

# Allowed temporal aggregation functions, mapped to xarray reducer method names
_VALID_AGG_FUNS = ('count', 'sum', 'mean', 'median', 'min', 'max', 'std', 'var')

# Function to read NetCDF data and convert it into a standardised xarray dataset format
def read_nc_xr(file,
               tbox=None,
               bbox=None,
               decode_time=True,
               agg_freq=None,
               agg_fun=None,
               min_count=None,
               out_dim=None,
               res_method='linear',
               extrapolate=False,
               endpoint=False,
               centred=None,
               chunk_dim=None,
               chunk_size=None,
               engine=None,
               load=False,
               centered=None,
):
    """
    Reads a NetCDF file (or a list of NetCDF files) into an xarray.Dataset under a
    standardised operating framework, and optionally subsets, aggregates, re-centres,
    and regrids it.
    The function performs the following operations, in this fixed order:
        1. Open the file(s) with xr.open_mfdataset
        2. Re-chunk if requested
        3. Rename dimensions to the canonical (lat, lon, time) names
        4. Decode the time coordinate (if requested)
        5. Sort along (lat, lon, time)
        6. Subset on (lat, time) -- lon subsetting is deferred until after re-centring
        7. Aggregate along time (if requested)
        8. Re-centre longitudes (if requested) and sort along lon
        9. Subset on lon
       10. Regrid to the requested output resolution (if requested)
       11. Final sort, load into memory if requested
    :param file: string or list of strings pointing to the NetCDF file(s)
    :param tbox: list [start, end] of time-coordinate-compatible objects defining the
                 temporal range; if None, no temporal subsetting is performed
                 (e.g. ['2020-01-01', '2024-12-31'])
    :param bbox: list [lon1, lon2, lat1, lat2] of float longitudes/latitudes defining
                 the spatial bounding box; if None, no spatial subsetting is performed
                 (e.g. Italy [6.5, 18.8, 36.4, 47.2])
    :param decode_time: boolean (default True); if True, the time coordinate is decoded
                        by xarray using the file's CF metadata (handles datetime64 and
                        cftime calendars). After decoding, canonical attributes
                        (long_name, axis) are re-attached. If False, the time
                        coordinate is returned raw (integer offsets).
    :param agg_freq: string defining the temporal aggregation frequency, forwarded to
                     xr.Dataset.resample (e.g. 'D', 'ME', 'YE'); if None, no temporal
                     aggregation is performed. The special value 'dekad' triggers JRC
                     dekad aggregation (see notes below).
                     Possible values from: https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases
    :param agg_fun: string defining the temporal aggregation function; one of
                    {'count', 'sum', 'mean', 'median', 'min', 'max', 'std', 'var'};
                    if None, no temporal aggregation is performed
    :param min_count: integer (default None); minimum number of valid (non-NaN) values
                      required for a sum or count aggregation to return a non-NaN
                      result. Forwarded to xarray's resample(...).sum(min_count=...)
                      / .count(min_count=...), including for dekad aggregation.
                      Ignored for other agg_funs.
    :param out_dim: list [nlon, nlat] of integers defining the output grid dimensions;
                    if None, no regridding is performed (e.g. [1440, 720])
    :param res_method: string defining the resampling method passed to xarray.interp
                       (e.g. 'linear', 'nearest'); see
                       https://docs.xarray.dev/en/stable/generated/xarray.DataArray.interp.html
    :param extrapolate: boolean (default False); if True, xr.interp uses
                        fill_value='extrapolate' at edges of the source grid. If False,
                        out-of-source values are NaN. Extrapolating linear fields at
                        edges is rarely physical and is off by default.
    :param endpoint: boolean (default False); passed to np.linspace when building the
                     target grid. False produces cell-centred grids covering
                     [bbox[0], bbox[1]) (xarray/numpy convention); True covers the
                     full closed interval (CDO/regrid convention). Mismatched endpoint
                     conventions between two regridded datasets cause half-cell
                     spatial offsets.
    :param centred: string defining the longitude centring convention to enforce on
                    the output ('atlantic' for -180..180, 'pacific' for 0..360);
                    if None, no longitudinal re-centring is performed
    :param chunk_dim: list of strings defining the dimensions over which data is to be
                      chunked (e.g. ['time'] or ['lat', 'lon']); if None, the default
                      'auto' chunking from xr.open_mfdataset is preserved
    :param chunk_size: list of integers (same length as chunk_dim) defining the chunk
                       size along each chunk_dim; if None when chunk_dim is given,
                       defaults to 1 along each chunk_dim
    :param engine: string or None defining the engine passed to xr.open_mfdataset
                   (e.g. 'netcdf4', 'h5netcdf', 'scipy', 'zarr'); if None, xarray
                   auto-selects (recommended)
    :param load: boolean defining whether to materialise the dataset in memory before
                 returning
    :param centered: alias of centred (American spelling); pass one or the other
    :return: returns an xarray.Dataset with canonical (lat, lon, time) dimension names

    Notes:
        - Conservative regridding is NOT performed: xr.interp is bilinear (or as
          specified by res_method). For flux variables (precipitation, radiation
          flux), use xESMF or CDO conservative regridding instead.
        - The dekad path uses np.unique(years) and offsets dekad IDs by
          (year - first_year) * 36, so aggregation IDs remain unique even when the
          input time series spans non-contiguous years.
        - This function does not preserve dataset-level (global) attributes through
          operations that create new arrays (groupby, resample, interp). Re-attach
          them in the caller if needed.
    """
    # Validating the agg_fun argument early to fail fast on typos
    if agg_fun is not None and agg_fun not in _VALID_AGG_FUNS:
        raise ValueError(
            f"agg_fun='{agg_fun}' is not supported. "
            f"Valid values: {_VALID_AGG_FUNS}."
        )
    # Resolving the centred/centered alias, then validating the value
    centred = resolve_centred(centred, centered)
    # Validating the centred argument
    if centred is not None and centred not in ('atlantic', 'pacific'):
        raise ValueError(
            f"centred='{centred}' is not supported. "
            f"Valid values: 'atlantic' (for -180 to 180) or 'pacific' (for 0 to 360)."
        )
    # Validating the bbox argument
    if bbox is not None:
        if len(bbox) != 4:
            raise ValueError(f"bbox must have 4 elements [lon1, lon2, lat1, lat2]; got {bbox}.")
        if bbox[0] >= bbox[1] or bbox[2] >= bbox[3]:
            raise ValueError(
                f"bbox must satisfy lon1<lon2 and lat1<lat2; got {bbox}."
            )

    # Opening the NetCDF file(s) with xarray
    xrnc = xr.open_mfdataset(
        file,
        combine='by_coords',
        parallel=False,
        decode_times=decode_time,
        engine=engine,
        chunks='auto',
    )

    # Saving attributes
    src_attrs = xrnc.attrs

    # Re-chunking if explicit chunking was requested
    if chunk_dim is not None:
        if chunk_size is None:
            chunk_size = [1] * len(chunk_dim)
        if len(chunk_size) != len(chunk_dim):
            raise ValueError(
                f"chunk_dim and chunk_size must have the same length; "
                f"got {len(chunk_dim)} and {len(chunk_size)}."
            )
        chunks = {chunk_dim[i]: chunk_size[i] for i in range(len(chunk_dim))}
        xrnc = xrnc.chunk(chunks)

    # Renaming dimensions to canonical (lat, lon, time) names
    rename_map = {
        'longitude': 'lon', 'long': 'lon', 'x': 'lon',
        'latitude':  'lat',                'y': 'lat',
        'tim': 'time', 't': 'time', 'valid_time': 'time',
    }
    dims_set = set(xrnc.sizes.keys())
    actual_renames = {
        src: dst for src, dst in rename_map.items()
        if src in dims_set and dst not in dims_set
    }
    if actual_renames:
        xrnc = xrnc.rename(actual_renames)

    # Falling back to CF metadata for any canonical name still missing
    # (e.g. 'rlat', 'nav_lat', 'XTIME' carrying standard_name or units)
    cf_axes = find_axes(xrnc)
    dims_set = set(xrnc.sizes.keys())
    cf_renames = {
        src: dst for dst, src in cf_axes.items()
        if src is not None and src != dst and src in dims_set and dst not in dims_set
    }
    if cf_renames:
        xrnc = xrnc.rename(cf_renames)

    # Re-attaching canonical time attributes after auto-decoding
    if decode_time and 'time' in xrnc.sizes:
        time_attrs = dict(xrnc['time'].attrs)
        if 'long_name' not in time_attrs:
            time_attrs['long_name'] = 'time'
        if 'axis' not in time_attrs:
            time_attrs['axis'] = 'T'
        xrnc['time'].attrs = time_attrs

    # Sorting along the canonical dimensions
    dims = set(xrnc.sizes.keys())
    if 'lon'  in dims: xrnc = xrnc.sortby('lon')
    if 'lat'  in dims: xrnc = xrnc.sortby('lat')
    if 'time' in dims: xrnc = xrnc.sortby('time')

    # Subsetting on lat and time
    if bbox is not None and 'lat' in dims:
        xrnc = xrnc.sel(lat=slice(bbox[2], bbox[3]))
        if xrnc.sizes['lat'] == 0:
            raise ValueError(
                f"Latitude slice [{bbox[2]}, {bbox[3]}] selects no data. "
                f"Check that the bbox latitudes are within the file's latitude range."
            )
    if tbox is not None and 'time' in dims:
        xrnc = xrnc.sel(time=slice(tbox[0], tbox[1]))
        if xrnc.sizes['time'] == 0:
            raise ValueError(
                f"Time slice [{tbox[0]}, {tbox[1]}] selects no data. "
                f"Check that tbox falls within the file's time range and that "
                f"decode_time is set correctly."
            )

    # Aggregating along time, if requested
    if agg_freq is not None and agg_fun is not None:
        if agg_freq == 'dekad':
            xrnc = _aggregate_dekad(xrnc, agg_fun=agg_fun, min_count=min_count)
        else:
            resampled = xrnc.resample(time=agg_freq)
            # min_count is meaningful only for sum/count
            if agg_fun in ('sum', 'count') and min_count is not None:
                xrnc = getattr(resampled, agg_fun)(min_count=min_count)
            else:
                xrnc = getattr(resampled, agg_fun)()

    # Re-centring the longitude axis, if requested
    if centred is not None and 'lon' in dims:
        lon_vals = xrnc['lon'].to_numpy().copy()
        attrs_lon = dict(xrnc['lon'].attrs)
        if centred == 'atlantic':
            # from 0/360 to -180/180
            mask = lon_vals > 180
            if mask.any():
                lon_vals[mask] = lon_vals[mask] - 360
        elif centred == 'pacific':
            # from -180/180 to 0/360
            mask = lon_vals < 0
            if mask.any():
                lon_vals[mask] = lon_vals[mask] + 360
        xrnc = xrnc.assign_coords(lon=lon_vals)
        xrnc['lon'].attrs = attrs_lon
        xrnc = xrnc.sortby('lon')

    # Validating bbox longitude range against the (possibly re-centred) data.
    if bbox is not None and 'lon' in dims:
        lon_max = float(xrnc['lon'].max())
        TOL = 1e-6
        data_has_values_over_180 = lon_max > 180 + TOL
        bbox_has_negative_lons   = bbox[0] < -TOL
        bbox_has_lons_over_180   = bbox[1] > 180 + TOL
        data_is_atlantic_only    = lon_max <= 180 + TOL
        if data_has_values_over_180 and bbox_has_negative_lons:
            lon_min = float(xrnc['lon'].min())
            raise ValueError(
                f"bbox longitudes [{bbox[0]}, {bbox[1]}] contain negative values "
                f"(–180/180 convention) but the data's longitude range is "
                f"[{lon_min:.3f}, {lon_max:.3f}] (0/360 convention). "
                f"Set centred='atlantic' to re-centre the data before subsetting."
            )
        if data_is_atlantic_only and bbox_has_lons_over_180:
            lon_min = float(xrnc['lon'].min())
            raise ValueError(
                f"bbox longitudes [{bbox[0]}, {bbox[1]}] contain values > 180 "
                f"(0/360 convention) but the data's longitude range is "
                f"[{lon_min:.3f}, {lon_max:.3f}] (–180/180 convention). "
                f"Set centred='pacific' to re-centre the data before subsetting."
            )

    # Subsetting on lon
    if bbox is not None and 'lon' in dims:
        xrnc = xrnc.sel(lon=slice(bbox[0], bbox[1]))
        if xrnc.sizes['lon'] == 0:
            raise ValueError(
                f"Longitude slice [{bbox[0]}, {bbox[1]}] selects no data after "
                f"re-centring. Check the bbox and the centred argument."
            )

    # Regridding to a target grid of out_dim[0] x out_dim[1] (lon x lat) cells
    if out_dim is not None:
        if 'lon' not in dims or 'lat' not in dims:
            raise ValueError(
                "Regridding requires both 'lon' and 'lat' dimensions in the dataset."
            )
        # Build target grid extents from bbox if given, otherwise from data extents
        if bbox is None:
            target_extent = [
                float(xrnc['lon'].min()), float(xrnc['lon'].max()),
                float(xrnc['lat'].min()), float(xrnc['lat'].max()),
            ]
        else:
            target_extent = list(bbox)
        new_lon = np.linspace(target_extent[0], target_extent[1], out_dim[0], endpoint=endpoint)
        new_lat = np.linspace(target_extent[2], target_extent[3], out_dim[1], endpoint=endpoint)
        interp_kwargs = {'fill_value': 'extrapolate'} if extrapolate else {}
        xrnc = xrnc.interp(lon=new_lon, lat=new_lat, method=res_method, kwargs=interp_kwargs)

    # Final sort along canonical dims
    final_dims = set(xrnc.sizes.keys())
    if 'lon'  in final_dims: xrnc = xrnc.sortby('lon')
    if 'lat'  in final_dims: xrnc = xrnc.sortby('lat')
    if 'time' in final_dims: xrnc = xrnc.sortby('time')

    # Re-attaching attributes
    xrnc.attrs = {**src_attrs, **xrnc.attrs}

    # Loading the data into memory, if requested.
    if load: xrnc = xrnc.load()
    return xrnc

# Function to aggregate an xarray dataset over JRC dekad periods
def _aggregate_dekad(xrnc, agg_fun, min_count=None):
    """
    Aggregates an xarray.Dataset over dekad periods (10-day windows: days 1-10,
    11-20, 21-end-of-month within each calendar month, 36 dekads per year).
    The dekad ID for each input timestep is computed via id_dekad(); per-year IDs
    are offset by (year - first_year) * 36 so that aggregation IDs are unique even
    when the input time series spans non-contiguous years.
    :param xrnc: xarray.Dataset with a 'time' dimension
    :param agg_fun: string from _VALID_AGG_FUNS
    :param min_count: integer or None; for 'sum' and 'count', minimum number of valid values a dekad needs
                      for a non-missing result (default None, as xarray: an all-missing dekad sums to 0)
    :return: aggregated xarray.Dataset with a 'time' coordinate set to the first
             observed timestamp within each dekad
    """
    times = xrnc['time']
    years = np.unique(times.dt.year.values)
    if len(years) == 0:
        raise ValueError("Cannot aggregate to dekads: time dimension is empty.")
    first_year = int(years[0])
    # Building the dekad ID array, with a calendar-position-based year offset
    id_dekads = []
    for year in years:
        year = int(year)
        ids = id_dekad(times[times.dt.year.isin([year])])
        offset = (year - first_year) * 36
        id_dekads.extend([offset + x for x in ids])
    id_dekads = np.array(id_dekads, dtype=np.int64)
    # Storing the original times before we overwrite the coord with integer IDs
    original_times = times.values
    xrnc = xrnc.assign_coords(time=('time', id_dekads))
    grouped = xrnc.groupby('time')
    if agg_fun in ('sum', 'count') and min_count is not None:
        xrnc = getattr(grouped, agg_fun)(min_count=min_count)
    else:
        xrnc = getattr(grouped, agg_fun)()
    # Restoring real timestamps
    unique_ids, first_idx = np.unique(id_dekads, return_index=True)
    # Matching the post-groupby time order
    new_times = original_times[first_idx]
    xrnc = xrnc.assign_coords(time=('time', new_times))
	# Returing the results
    return xrnc

# Function to convert a time dimension from an xarray into dekad identifiers (integers 1-36)
def id_dekad(time):
    """
    Computes dekads (10-day periods) ids for each day in an xarray time dimension.
    Supports multiple calendar types: standard, gregorian, proleptic_gregorian,
    365_day, 366_day, 360_day, and julian.
    :param time: xarray time dimension (datetime-like array)
    :return: list of integer dekad IDs (1-36) for each time step
    :raises ValueError: if time is empty or invalid
    :raises ValueError: if calendar type is not supported
    """
    # Input validation
    if time is None or len(time) == 0:
        raise ValueError("Time dimension cannot be empty")
    # Extract day-of-year values as numpy array
    dayofyear = time.dt.dayofyear.values
    # Determine leap year status for adjustment
    is_leap = time.dt.is_leap_year.values
    # Detect calendar type from the time array
    first_date = time.values.flat[0]
    if hasattr(first_date, 'calendar'):
        calendar = first_date.calendar
    elif np.issubdtype(np.asarray(time.values).dtype, np.datetime64):
        # numpy datetime64 is proleptic Gregorian by definition: no warning needed
        calendar = 'proleptic_gregorian'
    else:
        warnings.warn(
            "Could not detect a calendar type from the time array "
            "defaulting to 'standard' calendar type."
        )
        calendar = 'standard'
    # Define month boundaries based on calendar type
    calendars_standard = ['standard', 'gregorian', 'proleptic_gregorian', 'julian',
                          '365_day', '366_day', 'noleap', 'all_leap']
    if calendar in calendars_standard:
        # Cumulative days at month start (non-leap year, 1-indexed)
        month_start_cumulative = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
        # Days per month (non-leap year)
        days_per_month = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
        # Leap year adjustment: subtract 1 from dayofyear for leap year days after Feb 28
        leap_shift = (is_leap & (dayofyear > 59)).astype(int)
        dayofyear_adjusted = dayofyear - leap_shift
    elif calendar == '360_day':
        # 360-day calendar: each month has exactly 30 days
        month_start_cumulative = np.array([0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330])
        days_per_month = np.array([30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30])
        # No leap year adjustment needed for 360-day calendar
        dayofyear_adjusted = dayofyear
    else:
        raise ValueError(
            f"Unsupported calendar type: {calendar}. "
            f"Supported calendars: standard, gregorian, proleptic_gregorian, "
            f"julian, 365_day, 366_day, 360_day"
        )
    # Compute dekad boundaries for each month
    dekad_starts = []
    dekad_ends = []
    for month_idx in range(12):
        month_start = month_start_cumulative[month_idx] + 1
        days_in_month = days_per_month[month_idx]
        # Dekad 1: days 1-10
        dekad_starts.append(month_start)
        dekad_ends.append(month_start + 9)
        # Dekad 2: days 11-20
        dekad_starts.append(month_start + 10)
        dekad_ends.append(month_start + 19)
        # Dekad 3: days 21 to end of month
        dekad_starts.append(month_start + 20)
        dekad_ends.append(month_start + days_in_month - 1)
    dekad_starts = np.array(dekad_starts)
    dekad_ends = np.array(dekad_ends)
    # Check if dayofyear falls within each dekad's range
    in_dekad = (
        (dayofyear_adjusted[:, None] >= dekad_starts) &
        (dayofyear_adjusted[:, None] <= dekad_ends)
    )
    # Get dekad IDs
    dekad_ids = np.argmax(in_dekad, axis=1) + 1
    # Return the results
    return dekad_ids.tolist()

# Function to identify the time, latitude and longitude dimensions from CF metadata
def find_axes(ds):
    """
    Identifies the time, latitude and longitude dimensions of a dataset from their CF
    metadata rather than their names, checking in order: the standard_name attribute
    ('time', 'latitude', 'longitude'), the units attribute ('degrees_north',
    'degrees_east', or a CF 'since' time unit), and, for time only, axis='T'.
    axis='X'/'Y' alone is not used, because projected grids carry it on coordinates
    that are not longitudes or latitudes.
    read_nc_xr calls this function after its name-based renaming, so that dimensions
    with unusual names are still recognised when their metadata identify them.
    :param ds: xarray.Dataset or DataArray, or a path to a NetCDF file
    :return: dict {'time': name, 'lat': name, 'lon': name}, with None for any axis
             that could not be identified; only dimensions are considered
    """
    if isinstance(ds, (str, os.PathLike)):
        with xr.open_dataset(ds, decode_times=False) as opened:
            return find_axes(opened)
    found = {'time': None, 'lat': None, 'lon': None}
    for name in ds.dims:
        if name not in ds.coords:
            continue
        attrs = ds[name].attrs
        std = str(attrs.get('standard_name', '')).lower()
        units = str(attrs.get('units', '')).lower()
        # Decoded time coordinates keep their units in .encoding, not in .attrs
        enc_units = str(ds[name].encoding.get('units', '')).lower()
        axis = str(attrs.get('axis', '')).upper()
        if found['lat'] is None and (std == 'latitude' or units in ('degrees_north', 'degree_north', 'degrees_n', 'degree_n')):
            found['lat'] = name
        elif found['lon'] is None and (std == 'longitude' or units in ('degrees_east', 'degree_east', 'degrees_e', 'degree_e')):
            found['lon'] = name
        elif found['time'] is None and (std == 'time' or ' since ' in units or ' since ' in enc_units or axis == 'T'):
            found['time'] = name
    return found

# Function to resolve the centred/centered alias of the longitude re-centring option
def resolve_centred(centred=None, centered=None):
    """
    Returns the longitude re-centring option given either as `centred` or as its alias
    `centered`. Passing both with different values raises a ValueError.
    :param centred: None, 'atlantic' or 'pacific'
    :param centered: alias of centred
    :return: the resolved value (None, 'atlantic' or 'pacific')
    """
    if centred is not None and centered is not None and centred != centered:
        raise ValueError(f"centred={centred!r} and centered={centered!r} disagree; pass only one of them.")
    return centred if centred is not None else centered
