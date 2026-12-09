# Module for extracting gridded values at point locations (e.g. stations)
import numpy as np
import xarray as xr

# Function to bring point longitudes into the longitude convention of the data
def _to_data_convention(lon_pts, lon_data):
    """
    Converts point longitudes to the convention of the data: 0..360 if the data have
    longitudes above 180, otherwise -180..180.
    :param lon_pts: 1-D numpy array of point longitudes in degrees
    :param lon_data: 1-D numpy array of data longitudes in degrees
    :return: 1-D numpy array of converted point longitudes
    """
    if np.nanmax(lon_data) > 180:
        return np.mod(lon_pts, 360.0)
    return ((lon_pts + 180.0) % 360.0) - 180.0

# Function to read point coordinates and names from the supported inputs
def _parse_points(lon, lat, points, names, name_column):
    """
    Returns (lon, lat, names) as numpy arrays from either lon/lat sequences or a
    GeoDataFrame/GeoSeries of points (re-projected to EPSG:4326 when it has a CRS).
    """
    if points is not None:
        if lon is not None or lat is not None:
            raise ValueError("Pass either lon/lat or points, not both.")
        geom = getattr(points, 'geometry', points)
        crs = getattr(geom, 'crs', None)
        if crs is not None and not crs.equals('EPSG:4326'):
            geom = geom.to_crs('EPSG:4326')
        if not all(geom.geom_type == 'Point'):
            raise ValueError("points must contain Point geometries only.")
        lon = geom.x.to_numpy()
        lat = geom.y.to_numpy()
        if names is None and name_column is not None:
            names = points[name_column].to_numpy()
        elif names is None:
            names = np.asarray(points.index)
    else:
        if lon is None or lat is None:
            raise ValueError("Pass lon and lat (sequences of equal length) or points.")
        lon = np.atleast_1d(np.asarray(lon, dtype='float64'))
        lat = np.atleast_1d(np.asarray(lat, dtype='float64'))
        if lon.shape != lat.shape or lon.ndim != 1:
            raise ValueError(f"lon and lat must be 1-D sequences of equal length; got {lon.shape} and {lat.shape}.")
        if names is None:
            names = np.arange(lon.size)
    names = np.asarray(names)
    if names.shape != lon.shape:
        raise ValueError(f"names has {names.size} elements for {lon.size} points.")
    if np.any(np.abs(lat) > 90):
        raise ValueError("Point latitudes must lie within [-90, 90].")
    return lon.astype('float64'), lat.astype('float64'), names

# Function to extract gridded values at point locations
def extract_points(
    da,
    lon=None,
    lat=None,
    points=None,
    names=None,
    name_column=None,
    method='nearest',
    tolerance=None,
    lat_name='lat',
    lon_name='lon',
):
    """
    Extracts the values of a gridded field at point locations (e.g. weather stations or
    gauges), keeping every other dimension (e.g. time). Points can be given as lon/lat
    sequences or as a geopandas GeoDataFrame/GeoSeries of points. Point longitudes are
    converted to the longitude convention of the data (0..360 or -180..180), so either
    convention can be used for the points.
    Two methods are available:
      - 'nearest': value of the grid cell whose centre is closest in latitude and in
        longitude. The centre of the selected cell is returned as cell_lat/cell_lon, and
        points farther than `tolerance` degrees from it (in latitude or longitude) get
        missing values.
      - 'linear': bilinear interpolation between the four surrounding cell centres
        (xarray.interp). Points outside the grid get missing values, and so do points
        next to a missing cell, since missing values propagate through the interpolation.
    :param da: xarray.DataArray or Dataset with lat and lon dimensions
    :param lon: sequence of point longitudes in degrees (default None)
    :param lat: sequence of point latitudes in degrees (default None)
    :param points: geopandas GeoDataFrame or GeoSeries of Point geometries, used instead
                   of lon/lat; re-projected to EPSG:4326 if it carries another CRS
                   (default None)
    :param names: optional sequence of point labels; defaults to the values of
                  name_column, else the index of points, else 0..n-1
    :param name_column: optional string naming the column of points holding the labels
    :param method: string, 'nearest' or 'linear' (default 'nearest')
    :param tolerance: optional float, maximum distance in degrees between a point and the
                      centre of its nearest cell, in latitude and in longitude ('nearest'
                      only); farther points get missing values (default None, no limit)
    :param lat_name: string representing the name of the latitude dimension (default 'lat')
    :param lon_name: string representing the name of the longitude dimension (default 'lon')
    :return: returns da reduced to a 'point' dimension (in place of lat and lon), with
             coordinates point (labels), point_lon and point_lat (as given, after the
             longitude-convention conversion) and, for 'nearest', cell_lon and cell_lat.
             Use .to_dataframe() or .to_pandas() for a table.
    """
    # Validating the inputs
    if method not in ('nearest', 'linear'):
        raise ValueError(f"method='{method}' is not supported. Use 'nearest' or 'linear'.")
    if tolerance is not None and method != 'nearest':
        raise ValueError("tolerance applies to method='nearest' only.")
    for d in (lat_name, lon_name):
        if d not in da.dims:
            raise ValueError(f"'{d}' is not a dimension of the data; dims are {tuple(da.dims)}.")
    lon_pts, lat_pts, names = _parse_points(lon, lat, points, names, name_column)
    lon_pts = _to_data_convention(lon_pts, da[lon_name].values)

    # Selecting or interpolating at the points (vectorised indexing over a 'point' dim)
    tgt_lat = xr.DataArray(lat_pts, dims='point')
    tgt_lon = xr.DataArray(lon_pts, dims='point')
    if method == 'nearest':
        out = da.sel({lat_name: tgt_lat, lon_name: tgt_lon}, method='nearest')
        out = out.rename({lat_name: 'cell_lat', lon_name: 'cell_lon'})
        if tolerance is not None:
            dlat = np.abs(out['cell_lat'].values - lat_pts)
            dlon = np.abs(out['cell_lon'].values - lon_pts)
            dlon = np.minimum(dlon, 360.0 - dlon)
            ok = xr.DataArray((dlat <= tolerance) & (dlon <= tolerance), dims='point')
            out = out.where(ok)
    else:
        out = da.interp({lat_name: tgt_lat, lon_name: tgt_lon}, method='linear')
        out = out.drop_vars([lat_name, lon_name], errors='ignore')

    # Attaching the point coordinates and labels
    out = out.assign_coords(
        point=('point', names),
        point_lon=('point', lon_pts),
        point_lat=('point', lat_pts),
    )
    return out
