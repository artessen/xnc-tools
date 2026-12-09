# Module with grid utilities for regular latitude/longitude data: cell areas,
# area-weighted spatial means, and snapping a layer onto a reference grid
import numpy as np
import pandas as pd
import xarray as xr

# Mean Earth radius in km (spherical approximation)
R_EARTH_KM = 6371.0

# Unit conversion factors from square metres
_AREA_UNITS = {'m2': 1.0, 'km2': 1e-6, 'ha': 1e-4}

# Function to compute the cell edges from cell centres along one axis
def _cell_edges(centres, lower=None, upper=None):
    """
    Computes cell edges as midpoints between consecutive centres, extrapolating half a
    cell at both ends, and optionally clipping them to [lower, upper].
    :param centres: 1-D numpy array of sorted cell centres
    :param lower: optional float lower bound for the edges (e.g. -90 for latitude)
    :param upper: optional float upper bound for the edges (e.g. 90 for latitude)
    :return: 1-D numpy array of len(centres) + 1 edges
    """
    c = np.asarray(centres, dtype='float64')
    if c.size < 2:
        raise ValueError("At least two cell centres are needed to infer the cell size.")
    mid = 0.5 * (c[1:] + c[:-1])
    edges = np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])
    if lower is not None or upper is not None:
        edges = np.clip(edges, lower, upper)
    return edges

# Function to compute the area of every cell of a regular latitude/longitude grid
def cell_area(
    da,
    unit='km2',
    lat_name='lat',
    lon_name='lon',
    radius_km=R_EARTH_KM,
):
    """
    Computes the area of every cell of a latitude/longitude grid on a sphere:
        A = R^2 * dlon * [sin(lat_north) - sin(lat_south)]
    with dlon in radians. Cell edges are the midpoints between consecutive centres,
    extended by half a cell at both ends and clipped to +/-90 degrees, so the formula
    also holds for unevenly spaced latitudes (e.g. Gaussian grids) and for grids whose
    first and last rows sit on the poles.
    :param da: xarray.DataArray or Dataset carrying lat and lon coordinates (other
               dimensions are ignored)
    :param unit: string representing the output unit, one of 'm2', 'km2', 'ha'
                 (default 'km2')
    :param lat_name: string representing the name of the latitude coordinate (default 'lat')
    :param lon_name: string representing the name of the longitude coordinate (default 'lon')
    :param radius_km: float representing the Earth radius in km (default 6371.0)
    :return: returns an xarray.DataArray 'cell_area' with dims (lat, lon)
    """
    if unit not in _AREA_UNITS:
        raise ValueError(f"unit='{unit}' is not supported. Valid values: {tuple(_AREA_UNITS)}.")
    lat = da[lat_name].values.astype('float64')
    lon = da[lon_name].values.astype('float64')
    # Computing the edges on sorted copies, then mapping back to the original order
    lat_order = np.argsort(lat)
    lon_order = np.argsort(lon)
    lat_edges = np.radians(_cell_edges(lat[lat_order], -90.0, 90.0))
    lon_edges = np.radians(_cell_edges(lon[lon_order]))
    band = np.empty_like(lat)
    band[lat_order] = np.sin(lat_edges[1:]) - np.sin(lat_edges[:-1])
    dlon = np.empty_like(lon)
    dlon[lon_order] = np.diff(lon_edges)
    radius_m = radius_km * 1000.0
    area = (radius_m ** 2) * np.outer(band, dlon) * _AREA_UNITS[unit]
    return xr.DataArray(
        area,
        dims=(lat_name, lon_name),
        coords={lat_name: da[lat_name], lon_name: da[lon_name]},
        name='cell_area',
        attrs={'units': unit, 'long_name': 'grid cell area',
               'standard_name': 'cell_area'},
    )

# Function to compute the area-weighted spatial mean of a field
def field_mean(
    da,
    weights='area',
    lat_name='lat',
    lon_name='lon',
    skipna=True,
):
    """
    Computes the spatial mean of a field over its lat and lon dimensions, weighting each
    cell by its area (the equivalent of CDO fldmean). Missing cells are excluded together
    with their weights, so a masked field (e.g. land only) is averaged over its valid
    cells only. Other dimensions (e.g. time) are kept.
    :param da: xarray.DataArray with lat and lon dimensions
    :param weights: 'area' for exact spherical cell areas (cell_area), 'coslat' for the
                    cosine of latitude (identical on regular grids up to a constant), an
                    xarray.DataArray of user weights broadcastable to da, or None for an
                    unweighted mean (default 'area')
    :param lat_name: string representing the name of the latitude dimension (default 'lat')
    :param lon_name: string representing the name of the longitude dimension (default 'lon')
    :param skipna: bool indicating whether to skip missing values (default True)
    :return: returns an xarray.DataArray without the lat and lon dimensions, keeping the
             attributes of da
    """
    dims = (lat_name, lon_name)
    if isinstance(weights, str):
        if weights == 'area':
            w = cell_area(da, unit='m2', lat_name=lat_name, lon_name=lon_name)
        elif weights == 'coslat':
            w = np.cos(np.deg2rad(da[lat_name]))
        else:
            raise ValueError(f"weights='{weights}' is not supported. Use 'area', 'coslat', a DataArray or None.")
    else:
        w = weights
    if w is None:
        out = da.mean(dim=dims, skipna=skipna)
    else:
        out = da.weighted(w.fillna(0)).mean(dim=dims, skipna=skipna)
    out.attrs = dict(da.attrs)
    out.name = da.name
    return out

# Function to snap a layer onto the lat/lon grid of a reference layer
def match_grid(
    da,
    ref,
    lat_name='lat',
    lon_name='lon',
    tolerance=None,
):
    """
    Puts da onto the lat/lon grid of ref by nearest-neighbour matching, for layers that
    are meant to share a grid but differ by floating-point noise, duplicated rows or
    columns, sort order, or a slightly different extent. The function:
        1. Casts the lat/lon coordinates to float64
        2. Drops duplicated lat or lon values (keeping the first)
        3. Sorts along lat and lon
        4. Reindexes onto the lat/lon values of ref with method='nearest', leaving cells
           with no source within the tolerance as missing values
    Other dimensions (e.g. time) are left untouched. This is not regridding: for a
    different resolution use read_nc_xr(out_dim=...), xESMF or CDO.
    :param da: xarray.DataArray or Dataset to snap
    :param ref: xarray.DataArray or Dataset defining the target lat/lon grid
    :param lat_name: string representing the name of the latitude dimension (default 'lat')
    :param lon_name: string representing the name of the longitude dimension (default 'lon')
    :param tolerance: float representing the maximum distance in degrees between a target
                      and a source coordinate (default None, i.e. half the smallest grid
                      spacing of ref)
    :return: returns da on the lat/lon grid of ref
    """
    da = da.assign_coords({lat_name: da[lat_name].astype('float64'),
                           lon_name: da[lon_name].astype('float64')})
    for d in (lat_name, lon_name):
        keep = ~pd.Index(da[d].values).duplicated()
        if not keep.all():
            da = da.isel({d: np.where(keep)[0]})
    da = da.sortby(lat_name).sortby(lon_name)
    ref_lat = ref[lat_name].values.astype('float64')
    ref_lon = ref[lon_name].values.astype('float64')
    if tolerance is None:
        spacing = [np.abs(np.diff(np.sort(v))).min() for v in (ref_lat, ref_lon) if v.size > 1]
        if not spacing:
            raise ValueError("ref needs at least two lat or lon values to infer the tolerance; pass tolerance.")
        tolerance = 0.5 * float(min(spacing))
    # Passing plain arrays restricts the reindex to lat/lon only
    return da.reindex({lat_name: ref_lat, lon_name: ref_lon}, method='nearest', tolerance=tolerance)
