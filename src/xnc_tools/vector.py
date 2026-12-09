# Module for combining gridded data with polygons: cell coverage fractions, clipping
# and zonal statistics. Needs the optional 'vector' extra (geopandas, shapely).
import warnings
import numpy as np
import xarray as xr

from .grid import _cell_edges, cell_area, field_mean

_VALID_STATS = ('mean', 'sum', 'min', 'max', 'std', 'count', 'area')

# Function to import the optional vector dependencies with a clear error message
def _import_vector():
    try:
        import geopandas as gpd
        import shapely
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "This function needs geopandas and shapely: pip install 'xnc-tools[vector]'."
        ) from e
    return gpd, shapely

# Function to read polygons from the supported inputs into a GeoDataFrame in EPSG:4326
def _read_polygons(polygons, layer=None):
    """
    Returns a GeoDataFrame in EPSG:4326 from a file path, a GeoDataFrame, a GeoSeries,
    a shapely geometry or a list of shapely geometries. Inputs without a CRS are assumed
    to be in EPSG:4326 already.
    """
    gpd, shapely = _import_vector()
    if isinstance(polygons, (str, bytes)) or hasattr(polygons, '__fspath__'):
        gdf = gpd.read_file(polygons, layer=layer)
    elif isinstance(polygons, gpd.GeoDataFrame):
        gdf = polygons
    elif isinstance(polygons, gpd.GeoSeries):
        gdf = gpd.GeoDataFrame(geometry=polygons)
    elif isinstance(polygons, shapely.Geometry):
        gdf = gpd.GeoDataFrame(geometry=[polygons])
    else:
        gdf = gpd.GeoDataFrame(geometry=list(polygons))
    if gdf.crs is not None and not gdf.crs.equals('EPSG:4326'):
        gdf = gdf.to_crs('EPSG:4326')
    if len(gdf) == 0:
        raise ValueError("No polygons to process.")
    if not gdf.geom_type.isin(['Polygon', 'MultiPolygon']).all():
        raise ValueError("Only Polygon and MultiPolygon geometries are supported.")
    if not gdf.is_valid.all():
        gdf = gdf.copy()
        gdf['geometry'] = gdf.make_valid()
    return gdf

# Function to bring a -180..180 geometry into the longitude convention of the data
def _geom_to_data_convention(geom, lon_max):
    """
    For data on a 0..360 grid, moves the western-hemisphere part of a -180..180 geometry
    by +360 degrees, so that geometry and cells share one coordinate frame.
    """
    _, shapely = _import_vector()
    if lon_max <= 180:
        return geom
    from shapely.affinity import translate
    west = shapely.intersection(geom, shapely.box(-180.0, -90.0, 0.0, 90.0))
    east = shapely.intersection(geom, shapely.box(0.0, -90.0, 180.0, 90.0))
    return shapely.union(east, translate(west, xoff=360.0))

# Function to compute the coverage fraction of the cells overlapped by one geometry
def _coverage(lat, lon, lat_edges, lon_edges, geom):
    """
    Computes, for the cells inside the bounding box of geom, the fraction of each cell
    covered by geom, measured in the lon/lat plane.
    :return: (lat_idx, lon_idx, frac) with integer index arrays into the original lat/lon
             order and a 2-D float array (len(lat_idx), len(lon_idx)); empty arrays if
             the geometry does not overlap the grid
    """
    _, shapely = _import_vector()
    xmin, ymin, xmax, ymax = geom.bounds
    # Cells (in sorted order) whose edges overlap the geometry's bounding box
    lat_order = np.argsort(lat)
    lon_order = np.argsort(lon)
    s_lat_lo, s_lat_hi = lat_edges[:-1], lat_edges[1:]
    s_lon_lo, s_lon_hi = lon_edges[:-1], lon_edges[1:]
    i_sel = np.where((s_lat_hi > ymin) & (s_lat_lo < ymax))[0]
    j_sel = np.where((s_lon_hi > xmin) & (s_lon_lo < xmax))[0]
    if i_sel.size == 0 or j_sel.size == 0:
        return np.array([], int), np.array([], int), np.zeros((0, 0))
    # One box per candidate cell, then exact fractions for the boundary cells only
    x0, y0 = np.meshgrid(s_lon_lo[j_sel], s_lat_lo[i_sel])
    x1, y1 = np.meshgrid(s_lon_hi[j_sel], s_lat_hi[i_sel])
    boxes = shapely.box(x0, y0, x1, y1)
    shapely.prepare(geom)
    inside = shapely.contains_properly(geom, boxes)
    touched = shapely.intersects(geom, boxes) & ~inside
    frac = inside.astype('float64')
    if touched.any():
        part = shapely.intersection(boxes[touched], geom)
        frac[touched] = shapely.area(part) / shapely.area(boxes[touched])
    return lat_order[i_sel], lon_order[j_sel], np.clip(frac, 0.0, 1.0)

# Function to prepare the cell edges of a lat/lon grid
def _grid_edges(da, lat_name, lon_name):
    for d in (lat_name, lon_name):
        if d not in da.dims:
            raise ValueError(f"'{d}' is not a dimension of the data; dims are {tuple(da.dims)}.")
    lat = da[lat_name].values.astype('float64')
    lon = da[lon_name].values.astype('float64')
    lat_edges = _cell_edges(np.sort(lat), -90.0, 90.0)
    lon_edges = _cell_edges(np.sort(lon))
    return lat, lon, lat_edges, lon_edges

# Function to compute the coverage fraction of every grid cell by a set of polygons
def coverage_fraction(
    da,
    polygons,
    layer=None,
    lat_name='lat',
    lon_name='lon',
):
    """
    Computes the fraction (0 to 1) of every grid cell covered by the union of a set of
    polygons. Fractions are exact areas of intersection in the lon/lat plane (as in
    exactextract), so a cell half covered by a polygon gets 0.5; within one cell the
    difference from the fraction of true surface area is negligible for typical grids.
    :param da: xarray.DataArray or Dataset with lat and lon dimensions (only the grid is used)
    :param polygons: file path (any format geopandas reads), GeoDataFrame, GeoSeries,
                     shapely geometry or list of geometries; re-projected to EPSG:4326
                     if it carries another CRS
    :param layer: optional layer name when polygons is a multi-layer file
    :param lat_name: string representing the name of the latitude dimension (default 'lat')
    :param lon_name: string representing the name of the longitude dimension (default 'lon')
    :return: returns an xarray.DataArray 'coverage_fraction' with dims (lat, lon)
    """
    _, shapely = _import_vector()
    gdf = _read_polygons(polygons, layer)
    lat, lon, lat_edges, lon_edges = _grid_edges(da, lat_name, lon_name)
    geom = shapely.union_all(gdf.geometry.values)
    geom = _geom_to_data_convention(geom, float(np.nanmax(lon)))
    frac = np.zeros((lat.size, lon.size))
    i_idx, j_idx, f = _coverage(lat, lon, lat_edges, lon_edges, geom)
    if i_idx.size:
        frac[np.ix_(i_idx, j_idx)] = f
    return xr.DataArray(
        frac, dims=(lat_name, lon_name),
        coords={lat_name: da[lat_name], lon_name: da[lon_name]},
        name='coverage_fraction',
        attrs={'units': '1', 'long_name': 'fraction of the grid cell covered by the polygons'},
    )

# Function to mask (and optionally crop) gridded data to a set of polygons
def clip_to_polygons(
    da,
    polygons,
    layer=None,
    all_touched=True,
    min_fraction=None,
    crop=True,
    lat_name='lat',
    lon_name='lon',
):
    """
    Masks gridded data outside a set of polygons and, by default, crops it to their
    bounding box. Cells are kept according to one of three rules:
      - all_touched=True (default): every cell the polygons touch, as in rgeoproc
        nc_clip and GDAL -wo CUTLINE_ALL_TOUCHED;
      - all_touched=False: cells whose centre lies inside the polygons (the usual
        rasterisation rule);
      - min_fraction=f: cells covered by at least a fraction f (0 < f <= 1), which
        overrides all_touched.
    Other dimensions (e.g. time) are kept and dask-backed data stay lazy.
    :param da: xarray.DataArray or Dataset with lat and lon dimensions
    :param polygons: see coverage_fraction
    :param layer: optional layer name when polygons is a multi-layer file
    :param all_touched: bool, see above (default True)
    :param min_fraction: optional float in (0, 1], see above (default None)
    :param crop: bool indicating whether to crop to the rows and columns that keep at
                 least one cell (default True)
    :param lat_name: string representing the name of the latitude dimension (default 'lat')
    :param lon_name: string representing the name of the longitude dimension (default 'lon')
    :return: returns da masked outside the polygons (missing values), cropped if crop
    """
    _, shapely = _import_vector()
    if min_fraction is not None and not 0 < min_fraction <= 1:
        raise ValueError(f"min_fraction must be in (0, 1]; got {min_fraction}.")
    frac = coverage_fraction(da, polygons, layer=layer, lat_name=lat_name, lon_name=lon_name)
    if min_fraction is not None:
        keep = frac >= min_fraction - 1e-12
    elif all_touched:
        keep = frac > 0
    else:
        gdf = _read_polygons(polygons, layer)
        geom = _geom_to_data_convention(shapely.union_all(gdf.geometry.values), float(da[lon_name].max()))
        shapely.prepare(geom)
        lon2d, lat2d = np.meshgrid(da[lon_name].values, da[lat_name].values)
        keep = xr.DataArray(shapely.contains_xy(geom, lon2d, lat2d), dims=frac.dims, coords=frac.coords)
    if not bool(keep.any()):
        raise ValueError("The polygons do not overlap any grid cell under the chosen rule.")
    out = da.where(keep)
    if crop:
        rows = np.where(keep.any(lon_name).values)[0]
        cols = np.where(keep.any(lat_name).values)[0]
        out = out.isel({lat_name: slice(rows.min(), rows.max() + 1),
                        lon_name: slice(cols.min(), cols.max() + 1)})
    return out

# Function to compute zonal statistics of gridded data over polygons
def zonal_stats(
    da,
    polygons,
    stats=('mean',),
    weights='area',
    id_column=None,
    layer=None,
    min_fraction=0.0,
    lat_name='lat',
    lon_name='lon',
    verbose=False,
):
    """
    Summarises a gridded field over each polygon (country, basin, administrative unit),
    for every step of its other dimensions (e.g. a time series per region). Cells
    partly covered by a polygon count in proportion to their covered fraction, computed
    exactly (see coverage_fraction), so small regions on coarse grids are handled without
    the bias of centre-in-polygon masks.
    Statistics (cells with missing values are skipped; c is the covered fraction of a
    cell and a its area from cell_area):
      - 'mean': weighted mean, weights c*a (weights='area') or c (weights='coverage')
      - 'std':  weighted standard deviation with the same weights
      - 'sum':  sum of value*c, i.e. the polygon's share of each cell's value (use it
                for quantities already per cell, such as population counts)
      - 'min', 'max': over the cells with c > min_fraction
      - 'count': sum of c over valid cells (an equivalent number of cells)
      - 'area':  sum of c*a over valid cells, in km2 (the valid area of the polygon)
    :param da: xarray.DataArray with lat and lon dimensions
    :param polygons: file path, GeoDataFrame, GeoSeries, shapely geometry or list of
                     geometries (see coverage_fraction)
    :param stats: sequence of statistic names from the list above (default ('mean',))
    :param weights: 'area' (covered area, the default and right choice on lat/lon grids)
                    or 'coverage' (covered fraction only, as exactextract and rgeoproc
                    nc_zonal_stats do)
    :param id_column: optional string naming the column of polygons that labels the
                      regions (default None, the GeoDataFrame index)
    :param layer: optional layer name when polygons is a multi-layer file
    :param min_fraction: float in [0, 1); cells covered by this fraction or less are
                         ignored (default 0.0, every touched cell counts)
    :param lat_name: string representing the name of the latitude dimension (default 'lat')
    :param lon_name: string representing the name of the longitude dimension (default 'lon')
    :param verbose: bool indicating whether to print progress (default False)
    :return: returns an xarray.Dataset with one variable per statistic and a 'region'
             dimension in place of lat and lon (labels from id_column or the index).
             Regions that do not overlap the grid get missing values. Use
             .to_dataframe() for a table.
    """
    _, shapely = _import_vector()
    if not isinstance(da, xr.DataArray):
        raise TypeError("zonal_stats expects a DataArray; select a variable of the Dataset first.")
    stats = (stats,) if isinstance(stats, str) else tuple(stats)
    bad = [s for s in stats if s not in _VALID_STATS]
    if bad:
        raise ValueError(f"Unsupported stats {bad}. Valid values: {_VALID_STATS}.")
    if weights not in ('area', 'coverage'):
        raise ValueError(f"weights='{weights}' is not supported. Use 'area' or 'coverage'.")
    if not 0 <= min_fraction < 1:
        raise ValueError(f"min_fraction must be in [0, 1); got {min_fraction}.")

    gdf = _read_polygons(polygons, layer)
    labels = gdf[id_column].to_numpy() if id_column is not None else gdf.index.to_numpy()
    lat, lon, lat_edges, lon_edges = _grid_edges(da, lat_name, lon_name)
    lon_max = float(np.nanmax(lon))
    area_km2 = cell_area(da, unit='km2', lat_name=lat_name, lon_name=lon_name)
    dims = (lat_name, lon_name)

    # Processing each region on the sub-grid of its bounding box
    results = []
    empty = []
    for k, geom in enumerate(gdf.geometry.values):
        geom = _geom_to_data_convention(geom, lon_max)
        i_idx, j_idx, frac = _coverage(lat, lon, lat_edges, lon_edges, geom)
        if i_idx.size:
            frac = np.where(frac > min_fraction, frac, 0.0)
        if i_idx.size == 0 or not frac.any():
            empty.append(labels[k])
            results.append(None)
            continue
        sub = da.isel({lat_name: i_idx, lon_name: j_idx})
        c = xr.DataArray(frac, dims=dims, coords={lat_name: sub[lat_name], lon_name: sub[lon_name]})
        a = area_km2.isel({lat_name: i_idx, lon_name: j_idx})
        w = c * a if weights == 'area' else c
        valid = sub.notnull()
        covered = sub.where(c > 0)
        out = {}
        for s in stats:
            if s == 'mean':
                out[s] = field_mean(sub, weights=w, lat_name=lat_name, lon_name=lon_name)
            elif s == 'std':
                out[s] = sub.weighted(w).std(dim=dims, skipna=True)
            elif s == 'sum':
                out[s] = (sub * c).sum(dim=dims, skipna=True, min_count=1)
            elif s == 'min':
                out[s] = covered.min(dim=dims, skipna=True)
            elif s == 'max':
                out[s] = covered.max(dim=dims, skipna=True)
            elif s == 'count':
                out[s] = (c * valid).sum(dim=dims)
            elif s == 'area':
                out[s] = (c * a * valid).sum(dim=dims)
        results.append(xr.Dataset(out))
        if verbose: print(f"    ... region {labels[k]}: {int((frac > 0).sum())} cells")

    if all(r is None for r in results):
        raise ValueError("None of the polygons overlaps the grid.")
    if empty:
        warnings.warn(f"{len(empty)} region(s) do not overlap the grid and get missing values: {list(empty)[:10]}")
    template = next(r for r in results if r is not None)
    filler = xr.full_like(template, np.nan, dtype='float64')
    ds = xr.concat([r if r is not None else filler for r in results], dim='region',
                   coords='minimal', compat='override')
    ds = ds.assign_coords(region=('region', labels))
    for s in stats:
        ds[s].attrs = dict(da.attrs) if s in ('mean', 'std', 'sum', 'min', 'max') else {}
        ds[s].attrs['cell_methods'] = f"area: {s}"
    if 'area' in stats:
        ds['area'].attrs.update(units='km2', long_name='valid covered area')
    if 'count' in stats:
        ds['count'].attrs.update(units='1', long_name='equivalent number of valid cells')
    ds.attrs['zonal_weights'] = weights
    return ds
