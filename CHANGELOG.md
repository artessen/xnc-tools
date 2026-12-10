# Changelog

## 0.1.0 (unreleased)

First public release, from the JRC internal modules `aux_readnc.py` and `aux_plots.py`.

- `read_nc_xr` and `id_dekad` in `xnc_tools`, `plot1xr`, `plotPanel`, `custom_cmap` and `alpha_cmap` in `xnc_tools.plots` (optional `plots` extra).
- New `write_nc_xr`: compressed, CF-attributed NetCDF-4 writer (zlib, float32 option, CF coordinate attributes, no `_FillValue` on coordinates, time units and calendar, history line, overwrite protection), replacing the encoding blocks repeated across the JRC drought modules.
- New `cell_area` (exact spherical cell areas from cell edges, generalising `cellArea` of the tracking modules without the `rioxarray` dependency), `field_mean` (area-weighted spatial mean) and `match_grid` (nearest-neighbour grid matching, from `_sanitise_grid` of the tracking modules).
- New `extract_points` (from rgeoproc `interp_raster_to_points`): nearest or bilinear values at points from lon/lat lists or a GeoDataFrame, keeping time, adapting the longitude convention, with a distance tolerance.
- New `xnc_tools.vector` module (optional `vector` extra, geopandas and shapely), from rgeoproc `nc_clip` and `nc_zonal_stats`: `coverage_fraction` (exact partial-cell coverage), `clip_to_polygons` (all-touched, centre or minimum-fraction rules, crop) and `zonal_stats` (area- or coverage-weighted mean and std, sum, min, max, count and valid area per region, lazy with dask).
- `read_nc_xr` accepts `centered` as an alias of `centred`, and `resolve_centred` resolves the two.
- `read_nc_xr(min_count=...)` is now honoured for dekad aggregation too, so all-missing dekads can stay missing instead of summing to 0.
- `scipy` is a core dependency: xarray needs it for interpolation at points (`extract_points(method="linear")`) and cartopy for rendering maps.
- New `find_axes` (from `get_dim_names` of the tracking modules, extended to `standard_name` and `units`). `read_nc_xr` uses it as a fallback after its name-based renaming.
- `id_dekad` no longer warns about an undetected calendar for numpy `datetime64` times, which are proleptic Gregorian by definition. Dekad IDs are unchanged.
- `plot_regions_on_map` fixed and included. The internal version used `geopandas` and `shapely` without importing them (a `NameError` at every call) and downloaded Natural Earth data each time. It is now built on cartopy and matplotlib only (cached Natural Earth data, no new dependency), accepts both `[lon1, lon2, lat1, lat2]` and `[[lon1, lon2, lat1, lat2], ...]` values, validates the boxes, draws edges that follow parallels and meridians on any projection, takes optional projection, extent, styling and save arguments, and returns the figure instead of calling `plt.show()`.
