# Changelog

## 1.2.0 (2026-12-23)

- New `timeline_panel(fig, rect, events, now)`: a vertical time axis of dated events, revealed up to `now` with a progress bar on the axis, label positions computed once and pushed apart where events are close so that they stay fixed between frames, and highlighted events in the accent colour. Checked by rebuilding frames of the 2026 drought video (final frame and three dekads) from its recipe: identical to the reference renders except for box corners and one call-out that `keep_out` now moves off the date label.
- The example notebook and the README frame show the timeline.

## 1.1.0 (2026-12-23)

Plotting, to compose multi-map figures and videos such as the 2026 drought animation:

- New `map_layer(ax, da, ...)` draws one field into an existing cartopy axes; `plot1xr` and `plotPanel` draw through it with unchanged signatures, and `plot1xr` accepts `ax=` to draw one static map into a prepared axes.
- `plot1xr` and `plotPanel`: `method='imshow' | 'pcolormesh'` (default unchanged), `recentre=True` for 0-360 longitudes, `clip=(lo, hi)`, `mask=`, and `levels`/`colors` for classified maps with classes of unequal width. Automatic colour limits ignore +-inf, and `levels`/`colors` fold +-inf into the end classes.
- `extent='global'` and the extent applied after the data are drawn: `pcolormesh` autoscales the view to the data, which cropped a global Equal Earth frame to the data's latitudes when the extent was set first. (The crop could not be reproduced with the previous `imshow`-only `plot1xr`.)
- New `class_cmap`, `class_colorbar` and the display preset `STANDARDISED_INDEX_CLASSES`; `map_canvas`, `add_header`, `add_footer`, `get_style`, `style_map_axes`, `style_colorbar` with `'dark'` and `'light'` styles; `draw_boxes` (now used by `plot_regions_on_map`); `callout` with automatic placement inside the figure and outside keep-out rectangles; `land_mask`, `box_mask`, `combine_masks`, `recentre_lon`; `step_label` for dekads, months and days; `composite_by_region` for spatial mosaics of time slices; `render_frames` (parallel, joblib) and `assemble_video` (H.264 through the system `ffmpeg`).
- `joblib` added to the `plots` extra (used by `render_frames`).
- Example notebook `examples/01_composed_maps_and_video.ipynb` (synthetic data) and an example frame in the README.
- Checked by rebuilding five frames of the 2026 drought animation with these functions: identical to the reference renders within anti-aliasing (at most 9 of 255 levels on 0.01 % of pixels).

## 1.0.0 (2026-12-14)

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
