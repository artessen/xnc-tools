# Changelog

## 0.1.0 (unreleased)

First public release, from the JRC internal modules `aux_readnc.py` and `aux_plots.py`.

- `read_nc_xr` and `id_dekad` in `xnc_tools`, `plot1xr`, `plotPanel`, `custom_cmap` and `alpha_cmap` in `xnc_tools.plots` (optional `plots` extra).
- `id_dekad` no longer warns about an undetected calendar for numpy `datetime64` times, which are proleptic Gregorian by definition. Dekad IDs are unchanged.
- `plot_regions_on_map` fixed and included. The internal version used `geopandas` and `shapely` without importing them (a `NameError` at every call) and downloaded Natural Earth data each time. It is now built on cartopy and matplotlib only (cached Natural Earth data, no new dependency), accepts both `[lon1, lon2, lat1, lat2]` and `[[lon1, lon2, lat1, lat2], ...]` values, validates the boxes, draws edges that follow parallels and meridians on any projection, takes optional projection, extent, styling and save arguments, and returns the figure instead of calling `plt.show()`.
