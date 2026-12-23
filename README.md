# xnc-tools

[![tests](https://github.com/artessen/xnc-tools/actions/workflows/ci.yml/badge.svg)](https://github.com/artessen/xnc-tools/actions/workflows/ci.yml)
[![License: EUPL-1.2](https://img.shields.io/badge/License-EUPL--1.2-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25194800.svg)](https://doi.org/10.5281/zenodo.25194800)

**Analysis-ready NetCDF for xarray, in one call.** `xnc-tools` reads one or many NetCDF files into an `xarray.Dataset` with canonical `(time, lat, lon)` names, a decoded time axis and sorted coordinates, and then optionally subsets it in space and time, aggregates it in time (including the 10-day **dekads** used in drought monitoring), re-centres the longitudes between the 0 to 360 and -180 to 180 conventions, and regrids it. `write_nc_xr` writes results back as compressed, CF-compliant NetCDF-4, and a small set of grid utilities computes exact cell areas, area-weighted spatial means and nearest-neighbour grid matching. Station values come out with `extract_points`, and an optional vector module clips grids to polygons and computes zonal statistics (a time series per country or basin) with exact partial-cell coverage. An optional plotting module turns the result into publication-ready maps, panels and animations with cartopy.

It is the data layer of [`xnc-drought`](https://github.com/artessen/xnc-drought), a parallel engine for standardised drought indices (SPI, SPEI, SSMI, SQI), and is published on its own because the same reading problems come up in almost any gridded climate workflow.

## Contents

- [Why xnc-tools](#why-xnc-tools)
- [Provenance](#provenance)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reading data with `read_nc_xr`](#reading-data-with-read_nc_xr)
- [Writing data with `write_nc_xr`](#writing-data-with-write_nc_xr)
- [Grid utilities](#grid-utilities)
- [Values at stations: `extract_points`](#values-at-stations-extract_points)
- [Polygons: clipping and zonal statistics](#polygons-clipping-and-zonal-statistics)
- [Dekads and `id_dekad`](#dekads-and-id_dekad)
- [Maps, panels and animations](#maps-panels-and-animations)
- [Working with large data](#working-with-large-data)
- [Known limitations](#known-limitations)
- [Testing](#testing)
- [Citing](#citing)
- [Licence and disclaimer](#licence-and-disclaimer)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

## Why xnc-tools

Gridded products from different providers rarely agree on the small things: ERA5 from the CDS names its axes `valid_time`, `latitude` and `longitude` and stores latitudes from north to south on a 0 to 360 grid, other products use `x`/`y` or `lat`/`lon` with ascending latitudes on -180 to 180, and calendars range from proleptic Gregorian to `noleap` and `360_day` in climate model output. Every analysis then starts with the same twenty lines of boilerplate, and those lines are where half-cell offsets, flipped latitude slices and silently empty subsets come from.

`read_nc_xr` replaces that boilerplate with one function that always applies the same steps in the same order, fails loudly when a request cannot be honoured (an empty slice, a bounding box in the wrong longitude convention, an unknown aggregation function), and stays lazy, so the data are only read when they are needed.

## Provenance

`xnc-tools` was developed by Arthur Hrast Essenfelder, Scientific Project Officer at the European Commission's Joint Research Centre (JRC), Disaster Risk Management Unit, as part of the scientific work supporting the Copernicus Emergency Management Service (CEMS) European and Global Drought Observatories (EDO and GDO). It is the input layer of the [`xnc-drought`](https://github.com/artessen/xnc-drought) engine that was used to validate operational drought indicators of EDO and GDO.

This is a research tool. It is not the operational EDO/GDO production chain, and the official EDO/GDO products should be obtained from the observatories themselves.

## Installation

The package requires Python 3.10 or later.

```bash
# Core (numpy, scipy, xarray, dask, netCDF4, h5netcdf)
pip install "git+https://github.com/artessen/xnc-tools.git"

# Reader and plotting (adds matplotlib, cartopy, seaborn)
pip install "xnc-tools[plots] @ git+https://github.com/artessen/xnc-tools.git"

# Reader and polygon tools (adds geopandas, shapely)
pip install "xnc-tools[vector] @ git+https://github.com/artessen/xnc-tools.git"

# Everything, including cftime for non-standard calendars
pip install "xnc-tools[all] @ git+https://github.com/artessen/xnc-tools.git"
```

With conda, install the heavy dependencies from conda-forge first and the package on top:

```bash
conda install -c conda-forge xarray scipy dask netcdf4 h5netcdf cftime cartopy seaborn geopandas
pip install --no-deps "git+https://github.com/artessen/xnc-tools.git"
```

For development:

```bash
git clone https://github.com/artessen/xnc-tools.git
cd xnc-tools
pip install -e ".[test,plots,vector]"
pytest
```

## Quick start

```python
from xnc_tools import read_nc_xr

# Daily ERA5 precipitation over Italy, 1991-2020, summed into dekads,
# on a -180..180 grid regardless of how the file stores longitudes
ds = read_nc_xr(
    "era5_tp_daily_*.nc",
    tbox=["1991-01-01", "2020-12-31"],
    bbox=[6.5, 18.8, 36.4, 47.2],
    centred="atlantic",
    agg_freq="dekad",
    agg_fun="sum",
)
tp = ds["tp"]          # dims: (time, lat, lon), still lazy
tp = tp.load()         # read it when you need it
```

```python
from xnc_tools.plots import plot1xr

fig = plot1xr(
    tp.mean("time"),
    title="Mean dekadal precipitation (mm)",
    cmap="Blues",
    draw_coastlines=True,
    draw_country_borders=True,
    extent=[6.5, 18.8, 36.4, 47.2],
)
```

## Reading data with `read_nc_xr`

```python
read_nc_xr(
    file,                 # path, glob pattern, or list of paths
    tbox=None,            # [start, end], e.g. ["2020-01-01", "2024-12-31"]
    bbox=None,            # [lon1, lon2, lat1, lat2]
    decode_time=True,
    agg_freq=None,        # pandas offset alias ("D", "MS", "YS", ...) or "dekad"
    agg_fun=None,         # count | sum | mean | median | min | max | std | var
    min_count=None,       # for sum/count: minimum valid values per period
    out_dim=None,         # [nlon, nlat] of the target grid
    res_method="linear",  # interpolation method passed to xarray.interp
    extrapolate=False,
    endpoint=False,
    centred=None,         # "atlantic" (-180..180) or "pacific" (0..360); alias: centered
    chunk_dim=None,       # e.g. ["time"] or ["lat", "lon"]
    chunk_size=None,      # one integer per entry of chunk_dim
    engine=None,          # netcdf4 | h5netcdf | scipy | zarr | None (auto)
    load=False,
)
```

### The processing chain

The operations below always run in this order, whatever combination of arguments is given. Knowing the order matters, because, for instance, longitudes are subset only after they have been re-centred, and regridding happens after aggregation.

1. **Open** the file(s) with `xr.open_mfdataset(combine="by_coords", chunks="auto")`, so many files behave as one lazy dataset.
2. **Re-chunk** if `chunk_dim` is given.
3. **Rename** dimensions to canonical names: `longitude`, `long`, `x` become `lon`, `latitude` and `y` become `lat`, and `valid_time`, `tim`, `t` become `time`. Any canonical name still missing is then looked up in the CF metadata with `find_axes` (see below), so dimensions such as `nav_lat` or `XTIME` are recognised from their `standard_name` or `units`. A rename is skipped when the canonical name already exists.
4. **Decode time** from the CF metadata (datetime64 or cftime), then re-attach `long_name` and `axis` attributes.
5. **Sort** along `lat`, `lon` and `time`. Latitudes stored north to south become ascending, so `bbox` slices always work.
6. **Subset latitude and time** with `bbox[2:4]` and `tbox`.
7. **Aggregate in time** with `agg_freq` and `agg_fun`.
8. **Re-centre longitudes** if `centred` is given, and sort again.
9. **Subset longitude** with `bbox[0:2]`, checked against the (possibly re-centred) longitude convention.
10. **Regrid** to `out_dim` cells over `bbox` (or over the data extent when `bbox` is not given).
11. **Final sort**, re-attach the global attributes of the source, and load into memory if `load=True`.

### Spatial and temporal subsetting

`bbox` is `[lon1, lon2, lat1, lat2]` with `lon1 < lon2` and `lat1 < lat2`. Bounds are inclusive, as in `xarray.Dataset.sel` with slices. If the bounding box and the data use different longitude conventions (for example negative longitudes against a 0 to 360 grid) the function raises an error that names the `centred` value to use, rather than returning an empty or partial domain.

`tbox` is `[start, end]` in any form `xarray` accepts for time slicing (ISO strings, `datetime`, `cftime` objects). An empty result raises an error.

### Temporal aggregation

Any pandas offset alias accepted by `xarray.Dataset.resample` can be given as `agg_freq`, for example `"MS"` for monthly totals stamped at the start of the month, or `"YS"` for annual values. `agg_fun` names the reducer. For `sum` and `count`, `min_count` sets the minimum number of valid values a period needs to produce a non-missing result (dekads included), which keeps a month with one valid day from turning into a near-zero total. Without it, xarray returns 0 for a period whose values are all missing.

```python
# Monthly precipitation totals, requiring at least 25 valid days per month
monthly = read_nc_xr("tp_daily.nc", agg_freq="MS", agg_fun="sum", min_count=25)

# Annual maxima of daily maximum temperature
txx = read_nc_xr("tmax_daily.nc", agg_freq="YS", agg_fun="max")
```

The special value `agg_freq="dekad"` aggregates into dekads (see [Dekads](#dekads-and-id_dekad)). Each dekad is time-stamped with the first observed time step that falls inside it.

### Longitude re-centring

`centred="atlantic"` (also accepted as `centered="atlantic"`) converts 0 to 360 longitudes into -180 to 180 (Greenwich at the centre, the usual choice for Europe and Africa). `centred="pacific"` converts -180 to 180 into 0 to 360 (the antimeridian at the centre, convenient for the Pacific). Coordinate attributes are preserved and the axis is re-sorted.

### Regridding

`out_dim=[nlon, nlat]` interpolates onto a regular grid of `nlon` by `nlat` points spanning `bbox`. The interpolation is `xarray.interp` with `res_method` (`"linear"` by default, `"nearest"` also useful for categorical fields). `endpoint=False` (default) produces grids over the half-open interval, as `numpy` and `xarray` do. `endpoint=True` covers the closed interval, which is the CDO convention. Mixing the two conventions between datasets produces a half-cell shift, so pick one and keep it. With `extrapolate=False` (default) target points outside the source grid are missing values.

Regridding here is interpolation, not conservative remapping. For fluxes and totals (precipitation, radiation) where the area integral must be preserved, use conservative regridding with xESMF or `cdo remapcon` instead.

### Recognising axes from CF metadata: `find_axes`

`find_axes(ds)` returns `{"time": ..., "lat": ..., "lon": ...}`, identifying each dimension from its CF `standard_name` (`time`, `latitude`, `longitude`), then its `units` (`degrees_north`, `degrees_east`, or a `<unit> since <date>` time unit), then, for time only, `axis="T"`. It accepts a dataset or a file path. `axis="X"`/`"Y"` alone is deliberately ignored, because projected grids use it on coordinates that are not longitudes and latitudes.

```python
from xnc_tools import find_axes
find_axes("ocean_model_output.nc")   # {'time': 'time_counter', 'lat': 'nav_lat', 'lon': 'nav_lon'}
```

### Chunking and engines

Files are opened with `chunks="auto"`. To control the chunk layout, for example to put the whole time series of a pixel in one chunk before a per-pixel operation, pass `chunk_dim` and `chunk_size`:

```python
# Full time axis in one chunk, 100 x 100 spatial tiles
ds = read_nc_xr("spei_inputs.nc", chunk_dim=["time", "lat", "lon"], chunk_size=[-1, 100, 100])
```

`engine` is passed to `xarray`. Leaving it as `None` lets `xarray` choose. `h5netcdf` is often faster on NetCDF4/HDF5 files and is installed as a dependency.

### What the output looks like

The result is a lazy `xarray.Dataset` (unless `load=True`) whose variables use `(time, lat, lon)` dimensions in ascending order, with the global attributes of the source file kept. Variable-level attributes survive subsetting, re-centring and sorting. Whether they survive `resample`, `groupby` and `interp` depends on the operation and on the `xarray` version and its `keep_attrs` option, so check units after an aggregation before relying on them downstream.

## Writing data with `write_nc_xr`

`write_nc_xr` is the counterpart of `read_nc_xr`. It writes a `Dataset` or `DataArray` to NetCDF-4 with the settings that are easy to forget:

- zlib compression (`complevel=5` by default) of every data variable,
- floating-point variables stored as `float32` (`dtype="float32"`, or `None` to keep the in-memory type), which halves the size of `float64` data,
- CF attributes (`standard_name`, `long_name`, `units`, `axis`) on `lon`, `lat` and `time` where missing, which CDO and GIS tools need to recognise the grid,
- no `_FillValue` on coordinates, which CF does not allow,
- optional time `units` and `calendar` on disk, extra global attributes, and a timestamped line in the CF `history` attribute,
- no silent overwrite: an existing file raises `FileExistsError` unless `overwrite=True`.

Dask-backed data are written chunk by chunk without being loaded into memory first.

```python
from xnc_tools import read_nc_xr, write_nc_xr

monthly = read_nc_xr("tp_daily_*.nc", agg_freq="MS", agg_fun="sum", min_count=25)
write_nc_xr(
    monthly, "tp_monthly.nc",
    time_units="days since 1970-01-01",
    attrs={"source": "ERA5 daily totals aggregated with xnc-tools"},
)

# A DataArray needs a name, either its own or var_name
write_nc_xr(spi03, "spi03.nc", var_name="spi03", overwrite=True)
```

## Grid utilities

Three helpers for regular latitude/longitude grids, all working on `DataArray` or `Dataset` objects with `lat` and `lon` coordinates (other names can be passed with `lat_name` and `lon_name`).

### `cell_area`: exact area of every grid cell

```python
from xnc_tools import cell_area

area = cell_area(ds, unit="km2")        # DataArray (lat, lon), units "km2"; also "m2" or "ha"
drought_area = area.where(spi03 < -1).sum(["lat", "lon"])   # area in drought per time step
```

The area of a cell on a sphere of radius $R$ is

$$A = R^2 \, \Delta\lambda \, \left[\sin\varphi_{N} - \sin\varphi_{S}\right]$$

with $\Delta\lambda$ the cell width in radians and $\varphi_{N}$, $\varphi_{S}$ the latitudes of its northern and southern edges. Edges are taken halfway between neighbouring cell centres and clipped to $\pm 90^\circ$, so unevenly spaced latitudes (for example Gaussian grids) are handled, and the areas of a global grid add up to $4 \pi R^2$. The default radius is 6371.0 km (`radius_km`).

### `field_mean`: area-weighted spatial mean

```python
from xnc_tools import field_mean

europe_spi = field_mean(spi03.sel(lat=slice(35, 72), lon=slice(-25, 45)))   # time series
```

`field_mean` averages over `lat` and `lon`, weighting each cell by its area, as CDO `fldmean` does. Missing cells drop out together with their weights, so a masked field (land only, a country) is averaged over its valid cells. `weights="coslat"` uses the cosine of latitude instead, `weights=None` gives an unweighted mean, and any `DataArray` of weights can be passed. Unweighted means over large latitude ranges overweight the high latitudes, which is the usual reason to use this function.

### `match_grid`: snap a layer onto a reference grid

```python
from xnc_tools import match_grid

mask_on_spei_grid = match_grid(land_sea_mask, spei)
```

Layers that should share a grid often differ in small ways: coordinates that disagree in the seventh decimal, a duplicated row, reversed latitudes, or a slightly larger extent. `match_grid` casts the coordinates to `float64`, drops duplicates, sorts, and reindexes onto the reference `lat`/`lon` by nearest neighbour within a tolerance (half the smallest reference spacing by default). Target cells with no source within the tolerance become missing values. It does not change the resolution: for that, use `read_nc_xr(out_dim=...)`, xESMF or CDO.

## Values at stations: `extract_points`

`extract_points` pulls a gridded field at point locations, for comparison with station records or for site time series. Every other dimension (for example time) is kept, and the result has a `point` dimension that converts directly into a table.

```python
from xnc_tools import read_nc_xr, extract_points

spei = read_nc_xr("spei03_*.nc")["spei"]
sites = extract_points(spei, lon=[12.50, 2.35], lat=[41.90, 48.86], names=["Rome", "Paris"])
table = sites.to_pandas()          # rows: time, columns: Rome, Paris

# From a GeoDataFrame of stations, in any CRS, labelled by a column
stations = extract_points(spei, points=gauges_gdf, name_column="station_id", tolerance=0.3)
```

With `method="nearest"` (default) each point takes the value of the cell whose centre is closest, and the centre is returned as `cell_lon`/`cell_lat` so the match can be checked. `tolerance` (degrees) leaves points too far from any cell centre missing, which catches stations outside the domain. With `method="linear"` values are interpolated bilinearly between the four surrounding centres. Point longitudes are converted to the convention of the data, so -180 to 180 points work on 0 to 360 grids and the other way round.

Nearest-neighbour extraction returns the value of the selected cell even if it is missing, for example a coastal station whose nearest cell is sea. Linear interpolation returns a missing value whenever one of the four surrounding cells is missing.

## Polygons: clipping and zonal statistics

The `xnc_tools.vector` module needs the `vector` extra (geopandas and shapely). Polygons can be a file path (any format geopandas reads, with `layer` for multi-layer files), a `GeoDataFrame`, a `GeoSeries`, a shapely geometry or a list of geometries. They are re-projected to EPSG:4326 if needed, invalid geometries are repaired, and the polygons and the grid are matched whichever longitude convention the data use.

```python
from xnc_tools.vector import coverage_fraction, clip_to_polygons, zonal_stats
```

### Coverage fractions

Everything in the module rests on one quantity: the fraction of each grid cell covered by a polygon, computed as the exact area of intersection between the cell and the polygon in the lon/lat plane (the approach of exactextract). A cell half inside a border gets 0.5, not 0 or 1, which matters for small regions on coarse grids, where centre-in-polygon masks can miss a country entirely. `coverage_fraction(da, polygons)` returns these fractions for the union of the polygons as a `(lat, lon)` array.

### `clip_to_polygons`

```python
italy = clip_to_polygons(spei, "italy.gpkg")              # mask + crop to the bounding box
italy_centres = clip_to_polygons(spei, italy_gdf, all_touched=False)
italy_mostly = clip_to_polygons(spei, italy_gdf, min_fraction=0.5)
```

Cells outside the polygons become missing values, and the result is cropped to the rows and columns that keep data (`crop=False` keeps the full grid). Three rules decide which cells are kept: every cell the polygons touch (`all_touched=True`, the default, as in rgeoproc and GDAL), cells whose centre falls inside (`all_touched=False`), or cells covered by at least a given fraction (`min_fraction`). Dask-backed data stay lazy.

### `zonal_stats`

```python
import geopandas as gpd
basins = gpd.read_file("basins.gpkg")

out = zonal_stats(spei, basins, stats=("mean", "min", "area"), id_column="basin_id")
df = out.to_dataframe()            # one row per (region, time)
out["mean"].sel(region="Po")       # SPEI-3 time series of one basin
```

The result is a `Dataset` with one variable per statistic and a `region` dimension in place of `lat`/`lon`. With $c$ the covered fraction of a cell and $a$ its area from `cell_area`:

| Statistic | Definition |
|---|---|
| `mean` | Weighted mean with weights $c\,a$ (`weights="area"`, default) or $c$ (`weights="coverage"`, as exactextract and rgeoproc) |
| `std` | Weighted standard deviation with the same weights |
| `sum` | $\sum c\,x$: the polygon's share of per-cell quantities such as population counts |
| `min`, `max` | Over the cells the polygon covers |
| `count` | $\sum c$ over valid cells, an equivalent number of cells |
| `area` | $\sum c\,a$ over valid cells, in km², the valid area of the region |

Missing cells are skipped. Cells covered by `min_fraction` or less can be excluded. A region that does not overlap the grid gets missing values and a warning. Each region is processed on the sub-grid of its bounding box. The coverage step dominates the cost and does not depend on the number of time steps: for all 177 Natural Earth 110m countries it took about 3 s on a global 0.25° grid and 11 s on a 0.1° grid on a single core of a desktop workstation. Dask-backed inputs stay lazy until computed.

On a lat/lon grid the default `weights="area"` is the right choice: cells shrink towards the poles, and coverage-only weights give high-latitude cells too much weight.

**Validation.** The `area` of every Natural Earth 110m country on 0.25° and 0.1° grids agrees with pyproj's spherical polygon areas to a median relative difference of 2e-6 and at most 1e-4, once polygon edges are treated as straight lines in lon/lat in both. Without that the largest difference is 0.4%, for countries with long straight borders (such as Western Sahara), which pyproj treats as great circles. The tests also compare fractions with regionmask's sub-sampled approximation, and the centre rule with regionmask's centre mask.

## Dekads and `id_dekad`

A dekad is a 10-day period: days 1 to 10, days 11 to 20, and day 21 to the end of each month, so the third dekad has 8 to 11 days and every year has 36 dekads. Dekads are the native time step of many agro-meteorological and drought products, including several EDO and GDO indicators.

`id_dekad(time)` returns the dekad number (1 to 36) of each element of a time coordinate. It works with numpy `datetime64` times and with cftime calendars (`standard`, `gregorian`, `proleptic_gregorian`, `julian`, `noleap`/`365_day`, `all_leap`/`366_day` and `360_day`), and places 29 February in the third dekad of February.

```python
import xarray as xr
from xnc_tools import id_dekad

ds = xr.open_dataset("tp_daily.nc")
ds = ds.assign_coords(dekad=("time", id_dekad(ds["time"])))
climatology = ds["tp"].groupby("dekad").mean()
```

With `read_nc_xr(..., agg_freq="dekad")` the IDs are offset by year internally, so a record that spans several years (even with gaps) is aggregated per dekad of each year and not pooled across years.

## Maps, panels and animations

The `xnc_tools.plots` module needs the `plots` extra and is imported explicitly:

```python
from xnc_tools.plots import plot1xr, plotPanel, plot_regions_on_map, custom_cmap, alpha_cmap
```

All map functions take an `xarray.DataArray` on a latitude/longitude grid with -180 to 180 longitudes (re-centre with `read_nc_xr(..., centred="atlantic")` first, or pass `recentre=True`). They return the `matplotlib` figure and never call `plt.show()`. `plot1xr` and `plotPanel` draw through `map_layer`, which also composes several maps, colour bars and text on one canvas (see [Composed figures and videos](#composed-figures-and-videos)).

### `plot1xr`: one map, an animation, or a composite

```python
import cartopy.crs as ccrs
from xnc_tools.plots import plot1xr

# Static map of one time step on an Equal Earth projection
plot1xr(spi03, plotstep=-1, vmin=-3, vmax=3, cmap="RdBu",
        proj=ccrs.EqualEarth(), draw_coastlines=True, title="SPI-3")

# Animated GIF over the time dimension
plot1xr(spi03.isel(time=slice(-24, None)), animated=True, vmin=-3, vmax=3,
        cmap="RdBu", save=True, file_name="spi03.png")   # writes spi03_animated.gif

# Composite of several event footprints on one map, with a proper legend
plot1xr(event_masks, plotstep=event_times, composite_steps=True,
        cmap_discrete=True, cmap_discrete_classes=len(event_times),
        composite_labels=["2003", "2018", "2022"])

# Rotating globe, or two opposite hemispheres side by side
plot1xr(field, animated=True, rotating_globe=True, animation_frames=36)
plot1xr(field, twin_globes=True)
```

The main options are listed below. The docstring has the complete list.

| Option | Effect |
|---|---|
| `plotstep` | Time index for a static map, or a list of time values for `composite_steps` |
| `vmin`, `vmax`, `cmap` | Colour scale. Explicit bounds add arrow ends to the colour bar |
| `cmap_discrete`, `cmap_discrete_classes` | Classed colour scale, e.g. for severity classes |
| `proj`, `extent` | Any cartopy projection, and a `[west, east, south, north]` window or `'global'` for the whole globe, applied after the data are drawn |
| `method` | `'imshow'` (default) or `'pcolormesh'`: exact cells on any projection and on irregular grids, the better choice for global Equal Earth maps |
| `recentre`, `clip`, `mask` | Convert 0-360 longitudes, fold values such as the +-inf of standardised indices into the ends of the scale, hide cells (True = keep) |
| `levels`, `colors` | Classified map with classes of unequal width, one colour per class; +-inf fill the end classes |
| `ax` | Draw one static map into an existing cartopy axes |
| `draw_coastlines`, `draw_country_borders`, `draw_gridlines`, `draw_background_map` | Map furniture |
| `scatter_points` | Dict with `x`, `y` and `name` sequences to mark and label stations or cities |
| `animated`, `animation_frames`, `animation_interval`, `animation_writer` | GIF or video output |
| `save`, `file_name`, `width`, `height` | Output file and figure size |

### `plotPanel`: successive time steps with a shared colour bar

```python
from xnc_tools.plots import plotPanel

# Six consecutive months in a 2 x 3 panel
plotPanel(spi03.isel(time=slice(-6, None)), nrow=2, ncol=3, vmin=-3, vmax=3,
          cmap="RdBu", draw_coastlines=True, title="SPI-3")
```

Panel `i` (row-major) shows the time step at index `i * plotstep`.

### `plot_regions_on_map`: check the domains of a regional run

Draws named bounding boxes on a world map, which is a quick way to check the regional domains of a run before launching it. Boxes use the same `[lon1, lon2, lat1, lat2]` order as `read_nc_xr`, either directly or as the first element of a list (the format used by the drought-tracking workflows, where the second element is an event-ID offset). Box edges are densified so that they follow parallels and meridians on any projection.

```python
import cartopy.crs as ccrs
from xnc_tools.plots import plot_regions_on_map

regions = {
    "Europe":        [[-25, 40, 37, 75], 1000000],
    "South America": [[-95, -30, -60, 25], 2000000],
    "Oceania":       [90, 180, -50, 10],
}
fig = plot_regions_on_map(regions, proj=ccrs.EqualEarth(), save=True, file_name="regions.png")
```

Optional arguments set the projection, a `[west, east, south, north]` map window, the colours and widths of land, borders, boxes and labels, gridlines, the figure size and the output file.

### Composed figures and videos

<p align="center"><img src="docs/example_frame.png" width="540" alt="Dekadal SPEI-3 for 1-10 August 2026 on an Equal Earth map with classified colours, call-outs and a class colour bar, above a smaller map of 2 m air temperature and a timeline of reported impacts"></p>

*One frame of a 2026 drought animation, drawn entirely with the functions below: SPEI-3 computed with [`xnc-drought`](https://github.com/artessen/xnc-drought) from ERA5 in 7 classes, region call-outs, a class colour bar, a map of the 10-day mean 2 m temperature, and a timeline of reported impacts revealed as the year advances, on a fixed 1080 x 1350 px canvas. Contains modified Copernicus Climate Change Service information 2026 (ERA5, CC-BY 4.0); the call-out texts summarise the sources they name.*

Figures that hold more than one map, a classified colour bar, call-outs and fixed text, and animations whose layout must not move between frames, are built from smaller pieces. `map_canvas` places map axes at fixed figure-fraction rectangles (no `constrained_layout`, so every frame is pixel-identical outside the data) in a `'dark'` or `'light'` style, `map_layer` draws a field into any axes, and the helpers add the rest:

```python
import cartopy.crs as ccrs
from xnc_tools.plots import (map_canvas, map_layer, class_colorbar, add_header, add_footer, callout,
                             draw_boxes, step_label, STANDARDISED_INDEX_CLASSES as C)

fig, ax = map_canvas(size_px=(1080, 1350), style="dark",
                     maps={"main": ([0.01, 0.47, 0.98, 0.39], ccrs.EqualEarth())})
add_header(fig, "Drought across the globe, 2026", "3-month SPEI", step_label(ts, "dekadal"))
m = map_layer(ax["main"], spei.sel(time=ts), levels=C["levels"], colors=C["colors"], mask=land)
draw_boxes(ax["main"], [[41, 51, -2, 12]], edgecolor="#f2f2f2", linewidth=0.6, linestyle="--")
callout(ax["main"], 46, 5, "Failed rains", (70, -20), title="SOMALIA  ·  January", source="Source, 2026")
class_colorbar(fig, m, [0.12, 0.455, 0.76, 0.013], C["labels"], end_colors=C["end_colors"])
add_footer(fig, ["Data: ERA5", "Computed with xnc-tools"])
fig.savefig("frame.png", dpi=100)
```

| Function | Purpose |
|---|---|
| `map_layer(ax, da, method, levels, colors, vmin, vmax, mask, clip, recentre)` | Draws one field into an existing cartopy axes and returns the artist |
| `class_cmap(levels, colors)`, `class_colorbar(fig, mappable, rect, labels)` | Classified colour map with classes of any width, and its colour bar with one label per class and end captions |
| `STANDARDISED_INDEX_CLASSES` | Display classes for SPI/SPEI-type indices (7 classes, boundaries -3, -2, -1.5, -1, 1, 1.5, 2, 3); a display convention, not the class definition of any EDO/GDO product |
| `map_canvas`, `add_header`, `add_footer`, `get_style`, `style_map_axes`, `style_colorbar` | Fixed-layout canvas, title block, footer, and the `'dark'`/`'light'` styles (a dict overrides any key) |
| `draw_boxes(ax, boxes)` | `[lon1, lon2, lat1, lat2]` region outlines that follow parallels and meridians (also used by `plot_regions_on_map`) |
| `callout(ax, lon, lat, text, offset_pt)` | Text box with a leader line, moved back inside the figure and out of `keep_out` rectangles; `compact=True` for one-line labels |
| `land_mask`, `box_mask`, `combine_masks`, `recentre_lon` | Generic masks (True = keep) and longitude re-centring |
| `timeline_panel(fig, rect, events, now)` | Vertical time axis of dated events (e.g. reported impacts), revealed up to `now` with a progress bar, label positions fixed from frame to frame |
| `step_label(ts, periodicity)` | `'11-20 August 2026'` for dekads, `'August 2026'` monthly, `'11 August 2026'` daily |
| `composite_by_region(da, t, regions, condition, base)` | Spatial mosaic of time slices: each region keeps the values of its own date once reached |
| `render_frames(frame_fn, steps, out_dir, ncores)` | Renders frames in parallel with joblib (call under `if __name__ == "__main__":`) |
| `assemble_video(frames, out_file, fps, hold_last)` | H.264 MP4 through the system `ffmpeg`, with the final frame held for `hold_last` seconds |

The notebook [`examples/01_composed_maps_and_video.ipynb`](examples/01_composed_maps_and_video.ipynb) walks through all of these on synthetic data, from a single classified map to a mosaic frame and an MP4 video.

`map_layer` with `method="pcolormesh"` autoscales the view to the data, so a field covering 60°S to 80°N would show a cropped globe on its own: `map_canvas` axes are set global before drawing and keep it, and in other axes call `ax.set_global()` after drawing (`plot1xr(..., extent="global")` does this). Domain choices (which regions, dates and texts, and masks such as hyper-arid land or ice sheets) belong in the calling script.

### Colour maps with transparency

`custom_cmap(cmap, alpha_start, alpha_end, alpha_ratio)` builds a colour map whose lowest fraction fades to transparent, which lets low values reveal the background map in overlays. `alpha_cmap(cmap, alpha)` applies one uniform transparency.

Coastlines and borders come from Natural Earth through cartopy, which downloads them on first use and caches them locally.

## Working with large data

`read_nc_xr` is lazy by default. Everything up to `load=True` (or your own `.load()`, `.compute()` or `.values`) only builds a dask graph, so you can open decades of global daily data on a laptop and subset it before any byte is read. A few habits keep memory under control:

- Subset with `tbox` and `bbox` in the same call rather than after loading.
- Aggregate in the same call (`agg_freq`, `agg_fun`) so that only the aggregated values are ever materialised.
- Choose chunks for the operation that follows. Per-pixel time-series work (such as fitting distributions for drought indices) needs the full time axis in one chunk, while spatial maps of single dates do better with time chunks of 1.
- Run heavy jobs under a `dask.distributed` client to see the progress and memory of each worker in the dashboard.

## Known limitations

- Regridding is interpolation, not conservative remapping (see [Regridding](#regridding)).
- Only regular latitude/longitude grids are supported by `read_nc_xr` and the grid tools (maps of irregular latitude/longitude grids work with `method="pcolormesh"`). Curvilinear and projected grids (for example rotated poles or Lambert grids) are not re-projected.
- Global attributes are kept, but variable attributes may be dropped by aggregation or interpolation, depending on the `xarray` version.
- The plotting functions assume regular -180 to 180 grids in geographic coordinates.

## Testing

```bash
pip install -e ".[test,plots]"
pytest
```

The tests build small synthetic NetCDF files on the fly and check renaming, sorting, subsetting, re-centring, monthly and dekadal aggregation (including a leap year), regridding, multi-file reading, CF-based axis detection, the encoding, attributes and overwrite protection of `write_nc_xr`, cell areas that add up to the sphere, area-weighted and masked means, grid matching with noisy, duplicated and reversed coordinates, point extraction (exact bilinear values on an analytic field, longitude conventions, tolerance, CRS re-projection), coverage fractions (aligned, offset and triangular polygons, polygons across Greenwich on 0 to 360 grids, repaired self-intersecting polygons), clipping rules, zonal statistics against analytic area-weighted means and the area of the sphere, lazy against eager results, dekad IDs for Gregorian, `noleap` and `360_day` calendars, that the map functions render, and that `plot_regions_on_map` accepts both bounding-box formats and rejects malformed boxes. Continuous integration runs them on Python 3.10 to 3.13.

## Citing

If `xnc-tools` supports work you publish, please cite it with its Zenodo DOI (metadata also in [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository" button).

The concept DOI [10.5281/zenodo.25194800](https://doi.org/10.5281/zenodo.25194800) always resolves to the latest version. To cite the exact version you used, take its own DOI from the Zenodo record (version 1.0.0: [10.5281/zenodo.25194801](https://doi.org/10.5281/zenodo.25194801)).

Hrast Essenfelder, A. (2026). xnc-tools: analysis-ready NetCDF reading and mapping for xarray. Zenodo. https://doi.org/10.5281/zenodo.25194800

```bibtex
@software{hrastessenfelder_xnctools,
  author    = {Hrast Essenfelder, Arthur},
  title     = {{xnc-tools: analysis-ready NetCDF reading and mapping for xarray}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25194800},
  url       = {https://doi.org/10.5281/zenodo.25194800}
}
```

## Licence and disclaimer

Released under the [European Union Public Licence v. 1.2](LICENSE) (EUPL-1.2), an open-source licence compatible with GPL, LGPL, MPL and other common licences.

The example figure `docs/example_frame.png` contains modified Copernicus Climate Change Service information 2026 (ERA5, Hersbach et al., 2023, https://doi.org/10.24381/cds.adbb2d47, licensed under CC-BY 4.0). Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

The software is provided "as is", without warranty of any kind. Views expressed in this repository are those of the author and do not necessarily reflect the official position of the European Commission.

## Acknowledgements

The development of `xnc-tools` was assisted by Claude (Anthropic), see [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md).

## Contact

Arthur Hrast Essenfelder, European Commission, Joint Research Centre (JRC), Disaster Risk Management Unit. E-mail: arthur.hrast-essenfelder@ec.europa.eu or arthur.essenfelder@gmail.com.

Bug reports and feature requests are welcome as [GitHub issues](https://github.com/artessen/xnc-tools/issues).
