# xnc-tools

[![tests](https://github.com/artessen/xnc-tools/actions/workflows/ci.yml/badge.svg)](https://github.com/artessen/xnc-tools/actions/workflows/ci.yml)
[![License: EUPL-1.2](https://img.shields.io/badge/License-EUPL--1.2-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
<!-- TODO: add the Zenodo DOI badge after the first release -->

**Analysis-ready NetCDF for xarray, in one call.** `xnc-tools` reads one or many NetCDF files into an `xarray.Dataset` with canonical `(time, lat, lon)` names, a decoded time axis and sorted coordinates, and then optionally subsets it in space and time, aggregates it in time (including the 10-day **dekads** used in drought monitoring), re-centres the longitudes between the 0 to 360 and -180 to 180 conventions, and regrids it. An optional plotting module turns the result into publication-ready maps, panels and animations with cartopy.

It is the data layer of [`xnc-drought`](https://github.com/artessen/xnc-drought), a parallel engine for standardised drought indices (SPI, SPEI, SSMI, SQI), and is published on its own because the same reading problems come up in almost any gridded climate workflow.

## Contents

- [Why xnc-tools](#why-xnc-tools)
- [Provenance](#provenance)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reading data with `read_nc_xr`](#reading-data-with-read_nc_xr)
- [Dekads and `id_dekad`](#dekads-and-id_dekad)
- [Maps, panels and animations](#maps-panels-and-animations)
- [Working with large data](#working-with-large-data)
- [Known limitations](#known-limitations)
- [Testing](#testing)
- [Citing](#citing)
- [Licence and disclaimer](#licence-and-disclaimer)
- [Contact](#contact)

## Why xnc-tools

Gridded products from different providers rarely agree on the small things: ERA5 from the CDS names its axes `valid_time`, `latitude` and `longitude` and stores latitudes from north to south on a 0 to 360 grid, other products use `x`/`y` or `lat`/`lon` with ascending latitudes on -180 to 180, and calendars range from proleptic Gregorian to `noleap` and `360_day` in climate model output. Every analysis then starts with the same twenty lines of boilerplate, and those lines are where half-cell offsets, flipped latitude slices and silently empty subsets come from.

`read_nc_xr` replaces that boilerplate with one function that always applies the same steps in the same order, fails loudly when a request cannot be honoured (an empty slice, a bounding box in the wrong longitude convention, an unknown aggregation function), and stays lazy, so the data are only read when they are needed.

## Provenance

`xnc-tools` was developed by Arthur Hrast Essenfelder, Scientific Project Officer at the European Commission's Joint Research Centre (JRC), Disaster Risk Management Unit, as part of the scientific work supporting the Copernicus Emergency Management Service (CEMS) European and Global Drought Observatories (EDO and GDO). It is the input layer of the `xnc-drought` engine that was used to validate operational drought indicators of EDO and GDO.

<!-- TODO: confirm the wording of this section with the Unit before the repository is made public -->

This is a research tool. It is not the operational EDO/GDO production chain, and the official EDO/GDO products should be obtained from the observatories themselves.

## Installation

The package requires Python 3.10 or later.

```bash
# Reader only (numpy, xarray, dask, netCDF4, h5netcdf)
pip install "git+https://github.com/artessen/xnc-tools.git"

# Reader and plotting (adds matplotlib, cartopy, seaborn)
pip install "xnc-tools[plots] @ git+https://github.com/artessen/xnc-tools.git"

# Everything, including cftime for non-standard calendars
pip install "xnc-tools[all] @ git+https://github.com/artessen/xnc-tools.git"
```

With conda, install the heavy dependencies from conda-forge first and the package on top:

```bash
conda install -c conda-forge xarray dask netcdf4 h5netcdf cftime cartopy seaborn
pip install --no-deps "git+https://github.com/artessen/xnc-tools.git"
```

For development:

```bash
git clone https://github.com/artessen/xnc-tools.git
cd xnc-tools
pip install -e ".[test,plots]"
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
    centred=None,         # "atlantic" (-180..180) or "pacific" (0..360)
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
3. **Rename** dimensions to canonical names: `longitude`, `long`, `x` become `lon`; `latitude`, `y` become `lat`; `valid_time`, `tim`, `t` become `time`. A rename is skipped when the canonical name already exists.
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

Any pandas offset alias accepted by `xarray.Dataset.resample` can be given as `agg_freq`, for example `"MS"` for monthly totals stamped at the start of the month, or `"YS"` for annual values. `agg_fun` names the reducer. For `sum` and `count`, `min_count` sets the minimum number of valid values a period needs to produce a non-missing result, which keeps a month with one valid day from turning into a near-zero total.

```python
# Monthly precipitation totals, requiring at least 25 valid days per month
monthly = read_nc_xr("tp_daily.nc", agg_freq="MS", agg_fun="sum", min_count=25)

# Annual maxima of daily maximum temperature
txx = read_nc_xr("tmax_daily.nc", agg_freq="YS", agg_fun="max")
```

The special value `agg_freq="dekad"` aggregates into dekads (see [Dekads](#dekads-and-id_dekad)). Each dekad is time-stamped with the first observed time step that falls inside it.

### Longitude re-centring

`centred="atlantic"` converts 0 to 360 longitudes into -180 to 180 (Greenwich at the centre, the usual choice for Europe and Africa). `centred="pacific"` converts -180 to 180 into 0 to 360 (the antimeridian at the centre, convenient for the Pacific). Coordinate attributes are preserved and the axis is re-sorted.

### Regridding

`out_dim=[nlon, nlat]` interpolates onto a regular grid of `nlon` by `nlat` points spanning `bbox`. The interpolation is `xarray.interp` with `res_method` (`"linear"` by default, `"nearest"` also useful for categorical fields). `endpoint=False` (default) produces grids over the half-open interval, as `numpy` and `xarray` do. `endpoint=True` covers the closed interval, which is the CDO convention. Mixing the two conventions between datasets produces a half-cell shift, so pick one and keep it. With `extrapolate=False` (default) target points outside the source grid are missing values.

Regridding here is interpolation, not conservative remapping. For fluxes and totals (precipitation, radiation) where the area integral must be preserved, use conservative regridding with xESMF or `cdo remapcon` instead.

### Chunking and engines

Files are opened with `chunks="auto"`. To control the chunk layout, for example to put the whole time series of a pixel in one chunk before a per-pixel operation, pass `chunk_dim` and `chunk_size`:

```python
# Full time axis in one chunk, 100 x 100 spatial tiles
ds = read_nc_xr("spei_inputs.nc", chunk_dim=["time", "lat", "lon"], chunk_size=[-1, 100, 100])
```

`engine` is passed to `xarray`. Leaving it as `None` lets `xarray` choose. `h5netcdf` is often faster on NetCDF4/HDF5 files and is installed as a dependency.

### What the output looks like

The result is a lazy `xarray.Dataset` (unless `load=True`) whose variables use `(time, lat, lon)` dimensions in ascending order, with the global attributes of the source file kept. Variable-level attributes survive subsetting, re-centring and sorting. Whether they survive `resample`, `groupby` and `interp` depends on the operation and on the `xarray` version and its `keep_attrs` option, so check units after an aggregation before relying on them downstream.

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

All functions take an `xarray.DataArray` on a regular latitude/longitude grid with -180 to 180 longitudes (re-centre with `read_nc_xr(..., centred="atlantic")` first). They return the `matplotlib` figure and never call `plt.show()`.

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
| `proj`, `extent` | Any cartopy projection and a `[west, east, south, north]` window |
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
- Only regular latitude/longitude grids are supported. Curvilinear and projected grids (for example rotated poles or Lambert grids) are not re-projected.
- Global attributes are kept, but variable attributes may be dropped by aggregation or interpolation, depending on the `xarray` version.
- The plotting functions assume regular -180 to 180 grids in geographic coordinates.

## Testing

```bash
pip install -e ".[test,plots]"
pytest
```

The tests build small synthetic NetCDF files on the fly and check renaming, sorting, subsetting, re-centring, monthly and dekadal aggregation (including a leap year), regridding, multi-file reading, dekad IDs for Gregorian, `noleap` and `360_day` calendars, that the map functions render, and that `plot_regions_on_map` accepts both bounding-box formats and rejects malformed boxes. Continuous integration runs them on Python 3.10 to 3.13.

## Citing

If `xnc-tools` supports work you publish, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button). A Zenodo DOI will be added with the first tagged release.

<!-- TODO: add the Zenodo DOI and a BibTeX entry after the first release -->

## Licence and disclaimer

Released under the [European Union Public Licence v. 1.2](LICENSE) (EUPL-1.2), an open-source licence compatible with GPL, LGPL, MPL and other common licences.

<!-- TODO: add the copyright line agreed with the JRC (e.g. "Copyright European Union, 2024-2026") -->

The software is provided "as is", without warranty of any kind. Views expressed in this repository are those of the author and do not necessarily reflect the official position of the European Commission.

## Contact

Arthur Hrast Essenfelder, European Commission, Joint Research Centre (JRC), Disaster Risk Management Unit. E-mail: arthur.hrast-essenfelder@ec.europa.eu or arthur.essenfelder@gmail.com.

Bug reports and feature requests are welcome as [GitHub issues](https://github.com/artessen/xnc-tools/issues).
