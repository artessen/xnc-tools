# Importing the required dependencies
import warnings
from typing import Optional, Sequence, Dict, Any
import os
import shutil
import subprocess
import tempfile
import textwrap
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.animation import FuncAnimation
import seaborn as sns
import cartopy
import cartopy.crs as ccrs
import cartopy.feature

# Useful projections (cartopy.crs) for nice looking maps:
#   ccrs.PlateCarree, ccrs.Robinson, ccrs.EckertIV, ccrs.Mercator,
#   ccrs.Orthographic, ccrs.InterruptedGoodeHomolosine

# Common aliases for the time dimension; used when step_dim_name is not specified
_TIME_DIM_ALIASES = ('time', 'valid_time', 't', 'tim', 'step')

def _resolve_time_dim(var, step_dim_name):
    """
    Resolves the name of the time-like dimension on a DataArray. If `step_dim_name`
    is given, it is used directly. Otherwise, the function checks a set of common
    aliases ('time', 'valid_time', 't', 'tim', 'step') and returns the first match.
    :param var: xarray.DataArray (or None)
    :param step_dim_name: explicit time-dim name, or None to auto-detect
    :return: the resolved time-dim name, or None if no time-like dim is present
    """
    if var is None:
        return step_dim_name
    if step_dim_name is not None:
        if step_dim_name not in var.dims:
            raise ValueError(
                f"step_dim_name='{step_dim_name}' is not a dimension of var. "
                f"Available dims: {list(var.dims)}."
            )
        return step_dim_name
    # Auto-detection
    for alias in _TIME_DIM_ALIASES:
        if alias in var.dims:
            if alias != 'time':
                warnings.warn(
                    f"Auto-detected time dimension '{alias}' on var. To suppress "
                    f"this warning, pass step_dim_name='{alias}' explicitly or "
                    f"rename the dimension to 'time' upstream."
                )
            return alias
    return None

def _projection_centre(proj):
    """
    Extracts the central longitude/latitude from a cartopy projection object,
    using the modern attribute access path with a fallback to the older
    proj4_params dictionary for compatibility with older cartopy versions.
    :param proj: a cartopy.crs.Projection instance
    :return: tuple (lon_0, lat_0) of central longitude and latitude in degrees
    """
    # Modern cartopy (>= 0.20) exposes geometric attributes; older versions
    # require parsing proj4_params. Try modern first, fall back gracefully.
    proj4 = getattr(proj, 'proj4_params', {}) or {}
    lon_0 = proj4.get('lon_0', 0)
    lat_0 = proj4.get('lat_0', 0)
    return float(lon_0), float(lat_0)

# Function to build a custom Matplotlib colormap with a transparency ramp at the low end
def custom_cmap(
    cmap: str='viridis',
    n: int=255,
    alpha_start: Optional[float]=0.0,
    alpha_end: float=1.0,
    alpha_ratio: float=0.1,
):
    """
    Builds a custom Matplotlib ListedColormap from a seaborn palette with an optional
    linear transparency ramp on the lowest fraction of the colormap. The transparency
    ramp is useful for overlay maps where the lowest-value cells should fade into the
    background rather than mask it.
    The default base colormap is 'viridis' (perceptually uniform, blind-friendly), replacing
    the previous 'jet' default which is perceptually non-uniform and not recommended.
    :param cmap: string representing the seaborn palette name (default 'viridis')
    :param n: integer representing the number of colour levels in the colormap (default 255)
    :param alpha_start: float representing the alpha value at the bottom of the ramp;
                        if None, no transparency ramp is applied (default 0.0)
    :param alpha_end: float representing the alpha value at the top of the ramp (default 1.0)
    :param alpha_ratio: float in (0, 1] representing the fraction of the colormap covered
                        by the transparency ramp (default 0.1, i.e. lowest 10%)
    :return: returns a matplotlib.colors.ListedColormap instance
    """
    # Building the base colormap from the seaborn palette
    mycmap = mcolors.ListedColormap(sns.color_palette(cmap, n).as_hex())(np.arange(n))
    # Applying the transparency ramp on the low end if requested
    if alpha_start is not None:
        alpha_bound = int(np.round(mycmap.shape[0] * alpha_ratio, 0))
        if alpha_bound > mycmap.shape[0]:
            alpha_bound = mycmap.shape[0]
        mycmap[:alpha_bound, 3] = np.linspace(alpha_start, alpha_end, len(mycmap[:alpha_bound, 3]))
    # Returning the result as a ListedColormap
    mycmap = mcolors.ListedColormap(mycmap, N=mycmap.shape[0])
    return mycmap

# Function to build a colormap with a uniform alpha across all colour levels
def alpha_cmap(
    cmap: str='viridis',
    alpha: float=1.0,
    n: int=255,
):
    """
    Builds a Matplotlib ListedColormap from a seaborn palette with a single uniform
    alpha value applied to all colour levels. Thin wrapper around custom_cmap with
    alpha_start = alpha_end = alpha and alpha_ratio = 1.
    :param cmap: string representing the seaborn palette name (default 'viridis')
    :param alpha: float representing the uniform alpha value (default 1.0)
    :param n: integer representing the number of colour levels (default 255)
    :return: returns a matplotlib.colors.ListedColormap instance
    """
    mycmap = custom_cmap(cmap, n=n, alpha_start=alpha, alpha_end=alpha, alpha_ratio=1)
    return mycmap

# Display styles shared by map_canvas, add_header, add_footer, callout and the colour-bar helpers.
# 'light' is the look of plot1xr; 'dark' is the look of the 2026 drought animation.
STYLES = {
    'light': {
        'bg': 'white', 'fg': 'black', 'muted': 'dimgray',
        'coast': 'black', 'coast_lw': 0.6, 'outline': 'black', 'land': '#d9d9d9',
        'callout_face': 'white', 'accent': '#d7301f',
        'title_size': 30, 'subtitle_size': 15, 'time_size': 22, 'footer_size': 11,
        'callout_size': 10.5, 'colorbar_size': 11,
    },
    'dark': {
        'bg': '#101418', 'fg': '#f2f2f2', 'muted': '#9aa3ab',
        'coast': '#6b747c', 'coast_lw': 0.3, 'outline': '#3a4148', 'land': '#262c32',
        'callout_face': '#1b2127', 'accent': '#fc8d59',
        'title_size': 30, 'subtitle_size': 15, 'time_size': 22, 'footer_size': 11,
        'callout_size': 10.5, 'colorbar_size': 11,
    },
}

# Display classes for standardised indices (SPI, SPEI and similar), as used in the 2026 drought
# animation. This is a display convention with unequal class widths, NOT the EDO/GDO class
# definition of any product: check the product's own classes before using it to report one.
STANDARDISED_INDEX_CLASSES = {
    'levels': [-3, -2, -1.5, -1, 1, 1.5, 2, 3],
    'colors': ['#7f0000', '#d7301f', '#fc8d59', '#3a4148', '#74add1', '#4575b4', '#253494'],
    'labels': ['extreme', 'severe', 'moderate', 'near normal', 'moderate', 'severe', 'extreme'],
    'end_labels': ('drier', 'wetter'),
    'end_colors': ('#fc8d59', '#74add1'),
}

def get_style(style=None):
    """
    Resolves a display style to a dictionary of colours and font sizes.
    :param style: None or 'light' (default look), 'dark', or a dict overriding any key of a
                  base style; the dict may name its base with the key 'base' (default 'light')
    :return: returns a new dict with every key of the base style
    """
    if style is None:
        return dict(STYLES['light'])
    if isinstance(style, str):
        if style not in STYLES:
            raise ValueError(f"get_style: unknown style '{style}'; use one of {sorted(STYLES)} or a dict.")
        return dict(STYLES[style])
    if isinstance(style, dict):
        base = style.get('base', 'light')
        out = get_style(base)
        out.update({k: v for k, v in style.items() if k != 'base'})
        return out
    raise TypeError("get_style: style must be None, a style name or a dict.")

def _fig_style(fig, style):
    """Returns the style given, or the one stored on the figure by map_canvas, or 'light'."""
    if style is None:
        style = getattr(fig, '_xnc_style', None)
    return get_style(style)

def _latlon_names(da):
    """
    Finds the latitude and longitude coordinate names of a DataArray among 'lat'/'latitude'
    and 'lon'/'longitude'.
    :param da: xarray.DataArray
    :return: tuple (lat_name, lon_name)
    """
    lat = next((n for n in ('lat', 'latitude') if n in da.coords), None)
    lon = next((n for n in ('lon', 'longitude') if n in da.coords), None)
    if lat is None or lon is None:
        raise ValueError(
            f"Could not find lat/lon coordinates (lat or latitude, lon or longitude); "
            f"available coordinates: {list(da.coords)}."
        )
    return lat, lon

def recentre_lon(da):
    """
    Converts longitudes to -180..180 and sorts longitude and latitude ascending, so that data
    on a 0-360 grid plot without a seam at the antimeridian. Accepts lat/latitude and
    lon/longitude names and keeps the coordinate attributes.
    :param da: xarray.DataArray (or Dataset) with latitude and longitude coordinates
    :return: returns the re-centred object
    """
    lat, lon = _latlon_names(da)
    attrs = dict(da[lon].attrs)
    out = da.assign_coords({lon: ((da[lon] + 180) % 360) - 180}).sortby(lon).sortby(lat)
    out[lon].attrs = attrs
    return out

def _finite_range(da):
    """
    Minimum and maximum of the finite values of a DataArray (+-inf and NaN ignored), computed
    lazily for dask-backed arrays. Returns (0, 1) when there is no finite value.
    """
    fin = da.where(np.isfinite(da))
    lo, hi = fin.min(skipna=True), fin.max(skipna=True)
    lo = float(lo.compute()) if hasattr(lo.data, 'compute') else float(lo)
    hi = float(hi.compute()) if hasattr(hi.data, 'compute') else float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 0.0, 1.0
    return lo, hi

def class_cmap(levels, colors_list):
    """
    Builds a classified colour map with one colour per class and classes of any width, e.g.
    the standardised-index classes of STANDARDISED_INDEX_CLASSES.
    :param levels: increasing sequence of class boundaries (n + 1 values for n classes)
    :param colors_list: sequence of n colours, one per class
    :return: returns a tuple (matplotlib.colors.ListedColormap, matplotlib.colors.BoundaryNorm)
    """
    levels = list(levels)
    colors_list = list(colors_list)
    if len(colors_list) != len(levels) - 1:
        raise ValueError(
            f"class_cmap: len(colors) must equal len(levels) - 1 (one colour per class); "
            f"got {len(colors_list)} colours for {len(levels)} levels."
        )
    if np.any(np.diff(levels) <= 0):
        raise ValueError(f"class_cmap: levels must be strictly increasing; got {levels}.")
    cmap = mcolors.ListedColormap(colors_list)
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    return cmap, norm

def land_mask(lsm, threshold: float=0.5):
    """
    Boolean land mask (True = keep) from a land-sea mask or land fraction.
    :param lsm: xarray.DataArray of land fraction in [0, 1]; singleton dims (e.g. time) are dropped
    :param threshold: float representing the minimum land fraction counted as land (default 0.5)
    :return: returns a boolean xarray.DataArray
    """
    return lsm.squeeze(drop=True) >= threshold

def box_mask(da, box):
    """
    Boolean mask (True = inside) of a [lon1, lon2, lat1, lat2] box on the grid of da, with the
    box in the same longitude convention as da.
    :param da: xarray.DataArray with latitude and longitude coordinates
    :param box: [lon1, lon2, lat1, lat2] in degrees, or [[lon1, lon2, lat1, lat2], ...] as in
                the tracking workflows (extra elements ignored)
    :return: returns a boolean xarray.DataArray on (lat, lon)
    """
    lon1, lon2, lat1, lat2 = _normalise_box(box, 'box_mask')
    lat, lon = _latlon_names(da)
    return ((da[lon] >= lon1) & (da[lon] <= lon2)) & ((da[lat] >= lat1) & (da[lat] <= lat2))

def combine_masks(*masks, how: str='and'):
    """
    Combines boolean masks cell by cell.
    :param masks: boolean xarray.DataArrays or arrays of the same grid
    :param how: string, 'and' (all must be True, default) or 'or' (any True)
    :return: returns the combined boolean mask
    """
    if not masks:
        raise ValueError("combine_masks: give at least one mask.")
    if how not in ('and', 'or'):
        raise ValueError("combine_masks: how must be 'and' or 'or'.")
    out = masks[0]
    for m in masks[1:]:
        out = (out & m) if how == 'and' else (out | m)
    return out

def _normalise_box(value, caller):
    """Returns (lon1, lon2, lat1, lat2) from a plain bbox or the tracking-workflow [bbox, ...] format."""
    bbox = value[0] if len(value) > 0 and hasattr(value[0], '__len__') else value
    if len(bbox) != 4:
        raise ValueError(f"{caller}: a bbox must be [lon1, lon2, lat1, lat2]; got {bbox}.")
    lon1, lon2, lat1, lat2 = (float(x) for x in bbox)
    if lon1 >= lon2 or lat1 >= lat2:
        raise ValueError(f"{caller}: a bbox must satisfy lon1<lon2 and lat1<lat2; got {bbox}.")
    return lon1, lon2, lat1, lat2

def _apply_extent(ax, extent):
    """Applies extent=None (keep), 'global' (ax.set_global) or [west, east, south, north]."""
    if extent is None:
        return
    if isinstance(extent, str):
        if extent != 'global':
            raise ValueError(f"extent must be None, 'global' or [west, east, south, north]; got '{extent}'.")
        ax.set_global()
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())

# Function to draw one gridded field into an existing cartopy axes
def map_layer(
    ax,
    da,
    *,
    method: str='pcolormesh',
    cmap=None,
    levels: Optional[Sequence[float]]=None,
    colors: Optional[Sequence[Any]]=None,
    vmin: Optional[float]=None,
    vmax: Optional[float]=None,
    mask=None,
    clip: Optional[Sequence[float]]=None,
    recentre: bool=False,
    zorder: float=1,
    **kwargs,
):
    """
    Draws a 2-D field into an existing cartopy GeoAxes and returns the artist, so that several
    maps, colour bars and text can share one figure. plot1xr and plotPanel draw through it.
    The data CRS is PlateCarree. The axes extent is not changed by this function except by the
    autoscaling of pcolormesh, which shrinks the view to the data: call ax.set_global() or
    ax.set_extent() AFTER drawing (map_canvas axes are already global and pcolormesh keeps that).
    :param ax: cartopy GeoAxes to draw into
    :param da: xarray.DataArray with latitude and longitude coordinates (lat/latitude,
               lon/longitude); singleton dims are squeezed, other dims raise ValueError
    :param method: string, 'pcolormesh' (default, exact cells on any projection, rasterized) or
                   'imshow' (fast, regular grids only, resampled onto a regrid mesh on
                   non-cylindrical projections)
    :param cmap: colour map name or object (ignored when levels/colors are given)
    :param levels: optional class boundaries for a classified map (n + 1 values), with colors
    :param colors: optional sequence of n class colours, one per class (see class_cmap). With
                   levels and colors and no clip, values are clipped just inside the outer
                   levels, so that +-inf and out-of-range values fill the end classes
    :param vmin: optional float, lower bound of a continuous colour map; by default the
                 minimum of the finite values (+-inf ignored)
    :param vmax: optional float, upper bound (see vmin)
    :param mask: optional boolean xarray.DataArray (aligned by coordinates) or array of the
                 field's shape; True = keep, False = drawn as missing
    :param clip: optional (lo, hi) applied to a copy of the data before drawing, e.g. to fold
                 the +-inf of standardised indices into the end of the colour scale
    :param recentre: bool, convert longitudes to -180..180 first (see recentre_lon; default False)
    :param zorder: float, drawing order of the layer (default 1)
    :param kwargs: passed to xarray's plot.pcolormesh or plot.imshow (e.g. add_colorbar=True,
                   cbar_kwargs, alpha); add_colorbar defaults to False
    :return: returns the matplotlib artist (QuadMesh or AxesImage)
    """
    if method not in ('pcolormesh', 'imshow'):
        raise ValueError(f"map_layer: method must be 'pcolormesh' or 'imshow'; got '{method}'.")
    if da.ndim > 2:
        da = da.squeeze(drop=True)
    if da.ndim != 2:
        raise ValueError(f"map_layer: needs a 2-D field; got dims {da.dims}.")
    if recentre:
        da = recentre_lon(da)
        if isinstance(mask, xr.DataArray):
            mask = recentre_lon(mask)
    # Masking (True = keep)
    if mask is not None:
        if isinstance(mask, xr.DataArray):
            da = da.where(mask)
        else:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != da.shape:
                raise ValueError(f"map_layer: mask shape {mask.shape} differs from data shape {da.shape}.")
            da = da.where(xr.DataArray(mask, dims=da.dims))
    # Classified colour map: one colour per class, classes of any width
    norm = None
    if levels is not None or colors is not None:
        if levels is None or colors is None:
            raise ValueError("map_layer: levels and colors must be given together.")
        cmap, norm = class_cmap(levels, colors)
        if clip is None:
            eps = 1e-6 * (levels[-1] - levels[0])
            clip = (levels[0] + eps, levels[-1] - eps)
    if clip is not None:
        da = da.clip(clip[0], clip[1])
    # Colour limits from finite values only (+-inf would make them infinite)
    if norm is None:
        if vmin is None or vmax is None:
            lo, hi = _finite_range(da)
            vmin = lo if vmin is None else vmin
            vmax = hi if vmax is None else vmax
        scale = dict(vmin=vmin, vmax=vmax)
    else:
        scale = dict(norm=norm)
    lat, lon = _latlon_names(da)
    kwargs.setdefault('add_colorbar', False)
    if cmap is not None:
        kwargs['cmap'] = cmap
    common = dict(ax=ax, x=lon, y=lat, transform=ccrs.PlateCarree(), zorder=zorder)
    # xarray titles the axes with the scalar coordinates (e.g. 'time = ...'): keep the caller's title
    title = ax.get_title()
    if method == 'imshow':
        kwargs.setdefault('interpolation', 'nearest')
        art = da.plot.imshow(**common, **scale, **kwargs)
    else:
        kwargs.setdefault('shading', 'auto')
        kwargs.setdefault('rasterized', True)
        art = da.plot.pcolormesh(**common, **scale, **kwargs)
    ax.set_title(title)
    return art

# Function to plot a single map or an animation of an xarray.DataArray over a time-like dimension
def plot1xr(
    var=None,
    plotstep=None,
    step_dim_name: Optional[str]=None,
    composite_steps: bool=False,
    composite_labels: Optional[Sequence[str]]=None,
    composite_legend_loc: str='lower left',
    title: Optional[str]=None,
    vmin: Optional[float]=None,
    vmax: Optional[float]=None,
    cmap='inferno',
    cmap_discrete: bool=False,
    cmap_discrete_classes: int=2,
    cmap_orientation: Optional[str]='horizontal',
    alpha: Optional[float]=None,
    proj=None,
    extent: Optional[Sequence[float]]=None,
    draw_background_map: bool=False,
    draw_coastlines: bool=False,
    coastlines_edgecolor: str='black',
    draw_country_borders: bool=False,
    country_edgecolor: str='black',
    draw_gridlines: bool=False,
    gridlines_edgecolor: str='lightgray',
    draw_gridlines_labels: bool=False,
    scatter_points: Optional[Dict[str, Any]]=None,
    width: float=7,
    height: float=5,
    save: bool=False,
    file_name: str='plot1xr.png',
    animated: bool=False,
    animation_frames: Optional[int]=None,
    animation_interval: int=220,
    animation_writer: Optional[str]=None,
    rotating_globe: bool=False,
    twin_globes: bool=False,
    method: str='imshow',
    recentre: bool=False,
    clip: Optional[Sequence[float]]=None,
    levels: Optional[Sequence[float]]=None,
    colors: Optional[Sequence[Any]]=None,
    mask=None,
    ax=None,
):
    """
    Plots a single static map, an animation, or a composite figure from an xarray.DataArray
    on a cartopy projection.
    Modes (handled via flags; combinations are resolved in priority order):
      (a) static            -- one map at the timestep given by plotstep (default 0)
      (b) animated          -- animated GIF over the time dimension when animated=True
      (c) composite_steps   -- multiple time slices overlaid on a single map, each rendered
                               as a single solid colour from a discrete colormap. Useful for
                               showing the spatial footprints of several drought events
                               (or other features) that overlap in time. NOTE: this mode is
                               presence-by-slice, not value-by-cell -- vmin/vmax are accepted
                               but ignored, since each slice is rendered as one solid colour.
                               Pre-aggregate each event into a single time-stamp mask before
                               calling. By default the rendered colorbar shows only the LAST
                               slice's colour and is misleading as a legend; pass
                               composite_labels=[...] (one label per slice) to suppress the
                               colorbar and replace it with a proper Patch-based legend.
      (d) rotating_globe    -- animation with an Orthographic projection rotating in longitude
      (e) twin_globes       -- two Orthographic projections side-by-side covering opposite
                               hemispheres, useful for global views of polar processes
    Mutually exclusive combinations: composite_steps cannot be combined with animated.
    The data CRS is assumed to be PlateCarree (regular lat-lon, -180-180 longitude). Data on
    a 0-360 longitude grid will plot but with a discontinuity at the antimeridian; convert
    upstream with `var.assign_coords(lon=(((var.lon + 180) % 360) - 180)).sortby('lon')`.
    :param var: xarray.DataArray with at least lat and lon dimensions; a time-like dimension
                is required for animations and for composite_steps mode
    :param plotstep: integer index along the time dimension for static mode, or a sequence
                     of time-coordinate values for composite_steps mode (default 0)
    :param step_dim_name: string representing the name of the time-like dimension if it is
                          not 'time'. If None, the function auto-detects from the common
                          aliases ('time', 'valid_time', 't', 'tim', 'step') and warns when
                          a non-'time' name is detected.
    :param composite_steps: bool indicating whether to composite the time slices listed in
                            plotstep onto a single map (default False)
    :param composite_labels: optional sequence of strings, one label per element of plotstep,
                             used to build a Patch-based legend in composite_steps mode.
                             When given, the (misleading) colorbar is suppressed automatically.
                             Length must match len(plotstep) exactly. Ignored outside
                             composite_steps mode.
    :param composite_legend_loc: string passed to matplotlib's legend `loc` argument when
                                 composite_labels is given (default 'lower left'). Any
                                 matplotlib legend location string is accepted (e.g. 'upper
                                 right', 'center', 'best').
    :param title: string representing the figure title (default None, falls back to
                  var.long_name if available)
    :param vmin: float representing the lower bound of the colormap. If None (default), the
                 bound is derived from the data (lazily for dask-backed arrays). When the
                 user supplies vmin/vmax explicitly, the colorbar uses extend='both';
                 otherwise extend='neither'.
    :param vmax: float representing the upper bound of the colormap (see vmin)
    :param cmap: string or matplotlib colormap representing the colour palette (default
                 'inferno')
    :param cmap_discrete: bool indicating whether to discretise the colormap (default False)
    :param cmap_discrete_classes: integer representing the number of discrete classes
                                  (default 2)
    :param cmap_orientation: string representing the colorbar orientation ('horizontal',
                             'vertical', or None to suppress); default 'horizontal'
    :param alpha: optional float representing a uniform alpha applied when cmap_discrete is
                  True (default None)
    :param proj: cartopy projection for the map axes (default ccrs.PlateCarree(central_longitude=0));
                 ignored in twin_globes and rotating_globe modes which always use Orthographic
    :param extent: optional [west, east, south, north] in degrees, or 'global' for the whole
                   globe (ax.set_global); applied after the data are drawn (default None)
    :param draw_background_map: bool indicating whether to draw the blue-marble background
                                (default False)
    :param draw_coastlines: bool indicating whether to draw coastlines (default False)
    :param coastlines_edgecolor: string representing the coastlines colour (default 'black')
    :param draw_country_borders: bool indicating whether to draw country borders (default False)
    :param country_edgecolor: string representing the country-borders colour (default 'black')
    :param draw_gridlines: bool indicating whether to draw lat/lon gridlines (default False)
    :param gridlines_edgecolor: string representing the gridlines colour (default 'lightgray')
    :param draw_gridlines_labels: bool indicating whether to label the gridlines (default False)
    :param scatter_points: optional dict with keys 'x' (longitudes), 'y' (latitudes),
                           'name' (labels), each a sequence of equal length (default None)
    :param width: float representing the figure width in inches (default 7)
    :param height: float representing the figure height in inches (default 5)
    :param save: bool indicating whether to save the figure to file_name (default False)
    :param file_name: string representing the output path (default 'plot1xr.png');
                      animations are saved as <file_name>_animated.gif
    :param animated: bool indicating whether to produce an animation over the time dimension
                     (default False)
    :param animation_frames: integer representing the number of animation frames (default
                             None, equal to the length of the time dimension). For
                             rotating_globe mode, the rotation completes one full turn over
                             this many frames.
    :param animation_interval: integer representing the inter-frame delay in milliseconds
                               (default 220)
    :param animation_writer: string identifying the matplotlib animation writer to use when
                             saving (e.g. 'pillow', 'ffmpeg'); if None, matplotlib selects
                             one based on the output file extension (typically 'pillow' for
                             '.gif')
    :param rotating_globe: bool indicating whether to rotate an Orthographic projection in
                           longitude across the animation frames (default False)
    :param twin_globes: bool indicating whether to render two Orthographic views
                        (front and back hemispheres) side-by-side (default False)
    :param method: string, 'imshow' (default, as before) or 'pcolormesh' (exact cells on any
                   projection; use it for global maps on Equal Earth and for irregular grids)
    :param recentre: bool, convert longitudes to -180..180 before drawing (default False)
    :param clip: optional (lo, hi) applied to a copy of the data before drawing; folds the +-inf
                 of standardised indices into the ends of the colour scale
    :param levels: optional class boundaries for a classified map with unequal class widths,
                   given with colors (one colour per class, len(levels) - 1); replaces
                   cmap_discrete, and +-inf fill the end classes
    :param colors: optional sequence of class colours (see levels)
    :param mask: optional boolean xarray.DataArray or array of the map's shape, True = keep
    :param ax: optional cartopy GeoAxes to draw one static map into (no figure is created and
               the axes are not cleared); not combinable with animated, rotating_globe or
               twin_globes. The figure of ax is returned
    :return: returns the matplotlib.figure.Figure object. The function does NOT call
             plt.show(); in Jupyter the figure auto-renders when the function call is the
             last expression of a cell. In scripts, call plt.show() explicitly if needed.
    """
    # Resetting any seaborn theme that may bleed into the figure styling
    sns.reset_defaults()
    # Validating mode-flag conflicts up front (composite_steps + animated would render the
    # same composite picture on every frame, which is never what the caller wants)
    if composite_steps and animated:
        raise ValueError(
            "plot1xr: composite_steps and animated are mutually exclusive. "
            "Use composite_steps for static overlays of multiple time slices, "
            "or animated for a frame-by-frame animation -- not both."
        )
    # Validating composite_steps inputs and the discrete-cmap class count up front, so
    # the user gets a clear error before the figure is constructed (rather than an
    # IndexError mid-loop)
    if composite_steps:
        if plotstep is None or not hasattr(plotstep, '__len__') or len(plotstep) < 1:
            raise ValueError(
                "plot1xr: composite_steps=True requires plotstep to be a non-empty "
                "sequence of time-coordinate values (one per overlapping event)."
            )
        if not cmap_discrete:
            raise ValueError(
                "plot1xr: composite_steps=True requires cmap_discrete=True with "
                "cmap_discrete_classes >= len(plotstep)."
            )
        if cmap_discrete_classes < len(plotstep):
            raise ValueError(
                f"plot1xr: cmap_discrete_classes ({cmap_discrete_classes}) is less "
                f"than len(plotstep) ({len(plotstep)}). Each composite slice needs "
                f"its own colour."
            )
        if composite_labels is not None and len(composite_labels) != len(plotstep):
            raise ValueError(
                f"plot1xr: composite_labels has length {len(composite_labels)} but "
                f"plotstep has length {len(plotstep)}. Provide one label per slice."
            )
    elif composite_labels is not None:
        warnings.warn(
            "plot1xr: composite_labels is ignored when composite_steps=False."
        )
    # Validating the drawing-target and classified-map arguments
    target_ax = ax
    if target_ax is not None and (animated or rotating_globe or twin_globes):
        raise ValueError(
            "plot1xr: ax= draws one static map into an existing axes and cannot be combined "
            "with animated, rotating_globe or twin_globes."
        )
    if (levels is None) != (colors is None):
        raise ValueError("plot1xr: levels and colors must be given together.")
    if levels is not None and (composite_steps or cmap_discrete):
        raise ValueError("plot1xr: levels/colors replace cmap_discrete and cannot be used with composite_steps.")
    if method not in ('imshow', 'pcolormesh'):
        raise ValueError(f"plot1xr: method must be 'imshow' or 'pcolormesh'; got '{method}'.")
    if recentre and var is not None:
        var = recentre_lon(var)
        if isinstance(mask, xr.DataArray):
            mask = recentre_lon(mask)
    # Tracking whether vmin/vmax were user-supplied, to decide later whether the
    # colorbar 'extend' arrows are physically meaningful
    vmin_user_supplied = vmin is not None
    vmax_user_supplied = vmax is not None
    # Setting the default projection lazily
    if proj is None:
        proj = ccrs.PlateCarree(central_longitude=0)
    # Resolving the timestep index (static mode) or list (composite_steps mode)
    if composite_steps:
        t = 0
        plotstep = list(np.sort(plotstep))
    else:
        t = plotstep if plotstep is not None else 0
    # Resolving the time dimension name (auto-detect from common aliases if not given)
    # and renaming it to 'time' on a copy so downstream code can use a single name
    resolved_dim = _resolve_time_dim(var, step_dim_name)
    if var is not None and resolved_dim is not None and resolved_dim != 'time':
        var = var.rename({resolved_dim: 'time'})
    if step_dim_name is None:
        step_dim_name = resolved_dim if resolved_dim is not None else 'time'
    # Resolving the title default
    if var is not None and title is None:
        title = var.attrs.get('long_name', '')
    # Resolving the colormap range lazily (avoid materialising dask-backed arrays)
    # (finite values only: the +-inf of standardised indices would make the limits infinite)
    if var is not None and levels is None and (vmin is None or vmax is None):
        lo, hi = _finite_range(var if clip is None else var.clip(clip[0], clip[1]))
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    # Resolving the discrete colormap if requested
    if cmap_discrete:
        if alpha is not None:
            cmap = alpha_cmap(cmap, alpha, cmap_discrete_classes)
        else:
            cmap = custom_cmap(cmap, cmap_discrete_classes, 1, 1, 1)
    # Computing the colorbar pad (extra padding when gridline labels are drawn)
    pad = 0.03
    if draw_gridlines_labels:
        pad = pad + 0.05
    # Determining the colorbar 'extend' setting: arrows are meaningful only when the
    # user explicitly clipped the data range (vmin/vmax supplied); otherwise the
    # colorbar already spans the full data range
    if vmin_user_supplied and vmax_user_supplied:
        cbar_extend = 'both'
    elif vmin_user_supplied:
        cbar_extend = 'min'
    elif vmax_user_supplied:
        cbar_extend = 'max'
    else:
        cbar_extend = 'neither'
    # Pre-computing globe-mode parameters
    if rotating_globe and var is not None:
        # The rotation step is per-animation-frame, not per-input-timestep, so the
        # globe completes one full turn over `animation_frames` frames regardless
        # of the length of the time dimension
        n_frames_for_rotation = animation_frames if animation_frames is not None else len(var.time)
        dt = 360 / max(n_frames_for_rotation, 1)
    if rotating_globe or twin_globes:
        lon_0, lat_0 = _projection_centre(proj)
    if twin_globes:
        il = 2
    else:
        il = 1
    # Pre-building the country-borders feature once (used in every animation frame if requested)
    if draw_country_borders:
        country_borders = cartopy.feature.NaturalEarthFeature(
            category='cultural',
            name='admin_0_boundary_lines_land',
            scale='50m',
            facecolor='none',
        )
    # Creating the figure
    fig = target_ax.figure if target_ax is not None else plt.figure(figsize=(width, height), constrained_layout=True)

    # Inner function rendering one frame; called once for static and once per animation frame
    def animate(t):
        if target_ax is None:
            fig.clear()
        for i in range(il):
            # Selecting the projection for this subplot (or the caller's axes)
            if target_ax is not None:
                ax = target_ax
            elif not rotating_globe:
                if twin_globes:
                    if i == 0:
                        ax = fig.add_subplot(121, projection=ccrs.Orthographic(
                            central_longitude=lon_0, central_latitude=lat_0))
                    if i == 1:
                        ax = fig.add_subplot(122, projection=ccrs.Orthographic(
                            central_longitude=lon_0+180, central_latitude=lat_0))
                if not twin_globes:
                    ax = fig.add_subplot(1, 1, 1, projection=proj)
            if rotating_globe:
                if twin_globes:
                    if i == 0:
                        ax = fig.add_subplot(121, projection=ccrs.Orthographic(
                            central_longitude=lon_0+t*dt, central_latitude=lat_0))
                    if i == 1:
                        ax = fig.add_subplot(122, projection=ccrs.Orthographic(
                            central_longitude=lon_0+180+t*dt, central_latitude=lat_0))
                if not twin_globes:
                    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Orthographic(
                        central_longitude=lon_0+t*dt, central_latitude=lat_0))
            # Drawing the map decorations
            if draw_background_map:
                ax.stock_img()
            if draw_coastlines:
                ax.coastlines(color=coastlines_edgecolor)
            if draw_country_borders:
                ax.add_feature(country_borders, linewidth=0.8,
                               edgecolor=country_edgecolor, alpha=0.5)
            if draw_gridlines:
                ax.gridlines(draw_labels=draw_gridlines_labels, linewidth=0.6,
                             color=gridlines_edgecolor, alpha=0.5, linestyle='--')
            # Plotting the data
            img = None
            if var is not None:
                if composite_steps:
                    # composite_steps renders each slice as a single solid colour drawn
                    # from cmap.colors[j]. vmin/vmax are accepted but ignored.
                    # When composite_labels is given, the (misleading) colorbar is
                    # suppressed and replaced by a Patch-based legend; otherwise the
                    # colorbar from the LAST slice is kept (legacy behaviour).
                    if not hasattr(cmap, 'colors'):
                        raise ValueError(
                            "plot1xr: composite_steps requires a discrete colormap. "
                            "Set cmap_discrete=True with cmap_discrete_classes >= len(plotstep)."
                        )
                    use_legend = composite_labels is not None
                    vplt = var.sel({'time': plotstep})
                    for j in range(len(plotstep)):
                        jt = plotstep[j]
                        if use_legend:
                            # No per-slice colorbar; legend will be added after the loop
                            img = map_layer(
                                ax, vplt.sel(time=jt), method=method,
                                cmap=mcolors.ListedColormap(cmap.colors[j]),
                                vmin=vmin, vmax=vmax, mask=mask, clip=clip,
                                add_colorbar=False,
                            )
                        else:
                            img = map_layer(
                                ax, vplt.sel(time=jt), method=method,
                                cmap=mcolors.ListedColormap(cmap.colors[j]),
                                vmin=vmin, vmax=vmax, mask=mask, clip=clip,
                                add_colorbar=True,
                                cbar_kwargs={'shrink': 0.6, 'pad': pad,
                                             'orientation': cmap_orientation,
                                             'extend': cbar_extend},
                            )
                            if jt != plotstep[-1]:
                                img.colorbar.remove()
                    # Building the Patch legend, one entry per slice, using the EXACT
                    # colours that were rendered (cmap.colors[j])
                    if use_legend:
                        handles = [
                            mpatches.Patch(color=cmap.colors[j],
                                           label=composite_labels[j])
                            for j in range(len(plotstep))
                        ]
                        ax.legend(handles=handles, loc=composite_legend_loc,
                                  framealpha=0.9, fontsize=9)
                else:
                    try:
                        vplt = var.isel(time=t)
                    except (KeyError, ValueError):
                        vplt = var
                    img = map_layer(
                        ax, vplt, method=method, cmap=cmap, levels=levels, colors=colors,
                        vmin=vmin, vmax=vmax, mask=mask, clip=clip,
                        add_colorbar=True,
                        cbar_kwargs={'shrink': 0.6, 'pad': pad,
                                     'orientation': cmap_orientation,
                                     'extend': cbar_extend},
                    )
                # Suppressing the colorbar on the first of two twin-globe panels
                # (guarded against the no-colorbar case used by composite_labels)
                if il > 1 and i == 0 and img is not None and img.colorbar is not None:
                    img.colorbar.remove()
            # Suppressing the colorbar entirely if requested (guarded as above)
            if cmap_orientation is None and img is not None and img.colorbar is not None:
                img.colorbar.remove()
            # Plotting the scatter-point overlays
            if scatter_points is not None:
                ax.scatter(scatter_points['x'], scatter_points['y'], 64,
                           marker='x', color='darkred', transform=ccrs.PlateCarree())
                for j in range(len(scatter_points['name'])):
                    ax.text(scatter_points['x'][j], scatter_points['y'][j],
                            scatter_points['name'][j], size=8, color='black',
                            transform=ccrs.PlateCarree(), ha='left', va='bottom',
                            path_effects=[pe.withStroke(linewidth=4, foreground='white')])
            # Applying the extent AFTER drawing: pcolormesh (and scatter) autoscale the view
            # to the data, which crops a global Equal Earth frame to the data's latitudes
            _apply_extent(ax, extent)
            # Building the per-frame title and timestep subtitle
            # In animation mode, the title (constant) and the timestep (per-frame) are
            # rendered as two separate text artists with a clear visual hierarchy:
            #   - title: bold, default font size
            #   - timestep: smaller, italic, dim grey, positioned just above the axes
            # In static and composite modes, the legacy single-title behaviour is
            # preserved (title and timestep concatenated with a newline).
            #
            # The timestep is read from var.time[t] whenever the data has a time axis
            # and t is in range, regardless of whether the user explicitly set plotstep
            # (this fixes the case of animated=True without plotstep, where animations
            # used to render with no visible date stamp at all).
            timestep_str = None
            if var is not None and not composite_steps and 'time' in getattr(var, 'dims', ()):
                try:
                    timestep_str = str(np.asarray(var.time[t].dt.strftime("%Y-%m-%d")))
                except (AttributeError, IndexError, TypeError):
                    try:
                        timestep_str = str(np.asarray(var.time[t]))
                    except (IndexError, TypeError):
                        timestep_str = None
            if animated and timestep_str is not None:
                # Two-artist layout: bold title + italic timestep subtitle
                ax.set_title(title or '', fontweight='bold', pad=20)
                ax.text(0.5, 1.05, timestep_str,
                        transform=ax.transAxes,
                        ha='center', va='bottom',
                        fontsize=9, style='italic', color='dimgray')
            else:
                # Static / composite path: legacy concatenated single title
                tlt = title
                if plotstep is not None and var is not None:
                    if composite_steps:
                        tlt = (title or '') + '\n' + str(plotstep)
                    elif timestep_str is not None:
                        tlt = (title or '') + '\n' + timestep_str
                if tlt is not None:
                    ax.set_title(tlt)

    # Rendering: animated path or single static frame
    if animated and var is not None:
        print(f'Creating the animation over the {step_dim_name} dimension...')
        if animation_frames is None:
            animation_frames = len(var.time)
        anim = FuncAnimation(fig, animate, frames=animation_frames,
                             interval=animation_interval)
        # Attach the FuncAnimation to the Figure so it survives function exit;
        # without this, matplotlib emits a "deleted without rendering" warning when
        # the animation is not saved
        fig._anim = anim
        if save:
            save_kwargs = {}
            if animation_writer is not None:
                save_kwargs['writer'] = animation_writer
            anim.save(file_name.replace('.png', '_animated.gif'), **save_kwargs)
    else:
        # Static path: render exactly once
        animate(t)
    # Saving the figure if requested. We do NOT call plt.show() here -- in Jupyter
    # the figure auto-renders when the function call is the last cell expression;
    # in scripts the caller can call plt.show() explicitly. This avoids the "shown
    # twice" issue that occurs when both plt.show() and an auto-render fire.
    if save and not (animated and var is not None):
        fig.savefig(file_name)
    return fig

# Function to plot a panel of maps showing different timesteps of an xarray.DataArray
def plotPanel(
    var,
    nrow: int=1,
    ncol: int=1,
    plotstep: int=1,
    step_dim_name: Optional[str]=None,
    title: Optional[str]=None,
    vmin: Optional[float]=None,
    vmax: Optional[float]=None,
    cmap='inferno',
    cmap_discrete: bool=False,
    cmap_discrete_classes: int=2,
    cmap_orientation: str='horizontal',
    alpha: Optional[float]=None,
    proj=None,
    extent: Optional[Sequence[float]]=None,
    draw_background_map: bool=False,
    draw_coastlines: bool=False,
    coastlines_edgecolor: str='black',
    draw_country_borders: bool=False,
    country_edgecolor: str='black',
    draw_gridlines: bool=False,
    gridlines_edgecolor: str='lightgray',
    draw_gridlines_labels: bool=False,
    scatter_points: Optional[Dict[str, Any]]=None,
    width: float=14,
    height: float=4,
    save: bool=False,
    file_name: str='plotPanel.png',
    method: str='imshow',
    recentre: bool=False,
    clip: Optional[Sequence[float]]=None,
    levels: Optional[Sequence[float]]=None,
    colors: Optional[Sequence[Any]]=None,
    mask=None,
):
    """
    Plots a panel of maps showing successive timesteps of an xarray.DataArray on a single
    figure, with a shared colorbar. Useful for showing the progression of a feature over
    time without using an animation.
    The panel layout is nrow x ncol; the i-th panel (0-indexed in row-major order) shows
    the timestep at index i*plotstep along the time-like dimension. The shared colorbar
    spans the bottom (cmap_orientation='horizontal') or the right (cmap_orientation='vertical')
    of the figure.
    The data CRS is assumed to be PlateCarree (regular lat-lon, -180-180 longitude). Data on
    a 0-360 longitude grid will plot but with a discontinuity at the antimeridian.
    :param var: xarray.DataArray with a time-like dimension and lat, lon dimensions
    :param nrow: integer representing the number of panel rows (default 1)
    :param ncol: integer representing the number of panel columns (default 1)
    :param plotstep: integer representing the spacing between consecutive panels along the
                     time dimension (default 1)
    :param step_dim_name: string representing the name of the time-like dimension if not
                          'time' (default None)
    :param title: string representing the colorbar label (default None, falls back to
                  var.long_name if available)
    :param vmin: float representing the lower bound of the colormap (default None)
    :param vmax: float representing the upper bound of the colormap (default None)
    :param cmap: string or matplotlib colormap representing the colour palette (default 'inferno')
    :param cmap_discrete: bool indicating whether to discretise the colormap (default False)
    :param cmap_discrete_classes: integer representing the number of discrete classes (default 2)
    :param cmap_orientation: string representing the colorbar orientation ('horizontal' or
                             'vertical'); default 'horizontal'
    :param alpha: optional float representing a uniform alpha applied when cmap_discrete is True
    :param proj: cartopy projection for the panel axes (default ccrs.PlateCarree(central_longitude=0))
    :param extent: optional [west, east, south, north] in degrees, or 'global'; applied after the
                   data are drawn (default None)
    :param draw_background_map: bool indicating whether to draw the blue-marble background (default False)
    :param draw_coastlines: bool indicating whether to draw coastlines (default False)
    :param coastlines_edgecolor: string representing the coastlines colour (default 'black')
    :param draw_country_borders: bool indicating whether to draw country borders (default False)
    :param country_edgecolor: string representing the country-borders colour (default 'black')
    :param draw_gridlines: bool indicating whether to draw lat/lon gridlines (default False)
    :param gridlines_edgecolor: string representing the gridlines colour (default 'lightgray')
    :param draw_gridlines_labels: bool indicating whether to label the gridlines (default False)
    :param scatter_points: optional dict with keys 'x', 'y', 'name' for point overlays (default None)
    :param width: float representing the figure width in inches (default 14)
    :param height: float representing the figure height in inches (default 4)
    :param save: bool indicating whether to save the figure (default False)
    :param file_name: string representing the output path (default 'plotPanel.png')
    :param method: string, 'imshow' (default) or 'pcolormesh' (see plot1xr)
    :param recentre: bool, convert longitudes to -180..180 before drawing (default False)
    :param clip: optional (lo, hi) applied to a copy of the data before drawing
    :param levels: optional class boundaries for a classified map, with colors (see plot1xr)
    :param colors: optional sequence of class colours, one per class
    :param mask: optional boolean xarray.DataArray or array of the map's shape, True = keep
    :return: returns the matplotlib.figure.Figure object. The function does NOT call
             plt.show(); in Jupyter the figure auto-renders when the function call is the
             last expression of a cell. In scripts, call plt.show() explicitly if needed.
             A warning is issued for nrow*ncol == 1 layouts, since plot1xr is the more
             appropriate function for single-panel maps.
    """
    # Resetting any seaborn theme that may bleed into the figure styling
    sns.reset_defaults()
    # Validating panel layout inputs
    if nrow < 1 or ncol < 1 or plotstep < 1:
        raise ValueError(
            f"plotPanel: nrow ({nrow}), ncol ({ncol}) and plotstep ({plotstep}) "
            f"must all be >= 1."
        )
    # Warning when the layout is 1x1: plot1xr is the more appropriate function
    if nrow == 1 and ncol == 1:
        warnings.warn(
            "plotPanel: nrow*ncol == 1; for single-panel maps, plot1xr is more "
            "appropriate (cleaner colorbar layout, more rendering modes). "
            "Proceeding with plotPanel anyway."
        )
    # Tracking whether vmin/vmax were user-supplied (for cbar 'extend' decision)
    vmin_user_supplied = vmin is not None
    vmax_user_supplied = vmax is not None
    # Setting the default projection lazily
    if proj is None:
        proj = ccrs.PlateCarree(central_longitude=0)
    # Resolving the time dimension name (auto-detect from common aliases if not given)
    # and renaming it to 'time' on a copy so downstream code can use a single name
    resolved_dim = _resolve_time_dim(var, step_dim_name)
    if resolved_dim is None:
        raise ValueError(
            f"plotPanel: could not find a time-like dimension on var. "
            f"Available dims: {list(var.dims)}. Pass step_dim_name explicitly."
        )
    if resolved_dim != 'time':
        var = var.rename({resolved_dim: 'time'})
    if (levels is None) != (colors is None):
        raise ValueError("plotPanel: levels and colors must be given together.")
    if levels is not None and cmap_discrete:
        raise ValueError("plotPanel: levels/colors replace cmap_discrete.")
    if recentre:
        var = recentre_lon(var)
        if isinstance(mask, xr.DataArray):
            mask = recentre_lon(mask)
    # Validating the panel layout against the available time steps
    n_panels = nrow * ncol
    max_index = (n_panels - 1) * plotstep
    if max_index >= len(var.time):
        raise ValueError(
            f"plotPanel: the requested layout requires time index {max_index} "
            f"but var has only {len(var.time)} timesteps. "
            f"Reduce nrow*ncol or plotstep."
        )
    # Resolving the colormap range lazily (avoid materialising dask-backed arrays)
    # (finite values only, as in plot1xr)
    if levels is None and (vmin is None or vmax is None):
        lo, hi = _finite_range(var if clip is None else var.clip(clip[0], clip[1]))
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    # Determining the colorbar 'extend' setting (arrows only when user clipped the range)
    if vmin_user_supplied and vmax_user_supplied:
        cbar_extend = 'both'
    elif vmin_user_supplied:
        cbar_extend = 'min'
    elif vmax_user_supplied:
        cbar_extend = 'max'
    else:
        cbar_extend = 'neither'
    # Resolving the discrete colormap if requested
    if cmap_discrete:
        if alpha is not None:
            cmap = alpha_cmap(cmap, alpha, cmap_discrete_classes)
        else:
            cmap = custom_cmap(cmap, cmap_discrete_classes, 1, 1, 1)
    # Pre-building the country-borders feature once (used across every panel if requested)
    if draw_country_borders:
        country_borders = cartopy.feature.NaturalEarthFeature(
            category='cultural',
            name='admin_0_boundary_lines_land',
            scale='50m',
            facecolor='none',
        )
    # Computing the colorbar pad (extra padding when gridline labels are drawn)
    pad = 0.03
    if draw_gridlines_labels:
        pad = pad + 0.05
    # Resolving the colorbar label default from the parent DataArray (NOT the last
    # slice, which would propagate any per-slice attribute drift)
    if title is None:
        title = var.attrs.get('long_name', '')
    # Creating the figure
    # Note: constrained_layout is NOT used here because plotPanel manually positions the
    # shared colorbar via subplots_adjust(), which is incompatible with constrained_layout.
    fig = plt.figure(figsize=(width, height))
    # Looping over the panels
    img = None
    for i in range(n_panels):
        ax = fig.add_subplot(nrow, ncol, i + 1, projection=proj)
        # Drawing the map decorations
        if draw_background_map:
            ax.stock_img()
        if draw_coastlines:
            ax.coastlines(color=coastlines_edgecolor)
        if draw_country_borders:
            ax.add_feature(country_borders, linewidth=0.8,
                           edgecolor=country_edgecolor, alpha=0.5)
        if draw_gridlines:
            ax.gridlines(draw_labels=draw_gridlines_labels, linewidth=0.6,
                         color=gridlines_edgecolor, alpha=0.5, linestyle='--')
        # Selecting the timestep for this panel and plotting (no per-panel colorbar)
        vplt = var.isel(time=i * plotstep)
        img = map_layer(
            ax, vplt, method=method, cmap=cmap, levels=levels, colors=colors,
            vmin=vmin, vmax=vmax, mask=mask, clip=clip, add_colorbar=False,
            **({'interpolation': 'antialiased'} if method == 'imshow' else {}),
        )
        # Plotting the scatter-point overlays
        if scatter_points is not None:
            ax.scatter(scatter_points['x'], scatter_points['y'], 64,
                       marker='x', color='darkred', transform=ccrs.PlateCarree())
            for j in range(len(scatter_points['name'])):
                ax.text(scatter_points['x'][j], scatter_points['y'][j],
                        scatter_points['name'][j], size=8, color='black',
                        transform=ccrs.PlateCarree(), ha='left', va='bottom',
                        path_effects=[pe.withStroke(linewidth=4, foreground='white')])
        # Applying the extent after drawing (see plot1xr)
        _apply_extent(ax, extent)
        # Setting the panel title from the time-coordinate value
        try:
            tlt = str(np.asarray(var.time[i * plotstep].dt.strftime("%Y-%m-%d")))
        except (AttributeError, IndexError, TypeError):
            try:
                tlt = str(np.asarray(var.time[i * plotstep]))
            except (IndexError, TypeError):
                tlt = ''
        ax.set_title(tlt)
    # Adding the shared colorbar via manual placement
    if cmap_orientation == 'horizontal':
        plt.subplots_adjust(bottom=0.1)
        # Colorbar axis: [left, bottom, width, height] in figure coordinates
        cax = fig.add_axes([0.15, 0.0, 0.70, 0.024])
        clb = plt.colorbar(img, cax=cax, orientation='horizontal', extend=cbar_extend)
        clb.ax.tick_params(labelsize=10)
        clb.ax.set_title(title, fontsize=11)
    elif cmap_orientation == 'vertical':
        plt.subplots_adjust(right=0.9)
        cax = fig.add_axes([0.92, 0.15, 0.024, 0.70])
        clb = plt.colorbar(img, cax=cax, orientation='vertical', extend=cbar_extend)
        clb.ax.tick_params(labelsize=10)
        clb.ax.get_yaxis().labelpad = 15
        clb.ax.set_ylabel(title, fontsize=11, rotation=90)
    # Saving the figure if requested. We do NOT call plt.show() here (see plot1xr).
    if save:
        fig.savefig(file_name)
    return fig

# Function to plot named bounding boxes (regions) on a map
def plot_regions_on_map(
    bbox_dict: Dict[str, Any],
    title: Optional[str]='Selected Regions of Interest',
    proj=None,
    extent: Optional[Sequence[float]]=None,
    facecolor: str='lightgrey',
    country_edgecolor: str='white',
    box_edgecolor: str='red',
    box_linewidth: float=2,
    label_color: str='darkred',
    label_fontsize: float=12,
    draw_gridlines: bool=True,
    width: float=12,
    height: float=8,
    save: bool=False,
    file_name: str='plot_regions_on_map.png',
):
    """
    Plots named bounding boxes (regions) on a world map, e.g. to check the domains of a
    regional run before launching it. Each box is drawn with a transparent face and a
    coloured edge, and labelled with its upper-cased name at its centre.
    Country polygons come from Natural Earth (110m) through cartopy, which downloads them
    on first use and caches them locally.
    :param bbox_dict: dict mapping a region name to its bounding box, given either directly
                      as [lon1, lon2, lat1, lat2] or as the first element of a list, e.g.
                      {'eu': [[-25, 55, 20, 75], 1000000]}, as used by the drought tracking
                      workflows (the extra elements are ignored). The box order is the same
                      as the bbox of read_nc_xr, in degrees on a -180..180 grid.
    :param title: string representing the figure title (default 'Selected Regions of Interest')
    :param proj: cartopy projection for the map axes (default ccrs.PlateCarree())
    :param extent: optional sequence [west, east, south, north] in degrees; if None the
                   whole globe is shown (default None)
    :param facecolor: string representing the land/country fill colour (default 'lightgrey')
    :param country_edgecolor: string representing the country-border colour (default 'white')
    :param box_edgecolor: string representing the bounding-box edge colour (default 'red')
    :param box_linewidth: float representing the bounding-box edge width (default 2)
    :param label_color: string representing the region-label colour (default 'darkred')
    :param label_fontsize: float representing the region-label font size (default 12)
    :param draw_gridlines: bool indicating whether to draw labelled lat/lon gridlines (default True)
    :param width: float representing the figure width in inches (default 12)
    :param height: float representing the figure height in inches (default 8)
    :param save: bool indicating whether to save the figure to file_name (default False)
    :param file_name: string representing the output path (default 'plot_regions_on_map.png')
    :return: returns the matplotlib.figure.Figure object. The function does NOT call
             plt.show(); in Jupyter the figure auto-renders when the function call is the
             last expression of a cell. In scripts, call plt.show() explicitly if needed.
    """
    # Validating and normalising the bounding boxes
    if not isinstance(bbox_dict, dict) or len(bbox_dict) == 0:
        raise ValueError("plot_regions_on_map: bbox_dict must be a non-empty dict of {name: bbox}.")
    boxes = {}
    for name, value in bbox_dict.items():
        bbox = value[0] if len(value) > 0 and hasattr(value[0], '__len__') else value
        if len(bbox) != 4:
            raise ValueError(
                f"plot_regions_on_map: bbox of '{name}' must be [lon1, lon2, lat1, lat2]; got {bbox}."
            )
        lon1, lon2, lat1, lat2 = (float(x) for x in bbox)
        if lon1 >= lon2 or lat1 >= lat2:
            raise ValueError(
                f"plot_regions_on_map: bbox of '{name}' must satisfy lon1<lon2 and lat1<lat2; got {bbox}."
            )
        boxes[name] = (lon1, lon2, lat1, lat2)
    # Preparing the map
    sns.reset_defaults()
    if proj is None:
        proj = ccrs.PlateCarree()
    data_crs = ccrs.PlateCarree()
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    if extent is not None:
        ax.set_extent(extent, crs=data_crs)
    else:
        ax.set_global()
    countries = cartopy.feature.NaturalEarthFeature(
        category='cultural', name='admin_0_countries', scale='110m',
        facecolor=facecolor, edgecolor=country_edgecolor,
    )
    ax.add_feature(countries, linewidth=0.5, zorder=1)
    # Drawing the bounding boxes and their labels
    draw_boxes(ax, boxes, edgecolor=box_edgecolor, linewidth=box_linewidth, labels=True,
               label_color=label_color, label_fontsize=label_fontsize)
    # Formatting
    if draw_gridlines:
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
    if title:
        ax.set_title(title, fontsize=16)
    if save:
        fig.savefig(file_name, bbox_inches='tight')
    return fig

# Function to draw [lon1, lon2, lat1, lat2] boxes into an existing cartopy axes
def draw_boxes(
    ax,
    boxes,
    edgecolor='red',
    linewidth: float=2,
    linestyle='-',
    alpha: float=1.0,
    labels=False,
    label_color='darkred',
    label_fontsize: float=12,
    zorder: float=3,
):
    """
    Draws rectangular regions as outlines whose edges follow parallels and meridians on any
    projection (edges densified to 100 points).
    :param ax: cartopy GeoAxes to draw into
    :param boxes: dict {name: bbox} or a sequence of bboxes; each bbox is [lon1, lon2, lat1, lat2]
                  in degrees on -180..180, or the tracking-workflow form [[lon1, lon2, lat1, lat2], ...]
                  (extra elements ignored)
    :param edgecolor: outline colour (default 'red')
    :param linewidth: float, outline width in points (default 2)
    :param linestyle: matplotlib line style, e.g. '-', '--' or (0, (3, 2)) (default '-')
    :param alpha: float, outline opacity (default 1)
    :param labels: False (default), True to write the upper-cased dict keys at the box centres,
                   or a sequence of label strings, one per box
    :param label_color: label colour (default 'darkred')
    :param label_fontsize: float, label font size (default 12)
    :param zorder: float, drawing order of the outlines (labels are drawn at zorder + 1)
    :return: returns the list of matplotlib.patches.Polygon, one per box
    """
    if isinstance(boxes, dict):
        names, values = list(boxes.keys()), list(boxes.values())
    else:
        values = list(boxes)
        names = [str(i) for i in range(len(values))]
    if labels is True:
        texts = [str(n).upper() for n in names]
    elif labels is False or labels is None:
        texts = None
    else:
        texts = list(labels)
        if len(texts) != len(values):
            raise ValueError(f"draw_boxes: {len(texts)} labels for {len(values)} boxes.")
    data_crs = ccrs.PlateCarree()
    patches = []
    for k, value in enumerate(values):
        lon1, lon2, lat1, lat2 = _normalise_box(value, 'draw_boxes')
        lons = np.linspace(lon1, lon2, 100)
        lats = np.linspace(lat1, lat2, 100)
        ring = np.concatenate([
            np.column_stack([lons, np.full_like(lons, lat1)]),
            np.column_stack([np.full_like(lats, lon2), lats]),
            np.column_stack([lons[::-1], np.full_like(lons, lat2)]),
            np.column_stack([np.full_like(lats, lon1), lats[::-1]]),
        ])
        patch = mpatches.Polygon(
            ring, closed=True, facecolor='none', edgecolor=edgecolor, linewidth=linewidth,
            linestyle=linestyle, alpha=alpha, transform=data_crs, zorder=zorder,
        )
        ax.add_patch(patch)
        patches.append(patch)
        if texts is not None:
            ax.text((lon1 + lon2) / 2, (lat1 + lat2) / 2, texts[k], fontsize=label_fontsize,
                    ha='center', va='center', color=label_color, weight='bold',
                    transform=data_crs, zorder=zorder + 1)
    return patches

# Function to apply a display style to a cartopy map axes
def style_map_axes(ax, style=None, coastlines: bool=False):
    """
    Applies a style's background and outline colours to a GeoAxes, and optionally draws the
    coastlines in the style's colour and width.
    :param ax: cartopy GeoAxes
    :param style: style name or dict (see get_style); default: the figure's style or 'light'
    :param coastlines: bool, draw coastlines (default False)
    :return: returns the resolved style dict
    """
    st = _fig_style(ax.figure, style)
    ax.set_facecolor(st['bg'])
    ax.spines['geo'].set_edgecolor(st['outline'])
    if coastlines:
        ax.coastlines(linewidth=st['coast_lw'], color=st['coast'])
    return st

# Function to apply a display style to a colour bar
def style_colorbar(cb, style=None, label: Optional[str]=None, fontsize: Optional[float]=None):
    """
    Colours the ticks, tick labels, outline and label of a colour bar with a style.
    :param cb: matplotlib Colorbar
    :param style: style name or dict (see get_style); default: the figure's style or 'light'
    :param label: optional colour-bar label
    :param fontsize: optional tick-label size (default: the style's 'colorbar_size'); the label
                     is one point larger
    :return: returns the colour bar
    """
    st = _fig_style(cb.ax.figure, style)
    fs = fontsize or st['colorbar_size']
    cb.ax.tick_params(colors=st['fg'], labelsize=fs)
    cb.outline.set_edgecolor(st['bg'])
    if label is not None:
        cb.set_label(label, color=st['fg'], fontsize=fs + 1)
    return cb

# Function to draw a classified colour bar with one label per class
def class_colorbar(
    fig,
    mappable,
    cax_rect: Sequence[float],
    labels: Sequence[str],
    end_labels: Optional[Sequence[str]]=('drier', 'wetter'),
    end_colors: Optional[Sequence[Any]]=None,
    style=None,
    fontsize: Optional[float]=None,
):
    """
    Draws a horizontal colour bar for a classified map (one colour per class, classes of any
    width) with one label centred under each class and optional captions at both ends.
    :param fig: matplotlib Figure
    :param mappable: the artist returned by map_layer for a classified map, or a tuple
                     (cmap, norm) with a BoundaryNorm (see class_cmap)
    :param cax_rect: [left, bottom, width, height] of the colour bar in figure fractions
    :param labels: one label per class
    :param end_labels: optional (left, right) captions placed under the bar ends (default
                       ('drier', 'wetter')); None for none
    :param end_colors: optional (left, right) caption colours (default: first and last class colours)
    :param style: style name or dict (see get_style); default: the figure's style or 'light'
    :param fontsize: optional label size (default: the style's 'colorbar_size')
    :return: returns the matplotlib Colorbar
    """
    st = _fig_style(fig, style)
    if isinstance(mappable, tuple):
        cmap, norm = mappable
    else:
        cmap, norm = mappable.get_cmap(), mappable.norm
    if not isinstance(norm, mcolors.BoundaryNorm):
        raise ValueError("class_colorbar: needs a classified map (BoundaryNorm), e.g. from map_layer(levels=..., colors=...).")
    bounds = np.asarray(norm.boundaries, dtype=float)
    if len(labels) != len(bounds) - 1:
        raise ValueError(f"class_colorbar: {len(labels)} labels for {len(bounds) - 1} classes.")
    fs = fontsize or st['colorbar_size']
    cax = fig.add_axes(cax_rect)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_ticks(list((bounds[:-1] + bounds[1:]) / 2), labels=list(labels))
    cb.ax.tick_params(colors=st['fg'], labelsize=fs, length=0)
    cb.outline.set_edgecolor(st['bg'])
    if end_labels is not None:
        if end_colors is None:
            end_colors = (cmap(0), cmap(cmap.N - 1))
        x0, y0, w, h = cax_rect
        fig.text(x0, y0 - h, end_labels[0], color=end_colors[0], fontsize=fs + 1, va='top', weight='bold')
        fig.text(x0 + w, y0 - h, end_labels[1], color=end_colors[1], fontsize=fs + 1, va='top', ha='right', weight='bold')
    return cb

# Function to build a fixed-layout canvas of map axes
def map_canvas(
    size_px: Sequence[int]=(1080, 1350),
    dpi: int=100,
    style='dark',
    maps: Optional[Dict[str, Any]]=None,
    global_extent: bool=True,
):
    """
    Builds a figure with map axes at fixed positions (figure fractions, as in fig.add_axes),
    instead of constrained_layout, which moves axes between frames and makes animations jitter.
    Every frame built with the same arguments is pixel-identical outside the data.
    :param size_px: (width, height) in pixels (default (1080, 1350), 4:5 portrait); even values
                    are needed for an H.264 video (see assemble_video)
    :param dpi: int, dots per inch; the figure size in inches is size_px / dpi (default 100)
    :param style: style name or dict (see get_style), stored on the figure so that add_header,
                  add_footer, callout and the colour-bar helpers use it by default (default 'dark')
    :param maps: dict {name: ([left, bottom, width, height], projection)}; e.g.
                 {'main': ([0.01, 0.47, 0.98, 0.39], ccrs.EqualEarth())}
    :param global_extent: bool, set each map to the whole globe (default True)
    :return: returns (figure, dict of GeoAxes by name). Save with fig.savefig(path, dpi=dpi)
    """
    st = get_style(style)
    w, h = size_px
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor=st['bg'])
    fig._xnc_style = st
    axes = {}
    for name, (rect, proj) in (maps or {}).items():
        ax = fig.add_axes(rect, projection=proj)
        style_map_axes(ax, st)
        if global_extent:
            ax.set_global()
        axes[name] = ax
    return fig, axes

# Function to write a header (title, subtitle and time label) on a canvas
def add_header(
    fig,
    title: str,
    subtitle: Optional[str]=None,
    time_label: Optional[str]=None,
    style=None,
    x: float=0.05,
    top: float=0.955,
):
    """
    Writes a bold title and a muted subtitle at the top left and a bold time label at the right.
    :param fig: matplotlib Figure (e.g. from map_canvas)
    :param title: title text
    :param subtitle: optional subtitle text, below the title
    :param time_label: optional right-aligned text below the subtitle (e.g. from step_label)
    :param style: style name or dict (see get_style); default: the figure's style or 'light'
    :param x: float, left margin in figure fraction; the time label is aligned at 1 - x (default 0.05)
    :param top: float, top of the title in figure fraction (default 0.955)
    :return: returns a dict of the Text artists ('title', 'subtitle', 'time_label')
    """
    st = _fig_style(fig, style)
    out = {'title': fig.text(x, top, title, color=st['fg'], fontsize=st['title_size'], weight='bold', va='top')}
    if subtitle:
        out['subtitle'] = fig.text(x, top - 0.045, subtitle, color=st['muted'], fontsize=st['subtitle_size'], va='top')
    if time_label:
        out['time_label'] = fig.text(1 - x, top - 0.09, time_label, color=st['fg'], fontsize=st['time_size'],
                                     ha='right', va='top', weight='bold')
    return out

# Function to write footer text blocks on a canvas
def add_footer(
    fig,
    lines: Sequence[str],
    style=None,
    x: float=0.05,
    y: Optional[Sequence[float]]=None,
):
    """
    Writes footer text blocks at the bottom left: every block but the last in the muted
    colour (e.g. data credit), the last in the foreground colour (e.g. a package line).
    :param fig: matplotlib Figure (e.g. from map_canvas)
    :param lines: sequence of text blocks (a block may contain newlines)
    :param style: style name or dict (see get_style); default: the figure's style or 'light'
    :param x: float, left margin in figure fraction (default 0.05)
    :param y: optional top positions of the blocks in figure fraction; by default the last
              block at 0.03 and the others 0.045 apart above it
    :return: returns the list of Text artists
    """
    st = _fig_style(fig, style)
    n = len(lines)
    if y is None:
        y = [0.03 + 0.045 * (n - 1 - k) for k in range(n)]
    if len(y) != n:
        raise ValueError(f"add_footer: {len(y)} positions for {n} blocks.")
    out = []
    for k, (text, yk) in enumerate(zip(lines, y)):
        last = k == n - 1
        out.append(fig.text(x, yk, text, color=st['fg'] if last else st['muted'],
                            fontsize=st['footer_size'] + (1 if last else 0), va='top', linespacing=1.4))
    return out

def _get_renderer(fig):
    """Renderer of a figure, for measuring text extents before saving."""
    if hasattr(fig.canvas, 'get_renderer'):
        return fig.canvas.get_renderer()
    return fig._get_renderer()

def _keep_inside(ann, keep_out=None, margin_pt: float=4, max_iter: int=8):
    """
    Shifts a call-out's text box (in offset points) so that it lies inside the figure and
    outside the keep-out rectangles ([left, bottom, width, height] in figure fractions).
    """
    from matplotlib.text import Text
    fig = ann.figure
    renderer = _get_renderer(fig)
    W, H = fig.bbox.width, fig.bbox.height
    px_per_pt = fig.dpi / 72.0
    pad = 0.55 * ann.get_fontsize() * px_per_pt   # boxstyle round,pad=0.55 (in font sizes)
    m = margin_pt * px_per_pt
    rects = [(r[0] * W, r[1] * H, (r[0] + r[2]) * W, (r[1] + r[3]) * H) for r in (keep_out or [])]
    for _ in range(max_iter):
        ann.update_positions(renderer)
        tb = Text.get_window_extent(ann, renderer)
        x0, y0, x1, y1 = tb.x0 - pad, tb.y0 - pad, tb.x1 + pad, tb.y1 + pad
        dx = dy = 0.0
        # Inside the figure
        if x0 < m:
            dx = m - x0
        elif x1 > W - m:
            dx = (W - m) - x1
        if y0 < m:
            dy = m - y0
        elif y1 > H - m:
            dy = (H - m) - y1
        # Outside the keep-out rectangles: the smallest move that clears the first overlap
        if dx == 0 and dy == 0:
            for rx0, ry0, rx1, ry1 in rects:
                if x0 < rx1 + m and x1 > rx0 - m and y0 < ry1 + m and y1 > ry0 - m:
                    moves = [((rx0 - m) - x1, 0.0), ((rx1 + m) - x0, 0.0), (0.0, (ry0 - m) - y1), (0.0, (ry1 + m) - y0)]
                    moves = [mv for mv in moves if m <= x0 + mv[0] and x1 + mv[0] <= W - m
                             and m <= y0 + mv[1] and y1 + mv[1] <= H - m] or moves
                    dx, dy = min(moves, key=lambda mv: abs(mv[0]) + abs(mv[1]))
                    break
        if dx == 0 and dy == 0:
            break
        xa, ya = ann.xyann
        ann.xyann = (xa + dx / px_per_pt, ya + dy / px_per_pt)
    return ann

# Function to draw a call-out box with a leader line to a point on a map
def callout(
    ax,
    lon: float,
    lat: float,
    text: str,
    offset_pt: Sequence[float]=(0, 0),
    *,
    title: Optional[str]=None,
    source: Optional[str]=None,
    wrap: int=34,
    style=None,
    compact: bool=False,
    keep_out: Optional[Sequence[Sequence[float]]]=None,
    fontsize: Optional[float]=None,
    zorder: float=10,
):
    """
    Draws a rounded text box offset from a map point, joined to it by a leader line, and moves
    the box back inside the figure (and out of keep_out rectangles) if it would cross an edge.
    Call it after the map extent is set (map_canvas axes are global). All wording is the caller's.
    :param ax: cartopy GeoAxes
    :param lon: float, longitude of the point (degrees)
    :param lat: float, latitude of the point (degrees)
    :param text: body text, wrapped at `wrap` characters (in compact mode: the whole one-line label)
    :param offset_pt: (dx, dy) of the box centre from the point, in points (default (0, 0))
    :param title: optional first line (e.g. 'SOMALIA  ·  January')
    :param source: optional last line (e.g. a source and date), wrapped at wrap + 6 characters
    :param wrap: int, wrap width of the body in characters (default 34)
    :param style: style name or dict (see get_style); default: the figure's style or 'light'
    :param compact: bool, one-line label without title, source or wrapping, in a smaller font
                    (e.g. 'Somalia, Jan' on a summary frame) (default False)
    :param keep_out: optional list of [left, bottom, width, height] figure-fraction rectangles
                     the box must avoid (title, time label, colour bar)
    :param fontsize: optional font size (default: the style's 'callout_size', 10 in compact mode)
    :param zorder: float, drawing order (default 10)
    :return: returns the matplotlib Annotation
    """
    st = _fig_style(ax.figure, style)
    if compact:
        label = text
        fs = fontsize or 10
    else:
        parts = ([title] if title else []) + [textwrap.fill(text, wrap)]
        if source:
            parts.append(textwrap.fill(source, wrap + 6))
        label = '\n'.join(parts)
        fs = fontsize or st['callout_size']
    ann = ax.annotate(
        label, xy=(lon, lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
        xytext=tuple(offset_pt), textcoords='offset points', annotation_clip=False,
        color=st['fg'], fontsize=fs, ha='center', va='center', linespacing=1.35, zorder=zorder,
        bbox=dict(boxstyle='round,pad=0.55', fc=st['callout_face'], ec=st['accent'], lw=1.0, alpha=0.95),
        arrowprops=dict(arrowstyle='-', color=st['accent'], lw=1.0, shrinkA=0, shrinkB=2),
    )
    _keep_inside(ann, keep_out)
    return ann

def _as_timestamp(ts):
    """Pandas Timestamp for datetime-like input; cftime objects are returned unchanged."""
    if hasattr(ts, 'calendar') and not isinstance(ts, pd.Timestamp):
        return ts
    return pd.Timestamp(ts)

# Function to format a time step as a label by periodicity
def step_label(ts, periodicity: str='dekadal') -> str:
    """
    Formats a time step for a figure label.
    :param ts: datetime-like (numpy datetime64, pandas Timestamp, string or cftime datetime)
    :param periodicity: 'dekadal' -> '11-20 August 2026' (the dekad containing ts, ending on
                        the 10th, the 20th or the last day of the month), 'monthly' ->
                        'August 2026', 'daily' -> '11 August 2026' (default 'dekadal')
    :return: returns the label string
    """
    from .readnc import id_dekad
    t = _as_timestamp(ts)
    month_year = t.strftime('%B %Y')
    if periodicity == 'monthly':
        return month_year
    if periodicity == 'daily':
        return f"{t.day} {month_year}"
    if periodicity != 'dekadal':
        raise ValueError(f"step_label: periodicity must be 'dekadal', 'monthly' or 'daily'; got '{periodicity}'.")
    tv = np.asarray([np.datetime64(t)]) if isinstance(t, pd.Timestamp) else np.asarray([t])
    dekad = int(id_dekad(xr.DataArray(tv, dims='time'))[0])
    start = ((dekad - 1) % 3) * 10 + 1
    days_in_month = t.days_in_month if isinstance(t, pd.Timestamp) else t.daysinmonth
    end = {1: 10, 11: 20, 21: days_in_month}[start]
    return f"{start}-{end} {month_year}"

def _time_le(a, b):
    """a <= b for datetime-like values (numpy, pandas, strings or cftime)."""
    a, b = _as_timestamp(a), _as_timestamp(b)
    return a <= b

# Function to composite time slices by region (each region frozen at its own date)
def composite_by_region(
    da,
    t,
    regions: Sequence[Dict[str, Any]],
    *,
    condition=None,
    base: str='live',
    time_dim: str='time',
):
    """
    Builds the field shown at time t when each region keeps the values of its own date once
    that date is reached (a spatial mosaic of time slices). Regions later in the list win
    where they overlap.
    :param da: xarray.DataArray with a time dimension and latitude/longitude coordinates
    :param t: the time step to build (a value of da's time coordinate)
    :param regions: list of dicts with 'time' (the region's own date, a value of the time
                    coordinate) and either 'box' ([lon1, lon2, lat1, lat2], same longitude
                    convention as da) or 'mask' (boolean DataArray on da's grid)
    :param condition: optional callable on the region's slice returning a boolean DataArray;
                      only cells where it holds are frozen (e.g. lambda x: x < -1)
    :param base: 'live' (default: da at t elsewhere) or 'empty' (NaN outside the frozen regions)
    :param time_dim: string, name of the time dimension (default 'time')
    :return: returns a 2-D xarray.DataArray
    """
    if base not in ('live', 'empty'):
        raise ValueError(f"composite_by_region: base must be 'live' or 'empty'; got '{base}'.")
    live = da.sel({time_dim: t})
    out = live.copy() if base == 'live' else xr.full_like(live, np.nan, dtype=float)
    for r in regions:
        if 'time' not in r:
            raise ValueError("composite_by_region: each region needs a 'time'.")
        if not _time_le(r['time'], t):
            continue
        sl = da.sel({time_dim: r['time']})
        if 'mask' in r:
            sel = r['mask']
        elif 'box' in r:
            sel = box_mask(sl, r['box'])
        else:
            raise ValueError("composite_by_region: each region needs a 'box' or a 'mask'.")
        if condition is not None:
            sel = sel & condition(sl)
        out = out.where(~sel, sl.drop_vars(time_dim, errors='ignore'))
    return out

# Function to render frames in parallel
def render_frames(
    frame_fn,
    steps: Sequence[Any],
    out_dir: str,
    ncores: int=4,
    name: str='frame_{:03d}.png',
    verbose: bool=True,
):
    """
    Renders one image per step in parallel with joblib (explicit ncores). frame_fn(step, path)
    must draw and save one frame and close its figure; it must be importable by the worker
    processes (a module-level function), and the call must sit under
    `if __name__ == "__main__":` in scripts.
    :param frame_fn: callable(step, path) writing one frame to path
    :param steps: sequence of steps (e.g. the time values to render)
    :param out_dir: output folder (created if missing)
    :param ncores: int, number of worker processes (default 4)
    :param name: file-name pattern formatted with the frame index (default 'frame_{:03d}.png')
    :param verbose: bool, print a summary (default True)
    :return: returns the list of frame paths, in step order
    """
    try:
        from joblib import Parallel, delayed
    except ImportError as e:
        raise ImportError("render_frames needs joblib (installed with the 'plots' extra: pip install joblib).") from e
    os.makedirs(out_dir, exist_ok=True)
    steps = list(steps)
    paths = [os.path.join(out_dir, name.format(i)) for i in range(len(steps))]
    Parallel(n_jobs=ncores)(delayed(frame_fn)(s, p) for s, p in zip(steps, paths))
    if verbose:
        print(f"  ... rendered {len(paths)} frames to {out_dir} with {ncores} processes")
    return paths

# Function to assemble frames into an H.264 video with the system ffmpeg
def assemble_video(
    frames: Sequence[str],
    out_file: str,
    fps: float=2,
    hold_last: Optional[float]=None,
    final_frame: Optional[str]=None,
    codec: str='libx264',
    crf: Optional[int]=20,
    pix_fmt: str='yuv420p',
    faststart: bool=True,
    out_fps: int=30,
    overwrite: bool=True,
    verbose: bool=True,
):
    """
    Assembles a sequence of images into a video with the system ffmpeg (no Python dependency):
    the frames at `fps`, then the final frame held for `hold_last` seconds, both resampled to
    `out_fps` and concatenated. Raises RuntimeError if ffmpeg is not on the PATH.
    :param frames: sequence of image paths, in order, all of the same size
    :param out_file: output path (e.g. 'animation.mp4')
    :param fps: float, frames per second of the sequence (default 2)
    :param hold_last: optional float, seconds to hold the final frame at the end (default None:
                      no hold, or one frame duration when final_frame is given)
    :param final_frame: optional image held at the end instead of the last frame (e.g. a summary)
    :param codec: string, ffmpeg video codec (default 'libx264')
    :param crf: optional int, constant rate factor of x264/x265, lower is better (default 20)
    :param pix_fmt: string, pixel format (default 'yuv420p', widely playable, needs even width and height)
    :param faststart: bool, move the index to the start of the file for web playback (default True)
    :param out_fps: int, frame rate of the output stream (default 30)
    :param overwrite: bool, overwrite out_file if it exists (default True)
    :param verbose: bool, print a summary (default True)
    :return: returns out_file
    """
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError("assemble_video: ffmpeg not found on the PATH; install it (e.g. apt install ffmpeg).")
    frames = [str(f) for f in frames]
    if not frames:
        raise ValueError("assemble_video: no frames given.")
    if not overwrite and os.path.exists(out_file):
        raise FileExistsError(f"assemble_video: {out_file} exists (overwrite=False).")
    from PIL import Image
    images = frames + ([str(final_frame)] if final_frame else [])
    sizes = set()
    for f in images:
        with Image.open(f) as im:
            sizes.add(im.size)
    if len(sizes) != 1:
        raise ValueError(f"assemble_video: frames differ in size: {sorted(sizes)}.")
    w, h = sizes.pop()
    if pix_fmt.startswith('yuv420') and (w % 2 or h % 2):
        raise ValueError(f"assemble_video: {pix_fmt} needs even width and height; frames are {w} x {h}.")
    if final_frame is not None and hold_last is None:
        hold_last = 1.0 / fps
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            os.symlink(os.path.abspath(f), os.path.join(tmp, f"f_{i:06d}.png"))
        cmd = [ffmpeg, '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(tmp, 'f_%06d.png')]
        if hold_last:
            last = os.path.abspath(final_frame or frames[-1])
            cmd += ['-loop', '1', '-t', str(hold_last), '-i', last,
                    '-filter_complex', f"[0:v]fps={out_fps},format={pix_fmt}[a];[1:v]fps={out_fps},format={pix_fmt}[b];"
                                       f"[a][b]concat=n=2:v=1:a=0[v]", '-map', '[v]']
        else:
            cmd += ['-vf', f"fps={out_fps},format={pix_fmt}"]
        cmd += ['-c:v', codec, '-pix_fmt', pix_fmt]
        if crf is not None:
            cmd += ['-crf', str(crf)]
        if faststart:
            cmd += ['-movflags', '+faststart']
        cmd.append(str(out_file))
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"assemble_video: ffmpeg failed:\n{res.stderr.strip()}")
    if verbose:
        dur = len(frames) / fps + (hold_last or 0)
        print(f"  ... wrote {out_file}: {len(frames)} frames at {fps} fps + {hold_last or 0} s hold = {dur:.1f} s, {w} x {h}")
    return out_file

def _stack_labels(ys, gap, y_max):
    """Label positions at least `gap` apart, in event order, pushed back up if the stack runs past y_max."""
    out = []
    for y in ys:
        out.append(max(y, out[-1] + gap) if out else y)
    if out and out[-1] > y_max:
        over = out[-1] - y_max
        out = [y - over for y in out]
        for i in range(len(out) - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] - gap)
    return out

# Function to draw a vertical timeline of dated events, revealed up to a given date
def timeline_panel(
    fig,
    rect: Sequence[float],
    events: Sequence[Dict[str, Any]],
    now=None,
    *,
    start=None,
    end=None,
    title: Optional[str]=None,
    title_y: Optional[float]=None,
    gap_days: float=17.5,
    x0: float=0.08,
    fontsize: float=10,
    title_size: Optional[float]=None,
    style=None,
):
    """
    Draws a vertical time axis (earliest date at the top) listing dated events, e.g. the
    reported impacts of a drought year next to an animated map. Label positions are computed
    once over all events and pushed apart where events are close in time, so they stay fixed
    from frame to frame; with `now`, only events up to `now` are drawn and a progress bar runs
    down the axis to `now`. All texts are the caller's.
    :param fig: matplotlib Figure (e.g. from map_canvas)
    :param rect: [left, bottom, width, height] of the panel in figure fractions
    :param events: sequence of dicts with 'date' (datetime-like, where the dot sits on the axis)
                   and 'label' (text), and optionally 'date_label' (default e.g. '31 Aug') and
                   'highlight' (bool: accent colour and bold, e.g. while its map call-out shows)
    :param now: optional datetime-like; events dated after it are hidden and the progress bar
                ends there (pass the end of the current time step). None: all events, no bar
    :param start: optional first date of the axis (default 1 January of the earliest event's year)
    :param end: optional last date of the axis (default 31 December of the latest event's year)
    :param title: optional panel title, written above the panel
    :param title_y: optional figure-fraction height of the title's top (default: 0.025 above the panel)
    :param gap_days: float, minimum spacing of the labels in days of the axis (default 17.5, about
                     17 px on a 1080 x 1350 canvas with a 0.29-high panel spanning one year)
    :param x0: float, horizontal position of the axis inside the panel, 0 to 1 (default 0.08)
    :param fontsize: float, size of the labels and month names (default 10)
    :param title_size: optional float, title size (default: the style's 'subtitle_size')
    :param style: style name or dict (see get_style); default: the figure's style or 'light'
    :return: returns the matplotlib Axes of the panel (axis lines hidden)
    """
    st = _fig_style(fig, style)
    if not events and (start is None or end is None):
        raise ValueError("timeline_panel: give events, or start and end for an empty axis.")
    ev = sorted(events, key=lambda e: pd.Timestamp(e['date']))
    d0 = pd.Timestamp(start) if start is not None else pd.Timestamp(pd.Timestamp(ev[0]['date']).year, 1, 1)
    d1 = pd.Timestamp(end) if end is not None else pd.Timestamp(pd.Timestamp(ev[-1]['date']).year, 12, 31)
    if d1 <= d0:
        raise ValueError(f"timeline_panel: end ({d1:%Y-%m-%d}) must be after start ({d0:%Y-%m-%d}).")
    day = lambda d: (pd.Timestamp(d) - d0).days
    if title:
        ty = title_y if title_y is not None else rect[1] + rect[3] + 0.025
        fig.text(rect[0], ty, title, color=st['muted'], fontsize=title_size or st['subtitle_size'], va='top')
    ta = fig.add_axes(list(rect))
    ta.set_facecolor(st['bg'])
    ta.axis('off')
    ta.set_xlim(0, 1)
    ta.set_ylim(day(d1) + 4, -4)
    ta.plot([x0, x0], [0, day(d1)], color=st['outline'], lw=2)
    if now is not None:
        ta.plot([x0, x0], [0, min(max(day(now), 0), day(d1))], color=st['accent'], lw=2.5)
    # Month ticks and names
    m = pd.Timestamp(d0.year, d0.month, 1)
    while m <= d1:
        mid = m + pd.Timedelta(days=14)
        if d0 <= mid <= d1:
            ta.text(x0 - 0.03, day(mid), m.strftime('%b'), color=st['muted'], fontsize=fontsize, ha='right', va='center')
        if m >= d0:
            ta.plot([x0 - 0.012, x0 + 0.012], [day(m)] * 2, color=st['outline'], lw=1)
        m = m + pd.offsets.MonthBegin(1)
    # Events: fixed label positions for all frames
    ys = _stack_labels([day(e['date']) for e in ev], gap_days, day(d1))
    for e, yl in zip(ev, ys):
        de = pd.Timestamp(e['date'])
        if now is not None and de > pd.Timestamp(now):
            continue
        on = bool(e.get('highlight', False))
        y = day(de)
        c = st['accent'] if on else st['fg']
        ta.plot([x0], [y], 'o', color=c, ms=5, zorder=3)
        ta.plot([x0, x0 + 0.05, x0 + 0.08], [y, yl, yl], color=st['accent'] if on else st['coast'], lw=0.8)
        date_label = e.get('date_label') or f"{de.day} {de:%b}"
        ta.text(x0 + 0.1, yl, f"{date_label}   {e['label']}", color=c, fontsize=fontsize, va='center',
                weight='bold' if on else 'normal')
    return ta
