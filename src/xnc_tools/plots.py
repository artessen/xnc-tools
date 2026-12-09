# Importing the required dependencies
import warnings
from typing import Optional, Sequence, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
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
    mycmap = colors.ListedColormap(sns.color_palette(cmap, n).as_hex())(np.arange(n))
    # Applying the transparency ramp on the low end if requested
    if alpha_start is not None:
        alpha_bound = int(np.round(mycmap.shape[0] * alpha_ratio, 0))
        if alpha_bound > mycmap.shape[0]:
            alpha_bound = mycmap.shape[0]
        mycmap[:alpha_bound, 3] = np.linspace(alpha_start, alpha_end, len(mycmap[:alpha_bound, 3]))
    # Returning the result as a ListedColormap
    mycmap = colors.ListedColormap(mycmap, N=mycmap.shape[0])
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
    :param extent: optional sequence [west, east, south, north] in degrees (default None)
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
    if vmin is None and var is not None:
        vmin = float(var.min(skipna=True).compute()) if hasattr(var.data, 'compute') else float(np.nanmin(var))
    if vmax is None and var is not None:
        vmax = float(var.max(skipna=True).compute()) if hasattr(var.data, 'compute') else float(np.nanmax(var))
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
    fig = plt.figure(figsize=(width, height), constrained_layout=True)

    # Inner function rendering one frame; called once for static and once per animation frame
    def animate(t):
        fig.clear()
        for i in range(il):
            # Selecting the projection for this subplot
            if not rotating_globe:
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
            if extent is not None:
                ax.set_extent(extent)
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
                            img = vplt.sel(time=jt).plot.imshow(
                                ax=ax, transform=ccrs.PlateCarree(),
                                cmap=colors.ListedColormap(cmap.colors[j]),
                                vmin=vmin, vmax=vmax, interpolation='nearest',
                                add_colorbar=False,
                            )
                        else:
                            img = vplt.sel(time=jt).plot.imshow(
                                ax=ax, transform=ccrs.PlateCarree(),
                                cmap=colors.ListedColormap(cmap.colors[j]),
                                vmin=vmin, vmax=vmax, interpolation='nearest',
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
                    img = vplt.plot.imshow(
                        ax=ax, transform=ccrs.PlateCarree(),
                        cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest',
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
    :param extent: optional sequence [west, east, south, north] in degrees (default None)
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
    if vmin is None:
        vmin = float(var.min(skipna=True).compute()) if hasattr(var.data, 'compute') else float(np.nanmin(var))
    if vmax is None:
        vmax = float(var.max(skipna=True).compute()) if hasattr(var.data, 'compute') else float(np.nanmax(var))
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
        if extent is not None:
            ax.set_extent(extent)
        if draw_gridlines:
            ax.gridlines(draw_labels=draw_gridlines_labels, linewidth=0.6,
                         color=gridlines_edgecolor, alpha=0.5, linestyle='--')
        # Selecting the timestep for this panel and plotting (no per-panel colorbar)
        vplt = var.isel(time=i * plotstep)
        img = vplt.plot.imshow(
            ax=ax, transform=ccrs.PlateCarree(),
            cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False,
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
    for name, (lon1, lon2, lat1, lat2) in boxes.items():
        # Densifying the edges so they follow parallels and meridians on any projection
        lons = np.linspace(lon1, lon2, 100)
        lats = np.linspace(lat1, lat2, 100)
        ring = np.concatenate([
            np.column_stack([lons, np.full_like(lons, lat1)]),
            np.column_stack([np.full_like(lats, lon2), lats]),
            np.column_stack([lons[::-1], np.full_like(lons, lat2)]),
            np.column_stack([np.full_like(lats, lon1), lats[::-1]]),
        ])
        ax.add_patch(mpatches.Polygon(
            ring, closed=True,
            facecolor='none', edgecolor=box_edgecolor, linewidth=box_linewidth,
            transform=data_crs, zorder=3,
        ))
        ax.text(
            (lon1 + lon2) / 2, (lat1 + lat2) / 2, str(name).upper(),
            fontsize=label_fontsize, ha='center', va='center', color=label_color,
            weight='bold', transform=data_crs, zorder=4,
        )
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
