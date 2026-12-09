"""xnc-tools: analysis-ready NetCDF reading, writing and mapping for xarray.

The core functions are imported eagerly. The plotting module needs the optional
``plots`` extra (matplotlib, cartopy, seaborn) and is imported on demand:

    from xnc_tools.plots import plot1xr, plotPanel, plot_regions_on_map
"""
__version__ = "0.1.0"

from .readnc import read_nc_xr, id_dekad, find_axes
from .writenc import write_nc_xr
from .grid import cell_area, field_mean, match_grid
from .points import extract_points

__all__ = [
    "read_nc_xr", "write_nc_xr", "id_dekad", "find_axes",
    "cell_area", "field_mean", "match_grid", "extract_points", "__version__",
]
