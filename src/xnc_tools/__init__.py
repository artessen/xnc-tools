"""xnc-tools: analysis-ready NetCDF reading and mapping for xarray.

The reader is imported eagerly. The plotting module needs the optional
``plots`` extra (matplotlib, cartopy, seaborn) and is imported on demand:

    from xnc_tools.plots import plot1xr, plotPanel
"""
from .readnc import read_nc_xr, id_dekad

__version__ = "0.1.0"
__all__ = ["read_nc_xr", "id_dekad", "__version__"]
