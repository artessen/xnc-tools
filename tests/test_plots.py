import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("cartopy")
pytest.importorskip("seaborn")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from xnc_tools.plots import plot1xr, plotPanel  # noqa: E402


@pytest.fixture
def field():
    time = pd.date_range("2020-01-01", periods=4, freq="MS")
    lat = np.linspace(-60, 60, 13)
    lon = np.linspace(-180, 170, 36)
    data = np.random.default_rng(0).standard_normal((time.size, lat.size, lon.size))
    return xr.DataArray(
        data, dims=("time", "lat", "lon"), coords={"time": time, "lat": lat, "lon": lon},
        attrs={"long_name": "test field"}, name="z",
    )


def test_plot1xr_static(field, tmp_path):
    fig = plot1xr(field, plotstep=0, vmin=-2, vmax=2, save=True, file_name=str(tmp_path / "m.png"))
    assert fig is not None
    assert (tmp_path / "m.png").exists()


def test_plotpanel(field):
    fig = plotPanel(field, nrow=2, ncol=2, vmin=-2, vmax=2)
    assert len(fig.axes) >= 4


def test_plot_regions_on_map_formats(tmp_path):
    import cartopy.crs as ccrs
    from xnc_tools.plots import plot_regions_on_map

    # Tracking-workflow format {name: [[lon1, lon2, lat1, lat2], id_offset]} and plain bboxes
    regions = {"eu": [[-25, 55, 20, 75], 1000000], "oc": [90, 180, -50, 10]}
    out = tmp_path / "regions.png"
    fig = plot_regions_on_map(regions, proj=ccrs.EqualEarth(), save=True, file_name=str(out))
    assert out.exists()
    ax = fig.axes[0]
    assert len(ax.patches) == 2
    assert {t.get_text() for t in ax.texts} >= {"EU", "OC"}


@pytest.mark.parametrize("bad", [{}, {"x": [10, 0, 0, 10]}, {"x": [[1, 2, 3]]}])
def test_plot_regions_on_map_rejects_bad_boxes(bad):
    from xnc_tools.plots import plot_regions_on_map

    with pytest.raises(ValueError):
        plot_regions_on_map(bad)
