import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xnc_tools import extract_points, read_nc_xr, write_nc_xr


def _linear_field(lon_start=-179.5, res=1.0, ntime=3):
    """Field f = 1000*lat + lon + 10*t on a global 1-degree grid: bilinear interpolation is exact."""
    lat = np.arange(-89.5, 90, res)
    lon = np.arange(lon_start, lon_start + 360, res)
    time = pd.date_range("2020-01-01", periods=ntime)
    t = np.arange(ntime)[:, None, None]
    data = 1000 * lat[None, :, None] + lon[None, None, :] + 10 * t
    return xr.DataArray(data, dims=("time", "lat", "lon"),
                        coords={"time": time, "lat": lat, "lon": lon}, name="f")


def test_nearest_values_and_cell_coords():
    da = _linear_field()
    out = extract_points(da, lon=[12.3, -70.8], lat=[41.9, -33.4], names=["rome", "santiago"])
    assert out.dims == ("time", "point")
    np.testing.assert_array_equal(out.cell_lat.values, [41.5, -33.5])
    np.testing.assert_array_equal(out.cell_lon.values, [12.5, -70.5])
    np.testing.assert_allclose(out.sel(point="rome").values, 1000 * 41.5 + 12.5 + 10 * np.arange(3))
    assert list(out.point.values) == ["rome", "santiago"]


def test_linear_is_exact_for_linear_field():
    da = _linear_field()
    lon = np.array([12.3, -70.8, 100.01])
    lat = np.array([41.9, -33.4, 0.0])
    out = extract_points(da, lon=lon, lat=lat, method="linear")
    expected = 1000 * lat[None, :] + lon[None, :] + 10 * np.arange(3)[:, None]
    np.testing.assert_allclose(out.values, expected, rtol=0, atol=1e-9)
    assert "cell_lat" not in out.coords


def test_longitude_convention_is_adapted():
    da360 = _linear_field(lon_start=0.5)
    a = extract_points(da360, lon=[-70.8], lat=[-33.4])           # -180..180 point on a 0..360 grid
    b = extract_points(da360, lon=[289.2], lat=[-33.4])
    np.testing.assert_array_equal(a.values, b.values)
    assert a.cell_lon.item() == 289.5 and a.point_lon.item() == pytest.approx(289.2)
    da180 = _linear_field()
    c = extract_points(da180, lon=[289.2], lat=[-33.4])           # 0..360 point on a -180..180 grid
    assert c.cell_lon.item() == -70.5


def test_tolerance_and_outside_grid():
    da = _linear_field().sel(lat=slice(30, 50), lon=slice(0, 20))
    near = extract_points(da, lon=[10.2, 40.0], lat=[40.1, 40.0], tolerance=0.75)
    assert np.isfinite(near.isel(point=0)).all() and near.isel(point=1).isnull().all()
    lin = extract_points(da, lon=[10.2, 40.0], lat=[40.1, 40.0], method="linear")
    assert np.isfinite(lin.isel(point=0)).all() and lin.isel(point=1).isnull().all()


def test_missing_cells_behaviour():
    da = _linear_field().copy()
    da.loc[dict(lat=40.5, lon=10.5)] = np.nan
    near = extract_points(da, lon=[10.6], lat=[40.4])             # nearest cell is the missing one
    assert near.isnull().all()
    lin = extract_points(da, lon=[10.9], lat=[40.9], method="linear")  # missing corner propagates
    assert lin.isnull().all()


def test_geodataframe_input_with_crs_and_names():
    gpd = pytest.importorskip("geopandas")
    da = _linear_field()
    gdf = gpd.GeoDataFrame({"station": ["a", "b"]},
                           geometry=gpd.points_from_xy([12.3, -70.8], [41.9, -33.4]), crs="EPSG:4326")
    ref = extract_points(da, lon=[12.3, -70.8], lat=[41.9, -33.4], names=["a", "b"])
    out = extract_points(da, points=gdf.to_crs("EPSG:3857"), name_column="station")
    np.testing.assert_allclose(out.values, ref.values)
    assert list(out.point.values) == ["a", "b"]
    np.testing.assert_allclose(out.point_lat.values, [41.9, -33.4])


def test_dataset_and_lazy_file_roundtrip(tmp_path):
    da = _linear_field()
    f = write_nc_xr(da, tmp_path / "f.nc", dtype=None)
    ds = read_nc_xr(f)                                            # lazy, dask-backed
    out = extract_points(ds, lon=[12.3], lat=[41.9])
    assert isinstance(out, xr.Dataset) and out["f"].chunks is not None
    np.testing.assert_allclose(out["f"].values.ravel(), 1000 * 41.5 + 12.5 + 10 * np.arange(3))
    table = out["f"].to_pandas()
    assert table.shape == (3, 1)


@pytest.mark.parametrize("kwargs, match", [
    (dict(lon=[1, 2], lat=[1]), "equal length"),
    (dict(lon=[1], lat=[1], method="cubic"), "not supported"),
    (dict(lon=[1], lat=[1], method="linear", tolerance=1), "'nearest' only"),
    (dict(lon=[1], lat=[95]), r"\[-90, 90\]"),
    (dict(lon=[1], lat=[1], names=["a", "b"]), "names"),
    (dict(), "Pass lon and lat"),
])
def test_input_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        extract_points(_linear_field(), **kwargs)
