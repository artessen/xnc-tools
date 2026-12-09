import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xnc_tools import cell_area, field_mean, find_axes, match_grid, read_nc_xr, write_nc_xr
from xnc_tools.grid import R_EARTH_KM


def _global_grid(res=1.0, descending=False):
    lat = np.arange(-90 + res / 2, 90, res)
    lon = np.arange(-180 + res / 2, 180, res)
    if descending:
        lat = lat[::-1]
    return xr.DataArray(np.ones((lat.size, lon.size)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})


# ---- cell_area ------------------------------------------------------------------
@pytest.mark.parametrize("descending", [False, True])
def test_cell_area_sums_to_sphere(descending):
    area = cell_area(_global_grid(1.0, descending), unit="km2")
    np.testing.assert_allclose(float(area.sum()), 4 * np.pi * R_EARTH_KM**2, rtol=1e-10)
    assert area.attrs["units"] == "km2"


def test_cell_area_matches_band_formula_and_units():
    da = _global_grid(0.5).sel(lat=slice(30, 60), lon=slice(0, 10))
    area = cell_area(da, unit="m2")
    phi = np.radians(da.lat.values)
    expected = (R_EARTH_KM * 1e3) ** 2 * np.radians(0.5) * (np.sin(phi + np.radians(0.25)) - np.sin(phi - np.radians(0.25)))
    np.testing.assert_allclose(area.isel(lon=0).values, expected, rtol=1e-12)
    np.testing.assert_allclose(cell_area(da, unit="ha").values, area.values * 1e-4)


def test_cell_area_bad_unit():
    with pytest.raises(ValueError):
        cell_area(_global_grid(), unit="acres")


# ---- field_mean -----------------------------------------------------------------
def test_field_mean_constant_and_masked():
    da = _global_grid(2.0) * 3.0
    assert float(field_mean(da)) == pytest.approx(3.0)
    # Northern hemisphere = 1, southern = 0, so the area-weighted mean is exactly 0.5
    hemi = xr.where(da.lat > 0, 1.0, 0.0).broadcast_like(da)
    assert float(field_mean(hemi)) == pytest.approx(0.5)
    # Masking the southern hemisphere leaves only ones
    assert float(field_mean(hemi.where(da.lat > 0))) == pytest.approx(1.0)


def test_field_mean_area_equals_coslat_on_regular_grid():
    rng = np.random.default_rng(1)
    da = _global_grid(5.0).copy(data=rng.standard_normal((36, 72)))
    assert float(field_mean(da, weights="area")) == pytest.approx(float(field_mean(da, weights="coslat")), rel=1e-3)


def test_field_mean_keeps_time():
    base = _global_grid(10.0)
    da = xr.concat([base * 1, base * 2], dim=pd.Index(pd.date_range("2020-01-01", periods=2), name="time"))
    out = field_mean(da)
    assert out.dims == ("time",)
    np.testing.assert_allclose(out.values, [1, 2])


# ---- match_grid -----------------------------------------------------------------
def test_match_grid_noise_duplicates_and_extent():
    ref = _global_grid(1.0).sel(lat=slice(0, 10), lon=slice(0, 10))
    src = ref.copy(data=np.arange(ref.size, dtype=float).reshape(ref.shape))
    noisy = src.assign_coords(lat=src.lat + 1e-7, lon=src.lon - 1e-7)
    noisy = xr.concat([noisy, noisy.isel(lat=[0])], dim="lat")      # duplicated row
    noisy = noisy.isel(lon=slice(None, None, -1))                     # reversed order
    out = match_grid(noisy, ref)
    np.testing.assert_array_equal(out.lat.values, ref.lat.values)
    np.testing.assert_array_equal(out.values, src.values)
    # A wider reference grid leaves cells without a source as missing
    wide = _global_grid(1.0).sel(lat=slice(0, 12), lon=slice(0, 10))
    assert int(match_grid(src, wide).isnull().sum()) == 2 * ref.sizes["lon"]


# ---- write_nc_xr ----------------------------------------------------------------
@pytest.fixture
def sample_ds():
    time = pd.date_range("2020-01-01", periods=3)
    lat = np.array([10.0, 20.0])
    lon = np.array([0.0, 10.0, 20.0])
    data = np.arange(18, dtype="float64").reshape(3, 2, 3)
    return xr.Dataset({"tp": (("time", "lat", "lon"), data, {"units": "mm"})},
                      coords={"time": time, "lat": lat, "lon": lon}, attrs={"title": "t"})


def test_write_roundtrip_and_encoding(tmp_path, sample_ds):
    f = tmp_path / "out.nc"
    write_nc_xr(sample_ds, f, time_units="days since 1970-01-01", attrs={"source": "test"})
    back = read_nc_xr(str(f), load=True)
    np.testing.assert_allclose(back["tp"].values, sample_ds["tp"].values)
    with netCDF4.Dataset(f) as nc:
        assert nc["tp"].dtype == np.float32
        assert nc["tp"].filters()["zlib"] and nc["tp"].filters()["complevel"] == 5
        assert "_FillValue" not in nc["lat"].ncattrs()
        assert nc["lon"].units == "degrees_east" and nc["lat"].axis == "Y"
        assert nc["time"].units == "days since 1970-01-01"
        assert nc.source == "test" and nc.title == "t"
        assert "xnc-tools" in nc.history


def test_write_dataarray_and_overwrite(tmp_path, sample_ds):
    f = tmp_path / "da.nc"
    da = sample_ds["tp"].rename(None)
    with pytest.raises(ValueError):
        write_nc_xr(da, f)
    write_nc_xr(da, f, var_name="precip", dtype=None, complevel=0)
    with netCDF4.Dataset(f) as nc:
        assert nc["precip"].dtype == np.float64
        assert not nc["precip"].filters()["zlib"]
    with pytest.raises(FileExistsError):
        write_nc_xr(da, f, var_name="precip")
    write_nc_xr(da * 2, f, var_name="precip", overwrite=True)
    with netCDF4.Dataset(f) as nc:
        assert nc["precip"].dtype == np.float32
        assert float(nc["precip"][1, 0, 0]) == 12.0


def test_write_dask_backed(tmp_path, sample_ds):
    f = tmp_path / "lazy.nc"
    write_nc_xr(sample_ds.chunk({"time": 1}), f)
    assert read_nc_xr(str(f))["tp"].sizes["time"] == 3


# ---- find_axes / CF fallback in read_nc_xr --------------------------------------
def test_find_axes_and_read_fallback(tmp_path):
    ds = xr.Dataset(
        {"v": (("XTIME", "nav_lat", "nav_lon"), np.zeros((2, 3, 4)))},
        coords={
            "XTIME": ("XTIME", [0, 1], {"units": "days since 2000-01-01", "calendar": "standard"}),
            "nav_lat": ("nav_lat", [-10.0, 0.0, 10.0], {"standard_name": "latitude"}),
            "nav_lon": ("nav_lon", [0.0, 1.0, 2.0, 3.0], {"units": "degrees_east"}),
        },
    )
    f = tmp_path / "odd.nc"
    ds.to_netcdf(f)
    assert find_axes(str(f)) == {"time": "XTIME", "lat": "nav_lat", "lon": "nav_lon"}
    out = read_nc_xr(str(f))
    assert out["v"].dims == ("time", "lat", "lon")
    assert np.issubdtype(out["time"].dtype, np.datetime64)


def test_find_axes_ignores_projected_xy():
    ds = xr.Dataset(coords={"x": ("x", [0.0, 1.0], {"axis": "X", "standard_name": "projection_x_coordinate"}),
                            "y": ("y", [0.0, 1.0], {"axis": "Y", "standard_name": "projection_y_coordinate"})})
    assert find_axes(ds) == {"time": None, "lat": None, "lon": None}
