import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xnc_tools import id_dekad, read_nc_xr


# Building a small synthetic NetCDF with non-canonical dimension names
def _write_daily(path, lon=None, lat=None, start="2020-01-01", end="2020-12-31", value=1.0):
    time = pd.date_range(start, end, freq="D")
    lon = np.arange(0.5, 360, 30.0) if lon is None else lon
    lat = np.array([45.0, 15.0, -15.0, -45.0]) if lat is None else lat  # descending on purpose
    data = np.full((time.size, lat.size, lon.size), value, dtype="float32")
    ds = xr.Dataset(
        {"tp": (("valid_time", "latitude", "longitude"), data, {"units": "mm"})},
        coords={"valid_time": time, "latitude": lat, "longitude": lon},
        attrs={"title": "synthetic"},
    )
    ds.to_netcdf(path)
    return path


@pytest.fixture
def daily_nc(tmp_path):
    return _write_daily(tmp_path / "daily.nc")


def test_canonical_names_sorting_and_attrs(daily_nc):
    ds = read_nc_xr(str(daily_nc))
    assert set(ds["tp"].dims) == {"time", "lat", "lon"}
    assert np.all(np.diff(ds["lat"].values) > 0)
    assert ds["time"].attrs["axis"] == "T"
    assert ds.attrs["title"] == "synthetic"


def test_tbox_and_bbox_subset(daily_nc):
    ds = read_nc_xr(str(daily_nc), tbox=["2020-03-01", "2020-03-31"], bbox=[0, 100, 0, 50])
    assert ds.sizes["time"] == 31
    assert float(ds["lat"].min()) >= 0
    assert float(ds["lon"].max()) <= 100


def test_recentre_atlantic(daily_nc):
    ds = read_nc_xr(str(daily_nc), centred="atlantic", bbox=[-60, 60, -50, 50])
    assert float(ds["lon"].min()) >= -60
    assert float(ds["lon"].max()) <= 60
    assert np.all(np.diff(ds["lon"].values) > 0)


def test_bbox_convention_mismatch_raises(daily_nc):
    with pytest.raises(ValueError, match="centred='atlantic'"):
        read_nc_xr(str(daily_nc), bbox=[-60, 60, -50, 50])


def test_invalid_arguments_raise(daily_nc):
    with pytest.raises(ValueError):
        read_nc_xr(str(daily_nc), agg_freq="MS", agg_fun="average")
    with pytest.raises(ValueError):
        read_nc_xr(str(daily_nc), bbox=[10, 0, 0, 10])
    with pytest.raises(ValueError):
        read_nc_xr(str(daily_nc), centred="indian")


def test_monthly_sum(daily_nc):
    ds = read_nc_xr(str(daily_nc), agg_freq="MS", agg_fun="sum", load=True)
    assert ds.sizes["time"] == 12
    np.testing.assert_allclose(ds["tp"].isel(lat=0, lon=0).values[:3], [31, 29, 31])


def test_dekad_sum_leap_year(daily_nc):
    ds = read_nc_xr(str(daily_nc), agg_freq="dekad", agg_fun="sum", load=True)
    assert ds.sizes["time"] == 36
    totals = ds["tp"].isel(lat=0, lon=0).values
    # January: 10, 10, 11 days; February 2020 (leap): 10, 10, 9 days
    np.testing.assert_allclose(totals[:6], [10, 10, 11, 10, 10, 9])
    assert totals.sum() == 366


def test_regrid_shape(daily_nc):
    ds = read_nc_xr(str(daily_nc), tbox=["2020-01-01", "2020-01-02"], out_dim=[6, 3])
    assert ds.sizes["lon"] == 6 and ds.sizes["lat"] == 3


def test_load_multiple_files(tmp_path):
    f1 = _write_daily(tmp_path / "a.nc", start="2020-01-01", end="2020-06-30")
    f2 = _write_daily(tmp_path / "b.nc", start="2020-07-01", end="2020-12-31")
    ds = read_nc_xr([str(f1), str(f2)])
    assert ds.sizes["time"] == 366


def test_id_dekad_gregorian_no_warning():
    t = xr.DataArray(
        pd.to_datetime(["2020-01-10", "2020-01-11", "2020-01-31", "2020-02-29", "2020-03-01", "2021-12-31"]),
        dims="time",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert id_dekad(t) == [1, 2, 3, 6, 7, 36]


@pytest.mark.parametrize(
    "calendar, start, expected",
    [
        ("noleap", "2021-02-28", [6, 7]),
        ("360_day", "2020-02-28", [6, 6, 6, 7]),
    ],
)
def test_id_dekad_cftime(calendar, start, expected):
    pytest.importorskip("cftime")
    t = xr.DataArray(
        xr.date_range(start, periods=len(expected), calendar=calendar, use_cftime=True), dims="time"
    )
    assert id_dekad(t) == expected


def test_dekad_min_count_keeps_missing_dekads(tmp_path):
    f = _write_daily(tmp_path / "gap.nc")
    ds = xr.open_dataset(f).load()
    ds["tp"][0:10] = np.nan                      # the whole first dekad is missing
    ds["tp"][10:15] = np.nan                     # half of the second dekad is missing
    g = tmp_path / "gap2.nc"
    ds.to_netcdf(g)
    plain = read_nc_xr(str(g), agg_freq="dekad", agg_fun="sum", load=True)["tp"].isel(lat=0, lon=0).values
    kept = read_nc_xr(str(g), agg_freq="dekad", agg_fun="sum", min_count=1, load=True)["tp"].isel(lat=0, lon=0).values
    assert plain[0] == 0.0                         # xarray default: all-missing sums to 0
    assert np.isnan(kept[0]) and kept[1] == 5.0 and kept[2] == 11.0
    strict = read_nc_xr(str(g), agg_freq="dekad", agg_fun="sum", min_count=8, load=True)["tp"].isel(lat=0, lon=0).values
    assert np.isnan(strict[1]) and strict[2] == 11.0


def test_centered_alias(daily_nc):
    a = read_nc_xr(str(daily_nc), centred="atlantic", bbox=[-60, 60, -50, 50])
    b = read_nc_xr(str(daily_nc), centered="atlantic", bbox=[-60, 60, -50, 50])
    xr.testing.assert_identical(a, b)
    with pytest.raises(ValueError, match="disagree"):
        read_nc_xr(str(daily_nc), centred="atlantic", centered="pacific")
