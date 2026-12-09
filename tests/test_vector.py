import numpy as np
import pandas as pd
import pytest
import xarray as xr

gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely")
from shapely.geometry import Polygon, box  # noqa: E402

from xnc_tools import cell_area, read_nc_xr, write_nc_xr  # noqa: E402
from xnc_tools.grid import R_EARTH_KM  # noqa: E402
from xnc_tools.vector import clip_to_polygons, coverage_fraction, zonal_stats  # noqa: E402

SPHERE_KM2 = 4 * np.pi * R_EARTH_KM**2


def _grid(res=1.0, lon_start=-180.0, ntime=None, fill=1.0):
    lat = np.arange(-90 + res / 2, 90, res)
    lon = np.arange(lon_start + res / 2, lon_start + 360, res)
    if ntime is None:
        return xr.DataArray(np.full((lat.size, lon.size), fill), dims=("lat", "lon"),
                            coords={"lat": lat, "lon": lon}, name="v")
    time = pd.date_range("2020-01-01", periods=ntime)
    return xr.DataArray(np.full((ntime, lat.size, lon.size), fill), dims=("time", "lat", "lon"),
                        coords={"time": time, "lat": lat, "lon": lon}, name="v")


# ---- coverage_fraction ----------------------------------------------------------
def test_aligned_rectangle_is_exactly_binary():
    frac = coverage_fraction(_grid(), box(10, 40, 20, 50))
    assert float(frac.sum()) == pytest.approx(100.0)
    assert set(np.unique(frac.values)) == {0.0, 1.0}
    assert float(frac.sel(lat=40.5, lon=10.5)) == 1.0 and float(frac.sel(lat=39.5, lon=10.5)) == 0.0


def test_offset_rectangle_fractions():
    frac = coverage_fraction(_grid(), box(10.5, 40.5, 20.5, 50.5))
    assert float(frac.sum()) == pytest.approx(100.0)
    assert float(frac.sel(lat=40.5, lon=10.5)) == pytest.approx(0.25)   # corner
    assert float(frac.sel(lat=40.5, lon=15.5)) == pytest.approx(0.5)    # edge
    assert float(frac.sel(lat=45.5, lon=15.5)) == pytest.approx(1.0)    # interior


def test_triangle_planar_area():
    tri = Polygon([(0.3, 0.2), (17.7, 3.1), (5.2, 12.9)])
    frac = coverage_fraction(_grid(0.5), tri)
    # Cells are 0.5 x 0.5 degrees in the lon/lat plane
    assert float(frac.sum()) * 0.25 == pytest.approx(tri.area, rel=1e-12)


@pytest.mark.parametrize("lon_start", [-180.0, 0.0])
def test_global_polygon_covers_the_sphere(lon_start):
    da = _grid(2.0, lon_start)
    frac = coverage_fraction(da, box(-180, -90, 180, 90))
    np.testing.assert_allclose(frac.values, 1.0)
    out = zonal_stats(da, box(-180, -90, 180, 90), stats=("area", "mean"))
    assert out["area"].item() == pytest.approx(SPHERE_KM2, rel=1e-10)
    assert out["mean"].item() == pytest.approx(1.0)


def test_polygons_across_meridians_on_0_360_grid():
    g180, g360 = _grid(1.0, -180.0), _grid(1.0, 0.0)
    for poly in (box(-70, -40, -60, -30), box(-10, 40, 10, 50)):    # western hemisphere, across Greenwich
        f180 = coverage_fraction(g180, poly)
        f360 = coverage_fraction(g360, poly)
        assert float(f180.sum()) == pytest.approx(poly.area)
        assert float(f360.sum()) == pytest.approx(poly.area)
        relabelled = f360.assign_coords(lon=((f360.lon + 180) % 360) - 180).sortby("lon")
        np.testing.assert_allclose(relabelled.values, f180.values)


def test_fractions_agree_with_regionmask_approximation():
    regionmask = pytest.importorskip("regionmask")
    poly = Polygon([(2.3, 40.1), (18.6, 37.2), (24.9, 46.8), (11.1, 52.4), (4.4, 47.9)])
    da = _grid(1.0)
    ours = coverage_fraction(da, poly)
    ref = regionmask.Regions([poly]).mask_3D_frac_approx(da.lon, da.lat).squeeze("region", drop=True)
    ref = ref.reindex_like(ours).fillna(0)
    assert float(np.abs(ours - ref).max()) < 0.06       # regionmask uses a 10x10 sub-sampling
    assert float(ours.sum()) == pytest.approx(float(ref.sum()), rel=0.01)


def test_crs_and_file_inputs(tmp_path):
    poly = box(10.5, 40.5, 20.5, 50.5)
    gdf = gpd.GeoDataFrame({"name": ["r"]}, geometry=[poly], crs="EPSG:4326")
    ref = coverage_fraction(_grid(), gdf)
    merc = coverage_fraction(_grid(), gdf.to_crs("EPSG:3857"))
    np.testing.assert_allclose(merc.values, ref.values, atol=1e-6)
    f = tmp_path / "poly.gpkg"
    gdf.to_file(f, layer="regions")
    np.testing.assert_allclose(coverage_fraction(_grid(), str(f), layer="regions").values, ref.values)


def test_invalid_geometry_is_repaired():
    bowtie = Polygon([(10, 40), (20, 50), (20, 40), (10, 50)])       # self-intersecting
    frac = coverage_fraction(_grid(), bowtie)
    assert float(frac.sum()) == pytest.approx(50.0)                   # two triangles of 25 each


# ---- clip_to_polygons -----------------------------------------------------------
def test_clip_rules_and_crop():
    da = _grid(1.0, ntime=2)
    poly = box(10.2, 40.2, 12.8, 42.8)
    touched = clip_to_polygons(da, poly)                              # all_touched: 3 x 3 cells
    assert touched.sizes["lat"] == 3 and touched.sizes["lon"] == 3
    assert int(touched.isel(time=0).notnull().sum()) == 9
    centre = clip_to_polygons(da, poly, all_touched=False)            # centres 10.5..12.5 inside
    assert int(centre.isel(time=0).notnull().sum()) == 9
    half = clip_to_polygons(da, poly, min_fraction=0.7)               # edge cells are 0.8 x 0.8 or less
    assert int(half.isel(time=0).notnull().sum()) == 5                # corners are 0.64, edges 0.8, centre 1
    uncropped = clip_to_polygons(da, poly, crop=False)
    assert uncropped.sizes == da.sizes and int(uncropped.isel(time=0).notnull().sum()) == 9


def test_clip_centre_rule_matches_regionmask():
    regionmask = pytest.importorskip("regionmask")
    poly = Polygon([(2.3, 40.1), (18.6, 37.2), (24.9, 46.8), (11.1, 52.4), (4.4, 47.9)])
    da = _grid(0.5)
    ours = clip_to_polygons(da, poly, all_touched=False, crop=False).notnull()
    ref = regionmask.Regions([poly]).mask(da.lon, da.lat).notnull()
    assert int((ours != ref).sum()) == 0


def test_clip_keeps_dask_lazy_and_errors(tmp_path):
    f = write_nc_xr(_grid(1.0, ntime=3), tmp_path / "g.nc")
    lazy = read_nc_xr(f)["v"]
    out = clip_to_polygons(lazy, box(10, 40, 20, 50))
    assert out.chunks is not None and out.sizes["lat"] == 10
    with pytest.raises(ValueError, match="do not overlap"):
        clip_to_polygons(_grid(1.0).sel(lat=slice(0, 10)), box(10, 40, 20, 50))
    with pytest.raises(ValueError):
        clip_to_polygons(_grid(), box(10, 40, 20, 50), min_fraction=0)


# ---- zonal_stats ----------------------------------------------------------------
def test_zonal_mean_of_latitude_band_matches_analytic():
    res = 0.25
    da = _grid(res)
    da = da.copy(data=np.broadcast_to(da.lat.values[:, None], da.shape).copy())
    b = np.radians(30.0)
    # Area-weighted mean of latitude over 0..30N: int(phi cos phi) / int(cos phi)
    analytic = np.degrees((b * np.sin(b) + np.cos(b) - 1.0) / np.sin(b))
    out = zonal_stats(da, box(-180, 0, 180, 30), stats=("mean",))
    assert out["mean"].item() == pytest.approx(analytic, rel=1e-4)
    unweighted = zonal_stats(da, box(-180, 0, 180, 30), stats=("mean",), weights="coverage")
    assert unweighted["mean"].item() == pytest.approx(15.0, rel=1e-12)


def test_zonal_sum_count_area_min_max_std():
    da = _grid(1.0, ntime=2)
    da[1] = 2.0
    da.loc[dict(lat=45.5, lon=15.5)] = np.nan                         # one missing interior cell
    da.loc[dict(time=da.time[0], lat=46.5, lon=16.5)] = 5.0
    poly = box(10.5, 40.5, 20.5, 50.5)
    out = zonal_stats(da, poly, stats=("sum", "count", "area", "min", "max", "std", "mean"))
    expected_cover = 100.0 - 1.0                                       # the missing cell is fully covered
    np.testing.assert_allclose(out["count"].squeeze().values, [expected_cover, expected_cover])
    np.testing.assert_allclose(out["sum"].squeeze().values, [expected_cover + 4.0, 2 * expected_cover])
    np.testing.assert_allclose(out["max"].squeeze().values, [5.0, 2.0])
    np.testing.assert_allclose(out["min"].squeeze().values, [1.0, 2.0])
    assert out["std"].isel(time=1).item() == pytest.approx(0.0, abs=1e-12)
    assert out["std"].isel(time=0).item() > 0
    frac = coverage_fraction(da, poly)
    area = cell_area(da, unit="km2")
    valid = da.isel(time=1).notnull()
    assert out["area"].isel(time=1).item() == pytest.approx(float((frac * area * valid).sum()), rel=1e-12)
    assert out["area"].attrs["units"] == "km2"


def test_zonal_regions_labels_and_empty_regions():
    da = _grid(1.0, ntime=3)
    gdf = gpd.GeoDataFrame(
        {"code": ["A", "B", "OUT"]},
        geometry=[box(0, 0, 10, 10), box(20, 20, 25, 30), box(0, 0, 1, 1)],
    )
    sub = da.sel(lat=slice(-5, 35), lon=slice(-5, 35))
    gdf.loc[2, "geometry"] = box(100, 60, 110, 70)                    # outside the sub-grid
    with pytest.warns(UserWarning, match="do not overlap"):
        out = zonal_stats(sub, gdf, stats=["mean", "area"], id_column="code")
    assert list(out.region.values) == ["A", "B", "OUT"]
    assert out["mean"].dims == ("region", "time")
    assert out["mean"].sel(region="OUT").isnull().all()
    assert float(out["area"].sel(region="A", time=out.time[0])) == pytest.approx(
        float(cell_area(sub).sel(lat=slice(0, 10), lon=slice(0, 10)).sum()), rel=1e-12)
    with pytest.raises(ValueError, match="None of the polygons"):
        zonal_stats(sub, box(100, 60, 110, 70))


def test_zonal_lazy_equals_eager(tmp_path):
    rng = np.random.default_rng(3)
    da = _grid(2.0, ntime=4).copy(data=rng.standard_normal((4, 90, 180)))
    f = write_nc_xr(da, tmp_path / "r.nc", dtype=None)
    lazy = read_nc_xr(f)["v"]
    polys = [Polygon([(2.3, 40.1), (18.6, 37.2), (24.9, 46.8), (11.1, 52.4)]), box(-60, -30, -40, 0)]
    a = zonal_stats(da, polys, stats=("mean", "std", "sum"))
    b = zonal_stats(lazy, polys, stats=("mean", "std", "sum"))
    assert b["mean"].chunks is not None
    for s in ("mean", "std", "sum"):
        np.testing.assert_allclose(b[s].values, a[s].values, rtol=1e-12)


@pytest.mark.parametrize("kwargs, err", [
    (dict(stats=("median",)), ValueError),
    (dict(weights="population"), ValueError),
    (dict(min_fraction=1.0), ValueError),
])
def test_zonal_input_validation(kwargs, err):
    with pytest.raises(err):
        zonal_stats(_grid(), box(0, 0, 10, 10), **kwargs)


def test_zonal_rejects_dataset_and_points():
    with pytest.raises(TypeError):
        zonal_stats(_grid().to_dataset(), box(0, 0, 10, 10))
    with pytest.raises(ValueError, match="Polygon"):
        zonal_stats(_grid(), gpd.GeoSeries(gpd.points_from_xy([1], [1])))
