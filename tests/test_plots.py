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


# --- map_layer, canvas, call-outs, labels, mosaic and video (spec of 2026-12-23) ---

import shutil  # noqa: E402
import subprocess  # noqa: E402


def _grid(lat0=-60, lat1=80, res=1.0, lon0=-180, lon1=180, seed=0, time=None):
    lat = np.arange(lat0, lat1 + 1e-9, res)
    lon = np.arange(lon0, lon1, res)
    rng = np.random.default_rng(seed)
    if time is None:
        return xr.DataArray(rng.standard_normal((lat.size, lon.size)).astype("f4"),
                            dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    return xr.DataArray(rng.standard_normal((len(time), lat.size, lon.size)).astype("f4"),
                        dims=("time", "lat", "lon"), coords={"time": time, "lat": lat, "lon": lon})


@pytest.mark.parametrize("method", ["imshow", "pcolormesh"])
def test_global_equal_earth_frame(method):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    fig = plot1xr(_grid(), proj=ccrs.EqualEarth(), extent="global", method=method, vmin=-2, vmax=2)
    ax = [a for a in fig.axes if hasattr(a, "projection")][0]
    np.testing.assert_allclose(ax.get_xlim(), ax.projection.x_limits)
    np.testing.assert_allclose(ax.get_ylim(), ax.projection.y_limits)
    plt.close(fig)


def test_pcolormesh_recentre_no_seam():
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from xnc_tools.plots import map_layer, recentre_lon
    da = _grid(lon0=0, lon1=360)
    rc = recentre_lon(da)
    assert float(rc.lon.min()) == -180 and float(rc.lon.max()) == 179 and bool((np.diff(rc.lon) > 0).all())
    fig = plt.figure()
    ax = fig.add_subplot(projection=ccrs.EqualEarth())
    art = map_layer(ax, da, recentre=True, vmin=-2, vmax=2)
    arr = np.ma.getmaskarray(art.get_array()).reshape(rc.shape)
    assert not arr[:, rc.lon.size // 2].any() and not arr[:, 0].any() and not arr[:, -1].any()
    plt.close(fig)


def test_infinite_values_clip_and_limits():
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from xnc_tools.plots import map_layer, STANDARDISED_INDEX_CLASSES as C
    da = _grid()
    da[0, 0], da[0, 1] = -np.inf, np.inf
    fig = plot1xr(da)   # automatic limits ignore +-inf
    img = fig.axes[0].images[0]
    assert np.isfinite(img.norm.vmin) and np.isfinite(img.norm.vmax)
    plt.close(fig)
    fig = plt.figure()
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    art = map_layer(ax, da, levels=C["levels"], colors=C["colors"])
    vals = np.ma.masked_invalid(art.get_array()).reshape(da.shape)
    assert not np.ma.is_masked(vals[0, 0]) and not np.ma.is_masked(vals[0, 1])   # infinities drawn
    assert art.norm(vals[0, 0]) == 0 and art.norm(vals[0, 1]) == len(C["colors"]) - 1   # end classes
    plt.close(fig)
    art_lo, art_hi = da.clip(-1, 1).min(), da.clip(-1, 1).max()
    assert float(art_lo) == -1 and float(art_hi) == 1


def test_class_colorbar_and_length_check():
    import matplotlib.pyplot as plt
    from xnc_tools.plots import class_cmap, class_colorbar, STANDARDISED_INDEX_CLASSES as C
    with pytest.raises(ValueError):
        class_cmap([0, 1, 2], ["red"])
    fig = plt.figure()
    cb = class_colorbar(fig, class_cmap(C["levels"], C["colors"]), [0.1, 0.1, 0.8, 0.03], C["labels"])
    lev = np.array(C["levels"])
    np.testing.assert_allclose(cb.get_ticks(), (lev[:-1] + lev[1:]) / 2)
    assert [t.get_text() for t in cb.ax.get_xticklabels()] == C["labels"]
    with pytest.raises(ValueError):
        class_colorbar(fig, class_cmap(C["levels"], C["colors"]), [0.1, 0.1, 0.8, 0.03], C["labels"][:-1])
    plt.close(fig)


def test_draw_boxes_formats():
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from xnc_tools.plots import draw_boxes
    fig = plt.figure()
    ax = fig.add_subplot(projection=ccrs.EqualEarth())
    patches = draw_boxes(ax, {"eu": [[-25, 55, 20, 75], 1000000], "oc": [90, 180, -50, 10]}, linestyle="--", labels=True)
    assert len(patches) == 2 and {t.get_text() for t in ax.texts} == {"EU", "OC"}
    assert len(draw_boxes(ax, [[0, 10, 0, 10]])) == 1
    with pytest.raises(ValueError):
        draw_boxes(ax, [[10, 0, 0, 10]])
    plt.close(fig)


def test_callout_stays_inside_figure_and_keep_out():
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    from xnc_tools.plots import map_canvas, callout
    fig, axes = map_canvas(size_px=(540, 676), maps={"m": ([0.01, 0.3, 0.98, 0.5], ccrs.EqualEarth())})
    keep = [[0.6, 0.85, 0.4, 0.15]]
    for lon, lat, off in [(-170, 40, (-400, 0)), (170, -50, (300, -300)), (150, 70, (60, 200))]:
        ann = callout(axes["m"], lon, lat, "A long body text that wraps over several lines", off,
                      title="REGION", source="Source, 2026", keep_out=keep)
        r = fig.canvas.get_renderer()
        ann.update_positions(r)
        bb = Text.get_window_extent(ann, r)
        W, H = fig.bbox.width, fig.bbox.height
        assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= W and bb.y1 <= H
        kx0, ky0 = keep[0][0] * W, keep[0][1] * H
        assert not (bb.x1 > kx0 and bb.y1 > ky0)
    plt.close(fig)


def test_map_canvas_fixed_positions():
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from xnc_tools.plots import map_canvas
    maps = {"main": ([0.01, 0.47, 0.98, 0.39], ccrs.EqualEarth()), "inset": ([0.2, 0.165, 0.6, 0.22], ccrs.EqualEarth())}
    f1, a1 = map_canvas(maps=maps)
    f2, a2 = map_canvas(maps=maps, style="light")
    for k in maps:
        np.testing.assert_allclose(a1[k].get_position().bounds, a2[k].get_position().bounds)
        np.testing.assert_allclose(a1[k].get_ylim(), a1[k].projection.y_limits)
    assert tuple(np.round(f1.get_size_inches() * f1.dpi).astype(int)) == (1080, 1350)
    plt.close(f1), plt.close(f2)


@pytest.mark.parametrize("date,exp", [
    ("2024-02-01", "1-10 February 2024"), ("2024-02-11", "11-20 February 2024"), ("2024-02-21", "21-29 February 2024"),
    ("2026-02-01", "1-10 February 2026"), ("2026-02-15", "11-20 February 2026"), ("2026-02-21", "21-28 February 2026"),
])
def test_step_label_dekads(date, exp):
    from xnc_tools.plots import step_label
    assert step_label(np.datetime64(date)) == exp


def test_step_label_other_periodicities():
    from xnc_tools.plots import step_label
    assert step_label("2026-08-11", "monthly") == "August 2026"
    assert step_label("2026-08-11", "daily") == "11 August 2026"
    cftime = pytest.importorskip("cftime")
    assert step_label(cftime.DatetimeNoLeap(2026, 2, 21)) == "21-28 February 2026"


def test_composite_by_region():
    from xnc_tools.plots import composite_by_region
    time = pd.date_range("2026-01-01", periods=3, freq="MS")
    da = _grid(lat0=-10, lat1=10, res=1, lon0=-10, lon1=10, time=time)
    box = [-5, 5, -5, 5]
    reg = [{"box": box, "time": time[1]}]
    inside = (da.lon >= -5) & (da.lon <= 5) & (da.lat >= -5) & (da.lat <= 5)
    before = composite_by_region(da, time[0], reg)
    xr.testing.assert_equal(before, da.sel(time=time[0]))
    after = composite_by_region(da, time[2], reg)
    np.testing.assert_array_equal(after.where(inside).values, da.sel(time=time[1]).where(inside).values)
    np.testing.assert_array_equal(after.where(~inside).values, da.sel(time=time[2]).where(~inside).values)
    empty = composite_by_region(da, time[2], reg, base="empty")
    assert bool(empty.where(~inside).isnull().all())
    cond = composite_by_region(da, time[2], reg, condition=lambda x: x < 0)
    frozen = inside & (da.sel(time=time[1]) < 0)
    np.testing.assert_array_equal(cond.where(frozen).values, da.sel(time=time[1]).where(frozen).values)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_assemble_video(tmp_path):
    import matplotlib.pyplot as plt
    from xnc_tools.plots import assemble_video
    frames = []
    for i in range(3):
        fig = plt.figure(figsize=(1.6, 1.2), dpi=100)
        fig.text(0.5, 0.5, str(i))
        p = tmp_path / f"f{i}.png"
        fig.savefig(p, dpi=100)
        plt.close(fig)
        frames.append(str(p))
    out = assemble_video(frames, str(tmp_path / "v.mp4"), fps=2, hold_last=1.5, verbose=False)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out],
                               capture_output=True, text=True).stdout)
    assert abs(dur - (3 / 2 + 1.5)) < 0.1
    fig = plt.figure(figsize=(1.61, 1.2), dpi=100)
    p = tmp_path / "odd.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    with pytest.raises(ValueError):
        assemble_video([str(p)], str(tmp_path / "o.mp4"), verbose=False)


def test_reference_frame_layout(tmp_path):
    """One frame in the layout of the 2026 drought animation, on synthetic data."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from xnc_tools.plots import (map_canvas, map_layer, class_colorbar, add_header, add_footer, callout,
                                 draw_boxes, style_map_axes, style_colorbar, STANDARDISED_INDEX_CLASSES as C)
    s = _grid(res=2.0, lon0=0, lon1=360)
    s[5, 5] = -np.inf
    t = _grid(res=2.0, seed=1) * 15
    fig, ax = map_canvas(maps={"main": ([0.01, 0.47, 0.98, 0.39], ccrs.EqualEarth()),
                               "inset": ([0.2, 0.165, 0.6, 0.22], ccrs.EqualEarth())})
    add_header(fig, "Drought across the globe, 2026", "3-month SPEI", "11-20 August 2026")
    m = map_layer(ax["main"], s, levels=C["levels"], colors=C["colors"], recentre=True)
    style_map_axes(ax["main"], coastlines=False)
    draw_boxes(ax["main"], [[41, 51, -2, 12]], edgecolor="#f2f2f2", linewidth=0.6, alpha=0.5, linestyle=(0, (3, 2)))
    class_colorbar(fig, m, [0.12, 0.455, 0.76, 0.013], C["labels"], end_colors=C["end_colors"])
    im = map_layer(ax["inset"], t, cmap="RdYlBu_r", vmin=-40, vmax=40)
    style_colorbar(fig.colorbar(im, cax=fig.add_axes([0.3, 0.15, 0.4, 0.01]), orientation="horizontal", extend="both"), label="°C")
    callout(ax["main"], 46, 5, "Failed rains", (70, -20), title="SOMALIA  ·  January", source="Source, 2026",
            keep_out=[[0.5, 0.86, 0.5, 0.14]])
    add_footer(fig, ["Data: synthetic", "Computed with xnc-tools"])
    for a in ax.values():
        np.testing.assert_allclose(a.get_ylim(), a.projection.y_limits)
    out = tmp_path / "frame.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    from PIL import Image
    with Image.open(out) as im_:
        assert im_.size == (1080, 1350)


def _timeline_events():
    return [{"date": "2026-01-15", "label": "first"}, {"date": "2026-04-15", "label": "b"},
            {"date": "2026-04-20", "label": "c", "highlight": True}, {"date": "2026-04-22", "label": "d"},
            {"date": "2026-12-28", "label": "late", "date_label": "Dec"}]


def test_timeline_panel_fixed_positions_and_reveal():
    import matplotlib.pyplot as plt
    from xnc_tools.plots import map_canvas, timeline_panel
    fig, _ = map_canvas(maps={})
    ta = timeline_panel(fig, [0.47, 0.1, 0.52, 0.29], _timeline_events(), title="Reported impacts")
    labels = [t for t in ta.texts if "   " in t.get_text()]
    ys = [t.get_position()[1] for t in labels]
    assert len(labels) == 5 and all(np.diff(ys) >= 17.5 - 1e-9) and ys[-1] <= 364
    assert labels[2].get_weight() == "bold" and labels[0].get_weight() == "normal"
    assert labels[0].get_text() == "15 Jan   first" and labels[-1].get_text().startswith("Dec   ")
    month_names = [t.get_text() for t in ta.texts if t.get_text() in ("Jan", "Jun", "Dec")]
    assert month_names == ["Jan", "Jun", "Dec"]
    # Revealed up to 21 April: the same events keep the same label positions
    fig2, _ = map_canvas(maps={})
    ta2 = timeline_panel(fig2, [0.47, 0.1, 0.52, 0.29], _timeline_events(), now="2026-04-21")
    labels2 = [t for t in ta2.texts if "   " in t.get_text()]
    assert [t.get_text() for t in labels2] == [t.get_text() for t in labels[:3]]
    np.testing.assert_allclose([t.get_position()[1] for t in labels2], ys[:3])
    bar = [ln for ln in ta2.lines if ln.get_linewidth() == 2.5]
    assert len(bar) == 1 and bar[0].get_ydata()[1] == (pd.Timestamp("2026-04-21") - pd.Timestamp("2026-01-01")).days
    plt.close(fig), plt.close(fig2)


def test_timeline_panel_errors():
    import matplotlib.pyplot as plt
    from xnc_tools.plots import timeline_panel
    fig = plt.figure()
    with pytest.raises(ValueError):
        timeline_panel(fig, [0.1, 0.1, 0.8, 0.8], [])
    with pytest.raises(ValueError):
        timeline_panel(fig, [0.1, 0.1, 0.8, 0.8], _timeline_events(), start="2026-12-31", end="2026-01-01")
    ta = timeline_panel(fig, [0.1, 0.1, 0.8, 0.8], [], start="2026-01-01", end="2026-06-30")
    assert not [t for t in ta.texts if "   " in t.get_text()]
    plt.close(fig)
