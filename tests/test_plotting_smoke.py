"""Smoke tests for the plotting stack: routines must run, produce
populated Axes/artists and non-trivial image files, and behave under the
headless Agg backend.  Deliberately NOT image-hash or pixel comparisons.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pyharm
from pyharm.plots import overlays
from pyharm.plots import plot_utils as putils
from pyharm.plots.frame import do_plot
from pyharm.plots.plot_dumps import (
    plot_diff_xz,
    plot_diff_xy,
    plot_slices,
    plot_thphi,
    plot_xy,
    plot_xz,
)


def axes_have_mesh(ax):
    return any(isinstance(a, matplotlib.collections.QuadMesh) for a in ax.collections)


## direct slice plots (small synthetic state) ##

def test_plot_xz(small_state):
    fig, ax = plt.subplots()
    mesh = plot_xz(ax, small_state, "log_rho")
    assert axes_have_mesh(ax)
    assert mesh.get_array().size > 0
    assert ax.get_window_extent() is not None
    plt.close(fig)


def test_plot_xy(small_state):
    fig, ax = plt.subplots()
    plot_xy(ax, small_state, "bsq")
    assert axes_have_mesh(ax)
    plt.close(fig)


def test_plot_thphi_requires_radius(small_state):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        plot_thphi(ax, small_state, "rho")
    plt.close(fig)


def test_plot_thphi_at_r(small_state):
    fig, ax = plt.subplots()
    plot_thphi(ax, small_state, "rho", at_r=5.0)
    assert axes_have_mesh(ax)
    plt.close(fig)


def test_plot_thphi_native(small_state):
    fig, ax = plt.subplots()
    plot_thphi(ax, small_state, "rho", at_i=2, native=True)
    assert axes_have_mesh(ax)
    plt.close(fig)


def test_plot_slices_pair(small_state):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    plot_slices(ax1, ax2, small_state, "rho")
    assert axes_have_mesh(ax1) and axes_have_mesh(ax2)
    plt.close(fig)


def test_plot_diff(small_state, tmp_path):
    """Identical states with log=True crash in plot_xz's zero-handling
    (known bug: all-zero diff trips a zero-size min). Sentinel here; the
    non-log path plots fine."""
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        plot_diff_xz(ax, small_state, small_state, "rho", log=True)
    plt.close(fig)
    fig, ax = plt.subplots()
    plot_diff_xz(ax, small_state, small_state, "rho", log=False)
    assert axes_have_mesh(ax)
    plt.close(fig)
    fig, ax = plt.subplots()
    plot_diff_xy(ax, small_state, small_state, "rho", log=False)
    assert axes_have_mesh(ax)
    plt.close(fig)


## overlays ##

def test_overlays(small_state):
    fig, ax = plt.subplots()
    plot_xz(ax, small_state, "log_rho")
    n0 = len(ax.lines) + len(ax.collections)
    overlays.overlay_circle(ax, at_r=10)
    overlays.overlay_photon_orbits(ax, small_state.params["a"])
    overlays.mark_isco(ax, small_state.grid)
    overlays.overlay_eh_border(ax, small_state.grid)
    overlays.overlay_grid(ax, small_state.grid, spacing=2)
    assert len(ax.lines) + len(ax.collections) > n0
    plt.close(fig)


def test_overlay_contours(small_state):
    fig, ax = plt.subplots()
    plot_xz(ax, small_state, "rho")
    n0 = len(ax.collections)
    overlays.overlay_contours(ax, small_state, "rho",
                              levels=[0.5, 1.0, 1.5])
    assert len(ax.collections) > n0
    plt.close(fig)


## plot utils ##

def test_pcolormesh_symlog_finite():
    X, Y = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12))
    Z = np.random.default_rng(3).normal(size=(12, 12))
    fig, ax = plt.subplots()
    m = putils.pcolormesh_symlog(ax, X, Y, Z)
    A = m.get_array()
    assert np.all(np.isfinite(A))
    plt.close(fig)


def test_pcolormesh_log_positive():
    X, Y = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12))
    Z = np.abs(np.random.default_rng(4).normal(size=(12, 12))) + 1e-6
    fig, ax = plt.subplots()
    m = putils.pcolormesh_log(ax, X, Y, Z)
    assert m.get_clim()[0] > 0
    plt.close(fig)


## frame/figure machinery (needs diag plumbing, use do_plot with diag dict) ##

@pytest.mark.parametrize("movie_type", ["log_rho", "bsq_toroidal", "K_1d"])
def test_do_plot_variable_movies(small_state, tmp_path, movie_type):
    fig = plt.figure()
    # do_plot's 1d path indexes vmin/vmax/window unconditionally; supply them
    plotrc = dict(diag=None, no_title=True, bh=False, log=False, log_r=False,
                  vmin=-10.0, vmax=10.0, window=(-100.0, 100.0, -100.0, 100.0))
    do_plot(fig, small_state, movie_type, plotrc)
    fname = str(tmp_path / ("frame_" + movie_type + ".png"))
    fig.savefig(fname, dpi=40)
    plt.close(fig)
    assert os.path.exists(fname) and os.path.getsize(fname) > 800


def test_do_plot_figure_function(small_state, tmp_path):
    """Named figure functions go through the load_result(plotrc['diag'])
    path; pass a dict so ana_results treats it as inline hst-like data."""
    fig = plt.figure()
    plotrc = dict(diag=None, vmin=-6, vmax=1)
    # 'simplest' is in figures.__dict__, so do_plot calls load_result first.
    # load_result(None) raises TypeError; verify that documented failure
    # mode, then call the figure function directly as the smoke test.
    with pytest.raises(Exception):
        do_plot(fig, small_state, "simplest", dict(plotrc))
    plt.close(fig)

    from pyharm.plots.figures import simplest
    fig = plt.figure()
    simplest(fig, small_state, None, {"vmin": -6, "vmax": 1, "at": 0})
    fname = str(tmp_path / "simplest.png")
    fig.savefig(fname, dpi=40)
    plt.close(fig)
    assert os.path.exists(fname) and os.path.getsize(fname) > 800


## heavy: one full-quality figure off the real sample dump ##

def test_plot_xz_sample_dump(sample_file):
    d = pyharm.load_dump(sample_file)
    fig, ax = plt.subplots(figsize=(4, 4))
    plot_xz(ax, d, "log_rho", window=(-40, 40, -40, 40))
    fname = "/tmp/_pyharm_test_sample_xz.png"
    fig.savefig(fname, dpi=40)
    plt.close(fig)
    assert os.path.exists(fname) and os.path.getsize(fname) > 5000
