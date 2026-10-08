"""Integration tests that drive the repository CLI scripts end-to-end.

Runs scripts from scripts/ as subprocesses and asserts on exit codes,
stdout/stderr content, and produced artifacts.  Fast ones (info, check,
write-grid, xdmf, convert, estimate-cost) run everywhere; the heavy
plot-dump/analysis tests use the small synthetic dump, and one test
covers pyharm-diff's numeric mode against a perturbed copy of the sample.
"""
import glob
import os
import shutil

import h5py
import numpy as np
import pytest


## pyharm-info ##

def test_info_basic(sample_file, script_runner):
    r = script_runner("pyharm-info", sample_file)
    assert r.returncode == 0, r.stderr
    for needle in ("iharm3D Dump file", "288x128x128", "mks", "4.5e+03"):
        assert needle in r.stdout


def test_info_nonexistent_fails(script_runner):
    r = script_runner("pyharm-info", "definitely_not_here.h5")
    assert r.returncode != 0


## pyharm-check-basics ##

def test_check_basics_clean_passes(clean_dump_file, script_runner, tmp_path):
    r = script_runner("pyharm-check-basics", clean_dump_file, "-d")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Maximum divB from primitive vars" in r.stdout
    # uniform B^phi has divergence at round-off level only
    line = [l for l in r.stdout.splitlines()
            if "from primitive" in l][0]
    assert float(line.split("is")[-1]) < 1e-8


def test_check_basics_sample_divb_fails(sample_file, script_runner):
    """The real sample dump has file-divB above the strict default tolerance."""
    r = script_runner("pyharm-check-basics", sample_file, "-d")
    assert r.returncode == 1
    assert "Maximum divB from file" in r.stdout
    assert "Value too high" in r.stdout


def test_check_basics_parallel(clean_dump_file, script_runner):
    r = script_runner("pyharm-check-basics", clean_dump_file)
    assert r.returncode == 0, r.stdout + r.stderr


## pyharm-convert ##

def test_convert_produces_readable_file(sample_file, script_runner, tmp_path):
    out = str(tmp_path / "conv.h5")
    r = script_runner("pyharm-convert", sample_file, "-o", out, "-d")
    assert r.returncode == 0, r.stderr
    with h5py.File(out) as f:
        assert f["prims"].shape == (288, 128, 128, 8)
        assert float(f["t"][()]) == pytest.approx(4501.677841, rel=1e-6)


## pyharm-write-grid ##

def test_write_grid_from_dump(sample_file, script_runner, tmp_path):
    out = str(tmp_path / "g.h5")
    r = script_runner("pyharm-write-grid", sample_file, "-o", out)
    assert r.returncode == 0, r.stderr
    with h5py.File(out) as f:
        assert f["r"].shape == (288, 128, 128)
        # r at innermost equatorial zone of the sample dump (probe-anchored)
        assert f["r"][0, 64, 0][()] == pytest.approx(1.191576, rel=1e-3)


def test_write_grid_from_options(script_runner, tmp_path):
    """The option-parsing branch builds a grid from scratch (previously
    died with KeyError('base'); fixed to route through make_some_grid)."""
    out = str(tmp_path / "go.h5")
    r = script_runner("pyharm-write-grid", "-c", "mks", "-a", "0.5",
                      "--r_out", "100", "-n1", "96", "-n2", "24", "-n3", "24",
                      "-o", out)
    assert r.returncode == 0, r.stderr
    with h5py.File(out) as f:
        assert f["r"].shape == (96, 24, 24)


## pyharm-write-xdmf ##

def test_write_xdmf(sample_file, script_runner, tmp_path):
    shutil.copy(sample_file, tmp_path / "d.h5")
    r = script_runner("pyharm-write-xdmf", "d.h5", "-nt", "1")
    assert r.returncode == 0, r.stderr
    xml = tmp_path / "d.h5.xdmf"
    assert xml.exists()
    txt = xml.read_text(encoding="utf-8-sig")
    assert "<?xml version=" in txt and "<Xdmf" in txt
    assert "Topology" in txt and "d.h5:/prims" in txt


## pyharm-plot-dump (smoke) ##

def test_plot_dump_frames(clean_dump_file, script_runner, tmp_path):
    """Frames must land in frames_LOG_RHO/frame_tXXXX.png (probe-verified
    naming); no bitwise image checks."""
    run = tmp_path / "rundir"
    dumps = run / "dumps"
    dumps.mkdir(parents=True)
    shutil.copy(clean_dump_file, dumps / "dump_00100.h5")
    # NB --frames: without it, an available ffmpeg flips the default to
    # encode mode, which writes frames to /tmp with numeric names instead
    r = script_runner("pyharm-plot-dump", "log_rho", "--frames", "--debug", str(run))
    assert r.returncode == 0, r.stderr
    frames = glob.glob(str(run / "frames_log_rho" / "frame_t*.png"))
    assert len(frames) == 1
    assert os.path.getsize(frames[0]) > 1000


def test_plot_dump_figure_type(clean_dump_file, script_runner, tmp_path):
    """Named figure functions used to require a diag file even when they
    ignore it (frame.py crashed in load_result(None)); now they run with
    diag=None and produce a frame."""
    run = tmp_path / "run2"
    dumps = run / "dumps"
    dumps.mkdir(parents=True)
    shutil.copy(clean_dump_file, dumps / "dump_00100.h5")
    # NB --frames: encoding (the default when ffmpeg exists) diverts frames to
    # /tmp with numeric names; the test checks in-run-dir frame_t* naming
    r = script_runner("pyharm-plot-dump", "simplest", "--frames", "--debug", str(run))
    assert r.returncode == 0, r.stderr
    assert "Error making frame" not in r.stderr
    frames = glob.glob(str(run / "frames_simplest" / "frame_t*.png"))
    assert len(frames) == 1
    assert os.path.getsize(frames[0]) > 1000


## pyharm-analysis (integration) ##

def test_analysis_r_profiles(clean_dump_file, script_runner, tmp_path):
    run = tmp_path / "runA"
    dumps = run / "dumps"
    dumps.mkdir(parents=True)
    shutil.copy(clean_dump_file, dumps / "dump_00100.h5")
    r = script_runner("pyharm-analysis", "r_profiles", "--debug", str(run))
    assert r.returncode == 0, r.stderr
    out = run / "r_profiles_out.h5"
    assert out.exists()
    with h5py.File(out) as f:
        # r_profiles writes disk/notdisk radial profiles under rt/
        assert "rt/rho_disk" in f
        assert np.all(np.asarray(f["rt/rho_disk"])[()] > 0)
        assert "t" in f  # 'basic' analysis always runs


## pyharm-diff ##

def test_diff_identical_no_plot(sample_file, script_runner, tmp_path):
    r = script_runner("pyharm-diff", sample_file, sample_file,
                      "-o", str(tmp_path / "diff"), "--no_plot")
    assert r.returncode == 0, r.stdout + r.stderr


def test_diff_identical_plot_mode(sample_file, script_runner, tmp_path):
    """Plot mode on identical files used to crash in plot_xz's log path
    (zero-size min); now it renders."""
    base = str(tmp_path / "diffout")
    r = script_runner("pyharm-diff", sample_file, sample_file,
                      "-o", base)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.path.exists(base + "_xz.png")
    assert os.path.getsize(base + "_xz.png") > 10000


def test_diff_detects_perturbation(sample_file, script_runner, tmp_path):
    pert = str(tmp_path / "perturbed.h5")
    shutil.copy(sample_file, pert)
    with h5py.File(pert, "a") as f:
        d = f["prims"][...]
        d[..., 0] *= 1.01  # 1% density perturbation
        f["prims"][...] = d
    r = script_runner("pyharm-diff", sample_file, pert,
                      "-o", str(tmp_path / "diff"), "--no_plot")
    assert r.returncode == 1
    assert "Outputs disagree in RHO" in r.stdout
    # untouched variables still agree
    assert "U1" not in r.stdout


## pyharm-estimate-cost ##

def test_estimate_cost(script_runner):
    r = script_runner("pyharm-estimate-cost", "-g", "128x128x128",
                      "-b", "128x128x128", "-d", "256x128x256",
                      "-tf", "1000", "-n", "4", "-a", "0.5")
    assert r.returncode == 0, r.stderr
    assert "Full dump size" in r.stdout
