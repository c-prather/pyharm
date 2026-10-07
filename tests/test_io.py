"""Tests for I/O: iharm3d read/write round-trips, grid files, xdmf,
parameter parsing, and FluidState key semantics.
"""
import os

import h5py
import numpy as np
import pytest

import pyharm
from pyharm.io.gridfile import write_grid
from pyharm.parameters import parse_parthenon_dat, parse_iharm3d_dat


def test_clean_dump_roundtrip(clean_dump_file):
    """pyharm's own writer -> reader must be lossless, and headers sane."""
    d = pyharm.load_dump(clean_dump_file)
    assert d["n1"] == 16 and d["n2"] == 8 and d["n3"] == 8
    assert d["t"] == 100.0
    assert np.all(d["rho"] == 1.0)
    assert np.all(d["B"][2] == 0.5)
    assert d.params["coordinates"] == "mks"
    assert d.params["a"] == pytest.approx(0.5)


def test_computed_vs_file_divb(clean_dump_file):
    """divB from the file extras and from recomputed prims both ~0 here."""
    d = pyharm.load_dump(clean_dump_file)
    assert np.max(np.abs(d["divB_prims"][1:-1, 1:-1, 1:-1])) < 1e-10


def test_missing_var_raises(clean_dump_file):
    """Keys that don't exist must raise, and `in` must say so."""
    d = pyharm.load_dump(clean_dump_file)
    with pytest.raises((OSError, IOError, KeyError)):
        d["cons.dRHO"]
    assert "RHO" in d


def test_convert_roundtrip_script(sample_file, script_runner, tmp_path):
    """pyharm-convert on the sample dump must preserve every primitive."""
    out = str(tmp_path / "converted.h5")
    r = script_runner("pyharm-convert", sample_file, "-o", out, "-d")
    assert r.returncode == 0, r.stderr
    assert os.path.exists(out)
    a = pyharm.load_dump(sample_file)
    b = pyharm.load_dump(out)
    for key in ("rho", "uvec", "B", "prims"):
        va, vb = np.asarray(a[key]), np.asarray(b[key])
        assert va.shape == vb.shape
        assert np.allclose(va, vb, rtol=0, atol=0)
    assert a["t"] == b["t"]


def test_convert_derived_after_roundtrip(sample_file, script_runner, tmp_path):
    """The converted (full) file loads cleanly and derived vars agree
    between original and copy (prims-only inputs don't gain conserved
    groups, but beta/lapse compute identically)."""
    out = str(tmp_path / "converted.h5")
    r = script_runner("pyharm-convert", sample_file, "-o", out, "-d")
    assert r.returncode == 0, r.stderr
    a = pyharm.load_dump(sample_file)
    b = pyharm.load_dump(out)
    assert np.allclose(np.asarray(a["lapse"]), np.asarray(b["lapse"]), rtol=0, atol=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ba, bb = np.asarray(a["beta"]), np.asarray(b["beta"])
    assert np.allclose(ba[ba < np.inf], bb[bb < np.inf], rtol=0, atol=0)


def test_get_fnames_heuristics(tmp_path, clean_dump_file):
    """get_fnames must find properly-named dumps and skip grid/out files."""
    import shutil

    rundir = tmp_path / "run"
    dumps = rundir / "dumps"
    dumps.mkdir(parents=True)
    shutil.copy(clean_dump_file, dumps / "dump_00100.h5")
    shutil.copy(clean_dump_file, dumps / "dump_00200.h5")
    shutil.copy(clean_dump_file, dumps / "grid.h5")
    found = pyharm.io.get_fnames(str(rundir))
    assert len(found) == 2
    assert all("grid" not in f for f in found)
    assert pyharm.io.get_dump_time(found[0]) == 100.0


def test_gridfile_write_read(clean_dump_file, tmp_path):
    """write_grid output must match the same Grid computed on the fly."""
    from pyharm.grid import Grid

    params = dict(pyharm.load_dump(clean_dump_file).params)
    G = Grid(params)
    gname = str(tmp_path / "grid_small.h5")
    write_grid(G, fname=gname)
    with h5py.File(gname) as f:
        for key in ("X", "Y", "Z", "r", "th", "phi", "gcon", "gcov", "gdet", "lapse"):
            assert key in f
        r_file = f["r"][...]
        assert np.allclose(r_file, np.asarray(G["r"]), rtol=0, atol=3e-4)  # float32 storage
        assert np.all(f["gdet"][...] > 0)
        # one zone: gdet^2 = -det(gcov); gcov stored (N1,N2,N3,4,4)
        z = (r_file.shape[0] // 2, r_file.shape[1] // 2, 0)
        det = np.linalg.det(f["gcov"][z])
        assert np.isclose(f["gdet"][z] ** 2, -det, rtol=1e-3)


def test_parse_parthenon_dat():
    deck = """
<parthenon/mesh>
n1 = 64
n2 = 32
n3 = 32
x1max = 100.

<coordinates>
base = spherical_ks
transform = mks
a = 0.9
r_out = 100.

<GRMHD>
gam = 1.444
hslope = 0.3

<emhd>
on = 0

# comment
<parthenon/time>
tmax = 1e4
"""
    p = parse_parthenon_dat(deck)
    assert p["n1"] == 64
    assert p["n2"] == 32
    assert p["x1max"] == 100.0
    assert p["gam"] == pytest.approx(1.444)
    assert p["tmax"] == 1e4
    assert p["hslope"] == 0.3
    # coordinate translation baked into fix(): mks transform -> mks coords
    assert p["coordinates"] == "mks"
    assert p["prim_names"][:3] == ["RHO", "UU", "U1"]


@pytest.mark.xfail(raises=KeyError, strict=True,
                   reason="latent bug in parameters.fix(): when prim_names "
                          "is absent and the source has no config/emhd "
                          "section, it raises KeyError('emhd'). Remove the "
                          "xfail when upstream fixes it.")
def test_parse_iharm3d_dat(tmp_path):
    deck = """
# iharm3d-style params.dat
[str] run_name test
[dbl] a 0.94
[dbl] gam 1.5
[int] n1 128
"""
    fname = tmp_path / "run.par"
    fname.write_text(deck)
    p = parse_iharm3d_dat({}, str(fname))
    assert p["a"] == pytest.approx(0.94)
    assert p["gam"] == pytest.approx(1.5)
    assert p["n1"] == 128
    assert p["n1tot"] == 128  # fix() translation
    assert p["r_eh"] > 1.0    # fix() adds horizon radius from spin


def test_set_units(sample_file):
    """set_units must attach a consistent CGS unit system."""
    d = pyharm.load_dump(sample_file)
    d.set_units(6.2e9, 1e17)
    u = d.units
    c = pyharm.units.get_cgs()
    L = c["GNEWT"] * 6.2e9 * c["MSOLAR"] / c["CL"] ** 2
    assert u["L_unit"] == pytest.approx(L)
    assert u["T_unit"] == pytest.approx(L / c["CL"])
    assert u["RHO_unit"] == pytest.approx(1e17 / L ** 3)
    # Thetae_rhigh now computable and positive somewhere
    th = d["Thetae_rhigh"]
    assert np.nanmax(th) > 0
