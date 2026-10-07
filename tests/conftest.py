"""Shared fixtures for the pyharm regression suite.

Heavy integration tests that need the big SANE sample dump are skipped
(with an explicit message) if the file isn't present; run them with

    scripts/get_sample_dump.py

first.  The pure unit tests (synthetic FluidStates, grids, reductions)
always run.
"""
import os
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_DUMP = os.path.join(REPO_ROOT, "sample_dump_SANE_a+0.94_MKS_0900.h5")
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")


def _script_env():
    """Environment for running console scripts: Agg backend, no MPI surprises."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    return env


@pytest.fixture(scope="session")
def sample_file():
    """Path to the big sample dump, skipping the test if not downloaded."""
    if not os.path.exists(SAMPLE_DUMP):
        pytest.skip(
            "sample dump not found; run scripts/get_sample_dump.py to fetch it"
        )
    return SAMPLE_DUMP


@pytest.fixture(scope="session")
def py_exe():
    """The interpreter running pytest, so subprocess script tests hit the
    same environment."""
    return sys.executable


@pytest.fixture
def script_runner(py_exe, tmp_path):
    """Run a repository CLI script (scripts/NAME) with its shebang stripped,
    using argv directly (no shell).  Returns a CompletedProcess.
    """

    def run(script, *args, cwd=None, timeout=900):
        script_path = os.path.join(SCRIPTS_DIR, script)
        assert os.path.exists(script_path), f"no such script {script}"
        # Load source minus the shebang line (scripts are plain click apps)
        src = open(script_path).read()
        runner = tmp_path / f"_runner_{script}.py"
        runner.write_text(src.split("\n", 1)[1])
        cmd = [py_exe, str(runner)] + [str(a) for a in args]
        return subprocess.run(
            cmd,
            cwd=str(cwd or tmp_path),
            env=_script_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    return run


def _synthetic_params():
    """Params for a tiny MKS grid: fast to build, everything computable."""
    return {
        "base": "spherical_ks",
        "transform": "mks",
        "coordinates": "mks",
        "metric": "mks",
        "a": 0.5,
        "n1": 8, "n2": 6, "n3": 6,
        "n1tot": 8, "n2tot": 6, "n3tot": 6,
        "ng": 0,
        "r_in": 1.5, "r_out": 50.0,
        "hslope": 0.3,
        "gam": 4.0 / 3.0, "gam_e": 4.0 / 3.0, "gam_p": 5.0 / 3.0,
        "t": 100.0,
        "dump_type": 1,
        "prim_names": ["RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3"],
        "startx1": 0.0, "startx2": 0.1708, "startx3": 0.0,
        "version": "iharm-alpha-1.0",  # iharm3d splits version as code-name-vnum;
                                       # keep it short + dotted or read_hdr chokes
    }


@pytest.fixture
def small_state(tmp_path):
    """A full tiny synthetic FluidState, written through pyharm's writer and
    reloaded from disk: file-backed so slicing/reductions follow the real
    usage path (memory-cache FluidStates cannot currently be sliced --
    pyharm bug -- see test_memory_state_slice_bug).
    """
    import numpy as np

    import pyharm
    from pyharm.fluid_state import FluidState
    import pyharm.io.iharm3d as ih

    params = _synthetic_params()
    n1, n2, n3 = params["n1"], params["n2"], params["n3"]
    shape = (n1, n2, n3)
    rng = np.random.default_rng(20261006)
    cache = {}
    cache["RHO"] = np.abs(rng.normal(1.0, 0.2, shape)) + 0.1
    cache["UU"] = np.abs(rng.normal(0.1, 0.02, shape)) + 1e-3
    cache["uvec"] = rng.normal(0.0, 0.03, (3, *shape))
    cache["B"] = rng.normal(0.0, 0.1, (3, *shape))
    fname = str(tmp_path / "small.h5")
    ih.write_dump(FluidState(cache, params=dict(params)), fname)
    return pyharm.load_dump(fname)


@pytest.fixture
def clean_dump_file(tmp_path):
    """A tiny synthetic iharm3d dump with a *divergence-free* uniform field,
    written through pyharm's own writer.  Fast enough for script smoke tests.
    """
    import numpy as np

    import pyharm
    from pyharm.fluid_state import FluidState
    import pyharm.io.iharm3d as ih

    shape = (16, 8, 8)
    cache = {
        "RHO": np.ones(shape),
        "UU": np.ones(shape) * 0.1,
        "uvec": np.zeros((3, *shape)),
        "B": np.zeros((3, *shape)),
    }
    cache["B"][2] = 0.5  # uniform B^phi: gdet is phi-independent, div B = 0
    cache["U3"] = np.ones(shape) * 0.01  # rigid rotation so u^phi != 0
    cache["uvec"][2] = cache["U3"]

    params = {
        "base": "spherical_ks",
        "transform": "mks",
        "coordinates": "mks",
        "metric": "mks",
        "a": 0.5,
        "n1": 16, "n2": 8, "n3": 8,
        "n1tot": 16, "n2tot": 8, "n3tot": 8,
        "ng": 0,
        "r_in": 1.5, "r_out": 50.0,
        "hslope": 0.3,
        "gam": 4.0 / 3.0,
        "t": 100.0,
        "dump_type": 1,
        "prim_names": ["RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3"],
        "startx1": 0.0, "startx2": 0.1708, "startx3": 0.0,
        "version": "iharm-alpha-1.0",  # iharm3d splits version as code-name-vnum;
                                       # keep it short + dotted or read_hdr chokes
    }
    d = FluidState(cache, params=params)
    fname = str(tmp_path / "clean.h5")
    ih.write_dump(d, fname)
    return fname
