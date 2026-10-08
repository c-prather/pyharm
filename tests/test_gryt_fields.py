__license__ = """
 File: test_gryt_fields.py

 BSD 3-Clause License

 Copyright (c) 2020-2026, pyharm contributors
 All rights reserved.

 Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions are met:

 1. Redistributions of source code must retain the above copyright notice, this
    list of conditions and the following disclaimer.

 2. Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

 3. Neither the name of the copyright holder nor the names of its
    contributors may be used to endorse or promote products derived from
    this software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
 DAMAGE.
"""

__doc__ = """\
Test that gryt's yt fields reproduce pyharm's 4-vector variables.

Writes a synthetic FMKS KHARMA dump (via scripts/pyharm-write-test-dump's
write_phdf), loads the same primitives as an in-memory pyharm FluidState,
and checks that gryt's split-component fields ('grmhd', 'ucon_0..3') etc.
match pyharm's ucon/ucov/bcon/bcov.  Also checks the 'gr' metric fields
against pyharm's Grid and that region selections (sphere) work.
"""

import importlib.machinery
import importlib.util
from pathlib import Path

import numpy as np
import pytest

yt = pytest.importorskip("yt")

import gryt
import gryt.grmhd_fields  # noqa: F401  (registers field plugins)
import gryt.kharma_fields  # noqa: F401

from pyharm.fluid_state import FluidState
from pyharm.grid import Grid

# Load the generator straight out of scripts/ so the test covers the
# shipped tool, not a parallel copy.
_script = Path(__file__).parent.parent / "scripts" / "pyharm-write-test-dump"
_spec = importlib.util.spec_from_loader(
    "pyharm_write_test_dump",
    importlib.machinery.SourceFileLoader("pyharm_write_test_dump", str(_script)),
)
write_test_dump = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(write_test_dump)

# Same FMKS setup & grid size as tests/test_variables.py, small enough for CI
params = {'base': 'spherical_ks', 'transform': 'fmks', 'a': 0.9375,
          'r_in': 1.2175642950007606, 'r_out': 1000.0,
          'hslope': 0.3, 'mks_smooth': 0.5, 'poly_xt': 0.82, 'poly_alpha': 14.0,
          'n1': 12, 'n2': 8, 'n3': 8,
          'ng': 0, 'gam': 13. / 9}
N1, N2, N3 = params['n1'], params['n2'], params['n3']


def _read_prims(fname):
    """Read the synthetic file's primitives into pyharm's (comp,i,j,k) order."""
    import h5py
    with h5py.File(fname, 'r') as f:
        cache = {
            'RHO': f['prims.rho'][0].transpose(2, 1, 0),
            'UU': f['prims.u'][0].transpose(2, 1, 0),
            'uvec': f['prims.uvec'][0].transpose(0, 3, 2, 1),
        }
        if 'prims.B' in f:
            cache['B'] = f['prims.B'][0].transpose(0, 3, 2, 1)
    return cache


def _pyharm_state(cache):
    return FluidState(cache, params=dict(params), grid=Grid(dict(params)))


def test_fourvectors_match_pyharm(tmp_path):
    fname = str(tmp_path / "gryt_test.out0.00000.phdf")
    write_test_dump.write_phdf(fname, params=dict(params), n1=N1, n2=N2, n3=N3)

    state = _pyharm_state(_read_prims(fname))

    ds = yt.load(fname)
    gryt.activate(ds)
    dd = ds.all_data()

    for vec in ('ucon', 'ucov', 'bcon', 'bcov'):
        got = np.stack([np.asarray(dd["grmhd", "%s_%d" % (vec, i)]).ravel()
                       for i in range(4)])
        want = state[vec].reshape(4, -1)
        # yt grid fields are C-order (N1,N2,N3), matching pyharm's ravel
        rel = np.abs(got - want) / np.maximum(np.abs(want), 1e-12)
        assert rel.max() < 1e-10, "%s mismatch, max rel err %g" % (vec, rel.max())


def test_metric_fields_match_grid(tmp_path):
    fname = str(tmp_path / "gryt_test.out0.00000.phdf")
    write_test_dump.write_phdf(fname, params=dict(params), n1=N1, n2=N2, n3=N3)
    G = Grid(dict(params))

    ds = yt.load(fname)
    gryt.activate(ds)
    dd = ds.all_data()

    def bc(a):  # pyharm geometry arrays are phi-symmetric (N1,N2,1)
        return np.broadcast_to(a, (N1, N2, N3)).ravel()

    checks = [('lapse', G['lapse']),
              ('gdet', G['gdet']),
              ('gcon_00', G['gcon'][0, 0]),
              ('gcon_01', G['gcon'][0, 1]),
              ('gcov_33', G['gcov'][3, 3])]
    for fname_, want in checks:
        got = np.asarray(dd["gr", fname_]).ravel()
        assert np.allclose(got, bc(want)), "gr/%s mismatch" % fname_


def test_bless_dump_gives_zero_bcon(tmp_path):
    fname = str(tmp_path / "gryt_nob.out0.00000.phdf")
    write_test_dump.write_phdf(fname, params=dict(params), n1=N1, n2=N2,
                               n3=N3, with_B=False)

    ds = yt.load(fname)
    gryt.activate(ds)
    dd = ds.all_data()
    for i in range(4):
        got = np.asarray(dd["grmhd", "bcon_%d" % i])
        assert np.all(got == 0.0)


def test_region_selections(tmp_path):
    """Local fields must work on arbitrary selections, not just all_data."""
    fname = str(tmp_path / "gryt_test.out0.00000.phdf")
    write_test_dump.write_phdf(fname, params=dict(params), n1=N1, n2=N2, n3=N3)

    ds = yt.load(fname)
    gryt.activate(ds)

    sp = ds.sphere(ds.domain_center,
                   0.4 * (ds.domain_right_edge - ds.domain_left_edge).min())
    v = np.asarray(sp["grmhd", "bcon_2"])
    assert v.size > 0
    assert np.all(np.isfinite(v))

    sl = ds.slice("theta", 0.5)
    v = np.asarray(sl["grmhd", "ucon_0"])
    assert v.size > 0
    assert np.all(np.isfinite(v))


def test_plain_string_lookup(tmp_path):
    """After activate(), dd['bcon_0'] must resolve without ambiguity."""
    fname = str(tmp_path / "gryt_test.out0.00000.phdf")
    write_test_dump.write_phdf(fname, params=dict(params), n1=N1, n2=N2, n3=N3)

    ds = yt.load(fname)
    gryt.activate(ds)
    dd = ds.all_data()

    plain = np.asarray(dd["bcon_0"])
    explicit = np.asarray(dd["grmhd", "bcon_0"])
    assert np.array_equal(plain, explicit)
