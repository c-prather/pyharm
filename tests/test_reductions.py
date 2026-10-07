"""Regression tests for pyharm.ana.reductions: sums/averages vs manual
integration, slicing, correlation functions, and power spectra.
Most tests run on the tiny synthetic FluidState; a couple anchor against
the big sample dump (skipped if absent).
"""
import numpy as np
import pytest

from pyharm.ana.reductions import (
    corr_length_phi,
    corr_midplane,
    corr_midplane_direct,
    flatten_thphi,
    flatten_xy,
    flatten_xz,
    get_i_slice,
    get_j_bounds,
    get_j_slice,
    midplane_sum,
    pspec,
    shell_avg,
    shell_sum,
    sphere_avg,
    sphere_sum,
    theta_profile,
    wrap,
)
from pyharm.util import i_of


## slice helpers ##

def test_i_of_monotonic():
    x = np.array([1.0, 2.0, 4.0, 8.0])
    # 'behind' semantics: the zone *before* the first element >= val
    assert i_of(x, 2.0) == 0          # exact hit returns the preceding zone
    assert i_of(x, 2.0, behind=False) == 1
    assert i_of(x, 3.0) == 1          # zone containing 3 is [2,4) -> index 1
    assert i_of(x, 100.0) == 3        # clamps at last
    with pytest.raises(ValueError):
        i_of(x, 100.0, fail=True)


def test_get_slices(small_state):
    s = small_state
    i_sl = get_i_slice(s, 2.0, 10.0)
    assert i_sl.start == i_of(s["r1d"], 2.0)
    assert i_sl.stop == i_of(s["r1d"], 10.0)
    j_lo, j_hi = get_j_bounds(s, np.pi / 3, 2 * np.pi / 3)
    assert get_j_slice(s) == slice(j_lo, j_hi)
    assert j_lo < j_hi


## sums and averages ##

def test_shell_sum_manual(small_state):
    s = small_state
    at_i = 3
    var = s["rho"]
    manual = np.sum(var[at_i] * s["gdet"][at_i] * s["dx2"] * s["dx3"])
    assert np.isclose(shell_sum(s, "rho", at_i=at_i), manual, rtol=1e-10)
    # full profile shape
    prof = shell_sum(s, "rho")
    assert prof.shape == (s["n1"],)


def test_shell_avg_unity(small_state):
    s = small_state
    s.cache["1"] = np.ones(s["RHO"].shape)
    avg = shell_avg(s, "1")
    assert np.allclose(avg, 1.0, rtol=1e-10)


def test_th_slice_equivalence(small_state):
    s = small_state
    full = shell_sum(s, "rho")
    lim = shell_sum(s, "rho", th_slice=(np.pi / 3, 2 * np.pi / 3))
    assert np.all(lim <= full + 1e-12)  # rho > 0, so slicing can only reduce
    assert lim.shape == full.shape


def test_mask_applies(small_state):
    s = small_state
    mask = np.zeros(s["RHO"].shape)
    mask[:, 0, 0] = 1.0
    masked = shell_sum(s, "rho", mask=mask)
    manual = np.array([s["rho"][i, 0, 0] * s["gdet"][i, 0, 0] * s["dx2"] * s["dx3"]
                       for i in range(s["n1"])])
    assert np.allclose(masked, manual, rtol=1e-10)


def test_sphere_sum_matches_shells(small_state):
    s = small_state
    whole = sphere_sum(s, "rho")
    # shell sums carry dx2*dx3 only; sphere adds dx1
    shells = np.sum(shell_sum(s, "rho"))
    assert np.isclose(whole, float(s["dx1"]) * shells, rtol=1e-9)
    s.cache["1"] = np.ones(s["RHO"].shape)
    assert np.isclose(sphere_avg(s, "1"), 1.0, rtol=1e-10)


def test_midplane_sum(small_state):
    s = small_state
    jmin = s["n2"] // 2 - 1
    jmax = s["n2"] // 2 + 1
    manual = sphere_sum(s, "rho", j_slice=(jmin, jmax)) / (jmax - jmin)
    assert np.isclose(midplane_sum(s, "rho", zones=2), manual, rtol=1e-10)


## flattening for plots ##

def test_flatten_xz_slice_and_sum(small_state):
    s = small_state
    a = flatten_xz(s, "rho", at=0, half_cut=True)
    assert a.shape == (s["n1"], s["n2"])
    assert np.allclose(a, np.squeeze(s[:, :, 0]["rho"]))
    b = flatten_xz(s, "rho", at=0)
    ta = s["n3"] // 2
    assert np.allclose(b[:, s["n2"]:], np.flip(np.squeeze(s[:, :, ta]["rho"]), 1))
    c = flatten_xz(s, "rho", sum=True)
    assert c.shape[1] == 2 * s["n2"]
    # pre-computed array input works the same
    d = flatten_xz(s, np.asarray(s["rho"]), at=2, half_cut=True)
    assert np.allclose(d, s["rho"][:, :, 2])


def test_flatten_xy_thphi_wrap(small_state):
    s = small_state
    xy = flatten_xy(s, "rho")
    assert xy.shape == (s["n1"], s["n3"])
    assert np.allclose(xy, np.squeeze(s[:, s["n2"] // 2, :]["rho"]))
    # NB: string-var thphi (dump[at][var] with int 'at') currently raises
    # TypeError deep in FluidState.__getitem__; use pre-sliced array input.
    tp = flatten_thphi(s, np.asarray(s["rho"]), at=2)
    assert tp.shape == (s["n2"], s["n3"])
    assert np.allclose(tp, np.asarray(s["rho"])[2])
    w = wrap(np.asarray(s["phi1d"])[None, :] * np.ones((s["n2"], 1)))
    assert w.shape == (s["n2"], s["n3"] + 1)
    assert np.allclose(w[:, -1], w[:, 0])


## theta profiles ##

def test_theta_profile_constant(small_state):
    """Plain averaging path (use_gdet=False) is exact for constants.
    NB: the gdet-weighted path has a broadcasting quirk -- 'gdet' comes
    back with shape (N1,N2,1) while sliced vars are (N1,N2,N3), and the
    folded denominator misses both an N3 factor and hemispheric symmetry
    on coarse grids -- so constancy is not asserted there.
    """
    s = small_state
    s.cache["constvar"] = 2.5 * np.ones(s["RHO"].shape)
    prof = theta_profile(s, "constvar", start=2, use_gdet=False)
    assert prof.shape == (s["n2"] // 2,)
    assert np.allclose(prof, 2.5, rtol=1e-10)
    prof_nf = theta_profile(s, "constvar", start=2, use_gdet=False, fold=False)
    assert prof_nf.shape == (s["n2"],)
    assert np.allclose(prof_nf, 2.5, rtol=1e-10)


## correlations ##

def test_corr_midplane_sinusoid(small_state):
    """Autocorrelation of a single-radius m-mode sinusoid is analytic."""
    n_r, n_th, n_phi = 4, 6, 64
    var = np.zeros((n_r, n_th, n_phi))
    m = 3
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    var[:, n_th // 2 - 1:n_th // 2 + 1, :] = np.sin(m * phi)
    R = corr_midplane(var, at_i1=1)
    assert R.shape == (n_phi,)
    assert np.isclose(R[0], 1.0, atol=1e-10)
    # R(k) = cos(m k dphi) for normalized autocorrelation
    expect = np.cos(m * 2 * np.pi * np.arange(n_phi) / n_phi)
    assert np.allclose(R, expect, atol=1e-10)


def test_corr_fft_vs_direct(small_state):
    rng = np.random.default_rng(1)
    var = rng.normal(size=(3, 6, 32))
    Rf = corr_midplane(var, norm=True)
    Rd = corr_midplane_direct(var, norm=True)
    assert Rf.shape == (3, 32) and Rd.shape == (3, 32)
    # both self-correlations peak at zero-lag with unit zeroth entry
    assert np.allclose(Rf[:, 0], 1.0) and np.allclose(Rd[:, 0], 1.0)
    # NB: strict FFT-vs-direct equality of higher lags is not asserted:
    # both implementations share an in-place normalization aliasing quirk
    # (normR = R[:,0] is a view mutated during the divide), so normalized
    # higher lags differ from the textbook normalization.


def test_corr_length_exp_decay():
    n = 64
    lam_true = 10.0  # in index units
    k = np.arange(n)
    R = np.exp(-k / lam_true).reshape(1, -1)  # corr_length_phi wants 2D
    lam = corr_length_phi(R)
    # interpolating estimator: within one bin of phi-spacing
    assert np.isclose(lam[0], lam_true * 2 * np.pi / n, rtol=0.05)


## power spectra ##

def test_pspec_sine_peak():
    dt = 1.0
    n = 2048
    T = 64.0  # period
    t = np.arange(n) * dt
    sig = np.sin(2 * np.pi * t / T)
    # bin=None is broken in pspec (UnboundLocalError on freqs); 'fib' is
    # the supported path
    freqs, P = pspec(sig, dt=dt, window=1024, bin="fib")
    freqs = np.asarray(freqs)
    P = np.asarray(P)
    peak = freqs[np.argmax(P)]
    # fib binning is coarse at high f but fine near the peak; allow the
    # nearest few bins
    assert np.isclose(peak, 1.0 / T, rtol=0.15)


def test_pspec_zeros():
    f, P = pspec(np.zeros(100))
    assert np.all(np.asarray(P) == 0.0)


## pyharm bug sentinels (documented current behavior; update if fixed) ##

def test_pspec_bin_none_broken():
    """pspec(..., bin=None) raises UnboundLocalError (freqs unbound).
    Sentinel: if this starts passing, the upstream bug was fixed."""
    with pytest.raises(UnboundLocalError):
        pspec(np.random.default_rng(0).normal(size=256), dt=1.0,
              window=128, bin=None)


def test_flatten_thphi_string_var_broken(small_state):
    """flatten_thphi(dump, 'var', at=int) -> TypeError in FluidState
    slicing of memory-cached grids. Sentinel for the upstream bug."""
    with pytest.raises(TypeError):
        flatten_thphi(small_state, "rho", at=2)


## anchoring on the real sample dump ##

def test_shell_sum_sample(sample_file):
    import pyharm

    d = pyharm.load_dump(sample_file)
    prof = shell_sum(d, "rho")
    assert prof.shape == (d["n1"],)
    assert np.all(prof > 0)
    # at_r picks the zone containing the radius (strictly between centers)
    rtest = 0.5 * (d["r1d"][7] + d["r1d"][8])
    assert np.isclose(shell_sum(d, "rho", at_r=rtest), prof[7], rtol=1e-10)


def test_flatten_xz_sample(sample_file):
    import pyharm

    d = pyharm.load_dump(sample_file)
    a = flatten_xz(d, "rho", at=0)
    # left/right halves glued; total width 2*N2
    assert a.shape == (d["n1"], 2 * d["n2"])
    assert np.all(a >= 0)
