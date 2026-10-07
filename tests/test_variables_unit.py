"""Unit tests for derived variables in pyharm.variables, exercised on a tiny
synthetic FluidState (no file I/O).

These check physical identities and cross-implementation consistency
(covariant vs mixed tensors, transform round-trips, manual reconstructions)
rather than golden values -- see test_geometry.py / test_variables.py for
the value-anchored tests.
"""
import numpy as np
import pytest

import pyharm
from pyharm.variables import (
    alfven_speed,
    bcon_calc,
    bernoulli,
    lorentz_calc,
    T_con,
    T_cov,
    T_mixed,
    TEM_mixed,
    TEN_mixed,
    TPAKE_mixed,
    ucon_calc,
)


REL = 1e-8


def rel_close(a, b, rel=1e-7):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.allclose(a, b, rtol=rel, atol=1e-12 * np.maximum(1.0, np.max(np.abs(b))))


## 4-velocity / 4-field identities ##

def test_four_velocity_normalization(small_state):
    s = small_state
    # u^i u_i = -1 (signature -+++)
    norm = np.einsum("i...,i...->...", s["ucov"], s["ucon"])
    assert rel_close(norm, -np.ones_like(norm), rel=REL)


def test_four_field_orthogonality(small_state):
    s = small_state
    # b^mu u_mu = 0 (to round-off; u,b magnitudes ~1e-1, so abs tol 1e-9)
    dot = np.einsum("i...,i...->...", s["ucov"], s["bcon"])
    assert np.allclose(dot, 0.0, atol=1e-9)
    # and symmetric pair
    dot2 = np.einsum("i...,i...->...", s["ucon"], s["bcov"])
    assert np.allclose(dot2, 0.0, atol=1e-9)


def test_bsq_positive(small_state):
    s = small_state
    assert np.all(s["bsq"] >= 0.0)
    assert rel_close(s["b"], np.sqrt(s["bsq"]))
    assert rel_close(s["Pb"], 0.5 * s["bsq"])


def test_covariance_of_ucon(small_state):
    """ucov must be gcov applied to ucon (independent code paths)."""
    s = small_state
    manual = np.einsum("ij...,j...->i...", s["gcov"], s["ucon"])
    assert rel_close(s["ucov"], manual, rel=1e-6)


def test_ucon_calc_structure(small_state):
    """u^t = Gamma/lapse and Gamma = lapse*u^t (cached path)."""
    s = small_state
    s.cache["ucon"] = ucon_calc(s)  # enable the cached branch of lorentz_calc
    assert rel_close(s["ucon"][0] * s["lapse"], lorentz_calc(s))


def test_bcon_calc_matches_fns(small_state):
    s = small_state
    assert rel_close(bcon_calc(s), s["bcon"])


## Thermodynamic identities ##

def test_pressure_and_beta_consistency(small_state):
    s = small_state
    gam = s.params["gam"]
    assert rel_close(s["Pg"], (gam - 1.0) * s["u"])
    assert rel_close(s["Ptot"], s["Pg"] + s["Pb"])
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = s["Pg"] / s["Pb"]
        good = beta < np.inf
        assert rel_close(s["beta"][good], beta[good])


def test_enthalpy_and_entropy(small_state):
    s = small_state
    gam = s.params["gam"]
    assert rel_close(s["eta"], s["rho"] + s["Pg"] + s["u"] + s["bsq"])
    assert rel_close(s["h"], 1.0 + s["Pg"] + s["u"])
    assert rel_close(s["K"], s["Pg"] * s["rho"] ** (-gam))
    assert rel_close(s["Theta"], s["Pg"] / s["rho"])
    assert rel_close(s["sigma"], s["bsq"] / s["rho"])


def test_sound_and_alfven_speeds(small_state):
    s = small_state
    gam = s.params["gam"]
    cs2 = gam * s["Pg"] / (s["rho"] + gam * s["u"])
    assert rel_close(s["cs"], np.sqrt(cs2))
    vA = alfven_speed(s)
    assert rel_close(vA, s["b"] / np.sqrt(s["bsq"] + s["rho"] + gam * s["UU"]))
    # speeds are finite
    assert np.all(np.isfinite(s["cs"])) and np.all(np.isfinite(vA))


def test_var_aliases(small_state):
    s = small_state
    for a, b in [("rho", "RHO"), ("u", "UU"), ("p", "Pg")]:
        assert rel_close(s[a], s[b])
    # component accessors
    for i in range(4):
        assert rel_close(s["u^" + str(i)], s["ucon"][i])
        assert rel_close(s["u_" + str(i)], s["ucov"][i])
        assert rel_close(s["b^" + str(i)], s["bcon"][i])
    assert rel_close(s["u^t"], s["ucon"][0])


## Stress-energy tensor consistency ##

def test_T_symmetries(small_state):
    s = small_state
    # contravariant and covariant T are symmetric in (i,j)
    assert rel_close(T_con(s, 0, 3), T_con(s, 3, 0), rel=1e-6)
    assert rel_close(T_cov(s, 1, 2), T_cov(s, 2, 1), rel=1e-6)


def test_T_mixed_from_T_con(small_state):
    """T^i_j = T^{ik} g_{kj}: mixed from contravariant, separate routines."""
    s = small_state
    for i in range(4):
        for j in range(4):
            raised = sum(T_con(s, i, k) * s["gcov"][k, j] for k in range(4))
            assert rel_close(T_mixed(s, i, j), raised, rel=1e-6)


def test_T_mixed_from_T_cov(small_state):
    s = small_state
    for i in range(4):
        for j in range(4):
            lowered = sum(T_cov(s, k, j) * s["gcon"][i, k] for k in range(4))
            assert rel_close(T_mixed(s, i, j), lowered, rel=1e-6)


def test_T_component_manual(small_state):
    """Reconstruct one component by hand from the definition."""
    s = small_state
    i, j = 1, 3
    manual = s["eta"] * s["ucon"][i] * s["ucov"][j] - s["bcon"][i] * s["bcov"][j]
    assert rel_close(T_mixed(s, i, j), manual, rel=1e-6)


def test_energy_partitions(small_state):
    """TEM + TEN + TPAKE = T + rest-mass offset (rho u^i in the j=0 column,
    per the +1 in TPAKE's time-column convention)."""
    s = small_state
    for i, j in [(0, 0), (1, 3), (2, 0), (1, 0)]:
        tot = TEM_mixed(s, i, j) + TEN_mixed(s, i, j) + TPAKE_mixed(s, i, j)
        offset = s["rho"] * s["ucon"][i] if j == 0 else 0.0
        assert rel_close(tot, T_mixed(s, i, j) + offset, rel=1e-6)


## Maxwell tensor ##

def test_F_antisymmetry(small_state):
    s = small_state
    for i in range(4):
        assert rel_close(pyharm.variables.F_con(s, i, i),
                         np.zeros_like(s["RHO"]), rel=0, )
    for i in range(4):
        for j in range(i + 1, 4):
            assert rel_close(pyharm.variables.F_con(s, i, j),
                             -pyharm.variables.F_con(s, j, i), rel=1e-6)


def test_F_cov_from_con(small_state):
    """Lowering both indices of F_con must reproduce F_cov."""
    s = small_state
    for i in range(4):
        for j in range(4):
            lowered = sum(
                pyharm.variables.F_con(s, mu, nu) * s["gcov"][mu, i] * s["gcov"][nu, j]
                for mu in range(4)
                for nu in range(4)
            )
            assert rel_close(pyharm.variables.F_cov(s, i, j), lowered, rel=1e-5)


## Coordinate transformations of vectors ##

def test_transform_roundtrip(small_state):
    """Native -> base -> Cartesian -> back must return the original."""
    s = small_state
    for vec in ("ucon", "bcon"):
        base = np.einsum("ij...,j...->i...", s["dxdX"], s[vec])
        assert rel_close(base, s[vec + "_base"], rel=1e-6)
        back = np.einsum("ij...,j...->i...", s["dXdx"], base)
        assert rel_close(back, s[vec], rel=1e-6)

        cart = np.einsum("ij...,j...->i...", s["dXdx_cart"], base)
        assert rel_close(cart, s[vec + "_cart"], rel=1e-6)
        back_cart = np.einsum("ij...,j...->i...", s["dxdX_cart"], cart)
        assert rel_close(back_cart, base, rel=1e-6)


def test_covector_transform_roundtrip(small_state):
    s = small_state
    for vec in ("ucov", "bcov"):
        base = np.einsum("ij...,j...->i...", s["dXdx"], s[vec])
        assert rel_close(base, s[vec + "_base"], rel=1e-6)
        back = np.einsum("ij...,j...->i...", s["dxdX"], base)
        assert rel_close(back, s[vec], rel=1e-6)
    # BL round trip
    bl = np.einsum("ij...,j...->i...", s["dxdX_bl"], s["ucon_base"])
    assert rel_close(bl, s["ucon_bl"], rel=1e-6)
    back = np.einsum("ij...,j...->i...", s["dXdx_bl"], bl)
    assert rel_close(back, s["ucon_base"], rel=1e-6)


## Fluxes and misc diagnostics ##

def test_fluxes_definition(small_state):
    s = small_state
    assert rel_close(s["FM"], s["rho"] * s["ucon"][1])
    assert rel_close(s["FE"], -s["T^1_0"])
    assert rel_close(s["FL"], s["T^1_3"])
    assert rel_close(s["FE_norho"], s["FE"] - s["FM"])


def test_bernoulli_definition(small_state):
    s = small_state
    gam = s.params["gam"]
    manual = -(1 + gam * s["UU"] / s["RHO"]) * s["ucov"][0] - 1
    assert rel_close(s["Be_nob"], bernoulli(s, with_B=False))
    assert rel_close(manual, s["Be_nob"], rel=1e-7)


def test_lumproxy_finite(small_state):
    s = small_state
    lp = s["lumproxy"]
    assert np.all(np.isfinite(lp))


def test_current_lowering(small_state):
    s = small_state
    rng = np.random.default_rng(7)
    s.cache["jcon"] = rng.normal(size=(4, *s["RHO"].shape))
    assert rel_close(s["jcov"], s.grid.lower_grid(s["jcon"]))
    assert rel_close(s["jsq"], s.grid.dot(s["jcon"], s["jcov"]))


def test_divb_prims_zero_field(small_state):
    """A zero field must have exactly zero divergence."""
    s = small_state
    s.cache["B"] = np.zeros_like(s["B"])
    db = s["divB_prims"]
    assert np.max(np.abs(db[1:-1, 1:-1, 1:-1])) == 0.0


def test_jet_psi_bounds(small_state):
    s = small_state
    psi = s["jet_psi"]
    assert np.all((psi >= 0.0) & (psi <= 1.0))
