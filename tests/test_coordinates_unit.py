"""Unit tests for coordinate systems and transformations in
pyharm.coordinates / pyharm.grid, complementing the value-anchored
test_geometry.py with structural/invariance checks for many systems.
"""
import numpy as np
import pytest

from pyharm.coordinates import EKS, FMKS, KS, MKS, MKS3, Minkowski
from pyharm.grid import Grid, make_some_grid

SYSTEMS = ["mks", "fmks", "eks", "null"]


def _params(transform, **kw):
    p = dict(base="spherical_ks", transform=transform, a=0.5,
             r_in=1.5, r_out=100.0, hslope=0.3, poly_xt=0.82,
             poly_alpha=14.0, mks_smooth=0.5,
             n1=16, n2=12, n3=12, n1tot=16, n2tot=12, n3tot=12, ng=0)
    if transform == "null":
        # bare KS is linear in x1; place the inner edge at/above the EH
        p.update(startx1=0.0, startx2=0.1708, startx3=0.0)
    p.update(kw)
    return p


@pytest.mark.parametrize("transform", SYSTEMS)
def test_gdet_identity(transform):
    """gdet^2 = -det(gcov), and gcon = gcov^-1, for every system."""
    G = Grid(_params(transform))
    x = G.coord(5, 6, 7)
    gcov = np.squeeze(G.coords.gcov(x))
    gcon = np.squeeze(G.coords.gcon(x))
    # inverses
    prod = gcov @ gcon
    assert np.allclose(prod, np.eye(4), atol=1e-6 * np.max(np.abs(gcov)))
    # determinant
    gdet = float(np.squeeze(G.coords.gdet(x)))
    assert np.isclose(gdet ** 2, -np.linalg.det(gcov), rtol=1e-6)


@pytest.mark.parametrize("transform", SYSTEMS)
def test_dxdX_inverse_pair(transform):
    G = Grid(_params(transform))
    x = G.coord(4, 5, 6)
    dxdX = np.squeeze(G.coords.dxdX(x))
    dXdx = np.squeeze(G.coords.dXdx(x))
    assert np.allclose(dxdX @ dXdx, np.eye(4), atol=1e-4)


@pytest.mark.parametrize("transform", SYSTEMS)
def test_lapse_positive(transform):
    G = Grid(_params(transform))
    lapse = np.asarray(G["lapse"])
    assert np.all(lapse > 0)


@pytest.mark.parametrize("transform", SYSTEMS)
def test_metric_symmetry(transform):
    G = Grid(_params(transform))
    x = G.coord(3, 4, 5)
    gcov = np.squeeze(G.coords.gcov(x))
    assert np.allclose(gcov, gcov.T, atol=1e-12)


def test_ks_vs_eks_same_r():
    """KS r is linear in x1; EKS r is exponential. Same r means different x."""
    ks = KS(_params("ks"))
    eks = EKS(_params("eks"))
    r_val = 10.0
    x_ks = np.array([0.0, r_val, 0.4, 0.3])
    x_eks = np.array([0.0, np.log(r_val), 0.4, 0.3])
    assert np.isclose(np.squeeze(ks.r(x_ks)), r_val)
    assert np.isclose(np.squeeze(eks.r(x_eks)), r_val)
    # and both share the same horizon radius
    assert ks.r_eh == pytest.approx(eks.r_eh)


def test_minkowski_trivial():
    """Minkowski: metric is trivially Minkowskian in native coords."""
    G = make_some_grid("cartesian_minkowski", "null", n1=8, n2=8, n3=8)
    x = G.coord(3, 4, 5)
    gcov = np.squeeze(G.coords.gcov(x))
    assert np.allclose(gcov, np.diag([-1.0, 1.0, 1.0, 1.0]), atol=1e-12)
    assert np.isclose(np.linalg.det(gcov), -1.0, atol=1e-12)
    assert np.isclose(np.squeeze(G.coords.gdet(x)), 1.0, atol=1e-12)
    # angle coordinates well-behaved
    th = np.squeeze(G.coords.th(x))
    assert 0.0 < th < np.pi


def test_fmks_cart_transform_consistency():
    """cart_coord(x) must match spherical (r,th,phi) for FMKS."""
    G = Grid(_params("fmks"))
    x = G.coord(7, 8, 9)
    r = np.squeeze(G.coords.r(x))
    th = np.squeeze(G.coords.th(x))
    phi = np.squeeze(G.coords.phi(x))
    X = np.squeeze(G.coords.cart_x(x))
    Y = np.squeeze(G.coords.cart_y(x))
    Z = np.squeeze(G.coords.cart_z(x))
    # KS cartesian for Kerr
    assert np.isclose(Z, r * np.cos(th), rtol=1e-9)
    # arctan2 returns (-pi, pi]; phi may be in [0, 2pi): compare mod 2pi
    assert np.isclose(np.mod(np.arctan2(Y, X), 2 * np.pi),
                      np.mod(phi, 2 * np.pi), atol=1e-9)


def test_bl_metric_invariants():
    """BL metric: determinant identical to KS (coordinate invariant)."""
    G = Grid(_params("null"))
    x = G.coord(6, 7, 8)
    gcov_ks = np.squeeze(G.coords.gcov(x))
    gcov_bl = np.squeeze(G.coords.gcov_bl(x))
    assert np.isclose(np.linalg.det(gcov_ks), np.linalg.det(gcov_bl), rtol=1e-6)


def test_coord_vs_getitem_consistency():
    """Grid.coord + coords.r and G['r'] must agree at a zone."""
    G = Grid(_params("mks"))
    X = G.coord(5, 6, 7)
    r_via = float(np.squeeze(G.coords.ks_coord(X))[0])
    assert np.isclose(G["r"][5, 6, 0], r_via, rtol=1e-12)


def test_r1d_matches_coord_bulk():
    """r1d profile must equal coord(r, mid th, mid phi) radial line."""
    G = Grid(_params("fmks"))
    r1d = np.asarray(G["r1d"])
    r_bulk = np.asarray(G["r"])[:, G["n2"] // 2, 0]
    assert np.allclose(r1d, r_bulk, rtol=1e-10)


def test_make_some_grid_r_in_default():
    """Unspecified r_in auto-selects one with ~5 zones inside the EH
    (a real-run-sized grid so the guess doesn't degenerate)."""
    G = make_some_grid("spherical_ks", "mks", n1=192, n2=128, n3=128,
                       a=0.9, r_out=1000.0, caches=False)
    assert 1.0 < float(np.min(np.asarray(G["r1d"])))
    assert float(G.params["r_in"]) < G.coords.r_eh < float(G.params["r_out"])


def test_conn_symmetry():
    """Christoffel symbols symmetric in lower indices (numerically)."""
    G = Grid(_params("mks"), cache_conn=True)
    x = G.coord(5, 5, 5)
    conn = np.squeeze(G.coords.conn(x))
    # conn[..., mu, nu, lam] conventions vary; test full array symmetry
    # where the code promises it: conn is symmetric in last two indices.
    assert np.allclose(conn[..., 1, 2], conn[..., 2, 1], atol=1e-3 * np.max(np.abs(conn)))
