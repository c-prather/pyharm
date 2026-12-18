__license__ = """
 File: test_geometry.py
 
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
 CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

__doc__ = """\
Test our geometry functions make sense.  Example numbers taken from Illinois docs wiki:
https://github.com/AFD-Illinois/docs/wiki/fmks-and-you
"""
import numpy as np
import pytest

from pyharm.grid import Grid

from common import compare

# Parameters for FMKS from a particular simulation,
# MAD a+0.9375 384x192x192 iharm3D eht_v1 run
@pytest.fixture(scope="module")
def fmks_params():
    return {
        'base': 'spherical_ks', 'transform': 'fmks', 'a': 0.9375,
        'r_in': 1.2175642950007606, 'r_out': 1000.0,
        'hslope': 0.3, 'mks_smooth': 0.5, 'poly_xt': 0.82, 'poly_alpha': 14.0,
        'n1': 384, 'n2': 192, 'n3': 192,
        'gam': 13./9
    }

# provide a grid:
@pytest.fixture(scope="module")
def G(fmks_params):
    return Grid(fmks_params)

@pytest.fixture(scope="module")
def X_idx():
    return (11,12,13)

@pytest.fixture(scope="module")
def X_idx_geom():
    return (11,12,0)

# and also a certain point:
@pytest.fixture(scope="module")
def X(G, X_idx):
    return G.coord(*X_idx)

@pytest.fixture(scope="module")
def expected_bl_gcov():
    """BL gcov calculated in Mathematica with expected r and th"""
    return np.array([
        [0.11428415044965035,   0,                  0,                  -0.502735895736864],
        [0,                     22.714402910337597, 0,                  0                 ],
        [0,                     0,                  2.671833507451782,  0                 ],
        [-0.502735895736864,    0,                  0,                  1.7162047343581923]
    ])

@pytest.fixture(scope="module")
def expected_bl_gcon():
    """BL gcon calculated in Mathematica with expected r and th"""
    return np.array([
        [-30.317149336341,  0,                      0,                      -8.88094463478655 ],
        [0,                 0.044024930082792846,   0,                      0                 ],
        [0,                 0,                      0.37427481810187113,    0                 ],
        [-8.88094463478655, 0,                      0,                      -2.018855668321315]
    ])

def test_fmks_poly_norm(G):
    # Derived FMKS metric parameter poly_norm
    assert compare(G.coords.poly_norm, 0.7578173169894967)

def test_fmks_r_theta_phi_conversion(G, X, X_idx, X_idx_geom):
    rhp = np.squeeze(G.coords.ks_coord(X))
    expected_rhp = np.array([1.488590864996909, 0.7666458987406977, 0.4417864669110646])
    assert compare(rhp, expected_rhp)
    # Also test the __getitem__ versions we would call through to from a FluidState
    # Note 'r' and 'th' are length-1 in the last index to save memory & are intended to be broadcast
    rhp = np.array((G['r'][*X_idx_geom], G['th'][*X_idx_geom], G['phi'][*X_idx]))
    assert compare(rhp, expected_rhp)

def test_fmks_gcov(G, X, X_idx_geom):
    # Metric values:
    gcov_computed = np.squeeze(G.coords.gcov(X))
    gcov_example = np.array([[ 0.11428415,  1.65871321,  0.        , -0.5027359 ],
                            [ 1.65871321,  4.8045105 , -2.82071735, -1.41998137],
                            [ 0.        , -2.82071735, 66.60209297,  0.        ],
                            [-0.5027359 , -1.41998137,  0.        ,  1.71620473]])
    assert compare(gcov_computed, gcov_example)
    gcov_computed = G['gcov'][:, :, *X_idx_geom]
    assert compare(gcov_computed, gcov_example)

def test_fmks_gcon(G, X, X_idx_geom):
    gcon_computed = np.squeeze(G.coords.gcon(X))
    gcon_example = np.array([[-2.11428415e+00,  7.48549636e-01,  3.17024113e-02, 0             ],
                            [ 7.48549636e-01,  1.98677175e-02,  8.41433249e-04,  2.35714628e-01],
                            [ 3.17024113e-02,  8.41433249e-04,  1.50501794e-02,  9.98293464e-03],
                            [ 0             ,  2.35714628e-01,  9.98293464e-03,  7.77710464e-01]])
    assert compare(gcon_computed, gcon_example)
    gcon_computed = G['gcon'][:, :, *X_idx_geom]
    assert compare(gcon_computed, gcon_example)

def test_fmks_gcov_bl(G, X, X_idx_geom, expected_bl_gcov):
    # Metric values:
    gcov_computed = np.squeeze(G.coords.gcov_bl(X))
    assert compare(gcov_computed, expected_bl_gcov)
    gcov_computed = G['gcov_bl'][:, :, *X_idx_geom]
    assert compare(gcov_computed, expected_bl_gcov)

def test_fmks_gcon_bl(G, X, X_idx_geom, expected_bl_gcon):
    gcon_computed = np.squeeze(G.coords.gcon_bl(X))
    assert compare(gcon_computed, expected_bl_gcon)
    gcon_computed = G['gcon_bl'][:, :, *X_idx_geom]
    assert compare(gcon_computed, expected_bl_gcon)

def test_fmks_dXdx_inversion(G, X):
    # dXdx . dxdX = Identiy checks:
    # these enforce the assumption that the index corresponding to
    # the base and other system (native, cartesian, or bl) trades
    # places.
    assert compare(
        np.squeeze(G.coords.dXdx(X)) @ np.squeeze(G.coords.dxdX(X)),
        np.identity(4),
        near_zero=1e-14,
    )
    assert compare(
        np.squeeze(G.coords.dxdX(X)) @ np.squeeze(G.coords.dXdx(X)),
        np.identity(4),
        near_zero=1e-14,
    )

def test_fmks_dXdx_cart_inversion(G, X):
    assert compare(
        np.squeeze(G.coords.dXdx_cart(X)) @ np.squeeze(G.coords.dxdX_cart(X)),
        np.identity(4),
        near_zero=1e-14,
    )
    assert compare(
        np.squeeze(G.coords.dxdX_cart(X)) @ np.squeeze(G.coords.dXdx_cart(X)),
        np.identity(4),
        near_zero=1e-14,
    )

def test_fmks_dXdx_bl_inversion(G, X):
    assert compare(
        np.squeeze(G.coords.dXdx_bl(X)) @ np.squeeze(G.coords.dxdX_bl(X)),
        np.identity(4),
        near_zero=1e-14,
    )
    assert compare(
        np.squeeze(G.coords.dxdX_bl(X)) @ np.squeeze(G.coords.dXdx_bl(X)),
        np.identity(4),
        near_zero=1e-14,
    )

# Some round-trip tests with some 4-array, we don't care
# what it is here, and we can use it as a contra- or covariant vector.
# We also want a small grid.
@pytest.fixture(scope="module")
def sg(fmks_params):
    from copy import copy
    p = copy(fmks_params)
    p["n1"] = 2
    p["n2"] = 2
    p["n3"] = 2
    return Grid(p)

@pytest.fixture(scope="module")
def arbv(sg):
    return np.random.default_rng().random(sg.shapes.grid_vector)

# Here's a general graph for these loops:
#       (cart or bl)      base (aka ks)       native
# con:         1      ---        2       ---     3
#              |                 |               |
# cov:         4      ---        5       ---     6

def test_fmks_raise_lower(sg, arbv):
    # 3 -> 6 -> 3
    assert compare(sg.raise_grid(sg.lower_grid(arbv)), arbv)
    # 6 -> 3 -> 6
    assert compare(sg.lower_grid(sg.raise_grid(arbv)), arbv)
def test_fmks_raise_lower_base(sg, arbv):
    # 2 -> 5 -> 2
    assert compare(sg.raise_grid_base(sg.lower_grid_base(arbv)), arbv)
    # 5 -> 2 -> 5
    assert compare(sg.lower_grid_base(sg.raise_grid_base(arbv)), arbv)

def test_fmks_raise_lower_bl(sg, arbv):
    # 1 -> 4 -> 1
    assert compare(sg.raise_grid_bl(sg.lower_grid_bl(arbv)), arbv)
    # 4 -> 1 -> 4
    assert compare(sg.lower_grid_bl(sg.raise_grid_bl(arbv)), arbv)

def test_fmks_dXdx_con_transforms(sg, arbv):
    # 3 -> 2 -> 3
    assert compare(sg.ks_to_native_con(sg.native_to_ks_con(arbv)), arbv)
    # 1 -> 2 -> 1
    assert compare(sg.ks_to_cart_con(sg.cart_to_ks_con(arbv)), arbv)
    assert compare(sg.ks_to_bl_con(sg.bl_to_ks_con(arbv)), arbv)

def test_fmks_dXdx_cov_transforms(sg, arbv):
    # 6 -> 5 -> 6
    assert compare(sg.ks_to_native_cov(sg.native_to_ks_cov(arbv)), arbv)
    # 4 -> 5 -> 4
    assert compare(sg.ks_to_cart_cov(sg.cart_to_ks_cov(arbv)), arbv)
    assert compare(sg.ks_to_bl_cov(sg.bl_to_ks_cov(arbv)), arbv)

def test_fmks_dXdx_and_raise_lower(sg, arbv):
    # Seems like it would follow from all the other tests,
    # but this is what can detect implementation
    # breaks in dXdx contractions.

    # 3 -> 2 -> 5 compared to 3 -> 6 -> 5
    assert compare(sg.lower_grid_base(sg.native_to_ks_con(arbv)), sg.native_to_ks_cov(sg.lower_grid(arbv)))
    # 6 -> 5 -> 2 compared to 6 -> 3 -> 2
    assert compare(sg.raise_grid_base(sg.native_to_ks_cov(arbv)), sg.native_to_ks_con(sg.raise_grid(arbv)))

def test_fmks_dXdx_bl_and_raise_lower(sg, arbv):
    # 1 -> 2 -> 5 compared to 1 -> 4 -> 5
    assert compare(sg.lower_grid_base(sg.bl_to_ks_con(arbv)), sg.bl_to_ks_cov(sg.lower_grid_bl(arbv)))
    # 4 -> 5 -> 2 compared to 4 -> 1 -> 2
    assert compare(sg.raise_grid_base(sg.bl_to_ks_cov(arbv)), sg.bl_to_ks_con(sg.raise_grid_bl(arbv)))


def test_fmks_dthdX(G):
    assert compare(
        G.coords.dthdX2_old(G.coord_all()),
        G.coords.dthdX2(G.coord_all())
    )
    assert compare(
        G.coords.dthdX1_old(G.coord_all()),
        G.coords.dthdX1(G.coord_all())
    )

# TODO gcon_ks before vs after

# TODO compute_all like for fluid state, test no errors thrown
