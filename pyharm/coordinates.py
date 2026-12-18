__license__ = """
 File: coordinates.py
 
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

import numpy as np
# Need extra broadcasting currently, or this would be scipy.linalg
import numpy.linalg as la
import scipy.optimize as opt

__doc__ = \
"""This file defines a bunch of handy functions for working in or translating between
several coordinate systems.
The intent is that any function can take an array of any shape, so long as the semantic index
is *first*, e.g. an array X size [4,N1,N2,N3] of locations on a grid.
"""

default_met_params = {'a': 0.9375, 'hslope': 0.3, 'r_out': 50.0, 'n1tot': 192,
                      'poly_xt': 0.82, 'poly_alpha': 14.0, 'mks_smooth': 0.5,
                      'r_br': 1.e6, 'npow': 1., 'cpow': 4.}

legacy_small_th = True

class CoordinateSystem(object):
    """ Interface for representing coordinate systems.  Each system implements these functions.
    Each system is designed to return at least:

     * r,th,phi in spherical Kerr-Schild coordinates (or just spherical coordinates in the case of Minkowski)
     * A transformation matrix, dxdX, for tensors from one system to the other
     * The forms and determinant of the metric, gcov, gcon, & gdet

    Everything this class can return is derived from a metric and transformation matrix,
    so most new coordinate systems just define those two things.
    """

    def native_startx(cls, met_params):
        """Where the native coordinates X (e.g. 'startx1') should start,
        given a set of metric parameters (e.g. grid size & 'r_out').
        Most HARM systems in KS use this to place exactly 5 zones inside the EH.
        """
        raise NotImplementedError

    def native_stopx(cls, met_params):
        """Where the native coordinates X should stop given a set of metric parameters.
        """
        raise NotImplementedError

    def ks_coord(self, x, fourv=False):
        """Return Spherical Kerr-Schild or sph-Minkowski coordinates corresponding to a point X in native coordinates.
        Individual coordinates below.
        """
        if fourv:
            return np.array([np.zeros_like(self.r(x)), self.r(x), self.th(x), self.phi(x)])
        else:
           return np.array([self.r(x), self.th(x), self.phi(x)])

    def cart_coord(self, x, fourv=False):
        """Return cartesified-sph-Kerr-Schild or Minkowski coordinates corresponding to a point X in native coordinates.
        Individual coordinates below.
        """
        if fourv:
            return np.array([np.zeros_like(self.cart_x(x)), self.cart_x(x), self.cart_y(x), self.cart_z(x)])
        else:
            return np.array([self.cart_x(x), self.cart_y(x), self.cart_z(x)])

    def get_bl(self):
        """Return a Boyer-Lindquist coordinate system with the same black hole spin.
        """
        return BL({'a': self.a})

    # Coordinates are of course system specific
    def r(self, x):
        raise NotImplementedError

    def th(self, x):
        raise NotImplementedError

    def phi(self, x):
        raise NotImplementedError

    def cart_x(self, x):
        raise NotImplementedError

    def cart_y(self, x):
        raise NotImplementedError

    def cart_z(self, x):
        raise NotImplementedError

    def correct_small_th(self, theta):
        r""""Corrections" to the theta coordinate to avoid returning exactly 0 or :math:`\pi`"""
        if isinstance(theta, np.ndarray):
            # Perform statically to save lines (/time?)
            # TODO can do with np.clip...
            theta[np.where(np.logical_and(np.abs(theta) < self.small_th, theta >= 0))] = self.small_th
            theta[np.where(np.logical_and(np.abs(theta) < self.small_th, theta < 0))] = -self.small_th

            theta[np.where(np.logical_and(np.abs(np.pi - theta) < self.small_th, theta >= np.pi))] = np.pi + self.small_th
            theta[np.where(np.logical_and(np.abs(np.pi - theta) < self.small_th, theta < np.pi))] = np.pi - self.small_th
        else:
            if np.abs(theta) < self.small_th:
                if theta >= 0:
                    theta = self.small_th
                if theta < 0:
                    theta = -self.small_th

            if np.abs(np.pi - theta) < self.small_th:
                if theta >= np.pi:
                    theta = np.pi + self.small_th
                if theta < np.pi:
                    theta = np.pi - self.small_th
        return theta

    def gcov_ks(self, x):
        """Covariant metric in Kerr-Schild coordinates at some native location 4-vector X"""
        gcov_ks = np.zeros([4, 4, *(x.shape[1:])])
        r, th, _ = self.ks_coord(x)
        if 'small_th' not in self.__dict__:
            self.small_th = 1e-20
        th = self.correct_small_th(th)

        # TODO Un-C this.
        cth = np.cos(th)
        sth = np.sin(th)

        s2 = sth ** 2
        rho2 = r ** 2 + self.a ** 2 * cth ** 2

        gcov_ks[0, 0] = -1 + 2 * r / rho2
        gcov_ks[0, 1] = 2 * r / rho2
        gcov_ks[0, 3] = -2 * self.a * r * s2 / rho2

        gcov_ks[1, 0] = gcov_ks[0, 1]
        gcov_ks[1, 1] = 1. + 2. * r / rho2
        gcov_ks[1, 3] = -self.a * s2 * (1. + 2. * r / rho2)

        gcov_ks[2, 2] = rho2

        gcov_ks[3, 0] = gcov_ks[0, 3]
        gcov_ks[3, 1] = gcov_ks[1, 3]
        gcov_ks[3, 3] = s2 * (rho2 + self.a ** 2 * s2 * (1. + 2. * r / rho2))

        return gcov_ks

    def delta(self, x):
        r = self.r(x)
        return r**2 - 2.0*r + self.a**2

    def sigma(self, x):
        return self.r(x)**2 + self.a**2 * np.cos(self.th(x))**2

    def aa(self, x):
        return (self.r(x)**2 + self.a**2)**2 - self.a**2 * self.delta(x)*np.sin(self.th(x))**2

    def gcon_ks(self, x):
        """Contravariant metric in Kerr-Schild coordinates at some native location 4-vector X.
        Inverted numerically, maybe not the most accurate.
        """
        return self.gcon_from_gcov(self.gcov_ks(x))

    def gcov_bl(self, x):
        return self.get_bl().gcov(self.ks_coord(x, True))
    
    def gcon_bl(self, x):
        return self.gcon_from_gcov(self.gcov_bl(x))

    def gcov(self, x):
        """Covariant metric in native coordinates at some native location 4-vector X"""
        gcov_ks = self.gcov_ks(x)
        dxdX = self.dxdX(x)
        return np.einsum("ab...,ac...,bd...->cd...", gcov_ks, dxdX, dxdX)

    def gcon(self, x):
        """Return contravariant form of the metric.
        As with all coordinate functions, the matrix/vector indices are *first*.
        """
        return self.gcon_from_gcov(self.gcov(x))

    def gcon_from_gcov(self, gcov):
        """Return contravariant form of the metric, given the covariant form.
        As with all coordinate functions, the matrix/vector indices are *first*.
        """
        return np.einsum("...ij->ij...", la.inv(np.einsum("ij...->...ij", gcov)))

    def gdet(self, X):
        r"""Return the negative root determinant of the metric :math:`\sqrt{-g}`."""
        return self.gdet_from_gcov(self.gcov(X))

    def gdet_from_gcov(self, gcov):
        r"""Return the negative root determinant of the metric :math:`\sqrt{-g}`, given the covariant form."""
        return np.sqrt(-la.det(np.einsum("ij...->...ij", gcov)))

    def lapse(self, X):
        return 1./np.sqrt(-self.gcon(X)[0,0])

    # TODO Einsum this too
    def conn(self, x, delta=1e-5):
        r"""Calculate all connection coefficients :math:`\Gamma^{i}_{j, k}`.
        Returns a 3+N dimensional array conn[i,j,k,...]
        """

        conn = np.zeros([4, 4, 4, *(x.shape[1:])])
        tmp = np.zeros_like(conn)

        for mu in range(4):
            xh = np.copy(x)
            xl = np.copy(x)
            xh[mu] += delta
            xl[mu] -= delta
            gh = self.gcov(xh)
            gl = self.gcov(xl)

            # Use the conn array to store metric derivatives (will be replaced)
            conn[:, :, mu] = (gh - gl) / (xh[mu] - xl[mu])

        # Rearrange to find \Gamma_{lam nu mu}
        for lam in range(4):
            for nu in range(4):
                for mu in range(4):
                    tmp[lam, nu, mu] = 0.5 * (conn[nu, lam, mu] + conn[mu, lam, nu] - conn[mu, nu, lam])

        # Raise index to get \Gamma ^ lam_{nu mu}
        gcon = self.gcon(x)
        for lam in range(4):
            for nu in range(4):
                for mu in range(4):
                    conn[lam, nu, mu] = 0
                    for kap in range(4):
                        conn[lam, nu, mu] += gcon[lam, kap] * tmp[kap, nu, mu]
        return conn

    # Transformation matrices are the other system-specific piece
    def dxdX(self, x):
        """(Abstract method) Return transformation matrix from native to base
        system for contravariant vectors.

        Implement them so that the base system, ``dx`` is the first index and
        is contravariant, and the native system ``dX`` is the second index
        and is covariant. Thus with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        raise NotImplementedError
    
    def dxdX_cart(self, x):
        """(Abstract method) Return transformation matrix from cartesian to base
        system for contravariant vectors.

        Implement them so that the base system, ``dx`` is the first index and
        is contravariant, and the cartesian system ``dX`` is the second index
        and is covariant. Thus with ``mu`` a base index and ``alpha`` a cartesian
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        raise NotImplementedError
    
    def dxdX_bl(self, x):
        """Return transformation matrix from BL to base system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a BL
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        return self.get_bl().dxdX(self.ks_coord(x, True))

    # Just take an inverse over first (!) 2 indices.
    def dXdx(self, x):
        """Return inv. transformation from base to native system
        for contravariant vectors.

        The index order is flipped with respect to dxdX.
        The convention is, with ``nu`` a base index and ``beta`` a native
        index:
        ```
        dXdx[beta, nu] = dX^beta / dx^nu
        ```
        """
        return np.einsum("...ij->ij...", la.inv(np.einsum("ij...->...ij", self.dxdX(x))))
    def dXdx_cart(self, x):
        """Return inv. transformation from base to cartesian system
        for contravariant vectors.

        The index order is flipped with respect to dxdX_cart.
        The convention is, with ``nu`` a base index and ``beta`` a cartesian
        index:
        ```
        dXdx[beta, nu] = dX^beta / dx^nu
        ```
        """
        return np.einsum("...ij->ij...", la.inv(np.einsum("ij...->...ij", self.dxdX_cart(x))))
    def dXdx_bl(self, x):
        """Return inv. transformation from base to BL system
        for contravariant vectors.

        The index order is flipped with respect to dxdX_bl.
        The convention is, with ``nu`` a base index and ``beta`` a cartesian
        index:
        ```
        dXdx[beta, nu] = dX^beta / dx^nu
        ```
        """
        return np.einsum("...ij->ij...", la.inv(np.einsum("ij...->...ij", self.dxdX_bl(x))))

class Minkowski(CoordinateSystem):
    @classmethod
    def native_startx(cls, met_params):
        # Allow 2 parameter conventions:
        # 1. XNmin/max: simulation convention, resolution-independent
        # 2. startxN/dxN: file convention, uses only parameters present in HARM format
        if 'x1min' in met_params:
            return np.array([0, met_params['x1min'], met_params['x2min'], met_params['x3min']])
        else:
            return np.array([0, met_params['startx1'], met_params['startx2'], met_params['startx3']])

    @classmethod
    def native_stopx(cls, met_params):
        if 'x1max' in met_params:
            return np.array([0, met_params['x1max'], met_params['x2max'], met_params['x3max']])
        else:
            return np.array([0,
                             met_params['startx1'] + (met_params['n1']*met_params['dx1']),
                             met_params['startx2'] + (met_params['n2']*met_params['dx2']),
                             met_params['startx3'] + (met_params['n3']*met_params['dx3'])]
                            )

    # TODO these only make sense for non-negative x
    @classmethod
    def r(cls, x):
        return x[1]**2 + x[2]**2 + x[3]**2

    @classmethod
    def th(cls, x):
        return np.atan2(np.sqrt(x[1] ** 2 + x[2] ** 2), x[3])

    @classmethod
    def phi(cls, x):
        return np.atan2(x[2], x[1])

    @classmethod
    def cart_x(cls, x, log_r=False):
        return x[1]

    @classmethod
    def cart_y(cls, x, log_r=False):
        return x[2]

    @classmethod
    def cart_z(cls, x, log_r=False):
        return x[3]

    @classmethod
    def dxdX(cls, x):
        """Return transformation matrix from native (Cartesian Minkowski)
        to base (also Cartesian Minkowki) system for contravariant vectors.

        This is an identity map.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        for i in range(4):
            dxdX[i, i] = 1
        return dxdX

    @classmethod
    def gcov(cls, x):
        gcov = np.zeros([4, 4, *(x.shape[1:])])
        for mu in range(4):
            gcov[mu, mu] = [-1, 1, 1, 1][mu]
        return gcov

    @classmethod
    def gcon(cls, x):
        return Minkowski.gcov(x)

    @classmethod
    def gcon_from_gcov(cls, gcov):
        return gcov

    @classmethod
    def gdet(cls, x):
        return np.ones([*x.shape[1:]])

    @classmethod
    def gdet_from_gcov(cls, gcov):
        return np.ones([*gcov.shape[2:]])

    @classmethod
    def lapse(cls, x):
        # TODO return 1 preserving shape
        return 1./np.sqrt(-cls.gcon(x)[0,0])

    @classmethod
    def conn_func(cls, x, delta=1e-5):
        return np.zeros([4, 4, 4, *(x.shape[1:])])

class KS(CoordinateSystem):
    def __init__(self, met_params={'a': 0.9375}):
        self.a = met_params['a']

        # For avoiding coordinate singularity
        # We can usually leave this default
        if 'small_theta' in met_params:
            self.small_th = met_params['small_theta']
        else:
            self.small_th = 1.e-20

        # Set radii
        self.r_eh = 1. + np.sqrt(1. - self.a ** 2)
        z1 = 1. + (1. - self.a**2)**(1/3) * ((1. + self.a)**(1/3) + (1. - self.a)**(1. / 3.))
        z2 = np.sqrt(3. * self.a**2 + z1**2)
        self.r_isco = 3. + z2 - (np.sqrt((3. - z1) * (3. + z1 + 2. * z2))) * np.sign(self.a)

    def native_startx(self, met_params):
        # TODO take direct 'startx' from met params?
        if 'startx1' in met_params and 'startx2' in met_params and 'startx3' in met_params:
            startx = np.array([0, met_params['startx1'], met_params['startx2'], met_params['startx3']])
        elif 'r_in' in met_params:
            # Set startx1 from r_in
            startx = np.array([0, met_params['r_in'], 0, 0])
        elif 'n1tot' in met_params and 'r_out' in met_params:
            # Else via a guess, which we propagate back to the originating parameter file
            met_params['r_in'] = ((met_params['n1tot'] * self.r_eh / 5.5 - met_params['r_out']) /
                                    (-1. + met_params['n1tot'] / 5.5))
            startx = np.array([0, met_params['r_in'], 0, 0])
        elif 'n1' in met_params and 'r_out' in met_params:
            # Or a more questionable guess
            met_params['r_in'] = ((met_params['n1'] * self.r_eh / 5.5 - met_params['r_out']) /
                                    (-1. + met_params['n1'] / 5.5))
            startx = np.array([0, met_params['r_in'], 0, 0])
        else:
            print("The only parameters provided to native_startx were: ", met_params)
            raise ValueError("Cannot find or guess startx!")
        return startx

    def native_stopx(self, met_params):
        if 'r_out' in met_params:
            return np.array([0, met_params['r_out'], np.pi, 2*np.pi])
        elif ('startx1' in met_params and 'dx1' in met_params and 'n1' in met_params and
               'startx2' in met_params and 'dx2' in met_params and 'n2' in met_params and
               'startx3' in met_params and 'dx3' in met_params and 'n3' in met_params):
            return np.array([0, met_params['startx1'] + met_params['n1']*met_params['dx1'],
                            met_params['startx2'] + met_params['n2']*met_params['dx2'],
                            met_params['startx3'] + met_params['n3']*met_params['dx3']])
        else:
            raise ValueError("Cannot find or guess stopx!")

    def r(self, x):
        return x[1]

    def th(self, x):
        return self.correct_small_th(x[2])

    def phi(self, x):
        return x[3]

    def bl_coord(self, x):
        return self.r(x), self.th(x), self.phi(x)

    def cart_x(self, x, log_r=False):
        r = np.log(self.r(x)) if log_r else self.r(x)
        return r*np.sin(self.th(x))*np.cos(self.phi(x))

    def cart_y(self, x, log_r=False):
        r = np.log(self.r(x)) if log_r else self.r(x)
        return r*np.sin(self.th(x))*np.sin(self.phi(x))

    def cart_z(self, x, log_r=False):
        r = np.log(self.r(x)) if log_r else self.r(x)
        return r*np.cos(self.th(x))

    def dxdX(self, x):
        """Return transformation matrix from native (spherical-KS)
        to base (also sph-KS) system for contravariant vectors.

        This is an identity map.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        dxdX[0, 0] = 1
        dxdX[1, 1] = 1
        dxdX[2, 2] = 1
        dxdX[3, 3] = 1
        return dxdX

    def dxdX_cart(self, x):
        """Return transformation matrix from Cartesified-sph-KS
        to base (sph-KS) system for contravariant vectors.

        This is not a transformation to Cartesian Kerr Schild (CKS), but
        a basic projection of ``r,theta,phi -> x,y,z`` as if they were usual
        spherical coordinates.

        The convention is, with ``mu`` a base index and ``alpha`` a cartesian
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        r, th, phi = self.bl_coord(x)
        dxdX[0, 0] = 1
        dxdX[1, 1] = np.sin(th)*np.cos(phi)
        dxdX[1, 2] = r*np.cos(th)*np.cos(phi)
        dxdX[1, 3] = -r*np.sin(th)*np.sin(phi)
        dxdX[2, 1] = np.sin(th)*np.sin(phi)
        dxdX[2, 2] = r*np.cos(th)*np.sin(phi)
        dxdX[2, 3] = r*np.sin(th)*np.cos(phi)
        dxdX[3, 1] = np.cos(th)
        dxdX[3, 2] = -r*np.sin(th)
        dxdX[3, 3] = 0
        return dxdX

class EKS(KS):
    def __init__(self, met_params=default_met_params):
        super(EKS, self).__init__(met_params)

    def native_startx(self, met_params):
        # TODO take direct 'startx' from met params?
        if 'startx1' in met_params and 'startx2' in met_params and 'startx3' in met_params:
            startx = np.array([0, met_params['startx1'], met_params['startx2'], met_params['startx3']])
        elif 'r_in' in met_params:
            # Set startx1 from r_in
            startx = np.array([0, np.log(met_params['r_in']), 0, 0])
        elif 'n1tot' in met_params and 'r_out' in met_params:
            # Else via a guess, which we propagate back to the originating parameter file
            met_params['r_in'] = np.exp((met_params['n1tot'] * np.log(self.r_eh) / 5.5 - np.log(met_params['r_out'])) /
                                    (-1. + met_params['n1tot'] / 5.5))
            startx = np.array([0, np.log(met_params['r_in']), 0, 0])
        elif 'n1' in met_params and 'r_out' in met_params:
            # Or a more questionable guess
            met_params['r_in'] = np.exp((met_params['n1'] * np.log(self.r_eh) / 5.5 - np.log(met_params['r_out'])) /
                                    (-1. + met_params['n1'] / 5.5))
            startx = np.array([0, np.log(met_params['r_in']), 0, 0])
        else:
            print("The only parameters provided to native_startx were: ", met_params)
            raise ValueError("Cannot find or guess startx!")
        return startx

    def native_stopx(self, met_params):
        if 'r_out' in met_params:
            return np.array([0, np.log(met_params['r_out']), np.pi, 2*np.pi])
        elif ('startx1' in met_params and 'dx1' in met_params and 'n1' in met_params and
               'startx2' in met_params and 'dx2' in met_params and 'n2' in met_params and
               'startx3' in met_params and 'dx3' in met_params and 'n3' in met_params):
            return np.array([0, met_params['startx1'] + met_params['n1']*met_params['dx1'],
                            met_params['startx2'] + met_params['n2']*met_params['dx2'],
                            met_params['startx3'] + met_params['n3']*met_params['dx3']])
        else:
            raise ValueError("Cannot find or guess stopx!")


    def r(self, x):
        return np.exp(x[1])

    def dxdX(self, x):
        """Return transformation matrix from native (EKS)
        to base (sph-KS) system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        dxdX[0, 0] = 1
        dxdX[1, 1] = np.exp(x[1])
        dxdX[2, 2] = 1
        dxdX[3, 3] = 1
        return dxdX

class SEKS(KS):
    def __init__(self, met_params=default_met_params):
        self.xe1br = met_params['r_br']
        self.xn1br = np.log(self.xe1br)
        self.npow2 = met_params['npow']
        self.cpow2 = met_params['cpow']
        super(SEKS, self).__init__(met_params)

    def native_startx(self, met_params):
        # TODO take direct 'startx' from met params?
        if 'startx1' in met_params and 'startx2' in met_params and 'startx3' in met_params:
            startx = np.array([0, met_params['startx1'], met_params['startx2'], met_params['startx3']])
        elif 'r_in' in met_params:
            # Set startx1 from r_in
            startx = np.array([0, np.log(met_params['r_in']), 0, 0])
        else:
            print("The only parameters provided to native_startx were: ", met_params)
            raise ValueError("Cannot find or guess startx!")
        return startx

    def native_stopx(self, met_params):
        if 'r_out' in met_params:
            return np.array([0, np.log(met_params['r_out']), np.pi, 2*np.pi])
        elif ('startx1' in met_params and 'dx1' in met_params and 'n1' in met_params and
               'startx2' in met_params and 'dx2' in met_params and 'n2' in met_params and
               'startx3' in met_params and 'dx3' in met_params and 'n3' in met_params):
            return np.array([0, met_params['startx1'] + met_params['n1']*met_params['dx1'],
                            met_params['startx2'] + met_params['n2']*met_params['dx2'],
                            met_params['startx3'] + met_params['n3']*met_params['dx3']])
        else:
            raise ValueError("Cannot find or guess stopx!")


    def r(self, x):
        super_dist = np.where(x[1] > self.xn1br, x[1] - self.xn1br, 0.0)
        return np.exp(x[1] + self.cpow2 * np.power(super_dist, self.npow2))

    def dxdX(self, x):
        """Return transformation matrix from native (SEKS)
        to base (sph-KS) system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        super_dist = np.where(x[1] > self.xn1br, x[1] - self.xn1br, 0.0)
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        dxdX[0, 0] = 1
        dxdX[1, 1] = np.exp(x[1] + self.cpow2 * np.power(super_dist, self.npow2)) \
                            * (1 + self.cpow2 * self.npow2 * np.power(super_dist, self.npow2-1))
        dxdX[2, 2] = 1
        dxdX[3, 3] = 1
        return dxdX

class MKS(KS):
    def __init__(self, met_params=default_met_params):
        self.hslope = met_params['hslope']
        super(MKS, self).__init__(met_params)

    def native_startx(self, met_params):
        # TODO take direct 'startx' from met params?
        if 'startx1' in met_params and 'startx2' in met_params and 'startx3' in met_params:
            startx = np.array([0, met_params['startx1'], met_params['startx2'], met_params['startx3']])
        elif 'r_in' in met_params:
            # Set startx1 from r_in
            startx = np.array([0, np.log(met_params['r_in']), 0, 0])
        elif 'n1tot' in met_params and 'r_out' in met_params:
            # Else via a guess, which we propagate back to the originating parameter file
            met_params['r_in'] = np.exp((met_params['n1tot'] * np.log(self.r_eh) / 5.5 - np.log(met_params['r_out'])) /
                                        (-1. + met_params['n1tot'] / 5.5))
            startx = np.array([0, np.log(met_params['r_in']), 0, 0])
        elif 'n1' in met_params and 'r_out' in met_params:
            # Or a more questionable guess
            met_params['r_in'] = np.exp((met_params['n1'] * np.log(self.r_eh) / 5.5 - np.log(met_params['r_out'])) /
                                        (-1. + met_params['n1'] / 5.5))
            startx = np.array([0, np.log(met_params['r_in']), 0, 0])
        else:
            print("The only parameters provided to native_startx were: ", met_params)
            raise ValueError("Cannot find or guess startx!")
        return startx

    def native_stopx(self, met_params):
        if 'r_out' in met_params:
            return np.array([0, np.log(met_params['r_out']), 1, 2*np.pi])
        elif ('startx1' in met_params and 'dx1' in met_params and 'n1' in met_params and
               'startx2' in met_params and 'dx2' in met_params and 'n2' in met_params and
               'startx3' in met_params and 'dx3' in met_params and 'n3' in met_params):
            return np.array([0, met_params['startx1'] + met_params['n1']*met_params['dx1'],
                            met_params['startx2'] + met_params['n2']*met_params['dx2'],
                            met_params['startx3'] + met_params['n3']*met_params['dx3']])
        else:
            raise ValueError("Cannot find or guess stopx!")


    def r(self, x):
        return np.exp(x[1])

    def th(self, x):
        return self.correct_small_th(np.pi*x[2] + ((1. - self.hslope)/2.)*np.sin(2.*np.pi*x[2]))
        #return np.pi*x[2] + ((1. - self.hslope)/2.)*np.sin(2.*np.pi*x[2])

    def dxdX(self, x):
        """Return transformation matrix from native (MKS)
        to base (sph-KS) system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        dxdX[0, 0] = 1
        dxdX[1, 1] = np.exp(x[1])

        dxdX[2, 2] = np.pi - (self.hslope - 1.) * np.pi * np.cos(2. * np.pi * x[2])
        dxdX[3, 3] = 1
        return dxdX


class CMKS(MKS):
    def __init__(self, met_params=default_met_params):
        self.poly_xt = met_params['poly_xt']
        self.poly_alpha = met_params['poly_alpha']
        self.poly_norm = 0.5 * np.pi * 1. / (1. + 1. / (self.poly_alpha + 1.) *
                                             1. / np.power(self.poly_xt, self.poly_alpha))
        super(CMKS, self).__init__(met_params)

    def th(self, x):
        y = 2 * x[2] - 1.
        th_j = self.poly_norm * y * (
                    1. + np.power(y / self.poly_xt, self.poly_alpha) / (self.poly_alpha + 1.)) + 0.5 * np.pi
        if legacy_small_th:
            return self.correct_small_th(th_j)
        else:
            return th_j

    # TODO TODO dxdX


class FMKS(MKS):
    """Funky Modified Kerr-Schild coordinates.
    """
    def __init__(self, met_params=default_met_params):
        super(FMKS, self).__init__(met_params)
        self.poly_xt = met_params['poly_xt']
        self.poly_alpha = met_params['poly_alpha']
        self.mks_smooth = met_params['mks_smooth']
        self.startx1 = self.native_startx(met_params)[1]
        self.poly_norm = 0.5 * np.pi * 1. / (1. + 1. / (self.poly_alpha + 1.) *
                                             1. / np.power(self.poly_xt, self.poly_alpha))

    def th_g(self, x):
        return np.pi * x[2] + ((1. - self.hslope) / 2.) * np.sin(2. * np.pi * x[2])
    def dth_g_dX2(self, x):
        return np.pi + np.pi * ((1. - self.hslope)) * np.cos(2. * np.pi * x[2])
    
    def th_j(self, x):
        y = 2 * x[2] - 1.
        return self.poly_norm * y * (
                    1. + np.power(y / self.poly_xt, self.poly_alpha) / (self.poly_alpha + 1.)) + 0.5 * np.pi
    def dth_j_dX2(self, x):
        y = 2 * x[2] - 1.
        dydx2 = 2
        return self.poly_norm * dydx2 * (1. + np.power(y / self.poly_xt, self.poly_alpha))

    def th(self, x):
        return self.correct_small_th(
            self.th_g(x) + np.exp(self.mks_smooth * (self.startx1 - x[1])) * (self.th_j(x) - self.th_g(x))
        )
    def dthdX1(self, x):
        return -self.mks_smooth * np.exp(self.mks_smooth * (self.startx1 - x[1])) * (self.th_j(x) - self.th_g(x))
    def dthdX2(self, x):
        return self.dth_g_dX2(x) + np.exp(self.mks_smooth * (self.startx1 - x[1])) * (self.dth_j_dX2(x) - self.dth_g_dX2(x))

    def dthdX1_old(self, x):
        return -(
            np.exp(self.mks_smooth * (self.startx1 - x[1]))
            * self.mks_smooth
            * ( np.pi / 2.
                - np.pi * x[2]
                + self.poly_norm * (2. * x[2] - 1.) * (
                    1 + (
                       np.power((-1. + 2 *x[2])/self.poly_xt, self.poly_alpha))
                       / (1 + self.poly_alpha)
                )
                -1./2. * (1. - self.hslope) * np.sin(2. * np.pi * x[2])
            )
        )

    def dthdX2_old(self, x):
        return np.pi + (1. - self.hslope) * np.pi * np.cos(2. * np.pi * x[2]) \
                + np.exp(self.mks_smooth * (self.startx1 - x[1])) \
                * (-np.pi + 2. * self.poly_norm * (1. + np.power((2. * x[2] - 1.) / self.poly_xt, self.poly_alpha)
                                                / (self.poly_alpha + 1.))
                                                + (2. * self.poly_alpha * self.poly_norm * (2. * x[2] - 1.)
                                                * np.power((2. * x[2] - 1.) / self.poly_xt, self.poly_alpha - 1.))
                                                / ((1. + self.poly_alpha) * self.poly_xt)
                                            - (1. - self.hslope) * np.pi * np.cos(2. * np.pi * x[2]))

    def dxdX(self, x):
        """Return transformation matrix from native (FMKS)
        to base (sph-KS) system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        dxdX[0, 0] = 1
        dxdX[1, 1] = np.exp(x[1])
        dxdX[2, 1] = self.dthdX1(x)
        dxdX[2, 2] = self.dthdX2(x)
        dxdX[3, 3] = 1
        return dxdX

    def of_ks(self, r, th, phi):
        x1 = np.log(r)
        x3 = phi
        x2 = opt.newton(lambda x2: self.th([0, x1, x2, x3]) - th, 0.5)
        return [0, x1, x2, x3]

    def of_bl(self, r, th, phi):
        pass


# TODO Make this inherit from KS
class BHAC_MKS(CoordinateSystem):
    # Don't set a default, be careful as we only ever translate existing data with this coordinate system
    def __init__(self, met_params):
        self.a = met_params['a']
        self.hslope = met_params['hslope']

        # For avoiding coordinate singularity
        # We can usually leave this default
        if 'small_theta' in met_params:
            self.small_th = met_params['small_theta']
        else:
            self.small_th = 1.e-20

        # Set radius of horizon
        self.r_eh = 1. + np.sqrt(1. - self.a ** 2)

    def native_startx(self, met_params):
        if 'r_in' in met_params:
            # Set startx1 from r_in
            return np.array([0, np.log(met_params['r_in']), 0, 0])
        else:
            # Else automatically
            return np.array([0,
                             ((met_params['n1tot'] * np.log(self.r_eh) / 5.5 - np.log(met_params['r_out'])) /
                              (1. + met_params['n1tot'] / 5.5)),
                             0, 0])

    def native_stopx(self, met_params):
        return np.array([0, np.log(met_params['r_out']), np.pi, 2*np.pi])

    def r(self, x):
        return np.exp(x[1])

    def th(self, x):
        # BHAC MKS uses 0<X2<pi
        if legacy_small_th:
            return self.correct_small_th(x[2] + 2*self.hslope/(np.pi**2)*x[2]*(np.pi - 2*x[2])*(np.pi-x[2]))
        else:
            return x[2] + 2*self.hslope/(np.pi**2)*x[2]*(np.pi - 2*x[2])*(np.pi-x[2])

    def phi(self, x):
        return x[3]

    def cart_x(self, x):
        return self.r(x)*np.sin(self.th(x))*np.cos(self.phi(x))

    def cart_y(self, x):
        return self.r(x)*np.sin(self.th(x))*np.sin(self.phi(x))

    def cart_z(self, x):
        return self.r(x)*np.cos(self.th(x))

    def dxdX(self, x):
        """Return transformation matrix from native (BHAC MKS)
        to base (sph-KS) system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        dxdX[0, 0] = 1
        dxdX[1, 1] = np.exp(x[1])
        dxdX[2, 2] = 1 - 2*self.hslope + 12 * self.hslope * ((x[2] / np.pi)**2 - x[2]/np.pi)
        dxdX[3, 3] = 1
        return dxdX

class BL(CoordinateSystem):
    def __init__(self, met_params={'a': 0.9375}):
        self.a = met_params['a']

    def r(self, x):
        return x[1]

    def th(self, x):
        return x[2]

    def phi(self, x):
        return x[3]

    def bl_coord(self, x):
        return self.r(x), self.th(x), self.phi(x)

    def cart_x(self, x):
        return self.r(x)*np.sin(self.th(x))*np.cos(self.phi(x))

    def cart_y(self, x):
        return self.r(x)*np.sin(self.th(x))*np.sin(self.phi(x))

    def cart_z(self, x):
        return self.r(x)*np.cos(self.th(x))

    def gcov(self, x):
        gcov = np.zeros([4, 4, *(x.shape[1:])])
        r, th, _ = self.bl_coord(x)
        sth = np.abs(np.sin(th))
        s2 = sth * sth
        cth = np.cos(th)
        a2 = self.a**2
        r2 = r**2
        DD = 1. - 2. / r + a2 / r2
        mu = 1. + a2 * cth**2 / r2

        gcov[0, 0] = -(1. - 2. / (r * mu))
        gcov[0, 3] = -2. * self.a * s2 / (r * mu)
        gcov[3, 0] = gcov[0, 3]
        gcov[1, 1] = mu / DD
        gcov[2, 2] = r2 * mu
        gcov[3, 3] = r2 * sth * sth * (1. + a2 / r2 + 2. * a2 * s2 / (r2 * r * mu))

        return gcov

    def dxdX(self, x):
        """Return transformation matrix from native (BL)
        to base (sph-KS) system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        r, _, _ = self.bl_coord(x)

        dxdX[0, 0] = 1
        dxdX[0, 1] = 2. * r / (r**2 - 2.*r + self.a**2)
        dxdX[1, 1] = 1
        dxdX[2, 2] = 1
        dxdX[3, 1] = self.a / (r**2 - 2.*r + self.a**2)
        dxdX[3, 3] = 1
        return dxdX

class MKS3(CoordinateSystem):
    # Don't set a default, be careful as we only ever translate existing data with this coordinate system
    def __init__(self, met_params):
        self.a = met_params['bhspin']
        self.h0 = met_params['mksh0']
        self.r0 = met_params['mksr0']
        if 'mksmy1' in met_params:
            self.my1 = met_params['mksmy1']
            self.my2 = met_params['mksmy2']
            self.mp0 = met_params['mksmp0']
            self.mks2 = False
        else:
            self.my1 = 0
            self.my2 = 0
            self.mp0 = 0
            self.mks2 = True

        # For avoiding coordinate singularity
        # We can usually leave this default
        if 'small_theta' in met_params:
            self.small_th = met_params['small_theta']
        else:
            self.small_th = 1.e-20

        # Set radius of horizon
        self.r_eh = 1. + np.sqrt(1. - self.a ** 2)

    def native_startx(self, met_params):
        rin = 0
        if 'r_in' in met_params:
            # Set startx1 from r_in
            rin = met_params['r_in']
        else:
            # Else automatically
            rin = np.exp((met_params['n1tot'] * np.log(self.r_eh - self.r0) / 5.5 - np.log(met_params['r_out'] - self.r0)) /
                              (1. + met_params['n1tot'] / 5.5))
        return np.array([0, np.log(rin - self.r0), 0, 0])

    def native_stopx(self, met_params):
        return np.array([0, np.log(met_params['r_out'] - self.r0), np.pi, 2*np.pi])

    def r(self, x):
        return np.exp(x[1]) + self.r0

    def th(self, x):
        R0, H0 = self.r0, self.h0
        MY1, MY2, MP0 = self.my1, self.my2, self.mp0
        th = 0.5 * (np.pi * (1. + 1. / np.tan((H0 * np.pi) / 2.) *
                                np.tan(H0 * np.pi * (-0.5 + (MY1 + (2.**MP0 * (-MY1 + MY2)) / (np.exp(x[1]) + R0)**MP0)
                                    * (1. - 2. * x[2]) + x[2]))))
        if legacy_small_th:
            return self.correct_small_th(th)
        else:
            return th

    def phi(self, x):
        return x[3]

    def cart_x(self, x):
        return self.r(x)*np.sin(self.th(x))*np.cos(self.phi(x))

    def cart_y(self, x):
        return self.r(x)*np.sin(self.th(x))*np.sin(self.phi(x))

    def cart_z(self, x):
        return self.r(x)*np.cos(self.th(x))

    def dxdX(self, x):
        """Return transformation matrix from native (MKS3)
        to base (sph-KS) system for contravariant vectors.

        The convention is, with ``mu`` a base index and ``alpha`` a native
        index:
        ```
        dxdX[mu, alpha] = dx^mu / dX^alpha
        ```
        """
        dxdX = np.zeros([4, 4, *x.shape[1:]])
        R0, H0 = self.r0, self.h0
        MY1, MY2, MP0 = self.my1, self.my2, self.mp0
    
        dxdX[1, 1] = 1./(x[1] - R0)
        dxdX[2, 1] = -((np.power(2, 1 + MP0) * np.power(x[1], -1 + MP0) * MP0 * (MY1 - MY2) * np.arctan(((-2 * x[2] + np.pi) * np.tan((H0 * np.pi) / 2.)) / np.pi)) /
                       (H0 * np.power(np.power(x[1], MP0) * (1 - 2 * MY1) + np.power(2, 1 + MP0) * (MY1 - MY2), 2) * np.pi))
        dxdX[2, 2] = ( (-2 * np.power(x[1], MP0) * np.tan((H0 * np.pi) / 2.)) /
                       (H0 * (np.power(x[1], MP0) * (-1 + 2 * MY1) +
                              np.power(2, 1 + MP0) * (-MY1 + MY2)) * np.pi**2 * (1 + (np.power(-2 * x[2] + np.pi, 2) * np.power(np.tan((H0 * np.pi) / 2.), 2)) /
                                                                                                             np.pi**2)))
        dxdX[3, 3] = 1.
        return dxdX
