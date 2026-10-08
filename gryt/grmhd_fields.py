
__doc__ = \
"""Functions for calculating various quantities in terms of the primitive variables and geometry.
"""

import numpy as np
from numpy import array
from scipy.interpolate import splrep, splev
from scipy.interpolate import RegularGridInterpolator as rgi

import yt
from yt.fields.api import register_field_plugin
from yt.fields.derived_field import ValidateDataField

# Defines the "gr" metric fields (lapse, gdet, gcon_ij, gcov_ij) that the
# 4-vector fields below depend on, and registers itself as a field plugin.
from gryt.geometry_fields import setup_gr_fields


def _lorentz_gamma(data):
    """Lorentz factor of the fluid w.r.t. the normal observer, from the
    covariant metric and spatial components of u (matches pyharm.lorentz_calc)"""
    ftype = getattr(data.ds, "_gryt_grmhd_ftype", "gas")
    gcov = lambda i, j: data["gr", "gcov_%d%d" % (i, j)]
    U = lambda i: data[ftype, "uvec_%d" % i]
    return np.sqrt(1.
                   + gcov(1, 1) * U(1) ** 2
                   + gcov(2, 2) * U(2) ** 2
                   + gcov(3, 3) * U(3) ** 2
                   + 2. * (gcov(1, 2) * U(1) * U(2)
                           + gcov(1, 3) * U(1) * U(3)
                           + gcov(2, 3) * U(2) * U(3)))


@register_field_plugin
def setup_grmhd_fields(registry, ftype="gas", slice_info=None):
    # NB yt's plugin loader always passes ftype="gas", so the vector fields
    # land in the "gas" type alongside the KHARMA primitive aliases.
    registry.ds._gryt_grmhd_ftype = ftype

    # 4-vectors: yt only knows 3-vectors, so ucon/bcon/... register one scalar
    # component per index (0 = t, matching pyharm's ucon[0..3]).
    #
    # ucon is the contravariant fluid 4-velocity, from the KHARMA primitives
    # (spatial u^i = "uvec") and the metric, exactly as pyharm.variables:
    #   u^0 = Gamma / alpha
    #   u^i = u^i - Gamma * alpha * g^{0i}
    # ucov is then ucon lowered with the covariant metric, again as pyharm's
    # grid.lower_grid, and is what bcon is built from.
    def _ucon(data, i):
        if i == 0:
            return _lorentz_gamma(data) / data["gr", "lapse"]
        return (data[ftype, "uvec_%d" % i]
                - _lorentz_gamma(data) * data["gr", "lapse"]
                * data["gr", "gcon_0%d" % i])

    def _ucov(data, i):
        return sum(data["gr", "gcov_%d%d" % (i, k)] * _ucon(data, k)
                   for k in range(4))

    # bcon is the contravariant magnetic field 4-vector.  KHARMA's face-centered
    # primitives B^i ("prims.B") are the magnetic field measured in the fluid
    # frame up to the usual factor, and pyharm's bcon_calc inverts the definition
    # b^mu u_mu = 0 to give:
    #   b^0 = B^i u_i          (spatial B contracted with *covariant* u)
    #   b^i = (B^i + b^0 u^i) / u^0
    # We return zeros where no B is present, as pyharm does for B-less dumps.
    def _bcon(data, i):
        if ("parthenon", "prims.B_0") not in data.ds.field_list:
            zero = np.zeros_like(data[ftype, "uvec_1"])
            B = (zero, zero, zero)
        else:
            B = (data[ftype, "B_1"], data[ftype, "B_2"], data[ftype, "B_3"])
        b0 = (B[0] * _ucov(data, 1)
              + B[1] * _ucov(data, 2)
              + B[2] * _ucov(data, 3))
        if i == 0:
            return b0
        return (B[i - 1] + b0 * _ucon(data, i)) / _ucon(data, 0)

    def _bcov(data, i):
        return sum(data["gr", "gcov_%d%d" % (i, k)] * _bcon(data, k)
                   for k in range(4))

    def _make_component(func, i):
        def _component(field, data):
            return func(data, i)
        return _component

    for vec, func in [("ucon", _ucon), ("ucov", _ucov),
                      ("bcon", _bcon), ("bcov", _bcov)]:
        for i in range(4):
            registry.add_field(
                name=(ftype, "%s_%d" % (vec, i)),
                function=_make_component(func, i),
                sampling_type="local",
                units="",
            )

    def _jcov(field, data):
        # Placeholder, as in the original: full jcov lowering is TODO once
        # jcon's full 4-vector convention is settled.
        return data["gr", "gcov_00"]

    def _jsq(field, data):
        return (
            data["parthenon", "jcon_1"]**2
            + data["parthenon", "jcon_2"]**2
            + data["parthenon", "jcon_3"]**2
        )

    # NB use registry.add_field, not the global yt.add_field: local fields
    # registered globally get attached to *every* dataset and yt re-raises
    # their missing dependencies during field detection.  A data-field
    # validator lets yt mark the field unavailable instead.
    registry.add_field(
        name=(ftype, "jsq"),
        function=_jsq,
        sampling_type="local",
        units="",
        validators=[ValidateDataField([('parthenon', 'jcon_1'),
                                       ('parthenon', 'jcon_2'),
                                       ('parthenon', 'jcon_3')])],
    )

# Define a dict of names, coupled with the functions required to obtain their variables.
# That way, we only need to specify lists and final operations in eht_analysis,
# AND don't need to cart all these things around in memory
fns_dict = {# 4-vectors
            'ucon': lambda dump: ucon_calc(dump),
            'ucov': lambda dump: dump.grid.lower_grid(dump['ucon']),
            'bcon': lambda dump: bcon_calc(dump),
            'bcov': lambda dump: dump.grid.lower_grid(dump['bcon']),
            # Versions in base coordinates
            # these use the reverse of dxdX/dXdx as they transform *back*
            'ucon_base': lambda dump: np.einsum("i...,ij...->j...", dump["ucon"], dump['dxdX']),
            'ucov_base': lambda dump: np.einsum("i...,ij...->j...", dump["ucov"], dump['dXdx']),
            'bcon_base': lambda dump: np.einsum("i...,ij...->j...", dump["bcon"], dump['dxdX']),
            'bcov_base': lambda dump: np.einsum("i...,ij...->j...", dump["bcov"], dump['dXdx']),
            # Versions in Cartesian
            'ucon_cart': lambda dump: np.einsum("i...,ij...->j...", dump["ucon_base"], dump['dXdx_cart']),
            'ucov_cart': lambda dump: np.einsum("i...,ij...->j...", dump["ucov_base"], dump['dxdX_cart']),
            'bcon_cart': lambda dump: np.einsum("i...,ij...->j...", dump["bcon_base"], dump['dXdx_cart']),
            'bcov_cart': lambda dump: np.einsum("i...,ij...->j...", dump["bcov_base"], dump['dxdX_cart']),
            # Versions in BL
            'ucon_bl': lambda dump: np.einsum("ij...,j...->i...", dump['dxdX_bl'], dump['ucon_base']),
            'ucov_bl': lambda dump: np.einsum("ij...,j...->i...", dump['dXdx_bl'], dump['ucov_base']),
            'bcon_bl': lambda dump: np.einsum("ij...,j...->i...", dump['dxdX_bl'], dump['bcon_base']),
            'bcov_bl': lambda dump: np.einsum("ij...,j...->i...", dump['dXdx_bl'], dump['bcov_base']),
            # Renaming
            'u': lambda dump: dump['UU'],
            'p': lambda dump: dump['Pg'],
            'T': lambda dump: dump['Theta'],
            # Fluid parameters: B, pressure, temperature
            'bsq': lambda dump: dump.grid.dot(dump['bcov'], dump['bcon']),
            'b': lambda dump: np.sqrt(dump['bsq']),
            'Pg': lambda dump: (dump['gam'] - 1.) * dump['UU'],
            'Pb': lambda dump: dump['bsq'] / 2,
            'Ptot': lambda dump: dump['Pg'] + dump['Pb'],
            'beta': lambda dump: dump['Pg'] / dump['Pb'],
            'sigma': lambda dump: dump['bsq'] / dump['RHO'],
            'Theta': lambda dump: (dump['gam'] - 1) * dump['UU'] / dump['RHO'],
            # entropy
            'K': lambda dump: (dump['gam']-1.) * dump['UU'] * pow(dump['RHO'], -dump['gam']),
            'h': lambda dump: enthalpy(dump),
            # Speeds
            'Gamma': lambda dump: lorentz_calc(dump),
            'cs': lambda dump: np.sqrt(dump['gam'] * dump['Pg'] / (dump['RHO'] + dump['gam'] * dump['UU'])),
            'vA': lambda dump: alfven_speed(dump),
            'Omega': lambda dump: dump["u^phi"] / dump["u^t"] ,
            # TODO magnetosonic, EMHD speed, effective timestep
            # Fluxes in radial direction: Mass, Energy, Angular Momentum
            'FM': lambda dump: dump['RHO'] * dump['ucon'][1],
            'FE': lambda dump: -T_mixed(dump, 1, 0),
            'FE_EM': lambda dump: -TEM_mixed(dump, 1, 0),
            'FE_Fl': lambda dump: -TFl_mixed(dump, 1, 0),
            'FE_PAKE': lambda dump: -TPAKE_mixed(dump, 1, 0),
            'FE_EN': lambda dump: -TEN_mixed(dump, 1, 0),
            'FE_norho': lambda dump: -T_mixed(dump, 1, 0) - dump['rho']*dump['ucon'][1],
            'FL': lambda dump: T_mixed(dump, 1, 3),
            'FL_EM': lambda dump: TEM_mixed(dump, 1, 3),
            'FL_Fl': lambda dump: TFl_mixed(dump, 1, 3),
            # Energy current
            'JE0': lambda dump: -T_mixed(dump, 0, 0),
            'JE1': lambda dump: -T_mixed(dump, 1, 0),
            'JE2': lambda dump: -T_mixed(dump, 2, 0),
            'JE3Fl': lambda dump: -TFl_mixed(dump, 3, 0),
            # Bernoulli parameter
            'Be_b': lambda dump: bernoulli(dump, with_B=True),
            'Be_nob': lambda dump: bernoulli(dump, with_B=False),
            'betagamma': lambda dump: np.sqrt((dump['FE'] / dump['FM'])**2 - 1),
            # Luminosity proxy (Porth et al '19)
            'lumproxy': lambda dump: lum_proxy(dump),
            # Jet area measure
            'jet_psi': lambda dump: jet_psi(dump),
            # Current
            'jcov': lambda dump: dump.grid.lower_grid(dump['jcon']),
            'jsq': lambda dump: dump.grid.dot(dump['jcon'], dump['jcov']),
            'Jsq': lambda dump: dump.grid.dot(dump['jcon'], dump['jcov']) + dump.grid.dot(dump['jcon'], dump['ucov'])**2,
            'Jsq_corr': lambda dump: dump.grid.dot(dump['jcon'], dump['ucov'])**2,
            # Diagnostics
            'lam_MRI': lambda dump: lam_MRI(dump),
            'lam_MRI_old': lambda dump: lam_MRI_old(dump),
            'lam_MRI_transform': lambda dump: lam_MRI_transform(dump),
            'divB_prims': lambda dump: divB(dump.grid, dump['B']),
            'divB_cons': lambda dump: divB_cons(dump.grid, dump['cons.B']),
            'divB_cons_rel': lambda dump: divB_cons(dump.grid, dump['cons.B']) / dump['b'] / dump["gdet"] * dump["dx1"],
            # Electrons: largely need units
            'Thetap': lambda dump: (dump['gam_p'] - 1) * dump['UU'] / dump['RHO'],
            'Thetae': lambda dump: (dump['gam_e'] - 1) * dump['UU'] / dump['RHO'],
            'Thetae_rhigh': lambda dump: thetae_rhigh(dump),
            # TODO: electron temps from file, maybe as parsed?
            'jI': lambda dump: jnu(dump),
            # Extended MHD variables
            'dP0': lambda dump: braginskii_dP(dump)
            }

## Physics functions ##

def lorentz_calc(dump):
    """Find relativistic gamma-factor w.r.t. normal observer"""
    if 'ucon' in dump.cache:
        return dump['ucon'][0] * dump['lapse']
    else:
        return np.sqrt(1 + (dump['gcov'][1, 1] * dump['U1'] ** 2 +
                            dump['gcov'][2, 2] * dump['U2'] ** 2 +
                            dump['gcov'][3, 3] * dump['U3'] ** 2) + \
                            2. * (dump['gcov'][1, 2] * dump['U1'] * dump['U2'] +
                                  dump['gcov'][1, 3] * dump['U1'] * dump['U3'] +
                                  dump['gcov'][2, 3] * dump['U2'] * dump['U3']))

def ucon_calc(dump):
    """Find contravariant fluid four-velocity"""
    ucon = np.zeros((4, *dump['U1'].shape))
    ucon[0] = dump['Gamma'] / dump['lapse']
    for mu in range(1, 4):
        ucon[mu] = dump['uvec'][mu-1] - dump['Gamma'] * dump['lapse'] * dump['gcon'][0, mu]

    return ucon


def bcon_calc(dump):
    """Calculate magnetic field four-vector"""
    # Return zeros if B is not present
    try:
        B = dump["B"]
    except (IOError, OSError):
        B = np.zeros(np.shape(dump["ucov"][1:]))
    bcon = np.zeros_like(dump['ucon'])
    bcon[0] = B[0] * dump['ucov'][1] + \
              B[1] * dump['ucov'][2] + \
              B[2] * dump['ucov'][3]
    for mu in range(1, 4):
        bcon[mu] = (B[mu-1] + bcon[0] * dump['ucon'][mu]) \
                        / dump['ucon'][0]

    return bcon

# These are separated because raising/lowering is slow
def T_con(dump, i, j):
    gam = dump['gam']
    return ((dump['RHO'] + gam * dump['UU'] + dump['bsq']) * dump['ucon'][i] * dump['ucon'][j] +
            ((gam - 1) * dump['UU'] + dump['bsq'] / 2) * dump['gcon'][i, j] - dump['bcon'][i] *
            dump['bcon'][j])


def T_cov(dump, i, j):
    gam = dump['gam']
    return ((dump['RHO'] + gam * dump['UU'] + dump['bsq']) * dump['ucov'][i] * dump['ucov'][j] +
            ((gam - 1) * dump['UU'] + dump['bsq'] / 2) * dump['gcov'][i, j] - dump['bcov'][i] *
            dump['bcov'][j])


def T_mixed(dump, i, j):
    gam = dump['gam']
    if i != j:
        return ((dump['RHO'] + gam * dump['UU'] + dump['bsq']) * dump['ucon'][i] * dump['ucov'][j] +
                - dump['bcon'][i] * dump['bcov'][j])
    else:
        return ((dump['RHO'] + gam * dump['UU'] + dump['bsq']) * dump['ucon'][i] * dump['ucov'][j] +
                (gam - 1) * dump['UU'] + dump['bsq'] / 2 - dump['bcon'][i] * dump['bcov'][j])


# "Sub-tensors" representing components of the energy, only used as mixed so far.
def TEM_mixed(dump, i, j):
    if i != j:
        return dump['bsq'] * dump['ucon'][i] * dump['ucov'][j] - \
               dump['bcon'][i] * dump['bcov'][j]
    else:
        return dump['bsq'] * dump['ucon'][i] * dump['ucov'][j] + dump['bsq'] / 2 - \
               dump['bcon'][i] * dump['bcov'][j]

def TPAKE_mixed(dump, i, j):
    if j != 0:
        return dump['RHO'] * dump['ucov'][j] * dump['ucon'][i]
    else:
        return dump['RHO'] * (dump['ucov'][j] + 1) * dump['ucon'][i]

def TEN_mixed(dump, i, j):
    gam = dump['gam']
    if i != j:
        # (u + p) u^i u_j + p delta(i,j)
        return (gam * dump['UU']) * dump['ucon'][i] * dump['ucov'][j]
    else:
        return (gam * dump['UU']) * dump['ucon'][i] * dump['ucov'][j] + (gam - 1) * dump['UU']

def TFl_mixed(dump, i, j):
    gam = dump['gam']
    if i != j:
        return (dump['RHO'] + gam * dump['UU']) * dump['ucon'][i] * dump['ucov'][j]
    else:
        return (dump['RHO'] + gam * dump['UU']) * dump['ucon'][i] * dump['ucov'][j] + (gam - 1) * dump['UU']


def F_con(dump, i, j):
    """Return the i,j component of contravariant Maxwell tensor"""

    Fconij = np.zeros_like(dump['RHO']) # TODO(BSP)
    if i != j:
        for mu in range(4):
            for nu in range(4):
                Fconij += (- _antisym(i, j, mu, nu) / dump['gdet']) * dump['ucov'][mu] * dump['bcov'][nu]

    return Fconij


def F_cov(dump, i, j):
    """Return the i,j component of covariant Maxwell tensor"""
    Fcovij = np.zeros_like(dump['RHO'])
    for mu in range(4):
        for nu in range(4):
            Fcovij += F_con(dump, mu, nu) * dump['gcov'][mu, i] * dump['gcov'][nu, j]

    return Fcovij

# F_mixed?

def bernoulli(dump, with_B=False):
    if with_B:
        #return -(T_mixed(dump, 0, 0) / dump['FM']) - 1
        return np.sqrt( (-T_mixed(dump, 1, 0) / (dump['rho']*dump['u^1']))**2 - 1)
    else:
        return -(1 + dump['gam'] * dump['UU'] / dump['RHO']) * dump['ucov'][0] - 1

def lam_MRI_old(dump):
    return (2*np.pi)/(dump['u^3']/dump['u^0']) * dump['b^th']/np.sqrt(dump['rho'] + dump['u'] + dump['p'] + dump['bsq'])

def alfven_speed(dump):
    return dump['b']/np.sqrt(dump["bsq"] + dump['rho'] + dump["gam"] * dump["UU"])

def lam_MRI(dump):
    return dump['vA'] / (dump['u^3']/dump['u^0'])

def lam_MRI_transform(dump):
    # From Porth et al (2019) & referenced Takahashi 
    return 2 * np.pi / (np.sqrt(dump['rho']*dump['h'] + dump['bsq']) * (dump['u^3']/dump['u^0'])) * \
            dump['b^th'] * np.sqrt(dump['r']**2 + dump['a']**2 * np.cos(dump['th'])**2)

def enthalpy(dump):
    return 1 + dump['Pg'] + dump['u']

def entropy(dump): # added by Hyerin (02/14/23)
    return dump['p']/np.power(dump['rho'],dump['gam'])

def jet_psi(dump):
    sig = dump['sigma']
    return np.where(sig >= 1, 1, np.where(sig <= 0.1, 0, sig))

def lum_proxy(dump):
    # See EHT code comparison paper
    return dump['rho'] ** 3 / dump['Pg'] ** 2 * np.exp(-0.2 * (dump['rho'] ** 2 / (dump['b'] * dump['Pg'] ** 2)) ** (1. / 3.))

def thetae_rhigh(dump, Rlow=1, Rhigh=10, beta_crit=1.0):
    units = dump.units
    betasq = dump['beta']**2 / beta_crit**2
    game = dump['gam_e']; gamp = dump['gam_p']
    trat = Rhigh * betasq/(1. + betasq) + Rlow /(1. + betasq)
    Thetae_unit = (units['MP']/units['ME']) * \
                  (game-1.) * (gamp-1.) / ( (gamp-1.) + (game-1.) * trat)
    return Thetae_unit * dump['Theta']

def jnu(dump, nu=230e9, theta=np.pi/3):
    units = dump.units
    Thetae = dump['Thetae_rhigh']
    K2 = 2 * Thetae**2 # Approximate Bessel K_2(1/Thetae)
    nuc = units['EE'] * dump['b'] / (2. * np.pi * units['ME'] * units['CL'])
    nus = (2. / 9.) * nuc * Thetae ** 2 * np.sin(theta)
    x = nu / nus
    f = (np.sqrt(x) + 2**(11/12) * x**(1/6))**2
    Ne = dump['RHO'] * units['RHO_unit'] / (units['MP'] + units['ME'])
    j = (np.sqrt(2) * np.pi * units['EE']**2 * Ne * nus / \
        (3. * units['CL'] * K2)) * f * np.exp(-x**(1/3))
    j[nu > 1.e12 * nus] = 0.
    return j / nu**2

def braginskii_dP(state, delta=1.e-5):
    """Braginskii pressure anisotropy"""

    dP0         = np.zeros_like(state['rho'])

    # Compute derivatives of 4-velocity
    x11    = state['X1'][:,0,0]
    x21    = state['X2'][0,:,0]
    x31    = state['X3'][0,0,:]
    x1p    = state['X1']
    x2p    = state['X2']
    x3p    = state['X3']
    x1hp   = x1p + delta
    x1lp   = x1p - delta
    if x1p.shape[2] > 1:
        og_points = (x11,x21,x31)
        h_points = (x1hp,x2p,x3p)
        l_points = (x1lp,x2p,x3p)
    elif x1p.shape[1] > 1:
        og_points = (x11, x21)
        h_points = (x1hp,x2p)
        l_points = (x1lp,x2p)
    else:
        og_points = (x11,)
        h_points = (x1hp,)
        l_points = (x1lp,)

    ucovt_interp = rgi(og_points, state['ucov'][0], bounds_error=False, fill_value=None)
    ucovt_h = ucovt_interp(h_points)[Ellipsis,0]
    ucovt_l = ucovt_interp(l_points)[Ellipsis,0]
    ucovr_interp = rgi(og_points, state['ucov'][1], bounds_error=False, fill_value=None)
    ucovr_h = ucovr_interp(h_points)[Ellipsis,0]
    ucovr_l = ucovr_interp(l_points)[Ellipsis,0]

    ducovDx1 = np.zeros_like(state['ucov']) # Represents d_x1(u_\mu)
    ducovDx1[0] = (ucovt_h - ucovt_l) / (2*delta)
    ducovDx1[1] = (ucovr_h - ucovr_l) / (2*delta)

    for mu in range(4):
        for nu in range(4):
            bcon_munu = (state['bcon'][mu]*state['bcon'][nu] / state['bsq'])
            if mu == 1:
                dP0 += 3 * state['eta'] * bcon_munu * ducovDx1[nu]

            for sigma in range(4):
                dP0 += (3 * state['eta'] * bcon_munu) * -state['conn'][sigma, mu, nu] * state['ucov'][sigma]

        if mu == 1:
            for sigma in range(4):
                dP0 += -state['eta'] * ducovDx1[sigma] * state['gcon'][mu, sigma]

        for sigma in range(4):
            for delta in range(4):
                dP0 += state['eta'] * state['conn'][sigma, mu, delta] * state['gcon'][mu, delta] * state['ucov'][sigma]

    return dP0

## Internal functions ##

# Completely antisymmetric 4D symbol
def _antisym(a, b, c, d):
    # Check for valid permutation
    if (a < 0 or a > 3): return 100
    if (b < 0 or b > 3): return 100
    if (c < 0 or c > 3): return 100
    if (d < 0 or d > 3): return 100

    # Entries different?
    if (a == b or a == c or a == d or
            b == c or b == d or c == d):
        return 0

    return _pp([a, b, c, d])


# Due to Norm Hardy; good for general n
def _pp(P):
    v = np.zeros_like(P)

    p = 0
    for j in range(len(P)):
        if v[j]:
            p += 1
        else:
            x = j
            while True:
                x = P[x]
                v[x] = 1
                if x == j:
                    break

    if p % 2 == 0:
        return 1
    else:
        return -1
