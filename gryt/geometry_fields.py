
__doc__ = \
"""General-relativistic geometry fields for gryt.

KHARMA/Parthenon dump files record the primitive variables but *not* the metric,
so the geometry must be reconstructed from the run's coordinate parameters.
pyharm does this in ``pyharm/coordinates.py``; this module reuses that
machinery (copied into ``gryt/coordinates.py`` so gryt works standalone) and
exposes the results as yt fields under the field type "gr", e.g.::

    ("gr", "lapse"), ("gr", "gdet"),
    ("gr", "gcon_00") ... ("gr", "gcon_33"),
    ("gr", "gcov_00") ... ("gr", "gcov_33")

which the 4-vector fields in ``gryt/grmhd_fields.py`` (ucon/ucov/bcon/bcov)
depend on.

yt does not support length-4 vector fields -- the field machinery only knows
about 3-vectors, in the newest yt as well as the pinned submodule -- so every
metric tensor is registered as separate scalar components.  Index conventions
match pyharm's (0-based, index 0 = t), i.e. ``gcon_01`` is g^{tr}.

Components are computed "local"-style: directly from the requesting data
object's own index coordinates, which keeps whole-grid arrays out of memory
and works for slices/regions just as well as for the full domain.  The
coordinate system object and the gcov/gcon inversions are cached per data
object, so requesting all components costs one metric construction.
"""

import importlib
from weakref import WeakKeyDictionary

import numpy as np

import yt
from yt.fields.api import register_field_plugin

# Prefer pyharm's own coordinate machinery (the two trees are developed
# together and this code is authoritative upstream); fall back to the copy
# vendored into this package so gryt remains usable without pyharm installed.
try:
    _coordinates = importlib.import_module("pyharm.coordinates")
except ImportError:
    from gryt import coordinates as _coordinates

Minkowski = _coordinates.Minkowski
KS = _coordinates.KS
EKS = _coordinates.EKS
SEKS = _coordinates.SEKS
MKS = _coordinates.MKS
FMKS = _coordinates.FMKS
BL = _coordinates.BL


def _to_number(entry_string):
    """Mirror pyharm.parameters.to_number: configparser hands us strings."""
    try:
        if "true" in entry_string:
            return True
        elif "false" in entry_string:
            return False
        elif "." in entry_string or "e" in entry_string:
            return float(entry_string)
        else:
            return int(entry_string)
    except ValueError:
        return entry_string


def _flatten_config(config):
    """Flatten a configparser view of the Parthenon input deck into {section: {k: v}}."""
    return {section: {k: v for k, v in config.items(section)}
            for section in config.sections()}


def make_coordinates(parameters):
    """Build a pyharm coordinate system from a yt Parthenon dataset's parameters.

    :param parameters: the ``ds.parameters`` dict of a Parthenon/KHARMA dump,
        whose ``'input'`` entry holds the parsed Parthenon input deck.

    KHARMA keeps its geometry in a ``[coordinates]`` section of the input deck
    (``base``, ``transform``, ``a``, ``hslope``, ``poly_xt``, ``poly_alpha``,
    ``mks_smooth``, ...).  FMKS additionally needs the native grid start
    ``startx1``, which we take from the ``[parthenon/mesh]`` section's
    ``x1min``.  A file with no ``[coordinates]`` section at all is treated as
    flat Cartesian (Minkowski) space.
    """
    inp = parameters.get("input", None)
    if inp is None:
        raise ValueError(
            "gryt geometry fields require the Parthenon input deck in "
            "ds.parameters['input']; found no coordinate parameters."
        )
    sections = _flatten_config(inp)
    coords = {k: _to_number(v) for k, v in sections.get("coordinates", {}).items()}
    if "transform" not in coords:
        # No coordinate system recorded: assume flat space so that plain
        # Cartesian Parthenon codes still get a (trivial) metric.
        coords = {"base": "cartesian_minkowski", "transform": "null"}

    # Work on a throwaway dict: pyharm's native_startx() *writes* its guesses
    # (r_in etc.) into whatever dict it's handed, and ds.parameters should
    # stay exactly as parsed.
    met_params = dict(coords)
    mesh = sections.get("parthenon/mesh", {})

    # pyharm's FMKS needs the start of the native grid (and other systems may
    # want full-grid zone counts); record them the way pyharm expects.
    if "n1tot" not in met_params and "nx1" in mesh:
        for i in (1, 2, 3):
            met_params.setdefault("n%dtot" % i, int(float(mesh["nx%d" % i])))
    # pyharm's coordinate systems ask for startx1 (or guess r_in) to fix the
    # native grid; only derive startxN/dxN from the mesh when the deck doesn't
    # give r_in directly, so FMKS's internal startx1 matches pyharm's.
    if "r_in" not in met_params and "startx1" not in met_params and "x1min" in mesh:
        for i in (1, 2, 3):
            met_params.setdefault("startx%d" % i, float(mesh["x%dmin" % i]))
            if "nx%d" % i in mesh and "x%dmax" % i in mesh:
                met_params.setdefault("dx%d" % i,
                                      (float(mesh["x%dmax" % i])
                                       - float(mesh["x%dmin" % i]))
                                      / float(mesh["nx%d" % i]))
    # Log-radial decks store log(r_out) as x1max; supply r_out for pyharm's
    # startx guess if it's missing (handled below, once transform is known).

    base = str(coords.get("base", "")).lower()
    transform = str(coords.get("transform", "")).lower()
    if "r_out" not in met_params and "x1max" in mesh and \
            ("mks" in transform or "eks" in transform or "exponent" in transform):
        met_params["r_out"] = float(np.exp(float(mesh["x1max"])))
    if "null" in transform and "cartesian" in base:
        system = Minkowski
    elif "fmks" in transform or "funky" in transform:
        system = FMKS(met_params)
    elif "mks" in transform or "modif" in transform:
        system = MKS(met_params)
    elif "eks" in transform or "exponent" in transform:
        system = EKS(met_params)
    elif "null" in transform and "ks" in base:
        system = KS(met_params)
    elif "null" in transform and "bl" in base:
        system = BL(met_params)
    elif "super" in transform:
        system = SEKS(met_params)
    else:
        raise NotImplementedError(
            "gryt geometry fields do not handle base/transform %r/%r yet; "
            "extend make_coordinates() -- see pyharm.grid.Grid.__init__."
            % (base, transform)
        )
    return system


_coordinates_cache = WeakKeyDictionary()


def get_coordinates(ds):
    """Build & cache one coordinate system per dataset.

    NB caches must tolerate yt's FieldDetector, which subclasses dict and so
    is neither hashable nor weak-referenceable: fall back to an attribute (or
    no caching at all) rather than keying on the object.
    """
    try:
        return _coordinates_cache[ds]
    except (KeyError, TypeError):
        system = make_coordinates(ds.parameters)
        try:
            _coordinates_cache[ds] = system
        except TypeError:
            try:
                ds._gryt_coordinates = system
            except AttributeError:
                pass
        return system


def _native_X(data):
    """Assemble the [4,N] array of native zone coordinates for a data object.

    The Parthenon frontend stores native coordinates in the index fields named
    by ``ds.coordinates.axis_order`` (e.g. ``('index','r')`` holds native x1
    for transformed coordinates), so this works for any data container:
    grids, the full domain, or arbitrary selections.
    """
    axis = data.ds.coordinates.axis_order
    c0 = np.asarray(data[("index", axis[0])].v)
    c1 = np.asarray(data[("index", axis[1])].v)
    c2 = np.asarray(data[("index", axis[2])].v)
    X = np.empty((4,) + c0.shape, dtype=np.float64)
    X[0] = 0.0
    X[1] = c0
    X[2] = c1
    X[3] = c2
    return X


# Per-data-object cache of metric arrays so requesting all 16 components costs
# one construction & one matrix inversion, not sixteen.


def _metric(data):
    """Metric arrays at the locations of *data*, cached on the container.

    As in get_coordinates(), don't key dicts on the data object: yt's
    FieldDetector is a dict subclass (unhashable).  Cache via attribute when
    allowed, otherwise recompute.
    """
    try:
        cache = data._gryt_metric_cache
    except AttributeError:
        cache = None
    if cache is None:
        cache = {}
        try:
            data._gryt_metric_cache = cache
        except (AttributeError, TypeError):
            # FieldDetector & friends: build fresh, don't cache.
            coords = get_coordinates(data.ds)
            return {"coords": coords, "gcov": coords.gcov(_native_X(data))}
    if "gcov" not in cache:
        coords = get_coordinates(data.ds)
        cache["coords"] = coords
        cache["gcov"] = coords.gcov(_native_X(data))
    return cache


def gcov_component(data, i, j):
    """g_{ij} at every cell of ``data`` (0-based, pyharm index convention)."""
    return _metric(data)["gcov"][i, j]


def gcon_component(data, i, j):
    """g^{ij} at every cell of ``data``, inverted from gcov once per object."""
    cache = _metric(data)
    if "gcon" not in cache:
        cache["gcon"] = cache["coords"].gcon_from_gcov(cache["gcov"])
    return cache["gcon"][i, j]


def gdet(data):
    """sqrt(-g) at every cell of ``data``."""
    cache = _metric(data)
    if "gdet" not in cache:
        cache["gdet"] = cache["coords"].gdet_from_gcov(cache["gcov"])
    return cache["gdet"]


def lapse(data):
    """Lapse alpha = 1/sqrt(-g^{00}) at every cell of ``data``."""
    cache = _metric(data)
    if "lapse" not in cache:
        if "gcon" not in cache:
            cache["gcon"] = cache["coords"].gcon_from_gcov(cache["gcov"])
        cache["lapse"] = 1.0 / np.sqrt(-cache["gcon"][0, 0])
    return cache["lapse"]


# (quantity, (row, col)) per component name; names keep pyharm's 0-based
# index convention, i.e. gcon_01 is g^{tr}, gcov_33 is g_{phi phi}.
_METRIC_COMPONENTS = {}
for _i in range(4):
    for _j in range(4):
        _METRIC_COMPONENTS["gcon_%d%d" % (_i, _j)] = ("gcon", (_i, _j))
        _METRIC_COMPONENTS["gcov_%d%d" % (_i, _j)] = ("gcov", (_i, _j))


def _make_metric_component_field(quantity, index):
    def _component(field, data):
        if quantity == "gcon":
            return gcon_component(data, *index)
        return gcov_component(data, *index)
    return _component


@register_field_plugin
def setup_gr_fields(registry, ftype="gr", slice_info=None):
    """Register the metric fields, always under the "gr" field type (the
    vector fields in gryt.grmhd_fields reference ("gr", ...) explicitly),
    which the GRMHD 4-vector fields need.  yt has no notion of length-4
    vector fields (checked through the newest yt, where ``vector_field`` is
    still documented as "Currently unused"), so the 4x4 metric tensors are
    registered one scalar component at a time."""

    def _lapse(field, data):
        return lapse(data)

    def _gdet(field, data):
        return gdet(data)

    registry.add_field(
        name=("gr", "lapse"),
        function=_lapse,
        sampling_type="local",
        units="",
        take_log=False,
    )
    registry.add_field(
        name=("gr", "gdet"),
        function=_gdet,
        sampling_type="local",
        units="",
        take_log=False,
    )
    for fname, (quantity, index) in _METRIC_COMPONENTS.items():
        registry.add_field(
            name=("gr", fname),
            function=_make_metric_component_field(quantity, index),
            sampling_type="local",
            units="",
            take_log=False,
        )
