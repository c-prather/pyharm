
"""Load gryt's field plugins.

Importing this package registers the ``gr`` (metric) and 4-vector field
plugins via yt's :func:`register_field_plugin`, but yt loads all field
plugins under its default fluid type ("gas") only once, when the dataset is
first touched, and its geometry handler gates queries on a derived-field
list built at that moment.  Call :func:`activate` on a Parthenon/KHARMA
dataset to (re)load gryt's plugins under their intended field type and make
plain names like ``ds.all_data()["bcon_0"]`` resolve to gryt's fields (the
``("gas", ...)`` primitive aliases from the kharma plugin still work
unchanged).
"""


def activate(ds, ftype="grmhd"):
    """Load gryt's field plugins on ``ds`` with field type ``ftype``.

    Registers geometry fields as ``("gr", "lapse")`` etc., and vector
    components as ``(ftype, "ucon_0")`` ... ``(ftype, "bcov_3")``.  Plain
    single-string lookups (``dd["ucon_0"]``) then resolve to those fields.
    """
    # yt's geometry handler refuses to generate fields whose field type isn't
    # a registered fluid type, so our types have to join ds.fluid_types.
    for new_type in (ftype, "gr"):
        if new_type not in ds.fluid_types:
            ds.fluid_types = tuple(ds.fluid_types) + (new_type,)

    # Touching ds.index forces index construction & default field detection,
    # which creates ds.field_info (with gryt's plugins loaded in the default
    # "gas" type) -- then we can re-load them under ftype.
    ds.index
    registry = ds.field_info

    # NB load_plugin() alone does NOT register fields in
    # ds.derived_field_list -- yt's geometry handler checks that list when
    # answering queries, so fields can sit in the registry yet still raise
    # YTFieldNotFound.  Mirror yt's own load_all_plugins(): load each plugin
    # (geometry first so the vector fields' dependencies are registered
    # before they're probed; kharma next so the primitive aliases exist for
    # the vector-field closures) and then re-run dependency detection.
    loaded = []
    for plugin_names in (("gr",), ("kharma",), ("grmhd",)):
        for plugin in plugin_names:
            loaded += registry.load_plugin(plugin, ftype=ftype)

    # The default (pre-activate) plugin load also created "gas"-typed copies
    # of gryt's fields; having both gas- and grmhd-typed copies makes plain
    # string lookups ambiguous.  Drop the stale gas copies (except the
    # kharma primitive aliases, which users rely on as "gas" fields) so that
    # e.g. dd["bcon_0"] resolves unambiguously to ("grmhd", "bcon_0").
    gryt_names = {name[1]
                  for name in loaded
                  if name[0] == ftype
                  and not (name[1] in _kharma_alias_names)}
    for name in list(registry.keys()):
        if name[0] == "gas" and name[1] in gryt_names:
            registry.pop(name)
            ds.derived_field_list = [f for f in ds.derived_field_list if f != name]

    registry.find_dependencies(loaded)
    return ds


# Names the kharma plugin aliases as plain "gas" primitives; these must NOT be
# shadowed by our field type.
_kharma_alias_names = set()
for _p in ("rho", "u", "q", "dP", "divB", "density"):
    _kharma_alias_names.add(_p)
for _v in ("uvec", "B", "U"):
    for _i in range(1, 4):
        _kharma_alias_names.add("%s_%d" % (_v, _i))
        _kharma_alias_names.add("%s%d" % (_v, _i))
for _i in range(4):
    _kharma_alias_names.add("jcon_%d" % _i)
