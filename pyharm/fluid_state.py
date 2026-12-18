__license__ = """
 File: fluid_state.py
 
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

import os
import copy
import numpy as np

from .defs import Loci
from .grid import Grid

from . import io
from . import variables
from . import parameters
from .grmhd.b_field import divB
from .units import get_units

__doc__ = \
"""This file exclusively defines an object representing a GRMHD code snapshot or "dump" file.
The object serves as a cohesive interface for any data or calculations concerning the fluid state data.
"""

def load_dump(fname, **kwargs):
    """Wrapper to create a new FluidState object using the given file
    """
    return FluidState(fname, **kwargs)

class FluidState:
    """Read and cache data from a fluid dump file in any supported format, and allow accessing
    various derived properties directly.
    """

    def __init__(self, data_source, tag="", amr_level=0, ghost_zones=False, add_grid=True, use_grid_cache=True,
                 cache_conn=False, grid=None, units=None, params=None, multizone=False):
        """Attach the fluid dump file 'data_source' and make its contents accessible like a dictionary.  For a list of some
        variables and properties accessible this way, see the README.

        Fluid dumps can be sliced like arrays!  That is, ``dump[i,j,k]['var_name']`` will read or compute ``'var_name'`` only for the
        particular index in question, and similarly for slices of any size (e.g., 2D slices for plots).  This is
        *tremendously useful*, so remember to slice first to save time if efficiency is important.  Note, though,
        that slicing preserves the dimensionality -- that is, ``dump[i,j,k][var].shape`` will be (1,1,1).  Being able to assume
        every dump has three dimensions makes a lot of internal logic easier.  If you need 2D arrays, just use
        ``np.squeeze``, or the internal functions ``flatten_xz`` and ``flatten_xy``, which return common 2D slices or averages.

        Also, note that slicing does not support strides, and that slices may be *views* rather than *copies* --
        if you're going to modify array contents yourself within a slice (for some reason...), it may affect the global array.
        Generally this will just behave how you want, but it can be confusing if you're really digging around.  If you have the memory,
        you can use ``copy.copy`` or ``copy.deepcopy`` to be certain.

        :param data_source: file name or path-like to dump, OR tuple of (tarfile-path, member-name),
                            OR dictionary with all arrays of all primitive variables (i.e., starting cache)
                            to create a state from existing data.
        :param tag: any string, usually long name of dump/model for plotting
        :param amr_level: refinement level at which to interpolate SMR/AMR KHARMA dumps, with 0 as the base. Currently uses nearest neighbor!
        :param ghost_zones: Load ghost zones when reading from a dump file
        :param add_grid: Whether to construct a Grid object at all.  Only used for copy construction.
        :param use_grid_cache: Cache geometry values in the grid file.  These are *not* yet automatically added,
                           so keep this True unless plotting a very simple variable
        :param cache_conn: Cache the connection coefficients at zone centers. Default off as memory-intensive and rarely needed
        :param grid: used to pass in a ``Grid`` object directly (rarely needed).  Used instead of constructing a grid with previous parameters.
        :param units: a 'Units' object representing a physical scale for the dump (density M_unit and BH mass MBH)
        :param params: dictionary of parameters. Only used for copy construction.
        :param multizone: whether to read several dumps from numbered folders in a classic multi-zone run.
        """

        # This chooses an importer based on what we know of filenames/structures
        if isinstance(data_source, tuple):
            # A (tarpath, member) string tuple, which we should check for
            # issues to avoid weirder errors deeper in the implementation:
            try:
                tarpath, member = data_source
            except ValueError: # too many/few things to unpack
                raise TypeError("`data_source` passed as tuple needs two string members (tarpath, member)")
            if (not isinstance(tarpath, str) or not isinstance(member, str)):
                raise TypeError("`data_source` passed as tuple needs two string members (tarpath, member)")
            self.fname = data_source
            self.reader = io.file_reader(data_source, params=params, ghost_zones=ghost_zones)
            self.multizone = False
        elif isinstance(data_source, dict):
            # Explicitly check if it is a dict, if we default to this case
            # without checking then we might fail to initialize the cache later
            # if the user had passed an improper type.
            self.fname = "memory_array"
            self.multizone = False # Only file sources can be multizone
            self.reader = None
        else:
            # Support all path-like: str, bytes, or PathLib objects, like python's `open`,
            # if it does not convert than we've used up the valid types, so throw an error.
            try:
                self.fname = os.fspath(data_source)
            except TypeError:
                raise TypeError("`data_source` must be a path-like identifying a file,"
                                + f"a dict, or a tuple of (tarpath, member), got: {type(data_source)}")
            if multizone:
                self.reader = io.KHARMAMZFile(self.fname)
                self.multizone = True
            else:
                self.reader = io.file_reader(self.fname, params=params, ghost_zones=ghost_zones)
                self.multizone = False
            

        if tag == "":
            self.tag = self.fname
        else:
            self.tag = tag
        
        # A single reader can return different variables at different AMR levels,
        # but none of the FluidState infra can handle that so we set 1 level/object
        self.amr_level = amr_level

        if params is None:
            try:
                self.params = self.reader.params
            except AttributeError as e:
                print("No parameters provided for in-memory fluid state.  Are you sure?")
                # still initialize the parameters dict since we are not throwing an
                # error
                self.params = {}
        else: # TODO extend?
            self.params = params
        self.units = units

        if isinstance(data_source, dict):
            self.cache = data_source
            # Make sure we have both versions of uvec,B
            if 'U1' not in self.cache and 'uvec' in self.cache:
                self.cache['U1'] = self.cache['uvec'][0]
                self.cache['U2'] = self.cache['uvec'][1]
                self.cache['U3'] = self.cache['uvec'][2]
            elif 'uvec' not in self.cache and 'U1' in self.cache:
                self.cache['uvec'] = np.stack((self.cache['U1'], self.cache['U2'], self.cache['U3']))
            if 'B1' not in self.cache and 'B' in self.cache:
                self.cache['B1'] = self.cache['B'][0]
                self.cache['B2'] = self.cache['B'][1]
                self.cache['B3'] = self.cache['B'][2]
            elif 'B' not in self.cache and 'B1' in self.cache:
                self.cache['B'] = np.stack((self.cache['B1'], self.cache['B2'], self.cache['B3']))
            # Make sure we have both versions of u,rho
            if 'RHO' not in self.cache and 'rho' in self.cache:
                self.cache['RHO'] = self.cache['rho']
            elif 'rho' not in self.cache and 'RHO' in self.cache:
                self.cache['rho'] = self.cache['RHO']
            if 'UU' not in self.cache and 'u' in self.cache:
                self.cache['UU'] = self.cache['u']
            elif 'u' not in self.cache and 'UU' in self.cache:
                self.cache['u'] = self.cache['UU']
            # Make sure we have 'prims'.  TODO no EMHD 'prims' this way, thus no generated EMHD->file
            if 'prims' not in self.cache:
                if 'B1' in self.cache:
                    self.cache['prims'] = np.stack((self.cache['RHO'], self.cache['UU'],
                                                    self.cache['U1'], self.cache['U2'], self.cache['U3'],
                                                    self.cache['B1'], self.cache['B2'], self.cache['B3']))
                else:
                    self.cache['prims'] = np.stack((self.cache['RHO'], self.cache['UU'],
                                                    self.cache['U1'], self.cache['U2'], self.cache['U3']))

        else:
            self.cache = {}

        if grid is None:
            if add_grid:
                self.grid = Grid(self.params, caches=use_grid_cache, cache_conn=cache_conn)
            else:
                self.grid = None
        else:
            self.grid = grid

        self.slice = ()

    def __del__(self):
        # Try to clean up what we can. Anything that may possibly not be a simple ref
        for cache in ('cache', 'units', 'params', 'grid'):
            if cache in self.__dict__:
                del self.__dict__[cache]

    def set_grid(self, grid):
        """Set the coordinate grid to be used by this FluidState.  Dimensions must match backing file's dimensions"""
        self.grid = grid

    def set_units(self, MBH, M_unit):
        """Associate a scale & units with this dump, for calculating scale-dependent quantities in CGS.
        :param MBH: Black hole mass in solar masses
        :param M_unit: Density unit in grams, as fit by imaging with e.g. ``ipole``

        Note this function will not *change* anything -- rather it *adds* a dict 'units' and a number of keys:
        'M_unit', 'RHO_unit', 'T_unit', etc.  See ``units.py`` for definitions.
        """
        self.units = get_units(MBH, M_unit, gam=self.params['gam'])

    def __contains__(self, key):
        try:
            self[key]
        except ValueError as e:
            return False
        return True

    # supported unary functions of other variables defined in the fluid
    # state. As a class-level dict, modifications are shared between all
    # instances.
    _supported_unarys = {
        "sqrt_": np.sqrt,
        "abs_": np.abs,
        "log_": np.log10,
        "ln_": np.log,
        "inv_": lambda x: 1/x,
        "neg_": lambda x: -x
    }
    @classmethod
    def register_unary(cls, prefix, func):
        """Register a unary function for use by FluidState objects.
        
        Once registered, the fluid state will support ``state[prefix + key]``
        access, returning ``func(state[key])`` for any supported ``key``.
        ``prefix`` is modified to end with an underscore, ``_`` if it does
        not already. Similarly, underscores are prepended if ``prefix`` is
        already supported to prevent overwriting the function for all instances.
        This function returns ``prefix`` with any modifications
        if you want to capture such re-naming programmatically.

        ``func`` should be a function of one variable, which will be called
        on arrays.

        Examples:
        ```
        fl1 = FluidState(path1)
        fl2 = FluidState(path2)

        # register on the class or an instance, return value is the prefix
        sq = FluidState.register_unary("sq", lambda x: np.pow(x, 2))
        fl1.register_unary("my_func_", lambda x: x - np.pow(x, 1.5))
        
        # call after registration
        fl1["sq_rho"]  # <- note underscore added

        # Also works on other objects
        fl2[sq+"rho"]  # <- use the return value to get the underscore
        fl2["my_func_rho"]
        ```
        """
        if prefix[-1] != "_":
            prefix += "_"
        if prefix in cls._supported_unarys:
            print(f"Warning: {prefix} is already a registered unary, munging new entry")
            return cls.register_unary("_" + prefix, func)
        cls._supported_unarys[prefix] = func
        return prefix

    def __getitem__(self, key):
        """Get any of a number of different things from the backing dump file, or from a cached version.
        The full list of keys is covered in depth in the documentation at :ref:`keys`.

        Also allows slicing FluidState objects to get just a section, and read/operate on just that section
        thereafter. This supports only a small subset of slicing operations:  you must pass a tuple of three
        elements, all of which must either be integers or slice objects (not None).
        Due to overloading, it is thus impossible to allow requesting lists of variables at once.
        I have no idea why you'd want that.  Just, don't.
        """
        #print("FluidState getting",key)
        if type(key) in (list, tuple):
            slc = key
            relevant = [False, False, False]
            new_slc = list(slc)
            for i in range(3):
                if isinstance(slc[i], slice):
                    new_slc[i] = slc[i]
                else:
                    new_slc[i] = slice(slc[i], slc[i]+1) # For gauging relevance later
                relevant[i] = ((new_slc[i].start is not None) or (new_slc[i].stop is not None))

            if not (relevant[0] or relevant[1] or relevant[2]):
                return self

            # TODO somehow proper copy constructor
            slc = tuple(new_slc)

            # Pass nothing if we're in-memory only -- we'll copy the cache
            if self.fname == "memory_array":
                out = FluidState({}, add_grid=False, params=self.params, units=self.units)
            else:
                out = FluidState(self.fname, add_grid=False, params=self.params, units=self.units, multizone=self.multizone)

            # Forcibly add the cache
            for c in self.cache:
                out.cache[c] = self.cache[c][(Ellipsis,) + slc]
            if self.grid is not None:
                out.grid = self.grid[slc]
            out.slice = slc

            return out

        # Return things from the cache if we can
        if key in self.cache:
            return self.cache[key]
        if key in self.params:
            return self.params[key]
        if "/" in key:
            try:
                keys = key.split("/")
                return parameters.to_number(self.params['config']["/".join(keys[:-1])][keys[-1]])
            except:
                pass
        elif self.units is not None and key in self.units:
            return self.units[key]

        # Otherwise run functions and cache the result
        # Putting this before reading lets us translate & standardize reads/caches
        if key in variables.fns_dict:
            self.cache[key] = variables.fns_dict[key](self)
            return self.cache[key]

        # Return coordinates and things from the grid
        # Default to centers when returning multi-location vars, to avoid location madness
        if self.grid is not None and key in self.grid:
            return self.grid[key]

        # Prefixes for a few common 1:1 math operations.
        # Most math should be done by reductions.py
        # Don't bother to cache these, they aren't intensive to calculate
        for prefix, func in self._supported_unarys.items():
            if key[:len(prefix)] == prefix:
                return func(self[key[len(prefix):]])
        

        # Return MHD tensor components: don't cache
        if ((key[-2:] == "_0" or key[-2:] == "_1" or key[-2:] == "_2" or key[-2:] == "_3")
              and (key[-4:-2] == "_0" or key[-4:-2] == "_1" or key[-4:-2] == "_2" or key[-4:-2] == "_3")):
            i, j = int(key[-3]), int(key[-1])
            if key[-5:-4] == "T":
                return variables.T_cov(self, i, j)
            elif key[-5:-4] == "F":
                return variables.F_cov(self, i, j)

        if ((key[-2:] == "_0" or key[-2:] == "_1" or key[-2:] == "_2" or key[-2:] == "_3")
              and (key[-4:-2] == "^0" or key[-4:-2] == "^1" or key[-4:-2] == "^2" or key[-4:-2] == "^3")):
            i, j = int(key[-3]), int(key[-1])
            if key[-5:-4] == "T":
                return variables.T_mixed(self, i, j)
            elif key[-7:-4] == "TEM" or key[-8:-4] == "T_EM":
                return variables.TEM_mixed(self, i, j)
            elif key[-9:-4] == "TPAKE" or key[-10:-4] == "T_PAKE":
                return variables.TPAKE_mixed(self, i, j)
            elif key[-7:-4] == "TEN" or key[-8:-4] == "T_EN":
                return variables.TEN_mixed(self, i, j)
            elif key[-7:-4] == "TFl" or key[-8:-4] == "T_Fl":
                return variables.TFl_mixed(self, i, j)

        if ((key[-2:] == "^0" or key[-2:] == "^1" or key[-2:] == "^2" or key[-2:] == "^3")
              and (key[-4:-2] == "^0" or key[-4:-2] == "^1" or key[-4:-2] == "^2" or key[-4:-2] == "^3")):
            i, j = int(key[-3]), int(key[-1])
            if key[-5:-4] == "T":
                return variables.T_con(self, i, j)
            elif key[-5:-4] == "F":
                return variables.F_con(self, i, j)

        # Return vector components: do cache
        if key[-2:] == "_0" or key[-2:] == "_1" or key[-2:] == "_2" or key[-2:] == "_3":
            return self[key[:-2]+"cov"][int(key[-1])]
        if key[-2:] == "^0" or key[-2:] == "^1" or key[-2:] == "^2" or key[-2:] == "^3":
            return self[key[:-2]+"con"][int(key[-1])]

        # Return transformed vector components
        if key[-2:] == "_t" or key[-2:] == "_r" or key[-3:] == "_th" or key[-4:] == "_phi":
            return self[key[0]+"cov_base"][["t", "r", "th", "phi"].index(key.split("_")[-1])]
        if key[-2:] == "^t" or key[-2:] == "^r" or key[-3:] == "^th" or key[-4:] == "^phi":
            return self[key[0]+"con_base"][["t", "r", "th", "phi"].index(key.split("^")[-1])]
        if key[-2:] == "_x" or key[-2:] == "_y" or key[-2:] == "_z":
            return self[key[0]+"cov_cart"][["t", "x", "y", "z"].index(key.split("_")[-1])]
        if key[-2:] == "^x" or key[-2:] == "^y" or key[-2:] == "^z":
            return self[key[0]+"con_cart"][["t", "x", "y", "z"].index(key.split("^")[-1])]

        # Return an array of the correct size filled with just zero or one
        # Don't cache these
        # TODO be able to calculate what *size* we are, not just slice
        if key in ('zero', '0'):
            if len(self.cache.keys()) > 0:
                return np.zeros_like(self.cache[list(self.cache.keys())[0]])
            else:
                return np.zeros_like(self['rho'])
        if key in ('one', '1'):
            if len(self.cache.keys()) > 0:
                return np.ones_like(self.cache[list(self.cache.keys())[0]])
            else:
                return np.zeros_like(self['rho'])
        if self.fname != "memory_array":
            # Read things that we haven't cached and absolutely can't calculate
            # The reader keeps its own cache, so we don't add its items to ours
            astype = np.int32 if "flag" in key else np.float64
            if self.amr_level > 0:
                out = self.reader.read_var(key, read_amr_level=self.amr_level, astype=astype, slc=self.slice)
            else:
                out = self.reader.read_var(key, astype=astype, slc=self.slice)
            if out is not None:
                return out

        raise ValueError("FluidState cannot find or compute {}".format(key))


