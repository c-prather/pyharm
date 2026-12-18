__license__ = """
 File: common.py
 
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

import warnings
from dataclasses import dataclass

import numpy as np

@dataclass
class CompareResult():
    a: np.ndarray
    b: np.ndarray
    rel: float
    near_zero: float
    equal_nan: bool
    top_n: int

    n_notclose: int | None = None

    def __bool__(self):
        if self.n_notclose is None:
            self()
        return bool(self.n_notclose <= 0)

    def __call__(self):
        self.close = np.isclose(self.a, self.b, rtol=self.rel, atol=self.near_zero, equal_nan=self.equal_nan)
        if not np.all(self.close):
            self.notclose = np.logical_not(self.close)

            # Get top_n most errored values:
            flat = np.abs(self.a-self.b).ravel()
            self.n_notclose = np.sum(self.notclose)
            top_n = min(self.top_n, self.n_notclose)
            
            print(f"Top {top_n} (of {self.n_notclose}) not-close entries:")
            # index which partially sorts array is sliced for n biggest values, sorting is not guaranteed.
            flat_idx_part = np.argpartition(flat, kth=-top_n)[-top_n:]
            flat_idx_part_sorted = flat_idx_part[  # sort the top_n values by:
               # sorting the subset of the array corresponding to the top_n slice
               # and then reversing that order, and applying the sort to the
               # indices.
               np.argsort(flat[flat_idx_part])[::-1]
            ]
            self.locs = np.unravel_index(flat_idx_part_sorted, self.notclose.shape)
            for idx in zip(*self.locs):
                idx = tuple(map(int, idx))
                a_at = self.a[idx][()]
                b_at = self.b[idx][()]
                with np.errstate(divide="ignore", invalid="ignore"):
                    print(f"@{idx}: A={a_at},\tB={b_at},\tAbs: {b_at-a_at},\tRel: {np.divide(b_at-a_at, b_at)}")

            print(f"Total not-close entries in shape {self.notclose.shape}: {self.n_notclose}/{np.prod(self.notclose.shape)}")
        else:
            self.n_notclose = 0
        return bool(self)

def compare(a, b, rel=1e-8, near_zero=1e-16, equal_nan=False, top_n=5):
    comp = CompareResult(a, b, rel=rel, near_zero=near_zero, equal_nan=equal_nan, top_n=top_n)
    comp() # must call it to run processing.
    return comp