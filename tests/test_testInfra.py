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
import pytest

import numpy as np

from common import compare

@pytest.fixture()
def a():
    return np.array([1, 2, 4, 3, 5])

@pytest.fixture()
def b():
    return np.array([1, 2, 3, 4, 5 + 1e-16 + 5*1e-8])

@pytest.fixture()
def c():
    return np.array([1, 2, 4, 3, 5 + 1e-16 + 5*1e-8])

@pytest.fixture()
def comparison1(a, b):
    return compare(a, b, rel=1e-8, near_zero=1e-16)

@pytest.fixture()
def comparison2(a, c):
    return compare(a, c, rel=1e-8, near_zero=1e-16)


def test_comparison_truthy(comparison1, comparison2):
    assert bool(comparison1) == False
    assert bool(comparison2) == True
    assert comparison2  # the usage which will appear in other tests.

def test_comparison_n_notclose(comparison1):
    assert comparison1.n_notclose == 2