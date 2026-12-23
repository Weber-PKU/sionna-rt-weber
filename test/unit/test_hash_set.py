#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for the set of candidate keys"""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest

from sionna.rt.path_solvers.hash_set import HashSet


def insert(keys_set, keys, active=True):
    active = mi.Bool(np.broadcast_to(active, len(keys)).copy())
    is_new = keys_set.insert(mi.UInt64(np.asarray(keys, np.uint64)), active)
    dr.eval(is_new)
    return is_new.numpy()


@pytest.mark.parametrize("load", [0.1, 0.5])
def test_every_key_is_new_exactly_once(load):
    """Many threads insert the same keys at once"""
    rng = np.random.default_rng(1)
    unique = rng.integers(0, 2**64, 100_000, dtype=np.uint64)
    keys = rng.permutation(np.repeat(unique, 7))
    s = HashSet(int(len(unique)/load))
    is_new = insert(s, keys)
    assert is_new.sum() == len(unique)
    assert np.array_equal(np.sort(keys[is_new]), np.sort(unique))
    assert not insert(s, keys).any()


def test_keys_that_share_their_slot_stay_apart():
    """Colliding keys, among them the one that marks a free slot"""
    capacity = 64
    keys = np.concatenate([np.arange(30)*capacity, [2**63]])
    s = HashSet(capacity)
    assert insert(s, keys).all()
    assert not insert(s, keys).any()


def test_inactive_keys_are_not_inserted():
    s = HashSet(100)
    assert insert(s, [1, 2, 3], [True, False, True]).tolist() ==\
        [True, False, True]
    assert insert(s, [1, 2, 3]).tolist() == [False, True, False]


def test_a_full_set_loses_no_key():
    s = HashSet(64)
    keys = np.arange(1, 101)
    assert insert(s, keys).all()
    assert insert(s, keys).sum() == 100 - 64
