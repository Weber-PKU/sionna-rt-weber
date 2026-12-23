#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Set of 64-bit keys that all threads of a launch fill at once"""

import drjit as dr
import mitsuba as mi


class HashSet:
    r"""
    Set of 64-bit keys on the device, with open addressing

    A slot holds a whole key, and a key whose slot is taken by another one goes
    to the next free slot. Different keys are therefore never mistaken for each
    other. This is what a table of counters indexed by a hash cannot promise,
    unless it is nearly empty. The one exception are the lowest and the highest
    key, which count as one, because 0 marks a free slot.

    Of all threads that insert the same new key at the same time, exactly one is
    told that it was new. With up to half of the slots in use, 1.5 slots are
    visited on average for a key that is there and 2.5 for one that is not.

    A key that finds no free slot within `MAX_PROBES` of its own is reported as
    new every time, so that an overfull set loses nothing but may report a key
    twice. With keys that are hashes this happens only when nearly all slots are
    taken. Keys that follow a pattern can crowd together before that.

    :param capacity: Number of slots, rounded up to a power of two. Twice the
        number of keys expected or more.
    """

    # Slots visited before the search is given up
    MAX_PROBES = 128

    # Marks a free slot. A key with this value is inserted as the one below it.
    _FREE = 0

    def __init__(self, capacity: int):
        self.capacity = 1 << (int(capacity) - 1).bit_length()
        self._slots = dr.zeros(mi.UInt64, self.capacity)
        # Not a literal, so that sets of any size share their compiled kernel
        self._mask = dr.opaque(mi.UInt, self.capacity - 1)

    @dr.syntax
    def insert(self, key: mi.UInt64, active: mi.Bool) -> mi.Bool:
        """
        Inserts keys

        The returned mask must be used in the same kernel as the insertion, as
        that of :func:`drjit.scatter_cas`.

        :param key: Keys to insert
        :param active: Flags specifying active keys

        :return: `True` for the keys that were not in the set
        """
        key = dr.select(key == HashSet._FREE, ~mi.UInt64(0), key)
        slot = mi.UInt(key ^ (key >> 32)) & self._mask
        searching = mi.Bool(active)
        is_new = dr.zeros(mi.Bool, dr.width(searching))
        probes = mi.UInt(0)
        while dr.hint(searching & (probes < HashSet.MAX_PROBES),
                      label="hash_set_insert"):
            found, stored = dr.scatter_cas(self._slots,
                                           mi.UInt64(HashSet._FREE), key, slot,
                                           searching)
            is_new |= stored
            searching &= ~stored & (found != key)
            slot = (slot + 1) & self._mask
            probes += 1
        return is_new | searching
