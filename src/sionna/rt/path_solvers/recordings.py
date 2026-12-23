#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Recorded programs that run again on other numbers, and what they must not miss"""

from typing import Any, Callable, Hashable, List

import drjit as dr


class Recordings:
    r"""
    Recordings of a function by Dr.Jit, one for every set of constants

    A recorded function runs again without being traced. Dr.Jit gives the
    recording new values for all arrays that it finds in the arguments. Whatever
    else the function read while it was recorded, stays as it was then, and no
    error tells that it has changed since. The caller therefore names all of it.

    Every set of constants has a recording of its own, because Dr.Jit 1.5.0 does
    not tell all of them apart itself: it takes the arguments ``(0, 1, 1)`` for
    ``(0, 1, 0)``.

    :param function: Function to record
    :param most: Number of recordings to keep
    """

    def __init__(self, function: Callable, most: int = 64):
        self._function = function
        self._most = most
        self._recorded = {}

    def __len__(self) -> int:
        return len(self._recorded)

    def clear(self) -> None:
        """Forgets all recordings"""
        self._recorded.clear()

    def __call__(self, inputs: tuple, constants: tuple,
                 decided_by: List[Any]) -> Any:
        """
        Returns ``function(*inputs, *constants)``

        :param inputs: Arrays, and objects that hold arrays, which may have
            other values from call to call
        :param constants: Other arguments
        :param decided_by: The value of everything, in or beside the arguments,
            that decides the result and that is not among the arrays of
            ``inputs``. Two calls that agree in it use one recording.
        """
        key = _identity(decided_by)
        run = self._recorded.pop(key, None)
        if run is None:
            if len(self._recorded) >= self._most:
                # The one that was not used for the longest time
                self._recorded.pop(next(iter(self._recorded)))
            run = dr.freeze(lambda *inputs: self._function(*inputs, *constants),
                            limit=8, warn_after=64)
        self._recorded[key] = run
        return run(*inputs)


def constants_of_material(material) -> List[Any] | None:
    """
    What a program reads from a radio material besides the arrays that Dr.Jit
    finds in it, or `None` if that is unknown, as for a class from outside this
    package
    """
    if not _is_ours(type(material)):
        return None
    own = [x for x in vars(material).values()
           if not isinstance(x, dr.ArrayBase)]
    # Some materials do not scatter, such as an absorber
    pattern = getattr(material, "scattering_pattern", None)
    if pattern is None:
        return [material, own]
    if not _is_ours(type(pattern)):
        return None
    return [material, own, pattern, list(vars(pattern).values())]


def constants_of_pattern(pattern: Callable) -> List[Any] | None:
    """
    What decides the values of an antenna pattern, or `None` if that is unknown

    The patterns of this package are functions of the direction alone, together
    with what their closures hold. Any other function may read whatever it
    likes, for example a gain that someone changes between two calls.
    """
    if not _is_ours(pattern) or not hasattr(pattern, "__code__"):
        return None
    constants = [pattern.__code__]
    for cell in pattern.__closure__ or ():
        held = cell.cell_contents
        more = constants_of_pattern(held) if callable(held) else [held]
        if more is None:
            return None
        constants += more
    return constants


def _is_ours(x: Any) -> bool:
    """`x`, a class or a function, belongs to this package"""
    return (getattr(x, "__module__", None) or "").startswith("sionna.rt.")


class _Identity:
    """Equal to another one only if both stand for the same object, which stays
    alive as long as this does"""

    def __init__(self, x: Any):
        self._x = x
        # The index of an array tells its content, whatever object holds it
        single = isinstance(x, dr.ArrayBase) and dr.depth_v(x) == 1
        self._id = x.index if single and dr.is_jit_v(x) else id(x)

    def __hash__(self) -> int:
        return hash(self._id)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, _Identity) and self._id == other._id\
            and type(self._x) is type(other._x)


def _identity(x: Any) -> Hashable:
    """Plain values by type and value, as 1 equals `True`; tuples and lists by
    their items; everything else by identity"""
    if x is None or isinstance(x, (bool, int, float, str)):
        return type(x), x
    if isinstance(x, (tuple, list)):
        return tuple(map(_identity, x))
    return _Identity(x)
