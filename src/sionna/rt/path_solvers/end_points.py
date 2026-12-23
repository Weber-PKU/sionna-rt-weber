#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Sources and targets of the paths of a scene"""

from dataclasses import dataclass
from typing import Callable, List

import drjit as dr
import mitsuba as mi

from sionna.rt import Scene


@dataclass
class EndPoints:
    # pylint: disable=line-too-long
    r"""
    Sources and targets of the paths of a scene, as the solvers need them

    With synthetic arrays every radio device is one source or target; otherwise
    every antenna is.

    :data src_positions: Positions of the sources
    :data src_orientations: Orientations of the sources
    :data src_antenna_patterns: Antenna patterns of the sources
    :data tx_velocities: Velocities of the transmitters
    :data rel_ant_positions_tx: Positions of the antennas relative to their transmitter. `None` without synthetic arrays.
    :data tgt_positions: Positions of the targets
    :data tgt_orientations: Orientations of the targets
    :data tgt_antenna_patterns: Antenna patterns of the targets
    :data rx_velocities: Velocities of the receivers
    :data rel_ant_positions_rx: Positions of the antennas relative to their receiver. `None` without synthetic arrays.
    """
    src_positions: mi.Point3f
    src_orientations: mi.Point3f
    src_antenna_patterns: List[Callable]
    tx_velocities: mi.Vector3f
    rel_ant_positions_tx: mi.Point3f | None
    tgt_positions: mi.Point3f
    tgt_orientations: mi.Point3f
    tgt_antenna_patterns: List[Callable]
    rx_velocities: mi.Vector3f
    rel_ant_positions_rx: mi.Point3f | None

    @classmethod
    def from_scene(cls, scene: Scene, synthetic_array: bool) -> "EndPoints":
        """Reads the radio devices of a scene as they are now"""
        src_positions, src_orientations, rel_ant_positions_tx, tx_velocities = (
            scene.sources(synthetic_array, True)
        )
        tgt_positions, tgt_orientations, rel_ant_positions_rx, rx_velocities = (
            scene.targets(synthetic_array, True)
        )
        dr.make_opaque(src_positions, tgt_positions, src_orientations,
                       tgt_orientations)
        return cls(src_positions, src_orientations,
                   scene.tx_array.antenna_pattern.patterns, tx_velocities,
                   rel_ant_positions_tx, tgt_positions, tgt_orientations,
                   scene.rx_array.antenna_pattern.patterns, rx_velocities,
                   rel_ant_positions_rx)
