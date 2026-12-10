# Copyright (c) 2023-2026 Oriol Cayon
#
# SPDX-License-Identifier: Apache-2.0

"""An inflated tube made of membrane: bending stiffness from fabric and pressure alone.

A clamped cylinder of CST membrane, closed by a rigid cap and inflated by the
``-pV`` potential, loaded by a small transverse force on its end ring. Below
the wrinkling moment ``p pi R^3 / 2`` it must bend like the inflated beam of
Le van & Wielgosz (2005), evaluated on the inflated radius (mid-length) and
length (root to end ring):

    delta = F L^3 / (3 (E I + P I / S)) + F L / (P + k G S),
    I = pi R^3 t,  S = 2 pi R t,  P = p pi R^2,  k = 1/2.

The cap is a closed bipyramid (the fan plus an inner cone, stiff and
non-wrinkling): a plain fabric fan inflates into a cone, and reading the length
or the deflection at its apex instead of at the end ring biases the comparison
by several percent. Read at the ring, with quads split along alternating
diagonals, the error falls from +2.9% at 16 around and +2.3% at 24 to +1.75%
and +1.79% at 48 and 64: the membrane settles about 1.8% softer than the beam
theory, which is itself approximate (and the clamp ring holds the built
radius). The bounds below pin that behaviour with margin.
"""

from __future__ import annotations

import numpy as np
import pytest

from billow import MinimumEnergySolver, StructuralModel
from billow.elements import build_membrane_elements, build_pressure_elements

RADIUS, LENGTH = 0.1, 1.0      # m
PRESSURE = 0.3e5               # Pa
STIFFNESS = 1.5e5              # E t, N/m
THICKNESS = 3.0e-4             # m
POISSON = 0.3
CAP_STIFFNESS = 1.5e8          # E t of the rigid cap, N/m


def clamped_tube(n_around: int):
    """Cylinder along z, closed at z = L by a bipyramid cap.

    Returns nodes, wall triangles, outer (pressure) triangles, cap triangles,
    root ring, end ring, number of stations.
    """
    spacing = 2.0 * np.pi * RADIUS / n_around
    n_axial = max(2, int(round(LENGTH / spacing))) + 1
    angles = 2.0 * np.pi * np.arange(n_around) / n_around
    stations = np.linspace(0.0, LENGTH, n_axial)
    nodes = [[RADIUS * np.cos(a), RADIUS * np.sin(a), z] for z in stations for a in angles]

    def index(i, j):
        return i * n_around + j % n_around

    wall = []
    for i in range(n_axial - 1):
        for j in range(n_around):
            a, b, c, d = index(i, j), index(i, j + 1), index(i + 1, j + 1), index(i + 1, j)
            wall += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    ring = index(n_axial - 1, 0) + np.arange(n_around)
    centre, apex = len(nodes), len(nodes) + 1
    nodes += [[0.0, 0.0, LENGTH], [0.0, 0.0, LENGTH - RADIUS]]
    fan = [[centre, ring[j], ring[(j + 1) % n_around]] for j in range(n_around)]
    inner = [[apex, ring[(j + 1) % n_around], ring[j]] for j in range(n_around)]
    return (np.array(nodes), np.array(wall), np.array(wall + fan), np.array(fan + inner),
            np.arange(n_around), ring, n_axial)


def deflection_error(n_around: int) -> float:
    nodes, wall, outer, cap, root, ring, n_axial = clamped_tube(n_around)
    fabric = build_membrane_elements(nodes, wall, THICKNESS, STIFFNESS / THICKNESS, POISSON)
    closure = build_membrane_elements(nodes, cap, THICKNESS, CAP_STIFFNESS / THICKNESS, POISSON,
                                      name="cap", wrinkling=False)
    pressure = build_pressure_elements(nodes, outer, PRESSURE, closed=False)
    model = StructuralModel(nodes, [fabric, closure, pressure], fixed_translation_nodes=list(root))
    solver = MinimumEnergySolver(
        model, tolerance=1e-10, max_iterations=3000,
        force_tolerance=1e-6 * PRESSURE * 2.0 * np.pi * RADIUS * LENGTH / len(nodes),
    )
    inflated = solver.solve(np.zeros_like(nodes))
    assert inflated.converged
    reference = inflated.state.positions
    middle = reference[n_around * (n_axial // 2): n_around * (n_axial // 2 + 1)]
    radius = np.linalg.norm(middle[:, :2], axis=1).mean()
    length = reference[ring, 2].mean()

    load = 0.2 * 0.5 * PRESSURE * np.pi * radius**3 / length  # a fifth of the wrinkling load
    forces = np.zeros_like(nodes)
    forces[ring, 0] = load / len(ring)
    loaded = solver.solve(forces, state=inflated.state)
    assert loaded.converged
    deflection = (loaded.state.positions[ring, 0] - reference[ring, 0]).mean()

    modulus = STIFFNESS / THICKNESS
    inertia, area = np.pi * radius**3 * THICKNESS, 2.0 * np.pi * radius * THICKNESS
    thrust = PRESSURE * np.pi * radius**2
    shear = 0.5 * modulus / (2.0 * (1.0 + POISSON)) * area
    expected = (load * length**3 / (3.0 * (modulus * inertia + thrust * inertia / area))
                + load * length / (thrust + shear))
    return deflection / expected - 1.0


@pytest.mark.parametrize("n_around, low, high", [(16, 0.020, 0.040), (24, 0.015, 0.030)])
def test_membrane_tube_bends_like_an_inflated_beam(n_around, low, high):
    assert low < deflection_error(n_around) < high


def test_membrane_tube_error_falls_with_refinement():
    assert deflection_error(24) < deflection_error(16) - 0.003
