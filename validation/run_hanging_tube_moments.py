# Copyright (c) 2023-2026 Oriol Cayon
#
# SPDX-License-Identifier: Apache-2.0

"""Are the hanging kite's tubes past wrinkling?

A pressurised fabric tube wrinkles at the root moment ``p pi r^3 / 2`` and
collapses at about ``p pi r^3`` (Stein-Hedgepeth; reproduced by the membrane
tube in ``run_breukels_tube_bending.py``). Breukels' fitted law keeps a large
moment capacity at low pressure, so one candidate for the hanging kite wanting
its tubes about 3x softer (``lambda ~ 0.36``) is that the real tubes are
wrinkled where the fitted law is still on its initial slope.

This solves the two bare-gravity cases (1: 0.15 bar, 6: 0.25 bar) with the
fitted law and with the whole curve scaled by 0.36, and reports each tube
element's moment against ``p pi r^3``. The leading edge is the longest beam
chain; everything else is a strut.

    python validation/run_hanging_tube_moments.py
"""

from __future__ import annotations

import time

import numpy as np

from billow import MinimumEnergySolver
from billow.elements import build_inflatable_beam_elements
from billow.elements.inflatable import inflatable_beam_state

from hanging_kite import (
    LOAD_CASES,
    SHEAR_CORRECTION,
    apply_thesis_bridle,
    beam_chains,
    build_model,
    canopy_grid,
    extract_lengths,
    load_reference,
    load_vector,
    scale_tube_laws,
)

CASES = (1, 6)
FACTORS = (1.0, 0.36)
RESIDUAL_TARGET = 1e-4      # N, as run_hanging_validation.py
MAX_ROUNDS = 40


def chain_labels(reference, grid) -> np.ndarray:
    """``"LE"`` for the elements of the longest beam chain, ``"strut"`` otherwise."""
    beams = np.asarray(reference.beams)
    element = {frozenset(map(int, beam[:2])): k for k, beam in enumerate(beams)}
    chains = sorted(beam_chains(reference, grid), key=len, reverse=True)
    labels = np.full(len(beams), "strut", dtype=object)
    for a, b in zip(chains[0][:-1], chains[0][1:]):
        labels[element[frozenset((int(a), int(b)))]] = "LE"
    return labels


def solve(reference, grid, pressure, factor):
    model, frames, laws = build_model(reference, grid, pressure=pressure,
                                      canopy_stiffness=5000.0)
    laws = scale_tube_laws(laws, factor)
    if factor != 1.0:
        area = np.pi * (reference.beam_diameter / 2.0) ** 2
        model = model.replaced(build_inflatable_beam_elements(
            model.nodes, reference.beams, laws, frames,
            axial_stiffness=reference.beam_modulus * area,
            shear_stiffness=SHEAR_CORRECTION * reference.beam_shear_modulus * area,
            name="tubes",
        ))
    solver = MinimumEnergySolver(model, tolerance=1e-8, max_iterations=2000, move_limit=0.5)
    forces = load_vector(reference, 0.0, 0.0)
    state = None
    for _ in range(MAX_ROUNDS):
        solution = solver.solve(forces, state=state)
        state = solution.state
        if solution.residual_norm <= RESIDUAL_TARGET:
            break
    tubes = next(s for s in model.element_sets if s.name == "tubes")
    return state, inflatable_beam_state(model, state, tubes, laws), solution.residual_norm


def main() -> None:
    stored = load_reference()
    reference = apply_thesis_bridle(stored)
    grid = canopy_grid(stored.nodes)
    labels = chain_labels(reference, grid)
    radius = reference.beam_diameter / 2.0

    print(f"{'case':>4} {'bar':>5} {'lambda':>6} {'span':>6}   "
          f"{'LE max':>6} {'LE med':>6} {'strut max':>9} {'strut med':>9} "
          f"{'> wrinkling':>11} {'> collapse':>10}   (M / p pi r^3)")
    for case in CASES:
        pressure = LOAD_CASES[case - 1][0]
        collapse = pressure * 1e5 * np.pi * radius**3
        for factor in FACTORS:
            started = time.perf_counter()
            state, tubes, residual = solve(reference, grid, pressure, factor)
            ratio = np.abs(tubes["moment"]) / collapse
            le, strut = ratio[labels == "LE"], ratio[labels == "strut"]
            print(f"{case:>4} {pressure:>5.2f} {factor:>6.2f} "
                  f"{extract_lengths(state.positions)[9]:>6.3f}   "
                  f"{le.max():>6.2f} {np.median(le):>6.2f} {strut.max():>9.2f} "
                  f"{np.median(strut):>9.2f} {int((ratio > 0.5).sum()):>11d} "
                  f"{int((ratio > 1.0).sum()):>10d}   "
                  f"res {residual:.0e}, {time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
