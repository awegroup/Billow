# Copyright (c) 2023-2026 Oriol Cayon
#
# SPDX-License-Identifier: Apache-2.0

"""Inflated tubes against Breukels' (2011) cantilever bending tests.

The test beams behind ``InflatableTubeLaw`` -- Dacron/TPU tubes of 13 and 18 cm,
1.2 m long, clamped, loaded by a hung weight at 1.0 m -- modelled with their
own fabric: a CST membrane (Pipkin-relaxed, so it wrinkles instead of buckling)
closed by a rigid flat cap (the test beams' ends are solid) and loaded by the
uniform-pressure potential ``-pV``.
Nothing about bending is put in: the bending stiffness, the wrinkling and the
collapse all come out of the membrane.

One material number is not in the thesis: the laminate's ``E t``. It is
identified by least squares on the measured points BELOW the wrinkling load
``p pi R^3 / 2L`` only, one value shared by all four tubes. Everything past
wrinkling -- the softening and the collapse load -- is then a prediction.

The thesis says the laser read "the deflection of the tip"; the tube runs on
0.2 m past the load point, and the fit treats the beam as 1 m long, i.e. reads
the load point. The two readings differ by about 30% in the linear range, so
``E t`` is identified on both and both are reported; the figures use the load
point, as the fit does.

Also drawn:

* Billow's own beam route: ``InflatableTubeLaw`` (the ``M(kappa)`` recast of the
  fit) on the same 1 m cantilever, from the closed-form quadrature
  ``delta = -(3D/N) int_0^1 s ln(1 - F s/D) ds``, checked against a 20-element
  ``InflatableBeamKernel`` solve.
* Breukels' own fit ``P = D (1 - exp(-(N/D) v))``, labelled as what it is: a
  calibration on these same tests, not an independent reference.

Run from the repository root (about 70 min on 4 cores, 50 of them the E t grid, which is cached
in ``results/validation`` and reused unless ``--rerun``)::

    python validation/run_breukels_tube_bending.py
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from billow import MinimumEnergySolver, StructuralModel
from billow.elements import (
    SLACK,
    TAUT,
    WRINKLED,
    InflatableTubeLaw,
    build_inflatable_beam_elements,
    build_membrane_elements,
    build_pressure_elements,
    initial_frames_from_polyline,
    membrane_regimes,
)
from billow.plotting import PALETTE, REGIME_COLORS

DATA = Path(__file__).parent / "data" / "breukels_tube_bending" / "breukels_fig49.csv"
OUTPUT_DIR = Path("results/validation")

SERIES = ((0.13, 0.3), (0.13, 0.5), (0.18, 0.2), (0.18, 0.4))  # (d [m], p [bar])
L_LOAD, L_TUBE = 1.0, 1.2       # m: load ring, tube end
POISSON = 0.3
THICKNESS = 5.0e-4              # m; only sets E = (E t) / t
N_AROUND = 32
ET_GRID = np.geomspace(80e3, 320e3, 7)   # N/m
MESH_CHECK = (24, 32, 48)
POISSON_CHECK = (0.1, 0.3, 0.45)
CAP_ET = 1.0e8                  # N/m: the solid end, a closed bipyramid ~600x the wall

COLOURS = {
    "measured": PALETTE["Black"],
    "membrane": PALETTE["Vermillion"],
    "beam": PALETTE["Blue"],
    "fit": PALETTE["Sky Blue"],
}
REGIME_COLOUR = dict(zip((SLACK, WRINKLED, TAUT), REGIME_COLORS))
TAUT_FACE = "#d9dde3"


# ---------------------------------------------------------------------------
# Data and closed forms
# ---------------------------------------------------------------------------


def load_data() -> dict[tuple[float, float], np.ndarray]:
    """``{(d, p): rows of (deflection [m], load [N])}``, in measured order."""
    table = np.loadtxt(DATA, delimiter=",", skiprows=1)
    return {
        key: np.column_stack([1e-3 * rows[:, 2], rows[:, 3]])
        for key in SERIES
        for rows in [table[(table[:, 0] == key[0]) & (table[:, 1] == key[1])]]
    }


def wrinkling_load(d, p_bar):
    """``p pi R^3 / 2L``: the root's compressed fibre goes slack (nominal R)."""
    return 0.5 * p_bar * 1e5 * np.pi * (0.5 * d) ** 3 / L_LOAD


def collapse_load(d, p_bar):
    """``p pi R^3 / L``: the whole section but one line is slack (nominal R)."""
    return 2.0 * wrinkling_load(d, p_bar)


def fit_coefficients(d, p_bar):
    """Breukels' ``D`` [N] and ``N`` [N/m] (Eq. 4.28) through ``InflatableTubeLaw``."""
    law = InflatableTubeLaw.from_fit(d, p_bar)
    return law.moment_max, 3.0 * law.bending_stiffness


def fit_deflection(d, p_bar, load):
    """Breukels' fit, inverted: the calibration curve, not a reference."""
    limit, slope = fit_coefficients(d, p_bar)
    load = np.asarray(load, float)
    return np.where(load < limit, -(limit / slope) * np.log1p(-np.minimum(load, 0.999999 * limit) / limit), np.nan)


def beam_deflection(d, p_bar, load, station=L_LOAD):
    """The recast law ``M = D (1 - exp(-EI_0 kappa / D))`` on a 1 m cantilever.

    ``kappa(s) = -k0 ln(1 - F s / D)`` with ``k0 = 3D/N`` and ``s`` the distance
    from the load in metres; small rotations. At the load point
    ``delta = int kappa s ds``; past it, the straight overhang adds
    ``(station - L) int kappa ds``.
    """
    limit, slope = fit_coefficients(d, p_bar)
    scale = 3.0 * limit / slope
    out = []
    for force in np.atleast_1d(load):
        if force >= limit:
            out.append(np.nan)
            continue
        kappa = lambda s: -scale * np.log1p(-force * s / limit)
        deflection = quad(lambda s: kappa(s) * s, 0.0, L_LOAD)[0]
        rotation = quad(kappa, 0.0, L_LOAD)[0]
        out.append(deflection + (station - L_LOAD) * rotation)
    return np.array(out)


def beam_fe_check(d, p_bar, fractions=(0.3, 0.6, 0.9)):
    """The same cantilever with 20 ``InflatableBeamKernel`` elements, shear rigid.

    Returns the relative gap to :func:`beam_deflection` at each load fraction of
    ``D``. The fit already holds all the measured compliance, so shear is kept
    rigid rather than adding an isotropic ``kGA`` on top.
    """
    law = InflatableTubeLaw.from_fit(d, p_bar)
    n_elements = 20
    nodes = np.column_stack([np.linspace(0.0, L_LOAD, n_elements + 1),
                             np.zeros(n_elements + 1), np.zeros(n_elements + 1)])
    frames = initial_frames_from_polyline(nodes)
    connectivity = np.column_stack([np.arange(n_elements), np.arange(1, n_elements + 1)])
    tubes = build_inflatable_beam_elements(nodes, connectivity, law, frames,
                                           axial_stiffness=1e8, shear_stiffness=1e8)
    model = StructuralModel(nodes, [tubes], node_frames=frames,
                            fixed_translation_nodes=[0], fixed_rotation_nodes=[0])
    solver = MinimumEnergySolver(model, tolerance=1e-10, max_iterations=3000)
    gaps, state = [], None
    for fraction in fractions:
        for step in np.linspace(0.0, fraction, 6)[1:]:
            forces = np.zeros((model.n_nodes, 3))
            forces[-1, 2] = -step * law.moment_max
            solution = solver.solve(forces, state=state)
            state = solution.state
        fe = -state.positions[-1, 2]
        gaps.append(fe / beam_deflection(d, p_bar, fraction * law.moment_max)[0] - 1.0)
    return np.array(gaps)


# ---------------------------------------------------------------------------
# The membrane tube
# ---------------------------------------------------------------------------


def tube_mesh(radius: float, n_around: int):
    """A 1.2 m cylinder along ``z`` with a ring exactly at the load station.

    Square-ish quads split along alternating diagonals. A single diagonal
    direction converges to the same bending stiffness, but more slowly and from
    the stiff side (``run_pressure_benchmarks.py --case tube``). Wound outward; the far end is closed by a fan to a centre node, the last
    ``n_around`` triangles. Returns nodes, triangles, root ring, load ring, tip ring.
    """
    spacing = 2.0 * np.pi * radius / n_around
    n_load = int(round(L_LOAD / spacing))
    step = L_LOAD / n_load
    stations = np.arange(int(round(L_TUBE / step)) + 1) * step
    angles = 2.0 * np.pi * np.arange(n_around) / n_around
    nodes = [[radius * np.cos(a), radius * np.sin(a), z] for z in stations for a in angles]

    def index(i, j):
        return i * n_around + j % n_around

    triangles = []
    for i in range(len(stations) - 1):
        for j in range(n_around):
            a, b, c, e = index(i, j), index(i, j + 1), index(i + 1, j + 1), index(i + 1, j)
            if (i + j) % 2 == 0:
                triangles += [[a, b, c], [a, c, e]]
            else:
                triangles += [[a, b, e], [b, c, e]]
    centre = len(nodes)
    nodes.append([0.0, 0.0, stations[-1]])
    tip = index(len(stations) - 1, 0) + np.arange(n_around)
    for j in range(n_around):
        triangles.append([centre, tip[j], tip[(j + 1) % n_around]])
    root = np.arange(n_around)
    load = index(n_load, 0) + np.arange(n_around)
    return np.array(nodes), np.array(triangles), root, load, tip


class MembraneTube:
    """One test beam, built once; ``E t`` is a parameter column, swept on the build.

    The root ring is pinned at the built (uninflated) radius, as the rig's end
    plate clamps the made-up tube. The load is dead, transverse (+x) and spread
    equally over the 1.0 m ring, as the strap does.
    """

    def __init__(self, d, p_bar, n_around=N_AROUND, poisson=POISSON):
        self.d, self.p_bar = d, p_bar
        radius, pressure = 0.5 * d, p_bar * 1e5
        nodes, self.triangles, root, self.load_ring, self.tip_ring = tube_mesh(radius, n_around)
        # The wall wrinkles; the end does not. Breukels' beams end in a solid cap.
        # A fabric fan there inflates into a pointed cone: if it may wrinkle it
        # gives up its hoop stiffness, and even stiff and non-wrinkling it folds,
        # since a membrane has no bending stiffness. Closing the fan with a second,
        # inner cone to an apex R inside the tube makes a closed triangulated
        # bipyramid, which is rigid (Cauchy). The inner cone is not a pressure
        # surface. Measured on d18/p0.4: the cap stays flat to 3 mm instead of a
        # 30 mm cone, and the load-point deflection does not change (0.01 mm).
        n_wall = len(self.triangles) - n_around
        apex = len(nodes)
        self.nodes = np.vstack([nodes, [0.0, 0.0, nodes[-1, 2] - radius]])
        inner = [[apex, self.tip_ring[(j + 1) % n_around], self.tip_ring[j]] for j in range(n_around)]
        self.fabric = build_membrane_elements(self.nodes, self.triangles[:n_wall], THICKNESS, 1e8,
                                              poisson, wrinkling=True)
        cap = build_membrane_elements(self.nodes, np.vstack([self.triangles[n_wall:], inner]),
                                      THICKNESS, CAP_ET / THICKNESS, poisson, name="cap",
                                      wrinkling=False)
        pressure_set = build_pressure_elements(self.nodes, self.triangles, pressure, closed=False)
        self.model = StructuralModel(self.nodes, [self.fabric, cap, pressure_set],
                                     fixed_translation_nodes=list(root))
        area = 2.0 * np.pi * radius * L_TUBE
        self.solver = MinimumEnergySolver(
            self.model, tolerance=1e-10, max_iterations=3000,
            force_tolerance=1e-6 * pressure * area / len(self.nodes),
        )

    def with_stiffness(self, et):
        fabric = self.fabric.with_param_column(
            "youngs_modulus", np.full(self.fabric.n_elements, et / THICKNESS))
        return self.model.replaced(fabric), fabric

    def forces(self, load):
        forces = np.zeros_like(self.nodes)
        forces[self.load_ring, 0] = load / len(self.load_ring)
        return forces

    def run(self, et, loads, seed=None, keep_states=()):
        """Inflate, then step through ``loads``. Stops at the first unconverged step.

        Returns the deflections at the load ring and the tip ring (NaN past a
        failure), the inflated state, the states at ``keep_states`` and the
        per-step solve times and iterations.
        """
        model, fabric = self.with_stiffness(et)
        started = time.perf_counter()
        inflated = self.solver.solve(np.zeros_like(self.nodes), state=seed, model=model)
        inflate_time = time.perf_counter() - started
        reference = inflated.state.positions
        state = inflated.state
        at_load = np.full(len(loads), np.nan)
        at_tip = np.full(len(loads), np.nan)
        kept, times, iterations = {}, [], []
        for k, load in enumerate(loads):
            started = time.perf_counter()
            solution = self.solver.solve(self.forces(load), state=state, model=model)
            times.append(time.perf_counter() - started)
            iterations.append(solution.iterations)
            if not solution.converged:
                break
            state = solution.state
            x = state.positions
            at_load[k] = (x[self.load_ring, 0] - reference[self.load_ring, 0]).mean()
            at_tip[k] = (x[self.tip_ring, 0] - reference[self.tip_ring, 0]).mean()
            if any(np.isclose(load, kept_load) for kept_load in keep_states):
                kept[float(load)] = x.copy()
        return dict(at_load=at_load, at_tip=at_tip, inflated=inflated.state, reference=reference,
                    kept=kept, fabric=fabric, inflate_time=inflate_time,
                    step_time=np.array(times), iterations=np.array(iterations))


def load_path(d, p_bar, measured_loads, upper=0.98):
    """The measured loads plus sub-steps up to ``upper`` of the collapse load."""
    grid = np.linspace(0.02, upper, 40) * collapse_load(d, p_bar)
    return np.unique(np.concatenate([grid, measured_loads]))


# ---------------------------------------------------------------------------
# Workers (top level, so they pickle on Windows)
# ---------------------------------------------------------------------------


def grid_worker(args):
    d, p_bar, measured_loads, n_around = args
    tube = MembraneTube(d, p_bar, n_around)
    loads = load_path(d, p_bar, measured_loads)
    at_load, at_tip, seed = [], [], None
    started = time.perf_counter()
    for et in ET_GRID[::-1]:  # stiff to soft, each seeded by the previous inflation
        result = tube.run(et, loads, seed=seed)
        seed = result["inflated"]
        at_load.append(result["at_load"])
        at_tip.append(result["at_tip"])
        print(f"  grid d={d} p={p_bar}: Et {et / 1e3:6.1f} kN/m done "
              f"({time.perf_counter() - started:.0f} s)", flush=True)
    return (d, p_bar), dict(loads=loads, at_load=np.array(at_load[::-1]), at_tip=np.array(at_tip[::-1]))


def final_worker(args):
    d, p_bar, et, measured_loads, n_around, poisson, keep = args
    tube = MembraneTube(d, p_bar, n_around, poisson)
    loads = load_path(d, p_bar, np.concatenate([measured_loads, keep]))
    result = tube.run(et, loads, keep_states=keep)
    out = dict(loads=loads, at_load=result["at_load"], at_tip=result["at_tip"],
               n_nodes=len(tube.nodes), n_triangles=len(tube.triangles),
               inflate_time=result["inflate_time"], step_time=np.median(result["step_time"]),
               iterations=np.median(result["iterations"]),
               inflated_radius=float(np.linalg.norm(result["reference"][tube.load_ring, :2], axis=1).mean()))
    if keep:
        out.update(kept=result["kept"], reference=result["reference"], triangles=tube.triangles,
                   regimes={load: membrane_regimes(x, result["fabric"])["regime"]
                            for load, x in result["kept"].items()},
                   load_ring=tube.load_ring, n_around=n_around,
                   reference_regimes=membrane_regimes(result["reference"], tube.with_stiffness(et)[1])["regime"])
    return (d, p_bar, n_around, poisson), out


def collapse_worker(args):
    d, p_bar, et, fractions, keep = args
    tube = MembraneTube(d, p_bar)
    loads = np.asarray(fractions) * collapse_load(d, p_bar)
    result = tube.run(et, loads, keep_states=[f * collapse_load(d, p_bar) for f in keep])
    return dict(loads=loads, at_load=result["at_load"], kept=result["kept"], reference=result["reference"],
                triangles=tube.triangles, load_ring=tube.load_ring,
                regimes={load: membrane_regimes(x, result["fabric"])["regime"] for load, x in result["kept"].items()})


# ---------------------------------------------------------------------------
# Identification
# ---------------------------------------------------------------------------


def interpolator(grid_entry, reading, measured_loads):
    """Model deflection at the measured loads as a smooth function of ``E t``."""
    columns = np.searchsorted(grid_entry["loads"], measured_loads)
    values = grid_entry[reading][:, columns]
    log_grid = np.log(ET_GRID)

    def at(et):
        out = np.full(len(columns), np.nan)
        for k in range(len(columns)):
            finite = np.isfinite(values[:, k])
            if finite.all():
                out[k] = CubicSpline(log_grid, values[:, k])(np.log(et))
            elif finite.sum() >= 2 and ET_GRID[finite].min() <= et <= ET_GRID[finite].max():
                out[k] = np.interp(np.log(et), log_grid[finite], values[finite, k])
        return out

    return at


def identify(data, grid, reading, keys):
    """Least-squares ``E t`` on the pre-wrinkling points of ``keys``, tubes weighted equally."""
    terms = []
    for key in keys:
        measured = data[key]
        pre = measured[:, 1] < wrinkling_load(*key)
        model = interpolator(grid[key], reading, measured[pre, 1])
        spread = np.ptp(measured[:, 0])
        terms.append((model, measured[pre, 0], spread))

    def objective(log_et):
        total = 0.0
        for model, deflection, spread in terms:
            residual = model(np.exp(log_et)) - deflection
            if not np.isfinite(residual).all():
                return 1e6  # an unconverged pre-wrinkling point is a failure, not a gap
            total += np.mean(residual**2) / spread**2
        return total / len(terms)

    best = minimize_scalar(objective, bounds=(np.log(ET_GRID[0]), np.log(ET_GRID[-1])),
                           method="bounded", options={"xatol": 1e-4})
    return float(np.exp(best.x)), float(np.sqrt(best.fun))


def rms_relative(model, measured, mask):
    """rms(model - measured) / range of the series, over ``mask`` and finite model values."""
    keep = mask & np.isfinite(model)
    if not keep.any():
        return np.nan
    return float(np.sqrt(np.mean((model[keep] - measured[keep, 0]) ** 2)) / np.ptp(measured[:, 0]))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def project(x, tilt=np.radians(25.0)):
    """Side view: tube axis right, load (+x) down, from ``tilt`` below; with depth."""
    h, v, w = x[..., 2], -x[..., 0], x[..., 1]
    return (np.stack([h, v * np.cos(tilt) - w * np.sin(tilt)], -1),
            v * np.sin(tilt) + w * np.cos(tilt))


def draw_mesh(axes, positions, triangles, regimes, n_around):
    corners, depth = project(positions[triangles])
    order = np.argsort(-depth.mean(axis=1))  # far faces first
    regimes = np.append(regimes, np.full(n_around, TAUT))  # the wall's regimes; the cap is solid
    faces = [TAUT_FACE if regimes[k] == TAUT else REGIME_COLOUR[int(regimes[k])] for k in order]
    axes.add_collection(PolyCollection(corners[order], facecolors=faces,
                                       edgecolors="#555555", linewidths=0.15))
    axes.axvline(0.0, color="k", linewidth=4)
    axes.set_aspect("equal")
    return int(np.isin(regimes[:-n_around], [WRINKLED, SLACK]).sum())


def figure_curves(data, final, et, et_tip):
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    for ax, key in zip(axes.flat, SERIES):
        d, p_bar = key
        measured = data[key]
        pre = measured[:, 1] < wrinkling_load(*key)
        run = final[(d, p_bar, N_AROUND, POISSON)]
        ok = np.isfinite(run["at_load"])
        loads = np.linspace(0.0, 0.995 * collapse_load(*key), 200)
        ax.plot(1e3 * measured[pre, 0], measured[pre, 1], "o", color=COLOURS["measured"], ms=4.5,
                label=r"measured, used for $Et$")
        ax.plot(1e3 * measured[~pre, 0], measured[~pre, 1], "o", mfc="none", color=COLOURS["measured"],
                ms=4.5, label="measured, predicted")
        ax.plot(np.r_[0, 1e3 * run["at_load"][ok]], np.r_[0, run["loads"][ok]], "-", color=COLOURS["membrane"],
                lw=2, label=f"Billow membrane tube, $Et$ = {et / 1e3:.0f} kN/m")
        ax.plot(1e3 * beam_deflection(d, p_bar, loads), loads, "-", color=COLOURS["beam"], lw=1.3,
                label="Billow beam, InflatableTubeLaw")
        ax.plot(1e3 * fit_deflection(d, p_bar, loads), loads, "--", color=COLOURS["fit"], lw=1.2,
                label="Breukels' fit (calibrated on these data)")
        for level, style, text in ((wrinkling_load(*key), ":", r"$p\pi R_0^3/2L$"),
                                   (collapse_load(*key), "-.", r"$p\pi R_0^3/L$")):
            ax.axhline(level, color="0.45", linestyle=style, linewidth=1)
            ax.text(2, level, " " + text, va="bottom", fontsize=8, color="0.35")
        ax.set_xlim(0, 135)
        ax.set_ylim(0, 1.12 * max(collapse_load(*key), measured[:, 1].max()))
        ax.set_title(f"d = {100 * d:.0f} cm, p = {p_bar} bar", fontsize=10)
        ax.set_xlabel("deflection at the load point [mm]")
        ax.set_ylabel("load at 1.0 m [N]")
    axes.flat[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    figure.suptitle(f"Breukels (2011) cantilever tubes: one $Et$ from the pre-wrinkling points "
                    f"(tip reading would give {et_tip / 1e3:.0f} kN/m)", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def figure_mesh(run, key, loads):
    figure, axes = plt.subplots(len(loads), 1, figsize=(11.0, 2.6 * len(loads) + 0.8), sharex=True)
    reference = run["reference"]
    radius = 0.5 * key[0]
    for ax, load in zip(axes, loads):
        stored = min(run["kept"], key=lambda kept: abs(kept - load)) if load > 0 else None
        x = run["kept"][stored] if stored is not None else reference
        regimes = run["regimes"][stored] if stored is not None else run["reference_regimes"]
        n_bad = draw_mesh(ax, x, run["triangles"], regimes, run["n_around"])
        deflection = (x[run["load_ring"], 0] - reference[run["load_ring"], 0]).mean()
        ax.set_xlim(-0.03, 1.23)
        ax.set_ylim(-radius - 0.13, radius + 0.03)
        ax.set_title(f"F = {load:.1f} N ({load / wrinkling_load(*key):.2f} of the wrinkling load): "
                     f"deflection {1e3 * deflection:.0f} mm, {n_bad} wall triangles wrinkled or slack",
                     fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("along the tube [m]; true scale, seen from 25 deg below; black bar: clamp")
    figure.legend(handles=[Patch(color=TAUT_FACE, label="taut"),
                           Patch(color=REGIME_COLOUR[WRINKLED], label="wrinkled"),
                           Patch(color=REGIME_COLOUR[SLACK], label="slack")],
                  loc="lower center", ncol=3, frameon=False)
    figure.suptitle(f"Membrane tube, d = {100 * key[0]:.0f} cm, p = {key[1]} bar", fontsize=11)
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    return figure


def figure_collapse(run, key, keep):
    figure = plt.figure(figsize=(12.5, 8.5))
    grid = figure.add_gridspec(len(keep), 2, width_ratios=(1.0, 2.0))
    left = figure.add_subplot(grid[:, 0])
    ok = np.isfinite(run["at_load"])
    left.plot(1e3 * np.r_[0, run["at_load"][ok]], np.r_[0, run["loads"][ok]] / collapse_load(*key),
              "o-", color=COLOURS["membrane"], ms=3)
    left.axhline(1.0, color="0.4", linestyle="-.", linewidth=1)
    left.axhline(0.5, color="0.5", linestyle=":", linewidth=1)
    left.set_xlabel("deflection at the load point [mm]")
    left.set_ylabel(r"load / $(p\pi R_0^3/L)$")
    reference = run["reference"]
    for k, fraction in enumerate(keep):
        ax = figure.add_subplot(grid[k, 1])
        load = min(run["kept"], key=lambda kept: abs(kept - fraction * collapse_load(*key)))
        x = run["kept"][load]
        draw_mesh(ax, x, run["triangles"], run["regimes"][load], N_AROUND)
        deflection = (x[run["load_ring"], 0] - reference[run["load_ring"], 0]).mean()
        ax.set_xlim(-0.03, 1.23)
        ax.set_ylim(-0.85, 0.12)
        ax.set_title(f"{fraction:.2f} of the collapse load: deflection {1e3 * deflection:.0f} mm", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"Through collapse, d = {100 * key[0]:.0f} cm, p = {key[1]} bar: "
                    "the post-collapse kink is a crease a few rows wide, so its shape is mesh-dependent",
                    fontsize=10.5)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def grid_cache(output_dir: Path, data, workers: int, rerun: bool):
    path = output_dir / f"breukels_tube_bending_grid_n{N_AROUND}_rigidcap.npz"
    if path.exists() and not rerun:
        stored = np.load(path)
        if np.allclose(stored["et_grid"], ET_GRID):
            print(f"  E t grid from {path}")
            return {key: dict(loads=stored[f"loads_{i}"], at_load=stored[f"at_load_{i}"],
                              at_tip=stored[f"at_tip_{i}"]) for i, key in enumerate(SERIES)}
    started = time.perf_counter()
    with Pool(min(workers, len(SERIES))) as pool:
        grid = dict(pool.map(grid_worker, [(d, p, data[(d, p)][:, 1], N_AROUND) for d, p in SERIES]))
    print(f"  E t grid ({len(ET_GRID)} values x {len(SERIES)} tubes): {time.perf_counter() - started:.0f} s")
    arrays = {"et_grid": ET_GRID}
    for i, key in enumerate(SERIES):
        arrays.update({f"loads_{i}": grid[key]["loads"], f"at_load_{i}": grid[key]["at_load"],
                       f"at_tip_{i}": grid[key]["at_tip"]})
    np.savez(path, **arrays)
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun", action="store_true", help="recompute the cached E t grid")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-title", action="store_true",
                        help="drop figure titles (for a paper, where the caption carries them)")
    arguments = parser.parse_args()
    if arguments.no_title:
        import matplotlib.figure
        matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data()

    # 1. E t, on the pre-wrinkling points.
    grid = grid_cache(arguments.output_dir, data, arguments.workers, arguments.rerun)
    et, misfit = identify(data, grid, "at_load", SERIES)
    et_tip, misfit_tip = identify(data, grid, "at_tip", SERIES)
    per_tube = {key: (identify(data, grid, "at_load", [key])[0], identify(data, grid, "at_tip", [key])[0])
                for key in SERIES}
    leave_out = {key: identify(data, grid, "at_load", [k for k in SERIES if k != key])[0] for key in SERIES}
    print(f"\n  E t, load-point reading: {et / 1e3:.1f} kN/m (rms {misfit:.3f} of the range)")
    print(f"  E t, tip reading:        {et_tip / 1e3:.1f} kN/m (rms {misfit_tip:.3f} of the range)")

    # 2. Final runs at the identified E t, plus the mesh and Poisson checks and the collapse.
    key_mesh, key_check = (0.18, 0.4), (0.13, 0.3)
    keep = [0.0, wrinkling_load(*key_mesh), float(data[key_mesh][-1, 1])]
    jobs = [(d, p, et, data[(d, p)][:, 1], N_AROUND, POISSON, keep[1:] if (d, p) == key_mesh else [])
            for d, p in SERIES]
    jobs += [(*key_check, et, data[key_check][:, 1], n, POISSON, []) for n in MESH_CHECK if n != N_AROUND]
    jobs += [(*key_check, et, data[key_check][:, 1], N_AROUND, nu, []) for nu in POISSON_CHECK if nu != POISSON]
    collapse_fractions = np.r_[np.linspace(0.05, 0.9, 18), 0.95, 0.98, 0.99, 1.0, 1.01, 1.02, 1.04, 1.06]
    collapse_keep = (0.9, 0.99, 1.06)
    started = time.perf_counter()
    with Pool(arguments.workers) as pool:
        collapse_job = pool.apply_async(collapse_worker, ((*key_mesh, et, collapse_fractions, collapse_keep),))
        final = dict(pool.map(final_worker, jobs))
        collapse = collapse_job.get()
    print(f"  final, check and collapse runs: {time.perf_counter() - started:.0f} s")

    # 3. Numbers.
    print(f"\n  {'tube':>13} {'Et load':>8} {'Et tip':>7} {'Et LOO':>7} | {'membrane pre':>12} {'post':>6} "
          f"{'LOO post':>8} | {'beam pre':>8} {'post':>6} | {'fit (cal.)':>10} | {'F_coll/pπR0³/L':>14} "
          f"{'nodes':>6} {'step s':>6}")
    for key in SERIES:
        d, p_bar = key
        measured = data[key]
        pre = measured[:, 1] < wrinkling_load(*key)
        run = final[(d, p_bar, N_AROUND, POISSON)]
        at_measured = run["at_load"][np.searchsorted(run["loads"], measured[:, 1])]
        loo_model = interpolator(grid[key], "at_load", measured[:, 1])(leave_out[key])
        beam = beam_deflection(d, p_bar, measured[:, 1])
        fit = fit_deflection(d, p_bar, measured[:, 1])
        print(f"  d={100 * d:.0f} p={p_bar:.1f} bar {per_tube[key][0] / 1e3:8.0f} {per_tube[key][1] / 1e3:7.0f} "
              f"{leave_out[key] / 1e3:7.0f} | {rms_relative(at_measured, measured, pre):12.3f} "
              f"{rms_relative(at_measured, measured, ~pre):6.3f} {rms_relative(loo_model, measured, ~pre):8.3f} | "
              f"{rms_relative(beam, measured, pre):8.3f} {rms_relative(beam, measured, ~pre):6.3f} | "
              f"{rms_relative(fit, measured, np.ones_like(pre)):10.3f} | "
              f"{measured[-1, 1] / collapse_load(*key):14.2f} {run['n_nodes']:6d} {run['step_time']:6.2f}")
    print("  (errors: rms deflection error / measured deflection range; 'pre' = below p pi R0^3/2L, fitted;"
          " 'post' = predicted; LOO = E t from the other three tubes)")

    check = data[key_check]
    probe = np.array([0.5 * wrinkling_load(*key_check), 0.9 * collapse_load(*key_check)])
    base = np.interp(probe, final[(*key_check, N_AROUND, POISSON)]["loads"],
                     final[(*key_check, N_AROUND, POISSON)]["at_load"])
    for n in MESH_CHECK:
        run = final[(*key_check, n, POISSON)]
        values = np.interp(probe, run["loads"], run["at_load"])
        print(f"  mesh {n:2d} round: deflection at {probe[0]:.1f} N / {probe[1]:.1f} N = "
              f"{1e3 * values[0]:.2f} / {1e3 * values[1]:.2f} mm ({values[0] / base[0] - 1:+.3f} / "
              f"{values[1] / base[1] - 1:+.3f} vs {N_AROUND})")
    for nu in POISSON_CHECK:
        run = final[(*key_check, N_AROUND, nu)]
        values = np.interp(probe, run["loads"], run["at_load"])
        print(f"  nu = {nu:.2f}: {values[0] / base[0] - 1:+.3f} / {values[1] / base[1] - 1:+.3f} vs nu = {POISSON}")
    gaps = beam_fe_check(*key_check)
    print(f"  beam FE (20 el.) vs quadrature at F/D = 0.3/0.6/0.9: {', '.join(f'{g:+.1e}' for g in gaps)}")
    plateau = collapse["loads"][np.isfinite(collapse["at_load"])]
    print(f"  collapse run d=18 p=0.4: last converged load {plateau[-1] / collapse_load(*key_mesh):.2f} p pi R0^3/L")

    # 4. Figures.
    figures = {
        "breukels_tube_bending": figure_curves(data, final, et, et_tip),
        "breukels_tube_mesh": figure_mesh(final[(*key_mesh, N_AROUND, POISSON)], key_mesh, keep),
        "breukels_tube_collapse": figure_collapse(collapse, key_mesh, collapse_keep),
    }
    for name, figure in figures.items():
        target = arguments.output_dir / f"{name}.png"
        figure.savefig(target, dpi=150)
        print(f"  -> {target}")
        if not arguments.show:
            plt.close(figure)
    if arguments.show:
        plt.show()


if __name__ == "__main__":
    main()
