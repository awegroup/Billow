# Validation

Every benchmark below is measured against a reference **outside this code** — an
exact solution, a boundary-value problem solved to at least 1e-8, published values, or a
physical measurement. None is a stored regression of Billow's own output.

```sh
python validation/run_validation_benchmarks.py            # all beam cases
python validation/run_validation_benchmarks.py --case rollup --show
python validation/run_pressure_benchmarks.py              # inflated membranes
python validation/run_breukels_tube_bending.py           # membrane tubes vs Breukels' cantilevers
python validation/run_hanging_validation.py               # the measured kite
python validation/run_hanging_shape_comparison.py         # its 3D shape vs the markers
python validation/plot_hanging_validation.py              # the hanging-kite figures
```

## Large-rotation beam benchmarks

| benchmark | reference | Billow |
|---|---|---|
| Euler elastica, $\alpha$ up to 10 | exact BVP solution | 1e-4 … 1.1e-3 $L$ at 40 elements |
| Roll-up under $M = 2\pi EI/L$ | exact closed circle | 1.13e-1 / 3.16e-2 / 8.14e-3 $L$ at 10/20/40 elements — **O(h²)** |
| Bathe & Bolourchi 45° bend | published tip displacement | within the spread between published values, 0.2% on the magnitude |
| Inflatable tube, pure end moment | the fitted moment–curvature law | 0.06% bending, 1.5% torsion |

The roll-up case is the sharpest of the three: the exact answer is a closed
circle, so the error is the gap between the tip and the root and there is
nothing to look up. Convergence is second order and **independent of the load
stepping**, which is the property that says the rotation handling is right
rather than merely tuned.

## Inflated membranes

The uniform-pressure potential $-pV$ (see
[Element library](elements.md#uniform-pressure)), checked against closed forms
and a boundary-value solution:

| benchmark | reference | Billow |
|---|---|---|
| Vertex-transitive polyhedra (tetrahedron, octahedron, icosahedron) | the symmetric critical point: uniform scaling, $A_0 t E (\lambda^2-1)/(1-\nu) = 3 p V_0 \lambda$ | exact, 4e-14 relative |
| SVK balloon (icosphere) | continuum sphere, $\lambda^2 - a\lambda - 1 = 0$, $a = pR_0(1-\nu)/Et$ | 1.27e-3 / 3.34e-4 / 8.27e-5 / 2.05e-5 at levels 1–4 — **O(h²)** (ratios 3.81, 4.03, 4.05) |
| Hencky clamped disk, $pa/Eh = 10^{-4}$ | Föppl–von Kármán membrane BVP (`solve_bvp`, $\nu = 0.3$): $w_0/a = 0.65344\,(pa/Eh)^{1/3}$ | 2.8e-3 / 9.2e-4 / 5.4e-4 relative at 8 / 16 / 24 rings, from above |
| Hencky radial stress resultant | BVP: $N_r = 0.4311$ at the centre, $0.3330$ at the rim, $\times Eh\,(pa/Eh)^{2/3}$ | 0.4312 at the centre from the membrane's own Green strains, 24 rings |
| Cylinder between rigid rings, $L/R = 4$ and 8 | plane-strain hoop stretch $\lambda_\theta^2 - 1 = 2pR(1-\nu^2)/Et$ away from the ends | 1.7e-5 relative at mid-length; a boundary layer of about $0.26\,R$ at each ring (a figure, not an assertion) |
| Clamped inflated tube, tip load at 0.2 of the wrinkling load | Le van & Wielgosz inflated beam, $\delta = FL^3/3(EI + pI/S) + FL/(P + kGS)$, $P = p\pi R^2$, $k = 1/2$, on the inflated $R$ and $L$ | +2.91% / +2.32% / +1.95% / +1.75% / +1.79% at 16 / 24 / 32 / 48 / 64 elements around, settling about 1.8% soft (table below) |

The textbook Hencky constant 0.662 is the uncorrected series value; the BVP is
the reference here. The disk converges from above, and the Hencky coefficient
drifts upward with $pa/Eh$ beyond about $10^{-3}$, where finite strain leaves
the small-strain FvK theory rather than the discretisation.

The inflated tube is the bending case the kite's tubes need.
$R = 0.1$ m, $L = 1$ m, $p = 0.3$ bar, $Et = 150$ kN/m, $\nu = 0.3$, root ring
pinned, the end closed by a rigid cap, the load on the end ring;
tip-deflection error against Le van & Wielgosz, read at the end ring
(positive: the membrane tube is softer than the beam theory):

| elements around | 8 | 12 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|
| quads split along **alternating** diagonals (used) | +3.85% | +3.15% | +2.91% | +2.32% | +1.95% | +1.75% | +1.79% |
| every quad split along the **same** diagonal | −4.36% | −2.25% | −1.25% | −0.20% | +0.34% | +0.96% | +1.31% |

Both triangulations converge to the same limit: the membrane tube settles
**about 1.8% softer** than the beam theory, which is itself approximate (and
the clamp holds the root ring at its built radius). Alternating diagonals get
there faster and from one side; one diagonal direction approaches from the
stiff side and is still 0.5% short at 64 around.

The cap matters for the reading. A plain fabric fan inflates into a cone
several centimetres deep, and taking the length or the deflection at its apex
instead of at the end ring biases the comparison by several percent in
opposite directions. An earlier version of this table did that and reported a
spurious 1% agreement. `tests/test_inflated_tube.py` pins 2–4% at 16 around,
1.5–3% at 24, and that the error falls between them. Carried past
$p\pi R^3/2L$, the same tube leaves the linear theory where it starts to
wrinkle:

![Membrane tube against Le van & Wielgosz](img/pressure_tube.png)

A balloon's pressure sweep runs on **one solver build**: `pressure` is a
parameter column, changed through `with_param_column`.

## Membrane tubes against Breukels' cantilever tests

`InflatableTubeLaw` is a fit to Breukels' (2011) bending tests: Dacron/TPU
tubes of 13 and 18 cm, 1.2 m long, clamped, loaded by a weight hung at 1.0 m.
His Fig. 4.9 measurements are vendored (digitised from the figure's vector
paths) under `validation/data/breukels_tube_bending/`. Here the same tubes are
modelled with **no bending law at all**: a wrinkling CST membrane closed by a
rigid cap (a closed bipyramid: a plain fabric fan inflates into a cone) and
loaded by the pressure potential $-pV$, 32 elements around,
alternating diagonals, root ring pinned at the built radius, load spread over
the 1.0 m ring. Bending stiffness, wrinkling and collapse come out of the
membrane.

The thesis gives no $Et$ for the laminate, so one value is identified by least
squares on the measured points **below the wrinkling load** $p\pi R_0^3/2L$
only, shared by all four tubes. Everything past wrinkling is a prediction.

| | identified $Et$ |
|---|---|
| all four tubes, deflection read at the load point (as the fit does) | **155 kN/m** |
| same, if the laser read the tube end, 0.2 m further out | 202 kN/m |
| each tube alone: d13/0.3, d13/0.5, d18/0.2, d18/0.4 bar | 153, 190, 108, 147 kN/m |
| leave one out (from the other three) | 156, 138, 166, 158 kN/m |

RMS deflection error as a fraction of each tube's measured deflection range,
before (fitted) and after (predicted) the wrinkling load:

| tube | membrane, pre | membrane, post | beam (`InflatableTubeLaw`), pre / post | Breukels' fit (calibrated on these data) | last measured load / $p\pi R_0^3/L$ |
|---|---|---|---|---|---|
| d 13 cm, 0.3 bar | 0.005 | 0.074 | 0.036 / 0.105 | 0.033 | 0.88 |
| d 13 cm, 0.5 bar | 0.074 | 0.129 | 0.030 / 0.090 | 0.021 | 0.77 |
| d 18 cm, 0.2 bar | 0.101 | 2.33 | 0.072 / 0.177 | 0.044 | 1.03 |
| d 18 cm, 0.4 bar | 0.023 | 0.121 | 0.059 / 0.158 | 0.044 | 0.82 |

![Breukels' four tubes: measured, membrane, beam and fit](img/breukels_tube_bending.png)

What it shows:

- **One physical number reproduces the linear range**, to 0.5–10% of the
  range. On the same tubes the fit's $EI_0$, inverted through
  $EI = Et\,\pi r^3$, corresponds to 186, 227, 151 and 204 kN/m: 19–40% above
  the membrane's per-tube values, and the beam route, which shares that slope,
  lies above the measured points below wrinkling, off by 3–7% of the range. Fit and fabric differ on
  Breukels' own tubes by tens of percent, not by a factor of three.
- **The softening past wrinkling is predicted**, within 7–13% of the range on
  three tubes, with nothing fitted there.
- **Collapse is an outcome, and it comes too late.** Driven on, the membrane
  tube plateaus at about $p\pi R_0^3/L$ and then kinks at the root (below).
  The last load each test tube carried before collapsing was 0.88, 0.77, 1.03
  and 0.82 of that, so on three tubes the model overpredicts the collapse
  load, by up to 14–30%. On d18/0.2 bar the model jumps to a collapsed shape
  before the last measured load (1.03), so the post-wrinkling error there
  (2.33) is the jump, not a slope. The kink is a crease a few element rows
  wide, so its shape, and the collapse load itself, are not mesh-converged.
- **One $Et$ does not fit all four.** Per tube it runs from 108 to 190 kN/m,
  rising with pressure: consistent with a woven fabric that stiffens under
  pretension, which an isotropic linear membrane cannot represent.

![The membrane tube driven through collapse](img/breukels_tube_collapse.png)

Checks: at 24 / 48 elements around the deflection of d13/0.3 bar moves by
+0.9% / −0.8% at half the wrinkling load and +2.4% / −1.4% at 0.9 of the
collapse load, against 32; Poisson's ratio 0.1–0.45 moves it by at most 0.5%.
The beam curve is a closed-form quadrature of `InflatableTubeLaw` on a 1 m
cantilever, checked against a 20-element `InflatableBeamKernel` solve to
0.2% / 0.6% / 3.1% at $F/D$ = 0.3 / 0.6 / 0.9.

## Comparison with an external code

Installing the optional comparison dependency adds a `kite_fem` / `pyfe3d`
column to the beam tables:

```sh
pip install -e .[compare]
```

Its absence removes a column, never an assertion — every reference above stands
on its own.

Two things that comparison required, both worth knowing before running one:

!!! warning "An absolute identity stiffness is a kite-scale tuning constant"
    `FEM_structure.solve` defaults to `I_stiffness=25`, an **absolute** N/m
    added to every DOF of the tangent. On these slender benchmark beams
    $EI/L^3$ is 10 N/m, so the default is larger than the structure and the
    solve stalls at a residual of 20 N. The benchmarks run it at zero — the
    setting that works, not the shipped default.

!!! note "Matching properties is not the same as matching formulations"
    `kite_fem`'s beam matches linear theory to 0.02% below about one degree of
    rotation, so the property matching is right. Its error is purely
    rotation-driven and **mesh independent**, which places it in the
    formulation rather than in the discretisation — it grows with refinement on
    the roll-up case (5.9e-2 → 1.71e-1 → 2.32e-1 $L$ at 10/20/40 elements).

## Element-level tests

| file | what it asserts |
|---|---|
| `test_rotations.py` | Cayley round trips and the half-angle identity |
| `test_cable.py` | Hooke parity, the slack cut, pulley tension equalisation, `line_tensions` |
| `test_wireframe.py` | line-system statics, state carried across solves, actuation without a rebuild |
| `test_beam.py` | objectivity, O(h²) convergence to Timoshenko, no shear locking, torsion vs `GJ`, pre-curved members stress-free |
| `test_membrane.py` | analytic SVK, the three wrinkling branches, flat-plate inflation, mesh convergence, scale |
| `test_energy.py` | **mapped assembly vs a naive per-element sum** — the key test of the design — and `internal_load` vs finite differences |
| `test_inflatable.py` | the energy integrates the fitted moment; pure end-moment solves land on the fitted curve; collapse reporting |
| `test_symmetry.py` | pairing and equalities; frames transported through junctions break mirror symmetry, `mirror_frames` restores it to roundoff |
| `test_benchmarks.py` | roll-up vs the exact circle, Bathe & Bolourchi 45° bend |
| `test_hanging_kite.py` | the measured-kite model builds, the length extractor reproduces the reference results exactly, and the shape fit recovers markers placed on the model's own surface |
| `test_inflated_tube.py` | a pressurised membrane tube in bending onto Le van & Wielgosz's inflated beam below wrinkling, within 2–4% at 16 and 1.5–3% at 24 elements around, the error falling between them |
| `test_pressure.py` | enclosed volume and the $-pV$ gradient against the lumped $pA\mathbf{n}/3$ force; zero resultant and moment on a closed surface; origin dependence confined to the rim of an open one; polyhedra inflate by the exact discrete stretch; icosphere onto the SVK sphere at O(h²); pinned disk onto the Hencky BVP; the lagged lumped load reaches the potential's fixed point; a pressure ramp on one build |

Tests assert against closed-form solutions and convergence orders, never against
stored solver output. A test that pins today's numbers cannot tell you the
physics changed.

## Validation against a measured kite

The TU Delft V3 kite hangs upside down in a hangar from a bar, with no
aerodynamic loading, and the deformed shape is measured by stereoscopic camera.
Under self-weight alone the span falls from **8.305 m as built to 4.867 m** — a
41% closure, with every trailing-edge segment shortening 26–43%. That closure is
the deformation the dataset really tests.

Ten load cases combine two inflation pressures with a mid-span point load and a
tip-spreading load. Twelve lengths are measured off each deformed shape.

The model is rebuilt from the reference solver's own assembled model, so nodes,
connectivity, rest lengths, stiffnesses and tube diameters transfer with no
re-interpretation. **Only the canopy changes:**

| | canopy |
|---|---|
| reference | 721 noncompressive springs on a 29 × 8 grid |
| Billow | 392 wrinkling CST membrane triangles on the same grid |

Everything else — 46 bridle cables, 14 pulleys, 98 inflatable tube beams — is
element-for-element the same. That is deliberate: it makes the difference
between the two answers attributable to the canopy formulation alone.

!!! warning "Defects found in the stored reference model"
    Working through this case surfaced three problems in the published model,
    all documented in
    [`validation/data/hanging_validation/README.md`](https://github.com/awegroup/Billow/blob/main/validation/data/hanging_validation/README.md)
    and at length in the [technical document](billow.pdf):

    - **The anchor is connected to nothing.** Node 0 is flagged fixed but
      appears in no spring, pulley or beam, and seven further bridle nodes are
      orphaned with it. Anything solving this file must supply a suspension.
      The thesis explains why: the bridle was adapted to fit the hangar height,
      and the kite hangs from a **1650 mm bar**, not a point.
    - **Bridle lengths disagree with the thesis.**
    - **The reference beams converge far softer than their own law.**

### The shape, against 3D markers

Twelve lengths reduce to six independent numbers, none of them a height or a
chordwise measure, so they cannot decide a shape. Haanen's photogrammetry
markers can: 60–76 three-dimensional points per case on the leading edge, the
struts and the canopy, vendored under `validation/data/hanging_validation/markers/`.

Every model gets its own rigid best fit to the markers — rotation and
translation, never scale — and is scored by the RMS distance from each tube
marker to the tube *surface*. The canopy markers take no part in the fit and
are scored against the canopy surface as an independent check. The undeformed
kite is scored the same way, as the null model.

| mean over ten cases | point-to-surface RMS |
|---|---|
| as built (null model) | 403 mm |
| Billow, fitted tube law | 314 mm |
| `kite_fem`, published states | 242 mm |
| Billow, tube law × 0.36 | 124 mm |

On the tip-load cases every model, and the undeformed kite, lands within about
10 mm of the others: those cases cannot tell models apart. The span and length
comparison is still produced, so the published numbers can be reproduced.

See the [technical document](billow.pdf) for the case-by-case shape figures,
the centre-load cases that neither code reproduces, and the scaled tube law,
which is reported as an identification and not adopted.
