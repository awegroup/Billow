# Breukels (2011): inflated-tube cantilever bending tests

Measured load–deflection points of the inflated test beams behind the
inflatable-tube law in Billow (`InflatableTubeLaw`, the `C1`–`C19` fits),
read from Fig. 4.9 of

> J. Breukels, *An engineering methodology for kite design*, PhD thesis,
> Delft University of Technology, 2011.
> <https://resolver.tudelft.nl/uuid:cdece38a-1f13-47cc-b277-ed64fdda7cdf>

Used by [`validation/run_breukels_tube_bending.py`](../../run_breukels_tube_bending.py).

## The test (thesis Sec. 4.4.3, Fig. 4.8)

* Three beams, diameters 8, 13 and 18 cm. Outer layer Polyant Dimension Dacron
  (170 g/m²), inner bladder 100 µm thermoplastic polyurethane (Table H.3). The
  thesis gives no stiffness or thickness for the laminate; a 1 mm PVC-coated
  polyester tube is described as "twice as thick as the Dacron/TPU material".
* 1.20 m long, clamped at one end (a bolted end plate in the photo of Fig. 4.8),
  loaded by weights hung from a strap at **1.0 m** from the clamp.
* Load from a load cell, deflection "of the tip" by a laser sensor. Where the
  laser pointed is not stated; the fit treats the beam as 1 m long, which reads
  the deflection at the load point. The two differ by the rotation of the
  unloaded 0.2 m overhang (about 30% for a linear cantilever), so the
  validation script reports both.
* Gauge pressure held by a calibrated manometer and a release valve, constant
  to 10–15 Pa.
* The last point of each series is the largest load carried before collapse.

## `breukels_fig49.csv`

| column | unit | |
|---|---|---|
| `diameter_m` | m | tube diameter |
| `pressure_bar` | bar | gauge pressure |
| `deflection_mm` | mm | deflection as measured (load point or tip, see above) |
| `load_N` | N | load hung at 1.0 m |

| d [cm] | p [bar] | points | last point (collapse) |
|---|---|---|---|
| 13 | 0.3 | 20 | 77.0 mm, 22.8 N |
| 13 | 0.5 | 28 | 83.6 mm, 33.2 N |
| 18 | 0.2 | 14 | 100.6 mm, 47.3 N |
| 18 | 0.4 | 24 | 106.3 mm, 75.5 N |

Fig. 4.9 shows these four series only; the 8 cm beam is not plotted in the
thesis.

## How the points were read

Fig. 4.9 is vector graphics. The markers were read from the PDF page's content
stream, not digitised from an image, and mapped to data units through the
major ticks of the same plot. A replot overlays the figure point for point. 91
markers were found; 86 are kept. Dropped: the four origin markers (the unloaded
reference, one per series, drawn on top of one another) and one path at
(46.9 mm, 33.1 N) that renders as nothing and lies far off its series. Details
and the calibration are in [`extract_fig49.py`](extract_fig49.py), which
regenerates the CSV byte for byte from the thesis PDF (`pip install pypdf`).
The page number and calibration belong to this file: `Thesis_jeroen_breukels.pdf`,
53.8 MB, 288 pages, SHA-256
`64adda57d23bab5d280925ec2e1459cd31a62b90a4125909a318447eb8fcd661`, from
<https://repository.tudelft.nl/file/File_0811d681-3d65-4a1e-9aa6-ad8bf83dfac2>.

The coefficient table of the thesis (Table G.1) matches
`BENDING_COEFFICIENTS`, `COLLAPSE_COEFFICIENTS` and `TORSION_COEFFICIENTS` in
`src/billow/elements/inflatable.py` digit for digit.

## Licence

These are measured values read from a published figure, credited to Breukels
(2011). The thesis itself is not redistributed here: its repository terms allow
personal use only. Fetch it from the link above to re-run the extraction.
