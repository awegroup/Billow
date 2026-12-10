# Copyright (c) 2023-2026 Oriol Cayon
#
# SPDX-License-Identifier: Apache-2.0

"""Read the measured points of Breukels (2011), Fig. 4.9, from the thesis PDF.

The figure is vector graphics, so the markers are read from the page's content
stream rather than digitised from an image. Each marker is a closed path:
a triangle (3 vertices), a diamond or a square (4 vertices: 3 distinct x for a
diamond, 2 for a square) or a circle (12 vertices). Its centre is mapped to data
units through the major ticks of the axes, read from the same stream:

    x: 0 mm at 1371.26, 20 mm per 406.6 units
    y: 0 N  at 4755.58, 20 N  per 298.2 units

Dropped, and why:

* the legend markers (x < 10 mm and F > 50 N);
* the four markers at the origin, one per series: the unloaded reference,
  drawn on top of one another, not a measurement;
* one four-vertex path at (46.9 mm, 33.1 N) classed as a square of the
  d = 18 cm, p = 0.4 bar series: nothing is visible there when the page is
  rendered, and it lies far off that series.

The thesis is not redistributed (repository terms: personal use only); get it
from https://resolver.tudelft.nl/uuid:cdece38a-1f13-47cc-b277-ed64fdda7cdf and run::

    python validation/data/breukels_tube_bending/extract_fig49.py Thesis_jeroen_breukels.pdf

Needs ``pypdf``. Writes ``breukels_fig49.csv`` next to this script.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pypdf

PAGE = 120  # PDF page of Fig. 4.9 (printed page 92)
X0, Y0 = 1371.26, 4755.58
SX, SY = (1777.9 - 1371.26) / 20.0, (5053.8 - 4755.58) / 20.0
SERIES = {  # marker -> (diameter [m], gauge pressure [bar]), from the legend
    "diamond": (0.13, 0.3),
    "circle": (0.13, 0.5),
    "triangle": (0.18, 0.2),
    "square": (0.18, 0.4),
}
INVISIBLE = (0.18, 0.4, 46.87, 33.09)


def markers(pdf_path: str) -> dict[str, list[tuple[float, float]]]:
    stream = pypdf.PdfReader(pdf_path).pages[PAGE - 1].get_contents().get_data()
    tokens = stream.decode("latin-1").split()
    found: dict[str, list[tuple[float, float]]] = {kind: [] for kind in SERIES}
    path: list[tuple[float, float]] = []

    def close() -> None:
        if len(path) < 4:
            return
        corners = np.array(path[:-1] if np.allclose(path[0], path[-1]) else path)
        if len(corners) == 3:
            kind = "triangle"
            centre = (corners[:, 0].mean(), 0.5 * (corners[:, 1].max() + corners[:, 1].min()))
        elif len(corners) == 4:
            kind = "diamond" if len(set(np.round(corners[:, 0]))) == 3 else "square"
            centre = tuple(corners.mean(axis=0))
        elif len(corners) == 12:
            kind, centre = "circle", tuple(corners.mean(axis=0))
        else:
            return
        found[kind].append(centre)

    for index, token in enumerate(tokens):
        if token in ("m", "l"):
            if token == "m":
                close()
                path.clear()
            path.append((float(tokens[index - 2]), float(tokens[index - 1])))
        elif token in ("S", "s", "f", "B", "n"):
            close()
            path.clear()
    return found


def main() -> None:
    rows = []
    for kind, centres in markers(sys.argv[1]).items():
        diameter, pressure = SERIES[kind]
        points = np.array(centres)
        deflection = (points[:, 0] - X0) / SX
        force = (points[:, 1] - Y0) / SY
        for v, f in sorted(zip(deflection, force)):
            legend = v < 10.0 and f > 50.0
            origin = abs(v) < 0.5 and abs(f) < 0.5
            invisible = (diameter, pressure) == INVISIBLE[:2] and abs(v - INVISIBLE[2]) < 0.1
            if not (legend or origin or invisible):
                rows.append((diameter, pressure, v, f))
    target = Path(__file__).with_name("breukels_fig49.csv")
    lines = ["diameter_m,pressure_bar,deflection_mm,load_N"]
    lines += [f"{d:.2f},{p:.1f},{v:.2f},{f:.2f}" for d, p, v, f in rows]
    # Bytes, not text mode: LF on every OS, so the file regenerates byte for byte.
    target.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    print(f"{len(rows)} points -> {target}")


if __name__ == "__main__":
    main()
