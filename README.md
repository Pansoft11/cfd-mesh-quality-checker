# CFD Mesh Quality Checker

Reads a CFD mesh and writes a one-file HTML report that follows a 7-point mesh quality checklist.
Runs on your laptop or in the browser (Google Colab). No solver licence needed.

**Try it in the browser:** open `mesh_quality_checker_colab.ipynb` in Google Colab
(Colab -> File -> Open notebook -> GitHub tab, or upload the file).

## Quick start

```bash
pip install -r requirements.txt
python mesh_quality_checker.py --demo                     # try it on a built-in demo mesh
python mesh_quality_checker.py my_mesh.msh -o report.html # your own mesh
```

Open `report.html` in any browser. See `sample_report.html` for an example.

## What the report checks

| # | Checklist item | How |
|---|---|---|
| 1 | Mesh integrity | Counts inverted and zero-volume cells and faces shared by more than two cells |
| 2 | Orthogonal quality and skewness | Computed per cell, with histograms and a worst-cell table |
| 3 | Aspect ratio and smoothness | Aspect ratio and the largest volume jump to a neighbouring cell |
| 4 | Boundary-layer resolution (y+) | Optional first-cell-height estimate for a target y+ |
| 5 | Refinement where the physics is | Manual. Colour the viewer by cell size, or use `--vtk` and ParaView |
| 6 | Mesh independence | Optional Grid Convergence Index from three mesh levels |
| 7 | Check beyond the mesh | Manual reminder (boundary conditions, domain size) |

## 3D mesh viewer (built into the report)

Every report includes an interactive 3D viewer, so you can see where the problems are without extra software.

- **Colour by** skewness, orthogonal quality, aspect ratio, neighbour volume ratio, cell size, or a simple
  ok / warn / fail status.
- **Only problem cells** hides everything that passed so the trouble spots stand out.
- **Cut** slices the mesh along X, Y or Z so you can inspect cells inside the volume. Use **other side** to
  switch which half is shown.
- **Cell edges**, view buttons (Iso, Top, Front, Side), mouse rotate / zoom / pan, and touch support.

The mesh is embedded in the HTML file, so you can email the report and it still works. It needs a browser with
WebGL2 (any current Chrome, Edge, Firefox or Safari). Meshes above 100,000 cells skip the embedded viewer to keep the
file a sensible size (a mesh of about 86,000 tetrahedra gives a report of roughly 10 MB). Change the limit with
`--viewer-max-cells`, turn the viewer off with `--no-viewer`, or use `--vtk` and open the result in ParaView.

## Options

```bash
# Per-cell results for ParaView (colour by skewness, orthogonal_quality, cell_size, ...)
python mesh_quality_checker.py mesh.msh --vtk annotated.vtu --csv cells.csv --json summary.json

# y+ estimate (SI units, flat-plate correlation: a rough starting point only)
python mesh_quality_checker.py mesh.msh --yplus-target 1 --velocity 10 --length 1 \
       --density 1.225 --viscosity 1.8e-5

# Mesh independence: same quantity on fine, medium, coarse meshes, with a constant size ratio
python mesh_quality_checker.py mesh.msh --gci 0.9812 0.9790 0.9720 --refinement-ratio 1.5

# Custom thresholds
python mesh_quality_checker.py mesh.msh --skew-warn 0.7 --skew-fail 0.9 --oq-warn 0.3 --oq-fail 0.15
```

The exit code is 2 when the overall verdict is FAIL, so it can be used in scripts.

## Supported input

Anything `meshio` reads, including Gmsh `.msh`, VTK/VTU, CGNS, MED, SU2, Abaqus, Nastran, and Fluent ASCII `.msh`.
Cell types: triangle, quad, tetrahedron, pyramid, wedge (prism) and hexahedron. Higher-order cells are checked using
their corner nodes. For many solver formats the easiest route is to export a VTK/VTU or Gmsh file.
If a 3D file also contains surface elements, those are ignored.

## Metric definitions

- **Skewness**: equiangle skewness for quad, hex, wedge and pyramid cells; equivolume deviation for triangles and
  tetrahedra. 0 is ideal, 1 is degenerate.
- **Orthogonal quality**: for each cell, the minimum cosine between each face-area vector and (a) the vector from the
  cell centroid to the face centroid and (b) the vector to the neighbouring cell centroid. 1 is ideal.
  Cell and face centres are vertex averages.
- **Aspect ratio**: longest edge divided by shortest edge of the cell.
- **Volume ratio**: the largest volume (area in 2D) ratio between a cell and any face neighbour.

Definitions follow common practice but are not identical to every solver's implementation, so values can differ
slightly from your solver's own mesh checker.

## Limits (please read)

- **Default thresholds are generic.** They are starting points, not solver limits. Check your solver's documentation.
- Boundary layers legitimately have very high aspect ratios, so a high value is not automatically a problem.
- Connectivity is judged by shared nodes. Meshes with non-conformal interfaces or duplicate nodes will show those
  interfaces as boundary faces.
- The y+ estimate uses a flat-plate skin-friction correlation. Always confirm y+ in your solver.
- Mesh quality is necessary, not sufficient. This tool does not validate a simulation.
- Everything runs locally. Your mesh is not uploaded anywhere (in Colab it is uploaded to your own Colab session).

## Licence

MIT. See `LICENSE`.
