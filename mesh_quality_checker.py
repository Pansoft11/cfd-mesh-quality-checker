#!/usr/bin/env python3
"""
CFD Mesh Quality Checker
========================

Reads a CFD mesh (anything the `meshio` library can read) and writes a
self-contained HTML report that follows a 7-point mesh quality checklist:

  1. Mesh integrity          (inverted / zero-volume cells, non-manifold faces)  [auto]
  2. Orthogonal quality and skewness                                              [auto]
  3. Aspect ratio and smoothness (neighbour volume ratio)                         [auto]
  4. Boundary-layer resolution (y+ / first-cell height estimate)                  [calculator]
  5. Refinement where the physics is                                              [manual]
  6. Mesh independence (Grid Convergence Index)                                   [calculator]
  7. Check beyond the mesh (boundary conditions, domain size)                     [manual]

Usage
-----
    python mesh_quality_checker.py mesh.msh -o report.html
    python mesh_quality_checker.py mesh.vtu --vtk annotated.vtu --csv cells.csv
    python mesh_quality_checker.py --demo

IMPORTANT: the default thresholds are generic guidance, not solver-specific
limits. Check your solver's documentation and adjust them (see --help).
A good mesh-quality report does NOT prove a simulation is correct.

Licence: MIT
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import html
import io
import json
import math
import os
import sys

import numpy as np

__version__ = "1.0.0"

# ----------------------------------------------------------------------------
# Cell definitions (VTK / meshio node ordering, linear cells only)
# ----------------------------------------------------------------------------
# meshio type -> (base type, number of corner nodes). Higher-order cells are
# evaluated using their corner nodes only.
CORNERS = {
    "triangle": ("triangle", 3), "triangle6": ("triangle", 3), "triangle7": ("triangle", 3),
    "quad": ("quad", 4), "quad8": ("quad", 4), "quad9": ("quad", 4),
    "tetra": ("tetra", 4), "tetra10": ("tetra", 4),
    "pyramid": ("pyramid", 5), "pyramid13": ("pyramid", 5), "pyramid14": ("pyramid", 5),
    "wedge": ("wedge", 6), "wedge15": ("wedge", 6), "wedge18": ("wedge", 6),
    "hexahedron": ("hexahedron", 8), "hexahedron20": ("hexahedron", 8),
    "hexahedron27": ("hexahedron", 8),
}
THREE_D = {"tetra", "pyramid", "wedge", "hexahedron"}

# "Faces" of each cell. For 2D cells the faces are the edges (2 nodes).
FACES = {
    "triangle": [(0, 1), (1, 2), (2, 0)],
    "quad": [(0, 1), (1, 2), (2, 3), (3, 0)],
    "tetra": [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
    "pyramid": [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    "wedge": [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    "hexahedron": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
                   (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
}
# Polygons whose corner angles are used for equiangle skewness.
ANGLE_FACES = dict(FACES)
ANGLE_FACES["triangle"] = [(0, 1, 2)]
ANGLE_FACES["quad"] = [(0, 1, 2, 3)]

# Decomposition into tetrahedra (used for signed volume).
TETS = {
    "tetra": [(0, 1, 2, 3)],
    "pyramid": [(0, 1, 2, 4), (0, 2, 3, 4)],
    "wedge": [(0, 1, 2, 5), (0, 1, 5, 4), (0, 4, 5, 3)],
    "hexahedron": [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
                   (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)],
}


def _edges_from_faces(ctype):
    seen, out = set(), []
    for f in FACES[ctype]:
        n = len(f)
        pairs = [(f[0], f[1])] if n == 2 else [(f[i], f[(i + 1) % n]) for i in range(n)]
        for a, b in pairs:
            key = tuple(sorted((a, b)))
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


EDGES = {t: _edges_from_faces(t) for t in FACES}

# ----------------------------------------------------------------------------
# Default thresholds - GENERIC guidance, adjust for your solver and physics
# ----------------------------------------------------------------------------
DEFAULT_THRESHOLDS = {
    "skewness": {"warn": 0.80, "fail": 0.95},           # worst cell above -> warn / fail
    "orthogonal_quality": {"warn": 0.20, "fail": 0.10},  # worst cell below -> warn / fail
    "aspect_ratio": {"warn": 100.0, "fail": None},       # boundary layers may legitimately exceed this
    "volume_ratio": {"warn": 5.0, "fail": None},         # max neighbour volume ratio
}


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def _newell(P):
    """Area vector of polygons P [N,k,3]."""
    return 0.5 * np.cross(P, np.roll(P, -1, axis=1)).sum(axis=1)


def _signed_tet_volumes(P, tets):
    vol = np.zeros(len(P))
    for a, b, c, d in tets:
        vol += np.einsum("ij,ij->i", np.cross(P[:, b] - P[:, a], P[:, c] - P[:, a]),
                         P[:, d] - P[:, a]) / 6.0
    return vol


def _skew_equiangle(F):
    """Equiangle skewness of polygons F [N,k,3] given in cyclic order."""
    k = F.shape[1]
    v1 = np.roll(F, 1, axis=1) - F
    v2 = np.roll(F, -1, axis=1) - F
    n1 = np.linalg.norm(v1, axis=2)
    n2 = np.linalg.norm(v2, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosang = np.einsum("nkj,nkj->nk", v1, v2) / (n1 * n2)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    bad = np.isnan(ang).any(axis=1)
    ang = np.nan_to_num(ang, nan=0.0)
    theta_e = 60.0 if k == 3 else 90.0
    sk = np.maximum((ang.max(axis=1) - theta_e) / (180.0 - theta_e),
                    (theta_e - ang.min(axis=1)) / theta_e)
    sk = np.clip(sk, 0.0, 1.0)
    sk[bad] = 1.0
    return sk


def _skew_tri(P):
    """Equivolume (equilateral-area deviation) skewness for triangles."""
    a = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
    b = np.linalg.norm(P[:, 2] - P[:, 1], axis=1)
    c = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
    A = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = a * b * c / (4.0 * A)
        Aeq = 3.0 * math.sqrt(3.0) / 4.0 * R ** 2
        sk = (Aeq - A) / Aeq
    sk = np.where(np.isfinite(sk), sk, 1.0)
    return np.clip(sk, 0.0, 1.0)


def _skew_tet(P):
    """Equivolume (equilateral-volume deviation) skewness for tetrahedra."""
    v = P[:, 1:] - P[:, [0]]                                  # [N,3,3]
    vol = np.abs(np.einsum("ij,ij->i", np.cross(v[:, 0], v[:, 1]), v[:, 2])) / 6.0
    scale = np.linalg.norm(v, axis=2).prod(axis=1)
    det = np.linalg.det(v)
    good = np.abs(det) > 1e-12 * np.maximum(scale, 1e-300)
    sk = np.ones(len(P))
    if good.any():
        rhs = 0.5 * np.einsum("nij,nij->ni", v[good], v[good])
        centre = np.linalg.solve(v[good], rhs[..., None])[..., 0]
        R = np.linalg.norm(centre, axis=1)
        Veq = 8.0 * math.sqrt(3.0) / 27.0 * R ** 3
        sk[good] = np.clip((Veq - vol[good]) / Veq, 0.0, 1.0)
    return sk


def block_metrics(pts, conn, ctype, n_ref):
    """Per-cell centroid, signed size, skewness and aspect ratio for one block."""
    P = pts[conn]
    cc = P.mean(axis=1)
    e = np.array(EDGES[ctype])
    L = np.linalg.norm(P[:, e[:, 1]] - P[:, e[:, 0]], axis=2)
    lmin, lmax = L.min(axis=1), L.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ar = np.where(lmin > 0, lmax / lmin, np.inf)
    ar = np.where(np.isfinite(ar), ar, 1e12)

    if ctype == "triangle":
        skew = _skew_tri(P)
    elif ctype == "tetra":
        skew = _skew_tet(P)
    else:
        skew = np.zeros(len(P))
        for f in ANGLE_FACES[ctype]:
            skew = np.maximum(skew, _skew_equiangle(P[:, list(f)]))

    if ctype in THREE_D:
        signed = _signed_tet_volumes(P, TETS[ctype])
    else:
        signed = _newell(P) @ n_ref
    return dict(cc=cc, signed=signed, skew=skew, ar=ar)


def face_data(pts, conn, ctype, cc, n_ref):
    """Yield (k, nodes, face centroid, outward area vector) for every cell face."""
    out = []
    for f in FACES[ctype]:
        nodes = conn[:, list(f)]
        Pf = pts[nodes]
        k = len(f)
        fc = Pf.mean(axis=1)
        if k == 2:
            A = np.cross(Pf[:, 1] - Pf[:, 0], n_ref)
        elif k == 3:
            A = 0.5 * np.cross(Pf[:, 1] - Pf[:, 0], Pf[:, 2] - Pf[:, 0])
        else:
            A = 0.5 * np.cross(Pf[:, 2] - Pf[:, 0], Pf[:, 3] - Pf[:, 1])
        flip = np.einsum("ij,ij->i", A, fc - cc) < 0
        A[flip] *= -1.0
        out.append((k, nodes, fc, A))
    return out


def pair_faces(keys):
    """For sorted node-tuples [n,k] return (index of matching face or -1, share count)."""
    n = len(keys)
    order = np.lexsort(keys.T[::-1])
    sk = keys[order]
    new = np.ones(n, dtype=bool)
    new[1:] = np.any(sk[1:] != sk[:-1], axis=1)
    gid = np.cumsum(new) - 1
    cnt_sorted = np.bincount(gid)[gid]
    other = np.full(n, -1, dtype=np.int64)
    pos = np.where(cnt_sorted == 2)[0]
    ia, ib = order[pos[0::2]], order[pos[1::2]]
    other[ia], other[ib] = ib, ia
    count = np.empty(n, dtype=np.int64)
    count[order] = cnt_sorted
    return other, count


# ----------------------------------------------------------------------------
# Mesh loading and analysis
# ----------------------------------------------------------------------------
def load_mesh(path):
    import meshio
    try:
        return meshio.read(path)
    except Exception as first_error:  # Fluent ASCII .msh shares the extension with Gmsh
        if str(path).lower().endswith(".msh"):
            try:
                return meshio.read(path, file_format="ansys")
            except Exception:
                pass
        raise RuntimeError(f"Could not read '{path}': {first_error}") from first_error


def extract_blocks(mesh):
    blocks = []
    for bi, cb in enumerate(mesh.cells):
        if cb.type not in CORNERS:
            continue
        base, nc = CORNERS[cb.type]
        blocks.append(dict(block=bi, mesh_type=cb.type, type=base,
                           conn=np.asarray(cb.data)[:, :nc].astype(np.int64)))
    if not blocks:
        raise ValueError("No supported cells found (need triangle/quad/tetra/pyramid/wedge/hexahedron).")
    if any(b["type"] in THREE_D for b in blocks):
        # Ignore boundary-surface elements that mesh files often carry alongside volume cells.
        blocks = [b for b in blocks if b["type"] in THREE_D]
        return blocks, 3
    return blocks, 2


def _plane_normal(pts):
    sample = pts if len(pts) <= 100000 else pts[:: max(1, len(pts) // 100000)]
    _, _, vt = np.linalg.svd(sample - sample.mean(axis=0), full_matrices=False)
    n = vt[-1]
    return n / np.linalg.norm(n)


def analyze_mesh(mesh, thresholds=None, source="mesh", viewer_max_cells=100000):
    """Compute all per-cell metrics and a summary. `mesh` is a meshio.Mesh or a file path.

    Face data for the 3D viewer is kept only when the mesh has at most `viewer_max_cells` cells.
    """
    if isinstance(mesh, (str, os.PathLike)):
        source = os.path.basename(str(mesh))
        mesh = load_mesh(mesh)
    th = {k: dict(v) for k, v in DEFAULT_THRESHOLDS.items()}
    for k, v in (thresholds or {}).items():
        th[k].update(v)

    pts = np.asarray(mesh.points, dtype=float)
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((len(pts), 1))])
    blocks, dim = extract_blocks(mesh)
    n_ref = _plane_normal(pts) if dim == 2 else np.array([0.0, 0.0, 1.0])

    offset = 0
    parts = {"cc": [], "signed": [], "skew": [], "ar": []}
    inverted_flags, zero_flags = [], []
    for b in blocks:
        m = block_metrics(pts, b["conn"], b["type"], n_ref)
        s = m["signed"]
        sign = np.sign(np.median(s)) or 1.0
        mag = np.abs(s)
        zero = mag <= 1e-12 * max(np.median(mag), 1e-300)
        inverted = (s * sign <= 0) & ~zero
        b.update(offset=offset, n=len(b["conn"]), cc=m["cc"])
        offset += b["n"]
        for key in parts:
            parts[key].append(m[key])
        inverted_flags.append(inverted)
        zero_flags.append(zero)
    cc = np.vstack(parts["cc"])
    size = np.abs(np.concatenate(parts["signed"]))      # volume (3D) or area (2D)
    skew = np.concatenate(parts["skew"])
    ar = np.concatenate(parts["ar"])
    inverted = np.concatenate(inverted_flags)
    zero = np.concatenate(zero_flags)
    ncell = len(cc)

    # Face based metrics --------------------------------------------------
    groups = {}
    for b in blocks:
        gc = np.arange(b["offset"], b["offset"] + b["n"])
        bcc = cc[gc]
        for k, nodes, fc, A in face_data(pts, b["conn"], b["type"], bcc, n_ref):
            g = groups.setdefault(k, dict(cell=[], nodes=[], raw=[], fc=[], A=[]))
            g["raw"].append(nodes)
            g["cell"].append(gc)
            g["nodes"].append(np.sort(nodes, axis=1))
            g["fc"].append(fc)
            g["A"].append(A)

    keep_faces = dim == 3 and ncell <= viewer_max_cells
    vf_nodes, vf_owner = [], []
    oq = np.ones(ncell)
    vr = np.ones(ncell)
    n_interior = n_boundary = n_nonmanifold = 0
    for k, g in groups.items():
        c = np.concatenate(g["cell"])
        nodes = np.vstack(g["nodes"])
        fc = np.vstack(g["fc"])
        A = np.vstack(g["A"])
        other, cnt = pair_faces(nodes)
        if keep_faces:
            raw = np.vstack(g["raw"])
            pair = other >= 0
            keep = np.ones(len(c), dtype=bool)
            keep[pair] = c[pair] < c[other[pair]]
            second = np.full(len(c), -1, dtype=np.int64)
            second[pair] = c[other[pair]]
            padded = np.full((int(keep.sum()), 4), -1, dtype=np.int64)
            padded[:, :raw.shape[1]] = raw[keep]
            vf_nodes.append(padded)
            vf_owner.append(np.column_stack([c[keep], second[keep]]))

        f = fc - cc[c]
        den = np.linalg.norm(A, axis=1) * np.linalg.norm(f, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos1 = np.where(den > 0, np.einsum("ij,ij->i", A, f) / den, 0.0)
        np.minimum.at(oq, c, np.clip(cos1, -1.0, 1.0))

        i = np.where(other >= 0)[0]
        if len(i):
            o = c[other[i]]
            d = cc[o] - cc[c[i]]
            den2 = np.linalg.norm(A[i], axis=1) * np.linalg.norm(d, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                cos2 = np.where(den2 > 0, np.einsum("ij,ij->i", A[i], d) / den2, 0.0)
                lo = np.minimum(size[c[i]], size[o])
                hi = np.maximum(size[c[i]], size[o])
                ratio = np.where(lo > 0, hi / lo, 1e12)
            np.minimum.at(oq, c[i], np.clip(cos2, -1.0, 1.0))
            np.maximum.at(vr, c[i], ratio)
        n_interior += len(i) // 2
        n_boundary += int((cnt == 1).sum())
        multi = cnt > 2
        n_nonmanifold += int(round(np.sum(1.0 / cnt[multi]))) if multi.any() else 0

    oq = np.clip(oq, 0.0, 1.0)
    # Per-cell status used by the viewer: 0 = ok, 1 = warn, 2 = fail
    cell_state = np.zeros(ncell, dtype=np.uint8)
    t_sk, t_oq, t_ar, t_vr = (th[k] for k in ("skewness", "orthogonal_quality", "aspect_ratio", "volume_ratio"))
    warn_mask = np.zeros(ncell, dtype=bool)
    fail_mask = inverted | zero
    if t_sk.get("warn") is not None:
        warn_mask |= skew > t_sk["warn"]
    if t_sk.get("fail") is not None:
        fail_mask |= skew > t_sk["fail"]
    if t_oq.get("warn") is not None:
        warn_mask |= oq < t_oq["warn"]
    if t_oq.get("fail") is not None:
        fail_mask |= oq < t_oq["fail"]
    if t_ar.get("warn") is not None:
        warn_mask |= ar > t_ar["warn"]
    if t_vr.get("warn") is not None:
        warn_mask |= vr > t_vr["warn"]
    cell_state[warn_mask] = 1
    cell_state[fail_mask] = 2
    cell_size = size ** (1.0 / dim)
    type_counts = {}
    for b in blocks:
        type_counts[b["type"]] = type_counts.get(b["type"], 0) + b["n"]

    metrics = dict(skewness=skew, orthogonal_quality=oq, aspect_ratio=ar, volume_ratio=vr)
    result = dict(
        source=source, dim=dim, n_points=len(pts), n_cells=ncell, type_counts=type_counts,
        n_interior_faces=n_interior, n_boundary_faces=n_boundary, n_nonmanifold=n_nonmanifold,
        total_size=float(size.sum()), cell_size_min=float(cell_size.min()),
        cell_size_max=float(cell_size.max()),
        bbox=(pts[np.unique(np.concatenate([b["conn"].ravel() for b in blocks]))].min(axis=0).tolist(),
              pts[np.unique(np.concatenate([b["conn"].ravel() for b in blocks]))].max(axis=0).tolist()),
        thresholds=th, blocks=blocks, cc=cc, size=size, cell_size=cell_size,
        metrics=metrics, inverted=inverted, zero=zero, cell_state=cell_state,
        viewer_max_cells=viewer_max_cells, _pts=pts,
        _vf=(np.vstack(vf_nodes), np.vstack(vf_owner)) if vf_nodes else None,
    )
    result["checks"] = _evaluate(result)
    result["overall"] = _overall(result)
    return result


def _stat_block(x):
    x = np.asarray(x, float)
    return dict(min=float(x.min()), mean=float(x.mean()), max=float(x.max()),
                p1=float(np.percentile(x, 1)), p99=float(np.percentile(x, 99)))


def _evaluate(res):
    th, m = res["thresholds"], res["metrics"]
    checks = []

    def status(worst, t, higher_is_worse):
        w, f = t.get("warn"), t.get("fail")
        if higher_is_worse:
            if f is not None and worst > f:
                return "FAIL"
            if w is not None and worst > w:
                return "WARN"
        else:
            if f is not None and worst < f:
                return "FAIL"
            if w is not None and worst < w:
                return "WARN"
        return "PASS"

    spec = [
        ("skewness", "Skewness", True, "0 = ideal cell, 1 = degenerate"),
        ("orthogonal_quality", "Orthogonal quality", False, "1 = ideal, 0 = worst"),
        ("aspect_ratio", "Aspect ratio", True, "longest / shortest cell edge"),
        ("volume_ratio", "Neighbour volume ratio", True, "largest size jump to an adjacent cell"),
    ]
    for key, name, hiw, note in spec:
        x = m[key]
        t = th[key]
        worst = float(x.max() if hiw else x.min())
        cmp = (lambda v, lim: v > lim) if hiw else (lambda v, lim: v < lim)
        n_warn = int(cmp(x, t["warn"]).sum()) if t.get("warn") is not None else 0
        n_fail = int(cmp(x, t["fail"]).sum()) if t.get("fail") is not None else 0
        checks.append(dict(key=key, name=name, note=note, higher_is_worse=hiw, worst=worst,
                           stats=_stat_block(x), warn=t.get("warn"), fail=t.get("fail"),
                           n_warn=n_warn, n_fail=n_fail, status=status(worst, t, hiw)))
    return checks


def _overall(res):
    st = [c["status"] for c in res["checks"]]
    if res["inverted"].any() or res["zero"].any():
        st.append("FAIL")
    if res["n_nonmanifold"]:
        st.append("WARN")
    return "FAIL" if "FAIL" in st else ("WARN" if "WARN" in st else "PASS")


# ----------------------------------------------------------------------------
# Optional calculators
# ----------------------------------------------------------------------------
def first_cell_height(yplus, velocity, length, density, viscosity):
    """Flat-plate estimate of the first-cell height for a target y+ (rough guide only)."""
    re = density * velocity * length / viscosity
    cf = 0.026 * re ** (-1.0 / 7.0)
    tau_w = 0.5 * cf * density * velocity ** 2
    u_tau = math.sqrt(tau_w / density)
    y = yplus * viscosity / (density * u_tau)
    return dict(reynolds=re, cf=cf, u_tau=u_tau, wall_distance=y, first_cell_height=2.0 * y,
                yplus=yplus)


def gci(f_fine, f_medium, f_coarse, r):
    """Grid Convergence Index for three grids with constant refinement ratio r (Celik et al., 2008)."""
    e21, e32 = f_medium - f_fine, f_coarse - f_medium
    out = dict(f1=f_fine, f2=f_medium, f3=f_coarse, r=r)
    if e21 == 0 or e32 == 0:
        out.update(note="Results are identical between grids; no discretisation error can be estimated.",
                   p=None, gci_fine=0.0, f_ext=f_fine, monotonic=True)
        return out
    ratio = e32 / e21
    out["monotonic"] = ratio > 0
    if ratio <= 0:
        out.update(p=None, gci_fine=None, f_ext=None,
                   note="Oscillatory convergence: GCI is not valid. Refine further or inspect the results.")
        return out
    p = math.log(abs(ratio)) / math.log(r)
    if p <= 0:
        out.update(p=p, gci_fine=None, f_ext=None,
                   note="Results diverge with refinement (apparent order <= 0). Mesh is not in the asymptotic range.")
        return out
    f_ext = (r ** p * f_fine - f_medium) / (r ** p - 1.0)
    ea = abs((f_fine - f_medium) / f_fine) if f_fine else float("nan")
    out.update(p=p, f_ext=f_ext, e_a=ea, gci_fine=1.25 * ea / (r ** p - 1.0),
               note="Monotonic convergence.")
    return out


# ----------------------------------------------------------------------------
# Outputs: VTK, CSV, JSON
# ----------------------------------------------------------------------------
def _per_cell_arrays(res):
    return {
        "skewness": res["metrics"]["skewness"],
        "orthogonal_quality": res["metrics"]["orthogonal_quality"],
        "aspect_ratio": res["metrics"]["aspect_ratio"],
        "volume_ratio": res["metrics"]["volume_ratio"],
        "cell_size": res["cell_size"],
        "inverted_or_zero": (res["inverted"] | res["zero"]).astype(float),
    }


def write_vtk(mesh, res, path):
    """Write the mesh with per-cell quality fields so bad cells can be coloured in ParaView."""
    import meshio
    arrays = _per_cell_arrays(res)
    cell_data = {k: [np.full(len(cb.data), np.nan) for cb in mesh.cells] for k in arrays}
    for b in res["blocks"]:
        sl = slice(b["offset"], b["offset"] + b["n"])
        for k, arr in arrays.items():
            cell_data[k][b["block"]] = arr[sl]
    pts = np.asarray(mesh.points, float)
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((len(pts), 1))])
    meshio.write(path, meshio.Mesh(pts, mesh.cells, cell_data=cell_data))


def write_csv(res, path):
    arrays = _per_cell_arrays(res)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "index_in_block", "type", "cx", "cy", "cz"] + list(arrays))
        for b in res["blocks"]:
            for j in range(b["n"]):
                g = b["offset"] + j
                w.writerow([b["block"], j, b["type"], *[f"{v:.6g}" for v in res["cc"][g]],
                            *[f"{arrays[k][g]:.6g}" for k in arrays]])


def result_summary(res, extras=None):
    return dict(
        tool_version=__version__, source=res["source"], overall=res["overall"],
        dimension=res["dim"], points=res["n_points"], cells=res["n_cells"],
        cell_types=res["type_counts"], interior_faces=res["n_interior_faces"],
        boundary_faces=res["n_boundary_faces"], nonmanifold_faces=res["n_nonmanifold"],
        inverted_cells=int(res["inverted"].sum()), zero_size_cells=int(res["zero"].sum()),
        checks=[{k: v for k, v in c.items()} for c in res["checks"]],
        thresholds=res["thresholds"], extras=extras or {},
    )


# ----------------------------------------------------------------------------
# Interactive 3D viewer (embedded in the HTML report, no external libraries)
# ----------------------------------------------------------------------------
def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def build_viewer_payload(res):
    """Pack the mesh surface/cell data for the embedded viewer. Returns None if unavailable."""
    pts = res.get("_pts")
    if pts is None:
        return None
    if res["dim"] == 2:
        nodes, owners = [], []
        for b in res["blocks"]:
            pad = np.full((b["n"], 4), -1, dtype=np.int64)
            pad[:, : b["conn"].shape[1]] = b["conn"]
            nodes.append(pad)
            owners.append(np.column_stack([b["offset"] + np.arange(b["n"]), np.full(b["n"], -1)]))
        nodes, owners = np.vstack(nodes), np.vstack(owners)
    else:
        if res.get("_vf") is None:
            return None
        nodes, owners = res["_vf"]

    used = np.unique(nodes[nodes >= 0])
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes = np.where(nodes >= 0, remap[np.maximum(nodes, 0)], -1)
    p = pts[used]
    centre = (p.min(axis=0) + p.max(axis=0)) / 2.0
    m = res["metrics"]

    def hi(x, floor, cap=1e6):
        return float(min(max(np.percentile(x, 99.9), floor), cap))

    ranges = {
        "skewness": [0.0, 1.0],
        "orthogonal_quality": [0.0, 1.0],
        "aspect_ratio": [1.0, hi(m["aspect_ratio"], 10.0)],
        "volume_ratio": [1.0, hi(m["volume_ratio"], 2.0)],
        "cell_size": [float(res["cell_size"].min()), float(res["cell_size"].max())],
    }
    th = res["thresholds"]
    return dict(
        dim=res["dim"], ncell=int(res["n_cells"]), nface=int(len(nodes)),
        pts=_b64(p - centre, "<f4"), faces=_b64(nodes, "<i4"), owners=_b64(owners, "<i4"),
        cc=_b64(res["cc"] - centre, "<f4"), state=_b64(res["cell_state"], "u1"),
        metrics={
            "skewness": _b64(m["skewness"], "<f4"),
            "orthogonal_quality": _b64(m["orthogonal_quality"], "<f4"),
            "aspect_ratio": _b64(m["aspect_ratio"], "<f4"),
            "volume_ratio": _b64(m["volume_ratio"], "<f4"),
            "cell_size": _b64(res["cell_size"], "<f4"),
        },
        ranges=ranges,
        counts=dict(ok=int((res["cell_state"] == 0).sum()), warn=int((res["cell_state"] == 1).sum()),
                    fail=int((res["cell_state"] == 2).sum())),
    )


VIEWER_TEMPLATE = r"""
<div class="card" id="mv">
 <div class="vbar">
  <label>Colour by <select id="mv-metric"></select></label>
  <label>Cut <select id="mv-axis"><option value="-1">off</option><option value="0">X</option><option value="1">Y</option><option value="2">Z</option></select></label>
  <input type="range" id="mv-clip" min="0" max="1000" value="500" disabled>
  <label><input type="checkbox" id="mv-flip" disabled> other side</label>
  <label><input type="checkbox" id="mv-edges"> cell edges</label>
  <label><input type="checkbox" id="mv-bad"> only problem cells</label>
  <span class="vviews"><button type="button" data-v="iso">Iso</button><button type="button" data-v="top">Top</button><button type="button" data-v="front">Front</button><button type="button" data-v="side">Side</button></span>
 </div>
 <div class="vwrap"><canvas id="mv-canvas"></canvas><div id="mv-legend"></div></div>
 <div class="note" id="mv-info"></div>
</div>
<script type="application/json" id="mv-data">__PAYLOAD__</script>
<script>
(function(){
var canvas=document.getElementById('mv-canvas'), info=document.getElementById('mv-info');
var gl=canvas.getContext('webgl2',{antialias:true});
if(!gl){info.textContent='WebGL2 is not available in this browser, so the 3D viewer cannot be shown.';return;}
var D=JSON.parse(document.getElementById('mv-data').textContent);
function dec(s,T){var b=atob(s),n=b.length,u=new Uint8Array(n);for(var i=0;i<n;i++)u[i]=b.charCodeAt(i);return new T(u.buffer);}
var pts=dec(D.pts,Float32Array), faces=dec(D.faces,Int32Array), owners=dec(D.owners,Int32Array);
var cc=dec(D.cc,Float32Array), state=dec(D.state,Uint8Array), M={};
Object.keys(D.metrics).forEach(function(k){M[k]=dec(D.metrics[k],Float32Array);});
var ncell=D.ncell, nface=D.nface, is3d=D.dim===3, i;

// normalise to a unit sphere
var R=1e-30; for(i=0;i<pts.length;i+=3){R=Math.max(R,Math.hypot(pts[i],pts[i+1],pts[i+2]));}
for(i=0;i<pts.length;i++)pts[i]/=R; for(i=0;i<cc.length;i++)cc[i]/=R;
var lo=[1e9,1e9,1e9], hi=[-1e9,-1e9,-1e9];
for(i=0;i<pts.length;i+=3){for(var a=0;a<3;a++){lo[a]=Math.min(lo[a],pts[i+a]);hi[a]=Math.max(hi[a],pts[i+a]);}}

var CFG={state:{label:'Problem cells (ok / warn / fail)'},
 skewness:{label:'Skewness',rev:false},orthogonal_quality:{label:'Orthogonal quality',rev:true},
 aspect_ratio:{label:'Aspect ratio',log:true},volume_ratio:{label:'Neighbour volume ratio',log:true},
 cell_size:{label:'Cell size'}};
var sel=document.getElementById('mv-metric'), axisSel=document.getElementById('mv-axis'),
    clip=document.getElementById('mv-clip'), flip=document.getElementById('mv-flip'),
    edgesCb=document.getElementById('mv-edges'), badCb=document.getElementById('mv-bad'),
    legend=document.getElementById('mv-legend');
['skewness','orthogonal_quality','aspect_ratio','volume_ratio','cell_size','state'].forEach(function(k){
  var o=document.createElement('option');o.value=k;o.textContent=CFG[k].label;sel.appendChild(o);});
if(!is3d){axisSel.disabled=true;}

var STOPS=[[0,[.18,.35,.80]],[.35,[.20,.72,.55]],[.62,[.96,.86,.25]],[1,[.82,.15,.15]]];
function cmap(t){t=Math.max(0,Math.min(1,t));
  for(var j=1;j<STOPS.length;j++){if(t<=STOPS[j][0]){var a=STOPS[j-1],b=STOPS[j],u=(t-a[0])/(b[0]-a[0]);
    return [a[1][0]+(b[1][0]-a[1][0])*u,a[1][1]+(b[1][1]-a[1][1])*u,a[1][2]+(b[1][2]-a[1][2])*u];}}
  return STOPS[STOPS.length-1][1];}
var SC=[[.78,.82,.87],[.97,.66,.10],[.85,.13,.13]];
function css(c){return 'rgb('+Math.round(c[0]*255)+','+Math.round(c[1]*255)+','+Math.round(c[2]*255)+')';}
function fmt(v){var a=Math.abs(v);return (a!==0&&(a>=1e4||a<1e-3))?v.toExponential(2):String(+v.toPrecision(3));}

var cellCol=new Float32Array(ncell*3);
function colours(){
  var key=sel.value, c, col;
  if(key==='state'){
    for(c=0;c<ncell;c++){col=SC[state[c]];cellCol[3*c]=col[0];cellCol[3*c+1]=col[1];cellCol[3*c+2]=col[2];}
    legend.innerHTML='<span class="sw" style="background:'+css(SC[0])+'"></span>ok ('+D.counts.ok.toLocaleString()+') '+
      '<span class="sw" style="background:'+css(SC[1])+'"></span>warn ('+D.counts.warn.toLocaleString()+') '+
      '<span class="sw" style="background:'+css(SC[2])+'"></span>fail ('+D.counts.fail.toLocaleString()+')';
    return;
  }
  var arr=M[key], r=D.ranges[key], cfg=CFG[key], l0=cfg.log?Math.log10(r[0]):r[0], l1=cfg.log?Math.log10(r[1]):r[1], span=(l1-l0)||1;
  for(c=0;c<ncell;c++){
    var v=arr[c], t=((cfg.log?Math.log10(Math.max(v,r[0])):v)-l0)/span; if(cfg.rev)t=1-t;
    col=cmap(t);cellCol[3*c]=col[0];cellCol[3*c+1]=col[1];cellCol[3*c+2]=col[2];
  }
  var g=[],n=8,f;
  for(f=0;f<n;f++){var u=f/(n-1);g.push(css(cmap(cfg.rev?1-u:u)));}
  var note=key==='cell_size'?'blue = small, red = large':'red = worse';
  legend.innerHTML='<div style="display:flex;align-items:center;gap:6px"><span>'+fmt(r[0])+'</span>'+
    '<span style="display:inline-block;width:150px;height:10px;border-radius:5px;background:linear-gradient(to right,'+g.join(',')+')"></span>'+
    '<span>'+fmt(r[1])+'</span></div><div>'+cfg.label+(cfg.log?' (log scale)':'')+' &middot; '+note+'</div>';
}

// ---- WebGL ----
function sh(type,src){var s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s;}
var prog=gl.createProgram();
gl.attachShader(prog,sh(gl.VERTEX_SHADER,'#version 300 es\nin vec3 aPos;in vec3 aCol;uniform mat4 uMV;uniform mat4 uP;out vec3 vCol;out vec3 vPos;void main(){vCol=aCol;vec4 p=uMV*vec4(aPos,1.0);vPos=p.xyz;gl_Position=uP*p;}'));
gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,'#version 300 es\nprecision highp float;in vec3 vCol;in vec3 vPos;uniform float uFlat;uniform vec3 uLine;out vec4 o;void main(){if(uFlat>0.5){o=vec4(uLine,1.0);return;}vec3 n=normalize(cross(dFdx(vPos),dFdy(vPos)));float l=0.38+0.62*abs(n.z);o=vec4(vCol*l,1.0);}'));
gl.linkProgram(prog);
if(!gl.getProgramParameter(prog,gl.LINK_STATUS)){info.textContent='Viewer shader error: '+gl.getProgramInfoLog(prog);return;}
gl.useProgram(prog);
var aPos=gl.getAttribLocation(prog,'aPos'), aCol=gl.getAttribLocation(prog,'aCol');
var uMV=gl.getUniformLocation(prog,'uMV'), uP=gl.getUniformLocation(prog,'uP'), uFlat=gl.getUniformLocation(prog,'uFlat'), uLine=gl.getUniformLocation(prog,'uLine');
var vaoT=gl.createVertexArray(), vaoL=gl.createVertexArray(), bPos=gl.createBuffer(), bCol=gl.createBuffer(), bLine=gl.createBuffer();
gl.bindVertexArray(vaoT);
gl.bindBuffer(gl.ARRAY_BUFFER,bPos);gl.enableVertexAttribArray(aPos);gl.vertexAttribPointer(aPos,3,gl.FLOAT,false,0,0);
gl.bindBuffer(gl.ARRAY_BUFFER,bCol);gl.enableVertexAttribArray(aCol);gl.vertexAttribPointer(aCol,3,gl.FLOAT,false,0,0);
gl.bindVertexArray(vaoL);
gl.bindBuffer(gl.ARRAY_BUFFER,bLine);gl.enableVertexAttribArray(aPos);gl.vertexAttribPointer(aPos,3,gl.FLOAT,false,0,0);
gl.disableVertexAttribArray(aCol);gl.vertexAttrib3f(aCol,0,0,0);

var posBuf=new Float32Array(nface*18), colBuf=new Float32Array(nface*18), lineBuf=new Float32Array(nface*24), nTri=0, nLine=0;
function rebuild(){
  var axis=+axisSel.value, plane=lo[Math.max(axis,0)]+(hi[Math.max(axis,0)]-lo[Math.max(axis,0)])*clip.value/1000;
  var keepLE=(cutSign>0)!==flip.checked, bad=badCb.checked, edges=edgesCb.checked, kept=new Uint8Array(ncell), c, shown=0;
  for(c=0;c<ncell;c++){var k=1; if(bad&&state[c]===0)k=0; if(k&&axis>=0){var x=cc[3*c+axis];k=keepLE?(x<=plane):(x>=plane);} kept[c]=k;shown+=k;}
  var tv=0, lv=0, f, drawn=0;
  function pv(i,r,g,b){posBuf[tv*3]=pts[3*i];posBuf[tv*3+1]=pts[3*i+1];posBuf[tv*3+2]=pts[3*i+2];colBuf[tv*3]=r;colBuf[tv*3+1]=g;colBuf[tv*3+2]=b;tv++;}
  function lvx(i,j){var q=lv*3;lineBuf[q]=pts[3*i];lineBuf[q+1]=pts[3*i+1];lineBuf[q+2]=pts[3*i+2];lineBuf[q+3]=pts[3*j];lineBuf[q+4]=pts[3*j+1];lineBuf[q+5]=pts[3*j+2];lv+=2;}
  for(f=0;f<nface;f++){
    var a1=owners[2*f], b1=owners[2*f+1], ka=a1>=0&&kept[a1]===1, kb=b1>=0&&kept[b1]===1;
    if(ka===kb)continue;
    var o=ka?a1:b1, r=cellCol[3*o], g=cellCol[3*o+1], b=cellCol[3*o+2];
    var i0=faces[4*f],i1=faces[4*f+1],i2=faces[4*f+2],i3=faces[4*f+3];
    pv(i0,r,g,b);pv(i1,r,g,b);pv(i2,r,g,b);
    if(i3>=0){pv(i0,r,g,b);pv(i2,r,g,b);pv(i3,r,g,b);}
    if(edges){lvx(i0,i1);lvx(i1,i2);if(i3<0){lvx(i2,i0);}else{lvx(i2,i3);lvx(i3,i0);}}
    drawn++;
  }
  nTri=tv; nLine=lv;
  gl.bindBuffer(gl.ARRAY_BUFFER,bPos);gl.bufferData(gl.ARRAY_BUFFER,posBuf.subarray(0,tv*3),gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER,bCol);gl.bufferData(gl.ARRAY_BUFFER,colBuf.subarray(0,tv*3),gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER,bLine);gl.bufferData(gl.ARRAY_BUFFER,lineBuf.subarray(0,lv*3),gl.DYNAMIC_DRAW);
  info.textContent=shown.toLocaleString()+' of '+ncell.toLocaleString()+' cells shown ('+drawn.toLocaleString()+' faces drawn). '+
    'Drag to rotate, scroll to zoom, right-drag or Shift-drag to pan.'+(is3d?' Only the outer surface is visible until you use Cut.':'');
  schedule();
}

// ---- camera ----
function ident(){var m=new Float32Array(16);m[0]=m[5]=m[10]=m[15]=1;return m;}
function mul(a,b){var o=new Float32Array(16);for(var c=0;c<4;c++)for(var r=0;r<4;r++){var s=0;for(var k=0;k<4;k++)s+=a[k*4+r]*b[c*4+k];o[c*4+r]=s;}return o;}
function rotX(t){var m=ident(),c=Math.cos(t),s=Math.sin(t);m[5]=c;m[6]=s;m[9]=-s;m[10]=c;return m;}
function rotZ(t){var m=ident(),c=Math.cos(t),s=Math.sin(t);m[0]=c;m[1]=s;m[4]=-s;m[5]=c;return m;}
function trans(x,y,z){var m=ident();m[12]=x;m[13]=y;m[14]=z;return m;}
function persp(fy,as,n,f){var t=1/Math.tan(fy/2),m=new Float32Array(16);m[0]=t/as;m[5]=t;m[10]=(f+n)/(n-f);m[11]=-1;m[14]=2*f*n/(n-f);return m;}
var VIEWS={iso:[-0.61,0.44],top:[0,Math.PI/2],front:[0,0],side:[-Math.PI/2,0]};
var yaw=0,elev=0,dist=2.5,px=0,py=0,cutSign=1;
function setView(n){yaw=VIEWS[n][0];elev=VIEWS[n][1];dist=2.5;px=0;py=0;schedule();}
// remove the half of the mesh nearest the camera so the cut face is visible
function pickCutSide(){var ax=+axisSel.value;if(ax<0)return;var d=[-Math.cos(elev)*Math.sin(yaw),-Math.cos(elev)*Math.cos(yaw),Math.sin(elev)];cutSign=d[ax]>=0?1:-1;}
setView(is3d?'iso':'top');

var dirty=false;
function schedule(){if(!dirty){dirty=true;requestAnimationFrame(draw);}}
function draw(){
  dirty=false;
  var dpr=window.devicePixelRatio||1, w=Math.max(1,Math.round(canvas.clientWidth*dpr)), h=Math.max(1,Math.round(canvas.clientHeight*dpr));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  gl.viewport(0,0,w,h);gl.clearColor(0.933,0.949,0.965,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
  var MV=mul(trans(px,py,-dist),mul(rotX(elev-Math.PI/2),rotZ(yaw)));
  gl.uniformMatrix4fv(uMV,false,MV);gl.uniformMatrix4fv(uP,false,persp(0.8,w/h,0.05,60));
  gl.uniform1f(uFlat,0);gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1,1);
  gl.bindVertexArray(vaoT);gl.drawArrays(gl.TRIANGLES,0,nTri);
  gl.disable(gl.POLYGON_OFFSET_FILL);
  if(nLine>0){gl.uniform1f(uFlat,1);gl.uniform3f(uLine,0.1,0.12,0.15);gl.bindVertexArray(vaoL);gl.drawArrays(gl.LINES,0,nLine);}
}

// ---- interaction ----
var drag=null, pinch=0;
canvas.addEventListener('contextmenu',function(e){e.preventDefault();});
canvas.addEventListener('mousedown',function(e){drag={x:e.clientX,y:e.clientY,pan:e.button!==0||e.shiftKey};});
window.addEventListener('mouseup',function(){drag=null;});
window.addEventListener('mousemove',function(e){if(!drag)return;var dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
  if(drag.pan){px+=dx*dist*0.0016;py-=dy*dist*0.0016;}else{yaw+=dx*0.01;elev=Math.max(-1.55,Math.min(1.55,elev+dy*0.01));}schedule();});
canvas.addEventListener('wheel',function(e){e.preventDefault();dist=Math.max(1.2,Math.min(20,dist*Math.exp(e.deltaY*0.001)));schedule();},{passive:false});
canvas.addEventListener('touchstart',function(e){if(e.touches.length===1){drag={x:e.touches[0].clientX,y:e.touches[0].clientY,pan:false};}
  else if(e.touches.length===2){drag=null;pinch=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);}},{passive:true});
canvas.addEventListener('touchmove',function(e){e.preventDefault();
  if(e.touches.length===1&&drag){var dx=e.touches[0].clientX-drag.x,dy=e.touches[0].clientY-drag.y;drag.x=e.touches[0].clientX;drag.y=e.touches[0].clientY;
    yaw+=dx*0.01;elev=Math.max(-1.55,Math.min(1.55,elev+dy*0.01));schedule();}
  else if(e.touches.length===2){var d=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);
    if(pinch>0){dist=Math.max(1.2,Math.min(20,dist*pinch/d));}pinch=d;schedule();}},{passive:false});
canvas.addEventListener('touchend',function(){drag=null;pinch=0;},{passive:true});
Array.prototype.forEach.call(document.querySelectorAll('#mv .vviews button'),function(b){b.addEventListener('click',function(){setView(b.getAttribute('data-v'));});});
sel.addEventListener('change',function(){colours();rebuild();});
axisSel.addEventListener('change',function(){var on=+axisSel.value>=0;clip.disabled=!on;flip.disabled=!on;flip.checked=false;pickCutSide();rebuild();});
clip.addEventListener('input',rebuild);
[flip,edgesCb,badCb].forEach(function(el){el.addEventListener('change',rebuild);});
window.addEventListener('resize',schedule);

sel.value='skewness';colours();rebuild();
})();
</script>
"""


# ----------------------------------------------------------------------------
# HTML report
# ----------------------------------------------------------------------------
CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#1f2933;margin:0;background:#f4f6f8}
.wrap{max-width:1000px;margin:0 auto;padding:28px 20px 40px}
h1{margin:0 0 4px;font-size:26px} h2{margin:34px 0 10px;font-size:18px;border-bottom:2px solid #d9e0e6;padding-bottom:6px}
.sub{color:#5f6c7b;font-size:14px}
.card{background:#fff;border-radius:10px;padding:16px 18px;box-shadow:0 1px 3px rgba(0,0,0,.08);margin-top:12px}
table{border-collapse:collapse;width:100%;font-size:14px;background:#fff}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e6ebf0;vertical-align:top}
th{background:#eef2f6;font-weight:600}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-size:12px;font-weight:700;color:#fff}
.PASS{background:#2e9e5b}.WARN{background:#d98a00}.FAIL{background:#d03b3b}.MANUAL{background:#7b8794}.CALC{background:#2f6fc6}
.verdict{font-size:20px;font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:14px}
.grid img{width:100%;border-radius:8px;background:#fff}
.note{font-size:13px;color:#5f6c7b}
footer{margin-top:34px;font-size:12px;color:#7b8794}
.vbar{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;font-size:13px;margin-bottom:10px}
.vbar select,.vbar button{font-size:13px;padding:3px 8px}.vbar input[type=range]{width:150px}
.vwrap{position:relative}#mv-canvas{width:100%;height:520px;display:block;border-radius:8px;background:#eef2f6;touch-action:none;cursor:grab}
#mv-legend{position:absolute;left:12px;bottom:12px;background:rgba(255,255,255,.9);padding:6px 10px;border-radius:6px;font-size:12px;line-height:1.5}
.sw{display:inline-block;width:11px;height:11px;border-radius:3px;margin:0 4px 0 8px;vertical-align:-1px}.sw:first-child{margin-left:0}
@media print{body{background:#fff}.card{box-shadow:none;border:1px solid #ddd}}
"""


def _fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if not math.isfinite(x):
        return "inf" if x > 0 else str(x)
    if x != 0 and (abs(x) >= 1e5 or abs(x) < 1e-3):
        return f"{x:.3e}"
    return f"{x:.{nd}g}"


def _badge(s):
    return f'<span class="badge {s}">{s}</span>'


def _hist(values, title, xlabel, warn=None, fail=None, logx=False):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    fig, ax = plt.subplots(figsize=(5.4, 3.0), dpi=130)
    if logx:
        v = v[v > 0]
        lo, hi = max(v.min(), 1e-12), max(v.max(), v.min() * 1.0001)
        bins = np.logspace(math.log10(lo), math.log10(hi), 40) if hi > lo else 10
        ax.set_xscale("log")
    else:
        bins = 40
    ax.hist(v, bins=bins, color="#2f6fc6", alpha=0.85)
    ax.set_yscale("log")
    for val, col, lab in ((warn, "#d98a00", "warn"), (fail, "#d03b3b", "fail")):
        if val is not None:
            ax.axvline(val, color=col, ls="--", lw=1.4, label=f"{lab} {val:g}")
    if warn is not None or fail is not None:
        ax.legend(fontsize=8, frameon=False)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("cells (log)", fontsize=8)
    ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _worst_table(res, key, higher_is_worse, n=10):
    x = res["metrics"][key]
    idx = np.argsort(-x if higher_is_worse else x)[:n]
    rows = []
    starts = np.array([b["offset"] for b in res["blocks"]])
    for rank, g in enumerate(idx, 1):
        bi = int(np.searchsorted(starts, g, side="right") - 1)
        b = res["blocks"][bi]
        cx = ", ".join(f"{v:.4g}" for v in res["cc"][g])
        rows.append(f"<tr><td>{rank}</td><td>{_fmt(float(x[g]))}</td><td>{b['type']}</td>"
                    f"<td>{b['block']}</td><td>{g - b['offset']}</td><td>{cx}</td></tr>")
    return ("<table><tr><th>#</th><th>Value</th><th>Type</th><th>Block</th>"
            "<th>Index in block</th><th>Centroid (x, y, z)</th></tr>" + "".join(rows) + "</table>")


def build_report(res, title="CFD Mesh Quality Report", brand="PANSOFT Services", extras=None, viewer=True):
    extras = extras or {}
    chk = {c["key"]: c for c in res["checks"]}
    unit_size = "volume" if res["dim"] == 3 else "area"
    n_inv, n_zero = int(res["inverted"].sum()), int(res["zero"].sum())

    # Section: mesh summary
    types = ", ".join(f"{k}: {v:,}" for k, v in res["type_counts"].items())
    bb0, bb1 = res["bbox"]
    summary_rows = [
        ("Source", html.escape(res["source"])),
        ("Dimension", f"{res['dim']}D"),
        ("Points", f"{res['n_points']:,}"),
        ("Cells", f"{res['n_cells']:,} ({types})"),
        ("Interior / boundary faces", f"{res['n_interior_faces']:,} / {res['n_boundary_faces']:,}"),
        (f"Total {unit_size}", _fmt(res["total_size"])),
        ("Cell size (min / max)", f"{_fmt(res['cell_size_min'])} / {_fmt(res['cell_size_max'])}"),
        ("Bounding box", f"({', '.join(f'{v:.4g}' for v in bb0)}) to ({', '.join(f'{v:.4g}' for v in bb1)})"),
    ]
    summary_html = "<table>" + "".join(f"<tr><th style='width:30%'>{a}</th><td>{b}</td></tr>"
                                       for a, b in summary_rows) + "</table>"

    # Section: interactive viewer
    viewer_html = ""
    if viewer:
        payload = build_viewer_payload(res)
        if payload is not None:
            viewer_html = ("<h2>Mesh viewer</h2>"
                           "<p class='note'>Colour the cells by any quality metric, switch on <b>only problem cells</b> "
                           "to see where the warnings and failures are, and use <b>Cut</b> to slice through the mesh "
                           "and inspect the cells inside.</p>"
                           + VIEWER_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload)))
        else:
            reason = (f"the mesh has more than {res['viewer_max_cells']:,} cells"
                      if res["dim"] == 3 and res["n_cells"] > res["viewer_max_cells"] else "no geometry data was kept")
            viewer_html = ("<h2>Mesh viewer</h2><p class='note'>The built-in 3D viewer was skipped because "
                           f"{reason}. Use <code>--vtk annotated.vtu</code> and open the file in ParaView, "
                           "or raise the limit with <code>--viewer-max-cells</code>.</p>")

    # Section: metrics table
    rows = []
    for c in res["checks"]:
        thr = []
        if c["warn"] is not None:
            thr.append(f"warn {'>' if c['higher_is_worse'] else '<'} {c['warn']:g}")
        if c["fail"] is not None:
            thr.append(f"fail {'>' if c['higher_is_worse'] else '<'} {c['fail']:g}")
        rows.append(
            f"<tr><td><b>{c['name']}</b><br><span class='note'>{c['note']}</span></td>"
            f"<td>{_fmt(c['worst'])}</td><td>{_fmt(c['stats']['mean'])}</td>"
            f"<td>{'<br>'.join(thr) or '-'}</td><td>{c['n_warn']:,}</td><td>{c['n_fail']:,}</td>"
            f"<td>{_badge(c['status'])}</td></tr>")
    metrics_html = ("<table><tr><th>Metric</th><th>Worst cell</th><th>Mean</th><th>Thresholds</th>"
                    "<th>Cells beyond warn</th><th>Cells beyond fail</th><th>Status</th></tr>"
                    + "".join(rows) + "</table>")

    # Section: checklist
    def worst_status(*keys):
        s = [chk[k]["status"] for k in keys]
        return "FAIL" if "FAIL" in s else ("WARN" if "WARN" in s else "PASS")

    integrity = "FAIL" if (n_inv or n_zero) else ("WARN" if res["n_nonmanifold"] else "PASS")
    integrity_txt = (f"{n_inv:,} inverted cells, {n_zero:,} zero-{unit_size} cells, "
                     f"{res['n_nonmanifold']:,} faces shared by more than two cells.")

    yp = extras.get("yplus")
    if yp:
        y_status = "CALC"
        y_txt = (f"For target y+ = {yp['yplus']:g}: first-cell centre at y &asymp; {_fmt(yp['wall_distance'])} m, "
                 f"so first-cell height &asymp; <b>{_fmt(yp['first_cell_height'])} m</b> "
                 f"(Re = {_fmt(yp['reynolds'])}, flat-plate correlation). Compare with your actual first layer, "
                 f"then confirm y+ in the solver after the first run.")
    else:
        y_status = "MANUAL"
        y_txt = ("Match first-cell height to your wall treatment and target y+. Re-run the script with "
                 "<code>--yplus-target --velocity --length --density --viscosity</code> for an estimate, "
                 "then check y+ in the solver output.")

    g = extras.get("gci")
    if g:
        g_status = "CALC"
        if g.get("gci_fine") is not None:
            g_txt = (f"Apparent order p = {_fmt(g['p'])}; extrapolated value {_fmt(g['f_ext'])}; "
                     f"<b>GCI (fine grid) = {_fmt(100 * g['gci_fine'])} %</b>. {g['note']}")
        else:
            g_txt = f"<b>Not conclusive.</b> {g['note']}"
    else:
        g_status = "MANUAL"
        g_txt = ("Run at least three mesh levels and compare the quantity you care about (pressure drop, force, "
                 "temperature). Pass them with <code>--gci FINE MEDIUM COARSE --refinement-ratio R</code>.")

    checklist = [
        ("1", "Mesh integrity", integrity, integrity_txt),
        ("2", "Orthogonal quality and skewness", worst_status("skewness", "orthogonal_quality"),
         f"Worst skewness {_fmt(chk['skewness']['worst'])}; lowest orthogonal quality "
         f"{_fmt(chk['orthogonal_quality']['worst'])}. Check the worst cells, not just the average."),
        ("3", "Aspect ratio and smoothness", worst_status("aspect_ratio", "volume_ratio"),
         f"Max aspect ratio {_fmt(chk['aspect_ratio']['worst'])} (high values are normal in boundary layers); "
         f"max neighbour volume ratio {_fmt(chk['volume_ratio']['worst'])}."),
        ("4", "Boundary-layer resolution (y+)", y_status, y_txt),
        ("5", "Refine where the physics is", "MANUAL",
         "Wakes, shear layers, shocks, separation and heat-transfer surfaces need more cells than the bulk flow. "
         "Open the file written by <code>--vtk</code> in ParaView and colour by <code>cell_size</code> to check."),
        ("6", "Mesh independence study", g_status, g_txt),
        ("7", "Check beyond the mesh", "MANUAL",
         "Boundary conditions, domain size and inlet/outlet placement can drive the answer as much as the mesh."),
    ]
    checklist_html = ("<table><tr><th>#</th><th>Check</th><th>Status</th><th>Result / what to do</th></tr>"
                      + "".join(f"<tr><td>{a}</td><td><b>{b}</b></td><td>{_badge(c)}</td><td>{d}</td></tr>"
                                for a, b, c, d in checklist) + "</table>")

    # Section: plots
    plots = []
    for key, label, logx in (("skewness", "Skewness", False),
                             ("orthogonal_quality", "Orthogonal quality", False),
                             ("aspect_ratio", "Aspect ratio", True),
                             ("volume_ratio", "Neighbour volume ratio", True)):
        uri = _hist(res["metrics"][key], f"{label} distribution", label,
                    chk[key]["warn"], chk[key]["fail"], logx)
        if uri:
            plots.append(f'<img alt="{label} histogram" src="{uri}">')
    plots_html = f'<div class="grid">{"".join(plots)}</div>' if plots else "<p>matplotlib not installed - plots skipped.</p>"

    overall_txt = {"PASS": "No check exceeded its threshold.",
                   "WARN": "At least one check exceeded a warning threshold. Review the worst cells below.",
                   "FAIL": "At least one check failed. Fix the mesh before relying on results."}[res["overall"]]
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    brand_html = f" &middot; {html.escape(brand)}" if brand else ""

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>{html.escape(title)}</h1>
<div class="sub">{html.escape(res['source'])} &middot; generated {stamp}{brand_html}</div>

<div class="card"><span class="verdict">Overall: {_badge(res['overall'])}</span>
<p style="margin:8px 0 0">{overall_txt}</p></div>

<h2>Mesh summary</h2>{summary_html}

{viewer_html}

<h2>Quality metrics</h2>{metrics_html}
<p class="note">Skewness: equiangle for quad/hex/wedge/pyramid, equivolume deviation for triangle/tetrahedron.
Orthogonal quality: minimum cosine between face-area vectors and the cell-to-face and cell-to-neighbour centroid
vectors. Aspect ratio: longest / shortest cell edge. Thresholds are generic defaults, not solver limits.</p>

<h2>Mesh quality checklist</h2>{checklist_html}

<h2>Distributions</h2>{plots_html}

<h2>Worst cells</h2>
<h3>Highest skewness</h3>{_worst_table(res, 'skewness', True)}
<h3>Lowest orthogonal quality</h3>{_worst_table(res, 'orthogonal_quality', False)}
<h3>Highest aspect ratio</h3>{_worst_table(res, 'aspect_ratio', True)}
<p class="note">Block and index refer to the cell blocks in the mesh file as read by meshio.
Use <code>--vtk</code> to locate cells visually.</p>

<footer>mesh_quality_checker v{__version__}. This report checks mesh geometry only. A clean mesh does not prove that a
simulation is correct: verify against your solver's guidelines and validate against test data or a reference solution.
</footer></div></body></html>"""


# ----------------------------------------------------------------------------
# Demo mesh
# ----------------------------------------------------------------------------
def make_demo_mesh(path="demo_mesh.vtu", nx=40, ny=30, nz=12, seed=1):
    """Hex channel mesh with wall-normal stretching and a locally distorted region."""
    import meshio
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 4.0, nx + 1)
    y = np.linspace(0.0, 1.0, ny + 1)
    y = (1.0 - np.cos(np.pi * y)) / 2.0          # cluster near both walls
    z = np.linspace(0.0, 0.5, nz + 1)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    X = X + 0.35 * np.exp(-((X - 2.2) ** 2 + (Y - 0.5) ** 2) / 0.05) * Y     # swirl-like shear patch
    X = X + rng.normal(0, 0.004, X.shape)
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    idx = np.arange(pts.shape[0]).reshape(nx + 1, ny + 1, nz + 1)
    n0 = idx[:-1, :-1, :-1]
    hexes = np.stack([n0, idx[1:, :-1, :-1], idx[1:, 1:, :-1], idx[:-1, 1:, :-1],
                      idx[:-1, :-1, 1:], idx[1:, :-1, 1:], idx[1:, 1:, 1:], idx[:-1, 1:, 1:]],
                     axis=-1).reshape(-1, 8)
    meshio.write(path, meshio.Mesh(pts, [("hexahedron", hexes)]))
    return path


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate a CFD mesh quality report (HTML).")
    ap.add_argument("mesh", nargs="?", help="mesh file (.msh, .vtu, .vtk, .cgns, .med, .su2, ...)")
    ap.add_argument("-o", "--output", default="mesh_quality_report.html", help="HTML report path")
    ap.add_argument("--title", default="CFD Mesh Quality Report")
    ap.add_argument("--brand", default="PANSOFT Services", help="name shown in the report header ('' to hide)")
    ap.add_argument("--csv", help="write per-cell metrics to CSV")
    ap.add_argument("--json", help="write summary to JSON")
    ap.add_argument("--vtk", help="write mesh + quality fields (e.g. annotated.vtu) for ParaView")
    ap.add_argument("--demo", action="store_true", help="create and analyse a demo mesh")
    ap.add_argument("--no-viewer", action="store_true", help="do not embed the 3D viewer in the report")
    ap.add_argument("--viewer-max-cells", type=int, default=100000,
                    help="skip the embedded viewer above this many cells (default 100000; larger reports get big)")

    g = ap.add_argument_group("thresholds (defaults are generic guidance)")
    g.add_argument("--skew-warn", type=float, default=DEFAULT_THRESHOLDS["skewness"]["warn"])
    g.add_argument("--skew-fail", type=float, default=DEFAULT_THRESHOLDS["skewness"]["fail"])
    g.add_argument("--oq-warn", type=float, default=DEFAULT_THRESHOLDS["orthogonal_quality"]["warn"])
    g.add_argument("--oq-fail", type=float, default=DEFAULT_THRESHOLDS["orthogonal_quality"]["fail"])
    g.add_argument("--ar-warn", type=float, default=DEFAULT_THRESHOLDS["aspect_ratio"]["warn"])
    g.add_argument("--vr-warn", type=float, default=DEFAULT_THRESHOLDS["volume_ratio"]["warn"])

    y = ap.add_argument_group("y+ estimate (all five required together; SI units)")
    y.add_argument("--yplus-target", type=float)
    y.add_argument("--velocity", type=float, help="free-stream velocity [m/s]")
    y.add_argument("--length", type=float, help="reference length [m]")
    y.add_argument("--density", type=float, help="density [kg/m3]")
    y.add_argument("--viscosity", type=float, help="dynamic viscosity [Pa s]")

    c = ap.add_argument_group("mesh independence (GCI)")
    c.add_argument("--gci", nargs=3, type=float, metavar=("FINE", "MEDIUM", "COARSE"),
                   help="same quantity from fine, medium and coarse meshes")
    c.add_argument("--refinement-ratio", type=float, help="constant cell-size ratio between meshes (e.g. 1.5)")

    a = ap.parse_args(argv)

    if a.demo:
        a.mesh = make_demo_mesh()
        print(f"Created demo mesh: {a.mesh}")
    if not a.mesh:
        ap.error("provide a mesh file or use --demo")

    yp_args = [a.yplus_target, a.velocity, a.length, a.density, a.viscosity]
    if any(v is not None for v in yp_args) and not all(v is not None for v in yp_args):
        ap.error("the y+ estimate needs --yplus-target, --velocity, --length, --density and --viscosity")
    if a.gci and (not a.refinement_ratio or a.refinement_ratio <= 1):
        ap.error("--gci needs --refinement-ratio greater than 1")

    thresholds = {
        "skewness": {"warn": a.skew_warn, "fail": a.skew_fail},
        "orthogonal_quality": {"warn": a.oq_warn, "fail": a.oq_fail},
        "aspect_ratio": {"warn": a.ar_warn},
        "volume_ratio": {"warn": a.vr_warn},
    }
    mesh = load_mesh(a.mesh)
    res = analyze_mesh(mesh, thresholds, source=os.path.basename(a.mesh),
                       viewer_max_cells=0 if a.no_viewer else a.viewer_max_cells)

    extras = {}
    if all(v is not None for v in yp_args):
        extras["yplus"] = first_cell_height(a.yplus_target, a.velocity, a.length, a.density, a.viscosity)
    if a.gci:
        extras["gci"] = gci(*a.gci, a.refinement_ratio)

    with open(a.output, "w", encoding="utf-8") as fh:
        fh.write(build_report(res, a.title, a.brand, extras, viewer=not a.no_viewer))
    if a.csv:
        write_csv(res, a.csv)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(result_summary(res, extras), fh, indent=2, default=float)
    if a.vtk:
        write_vtk(mesh, res, a.vtk)

    print(f"{res['n_cells']:,} cells ({res['dim']}D) -> overall {res['overall']}")
    for ch in res["checks"]:
        print(f"  {ch['name']:<24} worst {_fmt(ch['worst']):>10}   {ch['status']}")
    print(f"Report written to {a.output}")
    return 2 if res["overall"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
