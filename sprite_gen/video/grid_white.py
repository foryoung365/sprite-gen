# SPDX-License-Identifier: Apache-2.0
"""`sprite-gen grid-white` — arbitrary-pitch 8-direction matte clay white-model renderer.

Generates locked camera-pitch, yaw, proportion, and ground-pivot matte clay
reference PNGs (`<out_dir>/p<deg>_clean/<DIR>.png`), exact projection metadata
(`p<deg>_meta.json`), and a labeled 4x2 contact sheet (`p<deg>_turnaround_grid.png`).

Supports five built-in parametric 3D clay mannequin presets (`biped`, `mecha`,
`crawler`, `tracked`, `flyer`) with optional asymmetric `--handed` cues rendered
by a pure-NumPy supersampled Z-buffer clay renderer, plus external 3D `--mesh`
assets (`.glb`, `.gltf`, `.obj`, `.fbx`) via headless Blender Cycles (silent
`--background --factory-startup`) with a pure-NumPy fallback loader for `.obj`
and `.glb`.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from sprite_gen._deps import np
from sprite_gen.util.console import utf8_streams

PROG = "grid-white"

# Standard 8-direction compass convention (clockwise from viewer):
#   S=0°, SE=45°, E=90°, NE=135°, N=180°, NW=225°, W=270°, SW=315°
DIRECTIONS: tuple[tuple[str, float], ...] = (
    ("S", 0.0),
    ("SE", 45.0),
    ("E", 90.0),
    ("NE", 135.0),
    ("N", 180.0),
    ("NW", 225.0),
    ("W", 270.0),
    ("SW", 315.0),
)
DIR_YAW: dict[str, float] = dict(DIRECTIONS)
DIR_ORDER: tuple[str, ...] = tuple(name for name, _ in DIRECTIONS)
DIR_ARROWS: dict[str, str] = {
    "S": "↓",
    "SE": "↘",
    "E": "→",
    "NE": "↗",
    "N": "↑",
    "NW": "↖",
    "W": "←",
    "SW": "↙",
}

PRESETS: tuple[str, ...] = ("biped", "mecha", "crawler", "tracked", "flyer")
HANDED_MODES: tuple[str, ...] = ("none", "shield-left", "weapon-right", "dual")
RENDERERS: tuple[str, ...] = ("auto", "software", "blender")
SENSOR_WIDTH_MM = 36.0
DEFAULT_BLENDER_MAC = Path("/Applications/Blender.app/Contents/MacOS/Blender")


@dataclass
class MeshData:
    """Indexed triangle mesh in model space (+Z up, front facing -Y, right -X, left +X)."""

    vertices: Any  # float32 (N, 3)
    faces: Any  # int32 (M, 3)
    normals: Any  # float32 (N, 3)
    ao: Any  # float32 (N,)
    albedo: Any  # float32 (N,)
    hover_ground: bool = False  # If True, keep mesh Z as authored above Z=0 ground pivot


# ---------------------------------------------------------------------------
# Parametric 3D Primitive Builders (outward CCW winding)
# ---------------------------------------------------------------------------

def _rot_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> Any:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return mz @ my @ mx


def _transform_mesh(
    mesh: MeshData,
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> MeshData:
    verts = mesh.vertices.astype(np.float32, copy=True)
    norms = mesh.normals.astype(np.float32, copy=True)
    if any(abs(a) > 1e-6 for a in rot_deg):
        rmat = _rot_matrix_xyz(*rot_deg)
        verts = verts @ rmat.T
        norms = norms @ rmat.T
        nlen = np.linalg.norm(norms, axis=1, keepdims=True)
        norms = np.where(nlen > 1e-6, norms / np.maximum(nlen, 1e-6), norms)
    if any(abs(t) > 1e-6 for t in translate):
        verts = verts + np.array(translate, dtype=np.float32)
    return MeshData(verts, mesh.faces.copy(), norms, mesh.ao.copy(), mesh.albedo.copy(), mesh.hover_ground)


def _merge_meshes(parts: Sequence[MeshData], *, hover_ground: bool = False) -> MeshData:
    verts_list, faces_list, norms_list, ao_list, alb_list = [], [], [], [], []
    offset = 0
    for p in parts:
        verts_list.append(p.vertices.astype(np.float32))
        faces_list.append(p.faces.astype(np.int32) + offset)
        norms_list.append(p.normals.astype(np.float32))
        ao_list.append(p.ao.astype(np.float32))
        alb_list.append(p.albedo.astype(np.float32))
        offset += p.vertices.shape[0]
    return MeshData(
        vertices=np.concatenate(verts_list, axis=0),
        faces=np.concatenate(faces_list, axis=0),
        normals=np.concatenate(norms_list, axis=0),
        ao=np.concatenate(ao_list, axis=0),
        albedo=np.concatenate(alb_list, axis=0),
        hover_ground=hover_ground,
    )


def _make_box(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    taper_top: tuple[float, float] = (1.0, 1.0),
    taper_bot: tuple[float, float] = (1.0, 1.0),
    ao: float = 1.0,
    albedo: float = 1.0,
) -> MeshData:
    """Create a crisp flat-shaded box / tapered frustum box with outward CCW faces."""
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    bx, by = taper_bot
    tx, ty = taper_top

    # 8 corners: 0..3 bottom (-hz), 4..7 top (+hz)
    c = np.array(
        [
            [-hx * bx, -hy * by, -hz],  # 0: -x, -y, -z
            [+hx * bx, -hy * by, -hz],  # 1: +x, -y, -z
            [+hx * bx, +hy * by, -hz],  # 2: +x, +y, -z
            [-hx * bx, +hy * by, -hz],  # 3: -x, +y, -z
            [-hx * tx, -hy * ty, +hz],  # 4: -x, -y, +z
            [+hx * tx, -hy * ty, +hz],  # 5: +x, -y, +z
            [+hx * tx, +hy * ty, +hz],  # 6: +x, +y, +z
            [-hx * tx, +hy * ty, +hz],  # 7: -x, +y, +z
        ],
        dtype=np.float32,
    )
    # 6 outward-facing quads
    quads = (
        (0, 1, 5, 4),  # front (-Y)
        (2, 3, 7, 6),  # back (+Y)
        (1, 2, 6, 5),  # left (+X)
        (3, 0, 4, 7),  # right (-X)
        (4, 5, 6, 7),  # top (+Z)
        (3, 2, 1, 0),  # bottom (-Z)
    )
    verts = []
    norms = []
    faces = []
    for q_idx, (i0, i1, i2, i3) in enumerate(quads):
        p0, p1, p2, p3 = c[i0], c[i1], c[i2], c[i3]
        n = np.cross(p1 - p0, p2 - p0)
        nlen = float(np.linalg.norm(n))
        n = n / nlen if nlen > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        base = q_idx * 4
        verts.extend([p0, p1, p2, p3])
        norms.extend([n, n, n, n])
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])

    v_arr = np.asarray(verts, dtype=np.float32)
    n_arr = np.asarray(norms, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    # Subtle bottom-face AO darkening for sculptural crease contrast
    ao_arr = np.full(v_arr.shape[0], ao, dtype=np.float32)
    ao_arr[20:24] *= 0.78
    alb_arr = np.full(v_arr.shape[0], albedo, dtype=np.float32)
    mesh = MeshData(v_arr, f_arr, n_arr, ao_arr, alb_arr)
    return _transform_mesh(mesh, translate=center, rot_deg=rot_deg)


def _make_ellipsoid(
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    *,
    lat: int = 7,
    lon: int = 12,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ao: float = 1.0,
    albedo: float = 1.0,
) -> MeshData:
    """Create a smooth-shaded UV ellipsoid with outward normals."""
    rx, ry, rz = radii
    phis = np.linspace(-0.5 * math.pi, 0.5 * math.pi, lat + 1)
    thetas = np.linspace(0.0, 2.0 * math.pi, lon + 1)

    verts = []
    norms = []
    for phi in phis:
        cp, sp = math.cos(phi), math.sin(phi)
        for theta in thetas:
            ct, st = math.cos(theta), math.sin(theta)
            vx, vy, vz = rx * cp * ct, ry * cp * st, rz * sp
            nx = (cp * ct) / max(rx, 1e-5)
            ny = (cp * st) / max(ry, 1e-5)
            nz = sp / max(rz, 1e-5)
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            verts.append([vx, vy, vz])
            norms.append([nx / nlen, ny / nlen, nz / nlen])

    faces = []
    stride = lon + 1
    for i in range(lat):
        for j in range(lon):
            p00 = i * stride + j
            p01 = p00 + 1
            p10 = (i + 1) * stride + j
            p11 = p10 + 1
            if i > 0:
                faces.append([p00, p01, p11])
            if i < lat - 1:
                faces.append([p00, p11, p10])

    v_arr = np.asarray(verts, dtype=np.float32)
    n_arr = np.asarray(norms, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    ao_arr = np.full(v_arr.shape[0], ao, dtype=np.float32)
    alb_arr = np.full(v_arr.shape[0], albedo, dtype=np.float32)
    return _transform_mesh(MeshData(v_arr, f_arr, n_arr, ao_arr, alb_arr), translate=center, rot_deg=rot_deg)


def _make_cylinder(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    *,
    segments: int = 10,
    cap: bool = True,
    ao: float = 1.0,
    albedo: float = 1.0,
) -> MeshData:
    """Create a tapered cylinder / limb segment between p0 and p1 with smooth side normals."""
    a0 = np.array(p0, dtype=np.float32)
    a1 = np.array(p1, dtype=np.float32)
    axis = a1 - a0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        axis_u = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        axis_u = axis / length

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(axis_u[2])) > 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u = np.cross(ref, axis_u)
    u = u / max(float(np.linalg.norm(u)), 1e-6)
    v = np.cross(axis_u, u)

    angles = np.linspace(0.0, 2.0 * math.pi, segments + 1)
    slope = (r0 - r1) / max(length, 1e-5)

    verts = []
    norms = []
    for ang in angles:
        ca, sa = math.cos(ang), math.sin(ang)
        radial = ca * u + sa * v
        n = radial + slope * axis_u
        n = n / max(float(np.linalg.norm(n)), 1e-6)
        verts.append(a0 + r0 * radial)
        norms.append(n)
        verts.append(a1 + r1 * radial)
        norms.append(n)

    faces = []
    for j in range(segments):
        b0 = j * 2
        t0 = b0 + 1
        b1 = (j + 1) * 2
        t1 = b1 + 1
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])

    if cap:
        # Bottom cap (-axis_u)
        if r0 > 1e-5:
            c_bot = len(verts)
            verts.append(a0)
            norms.append(-axis_u)
            ring_start = len(verts)
            for ang in angles[:-1]:
                radial = math.cos(ang) * u + math.sin(ang) * v
                verts.append(a0 + r0 * radial)
                norms.append(-axis_u)
            for j in range(segments):
                faces.append([c_bot, ring_start + (j + 1) % segments, ring_start + j])
        # Top cap (+axis_u)
        if r1 > 1e-5:
            c_top = len(verts)
            verts.append(a1)
            norms.append(axis_u)
            ring_start = len(verts)
            for ang in angles[:-1]:
                radial = math.cos(ang) * u + math.sin(ang) * v
                verts.append(a1 + r1 * radial)
                norms.append(axis_u)
            for j in range(segments):
                faces.append([c_top, ring_start + j, ring_start + (j + 1) % segments])

    v_arr = np.asarray(verts, dtype=np.float32)
    n_arr = np.asarray(norms, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    ao_arr = np.full(v_arr.shape[0], ao, dtype=np.float32)
    alb_arr = np.full(v_arr.shape[0], albedo, dtype=np.float32)
    return MeshData(v_arr, f_arr, n_arr, ao_arr, alb_arr)


# ---------------------------------------------------------------------------
# Handedness Cues (Anatomical Left = +X, Anatomical Right = -X, Front = -Y)
# ---------------------------------------------------------------------------

def _handed_attachments(preset: str, handed: str) -> list[MeshData]:
    if handed == "none":
        return []
    parts: list[MeshData] = []
    want_shield = handed in ("shield-left", "dual")
    want_weapon = handed in ("weapon-right", "dual")

    if preset in ("biped", "mecha"):
        is_mecha = preset == "mecha"
        if want_shield:
            # Tall rectangular tower shield on anatomical LEFT (+X), broad face facing forward (-Y) angled outward
            sx = 0.54 if is_mecha else 0.44
            sy = -0.20 if is_mecha else -0.17
            sz = 0.72 if is_mecha else 0.92
            dims = (0.46, 0.11, 0.74) if is_mecha else (0.38, 0.09, 0.66)
            parts.append(_make_box((sx, sy, sz), dims, rot_deg=(0.0, 0.0, -20.0), ao=1.02, albedo=1.03))
            # Front shield boss ridge on -Y face so front vs back face is readable
            parts.append(_make_box((sx + 0.02, sy - 0.06, sz), (0.14, 0.05, 0.40), rot_deg=(0.0, 0.0, -20.0), ao=0.92, albedo=0.90))
        if want_weapon:
            # Heavy raised hammer / mace on anatomical RIGHT (-X)
            wx = -0.56 if is_mecha else -0.45
            wy = -0.14 if is_mecha else -0.12
            wz = 0.88 if is_mecha else 1.05
            # Shaft
            parts.append(_make_cylinder((wx, wy, wz - 0.34), (wx - 0.08, wy - 0.06, wz + 0.44), 0.045, 0.045, segments=8, ao=0.92))
            # Heavy hammer head
            h_dims = (0.34, 0.24, 0.26) if is_mecha else (0.26, 0.18, 0.20)
            parts.append(_make_box((wx - 0.10, wy - 0.08, wz + 0.46), h_dims, rot_deg=(0.0, 12.0, -8.0), ao=1.02, albedo=1.02))
    elif preset == "crawler":
        if want_shield:
            parts.append(_make_box((0.52, -0.26, 0.46), (0.10, 0.44, 0.42), rot_deg=(0.0, 0.0, 24.0), ao=1.02, albedo=1.03))
        if want_weapon:
            parts.append(_make_cylinder((-0.36, -0.12, 0.56), (-0.52, -0.78, 0.62), 0.08, 0.055, segments=10, ao=0.98))
            parts.append(_make_box((-0.40, -0.14, 0.56), (0.18, 0.28, 0.20), ao=0.96))
    elif preset == "tracked":
        if want_shield:
            parts.append(_make_box((0.64, -0.10, 0.52), (0.10, 0.72, 0.48), rot_deg=(0.0, -8.0, 0.0), ao=1.02, albedo=1.03))
        if want_weapon:
            parts.append(_make_box((-0.56, 0.02, 0.86), (0.22, 0.36, 0.24), ao=0.98))
            parts.append(_make_cylinder((-0.56, -0.14, 0.88), (-0.56, -0.82, 0.90), 0.06, 0.045, segments=10, ao=0.95))
    elif preset == "flyer":
        if want_shield:
            parts.append(_make_box((0.64, -0.12, 0.92), (0.12, 0.54, 0.34), rot_deg=(0.0, 10.0, 14.0), ao=1.02, albedo=1.03))
        if want_weapon:
            parts.append(_make_cylinder((-0.56, 0.05, 0.86), (-0.56, -0.76, 0.86), 0.075, 0.045, segments=10, ao=0.98))
            parts.append(_make_box((-0.56, 0.06, 0.88), (0.18, 0.32, 0.18), ao=0.96))
    return parts


# ---------------------------------------------------------------------------
# Five Built-in Parametric Clay Mannequins
# ---------------------------------------------------------------------------

def build_preset_mesh(preset: str, handed: str = "none") -> MeshData:
    """Build a crisp sculptural clay mannequin mesh for one of the 5 built-in presets."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {', '.join(PRESETS)}")
    if handed not in HANDED_MODES:
        raise ValueError(f"Unknown handed mode {handed!r}; expected one of {', '.join(HANDED_MODES)}")

    parts: list[MeshData] = []
    hover_ground = False

    if preset == "biped":
        # Humanoid clay mannequin (~1.80 m tall), front facing -Y
        # Head + visor/nose ridge so facing direction is unmistakable
        parts.append(_make_ellipsoid((0.0, -0.01, 1.63), (0.135, 0.148, 0.165), lat=7, lon=12, albedo=1.02))
        parts.append(_make_box((0.0, -0.145, 1.63), (0.15, 0.055, 0.055), ao=0.82, albedo=0.80))  # front visor band
        parts.append(_make_box((0.0, -0.155, 1.595), (0.04, 0.05, 0.065), ao=0.94, albedo=1.00))  # nose bridge
        parts.append(_make_cylinder((0.0, 0.0, 1.41), (0.0, 0.0, 1.51), 0.065, 0.058, segments=10, ao=0.88))  # neck
        # Torso (chest + waist + pelvis)
        parts.append(_make_box((0.0, 0.0, 1.24), (0.42, 0.24, 0.36), taper_top=(1.06, 1.02), taper_bot=(0.76, 0.86), albedo=1.01))
        parts.append(_make_box((0.0, -0.115, 1.28), (0.28, 0.06, 0.18), taper_bot=(0.82, 0.9), ao=0.98, albedo=1.03))  # chest plate
        parts.append(_make_box((0.0, 0.0, 0.96), (0.34, 0.22, 0.22), taper_top=(0.94, 0.95), taper_bot=(1.04, 0.98), ao=0.92))  # pelvis
        # Subtle rear pack (+Y) so back vs front is always clear
        parts.append(_make_box((0.0, 0.175, 1.24), (0.26, 0.12, 0.28), taper_top=(0.92, 0.9), ao=0.92, albedo=0.94))
        # Shoulders & Arms (right = -X, left = +X)
        for sx in (-1.0, 1.0):
            parts.append(_make_ellipsoid((sx * 0.27, 0.0, 1.36), (0.105, 0.105, 0.095), lat=6, lon=10, albedo=1.02))
            parts.append(_make_cylinder((sx * 0.29, 0.0, 1.34), (sx * 0.34, -0.02, 1.04), 0.072, 0.058, segments=10, ao=0.96))
            parts.append(_make_ellipsoid((sx * 0.34, -0.02, 1.03), (0.062, 0.062, 0.062), lat=5, lon=8, ao=0.90))
            parts.append(_make_cylinder((sx * 0.34, -0.02, 1.02), (sx * 0.35, -0.09, 0.74), 0.058, 0.046, segments=10, ao=0.95))
            parts.append(_make_ellipsoid((sx * 0.35, -0.10, 0.70), (0.055, 0.062, 0.068), lat=5, lon=8, ao=0.92))
        # Legs & forward-pointing feet (toes toward -Y)
        for sx in (-1.0, 1.0):
            parts.append(_make_cylinder((sx * 0.12, 0.0, 0.90), (sx * 0.14, -0.01, 0.48), 0.095, 0.074, segments=10, ao=0.94))
            parts.append(_make_ellipsoid((sx * 0.14, -0.02, 0.47), (0.076, 0.078, 0.072), lat=5, lon=8, ao=0.90))
            parts.append(_make_cylinder((sx * 0.14, -0.01, 0.46), (sx * 0.145, 0.01, 0.09), 0.072, 0.056, segments=10, ao=0.92))
            parts.append(_make_box((sx * 0.15, -0.06, 0.05), (0.12, 0.26, 0.10), taper_top=(0.86, 0.80), ao=0.88))

    elif preset == "mecha":
        # Stout boxy SD mecha (~1.58 m tall) matching high-top-down tactical readability
        # Boxy flat-topped helmet + bright-contrast recessed horizontal visor facing -Y
        parts.append(_make_box((0.0, 0.0, 1.38), (0.38, 0.34, 0.34), taper_top=(0.94, 0.94), albedo=1.03))
        parts.append(_make_box((0.0, -0.175, 1.38), (0.28, 0.05, 0.085), ao=0.72, albedo=0.74))  # front visor slit
        parts.append(_make_box((0.0, -0.04, 1.56), (0.20, 0.24, 0.05), taper_top=(0.85, 0.85), ao=0.98, albedo=1.04))  # crown cap
        # Square armored chest & waist
        parts.append(_make_box((0.0, 0.0, 0.94), (0.56, 0.40, 0.52), taper_top=(1.04, 1.0), taper_bot=(0.86, 0.92), albedo=1.01))
        parts.append(_make_box((0.0, -0.21, 0.98), (0.42, 0.08, 0.30), taper_bot=(0.88, 0.9), ao=0.96, albedo=1.04))  # front chest armor
        parts.append(_make_box((0.0, 0.0, 0.62), (0.44, 0.32, 0.18), ao=0.86, albedo=0.92))  # waist / pelvis block
        # Square rear backpack (+Y) with twin bottom thrusters
        parts.append(_make_box((0.0, 0.30, 1.00), (0.42, 0.22, 0.42), taper_top=(0.94, 0.92), ao=0.94, albedo=0.96))
        for sx in (-1.0, 1.0):
            parts.append(_make_box((sx * 0.11, 0.31, 0.74), (0.11, 0.11, 0.12), taper_top=(0.80, 0.80), ao=0.80, albedo=0.82))
        # Broad blocky shoulder pauldrons & stout arms
        for sx in (-1.0, 1.0):
            parts.append(_make_box((sx * 0.43, 0.0, 1.12), (0.28, 0.32, 0.28), taper_top=(0.92, 0.92), albedo=1.04))
            parts.append(_make_cylinder((sx * 0.42, 0.0, 0.98), (sx * 0.45, -0.02, 0.78), 0.085, 0.075, segments=8, ao=0.88))
            parts.append(_make_box((sx * 0.45, -0.05, 0.64), (0.18, 0.20, 0.26), taper_bot=(0.92, 0.92), ao=0.95, albedo=1.00))
        # Stout blocky armored legs + wide forward wedge feet
        for sx in (-1.0, 1.0):
            parts.append(_make_box((sx * 0.18, 0.0, 0.42), (0.22, 0.24, 0.34), taper_bot=(0.92, 0.92), ao=0.94))
            parts.append(_make_box((sx * 0.19, -0.01, 0.20), (0.24, 0.26, 0.20), ao=0.92))
            parts.append(_make_box((sx * 0.19, -0.09, 0.065), (0.24, 0.38, 0.13), taper_top=(0.86, 0.72), ao=0.88, albedo=1.02))

    elif preset == "crawler":
        # Low-slung 6-leg mechanical/insectoid chassis (~1.00 m tall, ~1.56 m wide)
        # Main central thorax + elevated rear carapace (+Y)
        parts.append(_make_ellipsoid((0.0, -0.05, 0.48), (0.34, 0.42, 0.22), lat=7, lon=12, albedo=1.01))
        parts.append(_make_ellipsoid((0.0, 0.36, 0.58), (0.38, 0.42, 0.28), lat=7, lon=12, rot_deg=(12.0, 0.0, 0.0), albedo=1.03))
        parts.append(_make_box((0.0, 0.38, 0.82), (0.24, 0.32, 0.10), taper_top=(0.75, 0.8), ao=0.96, albedo=1.04))  # dorsal ridge
        # Forward sensor head (-Y) + twin optical lenses + mandibles
        parts.append(_make_box((0.0, -0.50, 0.46), (0.34, 0.28, 0.22), taper_top=(0.86, 0.86), albedo=1.02))
        parts.append(_make_box((0.0, -0.65, 0.47), (0.22, 0.06, 0.09), ao=0.72, albedo=0.74))  # front sensor visor
        for sx in (-1.0, 1.0):
            parts.append(_make_cylinder((sx * 0.14, -0.60, 0.40), (sx * 0.19, -0.78, 0.34), 0.048, 0.024, segments=8, ao=0.92))
        # 6 articulated legs (3 per side: front, mid, rear) planted firmly at Z=0
        leg_specs = [
            (-0.28, -0.44, -0.56, 0.62, 0.76),  # front
            (0.02, -0.02, -0.04, 0.68, 0.82),   # mid
            (0.32, 0.46, 0.60, 0.64, 0.78),     # rear
        ]
        for y_hip, y_knee, y_foot, x_knee, x_foot in leg_specs:
            for sx in (-1.0, 1.0):
                p_hip = (sx * 0.28, y_hip, 0.44)
                p_knee = (sx * x_knee, y_knee, 0.62)
                p_foot = (sx * x_foot, y_foot, 0.04)
                parts.append(_make_cylinder(p_hip, p_knee, 0.065, 0.055, segments=8, ao=0.94))
                parts.append(_make_ellipsoid(p_knee, (0.068, 0.068, 0.068), lat=5, lon=8, ao=0.92, albedo=1.02))
                parts.append(_make_cylinder(p_knee, p_foot, 0.055, 0.036, segments=8, ao=0.90))
                parts.append(_make_box((p_foot[0], p_foot[1], 0.03), (0.10, 0.10, 0.06), taper_top=(0.75, 0.75), ao=0.84))

    elif preset == "tracked":
        # Armored tank/turret body on twin side tracks (~1.16 m tall)
        # Twin side tracks (-X and +X) resting cleanly at Z=0
        for sx in (-1.0, 1.0):
            parts.append(_make_box((sx * 0.44, 0.02, 0.22), (0.28, 1.24, 0.44), taper_top=(0.96, 0.92), ao=0.86, albedo=0.88))
            # Front/rear sloped track ends
            parts.append(_make_cylinder((sx * 0.44 - 0.14, -0.58, 0.22), (sx * 0.44 + 0.14, -0.58, 0.22), 0.20, 0.20, segments=10, ao=0.85, albedo=0.86))
            parts.append(_make_cylinder((sx * 0.44 - 0.14, 0.62, 0.22), (sx * 0.44 + 0.14, 0.62, 0.22), 0.20, 0.20, segments=10, ao=0.85, albedo=0.86))
        # Armored hull with forward sloped glacis (-Y) and rear exhaust (+Y)
        parts.append(_make_box((0.0, 0.04, 0.42), (0.76, 1.18, 0.36), taper_top=(0.92, 0.88), albedo=1.00))
        parts.append(_make_box((0.0, -0.60, 0.34), (0.64, 0.26, 0.22), rot_deg=(24.0, 0.0, 0.0), taper_top=(0.90, 0.80), albedo=1.03))
        # Rear exhaust deck (+Y)
        parts.append(_make_box((0.0, 0.56, 0.54), (0.56, 0.24, 0.18), ao=0.86, albedo=0.86))
        for sx in (-1.0, 1.0):
            parts.append(_make_cylinder((sx * 0.18, 0.66, 0.54), (sx * 0.18, 0.78, 0.62), 0.055, 0.055, segments=8, ao=0.80, albedo=0.80))
        # Rotating turret + cupola + long forward cannon barrel (-Y)
        parts.append(_make_box((0.0, 0.02, 0.78), (0.64, 0.68, 0.36), taper_top=(0.82, 0.82), albedo=1.03))
        parts.append(_make_cylinder((0.12, 0.10, 0.96), (0.12, 0.10, 1.10), 0.14, 0.12, segments=10, albedo=1.02))  # cupola
        parts.append(_make_box((0.0, -0.34, 0.78), (0.28, 0.14, 0.22), ao=0.94, albedo=1.00))  # mantlet
        parts.append(_make_cylinder((0.0, -0.38, 0.79), (0.0, -1.24, 0.81), 0.068, 0.052, segments=12, ao=0.98, albedo=1.02))  # main barrel
        parts.append(_make_cylinder((0.0, -1.16, 0.81), (0.0, -1.29, 0.81), 0.088, 0.082, segments=10, ao=0.92, albedo=0.95))  # muzzle brake

    elif preset == "flyer":
        # Hovering drone/gunship sitting cleanly above ground pivot Z=0 (hovering Z ~ 0.42..1.42)
        hover_ground = True
        # Fuselage + pointed forward nose cone (-Y) + cockpit canopy
        parts.append(_make_ellipsoid((0.0, 0.04, 0.92), (0.32, 0.62, 0.24), lat=8, lon=14, albedo=1.02))
        parts.append(_make_cylinder((0.0, -0.42, 0.90), (0.0, -0.92, 0.86), 0.21, 0.03, segments=12, albedo=1.04))  # nose cone
        parts.append(_make_ellipsoid((0.0, -0.24, 1.07), (0.18, 0.28, 0.13), lat=6, lon=10, ao=0.80, albedo=0.78))  # dark canopy visor
        # Ventral sensor pod
        parts.append(_make_box((0.0, -0.26, 0.68), (0.20, 0.28, 0.14), taper_bot=(0.75, 0.75), ao=0.86, albedo=0.92))
        # Swept twin side wings + outboard thruster pods
        for sx in (-1.0, 1.0):
            parts.append(_make_box((sx * 0.56, 0.14, 0.94), (0.64, 0.34, 0.09), rot_deg=(0.0, sx * -6.0, sx * 16.0), taper_top=(0.88, 0.82), albedo=1.02))
            parts.append(_make_cylinder((sx * 0.82, 0.38, 0.92), (sx * 0.82, -0.14, 0.92), 0.11, 0.10, segments=10, ao=0.94, albedo=0.96))
            parts.append(_make_cylinder((sx * 0.82, 0.40, 0.92), (sx * 0.82, 0.49, 0.92), 0.085, 0.065, segments=10, ao=0.78, albedo=0.78))
        # Tail boom & dorsal stabilizer fin (+Y)
        parts.append(_make_box((0.0, 0.66, 0.96), (0.16, 0.44, 0.14), taper_top=(0.75, 0.92), albedo=0.98))
        parts.append(_make_box((0.0, 0.78, 1.22), (0.07, 0.28, 0.36), rot_deg=(-14.0, 0.0, 0.0), taper_top=(0.85, 0.65), albedo=1.03))
        parts.append(_make_box((0.0, 0.82, 0.98), (0.56, 0.18, 0.06), taper_top=(0.85, 0.85), albedo=1.00))

    parts.extend(_handed_attachments(preset, handed))
    mesh = _merge_meshes(parts, hover_ground=hover_ground)
    return _normalize_mesh_placement(mesh, keep_hover=hover_ground)


def _normalize_mesh_placement(mesh: MeshData, *, keep_hover: bool = False) -> MeshData:
    """Center mesh in X/Y around origin and place feet at Z=0 (unless keep_hover=True)."""
    verts = mesh.vertices.astype(np.float32, copy=True)
    min_v = verts.min(axis=0)
    max_v = verts.max(axis=0)
    cx = 0.5 * (float(min_v[0]) + float(max_v[0]))
    cy = 0.5 * (float(min_v[1]) + float(max_v[1]))
    verts[:, 0] -= cx
    verts[:, 1] -= cy
    if not keep_hover:
        verts[:, 2] -= float(min_v[2])
    return MeshData(verts, mesh.faces.copy(), mesh.normals.copy(), mesh.ao.copy(), mesh.albedo.copy(), keep_hover)


# ---------------------------------------------------------------------------
# Pure-NumPy Mesh Loaders (.obj & .glb fallback when Blender is unavailable)
# ---------------------------------------------------------------------------

def _compute_smooth_normals(verts: Any, faces: Any) -> Any:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vnorm = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vnorm, faces[:, 0], fn)
    np.add.at(vnorm, faces[:, 1], fn)
    np.add.at(vnorm, faces[:, 2], fn)
    nlen = np.linalg.norm(vnorm, axis=1, keepdims=True)
    return np.where(nlen > 1e-6, vnorm / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))


def load_obj_mesh(path: Path) -> MeshData:
    """Load a Wavefront .obj mesh into pure NumPy arrays."""
    verts_list: list[list[float]] = []
    faces_list: list[list[int]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = []
            for tok in parts[1:]:
                vi = int(tok.split("/")[0])
                idxs.append(vi - 1 if vi > 0 else len(verts_list) + vi)
            for k in range(1, len(idxs) - 1):
                faces_list.append([idxs[0], idxs[k], idxs[k + 1]])
    if not verts_list or not faces_list:
        raise SystemExit(f"{PROG}: .obj file contains no geometry: {path}")
    verts = np.asarray(verts_list, dtype=np.float32)
    faces = np.asarray(faces_list, dtype=np.int32)
    norms = _compute_smooth_normals(verts, faces)
    ao = np.ones(verts.shape[0], dtype=np.float32)
    albedo = np.ones(verts.shape[0], dtype=np.float32)
    return _normalize_mesh_placement(MeshData(verts, faces, norms, ao, albedo))


def load_glb_mesh(path: Path) -> MeshData:
    """Load a binary glTF 2.0 (.glb) mesh into pure NumPy arrays (converted from glTF Y-up to Z-up)."""
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise SystemExit(f"{PROG}: invalid .glb header: {path}")
    _magic, _version, _length = struct.unpack_from("<4sII", data, 0)
    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_blob: bytes = b""
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == b"JSON":
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == b"BIN\x00":
            bin_blob = chunk_data
    if gltf_json is None:
        raise SystemExit(f"{PROG}: .glb missing JSON chunk: {path}")

    comp_dtype = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_count = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    accessors = gltf_json.get("accessors", [])
    views = gltf_json.get("bufferViews", [])

    def read_accessor(acc_idx: int) -> Any:
        acc = accessors[acc_idx]
        bv = views[acc["bufferView"]]
        dtype = comp_dtype[acc["componentType"]]
        ncomp = type_count[acc["type"]]
        count = int(acc["count"])
        byte_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        item_size = np.dtype(dtype).itemsize * ncomp
        stride = int(bv.get("byteStride") or item_size)
        if stride == item_size:
            arr = np.frombuffer(bin_blob, dtype=dtype, count=count * ncomp, offset=byte_off)
            return arr.reshape(count, ncomp) if ncomp > 1 else arr
        out = np.empty((count, ncomp), dtype=dtype)
        for i in range(count):
            pos = byte_off + i * stride
            out[i] = np.frombuffer(bin_blob, dtype=dtype, count=ncomp, offset=pos)
        return out if ncomp > 1 else out[:, 0]

    parts: list[MeshData] = []
    for mesh_def in gltf_json.get("meshes", []):
        for prim in mesh_def.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = read_accessor(attrs["POSITION"]).astype(np.float32)
            # glTF is +Y up, +Z front -> convert to Blender Z-up, -Y front: (x, -z, y)
            verts = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], axis=1).astype(np.float32)
            if "indices" in prim:
                idx = read_accessor(prim["indices"]).astype(np.int32)
                faces = idx.reshape(-1, 3)
            else:
                faces = np.arange(verts.shape[0], dtype=np.int32).reshape(-1, 3)
            if "NORMAL" in attrs:
                n_raw = read_accessor(attrs["NORMAL"]).astype(np.float32)
                norms = np.stack([n_raw[:, 0], -n_raw[:, 2], n_raw[:, 1]], axis=1).astype(np.float32)
                nlen = np.linalg.norm(norms, axis=1, keepdims=True)
                norms = np.where(nlen > 1e-6, norms / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
            else:
                norms = _compute_smooth_normals(verts, faces)
            ao = np.ones(verts.shape[0], dtype=np.float32)
            alb = np.ones(verts.shape[0], dtype=np.float32)
            parts.append(MeshData(verts, faces, norms, ao, alb))
    if not parts:
        raise SystemExit(f"{PROG}: .glb contains no triangle primitives: {path}")
    return _normalize_mesh_placement(_merge_meshes(parts))


# ---------------------------------------------------------------------------
# Camera Projection (Exact Match with Blender 95mm Telephoto Convention)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraParams:
    pitch_deg: float
    lens_mm: float
    sensor_width_mm: float
    mesh_height: float
    mesh_width: float
    target: tuple[float, float, float]
    location: tuple[float, float, float]
    distance: float
    forward: tuple[float, float, float]
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    tan_half_fov: float


def compute_camera(pitch_deg: float, height: float, width: float, lens_mm: float = 95.0) -> CameraParams:
    """Compute exact camera frame matching `render_white_8dir.py` weak-perspective 95mm framing."""
    target_z = height * 0.48
    pitch = math.radians(pitch_deg)
    span = max(height, width, 1e-4) * 1.15
    tan_half_fov = (SENSOR_WIDTH_MM * 0.5) / lens_mm
    dist = (span * 0.5) / tan_half_fov * 1.12

    cam_x = 0.0
    cam_y = -dist * math.cos(pitch)
    cam_z = target_z + dist * math.sin(pitch)

    fwd = (0.0, math.cos(pitch), -math.sin(pitch))
    right = (1.0, 0.0, 0.0)
    up = (0.0, math.sin(pitch), math.cos(pitch))

    return CameraParams(
        pitch_deg=pitch_deg,
        lens_mm=lens_mm,
        sensor_width_mm=SENSOR_WIDTH_MM,
        mesh_height=height,
        mesh_width=width,
        target=(0.0, 0.0, target_z),
        location=(cam_x, cam_y, cam_z),
        distance=dist,
        forward=fwd,
        right=right,
        up=up,
        tan_half_fov=tan_half_fov,
    )


def project_point_uv(cam: CameraParams, point: tuple[float, float, float]) -> list[float]:
    """Project a 3D world point to top-left [0..1, 0..1] image UV coordinates."""
    dx = point[0] - cam.location[0]
    dy = point[1] - cam.location[1]
    dz = point[2] - cam.location[2]

    x_cam = dx * cam.right[0] + dy * cam.right[1] + dz * cam.right[2]
    y_cam = dx * cam.up[0] + dy * cam.up[1] + dz * cam.up[2]
    z_depth = dx * cam.forward[0] + dy * cam.forward[1] + dz * cam.forward[2]
    z_depth = max(z_depth, 1e-5)

    ndc_x = x_cam / (z_depth * cam.tan_half_fov)
    ndc_y = y_cam / (z_depth * cam.tan_half_fov)
    u = 0.5 * (ndc_x + 1.0)
    v = 0.5 * (1.0 - ndc_y)
    return [round(float(u), 6), round(float(v), 6)]


# ---------------------------------------------------------------------------
# Pure-NumPy Supersampled Software Clay Renderer
# ---------------------------------------------------------------------------

def _normalize_vec(v: Sequence[float]) -> Any:
    arr = np.asarray(v, dtype=np.float32)
    return arr / max(float(np.linalg.norm(arr)), 1e-6)


# 3-point clay studio lighting matching top-left key convention
_L_KEY = _normalize_vec((-0.52, -0.58, 0.72))
_L_FILL = _normalize_vec((0.68, -0.45, 0.45))
_L_RIM = _normalize_vec((0.18, 0.72, 0.66))

_COL_KEY = np.array([1.00, 0.98, 0.94], dtype=np.float32)
_COL_FILL = np.array([0.82, 0.90, 1.00], dtype=np.float32)
_COL_RIM = np.array([0.92, 0.97, 1.00], dtype=np.float32)
_COL_AMB = np.array([0.16, 0.17, 0.21], dtype=np.float32)


def _downsample_premul_rgba(rgba_hi: Any, out_size: int) -> Image.Image:
    """Premultiplied-alpha LANCZOS downsample to produce crisp anti-aliased RGBA edges."""
    arr = rgba_hi.astype(np.float32)
    a = arr[:, :, 3:4] / 255.0
    premul = np.concatenate([arr[:, :, :3] * a, arr[:, :, 3:4]], axis=2)
    hi_img = Image.fromarray(np.clip(np.round(premul), 0, 255).astype(np.uint8), mode="RGBA")
    lo_premul = hi_img.resize((out_size, out_size), Image.Resampling.LANCZOS)
    rarr = np.asarray(lo_premul, dtype=np.float32)
    ra = rarr[:, :, 3:4] / 255.0
    rgb = np.where(ra > 1e-4, rarr[:, :, :3] / np.maximum(ra, 1e-4), 0.0)
    out = np.concatenate([np.clip(np.round(rgb), 0, 255), rarr[:, :, 3:4]], axis=2).astype(np.uint8)
    out[out[:, :, 3] <= 2] = 0
    return Image.fromarray(out, mode="RGBA")


def render_view_software(
    mesh: MeshData,
    cam: CameraParams,
    yaw_deg: float,
    size: int,
    *,
    supersample: int = 2,
    cull_backfaces: bool = True,
) -> Image.Image:
    """Render one compass direction of `mesh` into a transparent matte clay RGBA PIL Image."""
    ss = max(1, int(supersample))
    w = h = size * ss

    # Rotate vertices and normals around +Z by yaw_deg
    yr = math.radians(yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    rot_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    v_world = mesh.vertices @ rot_z.T
    n_world = mesh.normals @ rot_z.T

    # Project all vertices to supersampled screen pixel space
    cam_pos = np.array(cam.location, dtype=np.float32)
    d = v_world - cam_pos
    right = np.array(cam.right, dtype=np.float32)
    up = np.array(cam.up, dtype=np.float32)
    fwd = np.array(cam.forward, dtype=np.float32)

    x_cam = d @ right
    y_cam = d @ up
    z_depth = np.maximum(d @ fwd, 1e-4)

    inv_denom = 1.0 / (z_depth * cam.tan_half_fov)
    ndc_x = x_cam * inv_denom
    ndc_y = y_cam * inv_denom
    sx = 0.5 * (ndc_x + 1.0) * (w - 1)
    sy_px = 0.5 * (1.0 - ndc_y) * (h - 1)

    faces = mesh.faces
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]

    # Face culling & normal orientation check in 3D world space
    fv0, fv1, fv2 = v_world[i0], v_world[i1], v_world[i2]
    face_n = np.cross(fv1 - fv0, fv2 - fv0)
    view_to_cam = cam_pos - (fv0 + fv1 + fv2) * (1.0 / 3.0)
    facing_dot = np.sum(face_n * view_to_cam, axis=1)

    # 2D signed screen area
    sx0, sy0 = sx[i0], sy_px[i0]
    sx1, sy1 = sx[i1], sy_px[i1]
    sx2, sy2 = sx[i2], sy_px[i2]
    area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)

    if cull_backfaces:
        keep = (facing_dot > 0.0) & (np.abs(area) > 0.05)
    else:
        keep = np.abs(area) > 0.05

    keep_idx = np.nonzero(keep)[0]
    if keep_idx.size == 0:
        return Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # Buffers: Z-buffer + per-pixel interpolated normal, height, AO, albedo
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    nbuf = np.zeros((h, w, 3), dtype=np.float32)
    hbuf = np.zeros((h, w), dtype=np.float32)
    aobuf = np.zeros((h, w), dtype=np.float32)
    albbuf = np.zeros((h, w), dtype=np.float32)
    cov = np.zeros((h, w), dtype=bool)

    vz = v_world[:, 2]
    vao = mesh.ao
    valb = mesh.albedo

    # Rasterize each visible triangle over its tight screen bounding box (NumPy vectorized)
    for ti in keep_idx:
        a_val = float(area[ti])
        inv_a = 1.0 / a_val

        v_i0, v_i1, v_i2 = int(i0[ti]), int(i1[ti]), int(i2[ti])
        x0, y0 = float(sx0[ti]), float(sy0[ti])
        x1, y1 = float(sx1[ti]), float(sy1[ti])
        x2, y2 = float(sx2[ti]), float(sy2[ti])

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(w - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(h - 1, int(math.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :]
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None]

        # Barycentric weights
        w0 = ((x1 - xs) * (y2 - ys) - (y1 - ys) * (x2 - xs)) * inv_a
        w1 = ((x2 - xs) * (y0 - ys) - (y2 - ys) * (x0 - xs)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_tri = w0 * float(z_depth[v_i0]) + w1 * float(z_depth[v_i1]) + w2 * float(z_depth[v_i2])
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        hit = inside & (z_tri < sub_z)
        if not np.any(hit):
            continue

        sub_z[hit] = z_tri[hit]
        cov[min_y : max_y + 1, min_x : max_x + 1][hit] = True

        hw0 = w0[hit]
        hw1 = w1[hit]
        hw2 = w2[hit]

        n_sign = -1.0 if (not cull_backfaces and float(facing_dot[ti]) < 0.0) else 1.0
        n0, n1, n2 = n_world[v_i0], n_world[v_i1], n_world[v_i2]
        interp_n = (
            hw0[:, None] * n0[None, :]
            + hw1[:, None] * n1[None, :]
            + hw2[:, None] * n2[None, :]
        ) * n_sign
        nbuf[min_y : max_y + 1, min_x : max_x + 1][hit] = interp_n
        hbuf[min_y : max_y + 1, min_x : max_x + 1][hit] = (
            hw0 * float(vz[v_i0]) + hw1 * float(vz[v_i1]) + hw2 * float(vz[v_i2])
        )
        aobuf[min_y : max_y + 1, min_x : max_x + 1][hit] = (
            hw0 * float(vao[v_i0]) + hw1 * float(vao[v_i1]) + hw2 * float(vao[v_i2])
        )
        albbuf[min_y : max_y + 1, min_x : max_x + 1][hit] = (
            hw0 * float(valb[v_i0]) + hw1 * float(valb[v_i1]) + hw2 * float(valb[v_i2])
        )

    # Deferred shading pass over covered pixels only (vectorized across entire image)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if not np.any(cov):
        return Image.new("RGBA", (size, size), (0, 0, 0, 0))

    n_pix = nbuf[cov]
    n_len = np.linalg.norm(n_pix, axis=1, keepdims=True)
    n_pix = n_pix / np.maximum(n_len, 1e-6)

    z_pix = hbuf[cov]
    ao_pix = aobuf[cov]
    alb_pix = albbuf[cov]

    # View direction (toward camera; orthographic approx matches 95mm telephoto closely)
    view_dir = -fwd
    ndotv = np.clip(n_pix @ view_dir, 0.0, 1.0)

    # Sculptural 3-point clay lighting with crisp shadow planes
    key_ndotl = np.clip((n_pix @ _L_KEY + 0.05) / 1.05, 0.0, 1.0)
    fill_ndotl = np.clip((n_pix @ _L_FILL + 0.12) / 1.12, 0.0, 1.0)
    rim_ndotl = np.clip((n_pix @ _L_RIM + 0.18) / 1.18, 0.0, 1.0)

    # Broad matte clay specular highlight from key light
    half_vec = _normalize_vec(_L_KEY + view_dir)
    spec = (np.clip(n_pix @ half_vec, 0.0, 1.0) ** 16.0) * 0.07

    # Grazing Fresnel rim light for crisp 3D silhouette separation
    fresnel = ((1.0 - ndotv) ** 2.6) * (0.25 + 0.75 * rim_ndotl) * 0.26

    # Height ambient gradient + part AO
    h_norm = np.clip(z_pix / max(cam.mesh_height, 1e-4), 0.0, 1.0)
    env_ao = ao_pix * (0.74 + 0.30 * h_norm)

    # Base neutral clay color (~0.64 reflectance before exposure)
    base_clay = 0.66 * alb_pix[:, None]
    lit = (
        _COL_AMB[None, :] * (0.85 * env_ao[:, None])
        + _COL_KEY[None, :] * (0.86 * key_ndotl[:, None] * (0.38 + 0.62 * env_ao[:, None]))
        + _COL_FILL[None, :] * (0.22 * fill_ndotl[:, None] * env_ao[:, None])
        + _COL_RIM[None, :] * (0.24 * rim_ndotl[:, None] + fresnel[:, None])
        + spec[:, None]
    ) * base_clay

    # AgX-inspired gentle matte clay tone curve -> rich clay planes ~95..215, zero blown highlights
    mapped = (lit / (lit + 0.56)) * 1.16
    mapped = np.clip(mapped, 0.0, 0.88)
    srgb = np.power(mapped, 1.0 / 2.2)

    rgba_pix = np.empty((n_pix.shape[0], 4), dtype=np.uint8)
    rgba_pix[:, :3] = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    rgba_pix[:, 3] = 255
    rgba[cov] = rgba_pix

    if ss == 1:
        return Image.fromarray(rgba, mode="RGBA")
    return _downsample_premul_rgba(rgba, size)


# ---------------------------------------------------------------------------
# Optional Headless Blender Cycles Renderer for External 3D Meshes
# ---------------------------------------------------------------------------

def find_blender_binary(override: Path | str | None = None) -> Path | None:
    """Locate Blender executable if installed (override -> PATH -> macOS app bundle)."""
    if override is not None:
        p = Path(override).expanduser()
        return p if p.is_file() else None
    found = shutil.which("blender")
    if found:
        return Path(found)
    if DEFAULT_BLENDER_MAC.is_file():
        return DEFAULT_BLENDER_MAC
    return None


_BLENDER_SCRIPT = r"""
import argparse, json, math, sys
from pathlib import Path
import bpy
from mathutils import Euler, Vector
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--mesh", required=True)
p.add_argument("--out-clean", required=True)
p.add_argument("--meta-out", required=True)
p.add_argument("--pitch", type=float, default=45.0)
p.add_argument("--lens", type=float, default=95.0)
p.add_argument("--size", type=int, default=1024)
p.add_argument("--dirs-json", required=True)
args = p.parse_args(argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 48
scene.cycles.use_denoising = True
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    has_gpu = False
    for d in prefs.devices:
        if d.type == "METAL":
            d.use = True
            has_gpu = True
    scene.cycles.device = "GPU" if has_gpu else "CPU"
except Exception:
    scene.cycles.device = "CPU"

scene.render.resolution_x = args.size
scene.render.resolution_y = args.size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.film_transparent = True
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "None"
scene.view_settings.exposure = -0.35

world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.28, 0.30, 0.34, 1.0)
    bg.inputs["Strength"].default_value = 0.45

def add_area(name, loc, rot_deg, energy, size, color):
    data = bpy.data.lights.new(name=name, type="AREA")
    data.energy = energy
    data.size = size
    data.color = color
    obj = bpy.data.objects.new(name=name, object_data=data)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")

add_area("KeyLight", (-3.8, -4.2, 6.2), (38, 0, -40), 260.0, 2.4, (1.0, 0.99, 0.96))
add_area("FillLight", (4.2, -3.0, 3.0), (62, 0, 52), 70.0, 4.0, (0.84, 0.90, 1.0))
add_area("RimLight", (1.2, 4.8, 5.2), (48, 0, 165), 140.0, 2.8, (0.95, 0.98, 1.0))

mesh_path = Path(args.mesh)
ext = mesh_path.suffix.lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(mesh_path))
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=str(mesh_path))
elif ext == ".fbx":
    bpy.ops.import_scene.fbx(filepath=str(mesh_path))
else:
    raise RuntimeError(f"Unsupported mesh extension: {ext}")

meshes = [o for o in scene.objects if o.type == "MESH"]
for arm in [o for o in scene.objects if o.type == "ARMATURE"]:
    if arm.animation_data:
        arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)

pivot = bpy.data.objects.new("TurnPivot", None)
bpy.context.collection.objects.link(pivot)
top_roots = [o for o in scene.objects if o.parent is None and o != pivot]
for r in top_roots:
    r.parent = pivot
bpy.context.view_layer.update()

mat = bpy.data.materials.new(name="NeutralClay")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
mix = nt.nodes.new("ShaderNodeMix")
mix.data_type = "RGBA"
mix.inputs["A"].default_value = (0.16, 0.18, 0.22, 1.0)
mix.inputs["B"].default_value = (0.64, 0.66, 0.70, 1.0)
ao.samples = 16
ao.inputs["Distance"].default_value = 0.55
bsdf.inputs["Roughness"].default_value = 0.85
if "Specular IOR Level" in bsdf.inputs:
    bsdf.inputs["Specular IOR Level"].default_value = 0.18
nt.links.new(ao.outputs["AO"], mix.inputs["Factor"])
nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

deps = bpy.context.evaluated_depsgraph_get()
xs, ys, zs = [], [], []
for m in meshes:
    m.data.materials.clear()
    m.data.materials.append(mat)
    ev = m.evaluated_get(deps)
    for corner in ev.bound_box:
        wc = ev.matrix_world @ Vector(corner)
        xs.append(wc.x); ys.append(wc.y); zs.append(wc.z)

cx = 0.5 * (min(xs) + max(xs))
cy = 0.5 * (min(ys) + max(ys))
min_z = min(zs)
for r in top_roots:
    r.location.x -= cx
    r.location.y -= cy
    r.location.z -= min_z
bpy.context.view_layer.update()

height = max(zs) - min_z
width = max(max(xs) - min(xs), max(ys) - min(ys))

cam_data = bpy.data.cameras.new("TacticalCam")
cam_data.type = "PERSP"
cam_data.lens = args.lens
cam_data.sensor_width = 36.0
cam_obj = bpy.data.objects.new("TacticalCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

target = Vector((0.0, 0.0, height * 0.48))
pitch = math.radians(args.pitch)
span = max(height, width) * 1.15
half_fov = math.atan((cam_data.sensor_width * 0.5) / cam_data.lens)
dist = (span * 0.5) / math.tan(half_fov) * 1.12
cam_obj.location = Vector((0.0, -dist * math.cos(pitch), target.z + dist * math.sin(pitch)))
cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.view_layer.update()

def proj(pt):
    co = world_to_camera_view(scene, cam_obj, pt)
    return [round(float(co.x), 6), round(float(1.0 - co.y), 6)]

clean_dir = Path(args.out_clean)
clean_dir.mkdir(parents=True, exist_ok=True)
dirs_list = json.loads(args.dirs_json)
dir_meta = {}
for d_name, yaw_deg in dirs_list:
    pivot.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
    bpy.context.view_layer.update()
    out_p = clean_dir / f"{d_name}.png"
    scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    dir_meta[d_name] = {"yaw_deg": yaw_deg, "file": str(out_p)}

meta = {
    "source": f"mesh:{mesh_path.name}",
    "preset": None,
    "mesh": str(mesh_path.resolve()),
    "handed": "none",
    "renderer": "blender",
    "pitch_deg": args.pitch,
    "lens_mm": args.lens,
    "size_px": args.size,
    "mesh_height_m": round(height, 4),
    "mesh_width_m": round(width, 4),
    "camera_target_z_m": round(target.z, 4),
    "camera_distance_m": round(dist, 4),
    "ground_pivot_uv": proj(Vector((0.0, 0.0, 0.0))),
    "head_top_uv": proj(Vector((0.0, 0.0, height))),
    "directions": dir_meta,
}
Path(args.meta_out).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
"""


def _render_mesh_blender(
    blender_bin: Path,
    mesh_path: Path,
    clean_dir: Path,
    meta_path: Path,
    *,
    pitch: float,
    lens: float,
    size: int,
    dirs: list[str],
) -> dict[str, Any]:
    dirs_payload = json.dumps([[d, DIR_YAW[d]] for d in dirs])
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(_BLENDER_SCRIPT)
        script_path = Path(tf.name)
    try:
        cmd = [
            str(blender_bin),
            "--background",
            "--factory-startup",
            "--python",
            str(script_path),
            "--",
            "--mesh",
            str(mesh_path.resolve()),
            "--out-clean",
            str(clean_dir.resolve()),
            "--meta-out",
            str(meta_path.resolve()),
            "--pitch",
            str(pitch),
            "--lens",
            str(lens),
            "--size",
            str(size),
            "--dirs-json",
            dirs_payload,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise SystemExit(
                f"{PROG}: Blender render failed (exit {proc.returncode}):\n{proc.stderr[-800:] or proc.stdout[-800:]}"
            )
    finally:
        script_path.unlink(missing_ok=True)
    return json.loads(meta_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Labeled 4x2 Turnaround Contact Sheet
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_turnaround_grid(
    clean_dir: Path,
    dirs: Sequence[str],
    meta: dict[str, Any],
    out_path: Path,
) -> None:
    """Build labeled 4x2 contact sheet on dark neutral background with pivot & head-top guides."""
    tile = min(512, max(128, int(meta["size_px"])))
    cols = min(4, max(1, len(dirs)))
    rows = max(1, math.ceil(len(dirs) / cols))
    header_h = 56
    gap = 2
    w = cols * tile + (cols - 1) * gap
    h = header_h + rows * tile + (rows - 1) * gap

    sheet = Image.new("RGBA", (w, h), (26, 28, 46, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_title = _load_font(20)
    f_sub = _load_font(13)
    f_lbl = _load_font(max(12, tile // 28))

    pitch_deg = float(meta["pitch_deg"])
    pivot_uv = meta["ground_pivot_uv"]
    head_uv = meta["head_top_uv"]
    src = meta.get("source") or meta.get("preset") or "white-model"

    draw.rectangle([(0, 0), (w, header_h)], fill=(20, 22, 38, 255))
    draw.rectangle([(0, 0), (6, header_h)], fill=(0, 225, 255, 255))
    draw.text((18, 8), f"White-Model Turnaround · {src} ({pitch_deg:g}° / {meta['lens_mm']:g}mm)", font=f_title, fill=(242, 240, 236, 255))
    draw.text(
        (18, 34),
        f"Renderer: {meta['renderer']}  |  Pivot UV: ({pivot_uv[0]:.3f}, {pivot_uv[1]:.3f})  |  Head-Top UV: ({head_uv[0]:.3f}, {head_uv[1]:.3f})",
        font=f_sub,
        fill=(170, 178, 208, 255),
    )

    for idx, d in enumerate(dirs):
        c = idx % cols
        r = idx // cols
        x0 = c * (tile + gap)
        y0 = header_h + r * (tile + gap)
        draw.rectangle([(x0, y0), (x0 + tile - 1, y0 + tile - 1)], fill=(42, 47, 79, 255))

        # Guides
        px = x0 + int(round(pivot_uv[0] * tile))
        py = y0 + int(round(pivot_uv[1] * tile))
        hy = y0 + int(round(head_uv[1] * tile))

        draw.line([(px, y0 + 6), (px, y0 + tile - 6)], fill=(255, 255, 255, 28), width=1)
        dash = max(6, tile // 48)
        for sx_d in range(x0 + 6, x0 + tile - 6, dash * 2):
            draw.line([(sx_d, hy), (min(sx_d + dash, x0 + tile - 6), hy)], fill=(255, 79, 160, 210), width=2)
        draw.line([(x0 + 6, py), (x0 + tile - 6, py)], fill=(0, 225, 255, 110), width=1)
        arm = max(8, tile // 30)
        draw.line([(px - arm, py), (px + arm, py)], fill=(0, 225, 255, 235), width=2)
        draw.line([(px, py - arm), (px, py + arm)], fill=(0, 225, 255, 235), width=2)

        img_path = clean_dir / f"{d}.png"
        if img_path.is_file():
            im = Image.open(img_path).convert("RGBA")
            if im.size != (tile, tile):
                im = im.resize((tile, tile), Image.Resampling.LANCZOS)
            sheet.alpha_composite(im, (x0, y0))

        lbl = f"{idx + 1}: {d} ({int(DIR_YAW[d])}°)"
        tw = int(draw.textlength(lbl, font=f_lbl)) + 16
        th = max(22, tile // 18)
        draw.rectangle([(x0 + 8, y0 + 8), (x0 + 8 + tw, y0 + 8 + th)], fill=(20, 22, 38, 220))
        draw.text((x0 + 16, y0 + 11), lbl, font=f_lbl, fill=(255, 214, 10, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# High-Level Orchestrator & CLI
# ---------------------------------------------------------------------------

def parse_dirs(dirs_text: str) -> list[str]:
    dirs = [part.strip().upper() for part in dirs_text.split(",") if part.strip()]
    if not dirs:
        raise SystemExit(f"{PROG}: --dirs must contain at least one direction")
    invalid = [d for d in dirs if d not in DIR_YAW]
    if invalid:
        raise SystemExit(f"{PROG}: unknown direction(s) {', '.join(invalid)}; expected subset of {', '.join(DIR_ORDER)}")
    # Preserve user order without duplicates
    seen: set[str] = set()
    unique: list[str] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def render_grid_white(
    out_dir: Path,
    *,
    preset: str = "biped",
    mesh: Path | None = None,
    blender: Path | None = None,
    pitch: float = 45.0,
    lens: float = 95.0,
    size: int = 1024,
    dirs: Sequence[str] = DIR_ORDER,
    handed: str = "none",
    renderer: str = "auto",
) -> dict[str, Any]:
    """Render arbitrary-pitch 8-direction clay white-model references, metadata, and contact grid."""
    if not (0.0 <= pitch <= 80.0):
        raise SystemExit(f"{PROG}: --pitch must be between 0.0 and 80.0 (got {pitch})")
    if lens <= 0.0:
        raise SystemExit(f"{PROG}: --lens must be positive (got {lens})")
    if size < 32:
        raise SystemExit(f"{PROG}: --size must be at least 32 (got {size})")
    if renderer not in RENDERERS:
        raise SystemExit(f"{PROG}: --renderer must be one of {', '.join(RENDERERS)} (got {renderer})")
    if handed not in HANDED_MODES:
        raise SystemExit(f"{PROG}: --handed must be one of {', '.join(HANDED_MODES)} (got {handed})")
    if mesh is None and preset not in PRESETS:
        raise SystemExit(f"{PROG}: --preset must be one of {', '.join(PRESETS)} (got {preset})")

    dir_list = [d.upper() for d in dirs]
    for d in dir_list:
        if d not in DIR_YAW:
            raise SystemExit(f"{PROG}: invalid direction {d!r}")

    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    pitch_tag = int(round(pitch))
    clean_dir = out_root / f"p{pitch_tag}_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_root / f"p{pitch_tag}_meta.json"
    grid_path = out_root / f"p{pitch_tag}_turnaround_grid.png"

    # Decide rendering path
    use_blender = False
    blender_bin: Path | None = None
    if mesh is not None:
        mesh_path = Path(mesh).expanduser()
        if not mesh_path.is_file():
            raise SystemExit(f"{PROG}: --mesh file not found: {mesh_path}")
        if renderer in ("auto", "blender"):
            blender_bin = find_blender_binary(blender)
            if blender_bin is not None:
                use_blender = True
            elif renderer == "blender":
                raise SystemExit(
                    f"{PROG}: --renderer blender requested, but Blender was not found. "
                    "Install Blender (https://www.blender.org/download/ or `brew install --cask blender`) "
                    "or pass `--blender /path/to/Blender`."
                )
    elif renderer == "blender":
        raise SystemExit(f"{PROG}: --renderer blender requires --mesh; built-in presets use the software clay renderer.")

    if use_blender and mesh is not None and blender_bin is not None:
        meta = _render_mesh_blender(
            blender_bin,
            Path(mesh).expanduser(),
            clean_dir,
            meta_path,
            pitch=pitch,
            lens=lens,
            size=size,
            dirs=dir_list,
        )
    else:
        if mesh is not None:
            mesh_path = Path(mesh).expanduser()
            ext = mesh_path.suffix.lower()
            if ext == ".obj":
                mesh_data = load_obj_mesh(mesh_path)
            elif ext == ".glb":
                mesh_data = load_glb_mesh(mesh_path)
            else:
                raise SystemExit(
                    f"{PROG}: cannot load {ext!r} without Blender. "
                    "Install Blender (https://www.blender.org/download/ or `brew install --cask blender`), "
                    "pass `--blender /path/to/Blender`, or convert the mesh to `.glb` / `.obj`."
                )
            source_label = f"mesh:{mesh_path.name}"
            cull_back = False
        else:
            mesh_data = build_preset_mesh(preset, handed=handed)
            source_label = f"preset:{preset}"
            cull_back = True

        min_v = mesh_data.vertices.min(axis=0)
        max_v = mesh_data.vertices.max(axis=0)
        # Height from ground pivot Z=0 to top of mesh
        height = float(max_v[2]) if mesh_data.hover_ground else float(max_v[2] - min_v[2])
        width = max(float(max_v[0] - min_v[0]), float(max_v[1] - min_v[1]))

        cam = compute_camera(pitch_deg=pitch, height=height, width=width, lens_mm=lens)
        dir_meta: dict[str, dict[str, Any]] = {}
        ss = 2
        for d_name in dir_list:
            yaw_deg = DIR_YAW[d_name]
            img = render_view_software(mesh_data, cam, yaw_deg, size, supersample=ss, cull_backfaces=cull_back)
            out_file = clean_dir / f"{d_name}.png"
            img.save(out_file, format="PNG", optimize=True)
            dir_meta[d_name] = {
                "yaw_deg": yaw_deg,
                "file": str(out_file),
            }

        meta = {
            "source": source_label,
            "preset": None if mesh is not None else preset,
            "mesh": str(Path(mesh).expanduser().resolve()) if mesh is not None else None,
            "handed": handed if mesh is None else "none",
            "renderer": "software",
            "pitch_deg": float(pitch),
            "lens_mm": float(lens),
            "size_px": int(size),
            "mesh_height_m": round(height, 4),
            "mesh_width_m": round(width, 4),
            "camera_target_z_m": round(cam.target[2], 4),
            "camera_distance_m": round(cam.distance, 4),
            "ground_pivot_uv": project_point_uv(cam, (0.0, 0.0, 0.0)),
            "head_top_uv": project_point_uv(cam, (0.0, 0.0, height)),
            "directions": dir_meta,
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    build_turnaround_grid(clean_dir, dir_list, meta, grid_path)
    meta["turnaround_grid"] = str(grid_path)
    meta["meta_file"] = str(meta_path)
    return meta


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for p<deg>_clean/, p<deg>_meta.json, and turnaround grid")
    parser.add_argument("--preset", choices=PRESETS, default="biped", help="Built-in parametric 3D clay mannequin preset (default: biped)")
    parser.add_argument("--mesh", type=Path, default=None, help="Optional external 3D mesh (.glb/.gltf/.obj/.fbx)")
    parser.add_argument("--blender", type=Path, default=None, help="Optional path to Blender binary for external --mesh rendering")
    parser.add_argument("--pitch", type=float, default=45.0, help="Camera elevation angle in degrees, 0.0..80.0 (default: 45.0)")
    parser.add_argument("--lens", type=float, default=95.0, help="Focal length in mm on 36mm sensor (default: 95.0)")
    parser.add_argument("--size", type=int, default=1024, help="Square output pixel size (default: 1024)")
    parser.add_argument("--dirs", default=",".join(DIR_ORDER), help="Comma-separated directions (default: S,SE,E,NE,N,NW,W,SW)")
    parser.add_argument("--handed", choices=HANDED_MODES, default="none", help="Asymmetric matte blockout cues on preset mannequins (default: none)")
    parser.add_argument("--renderer", choices=RENDERERS, default="auto", help="Rendering backend: auto|software|blender (default: auto)")


def run(**kwargs: object) -> int:
    dirs = parse_dirs(str(kwargs.get("dirs") or ",".join(DIR_ORDER)))
    meta = render_grid_white(
        out_dir=Path(kwargs["out_dir"]),  # type: ignore[arg-type]
        preset=str(kwargs.get("preset") or "biped"),
        mesh=kwargs.get("mesh"),  # type: ignore[arg-type]
        blender=kwargs.get("blender"),  # type: ignore[arg-type]
        pitch=float(kwargs.get("pitch", 45.0)),  # type: ignore[arg-type]
        lens=float(kwargs.get("lens", 95.0)),  # type: ignore[arg-type]
        size=int(kwargs.get("size", 1024)),  # type: ignore[arg-type]
        dirs=dirs,
        handed=str(kwargs.get("handed") or "none"),
        renderer=str(kwargs.get("renderer") or "auto"),
    )
    print(json.dumps({
        "source": meta["source"],
        "renderer": meta["renderer"],
        "pitch_deg": meta["pitch_deg"],
        "size_px": meta["size_px"],
        "ground_pivot_uv": meta["ground_pivot_uv"],
        "head_top_uv": meta["head_top_uv"],
        "meta_file": meta["meta_file"],
        "turnaround_grid": meta["turnaround_grid"],
        "directions": list(meta["directions"].keys()),
    }, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    utf8_streams()
    parser = argparse.ArgumentParser(prog=f"sprite-gen {PROG}", description=__doc__)
    add_arguments(parser)
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
