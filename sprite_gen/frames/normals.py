# SPDX-License-Identifier: Apache-2.0
"""Generate local tangent-space normal maps (`<name>_n.png`) for transparent 2D sprites.

A painted sprite is flat, so a 2D light has nothing to light. Two heights are added up:

- volume: the distance from the silhouette's edge (a distance field of the alpha), bent into a quarter circle.
  Arms, legs and cloth become round, and past 30 pixels the body is flat, so the middle of the figure keeps
  facing the camera;
- emboss: the painting's own luminance, band-passed. Plate edges, folds and hair strands stand out a little. Wide
  shading (a painted shadow side) is taken out, because it is light that was already painted, not shape.

The output is a standard tangent-space normal map: x right, y up, z toward the camera, packed to 0..255. Colour
under full transparency is the flat normal (128, 128, 255), so filtering never pulls a hard edge in. Frames are
drawn deterministically with no randomness, so identical poses produce identical normal maps without shimmer.

Only NumPy and Pillow are used: generation runs entirely locally with no cloud API or external binary required.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from sprite_gen._deps import np
from sprite_gen.spec.assets import finite
from sprite_gen.spec.runio import atomic_write_set, same_folder
from sprite_gen.util.cli_kwargs import namespace_from_kwargs
from sprite_gen.util.console import utf8_streams

SUFFIX = "_n"
FLAT = (128, 128, 255)
# The height in pixels of the standing body the lengths below were chosen at.
REFERENCE_HEIGHT = 380.0
DEFAULT_RADIUS = 30.0
DEFAULT_VOLUME = 1.35
DEFAULT_EMBOSS = 1.3


def blur(img: Any, sigma: float) -> Any:
    """Separable Gaussian with the edge repeated."""
    if sigma <= 0:
        return img.copy()
    r = max(1, int(round(sigma * 3)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(img, pad, mode="edge")
        out = np.zeros_like(img)
        n = img.shape[axis]
        for i, w in enumerate(k):
            out += w * (p[i:i + n] if axis == 0 else p[:, i:i + n])
        img = out
    return img


def inside_distance(solid: Any, limit: int) -> Any:
    """Euclidean distance in pixels from each solid pixel to the nearest empty one, up to limit."""
    h, w = solid.shape
    # the sprite's border counts as empty
    s = np.pad(solid, 1)
    big = float(limit + 1)
    row = np.where(s, big, 0.0)
    for x in range(1, w + 2):
        row[:, x] = np.minimum(row[:, x], row[:, x - 1] + 1)
    for x in range(w, -1, -1):
        row[:, x] = np.minimum(row[:, x], row[:, x + 1] + 1)
    sq = np.minimum(row, big) ** 2
    best = sq.copy()
    for dy in range(1, int(limit) + 2):
        best[dy:] = np.minimum(best[dy:], sq[:-dy] + dy * dy)
        best[:-dy] = np.minimum(best[:-dy], sq[dy:] + dy * dy)
    return np.minimum(np.sqrt(best), limit)[1:-1, 1:-1]


def normal_map(
    rgba: Any,
    radius: float = DEFAULT_RADIUS,
    volume: float = DEFAULT_VOLUME,
    emboss: float = DEFAULT_EMBOSS,
    scale: float = 1.0,
    strength: float = 1.0,
) -> Any:
    """The normal map of one RGBA picture as a uint8 RGB array."""
    px = np.asarray(rgba.convert("RGBA") if isinstance(rgba, Image.Image) else rgba).astype(np.float64) / 255.0
    alpha = px[..., 3]
    solid = alpha > 0.5
    if not solid.any():
        return np.full(px.shape[:2] + (3,), FLAT, np.uint8)
    s = scale if scale > 0 else 1.0
    r = max(1e-3, radius * s)

    # volume: a quarter circle of the edge distance, r pixels wide and r pixels high
    d = inside_distance(solid, max(1, int(round(r))))
    t = np.clip(d / r, 0.0, 1.0)
    round_height = r * np.sqrt(np.maximum(0.0, 1.0 - (1.0 - t) ** 2))
    # the distance field has creases along the middle of thin parts
    round_height = blur(round_height, 2.6 * s)

    # emboss: luminance between a fine and a wide blur, weighted by alpha so the empty
    # background never counts as a dark edge
    luma = px[..., :3] @ np.array([0.299, 0.587, 0.114])

    def masked(sigma: float) -> Any:
        return blur(luma * alpha, sigma) / np.maximum(blur(alpha, sigma), 1e-3)

    detail = masked(1.1 * s) - masked(7.0 * s)
    detail = np.tanh(detail * 3.0) / 3.0  # the black line art is not a canyon
    detail *= np.clip(d / (4.0 * s), 0.0, 1.0)  # nor is the outline

    eff_volume = volume * strength
    eff_emboss = emboss * strength
    height = 0.62 * eff_volume * round_height + 9.0 * s * eff_emboss * detail
    # one row or one column has no slope across it
    gy = np.gradient(height, axis=0) if height.shape[0] > 1 else np.zeros_like(height)
    gx = np.gradient(height, axis=1) if height.shape[1] > 1 else np.zeros_like(height)
    # height rises to the right: the surface leans left. Image rows go down, y goes up.
    n = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    # x and y in steps of two (the GPU format keeps no more), z from them: smaller files
    xy = 128 + 2 * np.round(n[..., :2] * 127.5 / 2)
    xy = np.clip(xy, 0, 255)
    z = np.sqrt(np.maximum(0.0, 1.0 - ((xy / 127.5 - 1.0) ** 2).sum(axis=-1)))
    out = np.dstack([xy, np.round((z * 0.5 + 0.5) * 255.0)]).astype(np.uint8)
    out[alpha <= 0.0] = FLAT
    return out


def frame_scale(ppu: float, height: float) -> float:
    """The scale of an animation frame's lengths: its standing body (`ppu` pixels per unit times the character's
    `height` in units, both from anim.json) over the 380 px the numbers were chosen at."""
    return round(ppu * height / REFERENCE_HEIGHT, 3)


def still_scale(pixels_high: int) -> float:
    """The scale of a still's lengths: a still fills its own picture, so its height stands for the body's."""
    return pixels_high / REFERENCE_HEIGHT


def normal_name(name: str) -> str:
    """The name of a sprite's normal map: `idle_00.png` gives `idle_00_n.png`, in the same folder."""
    stem, dot, suffix = name.rpartition(".")
    return f"{stem}{SUFFIX}{dot}{suffix}" if dot else name + SUFFIX


def normal_path(path: Path) -> Path:
    path = Path(path)
    return path.with_name(normal_name(path.name))


def is_sprite(name: str) -> bool:
    """Whether a file name is a sprite to draw a map for: a PNG that is not itself a map."""
    name = name.lower()
    return name.endswith(".png") and not name.endswith(SUFFIX + ".png")


def encode(
    rgba: Image.Image,
    *,
    scale: float = 1.0,
    strength: float = 1.0,
    radius: float = DEFAULT_RADIUS,
    volume: float = DEFAULT_VOLUME,
    emboss: float = DEFAULT_EMBOSS,
) -> bytes:
    """The normal map of one picture as the bytes of its PNG."""
    buffer = io.BytesIO()
    arr = normal_map(
        rgba,
        radius=radius,
        volume=volume,
        emboss=emboss,
        scale=scale if scale > 0 else 1.0,
        strength=strength,
    )
    Image.fromarray(arr).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def write_normal(
    path: Path,
    *,
    scale: float = 1.0,
    strength: float = 1.0,
    radius: float = DEFAULT_RADIUS,
    volume: float = DEFAULT_VOLUME,
    emboss: float = DEFAULT_EMBOSS,
    out: Path | None = None,
) -> Path:
    """Write the normal map of one sprite file beside it (or at `out`): the path written."""
    path = Path(path)
    target = normal_path(path) if out is None else Path(out)
    if path.suffix.lower() != ".png" or target.suffix.lower() != ".png":
        raise ValueError("input and output files must have a .png extension")
    if same_folder(path, target):
        raise ValueError(f"output cannot overwrite the input sprite: {path}")
    with Image.open(path) as source:
        if source.format != "PNG" or source.n_frames != 1:
            raise ValueError(f"input must be a single PNG image: {path}")
        rgba = source.convert("RGBA")
    payload = encode(rgba, scale=scale, strength=strength, radius=radius, volume=volume, emboss=emboss)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_set({target: payload})
    return target


def generate_normals(
    source: Path,
    *,
    out: Path | None = None,
    scale: float = 1.0,
    strength: float = 1.0,
    radius: float = DEFAULT_RADIUS,
    volume: float = DEFAULT_VOLUME,
    emboss: float = DEFAULT_EMBOSS,
    recursive: bool = False,
) -> list[dict[str, str]]:
    """Generate normal maps for a single PNG image or all sprite PNGs in a directory."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"input path does not exist: {source}")
    strength = finite(strength, "--strength")
    scale = finite(scale, "--scale", positive=True)
    radius = finite(radius, "--radius", positive=True)
    volume = finite(volume, "--volume")
    emboss = finite(emboss, "--emboss")
    if strength < 0:
        raise ValueError(f"--strength must be >= 0 (got {strength})")

    if source.is_file():
        targets = {source: normal_path(source) if out is None else Path(out)}
    elif source.is_dir():
        children = source.rglob("*") if recursive else source.iterdir()
        candidates = sorted(p for p in children if is_sprite(p.name) and p.is_file())
        if not candidates:
            raise ValueError(f"no sprite PNGs found in {source}")
        targets = {path: normal_path(path) if out is None else Path(out) / normal_path(path.relative_to(source))
                   for path in candidates}
    else:
        raise ValueError(f"input must be a PNG file or directory: {source}")

    # Check every target before writing any maps, including aliases of another input in the batch.
    inputs = {}
    for path in targets:
        stat = path.stat()
        inputs[stat.st_dev, stat.st_ino] = path
    for target in targets.values():
        try:
            stat = target.stat()
        except FileNotFoundError:
            continue
        if (original := inputs.get((stat.st_dev, stat.st_ino))) is not None:
            raise ValueError(f"output cannot overwrite the input sprite: {original}")

    written = []
    for path, output in targets.items():
        target = write_normal(path, scale=scale, strength=strength, radius=radius, volume=volume, emboss=emboss,
                              out=output)
        written.append({"input": str(path), "output": str(target)})
    return written


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path, help="input RGBA sprite PNG or directory of PNGs")
    parser.add_argument("--out", type=Path, default=None, help="output PNG path (single image) or output directory (batch); defaults to <name>_n.png beside each input")
    parser.add_argument("--strength", type=float, default=1.0, help="overall normal strength multiplier for volume and emboss (default 1.0)")
    parser.add_argument("--scale", type=float, default=1.0, help="length scale relative to a 380 px reference body height (default 1.0)")
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS, help=f"edge rounding radius in reference pixels (default {DEFAULT_RADIUS:g})")
    parser.add_argument("--volume", type=float, default=DEFAULT_VOLUME, help=f"silhouette volume weight (default {DEFAULT_VOLUME:g})")
    parser.add_argument("--emboss", type=float, default=DEFAULT_EMBOSS, help=f"luminance detail emboss weight (default {DEFAULT_EMBOSS:g})")
    parser.add_argument("--recursive", action="store_true", help="recurse into subdirectories when input is a directory")


def run(**kwargs: Any) -> int:
    parser = argparse.ArgumentParser(prog="sprite-gen normal-map", description=__doc__)
    add_arguments(parser)
    args = namespace_from_kwargs(parser, kwargs)
    try:
        results = generate_normals(
            args.input,
            out=args.out,
            scale=args.scale,
            strength=args.strength,
            radius=args.radius,
            volume=args.volume,
            emboss=args.emboss,
            recursive=args.recursive,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"normal-map: {exc}") from None
    print(json.dumps({"ok": True, "count": len(results), "files": results}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    utf8_streams()
    parser = argparse.ArgumentParser(prog="sprite-gen normal-map", description=__doc__)
    add_arguments(parser)
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
