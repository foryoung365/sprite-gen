# SPDX-License-Identifier: Apache-2.0
"""`sprite-gen video-grid` — synchronized multi-direction animation via a single reference-to-video grid.

Four-stage pipeline:
  A. `compose_grid`: pack N directional RGBA views onto a pure flat chroma-key grid (e.g. 4x2 @ 1920x1080)
     with a shared framing scale and aligned foot baseline.
  B. `build_grid_prompt` + `film_grid`: construct a pitch-agnostic treadmill lockstep prompt and submit to
     Higgsfield (default `kling_4_5_preview` via `--image-references`). Skipped on `--dry-run` or `--from-clip`.
  C. `slice_and_key_grid`: decode the MP4 via ffmpeg/ffprobe, remove alternating near-duplicate frames
     (auto-cadence), measure actual shifted corner chroma RGB, and run pure-NumPy border flood-fill keying,
     rim despill, and 8-connected speck removal across every cell.
  D. `cut_sync_cycle` + `export_grid_loops`: find one shared synchronized cycle across all directions,
     optionally mirror symmetric pairs, align to a shared foot anchor and standing body height, and write
     per-direction `.strip.png`, `.strip.json` (compatible with `spec.assets.load_asset` and
     `video.set_sheet`), `.gif`, `.webp`, `grid_preview.png`, and `grid.report.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from sprite_gen._deps import np
from sprite_gen.gen import higgsfield_video
from sprite_gen.gen.video import VideoRequest
from sprite_gen.spec.runio import atomic_write_text
from sprite_gen.util.cli_kwargs import namespace_from_kwargs
from sprite_gen.util.console import utf8_streams
from sprite_gen.util.gif_utils import save_clean_gif

PROG = "video-grid"
REPORT_KIND = "sprite-gen-video-grid-report"
DEFAULT_DIRS = "S,SE,E,NE,N,NW,W,SW"
DEFAULT_GRID = "4x2"
DEFAULT_CANVAS_SIZE = "1920x1080"
DEFAULT_MODEL = "kling_4_5_preview"
STATES = ("walk", "run", "attack", "idle", "custom")
KEY_MODES = ("auto", "magenta", "green")
CADENCE_MODES = ("auto", "stride2", "all")
CYCLE_MODES = ("auto", "one-shot", "fixed")
CYCLE_FOCUS_MODES = ("lower", "full")

KEY_RGB: dict[str, tuple[int, int, int]] = {
    "magenta": (255, 0, 255),
    "green": (0, 255, 0),
}
KEY_HEX: dict[str, str] = {
    "magenta": "#FF00FF",
    "green": "#00FF00",
}
DIR_LABELS: dict[str, str] = {
    "S": "front",
    "SE": "front-right",
    "E": "right profile",
    "NE": "back-right",
    "N": "straight back",
    "NW": "back-left",
    "W": "left profile",
    "SW": "front-left",
}
STATE_MOTIONS: dict[str, str] = {
    "walk": (
        "march continuously in place in tight lockstep synchronization at the exact same steady rhythm "
        "(about 3 to 4 full alternating left-right walk cycles across the clip, continuous cadence with no pauses). "
        "In EVERY SINGLE ONE of the views, both legs clearly alternate: one leg lifts with forward knee bend and "
        "steps forward while the opposite leg pushes back behind the hip, then smoothly switches sides on the next "
        "beat, with crisp foot contact and a subtle torso bob on each step."
    ),
    "run": (
        "run continuously in place in tight lockstep synchronization at the exact same energetic rhythm "
        "(about 4 to 5 full alternating left-right run strides across the clip, continuous cadence with no pauses). "
        "In EVERY SINGLE ONE of the views, both legs alternate dynamically with clear knee lift, forward drive, "
        "arm swing, and rhythmic bounce."
    ),
    "attack": (
        "perform one synchronized, crisp attack motion in lockstep from ready stance through clear windup, "
        "full-extension strike, brief impact hold, and clean recovery back to the exact ready stance."
    ),
    "idle": (
        "perform a subtle, continuous breathing and ready-stance idle motion in place in tight lockstep "
        "synchronization with gentle chest/shoulder rise and fall and smooth seamless rhythm."
    ),
    "custom": (
        "animate continuously in place in tight lockstep synchronization across every cell with steady, "
        "consistent rhythm and clean silhouettes."
    ),
}
ALPHA_SOLID = 8
ALPHA_BODY = 128


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_grid(spec: str) -> tuple[int, int]:
    """Parse 'CxR' (e.g. '4x2', '2x2') into (cols, rows)."""
    parts = spec.lower().strip().split("x")
    if len(parts) != 2:
        raise SystemExit(f"{PROG}: --grid must be CxR (e.g. 4x2 or 2x2), got {spec!r}")
    try:
        cols, rows = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise SystemExit(f"{PROG}: --grid must be CxR integers, got {spec!r}") from exc
    if cols < 1 or rows < 1:
        raise SystemExit(f"{PROG}: --grid dimensions must be >= 1, got {spec!r}")
    return cols, rows


def parse_canvas_size(spec: str) -> tuple[int, int]:
    """Parse 'WxH' (e.g. '1920x1080') into (width, height)."""
    parts = spec.lower().strip().split("x")
    if len(parts) != 2:
        raise SystemExit(f"{PROG}: --canvas-size must be WxH (e.g. 1920x1080), got {spec!r}")
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise SystemExit(f"{PROG}: --canvas-size must be WxH integers, got {spec!r}") from exc
    if w < 64 or h < 64:
        raise SystemExit(f"{PROG}: --canvas-size must be at least 64x64, got {spec!r}")
    return w, h


def parse_dirs(spec: str) -> list[str]:
    """Parse comma-separated direction codes."""
    dirs = [part.strip() for part in spec.split(",") if part.strip()]
    if not dirs:
        raise SystemExit(f"{PROG}: --dirs must list at least one direction")
    if len(set(dirs)) != len(dirs):
        raise SystemExit(f"{PROG}: --dirs contains duplicate direction codes: {dirs}")
    return dirs


def parse_view_specs(view_specs: list[str] | None) -> dict[str, Path]:
    """Parse repeatable `--view DIR=PATH` entries into an ordered mapping."""
    out: dict[str, Path] = {}
    for item in view_specs or []:
        if "=" not in item:
            raise SystemExit(f"{PROG}: --view must be DIR=PATH, got {item!r}")
        d, raw_path = item.split("=", 1)
        d = d.strip()
        p = Path(raw_path.strip()).expanduser().resolve()
        if not d:
            raise SystemExit(f"{PROG}: --view missing direction before '=' in {item!r}")
        if d in out:
            raise SystemExit(f"{PROG}: duplicate --view for direction {d!r}")
        out[d] = p
    return out


def parse_mirror_pairs(spec: str | None, dirs: list[str]) -> list[tuple[str, str]]:
    """Parse `--mirror-pair 'SE:SW,E:W,NE:NW'` into [(src, dst), ...]."""
    if not spec or not spec.strip():
        return []
    dir_set = set(dirs)
    pairs: list[tuple[str, str]] = []
    seen_dst: set[str] = set()
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        if ":" not in token:
            raise SystemExit(f"{PROG}: --mirror-pair entries must be SRC:DST, got {token!r}")
        src, dst = (part.strip() for part in token.split(":", 1))
        if src not in dir_set or dst not in dir_set:
            raise SystemExit(
                f"{PROG}: --mirror-pair {token!r} references direction(s) outside --dirs ({', '.join(dirs)})"
            )
        if src == dst:
            raise SystemExit(f"{PROG}: --mirror-pair cannot mirror a direction onto itself ({token!r})")
        if dst in seen_dst:
            raise SystemExit(f"{PROG}: --mirror-pair assigns destination {dst!r} more than once")
        seen_dst.add(dst)
        pairs.append((src, dst))
    return pairs


def resolve_views_and_dirs(
    *,
    views_dir: Path | None,
    view_specs: list[str] | None,
    dirs_spec: str | None,
    cols: int,
    rows: int,
    require_views: bool,
) -> tuple[list[str], dict[str, Path]]:
    """Resolve direction order and per-direction view paths."""
    explicit_views = parse_view_specs(view_specs)
    if dirs_spec is not None:
        dirs = parse_dirs(dirs_spec)
    elif explicit_views:
        dirs = list(explicit_views.keys())
    else:
        dirs = parse_dirs(DEFAULT_DIRS)
        if cols * rows < len(dirs):
            dirs = dirs[: cols * rows]

    if len(dirs) > cols * rows:
        raise SystemExit(
            f"{PROG}: {len(dirs)} directions ({', '.join(dirs)}) exceed {cols}x{rows} grid capacity ({cols * rows})"
        )

    view_paths: dict[str, Path] = {}
    if views_dir is not None:
        base = Path(views_dir).expanduser().resolve()
        if not base.is_dir():
            raise SystemExit(f"{PROG}: --views-dir not found: {base}")
        for d in dirs:
            candidate = base / f"{d}.png"
            if candidate.is_file():
                view_paths[d] = candidate
    view_paths.update(explicit_views)

    if require_views:
        missing = [d for d in dirs if d not in view_paths or not view_paths[d].is_file()]
        if missing:
            raise SystemExit(
                f"{PROG}: missing view PNG(s) for {', '.join(missing)} "
                "(pass --views-dir with <DIR>.png files or repeatable --view DIR=PATH)"
            )
    else:
        for d, p in list(view_paths.items()):
            if not p.is_file():
                raise SystemExit(f"{PROG}: view file for {d!r} not found: {p}")

    return dirs, view_paths


# ---------------------------------------------------------------------------
# Stage A: Grid composition
# ---------------------------------------------------------------------------

def choose_chroma_key(views: dict[str, Image.Image], requested: str = "auto") -> tuple[str, tuple[int, int, int]]:
    """Pick 'magenta' or 'green', choosing whichever has greater minimum distance from sprite pixels on 'auto'."""
    if requested in KEY_RGB:
        return requested, KEY_RGB[requested]
    if requested != "auto":
        raise SystemExit(f"{PROG}: --key must be one of {', '.join(KEY_MODES)}, got {requested!r}")

    samples: list[Any] = []
    for im in views.values():
        arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        fg = arr[arr[..., 3] >= 200, :3]
        if len(fg) == 0:
            fg = arr[arr[..., 3] >= ALPHA_BODY, :3]
        if len(fg) > 0:
            step = max(1, len(fg) // 8192)
            samples.append(fg[::step].astype(np.float32))
    if not samples:
        return "magenta", KEY_RGB["magenta"]

    pixels = np.concatenate(samples, axis=0)
    best_name = "magenta"
    best_dist = -1.0
    for name in ("magenta", "green"):
        target = np.asarray(KEY_RGB[name], dtype=np.float32)
        d = float(np.sqrt(np.sum((pixels - target) ** 2, axis=1)).min())
        if d > best_dist:
            best_dist = d
            best_name = name
    return best_name, KEY_RGB[best_name]


def _opaque_bbox(im: Image.Image, alpha_thresh: int = ALPHA_BODY) -> tuple[int, int, int, int]:
    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    ys, xs = np.where(arr[..., 3] >= alpha_thresh)
    if len(xs) == 0:
        ys, xs = np.where(arr[..., 3] >= ALPHA_SOLID)
    if len(xs) == 0:
        return (0, 0, im.width, im.height)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def compose_grid(
    view_paths: dict[str, Path],
    dirs: list[str],
    *,
    cols: int,
    rows: int,
    canvas_size: tuple[int, int],
    out_dir: Path,
    key: str = "auto",
    pad_fraction: float = 0.12,
) -> dict[str, Any]:
    """Stage A: pack directional RGBA stills onto a flat chroma-key grid with shared scale and foot baseline."""
    canvas_w, canvas_h = canvas_size
    cell_w = canvas_w // cols
    cell_h = canvas_h // rows
    if cell_w < 32 or cell_h < 32:
        raise SystemExit(f"{PROG}: cell size {cell_w}x{cell_h} is too small for {cols}x{rows} on {canvas_w}x{canvas_h}")

    loaded: dict[str, Image.Image] = {}
    bboxes: dict[str, tuple[int, int, int, int]] = {}
    for d in dirs:
        im = Image.open(view_paths[d]).convert("RGBA")
        loaded[d] = im
        bboxes[d] = _opaque_bbox(im)

    key_name, key_rgb = choose_chroma_key(loaded, requested=key)
    avail_w = cell_w * (1.0 - 2.0 * pad_fraction)
    avail_h = cell_h * (1.0 - 2.0 * pad_fraction)

    max_bw = max(bboxes[d][2] - bboxes[d][0] for d in dirs)
    max_bh = max(bboxes[d][3] - bboxes[d][1] for d in dirs)
    scale = min(avail_w / max(1, max_bw), avail_h / max(1, max_bh))
    baseline_y = int(round(cell_h * (1.0 - pad_fraction)))

    canvas = Image.new("RGBA", (canvas_w, canvas_h), (*key_rgb, 255))
    cells_meta: list[dict[str, Any]] = []
    for idx, d in enumerate(dirs):
        r, c = divmod(idx, cols)
        x0, y0, x1, y1 = bboxes[d]
        crop = loaded[d].crop((x0, y0, x1, y1))
        nw = max(1, int(round(crop.width * scale)))
        nh = max(1, int(round(crop.height * scale)))
        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

        px = c * cell_w + (cell_w - nw) // 2
        py = r * cell_h + baseline_y - nh
        px = max(c * cell_w + 1, min(px, (c + 1) * cell_w - nw - 1))
        py = max(r * cell_h + 1, min(py, (r + 1) * cell_h - nh - 1))

        # Alpha-composite directly onto a pure flat chroma patch to avoid matte fringe
        patch = Image.new("RGBA", (nw, nh), (*key_rgb, 255))
        comp = Image.alpha_composite(patch, resized)
        canvas.paste(comp, (px, py))
        cells_meta.append({
            "index": idx,
            "direction": d,
            "row": r,
            "col": c,
            "source": str(view_paths[d]),
            "source_bbox": [x0, y0, x1, y1],
            "placed_box": [px, py, px + nw, py + nh],
        })

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    grid_png = out / f"grid_{cols}x{rows}.png"
    canvas.convert("RGB").save(grid_png)

    manifest: dict[str, Any] = {
        "kind": "sprite-gen-video-grid-manifest",
        "grid": f"{cols}x{rows}",
        "cols": cols,
        "rows": rows,
        "dirs": list(dirs),
        "canvas_size": [canvas_w, canvas_h],
        "cell_size": [cell_w, cell_h],
        "key": key_name,
        "key_rgb": list(key_rgb),
        "pad_fraction": pad_fraction,
        "scale": round(scale, 6),
        "baseline_y": baseline_y,
        "grid_image": str(grid_png),
        "cells": cells_meta,
    }
    atomic_write_text(out / "grid_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Stage B: Prompt construction & video generation
# ---------------------------------------------------------------------------

def build_grid_prompt(
    *,
    cols: int,
    rows: int,
    dirs: list[str],
    key: str,
    state: str,
    motion: str | None = None,
    pitch_note: str | None = None,
    duration: int = 5,
    reference_count: int = 0,
) -> str:
    """Build a crisp, pitch-agnostic lockstep treadmill prompt for a CxR directional grid."""
    key_hex = KEY_HEX.get(key, "#FF00FF")
    row_descriptions: list[str] = []
    for r in range(rows):
        row_dirs = dirs[r * cols : (r + 1) * cols]
        if not row_dirs:
            continue
        items = [f"{d} {DIR_LABELS[d]}" if d in DIR_LABELS else d for d in row_dirs]
        label = "top row" if rows == 2 and r == 0 else ("bottom row" if rows == 2 and r == 1 else f"row {r + 1}")
        row_descriptions.append(f"{label}: {', '.join(items)}")
    layout_clause = "; ".join(row_descriptions)

    if reference_count == 1:
        ref_clause = (
            "strictly locking the character design, proportions, colors, outlines, and equipment to Image 2 "
            "(the design reference). "
        )
    elif reference_count > 1:
        imgs = ", ".join(f"Image {i}" for i in range(2, reference_count + 2))
        ref_clause = (
            f"strictly locking the character design, proportions, colors, outlines, and equipment to {imgs} "
            "(the design references). "
        )
    else:
        ref_clause = (
            "strictly locking the character design, proportions, colors, outlines, and equipment to Image 1. "
        )

    motion_clause = (motion or "").strip() or STATE_MOTIONS.get(state, STATE_MOTIONS["custom"])
    pitch_clause = f"and {pitch_note.strip()} perspective " if (pitch_note and pitch_note.strip()) else "and original camera pitch "

    rear_dirs = [d for d in dirs if d in ("N", "NE", "NW")]
    rear_note = (
        f"never show front facial features on rear views ({', '.join(rear_dirs)}), "
        if rear_dirs else ""
    )

    return (
        f"Animate the exact {cols}-column by {rows}-row {len(dirs)}-direction sprite grid shown in Image 1 "
        f"on its flat uniform pure {key} ({key_hex}) chroma-key background, {ref_clause}"
        f"Keep the exact {cols}x{rows} grid layout from Image 1 unchanged ({layout_clause}). "
        f"Camera is 100% locked static, zero zoom, zero pan, zero drift; every one of the {len(dirs)} figures stays "
        f"fixed in its exact grid cell position from Image 1 like {len(dirs)} synchronized treadmills. "
        f"From frame 1 through the entire {duration} seconds, ALL {len(dirs)} figures {motion_clause} "
        f"Every figure strictly locks its own compass facing direction {pitch_clause}from Image 1: "
        f"never turn toward the camera, {rear_note}and never switch weapons or accessories between hands. "
        f"No ground shadows, no grid lines, no text, no particles, no glow, no lighting changes; "
        f"keep the background 100% pure flat {key}."
    )


def film_grid(
    *,
    grid_png: Path,
    prompt: str,
    clip_out: Path,
    references: list[Path],
    model: str = DEFAULT_MODEL,
    duration: int = 5,
    resolution: str = "1080p",
    aspect_ratio: str = "16:9",
    prompt_mode: str = "precision",
):
    """Stage B: generate the synchronized multi-direction MP4 via Higgsfield."""
    resolved_grid = grid_png.expanduser().resolve()
    resolved_refs = [p.expanduser().resolve() for p in references]
    if model in higgsfield_video.KLING45_MODELS:
        request = VideoRequest(
            image=None,
            prompt=prompt,
            out=clip_out,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            model=model,
            prompt_mode=prompt_mode,
            reference_images=[resolved_grid, *resolved_refs],
        )
    else:
        request = VideoRequest(
            image=resolved_grid,
            prompt=prompt,
            out=clip_out,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            model=model,
            prompt_mode=prompt_mode,
            reference_images=resolved_refs,
        )
    return higgsfield_video.generate_video(request)


# ---------------------------------------------------------------------------
# Stage C: Decode, auto-cadence, slice & pure-NumPy chroma keying
# ---------------------------------------------------------------------------

def _parse_rate(raw: str | None) -> float | None:
    if not raw or raw in ("0/0", "N/A"):
        return None
    if "/" in raw:
        num, den = raw.split("/", 1)
        try:
            n_val, d_val = float(num), float(den)
            return n_val / d_val if d_val > 0 else None
        except ValueError:
            return None
    try:
        val = float(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def probe_video(clip: Path) -> dict[str, Any]:
    """Read width, height, and fps from an MP4 via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise SystemExit(f"{PROG}: ffprobe is required to inspect {clip} (install ffmpeg)")
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-of", "json", str(clip),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise SystemExit(f"{PROG}: ffprobe failed on {clip}: {proc.stderr.strip()[:300]}")
    try:
        stream = json.loads(proc.stdout)["streams"][0]
        width = int(stream["width"])
        height = int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise SystemExit(f"{PROG}: ffprobe found no video stream in {clip}") from exc
    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate")) or 24.0
    if width <= 0 or height <= 0:
        raise SystemExit(f"{PROG}: invalid video dimensions {width}x{height} in {clip}")
    return {"width": width, "height": height, "fps": float(fps)}


def decode_video_frames(clip: Path) -> tuple[list[Any], float]:
    """Decode all RGB frames of an MP4 via ffmpeg rawvideo pipe (zero cv2)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit(f"{PROG}: ffmpeg is required to decode {clip} (install ffmpeg)")
    meta = probe_video(clip)
    width, height, fps = meta["width"], meta["height"], meta["fps"]
    frame_bytes = width * height * 3
    cmd = [
        ffmpeg, "-v", "error", "-nostdin", "-noautorotate",
        "-i", str(clip), "-map", "0:v:0", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    frames: list[Any] = []
    with tempfile.TemporaryFile() as diag, subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=diag
    ) as proc:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) < frame_bytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy())
        rc = proc.wait()
        if rc != 0 or not frames:
            diag.seek(0)
            err = diag.read(300).decode("utf-8", "replace").strip()
            raise SystemExit(f"{PROG}: ffmpeg failed to decode {clip}: {err or 'no frames decoded'}")
    return frames, fps


def select_cadence(
    frames: list[Any],
    *,
    source_fps: float,
    target_fps: float = 12.0,
    cadence: str = "auto",
) -> tuple[list[Any], dict[str, Any]]:
    """Select frame cadence, automatically removing alternating near-duplicate pairs (e.g. Kling 4.5 24->12fps)."""
    if cadence not in CADENCE_MODES:
        raise SystemExit(f"{PROG}: --cadence must be one of {', '.join(CADENCE_MODES)}, got {cadence!r}")
    n = len(frames)
    if cadence == "all" or n < 4:
        return list(frames), {
            "mode": cadence,
            "stride": 1,
            "offset": 0,
            "source_fps": round(source_fps, 4),
            "effective_fps": round(source_fps, 4),
            "raw_frames": n,
            "sampled_frames": n,
            "even_diff": None,
            "odd_diff": None,
            "asymmetry_ratio": None,
        }

    # Subsample spatially for fast pair-diff comparison
    sub = [f[::4, ::4].astype(np.float32) for f in frames]
    diffs = [float(np.mean(np.abs(sub[i + 1] - sub[i]))) for i in range(n - 1)]
    even_jumps = float(np.mean(diffs[0::2])) if diffs[0::2] else 0.0
    odd_jumps = float(np.mean(diffs[1::2])) if diffs[1::2] else 0.0
    hi = max(even_jumps, odd_jumps)
    lo = min(even_jumps, odd_jumps)
    asym = (lo / (hi + 1e-6)) if hi > 1e-6 else 1.0

    use_stride2 = False
    if cadence == "stride2":
        use_stride2 = True
    elif cadence == "auto":
        if source_fps >= 20.0 and target_fps <= 14.0 and asym < 0.78:
            use_stride2 = True

    if use_stride2:
        offset = 0 if even_jumps <= odd_jumps else 1
        sampled = frames[offset::2]
        eff_fps = source_fps / 2.0
        stride = 2
    else:
        offset = 0
        sampled = list(frames)
        eff_fps = source_fps
        stride = 1

    return sampled, {
        "mode": cadence,
        "stride": stride,
        "offset": offset,
        "source_fps": round(source_fps, 4),
        "effective_fps": round(eff_fps, 4),
        "raw_frames": n,
        "sampled_frames": len(sampled),
        "even_diff": round(even_jumps, 4),
        "odd_diff": round(odd_jumps, 4),
        "asymmetry_ratio": round(asym, 4),
    }


def estimate_bg_rgb(frames: list[Any]) -> Any:
    """Measure actual flat chroma background RGB from the outer 24x24 corners of an early frame."""
    ref_f = frames[min(2, len(frames) - 1)]
    h, w = ref_f.shape[:2]
    patch = max(2, min(24, h // 8, w // 8))
    corners = np.concatenate([
        ref_f[:patch, :patch].reshape(-1, 3),
        ref_f[:patch, -patch:].reshape(-1, 3),
        ref_f[-patch:, :patch].reshape(-1, 3),
        ref_f[-patch:, -patch:].reshape(-1, 3),
    ], axis=0)
    return np.median(corners, axis=0).astype(np.float32)


def infer_key_from_bg(bg_rgb: Any) -> str:
    """Infer 'green' vs 'magenta' from measured corner background RGB."""
    r, g, b = float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2])
    g_dom = g - max(r, b)
    m_dom = min(r, b) - g
    return "green" if g_dom >= m_dom else "magenta"


def _exterior_flood_fill(bg_seed: Any) -> Any:
    """Exact 4-connected border flood-fill on a bool HxW array via pure-NumPy run propagation."""
    h, w = bg_seed.shape
    if h == 0 or w == 0 or not bool(bg_seed.any()):
        return np.zeros((h, w), dtype=bool)

    reach = np.zeros((h, w), dtype=bool)
    reach[0, :] = bg_seed[0, :]
    reach[-1, :] = bg_seed[-1, :]
    reach[:, 0] = bg_seed[:, 0]
    reach[:, -1] = bg_seed[:, -1]
    if not bool(reach.any()):
        return reach

    h_pad = np.zeros((h, w + 1), dtype=bool)
    h_pad[:, 1:] = bg_seed
    h_starts = h_pad[:, 1:] & ~h_pad[:, :-1]
    h_ids = np.cumsum(h_starts.ravel(), dtype=np.int32).reshape(h, w)
    h_ids = np.where(bg_seed, h_ids, 0)
    n_h = int(h_ids.max()) + 1

    v_pad = np.zeros((h + 1, w), dtype=bool)
    v_pad[1:, :] = bg_seed
    v_starts = v_pad[1:, :] & ~v_pad[:-1, :]
    v_ids = np.cumsum(v_starts.T.ravel(), dtype=np.int32).reshape(w, h).T
    v_ids = np.where(bg_seed, v_ids, 0)
    n_v = int(v_ids.max()) + 1

    while True:
        prev = int(reach.sum())
        if n_h > 1:
            hit_h = np.bincount(h_ids[reach], minlength=n_h) > 0
            hit_h[0] = False
            reach |= hit_h[h_ids]
        if n_v > 1:
            hit_v = np.bincount(v_ids[reach], minlength=n_v) > 0
            hit_v[0] = False
            reach |= hit_v[v_ids]
        if int(reach.sum()) == prev:
            break
    return reach


def _erode_3x3(mask: Any) -> Any:
    """Pure-NumPy 3x3 binary erosion."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
        & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def _remove_small_specks(
    out_a: Any,
    *,
    min_px: int = 25,
    min_ratio: float = 0.004,
    border_sliver_ratio: float = 0.25,
) -> Any:
    """Drop isolated 8-connected foreground specks and detached cell-border bleed slivers."""
    fg = out_a >= ALPHA_BODY
    h, w = fg.shape
    if h == 0 or w == 0 or not bool(fg.any()):
        return out_a

    padded = np.zeros((h, w + 2), dtype=bool)
    padded[:, 1:-1] = fg
    starts_y, starts_x = np.nonzero(padded[:, 1:-1] & ~padded[:, :-2])
    _ends_y, ends_x = np.nonzero(padded[:, 1:-1] & ~padded[:, 2:])
    n_runs = len(starts_x)
    if n_runs <= 1:
        return out_a

    starts_y_l = starts_y.tolist()
    starts_x_l = starts_x.tolist()
    ends_x_l = (ends_x + 1).tolist()

    row_runs: dict[int, list[int]] = {}
    for idx, y in enumerate(starts_y_l):
        row_runs.setdefault(y, []).append(idx)

    parent = list(range(n_runs))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for y, cur in row_runs.items():
        nxt = row_runs.get(y + 1)
        if not nxt:
            continue
        i = j = 0
        while i < len(cur) and j < len(nxt):
            ri, rj = cur[i], nxt[j]
            if starts_x_l[ri] <= ends_x_l[rj] and starts_x_l[rj] <= ends_x_l[ri]:
                union(ri, rj)
            if ends_x_l[ri] < ends_x_l[rj]:
                i += 1
            else:
                j += 1

    areas: dict[int, int] = {}
    touches_border: dict[int, bool] = {}
    for idx in range(n_runs):
        root = find(idx)
        y = starts_y_l[idx]
        sx = starts_x_l[idx]
        ex = ends_x_l[idx]
        areas[root] = areas.get(root, 0) + (ex - sx)
        if y <= 1 or y >= h - 2 or sx <= 1 or ex >= w - 1:
            touches_border[root] = True

    if len(areas) <= 1:
        return out_a
    max_root, max_area = max(areas.items(), key=lambda item: item[1])
    thresh = max(min_px, int(min_ratio * max_area))
    sliver_thresh = max(thresh, int(border_sliver_ratio * max_area))
    drop_roots = {
        r
        for r, area in areas.items()
        if r != max_root and (area < thresh or (touches_border.get(r, False) and area < sliver_thresh))
    }
    if not drop_roots:
        return out_a

    drop_mask = np.zeros((h, w), dtype=bool)
    for idx in range(n_runs):
        if find(idx) in drop_roots:
            drop_mask[starts_y_l[idx], starts_x_l[idx] : ends_x_l[idx]] = True
    # Also clear 1px semi-transparent anti-aliased fringe attached to dropped border slivers
    p_drop = np.pad(drop_mask, 1, mode="constant", constant_values=False)
    drop_halo = (
        p_drop[:-2, :-2] | p_drop[:-2, 1:-1] | p_drop[:-2, 2:]
        | p_drop[1:-1, :-2] | p_drop[1:-1, 1:-1] | p_drop[1:-1, 2:]
        | p_drop[2:, :-2] | p_drop[2:, 1:-1] | p_drop[2:, 2:]
    )
    cleaned = out_a.copy()
    cleaned[drop_mask | (drop_halo & ~fg)] = 0
    return cleaned


def chroma_key_cell(rgb: Any, key: str, bg_rgb: Any) -> Any:
    """Pure-NumPy chroma key for shifted magenta or green flat backgrounds with border flood-fill & rim despill."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)

    dist = np.sqrt((r - bg_rgb[0]) ** 2 + (g - bg_rgb[1]) ** 2 + (b - bg_rgb[2]) ** 2)
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    if key == "green":
        g_dom = g - np.maximum(r, b)
        is_bg = (dist < 72.0) | ((g_dom > 42.0) & (g > 110.0))
        soft_mask = np.clip((dist - 48.0) / 42.0, 0.0, 1.0)
        soft_dom = np.clip((58.0 - g_dom) / 36.0, 0.0, 1.0)
        alpha = np.where(is_bg, 0.0, np.minimum(soft_mask, soft_dom))
        # Preserve dark outlines that are not green-dominant
        alpha = np.where((luma < 85.0) & (g_dom < 28.0) & (dist > 55.0), 1.0, alpha)
    else:
        m_dom = np.minimum(r, b) - g
        is_bg = (dist < 62.0) | ((m_dom > 42.0) & (r > 150.0) & (b > 95.0) & (g < 115.0))
        soft_mask = np.clip((dist - 42.0) / 38.0, 0.0, 1.0)
        soft_dom = np.clip((55.0 - m_dom) / 32.0, 0.0, 1.0)
        alpha = np.where(is_bg, 0.0, np.minimum(soft_mask, soft_dom))
        # Preserve non-magenta outlines and bright green-bearing interior colors
        is_dark_ink = (luma < 90.0) & (dist > 55.0) & (m_dom < 28.0)
        is_non_magenta = (g > 130.0) & (dist > 60.0) & (m_dom < 15.0)
        alpha = np.where(is_dark_ink | is_non_magenta, 1.0, alpha)

    bg_seed = alpha < 0.5
    exterior = _exterior_flood_fill(bg_seed)
    # Allow clean enclosed background holes (e.g. between legs/arms) strictly close to measured bg_rgb
    interior_bg = bg_seed & (~exterior) & (dist < 42.0)
    transparent = exterior | interior_bg

    out_a = np.where(transparent, 0, np.where(alpha > 0.72, 255, (alpha * 255.0).astype(np.uint8))).astype(np.uint8)

    # 1px rim despill using pure-NumPy 3x3 binary erosion
    fg = out_a > 0
    eroded = _erode_3x3(fg)
    rim = fg & (~eroded)

    out_rgb = rgb.copy()
    if key == "green":
        max_rb = np.maximum(out_rgb[..., 0], out_rgb[..., 2])
        out_rgb[rim, 1] = np.minimum(out_rgb[rim, 1], max_rb[rim])
        out_a[rim & (out_a < 180) & ((g - np.maximum(r, b)) > 18.0)] = 0
    else:
        # Generalized magenta rim despill: remove excess min(R, B) - G while preserving hue balance
        m_excess = np.maximum(0.0, np.minimum(r, b) - g)
        pink_rim = rim & (m_excess > 8.0)
        if bool(pink_rim.any()):
            out_rgb[pink_rim, 0] = np.clip(r[pink_rim] - m_excess[pink_rim], 0, 255).astype(np.uint8)
            out_rgb[pink_rim, 2] = np.clip(b[pink_rim] - m_excess[pink_rim], 0, 255).astype(np.uint8)
        out_a[rim & (out_a < 180) & (m_excess > 18.0)] = 0

    out_a = _remove_small_specks(out_a)
    # Zero out RGB under fully transparent pixels to keep PNG/WebP clean
    out_rgb[out_a == 0] = 0
    return np.dstack([out_rgb, out_a])


def _count_border_pixels(rgba: Any) -> int:
    a = rgba[..., 3] >= ALPHA_BODY
    if a.shape[0] < 2 or a.shape[1] < 2:
        return int(a.sum())
    return int(a[0, :].sum() + a[-1, :].sum() + a[1:-1, 0].sum() + a[1:-1, -1].sum())


def slice_and_key_grid(
    clip: Path,
    *,
    cols: int,
    rows: int,
    dirs: list[str],
    key: str = "auto",
    target_fps: float = 12.0,
    cadence: str = "auto",
) -> dict[str, Any]:
    """Stage C: decode MP4, apply auto-cadence, estimate corner bg_rgb, slice cells and chroma-key."""
    raw_frames, source_fps = decode_video_frames(clip)
    sampled, cadence_info = select_cadence(
        raw_frames, source_fps=source_fps, target_fps=target_fps, cadence=cadence
    )
    bg_rgb = estimate_bg_rgb(sampled)
    resolved_key = infer_key_from_bg(bg_rgb) if key == "auto" else key

    h, w = sampled[0].shape[:2]
    cw, ch = w // cols, h // rows
    if cw < 16 or ch < 16:
        raise SystemExit(f"{PROG}: decoded clip cell {cw}x{ch} is too small for {cols}x{rows}")

    keyed_frames: list[list[Any]] = []
    cell_edge_touch = {d: 0 for d in dirs}
    for fr in sampled:
        row_cells: list[Any] = []
        for idx, d in enumerate(dirs):
            r, c = divmod(idx, cols)
            cell_rgb = fr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            keyed = chroma_key_cell(cell_rgb, resolved_key, bg_rgb)
            cell_edge_touch[d] += _count_border_pixels(keyed)
            row_cells.append(keyed)
        keyed_frames.append(row_cells)

    return {
        "keyed_frames": keyed_frames,
        "cadence": cadence_info,
        "bg_rgb": [round(float(v), 2) for v in bg_rgb],
        "key": resolved_key,
        "video_size": [w, h],
        "raw_cell_size": [cw, ch],
        "raw_cell_edge_touch": cell_edge_touch,
    }


# ---------------------------------------------------------------------------
# Stage D: Synchronized cycle cutting, alignment & export
# ---------------------------------------------------------------------------

def _build_joint_features(keyed_frames: list[list[Any]], *, cycle_focus: str) -> Any:
    """Build compact (N, D) feature matrix across all directions using PIL BOX downsampling (48x54)."""
    w_mask = np.ones((54, 48, 1), dtype=np.float32)
    if cycle_focus == "lower":
        w_mask[24:, :, :] = 2.5

    feats: list[Any] = []
    for frame_cells in keyed_frames:
        vecs: list[Any] = []
        for rgba in frame_cells:
            small = np.asarray(
                Image.fromarray(rgba, mode="RGBA").resize((48, 54), Image.Resampling.BOX),
                dtype=np.float32,
            )
            vecs.append((small * w_mask).ravel())
        feats.append(np.concatenate(vecs))
    return np.stack(feats, axis=0)


def cut_sync_cycle(
    keyed_frames: list[list[Any]],
    *,
    cycle: str = "auto",
    state: str = "walk",
    cycle_focus: str | None = None,
    min_period: int = 10,
    max_period: int = 22,
    start: int | None = None,
    length: int | None = None,
    target_frames: int | None = None,
) -> dict[str, Any]:
    """Stage D1: find one shared synchronized frame window across all directions."""
    if cycle not in CYCLE_MODES:
        raise SystemExit(f"{PROG}: --cycle must be one of {', '.join(CYCLE_MODES)}, got {cycle!r}")
    n = len(keyed_frames)
    if n < 2:
        raise SystemExit(f"{PROG}: need at least 2 frames to cut a cycle, got {n}")

    focus = cycle_focus or ("lower" if state in ("walk", "run") else "full")
    if focus not in CYCLE_FOCUS_MODES:
        raise SystemExit(f"{PROG}: --cycle-focus must be one of {', '.join(CYCLE_FOCUS_MODES)}, got {focus!r}")

    is_loop = cycle != "one-shot" and (cycle != "fixed" or state != "attack")

    if cycle == "fixed":
        if start is None or length is None:
            raise SystemExit(f"{PROG}: --cycle fixed requires both --start and --length")
        if start < 0 or length < 1 or start + length > n:
            raise SystemExit(
                f"{PROG}: --start {start} + --length {length} is outside available {n} frames"
            )
        cut_start, cut_len = int(start), int(length)
        score = None
        seam_val = None
        inner_val = None
    elif cycle == "one-shot":
        F = _build_joint_features(keyed_frames, cycle_focus=focus)
        dist_rest = np.mean(np.abs(F - F[0]), axis=1)
        peak_idx = int(np.argmax(dist_rest))
        peak_val = float(dist_rest[peak_idx])
        thresh = max(1e-3, 0.15 * peak_val)
        active = np.where(dist_rest >= thresh)[0]
        if len(active) > 0:
            s0 = max(0, int(active[0]) - 2)
            e0 = min(n, int(active[-1]) + 3)
        else:
            s0, e0 = 0, n
        if e0 - s0 < min(4, n):
            s0 = max(0, peak_idx - 2)
            e0 = min(n, s0 + min(4, n))
        cut_start, cut_len = s0, e0 - s0
        score = round(peak_val, 4)
        seam_val = None
        inner_val = None
    else:
        # Global multi-direction periodic joint search
        F = _build_joint_features(keyed_frames, cycle_focus=focus)
        adj_diffs = [float(np.mean(np.abs(F[k + 1] - F[k]))) for k in range(n - 1)]
        nonzero_adj = [d for d in adj_diffs if d > 1e-4]
        min_inner = max(0.05, 0.2 * float(np.median(nonzero_adj))) if nonzero_adj else 0.0

        upper_p = min(max_period, n - 2)
        lower_p = min(min_period, upper_p)
        if upper_p < 2:
            raise SystemExit(f"{PROG}: clip has only {n} frames, too short for --cycle auto")

        best_score = 1e18
        best_pair: tuple[int, int] | None = None
        best_seam = 0.0
        best_inner = 0.0

        for p in range(lower_p, upper_p + 1):
            s_min = 2 if (n - p - 1) > 2 else 0
            s_max = max(s_min + 1, n - p - 1)
            for s in range(s_min, s_max):
                d0 = float(np.mean(np.abs(F[s] - F[s + p])))
                d1 = float(np.mean(np.abs(F[s + 1] - F[s + p + 1]))) if (s + p + 1 < n) else d0
                seam = 0.65 * d0 + 0.35 * d1
                inner = float(np.mean(adj_diffs[s : s + p]))
                if inner < min_inner:
                    continue
                half = float(np.mean(np.abs(F[s] - F[s + p // 2])))
                cur_score = seam / (inner + 1e-6)
                # Penalize half-step lookalikes and double-period repeats where half-cycle matches start
                if half < seam * 1.05 + 0.05 * inner:
                    cur_score = cur_score * 1.45 + 0.25
                if cur_score < best_score:
                    best_score = cur_score
                    best_pair = (s, p)
                    best_seam = seam
                    best_inner = inner

        if best_pair is None:
            # Fallback when motion is nearly static (e.g. subtle idle)
            cut_len = min(lower_p, n - 1)
            cut_start = min(2, max(0, n - cut_len - 1))
            score = None
            seam_val = None
            inner_val = None
        else:
            cut_start, cut_len = best_pair
            score = round(best_score, 4)
            seam_val = round(best_seam, 4)
            inner_val = round(best_inner, 4)

    if target_frames is not None:
        if target_frames < 1:
            raise SystemExit(f"{PROG}: --target-frames must be >= 1, got {target_frames}")
        if is_loop:
            indices = [cut_start + int(round(i * cut_len / target_frames)) % cut_len for i in range(target_frames)]
        else:
            if target_frames == 1:
                indices = [cut_start]
            else:
                indices = [
                    cut_start + int(round(i * (cut_len - 1) / (target_frames - 1)))
                    for i in range(target_frames)
                ]
    else:
        indices = list(range(cut_start, cut_start + cut_len))

    return {
        "mode": cycle,
        "focus": focus,
        "loop": is_loop,
        "start": cut_start,
        "period": cut_len,
        "indices": indices,
        "frame_count": len(indices),
        "score": score,
        "seam": seam_val,
        "inner_motion": inner_val,
    }


def measure_rgba_body(rgba: Any) -> tuple[float, float, float, float, float, float]:
    """Return (x_min, y_min, x_max, y_max, center_x, height) for a keyed RGBA frame.

    Uses full-silhouette horizontal median clamped near the bbox center rather than
    only the bottom 16% slice, so asymmetric legs, claws, or weapon tips do not pull
    the sprite off-center.
    """
    ys, xs = np.where(rgba[..., 3] >= ALPHA_BODY)
    if len(xs) == 0:
        ys, xs = np.where(rgba[..., 3] >= ALPHA_SOLID)
    if len(xs) == 0:
        h, w = rgba.shape[:2]
        return 0.0, 0.0, float(w - 1), float(h - 1), w / 2.0, float(h)
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    bbox_cx = 0.5 * (x_min + x_max)
    body_w = max(1.0, x_max - x_min)
    med_x = float(np.median(xs))
    # Keep horizontal pivot close to both torso mass and bbox midpoint.
    center_x = max(bbox_cx - 0.15 * body_w, min(bbox_cx + 0.15 * body_w, med_x))
    return x_min, y_min, x_max, y_max, center_x, (y_max - y_min + 1.0)


def _measure_solid_height(im: Image.Image) -> int:
    arr = np.asarray(im, dtype=np.uint8)
    ys = np.where(arr[..., 3] >= ALPHA_SOLID)[0]
    if len(ys) == 0:
        return 0
    return int(ys.max() - ys.min() + 1)


def _build_preview_sheet(
    dir_frames: dict[str, list[Image.Image]],
    dirs: list[str],
    *,
    cell_w: int,
    cell_h: int,
    max_cols: int = 6,
) -> Image.Image:
    """Render a clean labeled contact sheet showing evenly spaced sample frames across all directions."""
    label_w = 56
    n_frames = len(dir_frames[dirs[0]])
    n_cols = min(max_cols, n_frames)
    if n_cols == n_frames:
        sample_idxs = list(range(n_frames))
    else:
        sample_idxs = [int(round(i * (n_frames - 1) / max(1, n_cols - 1))) for i in range(n_cols)]

    out_w = label_w + n_cols * cell_w
    out_h = len(dirs) * cell_h
    canvas = Image.new("RGBA", (out_w, out_h), (28, 30, 38, 255))
    draw = ImageDraw.Draw(canvas)

    for r, d in enumerate(dirs):
        y0 = r * cell_h
        if r % 2 == 1:
            draw.rectangle([0, y0, out_w - 1, y0 + cell_h - 1], fill=(36, 39, 49, 255))
        draw.text((12, y0 + cell_h // 2 - 6), d, fill=(230, 235, 245, 255))
        frames = dir_frames[d]
        for c, f_idx in enumerate(sample_idxs):
            x0 = label_w + c * cell_w
            canvas.alpha_composite(frames[f_idx], (x0, y0))
    return canvas


def export_grid_loops(
    keyed_frames: list[list[Any]],
    dirs: list[str],
    *,
    cycle_info: dict[str, Any],
    cadence_info: dict[str, Any],
    out_dir: Path,
    state: str = "walk",
    cell_size: int = 192,
    body_height: int | None = None,
    anchor_x: float = 0.5,
    anchor_y: float = 0.78,
    margin: int = 4,
    mirror_pairs: list[tuple[str, str]] | None = None,
    emit_gif: bool = True,
    emit_webp: bool = True,
    source_method: str = "kling_4_5_preview_video_grid",
) -> dict[str, Any]:
    """Stage D2: apply optional mirror pairs, align to shared foot pivot & standing body_h, and export strips."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    indices: list[int] = cycle_info["indices"]
    is_loop: bool = bool(cycle_info["loop"])
    eff_fps = float(cadence_info["effective_fps"])
    period_len = int(cycle_info["period"])
    if len(indices) != period_len and period_len > 0:
        out_fps = round(eff_fps * (len(indices) / float(period_len)), 3)
    else:
        out_fps = round(eff_fps, 3)
    delay_ms = round(1000.0 / max(1e-3, out_fps), 2)

    # Extract per-direction frame arrays
    dir_seq: dict[str, list[Any]] = {
        d: [keyed_frames[t][d_idx] for t in indices]
        for d_idx, d in enumerate(dirs)
    }

    # Apply optional horizontal mirroring for symmetric pairs
    mirrored_from: dict[str, str] = {}
    for src, dst in mirror_pairs or []:
        dir_seq[dst] = [frame[:, ::-1, :].copy() for frame in dir_seq[src]]
        mirrored_from[dst] = src

    # Measure per-direction body geometry across selected frames
    dir_stats: dict[str, dict[str, float]] = {}
    for d in dirs:
        heights, foot_xs, y_maxs = [], [], []
        for rgba in dir_seq[d]:
            _x0, _y0, _x1, ym, fx, h_px = measure_rgba_body(rgba)
            heights.append(h_px)
            foot_xs.append(fx)
            y_maxs.append(ym)
        dir_stats[d] = {
            "med_h": float(np.median(heights)),
            "med_fx": float(np.median(foot_xs)),
            "ground_y": float(np.percentile(y_maxs, 85)),
        }

    global_med_h = float(np.median([s["med_h"] for s in dir_stats.values()]))

    if cell_size > 0:
        cell_w = cell_h = int(cell_size)
        target_fx = float(round(cell_w * anchor_x))
        target_gy = float(round(cell_h * anchor_y))
        if body_height is not None:
            target_body_h = float(body_height)
        else:
            target_body_h = max(16.0, min(cell_h * (anchor_y - 0.08), cell_h * 0.68))
        raw_scales = {d: target_body_h / max(1.0, dir_stats[d]["med_h"]) for d in dirs}
    else:
        # Auto-fit tightest common cell across all directions
        target_body_h = float(body_height) if body_height is not None else global_med_h
        raw_scales = {d: target_body_h / max(1.0, dir_stats[d]["med_h"]) for d in dirs}
        min_dx, max_dx, min_dy, max_dy = 0.0, 0.0, 0.0, 0.0
        for d in dirs:
            sc = raw_scales[d]
            mfx = dir_stats[d]["med_fx"]
            gy = dir_stats[d]["ground_y"]
            for rgba in dir_seq[d]:
                ys, xs = np.where(rgba[..., 3] >= ALPHA_BODY)
                if len(xs) == 0:
                    continue
                min_dx = min(min_dx, float((xs.min() - mfx) * sc))
                max_dx = max(max_dx, float((xs.max() - mfx) * sc))
                min_dy = min(min_dy, float((ys.min() - gy) * sc))
                max_dy = max(max_dy, float((ys.max() - gy) * sc))
        half_w = int(math.ceil(max(-min_dx, max_dx, 8.0) + margin))
        top_h = int(math.ceil(max(-min_dy, 8.0) + margin))
        bot_h = int(math.ceil(max(max_dy, 0.0) + margin))
        cell_w = max(16, 2 * half_w)
        cell_h = max(16, top_h + bot_h)
        target_fx = float(half_w)
        target_gy = float(top_h)

    anchor_px = [int(round(target_fx)), int(round(target_gy))]

    dir_reports: dict[str, dict[str, Any]] = {}
    dir_pil_frames: dict[str, list[Image.Image]] = {}

    for d in dirs:
        seq = dir_seq[d]
        med_fx = dir_stats[d]["med_fx"]
        ground_y = dir_stats[d]["ground_y"]
        scale = raw_scales[d]

        # Clamp scale cleanly if any frame would clip outside cell bounds with margin
        min_x_out, max_x_out = 1e9, -1e9
        min_y_out, max_y_out = 1e9, -1e9
        for rgba in seq:
            ys, xs = np.where(rgba[..., 3] >= ALPHA_BODY)
            if len(xs) == 0:
                continue
            ox = target_fx + (xs - med_fx) * scale
            oy = target_gy + (ys - ground_y) * scale
            min_x_out = min(min_x_out, float(ox.min()))
            max_x_out = max(max_x_out, float(ox.max()))
            min_y_out = min(min_y_out, float(oy.min()))
            max_y_out = max(max_y_out, float(oy.max()))

        m = float(margin)
        eff_fx = target_fx
        # If asymmetric protrusion overhangs one side while opposite side has room,
        # shift horizontally within [m, cell_w - 1 - m] before shrinking scale.
        avail_w = (cell_w - 1 - m) - m
        span_x = max_x_out - min_x_out
        if span_x <= avail_w:
            if min_x_out < m:
                shift = m - min_x_out
                eff_fx += shift
                min_x_out += shift
                max_x_out += shift
            elif max_x_out > cell_w - 1 - m:
                shift = (cell_w - 1 - m) - max_x_out
                eff_fx += shift
                min_x_out += shift
                max_x_out += shift

        if (
            min_x_out < m
            or max_x_out > cell_w - 1 - m
            or min_y_out < m
            or max_y_out > cell_h - 1 - m
        ):
            shrink = 1.0
            if span_x > avail_w:
                shrink = min(shrink, avail_w / max(1.0, span_x))
                eff_fx = m + avail_w * 0.5 - ((min_x_out + max_x_out) * 0.5 - eff_fx) * shrink
            else:
                if min_x_out < m:
                    shrink = min(shrink, (eff_fx - m) / max(1.0, eff_fx - min_x_out))
                if max_x_out > cell_w - 1 - m:
                    shrink = min(shrink, (cell_w - 1 - m - eff_fx) / max(1.0, max_x_out - eff_fx))
            if min_y_out < m:
                shrink = min(shrink, (target_gy - m) / max(1.0, target_gy - min_y_out))
            if max_y_out > cell_h - 1 - m:
                shrink = min(shrink, (cell_h - 1 - m - target_gy) / max(1.0, max_y_out - target_gy))
            if shrink > 0.0:
                scale *= shrink

        cells: list[Image.Image] = []
        strip = Image.new("RGBA", (len(seq) * cell_w, cell_h), (0, 0, 0, 0))
        edge_touch = 0
        solid_heights: list[int] = []
        for i, rgba in enumerate(seq):
            src_im = Image.fromarray(rgba, mode="RGBA")
            nw = max(1, int(round(src_im.width * scale)))
            nh = max(1, int(round(src_im.height * scale)))
            rs = src_im.resize((nw, nh), Image.Resampling.LANCZOS)
            px = int(round(eff_fx - med_fx * scale))
            py = int(round(target_gy - ground_y * scale))
            cell = Image.new("RGBA", (cell_w, cell_h), (0, 0, 0, 0))
            cell.paste(rs, (px, py), rs)
            cells.append(cell)
            strip.paste(cell, (i * cell_w, 0))
            edge_touch += _count_border_pixels(np.asarray(cell, dtype=np.uint8))
            sh = _measure_solid_height(cell)
            if sh > 0:
                solid_heights.append(sh)

        dir_pil_frames[d] = cells
        body_h_out = int(round(float(np.median(solid_heights)))) if solid_heights else max(1, int(round(target_body_h)))

        d_dir = out / d
        d_dir.mkdir(parents=True, exist_ok=True)
        strip_png = d_dir / f"{state}.strip.png"
        strip_json = d_dir / f"{state}.strip.json"
        strip.save(strip_png)

        sidecar: dict[str, Any] = {
            "frames": len(cells),
            "w": cell_w,
            "h": cell_h,
            "delay_ms": delay_ms,
            "fps": out_fps,
            "loop": is_loop,
            "anchor": anchor_px,
            "body_h": body_h_out,
            "direction": d,
            "state": state,
            "source_cut": {
                "start": cycle_info["start"],
                "period": cycle_info["period"],
                "indices": indices,
                "cadence_stride": cadence_info["stride"],
                "cadence_offset": cadence_info["offset"],
            },
            "source_method": source_method,
        }
        if d in mirrored_from:
            sidecar["mirrored_from"] = mirrored_from[d]
        atomic_write_text(strip_json, json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n")

        outputs: dict[str, str] = {
            "strip_png": str(strip_png),
            "strip_json": str(strip_json),
        }
        dur_ms = max(10, int(round(delay_ms)))
        if emit_gif:
            gif_path = d_dir / f"{state}.gif"
            save_clean_gif(cells, gif_path, duration_ms=dur_ms, loop=0 if is_loop else 1)
            outputs["gif"] = str(gif_path)
        if emit_webp:
            webp_path = d_dir / f"{state}.webp"
            cells[0].save(
                webp_path,
                save_all=True,
                append_images=cells[1:],
                duration=dur_ms,
                loop=0 if is_loop else 1,
                lossless=True,
                background=(0, 0, 0, 0),
                disposal=2,
            )
            outputs["webp"] = str(webp_path)

        dir_reports[d] = {
            "scale": round(scale, 5),
            "body_h": body_h_out,
            "edge_touch": edge_touch,
            **({"mirrored_from": mirrored_from[d]} if d in mirrored_from else {}),
            "outputs": outputs,
        }

    preview_path = out / "grid_preview.png"
    preview = _build_preview_sheet(dir_pil_frames, dirs, cell_w=cell_w, cell_h=cell_h)
    preview.save(preview_path)

    return {
        "cell_size": [cell_w, cell_h],
        "anchor": anchor_px,
        "fps": out_fps,
        "delay_ms": delay_ms,
        "loop": is_loop,
        "preview": str(preview_path),
        "dirs": dir_reports,
    }


# ---------------------------------------------------------------------------
# End-to-end orchestration & CLI
# ---------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--views-dir", type=Path, default=None,
                        help="directory containing <DIR>.png views matching --dirs")
    parser.add_argument("--view", dest="views", action="append", default=None, metavar="DIR=PATH",
                        help="explicit direction view mapping (repeatable, e.g. --view S=S.png)")
    parser.add_argument("--dirs", default=None,
                        help=f"comma-separated direction codes in row-major grid order (default {DEFAULT_DIRS})")
    parser.add_argument("--grid", default=DEFAULT_GRID,
                        help=f"grid layout CxR (default {DEFAULT_GRID}, also supports 2x2 or any CxR)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="output directory for composed grid, clip, per-direction strips, preview and report")
    parser.add_argument("--state", choices=STATES, default="walk",
                        help="animation state name (default walk)")
    parser.add_argument("--motion", default=None,
                        help="custom motion clause for the video prompt")
    parser.add_argument("--pitch-note", default=None,
                        help="optional camera pitch note (e.g. '45-degree high-angle top-down'); default is pitch-agnostic")
    parser.add_argument("--reference", dest="references", action="append", type=Path, default=None, metavar="IMAGE",
                        help="locked character design reference sheet(s) passed after the grid image (repeatable)")
    parser.add_argument("--key", choices=KEY_MODES, default="auto",
                        help="chroma key color: auto (pick furthest from sprite palette), magenta, or green")
    parser.add_argument("--canvas-size", default=DEFAULT_CANVAS_SIZE,
                        help=f"composed grid canvas size WxH (default {DEFAULT_CANVAS_SIZE})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Higgsfield video model (default {DEFAULT_MODEL})")
    parser.add_argument("--duration", type=int, default=5,
                        help="requested clip duration in seconds (default 5)")
    parser.add_argument("--resolution", default="1080p",
                        help="requested clip resolution (default 1080p)")
    parser.add_argument("--aspect-ratio", default="16:9",
                        help="requested clip aspect ratio (default 16:9)")
    parser.add_argument("--prompt-mode", choices=("precision", "director"), default="precision",
                        help="prompt adherence mode for kling_4_5_preview (default precision)")
    parser.add_argument("--prompt", default=None,
                        help="full prompt override")
    parser.add_argument("--prompt-file", type=Path, default=None,
                        help="path to file with full prompt override")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="compose grid, write prompt and report without calling the video provider")
    parser.add_argument("--from-clip", type=Path, default=None,
                        help="skip video generation and run Stage C+D directly on an existing MP4")
    parser.add_argument("--target-fps", type=float, default=12.0,
                        help="target playback fps for auto-cadence stride detection (default 12.0)")
    parser.add_argument("--cadence", choices=CADENCE_MODES, default="auto",
                        help="frame cadence mode: auto, stride2, or all (default auto)")
    parser.add_argument("--cycle", choices=CYCLE_MODES, default="auto",
                        help="cycle cutting mode: auto, one-shot, or fixed (default auto)")
    parser.add_argument("--cycle-focus", choices=CYCLE_FOCUS_MODES, default=None,
                        help="feature weighting: lower (default for walk/run) or full (default otherwise)")
    parser.add_argument("--min-period", type=int, default=10,
                        help="minimum cycle period in sampled frames for --cycle auto (default 10)")
    parser.add_argument("--max-period", type=int, default=22,
                        help="maximum cycle period in sampled frames for --cycle auto (default 22)")
    parser.add_argument("--start", type=int, default=None,
                        help="start frame index for --cycle fixed")
    parser.add_argument("--length", type=int, default=None,
                        help="frame count for --cycle fixed")
    parser.add_argument("--target-frames", type=int, default=None,
                        help="optional: resample detected cycle cleanly to N frames")
    parser.add_argument("--cell-size", type=int, default=192,
                        help="output square cell size in px, or 0 for auto-fit tightest common cell (default 192)")
    parser.add_argument("--body-height", type=int, default=None,
                        help="optional target standing body height in px")
    parser.add_argument("--anchor-x", type=float, default=0.5,
                        help="normalized horizontal foot pivot inside cell (default 0.5)")
    parser.add_argument("--anchor-y", type=float, default=0.78,
                        help="normalized vertical foot pivot inside cell (default 0.78)")
    parser.add_argument("--margin", type=int, default=4,
                        help="minimum safe pixel margin inside each output cell (default 4)")
    parser.add_argument("--mirror-pair", default=None,
                        help="comma-separated SRC:DST pairs to mirror horizontally after keying (e.g. SE:SW,E:W,NE:NW)")
    parser.add_argument("--no-gif", action="store_true", default=False,
                        help="skip writing per-direction .gif previews")
    parser.add_argument("--no-webp", action="store_true", default=False,
                        help="skip writing per-direction .webp previews")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"sprite-gen {PROG}", description=__doc__)
    add_arguments(parser)
    return parser


def _resolve_prompt_override(prompt: str | None, prompt_file: Path | None) -> str | None:
    if prompt_file is not None:
        return Path(prompt_file).expanduser().read_text(encoding="utf-8").strip()
    if prompt is not None:
        return prompt.strip()
    return None


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    cols, rows = parse_grid(args.grid)
    canvas_size = parse_canvas_size(args.canvas_size)
    from_clip = Path(args.from_clip).expanduser().resolve() if args.from_clip else None
    if from_clip is not None and not from_clip.is_file():
        raise SystemExit(f"{PROG}: --from-clip not found: {from_clip}")

    require_views = from_clip is None
    dirs, view_paths = resolve_views_and_dirs(
        views_dir=args.views_dir,
        view_specs=args.views,
        dirs_spec=args.dirs,
        cols=cols,
        rows=rows,
        require_views=require_views,
    )
    mirror_pairs = parse_mirror_pairs(args.mirror_pair, dirs)
    references = [Path(p).expanduser().resolve() for p in (args.references or [])]
    for ref in references:
        if not ref.is_file():
            raise SystemExit(f"{PROG}: --reference image not found: {ref}")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] | None = None
    grid_png: Path | None = None
    key_choice = args.key

    if len(view_paths) >= len(dirs) and all(d in view_paths for d in dirs):
        manifest = compose_grid(
            view_paths, dirs, cols=cols, rows=rows,
            canvas_size=canvas_size, out_dir=out_dir, key=args.key,
        )
        grid_png = Path(manifest["grid_image"])
        key_choice = manifest["key"]

    prompt_override = _resolve_prompt_override(args.prompt, args.prompt_file)
    prompt_text = prompt_override or build_grid_prompt(
        cols=cols,
        rows=rows,
        dirs=dirs,
        key=key_choice if key_choice in KEY_RGB else "magenta",
        state=args.state,
        motion=args.motion,
        pitch_note=args.pitch_note,
        duration=args.duration,
        reference_count=len(references),
    )
    prompt_path = out_dir / "grid_prompt.txt"
    atomic_write_text(prompt_path, prompt_text + "\n")

    if args.dry_run:
        assert grid_png is not None
        preview_req = VideoRequest(
            image=None if args.model in higgsfield_video.KLING45_MODELS else grid_png,
            prompt=prompt_text,
            out=out_dir / f"grid_{args.state}.mp4",
            duration=args.duration,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
            model=args.model,
            prompt_mode=args.prompt_mode,
            reference_images=([grid_png, *references] if args.model in higgsfield_video.KLING45_MODELS else references),
        )
        job = higgsfield_video.job_for(
            preview_req, preview_req.image, None, list(preview_req.reference_images)
        )
        report: dict[str, Any] = {
            "kind": REPORT_KIND,
            "dry_run": True,
            "state": args.state,
            "grid": f"{cols}x{rows}",
            "dirs": dirs,
            "key": key_choice,
            "model": job.job_type,
            "prompt": prompt_text,
            "prompt_file": str(prompt_path),
            "manifest": manifest,
            "job_preview": {
                "job_type": job.job_type,
                "params": job.params,
                "media": {k: [str(p) for p in v] for k, v in job.media.items()},
            },
        }
        atomic_write_text(out_dir / "grid.report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return report

    video_result_dict: dict[str, Any] | None = None
    if from_clip is not None:
        clip_path = from_clip
    else:
        assert grid_png is not None
        clip_path = out_dir / f"grid_{args.state}.mp4"
        video_res = film_grid(
            grid_png=grid_png,
            prompt=prompt_text,
            clip_out=clip_path,
            references=references,
            model=args.model,
            duration=args.duration,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
            prompt_mode=args.prompt_mode,
        )
        video_result_dict = video_res.to_dict()

    sliced = slice_and_key_grid(
        clip_path,
        cols=cols,
        rows=rows,
        dirs=dirs,
        key=key_choice,
        target_fps=args.target_fps,
        cadence=args.cadence,
    )
    cycle_info = cut_sync_cycle(
        sliced["keyed_frames"],
        cycle=args.cycle,
        state=args.state,
        cycle_focus=args.cycle_focus,
        min_period=args.min_period,
        max_period=args.max_period,
        start=args.start,
        length=args.length,
        target_frames=args.target_frames,
    )
    exported = export_grid_loops(
        sliced["keyed_frames"],
        dirs,
        cycle_info=cycle_info,
        cadence_info=sliced["cadence"],
        out_dir=out_dir,
        state=args.state,
        cell_size=args.cell_size,
        body_height=args.body_height,
        anchor_x=args.anchor_x,
        anchor_y=args.anchor_y,
        margin=args.margin,
        mirror_pairs=mirror_pairs,
        emit_gif=not args.no_gif,
        emit_webp=not args.no_webp,
        source_method=f"{args.model}_video_grid",
    )

    report = {
        "kind": REPORT_KIND,
        "dry_run": False,
        "state": args.state,
        "grid": f"{cols}x{rows}",
        "dirs": dirs,
        "key": sliced["key"],
        "bg_rgb": sliced["bg_rgb"],
        "model": args.model,
        "clip": str(clip_path),
        "video_size": sliced["video_size"],
        "raw_cell_size": sliced["raw_cell_size"],
        "raw_cell_edge_touch": sliced["raw_cell_edge_touch"],
        "cadence": sliced["cadence"],
        "cycle": cycle_info,
        "cell_size": exported["cell_size"],
        "anchor": exported["anchor"],
        "fps": exported["fps"],
        "delay_ms": exported["delay_ms"],
        "loop": exported["loop"],
        "preview": exported["preview"],
        "dirs_report": exported["dirs"],
        "manifest": manifest,
        "prompt_file": str(prompt_path),
        **({"video_generation": video_result_dict} if video_result_dict is not None else {}),
    }
    atomic_write_text(out_dir / "grid.report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def run(**kwargs: object) -> int:
    args = namespace_from_kwargs(_build_parser(), kwargs)
    report = _execute(args)
    summary = {
        "kind": report["kind"],
        "dry_run": report["dry_run"],
        "state": report["state"],
        "grid": report["grid"],
        "dirs": report["dirs"],
        "key": report["key"],
        "out_dir": str(Path(args.out_dir).expanduser().resolve()),
        "report": str((Path(args.out_dir).expanduser().resolve() / "grid.report.json")),
    }
    if not report["dry_run"]:
        summary["cadence"] = report["cadence"]
        summary["cycle"] = {k: report["cycle"][k] for k in ("mode", "start", "period", "frame_count", "loop")}
        summary["preview"] = report["preview"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    utf8_streams()
    parser = _build_parser()
    args = parser.parse_args(argv)
    return run(**vars(args))


if __name__ == "__main__":
    raise SystemExit(main())
