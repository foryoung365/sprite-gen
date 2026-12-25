# SPDX-License-Identifier: Apache-2.0
"""`sprite-gen grid-turnaround` — 8-direction static turnaround generator, torso-pivot registration & offline HTML review builder.

Three-stage pipeline:
  1. Wave generation via Higgsfield (`nano_banana_3` by default, native transparent PNG):
     - Wave 1 generates the anchor direction (default `SE`) first.
     - Wave 2 generates remaining unique directions concurrently up to `--max-concurrency`,
       passing the verified anchor image as the final reference to lock scale, line weight,
       and palette.
     - Optional `--symmetry symmetric` generates only unique views (`S, SE, E, NE, N`) and
       horizontally mirrors `SW <- SE`, `W <- E`, `NW <- NE`.
     - Enforces `--budget-cap` BEFORE calling `higgsfield.create()`.
  2. Torso-to-head vertical raycast pivot registration & atlas export:
     - Measures robust foot-sole support and walks upward from mid-torso to lock true head-top
       height (so raised overhead weapons do not shrink the character body).
     - Premultiplied-alpha LANCZOS resize + matting-dust cleanup (`alpha <= 4 -> 0`).
     - Exports `Aligned/<size>/<DIR>.png`, `Atlas/256_atlas.png` (4x2 RGBA), and `manifest.json`.
  3. Visual proofs & completely self-contained offline `Review.html`:
     - Exports `<unit>_turnaround_hd.png`, optional `<unit>_white_overlay.png`, and `Review.html`
       with embedded base64 PNGs, 360° turntable playback, speed/overlay/guide controls, and a
       per-direction metrics table (zero external network resources).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import io
import json
import math
import re
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from sprite_gen._deps import np
from sprite_gen.gen import higgsfield
from sprite_gen.util.console import utf8_streams

PROG = "grid-turnaround"

DIRECTIONS: tuple[dict[str, Any], ...] = (
    {"id": "S", "yaw": 0, "arrow": "↓", "label": "Front", "short": "S"},
    {"id": "SE", "yaw": 45, "arrow": "↘", "label": "Front-Right", "short": "SE"},
    {"id": "E", "yaw": 90, "arrow": "→", "label": "Right", "short": "E"},
    {"id": "NE", "yaw": 135, "arrow": "↗", "label": "Back-Right", "short": "NE"},
    {"id": "N", "yaw": 180, "arrow": "↑", "label": "Back", "short": "N"},
    {"id": "NW", "yaw": 225, "arrow": "↖", "label": "Back-Left", "short": "NW"},
    {"id": "W", "yaw": 270, "arrow": "←", "label": "Left", "short": "W"},
    {"id": "SW", "yaw": 315, "arrow": "↙", "label": "Front-Left", "short": "SW"},
)
DIR_IDS: tuple[str, ...] = tuple(d["id"] for d in DIRECTIONS)
DIR_INFO: dict[str, dict[str, Any]] = {d["id"]: d for d in DIRECTIONS}

# Symmetric horizontal mirror pairs: destination -> source
MIRROR_SOURCE: dict[str, str] = {
    "SW": "SE",
    "W": "E",
    "NW": "NE",
}

DEFAULT_PIVOT_UV: list[float] = [0.5, 0.74]
DEFAULT_HEAD_UV: list[float] = [0.5, 0.18]
DEFAULT_PITCH_DEG: float = 45.0
DEFAULT_ESTIMATED_CREDITS: dict[str, float] = {
    "nano_banana_3": 0.75,
    "nano_banana_2": 0.50,
    "nano_banana_pro": 0.75,
    "gpt_image_2_5": 1.50,
}

ALPHA_SOLID_THRESH = 24
FOOT_BAND_RATIO = 0.15
JOB_TIMEOUT_SECONDS = 420.0

DIR_PROMPT_GUIDANCE: dict[str, str] = {
    "S": (
        "DIRECTION — SOUTH (S, 0° yaw): facing straight DOWN toward the viewer (strict front view). "
        "Head, face/front detail, chest, and toes point squarely toward the viewer; "
        "character's anatomical RIGHT side sits on SCREEN LEFT, anatomical LEFT side sits on SCREEN RIGHT."
    ),
    "SE": (
        "DIRECTION — SOUTH-EAST (SE, 45° yaw): facing DOWN-RIGHT (front-right 3/4 view). "
        "Whole body, head, torso, and feet turn 45 degrees toward the bottom-right; "
        "nearer anatomical RIGHT flank sits toward SCREEN LEFT, leading anatomical LEFT flank sits toward SCREEN RIGHT."
    ),
    "E": (
        "DIRECTION — EAST (E, 90° yaw): STRICT 90-DEGREE RIGHT SIDE PROFILE facing straight RIGHT. "
        "Not a 3/4 view — head, chest, and feet point strictly toward the right edge of the canvas; "
        "back/pack protrudes cleanly on SCREEN LEFT, anatomical RIGHT side faces the viewer."
    ),
    "NE": (
        "DIRECTION — NORTH-EAST (NE, 135° yaw): facing UP-RIGHT away from the viewer (back-right 3/4 view). "
        "Back of the head and upper back face the viewer turned toward top-right (face hidden); "
        "anatomical LEFT side sits on SCREEN LEFT, nearer anatomical RIGHT flank sits on SCREEN RIGHT."
    ),
    "N": (
        "DIRECTION — NORTH (N, 180° yaw): facing straight UP away from the viewer (strict straight back view). "
        "Back of head, shoulders, back/pack, and heels face squarely toward the viewer (face completely hidden); "
        "anatomical LEFT side sits on SCREEN LEFT, anatomical RIGHT side sits on SCREEN RIGHT."
    ),
    "NW": (
        "DIRECTION — NORTH-WEST (NW, 225° yaw): facing UP-LEFT away from the viewer (back-left 3/4 view). "
        "Back of head and upper back face the viewer turned toward top-left (face hidden); "
        "nearer anatomical LEFT flank sits on SCREEN LEFT, anatomical RIGHT side sits on SCREEN RIGHT."
    ),
    "W": (
        "DIRECTION — WEST (W, 270° yaw): STRICT 90-DEGREE LEFT SIDE PROFILE facing straight LEFT. "
        "Not a 3/4 view — head, chest, and feet point strictly toward the left edge of the canvas; "
        "back/pack protrudes cleanly on SCREEN RIGHT, anatomical LEFT side faces the viewer."
    ),
    "SW": (
        "DIRECTION — SOUTH-WEST (SW, 315° yaw): facing DOWN-LEFT (front-left 3/4 view). "
        "Whole body, head, torso, and feet turn 45 degrees toward the bottom-left; "
        "leading anatomical RIGHT flank sits toward SCREEN LEFT, nearer anatomical LEFT flank sits toward SCREEN RIGHT."
    ),
}


# ---------------------------------------------------------------------------
# Helpers: Parsing, Fonts, Colors, Metadata Auto-Discovery
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_dirs(dirs_text: str) -> list[str]:
    dirs = [part.strip().upper() for part in dirs_text.split(",") if part.strip()]
    if not dirs:
        raise SystemExit(f"{PROG}: --dirs must contain at least one direction")
    invalid = [d for d in dirs if d not in DIR_INFO]
    if invalid:
        raise SystemExit(f"{PROG}: unknown direction(s) {', '.join(invalid)}; expected subset of {', '.join(DIR_IDS)}")
    seen: set[str] = set()
    out: list[str] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def parse_align_sizes(sizes_text: str) -> list[int]:
    sizes: list[int] = []
    for tok in sizes_text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 32:
            raise SystemExit(f"{PROG}: align size must be >= 32 (got {val})")
        if val not in sizes:
            sizes.append(val)
    if not sizes:
        raise SystemExit(f"{PROG}: --align-sizes must contain at least one positive integer")
    return sizes


def parse_hex_color(hex_str: str) -> tuple[int, int, int, int]:
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
        raise SystemExit(f"{PROG}: invalid --bg-hex color {hex_str!r}; expected #RRGGBB")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16), 255)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def png_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def discover_meta(meta_path: Path | None, white_dir: Path | None) -> tuple[list[float], list[float], float, Path | None]:
    """Load pivot_uv, head_uv, and pitch_deg from explicit --meta or auto-discovered white_dir/.. metadata."""
    resolved: Path | None = None
    if meta_path is not None:
        resolved = Path(meta_path).expanduser()
        if not resolved.is_file():
            raise SystemExit(f"{PROG}: --meta file not found: {resolved}")
    elif white_dir is not None:
        wd = Path(white_dir).expanduser()
        m = re.fullmatch(r"p(\d+)_clean", wd.name)
        if m:
            cand = wd.parent / f"p{m.group(1)}_meta.json"
            if cand.is_file():
                resolved = cand
        if resolved is None:
            for cand in [wd / "meta.json", *sorted(wd.parent.glob("p*_meta.json"))]:
                if cand.is_file():
                    resolved = cand
                    break

    if resolved is None:
        return list(DEFAULT_PIVOT_UV), list(DEFAULT_HEAD_UV), DEFAULT_PITCH_DEG, None

    data = json.loads(resolved.read_text(encoding="utf-8"))
    piv = data.get("ground_pivot_uv", DEFAULT_PIVOT_UV)
    head = data.get("head_top_uv", DEFAULT_HEAD_UV)
    pitch = float(data.get("pitch_deg", DEFAULT_PITCH_DEG))
    return [float(piv[0]), float(piv[1])], [float(head[0]), float(head[1])], pitch, resolved


def _load_prompt_inputs(
    subject_prompt: str,
    prompt_file: Path | None,
) -> tuple[str, dict[str, str]]:
    """Return (subject_text, per_dir_overrides). JSON dict prompt-file overrides specific dirs; plain text sets subject."""
    overrides: dict[str, str] = {}
    text = subject_prompt.strip()
    if prompt_file is not None:
        pf = Path(prompt_file).expanduser()
        if not pf.is_file():
            raise SystemExit(f"{PROG}: --prompt-file not found: {pf}")
        raw = pf.read_text(encoding="utf-8").strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                overrides[str(k).upper()] = str(v)
        elif raw:
            text = f"{text}\n{raw}".strip() if text else raw
    return text, overrides


def build_direction_prompt(
    direction: str,
    *,
    unit_name: str,
    subject_prompt: str,
    pitch_note: str,
    ref_count: int,
    has_white_ref: bool,
    has_anchor_ref: bool,
    anchor_dir: str,
    symmetry: str,
    override_prompts: dict[str, str] | None = None,
) -> str:
    """Build the full 8-direction generation prompt for `direction`."""
    if override_prompts and direction in override_prompts:
        return override_prompts[direction]

    role_lines: list[str] = []
    if ref_count == 1:
        role_lines.append("- Image 1 is the master design reference locking character design, proportions, palette, and rendering style.")
    elif ref_count > 1:
        role_lines.append(f"- Images 1..{ref_count} are master design references locking character design, proportions, palette, and rendering style.")

    next_idx = ref_count + 1
    if has_white_ref:
        role_lines.append(
            f"- Image {next_idx} (the neutral grey 3D clay figurine) is STRICTLY a 3D camera-pitch, compass-facing yaw, "
            f"figure scale, and ground-pivot dummy ({pitch_note}). Match its EXACT camera pitch, compass yaw, medium figure size "
            f"(generous transparent margin all around — NEVER zoomed in), and ground-pivot position. COMPLETELY IGNORE and DISCARD "
            f"its smooth grey clay material and generic mannequin shapes."
        )
        next_idx += 1

    if has_anchor_ref:
        role_lines.append(
            f"- Image {next_idx} (the verified {anchor_dir} turnaround view) locks the EXACT camera pitch ({pitch_note}), "
            f"EXACT figure scale, transparent margins, line weight, shading, and color palette — do NOT copy its {anchor_dir} facing "
            f"direction; rotate the subject cleanly to match the target {direction} direction instead."
        )

    sym_line = (
        "SYMMETRY: Left and right sides of the design are symmetric; keep posture balanced."
        if symmetry == "symmetric"
        else "ASYMMETRIC HANDEDNESS LOCK: Strictly preserve anatomical left vs right accessories/weapons across every viewing angle — NEVER swap hands or mirror asymmetric gear."
    )

    subject_block = f"SUBJECT & STYLE LOCK:\n{subject_prompt}\n" if subject_prompt else ""
    dir_block = DIR_PROMPT_GUIDANCE[direction]
    return (
        f"Create a single full-body 2D game unit sprite of '{unit_name}' on a pure transparent background, "
        f"seen from a {pitch_note} camera angle.\n"
        f"REFERENCE ROLES (STRICT):\n"
        + "\n".join(role_lines)
        + "\n"
        + subject_block
        + f"{sym_line}\n"
        + f"{dir_block}\n"
        + "STRICT EXCLUSIONS: Pure transparent background only. NO ground shadow, NO drop shadow, NO floor, "
          "NO cast shadow oval under feet, NO borders, NO text, NO watermark, NO extra props."
    )


# ---------------------------------------------------------------------------
# Stage 1: Wave Planning & Higgsfield Generation
# ---------------------------------------------------------------------------

def plan_generation_waves(
    dirs: Sequence[str],
    *,
    anchor_dir: str,
    symmetry: str,
    no_mirror: bool,
    originals_dir: Path,
) -> dict[str, Any]:
    """Compute Wave 1 (anchor), Wave 2 (remaining unique dirs), skipped existing, and mirrored pairs."""
    req_dirs = list(dirs)
    mirrored: dict[str, str] = {}
    needed_unique: list[str] = []

    if symmetry == "symmetric" and not no_mirror:
        for d in req_dirs:
            if d in MIRROR_SOURCE:
                src = MIRROR_SOURCE[d]
                mirrored[d] = src
                if src not in needed_unique:
                    needed_unique.append(src)
            else:
                if d not in needed_unique:
                    needed_unique.append(d)
    else:
        needed_unique = list(req_dirs)

    # Pick effective anchor inside needed_unique
    eff_anchor = anchor_dir if anchor_dir in needed_unique else (
        MIRROR_SOURCE.get(anchor_dir) if MIRROR_SOURCE.get(anchor_dir) in needed_unique else needed_unique[0]
    )

    wave1: list[str] = []
    wave2: list[str] = []
    reused: list[str] = []
    for d in needed_unique:
        if (originals_dir / f"{d}.png").is_file():
            reused.append(d)
        elif d == eff_anchor:
            wave1.append(d)
        else:
            wave2.append(d)

    return {
        "requested_dirs": req_dirs,
        "unique_dirs": needed_unique,
        "anchor_dir": eff_anchor,
        "wave1": wave1,
        "wave2": wave2,
        "reused": reused,
        "mirrored": mirrored,
    }


def _build_higgsfield_job(
    *,
    model: str,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    thinking_level: str,
    refs: Sequence[Path],
    white_path: Path | None,
    anchor_path: Path | None,
) -> higgsfield.Job:
    params: dict[str, Any] = {
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "background": "transparent",
        "output_format": "png",
        "thinking_level": thinking_level,
    }
    media_refs: list[Path] = [Path(r) for r in refs]
    if white_path is not None and white_path.is_file():
        media_refs.append(white_path)
    if anchor_path is not None:
        media_refs.append(anchor_path)
    media = {"image-references": media_refs} if media_refs else {}
    return higgsfield.Job(model, params=params, media=media)


def _load_log(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    try:
        data = json.loads(log_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _save_log(log_path: Path, entries: list[dict[str, Any]]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = log_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(log_path)


def _run_generation_waves(
    plan: dict[str, Any],
    *,
    out_dir: Path,
    originals_dir: Path,
    refs: Sequence[Path],
    white_dir: Path | None,
    unit_name: str,
    subject_prompt: str,
    override_prompts: dict[str, str],
    pitch_note: str,
    symmetry: str,
    model: str,
    resolution: str,
    thinking_level: str,
    aspect_ratio: str,
    max_concurrency: int,
    budget_cap: float,
) -> list[dict[str, Any]]:
    originals_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "generation_log.json"
    log_entries = _load_log(log_path)
    log_lock = threading.Lock()
    budget_lock = threading.Lock()

    prior_spent = sum(float(e.get("credits", 0.0)) for e in log_entries)
    spent_state = {"credits": prior_spent}
    anchor_dir = plan["anchor_dir"]
    anchor_path = originals_dir / f"{anchor_dir}.png"

    planned_calls = list(plan["wave1"]) + list(plan["wave2"])

    def make_job_for(direction: str, *, include_anchor: bool) -> tuple[higgsfield.Job, str]:
        wm_path = (white_dir / f"{direction}.png") if white_dir is not None else None
        has_wm = wm_path is not None and wm_path.is_file()
        use_anchor = include_anchor and (direction != anchor_dir)
        prompt = build_direction_prompt(
            direction,
            unit_name=unit_name,
            subject_prompt=subject_prompt,
            pitch_note=pitch_note,
            ref_count=len(refs),
            has_white_ref=has_wm,
            has_anchor_ref=use_anchor,
            anchor_dir=anchor_dir,
            symmetry=symmetry,
            override_prompts=override_prompts,
        )
        job = _build_higgsfield_job(
            model=model,
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            thinking_level=thinking_level,
            refs=refs,
            white_path=wm_path if has_wm else None,
            anchor_path=anchor_path if use_anchor else None,
        )
        return job, prompt

    # Upfront budget check via `higgsfield.cost` on the first planned job BEFORE creating anything
    first_cost_cache: dict[str, float] = {}
    if planned_calls:
        first_dir = planned_calls[0]
        first_job, _ = make_job_for(first_dir, include_anchor=(first_dir != anchor_dir and anchor_path.is_file()))
        unit_cost = higgsfield.cost(first_job)
        first_cost_cache[first_dir] = unit_cost
        est_total = unit_cost * len(planned_calls)
        if spent_state["credits"] + est_total > budget_cap + 1e-6:
            raise SystemExit(
                f"{PROG}: budget cap exceeded before spending any credits "
                f"(prior={spent_state['credits']:.2f}, planned={len(planned_calls)} x {unit_cost:.2f} = {est_total:.2f}, "
                f"cap={budget_cap:.2f})"
            )

    def execute_one(direction: str, wave_num: int, *, include_anchor: bool) -> dict[str, Any]:
        job, prompt = make_job_for(direction, include_anchor=include_anchor)
        if direction in first_cost_cache:
            job_cost = first_cost_cache.pop(direction)
        else:
            job_cost = higgsfield.cost(job)

        with budget_lock:
            if spent_state["credits"] + job_cost > budget_cap + 1e-6:
                raise SystemExit(
                    f"{PROG}: budget cap exceeded before creating {direction} "
                    f"(spent={spent_state['credits']:.2f}, next={job_cost:.2f}, cap={budget_cap:.2f})"
                )
            higgsfield.announce(PROG, job, job_cost, detail=f" ({unit_name} {direction}, wave {wave_num})")
            job_id = higgsfield.create(job)
            spent_state["credits"] = round(spent_state["credits"] + job_cost, 6)

        started = time.monotonic()
        reply = higgsfield.wait(job_id, deadline=started + JOB_TIMEOUT_SECONDS)
        url = higgsfield.result_url(reply)
        raw_bytes = higgsfield.download(url)

        # Verify image decodes cleanly
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            mode = im.mode

        dest = originals_dir / f"{direction}.png"
        dest.write_bytes(raw_bytes)

        entry = {
            "timestamp": _now_iso(),
            "unit": unit_name,
            "direction": direction,
            "wave": wave_num,
            "model": model,
            "job_id": job_id,
            "credits": job_cost,
            "status": "completed",
            "result_url": url,
            "output_path": str(dest),
            "size": [w, h],
            "mode": mode,
            "anchor_used": str(anchor_path) if (include_anchor and direction != anchor_dir) else None,
            "prompt_preview": prompt[:240],
        }
        with log_lock:
            log_entries.append(entry)
            _save_log(log_path, log_entries)
        return entry

    # Wave 1: Anchor direction first
    for d in plan["wave1"]:
        execute_one(d, 1, include_anchor=False)

    # Wave 2: Remaining unique directions concurrently up to max_concurrency
    wave2_dirs = list(plan["wave2"])
    if wave2_dirs:
        workers = max(1, min(int(max_concurrency), len(wave2_dirs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(execute_one, d, 2, include_anchor=anchor_path.is_file()): d
                for d in wave2_dirs
            }
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    # Symmetric horizontal mirroring (SW <- SE, W <- E, NW <- NE)
    for dst_dir, src_dir in plan["mirrored"].items():
        src_path = originals_dir / f"{src_dir}.png"
        if not src_path.is_file():
            raise SystemExit(f"{PROG}: cannot mirror {dst_dir} <- {src_dir}: missing {src_path}")
        dst_path = originals_dir / f"{dst_dir}.png"
        with Image.open(src_path) as im:
            mirrored_img = im.convert("RGBA").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mirrored_img.save(dst_path, format="PNG", optimize=True)
            w, h = mirrored_img.size
        entry = {
            "timestamp": _now_iso(),
            "unit": unit_name,
            "direction": dst_dir,
            "wave": 3,
            "model": "mirror",
            "job_id": None,
            "credits": 0.0,
            "status": "mirrored",
            "mirrored_from": src_dir,
            "output_path": str(dst_path),
            "size": [w, h],
            "mode": "RGBA",
        }
        with log_lock:
            log_entries.append(entry)
            _save_log(log_path, log_entries)

    return log_entries


# ---------------------------------------------------------------------------
# Stage 2: Torso-Raycast Pivot Registration & Atlas
# ---------------------------------------------------------------------------

def measure_raw_sprite(img: Image.Image) -> dict[str, Any]:
    """Measure alpha silhouette bounds, foot support center, torso-to-head raycast, halo & clipping."""
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]
    h_img, w_img = alpha.shape

    solid_mask = alpha >= ALPHA_SOLID_THRESH
    ys, xs = np.where(solid_mask)
    if ys.size == 0:
        raise ValueError("Sprite has no visible pixels above alpha threshold.")

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    vis_h = y1 - y0 + 1
    vis_w = x1 - x0 + 1

    # Robust foot-sole row: lowest row whose solid pixel width >= 12% of visible width.
    row_widths = solid_mask.sum(axis=1)
    min_sole_w = max(4, int(round(0.12 * vis_w)))
    foot_rows = np.where(row_widths >= min_sole_w)[0]
    y_sole = int(foot_rows[-1]) if foot_rows.size > 0 else y1
    body_h = max(1, y_sole - y0 + 1)

    # Vertical foot support center: alpha-weighted centroid of bottom 15% above y_sole
    band15_y0 = max(y0, int(round(y_sole - FOOT_BAND_RATIO * body_h)))
    band15_alpha = alpha[band15_y0 : y_sole + 1, :].astype(np.float64)
    band15_weights = np.where(band15_alpha >= ALPHA_SOLID_THRESH, band15_alpha, 0.0)
    w15_sum = float(band15_weights.sum())
    if w15_sum > 0:
        by15, _ = np.indices(band15_weights.shape)
        foot_y = float(band15_y0 + (by15 * band15_weights).sum() / w15_sum)
    else:
        foot_y = float(y_sole)

    # Horizontal stance center: blend lower-26% foot support with overall silhouette mass center
    band26_y0 = max(y0, int(round(y_sole - 0.26 * body_h)))
    band26_alpha = alpha[band26_y0 : y_sole + 1, :].astype(np.float64)
    band26_weights = np.where(band26_alpha >= ALPHA_SOLID_THRESH, band26_alpha, 0.0)
    w26_sum = float(band26_weights.sum())
    if w26_sum > 0:
        _, bx26 = np.indices(band26_weights.shape)
        x_b26 = float((bx26 * band26_weights).sum() / w26_sum)
    else:
        x_b26 = 0.5 * (x0 + x1)
    x_all = float(xs.mean())
    foot_x = 0.40 * x_b26 + 0.60 * x_all

    # Torso-to-head vertical raycast: walk UP from mid-torso along columns near the stance axis
    # until hitting transparent air. Locks true helmet/head-top while ignoring overhead weapons
    # or raised side weapons outside the central torso column band.
    cx_i = int(round(foot_x))
    ray_rad = max(4, min(int(round(0.10 * body_h)), max(4, int(round(0.22 * vis_w)))))
    col_start = max(0, cx_i - ray_rad)
    col_end = min(w_img, cx_i + ray_rad + 1)

    y_start = int(round(y_sole - 0.42 * body_h))
    y_start = max(y0, min(y_sole, y_start))
    # If an extreme overhead weapon pulled y_start into empty air above the head, walk down to torso
    min_hits = min(3, max(1, col_end - col_start))
    y_floor = max(y0, int(round(y_sole - 0.15 * body_h)))
    while y_start < y_floor and int(solid_mask[y_start, col_start:col_end].sum()) < min_hits:
        y_start += max(1, body_h // 40)

    ray_tops: list[int] = []
    for xx in range(col_start, col_end):
        if not solid_mask[y_start, xx]:
            continue
        yy = y_start
        while yy > y0 and solid_mask[yy - 1, xx]:
            yy -= 1
        ray_tops.append(yy)
    head_top_y = float(np.percentile(ray_tops, 15)) if ray_tops else float(y0)
    stance_span_uv = max(1e-5, (foot_y - head_top_y) / h_img)

    # Alpha halo metrics
    vis_nonzero = int((alpha >= 8).sum())
    semi_pixels = int(((alpha >= 8) & (alpha <= 230)).sum())
    faint_pixels = int(((alpha >= 1) & (alpha <= 60)).sum())
    alpha_halo_pct = round(100.0 * semi_pixels / max(1, vis_nonzero), 3)
    faint_bg_pct = round(100.0 * faint_pixels / float(h_img * w_img), 4)

    raw_clipping = bool(
        (alpha[0, :] >= ALPHA_SOLID_THRESH).any()
        or (alpha[h_img - 1, :] >= ALPHA_SOLID_THRESH).any()
        or (alpha[:, 0] >= ALPHA_SOLID_THRESH).any()
        or (alpha[:, w_img - 1] >= ALPHA_SOLID_THRESH).any()
    )

    return {
        "img_w": w_img,
        "img_h": h_img,
        "bbox": [x0, y0, x1, y1],
        "vis_w": vis_w,
        "vis_h": vis_h,
        "foot_x": foot_x,
        "foot_y": foot_y,
        "foot_u": foot_x / w_img,
        "foot_v": foot_y / h_img,
        "y0_uv": y0 / h_img,
        "y1_uv": y1 / h_img,
        "vis_h_uv": vis_h / h_img,
        "vis_w_uv": vis_w / h_img,
        "foot_to_top_uv": (foot_y - y0) / h_img,
        "head_top_y": head_top_y,
        "stance_span_uv": stance_span_uv,
        "alpha_halo_pct": alpha_halo_pct,
        "faint_bg_pct": faint_bg_pct,
        "faint_alpha_px": faint_pixels,
        "raw_clipping": raw_clipping,
    }


def align_sprite_to_canvas(
    img: Image.Image,
    meas: dict[str, Any],
    scale_uv: float,
    pivot_u: float,
    pivot_v: float,
    out_size: int,
) -> tuple[Image.Image, dict[str, Any]]:
    """Premultiplied-alpha LANCZOS scale by `scale_uv` and lock foot support to (pivot_u, pivot_v)."""
    rgba = img.convert("RGBA")
    src_w, src_h = rgba.size

    px_scale = scale_uv * out_size / float(src_h)
    new_w = max(1, int(round(src_w * px_scale)))
    new_h = max(1, int(round(src_h * px_scale)))

    # Premultiplied-alpha resize prevents edge fringing; clean matting dust (alpha <= 4 -> 0)
    arr = np.array(rgba, dtype=np.float32)
    arr[arr[:, :, 3] <= 4.0] = 0.0
    a = arr[:, :, 3:4] / 255.0
    premul = np.concatenate([arr[:, :, :3] * a, arr[:, :, 3:4]], axis=2)
    premul_img = Image.fromarray(np.clip(np.round(premul), 0, 255).astype(np.uint8), mode="RGBA")
    resized_premul = premul_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    rarr = np.asarray(resized_premul, dtype=np.float32)
    ra = rarr[:, :, 3:4] / 255.0
    rgb_unpremul = np.where(ra > 1e-4, rarr[:, :, :3] / np.maximum(ra, 1e-4), 0.0)
    out_rgba_arr = np.concatenate([np.clip(np.round(rgb_unpremul), 0, 255), rarr[:, :, 3:4]], axis=2).astype(np.uint8)
    out_rgba_arr[out_rgba_arr[:, :, 3] <= 4] = 0
    resized = Image.fromarray(out_rgba_arr, mode="RGBA")

    scaled_foot_x = meas["foot_x"] * (new_w / float(src_w))
    scaled_foot_y = meas["foot_y"] * (new_h / float(src_h))

    target_px = pivot_u * out_size
    target_py = pivot_v * out_size

    paste_x = int(round(target_px - scaled_foot_x))
    paste_y = int(round(target_py - scaled_foot_y))

    canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    canvas.paste(resized, (paste_x, paste_y), resized)

    c_arr = np.asarray(canvas)
    c_alpha = c_arr[:, :, 3]
    cys, cxs = np.where(c_alpha >= ALPHA_SOLID_THRESH)
    if cys.size > 0:
        ay0, ay1 = int(cys.min()), int(cys.max())
        ax0, ax1 = int(cxs.min()), int(cxs.max())
        aligned_h = ay1 - ay0 + 1
        aligned_w = ax1 - ax0 + 1
        aligned_clipping = bool(
            (c_alpha[0, :] >= ALPHA_SOLID_THRESH).any()
            or (c_alpha[out_size - 1, :] >= ALPHA_SOLID_THRESH).any()
            or (c_alpha[:, 0] >= ALPHA_SOLID_THRESH).any()
            or (c_alpha[:, out_size - 1] >= ALPHA_SOLID_THRESH).any()
        )
    else:
        ay0 = ay1 = ax0 = ax1 = 0
        aligned_h = aligned_w = 0
        aligned_clipping = True

    raw_foot_in_out_x = meas["foot_u"] * out_size
    raw_foot_in_out_y = meas["foot_v"] * out_size
    shift_dx = round(target_px - raw_foot_in_out_x, 2)
    shift_dy = round(target_py - raw_foot_in_out_y, 2)
    shift_dist = round(math.hypot(shift_dx, shift_dy), 2)

    return canvas, {
        "aligned_bbox": [ax0, ay0, ax1, ay1],
        "height_px": aligned_h,
        "width_px": aligned_w,
        "foot_shift_dx_px": shift_dx,
        "foot_shift_dy_px": shift_dy,
        "foot_shift_px": shift_dist,
        "aligned_clipping": aligned_clipping,
    }


def _load_aligned_white_models(
    white_dir: Path,
    dirs: Sequence[str],
    pivot_uv: list[float],
    head_uv: list[float],
) -> tuple[dict[str, Image.Image], dict[str, str]]:
    """Align white-model renders to the exact same ground pivot & median vertical span for 1:1 overlay."""
    raw_imgs: dict[str, Image.Image] = {}
    raw_meas: dict[str, dict[str, Any]] = {}
    for did in dirs:
        p = white_dir / f"{did}.png"
        if not p.is_file():
            return {}, {}
        im = Image.open(p).convert("RGBA")
        raw_imgs[did] = im
        raw_meas[did] = measure_raw_sprite(im)

    target_span_uv = pivot_uv[1] - head_uv[1]
    med_span_uv = float(statistics.median(raw_meas[d]["foot_to_top_uv"] for d in dirs))
    shared_scale_uv = target_span_uv / max(1e-5, med_span_uv)

    aligned_512: dict[str, Image.Image] = {}
    uris_256: dict[str, str] = {}
    for did in dirs:
        im512, _ = align_sprite_to_canvas(raw_imgs[did], raw_meas[did], shared_scale_uv, pivot_uv[0], pivot_uv[1], 512)
        im256, _ = align_sprite_to_canvas(raw_imgs[did], raw_meas[did], shared_scale_uv, pivot_uv[0], pivot_uv[1], 256)
        aligned_512[did] = im512
        uris_256[did] = png_to_data_uri(im256)
    return aligned_512, uris_256


# ---------------------------------------------------------------------------
# Stage 3: Visual Proofs & Offline Review.html
# ---------------------------------------------------------------------------

INDIGO_DARK = (27, 22, 64, 255)
PANEL_LINE = (68, 76, 120, 255)
CYAN_GUIDE = (0, 225, 255, 230)
MAGENTA_GUIDE = (255, 79, 160, 220)
PAPER_WHITE = (246, 241, 231, 255)
MUTED_TEXT = (176, 182, 214, 255)


def _draw_guides(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    size: int,
    pivot_uv: Sequence[float],
    head_uv: Sequence[float],
) -> None:
    px = x0 + int(round(pivot_uv[0] * size))
    py = y0 + int(round(pivot_uv[1] * size))
    hy = y0 + int(round(head_uv[1] * size))

    draw.line([(px, y0 + 8), (px, y0 + size - 8)], fill=(255, 255, 255, 28), width=1)
    dash = 10
    for sx in range(x0 + 8, x0 + size - 8, dash * 2):
        draw.line([(sx, hy), (min(sx + dash, x0 + size - 8), hy)], fill=MAGENTA_GUIDE, width=2)
    draw.line([(x0 + 8, py), (x0 + size - 8, py)], fill=(0, 225, 255, 110), width=1)
    arm = max(12, size // 28)
    draw.line([(px - arm, py), (px + arm, py)], fill=CYAN_GUIDE, width=2)
    draw.line([(px, py - arm), (px, py + arm)], fill=CYAN_GUIDE, width=2)
    draw.ellipse([(px - 4, py - 4), (px + 4, py + 4)], outline=CYAN_GUIDE, width=2)


def build_turnaround_hd(
    unit_name: str,
    dirs: Sequence[str],
    aligned_512: dict[str, Image.Image],
    manifest: dict[str, Any],
    pivot_uv: Sequence[float],
    head_uv: Sequence[float],
    bg_rgba: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    cell = 512
    cols = min(4, max(1, len(dirs)))
    rows = max(1, math.ceil(len(dirs) / cols))
    header_h = 72
    gap = 2
    w = cols * cell + (cols - 1) * gap
    h = header_h + rows * cell + (rows - 1) * gap

    sheet = Image.new("RGBA", (w, h), INDIGO_DARK)
    draw = ImageDraw.Draw(sheet, "RGBA")

    f_title = load_font(26, bold=True)
    f_sub = load_font(15, bold=False)
    f_badge = load_font(17, bold=True)
    f_meta = load_font(13, bold=False)

    pitch_deg = float(manifest.get("pitch_deg", DEFAULT_PITCH_DEG))
    draw.rectangle([(0, 0), (w, header_h)], fill=INDIGO_DARK)
    draw.rectangle([(0, 0), (8, header_h)], fill=(0, 225, 255, 255))
    draw.text((22, 12), f"{unit_name} · {pitch_deg:g}° 8-Direction Turnaround (HD 512)", font=f_title, fill=PAPER_WHITE)
    draw.text(
        (22, 46),
        f"Pivot UV ({pivot_uv[0]:.2f}, {pivot_uv[1]:.2f}) [Cyan]  |  Head-Top UV {head_uv[1]:.2f} [Magenta]  |  "
        f"Median H={manifest['median_aligned_height_px']}px  |  Head Var={manifest['head_top_variance_px']:.1f}px",
        font=f_sub,
        fill=MUTED_TEXT,
    )

    for idx, did in enumerate(dirs):
        d = DIR_INFO[did]
        c = idx % cols
        r = idx // cols
        cx = c * (cell + gap)
        cy = header_h + r * (cell + gap)

        draw.rectangle([(cx, cy), (cx + cell - 1, cy + cell - 1)], fill=bg_rgba)
        for gx in (128, 256, 384):
            draw.line([(cx + gx, cy), (cx + gx, cy + cell)], fill=(255, 255, 255, 10), width=1)
        for gy in (128, 256, 384):
            draw.line([(cx, cy + gy), (cx + cell, cy + gy)], fill=(255, 255, 255, 10), width=1)

        _draw_guides(draw, cx, cy, cell, pivot_uv, head_uv)
        sheet.alpha_composite(aligned_512[did], (cx, cy))

        pill_txt = f"{idx + 1} · {did} {d['arrow']} {d['label']} ({d['yaw']}°)"
        pill_w = int(draw.textlength(pill_txt, font=f_badge)) + 24
        draw.rounded_rectangle([(cx + 12, cy + 12), (cx + 12 + pill_w, cy + 42)], radius=6, fill=(27, 22, 64, 225), outline=PANEL_LINE, width=1)
        draw.text((cx + 24, cy + 17), pill_txt, font=f_badge, fill=PAPER_WHITE)

        m = manifest["directions"][did]
        clip_flag = " [CLIP]" if m["has_clipping"] else ""
        halo_flag = " [HALO]" if m["alpha_halo_pct"] > 5.0 else ""
        m_txt = f"H:{m['height_px']} W:{m['width_px']} Shift:{m['foot_shift_px']:.1f}px Halo:{m['alpha_halo_pct']:.1f}%{clip_flag}{halo_flag}"
        tw = int(draw.textlength(m_txt, font=f_meta)) + 16
        tag_fill = (160, 32, 64, 230) if (m["has_clipping"] or m["alpha_halo_pct"] > 5.0) else (27, 22, 64, 205)
        draw.rounded_rectangle([(cx + cell - tw - 10, cy + cell - 30), (cx + cell - 10, cy + cell - 10)], radius=4, fill=tag_fill)
        draw.text((cx + cell - tw - 2, cy + cell - 27), m_txt, font=f_meta, fill=PAPER_WHITE)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path, format="PNG", optimize=True)


def _tint_image(img: Image.Image, tint_rgb: tuple[int, int, int], alpha_scale: float) -> Image.Image:
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32)
    lum = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    out = np.zeros_like(arr)
    for ch in range(3):
        out[:, :, ch] = np.clip(lum * tint_rgb[ch] * 1.15 + 18.0, 0, 255)
    out[:, :, 3] = np.clip(arr[:, :, 3] * alpha_scale, 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGBA")


def build_white_overlay(
    unit_name: str,
    dirs: Sequence[str],
    aligned_512: dict[str, Image.Image],
    white_imgs: dict[str, Image.Image],
    pivot_uv: Sequence[float],
    head_uv: Sequence[float],
    bg_rgba: tuple[int, int, int, int],
    pitch_deg: float,
    out_path: Path,
) -> None:
    sub = 300
    panel_w = sub * 2 + 2
    panel_h = sub + 38
    cols = min(4, max(1, len(dirs)))
    rows = max(1, math.ceil(len(dirs) / cols))
    gap = 6
    header_h = 66

    w = cols * panel_w + (cols + 1) * gap
    h = header_h + rows * panel_h + (rows + 1) * gap

    sheet = Image.new("RGBA", (w, h), INDIGO_DARK)
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_title = load_font(24, bold=True)
    f_sub = load_font(14, bold=False)
    f_lbl = load_font(15, bold=True)
    f_small = load_font(12, bold=False)

    draw.rectangle([(0, 0), (8, header_h)], fill=(0, 225, 255, 255))
    draw.text((22, 10), f"{unit_name} · {pitch_deg:g}° White-Model Comparison & Ghost Overlay", font=f_title, fill=PAPER_WHITE)
    draw.text(
        (22, 40),
        "Left: 3D Clay Reference  |  Right: Tinted Clay Ghost (50%) + Aligned Unit (88%) for Pitch, Yaw & Pivot Audit",
        font=f_sub,
        fill=MUTED_TEXT,
    )

    for idx, did in enumerate(dirs):
        d = DIR_INFO[did]
        c = idx % cols
        r = idx // cols
        px0 = gap + c * (panel_w + gap)
        py0 = header_h + gap + r * (panel_h + gap)

        draw.rectangle([(px0, py0), (px0 + panel_w - 1, py0 + 36)], fill=(35, 31, 78, 255))
        draw.text((px0 + 10, py0 + 9), f"{idx + 1} · {did} {d['arrow']} {d['label']} ({d['yaw']}°)", font=f_lbl, fill=PAPER_WHITE)
        draw.text((px0 + sub - 62, py0 + 11), "Clay Ref", font=f_small, fill=MUTED_TEXT)
        draw.text((px0 + sub + 2 + sub - 92, py0 + 11), "Ghost Overlay", font=f_small, fill=CYAN_GUIDE)

        lx, ly = px0, py0 + 38
        draw.rectangle([(lx, ly), (lx + sub - 1, ly + sub - 1)], fill=bg_rgba)
        _draw_guides(draw, lx, ly, sub, pivot_uv, head_uv)
        wm_s = white_imgs[did].resize((sub, sub), Image.Resampling.LANCZOS)
        sheet.alpha_composite(wm_s, (lx, ly))

        rx, ry = px0 + sub + 2, py0 + 38
        draw.rectangle([(rx, ry), (rx + sub - 1, ry + sub - 1)], fill=bg_rgba)
        _draw_guides(draw, rx, ry, sub, pivot_uv, head_uv)
        wm_ghost = _tint_image(wm_s, (110, 215, 255), 0.50)
        sheet.alpha_composite(wm_ghost, (rx, ry))

        unit_s = aligned_512[did].resize((sub, sub), Image.Resampling.LANCZOS)
        u_arr = np.array(unit_s, dtype=np.float32)
        u_arr[:, :, 3] *= 0.88
        unit_ghost = Image.fromarray(u_arr.astype(np.uint8), mode="RGBA")
        sheet.alpha_composite(unit_ghost, (rx, ry))

        draw.rectangle([(px0, py0), (px0 + panel_w - 1, py0 + panel_h - 1)], outline=PANEL_LINE, width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path, format="PNG", optimize=True)


def build_review_html(
    *,
    unit_name: str,
    dirs: Sequence[str],
    sprite_uris: dict[str, str],
    white_uris: dict[str, str],
    manifest: dict[str, Any],
    pivot_uv: Sequence[float],
    head_uv: Sequence[float],
    bg_hex: str,
    out_path: Path,
) -> None:
    """Write a completely self-contained offline Review.html (zero external URLs, base64 embedded PNGs)."""
    dir_entries = [DIR_INFO[d] for d in dirs]
    payload = {
        "unit_name": unit_name,
        "pitch_deg": float(manifest.get("pitch_deg", DEFAULT_PITCH_DEG)),
        "directions": dir_entries,
        "pivot_uv": [float(pivot_uv[0]), float(pivot_uv[1])],
        "head_uv": [float(head_uv[0]), float(head_uv[1])],
        "bg_hex": bg_hex if bg_hex.startswith("#") else f"#{bg_hex}",
        "sprites": sprite_uris,
        "white_uris": white_uris,
        "has_white": bool(white_uris),
        "manifest": manifest,
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>__UNIT_TITLE__ · 8-Direction Turnaround Review</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #121026;
    --panel: #1b1738;
    --panel-alt: #231f47;
    --stage-bg: __BG_HEX__;
    --ink: #f6f1e7;
    --muted: #a6acd0;
    --rule: #383e68;
    --cyan: #00e1ff;
    --yellow: #ffd60a;
    --magenta: #ff4fa0;
    --danger: #ff5d73;
    --ok: #38e59d;
    font-family: system-ui, -apple-system, "PingFang SC", "Helvetica Neue", sans-serif;
    color: var(--ink);
    background: var(--bg);
  }
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; }
  main { width: min(100%, 1460px); margin-inline: auto; padding: 18px clamp(14px, 2vw, 28px) 32px; }
  h1, h2, h3, p { margin: 0; }
  button, input { color: inherit; font: inherit; }
  button {
    min-height: 32px;
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 5px 11px;
    background: var(--panel-alt);
    cursor: pointer;
  }
  button:hover:not(:disabled) { border-color: var(--cyan); }
  button:disabled { opacity: .4; cursor: not-allowed; }
  button[aria-pressed="true"] { border-color: var(--cyan); background: rgba(0, 225, 255, .16); color: #fff; }
  .masthead {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px 18px; padding-bottom: 12px; border-bottom: 1px solid var(--rule);
  }
  .heading { border-inline-start: 4px solid var(--cyan); padding-inline-start: 14px; }
  h1 { font-size: clamp(19px, 2.2vw, 26px); font-weight: 750; }
  .heading p { margin-top: 4px; font-size: 13px; color: var(--muted); }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 18px; padding-block: 12px; }
  .ctrl { display: flex; align-items: center; gap: 8px; font-size: 13px; }
  .ctrl-label { color: var(--muted); font-size: 12px; font-weight: 600; white-space: nowrap; }
  .segments { display: inline-flex; gap: 3px; padding: 3px; border: 1px solid var(--rule); border-radius: 8px; background: #161330; }
  .segments button { min-height: 28px; border-color: transparent; background: transparent; padding: 3px 10px; font-size: 12px; }
  .segments button[aria-pressed="true"] { background: #2d3560; border-color: var(--cyan); }
  input[type="range"] { width: 120px; accent-color: var(--cyan); }
  .pct-out { min-width: 36px; font-variant-numeric: tabular-nums; font-size: 12px; color: var(--cyan); }
  .workspace { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 14px; align-items: start; }
  .card { border: 1px solid var(--rule); border-radius: 10px; background: var(--panel); overflow: hidden; }
  .card-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 10px 14px; border-bottom: 1px solid var(--rule); background: #171432; font-size: 13px;
  }
  .stage-wrap { display: grid; place-items: center; min-height: 540px; padding: 14px; background: var(--stage-bg); }
  .stage-wrap[data-bg="checker"] { background: repeating-conic-gradient(#262b48 0 25%, #32385c 0 50%) 0 0 / 24px 24px; }
  .stage-wrap[data-bg="dark"] { background: #141226; }
  canvas#stage { display: block; max-width: 100%; border-radius: 6px; }
  .side-card { padding: 14px; display: flex; flex-direction: column; gap: 14px; }
  .dir-title { display: flex; align-items: baseline; justify-content: space-between; }
  .dir-title h2 { font-size: 19px; }
  .dir-code { font-size: 13px; color: var(--cyan); font-weight: 700; }
  .compass { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
  .compass-center { display: grid; place-items: center; border: 1px dashed var(--rule); border-radius: 6px; font-size: 11px; color: var(--muted); }
  .compass button { position: relative; display: grid; place-items: center; gap: 2px; min-height: 50px; padding: 4px 2px; font-size: 12px; }
  .compass kbd { position: absolute; top: 3px; right: 5px; font: 10px/1 ui-monospace, monospace; color: var(--muted); }
  .stepper { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .metrics-grid { border-top: 1px solid var(--rule); padding-top: 12px; display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .metric-box { padding: 7px 9px; border-radius: 6px; background: #161330; border: 1px solid rgba(56, 62, 104, .7); }
  .metric-box .k { color: var(--muted); font-size: 11px; display: block; }
  .metric-box .v { font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; display: block; }
  .v.warn { color: var(--danger); }
  .v.ok { color: var(--ok); }
  .strip-card, .table-card { margin-top: 14px; }
  .strip-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 1px; background: var(--rule); }
  .strip-tile { display: flex; flex-direction: column; align-items: center; padding: 6px 4px 8px; border: 0; border-radius: 0; background: var(--stage-bg); }
  .strip-tile[aria-current="true"] { box-shadow: inset 0 0 0 2px var(--cyan); background: #303966; }
  .strip-tile img { width: 100%; max-width: 140px; aspect-ratio: 1; object-fit: contain; display: block; }
  .strip-cap { margin-top: 4px; font-size: 12px; font-weight: 650; }
  .strip-sub { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--rule); text-align: left; }
  th { background: #171432; color: var(--muted); font-weight: 650; }
  tr.active-row { background: rgba(0, 225, 255, .10); }
  .hint { font-size: 12px; color: var(--muted); line-height: 1.5; }
  @media (max-width: 1000px) { .workspace { grid-template-columns: minmax(0, 1fr); } }
</style>
</head>
<body>
<main>
  <header class="masthead">
    <div class="heading">
      <h1 id="title">Turnaround Review</h1>
      <p id="subtitle"></p>
    </div>
    <div class="ctrl">
      <button type="button" id="play-toggle" aria-pressed="false">Play 360°</button>
      <div class="segments" role="group" id="speed-switch">
        <button type="button" data-ms="650" aria-pressed="true">Slow</button>
        <button type="button" data-ms="320" aria-pressed="false">Normal</button>
        <button type="button" data-ms="160" aria-pressed="false">Fast</button>
      </div>
    </div>
  </header>

  <div class="toolbar">
    <div class="ctrl">
      <span class="ctrl-label">White-Model Overlay</span>
      <input type="range" id="overlay-slider" min="0" max="100" step="5" value="0">
      <output id="overlay-pct" class="pct-out">0%</output>
    </div>
    <div class="ctrl">
      <button type="button" id="toggle-guides" aria-pressed="true">Pivot &amp; Head-Top Guides</button>
    </div>
    <div class="ctrl">
      <span class="ctrl-label">Background</span>
      <div class="segments" role="group" id="bg-switch">
        <button type="button" data-value="custom" aria-pressed="true">Theme</button>
        <button type="button" data-value="checker" aria-pressed="false">Checker</button>
        <button type="button" data-value="dark" aria-pressed="false">Dark</button>
      </div>
    </div>
  </div>

  <section class="workspace">
    <div class="card">
      <div class="card-head">
        <span id="stage-caption">HD 512×512</span>
        <span id="stage-meta" style="color: var(--muted);"></span>
      </div>
      <div class="stage-wrap" id="stage-wrap" data-bg="custom">
        <canvas id="stage" width="512" height="512"></canvas>
      </div>
    </div>

    <aside class="card side-card">
      <div class="dir-title">
        <h2 id="dir-label">Front</h2>
        <span class="dir-code" id="dir-code">S ↓ 0°</span>
      </div>
      <div class="compass" id="compass"></div>
      <div class="stepper">
        <button type="button" id="prev-btn">← Prev</button>
        <button type="button" id="next-btn">Next →</button>
      </div>
      <div class="metrics-grid" id="metrics"></div>
      <p class="hint">Keys: <code>← / →</code> step direction, <code>1–8</code> jump directly, <code>Space</code> play/pause turntable.</p>
    </aside>
  </section>

  <section class="card strip-card">
    <div class="card-head">
      <strong>All Directions</strong>
      <span id="strip-summary" style="color: var(--muted);"></span>
    </div>
    <div class="strip-grid" id="strip-grid"></div>
  </section>

  <section class="card table-card">
    <div class="card-head">
      <strong>Per-Direction Registration Metrics</strong>
      <span id="table-summary" style="color: var(--muted);"></span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Dir</th>
          <th>Yaw</th>
          <th>Height (512)</th>
          <th>Width (512)</th>
          <th>Head-Top Y</th>
          <th>Foot Shift</th>
          <th>Alpha Halo</th>
          <th>Clipped</th>
        </tr>
      </thead>
      <tbody id="metrics-tbody"></tbody>
    </table>
  </section>
</main>

<script id="review-data" type="application/json">__REVIEW_DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("review-data").textContent);
const byId = id => document.getElementById(id);

const state = {
  dir: DATA.directions[0].id,
  playing: false,
  speedMs: 650,
  overlay: 0,
  guides: true,
  timer: null,
};

const imgCache = new Map();
function getImg(uri) {
  if (!uri) return null;
  if (!imgCache.has(uri)) {
    const im = new Image();
    im.src = uri;
    imgCache.set(uri, im);
  }
  return imgCache.get(uri);
}

byId("title").textContent = `${DATA.unit_name} · ${DATA.pitch_deg}° Turnaround Review`;
byId("subtitle").textContent = `Pivot UV (${DATA.pivot_uv[0].toFixed(2)}, ${DATA.pivot_uv[1].toFixed(2)}) · Head-Top UV ${DATA.head_uv[1].toFixed(2)} · Offline Self-Contained Inspector`;
if (!DATA.has_white) {
  byId("overlay-slider").disabled = true;
}

function buildCompass() {
  const slots = ["NW", "N", "NE", "W", null, "E", "SW", "S", "SE"];
  const wrap = byId("compass");
  wrap.innerHTML = "";
  for (const id of slots) {
    if (!id) {
      const mid = document.createElement("div");
      mid.className = "compass-center";
      mid.textContent = `${DATA.pitch_deg}°`;
      wrap.append(mid);
      continue;
    }
    const idx = DATA.directions.findIndex(d => d.id === id);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.dir = id;
    if (idx === -1) {
      btn.disabled = true;
      btn.textContent = id;
    } else {
      const d = DATA.directions[idx];
      btn.innerHTML = `<kbd>${idx + 1}</kbd><span>${d.arrow}</span><span>${d.id}</span>`;
      btn.addEventListener("click", () => selectDir(id));
    }
    wrap.append(btn);
  }
}

function buildStripAndTable() {
  const grid = byId("strip-grid");
  const tbody = byId("metrics-tbody");
  grid.innerHTML = "";
  tbody.innerHTML = "";
  for (const [idx, d] of DATA.directions.entries()) {
    const m = DATA.manifest.directions[d.id];
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = "strip-tile";
    tile.dataset.dir = d.id;
    const im = document.createElement("img");
    im.src = DATA.sprites[d.id];
    im.alt = `${DATA.unit_name} ${d.id}`;
    const cap = document.createElement("span");
    cap.className = "strip-cap";
    cap.textContent = `${idx + 1} · ${d.id} ${d.arrow}`;
    const sub = document.createElement("span");
    sub.className = "strip-sub";
    sub.textContent = `H:${m.height_px} W:${m.width_px}`;
    tile.append(im, cap, sub);
    tile.addEventListener("click", () => selectDir(d.id));
    grid.append(tile);

    const tr = document.createElement("tr");
    tr.dataset.dir = d.id;
    tr.innerHTML = `
      <td><strong>${d.id} ${d.arrow}</strong></td>
      <td>${d.yaw}°</td>
      <td>${m.height_px} px</td>
      <td>${m.width_px} px</td>
      <td>${m.aligned_head_top_px.toFixed(1)} px</td>
      <td>${m.foot_shift_px.toFixed(1)} px</td>
      <td class="${m.alpha_halo_pct > 5.0 ? "warn" : "ok"}">${m.alpha_halo_pct.toFixed(2)}%</td>
      <td class="${m.has_clipping ? "warn" : "ok"}">${m.has_clipping ? "YES" : "No"}</td>
    `;
    tr.addEventListener("click", () => selectDir(d.id));
    tbody.append(tr);
  }
  byId("strip-summary").textContent = `Median H=${DATA.manifest.median_aligned_height_px}px · Shared Scale=${DATA.manifest.shared_scale_uv.toFixed(3)}`;
  byId("table-summary").textContent = `Head-Top Spread=${DATA.manifest.head_top_variance_px.toFixed(1)}px (${DATA.manifest.head_top_variance_pct.toFixed(2)}%) · Max Shift=${DATA.manifest.max_foot_shift_px.toFixed(1)}px`;
}

function drawGuides(ctx, size) {
  const px = DATA.pivot_uv[0] * size;
  const py = DATA.pivot_uv[1] * size;
  const hy = DATA.head_uv[1] * size;
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(px, 6); ctx.lineTo(px, size - 6); ctx.stroke();

  ctx.strokeStyle = "rgba(255,79,160,0.88)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([8, 6]);
  ctx.beginPath(); ctx.moveTo(6, hy); ctx.lineTo(size - 6, hy); ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = "rgba(0,225,255,0.45)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(6, py); ctx.lineTo(size - 6, py); ctx.stroke();

  const arm = Math.max(10, size * 0.035);
  ctx.strokeStyle = "#00e1ff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px - arm, py); ctx.lineTo(px + arm, py);
  ctx.moveTo(px, py - arm); ctx.lineTo(px, py + arm);
  ctx.stroke();
  ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI * 2); ctx.stroke();
  ctx.restore();
}

function renderStage() {
  const canvas = byId("stage");
  const ctx = canvas.getContext("2d");
  const spriteImg = getImg(DATA.sprites[state.dir]);
  const wmImg = DATA.has_white ? getImg(DATA.white_uris[state.dir]) : null;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const size = 512;
  canvas.width = Math.round(size * dpr);
  canvas.height = Math.round(size * dpr);
  canvas.style.width = `${size}px`;
  canvas.style.height = `${size}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const drawNow = () => {
    ctx.clearRect(0, 0, size, size);
    if (state.guides) drawGuides(ctx, size);
    if (wmImg && state.overlay > 0 && wmImg.complete) {
      ctx.save();
      ctx.globalAlpha = state.overlay / 100;
      ctx.drawImage(wmImg, 0, 0, size, size);
      ctx.restore();
    }
    if (spriteImg && spriteImg.complete) {
      ctx.drawImage(spriteImg, 0, 0, size, size);
    }
  };
  for (const im of [spriteImg, wmImg]) {
    if (im && !im.complete) im.addEventListener("load", drawNow, { once: true });
  }
  drawNow();
}

function renderMetrics() {
  const d = DATA.directions.find(x => x.id === state.dir);
  const m = DATA.manifest.directions[state.dir];
  byId("dir-label").textContent = d.label;
  byId("dir-code").textContent = `${d.id} ${d.arrow} ${d.yaw}°`;
  byId("stage-caption").textContent = `${DATA.unit_name} · ${d.id} (${d.yaw}°)`;
  byId("stage-meta").textContent = `H:${m.height_px}px · W:${m.width_px}px · Shift:${m.foot_shift_px.toFixed(1)}px`;

  for (const b of byId("compass").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b.dataset.dir === state.dir));
  }
  for (const t of byId("strip-grid").querySelectorAll(".strip-tile")) {
    t.setAttribute("aria-current", String(t.dataset.dir === state.dir));
  }
  for (const r of byId("metrics-tbody").querySelectorAll("tr")) {
    r.classList.toggle("active-row", r.dataset.dir === state.dir);
  }
  byId("metrics").innerHTML = `
    <div class="metric-box"><span class="k">Height (512)</span><span class="v">${m.height_px} px</span></div>
    <div class="metric-box"><span class="k">Width (512)</span><span class="v">${m.width_px} px</span></div>
    <div class="metric-box"><span class="k">Head-Top Y</span><span class="v">${m.aligned_head_top_px.toFixed(1)} px</span></div>
    <div class="metric-box"><span class="k">Foot Shift</span><span class="v">${m.foot_shift_px.toFixed(1)} px</span></div>
    <div class="metric-box"><span class="k">Alpha Halo</span><span class="v ${m.alpha_halo_pct > 5.0 ? "warn" : "ok"}">${m.alpha_halo_pct.toFixed(2)}%</span></div>
    <div class="metric-box"><span class="k">Clipping</span><span class="v ${m.has_clipping ? "warn" : "ok"}">${m.has_clipping ? "Clipped" : "Clean"}</span></div>
  `;
}

function selectDir(id) {
  state.dir = id;
  renderMetrics();
  renderStage();
}

function stepDir(delta) {
  const i = DATA.directions.findIndex(d => d.id === state.dir);
  selectDir(DATA.directions[(i + delta + DATA.directions.length) % DATA.directions.length].id);
}

function setPlaying(on) {
  state.playing = on;
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
  const btn = byId("play-toggle");
  btn.setAttribute("aria-pressed", String(on));
  btn.textContent = on ? "Pause 360°" : "Play 360°";
  if (on) {
    state.timer = setInterval(() => stepDir(1), state.speedMs);
  }
}

byId("play-toggle").addEventListener("click", () => setPlaying(!state.playing));
byId("speed-switch").addEventListener("click", ev => {
  const btn = ev.target.closest("button");
  if (!btn) return;
  for (const b of byId("speed-switch").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b === btn));
  state.speedMs = Number(btn.dataset.ms);
  if (state.playing) setPlaying(true);
});
byId("bg-switch").addEventListener("click", ev => {
  const btn = ev.target.closest("button");
  if (!btn) return;
  for (const b of byId("bg-switch").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b === btn));
  byId("stage-wrap").dataset.bg = btn.dataset.value;
});
byId("overlay-slider").addEventListener("input", ev => {
  state.overlay = Number(ev.target.value);
  byId("overlay-pct").textContent = `${state.overlay}%`;
  renderStage();
});
byId("toggle-guides").addEventListener("click", ev => {
  state.guides = !state.guides;
  ev.currentTarget.setAttribute("aria-pressed", String(state.guides));
  renderStage();
});
byId("prev-btn").addEventListener("click", () => stepDir(-1));
byId("next-btn").addEventListener("click", () => stepDir(1));
document.addEventListener("keydown", ev => {
  if (ev.altKey || ev.metaKey || ev.ctrlKey) return;
  if (ev.key === "ArrowLeft") { ev.preventDefault(); stepDir(-1); }
  else if (ev.key === "ArrowRight") { ev.preventDefault(); stepDir(1); }
  else if (/^[1-8]$/.test(ev.key)) {
    const idx = Number(ev.key) - 1;
    if (idx < DATA.directions.length) { ev.preventDefault(); selectDir(DATA.directions[idx].id); }
  } else if (ev.code === "Space" && ev.target.tagName !== "BUTTON") {
    ev.preventDefault();
    setPlaying(!state.playing);
  }
});

buildCompass();
buildStripAndTable();
selectDir(state.dir);
</script>
</body>
</html>
"""
    rendered = (
        html.replace("__UNIT_TITLE__", unit_name)
        .replace("__BG_HEX__", payload["bg_hex"])
        .replace("__REVIEW_DATA__", data_json)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")


# ---------------------------------------------------------------------------
# High-Level Orchestrator & CLI
# ---------------------------------------------------------------------------

def run_grid_turnaround(
    *,
    out_dir: Path,
    refs: Sequence[Path] = (),
    white_dir: Path | None = None,
    meta: Path | None = None,
    unit_name: str = "unit",
    dirs: Sequence[str] = DIR_IDS,
    anchor_dir: str = "SE",
    symmetry: str = "asymmetric",
    no_mirror: bool = False,
    subject_prompt: str = "",
    prompt_file: Path | None = None,
    pitch_note: str | None = None,
    model: str = "nano_banana_3",
    resolution: str = "2k",
    thinking_level: str = "high",
    aspect_ratio: str = "1:1",
    max_concurrency: int = 3,
    budget_cap: float = 12.0,
    dry_run: bool = False,
    from_originals: Path | None = None,
    align_sizes: Sequence[int] = (512, 256),
    bg_hex: str = "#2A2F4F",
) -> dict[str, Any]:
    """Execute 8-direction static turnaround generation (or `--from-originals` registration) + review build."""
    if symmetry not in ("asymmetric", "symmetric"):
        raise SystemExit(f"{PROG}: --symmetry must be 'asymmetric' or 'symmetric' (got {symmetry!r})")
    dir_list = [d.upper() for d in dirs]
    for d in dir_list:
        if d not in DIR_INFO:
            raise SystemExit(f"{PROG}: invalid direction {d!r}")
    anchor_u = anchor_dir.upper()
    if anchor_u not in DIR_INFO:
        raise SystemExit(f"{PROG}: invalid --anchor-dir {anchor_dir!r}")

    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    bg_rgba = parse_hex_color(bg_hex)
    pivot_uv, head_uv, pitch_deg, discovered_meta = discover_meta(meta, white_dir)
    eff_pitch_note = (pitch_note or "").strip() or f"{pitch_deg:g}-degree high-angle top-down"
    eff_subject, override_prompts = _load_prompt_inputs(subject_prompt, prompt_file)

    ref_paths = [Path(p).expanduser() for p in refs]
    if from_originals is None and not dry_run:
        if not ref_paths:
            raise SystemExit(f"{PROG}: at least one --ref image is required unless --from-originals is passed")
        for rp in ref_paths:
            if not rp.is_file():
                raise SystemExit(f"{PROG}: --ref file not found: {rp}")

    originals_dir = Path(from_originals).expanduser() if from_originals is not None else (out_root / "Originals")

    # Dry-run: emit wave plan, prompt previews, and estimated cost without calling Higgsfield
    if dry_run:
        plan = plan_generation_waves(
            dir_list,
            anchor_dir=anchor_u,
            symmetry=symmetry,
            no_mirror=no_mirror,
            originals_dir=originals_dir,
        )
        est_unit = DEFAULT_ESTIMATED_CREDITS.get(model, 0.75)
        n_api = len(plan["wave1"]) + len(plan["wave2"])
        est_total = round(est_unit * n_api, 4)
        prompts_preview: dict[str, str] = {}
        for d in plan["unique_dirs"]:
            wm_exists = white_dir is not None and (Path(white_dir).expanduser() / f"{d}.png").is_file()
            prompts_preview[d] = build_direction_prompt(
                d,
                unit_name=unit_name,
                subject_prompt=eff_subject,
                pitch_note=eff_pitch_note,
                ref_count=max(1, len(ref_paths)),
                has_white_ref=wm_exists,
                has_anchor_ref=(d != plan["anchor_dir"]),
                anchor_dir=plan["anchor_dir"],
                symmetry=symmetry,
                override_prompts=override_prompts,
            )
        dry_report = {
            "dry_run": True,
            "unit_name": unit_name,
            "model": model,
            "resolution": resolution,
            "thinking_level": thinking_level,
            "aspect_ratio": aspect_ratio,
            "symmetry": symmetry,
            "pitch_deg": pitch_deg,
            "pitch_note": eff_pitch_note,
            "meta_source": str(discovered_meta) if discovered_meta else None,
            "ground_pivot_uv": pivot_uv,
            "head_top_uv": head_uv,
            "waves": plan,
            "api_calls": n_api,
            "estimated_unit_credits": est_unit,
            "estimated_total_credits": est_total,
            "budget_cap": budget_cap,
            "within_budget": est_total <= budget_cap + 1e-6,
            "prompts": prompts_preview,
        }
        plan_path = out_root / "dry_run_plan.json"
        plan_path.write_text(json.dumps(dry_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        dry_report["plan_file"] = str(plan_path)
        return dry_report

    # Stage 1: Generate Originals via Higgsfield if not using --from-originals
    if from_originals is None:
        plan = plan_generation_waves(
            dir_list,
            anchor_dir=anchor_u,
            symmetry=symmetry,
            no_mirror=no_mirror,
            originals_dir=originals_dir,
        )
        _run_generation_waves(
            plan,
            out_dir=out_root,
            originals_dir=originals_dir,
            refs=ref_paths,
            white_dir=Path(white_dir).expanduser() if white_dir is not None else None,
            unit_name=unit_name,
            subject_prompt=eff_subject,
            override_prompts=override_prompts,
            pitch_note=eff_pitch_note,
            symmetry=symmetry,
            model=model,
            resolution=resolution,
            thinking_level=thinking_level,
            aspect_ratio=aspect_ratio,
            max_concurrency=max_concurrency,
            budget_cap=budget_cap,
        )

    # Verify all requested Originals exist
    missing = [d for d in dir_list if not (originals_dir / f"{d}.png").is_file()]
    if missing:
        raise SystemExit(f"{PROG}: missing original PNGs in {originals_dir}: {', '.join(missing)}")

    # Stage 2: Torso-Raycast Pivot Registration & Atlas
    raw_imgs: dict[str, Image.Image] = {}
    raw_meas: dict[str, dict[str, Any]] = {}
    for did in dir_list:
        im = Image.open(originals_dir / f"{did}.png").convert("RGBA")
        raw_imgs[did] = im
        raw_meas[did] = measure_raw_sprite(im)

    target_span_uv = max(1e-4, pivot_uv[1] - head_uv[1])
    stance_spans = [raw_meas[d]["stance_span_uv"] for d in dir_list]
    med_span_uv = float(statistics.median(stance_spans))
    shared_scale_uv = target_span_uv / max(1e-5, med_span_uv)

    per_dir_scale_uv: dict[str, float] = {
        did: target_span_uv / max(1e-5, raw_meas[did]["stance_span_uv"]) for did in dir_list
    }

    # Margin safety across all directions: uniform shrink only if any view would touch canvas edge
    margin_uv = 0.025
    global_factor = 1.0
    for did in dir_list:
        m = raw_meas[did]
        s = per_dir_scale_uv[did]
        x0, y0, x1, y1 = m["bbox"]
        h_img = float(m["img_h"])
        dx_left = (m["foot_x"] - x0) / h_img
        dx_right = (x1 - m["foot_x"]) / h_img
        dy_up = (m["foot_y"] - y0) / h_img
        dy_down = (y1 - m["foot_y"]) / h_img
        if dx_left * s > (pivot_uv[0] - margin_uv):
            global_factor = min(global_factor, (pivot_uv[0] - margin_uv) / max(dx_left * s, 1e-6))
        if dx_right * s > (1.0 - pivot_uv[0] - margin_uv):
            global_factor = min(global_factor, (1.0 - pivot_uv[0] - margin_uv) / max(dx_right * s, 1e-6))
        if dy_up * s > (pivot_uv[1] - margin_uv):
            global_factor = min(global_factor, (pivot_uv[1] - margin_uv) / max(dy_up * s, 1e-6))
        if dy_down * s > (1.0 - pivot_uv[1] - margin_uv):
            global_factor = min(global_factor, (1.0 - pivot_uv[1] - margin_uv) / max(dy_down * s, 1e-6))

    clamped_for_margin = global_factor < 1.0 - 1e-6
    if clamped_for_margin:
        shared_scale_uv *= global_factor
        for did in dir_list:
            per_dir_scale_uv[did] *= global_factor

    export_sizes = list(align_sizes)
    for sz in export_sizes:
        (out_root / "Aligned" / str(sz)).mkdir(parents=True, exist_ok=True)
    atlas_dir = out_root / "Atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    aligned_512: dict[str, Image.Image] = {}
    aligned_256: dict[str, Image.Image] = {}
    sprite_256_uris: dict[str, str] = {}
    dir_manifests: dict[str, Any] = {}

    for did in dir_list:
        im_512, m512 = align_sprite_to_canvas(
            raw_imgs[did], raw_meas[did], per_dir_scale_uv[did], pivot_uv[0], pivot_uv[1], 512
        )
        im_256, _ = align_sprite_to_canvas(
            raw_imgs[did], raw_meas[did], per_dir_scale_uv[did], pivot_uv[0], pivot_uv[1], 256
        )
        aligned_512[did] = im_512
        aligned_256[did] = im_256
        sprite_256_uris[did] = png_to_data_uri(im_256)

        for sz in export_sizes:
            if sz == 512:
                img_sz = im_512
            elif sz == 256:
                img_sz = im_256
            else:
                img_sz, _ = align_sprite_to_canvas(
                    raw_imgs[did], raw_meas[did], per_dir_scale_uv[did], pivot_uv[0], pivot_uv[1], sz
                )
            img_sz.save(out_root / "Aligned" / str(sz) / f"{did}.png", format="PNG", optimize=True)

        rm = raw_meas[did]
        span_dev_pct = round(100.0 * (rm["stance_span_uv"] - med_span_uv) / max(1e-5, med_span_uv), 2)
        aligned_head_top_512 = round((pivot_uv[1] - rm["stance_span_uv"] * per_dir_scale_uv[did]) * 512.0, 2)
        dir_manifests[did] = {
            "source_file": str(originals_dir / f"{did}.png"),
            "source_size": [rm["img_w"], rm["img_h"]],
            "raw_bbox": rm["bbox"],
            "raw_foot_uv": [round(rm["foot_u"], 5), round(rm["foot_v"], 5)],
            "raw_head_top_y": round(rm["head_top_y"], 2),
            "aligned_head_top_px": aligned_head_top_512,
            "raw_span_vs_median_pct": span_dev_pct,
            "applied_scale_uv": round(per_dir_scale_uv[did], 6),
            "foot_shift_px": m512["foot_shift_px"],
            "foot_shift_dx_px": m512["foot_shift_dx_px"],
            "foot_shift_dy_px": m512["foot_shift_dy_px"],
            "height_px": m512["height_px"],
            "width_px": m512["width_px"],
            "aligned_bbox_512": m512["aligned_bbox"],
            "alpha_halo_pct": rm["alpha_halo_pct"],
            "faint_alpha_px": rm["faint_alpha_px"],
            "faint_bg_pct": rm["faint_bg_pct"],
            "raw_clipping": rm["raw_clipping"],
            "aligned_clipping": m512["aligned_clipping"],
            "has_clipping": bool(rm["raw_clipping"] or m512["aligned_clipping"]),
        }

    # Export 4x2 transparent RGBA atlas (1024x512 for 8 dirs)
    atlas_cols = 4
    atlas_rows = max(2, math.ceil(len(dir_list) / atlas_cols))
    atlas = Image.new("RGBA", (256 * atlas_cols, 256 * atlas_rows), (0, 0, 0, 0))
    for idx, did in enumerate(dir_list):
        atlas.paste(aligned_256[did], ((idx % atlas_cols) * 256, (idx // atlas_cols) * 256))
    atlas_path = atlas_dir / "256_atlas.png"
    atlas.save(atlas_path, format="PNG", optimize=True)

    aligned_heights = [dir_manifests[d]["height_px"] for d in dir_list]
    aligned_heads = [dir_manifests[d]["aligned_head_top_px"] for d in dir_list]
    head_spread_px = round(max(aligned_heads) - min(aligned_heads), 3)
    head_spread_pct = round(100.0 * head_spread_px / max(1.0, target_span_uv * 512.0), 3)

    manifest: dict[str, Any] = {
        "unit": unit_name,
        "pitch_deg": pitch_deg,
        "ground_pivot_uv": pivot_uv,
        "head_top_uv": head_uv,
        "target_span_uv": round(target_span_uv, 6),
        "median_raw_span_uv": round(med_span_uv, 6),
        "shared_scale_uv": round(shared_scale_uv, 6),
        "clamped_for_margin": clamped_for_margin,
        "median_aligned_height_px": int(round(statistics.median(aligned_heights))),
        "height_range_px": [min(aligned_heights), max(aligned_heights)],
        "head_top_variance_px": head_spread_px,
        "head_top_variance_pct": head_spread_pct,
        "max_foot_shift_px": round(max(dir_manifests[d]["foot_shift_px"] for d in dir_list), 2),
        "max_alpha_halo_pct": round(max(dir_manifests[d]["alpha_halo_pct"] for d in dir_list), 3),
        "any_clipping": any(dir_manifests[d]["has_clipping"] for d in dir_list),
        "atlas_file": str(atlas_path),
        "directions": dir_manifests,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Stage 3: Visual Proofs & Self-Contained Offline Review.html
    hd_path = out_root / f"{unit_name}_turnaround_hd.png"
    build_turnaround_hd(unit_name, dir_list, aligned_512, manifest, pivot_uv, head_uv, bg_rgba, hd_path)

    white_overlay_path: Path | None = None
    white_uris: dict[str, str] = {}
    if white_dir is not None:
        wd = Path(white_dir).expanduser()
        if wd.is_dir():
            wm_512, white_uris = _load_aligned_white_models(wd, dir_list, pivot_uv, head_uv)
            if wm_512:
                white_overlay_path = out_root / f"{unit_name}_white_overlay.png"
                build_white_overlay(
                    unit_name, dir_list, aligned_512, wm_512, pivot_uv, head_uv, bg_rgba, pitch_deg, white_overlay_path
                )

    review_path = out_root / "Review.html"
    build_review_html(
        unit_name=unit_name,
        dirs=dir_list,
        sprite_uris=sprite_256_uris,
        white_uris=white_uris,
        manifest=manifest,
        pivot_uv=pivot_uv,
        head_uv=head_uv,
        bg_hex=bg_hex,
        out_path=review_path,
    )

    return {
        "unit": unit_name,
        "manifest_file": str(manifest_path),
        "atlas_file": str(atlas_path),
        "turnaround_hd": str(hd_path),
        "white_overlay": str(white_overlay_path) if white_overlay_path else None,
        "review_html": str(review_path),
        "head_top_variance_px": head_spread_px,
        "head_top_variance_pct": head_spread_pct,
        "any_clipping": manifest["any_clipping"],
        "directions": dir_list,
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ref", action="append", type=Path, default=None, help="Master design reference image(s), repeatable (optional only with --from-originals)")
    parser.add_argument("--white-dir", type=Path, default=None, help="Directory containing <DIR>.png clay white-model references")
    parser.add_argument("--meta", type=Path, default=None, help="Optional p<deg>_meta.json (auto-discovered near --white-dir if omitted)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for Originals/, Aligned/, Atlas/, manifest.json, proof sheets, and Review.html")
    parser.add_argument("--unit-name", default="unit", help="Unit identifier used in filenames and headers (default: unit)")
    parser.add_argument("--dirs", default=",".join(DIR_IDS), help="Comma-separated directions (default: S,SE,E,NE,N,NW,W,SW)")
    parser.add_argument("--anchor-dir", default="SE", help="Wave-1 anchor direction generated first (default: SE)")
    parser.add_argument("--symmetry", choices=("asymmetric", "symmetric"), default="asymmetric", help="When symmetric, generates unique views and mirrors SW/W/NW (default: asymmetric)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirroring of SW/W/NW even when --symmetry symmetric")
    parser.add_argument("--subject-prompt", default="", help="Character/style description injected into the 8-direction prompt template")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Text file for subject prompt, or JSON file mapping DIR -> full custom prompt")
    parser.add_argument("--pitch-note", default=None, help="Camera pitch phrase (auto-derived from meta.json pitch_deg if omitted)")
    parser.add_argument("--model", default="nano_banana_3", help="Higgsfield image generation model (default: nano_banana_3)")
    parser.add_argument("--resolution", default="2k", help="Output image resolution parameter (default: 2k)")
    parser.add_argument("--thinking-level", default="high", help="Model thinking_level parameter (default: high)")
    parser.add_argument("--aspect-ratio", default="1:1", help="Aspect ratio parameter (default: 1:1)")
    parser.add_argument("--max-concurrency", type=int, default=3, help="Max concurrent Wave-2 jobs (default: 3)")
    parser.add_argument("--budget-cap", type=float, default=12.0, help="Hard credit cap checked before any job creation (default: 12.0)")
    parser.add_argument("--dry-run", action="store_true", help="Write planned waves, prompts, and estimated cost without calling Higgsfield")
    parser.add_argument("--from-originals", type=Path, default=None, help="Skip generation; run alignment, atlas, proofs, and Review.html on existing <DIR>.png files")
    parser.add_argument("--align-sizes", default="512,256", help="Comma-separated aligned PNG sizes to export (default: 512,256)")
    parser.add_argument("--bg-hex", default="#2A2F4F", help="Preview backdrop hex color (default: #2A2F4F)")


def run(**kwargs: object) -> int:
    dirs = parse_dirs(str(kwargs.get("dirs") or ",".join(DIR_IDS)))
    align_sizes = parse_align_sizes(str(kwargs.get("align_sizes") or "512,256"))
    result = run_grid_turnaround(
        out_dir=Path(kwargs["out_dir"]),  # type: ignore[arg-type]
        refs=list(kwargs.get("ref") or ()),  # type: ignore[arg-type]
        white_dir=kwargs.get("white_dir"),  # type: ignore[arg-type]
        meta=kwargs.get("meta"),  # type: ignore[arg-type]
        unit_name=str(kwargs.get("unit_name") or "unit"),
        dirs=dirs,
        anchor_dir=str(kwargs.get("anchor_dir") or "SE"),
        symmetry=str(kwargs.get("symmetry") or "asymmetric"),
        no_mirror=bool(kwargs.get("no_mirror", False)),
        subject_prompt=str(kwargs.get("subject_prompt") or ""),
        prompt_file=kwargs.get("prompt_file"),  # type: ignore[arg-type]
        pitch_note=kwargs.get("pitch_note"),  # type: ignore[arg-type]
        model=str(kwargs.get("model") or "nano_banana_3"),
        resolution=str(kwargs.get("resolution") or "2k"),
        thinking_level=str(kwargs.get("thinking_level") or "high"),
        aspect_ratio=str(kwargs.get("aspect_ratio") or "1:1"),
        max_concurrency=int(kwargs.get("max_concurrency", 3)),  # type: ignore[arg-type]
        budget_cap=float(kwargs.get("budget_cap", 12.0)),  # type: ignore[arg-type]
        dry_run=bool(kwargs.get("dry_run", False)),
        from_originals=kwargs.get("from_originals"),  # type: ignore[arg-type]
        align_sizes=align_sizes,
        bg_hex=str(kwargs.get("bg_hex") or "#2A2F4F"),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    utf8_streams()
    parser = argparse.ArgumentParser(prog=f"sprite-gen {PROG}", description=__doc__)
    add_arguments(parser)
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
