# SPDX-License-Identifier: Apache-2.0
"""Offline end-to-end tests for `sprite-gen video-grid` (Stage A-D)."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from sprite_gen.spec.assets import load_asset
from sprite_gen.video import grid as grid_mod
from sprite_gen.video import set_sheet

DIRS_8 = ("S", "SE", "E", "NE", "N", "NW", "W", "SW")
DIR_TO_VIEW = {
    "S": "front",
    "SW": "front_diagonal@left",
    "W": "side@left",
    "NW": "back_diagonal@left",
    "N": "back",
    "NE": "back_diagonal@right",
    "E": "side@right",
    "SE": "front_diagonal@right",
}


def _draw_walker_cell(
    cell_w: int,
    cell_h: int,
    *,
    bg_rgb: tuple[int, int, int],
    phase: float,
    dir_idx: int,
    body_color: tuple[int, int, int],
    asymmetric_marker: bool = True,
) -> np.ndarray:
    """Draw a synthetic bipedal character with distinct left/right legs moving at period 1.0."""
    im = Image.new("RGB", (cell_w, cell_h), bg_rgb)
    draw = ImageDraw.Draw(im)
    cx = cell_w // 2
    cy = int(cell_h * 0.45)

    # Vertical torso bob (2x frequency, like real footsteps)
    bob = int(round(3.0 * abs(math.sin(2.0 * math.pi * phase))))
    # Left & right legs strictly anti-phase (1x frequency, distinct colors so half-cycle != full-cycle)
    stride = math.sin(2.0 * math.pi * phase)
    l_dx = int(round(14.0 * stride))
    r_dx = -l_dx
    l_lift = int(round(max(0.0, 8.0 * math.cos(2.0 * math.pi * phase))))
    r_lift = int(round(max(0.0, -8.0 * math.cos(2.0 * math.pi * phase))))

    # Left leg (warm orange-yellow) and right leg (deep teal-blue)
    hip_y = cy + 20 - bob
    foot_base = int(cell_h * 0.80)
    left_leg_col = (230, 150, 35)
    right_leg_col = (40, 110, 195)
    outline = (22, 24, 34)

    draw.rectangle(
        [cx - 14 + l_dx, hip_y, cx - 2 + l_dx, foot_base - l_lift],
        fill=left_leg_col, outline=outline, width=2,
    )
    draw.rectangle(
        [cx + 2 + r_dx, hip_y, cx + 14 + r_dx, foot_base - r_lift],
        fill=right_leg_col, outline=outline, width=2,
    )

    # Torso & head with direction-dependent accent so each cell has a distinct silhouette/marker
    draw.rectangle(
        [cx - 22, cy - 16 - bob, cx + 22, hip_y + 4],
        fill=body_color, outline=outline, width=2,
    )
    draw.ellipse(
        [cx - 14, cy - 42 - bob, cx + 14, cy - 14 - bob],
        fill=(235, 225, 200), outline=outline, width=2,
    )
    if asymmetric_marker:
        # Direction-specific shoulder badge on one side (lets mirror tests verify left/right flip)
        badge_x = cx - 26 if dir_idx % 2 == 0 else cx + 16
        draw.rectangle(
            [badge_x, cy - 12 - bob, badge_x + 10, cy + 6 - bob],
            fill=(240, 210, 50), outline=outline, width=2,
        )

    return np.asarray(im, dtype=np.uint8)


def _encode_synthetic_grid_mp4(
    out_mp4: Path,
    *,
    bg_rgb: tuple[int, int, int],
    body_color: tuple[int, int, int],
    cols: int = 4,
    rows: int = 2,
    cell_w: int = 160,
    cell_h: int = 180,
    period: int = 12,
    unique_frames: int = 36,
    duplicate_pairs: bool = True,
    fps: int = 24,
    lead_single: bool = False,
) -> Path:
    """Write a synthetic CxR grid MP4 using ffmpeg (fast, offline, lossless-ish high bitrate)."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg is required to run video-grid tests"
    w, h = cols * cell_w, rows * cell_h

    raw_frames: list[np.ndarray] = []
    for k in range(unique_frames):
        phase = (k % period) / float(period)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        for idx in range(cols * rows):
            r, c = divmod(idx, cols)
            cell = _draw_walker_cell(
                cell_w, cell_h, bg_rgb=bg_rgb, phase=phase, dir_idx=idx, body_color=body_color
            )
            canvas[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = cell
        if lead_single and k == 0:
            raw_frames.append(canvas)
        elif duplicate_pairs:
            raw_frames.append(canvas)
            raw_frames.append(canvas)
        else:
            raw_frames.append(canvas)

    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in raw_frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    assert rc == 0, f"ffmpeg failed encoding synthetic mp4: {err}"
    return out_mp4


def _make_rgba_view(path: Path, body_rgb: tuple[int, int, int], size: tuple[int, int] = (96, 128)) -> Path:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    w, h = size
    draw.rectangle([w // 4, h // 5, 3 * w // 4, 4 * h // 5], fill=(*body_rgb, 255), outline=(25, 25, 35, 255), width=2)
    im.save(path)
    return path


@pytest.mark.parametrize(
    "label, bg_rgb, body_rgb, expected_key, lead_single, expected_offset",
    [
        ("shifted_magenta", (234, 52, 168), (220, 195, 45), "magenta", False, 0),
        ("shifted_green", (42, 212, 60), (195, 55, 145), "green", True, 1),
    ],
)
def test_from_clip_end_to_end_cadence_keying_cycle_and_set_sheet(
    tmp_path: Path,
    label: str,
    bg_rgb: tuple[int, int, int],
    body_rgb: tuple[int, int, int],
    expected_key: str,
    lead_single: bool,
    expected_offset: int,
) -> None:
    clip = _encode_synthetic_grid_mp4(
        tmp_path / f"{label}.mp4",
        bg_rgb=bg_rgb,
        body_color=body_rgb,
        period=12,
        unique_frames=36,
        duplicate_pairs=True,
        fps=24,
        lead_single=lead_single,
    )
    out_dir = tmp_path / f"out_{label}"
    rc = grid_mod.main([
        "--from-clip", str(clip),
        "--out-dir", str(out_dir),
        "--state", "walk",
        "--key", "auto",
        "--cell-size", "160",
    ])
    assert rc == 0

    report = json.loads((out_dir / "grid.report.json").read_text(encoding="utf-8"))
    assert report["kind"] == grid_mod.REPORT_KIND
    assert report["dry_run"] is False
    assert report["key"] == expected_key
    # Measured bg_rgb should closely track the shifted chroma background
    for meas, truth in zip(report["bg_rgb"], bg_rgb):
        assert abs(meas - truth) < 12.0

    # Cadence auto-detects stride-2 and exact offset
    assert report["cadence"]["stride"] == 2
    assert report["cadence"]["offset"] == expected_offset
    assert report["cadence"]["effective_fps"] == pytest.approx(12.0, abs=0.2)

    # Global sync cycle recovers the true 12-frame period (not half-period 6)
    assert report["cycle"]["period"] == 12
    assert report["cycle"]["frame_count"] == 12
    assert report["cycle"]["loop"] is True

    # Preview contact sheet written
    assert (out_dir / "grid_preview.png").is_file()

    # Every direction loads cleanly through spec.assets.load_asset and has zero border bleed
    loop_dirs: list[Path] = []
    views: list[str] = []
    for d in DIRS_8:
        d_dir = out_dir / d
        strip_json = d_dir / "walk.strip.json"
        strip_png = d_dir / "walk.strip.png"
        assert strip_json.is_file() and strip_png.is_file()
        assert (d_dir / "walk.gif").is_file()
        assert (d_dir / "walk.webp").is_file()
        assert report["dirs_report"][d]["edge_touch"] == 0

        seq = load_asset(strip_json)
        assert len(seq.frames) == 12
        assert seq.size == (160, 160)
        assert seq.metadata["direction"] == d
        assert seq.metadata["loop"] is True
        assert seq.metadata["body_h"] > 40
        # Corners of every keyed frame must be fully transparent (zero chroma bleed)
        for frame in seq.frames:
            arr = np.asarray(frame, dtype=np.uint8)
            assert arr[0, 0, 3] == 0
            assert arr[0, -1, 3] == 0
            assert arr[-1, 0, 3] == 0
            assert arr[-1, -1, 3] == 0
            assert int((arr[..., 3] >= 128).sum()) > 500

        loop_dirs.append(d_dir)
        views.append(DIR_TO_VIEW[d])

    # Downstream compatibility: video.set_sheet assembles all 8 directions cleanly
    sheet_dir = tmp_path / f"sheet_{label}"
    sheet_rec = set_sheet.make_sheet(loop_dirs, views, out_dir=sheet_dir, name="walk")
    assert sheet_rec["same_length"] is True
    assert sheet_rec["columns"] == 12
    assert sheet_rec["order"] == list(set_sheet.ORDER)
    loaded_s = load_asset(sheet_dir / "walk.sheet.json", state="S")
    assert len(loaded_s.frames) == 12


def test_dry_run_and_key_auto_selection(tmp_path: Path) -> None:
    # Green sprite -> auto key should pick magenta
    views_green = tmp_path / "views_green"
    views_green.mkdir()
    for d in DIRS_8:
        _make_rgba_view(views_green / f"{d}.png", (20, 235, 30))
    ref = _make_rgba_view(tmp_path / "design_ref.png", (20, 235, 30))

    out_m = tmp_path / "dry_magenta"
    assert grid_mod.main([
        "--views-dir", str(views_green),
        "--out-dir", str(out_m),
        "--reference", str(ref),
        "--key", "auto",
        "--dry-run",
    ]) == 0
    rep_m = json.loads((out_m / "grid.report.json").read_text(encoding="utf-8"))
    assert rep_m["dry_run"] is True
    assert rep_m["key"] == "magenta"
    assert (out_m / "grid_4x2.png").is_file()
    assert (out_m / "grid_manifest.json").is_file()
    assert (out_m / "grid_prompt.txt").is_file()
    assert rep_m["job_preview"]["job_type"] == "kling_4_5_preview"
    assert "start-image" not in rep_m["job_preview"]["media"]
    assert len(rep_m["job_preview"]["media"]["image-references"]) == 2
    assert "Image 1" in rep_m["prompt"] and "Image 2" in rep_m["prompt"]

    # Magenta sprite -> auto key should pick green
    views_mag = tmp_path / "views_magenta"
    views_mag.mkdir()
    for d in DIRS_8:
        _make_rgba_view(views_mag / f"{d}.png", (245, 20, 235))
    out_g = tmp_path / "dry_green"
    assert grid_mod.main([
        "--views-dir", str(views_mag),
        "--out-dir", str(out_g),
        "--key", "auto",
        "--dry-run",
    ]) == 0
    rep_g = json.loads((out_g / "grid.report.json").read_text(encoding="utf-8"))
    assert rep_g["key"] == "green"


def test_grid_2x2_dry_run_with_explicit_views(tmp_path: Path) -> None:
    args = ["--grid", "2x2", "--out-dir", str(tmp_path / "out_2x2"), "--dry-run", "--canvas-size", "960x540"]
    for d in ("S", "E", "N", "W"):
        p = _make_rgba_view(tmp_path / f"{d}.png", (220, 180, 40))
        args.extend(["--view", f"{d}={p}"])
    assert grid_mod.main(args) == 0
    rep = json.loads((tmp_path / "out_2x2" / "grid.report.json").read_text(encoding="utf-8"))
    assert rep["grid"] == "2x2"
    assert rep["dirs"] == ["S", "E", "N", "W"]
    assert (tmp_path / "out_2x2" / "grid_2x2.png").is_file()
    with Image.open(tmp_path / "out_2x2" / "grid_2x2.png") as im:
        assert im.size == (960, 540)


def test_mirror_pair_fixed_cycle_autofit_and_no_gif_webp(tmp_path: Path) -> None:
    clip = _encode_synthetic_grid_mp4(
        tmp_path / "mirror_clip.mp4",
        bg_rgb=(248, 12, 244),
        body_color=(60, 140, 220),
        period=10,
        unique_frames=16,
        duplicate_pairs=False,
        fps=12,
    )
    out_dir = tmp_path / "out_mirror"
    rc = grid_mod.main([
        "--from-clip", str(clip),
        "--out-dir", str(out_dir),
        "--cadence", "all",
        "--cycle", "fixed",
        "--start", "2",
        "--length", "10",
        "--target-frames", "6",
        "--cell-size", "0",
        "--mirror-pair", "SE:SW,E:W,NE:NW",
        "--no-gif",
        "--no-webp",
    ])
    assert rc == 0

    rep = json.loads((out_dir / "grid.report.json").read_text(encoding="utf-8"))
    assert rep["cycle"]["mode"] == "fixed"
    assert rep["cycle"]["start"] == 2
    assert rep["cycle"]["period"] == 10
    assert rep["cycle"]["frame_count"] == 6
    assert rep["dirs_report"]["SW"]["mirrored_from"] == "SE"
    assert rep["dirs_report"]["W"]["mirrored_from"] == "E"
    assert rep["dirs_report"]["NW"]["mirrored_from"] == "NE"
    assert not (out_dir / "SE" / "walk.gif").exists()
    assert not (out_dir / "SE" / "walk.webp").exists()

    # SW strip cells should match horizontally flipped SE strip cells
    se_seq = load_asset(out_dir / "SE" / "walk.strip.json")
    sw_seq = load_asset(out_dir / "SW" / "walk.strip.json")
    assert len(se_seq.frames) == 6 and len(sw_seq.frames) == 6
    assert se_seq.size == sw_seq.size
    se_a = np.asarray(se_seq.frames[0], dtype=np.uint8)
    sw_a = np.asarray(sw_seq.frames[0], dtype=np.uint8)
    # Mirrored cell silhouettes should align closely (allowing 1px rounding from integer paste center)
    flipped_se = se_a[:, ::-1, :]
    overlap = float(((flipped_se[..., 3] >= 128) & (sw_a[..., 3] >= 128)).sum())
    union = float(((flipped_se[..., 3] >= 128) | (sw_a[..., 3] >= 128)).sum())
    assert overlap / max(1.0, union) > 0.90


def test_one_shot_attack_cycle(tmp_path: Path) -> None:
    clip = _encode_synthetic_grid_mp4(
        tmp_path / "attack_clip.mp4",
        bg_rgb=(12, 245, 22),
        body_color=(210, 80, 60),
        cols=2,
        rows=2,
        period=12,
        unique_frames=16,
        duplicate_pairs=False,
        fps=12,
    )
    out_dir = tmp_path / "out_attack"
    rc = grid_mod.main([
        "--from-clip", str(clip),
        "--grid", "2x2",
        "--dirs", "S,E,N,W",
        "--state", "attack",
        "--cycle", "one-shot",
        "--cadence", "all",
        "--out-dir", str(out_dir),
        "--no-gif",
        "--no-webp",
    ])
    assert rc == 0
    rep = json.loads((out_dir / "grid.report.json").read_text(encoding="utf-8"))
    assert rep["loop"] is False
    seq = load_asset(out_dir / "S" / "attack.strip.json")
    assert seq.metadata["loop"] is False
    assert len(seq.frames) >= 4


def test_remove_small_specks_drops_detached_border_bleed_sliver() -> None:
    alpha = np.zeros((120, 120), dtype=np.uint8)
    # Main centered character silhouette (3600 px)
    alpha[30:90, 30:90] = 255
    # Detached neighbor-cell bleed sliver along right border (2px wide x 80px tall = 160 px > 0.4% of 3600)
    alpha[20:100, 118:120] = 255
    alpha[20:100, 117] = 90  # anti-aliased fringe attached to sliver
    cleaned = grid_mod._remove_small_specks(alpha)
    assert int((cleaned[30:90, 30:90] == 255).sum()) == 3600
    assert int(cleaned[:, 116:].sum()) == 0


def test_asymmetric_low_tip_stays_centered_without_shrink(tmp_path: Path) -> None:
    """Asymmetric low claw/drill tip must not pull horizontal pivot off-center or crush scale."""
    rgba = np.zeros((200, 200, 4), dtype=np.uint8)
    # Main wide chassis centered around x=100, y=50..145
    rgba[50:145, 50:150] = (220, 60, 140, 255)
    # Single protruding low drill tip at bottom-right (x=150..170, y=145..170)
    rgba[145:170, 150:170] = (220, 60, 140, 255)
    _x0, _y0, _x1, _y1, cx, h = grid_mod.measure_rgba_body(rgba)
    assert h == pytest.approx(120.0)
    # Old bottom-16% foot_x would be ~160 (way right of torso); body center must stay near ~105
    assert 95.0 <= cx <= 118.0

    keyed_frames = [[rgba.copy()] for _ in range(4)]
    cycle_info = {"indices": [0, 1, 2, 3], "loop": True, "period": 4, "start": 0}
    cadence_info = {"effective_fps": 12.0, "stride": 1, "offset": 0}
    rep = grid_mod.export_grid_loops(
        keyed_frames,
        ["S"],
        cycle_info=cycle_info,
        cadence_info=cadence_info,
        out_dir=tmp_path / "asym_out",
        state="walk",
        cell_size=192,
        anchor_x=0.5,
        anchor_y=0.78,
        emit_gif=False,
        emit_webp=False,
    )
    assert rep["dirs"]["S"]["body_h"] >= 115
    strip_im = np.asarray(Image.open(tmp_path / "asym_out" / "S" / "walk.strip.png"))
    ys, xs = np.where(strip_im[:, :192, 3] >= 128)
    cell_cx = 0.5 * (float(xs.min()) + float(xs.max()))
    assert abs(cell_cx - 96.0) <= 12.0
