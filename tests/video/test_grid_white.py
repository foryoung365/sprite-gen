# SPDX-License-Identifier: Apache-2.0
"""Offline tests for `sprite_gen.video.grid_white` (`sprite-gen grid-white`)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sprite_gen.video import grid_white


@pytest.mark.parametrize("preset", grid_white.PRESETS)
def test_all_presets_render_8dir_clean_clay_and_meta(tmp_path: Path, preset: str) -> None:
    out_dir = tmp_path / preset
    meta = grid_white.render_grid_white(out_dir=out_dir, preset=preset, pitch=45.0, size=128)

    assert meta["source"] == f"preset:{preset}"
    assert meta["preset"] == preset
    assert meta["renderer"] == "software"
    assert meta["pitch_deg"] == 45.0
    assert meta["lens_mm"] == 95.0
    assert meta["size_px"] == 128

    pivot_u, pivot_v = meta["ground_pivot_uv"]
    head_u, head_v = meta["head_top_uv"]
    assert abs(pivot_u - 0.5) < 1e-4
    assert abs(head_u - 0.5) < 1e-4
    assert 0.05 < head_v < pivot_v < 0.95

    meta_file = out_dir / "p45_meta.json"
    assert meta_file.is_file()
    disk_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert disk_meta["ground_pivot_uv"] == meta["ground_pivot_uv"]
    assert disk_meta["head_top_uv"] == meta["head_top_uv"]
    assert list(disk_meta["directions"].keys()) == list(grid_white.DIR_ORDER)

    clean_dir = out_dir / "p45_clean"
    for d in grid_white.DIR_ORDER:
        p = clean_dir / f"{d}.png"
        assert p.is_file(), f"missing {p}"
        img = Image.open(p)
        assert img.mode == "RGBA"
        assert img.size == (128, 128)
        arr = np.asarray(img)
        alpha = arr[:, :, 3]
        # Transparent corners
        assert alpha[0, 0] == 0
        assert alpha[0, -1] == 0
        assert alpha[-1, 0] == 0
        assert alpha[-1, -1] == 0
        # Non-empty matte clay silhouette
        opaque = arr[alpha >= 200]
        assert opaque.shape[0] > 300, f"{preset} {d} silhouette too small ({opaque.shape[0]} px)"
        mean_rgb = opaque[:, :3].mean(axis=0)
        # Neutral matte clay grey (no harsh color cast, no blown white)
        assert 95.0 <= float(mean_rgb.mean()) <= 220.0
        assert float(mean_rgb.max() - mean_rgb.min()) < 18.0

    grid_png = out_dir / "p45_turnaround_grid.png"
    assert grid_png.is_file()
    grid_img = Image.open(grid_png)
    assert grid_img.size[0] >= 512 and grid_img.size[1] >= 256


def test_pitch_angles_shift_projection_geometrically(tmp_path: Path) -> None:
    metas = {}
    for pitch in (15.0, 45.0, 60.0):
        out_dir = tmp_path / f"p{int(pitch)}"
        metas[pitch] = grid_white.render_grid_white(
            out_dir=out_dir, preset="biped", pitch=pitch, size=128, dirs=("S", "SE")
        )
        assert (out_dir / f"p{int(pitch)}_meta.json").is_file()
        assert (out_dir / f"p{int(pitch)}_clean" / "S.png").is_file()

    # Increasing camera elevation compresses vertical height toward the horizon center:
    # head_top_uv[1] moves downward (increases), ground_pivot_uv[1] moves upward (decreases).
    h15 = metas[15.0]["head_top_uv"][1]
    h45 = metas[45.0]["head_top_uv"][1]
    h60 = metas[60.0]["head_top_uv"][1]
    p15 = metas[15.0]["ground_pivot_uv"][1]
    p45 = metas[45.0]["ground_pivot_uv"][1]
    p60 = metas[60.0]["ground_pivot_uv"][1]

    assert h15 < h45 < h60
    assert p15 > p45 > p60
    span15 = p15 - h15
    span45 = p45 - h45
    span60 = p60 - h60
    assert span15 > span45 > span60


def test_handed_shield_left_breaks_symmetry_visibly(tmp_path: Path) -> None:
    sym_dir = tmp_path / "sym"
    handed_dir = tmp_path / "shield_left"

    grid_white.render_grid_white(out_dir=sym_dir, preset="mecha", pitch=45.0, size=128, dirs=("S", "E", "W"), handed="none")
    grid_white.render_grid_white(out_dir=handed_dir, preset="mecha", pitch=45.0, size=128, dirs=("S", "E", "W"), handed="shield-left")

    def lr_alpha_asymmetry(path: Path) -> float:
        a = np.asarray(Image.open(path))[:, :, 3].astype(np.float32) / 255.0
        return float(np.abs(a - a[:, ::-1]).mean())

    sym_s_asym = lr_alpha_asymmetry(sym_dir / "p45_clean" / "S.png")
    handed_s_asym = lr_alpha_asymmetry(handed_dir / "p45_clean" / "S.png")
    assert sym_s_asym < 0.015
    assert handed_s_asym > 0.035

    # E and horizontally mirrored W should diverge cleanly when shield-left is equipped
    e_alpha = np.asarray(Image.open(handed_dir / "p45_clean" / "E.png"))[:, :, 3].astype(np.float32) / 255.0
    w_alpha_flip = np.asarray(Image.open(handed_dir / "p45_clean" / "W.png"))[:, :, 3][:, ::-1].astype(np.float32) / 255.0
    assert float(np.abs(e_alpha - w_alpha_flip).mean()) > 0.015


def test_obj_mesh_software_fallback_and_cli_main(tmp_path: Path) -> None:
    # Write a minimal cube .obj file
    obj = tmp_path / "cube.obj"
    obj.write_text(
        "\n".join(
            [
                "v -0.5 -0.5 0.0",
                "v  0.5 -0.5 0.0",
                "v  0.5  0.5 0.0",
                "v -0.5  0.5 0.0",
                "v -0.5 -0.5 1.5",
                "v  0.5 -0.5 1.5",
                "v  0.5  0.5 1.5",
                "v -0.5  0.5 1.5",
                "f 1 2 6 5",
                "f 2 3 7 6",
                "f 3 4 8 7",
                "f 4 1 5 8",
                "f 5 6 7 8",
                "f 4 3 2 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "mesh_out"
    rc = grid_white.main([
        "--out-dir", str(out_dir),
        "--mesh", str(obj),
        "--renderer", "software",
        "--pitch", "35",
        "--size", "128",
        "--dirs", "S,SE",
    ])
    assert rc == 0
    assert (out_dir / "p35_clean" / "S.png").is_file()
    meta = json.loads((out_dir / "p35_meta.json").read_text(encoding="utf-8"))
    assert meta["renderer"] == "software"
    assert meta["source"] == "mesh:cube.obj"
    arr = np.asarray(Image.open(out_dir / "p35_clean" / "S.png"))
    assert int((arr[:, :, 3] >= 200).sum()) > 500


def test_512px_8dir_render_performance_budget(tmp_path: Path) -> None:
    t0 = time.monotonic()
    grid_white.render_grid_white(out_dir=tmp_path / "perf", preset="mecha", pitch=45.0, size=512)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"8-dir 512px software render took {elapsed:.2f}s (expected < 3.0s)"
