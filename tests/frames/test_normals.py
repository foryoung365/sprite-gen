# SPDX-License-Identifier: Apache-2.0
"""Tests for the standalone local normal map generator (`sprite-gen normal-map`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sprite_gen import cli
from sprite_gen.frames import normals


def _disc_sprite(size: int = 96, radius: int = 28) -> Image.Image:
    """A bright textured circle on a transparent background."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    inside = dist <= radius
    # Horizontal luminance band so emboss has real detail
    rgba[inside, 0] = np.where((xx[inside] // 6) % 2 == 0, 210, 120)
    rgba[inside, 1] = 160
    rgba[inside, 2] = 140
    rgba[inside, 3] = 255
    return Image.fromarray(rgba, "RGBA")


def test_transparent_image_is_all_flat_normal() -> None:
    empty = Image.new("RGBA", (32, 24), (0, 0, 0, 0))
    arr = normals.normal_map(empty)
    assert arr.shape == (24, 32, 3)
    assert arr.dtype == np.uint8
    assert np.all(arr == np.array(normals.FLAT, dtype=np.uint8))


def test_disc_normal_map_tilts_outward_and_is_flat_outside_alpha() -> None:
    sprite = _disc_sprite()
    arr = normals.normal_map(sprite)
    assert arr.shape == (96, 96, 3)
    alpha = np.asarray(sprite)[..., 3]
    # Transparent pixels stay exactly flat (128, 128, 255)
    assert np.all(arr[alpha == 0] == np.array(normals.FLAT, dtype=np.uint8))
    # Left rim leans left (R < 128), right rim leans right (R > 128)
    assert arr[48, 24, 0] < 128
    assert arr[48, 72, 0] > 128
    # Top rim leans up (G > 128), bottom rim leans down (G < 128)
    assert arr[24, 48, 1] > 128
    assert arr[72, 48, 1] < 128
    # Z channel always points toward the camera (>= 128)
    assert int(arr[..., 2].min()) >= 128


def test_normal_map_is_deterministic_and_strength_scales_tilt() -> None:
    sprite = _disc_sprite()
    a = normals.normal_map(sprite, strength=1.0)
    b = normals.normal_map(sprite, strength=1.0)
    assert np.array_equal(a, b)

    zero = normals.normal_map(sprite, strength=0.0)
    assert np.all(zero == np.array(normals.FLAT, dtype=np.uint8))

    strong = normals.normal_map(sprite, strength=2.0)
    mild = normals.normal_map(sprite, strength=0.4)
    # Stronger normal map deviates more from flat (128) in X/Y
    dev_strong = np.abs(strong[..., :2].astype(np.float64) - 128.0).mean()
    dev_mild = np.abs(mild[..., :2].astype(np.float64) - 128.0).mean()
    assert dev_strong > dev_mild


def test_helpers_naming_and_scale() -> None:
    assert normals.normal_name("idle_00.png") == "idle_00_n.png"
    assert normals.normal_name("plain") == "plain_n"
    assert normals.is_sprite("idle_00.png")
    assert not normals.is_sprite("idle_00_n.png")
    assert not normals.is_sprite("idle_00.jpg")
    assert normals.frame_scale(100.0, 3.8) == 1.0
    assert normals.still_scale(380) == pytest.approx(1.0)


def test_cli_single_file_default_and_explicit_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "hero.png"
    _disc_sprite().save(src)

    # Default output beside input with _n.png suffix
    assert cli.main(["normal-map", str(src)]) == 0
    out_default = tmp_path / "hero_n.png"
    assert out_default.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["count"] == 1
    assert payload["files"][0]["output"] == str(out_default)

    # Explicit --out and --strength
    explicit = tmp_path / "custom" / "hero_norm.png"
    assert cli.main(["normal-map", str(src), "--out", str(explicit), "--strength", "1.5"]) == 0
    assert explicit.is_file()
    with Image.open(explicit) as im:
        assert im.mode == "RGB"
        assert im.size == (96, 96)


def test_cli_directory_batch_skips_existing_normal_maps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    _disc_sprite().save(frames / "walk_00.png")
    _disc_sprite().save(frames / "walk_01.png")
    _disc_sprite().save(frames / "walk_00_n.png")  # already a normal map -> must be skipped

    out_dir = tmp_path / "normals"
    assert cli.main(["normal-map", str(frames), "--out", str(out_dir)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 2
    assert (out_dir / "walk_00_n.png").is_file()
    assert (out_dir / "walk_01_n.png").is_file()
    assert not (out_dir / "walk_00_n_n.png").exists()


def test_cli_rejects_missing_input_and_negative_strength(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(["normal-map", str(tmp_path / "missing.png")])

    src = tmp_path / "hero.png"
    _disc_sprite().save(src)
    with pytest.raises(SystemExit):
        cli.main(["normal-map", str(src), "--strength", "-0.5"])


@pytest.mark.parametrize("option", ["strength", "scale", "radius", "volume", "emboss"])
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_cli_rejects_nonfinite_options(tmp_path: Path, option: str, value: str) -> None:
    src = tmp_path / "hero.png"
    _disc_sprite().save(src)
    with pytest.raises(SystemExit, match=rf"--{option} must be .*finite"):
        cli.main(["normal-map", str(src), f"--{option}", value])
    assert not normals.normal_path(src).exists()


def test_cli_rejects_non_png_inputs_and_outputs(tmp_path: Path) -> None:
    src = tmp_path / "hero.jpg"
    _disc_sprite().convert("RGB").save(src)
    with pytest.raises(SystemExit, match=r"must have a \.png extension"):
        cli.main(["normal-map", str(src)])
    assert not normals.normal_path(src).exists()
    disguised = tmp_path / "disguised.png"
    src.rename(disguised)
    with pytest.raises(SystemExit, match="input must be a single PNG"):
        cli.main(["normal-map", str(disguised)])
    src = tmp_path / "hero.png"
    _disc_sprite().save(src)
    with pytest.raises(SystemExit, match=r"must have a \.png extension"):
        cli.main(["normal-map", str(src), "--out", str(tmp_path / "map.jpg")])


def test_cli_refuses_to_overwrite_a_sprite_input(tmp_path: Path) -> None:
    src = tmp_path / "hero.png"
    _disc_sprite().save(src)
    original = src.read_bytes()
    with pytest.raises(SystemExit, match="cannot overwrite the input sprite"):
        cli.main(["normal-map", str(src), "--out", str(src)])
    assert src.read_bytes() == original


def test_cli_preflights_aliases_of_other_batch_inputs(tmp_path: Path) -> None:
    src = tmp_path / "frames"
    src.mkdir()
    first, second = src / "a.PNG", src / "b.png"
    _disc_sprite().save(first)
    _disc_sprite().save(second)
    original = first.read_bytes()
    normals.normal_path(second).hardlink_to(first)
    with pytest.raises(SystemExit, match="cannot overwrite the input sprite"):
        cli.main(["normal-map", str(src)])
    assert first.read_bytes() == original
    assert not normals.normal_path(first).exists()
