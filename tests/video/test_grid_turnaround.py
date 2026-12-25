# SPDX-License-Identifier: Apache-2.0
"""Offline tests for `sprite_gen.video.grid_turnaround` (`sprite-gen grid-turnaround`)."""
from __future__ import annotations

import io
import json
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from sprite_gen.gen import higgsfield
from sprite_gen.video import grid_turnaround, grid_white


def _make_synthetic_unit_sprite(
    size: int = 512,
    *,
    dx: int = 0,
    dy: int = 0,
    scale: float = 1.0,
    overhead_weapon: bool = False,
    accent_rgb: tuple[int, int, int] = (255, 214, 10),
    asymmetric_dot: bool = False,
) -> Image.Image:
    """Draw a clean RGBA humanoid silhouette with optional tall overhead weapon protrusion."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = size // 2 + dx
    foot_y = int(round(size * 0.76)) + dy
    body_h = int(round(size * 0.50 * scale))
    head_y0 = foot_y - body_h
    head_h = int(round(body_h * 0.24))
    head_w = int(round(body_h * 0.26))
    torso_y0 = head_y0 + head_h
    torso_y1 = head_y0 + int(round(body_h * 0.66))
    torso_w = int(round(body_h * 0.36))
    leg_w = int(round(body_h * 0.12))
    leg_gap = int(round(body_h * 0.06))

    # Head
    draw.rectangle(
        [cx - head_w // 2, head_y0, cx + head_w // 2, torso_y0],
        fill=(*accent_rgb, 255),
        outline=(27, 22, 64, 255),
        width=3,
    )
    # Torso
    draw.rectangle(
        [cx - torso_w // 2, torso_y0, cx + torso_w // 2, torso_y1],
        fill=(*accent_rgb, 255),
        outline=(27, 22, 64, 255),
        width=3,
    )
    # Two stout legs touching foot_y
    draw.rectangle([cx - leg_gap - leg_w, torso_y1, cx - leg_gap, foot_y], fill=(220, 150, 40, 255))
    draw.rectangle([cx + leg_gap, torso_y1, cx + leg_gap + leg_w, foot_y], fill=(220, 150, 40, 255))

    if asymmetric_dot:
        # Bright cyan marker strictly on the left side of the image so mirror verification is unambiguous
        draw.rectangle([cx - torso_w // 2 - 22, torso_y0 + 10, cx - torso_w // 2 - 4, torso_y0 + 48], fill=(0, 225, 255, 255))

    if overhead_weapon:
        # Tall hammer shaft + head sticking far above head_y0 on the left flank (like a raised warhammer).
        # Raw bbox height increases ~38%, but torso-to-head vertical raycast must lock true head_y0!
        wx = cx - torso_w // 2 - 24
        top_w = max(12, head_y0 - int(round(body_h * 0.38)))
        draw.rectangle([wx - 6, top_w, wx + 6, torso_y0 + 30], fill=(230, 230, 230, 255))
        draw.rectangle([wx - 28, top_w, wx + 28, top_w + 34], fill=(255, 110, 60, 255))

    return img


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_from_originals_torso_raycast_atlas_proofs_and_offline_html(tmp_path: Path) -> None:
    # Generate matching 45-deg white-model references first (also verifies meta.json auto-discovery)
    white_root = tmp_path / "white"
    grid_white.render_grid_white(out_dir=white_root, preset="mecha", pitch=45.0, size=128)
    white_dir = white_root / "p45_clean"

    orig_dir = tmp_path / "Originals"
    orig_dir.mkdir()
    offsets = {
        "S": (0, 0, 1.00, False),
        "SE": (14, -10, 1.05, False),
        "E": (-12, 8, 1.00, True),   # tall raised overhead weapon!
        "NE": (8, -6, 0.96, False),
        "N": (-6, 12, 1.02, False),
        "NW": (10, 4, 0.98, False),
        "W": (-8, -12, 1.04, False),
        "SW": (4, 6, 0.95, False),
    }
    for d, (dx, dy, sc, has_wpn) in offsets.items():
        _make_synthetic_unit_sprite(512, dx=dx, dy=dy, scale=sc, overhead_weapon=has_wpn).save(orig_dir / f"{d}.png")

    out_dir = tmp_path / "turnaround_out"
    rc = grid_turnaround.main([
        "--from-originals", str(orig_dir),
        "--white-dir", str(white_dir),
        "--out-dir", str(out_dir),
        "--unit-name", "bulwark",
    ])
    assert rc == 0

    # Verify Aligned/512, Aligned/256, Atlas/256_atlas.png
    for sz in (512, 256):
        for d in grid_turnaround.DIR_IDS:
            p = out_dir / "Aligned" / str(sz) / f"{d}.png"
            assert p.is_file(), f"missing {p}"
            im = Image.open(p)
            assert im.size == (sz, sz) and im.mode == "RGBA"

    atlas_path = out_dir / "Atlas" / "256_atlas.png"
    assert atlas_path.is_file()
    atlas = Image.open(atlas_path)
    assert atlas.size == (1024, 512) and atlas.mode == "RGBA"
    atlas_arr = np.asarray(atlas)
    for idx in range(8):
        r, c = idx // 4, idx % 4
        cell = atlas_arr[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256, 3]
        assert int((cell >= 24).sum()) > 500

    # Verify manifest.json & torso-raycast stability (overhead weapon on E must NOT shrink body!)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["unit"] == "bulwark"
    assert manifest["any_clipping"] is False
    assert manifest["head_top_variance_px"] < 1.5
    assert manifest["head_top_variance_pct"] < 0.5
    assert set(manifest["directions"].keys()) == set(grid_turnaround.DIR_IDS)

    # Confirm pixel head-top along center column of Aligned/512/E.png matches Aligned/512/S.png!
    def center_head_y(path: Path) -> int:
        a = np.asarray(Image.open(path))[:, :, 3]
        col = a[:, 256]
        ys = np.where(col >= 24)[0]
        return int(ys.min())

    head_s = center_head_y(out_dir / "Aligned" / "512" / "S.png")
    head_e = center_head_y(out_dir / "Aligned" / "512" / "E.png")
    assert abs(head_e - head_s) <= 3, f"overhead weapon shrank E body: head_s={head_s}, head_e={head_e}"

    # Verify visual proofs
    hd_png = out_dir / "bulwark_turnaround_hd.png"
    ov_png = out_dir / "bulwark_white_overlay.png"
    assert hd_png.is_file() and Image.open(hd_png).size[0] >= 2048
    assert ov_png.is_file() and Image.open(ov_png).size[0] >= 2400

    # Verify offline self-contained Review.html
    html_path = out_dir / "Review.html"
    assert html_path.is_file()
    html = html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html
    assert "http://" not in html and "https://" not in html
    assert "bulwark" in html


def test_dry_run_emits_plan_without_provider_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = tmp_path / "sheet.png"
    _make_synthetic_unit_sprite(128).save(ref)

    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run must never invoke external provider subprocesses")

    monkeypatch.setattr(subprocess, "run", forbidden)

    out_dir = tmp_path / "dry"
    rc = grid_turnaround.main([
        "--ref", str(ref),
        "--out-dir", str(out_dir),
        "--unit-name", "scout",
        "--symmetry", "symmetric",
        "--subject-prompt", "sleek blue hover drone",
        "--dry-run",
    ])
    assert rc == 0
    plan_file = out_dir / "dry_run_plan.json"
    assert plan_file.is_file()
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert plan["dry_run"] is True
    assert plan["api_calls"] == 5
    assert plan["waves"]["wave1"] == ["SE"]
    assert set(plan["waves"]["wave2"]) == {"S", "E", "NE", "N"}
    assert plan["waves"]["mirrored"] == {"SW": "SE", "W": "E", "NW": "NE"}
    assert plan["estimated_total_credits"] == pytest.approx(3.75)
    assert "sleek blue hover drone" in plan["prompts"]["SE"]


class _ThreadSafeFakeCli:
    """Thread-safe scripted mock of `higgsfield <args> --json` recording every call in order."""

    def __init__(self, *, credits: float = 0.75) -> None:
        self.credits = credits
        self.calls: list[list[str]] = []
        self.create_order: list[list[str]] = []
        self._lock = threading.Lock()
        self._counter = 0

    def __call__(self, command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        args = command[1:-1]
        with self._lock:
            self.calls.append(args)
            if args[:2] == ["generate", "cost"]:
                return subprocess.CompletedProcess(command, 0, json.dumps({"credits": self.credits}), "")
            if args[:2] == ["generate", "create"]:
                self._counter += 1
                jid = f"job-{self._counter}"
                self.create_order.append(args)
                return subprocess.CompletedProcess(command, 0, json.dumps([jid]), "")
            if args[:2] == ["generate", "wait"]:
                jid = args[2]
                payload = {"id": jid, "status": "completed", "result_url": f"https://cdn.example/{jid}.png"}
                return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")
        raise AssertionError(f"unexpected CLI call: {args}")

    def created(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["generate", "create"]]


def test_mocked_higgsfield_anchor_wave_symmetry_mirror_and_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = tmp_path / "design.png"
    _make_synthetic_unit_sprite(128).save(ref)
    white_root = tmp_path / "white"
    grid_white.render_grid_white(out_dir=white_root, preset="biped", pitch=45.0, size=128)
    white_dir = white_root / "p45_clean"

    fake = _ThreadSafeFakeCli(credits=0.75)
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(higgsfield.time, "sleep", lambda _s: None)

    # Return an asymmetric marker sprite so we can prove SW/W/NW are exact horizontal mirrors of SE/E/NE
    sprite_payload = _png_bytes(_make_synthetic_unit_sprite(256, asymmetric_dot=True))
    monkeypatch.setattr(higgsfield, "download", lambda url, **_: sprite_payload)

    out_dir = tmp_path / "sym_gen"
    res = grid_turnaround.run_grid_turnaround(
        out_dir=out_dir,
        refs=[ref],
        white_dir=white_dir,
        unit_name="vanguard",
        anchor_dir="SE",
        symmetry="symmetric",
        subject_prompt="silver knight in cel shading",
        budget_cap=12.0,
        max_concurrency=3,
    )

    # Only 5 API calls for symmetric 8-dir turnaround (S, SE, E, NE, N)
    created = fake.created()
    assert len(created) == 5

    # Verify nano_banana_3 params on every created job
    for call in created:
        assert call[2] == "nano_banana_3"
        assert "--background" in call and call[call.index("--background") + 1] == "transparent"
        assert "--output_format" in call and call[call.index("--output_format") + 1] == "png"
        assert "--resolution" in call and call[call.index("--resolution") + 1] == "2k"
        assert "--thinking_level" in call and call[call.index("--thinking_level") + 1] == "high"
        assert "--aspect_ratio" in call and call[call.index("--aspect_ratio") + 1] == "1:1"

    # Wave 1 must be SE FIRST (with 2 image-references: design + white_dir/SE.png, NO anchor yet)
    def refs_in(call: list[str]) -> list[str]:
        return [call[i + 1] for i, tok in enumerate(call) if tok == "--image-references"]

    first_refs = refs_in(created[0])
    assert len(first_refs) == 2
    assert first_refs[0] == str(ref.resolve())
    assert first_refs[1] == str((white_dir / "SE.png").resolve())

    # Wave 2 calls (remaining 4) must include Originals/SE.png as the final reference
    anchor_expected = str((out_dir / "Originals" / "SE.png").resolve())
    for call in created[1:]:
        w2_refs = refs_in(call)
        assert len(w2_refs) == 3
        assert w2_refs[-1] == anchor_expected

    # Verify horizontal mirroring SW <- SE, W <- E, NW <- NE
    for dst, src in (("SW", "SE"), ("W", "E"), ("NW", "NE")):
        src_arr = np.asarray(Image.open(out_dir / "Originals" / f"{src}.png").convert("RGBA"))
        dst_arr = np.asarray(Image.open(out_dir / "Originals" / f"{dst}.png").convert("RGBA"))
        assert np.array_equal(dst_arr, src_arr[:, ::-1, :]), f"{dst} is not horizontal mirror of {src}"

    # Verify generation_log.json records 5 API jobs + 3 mirrored entries
    log = json.loads((out_dir / "generation_log.json").read_text(encoding="utf-8"))
    assert len(log) == 8
    assert sum(1 for e in log if e["status"] == "completed") == 5
    assert sum(1 for e in log if e["status"] == "mirrored") == 3
    assert Path(res["review_html"]).is_file()
    assert Path(res["atlas_file"]).is_file()


def test_budget_cap_refuses_before_spending_any_credits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = tmp_path / "design.png"
    _make_synthetic_unit_sprite(128).save(ref)

    fake = _ThreadSafeFakeCli(credits=1.5)
    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(SystemExit, match="budget cap exceeded"):
        grid_turnaround.run_grid_turnaround(
            out_dir=tmp_path / "capped",
            refs=[ref],
            unit_name="expensive",
            symmetry="asymmetric",
            budget_cap=4.0,  # 8 * 1.5 = 12.0 > 4.0
        )

    assert len(fake.created()) == 0, "must abort before calling generate create"
