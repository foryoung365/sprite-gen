# SPDX-License-Identifier: Apache-2.0
"""`video-canvas` normalizes an off-key flat background to the exact key, and `video-frames`
tells leftover key background at the edge apart from a subject that left the frame
(plan sprite-gen/chroma-key-relative-threshold, step 3)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sprite_gen._deps import np
from sprite_gen.gen import higgsfield_video
from sprite_gen.video import batch as batch_mod
from sprite_gen.video import canvas as canvas_mod
from sprite_gen.video import frames as frames_mod

GREEN = (0, 255, 0)
MAGENTA = (255, 0, 255)
DARK_GREEN = (8, 162, 24)  # 96.38 from pure green: the 2026-09-11 cliff colour
DARK_MAGENTA = (170, 8, 180)
GROK_MAGENTA = (216, 46, 147)  # Grok's #FF00FF, 2026-09-11: blue/red = 0.68 — off the interior balance rule
LEAN_GREEN = (0, 200, 90)  # a green screen leaning toward cyan: blue lit over the dark bar, 105 from pure green
IVORY = (248, 247, 242)
SUBJECT = (200, 40, 40)
SIZE = (120, 160)
SUBJECT_BOX = (40, 40, 80, 150)  # x0, y0, x1, y1


def _still(tmp_path: Path, bg: tuple[int, int, int], name: str = "still.png") -> Path:
    im = Image.new("RGB", SIZE, bg)
    x0, y0, x1, y1 = SUBJECT_BOX
    for y in range(y0, y1):
        for x in range(x0, x1):
            im.putpixel((x, y), SUBJECT)
    p = tmp_path / name
    im.save(p)
    return p


def _corners(im: Image.Image) -> list[tuple[int, ...]]:
    w, h = im.size
    return [im.getpixel(p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]


@pytest.mark.parametrize("bg,kind,key", [(DARK_GREEN, "green", GREEN), (DARK_MAGENTA, "magenta", MAGENTA), (GROK_MAGENTA, "magenta", MAGENTA),
                                         (LEAN_GREEN, "green", GREEN)])
def test_dark_key_still_is_repainted_to_the_exact_key_and_not_refused(tmp_path: Path, bg, kind, key) -> None:
    still = Image.open(_still(tmp_path, bg))
    out, rep = canvas_mod.pad_canvas(still, canvas_mod.profile_for("jump"))  # tall: real padding above
    assert _corners(out) == [key] * 4 and rep["key_rgb"] == list(key) and rep["key"] == kind
    assert rep["corner_rgb"] == list(bg) and rep["key_painted"] == list(bg)
    ox, oy = rep["offset"]
    data = np.array(out)
    inner = data[oy:oy + SIZE[1], ox:ox + SIZE[0]]
    x0, y0, x1, y1 = SUBJECT_BOX
    subject = np.zeros(inner.shape[:2], dtype=bool)
    subject[y0:y1, x0:x1] = True
    assert (inner[subject] == SUBJECT).all(), "subject pixels must stay byte-identical"
    assert (inner[~subject] == key).all(), "every background pixel of the still becomes the exact key"
    assert rep["normalized_px"] == int((~subject).sum())
    # the padding outside the still is the exact key too
    outside = np.ones(data.shape[:2], dtype=bool)
    outside[oy:oy + SIZE[1], ox:ox + SIZE[0]] = False
    assert (data[outside] == key).all()


@pytest.mark.parametrize("bg,kind,key", [(GROK_MAGENTA, "magenta", MAGENTA), (LEAN_GREEN, "green", GREEN)])
def test_explicit_key_on_painted_key_corners_is_accepted_not_refused(tmp_path: Path, bg, kind, key) -> None:
    """A flat border in the key's hue is the key, whatever balance or lean the model painted it with."""
    assert canvas_mod.resolve_key(bg, kind) == kind
    assert canvas_mod.resolve_key(bg, "auto") == kind
    out, rep = canvas_mod.pad_canvas(Image.open(_still(tmp_path, bg)), canvas_mod.profile_for("walk"), key=kind)
    assert rep["key_painted"] == list(bg) and _corners(out) == [key] * 4


def test_exact_key_still_is_unchanged_and_reports_zero_painted_drift(tmp_path: Path) -> None:
    still = Image.open(_still(tmp_path, GREEN))
    out, rep = canvas_mod.pad_canvas(still, canvas_mod.profile_for("walk"))
    assert rep["key"] == "green" and rep["key_painted"] == list(GREEN) and _corners(out) == [GREEN] * 4
    ox, oy = rep["offset"]
    assert (np.array(out)[oy:oy + SIZE[1], ox:ox + SIZE[0]] == np.array(still)).all()


def test_non_key_base_keeps_the_corner_colour_padding(tmp_path: Path) -> None:
    still = Image.open(_still(tmp_path, IVORY))
    out, rep = canvas_mod.pad_canvas(still, canvas_mod.profile_for("jump"))
    assert rep["key"] is None and rep["key_rgb"] == list(IVORY) and rep["normalized_px"] == 0
    assert _corners(out) == [IVORY] * 4


def test_explicit_key_that_the_corners_are_not_is_refused(tmp_path: Path) -> None:
    still = Image.open(_still(tmp_path, IVORY))
    with pytest.raises(SystemExit, match="not a green key family colour"):
        canvas_mod.pad_canvas(still, canvas_mod.profile_for("walk"), key="green")
    with pytest.raises(SystemExit, match="unknown --key"):
        canvas_mod.pad_canvas(still, canvas_mod.profile_for("walk"), key="blue")
    # --key white opts out of normalization even on a green base
    out, rep = canvas_mod.pad_canvas(Image.open(_still(tmp_path, DARK_GREEN, "g.png")), canvas_mod.profile_for("walk"), key="white")
    assert rep["key"] is None and _corners(out) == [DARK_GREEN] * 4


# GPT Image 2.5's magenta, 2026-10-30: each corner painted a little differently; green spreads 26, over
# CORNER_TOLERANCE, though every corner is plainly the magenta key.
PAINTED_MAGENTA_CORNERS = [(236, 9, 237), (243, 17, 242), (233, 35, 234), (240, 27, 239)]


def _uneven_still(tmp_path: Path, corners: list[tuple[int, int, int]], name: str = "uneven.png") -> Path:
    """The `_still` subject on a background whose four quadrants are each their corner's colour."""
    im = Image.open(_still(tmp_path, corners[0], name))
    w, h = im.size
    for (qx, qy), colour in zip(((0, 0), (1, 0), (0, 1), (1, 1)), corners):
        for y in range(qy * h // 2, (qy + 1) * h // 2):
            for x in range(qx * w // 2, (qx + 1) * w // 2):
                if im.getpixel((x, y)) != SUBJECT:
                    im.putpixel((x, y), colour)
    p = tmp_path / name
    im.save(p)
    return p


@pytest.mark.parametrize("key", ["auto", "magenta"])
def test_key_corners_painted_unevenly_are_normalized_not_refused(tmp_path: Path, key: str) -> None:
    still = Image.open(_uneven_still(tmp_path, PAINTED_MAGENTA_CORNERS))
    out, rep = canvas_mod.pad_canvas(still, canvas_mod.profile_for("jump"), key=key)
    assert rep["key"] == "magenta" and _corners(out) == [MAGENTA] * 4
    ox, oy = rep["offset"]
    inner = np.array(out)[oy:oy + SIZE[1], ox:ox + SIZE[0]]
    x0, y0, x1, y1 = SUBJECT_BOX
    subject = np.zeros(inner.shape[:2], dtype=bool)
    subject[y0:y1, x0:x1] = True
    assert (inner[subject] == SUBJECT).all(), "subject pixels must stay byte-identical"
    assert (inner[~subject] == MAGENTA).all(), "every shade of the painted key becomes the exact key"


def test_uneven_corners_that_are_not_one_key_are_still_refused(tmp_path: Path) -> None:
    not_a_key = [IVORY, (200, 200, 200), IVORY, (200, 200, 200)]
    with pytest.raises(SystemExit, match="not one flat colour"):
        canvas_mod.pad_canvas(Image.open(_uneven_still(tmp_path, not_a_key)), canvas_mod.profile_for("walk"))
    one_corner_off = PAINTED_MAGENTA_CORNERS[:3] + [IVORY]
    with pytest.raises(SystemExit, match="not one flat colour"):
        canvas_mod.pad_canvas(Image.open(_uneven_still(tmp_path, one_corner_off, "off.png")), canvas_mod.profile_for("walk"))
    # --key white opts out of the chroma key, so an uneven key background is a non-flat one there
    with pytest.raises(SystemExit, match="not one flat colour"):
        canvas_mod.pad_canvas(Image.open(_uneven_still(tmp_path, PAINTED_MAGENTA_CORNERS, "w.png")),
                              canvas_mod.profile_for("walk"), key="white")
    # and corners of one key with --key naming the other are not that key
    with pytest.raises(SystemExit, match="not one flat colour"):
        canvas_mod.pad_canvas(Image.open(_uneven_still(tmp_path, PAINTED_MAGENTA_CORNERS, "g.png")),
                              canvas_mod.profile_for("walk"), key="green")


def test_run_canvas_accepts_key_and_records_it(tmp_path: Path) -> None:
    rep = canvas_mod.run_canvas(_still(tmp_path, DARK_GREEN), tmp_path / "o" / "c.png", state="walk", shape=None, facing="right", headroom=None, lead=None, report_path=None, key="green")
    assert rep["key"] == "green" and rep["key_painted"] == list(DARK_GREEN)
    assert _corners(Image.open(tmp_path / "o" / "c.png")) == [GREEN] * 4


def test_normalized_dark_still_keys_like_the_pure_key_still(tmp_path: Path) -> None:
    """The canvas output of a dark-green still and of the same still on pure green must key to the
    same alpha in `video-frames` (the double safety: normalization + relative key both close it)."""
    dark, _ = canvas_mod.pad_canvas(Image.open(_still(tmp_path, DARK_GREEN, "d.png")), canvas_mod.profile_for("walk"))
    pure, _ = canvas_mod.pad_canvas(Image.open(_still(tmp_path, GREEN, "p.png")), canvas_mod.profile_for("walk"))
    (tmp_path / "raw").mkdir()
    dark.save(tmp_path / "raw" / "frame-0000.png")
    pure.save(tmp_path / "raw" / "frame-0001.png")
    rep = frames_mod.key_frames(sorted((tmp_path / "raw").glob("*.png")), tmp_path / "keyed", key="green")
    assert rep["edge_contacts"] == [] and rep["alpha_zero_pct_min"] == rep["alpha_zero_pct_max"]
    a = np.array(Image.open(tmp_path / "keyed" / "frame-0000.png").convert("RGBA"))[..., 3]
    b = np.array(Image.open(tmp_path / "keyed" / "frame-0001.png").convert("RGBA"))[..., 3]
    assert (a == b).all()


# --- frames: residual background vs subject at the edge ---------------------------


def _frames(tmp_path: Path, *, residual: bool, touch_top: bool, touch_from: int = 0) -> list[Path]:
    """Three frames of a body; with `touch_top` it reaches the top edge from frame `touch_from` on. A body on the
    edge in the first frame is a drawing cut by its own frame (`video-frames` reads that side as its border)."""
    d = tmp_path / "raw"
    d.mkdir(exist_ok=True)
    files = []
    for k in range(3):
        im = Image.new("RGB", (80, 100), GREEN)
        top = 0 if touch_top and k >= touch_from else 20
        for y in range(top, 90):
            for x in range(25 + k, 55 + k):
                im.putpixel((x, y), (180, 60, 30))
        if residual:  # a dark-green patch of leftover background hugging the left edge
            for y in range(40, 60):
                for x in range(0, 10):
                    im.putpixel((x, y), DARK_GREEN)
        p = d / f"frame-{k:04d}.png"
        im.save(p)
        files.append(p)
    return files


def test_leftover_key_background_at_the_edge_is_reported_as_residual_not_framing(tmp_path: Path) -> None:
    files = _frames(tmp_path, residual=True, touch_top=False)
    with pytest.raises(SystemExit, match="leftover chroma background") as info:
        frames_mod.key_frames(files, tmp_path / "keyed", key="green")
    assert "framed too tight" not in str(info.value) and "video-canvas" in str(info.value)
    rep = frames_mod.key_frames(files, tmp_path / "keyed2", key="green", check_edges=False)
    assert rep["frames"] == 3


def test_subject_contact_is_still_framing_and_carries_the_split(tmp_path: Path) -> None:
    files = _frames(tmp_path, residual=False, touch_top=True, touch_from=1)
    with pytest.raises(SystemExit, match="framed too tight") as info:
        frames_mod.key_frames(files, tmp_path / "keyed", key="green")
    assert "leftover" not in str(info.value)
    raw = Image.open(files[1])
    keyed = Image.open(tmp_path / "keyed.refused" / files[1].name)  # a refused run keeps its frames under this name
    split = frames_mod.classify_edge_contact(raw, keyed, GREEN)
    assert split["subject"] > 0 and split["residual"] == 0


def test_mixed_contact_names_both(tmp_path: Path) -> None:
    files = _frames(tmp_path, residual=True, touch_top=True, touch_from=1)
    with pytest.raises(SystemExit, match="framed too tight") as info:
        frames_mod.key_frames(files, tmp_path / "keyed", key="green")
    assert "also carry leftover chroma background" in str(info.value)
    raw = Image.open(files[1])
    keyed = Image.open(tmp_path / "keyed.refused" / files[1].name)
    split = frames_mod.classify_edge_contact(raw, keyed, GREEN)
    assert split["subject"] > 0 and split["residual"] > 0


# --- target_key rekeying & bottom_pad ---------------------------------------------


def test_pad_canvas_rekeys_green_still_to_magenta_preserving_subject(tmp_path: Path) -> None:
    still = Image.open(_still(tmp_path, DARK_GREEN, "rekey.png"))
    out, rep = canvas_mod.pad_canvas(still, canvas_mod.profile_for("attack"), target_key="magenta")
    assert rep["key"] == "magenta"
    assert rep["key_rgb"] == list(MAGENTA)
    assert rep["rekeyed_from"] == "green"
    assert _corners(out) == [MAGENTA] * 4
    ox, oy = rep["offset"]
    inner = np.array(out)[oy:oy + SIZE[1], ox:ox + SIZE[0]]
    x0, y0, x1, y1 = SUBJECT_BOX
    subject = np.zeros(inner.shape[:2], dtype=bool)
    subject[y0:y1, x0:x1] = True
    assert (inner[subject] == SUBJECT).all(), "subject pixels stay byte-identical after rekeying"
    assert (inner[~subject] == MAGENTA).all(), "background pixels become pure magenta"


def test_pad_canvas_composites_transparent_rgba_onto_target_key() -> None:
    rgba = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    x0, y0, x1, y1 = SUBJECT_BOX
    for y in range(y0, y1):
        for x in range(x0, x1):
            rgba.putpixel((x, y), (*SUBJECT, 255))
    out, rep = canvas_mod.pad_canvas(rgba, canvas_mod.profile_for("attack"), target_key="magenta")
    assert rep["key"] == "magenta" and rep["rekeyed_from"] == "transparent"
    assert _corners(out) == [MAGENTA] * 4
    ox, oy = rep["offset"]
    assert out.getpixel((ox + 50, oy + 80)) == SUBJECT
    assert out.getpixel((ox + 5, oy + 5)) == MAGENTA


@pytest.mark.parametrize("key,fill", [("green", GREEN), ("magenta", MAGENTA)])
def test_pad_canvas_composites_transparent_rgba_onto_explicit_key(key, fill) -> None:
    rgba = Image.new("RGBA", SIZE, (*IVORY, 0))
    rgba.paste((*SUBJECT, 255), SUBJECT_BOX)
    out, rep = canvas_mod.pad_canvas(rgba, canvas_mod.profile_for("jump"), key=key)
    ox, oy = rep["offset"]
    assert rep["key"] == key and rep["rekeyed_from"] == "transparent"
    assert _corners(out) == [fill] * 4
    assert out.getpixel((ox + 50, oy + 80)) == SUBJECT
    assert out.getpixel((ox + 5, oy + 5)) == fill


@pytest.mark.parametrize("subject,key,fill", [
    (GREEN, "magenta", MAGENTA),
    ((0, 220, 230), "magenta", MAGENTA),
    (MAGENTA, "green", GREEN),
    ((110, 110, 110), "green", GREEN),
])
def test_pad_canvas_auto_avoids_the_subject_colour_on_transparency(subject, key, fill) -> None:
    rgba = Image.new("RGBA", SIZE, (*GREEN, 0))
    rgba.paste((*GREEN, 127), (0, 1, SIZE[0], SUBJECT_BOX[1]))
    rgba.paste((*subject, 255), SUBJECT_BOX)
    out, rep = canvas_mod.pad_canvas(rgba, canvas_mod.profile_for("jump"))
    ox, oy = rep["offset"]
    assert rep["key"] == key and rep["rekeyed_from"] == "transparent"
    assert _corners(out) == [fill] * 4
    assert out.getpixel((ox + 50, oy + 80)) == subject
    assert out.getpixel((ox + 5, oy + 100)) == fill


def test_pad_canvas_auto_prefers_green_on_a_tie_and_counts_alpha_128() -> None:
    rgba = Image.new("RGBA", SIZE)
    rgba.paste((*GREEN, 128), (40, 40, 60, 150))
    rgba.paste((*MAGENTA, 255), (60, 40, 80, 150))
    _, tied = canvas_mod.pad_canvas(rgba, canvas_mod.profile_for("jump"))
    assert tied["key"] == "green"
    rgba.putpixel((60, 40), (*MAGENTA, 127))
    _, green_majority = canvas_mod.pad_canvas(rgba, canvas_mod.profile_for("jump"))
    assert green_majority["key"] == "magenta"


def test_pad_canvas_transparent_white_keeps_the_corner_colour_padding() -> None:
    rgba = Image.new("RGBA", SIZE, (*IVORY, 0))
    rgba.paste((*SUBJECT, 255), SUBJECT_BOX)
    out, rep = canvas_mod.pad_canvas(rgba, canvas_mod.profile_for("jump"), key="white")
    assert rep["key"] is None and rep["key_rgb"] == list(IVORY) and rep["normalized_px"] == 0
    assert _corners(out) == [IVORY] * 4


@pytest.mark.parametrize("key", ["green", "white"])
def test_pad_canvas_transparent_target_key_takes_precedence(key: str) -> None:
    rgba = Image.new("RGBA", SIZE, (*IVORY, 0))
    rgba.paste((*SUBJECT, 255), SUBJECT_BOX)
    out, rep = canvas_mod.pad_canvas(rgba, canvas_mod.profile_for("jump"), key=key, target_key="magenta")
    assert rep["key"] == "magenta" and rep["rekeyed_from"] == "transparent"
    assert _corners(out) == [MAGENTA] * 4


@pytest.mark.parametrize("key,alpha,target,fill", [
    ("magenta", 0, "magenta", MAGENTA),
    ("white", 0, None, IVORY),
    ("auto", 255, None, IVORY),
    ("green", 255, None, IVORY),
])
def test_video_set_passes_canvas_key_for_the_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 key, alpha, target, fill) -> None:
    rgba = Image.new("RGBA", SIZE, (*IVORY, alpha))
    rgba.paste((*SUBJECT, 255), SUBJECT_BOX)
    still = tmp_path / "still.png"
    rgba.save(still)
    root = tmp_path / "set"
    seen_keys = []
    actual_run_canvas = canvas_mod.run_canvas

    def record_canvas(*args, **kwargs):
        seen_keys.append(kwargs.get("target_key"))
        return actual_run_canvas(*args, **kwargs)

    monkeypatch.setenv(higgsfield_video.PROVIDER_ENV, "grok")
    monkeypatch.setattr(batch_mod.canvas_mod, "run_canvas", record_canvas)
    monkeypatch.setattr(batch_mod, "run_video_cli", lambda *args, **kwargs: 1)
    assert batch_mod.main(["--base", f"front={still}", "--states", "jump", "--out-dir", str(root), "--key", key]) == 1
    assert seen_keys == [target]
    with Image.open(root / "front-jump" / "canvas.png") as canvas:
        assert _corners(canvas) == [fill] * 4


def test_pad_canvas_bottom_pad_reserves_pure_key_margin_below_still(tmp_path: Path) -> None:
    still = Image.open(_still(tmp_path, GREEN, "bpad.png"))
    out, rep = canvas_mod.pad_canvas(still, canvas_mod.profile_for("attack"), target_key="magenta", bottom_pad=0.14)
    w, h = out.size
    ox, oy = rep["offset"]
    bottom_px = h - (oy + SIZE[1])
    assert rep["bottom_pad"] == 0.14
    assert bottom_px == round(h * 0.14)
    assert oy >= round(h * rep["headroom"]) - 1
    # Bottom band is pure magenta
    band = np.array(out)[oy + SIZE[1]:, :]
    assert (band == MAGENTA).all()
    with pytest.raises(SystemExit, match="--bottom-pad"):
        canvas_mod.pad_canvas(still, canvas_mod.profile_for("attack"), bottom_pad=0.5)
    with pytest.raises(SystemExit, match="--bottom-pad"):
        canvas_mod.pad_canvas(still, canvas_mod.profile_for("attack"), fit="tight", bottom_pad=0.1)
