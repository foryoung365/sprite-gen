# SPDX-License-Identifier: Apache-2.0
"""Exercise acceptance with generated sprite strips and masks."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image, ImageDraw

from sprite_gen.qa import accept_colors, accept_lineup, accept_sprite
from sprite_gen.video import nonloop


def _json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _pose(*, top=16, bottom=93, left=36, right=74, color="#443322"):
    image = Image.new("RGBA", (110, 110))
    ImageDraw.Draw(image).rectangle((left, top, right, bottom), fill=color)
    return image


def _walk(index, *, repeated_foot=False, bob=True):
    offset = [0, 1, 2, 1, 0, 1, 2, 1][index]
    top = offset if bob else 0
    frame = _pose(top=16 + top, bottom=59, color="#223344")
    draw = ImageDraw.Draw(frame)
    draw.rectangle((44, 27 + top, 66, 48 + top), fill="#ddccaa")
    left = [0, 0, 0, 0, 12, 14, 17, 14][index]
    right = [14, 17, 14, 12, 0, 0, 0, 0][index]
    if repeated_foot:
        left, right = ([0, 0, 10, 10] * 2)[index], 17
    draw.rectangle((37 + offset, 56, 52 + offset, 93 - left), fill="#774433")
    draw.rectangle((59 - offset, 56, 74 - offset, 93 - right), fill="#991155")
    return frame


def _strip(directory, name, frames, **metadata):
    path = directory / f"{name}.png"
    atlas = Image.new("RGBA", (110 * len(frames), 110))
    for index, frame in enumerate(frames):
        atlas.paste(frame, (110 * index, 0))
    atlas.save(path)
    return {"path": path, "metadata": {"action": name, "cell": [110, 110], "frames": len(frames),
                                      "anchor": [55, 93], "fps": 12, **metadata}}


def _checks(spec, thresholds=None):
    checks, _ = accept_sprite.run(spec, thresholds)
    return {check["id"].split(".")[-1]: check for check in checks}


def _status(checks, key):
    return checks[key]["status"]


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "sprite_gen.cli", *map(str, args)],
                          capture_output=True, text=True, check=False)


@pytest.mark.parametrize("left, expected", [(0, "fail"), (2, "warn"), (4, "pass")])
def test_bounds_margin_and_frames(tmp_path, left, expected):
    checks = _checks(_strip(tmp_path, "gesture", [_pose(left=left)]))
    bounds = checks["bounds"]
    assert bounds["category"] == "structural"
    assert bounds["status"] == expected
    assert bounds["metrics"]["frames"][0]["margins_px"]["left"] == left
    assert bounds["metrics"]["frames"][0]["touching_edges"] == (["left"] if left == 0 else [])
    assert _status(checks, "frames") == "pass"
    empty = _checks(_strip(tmp_path, "empty", [Image.new("RGBA", (110, 110))]))
    assert _status(empty, "frames") == "fail"
    assert empty["frames"]["metrics"]["empty_frames"] == [0]


@pytest.mark.parametrize("pose, status, edges", [
    ({}, "pass", []), ({"bottom": 107}, "pass", []), ({"left": 2}, "warn", []),
    ({"left": 0}, "fail", ["left"]), ({"top": 0}, "fail", ["top"]),
    ({"right": 109}, "fail", ["right"]),
])
def test_bottom_flush_video_loop_margins(tmp_path, pose, status, edges):
    _strip(tmp_path, "gesture", [_pose(**{"bottom": 109, **pose})])
    source = _json(tmp_path / "gesture.json", {"frames": 1, "w": 110, "h": 110, "delay_ms": 80, "sample_indices": [0]})
    bounds = _checks({"source": source})["bounds"]
    assert bounds["status"] == status
    metrics = bounds["metrics"]
    assert metrics["bottom_flush"] is True
    assert metrics["frames"][0]["margins_px"] == {
        "left": pose.get("left", 36), "top": pose.get("top", 16),
        "right": 109 - pose.get("right", 74), "bottom": 109 - pose.get("bottom", 109),
    }
    assert metrics["frames"][0]["touching_edges"] == edges
    assert metrics["fail_frames"] == ([0] if status == "fail" else [])
    assert metrics["warn_frames"] == ([0] if status == "warn" else [])


def test_bottom_flush_source_descriptor_boundaries(tmp_path):
    spec = _strip(tmp_path, "gesture", [_pose(bottom=109)])
    descriptor = tmp_path / "gesture.json"
    strip = {"frames": 1, "w": 110, "h": 110, "delay_ms": 80}
    cut = {**strip, "source_cut": {"source": "clip", "start": 0, "length": 1, "samples": [0]}}
    for kind in ("once", "once-return", "lifetime"):
        playback = nonloop.metadata({"kind": kind, "start": 0, "event_frame": 0}, [0])
        source = _json(descriptor, {**cut, **playback, "kind": kind})
        bounds = _checks({"source": source})["bounds"]
        assert bounds["status"] == ("fail" if kind == "lifetime" else "pass")
        assert bounds["metrics"].get("bottom_flush", False) == (kind != "lifetime")

    for data in (strip, {**cut, "body_ref": "effect-extent"}, {**cut, "default_anchor": [55, 105]},
                 {**cut, "anchor": [55, 105]}, {**cut, "rows": ["gesture"], "cell": [110, 110], "fps": 12}):
        bounds = _checks({"source": _json(descriptor, data)})["bounds"]
        assert bounds["status"] == "fail"
        assert "bottom_flush" not in bounds["metrics"]
        assert bounds["metrics"]["frames"][0]["touching_edges"] == ["bottom"]

    source = _json(descriptor, cut)
    assert _status(_checks({"source": source, "default_anchor": {"ratio": [0.5, 0.95]}}), "bounds") == "fail"
    assert _status(_checks({"source": source, "default_anchor": {"ratio": [0.5, 1.0]}}), "bounds") == "pass"
    assert _status(_checks(spec), "bounds") == "fail"

    result = _cli("inspect-sprite", "--source", source)
    report = json.loads(result.stdout)
    bounds = next(check for check in report["checks"] if check["id"] == "sprite.bounds")
    assert bounds["status"] == "pass" and bounds["metrics"]["bottom_flush"] is True


def test_alpha_fringe_color_key_and_internal_regions(tmp_path):
    solid = _pose()
    hole, crown, fringe, key = (solid.copy() for _ in range(4))
    hole.paste((0, 0, 0, 0), (48, 29, 59, 41))
    crown.paste((123, 44, 21, 180), (48, 22, 59, 34))
    fringe.paste((10, 25, 80, 110), (12, 55, 16, 62))
    key.putpixel((55, 50), (255, 0, 255, 255))
    spec = _strip(tmp_path, "gesture", [solid, hole, crown, fringe, key])
    checks = _checks(spec)
    internal = checks["internal_transparency"]
    assert internal["status"] == "fail"
    assert [row["status"] for row in internal["metrics"]["frames"]] == ["pass", "fail", "fail", "pass", "pass"]
    assert internal["metrics"]["frames"][1]["fully_transparent_px"] == 132
    assert internal["metrics"]["frames"][2]["semitransparent_px"] == 132
    assert _status(checks, "alpha_fringe") == "fail"
    assert _status(checks, "color_key") == "fail"
    good = _checks(_strip(tmp_path, "gesture", [solid]))
    assert {_status(good, key) for key in ("alpha_fringe", "color_key", "internal_transparency")} == {"pass"}
    spec = _strip(tmp_path, "gesture", [solid, hole, crown], internal_transparency_exemptions=[
        {"frame": 1, "box": [48, 29, 59, 41], "reason": "Open inset"},
        {"frame": 2, "box": [48, 22, 59, 34], "reason": "Translucent trim"},
    ])
    internal = _checks(spec)["internal_transparency"]
    assert internal["status"] == "pass"
    assert [row["raw_area_px"] for row in internal["metrics"]["frames"]] == [0, 132, 132]
    assert [row["exempted_area_px"] for row in internal["metrics"]["frames"]] == [0, 132, 132]
    spec["metadata"]["internal_transparency_exemptions"][0]["box"] = [0, 0, 110, 110]
    with pytest.raises(ValueError, match="must cover less than half"):
        _checks(spec)


def test_gait_body_bob_and_baseline(tmp_path):
    good = _checks(_strip(tmp_path, "move", [_walk(i) for i in range(8)], view="back"))
    assert {check["status"] for check in good.values()} == {"pass"}
    assert good["gait"]["metrics"]["touchdowns"] == [{"frame": 0, "sides": ["left"]}, {"frame": 4, "sides": ["right"]}]
    bad = _checks(_strip(tmp_path, "move", [_walk(i, repeated_foot=True, bob=False) for i in range(8)]))
    gait = bad["gait"]
    assert gait["status"] == "fail" and not gait["metrics"]["alternating"]
    assert [event["sides"] for event in gait["metrics"]["touchdowns"]] == [["left"], ["left"]]
    assert _status(bad, "body_bob") == "fail"
    wrong_y = _checks(_strip(tmp_path, "hit", [_pose(bottom=84)]))
    assert _status(wrong_y, "ground_baseline") == "fail"
    assert _status(_checks(_strip(tmp_path, "hit", [_pose()])), "ground_baseline") == "pass"


def test_height_span_attack_and_ko(tmp_path):
    heights = _checks(_strip(tmp_path, "idle_alt", [_pose(), _pose(top=30), _pose(top=17)]))
    assert _status(heights, "height") == _status(heights, "height_span") == "fail"
    attack = _checks(_strip(tmp_path, "attack_thrust", [_pose(), _pose(right=98), _pose(right=77), _pose()],
                            loop=False))
    assert _status(attack, "attack_extension") == "pass"
    assert attack["attack_extension"]["metrics"]["peak_frame"] == 1
    bad = _checks(_strip(tmp_path, "attack_thrust", [_pose()] * 4, loop=False))
    assert _status(bad, "attack_extension") == "fail"
    for final_top, expected in [(24, "fail"), (40, "warn"), (55, "pass")]:
        points = [_pose(), _pose(top=32), _pose(top=final_top)]
        spec = _strip(tmp_path, "defeat", points, hold_last=True)
        assert _status(_checks(spec), "ko_terminal") == expected
    spec["metadata"]["hold_last"] = False
    assert _status(_checks(spec), "ko_terminal") == "fail"


@pytest.mark.parametrize("body_plan, expected", [
    ("biped", "fail"), ("quadruped", "fail"), ("legless", "warn"), ("tracked", "warn"),
])
def test_tall_ko_must_stop_to_relax_height(tmp_path, body_plan, expected):
    terminal = _pose(top=24)
    spec = _strip(tmp_path, "ko", [_pose(), terminal, terminal], body_plan=body_plan)
    check = _checks(spec)["ko_terminal"]
    assert check["status"] == expected
    assert check["metrics"]["end_height_ratio"] > check["metrics"]["warn_limit"]
    assert check["metrics"]["stopped"] == (expected == "warn")
    assert check["metrics"].get("height_relaxed_for_body_plan") == (body_plan if expected == "warn" else None)

    spec["metadata"]["hold_last"] = True
    check = _checks(spec)["ko_terminal"]
    assert check["status"] == expected and check["metrics"]["stopped"] is True

    spec["metadata"]["loop"] = True
    check = _checks(spec)["ko_terminal"]
    assert check["status"] == "fail" and check["metrics"]["stopped"] is False
    assert "height_relaxed_for_body_plan" not in check["metrics"]

    moving = _pose(top=24, left=15, right=59, color="#e4d0c0")
    spec = _strip(tmp_path, "ko", [_pose(), terminal, moving], body_plan=body_plan)
    check = _checks(spec)["ko_terminal"]
    assert check["status"] == "fail" and check["metrics"]["stopped"] is False
    assert "height_relaxed_for_body_plan" not in check["metrics"]


@pytest.mark.parametrize("action", ["idle", "move"])
@pytest.mark.parametrize("body_plan, expected", [
    ("biped", "fail"), ("quadruped", "fail"), ("flying", "fail"), ("hovering", "fail"),
    ("legless", "warn"), ("tracked", "warn"), ("wheeled", "warn"), ("stationary", "warn"),
])
def test_flat_body_bob_verdict_depends_on_body_plan(tmp_path, action, body_plan, expected):
    shifted = _pose(left=39, right=77)
    flat = _checks(_strip(tmp_path, action, [_pose(), shifted], body_plan=body_plan))["body_bob"]
    assert flat["status"] == expected
    assert flat["metrics"]["travel_px"] == 0
    assert flat["metrics"].get("relaxed_for_body_plan") == (body_plan if expected == "warn" else None)
    bobbing = _checks(_strip(tmp_path, action, [_pose(), _pose(top=18)], body_plan=body_plan))["body_bob"]
    assert bobbing["status"] == "pass"
    assert "relaxed_for_body_plan" not in bobbing["metrics"]


def test_frame_jump_loop_seam_and_stillness(tmp_path):
    def shifted(offsets):
        return [_pose(left=20 + x, right=59 + x, color="#111111") for x in offsets]

    smooth = _checks(_strip(tmp_path, "cycle", shifted([0, 2, 4, 6, 8, 6, 4, 2]), loop=True))
    for key in ("frame_jump", "loop_seam", "repeated_frames", "stillness"):
        assert _status(smooth, key) == "pass"
    spec = _strip(tmp_path, "cycle", shifted([0, 1, 2, 3, 4, 20, 16, 12, 8, 4]), loop=True)
    bad = _checks(spec)["frame_jump"]
    assert bad["status"] == "fail" and bad["metrics"]["jumps"][0]["step"] == [4, 5]
    assert _status(_checks(spec, {"sprite_frame_jump_min_delta": 255}), "frame_jump") == "warn"
    spec["metadata"]["loop"] = False
    assert _status(_checks(spec), "frame_jump") == "pass"
    seam = _checks(_strip(tmp_path, "cycle", shifted(list(range(0, 16, 2))), loop=True))
    assert _status(seam, "loop_seam") == "fail"
    assert _status(seam, "frame_jump") == "pass"
    still = _checks(_strip(tmp_path, "cycle", [_pose()] * 4, loop=True))
    assert {_status(still, key) for key in ("repeated_frames", "stillness")} == {"fail"}


def test_source_image_request_and_reports(tmp_path):
    spec = _strip(tmp_path, "move", [_walk(i) for i in range(8)], view="back")
    meta = _json(tmp_path / "metadata.json", spec["metadata"])
    source = _json(tmp_path / "move.json", {**spec["metadata"], "rows": ["move"]})
    request = _json(tmp_path / "request.json", {**spec, "path": str(spec["path"])})
    reports = []
    output = tmp_path / "reports" / "accept.json"
    for args in (("--image", spec["path"], "--metadata", meta), ("--source", source, "--state", "move"),
                 ("--request", request)):
        result = _cli("inspect-sprite", *args, "--out", output, "--evidence-dir", tmp_path / "evidence")
        assert result.returncode == 0, result.stderr or output.read_text()
        assert not result.stdout
        report = json.loads(output.read_text())
        assert report["schema_version"] == 1 and report["exit_code"] == 0
        assert report["source"]["reference_height_source"] == {"move": "action_first_frame"}
        assert len(report["evidence"]) == 1 and (output.parent / report["evidence"][0]).is_file()
        reports.append([{key: value for key, value in check.items() if key != "paths"} for check in report["checks"]])
    assert reports[0] == reports[1] == reports[2]

    limits = _json(tmp_path / "limits.json", {
        "sprite_min_margin_px": {"value": 20, "basis": "Synthetic fixture tolerance."},
        "unrelated_limit": {"value": 9},
    })
    result = _cli("inspect-sprite", "--request", request, "--thresholds", limits)
    assert result.returncode == 1
    warning = json.loads(result.stdout)
    assert warning["thresholds"]["sprite_min_margin_px"] == {"value": 20, "basis": "Synthetic fixture tolerance."}
    assert warning["ignored_threshold_keys"] == ["unrelated_limit"]
    assert warning["suggested_fix_clauses"] == {"move": ["inside-frame"]}
    failure = _cli("inspect-sprite", "--image", spec["path"], "--out", output)
    assert failure.returncode == 2
    report = json.loads(output.read_text())
    assert report["status"] == "fail" and report["error"]


def test_engine_resource_root_and_reference_precedence(tmp_path):
    project = tmp_path / "project"
    data = project / "nested" / "data"
    data.mkdir(parents=True)
    marker = project / "project.godot"
    marker.touch()
    idle = _strip(project, "idle", [_pose()] * 2)
    hit = _strip(project, "hit", [_pose(top=18)] * 2)
    meta = _json(data / "visuals.json", {
        "animations": {"idle": {}, "hit": {}},
        "units": {"fixture": {"animations": {
            "idle": {**idle["metadata"], "atlas": "res://idle.png"},
            "hit": {**hit["metadata"], "atlas": "res://hit.png"},
        }}},
    })
    args = ("inspect-sprite", "--image", "res://hit.png", "--metadata", meta, "--unit", "fixture")
    auto = json.loads(_cli(*args).stdout)
    assert auto["source"]["reference_height_source"] == {"hit": "idle_first_frame"}
    assert next(check for check in auto["checks"] if check["id"] == "sprite.height")["metrics"]["reference_height_px"] == 78
    marker.unlink()
    error = json.loads(_cli(*args).stdout)
    assert error["exit_code"] == 2 and "--res-root" in error["error"]
    explicit = json.loads(_cli(*args, "--res-root", project).stdout)
    assert explicit["checks"] == auto["checks"]
    config = _json(tmp_path / "config.json", {"res_root": str(project), "reference_height": {"hit": 90}})
    override = json.loads(_cli(*args, "--config", config, "--reference-height", 76).stdout)
    check = next(check for check in override["checks"] if check["id"] == "sprite.height")
    assert check["metrics"]["reference_height_px"] == 76


def test_asset_sources_all_states_and_anchor_defaults(tmp_path):
    spec = _strip(tmp_path, "sequence", [_walk(i) for i in range(8)])
    with Image.open(spec["path"]) as row:
        sheet = Image.new("RGBA", (row.width, row.height * 2))
        sheet.paste(row, (0, 0))
        sheet.paste(row, (0, row.height))
        sheet.save(spec["path"])
    descriptor = _json(tmp_path / "sequence.json", {"rows": ["idle", "move"], "cell": [110, 110], "frames": 8, "fps": 12})
    checks, tiles = accept_sprite.run({"source": descriptor, "default_anchor": {"ratio": [0.5, 0.85]}})
    assert [name for name, _ in tiles] == ["idle", "move"]
    frames = [check for check in checks if check["id"] == "sprite.frames"]
    assert [row["metrics"]["anchor_px"] for row in frames] == [[55, 93.5], [55, 93.5]]
    checks, _ = accept_sprite.run({"source": descriptor, "action": "move"})
    assert checks[0]["metrics"]["anchor_px"] == [55, 110]


def test_material_colors_and_lineup(tmp_path):
    idle = _strip(tmp_path, "idle", [_pose(color=(187, 191, 200, 255))])
    move = _strip(tmp_path, "move", [_pose(color=(166, 169, 182, 255))])
    mask = Image.new("L", (110, 110), 0)
    mask.paste(1, (48, 29, 59, 41))
    mask_path = tmp_path / "labels.png"
    mask.save(mask_path)
    spec = {"parts": {"trim": 1, "ignore": 0}, "actions": {
        name: {**clip["metadata"], "path": clip["path"], "mask": mask_path}
        for name, clip in (("idle", idle), ("move", move))
    }}
    checks, _ = accept_colors.run(spec, base=tmp_path)
    assert [check["status"] for check in checks] == ["pass", "warn"]
    trim = checks[1]["metrics"]["frames"][0]["parts"]["trim"]
    assert trim["delta_e00"] == pytest.approx(6.287455610574685)
    assert trim["delta_e76"] > trim["delta_e00"]
    mask.paste(1, (0, 0, 2, 2))
    mask.paste(0, (48, 29, 59, 41))
    mask.save(mask_path)
    checks, _ = accept_colors.run(spec)
    assert [check["status"] for check in checks] == ["fail", "fail"]

    lineup, _ = accept_lineup.run({"items": [{"path": idle["path"]}, {"path": move["path"]}]})
    assert lineup[0]["status"] == "fail" and lineup[0]["metrics"]["silhouette_iou"] == 1
    wide = _strip(tmp_path, "wide", [_pose(top=73, bottom=92, left=12, right=92)])
    manifest = _json(tmp_path / "lineup.json", {"items": [
        {"path": Path(idle["path"]).name, "label": "Tall"}, {"path": Path(wide["path"]).name, "label": "Wide"},
    ]})
    outcome = _cli("inspect-lineup", manifest, "--evidence-dir", tmp_path / "lineup")
    assert outcome.returncode == 0
    report = json.loads(outcome.stdout)
    assert report["checks"][0]["status"] == "pass"
    assert [tile["label"] for tile in report["evidence_tiles"]] == [
        "Tall", "Wide", "Tall (silhouette)", "Wide (silhouette)", "overview",
    ]
