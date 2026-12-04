# SPDX-License-Identifier: Apache-2.0
"""Exercise the automatic acceptance stage with real exports and offline clip inputs."""

import json
from pathlib import Path

from PIL import Image
import pytest

from sprite_gen.video import batch, loop


def _frames(directory: Path, *, keyed_pixel: bool = False) -> Path:
    directory.mkdir(parents=True)
    for index, shade in enumerate([70, 90, 110, 130, 150, 130, 110, 90, 70]):
        frame = Image.new("RGBA", (36, 36))
        frame.paste((shade, 40, 60, 255), (10, 10, 26, 26))
        foot = 12 + abs(4 - index)
        frame.paste((shade, 40, 60, 255), (foot, 26, foot + 6, 30))
        if keyed_pixel and index == 3:
            frame.putpixel((15, 15), (0, 255, 0, 255))
        frame.save(directory / f"frame-{index:03d}.png")
    return directory


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_exports(output: Path, name: str) -> None:
    for suffix in ("strip.png", "strip.json", "gif", "webp"):
        assert (output / f"{name}.{suffix}").stat().st_size > 0


def _assert_evidence(summary: dict) -> dict:
    path = Path(summary["report"])
    assert path.is_absolute()
    report = _json(path)
    assert report["status"] == summary["status"]
    assert report["exit_code"] == summary["exit_code"]
    assert report["evidence"] == summary["evidence"] and summary["evidence"]
    for relative in summary["evidence"]:
        evidence = path.parent / relative
        assert evidence.parent == path.parent / "qa-evidence"
        assert evidence.is_file()
    return report


@pytest.mark.parametrize("extra", [[], ["--qa", "off"], ["--qa-strict"]], ids=["default", "off", "strict"])
def test_video_loop_qa(tmp_path, capsys, extra):
    frames = _frames(tmp_path / "keyed", keyed_pixel=True)
    output = tmp_path / "out"
    argv = [
        "--frames-dir", str(frames), "--out-dir", str(output),
        "--cycle", "fixed", "--start", "0", "--length", "8", "--min-len", "2",
        "--fill-held", "off", "--repair", "off", "--seam-max", "99", "--seam-pop-max", "off",
    ]
    if "--qa-strict" in extra:
        with pytest.raises(SystemExit) as error:
            loop.main(argv + extra)
        assert error.value.code == 2
    else:
        assert loop.main(argv + extra) == 0
    _assert_exports(output, "loop")
    assert "body_plan" not in _json(output / "loop.strip.json")
    summary = _json(output / "loop.loop.report.json")["qa"]
    if "off" in extra:
        assert summary == {"status": "skipped", "reason": "disabled by --qa off"}
        assert not (output / "loop.qa.json").exists()
        assert not (output / "qa-evidence").exists()
    else:
        assert summary["status"] == "fail"
        assert "sprite.color_key" in summary["failed_checks"]
        report = _assert_evidence(summary)
        bounds = next(row for row in report["checks"] if row["id"] == "sprite.bounds")
        assert bounds["metrics"]["bottom_flush"] is True
        assert bounds["status"] == "pass"
        stderr = capsys.readouterr().err
        assert all(word in stderr for word in ("QA FAIL", "sprite.color_key", summary["report"]))


def test_video_set_strict_finishes_all_items_and_keeps_their_qa(tmp_path, monkeypatch):
    base = tmp_path / "base.png"
    still = Image.new("RGBA", (64, 64))
    still.paste((120, 40, 60, 255), (20, 16, 44, 52))
    still.save(base)

    def offline_video(image, prompt, out, report, **kwargs):
        out.write_bytes(b"offline clip")
        report.write_text("{}")
        return 0

    def keyed_frames(clip, out_dir, **kwargs):
        keyed = _frames(out_dir / "keyed", keyed_pixel=clip.parent.name == "front-hit")
        return {"keyed_dir": str(keyed), "fps": 24, "frames": 9,
                "alpha_zero_pct_min": 70, "alpha_zero_pct_max": 70}

    monkeypatch.setattr(batch, "run_video_cli", offline_video)
    monkeypatch.setattr(batch, "_staggered_start", lambda gap: None)
    monkeypatch.setattr(batch.frames_mod, "run_frames", keyed_frames)
    config = tmp_path / "acceptance.json"
    config.write_text(json.dumps({"body_plan": "tracked", "reference_height": 20,
                                  "thresholds": {"sprite_min_margin_px": 3}}))
    output = tmp_path / "set"
    with pytest.raises(SystemExit) as error:
        batch.main([
            "--base", f"front={base}", "--states", "hit,idle", "--play", "hit=once-return",
            "--out-dir", str(output), "--concurrency", "1", "--fill-held", "off",
            "--qa-config", str(config), "--qa-strict",
        ])
    assert error.value.code == 2
    report = _json(output / "set.report.json")
    assert report["ok"] == 2 and report["failed"] == []
    assert report["qa_summary"] == {
        "passed": [], "warned": ["front-idle"], "failed": ["front-hit"], "skipped": [],
    }
    for item in report["items"]:
        name = item["item"]
        item_dir = output / name
        _assert_exports(item_dir / "loop", name)
        qa = item["loop"]["qa"]
        assert qa == _json(item_dir / "loop.report.json")["qa"]
        detail = _assert_evidence(qa)
        assert detail["thresholds"]["sprite_min_margin_px"]["value"] == 3
        assert detail["source"]["reference_height_source"] == {item["state"]: "override"}
        assert {row["action"] for row in detail["checks"]} == {item["state"]}
        notice = next(line for line in report["warnings"] if line.startswith(f"{name}: QA"))
        assert qa["report"] in notice
        if name == "front-hit":
            assert "sprite.color_key" in qa["failed_checks"] and "sprite.color_key" in notice
            assert "sprite.attack_extension" not in {row["id"] for row in detail["checks"]}
            assert "suggested --fix clauses" in notice
        else:
            bob = next(row for row in detail["checks"] if row["id"] == "sprite.body_bob")
            assert bob["metrics"]["relaxed_for_body_plan"] == "tracked"
            assert "sprite.body_bob" in qa["warned_checks"] and "sprite.body_bob" in notice
    table = (output / "table.md").read_text()
    assert "(QA FAIL: sprite.color_key" in table
    assert "(QA WARN: sprite.body_bob" in table
