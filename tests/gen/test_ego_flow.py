# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the Google Flow CLI adapter and its sprite-gen entry points."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from sprite_gen import cli, gen
from sprite_gen.effects import interpolate
from sprite_gen.gen import ego_flow, ego_flow_provider, ego_flow_video, higgsfield_video, video
from sprite_gen.gen.base import EGO_FLOW_NOTICE_WORDS, CodexUnavailableAsk, GenRequest, codex_unavailable_question
from sprite_gen.serve import serve_curation
from sprite_gen.video import batch, framing_guard
from sprite_gen.workflow import access, catalog, guide

PROJECT = "12345678-1234-1234-1234-123456789abc"
OTHER_PROJECT = "87654321-4321-4321-4321-abcdef123456"
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 12
OMNI_SILENT_PROMPT = (
    "Completely silent video with no audio, no voice, no sound effects, and no music. "
    "Maintain the exact facing direction throughout with no turning around or horizontal flipping. "
    "No extra particles, no glowing shapes, no flashes, no motion lines, no floating graphics, "
    "and no added objects of any kind."
)
OMNI_REFERENCE_HOLD_PROMPT = (
    "Starting directly from the exact pose and framing shown in the reference image, "
    "hold the final pose completely motionless during the final second with zero wind "
    "and zero residual sway in hair, capes, sleeves, or fabric."
)


@pytest.fixture(autouse=True)
def isolate_flow(monkeypatch, tmp_path):
    def no_spawn(*args, **kwargs):
        pytest.fail("Flow tests must mock subprocess.run")

    monkeypatch.setattr(ego_flow.subprocess, "run", no_spawn)
    monkeypatch.setattr(ego_flow.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("SPRITE_GEN_VIDEO_PROVIDER", "grok")
    for key in ("SPRITE_GEN_EGO_FLOW_PROJECT_ID", "EGO_FLOW_PROJECT_ID", "SPRITE_GEN_EGO_FLOW_SPACE_ID",
                "SPRITE_GEN_EGO_FLOW_SPACE_NAME", "SPRITE_GEN_EGO_FLOW_KEEP_SPACE", "EGO_BROWSER_BIN",
                "SPRITE_GEN_EGO_FLOW_IMAGE_MODEL", "SPRITE_GEN_EGO_FLOW_VIDEO_MODEL"):
        monkeypatch.delenv(key, raising=False)


def still(path=None, *, size=(160, 90)):
    image = Image.new("RGB", size, (0, 255, 0))
    width, height = size
    ImageDraw.Draw(image).rectangle((width // 3, height // 4, width * 2 // 3, height * 4 // 5),
                                    fill=(150, 80, 50))
    if path is not None:
        image.save(path)
        return path
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG")
    return encoded.getvalue()


def job(task_id="one", *, model="nano-2.1", error=None):
    result = {"id": task_id, "status": "done", "model": model, "durationMs": 2500,
              "workflowIds": [f"workflow-{task_id}"], "mediaIds": [f"media-{task_id}"],
              "estimatedCredits": 4}
    if error is not None:
        result.update(status="failed", error={"code": "GENERATION_FAILED", "message": error})
    return result


def completed(command, *, jobs=(), code=0, **fields):
    report = {"ok": code == 0, "projectId": PROJECT, "spaceId": 19, "jobs": list(jobs), **fields}
    return subprocess.CompletedProcess(command, code, json.dumps(report), "")


def option(command, flag):
    return command[command.index(flag) + 1]


@pytest.fixture
def flow_cli(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[-1] == "--json"
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["capture_output"] and kwargs["encoding"] == "utf-8"
        assert not any(key.endswith("_PROJECT_ID") for key in kwargs["env"])
        model = option(command, "--model")
        data = still() if "image" in command else MP4
        out = Path(option(command, "--out"))
        out.write_bytes(data)
        return completed(command, jobs=[{**job(model=model), "outputs": [str(out)]}])

    monkeypatch.setattr(ego_flow.subprocess, "run", run)
    monkeypatch.setattr(video, "read_held", lambda clip: {"read": False, "why": "synthetic clip"})
    return calls


def test_binary_discovery_priority(tmp_path, monkeypatch):
    script = tmp_path / "custom.mjs"
    script.touch()
    entry = tmp_path / "ego-flow"
    node = tmp_path / "node"
    browser = tmp_path / "ego-browser"
    binaries = {"ego-flow": str(entry), "node": str(node), "ego-browser": str(browser)}
    monkeypatch.setattr(ego_flow.shutil, "which", binaries.get)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return completed(command)

    monkeypatch.setenv(ego_flow.BINARY_ENV, str(script))
    ego_flow.call(["status"], timeout=1, run=run, use_lock=False)
    assert calls[-1] == [str(node), str(script), "status", "--json"]
    assert ego_flow.is_available()[0]
    del binaries["node"]
    assert not ego_flow.is_available()[0]
    binaries["node"] = str(node)
    monkeypatch.setenv(ego_flow.BINARY_ENV, str(tmp_path / "custom-executable"))
    ego_flow.call(["status"], timeout=1, run=run, use_lock=False)
    assert calls[-1][0] == str(tmp_path / "custom-executable")
    monkeypatch.delenv(ego_flow.BINARY_ENV)
    ego_flow.call(["status"], timeout=1, run=run, use_lock=False)
    assert calls[-1][0] == str(entry)

    source = tmp_path / "sprite-gen" / "sprite_gen" / "gen" / "ego_flow.py"
    sibling = tmp_path / "ego-flow" / "bin" / "ego-flow.mjs"
    sibling.parent.mkdir(parents=True)
    sibling.touch()
    monkeypatch.setattr(ego_flow, "__file__", str(source))
    del binaries["ego-flow"]
    ego_flow.call(["status"], timeout=1, run=run, use_lock=False)
    assert calls[-1] == [str(node), str(sibling), "status", "--json"]
    sibling.unlink()
    ego_flow.call(["status"], timeout=1, run=run, use_lock=False)
    assert calls[-1][0] == "ego-flow"

    def missing(command, **kwargs):
        raise FileNotFoundError(command[0])

    with pytest.raises(ego_flow.EgoFlowError, match=ego_flow.BINARY_ENV):
        ego_flow.call(["status"], timeout=1, run=missing, use_lock=False)


@pytest.mark.parametrize("sprite_project,expected", [(None, PROJECT), (OTHER_PROJECT, OTHER_PROJECT)])
def test_project_id_survives_environment_filter(monkeypatch, sprite_project, expected):
    monkeypatch.setenv("EGO_FLOW_PROJECT_ID", PROJECT)
    if sprite_project:
        monkeypatch.setenv("SPRITE_GEN_EGO_FLOW_PROJECT_ID", sprite_project)
    monkeypatch.setenv("SPRITE_GEN_EGO_FLOW_SPACE_ID", "19")
    monkeypatch.setenv("SPRITE_GEN_EGO_FLOW_SPACE_NAME", "test-space")
    monkeypatch.setenv("SPRITE_GEN_EGO_FLOW_KEEP_SPACE", "YES")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert "EGO_FLOW_PROJECT_ID" not in kwargs["env"]
        assert "SPRITE_GEN_EGO_FLOW_PROJECT_ID" not in kwargs["env"]
        return completed(command)

    ego_flow.call(["image"], timeout=1, run=run, use_lock=False)
    assert option(calls[-1], "--project-id") == expected
    assert option(calls[-1], "--space-id") == "19" and option(calls[-1], "--space-name") == "test-space"
    assert "--keep-space" in calls[-1]
    for selection in (["--new-project"], ["--project-title", "fresh"]):
        ego_flow.call(["image", *selection], timeout=1, run=run, use_lock=False)
        assert "--project-id" not in calls[-1]


def test_image_cli_converts_jpeg_and_reports_flow_metadata(tmp_path, flow_cli, capsys):
    out = tmp_path / "out.png"
    report = tmp_path / "report.json"
    ref = still(tmp_path / "wide.png")
    assert cli.main(["gen", "--provider", "ego-flow", "--prompt", "a knight", "--out", str(out),
                     "--report", str(report), "--quality", "high", "--ref", str(ref)]) == 0
    call, = flow_cli
    assert option(call, "--aspect") == "16:9" and option(call, "--thinking") == "high"
    assert option(call, "--model") == "nano-2.1" and option(call, "--ref") == str(ref)
    assert option(call, "--count") == "1"
    assert f"[gen] ego-flow: nano-2.1 {EGO_FLOW_NOTICE_WORDS} (aspect=16:9" in capsys.readouterr().err
    with Image.open(out) as decoded:
        assert decoded.format == "PNG"
    data = json.loads(report.read_text())
    assert data["provider"] == "ego-flow" and data["provider_resolved_from"] == "explicit"
    assert data["extra"]["project_id"] == PROJECT
    assert data["extra"]["space_id"] == 19 and data["extra"]["auth_source"] == "ego-lite-login"
    assert data["extra"]["transport"] == "ego-flow-cli" and data["extra"]["estimated_credits"] == 4
    assert data["extra"]["workflow_id"] == "workflow-one" and data["extra"]["media_id"] == "media-one"


def test_image_default_and_alias_selection(tmp_path, flow_cli, monkeypatch):
    monkeypatch.setenv(gen.DEFAULT_PROVIDER_ENV, "ego-flow")
    assert cli.main(["gen", "--prompt", "linework", "--out", str(tmp_path / "default.png")]) == 0
    assert option(flow_cli[-1], "--model") == "nano-2.1"
    assert option(flow_cli[-1], "--aspect") == "1:1" and option(flow_cli[-1], "--thinking") == "low"
    monkeypatch.setenv(ego_flow_provider.MODEL_ENV, "Nano Banana Pro")
    request = GenRequest(prompt="p", raw=tmp_path / "pro.png", quality="auto", aspect_ratio="",
                         refs=[tmp_path / "unreadable.png"])
    result = ego_flow_provider.EgoFlowProvider().generate(request, tmp_path)
    assert result.model == "nano-pro" and "--thinking" not in flow_cli[-1]
    assert option(flow_cli[-1], "--aspect") == "1:1"


@pytest.mark.parametrize("kwargs,reason", [
    ({"quality": "xhigh"}, "quality"),
    ({"quality": "max"}, "quality"),
    ({"quality": "medium", "model": "pro"}, "thinking|quality"),
    ({"resolution": "2k"}, "resolution"),
    ({"aspect_ratio": "2:3"}, "aspect"),
    ({"native_alpha": True}, "alpha-mode chroma"),
    ({"refs": [Path("ref.png")] * 11}, "10"),
    ({"model": "unknown"}, "model"),
])
def test_invalid_image_options_fail_before_subprocess(tmp_path, flow_cli, kwargs, reason):
    request = GenRequest(prompt="p", raw=tmp_path / "out.png", **kwargs)
    with pytest.raises(SystemExit, match=reason):
        ego_flow_provider.EgoFlowProvider().generate(request, tmp_path)
    assert flow_cli == [] and not request.raw.exists()


@pytest.mark.parametrize("code,fields,parts", [
    (2, {"authRequired": True}, ("ego-lite", "Google Flow", "19")),
    (1, {"jobs": [job(error="synthetic refusal")]},
     ("GENERATION_FAILED", "synthetic refusal", PROJECT, "workflow-one", "media-one")),
])
def test_single_task_errors_preserve_diagnostics_and_never_retry(tmp_path, code, fields, parts):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return completed(command, **({"jobs": (), "code": code} | fields))

    with pytest.raises(ego_flow.EgoFlowError) as error:
        ego_flow.run_image(prompt="p", out=tmp_path / "out.img", model="nano-2.1", aspect="1:1", run=run)
    assert all(part in str(error.value) for part in parts)
    assert len(calls) == 1


@pytest.mark.parametrize("with_project", [False, True])
def test_transport_batch_returns_partial_report(tmp_path, monkeypatch, with_project):
    tasks = [{"id": ident, "type": "image", "prompt": "p", "out": str(tmp_path / f"{ident}.img")}
             for ident in ("one", "two")]
    if with_project:
        monkeypatch.setenv("EGO_FLOW_PROJECT_ID", PROJECT)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        manifest = json.loads(Path(command[2]).read_text())
        assert manifest["tasks"] == tasks
        assert option(command, "--concurrency") == "2" and option(command, "--stagger-ms") == "170"
        if with_project:
            assert option(command, "--project-id") == PROJECT and "projectTitle" not in manifest
        else:
            assert manifest["projectTitle"] == "fresh" and "--project-id" not in command
        return completed(command, jobs=[job("one"), job("two", error="synthetic refusal")], code=1)

    report = ego_flow.run_batch(tasks, concurrency=2, stagger_ms=170, project_title="fresh", run=run)
    assert [row["status"] for row in report["jobs"]] == ["done", "failed"]
    assert len(calls) == 1 and not Path(calls[0][2]).exists()


def test_transport_batch_uses_default_pacing(tmp_path):
    def run(command, **kwargs):
        assert option(command, "--concurrency") == "2"
        assert option(command, "--stagger-ms") == "10000"
        return completed(command, jobs=[job()])

    report = ego_flow.run_batch([{"id": "one", "out": tmp_path / "out.img"}], run=run)
    assert report["jobs"][0]["status"] == "done"


@pytest.mark.parametrize("response,reason", [
    ({"code": 2, "authRequired": True}, "ego-lite"),
    ({"code": 1, "error": {"message": "global stop"}}, "global stop"),
    (None, "invalid JSON"),
])
def test_transport_batch_rejects_global_failures(tmp_path, response, reason):
    def run(command, **kwargs):
        if response is None:
            return subprocess.CompletedProcess(command, 1, "garbled report", "")
        return completed(command, jobs=[job()], **response)

    with pytest.raises(ego_flow.EgoFlowError, match=reason):
        ego_flow.run_batch([{"id": "one", "out": tmp_path / "out.img"}], run=run)


@pytest.mark.parametrize("mode", ["first", "pair", "references"])
def test_video_cli_maps_flow_modes_and_preserves_verified_clip_on_guard_error(
    tmp_path, monkeypatch, flow_cli, capsys, mode,
):
    first = still(tmp_path / "start.png", size=(96, 96))
    end = still(tmp_path / "end.png", size=(96, 96))
    output = tmp_path / "clip.mp4"
    report = tmp_path / "clip.report.json"
    inputs = ["--reference", str(first)] if mode == "references" else ["--image", str(first)]
    if mode == "pair":
        inputs += ["--last-frame", str(end)]

    def guard(clip, image):
        assert clip.read_bytes() == MP4 and image == first
        raise RuntimeError("synthetic framing failure")

    monkeypatch.setattr(framing_guard, "check_first_frame_scale", guard)
    assert cli.main(["video", "--provider", "ego-flow", "--prompt", "motion", "--duration", "2",
                     "--no-audio", "--resolution", "360p", "--out", str(output), "--report", str(report), *inputs]) == 0
    call, = flow_cli
    assert option(call, "--model") == "omni-1.2" and option(call, "--duration") == "3"
    assert option(call, "--aspect") == "16:9" and option(call, "--resolution") == "360p"
    assert ("--start-frame" in call) == (mode != "references")
    assert ("--end-frame" in call) == (mode == "pair")
    assert ("--ref" in call) == (mode == "references")
    err = capsys.readouterr().err
    assert "duration 2s raised to minimum 3s" in err
    assert f"[video] ego-flow: omni-1.2 {EGO_FLOW_NOTICE_WORDS} (3s, aspect=16:9" in err
    data = json.loads(report.read_text())
    assert data["provider"] == "ego-flow" and data["request_id"] == "workflow-one"
    assert data["auth_source"] == "ego-lite-login" and data["extra"]["project_id"] == PROJECT
    assert data["prompt"] == option(call, "--prompt")
    expected_prompt = f"motion {OMNI_SILENT_PROMPT}"
    if mode == "references":
        expected_prompt += f" {OMNI_REFERENCE_HOLD_PROMPT}"
    assert data["prompt"] == expected_prompt
    if mode != "references":
        assert "synthetic framing failure" in err and "framing_guard" in data["extra"]
    assert output.read_bytes() == MP4


def test_video_model_env_resolution_and_explicit_alias(tmp_path, monkeypatch, flow_cli):
    first = still(tmp_path / "start.png", size=(90, 160))
    monkeypatch.setenv("SPRITE_GEN_VIDEO_PROVIDER", "ego-flow")
    monkeypatch.setenv(ego_flow_video.MODEL_ENV, "veo 3.1 - fast")
    argv = ["video", "--image", str(first), "--prompt", "motion", "--out", str(tmp_path / "clip.mp4")]
    monkeypatch.setattr(framing_guard, "check_first_frame_scale", lambda *args: {"ok": True})
    assert cli.main(argv) == 0
    assert option(flow_cli[-1], "--model") == "veo-fast" and option(flow_cli[-1], "--aspect") == "9:16"
    assert "--resolution" not in flow_cli[-1]
    assert option(flow_cli[-1], "--prompt") == "motion"
    assert cli.main([*argv, "--model", "omni 1.1 flash"]) == 0
    assert option(flow_cli[-1], "--model") == "omni-1.1" and option(flow_cli[-1], "--resolution") == "720p"
    assert option(flow_cli[-1], "--aspect") == "9:16"
    assert option(flow_cli[-1], "--prompt") == f"motion {OMNI_SILENT_PROMPT}"


def test_flow_video_aspects():
    assert ego_flow_video.VIDEO_ASPECT_RATIOS == ("16:9", "9:16")


@pytest.mark.parametrize("model", ["omni-1.2", "omni-1.1"])
def test_silent_omni_prompt_adds_complete_constraints_once(model):
    prompt = "The figure raises one arm."
    adapted = ego_flow_video.adapt_prompt(prompt, model=model)
    assert adapted == f"{prompt} {OMNI_SILENT_PROMPT}"
    assert ego_flow_video.adapt_prompt(adapted, model=model) == adapted
    reference_prompt = ego_flow_video.adapt_prompt(adapted, model=model, reference_only=True)
    assert reference_prompt == f"{adapted} {OMNI_REFERENCE_HOLD_PROMPT}"
    assert ego_flow_video.adapt_prompt(reference_prompt, model=model, reference_only=True) == reference_prompt


@pytest.mark.parametrize("model,generate_audio", [
    ("omni-1.2", True), ("omni-1.1", True), ("veo-lite", False), ("veo-fast", False), ("veo-quality", False),
])
def test_audio_and_veo_prompts_are_preserved(model, generate_audio):
    prompt = "The figure raises one arm.\n"
    assert ego_flow_video.adapt_prompt(prompt, model=model, generate_audio=generate_audio, reference_only=True) == prompt


@pytest.mark.parametrize("audio_flag", ["--no-audio", "--audio"])
def test_video_cli_keeps_side_direction_and_omni_constraints(tmp_path, monkeypatch, flow_cli, audio_flag):
    first = still(tmp_path / "start.png")
    output = tmp_path / "clip.mp4"
    report = tmp_path / "clip.report.json"
    prepared = output.with_suffix(".facing.png")

    def prepare(image, target, *, facing, **kwargs):
        assert image == first and target == prepared and facing == "left"
        target.write_bytes(image.read_bytes())
        return {"requested": facing}

    monkeypatch.setattr(ego_flow_video.facing_mod, "prepare_still", prepare)
    monkeypatch.setattr(framing_guard, "check_first_frame_scale", lambda *args: {"checked": True, "passed": True})
    assert cli.main(["video", "--provider", "ego-flow", "--prompt", "motion", "--image", str(first),
                     "--direction", "side", "--facing", "left", audio_flag,
                     "--out", str(output), "--report", str(report)]) == 0
    call, = flow_cli
    assert option(call, "--start-frame") == str(prepared)
    prompt = option(call, "--prompt")
    assert "The subject stays in exact side view, facing left. No turning around." in prompt
    assert prompt.endswith(OMNI_SILENT_PROMPT) == (audio_flag == "--no-audio")
    assert json.loads(report.read_text())["prompt"] == prompt


@pytest.mark.parametrize("inputs,options,reason", [
    ("end", {}, "requires --image"),
    ("mixed", {}, "ref"),
    ("pair", {"duration": 11}, "10"),
    ("start", {"resolution": "480p"}, "720p"),
    ("start", {"resolution": "1080p"}, "720p"),
    ("start", {"model": "veo-lite", "resolution": "1080p"}, "resolution"),
    ("start", {"model": "veo-lite", "duration": 5}, "duration"),
    ("start", {"aspect_ratio": "1:1"}, "aspect"),
    ("start", {"aspect_ratio": "4:3"}, "aspect"),
    ("start", {"aspect_ratio": "3:4"}, "aspect"),
    ("start", {"aspect_ratio": "2:3"}, "aspect"),
    ("refs", {"model": "veo-quality"}, "ref"),
    ("start", {"model": "unknown"}, "model"),
])
def test_invalid_video_options_fail_before_subprocess(tmp_path, flow_cli, inputs, options, reason):
    start = still(tmp_path / "start.png")
    end = still(tmp_path / "end.png")
    request = video.VideoRequest(
        image=start if inputs in {"start", "pair", "mixed"} else None,
        last_frame=end if inputs in {"end", "pair"} else None,
        reference_images=[end] if inputs in {"refs", "mixed"} else [],
        prompt="p", out=tmp_path / "clip.mp4", **options,
    )
    with pytest.raises(SystemExit, match=reason):
        ego_flow_video.generate_video(request)
    assert flow_cli == [] and not request.out.exists()


def test_video_resume_refuses_flow_request_id(tmp_path, flow_cli):
    with pytest.raises(SystemExit, match="ego-flow does not support resuming a clip by request_id"):
        cli.main(["video-resume", "--provider", "ego-flow", "--request-id", "workflow-one",
                  "--out", str(tmp_path / "clip.mp4")])
    assert flow_cli == []


@pytest.mark.parametrize("explicit,concurrency_args,conc", [
    pytest.param(True, (), 2, id="default-pacing"),
    pytest.param(True, ("--concurrency", "3"), 3, id="explicit-concurrency"),
    pytest.param(False, ("--concurrency", "0"), 1, id="configured-provider-serial"),
])
def test_gen_set_batches_stage_and_reuses_successful_rows(
    tmp_path, monkeypatch, capsys, explicit, concurrency_args, conc,
):
    root = tmp_path / "atlas"
    states = {
        "idle": {"frames": 4, "fps": 6, "loop": True, "action": "standing"},
        "walk": {"frames": 6, "fps": 8, "loop": True, "action": "walking"},
    }
    assert cli.main(["prepare", "--out-dir", str(root), "--character-id", "flow-test",
                     "--request-json", json.dumps({"states": states})]) == 0
    still(root / "base-source.png")
    calls = []
    fail = {"walk"}
    expected_summaries = [
        f"[gen-set] ego-flow: submitting 2 row(s) via ego-flow batch (concurrency={conc}): idle, walk",
        f"[gen-set] ego-flow: submitting 1 row(s) via ego-flow batch (concurrency={conc}): walk",
    ]

    def run(command, **kwargs):
        assert expected_summaries[len(calls)] in capsys.readouterr().err.splitlines()
        assert option(command, "--concurrency") == str(conc)
        assert option(command, "--stagger-ms") == "10000"
        manifest = json.loads(Path(option(command, "batch")).read_text(encoding="utf-8"))
        assert "projectTitle" not in manifest
        tasks = manifest["tasks"]
        calls.append(tasks)
        reports = []
        for task in reversed(tasks):
            assert task["type"] == "image" and task["model"] == "nano-2.1"
            assert all(Path(ref).is_file() for ref in task["refs"])
            Path(task["out"]).write_bytes(still())
            error = "synthetic row refusal" if task["id"] in fail else None
            reports.append(job(task["id"], error=error))
        return completed(command, jobs=reports, code=int(bool(fail)))

    monkeypatch.setattr(ego_flow.subprocess, "run", run)
    if not explicit:
        monkeypatch.setenv(gen.DEFAULT_PROVIDER_ENV, "ego-flow")
    argv = ["gen-set", "--run-dir", str(root), *concurrency_args]
    if explicit:
        argv += ["--provider", "ego-flow"]
    assert cli.main(argv) == 1
    assert len(calls) == 1 and {task["id"] for task in calls[0]} == {"idle", "walk"}
    reports = root / "reports" / "gen-set"
    image = root / "raw" / "idle.png"
    with Image.open(image) as decoded:
        assert decoded.format == "PNG"
    assert image.read_bytes() == image.with_suffix(".png.raw.png").read_bytes()
    report = json.loads((reports / "idle.json").read_text())
    assert report["kind"] == "sprite-gen-image-report" and report["model"] == "nano-2.1"
    assert report["provider"] == "ego-flow"
    assert report["provider_resolved_from"] == ("explicit" if explicit else gen.DEFAULT_PROVIDER_ENV)
    assert report["extra"]["media_id"] == "media-idle" and report["extra"]["project_id"] == PROJECT
    assert not (root / "raw" / "walk.png").exists() and not (reports / "walk.json").exists()
    assert "synthetic row refusal" in (reports / "walk.log").read_text()
    assert not (reports / ".ego-flow-batch").exists()
    fail.clear()
    assert cli.main(argv) == 0
    assert [task["id"] for task in calls[1]] == ["walk"]
    assert cli.main(argv) == 0
    assert len(calls) == 2
    assert "ego-flow: submitting" not in capsys.readouterr().err


@pytest.fixture
def video_postprocess(monkeypatch):
    processed = []

    def read_held(clip):
        assert clip.read_bytes() == MP4
        return {"read": True, "cells": 10, "poses": 9, "held_runs": [{"start": 3, "length": 2}]}

    def frames(clip, out, **kwargs):
        assert clip.read_bytes() == MP4
        report = json.loads((clip.parent / "clip.report.json").read_text())
        assert report["provider"] == "ego-flow"
        processed.append(("frames", clip.parent.name))
        return {"fps": 24, "frames": 10, "alpha_zero_pct_min": 50, "alpha_zero_pct_max": 60,
                "keyed_dir": str(out)}

    def loop(frames_dir, out, **kwargs):
        processed.append(("loop", out.parent.name))
        return {"cycle": {"length": 10, "period_global": 10, "ratio": 0.2}, "resampled_seam_ratio": 0.2,
                "held_fill": {"cells": 10, "poses": 10, "held_runs": [], "made": [],
                              "before": {"cells": 10, "poses": 10, "held_runs": []}},
                "n_out": 10, "gif": {"file": "loop.gif"}, "webp": {"file": "loop.webp"},
                "strip": {"path": "strip.png"}}

    monkeypatch.setattr(batch.frames_mod, "run_frames", frames)
    monkeypatch.setattr(batch.loop_mod, "run_loop", loop)
    monkeypatch.setattr(video, "read_held", read_held)
    monkeypatch.setattr(framing_guard, "check_first_frame_scale", lambda *args: {"checked": True, "passed": True})
    return processed


@pytest.mark.parametrize("pacing_args,conc,stagger_ms", [
    pytest.param((), 2, 10000, id="default-pacing"),
    pytest.param(("--concurrency", "3", "--start-gap", "0.125"), 3, 125, id="explicit-pacing"),
])
def test_video_set_batches_clips_and_retries_only_missing_items(
    tmp_path, monkeypatch, capsys, video_postprocess, pacing_args, conc, stagger_ms,
):
    root = tmp_path / "set"
    first = still(tmp_path / "base.png")
    end = tmp_path / "end.png"
    batch.canvas_mod.run_canvas(first, end, state="attack", shape=None, facing="right", headroom=None,
                                lead=None, view="front", fit="state", report_path=None)
    calls = []
    fail = {"front-idle"}
    canvas_calls = []
    real_canvas = batch.canvas_mod.run_canvas
    pacing = f"concurrency={conc}, stagger={stagger_ms / 1000:g}s"
    expected_summaries = [
        "[video-set] ego-flow: submitting 2 clip(s) via ego-flow batch "
        f"({pacing}): front-idle, front-attack",
        f"[video-set] ego-flow: submitting 1 clip(s) via ego-flow batch ({pacing}): front-idle",
    ]

    def canvas(source, out, **kwargs):
        canvas_calls.append(out.parent.name)
        return real_canvas(source, out, **kwargs)

    def run(command, **kwargs):
        assert expected_summaries[len(calls)] in capsys.readouterr().err.splitlines()
        assert option(command, "--concurrency") == str(conc)
        assert option(command, "--stagger-ms") == str(stagger_ms)
        manifest = json.loads(Path(option(command, "batch")).read_text(encoding="utf-8"))
        assert "projectTitle" not in manifest
        tasks = manifest["tasks"]
        calls.append(tasks)
        reports = []
        for task in reversed(tasks):
            assert task["type"] == "video" and Path(task["startFrame"]).is_file()
            Path(task["out"]).write_bytes(MP4)
            error = "synthetic clip refusal" if task["id"] in fail else None
            reports.append(job(task["id"], model="omni-1.2", error=error))
        return completed(command, jobs=reports, code=int(bool(fail)))

    monkeypatch.setattr(batch.canvas_mod, "run_canvas", canvas)
    monkeypatch.setattr(ego_flow.subprocess, "run", run)
    argv = ["video-set", "--provider", "ego-flow", "--base", f"front={first}", "--states", "idle,attack",
            "--out-dir", str(root), *pacing_args, "--key", "green",
            "--play", "attack=once-hold", "--end-frame", f"front-attack={end}"]
    assert cli.main(argv) == 1
    assert higgsfield_video.video_provider() == "grok"
    tasks = calls[0]
    assert {task["id"] for task in tasks} == {"front-idle", "front-attack"}
    attack = next(task for task in tasks if task["id"] == "front-attack")
    attack_dir = root / "front-attack"
    assert attack["startFrame"] == str(attack_dir / "canvas.png")
    assert attack["endFrame"] == str(end) and attack["duration"] == 3
    assert "refs" not in attack
    assert attack["prompt"].endswith(OMNI_SILENT_PROMPT)
    report = json.loads((attack_dir / "clip.report.json").read_text())
    assert report["kind"] == "sprite-gen-video-report" and report["prompt"] == attack["prompt"]
    assert report["mode"] == video.MODE_FIRST_LAST
    assert report["inputs"] == {"image": attack["startFrame"], "last_frame": str(end)}
    assert report["end_frame_sha256"] == hashlib.sha256(end.read_bytes()).hexdigest()
    assert report["extra"]["workflow_id"] == "workflow-front-attack"
    assert report["auth_source"] == "ego-lite-login"
    assert report["held"] == {"read": True, "cells": 10, "poses": 9, "held_runs": [{"start": 3, "length": 2}]}
    assert json.loads((attack_dir / "clip.log").read_text(encoding="utf-8"))["held"] == report["held"]
    assert "video-set: warning: clip.mp4 shows one picture on frames 3-4" in capsys.readouterr().err
    idle_dir = root / "front-idle"
    assert not (idle_dir / "clip.mp4").exists() and not (idle_dir / "clip.report.json").exists()
    assert "synthetic clip refusal" in (idle_dir / "clip.log").read_text()
    assert video_postprocess == [("frames", "front-attack"), ("loop", "front-attack")]
    assert sorted(canvas_calls) == ["front-attack", "front-idle"]
    assert not list(root.glob("*/.ego-flow-clip.mp4"))

    fail.clear()
    assert cli.main(argv) == 0
    assert [task["id"] for task in calls[1]] == ["front-idle"]
    report = json.loads((root / "set.report.json").read_text())
    reused = next(item for item in report["items"] if item["item"] == "front-attack")
    assert reused["clip"]["reused"] and reused["ok"]
    assert canvas_calls.count("front-attack") == 1
    assert cli.main(argv) == 0 and len(calls) == 2
    assert "ego-flow: submitting" not in capsys.readouterr().err


def test_video_set_flow_default_framing_and_reference_only_clips(tmp_path, monkeypatch, video_postprocess):
    root = tmp_path / "set"
    first = still(tmp_path / "base.png", size=(96, 96))
    calls = []
    cuts = {}
    postprocess_loop = batch.loop_mod.run_loop

    def redraw(*args, **kwargs):
        pytest.fail("Default Flow walk must not request an extra still")

    def loop(frames_dir, out, **kwargs):
        cuts[out.parent.name] = kwargs["cycle_mode"]
        return postprocess_loop(frames_dir, out, **kwargs)

    def run(tasks, **kwargs):
        calls.append({task["id"]: task for task in tasks})
        for task in tasks:
            Path(task["out"]).write_bytes(MP4)
        return {"projectId": PROJECT, "jobs": [job(task["id"], model=task["model"]) for task in tasks]}

    monkeypatch.setenv(higgsfield_video.MODEL_ENV, "magi_2")
    monkeypatch.setattr(batch, "walk_start_still", redraw)
    monkeypatch.setattr(batch.loop_mod, "run_loop", loop)
    monkeypatch.setattr(ego_flow, "run_batch", run)
    hold_motion = "The figure lowers both arms and remains in its final pose."
    return_motion = "The figure raises one arm and lowers it again."
    argv = ["video-set", "--provider", "ego-flow", "--base", f"front={first}", "--out-dir", str(root),
            "--states", "idle,walk,attack,death,collapse,salute", "--play", "collapse=once-hold",
            "--motion", f"collapse={hold_motion}", "--play", "salute=once-return", "--motion", f"salute={return_motion}"]
    assert cli.main(argv) == 0
    tasks, = calls
    assert set(tasks) == {f"front-{state}" for state in ("idle", "walk", "attack", "death", "collapse", "salute")}
    set_report = json.loads((root / "set.report.json").read_text())
    summaries = {item["item"]: item["clip"] for item in set_report["items"]}
    for item, task in tasks.items():
        canvas = root / item / "canvas.png"
        canvas_report = json.loads(canvas.with_suffix(".report.json").read_text())
        report = json.loads((canvas.parent / "clip.report.json").read_text())
        assert report["prompt"] == task["prompt"]
        assert canvas_report["key_rgb"] == [0, 255, 0]
        assert canvas_report.get("bottom_pad", 0) == 0
        if item in {"front-death", "front-collapse"}:
            assert task["refs"] == [str(canvas)]
            assert summaries[item]["refs"] == task["refs"]
            assert "startFrame" not in task and "endFrame" not in task
            assert report["mode"] == video.MODE_REFERENCE
            assert report["inputs"] == {"reference_images": [str(canvas)]}
            assert task["prompt"].endswith(f"{OMNI_SILENT_PROMPT} {OMNI_REFERENCE_HOLD_PROMPT}")
        else:
            assert task["startFrame"] == task["endFrame"] == str(canvas)
            assert "refs" not in task
            assert task["prompt"].endswith(OMNI_SILENT_PROMPT)
        if item in {"front-idle", "front-walk"}:
            assert canvas_report["shape"] == "wide" and task["aspect"] == "16:9"
            width, height = canvas_report["canvas"]
            assert width == round(height * 16 / 9)
        if item == "front-attack":
            assert canvas_report["headroom"] == batch.canvas_mod.profile_for("attack").headroom
            assert batch.HOLD_TEXT["attack"] in task["prompt"]
    assert hold_motion in tasks["front-collapse"]["prompt"]
    assert batch.RETURN_TEXT in tasks["front-salute"]["prompt"]
    assert cuts["front-walk"] == "auto" and cuts["front-salute"] == "once-return"
    assert cuts["front-death"] == cuts["front-collapse"] == "once"

    monkeypatch.setenv(ego_flow_video.MODEL_ENV, "Omni 1.2 Flash")
    assert cli.main(argv) == 0
    assert len(calls) == 1
    report = json.loads((root / "set.report.json").read_text())
    assert {item["item"] for item in report["items"] if item["ok"] and item["clip"]["reused"]} == set(tasks)


def test_video_set_preparation_failure_is_isolated(tmp_path, monkeypatch, video_postprocess):
    first = still(tmp_path / "base.png")
    real_canvas = batch.canvas_mod.run_canvas

    def canvas(source, out, **kwargs):
        if out.parent.name == "front-idle":
            raise ValueError("synthetic canvas failure")
        return real_canvas(source, out, **kwargs)

    def run(tasks, **kwargs):
        task, = tasks
        assert task["id"] == "front-attack"
        Path(task["out"]).write_bytes(MP4)
        return {"projectId": PROJECT, "jobs": [job(task["id"], model="omni-1.2")]}

    monkeypatch.setenv("SPRITE_GEN_VIDEO_PROVIDER", "ego-flow")
    monkeypatch.setattr(batch.canvas_mod, "run_canvas", canvas)
    monkeypatch.setattr(ego_flow, "run_batch", run)
    result = batch.run_set(bases={"front": first}, states=["idle", "attack"], root=tmp_path / "set", character=None,
                           duration=None, resolution="720p", key="green", concurrency=2, force=False, gap=0)
    assert result["failed"] == ["front-idle"] and result["ok"] == 1
    failure = next(item for item in result["items"] if not item["ok"])
    assert "synthetic canvas failure" in failure["error"]
    assert video_postprocess == [("frames", "front-attack"), ("loop", "front-attack")]


def test_video_set_keeps_success_when_redraw_asks_about_codex(tmp_path, monkeypatch, video_postprocess):
    root = tmp_path / "set"
    first = still(tmp_path / "base.png")

    def redraw(*args, **kwargs):
        raise CodexUnavailableAsk(codex_unavailable_question("login", "synthetic missing login"))

    def run(tasks, **kwargs):
        task, = tasks
        assert task["id"] == "front-attack" and kwargs["stagger_ms"] == 0
        Path(task["out"]).write_bytes(MP4)
        return {"projectId": PROJECT, "jobs": [job(task["id"], model="omni-1.2")]}

    monkeypatch.setenv("SPRITE_GEN_VIDEO_PROVIDER", "ego-flow")
    monkeypatch.setattr(batch, "walk_start_still", redraw)
    monkeypatch.setattr(ego_flow, "run_batch", run)
    with pytest.raises(CodexUnavailableAsk) as asked:
        cli.main(["video-set", "--base", f"front={first}", "--states", "attack,walk",
                  "--out-dir", str(root), "--start-gap", "0", "--walk-start", "redraw"])
    assert asked.value.code == 75
    assert asked.value.question["choices"]["grok"] == "--still-provider grok"
    report = json.loads((root / "set.report.json").read_text())
    assert report["failed"] == ["front-walk"] and report["ok"] == 1
    assert video_postprocess == [("frames", "front-attack"), ("loop", "front-attack")]


def test_workflow_access_and_curation_provider_contract(tmp_path, monkeypatch):
    entry = str(tmp_path / "flow-cli")
    browser = str(tmp_path / "browser-cli")
    monkeypatch.setenv(ego_flow.BINARY_ENV, entry)
    monkeypatch.setenv("EGO_BROWSER_BIN", browser)
    monkeypatch.setenv(gen.DEFAULT_PROVIDER_ENV, "ego-flow")
    present = {entry, browser}
    monkeypatch.setattr(ego_flow.shutil, "which", lambda value: value if value in present else None)
    status = access.probe_access("ego-flow")
    assert status["login"] == "ready" and status["billing"] == "credits"
    assert status["subscription"] == status["quota"] == "unknown" and status["reason"]
    view = guide.guide("sprite", choices={"image_provider": "ego-flow", "motion_method": "ego-flow-video"},
                       confirmed_access=("ego-flow",))
    assert view["status"] == "ready" and view["pipeline"]["generation_provider"] == "ego-flow"
    assert view["pipeline"]["steps"] == ["video-set"]
    assert catalog.MOTION_METHODS["ego-flow-rows"]["steps"][1] == "gen-set"
    present.remove(browser)
    assert access.probe_access("ego-flow")["login"] == access.LOGIN_UNAVAILABLE
    assert serve_curation.CURATOR_PROVIDERS == interpolate.PROVIDERS
    assert serve_curation.CURATOR_PROVIDERS[0] == interpolate.DEFAULT_PROVIDER == "higgsfield"
    assert "ego-flow" in serve_curation.CURATOR_PROVIDERS
    monkeypatch.setenv("SPRITE_GEN_VIDEO_PROVIDER", "ego-flow")
    assert isinstance(batch._facing_vision(), ego_flow_provider.EgoFlowProvider)
