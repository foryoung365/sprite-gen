# SPDX-License-Identifier: Apache-2.0
"""Offline tests for Kling 4.5 (`kling_4_5_preview`) support in higgsfield_video & video."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sprite_gen.gen import higgsfield, higgsfield_video, video

MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 48


def _still(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    Image.new("RGBA", (32, 32), (240, 200, 40, 255)).save(p)
    return p


def test_kling45_with_references_uses_image_references_only(tmp_path: Path) -> None:
    grid = _still(tmp_path, "grid.png")
    ref = _still(tmp_path, "ref.png")
    req = video.VideoRequest(
        image=grid,
        prompt="animate the 4x2 grid",
        out=tmp_path / "out.mp4",
        duration=5,
        resolution="720p",
        aspect_ratio="16:9",
        model="kling_4_5_preview",
        generate_audio=True,
        reference_images=[ref],
    )
    job = higgsfield_video.job_for(req, grid, None, [ref])
    assert job.job_type == "kling_4_5_preview"
    # 720p upgrades cleanly to 1080p; prompt_mode defaults to precision when references are present; no generate_audio
    assert job.params == {
        "prompt": "animate the 4x2 grid",
        "duration": 5,
        "resolution": "1080p",
        "aspect_ratio": "16:9",
        "prompt_mode": "precision",
    }
    assert "generate_audio" not in job.params
    assert "start-image" not in job.media
    assert "end-image" not in job.media
    assert job.media == {"image-references": [grid, ref]}


def test_kling45_respects_explicit_prompt_mode_480p_and_duration_snap(tmp_path: Path) -> None:
    ref = _still(tmp_path, "ref.png")
    req = video.VideoRequest(
        image=None,
        prompt="walk",
        out=tmp_path / "out.mp4",
        duration=9,
        resolution="480p",
        model="kling_4_5_preview",
        prompt_mode="director",
        reference_images=[ref],
    )
    job = higgsfield_video.job_for(req, None, None, [ref])
    assert job.params["resolution"] == "480p"
    assert job.params["duration"] == 10
    assert job.params["aspect_ratio"] == "auto"
    assert job.params["prompt_mode"] == "director"
    assert job.media == {"image-references": [ref]}


def test_kling45_rejects_unsupported_resolution(tmp_path: Path) -> None:
    ref = _still(tmp_path, "ref.png")
    req = video.VideoRequest(
        image=None,
        prompt="walk",
        out=tmp_path / "out.mp4",
        duration=5,
        resolution="360p",
        model="kling_4_5_preview",
        reference_images=[ref],
    )
    with pytest.raises(SystemExit, match="480p, 1080p"):
        higgsfield_video.job_for(req, None, None, [ref])


def test_kling45_refuses_last_frame_combined_with_reference(tmp_path: Path) -> None:
    grid = _still(tmp_path, "grid.png")
    end = _still(tmp_path, "end.png")
    ref = _still(tmp_path, "ref.png")
    req = video.VideoRequest(
        image=grid,
        last_frame=end,
        prompt="walk",
        out=tmp_path / "out.mp4",
        duration=5,
        resolution="1080p",
        model="kling_4_5_preview",
        reference_images=[ref],
    )
    with pytest.raises(SystemExit, match="cannot combine --reference with --last-frame"):
        higgsfield_video.job_for(req, grid, end, [ref])


def test_kling45_without_references_keeps_start_and_end_image(tmp_path: Path) -> None:
    start = _still(tmp_path, "start.png")
    end = _still(tmp_path, "end.png")
    req = video.VideoRequest(
        image=start,
        last_frame=end,
        prompt="idle",
        out=tmp_path / "out.mp4",
        duration=5,
        resolution="1080p",
        model="kling_4_5_preview",
        prompt_mode="precision",
    )
    job = higgsfield_video.job_for(req, start, end, [])
    assert job.media == {"start-image": [start], "end-image": [end]}
    assert job.params["prompt_mode"] == "precision"
    assert "generate_audio" not in job.params


def test_higgsfield_allows_1080p_with_reference_while_grok_still_blocks_it(tmp_path: Path, monkeypatch) -> None:
    grid = _still(tmp_path, "grid.png")
    ref = _still(tmp_path, "ref.png")
    out = tmp_path / "clip.mp4"

    # Grok validation must still reject 1080p + --reference
    grok_req = video.VideoRequest(
        image=grid,
        prompt="walk",
        out=out,
        duration=5,
        resolution="1080p",
        reference_images=[ref],
    )
    with pytest.raises(SystemExit, match="capped at 720p"):
        video._validate(grok_req)

    # Higgsfield generate_video must accept 1080p + --reference and submit image-references only
    seen_jobs: list[higgsfield.Job] = []

    def fake_run_job(job: higgsfield.Job, **kwargs):
        seen_jobs.append(job)
        return MP4, {
            "job_id": "job-kling45",
            "credits": 12.5,
            "auth_source": "higgsfield-login",
            "transport": "higgsfield-cli",
        }

    monkeypatch.setattr(higgsfield, "run_job", fake_run_job)
    hf_req = video.VideoRequest(
        image=grid,
        prompt="animate the 4x2 grid",
        out=out,
        duration=5,
        resolution="1080p",
        aspect_ratio="16:9",
        model="kling_4_5_preview",
        prompt_mode="precision",
        reference_images=[ref],
    )
    result = higgsfield_video.generate_video(hf_req)
    assert out.is_file() and result.model == "kling_4_5_preview"
    assert result.resolution == "1080p"
    assert len(seen_jobs) == 1
    assert seen_jobs[0].media == {"image-references": [grid.resolve(), ref.resolve()]}
    assert "start-image" not in seen_jobs[0].media
    assert "end-image" not in seen_jobs[0].media
    assert seen_jobs[0].params["prompt_mode"] == "precision"
    assert "generate_audio" not in seen_jobs[0].params


def test_cli_parser_accepts_prompt_mode(tmp_path: Path) -> None:
    parser = video._build_parser()
    args = parser.parse_args([
        "--image", str(tmp_path / "a.png"),
        "--prompt", "walk",
        "--out", str(tmp_path / "out.mp4"),
        "--model", "kling_4_5_preview",
        "--prompt-mode", "precision",
    ])
    assert args.prompt_mode == "precision"
