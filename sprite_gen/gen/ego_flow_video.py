# SPDX-License-Identifier: Apache-2.0
"""Video generation through the ego-flow CLI."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from sprite_gen.video import facing as facing_mod

from . import ego_flow, prompt_parts, video
from .base import PROVIDER_EGO_FLOW
from .ego_flow_provider import EgoFlowProvider
from .higgsfield_video import _nearest_aspect_ratio

MODEL_ENV = "SPRITE_GEN_EGO_FLOW_VIDEO_MODEL"
DEFAULT_MODEL = "omni-1.2"
VIDEO_ASPECT_RATIOS = ("16:9", "9:16")
TIMEOUT_SECONDS = 1800
_OMNI_RESOLUTIONS = ("720p", "360p")
_VEO_DURATIONS = (4, 6, 8)
_OMNI_SILENT_PROMPT = (
    "Completely silent video with no audio, no voice, no sound effects, and no music. "
    "Maintain the exact facing direction throughout with no turning around or horizontal flipping. "
    "No extra particles, no glowing shapes, no flashes, no motion lines, no floating graphics, "
    "and no added objects of any kind."
)
_OMNI_REFERENCE_HOLD_PROMPT = (
    "Starting directly from the exact pose and framing shown in the reference image, "
    "hold the final pose completely motionless during the final second with zero wind "
    "and zero residual sway in hair, capes, sleeves, or fabric."
)

# Model names and limits from ego-flow/src/schema.mjs.
VIDEO_MODELS = {
    "omni-1.2": {"name": "Omni 1.2 Flash", "max_refs": 7, "durations": tuple(range(3, 16)),
                 "resolutions": _OMNI_RESOLUTIONS, "max_frame_pair_duration": 10},
    "omni-1.1": {"name": "Omni 1.1 Flash", "max_refs": 7, "durations": (4, 6, 8, 10),
                 "resolutions": _OMNI_RESOLUTIONS},
    "veo-lite": {"name": "Veo 3.1 - Lite", "max_refs": 3, "durations": _VEO_DURATIONS},
    "veo-fast": {"name": "Veo 3.1 - Fast", "max_refs": 3, "durations": _VEO_DURATIONS},
    "veo-quality": {"name": "Veo 3.1 - Quality", "max_refs": 0, "durations": _VEO_DURATIONS},
}


def model_for(request: video.VideoRequest) -> str:
    explicit = (request.model or "").strip()
    if not explicit or explicit.lower().startswith("grok-imagine"):
        explicit = os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL
    name = explicit.lower()
    for model, config in VIDEO_MODELS.items():
        if name == model or name == config["name"].lower():
            return model
    raise SystemExit(f"video: ego-flow: unsupported model {explicit!r}; expected one of {', '.join(VIDEO_MODELS)}")


def adapt_prompt(prompt: str, *, model: str, generate_audio: bool = False, reference_only: bool = False) -> str:
    """Add the constraints for a silent Omni clip once."""
    if not model.startswith("omni-") or generate_audio:
        return prompt
    if _OMNI_SILENT_PROMPT not in prompt:
        prompt = f"{prompt} {_OMNI_SILENT_PROMPT}"
    if reference_only and _OMNI_REFERENCE_HOLD_PROMPT not in prompt:
        prompt = f"{prompt} {_OMNI_REFERENCE_HOLD_PROMPT}"
    return prompt


def spec_for(request: video.VideoRequest, image: Path | None, last_frame: Path | None,
             references: list[Path]) -> dict[str, Any]:
    model = model_for(request)
    config = VIDEO_MODELS[model]
    if last_frame is not None and image is None:
        raise SystemExit("video: ego-flow: --last-frame requires --image")
    if references and (image is not None or last_frame is not None):
        raise SystemExit("video: ego-flow: --image and --last-frame cannot be combined with --reference")
    if references and config["max_refs"] == 0:
        raise SystemExit(f"video: ego-flow: {model} does not support --reference")
    if len(references) > config["max_refs"]:
        raise SystemExit(f"video: ego-flow: {model} accepts at most {config['max_refs']} --reference images")

    durations = config["durations"]
    min_dur = min(durations)
    if type(request.duration) is not int:
        raise SystemExit(f"video: ego-flow: --duration must be an integer, got {request.duration!r}")
    duration = max(request.duration, min_dur)
    if duration not in durations:
        raise SystemExit(f"video: ego-flow: --duration for {model} must be one of "
                         f"{', '.join(map(str, durations))} seconds, got {request.duration}")
    if last_frame is not None and (limit := config.get("max_frame_pair_duration")) is not None and duration > limit:
        raise SystemExit(f"video: ego-flow: --duration for {model} with --last-frame is capped at {limit} seconds")

    resolution = request.resolution
    resolutions = config.get("resolutions")
    if resolutions:
        if resolution not in resolutions:
            raise SystemExit(f"video: ego-flow: --resolution {resolution!r} is not available for {model}; "
                             "use --resolution 720p or --resolution 360p")
    else:
        if resolution != "720p":
            raise SystemExit(f"video: ego-flow: {model} does not support --resolution; use --resolution 720p")
        resolution = None

    aspect = request.aspect_ratio
    if aspect is None:
        aspect = _nearest_aspect_ratio(image or (references[0] if references else None), VIDEO_ASPECT_RATIOS)
    elif aspect not in VIDEO_ASPECT_RATIOS:
        raise SystemExit(f"video: ego-flow: --aspect-ratio must be one of {', '.join(VIDEO_ASPECT_RATIOS)}, got {aspect!r}")
    if duration != request.duration:
        print(f"[video] ego-flow: duration {request.duration}s raised to minimum {min_dur}s for {model}", file=sys.stderr)
    prompt = adapt_prompt(request.prompt, model=model, generate_audio=request.generate_audio,
                          reference_only=bool(references and image is None and last_frame is None))
    return {"prompt": prompt, "model": model, "aspect": aspect, "duration": duration,
            "resolution": resolution, "start_frame": image, "end_frame": last_frame, "refs": tuple(references)}


def build_batch_task(task_id: str, spec: dict[str, Any], out_path: Path) -> dict[str, Any]:
    task = {key: spec[key] for key in ("prompt", "model", "aspect", "duration")}
    task.update(id=task_id, type="video", out=str(out_path.expanduser().resolve()))
    if spec["resolution"] is not None:
        task["resolution"] = spec["resolution"]
    if spec["start_frame"] is not None:
        task["startFrame"] = str(spec["start_frame"].expanduser().resolve())
    if spec["end_frame"] is not None:
        task["endFrame"] = str(spec["end_frame"].expanduser().resolve())
    if spec["refs"]:
        task["refs"] = [str(ref.expanduser().resolve()) for ref in spec["refs"]]
    return task


def _publish_mp4(data: bytes, out: Path) -> None:
    if not video._is_mp4(data):
        raise SystemExit("video: the ego-flow result is not an MP4; nothing published")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".part", delete=False) as handle:
        staged = Path(handle.name)
    try:
        staged.write_bytes(data)
        os.replace(staged, out)
    finally:
        staged.unlink(missing_ok=True)


def _check_framing(out: Path, image: Path) -> dict[str, Any]:
    from sprite_gen.video import framing_guard

    try:
        guard = framing_guard.check_first_frame_scale(out, image)
    except Exception as exc:
        print(f"[video] warning: framing_guard could not inspect {out.name}: {exc}", file=sys.stderr)
        return {"checked": False, "passed": True, "reason": f"check failed: {exc}"}
    if guard.get("checked") and guard.get("passed") is False:
        print(
            f"[video] warning: framing_guard flagged {out.name}: {guard.get('reason')} "
            "(MP4 was kept; consider regenerating or passing --allow-reframe to video-frames)",
            file=sys.stderr,
        )
    return guard


def publish_video(request: video.VideoRequest, spec: dict[str, Any], data: bytes, meta: dict[str, Any], *,
                  elapsed_seconds: float, facing: dict[str, Any] | None = None) -> video.VideoResult:
    out = request.out.expanduser().resolve()
    _publish_mp4(data, out)
    image = spec["start_frame"]
    last_frame = spec["end_frame"]
    references = spec["refs"]
    extra = {**meta, "duration_submitted": spec["duration"]}
    inputs: dict[str, Any] = {}
    if image is not None:
        extra["framing_guard"] = _check_framing(out, image)
        inputs["image"] = str(image)
    if last_frame is not None:
        inputs["last_frame"] = str(last_frame)
    if references:
        inputs["reference_images"] = [str(path) for path in references]
    return video.VideoResult(
        out=out, bytes=len(data), model=spec["model"], elapsed_seconds=elapsed_seconds, polls=0,
        request_id=meta.get("workflow_id") or meta.get("media_id") or PROVIDER_EGO_FLOW,
        auth_source=meta.get("auth_source") or PROVIDER_EGO_FLOW, provider=PROVIDER_EGO_FLOW,
        duration_requested=request.duration, image=image, prompt=spec["prompt"],
        resolution=spec["resolution"] or request.resolution, aspect_ratio=spec["aspect"],
        mode=request.mode, inputs=inputs, facing=facing, extra=extra,
    )


def generate_video(request: video.VideoRequest) -> video.VideoResult:
    video._validate(request, provider=PROVIDER_EGO_FLOW)
    out = request.out.expanduser().resolve()
    image = video._resolved(request.image)
    last_frame = video._resolved(request.last_frame)
    references = [path.expanduser().resolve() for path in request.reference_images]
    spec = spec_for(request, image, last_frame, references)
    facing_report = None
    if request.direction == "side":
        parts = video.side_view_prompt(request.prompt, request.facing)
        for line in prompt_parts.note_lines(parts):
            print(f"[video] {line}", file=sys.stderr)
        corrected = out.with_suffix(".facing.png")
        facing_report = facing_mod.prepare_still(image, corrected, facing=request.facing, fix=request.facing_fix,
                                                 vision=EgoFlowProvider())
        prompt = adapt_prompt(parts.text, model=spec["model"], generate_audio=request.generate_audio)
        spec.update(start_frame=corrected, prompt=prompt)

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="sprite-gen-ego-flow-video-") as workdir:
        data, meta = ego_flow.run_video(out=Path(workdir) / "ego-flow-output.mp4", timeout=TIMEOUT_SECONDS, **spec)
    return publish_video(request, spec, data, meta, elapsed_seconds=time.monotonic() - started, facing=facing_report)


def resume_video(request: video.ResumeRequest) -> video.VideoResult:
    raise SystemExit("video-resume: ego-flow does not support resuming a clip by request_id; check the Flow project recorded in the report")
