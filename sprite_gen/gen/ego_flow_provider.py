# SPDX-License-Identifier: Apache-2.0
"""Image generation through the ego-flow CLI."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from . import ego_flow
from .base import PROVIDER_EGO_FLOW, TRANSPARENCY_CHROMA, GenRequest, ProviderRun, publish_png
from .higgsfield_video import _nearest_aspect_ratio

DEFAULT_MODEL = "nano-2.1"
MODEL_ENV = "SPRITE_GEN_EGO_FLOW_IMAGE_MODEL"
TIMEOUT_SECONDS = 600
ASPECT_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16")
SUPPORTED_THINKING = ("low", "medium", "high")

# Model names and limits from ego-flow/src/schema.mjs.
IMAGE_MODELS = {
    "nano-2.1": {"aliases": ("nano banana 2.1", "nano2", "beluga"), "max_refs": 10, "thinking": True},
    "nano-pro": {"aliases": ("nano banana pro", "pro"), "max_refs": 10, "thinking": False},
    "nano-2-lite": {"aliases": ("nano banana 2 lite", "lite"), "max_refs": 10, "thinking": False},
}


def model_for(request: GenRequest) -> str:
    chosen = (request.model or "").strip() or os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL
    name = chosen.lower()
    for model, config in IMAGE_MODELS.items():
        if name == model or name in config["aliases"]:
            return model
    raise SystemExit(f"ego-flow-gen: unsupported model {chosen!r}; expected one of {', '.join(IMAGE_MODELS)}")


def spec_for(request: GenRequest) -> dict[str, Any]:
    if not request.prompt.strip():
        raise SystemExit("ego-flow-gen: empty prompt")
    if request.native_alpha:
        raise SystemExit("ego-flow-gen: ego-flow cannot return an alpha channel; use --alpha-mode chroma")
    if request.resolution is not None:
        raise SystemExit("ego-flow-gen: ego-flow does not support --resolution")

    model = model_for(request)
    config = IMAGE_MODELS[model]
    quality = request.quality
    if quality in (None, "auto"):
        thinking = "low" if config["thinking"] else None
    else:
        if quality not in SUPPORTED_THINKING:
            raise SystemExit(f"ego-flow-gen: unsupported quality {quality!r}; "
                             f"expected one of {', '.join(SUPPORTED_THINKING)}")
        if not config["thinking"]:
            raise SystemExit(f"ego-flow-gen: {model} does not support --thinking (--quality)")
        thinking = quality

    if len(request.refs) > config["max_refs"]:
        raise SystemExit(f"ego-flow-gen: at most {config['max_refs']} --ref images, got {len(request.refs)}")
    refs = tuple(Path(ref).expanduser().resolve() for ref in request.refs)
    aspect = request.aspect_ratio
    if not aspect or aspect == "auto":
        aspect = _nearest_aspect_ratio(refs[-1] if refs else None, ASPECT_RATIOS, default="1:1")
    elif aspect not in ASPECT_RATIOS:
        raise SystemExit(f"ego-flow-gen: --aspect-ratio must be one of {', '.join(ASPECT_RATIOS)}, got {aspect!r}")
    return {"prompt": request.prompt, "model": model, "aspect": aspect, "thinking": thinking, "refs": refs}


def build_batch_task(task_id: str, request: GenRequest, out_path: Path) -> dict[str, Any]:
    spec = spec_for(request)
    refs = spec.pop("refs")
    thinking = spec.pop("thinking")
    task = {"id": task_id, "type": "image", **spec, "out": str(Path(out_path).expanduser().resolve())}
    if refs:
        task["refs"] = [str(ref) for ref in refs]
    if thinking is not None:
        task["thinking"] = thinking
    return task


class EgoFlowProvider:
    name = PROVIDER_EGO_FLOW
    transparency = TRANSPARENCY_CHROMA

    def inspect_facing(self, path: Path, workdir: Path) -> tuple[str, dict]:
        from .facing_vision import claude_inspect
        return claude_inspect(path)

    def inspect_image(self, path: Path, workdir: Path, prompt: str, *, label: str = "vision check") -> tuple[str, dict]:
        from .facing_vision import claude_inspect
        return claude_inspect(path, prompt=prompt, label=label)

    def generate(self, request: GenRequest, workdir: Path) -> ProviderRun:
        spec = spec_for(request)
        started = time.monotonic()
        data, meta = ego_flow.run_image(out=workdir / "ego-flow-output.img", timeout=TIMEOUT_SECONDS, **spec)
        publish_png(data, request.raw, label="ego-flow-gen")
        extra = {**meta, "aspect_ratio": spec["aspect"]}
        if spec["thinking"] is not None:
            extra.update(thinking=spec["thinking"], quality=spec["thinking"])
        return ProviderRun(provider=self.name, elapsed_seconds=time.monotonic() - started,
                           model=spec["model"], extra=extra)
