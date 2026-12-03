# SPDX-License-Identifier: Apache-2.0
"""Measure the colors of locked material regions in each action frame."""

import math
from pathlib import Path

from PIL import Image

from sprite_gen._deps import np
from sprite_gen.qa.accept_common import (
    _frame_boxes, add_report_arguments, check, effective_thresholds, read_json, report_command,
    resolve_path, threshold_values, worst,
)
from sprite_gen.qa.accept_imaging import delta_e00, rgb_to_lab


def _resolve(value, base, res_root):
    return resolve_path(value, base / "manifest.json", res_root, relative=True).resolve()


def _actions(spec):
    actions = spec["actions"]
    if not isinstance(actions, dict) or not actions or any(
        not name.strip() or not isinstance(action, dict) for name, action in actions.items()
    ):
        raise ValueError("At least one named action with an atlas and mask is required")
    return actions


def _sample(sums, count):
    rgb = sums / count
    return {"pixels": count, "mean_srgb": rgb.tolist(), "lab": rgb_to_lab(rgb / 255).tolist()}


def _measure(action, base, alpha_min, parts, res_root):
    path = _resolve(action["path"], base, res_root)
    with Image.open(path) as source:
        atlas = source.convert("RGBA")
    mask_path = _resolve(action["mask"], base, res_root)
    with Image.open(mask_path) as mask:
        if mask.format != "PNG" or mask.mode not in {"L", "P"} or mask.size != atlas.size:
            raise ValueError(f"{mask_path}: expected a label PNG with atlas dimensions {atlas.size}")
        labels = np.asarray(mask)
    unknown = set(np.unique(labels)) - {0, *parts.values()}
    if unknown:
        raise ValueError(f"{mask_path}: unknown material labels {sorted(unknown)}")

    frames, tiles = [], []
    for left, top, right, bottom in _frame_boxes(atlas, action):
        clip = atlas.crop((left, top, right, bottom))
        rgba = np.asarray(clip)
        material = labels[top:bottom, left:right]
        visible = rgba[..., 3] >= alpha_min
        samples = {}
        for part, label in parts.items():
            pixels = rgba[..., :3][visible & (material == label)]
            samples[part] = (pixels.sum(axis=0), len(pixels))
        frames.append(samples)
        tiles.append(clip)
    return path, mask_path, frames, tiles


def _reference(source, measurements, parts):
    if isinstance(source, str):
        if source not in measurements:
            raise ValueError(f"Unknown reference action {source!r}")
        frames = measurements[source][2]
        samples = {}
        for part in parts:
            sums, counts = zip(*(frame[part] for frame in frames))
            count = sum(counts)
            samples[part] = _sample(np.sum(sums, axis=0), count) if count else None
        return samples

    if not isinstance(source, dict) or source.keys() != parts.keys():
        raise ValueError(f"Reference profile must provide sRGB values for {', '.join(parts)}")
    samples = {}
    for part, color in source.items():
        if not isinstance(color, list) or len(color) != 3 or any(
            type(channel) not in (int, float) or not 0 <= channel <= 255 for channel in color
        ):
            raise ValueError(f"{part}: expected an sRGB triplet with channels in 0–255")
        rgb = np.asarray(color, dtype=float)
        samples[part] = {"mean_srgb": rgb.tolist(), "lab": rgb_to_lab(rgb / 255).tolist()}
    return samples


def _compare(sample, count, reference, limit):
    if not count:
        return {"status": "fail", "pixels": 0, "error": "no visible material pixels"}
    measurement = _sample(sample, count)
    if reference is None:
        return {**measurement, "status": "fail", "error": "no reference material pixels"}
    baseline = np.asarray(reference["lab"])
    lab = np.asarray(measurement["lab"])
    delta = float(delta_e00(baseline, lab))
    return {
        **measurement, "delta_e00": delta, "delta_e76": float(np.linalg.norm(baseline - lab)),
        "status": "warn" if delta > limit else "pass",
    }


def _run(spec, thresholds, base):
    unit = spec.get("unit")
    if unit is not None and (not isinstance(unit, str) or not unit.strip()):
        raise ValueError("Unit must be a nonempty label")
    parts = spec.get("parts")
    if not isinstance(parts, dict) or not parts or any(
        not name.strip() or type(label) is not int or not 0 <= label <= 255
        for name, label in parts.items()
    ):
        raise ValueError("parts must map names to byte label values")
    parts = {name: label for name, label in parts.items() if label}
    if not parts:
        raise ValueError("parts must contain a nonzero label")
    reference = spec.get("reference", "idle")
    limit = thresholds["sprite_action_color_delta_e00_warn"]
    alpha_min = thresholds["sprite_action_color_alpha_min"]
    if type(limit) not in (int, float) or not 0 <= limit < math.inf:
        raise ValueError("sprite_action_color_delta_e00_warn must be a finite nonnegative number")
    if type(alpha_min) is not int or not 1 <= alpha_min <= 255:
        raise ValueError("sprite_action_color_alpha_min must be an integer in 1–255")
    measurements = {
        name: _measure(action, base, alpha_min, parts, spec.get("res_root"))
        for name, action in _actions(spec).items()
    }
    reference_samples = _reference(reference, measurements, parts)

    checks, tiles = [], []
    for action, (path, mask, frames, images) in measurements.items():
        rows = []
        for index, frame in enumerate(frames):
            row_parts = {
                part: _compare(*frame[part], reference_samples[part], limit)
                for part in parts
            }
            rows.append({"frame": index, "status": worst(row_parts.values()), "parts": row_parts})
        result = check("sprite.action_colors", worst(rows), "structural", action, [path], {
            "unit": unit, "action": action, "mask": str(mask),
            "reference": reference if isinstance(reference, str) else "profile",
            "reference_samples": reference_samples, "delta_e00_warn": limit,
            "alpha_min": alpha_min, "frames": rows,
        })
        result["label"] = f"{unit}/{action}" if unit else action
        checks.append(result)
        tiles.extend((f"{action} {index}", image) for index, image in enumerate(images))
    return checks, tiles


def run(spec, thresholds=None, base=Path(".")):
    data, _ = effective_thresholds(thresholds)
    return _run(spec, threshold_values(data), Path(base))


def add_arguments(parser):
    parser.add_argument("manifest", type=Path, nargs="?", help="a JSON manifest: parts, reference and per-action path, mask and cell layout")
    parser.add_argument("--res-root", type=Path, help="the directory res:// paths in the manifest name")
    add_report_arguments(parser)


def run_cli(manifest, res_root=None, thresholds=None, out=None, evidence_dir=None):
    def evaluate():
        if manifest is None:
            raise ValueError("an action color manifest is required")
        spec = read_json(manifest)
        if res_root is not None:
            spec["res_root"] = res_root
        data, ignored = effective_thresholds(read_json(thresholds) if thresholds is not None else None)
        checks, tiles = _run(spec, threshold_values(data), manifest.parent)
        return checks, tiles, {"manifest": str(manifest), "unit": spec.get("unit")}, data, ignored

    return report_command("action-colors", out, evidence_dir, evaluate)
