# SPDX-License-Identifier: Apache-2.0
"""Source handling, thresholds and reports for read-only sprite acceptance."""

import json
import math
import os
from pathlib import Path
import re

from PIL import Image, ImageDraw

from sprite_gen.video.fix_clauses import suggest_fixes_for_gates


DEFAULT_THRESHOLDS = {
    'sprite_solid_alpha_min': (128, 'Minimum alpha used to measure opaque sprite geometry.'),
    'sprite_action_color_delta_e00_warn': (4, 'Warn when the material color differs by more than this CIEDE2000 distance.'),
    'sprite_action_color_alpha_min': (245, 'Minimum alpha for a material color sample.'),
    'sprite_height_tolerance_ratio': (0.05, 'Maximum fractional departure from the reference standing height.'),
    'sprite_height_span_max_ratio': (0.02, 'Maximum idle height span as a fraction of reference height.'),
    'sprite_baseline_tolerance_px': (3, 'Pixel tolerance for the contact baseline.'),
    'sprite_partial_alpha_max_ratio': (0.18, 'Maximum fraction of visible pixels with partial alpha.'),
    'sprite_fringe_radius_px': (2, 'Radius of the opaque neighborhood used to distinguish fringe.'),
    'sprite_fringe_max_ratio': (0.005, 'Maximum visible fraction of distant semitransparent fringe.'),
    'sprite_internal_alpha_silhouette_min': (16, 'Minimum alpha used to define the initial interior silhouette.'),
    'sprite_internal_alpha_opacity_min': (245, 'Interior pixels below this alpha count as partially transparent.'),
    'sprite_internal_alpha_edge_buffer_px': (3, 'Exclude pixels this close to the exterior background.'),
    'sprite_internal_alpha_warn_ratio': (0.001, 'Warn when internal transparency reaches this fraction of the cell.'),
    'sprite_internal_alpha_fail_ratio': (0.005, 'Fail when internal transparency reaches this fraction of the cell.'),
    'sprite_key_channel_min': (235, 'Minimum value of a dominant color-key channel.'),
    'sprite_key_channel_max': (28, 'Maximum value of a suppressed color-key channel.'),
    'sprite_key_max_pixels': (0, 'Maximum number of visible color-key pixels per frame.'),
    'sprite_foot_detection_depth_ratios': ([0.3, 0.27, 0.23, 0.19, 0.15, 0.11], 'Sample the feet at these depths relative to standing height.'),
    'sprite_foot_min_area_ratio': (0.0005, 'Minimum foot component area relative to standing height squared.'),
    'sprite_foot_min_separation_ratio': (0.07, 'Minimum horizontal foot separation relative to standing height.'),
    'sprite_sole_width_min_ratio': (0.16, 'Minimum relative sole width for a foot approaching the ground.'),
    'sprite_support_approach_max_px': (5, 'Maximum distance in pixels for an approaching foot to be considered in contact.'),
    'sprite_contact_tolerance_px': (3, 'Sole sampling depth and maximum vertical difference for concurrent contact.'),
    'sprite_contact_min_ratio': (0.35, 'Minimum share of support time for each foot.'),
    'sprite_contact_max_ratio': (0.65, 'Maximum share of support time for each foot.'),
    'sprite_body_region_half_width_ratio': (0.18, 'Half-width of the sampled torso region relative to standing height.'),
    'sprite_body_travel_min_ratio': (0.005, 'Minimum torso travel during movement relative to standing height.'),
    'sprite_near_duplicate_delta_max': (0.75, 'Maximum mean luma difference for a near-duplicate transition.'),
    'sprite_duplicate_run_fail': (2, 'Number of consecutive near-duplicate transitions that fails the check.'),
    'sprite_activity_delta_min': (0.75, 'Minimum typical luma change between frames.'),
    'sprite_attack_extension_min_ratio': (0.1, 'Minimum attack reach gain relative to standing height.'),
    'sprite_attack_peak_gap_min_ratio': (0.02, 'Minimum attack peak gap relative to standing height.'),
    'sprite_ko_end_height_max_ratio': (0.6, 'Maximum terminal height ratio for an unconditional height pass.'),
    'sprite_ko_end_height_warn_ratio': (0.8, 'Maximum terminal height ratio eligible for a warning.'),
    'sprite_move_height_span_max_ratio': (0.08, 'Maximum moving height span relative to standing height.'),
    'sprite_attack_middle_height_min_ratio': (0.8, 'Minimum relative height during the middle of an attack.'),
    'sprite_ground_line_anchor_offset_px': (0, 'Subtract this many pixels from anchor Y to locate the ground line.'),
    'sprite_idle_body_travel_min_ratio': (0.01, 'Minimum idle torso travel relative to standing height.'),
    'sprite_move_bob_asymmetry_max_ratio': (0.25, 'Maximum relative difference between left and right half-step body travel.'),
    'lineup_height': (128, 'Common normalized height in pixels for lineup comparisons.'),
    'lineup_alpha_threshold': (128, 'Minimum alpha for lineup silhouettes.'),
    'lineup_iou_fail': (0.9, 'Fail at or above this aligned silhouette intersection over union.'),
    'lineup_iou_warn': (0.72, 'Warn at or above this aligned silhouette intersection over union.'),
    'lineup_region_min_iou': (0.65, 'Minimum overall overlap required for regional or shape-and-palette warnings.'),
    'lineup_profile_warn': (0.89, 'Minimum row-width profile similarity for a regional warning.'),
    'lineup_region_warn': (0.78, 'Minimum overlap of a regional silhouette band for a warning.'),
    'lineup_wide_aspect': (0.95, 'Minimum aspect ratio for both sprites in a wide-shape comparison.'),
    'lineup_wide_proportional_iou_warn': (0.78, 'Warn when normalized wide silhouettes overlap by at least this score.'),
    'lineup_palette_warn': (0.55, 'Minimum palette histogram overlap for a shape-and-palette warning.'),
    'lineup_hu_warn': (0.68, 'Minimum Hu moment similarity for a shape-and-palette warning.'),
    'lineup_part_area_min': (0.1, 'Minimum fraction of silhouette covered by a colored component.'),
    'lineup_part_center_max': (0.12, 'Maximum relative center displacement for matching colored components.'),
    'lineup_part_iou_warn': (0.3, 'Minimum shape overlap for matching colored components.'),
    'lineup_part_saturation_min': (95, 'Minimum byte HSV saturation for colored components.'),
    'lineup_part_value_min': (35, 'Minimum byte HSV value for colored components.'),
    'lineup_part_hue_radius': (12, 'Half-width of a circular hue window in byte HSV units.'),
    'sprite_bounds_alpha_min': (16, 'Minimum alpha for cell bounds and margin measurements.'),
    'sprite_min_margin_px': (4, 'Warn when visible pixels are closer than this to a cell edge.'),
    'sprite_frame_jump_min_delta': (2.0, 'Minimum whole-image luma change that fails a looping frame jump.'),
}


def resolve_path(value, metadata_path=None, res_root=None, *, relative=False):
    value = os.fspath(value)
    if value.startswith("res://"):
        if res_root is None and metadata_path is not None:
            res_root = next((parent for parent in metadata_path.resolve().parents
                             if (parent / "project.godot").is_file()), None)
        if res_root is None:
            raise ValueError(f"{value}: res:// requires --res-root or a project.godot above the metadata")
        return Path(res_root).expanduser() / value.removeprefix("res://")
    path = Path(value).expanduser()
    if metadata_path and not path.is_absolute() and (relative or not path.exists()):
        return metadata_path.parent / path
    return path


def _source(spec):
    res_root = spec.get("res_root")
    metadata = spec["metadata"]
    metadata_path = None
    if not isinstance(metadata, dict):
        metadata_path = resolve_path(metadata, res_root=res_root)
        metadata = read_json(metadata_path)
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    res_root = res_root or metadata.get("res_root")
    path = resolve_path(spec["path"], metadata_path, res_root)
    unit = {}
    if "units" in metadata:
        units = metadata["units"]
        selected = spec.get("unit", path.stem)
        if selected not in units and "unit" not in spec:
            selected = next(
                (
                    name for name, entry in units.items()
                    if any(Path(clip.get("atlas", "")).name == path.name for clip in entry.get("animations", {}).values())
                ),
                selected,
            )
        if selected not in units:
            raise ValueError(f"unknown unit {selected!r}")
        unit = units[selected]
    actions = metadata.get("animations")
    action = spec.get("action")
    if actions is None:
        action = action or metadata.get("action") or metadata.get("state")
        if not action:
            raise ValueError("single-action metadata needs an action")
        actions = {action: metadata}
    else:
        available = dict(actions)
        for name in unit.get("animations", {}):
            available.setdefault(name, {})
        actions = available
    if action:
        if action not in actions:
            raise ValueError(f"unknown action {action!r}")
        actions = {action: actions[action]}
    elif unit:
        # An explicitly supplied independent engine atlas names a single action.
        independent = {
            name: actions[name] for name, override in unit.get("animations", {}).items()
            if name in actions and "atlas" in override and resolve_path(override["atlas"], metadata_path, res_root).resolve() == path.resolve()
        }
        actions = independent or actions
    if not actions:
        raise ValueError("no animations in metadata")
    return path, metadata, metadata_path, unit, actions, res_root


def _clip(path, metadata, metadata_path, unit, action, animation, res_root):
    override = unit.get("animations", {}).get(action, {})
    unit_settings = {key: unit[key] for key in ("body_plan", "view", "facing", "foot_boxes") if key in unit}
    use = {**metadata, **unit_settings, **animation, **override}
    exemptions_key = "internal_transparency_exemptions"
    use.pop(exemptions_key, None)
    local = override if "units" in metadata else animation
    if exemptions_key in local:
        use[exemptions_key] = local[exemptions_key]
    separate = override.get("atlas")
    if separate is not None:
        path = resolve_path(separate, metadata_path, res_root)
        use["row"] = override.get("row", 0)
        if "columns" not in override:
            use.pop("columns", None)
    if "units" in metadata:
        use["_engine_unit"] = True
    return path, use


def _integer(value, minimum, name):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _frame_boxes(image, clip):
    width, height = (_integer(value, 1, "cell dimension") for value in clip["cell"])
    row = _integer(clip.get("row", 0), 0, "row")
    count = _integer(clip["frames"], 1, "frames")
    columns = _integer(clip.get("columns", image.width // width), 1, "columns")
    if count > columns:
        raise ValueError("frame count exceeds the declared columns")
    if count * width > image.width or (row + 1) * height > image.height:
        raise ValueError("animation cells extend outside the image")
    return [(column * width, row * height, (column + 1) * width, (row + 1) * height)
            for column in range(count)]


def _frames(image, clip, default_anchor):
    boxes = _frame_boxes(image, clip)
    width, height = clip["cell"]
    x, y = clip["anchor"] if "anchor" in clip else fallback_anchor((width, height), default_anchor)
    if not (0 <= x <= width and 0 <= y <= height):
        raise ValueError("anchor must be inside the cell")
    durations = clip.get("durations")
    if durations is None:
        durations = [1 / _positive(clip.get("fps", 1), "fps")] * len(boxes)
    if len(durations) != len(boxes):
        raise ValueError("one duration is required per frame")
    durations = [_positive(value, "duration") for value in durations]
    frames = [image.crop(box) for box in boxes]
    return frames, (float(x), float(y)), durations


def fallback_anchor(size, point):
    width, height = size
    if isinstance(point, dict):
        x, y = point["ratio"]
        return x * width, y * height
    return (width / 2, height) if point is None else point


def _evidence(frames, bounds, action, ground_y, table):
    thumb_width, thumb_height = 206, 198
    columns = min(6, len(frames))
    sheet = Image.new("RGB", (columns * thumb_width, math.ceil(len(frames) / columns) * (thumb_height + 23)), "#242a30")
    draw = ImageDraw.Draw(sheet)
    for index, (frame, bound) in enumerate(zip(frames, bounds)):
        x = (index % columns) * thumb_width
        y = (index // columns) * (thumb_height + 23)
        thumb = frame.copy()
        thumb.thumbnail((thumb_width - 8, thumb_height - 4), Image.Resampling.LANCZOS)
        left = x + (thumb_width - thumb.width) // 2
        top = y + (thumb_height - thumb.height) // 2
        draw.rectangle((left, top, left + thumb.width, top + thumb.height), fill="#404953")
        sheet.paste(thumb, (left, top), thumb)
        ground = top + round(ground_y / frame.height * (thumb.height - 1))
        draw.line((left, ground, left + thumb.width - 1, ground), fill="#f9b65e")
        label = f"{index + 1:02d}  {bound[3] - bound[1] + 1}px" if bound else f"{index + 1:02d}  empty"
        if table:
            row = table[index]
            label += "  " + row["phase"] + "  " + " ".join(f"{side[0].upper()}{'+' if row[side]['contact'] else '-'}" for side in ("left", "right"))
            for side, color in (("left", "#67e8f9"), ("right", "#fda4af")):
                foot = row[side]
                if foot["x_px"] is not None:
                    fx = left + round(foot["x_px"] * thumb.width / frame.width)
                    fy = top + round(foot["sole_y"] * thumb.height / frame.height)
                    draw.ellipse((fx - 3, fy - 3, fx + 3, fy + 3), outline=color, width=2)
        draw.text((x + 7, y + thumb_height + 1), label, fill="#edf1f4")
    return action, sheet


STATUS = {"pass": 0, "warn": 1, "fail": 2}
FIX_GATES = {
    "bounds": ("edge_contact",),
    "internal_transparency": ("keying",), "color_key": ("keying",), "alpha_fringe": ("keying",),
    "height": ("area",), "height_span": ("area",),
    "gait": ("feet", "loop"), "ground_baseline": ("feet", "loop"),
    "stillness": ("motion",), "attack_extension": ("motion",),
    "repeated_frames": ("timing",), "frame_jump": ("timing",),
    "loop_seam": ("loop",), "action_colors": ("colour",),
}


def read_json(path):
    result = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return result


def effective_thresholds(*overrides):
    result = {key: {"value": value, "basis": basis} for key, (value, basis) in DEFAULT_THRESHOLDS.items()}
    ignored = set()
    for values in overrides:
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ValueError("thresholds must be an object")
        for key, override in values.items():
            if key not in result:
                ignored.add(key)
                continue
            value = override["value"] if isinstance(override, dict) else override
            default = DEFAULT_THRESHOLDS[key][0]
            if isinstance(default, list):
                valid = (isinstance(value, (list, tuple)) and value
                         and all(type(item) in (int, float) and math.isfinite(item) and item > 0 for item in value))
            else:
                valid = type(value) in (int, float) and math.isfinite(value)
                if type(default) is int:
                    valid = valid and value == int(value)
                    if valid:
                        value = int(value)
            if not valid:
                raise ValueError(f"invalid threshold {key}")
            result[key]["value"] = value
            if isinstance(override, dict) and isinstance(override.get("basis"), str):
                result[key]["basis"] = override["basis"]
    return result, sorted(ignored)


def threshold_values(data):
    return {key: item["value"] for key, item in data.items()}


def check(check_id, status, category, action, paths, metrics):
    return {"id": check_id, "status": status, "category": category, "action": action,
            "metrics": metrics, "paths": [os.fspath(path) for path in paths]}


def worst(rows):
    return max((row["status"] for row in rows), key=STATUS.get, default="fail")


def add_report_arguments(parser):
    parser.add_argument("--thresholds", type=Path, help="JSON threshold overrides")
    parser.add_argument("--out", type=Path, help="Write the JSON report to this path")
    parser.add_argument("--evidence-dir", type=Path, help="Write PNG evidence to this directory")


def write_evidence(tiles, folder, base):
    folder.mkdir(parents=True, exist_ok=True)
    records, paths = [], []
    for index, (label, image) in enumerate(tiles, 1):
        slug = re.sub(r"[^\w-]+", "-", str(label)).strip("-")[:70] or "tile"
        path = folder / f"{index:03d}-{slug}.png"
        image.save(path)
        relative = Path(os.path.relpath(path, base)).as_posix()
        records.append({"label": label, "path": relative})
        paths.append(relative)
    return paths, records


def report_command(kind, out, evidence_dir, evaluate):
    report = {"kind": f"sprite-gen-{kind}", "schema_version": 1, "checks": [],
              "evidence": [], "evidence_tiles": [], "ignored_threshold_keys": []}
    report["thresholds"], _ = effective_thresholds()
    base = out.parent if out is not None else Path.cwd()
    try:
        checks, tiles, source, thresholds, ignored = evaluate()
        report.update(checks=checks, source=source, thresholds=thresholds, ignored_threshold_keys=ignored)
        gates_by_action = {}
        for result in checks:
            if result["status"] in {"warn", "fail"} and result["action"] is not None:
                gates = gates_by_action.setdefault(result["action"], [])
                gates.extend(FIX_GATES.get(result["id"].split(".")[-1], ()))
        report["suggested_fix_clauses"] = {
            action: suggestions for action, gates in gates_by_action.items()
            if (suggestions := suggest_fixes_for_gates(gates, state=action))
        }
        report["suggested_fix_clauses_basis"] = "For video retakes only."
        if evidence_dir is not None:
            report["evidence"], report["evidence_tiles"] = write_evidence(tiles, evidence_dir, base)
        report["status"] = worst(checks)
        report["exit_code"] = STATUS[report["status"]]
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError,
            RuntimeError, Image.DecompressionBombError) as error:
        report.update(status="fail", exit_code=2, error=str(error), checks=[])
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if out is None:
        print(payload)
    else:
        try:
            base.mkdir(parents=True, exist_ok=True)
            out.write_text(payload + "\n", encoding="utf-8")
        except OSError as error:
            import sys
            print(str(error), file=sys.stderr)
            return 2
    return report["exit_code"]
