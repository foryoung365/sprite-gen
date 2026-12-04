# SPDX-License-Identifier: Apache-2.0
"""Inspect the integrity, registration and motion of sprite sequences."""

import math
from pathlib import Path

from PIL import Image

from sprite_gen._deps import np
from sprite_gen.qa.accept_common import (
    _clip, _evidence, _frames, _integer, _positive, _source, add_report_arguments,
    check, effective_thresholds, fallback_anchor, read_json, report_command, resolve_path, threshold_values,
)
from sprite_gen.qa.accept_gait import track_feet
from sprite_gen.qa.accept_imaging import dilate, distance_transform, ellipse_kernel, fill_external_background
from sprite_gen.qa.motion import analyze_motion
from sprite_gen.spec.assets import ASSET_KIND, SET_SHEET_KIND, FrameSequence, load_asset_states
from sprite_gen.video import cadence


GROUND_KINDS = {"idle", "move", "attack", "hit", "victory"}
BODY_PLANS = {"biped", "quadruped", "legless", "wheeled", "tracked", "flying", "hovering", "stationary"}
NON_UPRIGHT_KO_PLANS = BODY_PLANS - {"biped", "quadruped"}
RELAXED_BOB_PLANS = {"legless", "tracked", "wheeled", "stationary"}
MOVE_ACTIONS = {"move", "walk", "run", "frontwalk", "45_frontwalk"}
KO_ACTIONS = {"ko", "death", "fall", "die", "defeat"}
KINDS = GROUND_KINDS | {"ko", "other"}
STRUCTURAL = {"frames", "bounds", "alpha_fringe", "internal_transparency", "color_key",
              "repeated_frames", "loop_seam", "frame_jump", "ko_terminal"}


def _native_motion(frames, durations, anchor, gait, view):
    sequence = FrameSequence(tuple(frames), tuple(durations), tuple(anchor))
    report = analyze_motion(sequence)
    result = {key: report[key] for key in ("motion", "duplicate_frames")}
    result["screen"] = cadence.screen_record(cadence.screen_steps(frames))
    if gait:
        if cadence.view_reads_feet(view):
            result["gait"] = {**cadence.same_foot(frames, view), "applicable": True, "view": view}
        else:
            result["gait"] = {"applicable": False, "view": view, "supported_views": list(cadence.STEP_VIEWS)}
    return result


def _bounds(mask):
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return None
    return int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())


def _alpha_metrics(pixels, masks, limits):
    channel_min = limits["sprite_key_channel_min"]
    channel_max = limits["sprite_key_channel_max"]
    radius = limits["sprite_fringe_radius_px"]
    kernel = ellipse_kernel(2 * radius + 1, 2 * radius + 1)
    partial, fringe, green, magenta = [], [], [], []
    for frame, mask in zip(pixels, masks):
        r, g, b, alpha = np.moveaxis(frame, 2, 0)
        visible = alpha > 0
        soft = visible & (alpha < 255)
        near_solid = dilate(mask.astype(np.uint8), kernel).astype(bool)
        count = max(1, np.count_nonzero(visible))
        partial.append(np.count_nonzero(soft) / count)
        fringe.append(np.count_nonzero(soft & ~near_solid) / count)
        green.append(int(np.count_nonzero(visible & (g >= channel_min) & (r <= channel_max) & (b <= channel_max))))
        magenta.append(int(np.count_nonzero(visible & (r >= channel_min) & (b >= channel_min) & (g <= channel_max))))
    return partial, fringe, green, magenta


def _internal_alpha_exemptions(exemptions, frame_count, width, height):
    if not isinstance(exemptions, list):
        raise ValueError("internal_transparency_exemptions must be a list")
    by_frame = {}
    for exemption in exemptions:
        if not isinstance(exemption, dict) or exemption.keys() != {"frame", "box", "reason"}:
            raise ValueError("each internal transparency exemption needs frame, box and reason")
        index = _integer(exemption["frame"], 0, "exemption frame")
        box = exemption["box"]
        if not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box):
            raise ValueError("exemption box must contain four integer coordinates")
        left, top, right, bottom = box
        if index >= frame_count or not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("internal transparency exemption must be inside one declared frame")
        if (right - left) * (bottom - top) >= width * height * 0.5:
            raise ValueError("internal transparency exemption must cover less than half of the cell")
        reason = exemption["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("internal transparency exemption needs a reason")
        by_frame.setdefault(index, []).append({"box": box, "reason": reason.strip()})
    return by_frame


def _internal_transparency(alphas, limits, exemptions=None):
    silhouette_min = limits["sprite_internal_alpha_silhouette_min"]
    opacity_min = limits["sprite_internal_alpha_opacity_min"]
    buffer = limits["sprite_internal_alpha_edge_buffer_px"]
    warn_ratio = limits["sprite_internal_alpha_warn_ratio"]
    fail_ratio = limits["sprite_internal_alpha_fail_ratio"]
    height, width = alphas[0].shape
    by_frame = _internal_alpha_exemptions([] if exemptions is None else exemptions, len(alphas), width, height)
    table, warn_frames, fail_frames = [], [], []
    for index, alpha in enumerate(alphas):
        filled = fill_external_background(alpha >= silhouette_min)
        depth = distance_transform(filled)[1:-1, 1:-1]
        affected = (depth > buffer) & (alpha < opacity_min)
        cleared = alpha == 0
        raw_area = int(np.count_nonzero(affected))
        raw_cleared = int(np.count_nonzero(affected & cleared))
        applied = []
        for exemption in by_frame.get(index, []):
            left, top, right, bottom = exemption["box"]
            region = affected[top:bottom, left:right]
            applied.append({**exemption, "exempted_area_px": int(np.count_nonzero(region))})
            region[:] = False

        area = int(np.count_nonzero(affected))
        fraction = area / alpha.size
        deepest, max_depth = None, 0.0
        if area:
            y, x = np.unravel_index(np.argmax(np.where(affected, depth, 0)), depth.shape)
            deepest, max_depth = [int(x), int(y)], float(depth[y, x])
        status = "fail" if area and fraction >= fail_ratio else "warn" if area and fraction >= warn_ratio else "pass"
        if status == "fail":
            fail_frames.append(index)
        elif status == "warn":
            warn_frames.append(index)
        cleared_area = int(np.count_nonzero(affected & cleared))
        table.append({"frame": index, "status": status, "area_px": area, "area_fraction": fraction,
                      "bbox_px": _bounds(affected), "deepest_xy_px": deepest, "max_depth_px": max_depth,
                      "fully_transparent_px": cleared_area, "semitransparent_px": area - cleared_area,
                      "raw_area_px": raw_area, "raw_area_fraction": raw_area / alpha.size,
                      "raw_fully_transparent_px": raw_cleared, "raw_semitransparent_px": raw_area - raw_cleared,
                      "exempted_area_px": raw_area - area, "exemptions": applied})

    peak = max(table, key=lambda row: row["area_px"])
    return ("fail" if fail_frames else "warn" if warn_frames else "pass"), {
        "frames": table, "warn_frames": warn_frames, "fail_frames": fail_frames,
        "cell_area_px": width * height, "max_area_px": peak["area_px"], "max_area_fraction": peak["area_fraction"],
        "worst_frame": peak["frame"] if peak["area_px"] else None,
        "silhouette_alpha_min": silhouette_min, "opacity_alpha_min": opacity_min, "edge_buffer_px": buffer,
        "warn_ratio": warn_ratio, "fail_ratio": fail_ratio,
    }


def _body_travel(masks, anchor, height, radius_ratio):
    # The upper central region excludes most feet, side weapons, and capes.
    center, baseline = anchor
    radius = max(1, round(height * radius_ratio))
    bottom = max(1, round(baseline - height / 2))
    left = max(0, round(center - radius))
    right = min(masks[0].shape[1], round(center + radius) + 1)
    positions = []
    for mask in masks:
        region = mask[:bottom, left:right]
        columns = region.any(axis=0)
        positions.append(float(np.median(np.argmax(region[:, columns], axis=0))) if columns.any() else None)
    return positions


def _gait(masks, durations, ground, reference, foot_boxes, limits, native):
    tracks, tracking_cost = track_feet(masks, ground, reference, limits, foot_boxes)
    labels = ("left", "right")
    tolerance = limits["sprite_contact_tolerance_px"]
    approach = limits["sprite_support_approach_max_px"]
    minimum_width = limits["sprite_sole_width_min_ratio"]
    table = []
    for frame, (feet, duration) in enumerate(zip(tracks, durations)):
        lowest = max((foot.y for foot in feet if foot is not None), default=None)
        row = {"frame": frame, "duration_seconds": duration, "support_y": lowest}
        for side, foot in zip(labels, feet):
            lift = lowest - foot.y if foot else None
            offset = foot.y - ground if foot else None
            sole_fraction = foot.sole_width / foot.width if foot else None
            contact = (
                foot is not None and offset >= -approach and lift <= tolerance
                and (offset >= 0 or sole_fraction >= minimum_width)
            )
            row[side] = {"x_px": round(foot.x, 2) if foot else None, "sole_y": foot.y if foot else None,
                         "lift_px": lift, "ground_offset_px": offset, "sole_width_px": foot.sole_width if foot else None,
                         "component_width_px": foot.width if foot else None, "sole_width_fraction": sole_fraction,
                         "contact": contact}
        contacts = [row[side] for side in labels if row[side]["contact"]]
        if contacts:
            row["phase"] = "support"
            row["support_y"] = max(foot["sole_y"] for foot in contacts)
        else:
            row["phase"] = "transition" if lowest is not None and lowest >= ground - approach else "airborne" if lowest is not None else "unobserved"
        row["support_at_baseline"] = bool(contacts) and abs(row["support_y"] - ground) <= limits["sprite_baseline_tolerance_px"]
        table.append(row)

    support_time = sum(row["duration_seconds"] for row in table if row["phase"] == "support")
    total_time = sum(durations)
    time_on_foot = {side: sum(row["duration_seconds"] for row in table if row[side]["contact"]) for side in labels}
    fractions = {side: time_on_foot[side] / support_time if support_time else 0.0 for side in labels}
    cycle_fractions = {side: time_on_foot[side] / total_time for side in labels}
    frame_fractions = {side: sum(row[side]["contact"] for row in table) / len(table) for side in labels}
    events = [
        {"frame": index, "sides": [side for side in labels if row[side]["contact"] and not table[index - 1][side]["contact"]]}
        for index, row in enumerate(table)
    ]
    events = [event for event in events if event["sides"]]
    alternating = len(events) >= 2 and all(
        len(event["sides"]) == 1 and event["sides"] != events[index - 1]["sides"]
        for index, event in enumerate(events)
    )
    minimum, maximum = limits["sprite_contact_min_ratio"], limits["sprite_contact_max_ratio"]
    balanced = all(minimum - 1e-10 <= ratio <= maximum + 1e-10 for ratio in fractions.values())
    native_repeat = native.get("applicable", False) and bool(native.get("twice"))
    readable = all(row["phase"] != "unobserved" for row in table) and any(all(feet) for feet in tracks)
    return readable and balanced and alternating and not native_repeat, {
        "method": "isolated-roi" if foot_boxes else "cyclic-foot-component-tracking",
        "track_cost": tracking_cost, "tracks_readable": readable,
        "contact_fraction": fractions, "cycle_contact_fraction": cycle_fractions, "contact_frame_fraction": frame_fractions,
        "support_time_seconds": support_time, "cycle_time_seconds": total_time,
        "phase_frames": {phase: [row["frame"] for row in table if row["phase"] == phase]
                         for phase in ("support", "transition", "airborne", "unobserved")},
        "contact_range": [minimum, maximum], "tolerance_px": tolerance,
        "balanced": balanced, "alternating": alternating, "touchdowns": events, "table": table,
        "sprite_gen_cadence": native,
    }


def _half_step_bob(center, touchdowns, max_asymmetry):
    half_steps = []
    for index, event in enumerate(touchdowns):
        start = event["frame"]
        stop = touchdowns[(index + 1) % len(touchdowns)]["frame"]
        segment = center[start:stop] if stop > start else center[start:] + center[:stop]
        half_steps.append({"frame": start, "side": event["sides"][0], "travel_px": max(segment) - min(segment)})
    left = [step["travel_px"] for step in half_steps if step["side"] == "left"]
    right = [step["travel_px"] for step in half_steps if step["side"] == "right"]
    means = {side: float(np.mean(values)) if values else None for side, values in (("left", left), ("right", right))}
    peak = max((value for value in means.values() if value is not None), default=0.0)
    asymmetry = abs(means["left"] - means["right"]) / peak if peak and left and right else None
    return asymmetry is not None and asymmetry <= max_asymmetry, {
        "half_steps": half_steps, "half_step_travel_mean_px": means,
        "half_step_asymmetry_ratio": asymmetry, "half_step_asymmetry_max_ratio": max_asymmetry,
    }


def _ground_check(bounds, ground, table, limits):
    tolerance = limits["sprite_baseline_tolerance_px"]
    if table is None:
        bottoms = [box[3] for box in bounds]
        deviation = [bottom - ground for bottom in bottoms]
        failed = [index for index, offset in enumerate(deviation) if abs(offset) > tolerance]
        return "fail" if failed else "pass", {"bottom_y": bottoms, "baseline_y": ground,
                                                "deviation_px": deviation, "tolerance_px": tolerance, "fail_frames": failed}
    support = [row for row in table if row["phase"] == "support"]
    approach = limits["sprite_support_approach_max_px"]
    deviation = [row["support_y"] - ground if row["phase"] == "support" else None for row in table]
    failed = [index for index, offset in enumerate(deviation) if offset is not None and abs(offset) > approach]
    warned = [index for index, offset in enumerate(deviation) if offset is not None and tolerance <= abs(offset) <= approach]
    return "fail" if failed or not support else "warn" if warned else "pass", {
        "bottom_y": [box[3] for box in bounds], "baseline_y": ground, "deviation_px": deviation,
        "warn_frames": warned, "fail_frames": failed, "tolerance_px": tolerance, "warn_max_px": approach,
        "support_frames": [row["frame"] for row in support],
        "warn_time_seconds": sum(table[index]["duration_seconds"] for index in warned),
    }


def _repeat_metrics(steps, loop, hold, limit):
    adjacent = steps if loop else steps[:-1]
    repeated = [index for index, delta in enumerate(adjacent) if delta <= limit]
    longest = current = 0
    repeated_set = set(repeated)
    indices = list(range(len(adjacent)))
    for index in indices + (indices if loop else []):
        current = current + 1 if index in repeated_set else 0
        longest = min(len(adjacent), max(longest, current))
    display_steps = adjacent.copy()
    if hold and display_steps and display_steps[-1] <= limit:
        display_steps.pop()
    return repeated, longest, display_steps


def _analyze(spec, action, paths, clip, sequence, reference, limits):
    frames, anchor, durations = sequence.frames, sequence.anchor, list(sequence.durations)
    kind = _kind(spec, clip, action)
    ground = anchor[1] - limits["sprite_ground_line_anchor_offset_px"]
    body = spec.get("body_plan", clip.get("body_plan", "biped"))
    if body not in BODY_PLANS:
        raise ValueError(f"unknown body_plan {body!r}")
    move = kind == "move"
    ko = kind == "ko"
    loop = bool(clip.get("loop", move or kind in {"idle", "victory"}))
    pixels = [np.asarray(frame) for frame in frames]
    masks = [frame[..., 3] >= limits["sprite_solid_alpha_min"] for frame in pixels]
    bounds = [_bounds(mask) for mask in masks]
    checks = []

    def add(key, status, **metrics):
        category = "structural" if key in STRUCTURAL else "motion"
        checks.append(check(f"sprite.{key}", status, category, action, paths, {"action": action, **metrics}))

    valid = all(box is not None for box in bounds)
    add("frames", "pass" if valid else "fail", frame_count=len(frames), body_plan=body, anchor_px=list(anchor),
        empty_frames=[index for index, box in enumerate(bounds) if box is None])
    status, margins = _cell_margins(pixels, limits, ignore_bottom="source" in spec and clip.get("_bottom_flush", False))
    add("bounds", status, **margins)
    partial, fringe, green, magenta = _alpha_metrics(pixels, masks, limits)
    alpha_ok = max(partial) <= limits["sprite_partial_alpha_max_ratio"] and max(fringe) <= limits["sprite_fringe_max_ratio"]
    add("alpha_fringe", "pass" if alpha_ok else "fail", partial_alpha_fraction=partial, distant_fringe_fraction=fringe,
        partial_limit=limits["sprite_partial_alpha_max_ratio"], fringe_limit=limits["sprite_fringe_max_ratio"])
    status, internal = _internal_transparency([frame[..., 3] for frame in pixels], limits,
                                              spec.get("internal_transparency_exemptions", {}).get(
                                                  action, clip.get("internal_transparency_exemptions", [])))
    add("internal_transparency", status, **internal)
    add("color_key", "pass" if max(map(sum, zip(green, magenta))) <= limits["sprite_key_max_pixels"] else "fail",
        green_pixels=green, magenta_pixels=magenta, max_pixels=limits["sprite_key_max_pixels"])
    if not valid:
        return checks, _evidence(frames, bounds, action, ground, None)

    heights = [box[3] - box[1] + 1 for box in bounds]
    height_limit = limits["sprite_height_tolerance_ratio"]
    measured = [0] if ko else list(range(len(heights)))
    deviations = [(height - reference) / reference for height in heights]
    middle = measured[1:-1] if kind == "attack" else []
    middle_limit = limits["sprite_attack_middle_height_min_ratio"] if middle else None
    checked = [index for index in measured if index not in middle]
    failed = [index for index in checked if abs(deviations[index]) > height_limit]
    failed.extend(index for index in middle if heights[index] / reference < middle_limit)
    add("height", "fail" if failed else "pass", height_px=heights, reference_height_px=reference,
        checked_frames=checked, middle_frames=middle, middle_height_min_ratio=middle_limit,
        fail_frames=failed, relative_deviation=deviations, tolerance=height_limit)
    if kind == "idle" or move:
        span = (max(heights) - min(heights)) / reference
        span_limit = limits["sprite_move_height_span_max_ratio"] if move else limits["sprite_height_span_max_ratio"]
        add("height_span", "pass" if span <= span_limit else "fail", height_px=heights, span_ratio=span, limit=span_limit)

    try:
        motion = _native_motion(frames, durations, anchor, move and body == "biped", spec.get("view", clip.get("view")))
    except (ValueError, RuntimeError, ArithmeticError) as error:
        motion = None
        add("motion_backend", "fail", backend="sprite-gen", error=getattr(error, "stderr", None) or str(error))
    table = gait = None
    if move and body == "biped":
        feet = spec.get("foot_boxes", clip.get("foot_boxes"))
        passed, gait = _gait(masks, durations, ground, reference, feet, limits, motion.get("gait", {}) if motion else {})
        add("gait", "pass" if passed and loop and motion else "fail", **gait, loop=loop, baseline_y=ground)
        table = gait["table"]
    if kind in GROUND_KINDS and body not in {"flying", "hovering"}:
        status, baseline = _ground_check(bounds, ground, table, limits)
        add("ground_baseline", status, **baseline)

    if kind == "idle" or move:
        center = _body_travel(masks, anchor, reference, limits["sprite_body_region_half_width_ratio"])
        span = max(center) - min(center) if all(value is not None for value in center) else None
        if span is not None:
            series = center + (center[:1] if loop else [])
            steps = [b - a for a, b in zip(series, series[1:])]
        else:
            steps = []
        minimum_ratio = limits["sprite_idle_body_travel_min_ratio"] if kind == "idle" else limits["sprite_body_travel_min_ratio"]
        minimum = max(1.0, reference * minimum_ratio)
        both_directions = any(step > 0 for step in steps) and any(step < 0 for step in steps)
        symmetric, symmetry = True, {}
        if gait and gait["alternating"] and span is not None:
            symmetric, symmetry = _half_step_bob(center, gait["touchdowns"], limits["sprite_move_bob_asymmetry_max_ratio"])
        passed = both_directions and span is not None and span >= minimum and symmetric
        relaxed = not passed and body in RELAXED_BOB_PLANS
        if relaxed:
            symmetry["relaxed_for_body_plan"] = body
        add("body_bob", "pass" if passed else "warn" if relaxed else "fail", body_top_y=center,
            travel_px=span, minimum_px=minimum, both_directions=both_directions, **symmetry)

    hold = ko and not loop and bool(clip.get("hold_last", spec.get("hold_last_default", clip.get("_engine_unit", False))))
    if motion:
        screen = motion["screen"]
        duplicate_limit = limits["sprite_near_duplicate_delta_max"]
        repeated, longest, active = _repeat_metrics(screen["whole"], loop, hold, duplicate_limit)
        duplicate_run_limit = limits["sprite_duplicate_run_fail"]
        repeat_status = "fail" if longest >= duplicate_run_limit else "warn" if repeated else "pass"
        activity = float(np.median(active)) if active else 0.0
        add("repeated_frames", repeat_status, repeat_transition_starts=repeated, longest_run_transitions=longest,
            limit_transitions=duplicate_run_limit, near_duplicate_delta_max=duplicate_limit,
            sprite_gen_duplicates=motion["duplicate_frames"])
        add("stillness", "pass" if motion["motion"]["present"] and activity >= limits["sprite_activity_delta_min"] else "fail",
            median_luma_step=activity, minimum=limits["sprite_activity_delta_min"], sprite_gen_motion=motion["motion"])
        jumps = screen["jumps"]
        interior = [jump for jump in jumps if not jump["seam"]]
        minimum = limits["sprite_frame_jump_min_delta"]
        jump_status = "pass"
        if loop and interior:
            jump_status = "fail" if any(jump["whole"][0] >= minimum for jump in interior) else "warn"
        add("frame_jump", jump_status, jumps=interior, minimum_whole_delta=minimum, loop=loop)
        if loop:
            add("loop_seam", "fail" if any(jump["seam"] for jump in jumps) else "pass", sprite_gen_screen=screen)

    if kind == "attack":
        facing = spec.get("facing", clip.get("facing", "right"))
        if facing not in {"right", "left"}:
            raise ValueError("attack facing must be right or left")
        reaches = [(box[2] - anchor[0]) if facing == "right" else (anchor[0] - box[0]) for box in bounds]
        peak = max(range(len(reaches)), key=reaches.__getitem__)
        runner_up = max((reach for index, reach in enumerate(reaches) if index != peak), default=reaches[peak])
        gain = reaches[peak] - max(reaches[0], reaches[-1])
        separation = reaches[peak] - runner_up
        gain_limit = reference * limits["sprite_attack_extension_min_ratio"]
        separation_limit = reference * limits["sprite_attack_peak_gap_min_ratio"]
        add("attack_extension", "pass" if gain >= gain_limit and separation >= separation_limit else "fail",
            facing=facing, reach_px=reaches, peak_frame=peak, gain_px=gain, peak_gap_px=separation,
            minimum_gain_px=gain_limit, minimum_peak_gap_px=separation_limit)

    if ko:
        end_ratio = heights[-1] / heights[0]
        end_limit = limits["sprite_ko_end_height_max_ratio"]
        warn_limit = limits["sprite_ko_end_height_warn_ratio"]
        last_step = motion["screen"]["whole"][-2] if motion and len(frames) > 1 else None
        can_relax_height = body in NON_UPRIGHT_KO_PLANS and end_ratio > warn_limit
        settled = (
            last_step is not None and (can_relax_height or heights[-2] / heights[0] <= warn_limit)
            and last_step <= limits["sprite_near_duplicate_delta_max"]
        )
        stopped = not loop and (hold or settled)
        relaxed = stopped and can_relax_height
        if relaxed:
            ko_status = "warn"
        elif stopped and end_ratio <= warn_limit:
            ko_status = "pass" if end_ratio <= end_limit else "warn"
        else:
            ko_status = "fail"
        add("ko_terminal", ko_status, height_px=heights, end_height_ratio=end_ratio, limit=end_limit,
            warn_limit=warn_limit, hold_last=hold, stopped=stopped, last_step=last_step, loop=loop,
            **({"height_relaxed_for_body_plan": body} if relaxed else {}))
    return checks, _evidence(frames, bounds, action, ground, table)


def _kind(spec, clip, action):
    configured = spec.get("kind") or spec.get("kinds", {}).get(action)
    explicit = clip.get("kind") or configured or clip.get("kinds", {}).get(action)
    if explicit is not None:
        if explicit not in KINDS:
            raise ValueError(f"unknown action kind {explicit!r}")
        return explicit
    name = action.lower()
    if name == "idle" or name.startswith("idle_"):
        return "idle"
    if name.startswith("attack"):
        return "attack"
    if name in MOVE_ACTIONS or "walk" in name or "run" in name:
        return "move"
    if name in KO_ACTIONS:
        return "ko"
    if name in {"hit", "hurt"}:
        return "hit"
    return "victory" if name == "victory" else "other"


def _cell_margins(pixels, limits, *, ignore_bottom=False):
    alpha_min = limits["sprite_bounds_alpha_min"]
    minimum = limits["sprite_min_margin_px"]
    rows, fail_frames, warn_frames = [], [], []
    for index, frame in enumerate(pixels):
        bbox = _bounds(frame[..., 3] >= alpha_min)
        margins = edges = None
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            height, width = frame.shape[:2]
            margins = dict(left=x0, top=y0, right=width - x1 - 1, bottom=height - y1 - 1)
            checked = {edge: distance for edge, distance in margins.items() if not ignore_bottom or edge != "bottom"}
            edges = [edge for edge, distance in checked.items() if distance == 0]
            if edges:
                fail_frames.append(index)
            elif min(checked.values()) < minimum:
                warn_frames.append(index)
        rows.append({"frame": index, "margins_px": margins, "touching_edges": edges or []})
    status = "fail" if fail_frames else "warn" if warn_frames else "pass"
    return status, {"frames": rows, "fail_frames": fail_frames, "warn_frames": warn_frames,
                    "alpha_min": alpha_min, "minimum_margin_px": minimum,
                    **({"bottom_flush": True} if ignore_bottom else {})}


def _bottom_flush_strip(data):
    keys = data.keys()
    return (
        {"frames", "w", "h", "delay_ms"} <= keys
        and bool(keys & {"source_cut", "sample_indices"})
        and data.get("kind") not in (ASSET_KIND, SET_SHEET_KIND, "lifetime")
        and data.get("cycle_kind") != "lifetime"
        and data.get("body_ref") != "effect-extent"
        and "frame_layout" not in keys
        and not (isinstance(data.get("rows"), list) and "cell" in keys)
        and not {"columns", "rows", "frame_width", "frame_height"} <= keys
    )


def _inputs(spec):
    if "source" in spec:
        path = Path(spec["source"]).expanduser().resolve()
        data = read_json(path)
        sequences = load_asset_states(path)
        layout = data.get("animation", {}).get("rows", {})
        rows = {row["code"]: row for row in data["rows"]} if data.get("kind") == SET_SHEET_KIND else {}
        bottom_flush = _bottom_flush_strip(data)
        clips = {}
        for state, sequence in sequences.items():
            action = state or data.get("action") or data.get("state") or path.stem
            settings = {key: data[key] for key in (
                "body_plan", "view", "facing", "foot_boxes", "default_anchor", "reference_height",
                "internal_transparency_exemptions", "kinds", "hold_last_default",
            ) if key in data}
            settings.update(layout.get(action, {}))
            settings.update(rows.get(action, {}))
            settings.update(sequence.metadata)
            if data.get("kind") in KINDS:
                settings["kind"] = data["kind"]
            anchor, size = sequence.anchor, sequence.frames[0].size
            default_anchor = spec.get("default_anchor", settings.get("default_anchor"))
            if sequence.metadata.get("anchor_source") == "bottom-center default":
                anchor = tuple(fallback_anchor(size, default_anchor))
            settings["_bottom_flush"] = (bottom_flush and anchor[1] == size[1]
                                         and fallback_anchor(size, default_anchor)[1] == size[1])
            clips[action] = (sequence.source_files, settings, FrameSequence(sequence.frames, sequence.durations, anchor))
        wanted = spec.get("action")
        if wanted is not None and wanted not in clips:
            raise ValueError(f"unknown asset state: {wanted}")
        return clips, [wanted] if wanted is not None else list(clips)

    path, metadata, metadata_path, unit, actions, res_root = _source(spec)
    images, clips = {}, {}

    def load(clip_path, clip):
        if clip_path not in images:
            with Image.open(clip_path) as atlas:
                images[clip_path] = atlas.convert("RGBA")
        frames, anchor, durations = _frames(images[clip_path], clip, spec.get("default_anchor", clip.get("default_anchor")))
        return [clip_path], clip, FrameSequence(tuple(frames), tuple(durations), anchor)

    action_clips = {action: _clip(path, metadata, metadata_path, unit, action, animation, res_root)
                    for action, animation in actions.items()}
    for action, (clip_path, clip) in action_clips.items():
        clips[action] = load(clip_path, clip)

    needs_idle = any(_reference_value(spec.get("reference_height"), action) is None
                     and _reference_value(clip.get("reference_height"), action) is None
                     for action, (_, clip) in action_clips.items())
    idle = metadata.get("animations", {}).get("idle")
    overrides = unit.get("animations", {})
    if needs_idle and "idle" not in clips and (idle is not None or "idle" in overrides):
        # When the supplied image is an independent action atlas, the shared
        # idle row lives in the unit's base atlas, if one is declared.
        independent = any("atlas" in overrides.get(action, {}) and clip_path.resolve() == path.resolve()
                          for action, (clip_path, _) in action_clips.items())
        base = path
        if independent:
            base = resolve_path(unit["atlas"], metadata_path, res_root) if "atlas" in unit else None
        if base is not None or "atlas" in overrides.get("idle", {}):
            clips["idle"] = load(*_clip(base, metadata, metadata_path, unit, "idle", idle or {}, res_root))
    return clips, list(actions)


def _reference_value(value, action):
    if isinstance(value, dict):
        value = value.get(action, value.get("default", value.get("idle")))
    return _positive(value, "reference_height") if value is not None else None


def _first_height(sequence, limits):
    box = _bounds(np.asarray(sequence.frames[0])[..., 3] >= limits["sprite_solid_alpha_min"])
    return box[3] - box[1] + 1 if box is not None else None


def _run(spec, limits):
    clips, actions = _inputs(spec)
    checks, tiles, references = [], [], {}
    for action in actions:
        paths, clip, sequence = clips[action]
        reference = _reference_value(spec.get("reference_height"), action)
        origin = "override"
        if reference is None:
            reference = _reference_value(clip.get("reference_height"), action)
            origin = "metadata"
        if reference is None and "idle" in clips:
            reference, origin = _first_height(clips["idle"][2], limits), "idle_first_frame"
        if reference is None:
            reference, origin = _first_height(sequence, limits), "action_first_frame"
        if reference is None:
            reference, origin = 1, "empty_first_frame"
        result, tile = _analyze(spec, action, paths, clip, sequence, reference, limits)
        checks.extend(result)
        tiles.append(tile)
        references[action] = origin
    source = {key: str(spec[key]) for key in ("source", "path", "unit", "action") if key in spec}
    if isinstance(spec.get("metadata"), dict):
        source["metadata"] = "inline"
    elif "metadata" in spec:
        source["metadata"] = str(spec["metadata"])
    source["reference_height_source"] = references
    return checks, tiles, source


def run(spec, thresholds=None):
    """Run deterministic checks and return check records and labeled PIL images."""
    data, _ = effective_thresholds(spec.get("thresholds"), thresholds)
    checks, tiles, _ = _run(spec, threshold_values(data))
    return checks, tiles


def add_arguments(parser):
    parser.add_argument("--source", type=Path, help="a sprite-gen asset descriptor (strip sidecar, sprite-gen-asset, atlas manifest, set sheet); every state unless --state")
    parser.add_argument("--image", dest="path", help="an atlas or strip PNG, read with --metadata (a res:// path resolves against --res-root)")
    parser.add_argument("--request", type=Path, help="one JSON request holding path, metadata and options, for wrappers")
    parser.add_argument("--metadata", help="cell metadata JSON for --image: single action, an animations map, or an engine units file")
    parser.add_argument("--state", help="the state of --source to inspect")
    parser.add_argument("--unit", help="the unit of an engine units file")
    parser.add_argument("--action", help="inspect only this action of the metadata")
    parser.add_argument("--config", type=Path, help="project JSON: thresholds, reference_height, default_anchor, kinds, body_plan, view, facing, foot_boxes, res_root, internal_transparency_exemptions")
    parser.add_argument("--res-root", type=Path, help="the directory res:// names; default: the nearest folder holding project.godot above the metadata")
    parser.add_argument("--reference-height", metavar="PIXELS", help="standing height in visible pixels at this cell scale; default: the idle state's first frame, else this action's first frame")
    parser.add_argument("--kind", metavar="{" + ",".join(sorted(KINDS)) + "}", help="which motion rules apply; default: inferred from the action name")
    parser.add_argument("--body-plan", metavar="{" + ",".join(sorted(BODY_PLANS)) + "}", help="what the body moves on; only biped reads the feet, flying and hovering skip the ground line")
    parser.add_argument("--view", help="the camera view, for the back-view same-foot reading")
    parser.add_argument("--facing", metavar="{left,right}", help="the attack's facing, for its reach (default right)")
    add_report_arguments(parser)


def run_cli(request=None, config=None, thresholds=None, out=None, evidence_dir=None, state=None, **options):
    def evaluate():
        settings = read_json(config) if config is not None else {}
        payload = read_json(request) if request is not None else {}
        explicit = {key: value for key, value in options.items() if value is not None}
        if int(request is not None) + len(explicit.keys() & {"source", "path"}) != 1:
            raise ValueError("provide exactly one of --source, --image, or --request")
        if "reference_height" in explicit:
            explicit["reference_height"] = _positive(float(explicit["reference_height"]), "reference_height")
        if explicit.get("kind", "other") not in KINDS:
            raise ValueError(f"unknown action kind {explicit['kind']!r}")
        if explicit.get("facing", "right") not in {"left", "right"}:
            raise ValueError("--facing must be left or right")
        if state is not None:
            if "source" not in explicit:
                raise ValueError("--state requires --source")
            explicit["action"] = state
        spec = {**settings, **payload, **explicit}
        if "source" not in spec and not {"path", "metadata"} <= spec.keys():
            raise ValueError("inspect-sprite requires an asset source or both an image and metadata")
        data, ignored = effective_thresholds(settings.get("thresholds"), payload.get("thresholds"),
                                             read_json(thresholds) if thresholds is not None else None)
        checks, tiles, source = _run(spec, threshold_values(data))
        return checks, tiles, source, data, ignored

    return report_command("sprite-acceptance", out, evidence_dir, evaluate)
