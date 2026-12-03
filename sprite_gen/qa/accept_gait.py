# SPDX-License-Identifier: Apache-2.0
"""Track two foot silhouettes through a cyclic sequence, allowing occlusion."""

from dataclasses import dataclass

from sprite_gen._deps import np
from sprite_gen.qa.accept_imaging import connected_components


@dataclass(frozen=True)
class Foot:
    x: float
    y: int
    width: int
    sole_width: int
    area: int


def _components(mask, box, band, area_min):
    x, y, w, h = box
    count, labels, stats, centroids = connected_components(mask[y:y + h, x:x + w].astype(np.uint8), connectivity=8)
    feet = []
    for index in range(1, count):
        _, top, width, height, area = map(int, stats[index])
        if area < area_min:
            continue
        relative_bottom = top + height - 1
        sole = labels[max(top, relative_bottom - band + 1):relative_bottom + 1] == index
        columns = np.flatnonzero(sole.any(axis=0))
        feet.append(Foot(float(columns.mean() + x), y + relative_bottom, width, int(columns[-1] - columns[0] + 1), area))
    return feet


def _observations(mask, ground, height, limits):
    band = limits["sprite_contact_tolerance_px"]
    area_min = max(2, round(height * height * limits["sprite_foot_min_area_ratio"]))
    minimum_separation = height * limits["sprite_foot_min_separation_ratio"]
    singles, pairs = [], []
    for depth in limits["sprite_foot_detection_depth_ratios"]:
        top = max(0, min(mask.shape[0] - 1, round(ground - height * depth)))
        candidates = sorted(_components(mask, (0, top, mask.shape[1], mask.shape[0] - top), band, area_min),
                            key=lambda foot: foot.area, reverse=True)[:2]
        if candidates:
            singles.append(candidates[0])
        if len(candidates) == 2 and abs(candidates[0].x - candidates[1].x) >= minimum_separation:
            pairs.append(candidates)
    if pairs:
        return sorted(max(pairs, key=lambda pair: min(foot.area for foot in pair)), key=lambda foot: foot.x)
    return [max(singles, key=lambda foot: foot.area)] if singles else []


def _track(observations, height):
    """Cyclic two-track Viterbi with velocity continuity across adjacent samples."""
    states = []
    for feet in observations:
        if len(feet) == 2:
            states.append([tuple(feet), tuple(reversed(feet))])
        elif feet:
            states.append([(feet[0], None), (None, feet[0])])
        else:
            states.append([(None, None)])
    if len(states) < 3:
        return [state[0] for state in states], None

    def link(a, b):
        cost = 0.0
        for first, second in zip(a, b):
            if first and second:
                dx = (second.x - first.x) / height
                dy = (second.y - first.y) / height
                shape = (second.width - first.width) / height
                cost += abs(dx) + 0.5 * abs(dy) + 0.25 * abs(shape)
            elif first or second:
                # Missing time is cheaper than a very large jump, while
                # retaining a nearby observation remains preferable.
                cost += 0.20
        return cost

    def acceleration(a, b, c):
        cost = 0.0
        for first, middle, last in zip(a, b, c):
            if first and middle and last:
                cost += 0.25 * abs(last.x - 2 * middle.x + first.x) / height
                cost += 0.15 * abs(last.y - 2 * middle.y + first.y) / height
            elif first and last:
                cost += 0.15 * abs(last.x - first.x) / height
        return cost

    # The first orientation only names two otherwise interchangeable tracks.
    first = states[0][0]
    solutions = []
    for index, second in enumerate(states[1]):
        paths = {(0, index): (link(first, second), (0, index))}
        for frame in range(2, len(states)):
            new = {}
            for (previous_index, middle_index), (cost, order) in paths.items():
                previous, middle = states[frame - 2][previous_index], states[frame - 1][middle_index]
                for current_index, current in enumerate(states[frame]):
                    total = cost + link(middle, current) + acceleration(previous, middle, current)
                    key = middle_index, current_index
                    if key not in new or total < new[key][0]:
                        new[key] = total, (*order, current_index)
            paths = new
        for (previous_index, last_index), (cost, order) in paths.items():
            previous, last = states[-2][previous_index], states[-1][last_index]
            total = cost + link(last, first) + acceleration(previous, last, first) + acceleration(last, first, second)
            solutions.append((total, order))
    cost, order = min(solutions)
    tracks = [state[index] for state, index in zip(states, order)]
    return tracks, cost


def track_feet(masks, ground, height, limits, foot_boxes=None):
    if foot_boxes is not None:
        if not isinstance(foot_boxes, dict) or set(foot_boxes) != {"left", "right"}:
            raise ValueError("foot_boxes needs left and right rectangles")
        boxes = list(foot_boxes[side] for side in ("left", "right"))
        rows, columns = masks[0].shape
        for box in boxes:
            x, y, w, h = box
            if any(type(v) is not int for v in box) or min(x, y) < 0 or min(w, h) < 1 or x + w > columns or y + h > rows:
                raise ValueError("foot_boxes must fit the frame canvas")
        a, b = boxes
        if max(a[0], b[0]) < min(a[0] + a[2], b[0] + b[2]) and max(a[1], b[1]) < min(a[1] + a[3], b[1] + b[3]):
            raise ValueError("foot_boxes must isolate separate regions")
        band = limits["sprite_contact_tolerance_px"]
        return [tuple(max(_components(mask, box, band, 1), key=lambda foot: foot.area, default=None)
                      for box in boxes) for mask in masks], None
    observations = [_observations(mask, ground, height, limits) for mask in masks]
    return _track(observations, height)
