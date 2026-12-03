# SPDX-License-Identifier: Apache-2.0
"""Compare silhouettes, palette, and visible sprite regions at a common height."""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw

from sprite_gen._deps import np
from sprite_gen.qa.accept_common import (
    add_report_arguments, check, effective_thresholds, read_json, report_command, resolve_path, threshold_values,
)
from sprite_gen.qa.accept_imaging import close3, connected_components, hu_moments, resize_nearest, rgb_to_hsv


@dataclass(frozen=True)
class Sprite:
    path: str
    label: str
    image: Image.Image
    silhouette: Image.Image
    mask: np.ndarray
    proportional_mask: np.ndarray
    hu: np.ndarray
    palette: np.ndarray
    color_parts: dict


def _frame(item):
    path = Path(item['path'])
    with Image.open(path) as source:
        if 'crop' in item:
            box = tuple(item['crop'])
        elif 'cell' in item:
            cell = item['cell']
            width, height = (cell, cell) if isinstance(cell, int) else cell
            x, y = width * item.get('frame', 0), height * item.get('row', 0)
            box = (x, y, x + width, y + height)
        else:
            box = (0, 0, *source.size)
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
            raise ValueError(f'{path}: frame {box} is outside image {source.size}')
        return source.crop(box).convert('RGBA')


def _palette(rgba, mask):
    hsv = rgb_to_hsv(rgba[:, :, :3])[mask]
    hue, saturation, value = hsv.T.astype(np.float32)
    # Soft hue bins keep small shifts around each boundary, including red, continuous.
    hue_bin = hue * (12 / 180)
    index = hue_bin.astype(int)
    fraction = hue_bin - index
    chroma = np.clip((saturation - 22) / 90, 0, 1)
    colorful = np.bincount(index, chroma * (1 - fraction), minlength=12)
    colorful += np.bincount((index + 1) % 12, chroma * fraction, minlength=12)
    neutral = np.bincount((value / 64).astype(int), 1 - chroma, minlength=4)
    return np.concatenate((colorful, neutral)) / len(hsv)


def _color_parts(rgba, mask, thresholds):
    hsv = rgb_to_hsv(rgba[:, :, :3])
    hue, saturation, value = np.moveaxis(hsv, 2, 0).astype(np.int16)
    saturated = ((saturation >= thresholds["lineup_part_saturation_min"])
                 & (value >= thresholds["lineup_part_value_min"]) & mask)
    visible_count = np.count_nonzero(mask)
    parts = {}
    for center in range(0, 180, 15):
        distance = np.abs((hue - center + 90) % 180 - 90)
        selected = (saturated & (distance <= thresholds["lineup_part_hue_radius"])).astype(np.uint8)
        closed = close3(selected) & mask
        count, labels, boxes, centroids = connected_components(closed.astype(np.uint8))
        if count == 1:
            continue
        part = 1 + boxes[1:, 4].argmax()
        x, y, width, height, area = boxes[part]
        fraction = area / visible_count
        if fraction < thresholds["lineup_part_area_min"]:
            continue
        cropped = (labels[y:y + height, x:x + width] == part).astype(np.uint8)
        shape = resize_nearest(cropped, (48, 48)).astype(bool)
        position = centroids[part] / [mask.shape[1], mask.shape[0]]
        parts[center] = (fraction, position, shape)
    return parts


def _load(item, thresholds):
    height = thresholds["lineup_height"]
    alpha_threshold = thresholds["lineup_alpha_threshold"]
    image = _frame(item)
    alpha = image.getchannel('A').point(lambda value: 255 if value >= alpha_threshold else 0)
    bounds = alpha.getbbox()
    if bounds is None:
        raise ValueError(f"{item['path']}: sprite frame has no visible pixels")
    image = image.crop(bounds)
    width = max(1, round(image.width * height / image.height))
    normalized = image.resize((width, height), Image.Resampling.LANCZOS)
    rgba = np.asarray(normalized)
    mask = rgba[:, :, 3] >= alpha_threshold
    if not mask.any():
        raise ValueError(f"{item['path']}: sprite frame has no visible pixels after resizing")
    silhouette = Image.new('RGBA', normalized.size)
    silhouette.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    moments = hu_moments(mask)
    # The first four log moments capture spread and asymmetry with less noise from tiny holes.
    hu = np.log10(np.maximum(np.abs(moments[:4]), 1e-10))
    proportional_mask = resize_nearest(mask, (height, height)).astype(bool)
    key = str(item['path'])
    return Sprite(
        key, item.get('label', Path(key).stem), normalized, silhouette,
        mask, proportional_mask, hu, _palette(rgba, mask), _color_parts(rgba, mask, thresholds),
    )


def _center(mask, width):
    spare = width - mask.shape[1]
    return np.pad(mask, ((0, 0), (spare // 2, spare - spare // 2)))


def _iou(left, right):
    union = np.count_nonzero(left | right)
    return np.count_nonzero(left & right) / union if union else 0.0


def _measure(left, right):
    height = left.mask.shape[0]
    width = max(left.mask.shape[1], right.mask.shape[1])
    a, b = _center(left.mask, width), _center(right.mask, width)
    profile_similarity = 1 - np.mean(np.abs(a.sum(axis=1) - b.sum(axis=1))) / width
    # The rows are bands of the registered alpha mask, in common height coordinates.
    bands = (0, round(height * 0.32), round(height * 0.66), height)
    regional_iou = {
        f'{region}_iou': _iou(a[start:end], b[start:end])
        for region, start, end in zip(('upper', 'middle', 'lower'), bands, bands[1:])
    }
    return {
        'silhouette_iou': _iou(a, b),
        'proportional_iou': _iou(left.proportional_mask, right.proportional_mask),
        'shape_similarity': float(profile_similarity),
        'hu_similarity': float(np.exp(-np.mean(np.abs(left.hu - right.hu)))),
        'palette_similarity': float(np.minimum(left.palette, right.palette).sum()),
        'aspect_ratios': [left.mask.shape[1] / height, right.mask.shape[1] / height],
        **regional_iou,
    }


def _compare(left, right, thresholds):
    metrics = _measure(left, right)
    iou = metrics['silhouette_iou']
    reasons = []
    if iou >= thresholds['lineup_iou_warn']:
        reasons.append('silhouette_overlap')
    if (
        iou >= thresholds['lineup_region_min_iou']
        and metrics['shape_similarity'] >= thresholds['lineup_profile_warn']
    ):
        for region in ('upper', 'middle', 'lower'):
            if metrics[f'{region}_iou'] >= thresholds['lineup_region_warn']:
                reasons.append(f'{region}_section_overlap')
    if (
        min(metrics['aspect_ratios']) >= thresholds['lineup_wide_aspect']
        and metrics['proportional_iou'] >= thresholds['lineup_wide_proportional_iou_warn']
    ):
        reasons.append('wide_low_profile_overlap')
    if (
        iou >= thresholds['lineup_region_min_iou']
        and metrics['palette_similarity'] >= thresholds['lineup_palette_warn']
        and metrics['hu_similarity'] >= thresholds['lineup_hu_warn']
    ):
        reasons.append('shape_and_palette_overlap')
    matches = []
    for hue in sorted(left.color_parts.keys() & right.color_parts.keys()):
        area_a, center_a, shape_a = left.color_parts[hue]
        area_b, center_b, shape_b = right.color_parts[hue]
        offset = float(np.max(np.abs(center_a - center_b)))
        local_iou = float(_iou(shape_a, shape_b))
        if offset <= thresholds["lineup_part_center_max"] and local_iou >= thresholds["lineup_part_iou_warn"]:
            matches.append({"hue_degrees": hue * 2, "area_fractions": [float(area_a), float(area_b)],
                            "center_offset": offset, "part_iou": local_iou})
    if matches:
        reasons.append("matching_colored_part")
    metrics["matching_color_parts"] = matches
    metrics['similarity_reasons'] = reasons
    status = 'warn' if reasons else 'pass'
    if iou >= thresholds['lineup_iou_fail']:
        status = 'fail'
    return check("lineup.pair", status, "structural", None, [left.path, right.path], metrics)


def _run(spec, thresholds):
    """Return pair checks and height-aligned color and silhouette evidence tiles."""
    sprites = [
        _load(item, thresholds)
        for item in spec['items']
    ]
    if len(sprites) < 2:
        raise ValueError('lineup requires at least two items')
    checks = [_compare(left, right, thresholds) for left, right in combinations(sprites, 2)]
    tiles = [(sprite.label, sprite.image) for sprite in sprites]
    tiles += [(f'{sprite.label} (silhouette)', sprite.silhouette) for sprite in sprites]
    return checks, tiles


def run(spec, thresholds=None):
    data, _ = effective_thresholds(thresholds)
    return _run(spec, threshold_values(data))


def _overview(tiles):
    count = len(tiles) // 2
    widths = [image.width + 16 for _, image in tiles[:count]]
    height = max(image.height for _, image in tiles) + 26
    chart = Image.new("RGB", (sum(widths), 2 * height), "#e5e8eb")
    draw = ImageDraw.Draw(chart)
    for row in range(2):
        x = 0
        for width, (label, image) in zip(widths, tiles[row * count:(row + 1) * count]):
            chart.paste(image, (x + 8, row * height + 4), image.getchannel("A"))
            draw.text((x + 8, (row + 1) * height - 17), str(label), fill="#151b23")
            x += width
    return chart


def add_arguments(parser):
    parser.add_argument("manifest", type=Path, nargs="?", help="a JSON manifest: items, each a path with an optional label, cell, row, frame or crop")
    parser.add_argument("--res-root", type=Path, help="the directory res:// paths in the manifest name")
    add_report_arguments(parser)


def run_cli(manifest, res_root=None, thresholds=None, out=None, evidence_dir=None):
    def evaluate():
        if manifest is None:
            raise ValueError("a lineup manifest is required")
        spec = read_json(manifest)
        items = [{**item, "path": resolve_path(item["path"], manifest, res_root)}
                 for item in spec["items"]]
        data, ignored = effective_thresholds(read_json(thresholds) if thresholds is not None else None)
        checks, tiles = _run({"items": items}, threshold_values(data))
        if evidence_dir is not None:
            tiles.append(("overview", _overview(tiles)))
        return checks, tiles, {"manifest": str(manifest)}, data, ignored

    return report_command("lineup", out, evidence_dir, evaluate)
