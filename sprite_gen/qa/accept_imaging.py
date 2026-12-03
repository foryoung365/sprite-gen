# SPDX-License-Identifier: Apache-2.0
"""NumPy image measurements with the pixel conventions used by acceptance checks."""

from sprite_gen._deps import np


def _components(mask, connectivity):
    """Join overlapping foreground runs in successive rows."""
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    transitions = np.diff(np.pad(mask.view(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(transitions == 1)
    ends = np.nonzero(transitions == -1)[1]
    starts, ends = starts.tolist(), ends.tolist()
    offsets = np.searchsorted(rows, np.arange(height + 1)).tolist()
    parents = list(range(len(starts)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    reach = int(connectivity == 8)
    for y in range(1, height):
        previous = offsets[y - 1]
        for index in range(offsets[y], offsets[y + 1]):
            while previous < offsets[y] and ends[previous] + reach <= starts[index]:
                previous += 1
            other = previous
            while other < offsets[y] and starts[other] < ends[index] + reach:
                first, second = root(index), root(other)
                parents[max(first, second)] = min(first, second)
                other += 1

    roots = np.array([root(index) for index in range(len(starts))], dtype=np.intp)
    # OpenCV's default 8-connected algorithm scans 2×2 blocks for new labels.
    # Its 4-connected algorithm scans individual pixels in row order.
    block = 2 if connectivity == 8 else 1
    order = (rows // block) * ((width + block - 1) // block) + np.asarray(starts, dtype=np.intp) // block
    first = np.full(len(roots), height * width, dtype=np.intp)
    np.minimum.at(first, roots, order)
    ordered = first.argsort()
    lookup = np.empty_like(ordered)
    lookup[ordered] = np.arange(1, len(roots) + 1)
    run_labels = lookup[roots]
    labels = np.zeros(mask.shape, dtype=np.int32)
    for y, start, end, label in zip(rows.tolist(), starts, ends, run_labels.tolist()):
        labels[y, start:end] = label
    count = int(np.count_nonzero(first < height * width)) + 1
    return count, labels


def connected_components(mask, connectivity=8):
    """Return count, labels, [left, top, width, height, area], and (x, y) centroids."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    count, labels = _components(mask, connectivity)
    flat = labels.ravel()
    height, width = labels.shape
    y, x = np.divmod(np.arange(flat.size), width)
    area = np.bincount(flat, minlength=count)
    left, top = np.full(count, width), np.full(count, height)
    right, bottom = np.full(count, -1), np.full(count, -1)
    np.minimum.at(left, flat, x)
    np.minimum.at(top, flat, y)
    np.maximum.at(right, flat, x)
    np.maximum.at(bottom, flat, y)
    stats = np.column_stack((left, top, right - left + 1, bottom - top + 1, area)).astype(np.int32)
    if not area[0]:
        stats[0, :4] = [-1, np.iinfo(np.int32).max, 0, 0]
    with np.errstate(invalid="ignore"):
        centroids = np.column_stack((np.bincount(flat, x, minlength=count),
                                     np.bincount(flat, y, minlength=count))) / area[:, None]
    return count, labels, stats, centroids


def fill_external_background(mask):
    """Return the padded silhouette with enclosed 8-connected background filled."""
    background = np.pad(~np.asarray(mask, dtype=bool), 1, constant_values=True)
    _, labels = _components(background, 8)
    return labels != labels[0, 0]


def distance_transform(mask):
    """Exact Euclidean distance to zero, using a separable squared-distance transform."""
    height, width = mask.shape
    if not np.any(~np.asarray(mask, dtype=bool)):
        return np.full((height, width), 65536.0, dtype=np.float32)
    x = np.arange(width)
    left = np.maximum.accumulate(np.where(mask, -width - height, x), axis=1)
    right = np.minimum.accumulate(np.where(mask, 2 * width + height, x)[:, ::-1], axis=1)[:, ::-1]
    horizontal = np.minimum(x - left, right - x) ** 2

    # Each column has a lower envelope of parabolas centered at candidate rows.
    # Process all columns together, retaining only candidates with a nonempty interval.
    columns = np.arange(width)
    sites = np.zeros((height, width), dtype=np.intp)
    breaks = np.empty((height + 1, width), dtype=np.float64)
    breaks[0], breaks[1] = -np.inf, np.inf
    last = np.zeros(width, dtype=np.intp)
    for row in range(1, height):
        while True:
            previous = sites[last, columns]
            cut = (horizontal[row] - horizontal[previous, columns] + row**2 - previous**2) / (2 * (row - previous))
            discard = cut <= breaks[last, columns]
            if not discard.any():
                break
            last -= discard
        last += 1
        sites[last, columns] = row
        breaks[last, columns] = cut
        breaks[last + 1, columns] = np.inf

    squared = np.empty((height, width), dtype=np.int64)
    active = np.zeros(width, dtype=np.intp)
    for row in range(height):
        while True:
            advance = breaks[active + 1, columns] < row
            if not advance.any():
                break
            active += advance
        center = sites[active, columns]
        squared[row] = (row - center) ** 2 + horizontal[center, columns]
    return np.sqrt(squared.astype(np.float32))


def ellipse_kernel(width, height):
    """Rasterize the centered ellipse, rounding each row's horizontal radius."""
    radius, center = height // 2, width // 2
    y = np.arange(height) - radius
    reach = np.rint(center * np.sqrt(np.maximum(0, 1 - (y / radius) ** 2))).astype(int) if radius else np.zeros(height, int)
    return np.abs(np.arange(width) - center) <= reach[:, None]


def _extreme(image, kernel, *, dilation):
    image = np.asarray(image)
    kh, kw = kernel.shape
    limits = np.iinfo(image.dtype) if image.dtype != np.bool_ else None
    border = (limits.min if dilation else limits.max) if limits else not dilation
    padded = np.pad(image, ((kh // 2, (kh - 1) // 2), (kw // 2, (kw - 1) // 2)), constant_values=border)
    operation = np.maximum if dilation else np.minimum
    result = np.full_like(image, border)
    h, w = image.shape
    for y, x in zip(*np.nonzero(kernel)):
        operation(result, padded[y:y + h, x:x + w], out=result)
    return result


def dilate(image, kernel):
    return _extreme(image, kernel, dilation=True)


def close3(image):
    kernel = np.ones((3, 3), dtype=bool)
    return _extreme(dilate(image, kernel), kernel, dilation=False)


def rgb_to_hsv(rgb):
    """Convert byte RGB to byte HSV with the OpenCV fixed-point lookup tables."""
    r, g, b = np.moveaxis(rgb.astype(np.int32), -1, 0)
    value = np.maximum(np.maximum(r, g), b)
    delta = value - np.minimum(np.minimum(r, g), b)
    divisor = np.arange(1, 256)
    shift = 12
    saturation_table = np.r_[0, np.rint((255 << shift) / divisor)].astype(np.int32)
    # Match the byte HSV converter's eight-pixel fixed-point blocks.
    saturation_table[[2, 4, 14, 18, 118, 209]] -= 1
    hue_table = np.r_[0, np.rint((180 << shift) / (6 * divisor))].astype(np.int32)
    half = 1 << (shift - 1)
    saturation = (delta * saturation_table[value] + half) >> shift
    # Its scalar tail uses a float32 reciprocal before rounding.
    tail = value.shape[-1] % 8 if value.ndim else 1
    if tail:
        tail_value = value[..., -tail:] if value.ndim else value
        tail_delta = delta[..., -tail:] if delta.ndim else delta
        reciprocal = np.float32(1) / np.maximum(tail_value, 1).astype(np.float32)
        scalar = (tail_delta.astype(np.float32) * 255 * reciprocal + np.float32(0.5)).astype(np.int32)
        if value.ndim:
            saturation[..., -tail:] = scalar
        else:
            saturation = scalar
    hue = np.where(value == r, g - b, np.where(value == g, b - r + 2 * delta, r - g + 4 * delta))
    hue = ((hue * hue_table[delta] + half) >> shift) % 180
    return np.stack((hue, saturation, value), axis=-1).astype(np.uint8)


def resize_nearest(image, size):
    width, height = size
    source_h, source_w = image.shape[:2]
    x = (np.arange(width) * (1 / (width / source_w))).astype(np.intp)
    y = (np.arange(height) * (1 / (height / source_h))).astype(np.intp)
    return image[y[:, None], x]


def hu_moments(mask):
    y, x = np.nonzero(mask)
    area = len(x)
    if not area:
        return np.zeros(7)
    x, y = x.astype(np.float64), y.astype(np.float64)
    cx, cy = x.sum() / area, y.sum() / area
    x, y = x - cx, y - cy
    xx, yy, xy = x * x, y * y, x * y
    inverse = 1 / area
    second, third = inverse**2, inverse**2 * np.sqrt(inverse)
    n20, n11, n02 = np.array([xx.sum(), xy.sum(), yy.sum()]) * second
    n30, n21, n12, n03 = np.array([(xx * x).sum(), (xx * y).sum(), (yy * x).sum(), (yy * y).sum()]) * third
    a, b = n30 + n12, n21 + n03
    c, d = n30 - 3 * n12, 3 * n21 - n03
    return np.array([
        n20 + n02, (n20 - n02)**2 + 4 * n11**2, c*c + d*d, a*a + b*b,
        c*a*(a*a - 3*b*b) + d*b*(3*a*a - b*b),
        (n20 - n02)*(a*a - b*b) + 4*n11*a*b,
        d*a*(a*a - 3*b*b) - c*b*(3*a*a - b*b),
    ])


def rgb_to_lab(rgb):
    """Convert unit-range or integer sRGB to CIELAB under the D65 2° reference white."""
    rgb = np.asarray(rgb)
    if np.issubdtype(rgb.dtype, np.integer):
        rgb = rgb.astype(np.float64) / np.iinfo(rgb.dtype).max
    else:
        rgb = rgb.astype(np.float64, copy=False)
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055)**2.4, rgb / 12.92)
    matrix = np.array([[0.412453, 0.357580, 0.180423],
                       [0.212671, 0.715160, 0.072169],
                       [0.019334, 0.119193, 0.950227]])
    xyz = (linear @ matrix.T) / [0.95047, 1.0, 1.08883]
    x, y, z = np.moveaxis(np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116), -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


def delta_e00(lab_a, lab_b):
    """CIEDE2000 with unit lightness, chroma and hue weights."""
    light_a, a_a, b_a = np.moveaxis(np.asarray(lab_a, dtype=float), -1, 0)
    light_b, a_b, b_b = np.moveaxis(np.asarray(lab_b, dtype=float), -1, 0)
    chroma7 = ((np.hypot(a_a, b_a) + np.hypot(a_b, b_b)) / 2)**7
    scale = 1 + 0.5 * (1 - np.sqrt(chroma7 / (chroma7 + 25**7)))
    c_a, c_b = np.hypot(a_a * scale, b_a), np.hypot(a_b * scale, b_b)
    circle = 2 * np.pi
    h_a, h_b = np.arctan2(b_a, a_a * scale) % circle, np.arctan2(b_b, a_b * scale) % circle
    product = c_a * c_b
    diff, total = h_b - h_a, h_a + h_b
    hue_delta = np.where(diff > np.pi, diff - circle, np.where(diff < -np.pi, diff + circle, diff))
    hue_delta = np.where(product == 0, 0, hue_delta)
    hue_mean = np.where((product != 0) & (np.abs(diff) > np.pi),
                        total + np.where(total < circle, circle, -circle), total) / 2
    hue_mean = np.where(product == 0, total, hue_mean)
    light = ((light_a + light_b) / 2 - 50)**2
    chroma = (c_a + c_b) / 2
    t = (1 - 0.17 * np.cos(hue_mean - np.deg2rad(30)) + 0.24 * np.cos(2 * hue_mean)
         + 0.32 * np.cos(3 * hue_mean + np.deg2rad(6)) - 0.20 * np.cos(4 * hue_mean - np.deg2rad(63)))
    dl = (light_b - light_a) / (1 + 0.015 * light / np.sqrt(20 + light))
    dc = (c_b - c_a) / (1 + 0.045 * chroma)
    dh = 2 * np.sqrt(product) * np.sin(hue_delta / 2) / (1 + 0.015 * chroma * t)
    rotation = np.deg2rad(30) * np.exp(-((np.rad2deg(hue_mean) - 275) / 25)**2)
    mix = -2 * np.sin(2 * rotation) * np.sqrt(chroma**7 / (chroma**7 + 25**7))
    return np.sqrt(np.maximum(0, dl**2 + dc**2 + dh**2 + mix * dc * dh))
