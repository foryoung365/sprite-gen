# SPDX-License-Identifier: Apache-2.0
"""Pixel references measured with OpenCV 5.1 and scikit-image 0.26."""

import pytest

from sprite_gen._deps import np
from sprite_gen.qa import accept_imaging as imaging


MASK = np.array([
    [0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 0, 1, 1],
    [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0, 1],
], dtype=np.uint8)


@pytest.mark.parametrize("connectivity, labels, stats, centroids", [
    (4, [[0, 0, 1, 0, 0, 0, 0], [2, 0, 0, 3, 0, 4, 4], [0, 5, 0, 3, 0, 4, 4],
         [0, 0, 0, 3, 0, 0, 0], [0] * 7, [0, 6, 6, 0, 7, 0, 8]],
     [[0, 0, 7, 6, 28], [2, 0, 1, 1, 1], [0, 1, 1, 1, 1], [3, 1, 1, 3, 3], [5, 1, 2, 2, 4],
      [1, 2, 1, 1, 1], [1, 5, 2, 1, 2], [4, 5, 1, 1, 1], [6, 5, 1, 1, 1]],
     [[2.8214285714285716, 2.5], [2, 0], [0, 1], [3, 2], [5.5, 1.5], [1, 2], [1.5, 5], [4, 5], [6, 5]]),
    (8, [[0, 0, 2, 0, 0, 0, 0], [1, 0, 0, 2, 0, 3, 3], [0, 1, 0, 2, 0, 3, 3],
         [0, 0, 0, 2, 0, 0, 0], [0] * 7, [0, 4, 4, 0, 5, 0, 6]],
     [[0, 0, 7, 6, 28], [0, 1, 2, 2, 2], [2, 0, 2, 4, 4], [5, 1, 2, 2, 4],
      [1, 5, 2, 1, 2], [4, 5, 1, 1, 1], [6, 5, 1, 1, 1]],
     [[2.8214285714285716, 2.5], [0.5, 1.5], [2.75, 1.5], [5.5, 1.5], [1.5, 5], [4, 5], [6, 5]]),
])
def test_connected_components(connectivity, labels, stats, centroids):
    count, actual_labels, actual_stats, actual_centroids = imaging.connected_components(MASK, connectivity)
    assert count == len(stats)
    np.testing.assert_array_equal(actual_labels, labels)
    np.testing.assert_array_equal(actual_stats, stats)
    np.testing.assert_array_equal(actual_centroids, centroids)


def _hole():
    hole = np.ones((5, 6), dtype=np.uint8)
    hole[0, 0] = hole[1, 1] = hole[2, 2] = hole[2, 4] = 0
    return hole


def test_flood_and_precise_distance():
    filled = imaging.fill_external_background(_hole())
    np.testing.assert_array_equal(filled, [
        [0] * 8, [0, 0, 1, 1, 1, 1, 1, 0], [0, 1, 0, 1, 1, 1, 1, 0],
        [0, 1, 1, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0], [0] * 8,
    ])
    diagonal = 1.4142135381698608
    np.testing.assert_array_equal(imaging.distance_transform(filled), [
        [0] * 8, [0, 0, 1, 1, 1, 1, 1, 0], [0, 1, 0, 1, diagonal, 2, 1, 0],
        [0, 1, 1, 0, 1, 2, 1, 0], [0, 1, diagonal, 1, diagonal, 2, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0], [0] * 8,
    ])
    np.testing.assert_array_equal(imaging.distance_transform(np.ones((2, 3), dtype=np.uint8)),
                                  [[65536] * 3] * 2)


def test_morphology_and_nearest():
    kernel = imaging.ellipse_kernel(5, 5)
    np.testing.assert_array_equal(kernel, [[0, 0, 1, 0, 0], *([[1] * 5] * 3), [0, 0, 1, 0, 0]])
    seed = np.zeros((5, 6), dtype=np.uint8)
    seed[0, 1] = seed[3, 4] = 255
    np.testing.assert_array_equal(imaging.dilate(seed, kernel), [
        [255, 255, 255, 255, 0, 0], [255, 255, 255, 255, 255, 0], [0, 255, 255, 255, 255, 255],
        [0, 0, 255, 255, 255, 255], [0, 0, 255, 255, 255, 255],
    ])
    np.testing.assert_array_equal(imaging.close3(_hole()), [[1] * 6] * 5)
    np.testing.assert_array_equal(imaging.resize_nearest(MASK, (4, 4)),
                                  [[0, 0, 0, 0], [1, 0, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0]])


def test_hu():
    np.testing.assert_allclose(imaging.hu_moments(MASK), [
        0.4832361516034986, 0.0035980968814014655, 0.006412581965721152, 0.0016469794757132867,
        2.556756042930497e-06, -6.0520056567751016e-05, -4.7022556801537424e-06,
    ], rtol=0, atol=1e-14)


def test_hsv_and_lab_colors():
    rgb = np.array([[
        [0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255],
        [21, 18, 19], [5, 10, 16], [187, 191, 200], [166, 169, 182], [71, 216, 139],
    ]], dtype=np.uint8)
    np.testing.assert_array_equal(imaging.rgb_to_hsv(rgb), [[
        [0, 0, 0], [0, 0, 255], [0, 255, 255], [60, 255, 255], [120, 255, 255],
        [170, 36, 21], [106, 175, 16], [111, 17, 200], [114, 22, 182], [74, 171, 216],
    ]])
    # The fixed-point blocks and scalar remainder differ at this rounding boundary.
    rgb_boundary = np.tile(np.array([175, 12, 12], dtype=np.uint8), (1, 9, 1))
    np.testing.assert_array_equal(imaging.rgb_to_hsv(rgb_boundary), [[[0, 237, 175]] * 8 + [[0, 238, 175]]])
    lab = imaging.rgb_to_lab(rgb / 255)
    np.testing.assert_array_equal(imaging.rgb_to_lab(rgb), lab)
    np.testing.assert_allclose(lab, [[
        [0, 0, 0], [100, -0.0024549378620508655, 0.004653421154054982],
        [53.2405879437449, 80.0923082256922, 67.2027510444287],
        [87.73509948831895, -86.18302974439501, 83.17970317538452],
        [32.29567256501352, 79.18559091176553, -107.85730020669489],
        [5.772651156173467, 1.4612667224052356, -0.13668924099107804],
        [2.5901043495714298, -0.3244883076371913, -3.136204980216717],
        [77.27855538772204, 0.3413393841077972, -4.993432957422095],
        [69.36969574092376, 1.5129862427353813, -7.025056645537275],
        [77.46721021998084, -55.724511380685236, 27.025151586274852],
    ]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(imaging.delta_e00(lab[:, [1, 6, 7, 9, 3]], lab[:, [0, 2, 8, 3, 9]]),
                               [[100.00000017602524, 51.0043241902035, 6.287455610574685,
                                 16.278167852483225, 16.278167852483225]], rtol=0, atol=1e-12)
