import numpy as np
import pytest

from framescope.analyzers.video.targets.match import associate, describe


def test_across_cuts_ignores_background_position_and_scale():
    rgb = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[10:40, 40:60] = True
    mask[18:27, 46:54] = False
    rgb[mask] = [210, 110, 10]
    rgb[30:40, 40:60] = [10, 70, 80]
    reference = describe(rgb, mask)

    # Same palette and shape with the stripes reversed.
    wrong = rgb.copy()
    wrong[10:40] = rgb[10:40][::-1]
    new_rgb = np.roll(rgb, 20, axis=0).repeat(2, axis=0).repeat(2, axis=1) + 5
    new_mask = np.roll(mask, 20, axis=0).repeat(2, axis=0).repeat(2, axis=1)
    new_rgb[~new_mask] = 255
    index, scores = associate(reference, [describe(wrong, mask), describe(new_rgb, new_mask)])
    assert index == 1
    assert 0 <= scores[0] < 0.7 < scores[1] <= 1


def test_no_forced_match_for_ambiguous_or_missing_target():
    rgb = np.full((80, 80, 3), 100, np.uint8)
    mask = np.ones((80, 80), bool)
    reference = describe(rgb, mask)
    similar = describe(rgb + 1, mask)
    assert associate(reference, [reference, similar])[0] is None
    assert associate(reference, []) == (None, [])
    assert associate(reference, [describe(rgb, ~mask)]) == (None, [0.0])
    assert associate(reference, [describe(rgb + 100, mask)])[0] is None


def test_same_color_but_different_outline_or_aspect():
    rgb = np.full((80, 80, 3), 100, np.uint8)
    mask = np.ones((80, 80), bool)
    reference = describe(rgb, mask)
    y, x = np.ogrid[-40:40, -40:40]
    disk = describe(rgb, x**2 + y**2 <= 40**2)
    mask[:40] = False
    assert associate(reference, [disk])[0] is None
    assert associate(reference, [describe(rgb, mask)])[0] is None
    with pytest.raises(ValueError):
        describe(rgb, mask[:40])


def test_local_correspondences_survive_rotation_but_reject_other_texture():
    rng = np.random.default_rng(5)
    pattern = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    rgb = pattern.repeat(3, 0).repeat(3, 1)
    mask = np.ones(rgb.shape[:2], bool)
    reference = describe(rgb, mask)
    rotated = describe(np.rot90(rgb), mask)
    unrelated = describe(rng.permutation(rgb), mask)
    assert associate(reference, [unrelated, rotated])[0] == 1


def test_shared_texture_stripe_is_not_identity():
    rng = np.random.default_rng(7)
    a, b = rng.integers(0, 255, (2, 80, 80, 3), dtype=np.uint8).repeat(3, 1).repeat(3, 2)
    mask = np.ones(a.shape[:2], bool)
    b[80:120] = a[80:120]
    assert associate(describe(a, mask), [describe(b, mask)])[0] is None


def test_descriptor_footprint_excludes_texture_outside_the_target():
    rng = np.random.default_rng(23)
    rgb = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8).repeat(3, 0).repeat(3, 1)
    y, x = np.ogrid[-96:96, -96:96]
    mask = (x * x + y * y < 95**2) & (x * x + y * y > 50**2)
    changed = rgb.copy()
    changed[~mask] = 255
    a, b = describe(rgb, mask), describe(changed, mask)
    assert a.descriptors is not None
    np.testing.assert_array_equal(a.descriptors, b.descriptors)


def test_flat_neutral_box_and_nearby_hues_are_insufficient_evidence():
    mask = np.ones((80, 80), bool)
    gray = describe(np.full((80, 80, 3), 120, np.uint8), mask)
    assert associate(gray, [gray])[0] is None
    red = np.full((80, 80, 3), [210, 30, 30], np.uint8)
    assert associate(describe(red, mask), [describe(red + 5, mask)])[0] is None
