from threading import Event

import numpy as np
import pytest

from starlab.domain.imaging import Cancelled
from starlab.domain.sky_mask import FOREGROUND, SKY, UNKNOWN, SkyMask, build_sky_mask


def test_mask_samples_native_pixels_and_preserves_unknown_horizon():
    mask = SkyMask(2, np.array([[SKY, UNKNOWN], [FOREGROUND, FOREGROUND]], np.uint8), (4, 4))
    assert mask.allowed_at(0, 0) and mask.allowed_at(3, 0)
    assert not mask.allowed_at(1, 3)
    np.testing.assert_array_equal(
        mask.keep(np.array([[0, 0], [3, 0], [0, 3], [np.nan, 1]])), [True, True, False, False]
    )
    np.testing.assert_array_equal(
        mask.region((1, 1, 4, 4), sampling=2), [[True, True], [False, False]]
    )
    assert not mask.classes.flags.writeable


@pytest.mark.parametrize("label", [0.5, 1.5])
def test_mask_rejects_fractional_class_labels(label):
    with pytest.raises(ValueError):
        SkyMask(1, np.array([[label]]), (1, 1))


def test_mask_rejects_fractional_cell_stride():
    with pytest.raises(ValueError):
        SkyMask(1.5, np.ones((2, 2), np.uint8), (3, 3))


def test_mask_does_not_allow_points_outside_the_original_image():
    mask = SkyMask(2, np.ones((2, 3), np.uint8), (3, 5))
    points = [(-0.01, 0), (0, -0.01), (5, 0), (0, 3), (4.99, 2.99), (np.nan, 1)]
    np.testing.assert_array_equal(mask.keep(points), [False, False, False, False, True, False])


def test_mask_builder_uses_encoded_block_means_and_bounds_strip_memory():
    rows = []
    image = np.arange(12 * 20 * 3, dtype=np.uint16).reshape(12, 20, 3)

    class Network:
        tile = 4
        overlap = 1

        def sky_logits(self, tile):
            assert tile.dtype == np.float32 and tile.shape == (4, 4, 3)
            return np.full((4, 4), 2, np.float32)

    def read(top, bottom):
        rows.append((top, bottom))
        return image[top:bottom]

    mask = build_sky_mask(image.shape[:2], read, Network())
    assert mask.cell_px == 2 and mask.classes.shape == (6, 10)
    assert np.all(mask.classes == SKY)
    assert max(bottom - top for top, bottom in rows) <= 512


def test_model_classification_and_edge_padding_are_explicit():
    class Network:
        tile = 8
        overlap = 2

        def sky_logits(self, tile):
            output = np.full(tile.shape[:2], 10, np.float32)
            output[2:4] = 0
            output[4:] = -10
            return output

    mask = build_sky_mask(
        (11, 13), lambda top, bottom: np.ones((bottom - top, 13, 1), np.uint16), Network()
    )
    assert mask.classes.shape == (6, 7)
    assert set(np.unique(mask.classes)) == {FOREGROUND, SKY, UNKNOWN}
    assert mask.allowed_at(0, 4)  # UNKNOWN remains usable near the horizon.
    assert not mask.allowed_at(0, 10)


def test_mask_builder_cancels_between_tiles():
    cancel = Event()

    class Network:
        tile = 4
        overlap = 1

        def sky_logits(self, tile):
            cancel.set()
            return np.zeros(tile.shape[:2], np.float32)

    with pytest.raises(Cancelled):
        build_sky_mask(
            (20, 20),
            lambda top, bottom: np.ones((bottom - top, 20, 3), np.uint16),
            Network(),
            cancel,
        )


def test_batched_overlap_averaging_preserves_classes_and_partial_batch():
    class Single:
        tile = 4
        overlap = 1

        def sky_logits(self, tile):
            return (tile[..., 0] - 0.5) * 3

    class Batched(Single):
        batch_size = 3

        def sky_logits(self, tile):
            raise AssertionError("batch-capable segmenter must receive batches")

        def sky_logits_batch(self, tiles):
            return np.stack([Single.sky_logits(self, tile) for tile in tiles])

    image = np.arange(23 * 25 * 3, dtype=np.uint16).reshape(23, 25, 3)

    def read(top, bottom):
        return image[top:bottom]

    expected = build_sky_mask(image.shape[:2], read, Single())
    actual = build_sky_mask(image.shape[:2], read, Batched())
    np.testing.assert_array_equal(actual.classes, expected.classes)


def test_logit_classification_preserves_sigmoid_decisions_at_all_boundary_neighbors():
    from scipy.special import expit

    from starlab.domain.sky_mask import _classify_logits

    center = np.float32(np.log(1.5)).view(np.uint32)
    neighbors = (np.int64(center) + np.arange(-64, 65)).astype(np.uint32).view(np.float32)
    rng = np.random.default_rng(44)
    random = rng.integers(0, 0x7F800000, 10000, dtype=np.uint32).view(np.float32)
    logits = np.concatenate((neighbors, -neighbors, random, -random, [0, np.inf, -np.inf])).astype(
        np.float32
    )
    probability = expit(logits.astype(np.float64))
    expected = np.full(logits.shape, UNKNOWN, np.uint8)
    expected[probability >= 0.6] = SKY
    expected[probability <= 0.4] = FOREGROUND
    np.testing.assert_array_equal(_classify_logits(logits), expected)


def test_mask_builder_rejects_nonfinite_model_logits():
    class Network:
        tile = 4
        overlap = 0

        def sky_logits(self, tile):
            return np.full((4, 4), np.nan, np.float32)

    with pytest.raises(ValueError, match="invalid logits"):
        build_sky_mask((8, 8), lambda top, bottom: np.zeros((bottom - top, 8, 3)), Network())


def _whole_image_reference(reduced, segmenter):
    """Original whole-image algorithm: normalize, pad, accumulate full-size logits, classify."""
    from starlab.domain.sky_mask import _classify_logits

    normalized = np.empty_like(reduced, dtype=np.float16)
    for channel in range(3):
        sample = reduced[::4, ::4, channel]
        median = float(np.median(sample))
        high = float(np.percentile(sample, 99.5))
        normalized[..., channel] = np.clip(
            (reduced[..., channel] - median) / max(high - median, 1e-6), -1, 8
        )
    height, width = normalized.shape[:2]
    tile, overlap = segmenter.tile, segmenter.overlap
    padded_height, padded_width = max(height, tile), max(width, tile)
    normalized = np.pad(
        normalized, ((0, padded_height - height), (0, padded_width - width), (0, 0)), mode="edge"
    )
    total = np.zeros((padded_height, padded_width), np.float32)
    count = np.zeros_like(total)
    stride = tile - overlap
    for top in sorted({*range(0, padded_height - tile, stride), padded_height - tile}):
        for left in sorted({*range(0, padded_width - tile, stride), padded_width - tile}):
            part = normalized[top : top + tile, left : left + tile].astype(np.float32)
            total[top : top + tile, left : left + tile] += segmenter.sky_logits(part)
            count[top : top + tile, left : left + tile] += 1
    return _classify_logits((total / count)[:height, :width])


@pytest.mark.parametrize("shape", [(1000, 1500), (700, 400), (300, 2100), (520, 1100), (100, 60)])
@pytest.mark.parametrize("batch_size", [1, 3, 8])
def test_streamed_build_matches_whole_image_reference(shape, batch_size):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 65536, (*shape, 3), dtype=np.uint16)

    class Network:
        tile = 64
        overlap = 16

        def sky_logits(self, tile):
            return (tile[..., 0] * 2.0 - tile[..., 1] + 0.5 * tile[..., 2] - 0.2).astype(np.float32)

        def sky_logits_batch(self, tiles):
            return np.stack([self.sky_logits(tile) for tile in tiles])

    network = Network()
    network.batch_size = batch_size
    mask = build_sky_mask(shape, lambda top, bottom: image[top:bottom], network)
    reduced = (
        image[: shape[0] // 2 * 2, : shape[1] // 2 * 2]
        .reshape(shape[0] // 2, 2, shape[1] // 2, 2, 3)
        .mean(axis=(1, 3), dtype=np.float32)
    )
    expected = _whole_image_reference(reduced, network)
    np.testing.assert_array_equal(mask.classes[: expected.shape[0], : expected.shape[1]], expected)
    assert {*np.unique(expected)} > {FOREGROUND, SKY}


def _grid(value=SKY):
    return SkyMask(4, np.full((5, 6), value, np.uint8), (20, 24))


def test_painted_dot_paints_containing_cell_even_for_tiny_radius():
    mask = _grid()
    out = mask.painted((9.0, 5.0), (9.0, 5.0), 0.1, FOREGROUND)
    expected = np.full((5, 6), SKY, np.uint8)
    expected[1, 2] = FOREGROUND
    np.testing.assert_array_equal(out.classes, expected)
    assert out.cell_px == 4 and out.shape == (20, 24)
    assert (mask.classes == SKY).all()  # original untouched


def test_painted_segment_and_radius_respect_cell_centers():
    mask = _grid()
    out = mask.painted((2.0, 10.0), (22.0, 10.0), 2.0, FOREGROUND)
    # Row 2 centers at y=10; rows 1 and 3 centers at y=6 and 14 are 4 px away.
    assert (out.classes[2] == FOREGROUND).all()
    assert (out.classes[[0, 1, 3, 4]] == SKY).all()
    wide = mask.painted((2.0, 10.0), (22.0, 10.0), 4.0, FOREGROUND)
    assert (wide.classes[1:4] == FOREGROUND).all() and (wide.classes[[0, 4]] == SKY).all()


def test_painted_restores_sky_and_clips_outside_image():
    mask = _grid(FOREGROUND)
    out = mask.painted((-50.0, -50.0), (2.0, 2.0), 3.0, SKY)
    assert out.classes[0, 0] == SKY and (out.classes != SKY).sum() == 29
    assert mask.painted((-50.0, -50.0), (-40.0, -40.0), 3.0, SKY) is mask
    assert mask.painted((500.0, 500.0), (900.0, 900.0), 3.0, SKY) is mask


def test_painted_rejects_unknown_and_invalid_labels():
    for label in (UNKNOWN, 7):
        with pytest.raises(ValueError):
            _grid().painted((1, 1), (1, 1), 1, label)
