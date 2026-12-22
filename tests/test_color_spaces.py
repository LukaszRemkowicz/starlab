"""Photos keep their own color space: wide-gamut profiles, untagged choices, display, export."""

import io
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from starlab.domain.imaging import display_pixels
from starlab.infrastructure.tiff_io import (
    _conversion_of,
    _evaluate_curve,
    _page_color,
    read_tiff,
    write_tiff,
)
from starlab.presentation.qt import color, image_view
from tests.test_icc_conversion import PROPHOTO, _fixed, gamma_curve, make_profile

CODES = np.array(
    [[[65535, 0, 0], [0, 65535, 0]], [[0, 0, 65535], [30000, 40000, 50000]]], np.uint16
)


@pytest.fixture(autouse=True)
def qt_app(qapp):  # a QApplication: a bare QGuiApplication would abort later widget tests
    return qapp


def write_rgb(path, data, profile=None):
    extra = [(34675, "B", len(profile), profile, False)] if profile else []
    tifffile.imwrite(path, data, photometric="rgb", metadata=None, extratags=extra)


def test_prophoto_keeps_primaries_and_round_trips(tmp_path):
    icc = color.untagged_profile("prophoto")
    source = tmp_path / "pp.tif"
    write_rgb(source, CODES, icc)
    frame = read_tiff(source)
    assert frame.profile == icc and frame.note.startswith("Kept in")
    np.testing.assert_allclose(frame.pixels[0, 0], [1, 0, 0], atol=1e-6)  # not clipped to sRGB
    curves = _conversion_of(icc).curves
    expected = [
        _evaluate_curve(c, np.array([v / 65535]))[0] for c, v in zip(curves, (30000, 40000, 50000))
    ]
    np.testing.assert_allclose(frame.pixels[1, 1], expected, atol=1e-5)
    out = tmp_path / "out.tif"
    write_tiff(out, frame, frame.pixels)
    with tifffile.TiffFile(out) as tf:
        assert bytes(tf.pages[0].tags[34675].value) == icc
        assert np.abs(tf.pages[0].asarray().astype(int) - CODES.astype(int)).max() <= 1


def test_mmod_tag_is_accepted(tmp_path):
    profile = make_profile(PROPHOTO, gamma_curve(1.8), extra={b"mmod": b"text\0\0\0\0x\0"})
    path = tmp_path / "mmod.tif"
    write_rgb(path, CODES, profile)
    assert read_tiff(path).profile == profile


def test_untagged_file_uses_the_chosen_space(tmp_path):
    path = tmp_path / "plain.tif"
    write_rgb(path, CODES)
    plain = read_tiff(path)
    assert plain.profile == b"" and plain.note == "Untagged image: sRGB assumed."
    adobe = color.untagged_profile("adobe-rgb")
    frame = read_tiff(path, untagged=adobe)
    assert frame.profile == adobe
    assert frame.note.startswith("Untagged image: '") and frame.note.endswith("assumed.")
    assert color.untagged_profile("srgb") == b"" and color.untagged_profile("junk") == b""


def test_untagged_file_marked_not_srgb_explains_itself():
    def page(color_space):
        exif = SimpleNamespace(value={"ColorSpace": color_space})
        return SimpleNamespace(photometric=2, tags={"ExifTag": exif})

    note = _page_color(page(65535), None, b"")[0]  # what Photoshop writes without a profile
    assert "without its color profile" in note and "Untagged" in note
    assert _page_color(page(1), None, b"")[0] == "Untagged image: sRGB assumed."
    adobe = color.untagged_profile("adobe-rgb")
    assert "without its color profile" not in _page_color(page(65535), None, adobe)[0]


def _pixmap_codes(frame):
    image = image_view._pixmap(frame.pixels, frame.color_space, frame.profile).toImage()
    return np.array(
        [
            [image.pixelColor(x, y).getRgb()[:3] for x in range(image.width())]
            for y in range(image.height())
        ]
    )


def test_pixmap_matches_littlecms_conversion_to_the_display_space(tmp_path, monkeypatch):
    monkeypatch.setattr(image_view, "DISPLAY_SPACE", color.DISPLAY_SPACE)
    srgb_curve = (
        b"para\0\0\0\0"
        + struct.pack(">HH", 3, 0)
        + _fixed((2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045))
    )
    working = make_profile(
        PROPHOTO, srgb_curve
    )  # ProPhoto primaries, sRGB curve (what display tags)
    target = (
        color.untagged_profile("display-p3")
        if color.DISPLAY_SPACE != color.NamedSpace.SRgb
        else None
    )
    target_profile = (
        ImageCms.ImageCmsProfile(io.BytesIO(target)) if target else ImageCms.createProfile("sRGB")
    )
    path = tmp_path / "pp.tif"
    colors = np.array(
        [
            [[40000, 30000, 30000], [30000, 40000, 30000]],
            [[30000, 30000, 40000], [50000, 45000, 20000]],
        ],
        np.uint16,
    )
    write_rgb(path, colors, color.untagged_profile("prophoto"))
    frame = read_tiff(path)
    encoded = display_pixels(frame.pixels, frame.color_space)
    reference = ImageCms.profileToProfile(
        Image.fromarray(encoded),
        ImageCms.ImageCmsProfile(io.BytesIO(working)),
        target_profile,
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        outputMode="RGB",
    )
    difference = np.abs(_pixmap_codes(frame).astype(int) - np.asarray(reference).astype(int))
    assert difference.max() <= 3, difference.max()


def test_pixmap_falls_back_to_srgb_when_qt_cannot_read_the_profile(monkeypatch):
    from PySide6.QtGui import QColorSpace

    profile = make_profile(PROPHOTO, gamma_curve(1.8))
    real = color.source_space
    monkeypatch.setattr(image_view, "source_space", lambda p: QColorSpace() if p else real(p))
    pixels = np.full((4, 4, 3), 0.25, np.float32)
    pixmap = image_view._pixmap(pixels, "linear-srgb", profile)
    assert not pixmap.isNull() and pixmap.width() == 4  # never a blank preview
