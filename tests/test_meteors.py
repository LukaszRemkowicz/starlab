from dataclasses import replace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt

from starlab.application.session import Session
from starlab.application.use_cases import _export_bands
from starlab.domain.effects.meteor_detection import detect_meteors
from starlab.domain.effects.meteors import Meteor, meteor_path, meteor_width
from starlab.domain.effects.render import composite, meteor_layer, render_effects
from starlab.domain.effects.settings import EffectSettings
from starlab.domain.imaging import ImageFrame
from starlab.domain.presets import parse_preset, preset_data
from starlab.domain.sky_mask import FOREGROUND, SKY, SkyMask

SHAPE = (64, 128, 3)
FLAT = Meteor(20, 32, 108, 32, width=1.2)


def settings_with(**changes):
    base = EffectSettings()
    return replace(base, meteor=replace(base.meteor, **changes))


def trail_image(shape=SHAPE, faint=0.05, bright=0.2, sky=0.02):
    """A gently graded sky with a horizontal trail at row 32, brighter over columns 40-55."""
    height, width = shape[:2]
    image = sky + np.linspace(0, 0.01, width, dtype=np.float32)[None, :].repeat(height, 0)
    image = np.repeat(image[..., None], 3, axis=2)
    across = np.exp(-0.5 * ((np.arange(height) - 32) / 1.2) ** 2)[:, None]
    strength = np.where((np.arange(width) >= 40) & (np.arange(width) < 56), bright, faint)
    strength[(np.arange(width) < 20) | (np.arange(width) > 108)] = 0
    image += (across * strength)[..., None] * np.array([0.8, 1.0, 0.6], np.float32)
    return image.astype(np.float32)


TRAIL = trail_image()
LEVEL = Meteor(20, 32, 108, 32, width=1.2)


@pytest.mark.parametrize(
    "parameters, meteors",
    [
        (settings_with(enabled=False).meteor, (FLAT,)),
        (settings_with(intensity=0).meteor, (FLAT,)),
        (EffectSettings().meteor, ()),
    ],
)
def test_no_layer_when_disabled_silent_or_unmarked(parameters, meteors):
    assert meteor_layer(SHAPE, meteors, parameters, TRAIL) is None


def test_only_the_photographed_trail_is_brightened_and_bright_parts_most():
    layer = meteor_layer(SHAPE, (LEVEL,), settings_with(intensity=10).meteor, TRAIL)
    brightness = layer.sum(axis=2)
    assert brightness[:24].max() < 1e-4 and brightness[41:].max() < 1e-4  # sky untouched
    assert brightness[32, 30] > 0 and brightness[32, 48] > 0
    # Four times the light gains far more than four times as much (Flares emphasis).
    assert brightness[32, 48] > 8 * brightness[32, 30]
    linear = meteor_layer(SHAPE, (LEVEL,), settings_with(intensity=10, flares=0).meteor, TRAIL)
    ratio = linear.sum(axis=2)[32, 48] / linear.sum(axis=2)[32, 30]
    assert ratio == pytest.approx(4, rel=0.15)  # without emphasis it follows the photo
    green = layer[32, 30]
    assert green[1] > green[0] > green[2]  # the trail keeps its own color


def test_an_empty_sky_gets_nothing_even_where_a_meteor_is_marked():
    sky = trail_image(faint=0, bright=0)
    layer = meteor_layer(SHAPE, (LEVEL,), EffectSettings().meteor, sky)
    assert layer is None or layer.max() < 1e-4


def test_flares_light_the_brightest_places_one_by_one():
    image = trail_image()
    across = np.exp(-0.5 * ((np.arange(SHAPE[0]) - 32) / 1.2) ** 2)[:, None, None]
    second = np.zeros((1, SHAPE[1], 1), np.float32)
    second[0, 80:92] = 0.12  # a fainter second bright place
    image = (image + across * second).astype(np.float32)
    lit = {
        count: meteor_layer(
            SHAPE, (LEVEL,), settings_with(intensity=10, flares=count).meteor, image
        ).sum(axis=2)[32]
        for count in (0, 1, 2)
    }
    assert lit[1][48] > 5 * lit[0][48]  # the brightest place flares first
    assert lit[1][86] < 1.5 * lit[0][86] < lit[2][86] / 3  # the second one only with two


def test_soft_adds_a_glow_beside_the_trail_and_zero_adds_none():
    sharp = meteor_layer(SHAPE, (LEVEL,), settings_with(intensity=10, size=100).meteor, TRAIL)
    soft = settings_with(intensity=10, size=100, softness=100).meteor
    glow = meteor_layer(SHAPE, (LEVEL,), soft, TRAIL)
    # The glow spreads with the trail's length: here a few pixels beside the short trail.
    assert sharp[37, 48].max() < 1e-5 < glow[37, 48].min()
    assert glow[37, 48].max() > 0.01 * glow[32, 48].max()  # visible, not a trace
    # Away from the trail the glow keeps the meteor's colour instead of turning white.
    hue = glow[32, 48] / glow[32, 48].max()
    np.testing.assert_allclose(glow[37, 48] / glow[37, 48].max(), hue, atol=0.1)


def test_the_glow_lies_flattened_along_the_trail_not_as_a_ball():
    flare = settings_with(intensity=10, size=100, flares=1)
    sharp = meteor_layer(SHAPE, (LEVEL,), flare.meteor, TRAIL)
    glow = meteor_layer(SHAPE, (LEVEL,), replace(flare.meteor, softness=100), TRAIL)
    added = (glow - sharp).max(axis=2)
    beside = added[35]  # three pixels off the trail
    column = int(beside.argmax())
    half = beside[column] / 2
    along = int((beside > half).sum())
    across = int((added[35:, column] > half).sum())
    assert along > 2 * across


def test_without_flares_the_whole_trail_glows_most_at_its_brightest_place():
    rows, columns = np.mgrid[0:120, 0:400].astype(np.float32)
    along = np.exp(-0.5 * ((columns - 130) / 60) ** 2)  # brightest a third of the way
    line = 0.05 + 0.5 * along * np.exp(-0.5 * ((rows - 60) / 1.2) ** 2)
    image = np.repeat(line[..., None], 3, axis=2)
    meteor = Meteor(20, 60, 380, 60, width=1.2)
    plain = settings_with(size=100, flares=0).meteor
    layers = [
        meteor_layer(image.shape, (meteor,), replace(plain, softness=soft, flares=flares), image)
        for soft, flares in ((0, 0), (100, 0), (100, 1))
    ]
    beside = [layer[68].max(axis=1) for layer in layers]  # eight pixels off the trail
    assert beside[0].max() < 1e-5
    assert abs(int(beside[1].argmax()) - 130) < 25
    assert beside[1][130] > 2 * beside[1][250] > 0
    assert beside[1].max() < 0.7 * beside[2].max()  # a flare glows more than the trail
    # Farther from the trail the glow is about as long along it, so it has no sideways feathers.
    near, far = (layers[2][row].max(axis=1) for row in (68, 80))
    assert (far > far.max() / 2).sum() > 0.75 * (near > near.max() / 2).sum()


def test_soft_melts_the_edge_of_the_trail_itself():
    def steepest(softness):
        strong = settings_with(intensity=140, size=65, flares=1, softness=softness).meteor
        layer = meteor_layer(SHAPE, (LEVEL,), strong, TRAIL).max(axis=2)
        return np.abs(np.diff(layer[:, 48])).max(), layer[:, 48].max()

    (hard, _), (soft, peak) = steepest(0), steepest(100)
    assert soft < 0.5 * hard
    assert peak > 0.8  # softer, not dimmer


def test_crops_bands_and_reduced_previews_match_the_whole_image():
    parameters = settings_with(intensity=10, softness=60).meteor
    full = meteor_layer(SHAPE, (LEVEL,), parameters, TRAIL)
    crop = meteor_layer((30, 50, 3), (LEVEL,), parameters, TRAIL, origin=(40, 20))
    np.testing.assert_allclose(crop, full[20:50, 40:90], atol=1e-6)  # seamless at any cut
    for sampling in (2, 4):
        reduced = meteor_layer(
            (SHAPE[0] // sampling, SHAPE[1] // sampling, 3),
            (LEVEL,),
            parameters,
            TRAIL,
            sampling=sampling,
        )
        height, width = SHAPE[0] // sampling, SHAPE[1] // sampling
        blocks = full.reshape(height, sampling, width, sampling, 3).mean(axis=(1, 3))
        np.testing.assert_allclose(reduced, blocks, atol=0.02)  # the export, reduced


def test_a_crop_beside_a_diagonal_trail_gets_nothing():
    sky = np.full((64, 64, 3), 0.02, np.float32)
    layer = meteor_layer(
        (8, 8, 3), (Meteor(10, 10, 50, 50),), EffectSettings().meteor, sky, (0, 56)
    )
    assert layer is None or not layer.any()


def test_hue_and_saturation_recolor_the_trail():
    plain = meteor_layer(SHAPE, (LEVEL,), settings_with(intensity=10).meteor, TRAIL)[32, 30]
    vivid = settings_with(intensity=10, saturation=100).meteor
    colored = meteor_layer(SHAPE, (replace(LEVEL, color=(0.8, 1.0, 0.6)),), vivid, TRAIL)[32, 30]
    assert colored[1] / (colored[0] + colored[2]) > plain[1] / (plain[0] + plain[2])


def test_render_effects_lights_meteors_without_stars_and_mask_hides_them():
    frame = ImageFrame(TRAIL)
    assert render_effects(frame, (), EffectSettings(), meteors=(LEVEL,)).max() > 0
    assert not render_effects(frame, (), EffectSettings()).any()
    mask = SkyMask(1, np.zeros(SHAPE[:2], np.uint8), SHAPE[:2])
    assert not render_effects(frame, (), EffectSettings(), sky_mask=mask, meteors=(LEVEL,)).any()


def new_session(width=32, height=32):
    session = Session()
    session.open(ImageFrame(np.zeros((height, width, 3), np.float32)))
    return session


def test_session_add_undo_redo_remove_and_reset():
    session = new_session()
    session.add_meteor((2, 3), (20, 25))
    assert len(session.meteors) == 1 and not session.edited
    meteor = session.meteors[0]
    session.set_catalog(())
    assert session.meteors == (meteor,)
    assert session.undo() and session.undo() and not session.meteors
    assert session.redo() and session.redo() and session.meteors == (meteor,)
    session.remove_meteor(meteor)
    assert not session.meteors
    assert session.undo() and session.meteors == (meteor,)
    session.open(ImageFrame(np.zeros((32, 32, 3), np.float32)))
    assert not session.meteors


@pytest.mark.parametrize(
    "start, end", [((-1, 5), (10, 10)), ((5, 5), (32, 10)), ((5, 5), (5.5, 5))]
)
def test_session_rejects_bad_marks_without_touching_history(start, end):
    session = new_session()
    session.add_meteor((2, 2), (20, 20))
    undo, revision = list(session._undo), session.revision
    with pytest.raises(ValueError):
        session.add_meteor(start, end)
    assert session._undo == undo and session.revision == revision and len(session.meteors) == 1


def test_preset_without_meteor_group_gets_defaults_and_round_trips():
    settings = settings_with(intensity=33, size=71, hue=-20)
    data = preset_data(settings)
    assert parse_preset(data) == settings
    for group in data["settings"].values():
        del group["flares"], group["softness"]
    assert parse_preset(data).meteor.flares == 2
    assert parse_preset(preset_data(parse_preset(data))) == parse_preset(data)
    data = preset_data(settings_with(flares=3))
    assert parse_preset(data).meteor.flares == 3
    del data["settings"]["meteor"]
    assert parse_preset(data) == EffectSettings()
    with pytest.raises(ValueError, match="all effect groups"):
        del data["settings"]["ring"]
        parse_preset(data)


@pytest.mark.parametrize("thickness, wide", [(3, 1.3), (9, 3.8)])
def test_width_is_measured_from_the_photographed_trail(thickness, wide):
    image = np.full((120, 400, 3), 0.02, np.float32)
    image[60 - thickness // 2 : 61 + thickness // 2, 40:361] = 0.6
    assert meteor_width(image, (40, 60), (360, 60)) == pytest.approx(wide, abs=0.5)


def test_each_trail_whitens_at_its_own_brightest_part():
    faint = trail_image(faint=0.005, bright=0.02)  # a tenth of TRAIL's light
    parameters = settings_with(intensity=10).meteor
    bright_layer = meteor_layer(SHAPE, (LEVEL,), parameters, TRAIL).sum(axis=2)
    faint_layer = meteor_layer(SHAPE, (LEVEL,), parameters, faint).sum(axis=2)
    # A faint meteor flares at its own brightest place too, not only the brightest meteors.
    assert faint_layer[32, 48] > 10 * faint_layer[32, 30]
    assert bright_layer[32, 48] > 5 * bright_layer[32, 30]


def test_overbright_light_keeps_the_trail_color_instead_of_burning_white():
    layer = meteor_layer(SHAPE, (LEVEL,), settings_with(intensity=200).meteor, TRAIL)[32, 48]
    assert layer.max() < 1 and layer[1] > layer[0] > layer[2]  # green, as the trail


def test_export_bands_match_the_full_frame_render():
    rng = np.random.default_rng(5)
    frame = ImageFrame((0.02 + rng.random((300, 90, 3)) * 0.01).astype(np.float32))
    meteors = (Meteor(10, 120, 80, 290), Meteor(5, 10, 60, 40))
    settings = settings_with(intensity=80)
    bands = np.concatenate(list(_export_bands(frame, (), settings, False, None, None, meteors)))
    expected = composite(frame, render_effects(frame, (), settings, meteors=meteors))
    assert bands.shape[0] == 300
    np.testing.assert_allclose(bands, expected, atol=1e-6)


def point(view, x, y):
    return view.mapFromScene(QPointF(x + 0.5, y + 0.5))


def test_view_emits_meteor_marked_for_a_drag(qtbot):
    from starlab.presentation.qt.image_view import ImageView

    view = ImageView()
    qtbot.addWidget(view)
    view.resize(300, 300)
    view.set_pixels(np.zeros((100, 100, 3), np.float32), "linear-srgb", 1, 100, 100)
    view.set_tool("meteor")
    with qtbot.waitSignal(view.meteor_marked) as blocker:
        qtbot.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=point(view, 20, 30))
        qtbot.mouseMove(view.viewport(), point(view, 50, 60))
        qtbot.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=point(view, 70, 80))
    x0, y0, x1, y1 = blocker.args
    assert (x0, y0, x1, y1) == pytest.approx((20, 30, 70, 80), abs=1)


def test_controller_marks_and_removes_meteors(qtbot):
    from starlab.bootstrap import create_window

    window = create_window(backend="cpu")
    qtbot.addWidget(window)
    controller = window.controller
    controller.session.open(ImageFrame(np.zeros((64, 64, 3), np.float32)))
    controller.mark_meteor(5, 5, 50, 5)
    assert len(controller.session.meteors) == 1
    controller.mark_meteor(27, 8, 27, 8)  # a click near the trail removes it
    assert not controller.session.meteors
    controller.mark_meteor(27, 40, 27, 40)  # a click far from any trail does nothing
    assert not controller.session.meteors
    assert controller.shutdown()


def sky_image(width, height, trails, seed=1, channels=3):
    """Noisy sky with star blobs and the given (x0, y0, x1, y1, amplitude) trails."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height + 16, width + 16), np.float32)
    for _ in range(width * height // 4000):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        sigma, amplitude = rng.uniform(1.2, 2.5), rng.uniform(0.05, 0.8)
        gx, gy = np.arange(int(x), int(x) + 17) - x - 8, np.arange(int(y), int(y) + 17) - y - 8
        blob = amplitude * np.exp(-(gx**2 + gy[:, None] ** 2) / (2 * sigma**2))
        image[int(y) : int(y) + 17, int(x) : int(x) + 17] += blob.astype(np.float32)
    image = image[8:-8, 8:-8] + 0.02 + rng.normal(0, 0.002, (height, width)).astype(np.float32)
    for x0, y0, x1, y1, amplitude in trails:
        layer = np.zeros_like(image)
        cv2.line(layer, (round(x0), round(y0)), (round(x1), round(y1)), amplitude, 2, cv2.LINE_AA)
        image += cv2.GaussianBlur(layer, (0, 0), 0.8)
    return np.repeat(image[..., None], channels, axis=2) if channels == 3 else image[..., None]


def matches(found, drawn, tolerance):
    """Whether a meteor's ends lie within the tolerance of the drawn ends, in either order."""
    ends = np.array([found.x0, found.y0, found.x1, found.y1])
    x0, y0, x1, y1 = drawn[:4]
    return (
        min(np.abs(ends - np.array(order)).max() for order in ((x0, y0, x1, y1), (x1, y1, x0, y0)))
        <= tolerance
    )


TRAILS = [
    (40, 60, 300, 90, 0.3),  # about 6.6 degrees: between two detector directions
    (60, 300, 330, 140, 0.25),
    (80, 130, 340, 330, 0.3),  # crosses the previous one
]


def test_detector_finds_trails_among_stars():
    pixels = sky_image(400, 400, TRAILS, seed=2)
    found = detect_meteors(pixels)
    assert len(found) == 3
    for drawn in TRAILS:
        assert any(matches(meteor, drawn, 8) for meteor in found)


def test_detector_ignores_stars_alone_and_bright_blobs_in_a_row():
    pixels = sky_image(400, 400, [])
    for column in range(100, 100 + 4 * 9, 9):
        pixels[200 - 3 : 200 + 4, column - 3 : column + 4] += 0.5
    assert detect_meteors(pixels) == ()


def test_detector_ignores_a_wide_faint_ridge_like_a_nebula_edge():
    trail = (20, 60, 380, 100, 0.3)
    pixels = sky_image(400, 400, [trail], seed=3)
    ridge = np.zeros(pixels.shape[:2], np.float32)
    cv2.line(ridge, (60, 360), (360, 200), 0.08, 8, cv2.LINE_AA)  # faint and wide
    pixels += cv2.GaussianBlur(ridge, (0, 0), 3)[..., None]
    found = detect_meteors(pixels)
    assert len(found) == 1 and matches(found[0], trail, 8)


def test_detector_respects_the_sky_mask():
    trails = [(20, 40, 230, 60, 0.3), (20, 220, 230, 240, 0.3)]
    pixels = sky_image(256, 256, trails)
    classes = np.full((16, 16), SKY, np.uint8)
    classes[10:, :] = FOREGROUND
    found = detect_meteors(pixels, SkyMask(16, classes, (256, 256)))
    assert len(found) == 1 and matches(found[0], trails[0], 8)


def test_detector_reports_full_image_coordinates_of_large_images():
    trail = (200, 300, 800, 700, 0.3)
    found = detect_meteors(sky_image(3000, 2000, [trail]))
    assert len(found) == 1 and matches(found[0], trail, 12)


def test_detector_accepts_single_channel_images():
    trail = (30, 50, 330, 120, 0.3)
    found = detect_meteors(sky_image(360, 200, [trail], channels=1))
    assert len(found) == 1 and matches(found[0], trail, 8)


@pytest.mark.parametrize("kind", ["tiny", "constant", "foreground"])
def test_detector_returns_nothing_for_degenerate_inputs(kind):
    mask = None
    if kind == "tiny":
        pixels = np.full((2, 2, 3), 0.1, np.float32)
    else:
        pixels = np.full((64, 64, 3), 0.1, np.float32)
    if kind == "foreground":
        pixels = sky_image(64, 64, [])
        mask = SkyMask(8, np.full((8, 8), FOREGROUND, np.uint8), (64, 64))
    assert detect_meteors(pixels, mask) == ()


def test_set_catalog_replaces_trails_and_none_keeps_them():
    session = new_session()
    session.add_meteor((2, 3), (20, 25))
    session.set_catalog((), meteors=())
    assert not session.meteors
    session.add_meteor((2, 3), (20, 25))
    kept = session.meteors
    session.set_catalog((), meteors=None)
    assert session.meteors == kept
    session.set_catalog((), meteors=(FLAT,))
    assert session.meteors == (FLAT,)


def test_controller_analysis_finds_trails_and_keeps_marked_ones(qtbot):
    from starlab.bootstrap import create_window

    window = create_window(backend="cpu")
    qtbot.addWidget(window)
    controller = window.controller
    trail = (30, 50, 330, 120, 0.3)
    controller.session.open(ImageFrame(sky_image(360, 200, [trail])))
    controller.analyze()
    qtbot.waitUntil(lambda: not controller.runner.busy, timeout=60000)
    assert len(controller.session.meteors) == 1
    assert window.effect_panel.source_counts["meteor"].text() == "1 trails"
    found = controller.session.meteors
    controller.analyze()
    qtbot.waitUntil(lambda: not controller.runner.busy, timeout=60000)
    assert controller.session.meteors == found  # untouched trails are simply found again
    controller.mark_meteor(300, 190, 340, 190)
    marked = controller.session.meteors
    assert len(marked) == 2
    controller.analyze()
    qtbot.waitUntil(lambda: not controller.runner.busy, timeout=60000)
    assert controller.session.meteors == marked
    for meteor in marked:
        controller.session.remove_meteor(meteor)
    controller.analyze()
    qtbot.waitUntil(lambda: not controller.runner.busy, timeout=60000)
    assert controller.session.meteors == ()  # trails the user removed stay removed
    assert controller.shutdown()


def arc_image(bend):
    """A dim noisy sky with one bright trail from (40, 100) to (360, 100) bowed by `bend`."""
    image = 0.02 + np.random.default_rng(3).normal(0, 0.002, (200, 400)).astype(np.float32)
    x = np.arange(40, 361, dtype=np.float32)
    y = 100 + bend * (1 - ((x - 200) / 160) ** 2)
    points = np.round(np.column_stack([x, y]) * 16).astype(np.int32)
    cv2.polylines(image, [points], False, 0.6, 2, cv2.LINE_AA, shift=4)
    cv2.circle(image, (150, 96), 3, 0.9, -1, cv2.LINE_AA)  # a star beside the trail
    return np.repeat(image[..., None], 3, axis=2)


@pytest.mark.parametrize("bend", [8.0, -6.0, 0.0])
def test_path_follows_the_arc_of_a_trail_from_a_rough_line(bend):
    start, end, found = meteor_path(arc_image(bend), (40, 103), (360, 98))
    assert found == pytest.approx(bend, abs=1)
    assert start == pytest.approx((40, 100), abs=1.5)
    assert end == pytest.approx((360, 100), abs=1.5)


def test_path_keeps_the_given_line_without_a_trail_to_follow():
    sky = arc_image(0)
    assert meteor_path(sky, (40, 30), (360, 40)) == ((40, 30), (360, 40), 0.0)  # empty sky
    assert meteor_path(sky, (40, 100), (50, 100)) == ((40, 100), (50, 100), 0.0)  # too short


def test_light_follows_the_arc_of_a_curved_trail():
    image = arc_image(8.0)
    session = Session()
    session.open(ImageFrame(image))
    session.add_meteor((40, 103), (360, 98))
    layer = meteor_layer(image.shape, session.meteors, settings_with(flares=0).meteor, image)
    brightness = layer.sum(axis=2)
    column = brightness[:, 200]
    centre = (column * np.arange(column.size)).sum() / column.sum()
    assert centre == pytest.approx(108, abs=0.5)  # the bowed middle
    assert brightness[:, 200].sum() > 0 and brightness[:60].max() < 1e-4


def test_marked_trails_take_the_arc_and_bad_bends_are_rejected():
    session = Session()
    session.open(ImageFrame(arc_image(8.0)))
    session.add_meteor((40, 103), (360, 98))
    assert session.meteors[0].bend == pytest.approx(8, abs=1)
    with pytest.raises(ValueError):
        Meteor(0, 0, 10, 10, bend=float("nan"))
    with pytest.raises(ValueError, match="width"):
        Meteor(0, 0, 10, 10, width=0)
    assert Meteor(0, 0, 100, 0, bend=10).distance(50, 10) == pytest.approx(0)
