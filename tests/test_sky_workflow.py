from dataclasses import replace

import numpy as np

from starlab.bootstrap import create_window
from starlab.domain.imaging import ImageFrame
from starlab.domain.sky_mask import SkyMask
from starlab.domain.stars import Star


def test_mask_precedes_detection_and_sliders_reuse_it(qtbot, monkeypatch):
    window = create_window(backend="cpu")
    qtbot.addWidget(window)
    controller = window.controller
    frame = ImageFrame(np.zeros((64, 96, 3), np.float32))
    controller.session.open(frame)
    mask = SkyMask(
        1, np.repeat((np.arange(64) < 40)[:, None], 96, axis=1).astype(np.uint8), (64, 96)
    )
    calls = []

    def mask_service(*args):
        calls.append("mask")
        return mask

    def analyze(*args, **kwargs):
        assert calls == ["mask"] and kwargs["sky_mask"] is mask
        calls.append("detect")
        return (Star(1, 40, 25, 0.8, (0.8,) * 3),)

    controller.services.sky_mask = mask_service
    monkeypatch.setattr(controller.services, "analyze", analyze)
    controller.analyze()
    qtbot.waitUntil(lambda: not controller.runner.busy)
    assert controller.session.sky_mask is mask
    controller.change_settings(
        replace(
            controller.session.settings,
            primary=replace(controller.session.settings.primary, intensity=60),
        )
    )
    qtbot.waitUntil(lambda: not controller.runner.busy and not controller.debounce.isActive())
    assert calls == ["mask", "detect"]
    assert not controller.preview.effects[40:].any()
    assert controller.shutdown()


def test_catalog_undo_restores_its_mask():
    from starlab.application.session import Session
    from starlab.domain.stars import DetectionSettings

    session = Session()
    session.open(ImageFrame(np.zeros((8, 8, 3), np.float32)))
    mask = SkyMask(2, np.ones((4, 4), np.uint8), (8, 8))
    settings = DetectionSettings(sky_only=True, method="multiscale", threshold_sigma=7)
    session.set_catalog((Star(1, 3, 3, 1, (1,) * 3),), sky_mask=mask, detection_settings=settings)
    session.set_catalog((), sky_mask=None, detection_settings=DetectionSettings())
    assert session.undo() and session.sky_mask is mask
    assert session.detection_settings == settings
    assert session.redo() and session.sky_mask is None
    assert session.detection_settings == DetectionSettings()


def test_detector_selector_exposes_larger_stars_with_correct_units(qtbot):
    window = create_window(backend="cpu")
    qtbot.addWidget(window)
    window.detection_method.setCurrentIndex(1)
    assert window.detection_method.currentData() == "multiscale"
    assert window.threshold.value() == 5 and "σ" in window.threshold.suffix()
    window.threshold.setValue(7)
    window.detection_method.setCurrentIndex(0)
    assert window.threshold.value() == 0.2 and window.threshold.suffix() == ""
    window.detection_method.setCurrentIndex(1)
    assert window.threshold.value() == 7
    assert window.controller.shutdown()


def test_cancel_after_mask_restores_committed_catalog_controls(qtbot, monkeypatch):
    from threading import Event

    from starlab.domain.imaging import check_cancel

    window = create_window(backend="cpu")
    qtbot.addWidget(window)
    controller = window.controller
    controller.session.open(ImageFrame(np.zeros((32, 48, 3), np.float32)))
    controller.session.set_catalog((Star(1, 20, 25, 0.5, (0.5,) * 3),))
    mask = SkyMask(
        2, np.repeat((np.arange(16) < 8)[:, None], 24, axis=1).astype(np.uint8), (32, 48)
    )
    controller.services.sky_mask = lambda *_: mask
    entered = Event()

    def analyze(frame, source, settings, cancel, **kwargs):
        entered.set()
        cancel.wait(3)
        check_cancel(cancel)
        return ()

    monkeypatch.setattr(controller.services, "analyze", analyze)
    controller.analyze()
    qtbot.waitUntil(entered.is_set)
    assert controller.mask_preview is mask
    controller.cancel()
    qtbot.waitUntil(lambda: not controller.runner.busy)
    assert controller.session.sky_mask is None
    assert controller.mask_preview is None
    assert window.detection_method.currentData() == "native"
    assert controller.shutdown()


def test_mask_icon_restores_view_without_reanalysis(qtbot):
    from PySide6.QtCore import Qt

    window = create_window(backend="cpu")
    qtbot.addWidget(window)
    window.show()
    controller = window.controller
    controller.session.open(ImageFrame(np.zeros((64, 96, 3), np.float32)))
    mask = SkyMask(1, np.ones((64, 96), np.uint8), (64, 96))
    stars = (Star(1, 40, 25, 0.8, (0.8,) * 3),)
    controller.session.set_catalog(stars, sky_mask=mask)
    window.set_loaded(True)
    controller.refresh()
    qtbot.waitUntil(lambda: not controller.runner.busy)
    jobs = []
    controller.runner.activity.connect(jobs.append)
    window._view("effects")
    qtbot.mouseClick(window.mask_button, Qt.MouseButton.LeftButton)
    assert window.mode == "mask" and window.mask_button.isChecked()
    qtbot.mouseClick(window.mask_button, Qt.MouseButton.LeftButton)
    assert window.mode == "effects" and not window.mask_button.isChecked()
    window._view("mask")  # Dropdown and icon stay synchronized.
    window._before_pressed()
    window._before_released()
    assert window.mode == "mask" and window.mask_button.isChecked()
    qtbot.mouseClick(window.mask_button, Qt.MouseButton.LeftButton)
    assert window.mode == "effects" and not window.mask_button.isChecked()
    assert jobs == [] and controller.session.stars is stars and controller.session.sky_mask is mask
    assert controller.shutdown()


def test_open_without_automatic_detection_still_masks_and_keeps_mask_on_cancel(qtbot):
    from starlab.application.use_cases import ImageServices
    from starlab.presentation.qt.controller import Controller
    from starlab.presentation.qt.main_window import MainWindow

    frame = ImageFrame(np.zeros((32, 48, 3), np.float32))
    mask = SkyMask(1, np.ones((32, 48), np.uint8), (32, 48))
    window = MainWindow()
    qtbot.addWidget(window)
    controller = Controller(
        window,
        ImageServices(read=lambda *_: frame, write=None, sky_mask=lambda *_: mask),
        None,
        None,
    )
    window.controller = controller
    window.auto_detect.setChecked(False)
    controller.open_path("unused.tif")
    qtbot.waitUntil(lambda: not controller.runner.busy)
    assert controller.session.sky_mask is mask and controller.session.stars == ()
    assert not controller.session.undo(), "Initial mask must not be removable through Undo."
    controller.cancel()
    assert controller.session.sky_mask is mask
    assert controller.shutdown()


def test_import_overlaps_mask_and_detection_reuses_prepared_mask(qtbot):
    from threading import Event

    from starlab.application.use_cases import ImageServices
    from starlab.presentation.qt.controller import Controller
    from starlab.presentation.qt.main_window import MainWindow

    frame = ImageFrame(np.zeros((32, 48, 3), np.float32))
    mask = SkyMask(1, np.ones((32, 48), np.uint8), (32, 48))
    reading, segmenting = Event(), Event()

    def read(*_):
        reading.set()
        assert segmenting.wait(1), "Mask did not run alongside import"
        return frame

    def read_mask(*_):
        segmenting.set()
        assert reading.wait(1), "Import did not run alongside mask"
        return mask

    def repeated_mask(*_):
        raise AssertionError("Mask was calculated twice")

    window = MainWindow()
    qtbot.addWidget(window)
    window.controller = Controller(
        window, ImageServices(read, None, sky_mask=repeated_mask, read_mask=read_mask), None, None
    )
    window.controller.open_path("unused.tif")
    qtbot.waitUntil(lambda: not window.controller.runner.busy)
    assert not window.error_label.text(), window.error_label.text()
    assert window.controller.session.sky_mask is mask
    assert window.controller.session.detection_settings.sky_only
    assert window.controller.shutdown()


def _brush_window(qtbot, with_mask=True, with_service=True):
    window = create_window(backend="cpu")
    qtbot.addWidget(window)
    window.show()
    controller = window.controller
    controller.session.open(ImageFrame(np.zeros((64, 96, 3), np.float32)))
    mask = SkyMask(1, np.ones((64, 96), np.uint8), (64, 96))
    if with_mask:
        controller.session.set_catalog((), sky_mask=mask)
    if with_service:
        controller.services.sky_mask = lambda *args: mask
    window.set_loaded(True)
    controller.refresh()
    qtbot.waitUntil(lambda: not controller.runner.busy)
    return window, controller, mask


def test_brush_stroke_paints_foreground_in_one_undo_step(qtbot):
    window, controller, mask = _brush_window(qtbot)
    window.tool_changed.emit("brush")
    assert window.mode == "mask" and window.mask_button.isChecked()
    view = window.image_view
    view.mask_stroke_started.emit()
    view.mask_painted.emit(10, 10, 10, 10, 2, False)
    view.mask_painted.emit(10, 10, 30, 10, 2, False)
    view.mask_stroke_finished.emit()
    painted = controller.session.sky_mask
    assert painted is not mask and not painted.allowed_at(20, 10) and painted.allowed_at(20, 40)
    view.mask_stroke_started.emit()
    view.mask_painted.emit(20, 10, 20, 10, 2, True)  # restore sky
    view.mask_stroke_finished.emit()
    assert controller.session.sky_mask.allowed_at(20, 10)
    controller.undo()
    assert controller.session.sky_mask is painted
    controller.undo()
    assert controller.session.sky_mask is mask
    assert not controller.session.edited
    assert controller.shutdown()


def test_brush_with_real_mouse_events(qtbot):
    from PySide6.QtCore import QPoint, Qt

    window, controller, mask = _brush_window(qtbot)
    window.tool_changed.emit("brush")
    view = window.image_view
    center = QPoint(view.viewport().width() // 2, view.viewport().height() // 2)
    qtbot.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    qtbot.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    point = view.mapToScene(center)
    assert not controller.session.sky_mask.allowed_at(point.x() - 0.5, point.y() - 0.5)
    assert controller.shutdown()


def test_brush_without_mask_reports_and_changes_nothing(qtbot):
    window, controller, _ = _brush_window(qtbot, with_mask=False)
    view = window.image_view
    view.mask_stroke_started.emit()
    view.mask_painted.emit(10, 10, 10, 10, 2, False)
    view.mask_stroke_finished.emit()
    assert controller.session.sky_mask is None
    assert "not ready" in window.error_label.text()
    window.show_error("")
    controller.services.sky_mask = None
    view.mask_stroke_started.emit()
    view.mask_painted.emit(10, 10, 10, 10, 2, False)
    view.mask_stroke_finished.emit()
    assert controller.session.sky_mask is None
    assert "sky model" in window.error_label.text()
    assert controller.shutdown()


def test_brush_drag_with_alt_restores_sky(qtbot):
    from PySide6.QtCore import QPoint, Qt

    window, controller, mask = _brush_window(qtbot)
    window.tool_changed.emit("brush")
    view = window.image_view
    view.brush_size = 3
    viewport = view.viewport()
    center = QPoint(viewport.width() // 2, viewport.height() // 2)
    end = center + QPoint(40, 0)
    qtbot.mousePress(viewport, Qt.MouseButton.LeftButton, pos=center)
    qtbot.mouseMove(viewport, pos=end)
    qtbot.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=end)
    middle = view.mapToScene(center + QPoint(20, 0))
    assert not controller.session.sky_mask.allowed_at(middle.x() - 0.5, middle.y() - 0.5)
    alt = Qt.KeyboardModifier.AltModifier
    qtbot.mousePress(viewport, Qt.MouseButton.LeftButton, alt, center)
    qtbot.mouseMove(viewport, pos=end)
    qtbot.mouseRelease(viewport, Qt.MouseButton.LeftButton, alt, end)
    assert controller.session.sky_mask.allowed_at(middle.x() - 0.5, middle.y() - 0.5)
    assert controller.shutdown()


def test_brush_size_buttons_and_bracket_shortcuts(qtbot):
    from PySide6.QtCore import Qt

    window, controller, _ = _brush_window(qtbot)
    smaller, larger = window.brush_size_buttons
    assert not larger.isVisible()
    window.tool_changed.emit("brush")
    assert smaller.isVisible() and larger.isVisible()
    view = window.image_view
    start = view.brush_size
    larger.click()
    assert view.brush_size == start * 1.25
    smaller.click()
    assert view.brush_size == start
    window.effect_panel.setFocus()
    qtbot.keyClick(window, Qt.Key.Key_BracketRight)
    assert view.brush_size == start * 1.25
    qtbot.keyClick(window, Qt.Key.Key_BracketLeft)
    assert view.brush_size == start
    window.tool_changed.emit("pan")
    assert not larger.isVisible()
    assert controller.shutdown()


def test_brush_add_and_subtract_buttons_follow_x_shortcut(qtbot):
    from PySide6.QtCore import Qt

    window, controller, _ = _brush_window(qtbot)
    add, subtract = window.brush_mode_buttons
    window.tool_changed.emit("brush")
    assert add.isVisible() and subtract.isVisible() and add.isChecked()
    view = window.image_view
    subtract.click()
    assert view.brush_restore and subtract.isChecked()
    view.mask_stroke_started.emit()
    view.mask_painted.emit(10, 50, 10, 50, 2, view.brush_restore)
    view.mask_stroke_finished.emit()
    assert controller.session.sky_mask.allowed_at(10, 50)
    qtbot.keyClick(window, Qt.Key.Key_X)
    assert not view.brush_restore and add.isChecked()
    qtbot.keyClick(window, Qt.Key.Key_X)
    assert view.brush_restore and subtract.isChecked()
    window.tool_changed.emit("pan")
    assert not add.isVisible()
    assert controller.shutdown()
