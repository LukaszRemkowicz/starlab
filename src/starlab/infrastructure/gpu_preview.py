"""Fixed-catalog OpenGL preview stages; CPU export remains the numerical reference."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat, QVector2D
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLFunctions_3_3_Core,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
)
from shiboken6 import VoidPtr

from ..application.use_cases import Preview
from ..domain.array_types import BoolArray, FloatArray
from ..domain.effects.constants import SECONDARY_RAY_COUNT
from ..domain.effects.diffusion import mix_diffusion, preview_wings
from ..domain.effects.meteors import Meteor
from ..domain.effects.profiles import (
    directions,
    gain,
    image_diagonal,
    radial_extent,
    ray_coefficients,
    sine,
    source_colors,
)
from ..domain.effects.render import meteor_layer
from ..domain.effects.settings import KINDS, EffectKind, EffectParameters, EffectSettings
from ..domain.effects.soft_filter import halo_shape
from ..domain.imaging import ImageFrame, Pixels, check_cancel, preview_region_bounds
from ..domain.sky_mask import SkyMask
from ..domain.stars import Star

type Bounds = tuple[int, int, int, int]
type FrameIdentity = weakref.ReferenceType[ImageFrame] | ImageFrame
type CropKey = tuple[FrameIdentity, Bounds, int]
type GroupKey = tuple[EffectParameters, Bounds, int, int, int, SkyMask | None]
type SourceFilterKey = tuple[tuple[float, ...], CropKey | None, SkyMask | None]
type DiffusionKey = tuple[CropKey | None, float, SkyMask | None]
type BufferKey = int | tuple[float, ...]
type UniformComparable = float | int | tuple[float, float]

# Generated PySide stubs label void* as int, but the installed binding requires
# VoidPtr. Correct the callable boundary, keeping the actual pointer object.
type ReadPixels = Callable[[int, int, int, int, int, int, VoidPtr], None]
type UploadPixels = Callable[[QOpenGLTexture.PixelFormat, QOpenGLTexture.PixelType, VoidPtr], None]


def _view_region(
    frame: ImageFrame, region: Bounds | None, sampling: int, full_resolution: bool, max_edge: int
) -> tuple[Bounds, int, bool]:
    """Choose integer sampling with at least two samples per full-image axis."""
    if region is not None:
        return preview_region_bounds(frame, region, sampling), sampling, True
    stride: int = (
        1
        if full_resolution
        else max(1, (max(frame.width, frame.height) + max_edge - 1) // max_edge)
    )
    return (0, 0, frame.width, frame.height), min(stride, min(frame.width, frame.height) - 1), False


class GpuPreviewRenderer:
    """Create the surface on the GUI thread; render/close on one persistent worker."""

    def __init__(self) -> None:
        """Prepare GUI-owned surface; build the GL program for the worker to use."""
        surface_format: QSurfaceFormat = QSurfaceFormat()
        surface_format.setVersion(3, 3)
        surface_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        self.surface = QOffscreenSurface()
        self.surface.setFormat(surface_format)
        self.surface.create()
        self.context: QOpenGLContext | None = None
        self.program: QOpenGLShaderProgram | None = None
        self.vao = 0
        self.gl: QOpenGLFunctions_3_3_Core | None = None
        self.catalog: tuple[Star, ...] | None = None
        self.catalog_mask: SkyMask | None = None
        self.crop_key: CropKey | None = None
        self.crop: ImageFrame
        self.records: NDArray[np.float32]
        self.maximum: float = 0.0
        self.buffers: dict[str, QOpenGLBuffer] = {}
        self.buffer_keys: dict[str, BufferKey] = {}
        self.buffer_counts: dict[str, int] = {}
        self.target: QOpenGLFramebufferObject | None = None
        self.group_cache: dict[EffectKind, tuple[GroupKey, Pixels]] = {}
        self.renderer_name = ""
        self.uniform_locations: dict[str, int] = {}
        self.uniform_values: dict[str, UniformComparable] = {}
        self.source_texture: QOpenGLTexture | None = None
        # Bound to the shader's image sampler in passes that do not read it: macOS rejects a
        # draw whose active sampler has no complete texture and substitutes zeros, with a warning.
        self.placeholder_texture: QOpenGLTexture | None = None
        self.texture_key: CropKey | None = None
        self.reduction_cache: tuple[SourceFilterKey, Pixels, Pixels] | None = None
        self.diffusion_cache: tuple[DiffusionKey, Pixels, Pixels] | None = None
        with suppress(RuntimeError):  # reported by the first render, which tries again
            self._prepare()

    @property
    def _gpu(self) -> QOpenGLFunctions_3_3_Core:
        """Return GL functions only while their context has been initialized."""
        if self.gl is None:
            raise RuntimeError("Preview GPU functions are not initialized.")
        return self.gl

    @property
    def _shader(self) -> QOpenGLShaderProgram:
        """Return the initialized program, making its lifetime explicit to callers."""
        if self.program is None:
            raise RuntimeError("Preview shader program is not initialized.")
        return self.program

    def _attributes(self, buffer: QOpenGLBuffer, rays: int) -> None:
        """Bind the 21-float source layout and per-ray instance divisors."""
        buffer.bind()
        for location, offset, size in (
            (0, 0, 2),
            (1, 8, 3),
            (2, 20, 1),
            (3, 28, 1),
            (4, 32, 1),
            (5, 36, 3),
            (6, 48, 3),
            (7, 60, 3),
            (8, 72, 3),
        ):
            self._shader.enableAttributeArray(location)
            self._shader.setAttributeBuffer(location, 0x1406, offset, size, 84)
            self._gpu.glVertexAttribDivisor(location, rays)

    def _prepare(self) -> None:
        """Create the context and its program, then release them for the worker to use.

        This belongs on the GUI thread. Creating a context or compiling shaders makes Qt
        connections while PySide holds the GIL; on a worker that deadlocks against a GUI thread
        that holds Qt's connection lock and waits for the GIL to drop a Python slot. Moving the
        context to the worker takes the same lock, so its thread check is switched off instead.
        """
        QCoreApplication.setAttribute(
            Qt.ApplicationAttribute.AA_DontCheckOpenGLContextThreadAffinity
        )
        context: QOpenGLContext = QOpenGLContext()
        context.setFormat(self.surface.format())
        if not context.create() or not context.makeCurrent(self.surface):
            raise RuntimeError("OpenGL 3.3 is required for the live preview.")
        try:
            self._build_program(context)
        finally:
            context.doneCurrent()
        self.context = context

    def _initialize(self) -> None:
        """Activate the prepared context on the worker that renders."""
        if self.context is None:
            self._prepare()
        assert self.context is not None
        if not self.context.makeCurrent(self.surface):
            raise RuntimeError("Cannot activate the preview OpenGL context.")

    def _build_program(self, context: QOpenGLContext) -> None:
        """Compile packaged GLSL and create the context's vertex-array binding."""
        self.gl = QOpenGLFunctions_3_3_Core()
        if not self._gpu.initializeOpenGLFunctions():
            raise RuntimeError("Cannot initialize the preview GPU functions.")
        self.renderer_name = self._gpu.glGetString(0x1F01)
        self.program = QOpenGLShaderProgram()
        folder: Path = Path(__file__).with_name("shaders")
        for kind, name in (
            (QOpenGLShader.ShaderTypeBit.Vertex, "preview.vert"),
            (QOpenGLShader.ShaderTypeBit.Fragment, "preview.frag"),
        ):
            if not self._shader.addShaderFromSourceCode(
                kind, (folder / name).read_text(encoding="utf-8")
            ):
                raise RuntimeError(self._shader.log())
        if not self._shader.link():
            raise RuntimeError(self._shader.log())
        # The linked program outlives its shaders. Dropping them here leaves no Qt connection
        # for the worker to undo; link() then only confirms the linked state.
        self._shader.removeAllShaders()
        if not self._shader.link():
            raise RuntimeError(self._shader.log())
        self.uniform_locations.clear()
        self.uniform_values.clear()
        # QOpenGLVertexArrayObject would keep a Qt connection for the worker to undo.
        names: NDArray[np.uint32] = np.zeros(1, np.uint32)
        context.extraFunctions().glGenVertexArrays(1, cast(Sequence[int], names))
        self.vao = int(names[0])
        if not self.vao:
            raise RuntimeError("Cannot create the preview vertex array.")

    def _set_crop(self, frame: ImageFrame, region: Bounds, sampling: int) -> None:
        """Copy only a changed sampled region, retaining source identity in its key."""
        source_key: FrameIdentity
        try:
            source_key = weakref.ref(frame)
        except TypeError:
            source_key = frame
        key: CropKey = source_key, region, sampling
        if self.crop_key == key:
            return
        left, top, right, bottom = region
        self.crop = ImageFrame(
            frame.pixels[top:bottom:sampling, left:right:sampling],
            frame.name,
            frame.color_space,
            frame.note,
            frame.profile,
        )
        self.crop_key = key

    def _set_catalog(self, stars: tuple[Star, ...], sky_mask: SkyMask | None) -> None:
        """Repack a changed catalog and invalidate buffers derived from its identity."""
        if self.catalog is stars and self.catalog_mask is sky_mask:
            return
        self.catalog, self.catalog_mask = stars, sky_mask
        self.records = np.asarray(
            [
                (
                    star.x,
                    star.y,
                    *star.color,
                    star.brightness,
                    float(star.visible),
                    star.soft_weight,
                    *(star.source_profile or (0,) * 10),
                    *star.source_peak,
                )
                for star in stars
            ],
            dtype=np.float32,
        ).reshape(-1, 21)
        if sky_mask is not None and stars:
            self.records = self.records[sky_mask.keep(self.records[:, :2])]
        self.maximum = float(self.records[:, 5].max()) if len(self.records) else 0
        self.buffer_keys.clear()
        self.group_cache.clear()
        self.reduction_cache = None

    def _bind_target(self) -> None:
        """Allocate a size-matched float framebuffer and reset Screen blending."""
        height, width, _ = self.crop.pixels.shape
        self._gpu.glBindVertexArray(self.vao)
        if self.target is None or (self.target.width(), self.target.height()) != (width, height):
            self.target = None
            framebuffer_format: QOpenGLFramebufferObjectFormat = QOpenGLFramebufferObjectFormat()
            framebuffer_format.setInternalTextureFormat(0x8814)
            target = QOpenGLFramebufferObject(width, height, framebuffer_format)
            if not target.isValid():  # never keep a failed buffer for the next call
                raise RuntimeError("Cannot allocate the preview framebuffer.")
            self.target = target
        if not self.target.bind():
            raise RuntimeError("Cannot bind the preview framebuffer.")
        self._gpu.glViewport(0, 0, width, height)
        self._gpu.glDisable(0x0B71)
        self._gpu.glEnable(0x0BE2)
        self._gpu.glBlendEquation(0x8006)
        self._gpu.glBlendFunc(1, 0x0301)  # ONE, ONE_MINUS_SRC_COLOR
        self._gpu.glClearColor(0, 0, 0, 0)
        self._shader.bind()
        if self.placeholder_texture is None:
            placeholder: QOpenGLTexture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            placeholder.setSize(1, 1)
            placeholder.setMipLevels(1)
            placeholder.setMinMagFilters(
                QOpenGLTexture.Filter.Nearest, QOpenGLTexture.Filter.Nearest
            )
            placeholder.setFormat(QOpenGLTexture.TextureFormat.RGB32F)
            placeholder.allocateStorage(
                QOpenGLTexture.PixelFormat.RGB, QOpenGLTexture.PixelType.Float32
            )
            self.placeholder_texture = placeholder
        self.placeholder_texture.bind(0)
        self._uniform("originalImage", 0)

    def _uniform(self, name: str, value: QVector2D | float | int) -> None:
        """Upload a changed uniform, caching its location and normalized value."""
        comparable: UniformComparable = (
            (value.x(), value.y()) if isinstance(value, QVector2D) else value
        )
        if self.uniform_values.get(name) == comparable:
            return
        if name not in self.uniform_locations:
            self.uniform_locations[name] = self._shader.uniformLocation(name.encode())
        location: int = self.uniform_locations[name]
        if isinstance(value, QVector2D):
            self._gpu.glUniform2f(location, value.x(), value.y())
        elif type(value) is int:
            self._gpu.glUniform1i(location, value)
        else:
            self._gpu.glUniform1f(location, value)
        self.uniform_values[name] = comparable

    def _view_uniforms(self, region: Bounds, sampling: int, diagonal: int) -> None:
        """Map framebuffer samples to original full-image coordinates."""
        height, width, channels = self.crop.pixels.shape
        self._uniform("outputSize", QVector2D(width, height))
        self._uniform("origin", QVector2D(region[0], region[1]))
        self._uniform("sampling", float(sampling))
        self._uniform("scale", float(800 / max(diagonal, 1414)))
        self._uniform("gray", int(channels == 1))

    def _upload_buffer(self, name: str, key: BufferKey, records: NDArray[np.float32]) -> None:
        """Replace one instance buffer and record its source-selection key."""
        buffer: QOpenGLBuffer = self.buffers.setdefault(name, QOpenGLBuffer())
        if not buffer.isCreated():
            buffer.create()
        buffer.bind()
        buffer.allocate(records.tobytes(), records.nbytes)
        self.buffer_keys[name], self.buffer_counts[name] = key, len(records)

    def _effect_buffer(self, kind: EffectKind, quantity: float, threshold: float) -> int:
        """Select visible sources once per quantity/catalog change."""
        key: tuple[int, float] = id(self.catalog), quantity
        if self.buffer_keys.get(kind) != key:
            selected: BoolArray = (self.records[:, 5] > threshold) & (self.records[:, 6] > 0)
            self._upload_buffer(kind, key, self.records[selected])
        return self.buffer_counts[kind]

    def _effect_uniforms(
        self,
        kind: EffectKind,
        parameters: EffectParameters,
        diagonal: int,
        threshold: float,
        rays: int,
    ) -> None:
        """Configure one effect profile without changing its source catalog."""
        coefficient, widening = ray_coefficients(parameters, 800 / max(diagonal, 1414))
        values: dict[str, float] = dict(
            kind=KINDS.index(kind),
            rayCount=rays,
            cutoff=radial_extent(kind, parameters, diagonal),
            coefficient=coefficient,
            widening=widening,
            rayLength=parameters.length,
            intensity=gain(kind, parameters),
            threshold=threshold,
            ceiling=max(self.maximum, 1.0),
            hue=parameters.hue,
            saturation=parameters.saturation,
            rainbow=parameters.rainbow,
            frequency=parameters.frequency,
            phase=parameters.phase,
            softSize=1 + (max(diagonal, 1414) // 3) * (parameters.size / 100) ** 3,
            softPower=0.6 + 0.124 * parameters.falloff,
            softFilter=parameters.soft_filter / 100 if kind == "soft" else 0,
            ringPeak=(1 + 0.01 * (parameters.size + 25) ** 2) * max(diagonal, 1414) / 3768,
            innerWidth=parameters.inner_width,
            outerWidth=parameters.outer_width,
            innerPower=0.08 * (parameters.inner_falloff + 10),
            outerPower=0.08 * (parameters.outer_falloff + 10),
        )
        for name, value in values.items():
            self._uniform(
                name, value if type(value) is int and name in ("kind", "rayCount") else float(value)
            )
        for index, (angle, weight) in enumerate(directions(kind, parameters)):
            self._uniform(f"rayDirections[{index}]", QVector2D(sine(angle), -sine(angle + 900)))
            self._uniform(f"rayWeights[{index}]", float(weight))

    def _draw(self, count: int, rays: int) -> None:
        """Draw source quads and surface errors at the GL operation that failed."""
        self._gpu.glDrawArraysInstanced(0x0004, 0, 6, count * rays)
        error: int = self._gpu.glGetError()
        if error:
            raise RuntimeError(f"GPU drawing error: 0x{error:04x}")

    def _read_target(self, region: Bounds, sampling: int, sky_mask: SkyMask | None) -> Pixels:
        """Read an immutable top-down linear buffer and apply foreground protection."""
        height, width, channels = self.crop.pixels.shape
        output: FloatArray = np.empty((height, width, 4), np.float32)
        read_pixels: ReadPixels = cast(ReadPixels, self._gpu.glReadPixels)
        read_pixels(0, 0, width, height, 0x1908, 0x1406, VoidPtr(output.ctypes.data))
        error: int = self._gpu.glGetError()
        if error:
            raise RuntimeError(f"GPU readback error: 0x{error:04x}")
        pixels: FloatArray = np.ascontiguousarray(output[::-1, :, :channels])
        if sky_mask is not None:
            pixels *= sky_mask.region(region, sampling)[..., None]
        pixels.flags.writeable = False
        return pixels

    def _effect_group(
        self,
        kind: EffectKind,
        parameters: EffectParameters,
        region: Bounds,
        sampling: int,
        diagonal: int,
        sky_mask: SkyMask | None,
    ) -> Pixels | None:
        """Reuse or draw one effect layer, independently of source correction."""
        key: GroupKey = (
            replace(
                parameters,
                diffusion=0,
                wide_halo_share=30,
                soft_filter=parameters.soft_filter if kind == "soft" else 0,
            ),
            region,
            sampling,
            diagonal,
            self.crop.pixels.shape[2],
            sky_mask,
        )
        cached: tuple[GroupKey, Pixels] | None = self.group_cache.get(kind)
        if cached is not None and cached[0] == key:
            return cached[1]
        threshold: float = (1 - parameters.quantity / 100) ** 2 * self.maximum
        count: int = self._effect_buffer(kind, parameters.quantity, threshold)
        if not count:
            return None
        rays: int = (
            parameters.points
            if kind == "primary"
            else SECONDARY_RAY_COUNT
            if kind == "secondary"
            else 1
        )
        self._attributes(self.buffers[kind], rays)
        self._effect_uniforms(kind, parameters, diagonal, threshold, rays)
        self._gpu.glClear(0x4000)
        self._draw(count, rays)
        group: FloatArray = self._read_target(region, sampling, sky_mask)
        self.group_cache[kind] = key, group
        return group

    def _bind_source_texture(self) -> None:
        """Upload original sampled pixels only when the viewport changes."""
        if self.texture_key != self.crop_key:
            height, width, channels = self.crop.pixels.shape
            if self.source_texture is not None:
                self.source_texture.destroy()
            texture: QOpenGLTexture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            texture.setSize(width, height)
            texture.setMipLevels(1)
            texture.setMinMagFilters(QOpenGLTexture.Filter.Nearest, QOpenGLTexture.Filter.Nearest)
            texture.setFormat(QOpenGLTexture.TextureFormat.RGB32F)
            texture.allocateStorage(
                QOpenGLTexture.PixelFormat.RGB, QOpenGLTexture.PixelType.Float32
            )
            pixels: FloatArray = (
                self.crop.pixels if channels == 3 else np.repeat(self.crop.pixels, 3, axis=2)
            )
            pixels = np.ascontiguousarray(pixels)
            upload_pixels: UploadPixels = cast(UploadPixels, texture.setData)
            upload_pixels(
                QOpenGLTexture.PixelFormat.RGB,
                QOpenGLTexture.PixelType.Float32,
                VoidPtr(pixels.ctypes.data),
            )
            self.source_texture, self.texture_key = texture, self.crop_key
        assert self.source_texture is not None
        self.source_texture.bind(0)

    def _correction_buffer(self, mode: int, parameters: EffectParameters) -> str:
        """Select measured small/large sources the Soft Flare Quantity keeps, in Soft Flare color."""
        name: str = "reduction" if mode == 4 else "enlargement"
        key: tuple[float, ...] = (
            id(self.catalog),
            parameters.quantity,
            parameters.hue,
            parameters.saturation,
        )
        if self.buffer_keys.get(name) != key:
            threshold: float = (1 - parameters.quantity / 100) ** 2 * self.maximum
            eligible: BoolArray = (
                (self.records[:, 6] > 0)
                & (self.records[:, 8] > 0)
                & (self.records[:, 5] > threshold)
            )
            eligible &= (
                self.records[:, 7] < 0.5
                if mode == 4
                else ((self.records[:, 7] > 0.5) & (self.records[:, 18:21].max(axis=1) > 0))
            )
            records: NDArray[np.float32] = self.records[eligible].copy()
            if mode == 5 and len(records):
                records[:, 18:21] = source_colors(
                    records[:, 18:21], parameters.hue, parameters.saturation
                )
            self._upload_buffer(name, key, records)
        return name

    def _source_filter(
        self,
        parameters: EffectParameters,
        region: Bounds,
        sampling: int,
        sky_mask: SkyMask | None,
        cancel: Event | None,
    ) -> tuple[Pixels | None, Pixels | None]:
        """Return bounded corrections for the source pixels before Screen composition."""
        if not parameters.enabled or not parameters.soft_filter or not self.catalog:
            return None, None
        key: SourceFilterKey = (
            (
                parameters.soft_filter,
                parameters.quantity,
                parameters.size,
                parameters.falloff,
                parameters.hue,
                parameters.saturation,
            ),
            self.crop_key,
            sky_mask,
        )
        if self.reduction_cache is not None and self.reduction_cache[0] == key:
            _, reduction, enlargement = self.reduction_cache
            return reduction, enlargement
        self._bind_source_texture()
        self._uniform("originalImage", 0)
        self._uniform("rayCount", 1)
        self._uniform("softFilter", float(parameters.soft_filter / 100))
        size_factor, shape = halo_shape(parameters.size, parameters.falloff)
        self._uniform("softSizeFactor", size_factor)
        self._uniform("softShape", shape)
        passes: list[Pixels] = []
        self._gpu.glBlendEquation(0x8008)
        try:
            for mode in (4, 5):
                check_cancel(cancel)
                self._uniform("kind", mode)
                name: str = self._correction_buffer(mode, parameters)
                self._attributes(self.buffers[name], 1)
                self._gpu.glClear(0x4000)
                self._draw(self.buffer_counts[name], 1)
                passes.append(self._read_target(region, sampling, sky_mask))
        finally:
            self._gpu.glBlendEquation(0x8006)
        reduction, enlargement = passes
        self.reduction_cache = key, reduction, enlargement
        return reduction, enlargement

    def _diffusion(
        self,
        frame: ImageFrame,
        parameters: EffectParameters,
        region: Bounds,
        sampling: int,
        sky_mask: SkyMask | None,
        cancel: Event | None,
    ) -> Pixels | None:
        """Reuse both native convolutions while the user adjusts strength or halo share."""
        if not parameters.enabled or not parameters.diffusion:
            self.diffusion_cache = None
            return None
        key: DiffusionKey = self.crop_key, parameters.size, sky_mask
        if self.diffusion_cache is None or self.diffusion_cache[0] != key:
            narrow, wide = preview_wings(frame, parameters.size, region, sampling, sky_mask, cancel)
            self.diffusion_cache = key, narrow, wide
        _, narrow, wide = self.diffusion_cache
        return mix_diffusion(narrow, wide, parameters)

    def __call__(
        self,
        frame: ImageFrame,
        stars: tuple[Star, ...],
        settings: EffectSettings,
        cancel: Event | None = None,
        *,
        full_resolution: bool = False,
        interactive: bool = False,
        region: Bounds | None = None,
        region_sampling: int = 1,
        max_edge: int = 1600,
        sky_mask: SkyMask | None = None,
        meteors: tuple[Meteor, ...] = (),
    ) -> Preview:
        """Render one view and release active GL bindings on success or failure."""
        check_cancel(cancel)
        region, sampling, is_region = _view_region(
            frame, region, region_sampling, full_resolution, max_edge
        )
        self._set_crop(frame, region, sampling)
        self._set_catalog(stars, sky_mask)
        self._initialize()
        context: QOpenGLContext | None = self.context
        assert context is not None
        try:
            self._bind_target()
            diagonal: int = image_diagonal(frame.width, frame.height)
            self._view_uniforms(region, sampling, diagonal)
            groups: dict[EffectKind, Pixels] = {}
            for kind in KINDS:
                check_cancel(cancel)
                parameters: EffectParameters = getattr(settings, kind)
                if parameters.enabled and parameters.intensity and parameters.quantity and stars:
                    group: FloatArray | None = self._effect_group(
                        kind, parameters, region, sampling, diagonal, sky_mask
                    )
                    if group is not None:
                        groups[kind] = group
            glow: Pixels | None = meteor_layer(
                self.crop.pixels.shape,
                meteors,
                settings.meteor,
                frame.pixels,
                (region[0], region[1]),
                sampling,
            )
            if glow is not None:
                if sky_mask is not None:
                    glow *= sky_mask.region(region, sampling)[..., None]
                groups["meteor"] = glow
            effects: FloatArray = np.zeros_like(self.crop.pixels)
            for group in groups.values():
                effects += (1 - effects) * group
            reduction, enlargement = self._source_filter(
                settings.soft, region, sampling, sky_mask, cancel
            )
            check_cancel(cancel)
            return Preview(
                self.crop,
                effects,
                sampling,
                origin=(region[0], region[1]),
                is_region=is_region,
                groups=groups,
                reduction=reduction,
                enlargement=enlargement,
                diffusion=self._diffusion(frame, settings.soft, region, sampling, sky_mask, cancel),
            )
        finally:
            if self.target is not None:
                self.target.release()
            self._shader.release()
            context.doneCurrent()

    def close(self) -> None:
        """Release GL objects on their worker thread; repeated close calls are safe."""
        if self.context is None:
            return
        # Without a current context GL objects die with the context; CPU-side state must still go.
        current: bool = self.context.makeCurrent(self.surface)
        if current:
            for texture in (self.source_texture, self.placeholder_texture):
                if texture is not None:
                    texture.destroy()
            for buffer in self.buffers.values():
                buffer.destroy()
            if self.vao:
                self._gpu.glDeleteVertexArrays(1, [self.vao])
        self.target = self.source_texture = self.placeholder_texture = None
        self.buffers.clear()
        self.buffer_keys.clear()
        self.group_cache.clear()
        self.reduction_cache = None
        self.diffusion_cache = None
        self.catalog = self.catalog_mask = self.texture_key = None
        self.program = self.gl = None
        self.vao = 0
        if current:
            self.context.doneCurrent()
        self.context = None
