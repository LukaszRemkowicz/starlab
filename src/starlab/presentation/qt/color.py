"""Display and "untagged file" color spaces, defined once for Qt code."""

from __future__ import annotations

import sys

from PySide6.QtCore import QByteArray
from PySide6.QtGui import QColorSpace

NamedSpace = QColorSpace.NamedColorSpace

# Pixmaps are converted to this space and the window surface is tagged with it.
DISPLAY_SPACE = NamedSpace.DisplayP3 if sys.platform == "darwin" else NamedSpace.SRgb

UNTAGGED_CHOICES: dict[str, tuple[str, NamedSpace | None]] = {
    "srgb": ("sRGB", None),
    "adobe-rgb": ("Adobe RGB", NamedSpace.AdobeRgb),
    "prophoto": ("ProPhoto RGB", NamedSpace.ProPhotoRgb),
    "display-p3": ("Display P3", NamedSpace.DisplayP3),
}


def untagged_profile(key: str) -> bytes:
    """ICC bytes of the space assumed for untagged files; b"" is sRGB (also for unknown keys)."""
    named: NamedSpace | None = UNTAGGED_CHOICES.get(key, ("", None))[1]
    return bytes(QColorSpace(named).iccProfile().data()) if named is not None else b""


def source_space(profile: bytes) -> QColorSpace:
    """Color space of sRGB-encoded display pixels whose working primaries are `profile`."""
    if not profile:
        return QColorSpace(NamedSpace.SRgb)
    space: QColorSpace = QColorSpace.fromIccProfile(QByteArray(profile))
    return space.withTransferFunction(QColorSpace.TransferFunction.SRgb)
