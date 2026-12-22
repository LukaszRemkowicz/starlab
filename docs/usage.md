# Usage

## Open and analyze

Use the folder button or pass a TIFF filename to `uv run star-effects-lab`. The file dialog remembers its last directory through Qt settings. A filename on the command line intentionally starts import automatically.

Import validates layout and color encoding before creating an immutable linear-RGB working image. A packaged ONNX model separates sky from foreground. Source detection then examines the full image using a global catalogue; selecting a preview region does not restrict detection to that region.

The mask button displays sky, foreground and uncertain regions. Mask visibility is independent of detection and rendering protection. Automatic detection can be adjusted in General. Reanalysis replaces manual catalogue edits and requires acknowledgement when edits would be lost.

## Effects

For a photographic soft-focus effect, open **Soft Flare** and increase **Optical diffusion**. It spreads light in the recorded color across nearby sky pixels, even with an empty star catalogue. Start with **Size** at 12 and **Optical diffusion** at 50. Set **Intensity** and **Soft filter** to 0 to isolate this source correction. Inspect **Compare** at 100% and export **Result** to include it.

In **Advanced**, lower **Wide halo share** for a glow close to the star or raise it to spread more light into the outer halo. The default of 30% sends the remaining 70% into the narrow halo. **Optical diffusion** sets the total amount of scattered light.

Primary and Secondary have separate controls under Spikes. Primary exposes the point count in addition to quantity, intensity, length, angle, sharpness, spread, saturation, hue and rainbow controls. Secondary uses a fixed angular pattern with its own quantity, intensity, geometry and color controls. Soft Flare and Ring Flare have independent radial-size, brightness, color and edge controls.

Quantity controls an effect's source-brightness cutoff; it is not a detection-count limit. Increasing it can admit fainter measured sources. Intensity changes emitted effect light. Saturation 0 leaves the measured source color unchanged before compositing; positive values increase effect saturation and negative values (down to -100) reduce it. Star light brighter than the display range is limited channel by channel, so an overbright core keeps a tint of the star's color.

Soft filter is separate from halo selection. It reduces small source wings and expands larger source profiles on the original image before any effect layers are composited. Soft Flare Quantity selects which sources it changes (the glow's brightness threshold; Quantity 0 selects none), Size and Edge falloff set the width and edge shape of the enlarged halo, and Saturation and Hue tint it. Intensity does not change this prefilter, so it stays active at `Intensity = 0` while Soft Flare is enabled. The counter beside Enable soft flare reports halo selection, not the number of source corrections. The slider additionally fades Soft Flare halos on small measured sources and strengthens them on large sources, so the halo does not undo the small-star reduction. Unmeasured sources keep their ordinary halo. At 0 both the source correction and this halo bias are neutral.

## Meteors

Meteor trails are found automatically while the photo is analyzed, and each one is brightened from its own photographed light. If a trail was missed, select the Meteor tool and drag along it; to remove a wrong one, click it with the Meteor tool. Undo works too. Once you add or remove a trail, your trails are kept when detection runs again. Without a sky mask, straight edges of the landscape may be picked up. Wide but faint lines, such as the edge of a nebula, are not taken for trails: a meteor is only wider than a star where it is bright enough to bloat. The Meteors tab has Intensity, Size, Flares, Soft, Color saturation and Color hue. Nothing is drawn: the trail's own light above the sky beside it is multiplied, so its texture, breaks and colors stay. The whole trail brightens a little; its flares, at the trail's brightest places where a breaking meteoroid flashed, brighten much more and swell with sharp edges; overbright light saturates towards the trail's own color instead of burning to white, and the trail's fine texture stays. Flares sets how many each trail gets (0 none, 1 only the brightest place, more for the next brightest ones); Intensity sets how strong they are (above 60 only the flares grow); Size how long and thick they are; Soft melts the trail's own edges and adds a glow (0 keeps everything sharp): a faint one along the whole trail, strongest at its brightest place, and a stronger one at each flare; with Flares at 0 only the faint one is left. The glow lies flattened along the trail in the trail's own color there, fades smoothly away from it and is slowly wider or narrower on each side, like a real afterglow; Size makes it wider. Stars crossing a trail are left out of the swelling. Color saturation and Color hue shift the trail's measured color. Trails survive Detect stars, and the foreground mask hides the glow. Trails belong to the open image and are not saved in presets; the Photoshop "Last Filter" finds them again.

## Preview and manual edits

Use Pan image, Edit star, Add star and Hide / show star to inspect or adjust the source catalogue. Undo/Redo tracks catalogue and parameter changes. Moving a measured source discards measurements from its previous position.

Original shows source pixels, Result includes source corrections and effect layers, Effects only shows added layers, and Compare splits the image. Hold for Before temporarily restores the original view. 100% reads actual pixels of the visible source region. Fit trades detailed sampling for a bounded preview; it is unsuitable for judging individual-pixel sharpness.

## Save

Presets are JSON settings files. Export writes a new 16-bit TIFF, either the complete Result or added Effects only on black. Source corrections cannot be represented by the added-light layer alone. The input image is never overwritten. Colors stay in the photo's own profile (Adobe RGB, ProPhoto, Display P3 and similar matrix/curve profiles are kept, not converted to sRGB), and the export embeds that profile; photos without a profile export as sRGB. Files saved without a profile are read as sRGB unless you pick another space in the Untagged box next to the image size (the choice is remembered and reopens the image). Arbitrary original metadata is not retained.

## Application identity

The running application uses the supplied artwork for its Qt application and window
icons. Windows also receives a stable taskbar application identity. The inspector
header shows a small icon beside the installed package version, generated from
`project.version` in `pyproject.toml`; it is not duplicated in the GUI source.
PNG and multi-resolution ICO artwork are packaged with the application. macOS Dock
integration uses Qt's application icon API and still requires testing on a Mac.
A future standalone installer or app bundle will also need native launcher metadata;
the current `uv` console launcher is not a standalone installer.

## Unexpected exits

A normal application launch writes `startup.log` beneath Qt's local application
data directory, in its `logs` subdirectory. On Windows this is usually
`%LOCALAPPDATA%\Star Effects Lab\Star Effects Lab\logs\startup.log`.
It records startup, worker stages, Python exceptions, and normal Qt shutdown.
The startup log rotates at 2 MiB and retains two backups. Native fault traces
are written separately to `native-crash.log`, whose open descriptor remains valid
when the startup log rotates. Tracing is enabled for the session unless another
fault handler is already active. Logs are required: if the log folder or a log file cannot be created, the app shows the reason and does not start. Logs contain
local diagnostic text, not image pixels, and are not uploaded.

In the Photoshop filter, an RGB document's embedded ICC profile is used: the layer is edited in that profile's own colors and returned in them. Documents without a profile, with an unsupported (LUT-based) profile, or in Grayscale are treated as sRGB, and the note says so.
