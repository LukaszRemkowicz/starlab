# Image pipeline

## Input and color

Input validation rejects unsupported page count, channel layout, sample format, orientation and color profiles. Accepted image samples become immutable float32 linear working pixels. RGB images with an sRGB profile, or none, use the sRGB curve and primaries. RGB images with another matrix/TRC profile (for example Adobe RGB, Display P3 or ProPhoto) keep that profile's own primaries: each channel's tone curve is decoded and nothing is clipped; the frame carries the profile. An untagged RGB file is read as sRGB unless the Untagged choice names another space, which is then handled like an embedded profile. Profiles with lookup tables or unknown tags are rejected. For display, pixels are sRGB-encoded, tagged with the frame's primaries and converted by Qt to the display space (Display P3 on macOS, sRGB elsewhere). The sky mask model receives sRGB-encoded colors (a 3x3 matrix, relative colorimetric, no black point compensation, clipped), and export inverts the profile's tone curves and embeds the profile. Luminance weights in effects assume sRGB primaries. The original file and its numerical samples remain the source of truth.

The detector uses quantized analysis proxies. Global normalization prevents each tile from independently ranking or rescaling its sky region. Approximate seed selection accelerates candidate qualification; it is not an exhaustive evaluation of every source configuration. The optional multiscale detector estimates local background and tests compact structure at several scales.

## Mask and measurement

The sky model reads encoded source samples. Tiled inference and overlap combination produce sky, foreground and uncertain labels. Foreground is excluded before source normalization and detection and masked again during rendering.

Photometry estimates local background planes and signed aperture flux on original pixels. Nearest-source ownership partitions crowded apertures. Measured FWHM and flux define a fixed preference weight for Soft filter. The additional source-peak metadata combines measured peak luminance with integrated source RGB. It is independent of the effect-color normalization. Photometry feeds only the Soft filter: effects are weighted by the detector's own star colour and brightness (ring colour with green blended from all channels, disc brightness times radius squared), as in the original filter, so faint wide stars and coloured stars are not overweighted.

## Render order

1. Derive bounded reduction of small measured source wings and expansion of larger source profiles when Soft filter is enabled.
2. Apply the optional optical diffusion correction to the original linear pixels alongside the measured-source corrections. The combined base is bounded below by zero.
3. Combine enabled Primary, Secondary, Soft Flare and Ring Flare layers, and the light added to found or marked meteor trails (their own light above the sky beside them, sampled once per trail on a grid along and across its arc at full resolution, looked up per image pixel; flares at the brightest local peaks of the light across the trail are brightened most and widened about the trail's own centre, and averaged into each preview pixel), with Screen composition. The meteor light is computed on the CPU for both preview backends. Each star's light is first limited to the display range channel by channel, as in the original filter, on both CPU and GPU; meteor light is limited along a path to white (hue and luminance kept, saturation reduced).
4. Compose those layers over the corrected base and convert to display or export encoding.

The CPU and GPU may calculate independent layer buffers in a different scheduling order; the final composition always follows the order above. Soft Flare Quantity, Size, Edge falloff, Saturation and Hue shape the source prefilter; Intensity does not. Soft filter also biases the Soft Flare emission layer using the same fixed source-size preference: it suppresses small-source halos and strengthens large-source halos. Other emission groups remain unchanged. The catalogue is not detected again when a slider moves. Missing or uncertain measurements receive no source-profile correction.

The catalogue-based Soft filter preserves the central sample of a centered source model and tapers at its support boundary. Overlapping edits of the same kind use a per-channel maximum.

### Optical diffusion

Kenko's nightscape comparison shows how a light diffusion filter makes bright stars and their colors more conspicuous. Tiffen describes diffusion grades that retain apparent sharpness while spreading highlights. These are qualitative appearance references. [Kenko PRO1D PROSOFTON Clear](https://kenkoglobal.com/product/pro1d_prosofton_clear/) · [Tiffen diffusion guide](https://tiffen.com/pages/diffusion-guide)

We model a direct component plus scattered light in linear RGB. Measuring the spread of light from an isolated source is one way to characterize a real optical system. The following kernel widths and mixing weights are design choices for this application. Matching a particular filter and lens would require paired linear exposures with unsaturated stars. [Talvala et al., *Veiling Glare in High Dynamic Range Imaging*](https://graphics.stanford.edu/papers/glare_removal/)

The slider transfers up to 55% of each pixel's light to two normalized Gaussian kernels. Wide halo share sets the percentage of scattered light sent to the wider kernel. Its default of 30% leaves 70% in the narrower kernel. The wider kernel has four times the standard deviation. Size scales both widths. This linear mixture preserves a flat field and total per-channel light. Brighter stars produce brighter wings naturally. A clipped white source carries only the color recorded in the TIFF.

The sky mask allows light exchange only between eligible pixels. At a boundary, light that would scatter into a protected pixel stays at the source. Preview crops and export bands read neighboring native pixels out to the kernel radius before sampling the result. The CPU preview caches narrow and wide responses within a 64 MiB budget, so changing diffusion strength or wide halo share can reuse the same convolutions.

## Regions and cancellation

Preview coordinates map to original pixels through an explicit origin and integer sampling step. The catalogue remains global when rendering a crop. Original view bypasses source corrections and effects.

Workers check cancellation between bounded batches or image strips. They cannot interrupt an individual native-library call. Export composites, encodes and writes 256-row bands. Optical diffusion groups consecutive bands so they share the padded source rows needed by a wide halo. The retained correction is limited to 128 MiB or one writer band, whichever is larger. See [Memory and chunked processing](memory.md).
