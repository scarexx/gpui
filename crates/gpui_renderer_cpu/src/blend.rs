//! Blending with 16 bits per channel, so that a blend only rounds its result.
//!
//! The loops handle four or sixteen pixels at a time and widen bytes the way they do because
//! compilers turn that into good SIMD code for baseline x86-64 and aarch64.

use gpui::{Hsla, Rgba};

/// Blue, green, red and alpha between 0 and 1. The color isn't multiplied by alpha.
pub(crate) type Color = [f32; 4];

/// The same channels with 16 bits each.
pub(crate) type Channels = [u16; 4];

/// The weight of a color that hides what is under it.
///
/// A byte is widened by repeating it. The upper half of its product with a weight is then the
/// weighted channel with 8 bits after the point: `0xffff * FULL >> 16 == 255 << 8`.
pub(crate) const FULL: u16 = 0xff01;

/// Rounds a channel with 8 bits after the point, and adds what two products lose on average.
pub(crate) const ROUND: u16 = 0x80 + 1;

/// How many pixels a [`Pattern`] repeats.
const PATTERN: usize = 16;

pub(crate) fn color(color: Hsla) -> Color {
    let Rgba { r, g, b, a } = color.into();
    [b, g, r, a].map(|channel| channel.clamp(0.0, 1.0))
}

/// The pixel of a color, regardless of its alpha.
pub(crate) fn opaque_pixel([b, g, r, _]: Color) -> u32 {
    let [b, g, r] = [b, g, r].map(|channel| round(channel * 255.0));
    0xff00_0000 | r << 16 | g << 8 | b
}

/// The channels to blend by weight. The weight already includes the color's alpha.
pub(crate) fn channels([b, g, r, _]: Color) -> Channels {
    [b, g, r, 1.0].map(|channel| round(channel * 65535.0) as u16)
}

#[inline(always)]
pub(crate) fn weight(alpha: f32) -> u16 {
    round(alpha * f32::from(FULL)) as u16
}

/// Rounds a number between 0 and 2^23. Adding 2^23 rounds it and leaves the result in the lowest
/// bits, which compilers do for four numbers at once. A cast also has to check for numbers that
/// are too large.
#[inline(always)]
pub(crate) fn round(number: f32) -> u32 {
    const OFFSET: u32 = 1 << 23;
    (number + OFFSET as f32).to_bits() % OFFSET
}

#[inline(always)]
pub(crate) fn upper_half(a: u16, b: u16) -> u16 {
    ((u32::from(a) * u32::from(b)) >> 16) as u16
}

/// Repeats a byte. Multiplying it by 257 does the same, but LLVM would merge that with the
/// multiplication that follows, which then takes 32 bits per channel.
#[inline(always)]
pub(crate) fn widen(byte: u8) -> u16 {
    u16::from_le_bytes([byte, byte])
}

/// Adds up two weighted channels. The light of a premultiplied picture can go above its alpha,
/// so the sum stops at white.
#[inline(always)]
pub(crate) fn add(one: u16, other: u16) -> u8 {
    (one.saturating_add(other).saturating_add(ROUND) >> 8) as u8
}

/// Blends a color over a byte.
#[inline(always)]
pub(crate) fn mix(color: u16, weight: u16, byte: u8) -> u8 {
    add(
        upper_half(color, weight),
        upper_half(widen(byte), FULL - weight),
    )
}

/// A pixel that is ready to be blended over others.
#[derive(Clone, Copy, Default)]
pub(crate) struct Layer {
    /// The channels multiplied by alpha, with 8 bits after the point and rounded.
    source: Channels,
    /// The weight of what is under the layer.
    keep: u16,
}

impl Layer {
    pub(crate) fn new([b, g, r, a]: Color) -> Self {
        Self {
            source: [b * a, g * a, r * a, a].map(|channel| (channel * 65280.0 + 1.0) as u16 + 0x80),
            keep: FULL - weight(a),
        }
    }

    /// A layer that looks the same as with [`blend_mask`].
    pub(crate) fn weighted(channels: Channels, weight: u16) -> Self {
        Self {
            source: channels.map(|channel| upper_half(channel, weight) + ROUND),
            keep: FULL - weight,
        }
    }

    #[inline(always)]
    pub(crate) fn parts(self) -> (Channels, Channels) {
        (self.source, [self.keep; 4])
    }
}

/// Layers that repeat along a row.
pub(crate) struct Pattern {
    source: [Channels; PATTERN],
    keep: [Channels; PATTERN],
}

impl Pattern {
    /// Repeats `layers`, starting with the one at `first`.
    pub(crate) fn new<const N: usize>(layers: [Layer; N], first: usize) -> Self {
        const { assert!(PATTERN.is_multiple_of(N)) }
        let layer = |index: usize| layers[(first + index) % N];
        Self {
            source: std::array::from_fn(|index| layer(index).source),
            keep: std::array::from_fn(|index| [layer(index).keep; 4]),
        }
    }

    pub(crate) fn blend(&self, row: &mut [u32]) {
        let (blocks, rest) = row.as_chunks_mut();
        for pixels in blocks {
            blend_layers(pixels, &self.source, &self.keep);
        }
        blend_row(rest, &self.source, &self.keep);
    }
}

/// One color for many pixels.
pub(crate) enum Wash {
    Nothing,
    Opaque(u32),
    Translucent(Pattern),
}

impl Wash {
    pub(crate) fn new(color: Color) -> Self {
        let [.., alpha] = color;
        if alpha <= 0.0 {
            Self::Nothing
        } else if alpha >= 1.0 {
            Self::Opaque(opaque_pixel(color))
        } else {
            Self::Translucent(Pattern::new([Layer::new(color)], 0))
        }
    }

    pub(crate) fn blend(&self, row: &mut [u32]) {
        match self {
            Self::Nothing => {}
            Self::Opaque(pixel) => fill(row, *pixel),
            Self::Translucent(pattern) => pattern.blend(row),
        }
    }
}

/// Repeats four pixels along a row, starting with the one at `first`.
pub(crate) fn repeat(row: &mut [u32], pixels: [u32; 4], first: usize) {
    let pixels: [u32; 4] = std::array::from_fn(|index| pixels[(first + index) % 4]);
    let (blocks, rest) = row.as_chunks_mut::<32>();
    for block in blocks {
        for four in block.as_chunks_mut().0 {
            *four = pixels;
        }
    }
    for (pixel, repeated) in rest.iter_mut().zip(pixels.iter().cycle()) {
        *pixel = *repeated;
    }
}

/// Like [`slice::fill`], which LLVM only does for eight pixels at a time.
pub(crate) fn fill(row: &mut [u32], pixel: u32) {
    let (blocks, rest) = row.as_chunks_mut::<32>();
    for block in blocks {
        *block = [pixel; 32];
    }
    rest.fill(pixel);
}

/// Layers that differ from pixel to pixel.
#[derive(Default)]
pub(crate) struct Layers {
    source: Vec<Channels>,
    keep: Vec<Channels>,
}

impl Layers {
    pub(crate) fn push(&mut self, layer: Layer) {
        self.source.push(layer.source);
        self.keep.push([layer.keep; 4]);
    }

    /// Replaces the layers by `color`, each as strong as `strengths` say, where `u16::MAX` is the
    /// full color. They look the same as with [`blend_mask`].
    pub(crate) fn replace(&mut self, color: Color, strengths: &[u16]) {
        let (channels, alpha) = (channels(color), weight(color[3]));
        self.source.clear();
        self.keep.clear();
        for strength in strengths {
            self.push(Layer::weighted(channels, upper_half(*strength, alpha)));
        }
    }

    /// Blends the layers from the one at `first` on over a row.
    pub(crate) fn blend(&self, row: &mut [u32], first: usize) {
        blend_row(row, &self.source[first..], &self.keep[first..]);
    }
}

pub(crate) fn blend_row(row: &mut [u32], source: &[Channels], keep: &[Channels]) {
    let (source, keep) = (&source[..row.len()], &keep[..row.len()]);
    let (blocks, rest) = row.as_chunks_mut::<4>();
    let (sources, rest_source) = source.as_chunks();
    let (keeps, rest_keep) = keep.as_chunks();
    for ((pixels, source), keep) in blocks.iter_mut().zip(sources).zip(keeps) {
        blend_layers(pixels, source, keep);
    }
    for ((pixel, source), keep) in rest.iter_mut().zip(rest_source).zip(rest_keep) {
        blend_layers(std::array::from_mut(pixel), &[*source], &[*keep]);
    }
}

#[inline(always)]
fn blend_layers<const N: usize>(
    pixels: &mut [u32; N],
    source: &[Channels; N],
    keep: &[Channels; N],
) {
    let mut bytes = pixels.map(u32::to_le_bytes);
    for ((byte, source), keep) in bytes
        .as_flattened_mut()
        .iter_mut()
        .zip(source.as_flattened())
        .zip(keep.as_flattened())
    {
        *byte = ((source + upper_half(widen(*byte), *keep)) >> 8) as u8;
    }
    *pixels = bytes.map(u32::from_le_bytes);
}

/// Blends four colors over four pixels, each as strongly as its weight says.
///
/// This isn't inlined on ARM because LLVM only turns it into good SIMD code while it doesn't know
/// where the arguments come from. On x86-64, the call costs more than that.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(crate) fn blend_weighted(
    pixels: &mut [u32; 4],
    colors: &[Channels; 4],
    weights: &[Channels; 4],
) {
    blend_looked_up(pixels, colors, weights);
}

/// Does the same as [`blend_weighted`] with weights that come from a table, all four of a pixel at
/// once. LLVM loads them as they are, so the code is good on every processor without a call.
#[inline(always)]
pub(crate) fn blend_looked_up(
    pixels: &mut [u32; 4],
    colors: &[Channels; 4],
    weights: &[Channels; 4],
) {
    let mut bytes = pixels.map(u32::to_le_bytes);
    for ((byte, color), weight) in bytes
        .as_flattened_mut()
        .iter_mut()
        .zip(colors.as_flattened())
        .zip(weights.as_flattened())
    {
        *byte = mix(*color, *weight, *byte);
    }
    *pixels = bytes.map(u32::from_le_bytes);
}

/// Blends four colors over the part of four pixels that a shape covers.
///
/// Not inlined for the same reason as [`blend_weighted`].
#[inline(never)]
pub(crate) fn blend_covered(
    pixels: &mut [u32; 4],
    colors: &[Channels; 4],
    alpha: &[f32; 4],
    coverage: &[f32; 4],
) {
    let weights: [u16; 4] = std::array::from_fn(|index| weight(coverage[index] * alpha[index]));
    let weights: [u16; 16] = std::array::from_fn(|channel| weights[channel / 4]);
    let mut bytes = pixels.map(u32::to_le_bytes);
    for ((byte, color), weight) in bytes
        .as_flattened_mut()
        .iter_mut()
        .zip(colors.as_flattened())
        .zip(weights)
    {
        *byte = mix(*color, weight, *byte);
    }
    *pixels = bytes.map(u32::from_le_bytes);
}

/// The same weight for every channel.
#[inline(always)]
pub(crate) fn each_channel(weights: [u16; 4]) -> [Channels; 4] {
    weights.map(|weight| [weight; 4])
}

/// Blends two colors over each of four pixels. They are next to each other and not one over the
/// other, so their weights add up to at most [`FULL`].
#[inline(always)]
pub(crate) fn blend_neighbors(
    pixels: &mut [u32; 4],
    colors: [&[Channels; 4]; 2],
    weights: [[u16; 4]; 2],
) {
    let weights = weights.map(each_channel);
    blend_neighbor_channels(pixels, colors[0], &weights[0], colors[1], &weights[1]);
}

/// Not inlined for the same reason as [`blend_weighted`].
#[inline(never)]
fn blend_neighbor_channels(
    pixels: &mut [u32; 4],
    first_colors: &[Channels; 4],
    first_weights: &[Channels; 4],
    second_colors: &[Channels; 4],
    second_weights: &[Channels; 4],
) {
    let mut bytes = pixels.map(u32::to_le_bytes);
    for ((((byte, first_color), first_weight), second_color), second_weight) in bytes
        .as_flattened_mut()
        .iter_mut()
        .zip(first_colors.as_flattened())
        .zip(first_weights.as_flattened())
        .zip(second_colors.as_flattened())
        .zip(second_weights.as_flattened())
    {
        // Both weights can be rounded up.
        let keep = FULL.saturating_sub(first_weight + second_weight);
        let sum = upper_half(*first_color, *first_weight)
            + upper_half(*second_color, *second_weight)
            + upper_half(widen(*byte), keep);
        *byte = ((sum + ROUND) >> 8) as u8;
    }
    *pixels = bytes.map(u32::from_le_bytes);
}

/// Calls `draw` with the four pixels from the one at `first` on. At the end of `pixels` there
/// can be fewer, which are drawn in a copy.
#[inline(always)]
pub(crate) fn with_four(pixels: &mut [u32], first: usize, draw: impl FnOnce(&mut [u32; 4])) {
    let pixels = &mut pixels[first..];
    let mut copy = [0; 4];
    let missing = pixels.len() < copy.len();
    let four = match pixels.first_chunk_mut() {
        Some(four) => four,
        None => {
            copy[..pixels.len()].copy_from_slice(pixels);
            &mut copy
        }
    };
    draw(four);
    if missing {
        pixels.copy_from_slice(&copy[..pixels.len()]);
    }
}

/// Blends one color over a row. `weight` turns the strength of each pixel into its weight.
/// `pixels` can go on after them.
#[inline(always)]
pub(crate) fn blend_mask(
    pixels: &mut [u32],
    channels: Channels,
    strengths: &[u16],
    weight: impl Fn(u16) -> u16 + Copy,
) {
    let (blocks, rest) = strengths.as_chunks();
    if !blocks.is_empty() {
        blend_strength_blocks(pixels.as_chunks_mut().0, channels, blocks, weight);
    }
    if !rest.is_empty() {
        let tail = four_or_fewer(rest);
        if tail != [0; 4] {
            with_four(pixels, strengths.len() - rest.len(), |pixels| {
                blend_strength_blocks(std::array::from_mut(pixels), channels, &[tail], weight);
            });
        }
    }
}

/// Not inlined on ARM for the same reason as [`blend_weighted`].
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
fn blend_strength_blocks(
    pixels: &mut [[u32; 4]],
    channels: Channels,
    blocks: &[[u16; 4]],
    weight: impl Fn(u16) -> u16,
) {
    let colors = [channels; 4];
    for (pixels, strengths) in pixels.iter_mut().zip(blocks) {
        if *strengths == [0; 4] {
            continue;
        }
        let weights = each_channel(strengths.map(&weight));
        let mut bytes = pixels.map(u32::to_le_bytes);
        for ((byte, color), weight) in bytes
            .as_flattened_mut()
            .iter_mut()
            .zip(colors.as_flattened())
            .zip(weights.as_flattened())
        {
            *byte = mix(*color, *weight, *byte);
        }
        *pixels = bytes.map(u32::from_le_bytes);
    }
}

/// Copies up to four values and fills up with zeros.
#[inline(always)]
pub(crate) fn four_or_fewer<T: Copy + Default>(values: &[T]) -> [T; 4] {
    match *values {
        [a, b, c, d, ..] => [a, b, c, d],
        [a, b, c] => [a, b, c, T::default()],
        [a, b] => [a, b, T::default(), T::default()],
        [a] => [a, T::default(), T::default(), T::default()],
        [] => [T::default(); 4],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What blending would give with unlimited precision, for one channel.
    fn exact(source: f32, alpha: f32, below: u8) -> f64 {
        let (source, alpha) = (f64::from(source), f64::from(alpha));
        source * alpha * 255.0 + f64::from(below) * (1.0 - alpha)
    }

    /// Every value a channel can have, in pixels whose other channels differ.
    fn pixels() -> [u32; 256] {
        std::array::from_fn(|index| {
            let byte = index as u8;
            u32::from_le_bytes([byte, byte.wrapping_mul(7), !byte, byte.wrapping_add(90)])
        })
    }

    #[track_caller]
    fn assert_blended(before: &[u32], after: &[u32], color: Color, alpha: f32) {
        let [b, g, r, _] = color;
        for (before, after) in before.iter().zip(after) {
            let channels = before.to_le_bytes().into_iter().zip(after.to_le_bytes());
            for ((before, after), source) in channels.zip([b, g, r, 1.0]) {
                let exact = exact(source, alpha, before);
                assert!(
                    (f64::from(after) - exact).abs() <= 0.51,
                    "{source} with alpha {alpha} over {before} gave {after}, not {exact}"
                );
            }
        }
    }

    #[test]
    fn blends_round_to_the_nearest_value() {
        let before = pixels();
        for step in 0..=1000 {
            let alpha = step as f32 / 1000.0;
            let color = [0.0, 1.0, 0.7371, alpha];

            let mut after = before;
            Wash::new(color).blend(&mut after);
            assert_blended(&before, &after, color, alpha);

            let mut after = before;
            blend_mask(
                &mut after,
                channels(color),
                &[weight(alpha); 256],
                |weight| weight,
            );
            assert_blended(&before, &after, color, alpha);

            let mut after = before;
            let mut layers = Layers::default();
            (0..before.len()).for_each(|_| layers.push(Layer::new(color)));
            layers.blend(&mut after, 0);
            assert_blended(&before, &after, color, alpha);

            let mut after = before;
            let colors = [channels(color); 4];
            let weights = [weight(alpha * 0.25), weight(alpha * 0.75)];
            for pixels in after.as_chunks_mut().0 {
                blend_neighbors(pixels, [&colors; 2], weights.map(|weight| [weight; 4]));
            }
            assert_blended(&before, &after, color, alpha);
        }
    }

    #[test]
    fn rows_of_any_length_are_blended_completely() {
        let color = [0.2, 0.4, 0.6, 0.5];
        for length in 0..40 {
            let before = &pixels()[..length];
            let mut washed = before.to_vec();
            Wash::new(color).blend(&mut washed);
            let mut masked = before.to_vec();
            blend_mask(
                &mut masked,
                channels(color),
                &vec![weight(0.5); length],
                |weight| weight,
            );
            assert_eq!(washed, masked);
            assert_blended(before, &washed, color, 0.5);
        }
    }

    #[test]
    fn layers_of_a_color_look_like_a_mask() {
        let before = pixels();
        let mut layers = Layers::default();
        for strength in (0..=u16::MAX).step_by(51) {
            // The last block is not always full.
            let length = before.len() - usize::from(strength) % 4;
            for color in [[0.0, 1.0, 0.7371, 1.0], [0.2, 0.4, 0.6, 0.35]] {
                let [mut masked, mut layered] = [before; 2];
                let alpha = weight(color[3]);
                blend_mask(
                    &mut masked[..length],
                    channels(color),
                    &[strength; 256][..length],
                    |strength| upper_half(strength, alpha),
                );
                layers.replace(color, &[strength; 256][..length]);
                layers.blend(&mut layered[..length], 0);
                assert!(
                    layered == masked,
                    "strength {strength} of {color:?} differs"
                );
            }
        }
    }

    #[test]
    fn a_mask_leaves_the_pixels_after_it_alone() {
        let before = pixels();
        let mut after = before;
        blend_mask(
            &mut after,
            channels([1.0; 4]),
            &[FULL, 0, FULL, 0, FULL],
            |weight| weight,
        );
        assert_eq!(
            after[..5],
            [u32::MAX, before[1], u32::MAX, before[3], u32::MAX]
        );
        assert_eq!(after[5..], before[5..]);
    }

    #[test]
    fn blend_mask_matches_reference_across_lengths_and_mixed_weights() {
        let before = pixels();
        let colors_list = [
            [0.0, 0.0, 0.0, 1.0],
            [0.13, 0.47, 0.89, 1.0],
            [0.25, 0.60, 0.95, 0.65],
            [1.0, 1.0, 1.0, 1.0],
        ];
        let pattern = [0u16, 1, 128, 32768, 65000, FULL, 0, FULL, 4096];
        for color in colors_list {
            let ch = channels(color);
            for len in 0..=25 {
                let weights: Vec<u16> = (0..len)
                    .map(|i| pattern[(i + len) % pattern.len()])
                    .collect();
                let mut got = before;
                blend_mask(&mut got, channels(color), &weights, |weight| weight);
                let mut expected = before;
                for (dest, &w) in expected[..len].iter_mut().zip(&weights) {
                    if w == 0 {
                        continue;
                    }
                    let mut bytes = dest.to_le_bytes();
                    for (byte, &c) in bytes.iter_mut().zip(&ch) {
                        *byte = mix(c, w, *byte);
                    }
                    *dest = u32::from_le_bytes(bytes);
                }
                assert_eq!(got, expected, "color={color:?} len={len}");
            }
        }
    }

    #[test]
    fn weighted_layers_match_mix_for_all_destination_bytes() {
        let edge_colors = [0u16, 1, 255, 256, 32767, 32768, 65279, 65280, 65534, 65535];
        let edge_weights = [0u16, 1, 2, 127, 128, 32767, 32768, 65279, 65280, FULL];
        let before = pixels();
        for &weight in &edge_weights {
            for &color in &edge_colors {
                let channels = [color, color.wrapping_mul(17), !color, u16::MAX];
                let layer = Layer::weighted(channels, weight);
                let (source, keep) = layer.parts();
                let mut got = before;
                blend_row(&mut got, &[source; 256], &[keep; 256]);
                let mut want = before;
                for pixel in &mut want {
                    let mut bytes = pixel.to_le_bytes();
                    for (byte, &channel) in bytes.iter_mut().zip(&channels) {
                        *byte = mix(channel, weight, *byte);
                    }
                    *pixel = u32::from_le_bytes(bytes);
                }
                assert_eq!(got, want, "color={color} weight={weight}");
            }
        }
    }
}
