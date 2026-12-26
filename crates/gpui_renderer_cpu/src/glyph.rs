//! Glyphs and other sprites that only have a coverage and are drawn in one color.

use std::ops::Range;

use crate::DamageRegion;
#[cfg(test)]
use gpui::ContentMask;
use gpui::{
    Bounds, GlyphCorrection, Hsla, MonochromeSprite, ScaledPixels, SubpixelSprite,
    TransformationMatrix,
};

use crate::{
    Canvas,
    atlas::Tiles,
    blend::{self, Channels, Color},
    cache::Cache,
    renderer::covered,
    sample::{BLOCK, Columns, Position, Scaler, Texel, Tile},
};

/// Draws glyphs, and remembers how to correct them for the latest colors.
pub(crate) struct Glyphs {
    correction: GlyphCorrection,
    inks: Cache<Ink, 5, 128>,
    /// Memory for sprites that don't show their tile as it is.
    coverage: Vec<u8>,
    subpixel_coverage: Vec<u32>,
    /// Reusable horizontally-mixed rows for 2D shifted glyphs.
    row_scratch: [Vec<u8>; 2],
}

/// A text color with the weight that every coverage gives it, for each channel of a pixel.
struct Ink {
    channels: [Channels; 4],
    /// Precomputed pixel when monochrome `coverage == 255` has `weight == FULL`.
    opaque: Option<u32>,
    /// One table for all channels. Subpixel glyphs have three, one for each subpixel, whose weights
    /// are only in the channel of that subpixel, so that joining them gives the weights of a pixel.
    weights: Vec<[Channels; 256]>,
}

impl Default for Glyphs {
    fn default() -> Self {
        Self {
            correction: GlyphCorrection::from_env(),
            inks: Cache::default(),
            coverage: Vec::new(),
            subpixel_coverage: Vec::new(),
            row_scratch: [Vec::new(), Vec::new()],
        }
    }
}

impl Glyphs {
    #[inline(never)]
    pub(crate) fn draw_monochrome_batch(
        &mut self,
        sprites: &[MonochromeSprite],
        tiles: Tiles<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
        hidden: &[DamageRegion],
    ) {
        let mut last_color: Option<[u32; 4]> = None;
        let mut last_slot = 0;
        let stride = canvas.stride();
        let mut buffer = std::mem::take(&mut self.coverage);
        let mut scratch = std::mem::take(&mut self.row_scratch);
        for sprite in sprites {
            if sprite.color.a <= 0.0 {
                continue;
            }
            let transformed = transformed_bounds(&sprite.transformation, sprite.bounds);
            if !bounds_reaches(&transformed, region) {
                continue;
            }
            let area = covered(&transformed, &sprite.content_mask, region);
            if area.is_empty()
                || (!hidden.is_empty() && hidden.iter().any(|cover| cover.intersect(area) == area))
            {
                continue;
            }
            let Some(tile) = tiles.monochrome(&sprite.tile) else {
                continue;
            };
            if let Some(tile) = place_area_with_scratch(
                tile,
                &sprite.bounds,
                &transformed,
                &sprite.transformation,
                area,
                &mut buffer,
                Some(&mut scratch),
            ) {
                let color_bits = color_key(sprite.color);
                let slot = if last_color == Some(color_bits) {
                    last_slot
                } else {
                    let slot = ink_slot(&mut self.inks, sprite.color, false, &self.correction);
                    last_color = Some(color_bits);
                    last_slot = slot;
                    slot
                };
                let ink = self.inks.slot(slot);
                let pixels = canvas.pixels_from(area.left, area.top);
                with_whole_blocks(pixels, stride, &tile, |pixels, stride| {
                    ink.blend_monochrome(pixels, stride, tile);
                });
            }
        }
        self.coverage = buffer;
        self.row_scratch = scratch;
    }

    #[inline(never)]
    pub(crate) fn draw_subpixel_batch(
        &mut self,
        sprites: &[SubpixelSprite],
        is_bgr: bool,
        tiles: Tiles<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
        hidden: &[DamageRegion],
    ) {
        let mut last_color: Option<[u32; 4]> = None;
        let mut last_slot = 0;
        let stride = canvas.stride();
        let mut buffer = std::mem::take(&mut self.subpixel_coverage);
        for sprite in sprites {
            if sprite.color.a <= 0.0 {
                continue;
            }
            let transformed = transformed_bounds(&sprite.transformation, sprite.bounds);
            if !bounds_reaches(&transformed, region) {
                continue;
            }
            let area = covered(&transformed, &sprite.content_mask, region);
            if area.is_empty()
                || (!hidden.is_empty() && hidden.iter().any(|cover| cover.intersect(area) == area))
            {
                continue;
            }
            let Some(tile) = tiles.subpixel(&sprite.tile) else {
                continue;
            };
            if let Some(tile) = place_area(
                tile,
                &sprite.bounds,
                &transformed,
                &sprite.transformation,
                area,
                &mut buffer,
            ) {
                let color_bits = color_key(sprite.color);
                let slot = if last_color == Some(color_bits) {
                    last_slot
                } else {
                    let slot = ink_slot(&mut self.inks, sprite.color, true, &self.correction);
                    last_color = Some(color_bits);
                    last_slot = slot;
                    slot
                };
                let ink = self.inks.slot(slot);
                let pixels = canvas.pixels_from(area.left, area.top);
                with_whole_blocks(pixels, stride, &tile, |pixels, stride| {
                    ink.blend_subpixel(pixels, stride, tile, is_bgr);
                });
            }
        }
        self.subpixel_coverage = buffer;
    }
}

#[inline(always)]
fn color_key(color: Hsla) -> [u32; 4] {
    let Hsla { h, s, l, a } = color;
    [h, s, l, a].map(f32::to_bits)
}

fn ink_slot(
    inks: &mut Cache<Ink, 5, 128>,
    color: Hsla,
    is_subpixel: bool,
    correction: &GlyphCorrection,
) -> usize {
    let [h, s, l, a] = color_key(color);
    inks.get_slot([u32::from(is_subpixel), h, s, l, a], || {
        Ink::new(blend::color(color), is_subpixel, correction)
    })
}

impl Ink {
    /// Follows `apply_contrast_and_gamma_correction` in the shaders of `gpui_renderer_wgpu`.
    fn new(color: Color, is_subpixel: bool, correction: &GlyphCorrection) -> Self {
        let [b, g, r, alpha] = color;
        let brightness = 0.30 * r + 0.59 * g + 0.11 * b;
        let contrast = if is_subpixel {
            correction.subpixel_enhanced_contrast
        } else {
            correction.grayscale_enhanced_contrast
        } * (4.0 * (0.75 - brightness)).clamp(0.0, 1.0);
        let weights = |brightness: f32, channels: Range<usize>| {
            let [x, y, z, w] = correction.gamma_ratios;
            std::array::from_fn(|coverage| {
                let coverage = coverage as f32 / 255.0;
                let contrasted = coverage * (contrast + 1.0) / (coverage * contrast + 1.0);
                let gamma = (x * brightness + y) * contrasted + (z * brightness + w);
                let corrected = contrasted + contrasted * (1.0 - contrasted) * gamma;
                let mut weights = [0; 4];
                weights[channels.clone()].fill(blend::weight(corrected.clamp(0.0, 1.0) * alpha));
                weights
            })
        };
        let channels = blend::channels(color);
        let weights = if is_subpixel {
            // The window stays as transparent as it is.
            vec![weights(b, 0..1), weights(g, 1..2), weights(r, 2..3)]
        } else {
            vec![weights(brightness, 0..4)]
        };
        let opaque = (!is_subpixel && weights[0][255][0] == blend::FULL).then(|| {
            u32::from_le_bytes(channels.map(|channel| blend::mix(channel, blend::FULL, 0)))
        });
        Self {
            channels: [channels; 4],
            opaque,
            weights,
        }
    }

    #[inline(never)]
    fn blend_monochrome(&self, pixels: &mut [u32], stride: usize, tile: Tile<'_, u8>) {
        let [weights] = self.weights.as_slice() else {
            return;
        };
        let opaque = self.opaque;
        for_each_block(pixels, stride, tile, |pixels, coverage| {
            if *coverage == [0; BLOCK] {
                return;
            }
            if let Some(opaque) = opaque
                && *coverage == [u8::MAX; BLOCK]
            {
                *pixels = [opaque; BLOCK];
                return;
            }
            let weights = coverage.map(|coverage| weights[usize::from(coverage)]);
            blend::blend_looked_up(pixels, &self.channels, &weights);
        });
    }

    #[inline(never)]
    fn blend_subpixel(&self, pixels: &mut [u32], stride: usize, tile: Tile<'_, u32>, is_bgr: bool) {
        let [blue, green, red] = self.weights.as_slice() else {
            return;
        };
        let [first, last] = if is_bgr { [red, blue] } else { [blue, red] };
        for_each_block(pixels, stride, tile, |pixels, coverage| {
            let [a, b, c, d] = *coverage;
            if (a | b | c | d) & 0x00ff_ffff == 0 {
                return;
            }
            // Joined as a whole, the weights of a pixel take three loads instead of three loads
            // and three moves into their places.
            let weights = coverage.map(|coverage| {
                let [one, two, three, _] = coverage.to_le_bytes().map(usize::from);
                let [one, two, three] = [first[one], green[two], last[three]];
                std::array::from_fn(|channel| one[channel] | two[channel] | three[channel])
            });
            blend::blend_looked_up(pixels, &self.channels, &weights);
        });
    }
}

/// Calls `blend` for every block of a tile and the pixels under it. The tile starts at the first
/// of `pixels`, whose rows are `stride` apart.
#[inline(always)]
fn for_each_block<T: Texel>(
    mut pixels: &mut [u32],
    stride: usize,
    tile: Tile<'_, T>,
    mut blend: impl FnMut(&mut [u32; BLOCK], &[T; BLOCK]),
) {
    debug_assert!(tile.is_padded);
    let width = tile.width.next_multiple_of(BLOCK);
    let mut texels = tile.texels;
    for _ in 0..tile.height {
        let blocks = texels[..width].as_chunks().0;
        for (dst, src) in pixels[..width].as_chunks_mut().0.iter_mut().zip(blocks) {
            blend(dst, src);
        }
        texels = texels.get(tile.stride..).unwrap_or_default();
        pixels = pixels.get_mut(stride..).unwrap_or_default();
    }
}

/// Calls `blend` with pixels that go on long enough for a tile in whole blocks, with a row stride
/// of at least one block-aligned tile width. Near the bottom-right corner of the canvas (or on a
/// canvas narrower than one block), that takes a temporary copy.
fn with_whole_blocks<T>(
    pixels: &mut [u32],
    stride: usize,
    tile: &Tile<'_, T>,
    blend: impl FnOnce(&mut [u32], usize),
) {
    let width = tile.width.next_multiple_of(BLOCK);
    let length = (tile.height - 1) * stride + width;
    if stride >= width && length <= pixels.len() {
        return blend(pixels, stride);
    }
    if stride >= width {
        let mut copy = pixels.to_vec();
        copy.resize(length, 0);
        blend(&mut copy, stride);
        pixels.copy_from_slice(&copy[..pixels.len()]);
        return;
    }
    let mut copy = vec![0; tile.height * width];
    for row in 0..tile.height {
        let src_start = row * stride;
        let available = pixels.len().saturating_sub(src_start).min(tile.width);
        copy[row * width..row * width + available]
            .copy_from_slice(&pixels[src_start..src_start + available]);
    }
    blend(&mut copy, width);
    for row in 0..tile.height {
        let dst_start = row * stride;
        let available = pixels.len().saturating_sub(dst_start).min(tile.width);
        pixels[dst_start..dst_start + available]
            .copy_from_slice(&copy[row * width..row * width + available]);
    }
}

/// Transforms `bounds` by `transformation`, bypassing matrix math for the common unit transform.
#[inline(always)]
pub(crate) fn transformed_bounds(
    transformation: &TransformationMatrix,
    bounds: Bounds<ScaledPixels>,
) -> Bounds<ScaledPixels> {
    let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
    let [x, y] = transformation.translation;
    // All six at once, which takes less than a comparison and a jump for each.
    const ONE: u32 = 1.0f32.to_bits();
    let differs = (xx.to_bits() ^ ONE) | (yy.to_bits() ^ ONE);
    if differs | xy.to_bits() | yx.to_bits() | x.to_bits() | y.to_bits() == 0 {
        bounds
    } else {
        transformation.transform_bounds(bounds)
    }
}

/// Whether transformed `bounds` can cover a pixel of `region`.
#[inline(always)]
fn bounds_reaches(bounds: &Bounds<ScaledPixels>, region: DamageRegion) -> bool {
    let Bounds { origin, size } = *bounds;
    let [left, top] = [origin.x.as_f32(), origin.y.as_f32()];
    left <= region.right as f32
        && top <= region.bottom as f32
        && left + size.width.as_f32() >= region.left as f32
        && top + size.height.as_f32() >= region.top as f32
}

trait GlyphTexel: Texel {
    const FAST_UNIFORM_COLUMNS: bool;
}

impl GlyphTexel for u8 {
    const FAST_UNIFORM_COLUMNS: bool = true;
}

impl GlyphTexel for u32 {
    // Packed subpixel masks already mix consecutive columns efficiently.
    const FAST_UNIFORM_COLUMNS: bool = false;
}

/// Finds out which pixels a sprite covers, and makes a tile with their coverage.
#[cfg(test)]
fn place<'a, T: GlyphTexel>(
    tile: Tile<'a, T>,
    bounds: &Bounds<ScaledPixels>,
    mask: &ContentMask<ScaledPixels>,
    transformation: &TransformationMatrix,
    region: DamageRegion,
    buffer: &'a mut Vec<T>,
) -> Option<(DamageRegion, Tile<'a, T>)> {
    let transformed = transformed_bounds(transformation, *bounds);
    let area = covered(&transformed, mask, region);
    if area.is_empty() {
        return None;
    }
    let placed = place_area(tile, bounds, &transformed, transformation, area, buffer)?;
    Some((area, placed))
}

/// Makes a tile covering the non-empty `area` for a sprite with already-transformed bounds.
fn place_area<'a, T: GlyphTexel>(
    tile: Tile<'a, T>,
    bounds: &Bounds<ScaledPixels>,
    transformed: &Bounds<ScaledPixels>,
    transformation: &TransformationMatrix,
    area: DamageRegion,
    buffer: &'a mut Vec<T>,
) -> Option<Tile<'a, T>> {
    place_area_with_scratch(
        tile,
        bounds,
        transformed,
        transformation,
        area,
        buffer,
        None,
    )
}

fn place_area_with_scratch<'a, T: GlyphTexel>(
    tile: Tile<'a, T>,
    bounds: &Bounds<ScaledPixels>,
    transformed: &Bounds<ScaledPixels>,
    transformation: &TransformationMatrix,
    area: DamageRegion,
    buffer: &'a mut Vec<T>,
    scratch: Option<&mut [Vec<T>; 2]>,
) -> Option<Tile<'a, T>> {
    let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
    if xy != 0.0 || yx != 0.0 {
        return rotate(tile, bounds, transformation, area, buffer);
    }
    let origin = transformed.origin.map(|position| position.as_f32());
    let size = transformed.size.map(|length| length.as_f32());
    let columns = area.left..area.right;
    let rows = area.top..area.bottom;
    let is_whole = |position: f32| position as i32 as f32 == position;
    let shrinks_by = |factor: usize| {
        xx > 0.0
            && yy > 0.0
            && is_whole(origin.x)
            && is_whole(origin.y)
            && size.width * factor as f32 == tile.width as f32
            && size.height * factor as f32 == tile.height as f32
    };
    let from = |start: f32, range: &Range<i32>| {
        (range.start - start as i32) as usize..(range.end - start as i32) as usize
    };
    if shrinks_by(1) {
        return Some(tile.part(from(origin.x, &columns), from(origin.y, &rows), buffer));
    }
    // GPUI rasterizes icons at twice their size.
    if shrinks_by(2) {
        let (columns, rows) = (from(origin.x, &columns), from(origin.y, &rows));
        return Some(Tile::build(buffer, columns.len(), rows.len(), |y, row| {
            tile.halve_row(columns.clone(), rows.start + y, row);
        }));
    }
    // A mirrored sprite starts at its right or bottom edge.
    let along = |scale: f32, start: f32, length: f32| {
        if scale < 0.0 {
            (start + length, -length)
        } else {
            (start, length)
        }
    };
    let (left, width) = along(xx, origin.x, size.width);
    let (top, height) = along(yy, origin.y, size.height);
    let (across, down) = (columns.len(), rows.len());
    if let Some(start) = consecutive_texels(columns.clone(), left, width, tile.width) {
        let scaled = Tile::build(buffer, across, down, |offset, row| {
            let pixel = area.top + offset as i32;
            let y = Position::new((pixel as f32 + 0.5 - top) / height, tile.height);
            let part = |index: u32| &tile.row(index as usize)[start..start + across];
            if y.weight == 0 || y.first == y.second {
                row.copy_from_slice(part(y.first));
            } else {
                T::mix_rows(row, part(y.first), part(y.second), y.weight);
            }
        });
        return Some(scaled);
    }
    if T::FAST_UNIFORM_COLUMNS
        && let Some(uniform) = UniformColumns::new(columns.clone(), left, width, tile.width)
    {
        let mut local = [Vec::new(), Vec::new()];
        let [above, below] = scratch.unwrap_or(&mut local);
        let mut cached = [None::<u32>; 2];
        let mut rows_iter = Position::along(rows, top, height, tile.height);
        let scaled = Tile::build(buffer, across, down, |_, row| {
            let y = rows_iter.next().unwrap_or_default();
            if y.weight == 0 || y.first == y.second {
                if cached[0] == Some(y.first) {
                    row.copy_from_slice(&above[..across]);
                } else if cached[1] == Some(y.first) {
                    row.copy_from_slice(&below[..across]);
                } else {
                    uniform.mix_row(row, tile.row(y.first as usize));
                }
                return;
            }
            if above.len() < across {
                above.resize(across, T::default());
            }
            if below.len() < across {
                below.resize(across, T::default());
            }
            if cached[1] == Some(y.first) {
                std::mem::swap(above, below);
                cached.swap(0, 1);
            }
            if cached[0] != Some(y.first) {
                cached[0] = Some(y.first);
                uniform.mix_row(&mut above[..across], tile.row(y.first as usize));
            }
            if cached[1] != Some(y.second) {
                cached[1] = Some(y.second);
                uniform.mix_row(&mut below[..across], tile.row(y.second as usize));
            }
            T::mix_rows(row, &above[..across], &below[..across], y.weight);
        });
        return Some(scaled);
    }
    if let Some(start) = consecutive_texels(rows.clone(), top, height, tile.height) {
        let columns = Columns::new(
            Position::along(columns, left, width, tile.width),
            tile.width,
        );
        let scaled = Tile::build(buffer, across, down, |y, row| {
            T::mix_columns(row, tile.row(start + y), &columns);
        });
        return Some(scaled);
    }
    let columns = Position::along(columns, left, width, tile.width);
    let mut scaler = Scaler::new(columns, tile.width);
    let mut rows = Position::along(rows, top, height, tile.height);
    let scaled = Tile::build(buffer, across, down, |_, row| {
        scaler.sample_row(&tile, rows.next().unwrap_or_default(), row);
    });
    Some(scaled)
}

/// A horizontally shifted glyph with uniform sampling weights except at the edges.
struct UniformColumns {
    first: Position,
    middle: Position,
    last: Position,
}

impl UniformColumns {
    fn new(pixels: Range<i32>, origin: f32, length: f32, texels: usize) -> Option<Self> {
        let count = pixels.len();
        if count < 3 || length != texels as f32 {
            return None;
        }
        let mut positions = Position::along(pixels, origin, length, texels);
        let first = positions.next()?;
        let middle = positions.next()?;
        if middle.second != middle.first + 1 {
            return None;
        }
        let mut previous = middle;
        for position in positions.by_ref().take(count - 3) {
            if position.first != previous.first + 1
                || position.second != position.first + 1
                || position.weight != middle.weight
            {
                return None;
            }
            previous = position;
        }
        let last = positions.next()?;
        Some(Self {
            first,
            middle,
            last,
        })
    }

    fn mix_row<T: Texel>(&self, row: &mut [T], texels: &[T]) {
        let mix = |position: Position| {
            texels[position.first as usize].mix(texels[position.second as usize], position.weight)
        };
        let last = row.len() - 1;
        row[0] = mix(self.first);
        row[last] = mix(self.last);
        let start = self.middle.first as usize;
        T::mix_rows(
            &mut row[1..last],
            &texels[start..],
            &texels[start + 1..],
            self.middle.weight,
        );
    }
}

fn consecutive_texels(
    pixels: Range<i32>,
    origin: f32,
    length: f32,
    texels: usize,
) -> Option<usize> {
    if length != texels as f32 || origin.fract() != 0.0 {
        return None;
    }
    let start = usize::try_from(pixels.start.checked_sub(origin as i32)?).ok()?;
    Position::along(pixels, origin, length, texels)
        .enumerate()
        .all(|(i, p)| p.weight == 0 && p.first as usize == start + i)
        .then_some(start)
}

fn rotate<'a, T: Texel>(
    tile: Tile<'_, T>,
    bounds: &Bounds<ScaledPixels>,
    transformation: &TransformationMatrix,
    area: DamageRegion,
    buffer: &'a mut Vec<T>,
) -> Option<Tile<'a, T>> {
    let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
    let [translate_x, translate_y] = transformation.translation;
    let determinant = xx * yy - xy * yx;
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }
    let [left, top] = [bounds.origin.x, bounds.origin.y].map(|position| position.as_f32());
    let [width, height] = [bounds.size.width, bounds.size.height].map(|length| length.as_f32());
    let corners = [
        (left, top),
        (left + width, top),
        (left + width, top + height),
        (left, top + height),
    ]
    .map(|(x, y)| {
        // Graphics hardware also rounds corners to 1/256 of a pixel.
        [xx * x + xy * y + translate_x, yx * x + yy * y + translate_y]
            .map(|position| (position * 256.0).round() as i64)
    });
    let columns = (area.right - area.left) as usize;
    let rows = (area.bottom - area.top) as usize;
    Some(Tile::build(buffer, columns, rows, |row, texels| {
        let y = area.top + row as i32;
        let columns = columns_inside(&corners, y);
        let (start, end) = (columns.start.max(area.left), columns.end.min(area.right));
        if start >= end {
            return;
        }
        let from_top = y as f32 + 0.5 - translate_y;
        let texels = &mut texels[(start - area.left) as usize..(end - area.left) as usize];
        tile.sample_across(texels, |index| {
            let from_left = (start + index as i32) as f32 + 0.5 - translate_x;
            let across = (yy * from_left - xy * from_top) / determinant;
            let down = (xx * from_top - yx * from_left) / determinant;
            [(across - left) / width, (down - top) / height]
        });
    }))
}

/// The pixels of row `y` whose centers are inside a convex shape. Its corners are given in 1/256
/// of a pixel. A center on the left or upper edge is inside, one on the others isn't.
fn columns_inside(corners: &[[i64; 2]; 4], y: i32) -> Range<i32> {
    let center = i64::from(y) * 256 + 128;
    let (mut start, mut end) = (i32::MAX, i32::MIN);
    for (index, from) in corners.iter().enumerate() {
        let to = corners[(index + 1) % corners.len()];
        let (upper, lower) = if from[1] < to[1] {
            (*from, to)
        } else {
            (to, *from)
        };
        if !(upper[1]..lower[1]).contains(&center) {
            continue;
        }
        // The first pixel whose center isn't to the left of where the edge crosses the row.
        let height = lower[1] - upper[1];
        let crossing = upper[0] * height + (lower[0] - upper[0]) * (center - upper[1]);
        let column = -(128 * height - crossing).div_euclid(256 * height);
        let column = column.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        start = start.min(column);
        end = end.max(column);
    }
    start..end
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{point, size};

    #[test]
    fn horizontally_shifted_columns_match_independent_samples() {
        let mut compared = 0;
        for width in (1usize..=128).chain([255, 256, 257, 511, 512, 1920, 3840]) {
            let mono: Vec<u8> = (0..width).map(|x| ((x * 37 + x / 7) % 256) as u8).collect();
            let subpixel: Vec<u32> = (0..width)
                .map(|x| (x as u32).wrapping_mul(0x2916_fa83))
                .collect();
            for offset in [
                -1.25f32, -0.5, -0.125, 0.0, 0.125, 0.33, 0.5, 0.875, 1.75, 65536.25,
            ] {
                let origin = offset.floor() as i32;
                let length = width as f32;
                for clip in [0, width / 3, width.saturating_sub(3)] {
                    for end_clip in [0, width / 4] {
                        let range = origin + clip as i32..origin + (width - end_clip) as i32;
                        let Some(columns) =
                            UniformColumns::new(range.clone(), offset, length, width)
                        else {
                            continue;
                        };
                        compared += range.len();
                        let positions = Position::along(range.clone(), offset, length, width);
                        let expected_mono: Vec<_> = positions
                            .map(|p| mono[p.first as usize].mix(mono[p.second as usize], p.weight))
                            .collect();
                        let positions = Position::along(range.clone(), offset, length, width);
                        let expected_subpixel: Vec<_> = positions
                            .map(|p| {
                                subpixel[p.first as usize]
                                    .mix(subpixel[p.second as usize], p.weight)
                            })
                            .collect();
                        let mut output_mono = vec![0; range.len()];
                        let mut output_subpixel = vec![0; range.len()];
                        columns.mix_row(&mut output_mono, &mono);
                        columns.mix_row(&mut output_subpixel, &subpixel);
                        assert_eq!(output_mono, expected_mono, "{width}, {offset}, {range:?}");
                        assert_eq!(
                            output_subpixel, expected_subpixel,
                            "{width}, {offset}, {range:?}"
                        );
                    }
                }
            }
        }
        assert!(compared > 100_000);
        assert!(UniformColumns::new(0..10, 0.25, 10.0, 10).is_some());
        assert!(UniformColumns::new(0..10, 0.25, 12.5, 10).is_none());
        assert!(UniformColumns::new(0..10, 10.25, -10.0, 10).is_none());
        assert!(UniformColumns::new(0..2, 0.25, 10.0, 10).is_none());
        assert!(UniformColumns::new(33_554_432..33_554_440, 33_554_432.0, 8.0, 8).is_none());
    }

    #[test]
    fn scrolling_clipped_glyphs_matches_sampling_both_axes() {
        assert_eq!(consecutive_texels(4..9, 2., 8., 8), Some(2));
        assert_eq!(consecutive_texels(0..11, 0., 11., 11), None);
        for side in [8, 11, 24] {
            let mut source = Vec::new();
            let tile = Tile::build(&mut source, side, side, |y, row| {
                for (x, pixel) in row.iter_mut().enumerate() {
                    *pixel = ((x * 53 + y * 137) % 256) as u8;
                }
            });
            let length = side as f32;
            for (left, top, width, height) in [
                (-1., 0.25, length, length),
                (0.25, -1., length, length),
                (0., -0.75, length, length * 1.5),
                (-0.75, 0., length * 1.5, length),
            ] {
                let bounds = Bounds {
                    origin: point(ScaledPixels(left), ScaledPixels(top)),
                    size: size(ScaledPixels(width), ScaledPixels(height)),
                };
                let region = DamageRegion {
                    left: 1,
                    top: 1,
                    right: side as i32 - 1,
                    bottom: side as i32 - 1,
                };
                let mut buffer = Vec::new();
                let (area, result) = place(
                    tile,
                    &bounds,
                    &ContentMask { bounds },
                    &TransformationMatrix::unit(),
                    region,
                    &mut buffer,
                )
                .expect("glyph intersects the clip");
                assert_eq!(area, region);
                let rows = Position::along(area.top..area.bottom, top, height, side);
                for (i, y) in rows.enumerate() {
                    let columns = Position::along(area.left..area.right, left, width, side);
                    for (j, x) in columns.enumerate() {
                        assert_eq!(result.row(i)[j], tile.sample(x, y));
                    }
                }
            }
        }
    }

    const COLORS: [Color; 4] = [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.13, 0.47, 0.89, 1.0],
        [0.9, 0.3, 0.2, 0.55],
    ];

    #[test]
    fn a_rotated_tile_is_sampled_where_each_pixel_comes_from() -> anyhow::Result<()> {
        use anyhow::Context as _;
        let (width, height) = (24, 17);
        let texels = (0..width * height)
            .map(|index| (index * 37 % 251 + 1) as u8)
            .collect::<Vec<_>>();
        let tile = Tile {
            texels: &texels,
            stride: width,
            width,
            height,
            is_padded: false,
        };
        let bounds = Bounds {
            origin: point(ScaledPixels(20.25), ScaledPixels(30.5)),
            size: size(ScaledPixels(36.0), ScaledPixels(29.0)),
        };
        let area = DamageRegion {
            left: 9,
            top: 22,
            right: 57,
            bottom: 68,
        };
        let mut buffer = Vec::new();
        for step in 0..60 {
            let center = bounds.center();
            let transformation = TransformationMatrix::unit()
                .translate(center)
                .rotate(gpui::Radians(step as f32 * 0.21))
                .translate(point(-center.x, -center.y));
            let rotated = rotate(tile, &bounds, &transformation, area, &mut buffer);
            let rotated = rotated.context("the matrix can be inverted")?;
            let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
            let [translate_x, translate_y] = transformation.translation;
            let determinant = xx * yy - xy * yx;
            let mut inside = 0;
            for y in area.top..area.bottom {
                for x in area.left..area.right {
                    let from_left = x as f32 + 0.5 - translate_x;
                    let from_top = y as f32 + 0.5 - translate_y;
                    let across = (yy * from_left - xy * from_top) / determinant;
                    let down = (xx * from_top - yx * from_left) / determinant;
                    let across = (across - bounds.origin.x.0) / bounds.size.width.0;
                    let down = (down - bounds.origin.y.0) / bounds.size.height.0;
                    let shown = rotated.row((y - area.top) as usize)[(x - area.left) as usize];
                    // Every texel of this tile covers something, so what is zero is outside.
                    let is_near = |fraction: f32| (-0.01..1.01).contains(&fraction);
                    if shown == 0 {
                        let is_far = |fraction: f32| !(0.01..0.99).contains(&fraction);
                        assert!(is_far(across) || is_far(down), "step {step}: {x}, {y}");
                        continue;
                    }
                    assert!(is_near(across) && is_near(down), "step {step}: {x}, {y}");
                    let expected =
                        tile.sample(Position::new(across, width), Position::new(down, height));
                    assert_eq!(shown, expected, "step {step}: {x}, {y}");
                    inside += 1;
                }
            }
            assert!(inside > 900, "step {step}: only {inside} pixels");
        }
        Ok(())
    }

    /// One weight for each coverage, for all channels or for those of a pixel.
    fn weights(ink: &Ink, channel: usize) -> [u16; 256] {
        let table = &ink.weights[channel % ink.weights.len()];
        table.map(|weights| weights[channel])
    }

    #[test]
    fn a_table_of_a_subpixel_only_has_weights_in_its_channel() {
        for color in COLORS {
            let ink = Ink::new(color, true, &GlyphCorrection::from_env());
            assert_eq!(ink.weights.len(), 3);
            for (subpixel, table) in ink.weights.iter().enumerate() {
                assert!(table[1..].iter().all(|weights| weights[subpixel] > 0));
                for channel in (0..4).filter(|channel| *channel != subpixel) {
                    assert!(table.iter().all(|weights| weights[channel] == 0));
                }
            }
        }
    }

    #[test]
    fn a_glyph_blends_each_channel_by_its_own_coverage() {
        let noise = |index: usize| (index as u32 + 1).wrapping_mul(0x9e37_79b9);
        let (stride, height) = (16, 5);
        let below = std::array::from_fn::<_, 80, _>(|index| noise(index).rotate_left(11));
        for (color, width) in COLORS.into_iter().zip([1, 4, 7, 13]) {
            let channels = blend::channels(color);
            for is_bgr in [false, true] {
                let ink = Ink::new(color, true, &GlyphCorrection::from_env());
                let mut texels = Vec::new();
                let tile = Tile::build(&mut texels, width, height, |y, row| {
                    for (x, texel) in row.iter_mut().enumerate() {
                        // Some blocks are empty, and the upper byte says nothing.
                        *texel = if y == 2 { 0 } else { noise(y * width + x) };
                    }
                });
                let mut pixels = below;
                ink.blend_subpixel(&mut pixels, stride, tile, is_bgr);
                for (index, (after, before)) in pixels.into_iter().zip(below).enumerate() {
                    let (x, y) = (index % stride, index / stride);
                    let coverage = if x < width { tile.row(y)[x] } else { 0 };
                    let mut expected = before.to_le_bytes();
                    let coverage = coverage.to_le_bytes();
                    for channel in 0..3 {
                        let subpixel = if is_bgr { 2 - channel } else { channel };
                        let weight = weights(&ink, channel)[usize::from(coverage[subpixel])];
                        let byte = &mut expected[channel];
                        *byte = blend::mix(channels[channel], weight, *byte);
                    }
                    let bytes = after.to_le_bytes();
                    assert_eq!(bytes[..3], expected[..3], "pixel {x}, {y} of {width}");
                    assert_eq!(bytes[3], before.to_le_bytes()[3], "pixel {x}, {y}");
                }
            }
        }
    }

    #[test]
    fn glyph_batches_handle_color_changes_hidden_covers_and_narrow_canvas() {
        use crate::CpuAtlas;
        use gpui::{
            AtlasKey, DevicePixels, FontId, GlyphId, PlatformAtlas as _, RenderGlyphParams,
        };
        use std::borrow::Cow;

        let atlas = CpuAtlas::default();
        let mono_tile = atlas
            .get_or_insert_with(
                AtlasKey::Glyph(RenderGlyphParams {
                    font_id: FontId(1),
                    glyph_id: GlyphId(1),
                    font_size: gpui::px(14.0),
                    subpixel_variant: gpui::Point::default(),
                    scale_factor: 1.0,
                    is_emoji: false,
                    subpixel_rendering: false,
                    dilation: 0,
                }),
                &mut || {
                    Ok(Some((
                        size(DevicePixels(6), DevicePixels(6)),
                        Cow::Owned(
                            (0..36u8)
                                .map(|i| i.wrapping_mul(7).wrapping_add(15))
                                .collect(),
                        ),
                    )))
                },
            )
            .unwrap()
            .unwrap();

        let region = DamageRegion {
            left: 0,
            top: 0,
            right: 40,
            bottom: 20,
        };
        let mask = ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(40.0), ScaledPixels(20.0)),
            ),
        };
        let color_a: Hsla = gpui::rgba(0xe0e8_f0ff).into();
        let color_b: Hsla = gpui::rgba(0x6ab2_f2ff).into();
        let transparent: Hsla = gpui::rgba(0xffff_ff00).into();
        let sprites = vec![
            MonochromeSprite {
                order: 0,
                animation: Default::default(),
                tile: mono_tile,
                bounds: Bounds::new(
                    point(ScaledPixels(2.0), ScaledPixels(2.0)),
                    size(ScaledPixels(6.0), ScaledPixels(6.0)),
                ),
                content_mask: mask,
                color: color_a,
                transformation: TransformationMatrix::unit(),
            },
            MonochromeSprite {
                order: 1,
                animation: Default::default(),
                tile: mono_tile,
                bounds: Bounds::new(
                    point(ScaledPixels(12.0), ScaledPixels(2.0)),
                    size(ScaledPixels(6.0), ScaledPixels(6.0)),
                ),
                content_mask: mask,
                color: color_a,
                transformation: TransformationMatrix::unit(),
            },
            MonochromeSprite {
                order: 2,
                animation: Default::default(),
                tile: mono_tile,
                bounds: Bounds::new(
                    point(ScaledPixels(20.0), ScaledPixels(2.5)),
                    size(ScaledPixels(6.0), ScaledPixels(6.0)),
                ),
                content_mask: mask,
                color: color_b,
                transformation: TransformationMatrix::unit(),
            },
            MonochromeSprite {
                order: 3,
                animation: Default::default(),
                tile: mono_tile,
                bounds: Bounds::new(
                    point(ScaledPixels(28.0), ScaledPixels(2.0)),
                    size(ScaledPixels(6.0), ScaledPixels(6.0)),
                ),
                content_mask: mask,
                color: transparent,
                transformation: TransformationMatrix::unit(),
            },
        ];

        // Batch rendering matches single-sprite rendering bit-for-bit across color changes.
        let mut batched = vec![0xff10_2030u32; 40 * 20];
        let mut single = batched.clone();
        atlas.with_tiles(40 * 20, |tiles| {
            let mut glyphs = Glyphs::default();
            glyphs.draw_monochrome_batch(
                &sprites,
                tiles,
                &mut Canvas::new(&mut batched, 40, 20),
                region,
                &[],
            );
            let mut glyphs_single = Glyphs::default();
            for sprite in &sprites {
                glyphs_single.draw_monochrome_batch(
                    std::slice::from_ref(sprite),
                    tiles,
                    &mut Canvas::new(&mut single, 40, 20),
                    region,
                    &[],
                );
            }
        });
        assert_eq!(batched, single);

        // Hidden cover skips completely covered glyph while keeping partially covered ones intact.
        let hidden_cover = DamageRegion {
            left: 10,
            top: 0,
            right: 22,
            bottom: 12,
        };
        let mut culled = vec![0xff10_2030u32; 40 * 20];
        atlas.with_tiles(40 * 20, |tiles| {
            let mut glyphs = Glyphs::default();
            glyphs.draw_monochrome_batch(
                &sprites,
                tiles,
                &mut Canvas::new(&mut culled, 40, 20),
                region,
                &[hidden_cover],
            );
        });
        // Glyph 0 (2..8) is visible and identical to unculled.
        for y in 2..8 {
            for x in 2..8 {
                assert_eq!(culled[y * 40 + x], batched[y * 40 + x]);
            }
        }
        // Glyph 1 (12..18) lies completely inside `hidden_cover` and was skipped.
        for y in 2..8 {
            for x in 12..18 {
                assert_eq!(culled[y * 40 + x], 0xff10_2030u32);
            }
        }
        // Glyph 2 (20..26) only partially overlaps `hidden_cover` and is still drawn.
        for y in 2..8 {
            for x in 22..26 {
                assert_eq!(culled[y * 40 + x], batched[y * 40 + x]);
            }
        }

        // Narrow canvas (width 2 < BLOCK = 4) renders safely without panicking and matches cropped
        // wide canvas bit-for-bit.
        let mut narrow = vec![0xff10_2030u32; 2 * 10];
        let narrow_region = DamageRegion {
            left: 0,
            top: 0,
            right: 2,
            bottom: 10,
        };
        let narrow_sprite = MonochromeSprite {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(1.0)),
                size(ScaledPixels(6.0), ScaledPixels(6.0)),
            ),
            content_mask: ContentMask {
                bounds: Bounds::new(
                    point(ScaledPixels(0.0), ScaledPixels(0.0)),
                    size(ScaledPixels(2.0), ScaledPixels(10.0)),
                ),
            },
            ..sprites[0]
        };
        let mut wide = vec![0xff10_2030u32; 16 * 10];
        atlas.with_tiles(16 * 10, |tiles| {
            let mut glyphs = Glyphs::default();
            glyphs.draw_monochrome_batch(
                std::slice::from_ref(&narrow_sprite),
                tiles,
                &mut Canvas::new(&mut narrow, 2, 10),
                narrow_region,
                &[],
            );
            glyphs.draw_monochrome_batch(
                std::slice::from_ref(&narrow_sprite),
                tiles,
                &mut Canvas::new(&mut wide, 16, 10),
                narrow_region,
                &[],
            );
        });
        for y in 0..10 {
            assert_eq!(&narrow[y * 2..y * 2 + 2], &wide[y * 16..y * 16 + 2]);
        }

        // Unit vs non-unit `transformed_bounds` matches `TransformationMatrix::transform_bounds`.
        let sample_bounds = sprites[0].bounds;
        assert_eq!(
            transformed_bounds(&TransformationMatrix::unit(), sample_bounds),
            TransformationMatrix::unit().transform_bounds(sample_bounds)
        );
        let shifted =
            TransformationMatrix::unit().translate(point(ScaledPixels(3.5), ScaledPixels(-1.25)));
        assert_eq!(
            transformed_bounds(&shifted, sample_bounds),
            shifted.transform_bounds(sample_bounds)
        );
    }

    #[test]
    fn shifted_2d_uniform_columns_and_opaque_mono_blocks_match_reference() {
        let correction = GlyphCorrection::from_env();
        let below: Vec<u32> = (0..64 * 40)
            .map(|i| 0xff00_0000 | ((i as u32).wrapping_mul(0x27d4_eb2d) & 0x00ff_ffff))
            .collect();

        // Heights 22 and 28 exercise 1-ULP vertical weights alongside fractional x and y shifts.
        for (w, h) in [(14usize, 22usize), (11, 28), (18, 16)] {
            let mut src_buf = Vec::new();
            let tile = Tile::build(&mut src_buf, w, h, |y, row| {
                for (x, texel) in row.iter_mut().enumerate() {
                    *texel = if x >= 2 && x <= 7 && y >= 2 && y + 2 < h {
                        255
                    } else if x == 1 || y == 1 {
                        ((x * 37 + y * 19) & 0xff) as u8
                    } else {
                        0
                    };
                }
            });
            let mut scratch = [Vec::new(), Vec::new()];
            for (ox, oy) in [(3.35f32, 4.0f32), (3.65, 4.4), (0.0, 2.0)] {
                let bounds = Bounds::new(
                    point(ScaledPixels(ox), ScaledPixels(oy)),
                    size(ScaledPixels(w as f32), ScaledPixels(h as f32)),
                );
                let region = DamageRegion {
                    left: 0,
                    top: 0,
                    right: 64,
                    bottom: 40,
                };
                let area = covered(&bounds, &ContentMask { bounds }, region);
                let mut fast_buf = Vec::new();
                let fast = place_area_with_scratch(
                    tile,
                    &bounds,
                    &bounds,
                    &TransformationMatrix::unit(),
                    area,
                    &mut fast_buf,
                    Some(&mut scratch),
                )
                .unwrap();

                let cols = Position::along(area.left..area.right, ox, w as f32, w);
                let mut scaler = Scaler::new(cols, w);
                let mut rows = Position::along(area.top..area.bottom, oy, h as f32, h);
                let mut ref_buf = Vec::new();
                let expected = Tile::build(&mut ref_buf, fast.width, fast.height, |_, row| {
                    scaler.sample_row(&tile, rows.next().unwrap_or_default(), row);
                });
                for y in 0..fast.height {
                    assert_eq!(
                        fast.row(y),
                        expected.row(y),
                        "tile {w}x{h} at ({ox}, {oy}) row {y}"
                    );
                }

                for color in COLORS {
                    let ink = Ink::new(color, false, &correction);
                    let mut got = below.clone();
                    let pixels = &mut got[area.top as usize * 64 + area.left as usize..];
                    with_whole_blocks(pixels, 64, &fast, |pixels, stride| {
                        ink.blend_monochrome(pixels, stride, fast);
                    });
                    let mut want = below.clone();
                    let channels = blend::channels(color);
                    let table = &ink.weights[0];
                    for y in 0..fast.height {
                        for x in 0..fast.width {
                            let cov = fast.row(y)[x];
                            if cov == 0 {
                                continue;
                            }
                            let idx = (area.top as usize + y) * 64 + area.left as usize + x;
                            let mut bytes = want[idx].to_le_bytes();
                            let w = table[usize::from(cov)];
                            for c in 0..4 {
                                bytes[c] = blend::mix(channels[c], w[c], bytes[c]);
                            }
                            want[idx] = u32::from_le_bytes(bytes);
                        }
                    }
                    assert_eq!(got, want, "mono blend {w}x{h} ({ox},{oy}) {color:?}");
                }
            }
        }
    }
}
