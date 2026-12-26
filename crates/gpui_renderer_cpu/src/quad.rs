use std::f32::consts::FRAC_PI_2;

use crate::DamageRegion;
use gpui::{BackgroundKind, BorderStyle, Bounds, Corners, Edges, Quad};
use smallvec::SmallVec;

use crate::{
    Canvas,
    blend::{self, Channels, Color, Wash, with_four},
    corner::{CornerCurve, Cover, StraightEdges, inner_edge, is_opposite_deeper},
    frame::COVERED,
    gradient::Ramps,
    paint::{BackgroundPaint, Paint, Strips},
    renderer::covered,
    shape::{Middle, Row, Shape, Shapes, Side, ceil, floor},
};

pub(crate) fn draw(
    quad: &Quad,
    shapes: &mut Shapes,
    strips: &mut Strips,
    ramps: &mut Ramps,
    canvas: &mut Canvas<'_>,
    region: DamageRegion,
) {
    let whole = covered(&quad.bounds, &quad.content_mask, region);
    let area = canvas.cut(whole);
    if area.is_empty() {
        return;
    }
    let has_border = quad.border_widths != Edges::default();
    if quad.corner_radii == Corners::default()
        && let Some(color) = quad.background.as_solid()
    {
        if !has_border {
            let wash = Wash::new(blend::color(color));
            for (_, row) in canvas.rows(area) {
                wash.blend(row);
            }
            return;
        }
        if quad.border_style == BorderStyle::Solid
            && draw_whole_sharp_bordered(quad, color, canvas, area)
        {
            return;
        }
    }
    let shape = shapes.get(
        &quad.bounds,
        &quad.corner_radii,
        crate::corner::curve!(quad),
        StraightEdges::Hard,
        has_border.then_some(&quad.border_widths),
    );
    let mut paint = BackgroundPaint::new(&quad.background, &quad.bounds, whole, strips, ramps);
    if has_border {
        Frame::new(quad, shape).draw(&mut paint, canvas, area);
    } else {
        shape.fill(&mut paint, canvas, area);
    }
}

/// Fast path for whole-pixel sharp solid quads with whole-pixel opaque solid borders.
/// Matches [`Frame::draw`] bit-for-bit without corner cache lookups or per-row blending.
fn draw_whole_sharp_bordered(
    quad: &Quad,
    bg_hsla: gpui::Hsla,
    canvas: &mut Canvas<'_>,
    area: DamageRegion,
) -> bool {
    let border_color = blend::color(quad.border_color);
    if !border_color.iter().all(|c| c.is_finite()) || border_color[3] < 1.0 {
        return false;
    }
    let Bounds { origin, size } = quad.bounds;
    let [left, top, width, height] = [
        origin.x.as_f32(),
        origin.y.as_f32(),
        size.width.as_f32(),
        size.height.as_f32(),
    ];
    let bw = &quad.border_widths;
    let [bl, bt, br, bb] = [
        bw.left.as_f32(),
        bw.top.as_f32(),
        bw.right.as_f32(),
        bw.bottom.as_f32(),
    ];
    let is_whole = |v: f32| v.is_finite() && v.abs() <= 1e6 && v.fract() == 0.0;
    if !is_whole(left)
        || !is_whole(top)
        || !is_whole(width)
        || !is_whole(height)
        || width < 0.0
        || height < 0.0
        || !is_whole(bl)
        || !is_whole(bt)
        || !is_whole(br)
        || !is_whole(bb)
        || bl < 0.0
        || bt < 0.0
        || br < 0.0
        || bb < 0.0
        || bl * 2.0 > width
        || br * 2.0 > width
        || bt * 2.0 > height
        || bb * 2.0 > height
    {
        return false;
    }
    let q_left = left as i32;
    let q_top = top as i32;
    let q_right = (left + width) as i32;
    let q_bottom = (top + height) as i32;
    // Match `Frame::wash` (opaque_pixel) on horizontal strips and `blend_neighbor_channels`
    // (`upper_half(channels, FULL) + ROUND >> 8`) on side strips; bail if they could differ.
    let border_wash_pixel = blend::opaque_pixel(border_color);
    let border_ch = blend::channels(border_color);
    let border_side_pixel = u32::from_le_bytes(
        border_ch.map(|c| ((blend::upper_half(c, blend::FULL) + blend::ROUND) >> 8) as u8),
    );
    if border_wash_pixel != border_side_pixel {
        return false;
    }
    let inner_left = q_left.saturating_add(bl as i32).min(q_right);
    let inner_right = q_right.saturating_sub(br as i32).max(inner_left);
    let inner_top = q_top.saturating_add(bt as i32).min(q_bottom);
    let inner_bottom = q_bottom.saturating_sub(bb as i32).max(inner_top);

    let bg_wash = Wash::new(blend::color(bg_hsla));
    let top_band = area.top..inner_top.clamp(area.top, area.bottom);
    let mid_band = top_band.end..inner_bottom.clamp(top_band.end, area.bottom);
    let bot_band = mid_band.end..area.bottom;

    if !top_band.is_empty() {
        for (_, row) in canvas.rows(DamageRegion {
            top: top_band.start,
            bottom: top_band.end,
            ..area
        }) {
            blend::fill(row, border_wash_pixel);
        }
    }
    if !mid_band.is_empty() {
        let left_end = inner_left.clamp(area.left, area.right);
        let right_start = inner_right.clamp(left_end, area.right);
        let left_len = (left_end - area.left) as usize;
        let mid_len = (right_start - left_end) as usize;
        let right_len = (area.right - right_start) as usize;
        for (_, row) in canvas.rows(DamageRegion {
            top: mid_band.start,
            bottom: mid_band.end,
            ..area
        }) {
            if left_len == 1 {
                row[0] = border_side_pixel;
            } else if left_len > 1 {
                blend::fill(&mut row[..left_len], border_side_pixel);
            }
            if mid_len > 0 {
                bg_wash.blend(&mut row[left_len..left_len + mid_len]);
            }
            if right_len == 1 {
                row[left_len + mid_len] = border_side_pixel;
            } else if right_len > 1 {
                blend::fill(&mut row[left_len + mid_len..], border_side_pixel);
            }
        }
    }
    if !bot_band.is_empty() {
        for (_, row) in canvas.rows(DamageRegion {
            top: bot_band.start,
            bottom: bot_band.end,
            ..area
        }) {
            blend::fill(row, border_wash_pixel);
        }
    }
    true
}

/// Whether a quad has an opaque background (solid or linear gradient).
fn opaque_background(quad: &Quad) -> Option<bool> {
    match quad.background.kind() {
        BackgroundKind::Solid(color) if color.a >= 1.0 => Some(true),
        BackgroundKind::LinearGradient { stops, .. }
            if stops.iter().all(|stop| stop.color.a >= 1.0) =>
        {
            Some(false)
        }
        BackgroundKind::Solid(_)
        | BackgroundKind::LinearGradient { .. }
        | BackgroundKind::PatternSlash { .. }
        | BackgroundKind::Checkerboard { .. } => None,
    }
}

/// The part of `region` where a sharp-cornered opaque quad overwrites every pixel completely.
fn sharp_opaque_part(quad: &Quad, is_solid: bool, area: DamageRegion) -> DamageRegion {
    if is_solid && quad.border_widths == Edges::default() {
        // `draw` fills every pixel of `covered` directly with `Wash::Opaque`.
        return area;
    }
    let Bounds { origin, size } = &quad.bounds;
    let left = origin.x.as_f32();
    let top = origin.y.as_f32();
    // Sharp corners without the solid-unbordered fast path have `whole == 1.0` wherever the
    // pixel center is at least 0.5 inside every edge (`ceil(left)..floor(right)`).
    let inside = DamageRegion {
        left: ceil(left),
        top: ceil(top),
        right: floor(left + size.width.as_f32()),
        bottom: floor(top + size.height.as_f32()),
    };
    area.intersect(inside)
}

/// Whether `quad` overwrites every pixel of `area` completely, independent of what is behind it.
pub(crate) fn covers_opaquely(quad: &Quad, area: DamageRegion) -> bool {
    if area.is_empty() || quad.corner_radii != Corners::default() {
        return false;
    }
    if quad.border_widths != Edges::default() && !quad.border_color.a.is_finite() {
        return false;
    }
    let Some(is_solid) = opaque_background(quad) else {
        return false;
    };
    let covered_area = covered(&quad.bounds, &quad.content_mask, area);
    covered_area == area && sharp_opaque_part(quad, is_solid, covered_area) == area
}

/// The part of `region` where nothing behind the box shows, without soft edges or corners.
pub(crate) fn opaque_part(quad: &Quad, region: DamageRegion) -> Option<DamageRegion> {
    let Bounds { origin, size } = &quad.bounds;
    if size.width.as_f32() * size.height.as_f32() < COVERED as f32 {
        return None;
    }
    if quad.border_widths != Edges::default() && !quad.border_color.a.is_finite() {
        return None;
    }
    let is_solid = opaque_background(quad)?;
    let area = covered(&quad.bounds, &quad.content_mask, region);
    if area.is_empty() {
        return Some(area);
    }
    if quad.corner_radii == Corners::default() {
        return Some(sharp_opaque_part(quad, is_solid, area));
    }
    let radii = quad.corner_radii.map(|radius| radius.as_f32());
    let radius = (radii.top_left.max(radii.top_right))
        .max(radii.bottom_right.max(radii.bottom_left))
        .max(0.0);
    let corner = match crate::corner::curve!(quad) {
        // A square in a circle leaves 1 - 1 / √2 of the radius on each side.
        CornerCurve::Circular => 0.3 * radius,
        CornerCurve::Continuous => radius,
    };
    let edge = corner + 1.0;
    let inside = DamageRegion {
        left: ceil(origin.x.as_f32() + edge),
        top: ceil(origin.y.as_f32() + edge),
        right: floor(origin.x.as_f32() + size.width.as_f32() - edge),
        bottom: floor(origin.y.as_f32() + size.height.as_f32() - edge),
    };
    Some(area.intersect(inside))
}

/// A box with a border.
struct Frame {
    shape: Shape,
    color: Color,
    channels: [Channels; 4],
    dashes: Option<Dashes>,
}

impl Frame {
    fn new(quad: &Quad, shape: Shape) -> Self {
        let color = blend::color(quad.border_color);
        Self {
            shape,
            color,
            channels: [blend::channels(color); 4],
            dashes: match quad.border_style {
                BorderStyle::Solid => None,
                BorderStyle::Dashed => Some(Dashes::new(quad)),
            },
        }
    }

    fn draw(&self, paint: &mut BackgroundPaint<'_>, canvas: &mut Canvas<'_>, area: DamageRegion) {
        let [top, bottom] = self.shape.straight_rows(&area);
        for y in area.top..top.start {
            self.draw_rows(paint, canvas, &area, y..y + 1);
        }
        let plain = self.shape.plain_rows(&area);
        if plain.is_empty() {
            if !top.is_empty()
                && !bottom.is_empty()
                && top.end == bottom.start
                && self.shape.halves_match()
            {
                self.draw_rows(paint, canvas, &area, top.start..bottom.end);
            } else {
                for rows in [top, bottom.clone()] {
                    if !rows.is_empty() {
                        self.draw_rows(paint, canvas, &area, rows);
                    }
                }
            }
        } else {
            for (y, row) in canvas.rows(DamageRegion {
                top: plain.start,
                bottom: plain.end,
                ..area
            }) {
                paint.fill(row, area.left, y);
            }
        }
        for y in bottom.end..area.bottom {
            self.draw_rows(paint, canvas, &area, y..y + 1);
        }
    }

    fn draw_rows(
        &self,
        paint: &mut BackgroundPaint<'_>,
        canvas: &mut Canvas<'_>,
        area: &DamageRegion,
        rows: std::ops::Range<i32>,
    ) {
        let Row { sides, middles } = self.shape.row(rows.start, area);
        for Side { x, whole, border } in sides {
            if whole.is_empty() {
                continue;
            }
            if self.dashes.is_none()
                && let BackgroundPaint::Solid { four, .. } = paint
            {
                if rows.len() > 1 {
                    self.blend_solid_rows(
                        four.channels[0],
                        four.alpha[0],
                        canvas,
                        x,
                        rows.clone(),
                        whole,
                        border,
                    );
                    continue;
                }
                if whole.len() <= 4 {
                    self.blend_solid_short(
                        four.channels[0],
                        four.alpha[0],
                        canvas.pixels_from(x, rows.start),
                        whole,
                        border,
                    );
                    continue;
                }
            }
            for y in rows.clone() {
                let covers = whole.iter().zip(border);
                let covers = covers.map(|(&whole, &border)| Cover { whole, border });
                self.blend(paint, canvas, x, y, covers);
            }
        }
        for Middle { columns, cover } in middles {
            if columns.is_empty() {
                continue;
            }
            let x = columns.start;
            if cover.border == 0.0
                && cover.whole == 1.0
                && match paint {
                    BackgroundPaint::Solid { color, .. } => color[3] >= 1.0 || color[3] <= 0.0,
                    BackgroundPaint::Varied(_) => true,
                }
            {
                for y in rows.clone() {
                    paint.fill(&mut canvas.pixels_from(x, y)[..columns.len()], x, y);
                }
                continue;
            }
            let wash = if self.dashes.is_some() && cover.border > 0.0 {
                None
            } else {
                self.wash(cover, paint)
            };
            for y in rows.clone() {
                if let Some(wash) = &wash {
                    wash.blend(&mut canvas.pixels_from(x, y)[..columns.len()]);
                } else if cover.border == 0.0 && cover.whole == 1.0 {
                    paint.fill(&mut canvas.pixels_from(x, y)[..columns.len()], x, y);
                } else {
                    self.blend(
                        paint,
                        canvas,
                        x,
                        y,
                        std::iter::repeat_n(cover, columns.len()),
                    );
                }
            }
        }
    }

    /// The color of pixels that are all covered alike, if the background has only one.
    fn wash(&self, cover: Cover, paint: &BackgroundPaint<'_>) -> Option<Wash> {
        let border = cover.border * self.color[3];
        let background = match paint {
            BackgroundPaint::Solid { color, .. } => *color,
            BackgroundPaint::Varied(_) if border == cover.whole => [0.0; 4],
            BackgroundPaint::Varied(_) => return None,
        };
        let inside = (cover.whole - border) * background[3];
        let alpha = border + inside;
        if alpha <= 0.0 {
            return Some(Wash::Nothing);
        }
        let mut color: Color = std::array::from_fn(|channel| {
            (self.color[channel] * border + background[channel] * inside) / alpha
        });
        color[3] = alpha;
        Some(Wash::new(color))
    }

    /// Blends a short (1–4 pixel) non-dashed solid side on a single row inline, writing opaque
    /// pixels directly and avoiding four-pixel SIMD setup for narrow corner edges.
    #[inline(always)]
    fn blend_solid_short(
        &self,
        bg_channels: Channels,
        bg_alpha: f32,
        pixels: &mut [u32],
        whole: &[f32],
        border: &[f32],
    ) {
        let border_channels = self.channels[0];
        let border_alpha = self.color[3];
        for (pixel, (&whole, &border)) in pixels.iter_mut().zip(whole.iter().zip(border)) {
            let border_cov = border * border_alpha;
            let w0 = blend::weight(border_cov);
            let w1 = blend::weight((whole - border_cov) * bg_alpha);
            let keep = blend::FULL.saturating_sub(w0 + w1);
            if keep == 0 {
                let bytes = std::array::from_fn(|c| {
                    ((blend::upper_half(border_channels[c], w0)
                        + blend::upper_half(bg_channels[c], w1)
                        + blend::ROUND)
                        >> 8) as u8
                });
                *pixel = u32::from_le_bytes(bytes);
            } else {
                let mut bytes = pixel.to_le_bytes();
                for (c, byte) in bytes.iter_mut().enumerate() {
                    let sum = blend::upper_half(border_channels[c], w0)
                        + blend::upper_half(bg_channels[c], w1)
                        + blend::upper_half(blend::widen(*byte), keep);
                    *byte = ((sum + blend::ROUND) >> 8) as u8;
                }
                *pixel = u32::from_le_bytes(bytes);
            }
        }
    }

    /// Blends a row-invariant solid-background, non-dashed side across multiple rows by
    /// precomputing the combined border+fill pixel (when opaque) or `(source, keep)` layers once.
    #[expect(clippy::too_many_arguments)]
    fn blend_solid_rows(
        &self,
        bg_channels: Channels,
        bg_alpha: f32,
        canvas: &mut Canvas<'_>,
        x: i32,
        rows: std::ops::Range<i32>,
        whole: &[f32],
        border: &[f32],
    ) {
        let border_channels = self.channels[0];
        let border_alpha = self.color[3];
        let len = whole.len();
        let mut sources: SmallVec<[Channels; 8]> = SmallVec::with_capacity(len);
        let mut keeps: SmallVec<[Channels; 8]> = SmallVec::with_capacity(len);
        let mut all_opaque = true;
        for (&whole, &border) in whole.iter().zip(border) {
            let border_cov = border * border_alpha;
            let w0 = blend::weight(border_cov);
            let w1 = blend::weight((whole - border_cov) * bg_alpha);
            let keep = blend::FULL.saturating_sub(w0 + w1);
            if keep != 0 {
                all_opaque = false;
            }
            let source = std::array::from_fn(|c| {
                blend::upper_half(border_channels[c], w0)
                    + blend::upper_half(bg_channels[c], w1)
                    + blend::ROUND
            });
            sources.push(source);
            keeps.push([keep; 4]);
        }
        if all_opaque {
            if len == 1 {
                let pixel = u32::from_le_bytes(sources[0].map(|c| (c >> 8) as u8));
                for y in rows {
                    canvas.pixels_from(x, y)[0] = pixel;
                }
            } else {
                let opaque: SmallVec<[u32; 8]> = sources
                    .iter()
                    .map(|src| u32::from_le_bytes(src.map(|c| (c >> 8) as u8)))
                    .collect();
                for y in rows {
                    canvas.pixels_from(x, y)[..len].copy_from_slice(&opaque);
                }
            }
        } else {
            for y in rows {
                blend::blend_row(&mut canvas.pixels_from(x, y)[..len], &sources, &keeps);
            }
        }
    }

    /// Draws pixels from column `x` on.
    fn blend(
        &self,
        paint: &mut BackgroundPaint<'_>,
        canvas: &mut Canvas<'_>,
        x: i32,
        y: i32,
        covers: impl ExactSizeIterator<Item = Cover>,
    ) {
        let end = x + covers.len() as i32;
        let mut covers = covers.zip(x..);
        for x in (x..end).step_by(4) {
            let four = paint.four(x, y);
            let mut weights = [[0; 4]; 2];
            for (index, (cover, x)) in covers.by_ref().take(4).enumerate() {
                let mut border = cover.border * self.color[3];
                if let Some(dashes) = &self.dashes
                    && border > 0.0
                {
                    border *= dashes.alpha(x, y);
                }
                weights[0][index] = blend::weight(border);
                weights[1][index] = blend::weight((cover.whole - border) * four.alpha[index]);
            }
            with_four(canvas.pixels_from(x, y), 0, |pixels| {
                blend::blend_neighbors(pixels, [&self.channels, &four.channels], weights);
            });
        }
    }
}

/// A dash is twice as long as the border is wide, and a gap once.
const DASH: f32 = 2.0 / 3.0;

/// Lays out the dashes of a border, along each side of a rectangle or clockwise around a rounded
/// box. Positions are in dash space, where a dash and the gap after it have a length of 1.
struct Dashes {
    center: [f32; 2],
    size: [f32; 2],
    radii: Corners<f32>,
    widths: Edges<f32>,
    is_rounded: bool,
    /// Dash space per pixel along each side.
    sides: Edges<f32>,
    corners: Corners<f32>,
    starts: Starts,
}

/// A side of a box whose border has dashes.
#[derive(Clone, Copy)]
enum BoxSide {
    Top,
    Right,
    Bottom,
    Left,
}

/// Where the corners and the sides after them start, from the top left corner on.
struct Starts {
    right: f32,
    bottom_right: f32,
    bottom_left: f32,
    left: f32,
    top_left: f32,
    end: f32,
}

impl Dashes {
    fn new(quad: &Quad) -> Self {
        let Bounds { origin, size } = quad.bounds;
        let size = [size.width.as_f32(), size.height.as_f32()];
        let center = [
            origin.x.as_f32() + size[0] / 2.0,
            origin.y.as_f32() + size[1] / 2.0,
        ];
        let radii = quad.corner_radii.map(|radius| radius.as_f32());
        let widths = quad.border_widths.map(|width| width.as_f32());
        let sides = widths.map(|&width| if width <= 0.0 { 0.0 } else { 1.0 / 3.0 / width });
        // The slower of the two sides, or the one that has a border.
        let corner = |one: f32, other: f32| {
            if one == 0.0 {
                other
            } else if other == 0.0 {
                one
            } else {
                one.min(other)
            }
        };
        let corners = Corners {
            top_left: corner(sides.top, sides.left),
            top_right: corner(sides.top, sides.right),
            bottom_right: corner(sides.bottom, sides.right),
            bottom_left: corner(sides.bottom, sides.left),
        };
        let arc = |radius: f32, velocity: f32| radius * FRAC_PI_2 * velocity;
        let top = (size[0] - radii.top_left - radii.top_right) * sides.top;
        let right = top + arc(radii.top_right, corners.top_right);
        let bottom_right = right + (size[1] - radii.top_right - radii.bottom_right) * sides.right;
        let bottom = bottom_right + arc(radii.bottom_right, corners.bottom_right);
        let bottom_left =
            bottom + (size[0] - radii.bottom_right - radii.bottom_left) * sides.bottom;
        let left = bottom_left + arc(radii.bottom_left, corners.bottom_left);
        let top_left = left + (size[1] - radii.bottom_left - radii.top_left) * sides.left;
        Self {
            center,
            size,
            is_rounded: radii != Corners::default(),
            starts: Starts {
                right,
                bottom_right,
                bottom_left,
                left,
                top_left,
                end: top_left + arc(radii.top_left, corners.top_left),
            },
            radii,
            widths,
            sides,
            corners,
        }
    }

    /// How much of a pixel on the border a dash covers.
    fn alpha(&self, x: i32, y: i32) -> f32 {
        let from_center = [
            x as f32 + 0.5 - self.center[0],
            y as f32 + 0.5 - self.center[1],
        ];
        let (is_left, is_top) = (from_center[0] < 0.0, from_center[1] < 0.0);
        let (radii, widths) = (&self.radii, &self.widths);
        let radius = match (is_left, is_top) {
            (true, true) => radii.top_left,
            (true, false) => radii.bottom_left,
            (false, true) => radii.top_right,
            (false, false) => radii.bottom_right,
        };
        let from_corner: [f32; 2] =
            std::array::from_fn(|axis| from_center[axis].abs() - self.size[axis] / 2.0);
        let from_middle = from_corner.map(|distance| distance + radius);
        let point: [f32; 2] = std::array::from_fn(|axis| from_center[axis] + self.size[axis] / 2.0);
        // The nearest border to the side and the nearest one above or below, and how deep the pixel
        // is in them.
        let nearest = |axis: usize, is_first: bool, first: f32, last: f32| {
            let to_first = point[axis];
            let to_last = self.size[axis] - point[axis];
            let is_first = if is_first {
                !is_opposite_deeper([to_first, to_last], [first, last])
            } else {
                is_opposite_deeper([to_last, to_first], [last, first])
            };
            if is_first {
                (true, first, inner_edge(first) - to_first)
            } else {
                (false, last, inner_edge(last) - to_last)
            }
        };
        let (is_left, side_width, side_depth) = nearest(0, is_left, widths.left, widths.right);
        let (is_top, flat_width, flat_depth) = nearest(1, is_top, widths.top, widths.bottom);
        // The side whose border the pixel is deeper in.
        let is_horizontal = if cfg!(gpui_overlapping_borders) {
            side_depth < flat_depth
        } else {
            // The original shader chooses by distance to the outer edge.
            from_middle[0] < from_middle[1]
        };
        let side = match (is_horizontal, is_left, is_top) {
            (true, _, true) => BoxSide::Top,
            (true, _, false) => BoxSide::Bottom,
            (false, true, _) => BoxSide::Left,
            (false, false, _) => BoxSide::Right,
        };
        let (position, velocity, length) = if self.is_rounded {
            let (position, velocity) =
                self.position_around(point, from_center, from_middle, radius, side);
            (position, velocity, self.starts.end)
        } else {
            let (axis, width) = if is_horizontal {
                (0, flat_width)
            } else {
                (1, side_width)
            };
            let width = if cfg!(gpui_overlapping_borders) {
                width
            } else if is_horizontal {
                widths.top.max(widths.bottom)
            } else {
                widths.left.max(widths.right)
            };
            if width == 0.0 {
                return 0.0;
            }
            let velocity = 1.0 / 3.0 / width;
            // A side ends with a dash and not with a gap.
            (
                point[axis] * velocity,
                velocity,
                self.size[axis] * velocity - DASH,
            )
        };
        let period = if length >= 1.0 {
            length / length.floor()
        } else if !self.is_rounded && length > DASH {
            // The gap between the dashes at the ends is shorter than usual.
            length
        } else {
            return 1.0;
        };
        let centered = (position + period / 2.0 - DASH / 2.0) % period - period / 2.0;
        let distance = centered.abs() - DASH / 2.0;
        if velocity == 0.0 {
            // There is no border on this side or corner itself. A wide one of the opposite side
            // covers it, or its edge is soft.
            return if distance < 0.0 { 1.0 } else { 0.0 };
        }
        (0.5 - distance / velocity).clamp(0.0, 1.0)
    }

    fn position_around(
        &self,
        point: [f32; 2],
        from_center: [f32; 2],
        from_middle: [f32; 2],
        radius: f32,
        side: BoxSide,
    ) -> (f32, f32) {
        let Self {
            radii,
            sides,
            corners,
            starts,
            ..
        } = self;
        let (is_left, is_top) = (from_center[0] < 0.0, from_center[1] < 0.0);
        if from_middle[0] >= 0.0 && from_middle[1] >= 0.0 {
            // The angle grows clockwise in the bottom right and the top left corner.
            let arc = from_middle[1].atan2(from_middle[0]) * radius;
            return match (is_left, is_top) {
                (false, true) => (starts.right - arc * corners.top_right, corners.top_right),
                (false, false) => (
                    starts.bottom_right + arc * corners.bottom_right,
                    corners.bottom_right,
                ),
                (true, false) => (starts.left - arc * corners.bottom_left, corners.bottom_left),
                (true, true) => (starts.top_left + arc * corners.top_left, corners.top_left),
            };
        }
        match side {
            BoxSide::Top => ((point[0] - radii.top_left) * sides.top, sides.top),
            BoxSide::Bottom => (
                starts.bottom_left - (point[0] - radii.bottom_left) * sides.bottom,
                sides.bottom,
            ),
            BoxSide::Left => (
                starts.top_left - (point[1] - radii.top_left) * sides.left,
                sides.left,
            ),
            BoxSide::Right => (
                starts.right + (point[1] - radii.top_right) * sides.right,
                sides.right,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Background, ScaledPixels, point, rgba, size};

    #[test]
    fn clipped_borders_match_painting_one_row_at_a_time() {
        let bounds = Bounds::new(
            point(ScaledPixels(1.25), ScaledPixels(2.5)),
            size(ScaledPixels(39.5), ScaledPixels(70.25)),
        );
        let mut shapes = Shapes::default();
        let color = Background::from(rgba(0x349e4c85));
        let gradient = gpui::linear_gradient(
            180.,
            gpui::linear_color_stop(rgba(0x349e4cff), 0.),
            gpui::linear_color_stop(rgba(0xb9307fff), 1.),
        );
        for (border_style, background) in [
            (BorderStyle::Solid, color),
            (BorderStyle::Solid, gradient),
            (BorderStyle::Dashed, color),
        ] {
            for left in [0, 5, 21] {
                let area = DamageRegion {
                    left,
                    top: 4,
                    right: 44,
                    bottom: 71,
                };
                let quad = Quad {
                    bounds,
                    content_mask: gpui::ContentMask { bounds },
                    border_style,
                    corner_radii: Corners {
                        top_left: ScaledPixels(7.),
                        top_right: ScaledPixels(3.),
                        bottom_left: ScaledPixels(1.),
                        bottom_right: ScaledPixels(14.),
                    },
                    border_widths: Edges {
                        top: ScaledPixels(2.),
                        right: ScaledPixels(1.5),
                        bottom: ScaledPixels(5.),
                        left: ScaledPixels(1.),
                    },
                    border_color: rgba(0xb32233a1).into(),
                    background,
                    ..Quad::default()
                };
                let mut expected = vec![0xffaabbcc; 44 * 74];
                let mut actual = expected.clone();
                let mut paint = |pixels: &mut [u32], region| {
                    draw(
                        &quad,
                        &mut shapes,
                        &mut Strips::default(),
                        &mut Ramps::default(),
                        &mut Canvas::new(pixels, 44, 74),
                        region,
                    )
                };
                for y in area.top..area.bottom {
                    paint(
                        &mut expected,
                        DamageRegion {
                            top: y,
                            bottom: y + 1,
                            ..area
                        },
                    );
                }
                paint(&mut actual, area);
                assert_eq!(actual, expected);
                if border_style == BorderStyle::Dashed {
                    // Row 4 is in the border at the top, and no corner reaches these columns.
                    let top_border = &actual[4 * 44 + 24..][..12];
                    assert!(top_border.iter().any(|pixel| *pixel != top_border[0]));
                }
            }
        }
    }

    #[test]
    fn opaque_part_and_covers_opaquely_are_exact_and_never_over_cull() {
        const SIDE: usize = 160;
        let region = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        let bounds = Bounds::new(
            point(ScaledPixels(10.25), ScaledPixels(12.75)),
            size(ScaledPixels(100.5), ScaledPixels(80.5)),
        );
        let mask = gpui::ContentMask { bounds };
        let gradient = gpui::linear_gradient(
            45.0,
            gpui::linear_color_stop(rgba(0x2244_66ff), 0.0),
            gpui::linear_color_stop(rgba(0x88aa_ccff), 1.0),
        );

        let verify_opaque_pixels = |quad: &Quad, opaque: DamageRegion| {
            let mut shapes = Shapes::default();
            let mut over_black = vec![0x0000_0000u32; SIDE * SIDE];
            let mut over_white = vec![0xffff_ffffu32; SIDE * SIDE];
            for pixels in [&mut over_black, &mut over_white] {
                draw(
                    quad,
                    &mut shapes,
                    &mut Strips::default(),
                    &mut Ramps::default(),
                    &mut Canvas::new(pixels, SIDE, SIDE),
                    region,
                );
            }
            assert!(!opaque.is_empty());
            for y in opaque.top..opaque.bottom {
                for x in opaque.left..opaque.right {
                    let idx = y as usize * SIDE + x as usize;
                    assert_eq!(
                        over_black[idx], over_white[idx],
                        "pixel ({x}, {y}) inside opaque_part {opaque:?} depended on background"
                    );
                }
            }
        };

        // Sharp unbordered opaque solid quad covers every pixel of `covered`.
        let sharp_solid = Quad {
            bounds,
            content_mask: mask,
            background: Background::from(rgba(0x1122_33ff)),
            ..Quad::default()
        };
        let cov = covered(&bounds, &mask, region);
        assert_eq!(opaque_part(&sharp_solid, region), Some(cov));
        assert!(covers_opaquely(&sharp_solid, cov));
        verify_opaque_pixels(&sharp_solid, cov);

        // Sharp bordered opaque quads (solid, translucent border, dashed border, single-side
        // divider) cover `ceil(left)..floor(right)` x `ceil(top)..floor(bottom)` completely.
        let expected_inner = DamageRegion {
            left: 11,
            top: 13,
            right: 110,
            bottom: 93,
        };
        for (border_widths, border_color, border_style, background) in [
            (
                Edges::all(ScaledPixels(2.0)),
                rgba(0xff00_00ff).into(),
                BorderStyle::Solid,
                Background::from(rgba(0x1122_33ff)),
            ),
            (
                Edges::all(ScaledPixels(3.0)),
                rgba(0xff00_0066).into(),
                BorderStyle::Solid,
                Background::from(rgba(0x1122_33ff)),
            ),
            (
                Edges::all(ScaledPixels(3.0)),
                rgba(0x00ff_00aa).into(),
                BorderStyle::Dashed,
                Background::from(rgba(0x1122_33ff)),
            ),
            (
                Edges {
                    right: ScaledPixels(1.0),
                    ..Edges::default()
                },
                rgba(0x0e16_21ff).into(),
                BorderStyle::Solid,
                gradient,
            ),
        ] {
            let quad = Quad {
                bounds,
                content_mask: mask,
                background,
                border_widths,
                border_color,
                border_style,
                ..Quad::default()
            };
            assert_eq!(opaque_part(&quad, region), Some(expected_inner));
            assert!(covers_opaquely(&quad, expected_inner));
            assert!(!covers_opaquely(&quad, cov));
            verify_opaque_pixels(&quad, expected_inner);
        }

        // Integer-aligned bordered sidebar panel covers its exact bounds with zero slivers.
        let sidebar_bounds = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(64.0), ScaledPixels(120.0)),
        );
        let sidebar_region = DamageRegion {
            left: 0,
            top: 0,
            right: 64,
            bottom: 120,
        };
        let sidebar = Quad {
            bounds: sidebar_bounds,
            content_mask: gpui::ContentMask {
                bounds: sidebar_bounds,
            },
            background: Background::from(rgba(0x1721_2bff)),
            border_widths: Edges {
                right: ScaledPixels(1.0),
                ..Edges::default()
            },
            border_color: rgba(0x0e16_2180).into(),
            ..Quad::default()
        };
        assert_eq!(opaque_part(&sidebar, region), Some(sidebar_region));
        assert!(covers_opaquely(&sidebar, sidebar_region));
        verify_opaque_pixels(&sidebar, sidebar_region);

        // Rounded and negative-radius quads stay conservative and never over-cull.
        for radius in [12.0, -8.0] {
            let quad = Quad {
                bounds,
                content_mask: mask,
                background: Background::from(rgba(0x1122_33ff)),
                corner_radii: Corners::all(ScaledPixels(radius)),
                ..Quad::default()
            };
            let opaque = opaque_part(&quad, region).expect("large opaque rounded quad");
            assert!(!covers_opaquely(&quad, opaque));
            verify_opaque_pixels(&quad, opaque);
        }

        // Non-opaque, patterned, and small quads return None / false.
        let translucent = Quad {
            bounds,
            content_mask: mask,
            background: Background::from(rgba(0x1122_33fe)),
            ..Quad::default()
        };
        assert_eq!(opaque_part(&translucent, region), None);
        assert!(!covers_opaquely(&translucent, expected_inner));

        let pattern = Quad {
            bounds,
            content_mask: mask,
            background: gpui::pattern_slash(rgba(0xffff_ffff), 2.0, 2.0),
            ..Quad::default()
        };
        assert_eq!(opaque_part(&pattern, region), None);
        assert!(!covers_opaquely(&pattern, expected_inner));

        let small_bounds = Bounds::new(
            point(ScaledPixels(10.0), ScaledPixels(10.0)),
            size(ScaledPixels(10.0), ScaledPixels(10.0)),
        );
        let small_area = DamageRegion {
            left: 10,
            top: 10,
            right: 20,
            bottom: 20,
        };
        let small = Quad {
            bounds: small_bounds,
            content_mask: gpui::ContentMask {
                bounds: small_bounds,
            },
            background: Background::from(rgba(0x1122_33ff)),
            ..Quad::default()
        };
        assert_eq!(opaque_part(&small, region), None);
        assert!(covers_opaquely(&small, small_area));
        let clipped_small = Quad {
            content_mask: mask,
            ..small
        };
        assert!(!covers_opaquely(&clipped_small, small_area));
    }

    #[test]
    fn fast_bordered_quad_paths_match_frame_blend_bit_for_bit() {
        use gpui::{Background, point, rgba, size};

        const W: usize = 96;
        const H: usize = 72;
        let full = DamageRegion {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        let mask = gpui::ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(W as f32), ScaledPixels(H as f32)),
            ),
        };
        let backdrop: Vec<u32> = (0..W * H)
            .map(|i| 0xff00_0000 | ((i as u32).wrapping_mul(0x9e37_79b9) & 0x00ff_ffff))
            .collect();

        let reference_draw = |quad: &Quad, region: DamageRegion| {
            let mut pixels = backdrop.clone();
            let mut canvas = Canvas::new(&mut pixels, W, H);
            let mut shapes = Shapes::default();
            let mut strips = Strips::default();
            let mut ramps = Ramps::default();
            let whole = covered(&quad.bounds, &quad.content_mask, region);
            let area = canvas.cut(whole);
            if !area.is_empty() {
                let shape = shapes.get(
                    &quad.bounds,
                    &quad.corner_radii,
                    crate::corner::curve!(quad),
                    StraightEdges::Hard,
                    Some(&quad.border_widths),
                );
                let mut paint = BackgroundPaint::new(
                    &quad.background,
                    &quad.bounds,
                    whole,
                    &mut strips,
                    &mut ramps,
                );
                let frame = Frame::new(quad, shape);
                // Force every row through the general single-row `Frame::blend` path.
                for y in area.top..area.bottom {
                    let Row { sides, middles } = frame.shape.row(y, &area);
                    for Side { x, whole, border } in sides {
                        if !whole.is_empty() {
                            let covers = whole
                                .iter()
                                .zip(border)
                                .map(|(&whole, &border)| Cover { whole, border });
                            frame.blend(&mut paint, &mut canvas, x, y, covers);
                        }
                    }
                    for Middle { columns, cover } in middles {
                        if columns.is_empty() {
                            continue;
                        }
                        let x = columns.start;
                        let wash = if frame.dashes.is_some() && cover.border > 0.0 {
                            None
                        } else {
                            frame.wash(cover, &paint)
                        };
                        if let Some(wash) = &wash {
                            wash.blend(&mut canvas.pixels_from(x, y)[..columns.len()]);
                        } else {
                            frame.blend(
                                &mut paint,
                                &mut canvas,
                                x,
                                y,
                                std::iter::repeat_n(cover, columns.len()),
                            );
                        }
                    }
                }
            }
            pixels
        };

        let cases = [
            // Whole-pixel sharp opaque bordered (hits `draw_whole_sharp_bordered`).
            Quad {
                bounds: Bounds::new(
                    point(ScaledPixels(6.0), ScaledPixels(5.0)),
                    size(ScaledPixels(70.0), ScaledPixels(54.0)),
                ),
                content_mask: mask,
                background: Background::from(rgba(0x1f2b_3aff)),
                border_widths: Edges::all(ScaledPixels(1.0)),
                border_color: rgba(0x3a4d_63ff).into(),
                border_style: BorderStyle::Solid,
                ..Quad::default()
            },
            // Translucent bg + asymmetric whole borders (sidebar-like).
            Quad {
                bounds: Bounds::new(
                    point(ScaledPixels(4.0), ScaledPixels(4.0)),
                    size(ScaledPixels(60.0), ScaledPixels(50.0)),
                ),
                content_mask: mask,
                background: Background::from(rgba(0x1f2b_3a80)),
                border_widths: Edges {
                    top: ScaledPixels(2.0),
                    right: ScaledPixels(1.0),
                    bottom: ScaledPixels(0.0),
                    left: ScaledPixels(3.0),
                },
                border_color: rgba(0x88aa_ccff).into(),
                border_style: BorderStyle::Solid,
                ..Quad::default()
            },
            // Wide single-side border exceeding half width (must fall back safely).
            Quad {
                bounds: Bounds::new(
                    point(ScaledPixels(10.0), ScaledPixels(10.0)),
                    size(ScaledPixels(20.0), ScaledPixels(20.0)),
                ),
                content_mask: mask,
                background: Background::from(rgba(0x2233_44ff)),
                border_widths: Edges {
                    left: ScaledPixels(16.0),
                    ..Edges::default()
                },
                border_color: rgba(0xff44_22ff).into(),
                border_style: BorderStyle::Solid,
                ..Quad::default()
            },
            // Rounded opaque border + opaque bg (hits `blend_solid_rows`, `blend_solid_short`,
            // `halves_match`, and opaque-interior fast path).
            Quad {
                bounds: Bounds::new(
                    point(ScaledPixels(8.0), ScaledPixels(6.0)),
                    size(ScaledPixels(72.0), ScaledPixels(56.0)),
                ),
                content_mask: mask,
                background: Background::from(rgba(0x2b52_78ff)),
                corner_radii: Corners::all(ScaledPixels(12.0)),
                border_widths: Edges::all(ScaledPixels(1.0)),
                border_color: rgba(0x5577_99ff).into(),
                border_style: BorderStyle::Solid,
                ..Quad::default()
            },
            // Rounded translucent border + translucent bg.
            Quad {
                bounds: Bounds::new(
                    point(ScaledPixels(9.5), ScaledPixels(7.25)),
                    size(ScaledPixels(68.0), ScaledPixels(52.0)),
                ),
                content_mask: mask,
                background: Background::from(rgba(0x2b52_7899)),
                corner_radii: Corners::all(ScaledPixels(10.0)),
                border_widths: Edges::all(ScaledPixels(1.5)),
                border_color: rgba(0xeecc_8888).into(),
                border_style: BorderStyle::Solid,
                ..Quad::default()
            },
        ];

        let clips = [
            full,
            DamageRegion {
                left: 12,
                top: 9,
                right: 68,
                bottom: 51,
            },
            DamageRegion {
                left: 0,
                top: 0,
                right: 16,
                bottom: 18,
            },
        ];

        for (case_idx, quad) in cases.iter().enumerate() {
            for &clip in &clips {
                let mut got = backdrop.clone();
                let mut shapes = Shapes::default();
                let mut strips = Strips::default();
                let mut ramps = Ramps::default();
                draw(
                    quad,
                    &mut shapes,
                    &mut strips,
                    &mut ramps,
                    &mut Canvas::new(&mut got, W, H).limited(clip),
                    full,
                );
                let expected = reference_draw(quad, clip);
                assert_eq!(got, expected, "case {case_idx} clip {clip:?}");
            }
        }
    }
}
