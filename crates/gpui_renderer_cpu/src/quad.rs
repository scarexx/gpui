use std::f32::consts::FRAC_PI_2;

use crate::DamageRegion;
use gpui::{BackgroundKind, BorderStyle, Bounds, Corners, Edges, Quad};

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
    if !has_border
        && quad.corner_radii == Corners::default()
        && let Some(color) = quad.background.as_solid()
    {
        let wash = Wash::new(blend::color(color));
        for (_, row) in canvas.rows(area) {
            wash.blend(row);
        }
        return;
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
            for rows in [top, bottom.clone()] {
                if !rows.is_empty() {
                    self.draw_rows(paint, canvas, &area, rows);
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
}
