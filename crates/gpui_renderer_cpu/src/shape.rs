//! Boxes with rounded corners and borders.

use std::{ops::Range, rc::Rc};

use crate::DamageRegion;
use crate::corner::CornerCurve;
use gpui::{Bounds, Corners, Edges, ScaledPixels};

use crate::{
    Canvas,
    blend::{four_or_fewer, with_four},
    cache::Cache,
    corner::{Corner, CornerShape, Cover, StraightEdges},
    paint::Paint,
};

/// Finds out how boxes cover their pixels, and remembers their corners.
#[derive(Default)]
pub(crate) struct Shapes {
    corners: Cache<Rc<Corner>, 10, 64>,
}

/// A box on the pixel grid.
pub(crate) struct Shape {
    /// The left and the right corner at the top, and those at the bottom.
    corners: [[Rc<Corner>; 2]; 2],
    /// The grid lines around the box.
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    /// The first column of the right half and the first row of the bottom half.
    middle: [i32; 2],
}

/// The pixels of a row. Near the left and the right edge they differ, and those between them are
/// alike in each half of the box. Without a difference between the halves, the first
/// [`Middle`] has the pixels of both.
pub(crate) struct Row<'a> {
    pub(crate) sides: [Side<'a>; 2],
    pub(crate) middles: [Middle; 2],
}

/// Neighboring pixels that a box covers differently.
pub(crate) struct Side<'a> {
    pub(crate) x: i32,
    /// How much of each pixel the box covers.
    pub(crate) whole: &'a [f32],
    /// How much of each pixel the border covers.
    pub(crate) border: &'a [f32],
}

/// Neighboring pixels that a box covers alike.
pub(crate) struct Middle {
    pub(crate) columns: Range<i32>,
    pub(crate) cover: Cover,
}

impl Row<'_> {
    /// A row above or below the box.
    fn outside(area: &DamageRegion) -> Self {
        let nothing = Cover::default();
        Self {
            sides: [area.left, area.right].map(|x| Side {
                x,
                whole: &[],
                border: &[],
            }),
            middles: [area.left..area.right, area.right..area.right].map(|columns| Middle {
                columns,
                cover: nothing,
            }),
        }
    }

    /// Whether the row shows nothing but what is inside the box.
    fn is_plain(&self) -> bool {
        let inside = Cover {
            whole: 1.0,
            border: 0.0,
        };
        self.sides.iter().all(|side| side.whole.is_empty())
            && self
                .middles
                .iter()
                .all(|middle| middle.columns.is_empty() || middle.cover == inside)
    }
}

impl Shapes {
    pub(crate) fn get(
        &mut self,
        bounds: &Bounds<ScaledPixels>,
        radii: &Corners<ScaledPixels>,
        curve: CornerCurve,
        edges: StraightEdges,
        border: Option<&Edges<ScaledPixels>>,
    ) -> Shape {
        let [left, top] = [bounds.origin.x.as_f32(), bounds.origin.y.as_f32()];
        let size = [bounds.size.width.as_f32(), bounds.size.height.as_f32()];
        let half_size = size.map(|length| length / 2.0);
        let (right, bottom) = (left + size[0], top + size[1]);
        let has_border = border.is_some();
        let [border_left, border_top, border_right, border_bottom] = match border {
            Some(widths) => {
                [widths.left, widths.top, widths.right, widths.bottom].map(|width| width.as_f32())
            }
            None => [0.0; 4],
        };
        let shape = |radius: ScaledPixels, [border, opposite]: [[f32; 2]; 2], offset: [f32; 2]| {
            CornerShape {
                radius: radius.as_f32(),
                curve,
                edges,
                border,
                opposite,
                has_border,
                offset,
                half_size,
            }
            .simplified()
        };
        let lines = [floor(left), floor(top), ceil(right), ceil(bottom)];
        let offset_left = left - lines[0] as f32;
        let offset_top = top - lines[1] as f32;
        let offset_right = lines[2] as f32 - right;
        let offset_bottom = lines[3] as f32 - bottom;
        let middle = [
            ceil(left + half_size[0] - 0.5),
            ceil(top + half_size[1] - 0.5),
        ];
        if radii.top_left == radii.top_right
            && radii.top_left == radii.bottom_left
            && radii.top_left == radii.bottom_right
            && border_left == border_right
            && border_top == border_bottom
            && offset_left == offset_right
            && offset_top == offset_bottom
        {
            let corner_shape = shape(
                radii.top_left,
                [[border_left, border_top], [border_right, border_bottom]],
                [offset_left, offset_top],
            );
            let corner = self
                .corners
                .get(corner_shape.key(), || Rc::new(Corner::new(&corner_shape)))
                .clone();
            return Shape {
                corners: [[corner.clone(), corner.clone()], [corner.clone(), corner]],
                left: lines[0],
                top: lines[1],
                right: lines[2],
                bottom: lines[3],
                middle,
            };
        }
        let corner_shapes = [
            shape(
                radii.top_left,
                [[border_left, border_top], [border_right, border_bottom]],
                [offset_left, offset_top],
            ),
            shape(
                radii.top_right,
                [[border_right, border_top], [border_left, border_bottom]],
                [offset_right, offset_top],
            ),
            shape(
                radii.bottom_left,
                [[border_left, border_bottom], [border_right, border_top]],
                [offset_left, offset_bottom],
            ),
            shape(
                radii.bottom_right,
                [[border_right, border_bottom], [border_left, border_top]],
                [offset_right, offset_bottom],
            ),
        ];
        let mut get = |shape: &CornerShape| {
            let corner = self
                .corners
                .get(shape.key(), || Rc::new(Corner::new(shape)));
            corner.clone()
        };
        let first = get(&corner_shapes[0]);
        // Usually all corners are the same.
        let mut other = |index: usize| {
            if corner_shapes[index] == corner_shapes[0] {
                first.clone()
            } else {
                get(&corner_shapes[index])
            }
        };
        Shape {
            corners: [[first.clone(), other(1)], [other(2), other(3)]],
            left: lines[0],
            top: lines[1],
            right: lines[2],
            bottom: lines[3],
            middle,
        }
    }
}

impl Shape {
    /// Fills the part of the box that is in `area`.
    pub(crate) fn fill(&self, paint: &mut impl Paint, canvas: &mut Canvas<'_>, area: DamageRegion) {
        let plain = self.plain_rows(&area);
        let draw = |rows: Range<i32>, paint: &mut _, canvas: &mut Canvas<'_>| {
            for y in rows {
                self.fill_row(paint, canvas, &area, y);
            }
        };
        draw(area.top..plain.start, paint, canvas);
        let inside = DamageRegion {
            top: plain.start,
            bottom: plain.end,
            ..area
        };
        for (y, row) in canvas.rows(inside) {
            paint.fill(row, area.left, y);
        }
        draw(plain.end..area.bottom, paint, canvas);
    }

    fn fill_row(
        &self,
        paint: &mut impl Paint,
        canvas: &mut Canvas<'_>,
        area: &DamageRegion,
        y: i32,
    ) {
        let Row { sides, middles } = self.row(y, area);
        for Side { x, whole, .. } in sides {
            for (x, coverage) in (x..).step_by(4).zip(whole.chunks(4)) {
                with_four(canvas.pixels_from(x, y), 0, |pixels| {
                    paint.cover(pixels, x, y, &four_or_fewer(coverage));
                });
            }
        }
        for Middle { columns, cover } in middles {
            if columns.is_empty() || cover.whole == 0.0 {
                continue;
            }
            let row = canvas.pixels_from(columns.start, y);
            if cover.whole == 1.0 {
                paint.fill(&mut row[..columns.len()], columns.start, y);
            } else {
                paint.fill_uniform(&mut row[..columns.len()], columns.start, y, cover.whole);
            }
        }
    }

    pub(crate) fn straight_rows(&self, area: &DamageRegion) -> [Range<i32>; 2] {
        let [top, bottom] = &self.corners;
        let height = |[left, right]: &[Rc<Corner>; 2]| left.height().max(right.height());
        let start = self.top + height(top);
        let end = self.bottom - height(bottom);
        let start = start.min(self.middle[1]).max(area.top).min(area.bottom);
        let end = end.max(self.middle[1]).max(start).min(area.bottom);
        let center = self.middle[1].clamp(start, end);
        [start..center, center..end]
    }

    /// Whether the top and bottom halves share identical corners, so their straight rows match.
    pub(crate) fn halves_match(&self) -> bool {
        let [top, bottom] = &self.corners;
        Rc::ptr_eq(&top[0], &bottom[0]) && Rc::ptr_eq(&top[1], &bottom[1])
    }

    /// The rows of `area` that show nothing but what is inside the box.
    pub(crate) fn plain_rows(&self, area: &DamageRegion) -> Range<i32> {
        let [top, bottom] = self.straight_rows(area);
        let (start, end) = (top.start, bottom.end);
        let is_plain = |row| self.row(row, area).is_plain();
        // The corners at the bottom can cover the sides differently than those at the top.
        if start < end && is_plain(start) && is_plain(end - 1) {
            start..end
        } else {
            start..start
        }
    }

    /// Row `y` between the left and the right edge of `area`.
    pub(crate) fn row(&self, y: i32, area: &DamageRegion) -> Row<'_> {
        let [top, bottom] = &self.corners;
        let ([left, right], row) = if y < self.middle[1] {
            (top, y - self.top)
        } else {
            (bottom, self.bottom - 1 - y)
        };
        let Ok(row) = u32::try_from(row) else {
            return Row::outside(area);
        };
        // Each half of the row only depends on the corner on its side.
        let middle = self.middle[0].clamp(area.left, area.right);
        let (left_row, right_row) = (left.row(row), right.row(row));
        let left_pixels = self.left + left_row.start..self.left + left_row.end;
        let right_pixels = self.right - right_row.end..self.right - right_row.start;
        // What is visible of the pixels on a side, and which of them that is.
        let cut = |pixels: Range<i32>, within: Range<i32>| {
            let start = pixels.start.clamp(within.start, within.end);
            let end = pixels.end.clamp(start, within.end);
            let first = (start - pixels.start).max(0) as usize;
            let part = first..first + (end - start) as usize;
            (start..end, if part.is_empty() { 0..0 } else { part })
        };
        let left_covers = left.covers(left_row, false);
        let right_covers = right.covers(right_row, true);
        let (left_cut, left_part) = cut(left_pixels, area.left..middle);
        let (right_cut, right_part) = cut(right_pixels, middle..area.right);
        // Where the halves meet.
        let seam = if left_row.middle == right_row.middle {
            right_cut.start
        } else {
            middle
        };
        Row {
            middles: [
                Middle {
                    columns: left_cut.end..seam,
                    cover: left_row.middle,
                },
                Middle {
                    columns: seam..right_cut.start,
                    cover: right_row.middle,
                },
            ],
            sides: [
                Side {
                    x: left_cut.start,
                    whole: &left_covers.0[left_part.clone()],
                    border: &left_covers.1[left_part],
                },
                Side {
                    x: right_cut.start,
                    whole: &right_covers.0[right_part.clone()],
                    border: &right_covers.1[right_part],
                },
            ],
        }
    }
}

/// Like [`f32::ceil`] without a call into the math library.
pub(crate) fn ceil(value: f32) -> i32 {
    let whole = value as i32;
    whole.saturating_add(i32::from((whole as f32) < value))
}

/// Like [`f32::floor`] without a call into the math library.
pub(crate) fn floor(value: f32) -> i32 {
    let whole = value as i32;
    whole.saturating_sub(i32::from((whole as f32) > value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{point, size};

    #[test]
    fn all_plain_rows_are_plain() {
        let everything = DamageRegion {
            left: 0,
            top: 0,
            right: 64,
            bottom: 64,
        };
        let radii = [0.4, 1.0, 6.9, 12.5].map(ScaledPixels);
        let mut shapes = Shapes::default();
        let curves = [CornerCurve::Circular, CornerCurve::Continuous];
        for (above, below) in radii
            .iter()
            .flat_map(|a| radii.iter().map(move |b| (*a, *b)))
        {
            for (step, curve) in (0..160).flat_map(|step| curves.map(|curve| (step, curve))) {
                let bounds = Bounds {
                    origin: point((8.0 + step as f32 / 80.0).into(), 4.0.into()),
                    size: size(40.0.into(), 48.0.into()),
                };
                let radii = Corners {
                    top_left: above,
                    top_right: above,
                    bottom_left: below,
                    bottom_right: below,
                };
                let edges = StraightEdges::Soft;
                let shape = shapes.get(&bounds, &radii, curve, edges, None);
                let mask = gpui::ContentMask { bounds };
                let area = crate::renderer::covered(&bounds, &mask, everything);
                for y in shape.plain_rows(&area) {
                    assert!(
                        shape.row(y, &area).is_plain(),
                        "row {y} of {bounds:?} with {radii:?}"
                    );
                }
            }
        }
    }
}
