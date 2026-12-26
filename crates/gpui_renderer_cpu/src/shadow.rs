use std::{cell::OnceCell, ops::Range, rc::Rc};

use crate::DamageRegion;
use crate::corner::CornerCurve;
use gpui::Shadow;

use crate::{
    Canvas,
    blend::{self, Channels, Color, Layer, Layers, Pattern, Wash, upper_half},
    cache::{Cache, Key},
    corner::{Cover, StraightEdges},
    paint::BackgroundPaint,
    renderer::covered,
    shape::{Middle, Row, Shape, Shapes, Side, ceil, floor},
};

/// Draws shadows, and remembers the corners of blurred boxes.
#[derive(Default)]
pub(crate) struct Shadows {
    corners: BlurredCorners,
    /// Memory for the strengths in a row, where `u16::MAX` is the full color of the shadow.
    strengths: Vec<u16>,
    /// Memory for the colors in a straight row of a blurred box, on both sides of its middle.
    sides: [Layers; 2],
}

type BlurredCorners = Cache<Rc<BlurredCorner>, 7, 64>;

/// What an inset shadow leaves out.
enum Hole {
    Sharp(Shape),
    Blurred(BlurredBox),
}

impl Shadows {
    /// Draws the part of `shadow` in `region`. Only a blurred one that is not inset leaves out
    /// `hidden` pixels.
    pub(crate) fn draw(
        &mut self,
        shadow: &Shadow,
        hidden: DamageRegion,
        shapes: &mut Shapes,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
    ) {
        let area = covered(&shadow.bounds, &shadow.content_mask, region);
        let color = blend::color(shadow.color);
        if area.is_empty() || color[3] == 0.0 {
            return;
        }
        let is_blurred = shadow.blur_radius.as_f32() != 0.0;
        let is_inset = shadow.inset.as_bool();
        let curve = crate::corner::curve!(shadow);
        let mut shape = |bounds, radii| shapes.get(bounds, radii, curve, StraightEdges::Soft, None);
        if !is_blurred && !is_inset {
            let shape = shape(&shadow.shape_bounds, &shadow.shape_corner_radii);
            shape.fill(&mut BackgroundPaint::solid(shadow.color), canvas, area);
            return;
        }
        self.strengths.resize((area.right - area.left) as usize, 0);
        if !is_inset {
            let blurred = BlurredBox::new(shadow, &mut self.corners);
            let (strengths, sides) = (&mut self.strengths, &mut self.sides);
            blurred.fill(color, strengths, sides, canvas, area, hidden);
            return;
        }
        let hole = if is_blurred {
            Hole::Blurred(BlurredBox::new(shadow, &mut self.corners))
        } else {
            Hole::Sharp(shape(&shadow.shape_bounds, &shadow.shape_corner_radii))
        };
        let element = shape(&shadow.bounds, &shadow.corner_radii);
        hole.fill_around(&element, color, &mut self.strengths, canvas, area);
    }
}

impl Hole {
    /// Fills what the hole leaves of `element`.
    fn fill_around(
        &self,
        element: &Shape,
        color: Color,
        strengths: &mut [u16],
        canvas: &mut Canvas<'_>,
        area: DamageRegion,
    ) {
        let ink = Ink::new(color);
        let straight = match self {
            Self::Sharp(hole) => hole.straight_rows(&area),
            Self::Blurred(hole) => hole.straight_rows(&area),
        };
        let element_straight = element.straight_rows(&area);
        let mut y = area.top;
        while y < area.bottom {
            match self {
                Self::Sharp(hole) => {
                    strengths.fill(u16::MAX);
                    weaken(strengths, hole, &area, y, |cover| 1.0 - cover);
                }
                Self::Blurred(hole) => {
                    hole.write_row(y, &area, strengths);
                    for strength in &mut *strengths {
                        *strength = !*strength;
                    }
                }
            }
            weaken(strengths, element, &area, y, |cover| cover);
            ink.blend(canvas.pixels_from(area.left, y), strengths);
            let end = |halves: &[Range<i32>; 2]| {
                halves
                    .iter()
                    .find(|rows| rows.contains(&y))
                    .map_or(y + 1, |rows| rows.end)
            };
            let until = end(&straight).min(end(&element_straight));
            y += 1;
            if y < until {
                let middle = strengths.len() / 2;
                let left = strengths[..middle]
                    .iter()
                    .rposition(|&strength| strength != 0)
                    .map_or(0, |i| i + 1);
                let right = strengths[middle..]
                    .iter()
                    .position(|&strength| strength != 0)
                    .map_or(strengths.len(), |i| i + middle);
                for row in y..until {
                    let pixels = canvas.pixels_from(area.left, row);
                    ink.blend(pixels, &strengths[..left]);
                    ink.blend(&mut pixels[right..], &strengths[right..]);
                }
                y = until;
            }
        }
    }
}

/// Multiplies strengths by a factor that depends on how much of each pixel `shape` covers.
fn weaken(
    strengths: &mut [u16],
    shape: &Shape,
    area: &DamageRegion,
    y: i32,
    factor: impl Fn(f32) -> f32,
) {
    let from = |x: i32| (x - area.left) as usize;
    let weaken = |strength: &mut u16, cover: f32| {
        *strength = (f32::from(*strength) * factor(cover)) as u16;
    };
    let Row { sides, middles } = shape.row(y, area);
    let [left, right] = &sides;
    let nothing = |columns| Middle {
        columns,
        cover: Cover::default(),
    };
    let outside = [
        nothing(area.left..left.x),
        nothing(right.x + right.whole.len() as i32..area.right),
    ];
    for Middle { columns, cover } in middles.into_iter().chain(outside) {
        if factor(cover.whole) != 1.0 {
            for strength in &mut strengths[from(columns.start)..from(columns.end)] {
                weaken(strength, cover.whole);
            }
        }
    }
    for Side { x, whole, .. } in sides {
        for (strength, cover) in strengths[from(x)..].iter_mut().zip(whole) {
            weaken(strength, *cover);
        }
    }
}

/// The color of a shadow, ready to be blended.
struct Ink {
    color: Color,
    channels: Channels,
    /// The weight of the full strength.
    weight: u16,
}

impl Ink {
    fn new(color: Color) -> Self {
        Self {
            color,
            channels: blend::channels(color),
            weight: blend::weight(color[3]),
        }
    }

    /// Blends the color over as many pixels as there are strengths.
    fn blend(&self, pixels: &mut [u32], strengths: &[u16]) {
        blend::blend_mask(pixels, self.channels, strengths, |strength| {
            upper_half(strength, self.weight)
        });
    }
}

/// Raph Levien's approximation of a blurred box with rounded corners. See
/// `prepare_blurred_rounded_rect` in the shaders of `gpui_renderer_wgpu`.
struct BlurredBox {
    /// The left and the right corner at the top, and those at the bottom.
    corners: [[PlacedCorner; 2]; 2],
    /// The first column of the right half and the first row of the bottom half.
    middle: [i32; 2],
}

/// A corner on the pixel grid.
struct PlacedCorner {
    corner: Rc<BlurredCorner>,
    /// The first column and row, seen from the middle of the box, where the corner bends.
    bend: [i32; 2],
    is_right: bool,
}

/// A row of a blurred box, on the left and on the right of its middle.
struct BlurredRow<'a> {
    /// The corner on each side, and which row of it this is.
    corners: [(&'a PlacedCorner, i32); 2],
    /// The columns on each side where the strength changes. It is the same between them and the
    /// middle.
    changing: [Range<i32>; 2],
    /// The first column of the right half.
    middle: i32,
}

/// The strengths around a corner. All corners are mirrored to the bottom right.
///
/// Where the corner bends, the strength depends on both coordinates of a pixel. In front of that,
/// it depends on the one that is closer to the edge.
struct BlurredCorner {
    shape: BlurredCornerShape,
    /// How many pixels in front of the bend the strength still changes.
    inner: i32,
    /// How many columns and rows the bend has until nothing is left of the shadow.
    outer: i32,
    /// The strengths next to a straight edge, from `inner` pixels in front of the bend on.
    straight: Vec<u16>,
    /// The strengths in the bend, row by row.
    bent: Vec<u16>,
    /// `straight` and `bent` from right to left, once a corner on the left needs them.
    mirrored: OnceCell<[Vec<u16>; 2]>,
}

/// A bend with more columns than this keeps no strengths. They would take megabytes for each
/// corner, or gigabytes if an app zooms in, and most of such a bend is outside the window.
const MAX_KEPT_COLUMNS: i32 = 1024;

/// Everything that the strengths around a corner depend on.
#[derive(Clone, Copy, PartialEq)]
struct BlurredCornerShape {
    /// How far from the edges the corner begins to bend, which the blur makes more.
    radius: f32,
    exponent: f32,
    peak: f32,
    inverse_scale: f32,
    /// The length of the box's shorter side.
    min_edge: f32,
    /// How far the centers of the first column and row are inside the bend.
    offset: [f32; 2],
}

/// What a [`BlurredBox`] is made of before its corners are looked up.
struct BlurredBoxShape {
    /// The shapes of the corners, where they bend and whether they are on the right.
    corners: [[(BlurredCornerShape, [i32; 2], bool); 2]; 2],
    middle: [i32; 2],
}

/// How far below or above the line where each corner of a blurred shadow begins to bend the first
/// row is. Because of rounding errors, this can change when a shadow moves, even by whole pixels.
#[cfg(gpui_frame_damage)]
pub(crate) fn bends(shadow: &Shadow) -> [f32; 4] {
    let [[a, b], [c, d]] = BlurredBoxShape::new(shadow).corners;
    [a, b, c, d].map(|(shape, ..)| shape.offset[1])
}

impl BlurredBoxShape {
    fn new(shadow: &Shadow) -> Self {
        let scale = (shadow.blur_radius.as_f32() * std::f32::consts::SQRT_2).max(1e-6);
        let inverse_scale = 1.0 / scale;
        let bounds = shadow.shape_bounds;
        let origin = [bounds.origin.x.as_f32(), bounds.origin.y.as_f32()];
        let size = [bounds.size.width.as_f32(), bounds.size.height.as_f32()];
        let min_edge = size[0].min(size[1]);
        let falloff = size.map(|length| (-(0.5 * inverse_scale * length).powi(2)).exp());
        let delta = 1.25 * scale * (falloff[0] - falloff[1]);
        let adjusted_size = [size[0] + delta.min(0.0), size[1] - delta.max(0.0)];
        let longest = adjusted_size[0].max(adjusted_size[1]);
        let center: [f32; 2] = std::array::from_fn(|axis| origin[axis] + size[axis] / 2.0);
        let (bend, round) = match crate::corner::curve!(shadow) {
            CornerCurve::Circular => (1.0, 1.0),
            CornerCurve::Continuous => (0.955, 1.3),
        };
        let place = |radius: f32, is_right: bool, is_bottom: bool| {
            let widen = |radius: f32, blur: f32| {
                let blur = blur * scale;
                (radius * radius + blur * blur).sqrt().min(0.5 * min_edge)
            };
            let widened = widen(radius * round, 2.0);
            // The first pixel past the line where the bend begins, and how far past it is.
            let first = |axis: usize, is_after_middle: bool| {
                let from_center = 0.5 * adjusted_size[axis] - widened;
                let (first, offset) = if is_after_middle {
                    let line = center[axis] + from_center;
                    let first = floor(line - 0.5) + 1;
                    (first, first as f32 + 0.5 - line)
                } else {
                    let line = center[axis] - from_center;
                    let first = ceil(line - 0.5) - 1;
                    (first, line - first as f32 - 0.5)
                };
                // Rounded so that the four corners of a box on whole pixels are the same.
                (first, (offset * 1024.0).round() / 1024.0)
            };
            let (column, offset_x) = first(0, is_right);
            let (row, offset_y) = first(1, is_bottom);
            let shape = BlurredCornerShape {
                radius: widened,
                exponent: 2.0 * widened / widen(radius * bend, 1.15),
                peak: 0.5 * erf(inverse_scale * 0.5 * (longest - 0.5 * radius)),
                inverse_scale,
                // Past this, the opposite edge is too far away to make a difference.
                min_edge: min_edge.min(6.0 * scale),
                offset: [offset_x, offset_y],
            };
            (shape, [column, row], is_right)
        };
        let radii = shadow.shape_corner_radii.map(|radius| radius.as_f32());
        Self {
            corners: [
                [
                    place(radii.top_left, false, false),
                    place(radii.top_right, true, false),
                ],
                [
                    place(radii.bottom_left, false, true),
                    place(radii.bottom_right, true, true),
                ],
            ],
            middle: center.map(|position| ceil(position - 0.5)),
        }
    }
}

impl BlurredBox {
    fn new(shadow: &Shadow, corners: &mut BlurredCorners) -> Self {
        let shape = BlurredBoxShape::new(shadow);
        let first_shape = shape.corners[0][0].0;
        let first = corners
            .get(first_shape.key(), || {
                Rc::new(BlurredCorner::new(first_shape))
            })
            .clone();
        let mut place = |(corner_shape, bend, is_right): (BlurredCornerShape, _, _)| {
            let corner = if corner_shape == first_shape {
                first.clone()
            } else {
                corners
                    .get(corner_shape.key(), || {
                        Rc::new(BlurredCorner::new(corner_shape))
                    })
                    .clone()
            };
            PlacedCorner {
                corner,
                bend,
                is_right,
            }
        };
        Self {
            corners: shape.corners.map(|half| half.map(&mut place)),
            middle: shape.middle,
        }
    }

    /// Fills `area`. This leaves out the `hidden` pixels, except where they are beside the middle.
    fn fill(
        &self,
        color: Color,
        strengths: &mut [u16],
        sides: &mut [Layers; 2],
        canvas: &mut Canvas<'_>,
        area: DamageRegion,
        hidden: DamageRegion,
    ) {
        let ink = Ink::new(color);
        let middle = self.middle[0].clamp(area.left, area.right);
        let is_middle_visible = area.left < middle && middle < area.right;
        let mut last = None;
        for y in area.top..area.bottom {
            // The hidden columns, between those on the left and on the right.
            let gap = if (hidden.top..hidden.bottom).contains(&y) {
                hidden.left..hidden.right
            } else {
                middle..middle
            };
            // The pixels in the middle are not the same in all rows.
            let has_middle = is_middle_visible && gap.is_empty();
            let blurred = self.row(y, &area);
            if has_middle || !blurred.is_straight(&gap) {
                blurred.fill(y, &ink, strengths, canvas, gap);
                continue;
            }
            #[cfg(test)]
            HIDDEN_PIXELS.set(HIDDEN_PIXELS.get() + gap.len());
            let columns = [area.left..gap.start, gap.end..area.right];
            // All straight rows in the same half look the same.
            let row = Some((y >= self.middle[1], gap));
            if row != last {
                self.write_row(y, &area, strengths);
                for (side, columns) in sides.iter_mut().zip(&columns) {
                    let [start, end] =
                        [columns.start, columns.end].map(|x| (x - area.left) as usize);
                    side.replace(color, &strengths[start..end]);
                }
                last = row;
            }
            for (side, columns) in sides.iter().zip(columns) {
                let pixels = canvas.pixels_from(columns.start, y);
                side.blend(&mut pixels[..columns.len()], 0);
            }
        }
    }

    fn row(&self, y: i32, area: &DamageRegion) -> BlurredRow<'_> {
        let corners = self.corners(y);
        let middle = self.middle[0].clamp(area.left, area.right);
        let [(left, left_row), (right, right_row)] = corners;
        BlurredRow {
            corners,
            changing: [
                left.changing(left_row, area.left..middle),
                right.changing(right_row, middle..area.right),
            ],
            middle,
        }
    }

    /// The left and the right corner in the half of row `y`, and which row of them this is.
    fn corners(&self, y: i32) -> [(&PlacedCorner, i32); 2] {
        let is_bottom = y >= self.middle[1];
        let corners = self.corners[usize::from(is_bottom)].each_ref();
        corners.map(|corner| {
            let row = y - corner.bend[1];
            (corner, if is_bottom { row } else { -row })
        })
    }

    fn straight_rows(&self, area: &DamageRegion) -> [Range<i32>; 2] {
        let middle_x = self.middle[0].clamp(area.left, area.right);
        let middle_y = self.middle[1];
        let [top, bottom] = &self.corners;
        let has_left = area.left < middle_x;
        let has_right = middle_x < area.right;
        let row = |[left, right]: &[PlacedCorner; 2]| {
            [
                has_left.then(|| {
                    (
                        left.bend[1],
                        left.corner.straight_max_row(left.bend[0] - (middle_x - 1)),
                    )
                }),
                has_right.then(|| {
                    (
                        right.bend[1],
                        right.corner.straight_max_row(middle_x - right.bend[0]),
                    )
                }),
            ]
        };
        let top_start = row(top)
            .into_iter()
            .flatten()
            .map(|(bend_y, max_row)| bend_y.saturating_sub(max_row))
            .max()
            .unwrap_or(area.top);
        let bottom_end = row(bottom)
            .into_iter()
            .flatten()
            .map(|(bend_y, max_row)| bend_y.saturating_add(max_row).saturating_add(1))
            .min()
            .unwrap_or(area.bottom);
        let start = top_start.min(middle_y).max(area.top).min(area.bottom);
        let end = bottom_end.max(middle_y).max(start).min(area.bottom);
        let center = middle_y.clamp(start, end);
        [start..center, center..end]
    }

    /// Writes the strengths of a row between the left and the right edge of `area`. Returns which
    /// of them, around the middle of the box, are all the same.
    fn write_row(&self, y: i32, area: &DamageRegion, strengths: &mut [u16]) -> Range<usize> {
        let [(left, left_row), (right, right_row)] = self.corners(y);
        let middle = self.middle[0].clamp(area.left, area.right);
        let first = (middle - area.left) as usize;
        let (left_half, right_half) = strengths.split_at_mut(first);
        let column = left.bend[0] - (middle - 1);
        let alike_on_left = left.corner.write_row(left_row, column, left_half);
        left_half.reverse();
        let column = middle - right.bend[0];
        let alike_on_right = right.corner.write_row(right_row, column, right_half);
        match (left_half.last(), right_half.first()) {
            (Some(left), Some(right)) if left != right => first..first,
            _ => first - alike_on_left..first + alike_on_right,
        }
    }
}

impl BlurredRow<'_> {
    /// Whether the row is between the corners, and all of its pixels outside of `gap` are closer to
    /// the left or the right edge than to the one above or below. This can also be false if `gap`
    /// is beside the middle.
    fn is_straight(&self, gap: &Range<i32>) -> bool {
        let [(_, left_row), (_, right_row)] = self.corners;
        let [left, right] = &self.changing;
        left_row.max(right_row) < 0 && gap.start <= left.end && right.start <= gap.end
    }

    /// Fills the row, except for the pixels in `gap` if the middle is there. `memory` has space for
    /// the strengths of all pixels.
    fn fill(
        &self,
        y: i32,
        ink: &Ink,
        memory: &mut [u16],
        canvas: &mut Canvas<'_>,
        gap: Range<i32>,
    ) {
        let middle = self.middle;
        let is_middle_hidden = gap.start <= middle && middle <= gap.end;
        let gap = if is_middle_hidden {
            gap
        } else {
            middle..middle
        };
        #[cfg(test)]
        HIDDEN_PIXELS.set(HIDDEN_PIXELS.get() + gap.len());
        let [(left_corner, left_row), (right_corner, right_row)] = self.corners;
        let [left, right] = &self.changing;
        let (left_memory, right_memory) = memory.split_at_mut(left.len());
        let left_strengths = left_corner.strengths(left_row, left, left_memory);
        let right_strengths = right_corner.strengths(right_row, right, right_memory);
        let shown = left.start..left.end.min(gap.start);
        if !shown.is_empty() {
            let strengths = &left_strengths[..shown.len()];
            ink.blend(canvas.pixels_from(shown.start, y), strengths);
        }
        let shown = right.start.max(gap.end)..right.end;
        if !shown.is_empty() {
            let strengths = &right_strengths[right_strengths.len() - shown.len()..];
            ink.blend(canvas.pixels_from(shown.start, y), strengths);
        }

        let alike = [left.end..gap.start, gap.end..right.start];
        if alike.iter().all(Range::is_empty) {
            return;
        }
        // The strengths of the last pixel in the left half and of the first one in the right half.
        let last = if left.end < middle {
            Some(left_corner.corner.strength(left_row))
        } else {
            left_strengths.last().copied()
        };
        let first = if middle < right.start {
            Some(right_corner.corner.strength(right_row))
        } else {
            right_strengths.first().copied()
        };
        let mut fill = |columns: Range<i32>, wash: &Wash| {
            if !columns.is_empty() {
                wash.blend(&mut canvas.pixels_from(columns.start, y)[..columns.len()]);
            }
        };
        let [on_left, on_right] = alike;
        match (last, first) {
            (Some(last), Some(first)) if last != first => {
                for (columns, strength) in [(on_left, last), (on_right, first)] {
                    let layer = Layer::weighted(ink.channels, upper_half(strength, ink.weight));
                    fill(columns, &Wash::Translucent(Pattern::new([layer], 0)));
                }
            }
            _ => {
                let strength = last.or(first).unwrap_or_default();
                let [b, g, r, alpha] = ink.color;
                let alpha = f32::from(strength) / f32::from(u16::MAX) * alpha;
                let wash = Wash::new([b, g, r, alpha]);
                if gap.is_empty() {
                    fill(on_left.start..on_right.end, &wash);
                } else {
                    fill(on_left, &wash);
                    fill(on_right, &wash);
                }
            }
        }
    }
}

impl PlacedCorner {
    /// The columns in a row where the strength changes, as far as they are in `half`.
    fn changing(&self, row: i32, half: Range<i32>) -> Range<i32> {
        let (bend, start, end) = (self.bend[0], self.corner.start(row), self.corner.outer);
        let [start, end] = if self.is_right {
            [bend + start, bend + end]
        } else {
            [bend + 1 - end, bend + 1 - start]
        };
        start.clamp(half.start, half.end)..end.clamp(half.start, half.end)
    }

    /// The strengths in some of the `columns` where they change. They are computed in `memory` if
    /// the corner doesn't keep them.
    fn strengths<'a>(&'a self, row: i32, columns: &Range<i32>, memory: &'a mut [u16]) -> &'a [u16] {
        if columns.is_empty() {
            return &[];
        }
        let (corner, bend) = (&*self.corner, self.bend[0]);
        if corner.straight.is_empty() {
            let strengths = &mut memory[..columns.len()];
            if self.is_right {
                corner
                    .shape
                    .compute_row(row, columns.start - bend, strengths);
            } else {
                corner
                    .shape
                    .compute_row(row, bend + 1 - columns.end, strengths);
                strengths.reverse();
            }
            return strengths;
        }
        let is_bent = row >= 0;
        let inner = if is_bent { 0 } else { corner.inner };
        let ([straight, bent], start) = if self.is_right {
            ([&corner.straight, &corner.bent], bend - inner)
        } else {
            (corner.mirrored().each_ref(), bend + 1 - corner.outer)
        };
        let kept = if is_bent {
            &bent[(row * corner.outer) as usize..]
        } else {
            &straight[..]
        };
        &kept[(columns.start - start) as usize..][..columns.len()]
    }
}

impl BlurredCorner {
    fn new(shape: BlurredCornerShape) -> Self {
        // Further from the edge than this, a pixel is less than 1/1000 away from the full
        // strength or from none.
        let reach = 2.5 / shape.inverse_scale;
        let inner = (reach.min(0.5 * shape.min_edge) - shape.radius).max(0.0) as i32 + 2;
        let outer = (shape.radius + reach) as i32 + 1;
        if outer > MAX_KEPT_COLUMNS {
            return Self {
                shape,
                inner,
                outer,
                straight: Vec::new(),
                bent: Vec::new(),
                mirrored: OnceCell::new(),
            };
        }
        let BlurredCornerShape {
            radius,
            exponent,
            peak,
            inverse_scale,
            min_edge,
            offset: [offset_x, _],
        } = shape;
        let width = outer as usize;
        let mut bent = vec![0u16; width * width];
        if peak > 0.0 && min_edge > 0.0 {
            let inner_distance = radius - 0.5 * min_edge;
            let outer_distance = if peak <= 0.5 {
                radius + 3.7 / inverse_scale
            } else {
                f32::INFINITY
            };
            let plateau = shape.strength(0.0);
            if exponent == 2.0 {
                let inner_bound = if inner_distance > 0.0 {
                    let bound = inner_distance * inner_distance;
                    if bound.sqrt() <= inner_distance {
                        bound
                    } else {
                        bound.next_down()
                    }
                } else {
                    -1.0
                };
                let outer_bound = if outer_distance.is_finite() && outer_distance > 0.0 {
                    let bound = outer_distance * outer_distance;
                    if bound.sqrt() >= outer_distance {
                        bound
                    } else {
                        bound.next_up()
                    }
                } else {
                    f32::INFINITY
                };
                fill_bent_grid(
                    &mut bent,
                    width,
                    shape,
                    plateau,
                    [inner_bound, outer_bound],
                    |value| value * value,
                    f32::sqrt,
                );
            } else {
                let inv_exponent = 1.0 / exponent;
                let inner_bound = if inner_distance > 0.0 {
                    let bound = inner_distance.powf(exponent);
                    if bound.powf(inv_exponent) <= inner_distance {
                        bound
                    } else {
                        let bound = bound * (1.0 - 4.0 * f32::EPSILON);
                        if bound.powf(inv_exponent) <= inner_distance {
                            bound
                        } else {
                            -1.0
                        }
                    }
                } else {
                    -1.0
                };
                let outer_bound = if outer_distance.is_finite() && outer_distance > 0.0 {
                    let bound = outer_distance.powf(exponent);
                    if bound.powf(inv_exponent) >= outer_distance {
                        bound
                    } else {
                        let bound = bound * (1.0 + 4.0 * f32::EPSILON);
                        if bound.powf(inv_exponent) >= outer_distance {
                            bound
                        } else {
                            f32::INFINITY
                        }
                    }
                } else {
                    f32::INFINITY
                };
                fill_bent_grid(
                    &mut bent,
                    width,
                    shape,
                    plateau,
                    [inner_bound, outer_bound],
                    |value| value.powf(exponent),
                    |sum| sum.powf(inv_exponent),
                );
            }
        }
        let straight = (-inner..outer)
            .map(|column| shape.strength(offset_x + column as f32))
            .collect();
        Self {
            shape,
            inner,
            outer,
            straight,
            bent,
            mirrored: OnceCell::new(),
        }
    }

    fn mirrored(&self) -> &[Vec<u16>; 2] {
        self.mirrored.get_or_init(|| {
            let widths = [self.straight.len(), self.outer as usize];
            let mut mirrored = [self.straight.clone(), self.bent.clone()];
            for (strengths, width) in mirrored.iter_mut().zip(widths) {
                strengths.chunks_exact_mut(width).for_each(<[u16]>::reverse);
            }
            mirrored
        })
    }

    fn straight_max_row(&self, column: i32) -> i32 {
        let [offset_x, offset_y] = self.shape.offset;
        let start_row = |target: i32| {
            let mut limit = (ceil(target as f32 + offset_x - offset_y) - 1).min(-1);
            for _ in 0..4 {
                if self.start(limit) <= target {
                    return limit;
                }
                limit = limit.saturating_sub(1);
            }
            i32::MIN
        };
        if column >= -self.inner {
            return start_row(column);
        }
        let start_limit = start_row(-self.inner);
        let clamped = -0.5 * self.shape.min_edge;
        let mut clamp_limit = floor(self.shape.radius + clamped - offset_y);
        for _ in 0..4 {
            if (offset_y + clamp_limit as f32) - self.shape.radius <= clamped {
                return start_limit.min(clamp_limit).min(-1);
            }
            clamp_limit = clamp_limit.saturating_sub(1);
        }
        i32::MIN
    }

    /// The first column of a row where the strength changes. It does until `outer`.
    fn start(&self, row: i32) -> i32 {
        if row >= 0 {
            return if row < self.outer { 0 } else { self.outer };
        }
        let [offset_x, offset_y] = self.shape.offset;
        (floor(offset_y + row as f32 - offset_x) + 1).max(-self.inner)
    }

    /// The strength in a row in front of the column where it starts to change.
    fn strength(&self, row: i32) -> u16 {
        if row < self.outer {
            self.shape.strength(self.shape.offset[1] + row as f32)
        } else {
            0
        }
    }

    /// Writes the strengths of pixels in a row, from the middle of the box outward. `row` and
    /// `column` say where the first one is, counted from the first pixel in the bend. Returns how
    /// many are the same as the first, because the edge above or below is closer to them.
    fn write_row(&self, row: i32, column: i32, strengths: &mut [u16]) -> usize {
        let start = self.start(row);
        let alike = ((start - column).max(0) as usize).min(strengths.len());
        let (same, rest) = strengths.split_at_mut(alike);
        same.fill(self.strength(row));
        let first = column.max(start);
        let changing = (self.outer - first).max(0) as usize;
        let (inside, outside) = rest.split_at_mut(changing.min(rest.len()));
        outside.fill(0);
        if self.straight.is_empty() {
            self.shape.compute_row(row, first, inside);
        } else if !inside.is_empty() {
            let kept = if row >= 0 {
                &self.bent[(row * self.outer + first) as usize..]
            } else {
                &self.straight[(first + self.inner) as usize..]
            };
            inside.copy_from_slice(&kept[..inside.len()]);
        }
        alike
    }
}

impl BlurredCornerShape {
    /// The bits of all fields.
    fn key(&self) -> Key<7> {
        let Self {
            radius,
            exponent,
            peak,
            inverse_scale,
            min_edge,
            offset: [offset_x, offset_y],
        } = *self;
        [
            radius,
            exponent,
            peak,
            inverse_scale,
            min_edge,
            offset_x,
            offset_y,
        ]
        .map(f32::to_bits)
    }

    /// Writes the strengths of a row from `column` on, like the ones that a corner keeps.
    fn compute_row(&self, row: i32, column: i32, strengths: &mut [u16]) {
        let [offset_x, offset_y] = self.offset;
        let columns = (column..).map(|column| offset_x + column as f32);
        let strengths = strengths.iter_mut().zip(columns);
        if row < 0 {
            for (strength, across) in strengths {
                *strength = self.strength(across);
            }
            return;
        }
        let down = offset_y + row as f32;
        if self.exponent == 2.0 {
            let down = down * down;
            for (strength, across) in strengths {
                *strength = self.strength((across * across + down).sqrt());
            }
        } else {
            let down = down.powf(self.exponent);
            let inv_exponent = 1.0 / self.exponent;
            for (strength, across) in strengths {
                let sum = across.powf(self.exponent) + down;
                *strength = self.strength(sum.powf(inv_exponent));
            }
        }
    }

    /// The strength at a distance from the lines where the corner begins to bend.
    fn strength(&self, distance: f32) -> u16 {
        // No pixel is further inside than the middle of the box.
        let distance = (distance - self.radius).max(-0.5 * self.min_edge);
        let strength = self.peak
            * (erf(self.inverse_scale * (self.min_edge + distance))
                - erf(self.inverse_scale * distance));
        (strength.clamp(0.0, 1.0) * f32::from(u16::MAX) + 0.5) as u16
    }
}

fn fill_bent_grid(
    bent: &mut [u16],
    width: usize,
    shape: BlurredCornerShape,
    plateau: u16,
    [inner_bound, outer_bound]: [f32; 2],
    coord: impl Fn(f32) -> f32,
    distance: impl Fn(f32) -> f32,
) {
    let [offset_x, offset_y] = shape.offset;
    let coords = |offset: f32| -> Vec<f32> {
        (0..width)
            .map(|pixel| coord(offset + pixel as f32))
            .collect()
    };
    let across = coords(offset_x);
    let mut col_end = width;
    if offset_x == offset_y {
        for (row, &down) in across.iter().enumerate() {
            if row >= col_end {
                break;
            }
            for (offset, &across_value) in across[row..col_end].iter().enumerate() {
                let col = row + offset;
                let sum = across_value + down;
                let value = if sum <= inner_bound {
                    plateau
                } else if sum >= outer_bound {
                    col_end = col;
                    break;
                } else {
                    shape.strength(distance(sum))
                };
                bent[row * width + col] = value;
                bent[col * width + row] = value;
            }
        }
        return;
    }
    let down_coords = coords(offset_y);
    for (row, &down) in down_coords.iter().enumerate() {
        if col_end == 0 {
            break;
        }
        for (col, &across_value) in across[..col_end].iter().enumerate() {
            let sum = across_value + down;
            let value = if sum <= inner_bound {
                plateau
            } else if sum >= outer_bound {
                col_end = col;
                break;
            } else {
                shape.strength(distance(sum))
            };
            bent[row * width + col] = value;
        }
    }
}

/// Approximates the error function.
fn erf(x: f32) -> f32 {
    let x = x.clamp(-10.0, 10.0) * std::f32::consts::FRAC_2_SQRT_PI;
    let square = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * square) * square) * (x * square);
    y / (1.0 + y * y).sqrt()
}

#[cfg(test)]
std::thread_local! {
    /// How many hidden pixels of blurred boxes the current test has left out.
    pub(crate) static HIDDEN_PIXELS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharp_inset_matches_drawing_one_row_at_a_time() {
        use gpui::{Bounds, Corners, ScaledPixels, point, size};

        let mut shapes = Shapes::default();
        for curve in [CornerCurve::Circular, CornerCurve::Continuous] {
            let mut shape = |x: f32, y: f32, width: f32, height: f32| {
                let bounds = Bounds {
                    origin: point(x.into(), y.into()),
                    size: size(width.into(), height.into()),
                };
                let radii = Corners {
                    top_left: ScaledPixels(6.5),
                    bottom_right: ScaledPixels(10.),
                    ..Default::default()
                };
                shapes.get(&bounds, &radii, curve, StraightEdges::Soft, None)
            };
            let element = shape(3.75, 4.5, 85., 92.);
            // The last hole goes past the element, whose own corners end the straight rows then.
            for [x, y, height] in [
                [-40., 12.25, 69.],
                [7.25, 12.25, 69.],
                [30., 12.25, 69.],
                [101., 12.25, 69.],
                [30., -20., 140.],
            ] {
                let hole = Hole::Sharp(shape(x, y, 78., height));
                for columns in [0..100, 6..91, 13..36, 82..83] {
                    let area = DamageRegion {
                        left: columns.start,
                        right: columns.end,
                        top: 0,
                        bottom: 100,
                    };
                    let draw = |separate| {
                        let mut pixels: Vec<_> =
                            (0u32..10000).map(|i| i.wrapping_mul(1234567)).collect();
                        let mut canvas = Canvas::new(&mut pixels, 100, 100);
                        let mut strengths = vec![0; columns.len()];
                        let mut fill = |area| {
                            hole.fill_around(
                                &element,
                                [0.2, 0.4, 0.7, 0.83],
                                &mut strengths,
                                &mut canvas,
                                area,
                            )
                        };
                        if separate {
                            for y in 0..100 {
                                fill(DamageRegion {
                                    top: y,
                                    bottom: y + 1,
                                    ..area
                                });
                            }
                        } else {
                            fill(area);
                        }
                        pixels
                    };
                    assert!(
                        draw(false) == draw(true),
                        "hole at {x}, {y}, columns {columns:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn straight_rows_look_like_the_others() {
        // The strengths change from 7 pixels in front of the bend on.
        let corners = [(0.5, 30), (0.4, 70)].map(|(peak, row)| {
            let corner = Rc::new(BlurredCorner::new(BlurredCornerShape {
                radius: 20.0,
                exponent: 2.0,
                peak,
                inverse_scale: 0.1,
                min_edge: 80.0,
                offset: [0.25, 0.75],
            }));
            [(30, false), (70, true)].map(|(column, is_right)| PlacedCorner {
                corner: corner.clone(),
                bend: [column, row],
                is_right,
            })
        });
        let middle = [50, 50];
        let blurred = BlurredBox { corners, middle };
        let region = |columns: &Range<i32>, rows: &Range<i32>| DamageRegion {
            left: columns.start,
            top: rows.start,
            right: columns.end,
            bottom: rows.end,
        };
        let draw = |area: DamageRegion, hidden| {
            let mut pixels = vec![0; 100 * 100];
            let canvas = &mut Canvas::new(&mut pixels, 100, 100);
            let strengths = &mut vec![0; (area.right - area.left) as usize];
            let sides = &mut Default::default();
            blurred.fill([0.2, 0.4, 0.6, 0.8], strengths, sides, canvas, area, hidden);
            pixels
        };
        // No row is drawn like the last one where the middle is visible.
        let expected = draw(region(&(0..100), &(0..100)), DamageRegion::default());
        for (columns, gap, count) in [
            (0..31, 31..31, 39),
            (0..35, 35..35, 31),
            (66..100, 66..66, 31),
            (0..38, 38..38, 25),
            (0..39, 39..39, 0),
            (0..100, 50..50, 0),
            (0..100, 31..70, 39),
            (0..100, 35..80, 31),
            (0..100, 38..60, 0),
            (0..35, 10..35, 39),
            (0..35, 10..30, 0),
        ] {
            let (area, rows) = (region(&columns, &(0..100)), 40..60);
            let straight = (0..100).filter(|y| blurred.row(*y, &area).is_straight(&gap));
            let name = format!("columns {columns:?} without {gap:?}");
            assert_eq!(straight.count(), count, "{name}");
            let shown = draw(area, region(&gap, &rows));
            for (y, x) in (0..100).flat_map(|y| columns.clone().map(move |x| (y, x))) {
                let is_hidden = rows.contains(&y) && gap.contains(&x);
                let place = (y * 100 + x) as usize;
                let is_same = shown[place] == expected[place];
                assert!(is_hidden || is_same, "pixel {x}, {y} of {name}");
            }
        }
    }

    #[test]
    fn rows_look_like_a_mask_of_their_strengths() {
        let color = [0.2, 0.4, 0.6, 0.8];
        // All corners differ. Two of them bend further than up to the middle.
        let place = |radius: f32, column, row, is_right, is_kept: bool| {
            let mut corner = BlurredCorner::new(BlurredCornerShape {
                radius,
                exponent: 2.0,
                peak: 0.5 - 0.001 * radius,
                inverse_scale: 0.1,
                min_edge: 80.0,
                offset: [0.25, 0.75],
            });
            if !is_kept {
                corner.straight = Vec::new();
                corner.bent = Vec::new();
            }
            PlacedCorner {
                corner: Rc::new(corner),
                bend: [column, row],
                is_right,
            }
        };
        let blurred = [true, false].map(|is_kept| BlurredBox {
            corners: [
                [
                    place(20.0, 30, 30, false, is_kept),
                    place(41.0, 49, 45, true, is_kept),
                ],
                [
                    place(35.0, 52, 60, false, is_kept),
                    place(10.0, 80, 75, true, is_kept),
                ],
            ],
            middle: [50, 50],
        });
        for (left, right) in [(0, 100), (0, 50), (50, 100), (13, 42), (58, 91), (49, 51)] {
            let area = DamageRegion {
                left,
                top: 0,
                right,
                bottom: 100,
            };
            for gap in [50..50, 30..70, 20..90, 48..51, 60..80, 20..30] {
                let hidden = DamageRegion {
                    left: gap.start.clamp(left, right),
                    top: 20,
                    right: gap.end.clamp(left, right),
                    bottom: 85,
                };
                let strengths = &mut vec![0_u16; (right - left) as usize];
                let [shown, computed] = [0, 1].map(|index| {
                    let mut pixels = vec![0xff80_4020_u32; 100 * 100];
                    let canvas = &mut Canvas::new(&mut pixels, 100, 100);
                    let sides = &mut Default::default();
                    blurred[index].fill(color, strengths, sides, canvas, area, hidden);
                    pixels
                });
                assert!(computed == shown, "columns {left} to {right} differ");
                let mut masked = vec![0xff80_4020_u32; 100 * 100];
                let canvas = &mut Canvas::new(&mut masked, 100, 100);
                for y in 0..100 {
                    blurred[0].write_row(y, &area, strengths);
                    Ink::new(color).blend(canvas.pixels_from(left, y), strengths);
                }
                for (index, (shown, masked)) in shown.iter().zip(&masked).enumerate() {
                    let (x, y) = (index as i32 % 100, index as i32 / 100);
                    let is_hidden = (hidden.left..hidden.right).contains(&x)
                        && (hidden.top..hidden.bottom).contains(&y);
                    let mut channels = shown.to_le_bytes().into_iter().zip(masked.to_le_bytes());
                    // Where many pixels have the same strength, the color can be rounded otherwise.
                    let is_close = channels.all(|(shown, masked)| shown.abs_diff(masked) <= 1);
                    assert!(
                        is_hidden || is_close,
                        "pixel {x}, {y} of columns {left} to {right} without {gap:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn computed_strengths_match_the_kept_ones() {
        for exponent in [2.0, 2.7] {
            let corner = BlurredCorner::new(BlurredCornerShape {
                radius: 40.0,
                exponent,
                peak: 0.5,
                inverse_scale: 0.1,
                min_edge: 90.0,
                offset: [0.25, 0.75],
            });
            let computing = BlurredCorner {
                straight: Vec::new(),
                bent: Vec::new(),
                mirrored: OnceCell::new(),
                ..corner
            };
            let outer = corner.outer;
            assert_eq!(corner.bent.len(), (outer * outer) as usize);
            for row in -50..outer + 2 {
                for column in [-60, -3, 0, 7, outer - 1, outer + 5] {
                    let write = |corner: &BlurredCorner| {
                        let mut strengths = [1; 160];
                        let alike = corner.write_row(row, column, &mut strengths);
                        (alike, strengths)
                    };
                    assert!(
                        write(&computing) == write(&corner),
                        "row {row} from column {column} differs with exponent {exponent}"
                    );
                }
            }
        }
    }

    /// A shadow with a box at `[x, y]` of the size `[width, height]`.
    fn blurred_shadow(
        [x, y, width, height]: [f32; 4],
        shape_corner_radii: gpui::Corners<gpui::ScaledPixels>,
        blur: f32,
        curve: CornerCurve,
    ) -> Shadow {
        #[cfg(not(gpui_corner_curve))]
        let _ = curve;
        let shape_bounds = gpui::Bounds {
            origin: gpui::point(x.into(), y.into()),
            size: gpui::size(width.into(), height.into()),
        };
        Shadow {
            order: 0,
            blur_radius: blur.into(),
            bounds: shape_bounds,
            corner_radii: Default::default(),
            content_mask: gpui::ContentMask {
                bounds: shape_bounds,
            },
            color: gpui::black(),
            shape_bounds,
            shape_corner_radii,
            inset: true.into(),
            #[cfg(gpui_corner_curve)]
            corner_curve: curve,
            pad: 0,
        }
    }

    #[test]
    fn blurred_inset_matches_drawing_one_row_at_a_time() {
        use gpui::{Bounds, Corners, ScaledPixels, point, size};

        let mut shapes = Shapes::default();
        let mut corners = BlurredCorners::default();
        let radii = Corners {
            top_left: ScaledPixels(6.5),
            top_right: ScaledPixels(2.0),
            bottom_left: ScaledPixels(4.25),
            bottom_right: ScaledPixels(10.0),
        };
        for curve in [CornerCurve::Circular, CornerCurve::Continuous] {
            let bounds = Bounds {
                origin: point(3.75.into(), 4.5.into()),
                size: size(85.0.into(), 92.0.into()),
            };
            let element = shapes.get(&bounds, &radii, curve, StraightEdges::Soft, None);
            for blur in [0.5, 4.0, 12.0, 32.0, 400.0] {
                for [x, y, width, height] in [
                    [-40.0, 12.25, 78.0, 69.0],
                    [7.25, 12.25, 78.0, 69.0],
                    [30.0, 12.25, 78.0, 69.0],
                    [101.0, 12.25, 78.0, 69.0],
                    [30.0, -20.0, 78.0, 140.0],
                    [3.75, 4.5, 85.0, 92.0],
                    [2.0, 2.0, 100.0, 100.0],
                ] {
                    let shadow = blurred_shadow([x, y, width, height], radii, blur, curve);
                    let blurred = BlurredBox::new(&shadow, &mut corners);
                    if blur == 400.0 {
                        assert!(blurred.corners[0][0].corner.straight.is_empty());
                    }
                    let hole = Hole::Blurred(blurred);
                    for columns in [0..100, 6..91, 13..36, 55..98, 82..83, 0..0] {
                        let area = DamageRegion {
                            left: columns.start,
                            right: columns.end,
                            top: 0,
                            bottom: 100,
                        };
                        let draw = |separate| {
                            let mut pixels: Vec<_> =
                                (0u32..10000).map(|i| i.wrapping_mul(1234567)).collect();
                            let mut canvas = Canvas::new(&mut pixels, 100, 100);
                            let mut strengths = vec![0; columns.len()];
                            let mut fill = |region| {
                                hole.fill_around(
                                    &element,
                                    [0.2, 0.4, 0.7, 0.83],
                                    &mut strengths,
                                    &mut canvas,
                                    region,
                                )
                            };
                            if separate {
                                for y in 0..100 {
                                    fill(DamageRegion {
                                        left: area.left,
                                        right: area.right,
                                        top: y,
                                        bottom: y + 1,
                                    });
                                }
                            } else {
                                fill(area);
                            }
                            pixels
                        };
                        assert!(
                            draw(false) == draw(true),
                            "blurred hole blur {blur} at {x}, {y}, size {width}x{height}, columns {columns:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn straight_rows_of_a_blurred_box_have_the_same_strengths() {
        let mut corners = BlurredCorners::default();
        let radii = gpui::Corners {
            top_left: 6.5.into(),
            top_right: 0.0.into(),
            bottom_left: 14.25.into(),
            bottom_right: 30.0.into(),
        };
        let mut reused = 0;
        for curve in [CornerCurve::Circular, CornerCurve::Continuous] {
            for blur in [0.5, 2.0, 4.0, 9.0, 20.0] {
                for [x, y, width, height] in [
                    [10.0, 10.0, 80.0, 180.0],
                    [10.3, 7.6, 83.5, 171.2],
                    [-25.4, 20.7, 150.0, 90.3],
                    [40.0, 5.25, 24.75, 188.0],
                ] {
                    let shadow = blurred_shadow([x, y, width, height], radii, blur, curve);
                    let blurred = BlurredBox::new(&shadow, &mut corners);
                    for left in (0..100).step_by(3) {
                        for right in [left + 1, left + 9, 100] {
                            let area = DamageRegion {
                                left,
                                right,
                                top: 0,
                                bottom: 200,
                            };
                            let strengths = |y| {
                                let mut strengths = vec![0; (right - left) as usize];
                                blurred.write_row(y, &area, &mut strengths);
                                strengths
                            };
                            for mut rows in blurred.straight_rows(&area) {
                                reused += rows.len().saturating_sub(1);
                                let Some(first) = rows.next().map(strengths) else {
                                    continue;
                                };
                                for y in rows {
                                    assert!(
                                        strengths(y) == first,
                                        "row {y}, columns {left}..{right}, blur {blur}, \
                                         box {:?}",
                                        shadow.shape_bounds
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(reused > 0);
    }

    #[test]
    fn blurred_corner_matches_direct_evaluation() {
        for exponent in [2.0f32, 2.3, 2.7, 3.5] {
            for offset in [
                [0.0, 0.0],
                [0.5, 0.5],
                [1.0, 1.0],
                [0.25, 0.75],
                [0.0, 0.625],
                [0.9, 0.1],
            ] {
                for (radius, min_edge, inverse_scale, peak) in [
                    (0.0, 90.0, 0.1, 0.5),
                    (12.0, 90.0, 0.1, 0.5),
                    (40.0, 90.0, 0.1, 0.5),
                    (80.0, 20.0, 0.2, 0.5),
                    (20.0, 1.0, 0.5, 0.25),
                    (12.0, 0.0, 0.1, 0.5),
                    (12.0, 90.0, 0.1, 0.0),
                    (12.0, 90.0, 0.1, 1.0),
                    (2.0, 40.0, 2.0, 0.5),
                    (55.0, 100.0, 0.05, 0.45),
                ] {
                    let shape = BlurredCornerShape {
                        radius,
                        exponent,
                        peak,
                        inverse_scale,
                        min_edge,
                        offset,
                    };
                    let corner = BlurredCorner::new(shape);
                    assert!(corner.outer <= MAX_KEPT_COLUMNS);
                    let mut expected = vec![0u16; (corner.outer * corner.outer) as usize];
                    for row in 0..corner.outer {
                        let start = (row * corner.outer) as usize;
                        shape.compute_row(
                            row,
                            0,
                            &mut expected[start..start + corner.outer as usize],
                        );
                    }
                    assert!(
                        corner.bent == expected,
                        "bent mismatch for exp={exponent} offset={offset:?} r={radius} m={min_edge} s={inverse_scale} p={peak}"
                    );
                }
            }
        }
    }
}
