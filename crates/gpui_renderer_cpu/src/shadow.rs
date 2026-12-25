use std::{
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};

use crate::DamageRegion;
use crate::corner::CornerCurve;
use gpui::Shadow;

use crate::{
    Canvas,
    blend::{self, Color, Layers, Wash, upper_half},
    cache::Key,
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

const CORNER_CACHE_SLOTS: usize = 256;
const CORNER_CACHE_WAYS: usize = 4;

struct CornerCache {
    slots: Box<[Option<(Key<7>, Arc<BlurredCorner>)>]>,
}

impl Default for CornerCache {
    fn default() -> Self {
        Self {
            slots: std::iter::repeat_with(|| None)
                .take(CORNER_CACHE_SLOTS)
                .collect(),
        }
    }
}

impl CornerCache {
    fn set_base(key: Key<7>) -> usize {
        let hash = key.iter().fold(0, |hash: u32, bits| {
            (hash.rotate_left(5) ^ bits).wrapping_mul(0x9e37_79b9)
        });
        let sets = CORNER_CACHE_SLOTS / CORNER_CACHE_WAYS;
        ((hash >> 16) as usize % sets) * CORNER_CACHE_WAYS
    }

    fn peek(&mut self, key: Key<7>) -> Option<Arc<BlurredCorner>> {
        let base = Self::set_base(key);
        let set = &mut self.slots[base..base + CORNER_CACHE_WAYS];
        let pos = set
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(k, _)| *k == key))?;
        let entry = set[pos].take();
        set[..=pos].rotate_right(1);
        set[0] = entry;
        set[0].as_ref().map(|(_, value)| Arc::clone(value))
    }

    fn insert(&mut self, key: Key<7>, value: Arc<BlurredCorner>) -> Arc<BlurredCorner> {
        let base = Self::set_base(key);
        let set = &mut self.slots[base..base + CORNER_CACHE_WAYS];
        if let Some(pos) = set
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(k, _)| *k == key))
        {
            let entry = set[pos].take();
            set[..=pos].rotate_right(1);
            set[0] = entry;
            return set[0]
                .as_ref()
                .map(|(_, existing)| Arc::clone(existing))
                .unwrap();
        }
        set.rotate_right(1);
        set[0] = Some((key, Arc::clone(&value)));
        value
    }
}

#[derive(Clone, Default)]
pub(crate) struct BlurredCorners {
    shared: Arc<Mutex<CornerCache>>,
}

impl BlurredCorners {
    fn get(&self, key: Key<7>, compute: impl FnOnce() -> BlurredCorner) -> Arc<BlurredCorner> {
        if let Some(corner) = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .peek(key)
        {
            return corner;
        }
        let built = Arc::new(compute());
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, built)
    }
}

/// What an inset shadow leaves out.
enum Hole {
    Sharp(Shape),
    Blurred(BlurredBox),
}

impl Shadows {
    pub(crate) fn with_corners(corners: BlurredCorners) -> Self {
        Self {
            corners,
            ..Self::default()
        }
    }

    pub(crate) fn corners(&self) -> BlurredCorners {
        self.corners.clone()
    }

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
            blend_strengths(canvas.pixels_from(area.left, y), color, strengths);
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
                    .rposition(|&weight| weight != 0)
                    .map_or(0, |i| i + 1);
                let right = strengths[middle..]
                    .iter()
                    .position(|&weight| weight != 0)
                    .map_or(strengths.len(), |i| i + middle);
                for row in y..until {
                    let pixels = canvas.pixels_from(area.left, row);
                    blend::blend_mask(pixels, color, &strengths[..left]);
                    blend::blend_mask(&mut pixels[right..], color, &strengths[right..]);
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

/// Blends `color` over a row, and replaces the strengths by the weights for that.
fn blend_strengths(pixels: &mut [u32], color: Color, strengths: &mut [u16]) {
    let alpha = blend::weight(color[3]);
    for strength in &mut *strengths {
        *strength = upper_half(*strength, alpha);
    }
    blend::blend_mask(pixels, color, strengths);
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
    corner: Arc<BlurredCorner>,
    /// The first column and row, seen from the middle of the box, where the corner bends.
    bend: [i32; 2],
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
}

/// A bend with more columns than this keeps no strengths. They would take megabytes for each
/// corner, or gigabytes if an app zooms in, and most of such a bend is outside the window.
const MAX_KEPT_COLUMNS: i32 = 1024;

/// Everything that the strengths around a corner depend on.
#[derive(Clone, Copy)]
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

impl BlurredBox {
    fn new(shadow: &Shadow, corners: &mut BlurredCorners) -> Self {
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
            let corner = corners.get(shape.key(), || BlurredCorner::new(shape));
            PlacedCorner {
                corner,
                bend: [column, row],
            }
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

    /// Fills `area`. This leaves out the `hidden` pixels, except for some near the edges.
    fn fill(
        &self,
        color: Color,
        strengths: &mut [u16],
        sides: &mut [Layers; 2],
        canvas: &mut Canvas<'_>,
        area: DamageRegion,
        hidden: DamageRegion,
    ) {
        let [b, g, r, alpha] = color;
        let len = strengths.len();
        let middle = self.middle[0].clamp(area.left, area.right);
        let is_middle_visible = area.left < middle && middle < area.right;
        let straight = self.straight_rows(&area);
        let mut last_gap: Option<(bool, Range<i32>)> = None;
        let mut last_straight: Option<(bool, usize, usize, usize, usize, Wash)> = None;
        let mut last_wash: Option<(u16, Wash)> = None;
        let make_wash = |strength: u16| {
            let scaled = f32::from(strength) / f32::from(u16::MAX) * alpha;
            Wash::new([b, g, r, scaled])
        };
        for y in area.top..area.bottom {
            let gap = if (hidden.top..hidden.bottom).contains(&y) {
                let start = hidden.left.clamp(area.left, area.right);
                let end = hidden.right.clamp(start, area.right);
                start..end
            } else {
                middle..middle
            };
            let has_middle = is_middle_visible && gap.is_empty();
            if !has_middle && self.is_straight(y, &area, &gap) {
                #[cfg(test)]
                HIDDEN_PIXELS.set(HIDDEN_PIXELS.get() + gap.len());
                let columns = [area.left..gap.start, gap.end..area.right];
                let row = Some((y >= self.middle[1], gap));
                if row != last_gap {
                    self.write_row(y, &area, strengths);
                    for (side, columns) in sides.iter_mut().zip(&columns) {
                        let [start, end] =
                            [columns.start, columns.end].map(|x| (x - area.left) as usize);
                        side.replace(color, &strengths[start..end]);
                    }
                    last_straight = None;
                    last_gap = row;
                }
                for (side, columns) in sides.iter().zip(columns) {
                    let pixels = canvas.pixels_from(columns.start, y);
                    side.blend(&mut pixels[..columns.len()], 0);
                }
                continue;
            }
            let straight_half = if straight[0].contains(&y) {
                Some(false)
            } else if straight[1].contains(&y) {
                Some(true)
            } else {
                None
            };
            if let Some(is_bottom) = straight_half {
                let needs_build = !matches!(last_straight, Some((half, ..)) if half == is_bottom);
                if needs_build {
                    let alike = self.write_row(y, &area, strengths);
                    let left_end = alike.start;
                    let right_start = alike.end;
                    let left_nz = strengths[..left_end]
                        .iter()
                        .position(|&s| s != 0)
                        .unwrap_or(left_end);
                    let right_nz = strengths[right_start..]
                        .iter()
                        .rposition(|&s| s != 0)
                        .map_or(right_start, |i| right_start + i + 1);
                    sides[0].replace(color, &strengths[left_nz..left_end]);
                    sides[1].replace(color, &strengths[right_start..right_nz]);
                    let wash = strengths[alike]
                        .first()
                        .copied()
                        .map_or(Wash::Nothing, make_wash);
                    last_gap = None;
                    last_straight =
                        Some((is_bottom, left_nz, left_end, right_start, right_nz, wash));
                }
                let &(_, left_nz, left_end, right_start, right_nz, ref wash) =
                    last_straight.as_ref().unwrap();
                let pixels = &mut canvas.pixels_from(area.left, y)[..len];
                if gap.is_empty() {
                    if left_nz < left_end {
                        sides[0].blend(&mut pixels[left_nz..left_end], 0);
                    }
                    if left_end < right_start {
                        wash.blend(&mut pixels[left_end..right_start]);
                    }
                    if right_start < right_nz {
                        sides[1].blend(&mut pixels[right_start..right_nz], 0);
                    }
                } else {
                    let gap_start = (gap.start - area.left).clamp(0, len as i32) as usize;
                    let gap_end = (gap.end - area.left).clamp(0, len as i32) as usize;
                    #[cfg(test)]
                    HIDDEN_PIXELS.set(HIDDEN_PIXELS.get() + gap_end.saturating_sub(gap_start));
                    let l1 = left_end.min(gap_start);
                    if left_nz < l1 {
                        sides[0].blend(&mut pixels[left_nz..l1], 0);
                    }
                    let l0 = left_nz.max(gap_end);
                    if l0 < left_end {
                        sides[0].blend(&mut pixels[l0..left_end], l0 - left_nz);
                    }
                    let m1 = right_start.min(gap_start);
                    if left_end < m1 {
                        wash.blend(&mut pixels[left_end..m1]);
                    }
                    let m0 = left_end.max(gap_end);
                    if m0 < right_start {
                        wash.blend(&mut pixels[m0..right_start]);
                    }
                    let r1 = right_nz.min(gap_start);
                    if right_start < r1 {
                        sides[1].blend(&mut pixels[right_start..r1], 0);
                    }
                    let r0 = right_start.max(gap_end);
                    if r0 < right_nz {
                        sides[1].blend(&mut pixels[r0..right_nz], r0 - right_start);
                    }
                }
                continue;
            }
            let alike = self.write_row(y, &area, strengths);
            let pixels = &mut canvas.pixels_from(area.left, y)[..len];
            if let Some(&strength) = strengths[alike.clone()].first() {
                if strength != 0 {
                    let wash = match &last_wash {
                        Some((prev, wash)) if *prev == strength => wash,
                        _ => &last_wash.insert((strength, make_wash(strength))).1,
                    };
                    if gap.is_empty() {
                        wash.blend(&mut pixels[alike.clone()]);
                    } else {
                        let [start, end] = [gap.start, gap.end].map(|x| {
                            (x - area.left).clamp(alike.start as i32, alike.end as i32) as usize
                        });
                        #[cfg(test)]
                        HIDDEN_PIXELS.set(HIDDEN_PIXELS.get() + end - start);
                        wash.blend(&mut pixels[alike.start..start]);
                        wash.blend(&mut pixels[end..alike.end]);
                    }
                } else if !gap.is_empty() {
                    #[cfg(test)]
                    {
                        let [start, end] = [gap.start, gap.end].map(|x| {
                            (x - area.left).clamp(alike.start as i32, alike.end as i32) as usize
                        });
                        HIDDEN_PIXELS.set(HIDDEN_PIXELS.get() + end - start);
                    }
                }
            }
            if alike.start > 0 {
                let left_nz = strengths[..alike.start]
                    .iter()
                    .position(|&s| s != 0)
                    .unwrap_or(alike.start);
                if left_nz < alike.start {
                    blend_strengths(
                        &mut pixels[left_nz..alike.start],
                        color,
                        &mut strengths[left_nz..alike.start],
                    );
                }
            }
            if alike.end < len {
                let right_nz = strengths[alike.end..]
                    .iter()
                    .rposition(|&s| s != 0)
                    .map_or(alike.end, |i| alike.end + i + 1);
                if alike.end < right_nz {
                    blend_strengths(
                        &mut pixels[alike.end..right_nz],
                        color,
                        &mut strengths[alike.end..right_nz],
                    );
                }
            }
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

    /// Whether row `y` is between the corners, and all of its pixels in `area` and outside of `gap`
    /// are closer to the left or the right edge than to the one above or below. This can also be
    /// false if `gap` is beside the middle.
    fn is_straight(&self, y: i32, area: &DamageRegion, gap: &Range<i32>) -> bool {
        let [(left, left_row), (right, right_row)] = self.corners(y);
        let start = left.bend[0] - left.corner.start(left_row) + 1;
        let end = right.bend[0] + right.corner.start(right_row);
        let others = start.min(self.middle[0])..end.max(self.middle[0]);
        left_row.max(right_row) < 0
            && others.start.max(area.left) >= gap.start
            && others.end.min(area.right) <= gap.end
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
        let alike_on_left = left.corner.write_row_rev(left_row, column, left_half);
        let column = middle - right.bend[0];
        let alike_on_right = right.corner.write_row(right_row, column, right_half);
        match (left_half.last(), right_half.first()) {
            (Some(left), Some(right)) if left != right => first..first,
            _ => first - alike_on_left..first + alike_on_right,
        }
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
        }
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
            return 0;
        }
        let [offset_x, offset_y] = self.shape.offset;
        (floor(offset_y + row as f32 - offset_x) + 1).max(-self.inner)
    }

    /// Writes the strengths of pixels in a row, from the middle of the box outward. `row` and
    /// `column` say where the first one is, counted from the first pixel in the bend. Returns how
    /// many are the same as the first, because the edge above or below is closer to them.
    fn write_row(&self, row: i32, column: i32, strengths: &mut [u16]) -> usize {
        if row >= self.outer {
            strengths.fill(0);
            return strengths.len();
        }
        let distance = self.shape.offset[1] + row as f32;
        let start = self.start(row);
        let alike = ((start - column).max(0) as usize).min(strengths.len());
        let (same, rest) = strengths.split_at_mut(alike);
        same.fill(self.shape.strength(distance));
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

    fn write_row_rev(&self, row: i32, column: i32, strengths: &mut [u16]) -> usize {
        if row >= self.outer {
            strengths.fill(0);
            return strengths.len();
        }
        let len = strengths.len();
        let distance = self.shape.offset[1] + row as f32;
        let start = self.start(row);
        let alike = ((start - column).max(0) as usize).min(len);
        let (rest, same) = strengths.split_at_mut(len - alike);
        same.fill(self.shape.strength(distance));
        let first = column.max(start);
        let changing = ((self.outer - first).max(0) as usize).min(rest.len());
        let (outside, inside) = rest.split_at_mut(rest.len() - changing);
        outside.fill(0);
        if self.straight.is_empty() {
            self.shape.compute_row(row, first, inside);
            inside.reverse();
        } else if !inside.is_empty() {
            let kept = if row >= 0 {
                &self.bent[(row * self.outer + first) as usize..]
            } else {
                &self.straight[(first + self.inner) as usize..]
            };
            let count = inside.len();
            for (dst, &src) in inside.iter_mut().zip(kept[..count].iter().rev()) {
                *dst = src;
            }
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

    fn strength(&self, distance: f32) -> u16 {
        let distance = (distance - self.radius).max(-0.5 * self.min_edge);
        let strength = self.peak
            * (erf(self.inverse_scale * (self.min_edge + distance))
                - erf(self.inverse_scale * distance));
        (strength.clamp(0.0, 1.0) * f32::from(u16::MAX) + 0.5) as u16
    }
}

#[inline(always)]
fn erf_slice(values: &mut [f32]) {
    for value in values {
        let x = value.clamp(-10.0, 10.0) * std::f32::consts::FRAC_2_SQRT_PI;
        let square = x * x;
        let y = x + (0.24295 + (0.03395 + 0.0104 * square) * square) * (x * square);
        *value = y / (1.0 + y * y).sqrt();
    }
}

fn fill_bent_span(
    dst: &mut [u16],
    across: &[f32],
    down: f32,
    shape: BlurredCornerShape,
    distance: &impl Fn(f32) -> f32,
    args_a: &mut [f32],
    args_b: &mut [f32],
) {
    let count = dst.len();
    let floor = -0.5 * shape.min_edge;
    let radius = shape.radius;
    let min_edge = shape.min_edge;
    let inv_scale = shape.inverse_scale;
    let peak = shape.peak;
    let a = &mut args_a[..count];
    let b = &mut args_b[..count];
    for ((out_a, out_b), &src) in a.iter_mut().zip(b.iter_mut()).zip(&across[..count]) {
        let d = (distance(src + down) - radius).max(floor);
        *out_a = inv_scale * (min_edge + d);
        *out_b = inv_scale * d;
    }
    erf_slice(a);
    erf_slice(b);
    for ((out, &va), &vb) in dst.iter_mut().zip(&*a).zip(&*b) {
        let s = peak * (va - vb);
        *out = (s.clamp(0.0, 1.0) * f32::from(u16::MAX) + 0.5) as u16;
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
    let mut args_a = vec![0.0f32; width];
    let mut args_b = vec![0.0f32; width];
    let mut col_start = width;
    let mut col_end = width;
    if offset_x == offset_y {
        let mut scratch = vec![0u16; width];
        for (row, &down) in across.iter().enumerate() {
            if row >= col_end {
                break;
            }
            col_start = col_start.max(row);
            while col_start > row && across[col_start - 1] + down > inner_bound {
                col_start -= 1;
            }
            while col_end > col_start && across[col_end - 1] + down >= outer_bound {
                col_end -= 1;
            }
            let row_slice = &mut bent[row * width..row * width + col_end];
            row_slice[row..col_start].fill(plateau);
            let count = col_end - col_start;
            if count > 0 {
                let values = &mut scratch[..count];
                fill_bent_span(
                    values,
                    &across[col_start..col_end],
                    down,
                    shape,
                    &distance,
                    &mut args_a,
                    &mut args_b,
                );
                row_slice[col_start..col_end].copy_from_slice(values);
                for (offset, &value) in values.iter().enumerate() {
                    bent[(col_start + offset) * width + row] = value;
                }
            }
            for col in row..col_start {
                bent[col * width + row] = plateau;
            }
        }
        return;
    }
    let down_coords = coords(offset_y);
    for (row, &down) in down_coords.iter().enumerate() {
        while col_start > 0 && across[col_start - 1] + down > inner_bound {
            col_start -= 1;
        }
        while col_end > col_start && across[col_end - 1] + down >= outer_bound {
            col_end -= 1;
        }
        if col_end == 0 {
            break;
        }
        let row_slice = &mut bent[row * width..row * width + col_end];
        row_slice[..col_start].fill(plateau);
        fill_bent_span(
            &mut row_slice[col_start..],
            &across[col_start..col_end],
            down,
            shape,
            &distance,
            &mut args_a,
            &mut args_b,
        );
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
            let corner = Arc::new(BlurredCorner::new(BlurredCornerShape {
                radius: 20.0,
                exponent: 2.0,
                peak,
                inverse_scale: 0.1,
                min_edge: 80.0,
                offset: [0.25, 0.75],
            }));
            [30, 70].map(|column| PlacedCorner {
                corner: corner.clone(),
                bend: [column, row],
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
            let straight = (0..100).filter(|y| blurred.is_straight(*y, &area, &gap));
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

    #[test]
    fn write_row_rev_matches_reversed_write_row() {
        for exponent in [2.0f32, 2.7] {
            for (radius, min_edge, inverse_scale) in [(12.0, 60.0, 0.12), (40.0, 90.0, 0.08)] {
                let shape = BlurredCornerShape {
                    radius,
                    exponent,
                    peak: 0.5,
                    inverse_scale,
                    min_edge,
                    offset: [0.3, 0.7],
                };
                let kept = BlurredCorner::new(shape);
                let unkept = BlurredCorner {
                    straight: Vec::new(),
                    bent: Vec::new(),
                    ..kept
                };
                for corner in [&kept, &unkept] {
                    for row in [
                        -30,
                        -10,
                        -1,
                        0,
                        5,
                        corner.outer - 1,
                        corner.outer,
                        corner.outer + 3,
                    ] {
                        for column in [-40, -5, 0, 3, corner.outer - 1, corner.outer + 2] {
                            for len in [0, 1, 4, 17, 64] {
                                let mut fwd = vec![0xBEEFu16; len];
                                let mut rev = vec![0xBEEFu16; len];
                                let alike_fwd = corner.write_row(row, column, &mut fwd);
                                fwd.reverse();
                                let alike_rev = corner.write_row_rev(row, column, &mut rev);
                                assert_eq!(
                                    (alike_rev, rev),
                                    (alike_fwd, fwd),
                                    "exp={exponent} row={row} col={column} len={len}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn outer_blurred_fill_matches_single_row_drawing() {
        let mut corners = BlurredCorners::default();
        let uniform = gpui::Corners::all(gpui::ScaledPixels(12.0));
        let mixed = gpui::Corners {
            top_left: gpui::ScaledPixels(3.5),
            top_right: gpui::ScaledPixels(11.0),
            bottom_left: gpui::ScaledPixels(0.0),
            bottom_right: gpui::ScaledPixels(18.25),
        };
        let make_outer = |[x, y, width, height]: [f32; 4],
                          shape_corner_radii: gpui::Corners<gpui::ScaledPixels>,
                          blur: f32,
                          curve: CornerCurve,
                          alpha: f32| {
            let mut shadow = blurred_shadow([x, y, width, height], shape_corner_radii, blur, curve);
            shadow.inset = false.into();
            shadow.color = gpui::Hsla {
                h: 0.6,
                s: 0.5,
                l: 0.2,
                a: alpha,
            };
            let reach = blur * 2.5;
            shadow.bounds = gpui::Bounds {
                origin: gpui::point((x - reach).into(), (y - reach).into()),
                size: gpui::size((width + reach * 2.0).into(), (height + reach * 2.0).into()),
            };
            shadow.content_mask = gpui::ContentMask {
                bounds: shadow.bounds,
            };
            shadow
        };
        let gaps = [
            DamageRegion::default(),
            DamageRegion {
                left: 35,
                top: 25,
                right: 75,
                bottom: 85,
            },
            DamageRegion {
                left: -20,
                top: 10,
                right: 55,
                bottom: 100,
            },
            DamageRegion {
                left: 48,
                top: 30,
                right: 160,
                bottom: 70,
            },
            DamageRegion {
                left: -10,
                top: -10,
                right: 130,
                bottom: 130,
            },
        ];
        for curve in [CornerCurve::Circular, CornerCurve::Continuous] {
            for radii in [uniform, mixed] {
                for blur in [0.5, 4.0, 12.0, 400.0] {
                    for rect in [[20.0, 16.0, 61.0, 79.0], [20.37, 16.63, 60.5, 78.25]] {
                        let shadow = make_outer(rect, radii, blur, curve, 0.45);
                        let blurred = BlurredBox::new(&shadow, &mut corners);
                        let color = blend::color(shadow.color);
                        for columns in [0..110, 12..97, 20..52, 50..108, 49..50] {
                            let area = DamageRegion {
                                left: columns.start,
                                right: columns.end,
                                top: 0,
                                bottom: 110,
                            };
                            for hidden in gaps {
                                let draw = |separate: bool| {
                                    let mut pixels: Vec<u32> = (0u32..110 * 110)
                                        .map(|i| i.wrapping_mul(2654435761) | 0xff00_0000)
                                        .collect();
                                    let mut canvas = Canvas::new(&mut pixels, 110, 110);
                                    let mut strengths = vec![0u16; columns.len()];
                                    let mut sides = Default::default();
                                    if separate {
                                        for y in area.top..area.bottom {
                                            let row_area = DamageRegion {
                                                top: y,
                                                bottom: y + 1,
                                                ..area
                                            };
                                            blurred.fill(
                                                color,
                                                &mut strengths,
                                                &mut sides,
                                                &mut canvas,
                                                row_area,
                                                hidden,
                                            );
                                        }
                                    } else {
                                        blurred.fill(
                                            color,
                                            &mut strengths,
                                            &mut sides,
                                            &mut canvas,
                                            area,
                                            hidden,
                                        );
                                    }
                                    pixels
                                };
                                assert!(
                                    draw(false) == draw(true),
                                    "mismatch curve={curve:?} blur={blur} rect={rect:?} cols={columns:?} hidden={hidden:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn outer_shadow_zero_and_full_alpha_match_single_row() {
        let mut shapes = Shapes::default();
        let mut shadows = Shadows::default();
        let rect = gpui::Bounds {
            origin: gpui::point(18.25.into(), 14.75.into()),
            size: gpui::size(64.0.into(), 72.0.into()),
        };
        let mask = gpui::ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(0.0.into(), 0.0.into()),
                size: gpui::size(110.0.into(), 110.0.into()),
            },
        };
        let hidden = DamageRegion {
            left: 30,
            top: 28,
            right: 70,
            bottom: 72,
        };
        for alpha in [0.0, 0.3, 1.0] {
            let shadow = Shadow {
                order: 0,
                blur_radius: 10.0.into(),
                bounds: mask.bounds,
                corner_radii: gpui::Corners::default(),
                content_mask: mask,
                color: gpui::Hsla {
                    h: 0.0,
                    s: 0.0,
                    l: 0.0,
                    a: alpha,
                },
                shape_bounds: rect,
                shape_corner_radii: gpui::Corners::all(8.0.into()),
                inset: false.into(),
                #[cfg(gpui_corner_curve)]
                corner_curve: CornerCurve::Circular,
                pad: 0,
            };
            let initial: Vec<u32> = (0u32..110 * 110)
                .map(|i| i.wrapping_mul(1103515245) | 0xff00_0000)
                .collect();
            let mut full = initial.clone();
            shadows.draw(
                &shadow,
                hidden,
                &mut shapes,
                &mut Canvas::new(&mut full, 110, 110),
                DamageRegion {
                    left: 0,
                    top: 0,
                    right: 110,
                    bottom: 110,
                },
            );
            if alpha == 0.0 {
                assert_eq!(full, initial);
                continue;
            }
            let mut row_by_row = initial;
            for y in 0..110 {
                shadows.draw(
                    &shadow,
                    hidden,
                    &mut shapes,
                    &mut Canvas::new(&mut row_by_row, 110, 110),
                    DamageRegion {
                        left: 0,
                        top: y,
                        right: 110,
                        bottom: y + 1,
                    },
                );
            }
            assert!(full == row_by_row, "alpha={alpha} differed row-by-row");
        }
    }

    #[test]
    fn shared_corner_cache_reuses_and_evicts_across_threads() {
        let corners = BlurredCorners::default();
        let make_shape = |index: usize| BlurredCornerShape {
            radius: 10.0 + index as f32 * 0.25,
            exponent: 2.0,
            peak: 0.5,
            inverse_scale: 0.2,
            min_edge: 40.0,
            offset: [0.25, 0.75],
        };
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let corners = corners.clone();
                std::thread::spawn(move || {
                    for i in 0..80 {
                        let shape = make_shape(i);
                        let corner = corners.get(shape.key(), || BlurredCorner::new(shape));
                        assert!(!corner.bent.is_empty());
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        let mut hits = 0;
        for i in 0..80 {
            let shape = make_shape(i);
            let mut missed = false;
            let cached = corners.get(shape.key(), || {
                missed = true;
                BlurredCorner::new(shape)
            });
            if !missed {
                hits += 1;
            }
            let fresh = BlurredCorner::new(shape);
            assert!(cached.bent == fresh.bent);
        }
        assert!(hits >= 70, "expected most of 80 corners cached, got {hits}");
        for i in 80..400 {
            let shape = make_shape(i);
            let corner = corners.get(shape.key(), || BlurredCorner::new(shape));
            assert!(!corner.bent.is_empty());
        }
        let occupied = corners
            .shared
            .lock()
            .unwrap()
            .slots
            .iter()
            .filter(|slot| slot.is_some())
            .count();
        assert!(
            occupied > 200 && occupied <= CORNER_CACHE_SLOTS,
            "expected bounded filled cache, got {occupied}"
        );
    }
}
