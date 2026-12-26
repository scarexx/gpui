//! What shapes are filled with.

use crate::DamageRegion;
use gpui::{Background, BackgroundKind, Bounds, Hsla, ScaledPixels};

use crate::{
    blend::{self, Channels, Color, Layer, Layers, Wash},
    gradient::{Direction, Gradient, Ramps},
};

/// Fills the pixels of a shape.
pub(crate) trait Paint {
    /// Draws over a row that starts at column `x` and is inside the shape.
    fn fill(&mut self, row: &mut [u32], x: i32, y: i32);

    /// Draws over the four pixels from column `x` on, of which the shape covers only a part.
    fn cover(&mut self, pixels: &mut [u32; 4], x: i32, y: i32, coverage: &[f32; 4]);

    /// Draws over a row where every pixel has the same partial coverage.
    fn fill_uniform(&mut self, row: &mut [u32], x: i32, y: i32, coverage: f32) {
        cover_row(self, row, x, y, coverage);
    }
}

fn cover_row<P: Paint + ?Sized>(paint: &mut P, row: &mut [u32], x: i32, y: i32, coverage: f32) {
    let length = row.len();
    for offset in (0..length).step_by(4) {
        let coverage = std::array::from_fn(|index| {
            if offset + index < length {
                coverage
            } else {
                0.0
            }
        });
        blend::with_four(row, offset, |pixels| {
            paint.cover(pixels, x + offset as i32, y, &coverage);
        });
    }
}

/// Four pixels in a row.
#[derive(Clone, Copy, Default)]
pub(crate) struct Four {
    pub(crate) channels: [Channels; 4],
    pub(crate) alpha: [f32; 4],
}

impl Four {
    pub(crate) fn new(colors: [Color; 4]) -> Self {
        Self {
            channels: colors.map(blend::channels),
            alpha: colors.map(|[.., alpha]| alpha),
        }
    }
}

/// The background of a quad or a path.
pub(crate) enum BackgroundPaint<'a> {
    Solid {
        color: Color,
        wash: Wash,
        four: Four,
    },
    Varied(VariedPaint<'a>),
}

impl<'a> BackgroundPaint<'a> {
    /// Prepares to draw the pixels in `area` of a background that extends over `bounds`.
    pub(crate) fn new(
        background: &Background,
        bounds: &Bounds<ScaledPixels>,
        area: DamageRegion,
        strips: &'a mut Strips,
        ramps: &'a mut Ramps,
    ) -> Self {
        let origin = [bounds.origin.x.as_f32(), bounds.origin.y.as_f32()];
        let background = background.kind();
        let kind = match background {
            BackgroundKind::Solid(color) => return Self::solid(color),
            BackgroundKind::LinearGradient {
                angle,
                stops,
                color_space,
            } => Kind::Gradient(Gradient::new(
                angle,
                stops.map(|stop| (blend::color(stop.color), stop.percentage)),
                color_space,
                bounds,
                ramps,
            )),
            BackgroundKind::PatternSlash {
                color,
                width,
                interval,
            } => {
                let period = (width + interval) * std::f32::consts::FRAC_1_SQRT_2;
                Kind::Slash {
                    color: blend::color(color),
                    origin,
                    period,
                    threshold: period * (width / (width + interval)) / 2.0,
                }
            }
            BackgroundKind::Checkerboard { color, size } => Kind::Checkerboard {
                color: blend::color(color),
                origin,
                size,
            },
        };
        let mut place = Place {
            background,
            bounds: *bounds,
            area,
        };
        let rows = match &kind {
            Kind::Gradient(gradient) if matches!(gradient.direction, Direction::Across) => {
                place.bounds.origin.y = 0.0.into();
                place.bounds.size.height = 0.0.into();
                place.area.top = 0;
                place.area.bottom = 0;
                Some(strips.get(place))
            }
            Kind::Gradient(_) => None,
            Kind::Slash { .. } | Kind::Checkerboard { .. } => Some(strips.get(place)),
        };
        Self::Varied(VariedPaint {
            kind,
            area,
            strips: rows,
            four: Four::default(),
        })
    }

    pub(crate) fn solid(color: Hsla) -> Self {
        let color = blend::color(color);
        let channels = blend::channels(color);
        Self::Solid {
            color,
            wash: Wash::new(color),
            four: Four {
                channels: [channels; 4],
                alpha: [color[3]; 4],
            },
        }
    }

    /// The four pixels from column `x` on.
    #[inline(always)]
    pub(crate) fn four(&mut self, x: i32, y: i32) -> &Four {
        match self {
            Self::Solid { four, .. } => four,
            Self::Varied(paint) => paint.four(x, y),
        }
    }
}

impl Paint for BackgroundPaint<'_> {
    fn fill(&mut self, row: &mut [u32], x: i32, y: i32) {
        match self {
            Self::Solid { wash, .. } => wash.blend(row),
            Self::Varied(paint) => paint.fill(row, x, y),
        }
    }

    #[inline(always)]
    fn cover(&mut self, pixels: &mut [u32; 4], x: i32, y: i32, coverage: &[f32; 4]) {
        let Four { channels, alpha } = self.four(x, y);
        blend::blend_covered(pixels, channels, alpha, coverage);
    }

    #[inline(never)]
    fn fill_uniform(&mut self, row: &mut [u32], x: i32, y: i32, coverage: f32) {
        match self {
            Self::Solid { color, .. } => {
                let [b, g, r, a] = *color;
                Wash::new([b, g, r, a * coverage]).blend(row);
            }
            Self::Varied(_) => cover_row(self, row, x, y, coverage),
        }
    }
}

/// A background whose pixels differ.
pub(crate) struct VariedPaint<'a> {
    kind: Kind<'a>,
    area: DamageRegion,
    /// The rows that repeat, if the background has any.
    strips: Option<&'a mut [Option<Strip>; 4]>,
    four: Four,
}

enum Kind<'a> {
    Gradient(Gradient<'a>),
    Slash {
        color: Color,
        origin: [f32; 2],
        /// The distance between the middles of two stripes.
        period: f32,
        /// Half the width of a stripe.
        threshold: f32,
    },
    Checkerboard {
        color: Color,
        origin: [f32; 2],
        size: f32,
    },
}

/// A row that is computed once and drawn often.
enum Strip {
    Opaque(Vec<u32>),
    Translucent(Layers),
}

/// Remembers the rows of the last few backgrounds for the next band and the next frame.
#[derive(Default)]
pub(crate) struct Strips {
    remembered: Vec<Remembered>,
    /// How often a background was looked up.
    lookups: u64,
}

struct Remembered {
    place: Place,
    rows: [Option<Strip>; 4],
    /// The value of [`Strips::lookups`] when it was looked up last.
    last_lookup: u64,
}

/// What the rows of a background depend on.
#[derive(Clone, Copy, PartialEq)]
struct Place {
    background: BackgroundKind,
    bounds: Bounds<ScaledPixels>,
    area: DamageRegion,
}

impl Strips {
    /// How many backgrounds are remembered.
    const MOST: usize = 64;

    /// Entries stay where they are, because they are large and moving them takes time.
    fn get(&mut self, place: Place) -> &mut [Option<Strip>; 4] {
        self.lookups += 1;
        let mut entries = self.remembered.iter();
        let index = entries.position(|known| known.place == place);
        let index = index.unwrap_or_else(|| {
            let new = Remembered {
                place,
                rows: Default::default(),
                last_lookup: 0,
            };
            if self.remembered.len() < Self::MOST {
                self.remembered.push(new);
                return self.remembered.len() - 1;
            }
            let entries = self.remembered.iter().enumerate();
            let oldest = entries.min_by_key(|(_, known)| known.last_lookup);
            let oldest = oldest.map_or(0, |(index, _)| index);
            self.remembered[oldest] = new;
            oldest
        });
        let remembered = &mut self.remembered[index];
        remembered.last_lookup = self.lookups;
        &mut remembered.rows
    }
}

impl VariedPaint<'_> {
    fn four(&mut self, x: i32, y: i32) -> &Four {
        self.four = Four::new(std::array::from_fn(|index| self.color(x + index as i32, y)));
        &self.four
    }

    fn color(&self, x: i32, y: i32) -> Color {
        let (center_x, center_y) = (x as f32 + 0.5, y as f32 + 0.5);
        match &self.kind {
            Kind::Gradient(gradient) => gradient.pixel(x, y),
            &Kind::Slash {
                color: [b, g, r, alpha],
                origin,
                period,
                threshold,
            } => {
                let along =
                    (center_x - origin[0] + center_y - origin[1]) * std::f32::consts::FRAC_1_SQRT_2;
                let pattern = along % period;
                let distance = pattern.min(period - pattern) - threshold;
                [b, g, r, alpha * (0.5 - distance).clamp(0.0, 1.0)]
            }
            &Kind::Checkerboard {
                color: [b, g, r, alpha],
                origin,
                size,
            } => {
                let column = ((center_x - origin[0]) / size).floor();
                let row = ((center_y - origin[1]) / size).floor();
                [b, g, r, alpha * ((column + row) % 2.0).clamp(0.0, 1.0)]
            }
        }
    }

    fn fill(&mut self, row: &mut [u32], x: i32, y: i32) {
        let area = self.area;
        let width = area.right - area.left;
        // Which strip the row shows, how far to the left the strip starts, and how long it is.
        let (strip, offset, length) = match self.kind {
            Kind::Gradient(ref gradient) => match gradient.direction {
                Direction::Down => return gradient.fill_uniform(row, x, y),
                Direction::Diagonal(ramp) => return gradient.fill_diagonal(ramp, row, x, y),
                // Only the dithering changes from row to row.
                Direction::Across => (y as usize % 4, 0, width),
            },
            // The next row is the same, one pixel further left.
            Kind::Slash { .. } => (0, y - area.top, width + area.bottom - area.top),
            Kind::Checkerboard { origin, size, .. } => {
                let row = (y as f32 + 0.5 - origin[1]) / size;
                (row as usize % 2, 0, width)
            }
        };
        let Some(strips) = self.strips.take() else {
            return;
        };
        let strip = strips[strip].get_or_insert_with(|| {
            let row = y - offset;
            let colors = (area.left..area.left + length).map(|x| self.color(x, row));
            let is_opaque = matches!(&self.kind, Kind::Gradient(gradient) if gradient.is_opaque);
            if is_opaque {
                Strip::Opaque(colors.map(blend::opaque_pixel).collect())
            } else {
                let mut layers = Layers::default();
                colors.for_each(|color| layers.push(Layer::new(color)));
                Strip::Translucent(layers)
            }
        });
        let first = (x - area.left + offset) as usize;
        match strip {
            Strip::Opaque(pixels) => {
                row.copy_from_slice(&pixels[first..first + row.len()]);
            }
            Strip::Translucent(layers) => layers.blend(row, first),
        }
        self.strips = Some(strips);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{black, linear_color_stop, linear_gradient, point, size, white};

    #[test]
    fn rows_are_computed_once_for_the_last_backgrounds() {
        const MARK: u32 = 0x1234_5678;
        let bounds = |left: f32| Bounds {
            origin: point(left.into(), 0.0.into()),
            size: size(64.0.into(), 64.0.into()),
        };
        let area = |right| DamageRegion {
            left: 0,
            top: 0,
            right,
            bottom: 64,
        };
        let gradient = |end| {
            let (from, to) = (black(), white());
            linear_gradient(
                90.0,
                linear_color_stop(from, 0.0),
                linear_color_stop(to, end),
            )
        };
        let fill = |strips: &mut Strips, (end, left, right): (f32, f32, i32)| {
            let (mut row, mut ramps) = ([0; 32], Ramps::default());
            let (gradient, bounds) = (gradient(end), bounds(left));
            let mut paint =
                BackgroundPaint::new(&gradient, &bounds, area(right), strips, &mut ramps);
            paint.fill(&mut row, 0, 0);
            row[0]
        };
        let mut strips = Strips::default();
        let first = (1.0, 0.0, 64);
        assert_ne!(fill(&mut strips, first), MARK);
        let Some(Strip::Opaque(pixels)) = &mut strips.remembered[0].rows[0] else {
            panic!("the row isn't kept");
        };
        pixels[0] = MARK;
        let mut shifted = bounds(0.0);
        shifted.origin.y = 5.25.into();
        let region = DamageRegion {
            top: 5,
            bottom: 69,
            ..area(64)
        };
        let mut ramps = Ramps::default();
        let mut paint =
            BackgroundPaint::new(&gradient(1.0), &shifted, region, &mut strips, &mut ramps);
        let mut row = [0; 32];
        paint.fill(&mut row, 0, 5);
        assert_ne!(row[0], MARK);
        paint.fill(&mut row, 0, 8);
        assert_eq!(row[0], MARK);
        for other in [(0.5, 0.0, 64), (1.0, 8.0, 64), (1.0, 0.0, 32)] {
            assert_ne!(fill(&mut strips, other), MARK, "{other:?}");
            assert_eq!(fill(&mut strips, first), MARK, "after {other:?}");
        }
        let mut fill_others = |count: usize| {
            for index in 0..count {
                fill(&mut strips, (0.25, index as f32, 64));
            }
            fill(&mut strips, first)
        };
        assert_eq!(fill_others(Strips::MOST - 1), MARK);
        assert_ne!(fill_others(Strips::MOST), MARK);
    }

    #[test]
    fn sixteen_distinct_horizontal_gradients_stay_cached() {
        const MARK: u32 = 0x1234_5678;
        let bounds = Bounds {
            origin: point(0.0.into(), 0.0.into()),
            size: size(64.0.into(), 64.0.into()),
        };
        let area = DamageRegion {
            left: 0,
            top: 0,
            right: 64,
            bottom: 64,
        };
        let fill = |strips: &mut Strips, index: usize| {
            let (mut row, mut ramps) = ([0; 32], Ramps::default());
            let gradient = linear_gradient(
                90.0,
                linear_color_stop(black(), 0.0),
                linear_color_stop(white(), 0.25 + index as f32 * 0.03),
            );
            let mut paint = BackgroundPaint::new(&gradient, &bounds, area, strips, &mut ramps);
            paint.fill(&mut row, 0, 0);
            row[0]
        };
        let mut strips = Strips::default();
        assert_ne!(fill(&mut strips, 0), MARK);
        let Some(Strip::Opaque(pixels)) = &mut strips.remembered[0].rows[0] else {
            panic!("the first row is not cached");
        };
        pixels[0] = MARK;
        for index in 1..16 {
            assert_ne!(fill(&mut strips, index), MARK, "index {index}");
        }
        assert_eq!(fill(&mut strips, 0), MARK);
    }
}
