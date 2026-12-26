//! Draws `COLR` version 1 glyphs, such as the emoji Fedora installs.
//!
//! Such a glyph is a graph of outlines, gradients, transforms, clips and blend modes. Swash draws
//! every other kind of glyph, but not this one: <https://github.com/dfrg/swash/issues/21>. Once it
//! does, it can replace this module.

use anyhow::{Context as _, Result, ensure};
use gpui_util::ResultExt as _;
use skrifa::{
    FontRef, GlyphId, MetadataProvider as _,
    color::{
        Brush, Color as PaletteColor, ColorGlyph, ColorGlyphFormat, ColorPainter, ColorStop,
        CompositeMode, Extend, Transform as FontTransform,
    },
    instance::{LocationRef, NormalizedCoord, Size},
    outline::{DrawSettings, OutlineGlyphCollection, OutlineGlyphFormat, OutlinePen},
    raw::types::{BoundingBox, Point as FontPoint},
};
use swash::{
    scale::{
        Source, StrikeWith,
        image::{Content, Image},
    },
    zeno::Placement,
};
use tiny_skia::{
    BlendMode, Color, FillRule, FilterQuality, GradientStop, LinearGradient, Paint, Path,
    PathBuilder, Pattern, Pixmap, Point, RadialGradient, Rect, Shader, SpreadMode, SweepGradient,
    Transform,
};

/// The most pixels an image and the layers above it may have together, at 4 bytes per pixel.
const MAX_LAYER_PIXELS: u64 = 1 << 24;

/// The most work a glyph may take, counted in pixels to fill. Skrifa limits the number and depth of
/// paints, but not their size.
const MAX_WORK: u64 = 1 << 28;

/// The work of reading a segment of an outline. It also limits the memory for the clips of layers.
const WORK_PER_SEGMENT: u64 = 1 << 6;

/// The work of a segment in a row of pixels, which tiny-skia scans four times.
const WORK_PER_CROSSING: u64 = 1 << 7;

/// Draws a glyph from its paint graph, or returns `None` if it has none. The image is empty if
/// there is nothing to see.
pub(crate) fn render(
    font_data: &[u8],
    face_index: u32,
    coords: &[swash::NormalizedCoord],
    glyph_id: u16,
    pixels_per_em: f32,
) -> Result<Option<Image>> {
    if !pixels_per_em.is_finite() || pixels_per_em <= 0. {
        return Ok(None);
    }
    let font = FontRef::from_index(font_data, face_index)?;
    let Some(glyph) = font
        .color_glyphs()
        .get_with_format(GlyphId::new(glyph_id.into()), ColorGlyphFormat::ColrV1)
    else {
        return Ok(None);
    };
    // Skrifa can also read `CFF ` and `VARC` outlines, but a single one may take a million steps.
    let format = OutlineGlyphFormat::Glyf;
    let Some(outlines) = OutlineGlyphCollection::with_format(&font, format) else {
        return Ok(None);
    };
    let coords = coords
        .iter()
        .map(|&coord| NormalizedCoord::from_bits(coord))
        .collect::<Vec<_>>();
    let location = LocationRef::new(&coords);
    let palettes = font.color_palettes();
    let palette = palettes.get(0);
    let units_per_em = font.metrics(Size::unscaled(), location).units_per_em;
    if units_per_em == 0 {
        return Ok(None);
    }
    let scale = pixels_per_em / f32::from(units_per_em);
    if !scale.is_finite() || scale <= 0. {
        return Ok(None);
    }
    // Fonts measure up from the baseline, images measure down.
    let to_pixels = Transform::from_scale(scale, -scale);
    let mut painter = Painter {
        outlines,
        location,
        palette: palette
            .as_ref()
            .map(|palette| palette.colors())
            .unwrap_or_default(),
        transforms: vec![to_pixels],
        bounds: None,
        image: None,
        layers: Vec::new(),
        max_layers: 0,
        work_left: Some(MAX_WORK),
    };

    let bounds = match glyph.bounding_box(location, Size::unscaled()) {
        Some(clip_box) => painter.clip_box(clip_box).map(|clip| clip.bounds()),
        // Without a clip box, the outlines tell the size.
        None => {
            painter.follow(&glyph)?;
            painter.bounds
        }
    };
    let Some(bounds) = bounds else {
        return Ok(Some(Image::new()));
    };
    let bounds = bounds.round_out().context("color glyph is too large")?;
    let top = bounds
        .y()
        .checked_neg()
        .context("color glyph is too large")?;
    let width_i32 = i32::try_from(bounds.width())
        .ok()
        .context("color glyph is too large")?;
    let height_i32 = i32::try_from(bounds.height())
        .ok()
        .context("color glyph is too large")?;
    bounds
        .x()
        .checked_add(width_i32)
        .context("color glyph is too large")?;
    bounds
        .y()
        .checked_add(height_i32)
        .context("color glyph is too large")?;
    let pixels = u64::from(bounds.width()) * u64::from(bounds.height());
    ensure!(
        bounds.width() <= crate::svg_glyph::MAX_BITMAP_GLYPH_DIM
            && bounds.height() <= crate::svg_glyph::MAX_BITMAP_GLYPH_DIM
            && pixels <= MAX_LAYER_PIXELS,
        "color glyph is too large"
    );
    painter.max_layers = MAX_LAYER_PIXELS / pixels - 1;
    painter.image = Pixmap::new(bounds.width(), bounds.height());
    painter.transforms = vec![to_pixels.post_translate(-(bounds.x() as f32), -(bounds.y() as f32))];
    painter.follow(&glyph)?;
    let image = painter.image.context("no image for a color glyph")?;
    Ok(Some(Image {
        // The pixels have straight alpha, like those of a bitmap. Swash's color outlines don't.
        source: Source::ColorBitmap(StrikeWith::BestFit),
        content: Content::Color,
        placement: Placement {
            left: bounds.x(),
            top,
            width: bounds.width(),
            height: bounds.height(),
        },
        data: image.take_demultiplied(),
    }))
}

struct Painter<'a> {
    outlines: OutlineGlyphCollection<'a>,
    location: LocationRef<'a>,
    palette: &'a [PaletteColor],
    /// Transforms from font units to pixels. The last one is in effect.
    transforms: Vec<Transform>,
    /// The bounds of all outlines so far.
    bounds: Option<Rect>,
    /// What the glyph is drawn on, or `None` to only measure it.
    image: Option<Pixmap>,
    /// The layers above the image, the top one last. A layer that can't be seen is `None`.
    layers: Vec<Option<Layer>>,
    max_layers: u64,
    /// `None` once the glyph turned out to be too complex.
    work_left: Option<u64>,
}

struct Layer {
    pixmap: Pixmap,
    /// The part of the layer that is drawn on the one below.
    clip: Path,
}

impl Painter<'_> {
    /// Follows the paint graph of a glyph. Without an image, this only measures the glyph.
    fn follow(&mut self, glyph: &ColorGlyph<'_>) -> Result<()> {
        glyph.paint(self.location, self)?;
        ensure!(self.work_left.is_some(), "color glyph is too complex");
        Ok(())
    }

    fn transform(&self) -> Transform {
        self.transforms.last().copied().unwrap_or_default()
    }

    /// Returns the current transform with `next` applied before it.
    fn transform_after(&self, next: FontTransform) -> Transform {
        let next = Transform::from_row(next.xx, next.yx, next.xy, next.yy, next.dx, next.dy);
        self.transform().pre_concat(next)
    }

    fn spend(&mut self, work: u64) -> Option<()> {
        self.spend_checked(Some(work))
    }

    fn spend_checked(&mut self, work: Option<u64>) -> Option<()> {
        self.work_left = work.and_then(|work| self.work_left?.checked_sub(work));
        self.work_left.map(|_| ())
    }

    fn outline(&mut self, glyph_id: GlyphId) -> Option<Path> {
        // Skrifa follows the graph to its end, even if the glyph turned out to be too complex.
        self.work_left?;
        let mut pen = PathPen(PathBuilder::new());
        let settings = DrawSettings::unhinted(Size::unscaled(), self.location);
        self.outlines
            .get(glyph_id)?
            .draw(settings, &mut pen)
            .log_err()?;
        let outline = pen.0.finish()?.transform(self.transform())?;
        self.spend_checked(WORK_PER_SEGMENT.checked_mul(outline.len() as u64))?;
        let bounds = outline.bounds();
        self.bounds = self.bounds.map_or(Some(bounds), |all| all.join(&bounds));
        Some(outline)
    }

    fn clip_box(&self, clip_box: BoundingBox<f32>) -> Option<Path> {
        let rect = Rect::from_ltrb(
            clip_box.x_min,
            clip_box.y_min,
            clip_box.x_max,
            clip_box.y_max,
        )?;
        PathBuilder::from_rect(rect).transform(self.transform())
    }

    /// Returns the whole area of the image.
    fn canvas(&self) -> Option<Rect> {
        let image = self.image.as_ref()?;
        Rect::from_xywh(0., 0., image.width() as f32, image.height() as f32)
    }

    fn color(&self, palette_index: u16, alpha: f32) -> Color {
        let mut color = match self.palette.get(usize::from(palette_index)) {
            Some(color) => Color::from_rgba8(color.red, color.green, color.blue, color.alpha),
            // The text color, which has the index 0xFFFF, isn't known here.
            None => Color::BLACK,
        };
        color.apply_opacity(alpha);
        color
    }

    fn shader(&self, brush: Brush<'_>, transform: Transform) -> Option<Shader<'static>> {
        let point = |point: FontPoint<f32>| Point::from_xy(point.x, point.y);
        let stops = |color_stops: &[ColorStop]| {
            let stops = color_stops.iter().map(|stop| {
                GradientStop::new(stop.offset, self.color(stop.palette_index, stop.alpha))
            });
            stops.collect::<Vec<_>>()
        };
        match brush {
            Brush::Solid {
                palette_index,
                alpha,
            } => Some(Shader::SolidColor(self.color(palette_index, alpha))),
            Brush::LinearGradient {
                p0,
                p1,
                color_stops,
                extend,
            } => LinearGradient::new(
                point(p0),
                point(p1),
                stops(color_stops),
                spread_mode(extend),
                transform,
            ),
            Brush::RadialGradient {
                c0,
                r0,
                c1,
                r1,
                color_stops,
                extend,
            } => RadialGradient::new(
                point(c0),
                r0,
                point(c1),
                r1,
                stops(color_stops),
                spread_mode(extend),
                transform,
            ),
            Brush::SweepGradient {
                c0,
                start_angle,
                end_angle,
                color_stops,
                extend,
            } => SweepGradient::new(
                Point::zero(),
                // tiny-skia ignores the angles if the first one is 0 or if they are 360 degrees
                // apart: https://github.com/linebender/tiny-skia/issues/192.
                start_angle - 0.001,
                end_angle,
                stops(color_stops),
                spread_mode(extend),
                // The angles are clockwise.
                transform.pre_translate(c0.x, c0.y).pre_scale(1., -1.),
            ),
        }
    }

    /// Fills a path with a brush on the top layer.
    fn paint(&mut self, path: &Path, brush: Brush<'_>, transform: Transform) -> Option<()> {
        let stops = match &brush {
            Brush::Solid { .. } => 0,
            Brush::LinearGradient { color_stops, .. }
            | Brush::RadialGradient { color_stops, .. }
            | Brush::SweepGradient { color_stops, .. } => color_stops.len(),
        };
        // Each pixel is compared with each stop.
        self.spend_on_fill(path, 1 + stops)?;
        let shader = self.shader(brush, transform)?;
        self.fill_path(path, shader, BlendMode::SourceOver)
    }

    /// Counts the work of filling a path. Returns `None` if there is nothing to see.
    fn spend_on_fill(&mut self, path: &Path, work_per_pixel: usize) -> Option<()> {
        let visible = path.bounds().intersect(&self.canvas()?)?;
        if visible.is_empty() {
            return None;
        }
        let area = visible.round_out()?;
        let pixels = u64::from(area.width()).checked_mul(u64::from(area.height()))?;
        self.spend_checked(pixels.checked_mul(work_per_pixel as u64))?;

        // How many more segments cross a row than the one above it, as if all points were joined.
        let mut changes = vec![0i32; visible.height() as usize + 2];
        let row = |point: &Point| {
            let y = point.y.clamp(visible.top(), visible.bottom());
            (y - visible.top()) as usize
        };
        let rows = path.points().iter().map(row);
        for (from, to) in rows.clone().zip(rows.skip(1)) {
            changes[from.min(to)] += 1;
            changes[from.max(to) + 1] -= 1;
        }
        let (mut in_row, mut most_in_row, mut crossings) = (0i32, 0i32, 0i64);
        for change in changes {
            in_row += change;
            most_in_row = most_in_row.max(in_row);
            crossings += i64::from(in_row);
        }
        self.spend_checked(
            u64::try_from(crossings)
                .ok()
                .and_then(|crossings| WORK_PER_CROSSING.checked_mul(crossings)),
        )?;
        // tiny-skia keeps the segments of a row sorted, and each may have to pass all others.
        self.spend_checked(
            u64::try_from(most_in_row)
                .ok()
                .and_then(|most_in_row| (path.len() as u64).checked_mul(most_in_row)),
        )
    }

    fn fill_path(&mut self, path: &Path, shader: Shader<'_>, blend_mode: BlendMode) -> Option<()> {
        let pixmap = match self.layers.last_mut() {
            Some(layer) => &mut layer.as_mut()?.pixmap,
            None => self.image.as_mut()?,
        };
        let paint = Paint {
            shader,
            blend_mode,
            ..Paint::default()
        };
        pixmap.fill_path(path, &paint, FillRule::Winding, Transform::identity(), None);
        Some(())
    }

    /// Starts a layer that shows only inside `clip`.
    fn push(&mut self, clip: Option<Path>) {
        let layer = clip.and_then(|clip| {
            if let Some(None) = self.layers.last() {
                return None;
            }
            let image = self.image.as_ref()?;
            let (width, height) = (image.width(), image.height());
            if self.layers.len() as u64 >= self.max_layers {
                self.work_left = None;
            }
            self.spend(u64::from(width) * u64::from(height))?;
            let pixmap = Pixmap::new(width, height)?;
            Some(Layer { pixmap, clip })
        });
        self.layers.push(layer);
    }

    /// Ends the top layer and draws it on the one below.
    fn pop(&mut self, blend_mode: BlendMode) -> Option<()> {
        let Layer { pixmap, clip } = self.layers.pop()??;
        self.spend_on_fill(&clip, 1)?;
        let pattern = Pattern::new(
            pixmap.as_ref(),
            SpreadMode::Pad,
            FilterQuality::Nearest,
            1.,
            Transform::identity(),
        );
        self.fill_path(&clip, pattern, blend_mode)
    }
}

impl ColorPainter for Painter<'_> {
    fn push_transform(&mut self, transform: FontTransform) {
        self.transforms.push(self.transform_after(transform));
    }

    fn pop_transform(&mut self) {
        self.transforms.pop();
    }

    fn push_clip_glyph(&mut self, glyph_id: GlyphId) {
        let clip = self.outline(glyph_id);
        self.push(clip);
    }

    fn push_clip_box(&mut self, clip_box: BoundingBox<f32>) {
        self.push(self.clip_box(clip_box));
    }

    fn pop_clip(&mut self) {
        self.pop(BlendMode::SourceOver);
    }

    fn fill(&mut self, brush: Brush<'_>) {
        if let Some(canvas) = self.canvas() {
            self.paint(&PathBuilder::from_rect(canvas), brush, self.transform());
        }
    }

    fn fill_glyph(
        &mut self,
        glyph_id: GlyphId,
        brush_transform: Option<FontTransform>,
        brush: Brush<'_>,
    ) {
        if let Some(outline) = self.outline(glyph_id) {
            let transform = match brush_transform {
                Some(transform) => self.transform_after(transform),
                None => self.transform(),
            };
            self.paint(&outline, brush, transform);
        }
    }

    fn push_layer(&mut self, _composite_mode: CompositeMode) {
        self.push(self.canvas().map(PathBuilder::from_rect));
    }

    fn pop_layer_with_mode(&mut self, composite_mode: CompositeMode) {
        self.pop(blend_mode(composite_mode));
    }
}

struct PathPen(PathBuilder);

impl OutlinePen for PathPen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, y);
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0.quad_to(cx0, cy0, x, y);
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.cubic_to(cx0, cy0, cx1, cy1, x, y);
    }

    fn close(&mut self) {
        self.0.close();
    }
}

fn spread_mode(extend: Extend) -> SpreadMode {
    match extend {
        Extend::Pad | Extend::Unknown => SpreadMode::Pad,
        Extend::Repeat => SpreadMode::Repeat,
        Extend::Reflect => SpreadMode::Reflect,
    }
}

fn blend_mode(composite_mode: CompositeMode) -> BlendMode {
    match composite_mode {
        CompositeMode::Clear | CompositeMode::Unknown => BlendMode::Clear,
        CompositeMode::Src => BlendMode::Source,
        CompositeMode::Dest => BlendMode::Destination,
        CompositeMode::SrcOver => BlendMode::SourceOver,
        CompositeMode::DestOver => BlendMode::DestinationOver,
        CompositeMode::SrcIn => BlendMode::SourceIn,
        CompositeMode::DestIn => BlendMode::DestinationIn,
        CompositeMode::SrcOut => BlendMode::SourceOut,
        CompositeMode::DestOut => BlendMode::DestinationOut,
        CompositeMode::SrcAtop => BlendMode::SourceAtop,
        CompositeMode::DestAtop => BlendMode::DestinationAtop,
        CompositeMode::Xor => BlendMode::Xor,
        CompositeMode::Plus => BlendMode::Plus,
        CompositeMode::Screen => BlendMode::Screen,
        CompositeMode::Overlay => BlendMode::Overlay,
        CompositeMode::Darken => BlendMode::Darken,
        CompositeMode::Lighten => BlendMode::Lighten,
        CompositeMode::ColorDodge => BlendMode::ColorDodge,
        CompositeMode::ColorBurn => BlendMode::ColorBurn,
        CompositeMode::HardLight => BlendMode::HardLight,
        CompositeMode::SoftLight => BlendMode::SoftLight,
        CompositeMode::Difference => BlendMode::Difference,
        CompositeMode::Exclusion => BlendMode::Exclusion,
        CompositeMode::Multiply => BlendMode::Multiply,
        CompositeMode::HslHue => BlendMode::Hue,
        CompositeMode::HslSaturation => BlendMode::Saturation,
        CompositeMode::HslColor => BlendMode::Color,
        CompositeMode::HslLuminosity => BlendMode::Luminosity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColorV1.ttf");

    fn render_character(character: char, pixels_per_em: f32) -> Result<Image> {
        let charmap = FontRef::new(FONT)?.charmap();
        let glyph_id = charmap.map(character).context("no such character")?;
        let glyph_id = u16::try_from(glyph_id.to_u32())?;
        let image = render(FONT, 0, &[], glyph_id, pixels_per_em)?;
        image.context("nothing is drawn")
    }

    /// Asserts how a character looks at 10 pixels per em, where a pixel is 100 font units wide. The
    /// letters of a row are the strongest colors of its pixels: red, blue or black, in lower case
    /// if half transparent.
    #[track_caller]
    fn assert_drawn(character: char, left: i32, top: i32, expected: &[&str]) {
        let image = render_character(character, 10.).unwrap();
        let rows = image
            .data
            .chunks_exact(4 * image.placement.width as usize)
            .map(|row| {
                let pixels = row.chunks_exact(4).map(|pixel| match pixel {
                    [.., 0] => '.',
                    [0, 0, 0, 127 | 128] => 'k',
                    [0, 0, 255, 127 | 128] => 'b',
                    [red, _, blue, 255] if red > blue => 'R',
                    [red, _, blue, 255] if red < blue => 'B',
                    _ => '?',
                });
                pixels.collect::<String>()
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, expected);
        assert_eq!((image.placement.left, image.placement.top), (left, top));
    }

    #[test]
    fn linear_gradient_is_cut_at_the_clip_box() {
        assert_drawn('L', 1, 3, &["RRBB"; 3]);
    }

    #[test]
    fn radial_gradient_starts_in_the_center() {
        assert_drawn(
            'R',
            0,
            6,
            &["BBBBBB", "BRRRRB", "BRRRRB", "BRRRRB", "BRRRRB", "BBBBBB"],
        );
    }

    #[test]
    fn sweep_gradient_turns_counterclockwise() {
        assert_drawn(
            'S',
            0,
            6,
            &["RRRRRR", "RRRRRR", "RRRRRR", "RRRBBB", "RRRBBB", "RRRBBB"],
        );
    }

    #[test]
    fn source_is_composed_with_the_backdrop() {
        assert_drawn(
            'C',
            0,
            9,
            &[
                ".........",
                ".........",
                ".........",
                "RRRBBB...",
                "RRRBBB...",
                "RRRBBB...",
                "RRRRRR...",
                "RRRRRR...",
                "RRRRRR...",
            ],
        );
    }

    #[test]
    fn outline_in_an_outline_is_clipped() {
        assert_drawn(
            'N',
            0,
            9,
            &[
                ".........",
                ".........",
                ".........",
                "...bbb...",
                "...bbb...",
                "...bbb...",
                ".........",
                ".........",
                ".........",
            ],
        );
    }

    #[test]
    fn graph_without_an_outline_is_empty() {
        let image = render_character('E', 10.).unwrap();
        assert!(image.data.is_empty());
    }

    #[test]
    fn text_color_is_black() {
        assert_drawn('T', 0, 6, &["kkkkkk"; 6]);
    }

    #[test]
    fn glyph_over_a_limit_is_refused() {
        assert!(render_character('H', 1.).is_ok());
        for (character, pixels_per_em, expected) in [
            ('H', 40., "too complex"),
            ('H', 100., "too large"),
            // This one has a layer.
            ('C', 4000., "too complex"),
            // This one fills 4,900 outlines of 170 segments.
            ('O', 1., "too complex"),
        ] {
            let error = render_character(character, pixels_per_em).err().unwrap();
            assert_eq!(error.to_string(), format!("color glyph is {expected}"));
        }
    }

    #[test]
    fn invalid_sizes_and_zero_units_per_em_are_not_drawn() {
        let charmap = FontRef::new(FONT).unwrap().charmap();
        let glyph_id = u16::try_from(charmap.map('L').unwrap().to_u32()).unwrap();
        for size in [0., -10., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                render(FONT, 0, &[], glyph_id, size).unwrap().is_none(),
                "expected None for pixels_per_em={size}"
            );
        }

        let mut zero_upem = FONT.to_vec();
        let head = FontRef::new(FONT)
            .unwrap()
            .table_directory
            .table_records()
            .iter()
            .find(|r| r.tag == skrifa::Tag::new(b"head"))
            .unwrap();
        let head_off = head.offset.get() as usize;
        zero_upem[head_off + 18..head_off + 20].copy_from_slice(&0u16.to_be_bytes());
        assert!(render(&zero_upem, 0, &[], glyph_id, 10.).unwrap().is_none());
    }

    #[test]
    fn single_axis_over_max_bitmap_dim_is_refused() {
        // 'L' is 4x3 pixels at 10 ppem (400x300 font units), so at 10_250 ppem it is 4100x3075:
        // fewer than `MAX_LAYER_PIXELS` (12.6M <= 16.7M) yet wider than `MAX_BITMAP_GLYPH_DIM`.
        let error = render_character('L', 10_250.).err().unwrap();
        assert_eq!(error.to_string(), "color glyph is too large");
    }
}
