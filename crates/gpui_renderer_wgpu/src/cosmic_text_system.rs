mod choose_fallback;
mod complex_line;
#[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
mod fontconfig;
mod simple_line;
#[cfg(test)]
mod system_fallback_tests;

use anyhow::{Context as _, Ok, Result};
use cosmic_text::{
    Attrs, AttrsList, Ellipsize, Fallback as _, Family, Font as CosmicTextFont,
    FontFeatures as CosmicFontFeatures, FontSystem, ShapeBuffer, ShapeLine, ShapeSpan, ShapeWord,
    Stretch, Style, Weight,
    fallback::{FontFallbackIter, PlatformFallback},
    skrifa::{
        MetadataProvider as _, Tag as SkrifaTag,
        raw::{
            FontRead as _, FontRef, TableProvider as _,
            tables::cmap::{CmapSubtable, PlatformId},
        },
    },
};
use gpui::{
    Bounds, ColorBitmapSupport, ColorGlyphSupport, ColorSvgSupport, ColrSupport, DevicePixels,
    FallbackFontClass, Font, FontData, FontFaceInfo, FontFallbacks, FontFeatures, FontId,
    FontMetrics, FontRun, GenericFontFamily, GlyphId, IsZero as _, LineLayout, MissingGlyph,
    MissingGlyphSink, Pixels, PlatformTextSystem, RenderGlyphParams, SUBPIXEL_VARIANTS_X,
    SUBPIXEL_VARIANTS_Y, ShapedGlyph, ShapedRun, SharedString, Size, TextRenderingMode,
    has_emoji_presentation, point, px, size, starts_or_requests_emoji, swap_rgba_pa_to_bgra,
};

use gpui_util::{
    ResultExt as _,
    collections::{FxHashMap, FxHashSet},
};
use itertools::Itertools;
use parking_lot::{Mutex, MutexGuard, RwLock};
use skrifa::bitmap::{BitmapFormat, BitmapStrikes};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    iter::Peekable,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use swash::{
    scale::{Render, ScaleContext, Source, StrikeWith, outline::Outline},
    zeno::{Format, Mask, Origin, Placement, Scratch, Style as ZenoStyle, Transform, Vector},
};
use unicode_script::{Script, UnicodeScript as _};
use unicode_segmentation::UnicodeSegmentation;

use crate::{
    color_bitmap::{ColorBitmapOutcome, ColorBitmaps},
    hinted_outlines::{HintedOutlines, OutlineKey},
    paint_graph, svg_glyph,
};
use simple_line::SimpleWords;

/// How much text is shaped before words unused since the last trim leave the shaped word cache.
const SHAPED_TEXT_BEFORE_TRIM: usize = 32 * 1024;

pub struct CosmicTextSystem(RwLock<CosmicTextSystemState>, Mutex<Rasterizer>);

struct RasterFont {
    font: Arc<CosmicTextFont>,
    coords: Vec<swash::NormalizedCoord>,
    slanted: bool,
    hinted_sizes: crate::hinted_sizes::HintedSizes,
}

enum PendingGlyph {
    None,
    /// `outlines` holds the scaled, hinted outline for `params`.
    Outline(RenderGlyphParams),
    /// `scratch_image` holds the rendered bitmap or color image for `params`.
    Image(RenderGlyphParams),
}

struct Rasterizer {
    scale_context: ScaleContext,
    zeno_scratch: Scratch,
    scratch_outline: Outline,
    outlines: HintedOutlines,
    scratch_image: swash::scale::image::Image,
    color_bitmaps: ColorBitmaps,
    pending_glyph: PendingGlyph,
    /// Append-only mirror of `CosmicTextSystemState::loaded_fonts`, synced lazily
    /// so warm glyph measurement and rasterization never contend with `layout_line`.
    fonts: Vec<RasterFont>,
}

impl Rasterizer {
    fn new() -> Self {
        Self {
            scale_context: ScaleContext::new(),
            zeno_scratch: Scratch::new(),
            scratch_outline: Outline::new(),
            outlines: HintedOutlines::default(),
            scratch_image: swash::scale::image::Image::new(),
            color_bitmaps: ColorBitmaps::new(),
            pending_glyph: PendingGlyph::None,
            fonts: Vec::new(),
        }
    }

    fn typographic_bounds(&mut self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        let raster_font = &self.fonts[font_id.0];
        let mut scaler = self
            .scale_context
            .builder(raster_font.font.as_swash())
            .normalized_coords(&raster_font.coords)
            .build();
        let glyph = u16::try_from(glyph_id.0)?;
        let mut outline = scaler
            .scale_color_outline(glyph)
            .or_else(|| scaler.scale_outline(glyph))
            .context("glyph has no scalable outline")?;
        if raster_font.slanted {
            outline.transform(&SLANT);
        }
        let bounds = outline.bounds();
        Ok(Bounds::from_corners(
            point(bounds.min.x, bounds.min.y),
            point(bounds.max.x, bounds.max.y),
        ))
    }

    fn raster_size(&mut self, params: &RenderGlyphParams) -> Pixels {
        let raster_font = &mut self.fonts[params.font_id.0];
        let pixel_size = f32::from(params.font_size) * params.scale_factor;
        if !pixel_size.is_finite() || pixel_size <= 0.0 {
            return params.font_size;
        }
        raster_font
            .hinted_sizes
            .whole_size(&raster_font.font, &raster_font.coords, pixel_size)
            .map_or(params.font_size, |size| px(size / params.scale_factor))
    }

    fn raster_bounds(&mut self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let glyph_id: u16 = params.glyph_id.0.try_into()?;
        let pixel_size = f32::from(params.font_size) * params.scale_factor;
        if !pixel_size.is_finite() || pixel_size <= 0.0 {
            self.pending_glyph = PendingGlyph::None;
            return Ok(Bounds::default());
        }
        let subpixel_offset = subpixel_offset(params);

        if !params.is_emoji {
            self.pending_glyph = PendingGlyph::None;
            let key = outline_key(params);
            if self.outlines.get(key).is_none() {
                let raster_font = &self.fonts[params.font_id.0];
                let mut scaler = self
                    .scale_context
                    .builder(raster_font.font.as_swash())
                    .size(pixel_size)
                    .hint(true)
                    .normalized_coords(&raster_font.coords)
                    .build();

                let bitmap_width = scaler
                    .has_bitmaps()
                    .then(|| bitmap_width(&raster_font.font, glyph_id, pixel_size))
                    .flatten();
                if bitmap_width == Some(0) {
                    return Ok(Bounds::default());
                }
                if bitmap_width.is_some() {
                    self.scratch_image.clear();
                    if scaler.scale_bitmap_into(
                        glyph_id,
                        StrikeWith::ExactSize,
                        &mut self.scratch_image,
                    ) {
                        let bounds = placement_to_bounds(self.scratch_image.placement);
                        if !bounds.is_zero() {
                            self.pending_glyph = PendingGlyph::Image(params.clone());
                        }
                        return Ok(bounds);
                    }
                }

                if scaler.has_outlines()
                    && scaler.scale_outline_into(glyph_id, &mut self.scratch_outline)
                {
                    if raster_font.slanted {
                        self.scratch_outline.transform(&SLANT);
                    }
                    self.outlines.insert(key, self.scratch_outline.clone());
                }
            }

            if let Some(outline) = self.outlines.get(key) {
                let placement = outline_placement(
                    outline,
                    &mut self.zeno_scratch,
                    subpixel_offset,
                    params.subpixel_rendering,
                );
                let bounds = placement_to_bounds(placement);
                if !bounds.is_zero() {
                    self.pending_glyph = PendingGlyph::Outline(params.clone());
                }
                return Ok(bounds);
            }
            return Ok(Bounds::default());
        }

        self.pending_glyph = PendingGlyph::None;
        self.scratch_image.clear();
        if !self.render_glyph_image_into(params, glyph_id, subpixel_offset)? {
            return Ok(Bounds::default());
        }
        let bounds = placement_to_bounds(self.scratch_image.placement);
        if !bounds.is_zero() {
            self.pending_glyph = PendingGlyph::Image(params.clone());
        }
        Ok(bounds)
    }

    #[profiling::function]
    fn rasterize_glyph(
        &mut self,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if glyph_bounds.size.width.0 == 0 || glyph_bounds.size.height.0 == 0 {
            anyhow::bail!("glyph bounds are empty");
        }

        // The bounds can come from a cache, and another glyph can be the last one measured.
        if !matches!(
            &self.pending_glyph,
            PendingGlyph::Outline(key) | PendingGlyph::Image(key) if key == params
        ) {
            self.raster_bounds(params)?;
        }

        let bitmap_size = glyph_bounds.size;
        let subpixel_offset = subpixel_offset(params);
        let (content, source, mut data) = match &self.pending_glyph {
            PendingGlyph::Outline(key) if key == params => {
                self.pending_glyph = PendingGlyph::None;
                let format = if params.subpixel_rendering {
                    Format::subpixel_bgra()
                } else {
                    Format::Alpha
                };
                let left = glyph_bounds.origin.x.0;
                let bottom = glyph_bounds.origin.y.0 + bitmap_size.height.0;
                let outline = self.outlines.get(outline_key(params));
                let outline = outline.context("the outline isn't kept")?;
                let mut data = Vec::new();
                Mask::with_scratch(outline.path(), &mut self.zeno_scratch)
                    .format(format)
                    .origin(Origin::BottomLeft)
                    .size(bitmap_size.width.0 as u32, bitmap_size.height.0 as u32)
                    .offset(Vector::new(-left as f32, bottom as f32))
                    .render_offset(subpixel_offset)
                    .inspect(|fmt, w, h| {
                        data.resize(fmt.buffer_size(w, h), 0);
                    })
                    .render_into(&mut data[..], None);
                let content = if params.subpixel_rendering {
                    swash::scale::image::Content::SubpixelMask
                } else {
                    swash::scale::image::Content::Mask
                };
                (content, Source::Outline, data)
            }
            PendingGlyph::Image(key) if key == params => {
                self.pending_glyph = PendingGlyph::None;
                (
                    self.scratch_image.content,
                    self.scratch_image.source,
                    std::mem::take(&mut self.scratch_image.data),
                )
            }
            _ => anyhow::bail!("no glyph image for nonempty raster bounds"),
        };

        match content {
            swash::scale::image::Content::Color | swash::scale::image::Content::SubpixelMask => {
                // Convert from RGBA to BGRA. Swash blends color layers into premultiplied pixels.
                let premultiplied = match source {
                    Source::ColorOutline(_) => true,
                    Source::ColorBitmap(_) | Source::Bitmap(_) | Source::Outline => false,
                };
                for pixel in data.chunks_exact_mut(4) {
                    if premultiplied {
                        swap_rgba_pa_to_bgra(pixel);
                    } else {
                        pixel.swap(0, 2);
                    }
                }
                Ok((bitmap_size, data))
            }
            swash::scale::image::Content::Mask => {
                if params.is_emoji {
                    // Only reached when swash fell back to the plain outline for a glyph sent
                    // to the BGRA polychrome atlas; emoji drawn in color are `Content::Color`.
                    // Draw it black, as DirectWrite does.
                    let expanded = data.iter().flat_map(|&a| [0, 0, 0, a]).collect();
                    Ok((bitmap_size, expanded))
                } else if params.subpixel_rendering {
                    // We must always return RGBA data when subpixel rendering is requested.
                    let expanded = data.iter().flat_map(|&a| [a, a, a, a]).collect();
                    Ok((bitmap_size, expanded))
                } else {
                    Ok((bitmap_size, data))
                }
            }
        }
    }

    /// Draws an emoji into `scratch_image`. [`Self::rasterize_glyph`] draws the other glyphs.
    fn render_glyph_image_into(
        &mut self,
        params: &RenderGlyphParams,
        glyph_id: u16,
        subpixel_offset: Vector,
    ) -> Result<bool> {
        let raster_font = &self.fonts[params.font_id.0];
        let font_ref = raster_font.font.as_swash();
        let pixel_size = f32::from(params.font_size) * params.scale_factor;
        if !pixel_size.is_finite() || pixel_size <= 0.0 {
            return Ok(false);
        }

        // Emoji lie on whole pixels, so there is no subpixel offset.
        let image = paint_graph::render(
            raster_font.font.data(),
            raster_font.font.as_peniko().index,
            &raster_font.coords,
            glyph_id,
            pixel_size,
        );
        // A glyph that can't be drawn gets its plain outline below.
        if let Some(Some(image)) = image.log_err() {
            self.scratch_image = image;
            return Ok(true);
        }
        if let Some(image) = svg_glyph::render(
            raster_font.font.data(),
            raster_font.font.as_peniko().index,
            glyph_id,
            pixel_size,
        ) {
            self.scratch_image = image;
            return Ok(true);
        }
        // Swash would draw the same bitmap below, but takes much longer to decode and scale it.
        // When a color bitmap is broken or exceeds size limits, skip swash's unbounded bitmap
        // scaler and fall back to outlines instead of overflowing or OOMing.
        let sources: &[Source] = match self.color_bitmaps.render_into(
            raster_font.font.data(),
            raster_font.font.as_peniko().index,
            glyph_id,
            pixel_size,
            &mut self.scratch_image,
        ) {
            ColorBitmapOutcome::Drawn => return Ok(true),
            ColorBitmapOutcome::Fallback => &[
                Source::ColorOutline(0),
                Source::ColorBitmap(StrikeWith::BestFit),
                Source::Outline,
            ],
            ColorBitmapOutcome::Refused => &[Source::ColorOutline(0), Source::Outline],
        };

        let mut scaler = self
            .scale_context
            .builder(font_ref)
            .size(pixel_size)
            .hint(true)
            .normalized_coords(&raster_font.coords)
            .build();

        let mut renderer = Render::new(sources);
        if params.subpixel_rendering {
            // There seems to be a bug in Swash where the B and R values are swapped.
            renderer
                .format(Format::subpixel_bgra())
                .offset(subpixel_offset);
        } else {
            renderer.format(Format::Alpha).offset(subpixel_offset);
        }

        Ok(renderer.render_into(&mut scaler, glyph_id, &mut self.scratch_image))
    }
}

/// Slants the glyphs of a family without an italic face, as much as Skia does.
const SLANT: Transform = Transform {
    xx: 1.,
    xy: 0.,
    yx: 0.25,
    yy: 1.,
    x: 0.,
    y: 0.,
};

fn outline_key(params: &RenderGlyphParams) -> OutlineKey {
    let pixel_size = f32::from(params.font_size) * params.scale_factor;
    OutlineKey::new(params.font_id, params.glyph_id, pixel_size)
}

/// The width of the bitmap that swash takes for [`StrikeWith::ExactSize`], or `None` if the font has
/// none for this glyph and size. This expects a single set of bitmaps for each size.
///
/// Swash [panics][1] when it decodes a bitmap of width 0, as Anonymous Pro has for its space. For a
/// glyph without a bitmap, it takes [the one of the next glyph][2].
///
/// [1]: https://github.com/dfrg/swash/issues/139
/// [2]: https://github.com/dfrg/swash/pull/157
fn bitmap_width(font: &CosmicTextFont, glyph_id: u16, pixel_size: f32) -> Option<u32> {
    let font = skrifa::FontRef::from_index(font.data(), font.as_peniko().index).ok()?;
    let strikes = BitmapStrikes::with_format(&font, BitmapFormat::Ebdt)?;
    let bitmap = strikes
        .iter()
        .filter(|strike| strike.ppem() == pixel_size.trunc())
        .find_map(|strike| strike.get(glyph_id.into()))?;
    Some(bitmap.width)
}

#[inline]
fn subpixel_offset(params: &RenderGlyphParams) -> Vector {
    Vector::new(
        params.subpixel_variant.x as f32 / SUBPIXEL_VARIANTS_X as f32,
        params.subpixel_variant.y as f32 / SUBPIXEL_VARIANTS_Y as f32,
    )
}

#[inline]
fn placement_to_bounds(placement: Placement) -> Bounds<DevicePixels> {
    let Some(top) = placement.top.checked_neg() else {
        return Bounds::default();
    };
    let (Some(width), Some(height)) = (
        i32::try_from(placement.width).ok(),
        i32::try_from(placement.height).ok(),
    ) else {
        return Bounds::default();
    };
    if placement.left.checked_add(width).is_none() || top.checked_add(height).is_none() {
        return Bounds::default();
    }
    Bounds {
        origin: point(placement.left.into(), top.into()),
        size: size(width.into(), height.into()),
    }
}

/// How far `Format::subpixel_bgra` moves the outline to each side for the first and last color.
const SUBPIXEL_COLOR_OFFSET: f32 = 0.3;

/// Computes the `zeno::Mask` placement for `outline` with `Origin::BottomLeft`
/// and `Fill::NonZero` without rasterizing pixels. Unlike that of `zeno::Mask`, it has room
/// for the ink of all three colors with `subpixel_rendering`.
#[inline]
fn outline_placement(
    outline: &Outline,
    scratch: &mut Scratch,
    offset: Vector,
    subpixel_rendering: bool,
) -> Placement {
    let mut bounds = scratch.bounds(outline.path(), ZenoStyle::default(), None);
    if subpixel_rendering && bounds.width() > 0. {
        bounds.min.x -= SUBPIXEL_COLOR_OFFSET;
        bounds.max.x += SUBPIXEL_COLOR_OFFSET;
    }
    bounds.min = (bounds.min + offset).floor();
    bounds.max = (bounds.max + offset).ceil();
    let bounds_offset = Vector::new(-bounds.min.x, -bounds.min.y);
    let width = bounds.width() as u32;
    let height = bounds.height() as u32;
    let left = -bounds_offset.x as i32;
    let top = ((-bounds_offset.y).floor() + height as f32) as i32;
    Placement {
        left,
        top,
        width,
        height,
    }
}

/// The desktop's preferred antialiasing, which [`TextRenderingMode::PlatformDefault`] resolves to.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SystemTextRenderingMode {
    /// Subpixel antialiasing for a horizontal RGB panel.
    #[default]
    Subpixel,
    /// Grayscale antialiasing.
    Grayscale,
}

impl From<SystemTextRenderingMode> for TextRenderingMode {
    fn from(mode: SystemTextRenderingMode) -> Self {
        match mode {
            SystemTextRenderingMode::Subpixel => Self::Subpixel,
            SystemTextRenderingMode::Grayscale => Self::Grayscale,
        }
    }
}

/// The spelling of `locale` that cosmic-text picks the font of Han characters by.
///
/// cosmic-text 0.19 only knows "ja", "ko", "zh-HK" and "zh-TW". For any other locale, such as
/// "ja-JP", it picks the Simplified Chinese font. Remove this once we use a version of
/// cosmic-text that includes <https://github.com/pop-os/cosmic-text/pull/522>.
fn han_fallback_locale(locale: String) -> String {
    let has = |names: [&str; 2]| {
        let mut subtags = locale.split(['-', '_']);
        subtags.any(|subtag| names.iter().any(|name| subtag.eq_ignore_ascii_case(name)))
    };
    match locale.split(['-', '_']).next() {
        Some("ja") => "ja".to_owned(),
        Some("ko") => "ko".to_owned(),
        // Simplified characters are the default, also in Hong Kong if the locale asks for them.
        Some("zh") if has(["Hans", "CN"]) => locale,
        Some("zh") if has(["HK", "MO"]) => "zh-HK".to_owned(),
        Some("zh") if has(["TW", "Hant"]) => "zh-TW".to_owned(),
        _ => locale,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FontKey {
    family: SharedString,
    features: FontFeatures,
    fallbacks: Option<FontFallbacks>,
}

impl FontKey {
    fn new(family: SharedString, features: FontFeatures, fallbacks: Option<FontFallbacks>) -> Self {
        Self {
            family,
            features,
            fallbacks,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LoadedFontKey {
    database_id: cosmic_text::fontdb::ID,
    font: FontKey,
    /// The weight a variable face is drawn at; a face's own weight otherwise.
    weight: u16,
    /// The weight the font was requested at, which its fallback faces follow.
    requested_weight: u16,
    /// Whether an upright face stands in for an italic one.
    slanted: bool,
}

#[derive(Clone, Copy)]
struct FamilyCandidate {
    database_id: cosmic_text::fontdb::ID,
    from_system_db: bool,
    weight: cosmic_text::Weight,
    weight_axis: Option<WeightAxis>,
    can_be_primary: bool,
}

const UNLOADED_FALLBACK: usize = usize::MAX;
const UNAVAILABLE_FALLBACK: usize = usize::MAX - 1;

struct UserFallbackCandidate {
    database_id: cosmic_text::fontdb::ID,
    from_system_db: bool,
    family: SharedString,
    /// The weight to load and draw this face at (clamped to `weight_axis` if variable).
    weight: cosmic_text::Weight,
    weight_axis: Option<WeightAxis>,
    features: FontFeatures,
    loaded_font_id: AtomicUsize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SystemFallbackFacesKey {
    family_name: Option<&'static str>,
    weight: u16,
    style: Style,
    stretch: Stretch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SystemFallbackProbeKey {
    character: char,
    script: Option<Script>,
    weight: u16,
    style: Style,
    stretch: Stretch,
}

/// A face of a family that cosmic-text prefers for a script or for symbols.
#[derive(Debug, Clone, Copy)]
struct PreferredFace {
    id: cosmic_text::fontdb::ID,
    family: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SystemFallbackOutcome {
    Promoted,
    Covered,
    Uncovered,
}

enum ExcludedFace {
    File(std::path::PathBuf, u32),
    Binary(usize, u32),
}

impl ExcludedFace {
    fn from_face(face: &cosmic_text::fontdb::FaceInfo) -> Self {
        match &face.source {
            cosmic_text::fontdb::Source::File(path)
            | cosmic_text::fontdb::Source::SharedFile(path, _) => {
                Self::File(path.clone(), face.index)
            }
            cosmic_text::fontdb::Source::Binary(data) => {
                Self::Binary(Arc::as_ptr(data) as *const () as usize, face.index)
            }
        }
    }

    fn matches(&self, face: &cosmic_text::fontdb::FaceInfo) -> bool {
        match (self, &face.source) {
            (
                Self::File(path, index),
                cosmic_text::fontdb::Source::File(other)
                | cosmic_text::fontdb::Source::SharedFile(other, _),
            ) => *index == face.index && path == other,
            (Self::Binary(ptr, index), cosmic_text::fontdb::Source::Binary(data)) => {
                *index == face.index && *ptr == Arc::as_ptr(data) as *const () as usize
            }
            _ => false,
        }
    }
}

enum SystemFontFamily {
    Named(String),
    #[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
    Fontconfig {
        /// What Fontconfig prefers, which its own thread asks for.
        preferred: Arc<std::sync::OnceLock<Option<String>>>,
        name: std::sync::OnceLock<String>,
    },
}

impl From<&str> for SystemFontFamily {
    fn from(name: &str) -> Self {
        Self::Named(name.to_owned())
    }
}

impl SystemFontFamily {
    /// Fontconfig reads its configuration for this answer, which takes a few milliseconds. The
    /// first window needs it for the default UI font, so it is asked for right away on a thread.
    #[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
    fn ask_fontconfig() -> Self {
        let preferred = Arc::new(std::sync::OnceLock::new());
        std::thread::Builder::new()
            .name("Default font".to_owned())
            .spawn({
                let preferred = preferred.clone();
                move || {
                    preferred.get_or_init(fontconfig::sans_serif_family);
                }
            })
            .log_err();
        Self::Fontconfig {
            preferred,
            name: Default::default(),
        }
    }

    fn name(&self, _system_db: &cosmic_text::fontdb::Database) -> &str {
        match self {
            Self::Named(name) => name,
            #[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
            Self::Fontconfig { preferred, name } => name.get_or_init(|| {
                preferred
                    .get_or_init(fontconfig::sans_serif_family)
                    .clone()
                    .filter(|name| {
                        _system_db
                            .faces()
                            .any(|face| face.families.iter().any(|(family, _)| family == name))
                    })
                    .unwrap_or_else(|| "IBM Plex Sans".into())
            }),
        }
    }
}

struct CosmicTextSystemState {
    system_rendering_mode: SystemTextRenderingMode,
    font_system: FontSystem,
    /// System font catalog scanned at startup without keeping files mapped.
    /// Individual files are promoted into `font_system` only when requested or
    /// when a character misses loaded fonts.
    system_db: cosmic_text::fontdb::Database,
    /// Faces in `system_db` already loaded into `font_system`.
    promoted_system_faces: FxHashMap<cosmic_text::fontdb::ID, Option<cosmic_text::fontdb::ID>>,
    /// System family names already promoted into `font_system`.
    promoted_system_families: FxHashSet<String>,
    /// The faces in `system_db` of the fallback families probed so far, or of all families, from
    /// the best to the worst match for a weight, style and stretch.
    system_fallback_faces: FxHashMap<SystemFallbackFacesKey, Arc<[cosmic_text::fontdb::ID]>>,
    /// Fallback probes already resolved against `system_db`.
    probed_system_fallbacks: FxHashSet<SystemFallbackProbeKey>,
    /// Characters confirmed absent from every non-forbidden face in `system_db`.
    uncovered_system_chars: FxHashSet<char>,
    /// Compact `cmap` codepoint ranges and `wght` axis bounds parsed lazily on the
    /// first probe of each `system_db` face, avoiding repeated file opens/mmaps.
    system_face_coverage: FxHashMap<cosmic_text::fontdb::ID, SystemFaceCoverage>,
    /// Caches `face_of_preferred_family`.
    faces_of_preferred_families: FxHashMap<SystemFallbackProbeKey, Option<PreferredFace>>,
    scratch: ShapeBuffer,
    scratch_line: Option<ShapeLine>,
    simple_words: SimpleWords,
    /// Bytes of text shaped since `FontSystem::shape_run_cache` and `simple_words` were last
    /// trimmed.
    shaped_text_len: usize,
    /// Contains all already loaded fonts, including all faces. Indexed by `FontId`.
    loaded_fonts: Vec<LoadedFont>,
    /// Caches `loaded_fonts` by face, family and weights, so fonts are not
    /// loaded twice. Loaded fonts outlive `add_fonts`, so this does too.
    loaded_font_ids_by_key: FxHashMap<LoadedFontKey, FontId>,
    /// Caches `font_id_for_cosmic_id` by face and shaped weight.
    font_ids_by_cosmic_id: FxHashMap<(cosmic_text::fontdb::ID, u16), FontId>,
    /// Caches lightweight face metadata per family name to avoid scanning the
    /// font databases on every lookup without eagerly loading font binaries or
    /// promoting unused system faces.
    family_candidates_cache: FxHashMap<SharedString, SmallVec<[FamilyCandidate; 4]>>,
    /// Incremented whenever `add_fonts` adds new font faces, so cached
    /// `LoadedFont::user_fallback_chain` values know when to rebuild.
    fonts_generation: u64,
    /// Database faces whose family name marks them as emoji fonts, loaded one at a
    /// time only when primary and explicit fallback fonts lack a color glyph.
    emoji_faces: Option<Vec<EmojiFaceCandidate>>,
    system_font_fallback: SystemFontFamily,
    missing_glyph_sink: Option<Arc<dyn MissingGlyphSink>>,
}

struct EmojiFaceCandidate {
    family: SharedString,
    state: EmojiFaceState,
}

#[derive(Clone, Copy)]
enum EmojiFaceState {
    Unloaded {
        id: cosmic_text::fontdb::ID,
        weight: cosmic_text::Weight,
        from_system_db: bool,
    },
    Loaded(FontId),
    Unavailable,
}

struct LoadedFont {
    font: Arc<CosmicTextFont>,
    features: CosmicFontFeatures,
    face_info: FontFaceInfo,
    /// Maps characters to the face's glyphs. `None` for a face without a Unicode `cmap`
    /// subtable.
    charmap: Option<Charmap>,
    /// Candidate faces of each fallback family, in the order the families were
    /// requested, so a character any face covers falls back to its family.
    /// Each family's faces are ordered by how closely they match this face,
    /// and loaded lazily on first use. `Arc` keeps clone cheap on the per-run hot path.
    user_fallback_chain: Arc<[UserFallbackCandidate]>,
    /// The `CosmicTextSystemState::fonts_generation` at which `user_fallback_chain` was built.
    user_fallback_chain_generation: u64,
    /// The weight this font is drawn at: a weight on a variable face's weight
    /// axis, or the face's own weight.
    weight: cosmic_text::Weight,
    /// The weight the caller asked for. Fallback faces are picked and
    /// variable fallback faces are drawn at this weight, so a primary face
    /// that lacks the weight doesn't hold its fallbacks back.
    requested_weight: cosmic_text::Weight,
    /// The face's weight axis, if it has one, so `weight` is applied to it.
    weight_axis: Option<WeightAxis>,
    /// The variation coordinates `weight` is drawn with; none for a face
    /// without a weight axis.
    coords: Vec<swash::NormalizedCoord>,
    /// Whether the glyphs of this upright face are drawn slanted, because the family has no
    /// italic face. Bitmaps and color glyphs stay upright.
    slanted: bool,
}

/// The normalized variation coordinates that draw `font` at `weight`.
fn coords_of(
    font: &CosmicTextFont,
    weight: cosmic_text::Weight,
    weight_axis: Option<WeightAxis>,
) -> Vec<swash::NormalizedCoord> {
    if weight_axis.is_none() {
        return Vec::new();
    }
    font.as_swash()
        .variations()
        .normalized_coords([(WGHT, weight.0 as f32)])
        .collect()
}

/// The weight axis of a variable font.
const WGHT: swash::Tag = swash::Tag::from_be_bytes(*b"wght");

/// The range of a variable face's weight axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WeightAxis {
    min: u16,
    max: u16,
}

impl WeightAxis {
    /// Reads `font`'s weight axis. A font whose axis is out of order is
    /// treated as having none, since font files are untrusted.
    fn of(font: swash::FontRef<'_>) -> Option<Self> {
        let axis = font.variations().find(|axis| axis.tag() == WGHT)?;
        let min = axis.min_value().round();
        let max = axis.max_value().round();
        if min > max {
            return None;
        }
        Some(Self {
            min: min as u16,
            max: max as u16,
        })
    }

    /// The weight on this axis closest to `weight`.
    fn clamp(self, weight: cosmic_text::Weight) -> cosmic_text::Weight {
        let Self { min, max } = self;
        cosmic_text::Weight(weight.0.clamp(min, max))
    }
}

/// The weight the caller asked for, as cosmic-text stores weights, within the
/// 1 to 1000 OpenType allows, so a weight from outside that range can't load
/// a font of its own.
fn cosmic_weight(weight: gpui::FontWeight) -> cosmic_text::Weight {
    cosmic_text::Weight(weight.0.round().clamp(1., 1000.) as u16)
}

struct FontMatchProperties {
    primary_family_name: SharedString,
    stretch: Stretch,
    style: Style,
    weight: Weight,
    fallback_weight: Weight,
    features: CosmicFontFeatures,
    fallback_chain: Arc<[UserFallbackCandidate]>,
}

impl FontMatchProperties {
    fn attributes<'a>(&'a self, font_id: FontId, family_name: &'a str) -> Attrs<'a> {
        Attrs::new()
            .metadata(span_metadata(font_id, false))
            .family(Family::Name(family_name))
            .stretch(self.stretch)
            .style(self.style)
            .weight(self.weight)
            .font_features(self.features.clone())
    }
}

impl CosmicTextSystem {
    /// Returns the selected face's weight and style, which may differ from the request.
    pub fn font_weight_and_style(
        &self,
        font_id: FontId,
    ) -> Result<(gpui::FontWeight, gpui::FontStyle)> {
        let state = self.0.read();
        let font = state
            .loaded_fonts
            .get(font_id.0)
            .context("invalid font ID")?;
        let face = state
            .font_system
            .db()
            .face(font.font.id())
            .context("font face not found")?;
        let style = match face.style {
            cosmic_text::Style::Normal => gpui::FontStyle::Normal,
            cosmic_text::Style::Italic => gpui::FontStyle::Italic,
            cosmic_text::Style::Oblique => gpui::FontStyle::Oblique,
        };
        Ok((gpui::FontWeight(font.weight.0 as f32), style))
    }

    /// Builds reports for unresolved source indices after an outer text system
    /// has applied its own fallback.
    pub fn missing_glyphs(
        &self,
        text: &str,
        font_runs: &[FontRun],
        missing_text_indices: impl IntoIterator<Item = usize>,
    ) -> Vec<MissingGlyph> {
        self.0
            .read()
            .missing_glyphs(text, font_runs, missing_text_indices)
    }

    fn from_locale_and_system_db(
        locale: String,
        system_db: cosmic_text::fontdb::Database,
        system_font_fallback: impl Into<SystemFontFamily>,
    ) -> Self {
        let mut active_db = cosmic_text::fontdb::Database::new();
        active_db.set_serif_family(system_db.family_name(&Family::Serif));
        active_db.set_sans_serif_family(system_db.family_name(&Family::SansSerif));
        active_db.set_monospace_family(system_db.family_name(&Family::Monospace));
        active_db.set_cursive_family(system_db.family_name(&Family::Cursive));
        active_db.set_fantasy_family(system_db.family_name(&Family::Fantasy));
        let font_system =
            FontSystem::new_with_locale_and_db(han_fallback_locale(locale), active_db);

        Self(
            RwLock::new(CosmicTextSystemState {
                system_rendering_mode: SystemTextRenderingMode::default(),
                font_system,
                system_db,
                promoted_system_faces: FxHashMap::default(),
                promoted_system_families: FxHashSet::default(),
                system_fallback_faces: FxHashMap::default(),
                probed_system_fallbacks: FxHashSet::default(),
                uncovered_system_chars: FxHashSet::default(),
                system_face_coverage: FxHashMap::default(),
                faces_of_preferred_families: FxHashMap::default(),
                scratch: ShapeBuffer::default(),
                scratch_line: None,
                simple_words: SimpleWords::default(),
                shaped_text_len: 0,
                loaded_fonts: Vec::new(),
                loaded_font_ids_by_key: FxHashMap::default(),
                font_ids_by_cosmic_id: FxHashMap::default(),
                family_candidates_cache: FxHashMap::default(),
                fonts_generation: 0,
                emoji_faces: None,
                system_font_fallback: system_font_fallback.into(),
                missing_glyph_sink: None,
            }),
            Mutex::new(Rasterizer::new()),
        )
    }

    pub fn new(system_font_fallback: &str) -> Self {
        #[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
        if system_font_fallback == "sans-serif" {
            let family = SystemFontFamily::ask_fontconfig();
            let (locale, system_db) = FontSystem::new().into_locale_and_db();
            return Self::from_locale_and_system_db(locale, system_db, family);
        }
        let (locale, system_db) = FontSystem::new().into_locale_and_db();
        Self::from_locale_and_system_db(locale, system_db, system_font_fallback)
    }

    pub fn new_without_system_fonts(system_font_fallback: &str) -> Self {
        Self::from_locale_and_system_db(
            "en-US".to_string(),
            cosmic_text::fontdb::Database::new(),
            system_font_fallback,
        )
    }

    /// Sets the desktop's preferred antialiasing, which text with
    /// [`TextRenderingMode::PlatformDefault`] uses.
    ///
    /// Returns whether the preference changed, in which case windows must repaint their text.
    pub fn set_system_rendering_mode(&self, mode: SystemTextRenderingMode) -> bool {
        let mut state = self.0.write();
        std::mem::replace(&mut state.system_rendering_mode, mode) != mode
    }

    /// Locks the rasterizer and ensures its font table includes `font_id`.
    /// Never acquires `self.0` while holding `self.1`, avoiding lock-order inversion.
    fn lock_rasterizer_for(&self, font_id: FontId) -> Result<MutexGuard<'_, Rasterizer>> {
        let rasterizer = self.1.lock();
        if font_id.0 < rasterizer.fonts.len() {
            return Ok(rasterizer);
        }
        let known_len = rasterizer.fonts.len();
        drop(rasterizer);

        let new_fonts: Vec<RasterFont> = {
            let state = self.0.read();
            if font_id.0 >= state.loaded_fonts.len() {
                anyhow::bail!("invalid font ID {font_id:?}");
            }
            state.loaded_fonts[known_len..]
                .iter()
                .map(|loaded| RasterFont {
                    font: Arc::clone(&loaded.font),
                    coords: loaded.coords.clone(),
                    slanted: loaded.slanted,
                    hinted_sizes: Default::default(),
                })
                .collect()
        };

        let mut rasterizer = self.1.lock();
        let target_len = known_len + new_fonts.len();
        if target_len > rasterizer.fonts.len() {
            let skip = rasterizer.fonts.len().saturating_sub(known_len);
            rasterizer.fonts.extend(new_fonts.into_iter().skip(skip));
        }
        Ok(rasterizer)
    }
}

impl PlatformTextSystem for CosmicTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.0.write().add_fonts(fonts)
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.0.write().missing_glyph_sink = sink;
    }

    fn all_font_names(&self) -> Vec<String> {
        let state = self.0.read();
        let mut result = state
            .font_system
            .db()
            .faces()
            .chain(state.system_db.faces())
            .filter_map(|face| face.families.first().map(|family| family.0.clone()))
            .collect_vec();
        result.sort_unstable();
        result.dedup();
        result
    }

    fn generic_font_family(&self, family: GenericFontFamily) -> Option<SharedString> {
        let state = self.0.read();
        let db = state.font_system.db();
        let faces = || db.faces().chain(state.system_db.faces());
        let generic = match family {
            GenericFontFamily::Serif => Family::Serif,
            GenericFontFamily::SansSerif => Family::SansSerif,
            GenericFontFamily::Monospace => Family::Monospace,
            GenericFontFamily::Cursive => Family::Cursive,
            GenericFontFamily::Fantasy => Family::Fantasy,
        };
        let mapped = db.family_name(&generic);
        let available = |name| {
            faces().any(|face| {
                (generic != Family::Monospace || face.monospaced)
                    && face.families.iter().any(|(family, _)| family == name)
            })
        };
        if available(mapped) {
            return Some(mapped.to_owned().into());
        }
        match generic {
            Family::Monospace => faces()
                .filter(|face| face.monospaced)
                .filter(|face| has_letters(face))
                .find_map(|face| face.families.first())
                .map(|(name, _)| name.clone().into()),
            Family::SansSerif => {
                let name = state.system_font_fallback.name(&state.system_db);
                available(name).then(|| name.to_owned().into())
            }
            Family::Name(_) | Family::Serif | Family::Cursive | Family::Fantasy => None,
        }
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let mut state = self.0.write();
        let key = FontKey::new(
            font.family.clone(),
            font.features.clone(),
            font.fallbacks.clone(),
        );
        let candidates = state.family_candidates(&font.family);
        let primary_candidates: SmallVec<[FamilyCandidate; 4]> = candidates
            .into_iter()
            .filter(|candidate| candidate.can_be_primary)
            .collect();
        let ix = find_best_match(font, &primary_candidates, &state)?;
        let chosen = primary_candidates[ix];
        let database_id = state
            .resolve_active_database_id(chosen.database_id, chosen.from_system_db)
            .context("Could not load font")?;
        let slanted = font.style != gpui::FontStyle::Normal
            && state
                .face_for(chosen.database_id, chosen.from_system_db)
                .is_some_and(|face| face.style == Style::Normal);
        let requested_weight = cosmic_weight(font.weight);
        let weight = chosen
            .weight_axis
            .map_or(chosen.weight, |axis| axis.clamp(requested_weight));
        let fonts_generation = state.fonts_generation;
        let has_requested_fallbacks = font
            .fallbacks
            .as_ref()
            .is_some_and(|fb| !fb.fallback_list().is_empty());

        if !has_requested_fallbacks || requested_weight == weight {
            let base_key = LoadedFontKey {
                database_id,
                font: key.clone(),
                weight: weight.0,
                requested_weight: weight.0,
                slanted,
            };
            if let Some(&font_id) = state.loaded_font_ids_by_key.get(&base_key) {
                if has_requested_fallbacks
                    && state.loaded_fonts[font_id.0].user_fallback_chain_generation
                        != fonts_generation
                {
                    let user_fallback_chain = state.build_user_fallback_chain(
                        font.fallbacks.as_ref(),
                        &font.features,
                        database_id,
                        requested_weight,
                    );
                    let loaded = &mut state.loaded_fonts[font_id.0];
                    loaded.user_fallback_chain = user_fallback_chain;
                    loaded.user_fallback_chain_generation = fonts_generation;
                }
                return Ok(font_id);
            }
        } else {
            let requested_key = LoadedFontKey {
                database_id,
                font: key.clone(),
                weight: weight.0,
                requested_weight: requested_weight.0,
                slanted,
            };
            if let Some(&font_id) = state.loaded_font_ids_by_key.get(&requested_key)
                && state.loaded_fonts[font_id.0].user_fallback_chain_generation == fonts_generation
            {
                return Ok(font_id);
            }
            let empty_chain_key = LoadedFontKey {
                database_id,
                font: key.clone(),
                weight: weight.0,
                requested_weight: weight.0,
                slanted,
            };
            if let Some(&font_id) = state.loaded_font_ids_by_key.get(&empty_chain_key) {
                let loaded = &state.loaded_fonts[font_id.0];
                if loaded.user_fallback_chain_generation == fonts_generation
                    && loaded.user_fallback_chain.is_empty()
                {
                    return Ok(font_id);
                }
            }
        }

        let user_fallback_chain = state.build_user_fallback_chain(
            font.fallbacks.as_ref(),
            &font.features,
            database_id,
            requested_weight,
        );
        let stored_requested_weight = if user_fallback_chain.is_empty() {
            weight
        } else {
            requested_weight
        };
        let loaded_key = LoadedFontKey {
            database_id,
            font: key,
            weight: weight.0,
            requested_weight: stored_requested_weight.0,
            slanted,
        };
        if let Some(&font_id) = state.loaded_font_ids_by_key.get(&loaded_key) {
            let loaded = &mut state.loaded_fonts[font_id.0];
            loaded.user_fallback_chain = user_fallback_chain;
            loaded.user_fallback_chain_generation = fonts_generation;
            return Ok(font_id);
        }

        let font_data = state
            .font_system
            .get_font(
                database_id,
                if chosen.weight_axis.is_some() {
                    weight
                } else {
                    cosmic_text::Weight::NORMAL
                },
            )
            .context("Could not load font")?;
        let font_id = FontId(state.loaded_fonts.len());
        let coords = coords_of(&font_data, weight, chosen.weight_axis);
        let face_info = font_face_info(state.font_system.db(), database_id);
        let charmap = charmap_of(state.font_system.db(), database_id);
        state.loaded_fonts.push(LoadedFont {
            font: font_data,
            features: cosmic_font_features(&font.features),
            face_info,
            charmap,
            user_fallback_chain,
            user_fallback_chain_generation: fonts_generation,
            weight,
            requested_weight: stored_requested_weight,
            weight_axis: chosen.weight_axis,
            coords,
            slanted,
        });
        state.loaded_font_ids_by_key.insert(loaded_key, font_id);
        Ok(font_id)
    }

    fn prewarm_fonts(&self, font_ids: &[FontId]) {
        self.0.write().prewarm_fonts(font_ids);
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        let lock = self.0.read();
        let loaded = lock.loaded_font(font_id);
        let metrics = loaded.font.as_swash().metrics(&loaded.coords);
        let bounds = loaded.font.metrics().bounds;
        drop(lock);

        // Fonts declare these heights only since version 2 of the OS/2 table, and swash returns
        // zero for older ones. Measure a letter instead, as the OpenType specification suggests.
        let height = |declared: f32, letter| {
            if declared != 0. {
                return declared;
            }
            self.glyph_for_char(font_id, letter)
                .and_then(|glyph| self.typographic_bounds(font_id, glyph).ok())
                .map_or(declared, |bounds| bounds.bottom())
        };

        FontMetrics {
            units_per_em: metrics.units_per_em as u32,
            ascent: metrics.ascent,
            descent: -metrics.descent,
            line_gap: metrics.leading,
            underline_position: metrics.underline_offset,
            underline_thickness: metrics.stroke_size,
            cap_height: height(metrics.cap_height, 'H'),
            x_height: height(metrics.x_height, 'x'),
            bounding_box: match bounds {
                Some(b) if b.x_min < b.x_max && b.y_min < b.y_max => {
                    Bounds::from_corners(point(b.x_min, b.y_min), point(b.x_max, b.y_max))
                }
                Some(_) | None => Bounds {
                    origin: point(0., -metrics.descent),
                    size: size(metrics.max_width, metrics.ascent + metrics.descent),
                },
            },
        }
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        self.lock_rasterizer_for(font_id)?
            .typographic_bounds(font_id, glyph_id)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.0.read().advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.0.read().glyph_for_char(font_id, ch)
    }

    fn font_data(&self, font_id: FontId) -> Option<FontData> {
        let state = self.0.read();
        let font = state.loaded_fonts.get(font_id.0)?.font.as_peniko();
        let cosmic_text::PenikoFont { data, index } = font;
        let (data, _) = data.into_raw_parts();
        Some(FontData { data, index })
    }

    fn fallback_font(
        &self,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        self.0.write().fallback_font(font_id, character, excluded)
    }

    fn glyph_raster_size(&self, params: &RenderGlyphParams) -> Pixels {
        // Color glyphs aren't hinted.
        if params.is_emoji {
            return params.font_size;
        }
        self.lock_rasterizer_for(params.font_id)
            .map_or(params.font_size, |mut rasterizer| {
                rasterizer.raster_size(params)
            })
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        self.lock_rasterizer_for(params.font_id)?
            .raster_bounds(params)
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.lock_rasterizer_for(params.font_id)?
            .rasterize_glyph(params, raster_bounds)
    }

    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        let mut state = self.0.write();
        let layout = state.layout_line(text, font_size, runs);
        if let Some(sink) = state.missing_glyph_sink.clone() {
            let indices = layout
                .runs
                .iter()
                .flat_map(|run| &run.glyphs)
                .filter(|glyph| glyph.id == GlyphId(0))
                .map(|glyph| glyph.index);
            let missing = state.missing_glyphs(text, runs, indices);
            drop(state);
            sink.report(missing);
        }
        layout
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        self.0.read().system_rendering_mode.into()
    }
}

impl CosmicTextSystemState {
    fn face_for(
        &self,
        id: cosmic_text::fontdb::ID,
        from_system_db: bool,
    ) -> Option<&cosmic_text::fontdb::FaceInfo> {
        if from_system_db {
            self.system_db.face(id)
        } else {
            self.font_system.db().face(id)
        }
    }

    fn resolve_active_database_id(
        &mut self,
        id: cosmic_text::fontdb::ID,
        from_system_db: bool,
    ) -> Option<cosmic_text::fontdb::ID> {
        if !from_system_db {
            return Some(id);
        }
        self.promote_system_face(id);
        self.promoted_system_faces.get(&id).copied().flatten()
    }

    fn system_face_coverage(&mut self, id: cosmic_text::fontdb::ID) -> &SystemFaceCoverage {
        let system_db = &self.system_db;
        self.system_face_coverage.entry(id).or_insert_with(|| {
            system_db
                .with_face_data(id, SystemFaceCoverage::from_face_data)
                .unwrap_or_default()
        })
    }

    fn loaded_font(&self, font_id: FontId) -> &LoadedFont {
        &self.loaded_fonts[font_id.0]
    }

    fn font_match_properties(&self, font_id: FontId) -> Option<FontMatchProperties> {
        let loaded_font = self.loaded_fonts.get(font_id.0)?;
        let Some(face) = self.font_system.db().face(loaded_font.font.id()) else {
            log::warn!("font face not found in database for font_id {:?}", font_id);
            return None;
        };
        let Some(first_family) = face.families.first() else {
            log::warn!("font face has no family names for font_id {:?}", font_id);
            return None;
        };

        Some(FontMatchProperties {
            primary_family_name: first_family.0.clone().into(),
            stretch: face.stretch,
            style: face.style,
            weight: loaded_font.weight,
            fallback_weight: loaded_font.requested_weight,
            features: loaded_font.features.clone(),
            fallback_chain: Arc::clone(&loaded_font.user_fallback_chain),
        })
    }

    fn fallback_font(
        &mut self,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        let properties = self.font_match_properties(font_id)?;
        let excluded_faces: SmallVec<[_; 4]> = std::iter::once(font_id)
            .chain(excluded.iter().copied())
            .filter_map(|id| self.loaded_fonts.get(id.0))
            .map(|face| face.font.id())
            .collect();

        for candidate in &*properties.fallback_chain {
            let active_id = if candidate.from_system_db {
                self.promoted_system_faces
                    .get(&candidate.database_id)
                    .copied()
                    .flatten()
            } else {
                Some(candidate.database_id)
            };
            if active_id.is_some_and(|id| excluded_faces.contains(&id)) {
                continue;
            }
            if !self.user_fallback_covers_char(candidate, character) {
                continue;
            }
            let raw_id = candidate.loaded_font_id.load(Ordering::Relaxed);
            if raw_id >= UNAVAILABLE_FALLBACK {
                continue;
            }
            let fallback_id = FontId(raw_id);
            let loaded = self.loaded_font(fallback_id);
            let face_id = loaded.font.id();
            let weight = self
                .fallback_attributes(&properties, fallback_id, &candidate.family)
                .weight;
            if loaded.weight == weight {
                return Some(fallback_id);
            }
            if let std::result::Result::Ok(fallback_id) =
                self.font_id_for_cosmic_id(face_id, weight)
            {
                return Some(fallback_id);
            }
        }

        let attrs = properties.attributes(font_id, &properties.primary_family_name);
        let scripts = match character.script() {
            Script::Common | Script::Inherited | Script::Latin | Script::Unknown => None,
            script => Some(script),
        };
        if !self.system_db.is_empty() && !self.uncovered_system_chars.contains(&character) {
            let excluded_sources: SmallVec<[ExcludedFace; 4]> = excluded_faces
                .iter()
                .filter_map(|&id| self.font_system.db().face(id))
                .map(ExcludedFace::from_face)
                .collect();
            self.promote_system_fallback_for_char(
                character,
                scripts.as_slice(),
                attrs.weight,
                attrs.style,
                attrs.stretch,
                None,
                &excluded_sources,
            );
        }
        let matches = self.font_system.get_font_matches(&attrs);
        let default_families = [&attrs.family];
        let mut utf8 = [0; 4];
        let mut candidates = FontFallbackIter::new(
            &mut self.font_system,
            &matches,
            &default_families,
            scripts.as_slice(),
            character.encode_utf8(&mut utf8),
            attrs.weight,
        );
        let candidate = candidates.find(|font| {
            !excluded_faces.contains(&font.id())
                && Charmap::of(font.data(), font.as_peniko().index)
                    .is_some_and(|charmap| charmap.map(font, character).is_some())
        })?;
        self.font_id_for_cosmic_id(candidate.id(), attrs.weight)
            .ok()
    }

    fn prewarm_fonts(&mut self, font_ids: &[FontId]) {
        for &font_id in font_ids {
            let Some(properties) = self.font_match_properties(font_id) else {
                continue;
            };
            let primary_attributes =
                properties.attributes(font_id, &properties.primary_family_name);
            self.font_system.get_font_matches(&primary_attributes);

            for candidate in &*properties.fallback_chain {
                if candidate.from_system_db
                    && !matches!(
                        self.promoted_system_faces.get(&candidate.database_id),
                        Some(Some(_))
                    )
                {
                    continue;
                }
                let fallback_attributes =
                    self.fallback_candidate_attributes(&properties, candidate, font_id);
                self.font_system.get_font_matches(&fallback_attributes);
            }
        }
    }

    #[profiling::function]
    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.family_candidates_cache.clear();
        self.fonts_generation = self.fonts_generation.wrapping_add(1);
        self.emoji_faces = None;
        self.faces_of_preferred_families.clear();
        self.clear_shaped_words();
        let db = self.font_system.db_mut();
        for bytes in fonts {
            db.load_font_source(cosmic_text::fontdb::Source::Binary(Arc::new(bytes)));
        }
        Ok(())
    }

    /// Collects lightweight face metadata for `name` across active and unpromoted
    /// system faces without promoting system fonts or loading font binaries into
    /// `cosmic_text::FontSystem`.
    fn family_candidates(&mut self, name: &str) -> SmallVec<[FamilyCandidate; 4]> {
        if let Some(cached) = self.family_candidates_cache.get(name) {
            return cached.clone();
        }
        let resolved_name = match name {
            ".SystemUIFont" => self.system_font_fallback.name(&self.system_db),
            name => name,
        }
        .to_owned();
        let faces_named = |is_name: &dyn Fn(&str) -> bool| {
            let mut matched = SmallVec::<[(cosmic_text::fontdb::ID, bool); 4]>::new();
            matched.extend(
                self.font_system
                    .db()
                    .faces()
                    .filter(|face| face.families.iter().any(|family| is_name(&family.0)))
                    .map(|face| (face.id, false)),
            );
            if !self.system_db.is_empty() {
                matched.extend(
                    self.system_db
                        .faces()
                        .filter(|face| {
                            !self.promoted_system_faces.contains_key(&face.id)
                                && face.families.iter().any(|family| is_name(&family.0))
                        })
                        .map(|face| (face.id, true)),
                );
            }
            matched
        };
        // The exact spelling goes first, which keeps apart families that differ only in case.
        let mut face_ids = faces_named(&|family| family == resolved_name);
        if face_ids.is_empty() {
            face_ids = faces_named(&|family| family.eq_ignore_ascii_case(&resolved_name));
        }

        let mut candidates = SmallVec::new();
        for (database_id, from_system_db) in face_ids {
            let (own, allowed_bad) = self.face_for(database_id, from_system_db).map_or(
                (cosmic_text::Weight::NORMAL, false),
                |face| {
                    (
                        face.weight,
                        is_allowed_bad_primary_name(&face.post_script_name),
                    )
                },
            );
            let (can_be_primary, weights) = if from_system_db {
                if let Some(coverage) = self.system_face_coverage.get(&database_id) {
                    let can_be_primary = allowed_bad || coverage.contains('m');
                    let weights = if coverage.weight_axis.is_none() {
                        smallvec::smallvec![(own, None)]
                    } else {
                        self.system_db
                            .with_face_data(database_id, |data, face_index| {
                                weights_of_data(own, data, face_index)
                            })
                            .unwrap_or_else(|| smallvec::smallvec![(own, None)])
                    };
                    (can_be_primary, weights)
                } else {
                    let parsed = self.system_db.with_face_data(database_id, |data, idx| {
                        let coverage = SystemFaceCoverage::from_face_data(data, idx);
                        let weights = if coverage.weight_axis.is_none() {
                            smallvec::smallvec![(own, None)]
                        } else {
                            weights_of_data(own, data, idx)
                        };
                        (coverage, weights)
                    });
                    if let Some((coverage, weights)) = parsed {
                        let can_be_primary = allowed_bad || coverage.contains('m');
                        self.system_face_coverage.insert(database_id, coverage);
                        (can_be_primary, weights)
                    } else {
                        (allowed_bad, smallvec::smallvec![(own, None)])
                    }
                }
            } else {
                let parsed = self
                    .font_system
                    .db()
                    .with_face_data(database_id, |data, idx| {
                        let has_m = Charmap::of(data, idx)
                            .and_then(|charmap| charmap.map_data(data, 'm'))
                            .is_some();
                        let weights = weights_of_data(own, data, idx);
                        (has_m, weights)
                    });
                if let Some((has_m, weights)) = parsed {
                    (allowed_bad || has_m, weights)
                } else {
                    (allowed_bad, smallvec::smallvec![(own, None)])
                }
            };
            for (weight, weight_axis) in weights {
                candidates.push(FamilyCandidate {
                    database_id,
                    from_system_db,
                    weight,
                    weight_axis,
                    can_be_primary,
                });
            }
        }
        self.family_candidates_cache
            .insert(SharedString::from(name.to_owned()), candidates.clone());
        candidates
    }

    /// Builds a lazy fallback chain for a primary face: each fallback family's faces
    /// are ordered by width, style and weight, and promoted or loaded only
    /// when a character misses the primary font.
    fn build_user_fallback_chain(
        &mut self,
        fallbacks: Option<&FontFallbacks>,
        features: &FontFeatures,
        primary_database_id: cosmic_text::fontdb::ID,
        requested_weight: cosmic_text::Weight,
    ) -> Arc<[UserFallbackCandidate]> {
        let Some(fallbacks) = fallbacks.filter(|fb| !fb.fallback_list().is_empty()) else {
            return Arc::from(Vec::new());
        };
        let primary = self
            .font_system
            .db()
            .face(primary_database_id)
            .map(|face| (face.stretch, face.style));

        let mut chain = Vec::new();
        for fallback_name in fallbacks.fallback_list() {
            let candidates = self.family_candidates(fallback_name);
            let mut entries: SmallVec<
                [((u16, bool, bool, (u8, u16)), FamilyCandidate, SharedString); 4],
            > = SmallVec::new();
            for candidate in candidates {
                let Some(face) = self.face_for(candidate.database_id, candidate.from_system_db)
                else {
                    continue;
                };
                let Some(family) = face.families.first() else {
                    continue;
                };
                let (stretch, style) = primary.unwrap_or((face.stretch, face.style));
                entries.push((
                    (
                        face.stretch.to_number().abs_diff(stretch.to_number()),
                        face.style != style,
                        // Without the same style, a slanted face is closer to slanted text.
                        face.style == Style::Normal,
                        weight_rank(requested_weight.0, candidate.weight.0),
                    ),
                    candidate,
                    SharedString::from(family.0.clone()),
                ));
            }
            entries.sort_by_key(|(mismatch, _, _)| *mismatch);
            let mut seen_ids: SmallVec<[(cosmic_text::fontdb::ID, bool); 4]> = SmallVec::new();
            for (_, candidate, family) in entries {
                let key = (candidate.database_id, candidate.from_system_db);
                if seen_ids.contains(&key) {
                    continue;
                }
                seen_ids.push(key);
                let weight = candidate
                    .weight_axis
                    .map_or(candidate.weight, |axis| axis.clamp(requested_weight));
                chain.push(UserFallbackCandidate {
                    database_id: candidate.database_id,
                    from_system_db: candidate.from_system_db,
                    family,
                    weight,
                    weight_axis: candidate.weight_axis,
                    features: features.clone(),
                    loaded_font_id: AtomicUsize::new(UNLOADED_FALLBACK),
                });
            }
        }
        chain.into()
    }

    fn user_fallback_covers_char(&mut self, candidate: &UserFallbackCandidate, ch: char) -> bool {
        let cached = candidate.loaded_font_id.load(Ordering::Relaxed);
        if cached < UNAVAILABLE_FALLBACK {
            return charmap_covers(&self.loaded_fonts, FontId(cached), ch);
        }
        if cached == UNAVAILABLE_FALLBACK {
            return false;
        }
        let covers = if candidate.from_system_db {
            self.system_face_coverage(candidate.database_id)
                .contains(ch)
        } else {
            self.font_system
                .db()
                .with_face_data(candidate.database_id, |data, idx| {
                    Charmap::of(data, idx)
                        .and_then(|charmap| charmap.map_data(data, ch))
                        .is_some()
                })
                .unwrap_or(false)
        };
        if !covers {
            return false;
        }
        self.ensure_user_fallback_loaded(candidate)
            .is_some_and(|fb_id| charmap_covers(&self.loaded_fonts, fb_id, ch))
    }

    fn ensure_user_fallback_loaded(&mut self, candidate: &UserFallbackCandidate) -> Option<FontId> {
        let cached = candidate.loaded_font_id.load(Ordering::Relaxed);
        if cached < UNAVAILABLE_FALLBACK {
            return Some(FontId(cached));
        }
        if cached == UNAVAILABLE_FALLBACK {
            return None;
        }

        let Some(active_id) =
            self.resolve_active_database_id(candidate.database_id, candidate.from_system_db)
        else {
            candidate
                .loaded_font_id
                .store(UNAVAILABLE_FALLBACK, Ordering::Relaxed);
            return None;
        };

        let key = LoadedFontKey {
            database_id: active_id,
            font: FontKey::new(candidate.family.clone(), candidate.features.clone(), None),
            weight: candidate.weight.0,
            requested_weight: candidate.weight.0,
            slanted: false,
        };
        if let Some(&font_id) = self.loaded_font_ids_by_key.get(&key) {
            candidate.loaded_font_id.store(font_id.0, Ordering::Relaxed);
            return Some(font_id);
        }

        let load_weight = if candidate.weight_axis.is_some() {
            candidate.weight
        } else {
            cosmic_text::Weight::NORMAL
        };
        let Some(font) = self.font_system.get_font(active_id, load_weight) else {
            candidate
                .loaded_font_id
                .store(UNAVAILABLE_FALLBACK, Ordering::Relaxed);
            return None;
        };
        let font_id = FontId(self.loaded_fonts.len());
        let coords = coords_of(&font, candidate.weight, candidate.weight_axis);
        let face_info = font_face_info(self.font_system.db(), active_id);
        let charmap = charmap_of(self.font_system.db(), active_id);
        self.loaded_fonts.push(LoadedFont {
            font,
            features: cosmic_font_features(&candidate.features),
            face_info,
            charmap,
            user_fallback_chain: Arc::from(Vec::new()),
            user_fallback_chain_generation: self.fonts_generation,
            weight: candidate.weight,
            requested_weight: candidate.weight,
            weight_axis: candidate.weight_axis,
            coords,
            slanted: false,
        });
        self.loaded_font_ids_by_key.insert(key, font_id);
        candidate.loaded_font_id.store(font_id.0, Ordering::Relaxed);
        Some(font_id)
    }

    fn fallback_candidate_attributes<'a>(
        &self,
        properties: &'a FontMatchProperties,
        candidate: &'a UserFallbackCandidate,
        font_id: FontId,
    ) -> Attrs<'a> {
        let style = self
            .face_for(candidate.database_id, candidate.from_system_db)
            .map_or(properties.style, |face| face.style);
        properties
            .attributes(font_id, &candidate.family)
            .weight(candidate.weight_axis.map_or(candidate.weight, |axis| {
                axis.clamp(properties.fallback_weight)
            }))
            .style(style)
    }

    /// Attributes that select the fallback face `font_id` itself, rather than
    /// the face of its family closest to the primary font. A variable
    /// fallback face is drawn at the requested weight where its axis allows.
    fn fallback_attributes<'a>(
        &self,
        properties: &'a FontMatchProperties,
        font_id: FontId,
        family_name: &'a str,
    ) -> Attrs<'a> {
        let loaded = self.loaded_font(font_id);
        let (style, stretch) = self
            .font_system
            .db()
            .face(loaded.font.id())
            .map_or((properties.style, properties.stretch), |face| {
                (face.style, face.stretch)
            });
        properties
            .attributes(font_id, family_name)
            .weight(
                loaded
                    .weight_axis
                    .map_or(loaded.weight, |axis| axis.clamp(properties.fallback_weight)),
            )
            .style(style)
            .stretch(stretch)
    }

    /// Returns the weights to load a face at, and its weight axis if it has
    /// one: the weights of a variable face's named instances, or the face's
    /// own weight. Reads the face data directly so probing does not cache a
    /// `Weight::NORMAL` font instance in `cosmic_text::FontSystem`.
    fn weights_of(
        &self,
        id: cosmic_text::fontdb::ID,
    ) -> SmallVec<[(cosmic_text::Weight, Option<WeightAxis>); 4]> {
        let own = self
            .font_system
            .db()
            .face(id)
            .map_or(cosmic_text::Weight::NORMAL, |face| face.weight);
        self.font_system
            .db()
            .with_face_data(id, |data, face_index| {
                weights_of_data(own, data, face_index)
            })
            .unwrap_or_else(|| smallvec::smallvec![(own, None)])
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        let loaded = self.loaded_font(font_id);
        let glyph_metrics = loaded.font.as_swash().glyph_metrics(&loaded.coords);
        Ok(Size {
            width: glyph_metrics.advance_width(glyph_id.0 as u16),
            height: glyph_metrics.advance_height(glyph_id.0 as u16),
        })
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        let LoadedFont { font, charmap, .. } = self.loaded_font(font_id);
        charmap.and_then(|charmap| charmap.map(font, ch))
    }

    /// This is used when cosmic_text has chosen a fallback font instead of using the requested
    /// font, typically to handle some unicode characters. When this happens, `loaded_fonts` may not
    /// yet have an entry for this fallback font, and so one is added.
    ///
    /// Note that callers shouldn't use this `FontId` somewhere that will retrieve the corresponding
    /// `LoadedFont.features`, as it will have an arbitrarily chosen or empty value. The only
    /// current use of this field is for the *input* of `layout_line`, and so it's fine to use
    /// `font_id_for_cosmic_id` when computing the *output* of `layout_line`.
    fn font_id_for_cosmic_id(
        &mut self,
        id: cosmic_text::fontdb::ID,
        weight: cosmic_text::Weight,
    ) -> Result<FontId> {
        // For a variable face, the font must match the weight the glyph was
        // shaped at, clamped to its weight axis. Results are cached, since
        // fallback glyphs land here on every layout.
        if let Some(&font_id) = self.font_ids_by_cosmic_id.get(&(id, weight.0)) {
            return Ok(font_id);
        }
        if let Some(ix) = self.loaded_fonts.iter().position(|loaded_font| {
            loaded_font.font.id() == id
                && !loaded_font.slanted
                && loaded_font
                    .weight_axis
                    .is_none_or(|axis| loaded_font.weight == axis.clamp(weight))
        }) {
            let font_id = FontId(ix);
            self.font_ids_by_cosmic_id.insert((id, weight.0), font_id);
            let loaded_font = &self.loaded_fonts[ix];
            if loaded_font.weight_axis.is_some() && loaded_font.weight != weight {
                self.font_ids_by_cosmic_id
                    .insert((id, loaded_font.weight.0), font_id);
            }
            Ok(font_id)
        } else {
            let asked = weight;
            let weight_axis = self
                .weights_of(id)
                .iter()
                .find_map(|(_, weight_axis)| *weight_axis);
            let clamped = weight_axis.map(|axis| axis.clamp(asked));
            let load_weight = clamped.unwrap_or(cosmic_text::Weight::NORMAL);
            let font = self
                .font_system
                .get_font(id, load_weight)
                .context("failed to get fallback font from cosmic-text font system")?;
            let face_weight = self
                .font_system
                .db()
                .face(id)
                .context("fallback font face not found in cosmic-text database")?
                .weight;

            let font_id = FontId(self.loaded_fonts.len());
            let weight = clamped.unwrap_or(face_weight);
            let coords = coords_of(&font, weight, weight_axis);
            self.loaded_fonts.push(LoadedFont {
                font,
                features: CosmicFontFeatures::new(),
                face_info: font_face_info(self.font_system.db(), id),
                charmap: charmap_of(self.font_system.db(), id),
                user_fallback_chain: Arc::from(Vec::new()),
                user_fallback_chain_generation: self.fonts_generation,
                weight,
                requested_weight: weight,
                weight_axis,
                coords,
                slanted: false,
            });
            self.font_ids_by_cosmic_id.insert((id, asked.0), font_id);
            if let Some(clamped) = clamped
                && clamped != asked
            {
                self.font_ids_by_cosmic_id.insert((id, clamped.0), font_id);
            }

            Ok(font_id)
        }
    }

    #[profiling::function]
    fn layout_line(&mut self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        if contains_paragraph_separator(text) {
            self.layout_line_with_separators(text, font_size, font_runs)
        } else {
            self.layout_segment(text, font_size, font_runs, true)
        }
    }

    fn layout_line_with_separators(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> LineLayout {
        let mut layout = LineLayout {
            font_size,
            len: text.len(),
            ..Default::default()
        };
        let mut paragraph_start = 0;
        let mut font_runs = font_runs.iter().copied().peekable();

        for (separator_start, separator) in text
            .char_indices()
            .filter(|(_, character)| is_paragraph_separator(*character))
        {
            let separator_end = separator_start + separator.len_utf8();
            self.shape_segment(
                text,
                paragraph_start..separator_start,
                font_size,
                &mut font_runs,
                &mut layout,
            );
            self.shape_segment(
                text,
                separator_start..separator_end,
                font_size,
                &mut font_runs,
                &mut layout,
            );
            paragraph_start = separator_end;
        }

        self.shape_segment(
            text,
            paragraph_start..text.len(),
            font_size,
            &mut font_runs,
            &mut layout,
        );

        layout
    }

    fn shape_segment(
        &mut self,
        text: &str,
        range: Range<usize>,
        font_size: Pixels,
        font_runs: &mut Peekable<impl Iterator<Item = FontRun>>,
        layout: &mut LineLayout,
    ) {
        if range.is_empty() {
            return;
        }

        let segment_font_runs = take_font_runs(font_runs, range.len());
        let segment = self.layout_segment(
            &text[range.clone()],
            font_size,
            &segment_font_runs,
            range.start == 0,
        );

        // A separator draws nothing and takes no space, though a font may have a glyph for it.
        if !text[range.clone()].starts_with(is_paragraph_separator) {
            for mut run in segment.runs {
                run.glyphs.translate(range.start, layout.width);
                if let Some(same_run) = layout
                    .runs
                    .last_mut()
                    .filter(|last| last.font_id == run.font_id)
                {
                    same_run.glyphs.append(&mut run.glyphs);
                } else {
                    layout.runs.push(run);
                }
            }
            layout.width += segment.width;
        }

        layout.ascent = layout.ascent.max(segment.ascent);
        layout.descent = layout.descent.max(segment.descent);
    }

    fn layout_segment(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        first_segment: bool,
    ) -> LineLayout {
        self.layout_simple_line(text, font_size, font_runs)
            .unwrap_or_else(|| {
                self.layout_line_no_separators(text, font_size, font_runs, first_segment)
            })
    }

    /// The largest ascent and descent of the fonts of a line.
    fn ascent_and_descent(
        &self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> (f32, f32) {
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;
        let mut prev_font_id = None;
        for run in font_runs {
            if run.len == 0 && !text.is_empty() {
                continue;
            }
            if prev_font_id != Some(run.font_id) {
                prev_font_id = Some(run.font_id);
                let metrics = self.loaded_font(run.font_id).font.metrics();
                if metrics.units_per_em > 0 {
                    let upem = f32::from(metrics.units_per_em);
                    max_ascent = max_ascent.max(f32::from(font_size) * (metrics.ascent / upem));
                    max_descent = max_descent.max(f32::from(font_size) * (-metrics.descent / upem));
                }
            }
        }
        (max_ascent, max_descent)
    }

    fn layout_line_no_separators(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        first_segment: bool,
    ) -> LineLayout {
        let (max_ascent, max_descent) = self.ascent_and_descent(text, font_size, font_runs);
        // cosmic-text shapes an ellipsis for an empty text too, which panics when no font has been
        // loaded yet.
        if text.is_empty() {
            return LineLayout {
                font_size,
                ascent: max_ascent.into(),
                descent: max_descent.into(),
                ..Default::default()
            };
        }
        let line = self.shape_line(text, font_runs, first_segment);
        let line_is_rtl = line.rtl;
        let mut layout_lines = Vec::with_capacity(1);
        line.layout_to_buffer(
            &mut self.scratch,
            f32::from(font_size),
            None, // We do our own wrapping
            // With `Wrap::None`, cosmic-text 0.19 drops a number at the start of a
            // right-to-left line. Fixed by https://github.com/pop-os/cosmic-text/pull/514,
            // not released yet. Without a width, `Wrap::Word` keeps one line.
            cosmic_text::Wrap::Word,
            Ellipsize::None,
            None,
            &mut layout_lines,
            None,
            cosmic_text::Hinting::Disabled,
        );

        if first_segment {
            self.scratch_line = (text.len() <= SHAPED_TEXT_BEFORE_TRIM).then_some(line);
        }

        let Some(mut layout) = layout_lines.pop() else {
            return LineLayout {
                font_size,
                width: Pixels::ZERO,
                ascent: max_ascent.into(),
                descent: max_descent.into(),
                runs: Vec::new(),
                len: text.len(),
            };
        };

        if text.bytes().any(is_unmapped_line_break) {
            remove_unmapped_line_breaks(text, line_is_rtl, &mut layout);
        }

        if line_is_rtl {
            // cosmic-text lays a right-to-left line out from its right edge, so
            // its glyphs come back in right-to-left order. GPUI's wrapping and
            // painting expect visual order, left to right, as DirectWrite and
            // Core Text return.
            layout.glyphs.reverse();
        }

        // GPUI takes the edge of a cluster from its first glyph, so the glyphs that take up space
        // stay in visual order. A mark can come before its letter, and is placed away from that edge.
        for cluster in layout.glyphs.chunk_by_mut(|a, b| a.start == b.start) {
            cluster.sort_by_key(|glyph| glyph.w == 0.);
        }

        let mut runs: Vec<ShapedRun> = Vec::new();
        for group in layout.glyphs.chunk_by(|a, b| {
            span_font_id(a.metadata) == span_font_id(b.metadata)
                && a.font_id == b.font_id
                && a.font_weight == b.font_weight
        }) {
            let Some(font_id) =
                self.font_of_glyph(group[0].metadata, group[0].font_id, group[0].font_weight)
            else {
                continue;
            };
            let loaded_font = self.loaded_font(font_id);
            // Neighboring spans can fall back to the same face.
            let run = if let Some(last_run) = runs
                .last_mut()
                .filter(|last_run| last_run.font_id == font_id)
            {
                last_run
            } else {
                runs.push_mut(ShapedRun {
                    font_id,
                    glyphs: gpui::ShapedGlyphs::with_capacity(group.len()),
                })
            };
            for glyph in group {
                let id = GlyphId(glyph.glyph_id.into());
                run.glyphs.push(ShapedGlyph {
                    id,
                    position: point(
                        (glyph.x + glyph.x_offset * f32::from(font_size)).into(),
                        (glyph.y - glyph.y_offset * f32::from(font_size)).into(),
                    ),
                    index: glyph.start,
                    is_emoji: loaded_font.face_info.is_color_glyph(id),
                });
            }
        }

        let (ascent, descent) = if max_ascent > 0.0 || max_descent > 0.0 {
            (max_ascent, max_descent)
        } else {
            (layout.max_ascent, layout.max_descent)
        };

        LineLayout {
            font_size,
            width: layout.w.into(),
            ascent: ascent.into(),
            descent: descent.into(),
            runs,
            len: text.len(),
        }
    }

    /// The attributes that select the fonts of a text, including those of its emoji and of
    /// characters for which the application chose a fallback.
    fn text_attributes(&mut self, text: &str, font_runs: &[FontRun]) -> AttrsList {
        let mut attrs_list = AttrsList::new(&Attrs::new());
        let mut offs = 0;
        for run in font_runs {
            if run.len == 0 {
                continue;
            }
            let run_end = offs + run.len;

            let Some(properties) = self.font_match_properties(run.font_id) else {
                offs = run_end;
                continue;
            };

            let primary_attrs = properties.attributes(run.font_id, &properties.primary_family_name);

            if properties.fallback_chain.is_empty() {
                attrs_list.add_span(offs..run_end, &primary_attrs);
            } else {
                let primary_loaded = self.loaded_font(run.font_id);
                let primary_font = Arc::clone(&primary_loaded.font);
                let primary_charmap = primary_loaded.charmap;
                let mut primary_covers = |ch: char| {
                    primary_charmap.is_some_and(|charmap| charmap.map(&primary_font, ch).is_some())
                };
                let mut fallback_covers = |slot: usize, ch: char| {
                    self.user_fallback_covers_char(&properties.fallback_chain[slot], ch)
                };
                let spans = compute_run_spans_with_slots(
                    text,
                    offs,
                    run.len,
                    properties.fallback_chain.len(),
                    &mut primary_covers,
                    &mut fallback_covers,
                );
                for (start, end, slot) in spans {
                    match slot {
                        None => attrs_list.add_span(start..end, &primary_attrs),
                        Some(ix) => {
                            let candidate = &properties.fallback_chain[ix];
                            let raw_id = candidate.loaded_font_id.load(Ordering::Relaxed);
                            debug_assert!(raw_id < UNAVAILABLE_FALLBACK);
                            if raw_id < UNAVAILABLE_FALLBACK {
                                let attrs = self.fallback_attributes(
                                    &properties,
                                    FontId(raw_id),
                                    &candidate.family,
                                );
                                attrs_list.add_span(start..end, &attrs);
                            } else {
                                attrs_list.add_span(start..end, &primary_attrs);
                            }
                        }
                    }
                }
            }
            self.add_emoji_spans(text, offs, run, &properties, &mut attrs_list);
            offs = run_end;
        }
        attrs_list
    }

    /// Shapes text that isn't empty and has no paragraph separator.
    fn shape_line(&mut self, text: &str, font_runs: &[FontRun], first_segment: bool) -> ShapeLine {
        let mut attrs_list = self.text_attributes(text, font_runs);
        let offs = font_runs.iter().map(|run| run.len).sum();
        self.choose_fallback_fonts(text, font_runs, &mut attrs_list);

        // Even a single partial span can split a word from the default attributes.
        let mut has_partial_span = attrs_list
            .spans_iter()
            .next()
            .is_some_and(|(range, _)| *range != (0..text.len()));
        let shared_words = mark_right_to_left_spans(text, offs, &mut attrs_list)
            .then(|| std::mem::take(&mut self.font_system.shape_run_cache));

        if offs < text.len() {
            self.ensure_default_system_font_promoted();
        }
        let shaping = cosmic_text::Shaping::Advanced;
        let mut line = if let Some(mut line) = self.scratch_line.take_if(|_| first_segment) {
            line.build(&mut self.font_system, text, &attrs_list, shaping, 4);
            line
        } else {
            ShapeLine::new(&mut self.font_system, text, &attrs_list, shaping, 4)
        };
        let mut promoted_any = false;
        while self.promote_missing_system_fallbacks(text, offs, &attrs_list, &line.spans) {
            promoted_any = true;
            line.build(&mut self.font_system, text, &attrs_list, shaping, 4);
        }
        let promoted_faces = self.promoted_system_faces.len();
        if self.prefer_fallback_families(text, offs, &mut attrs_list, &line.spans) {
            promoted_any |= self.promoted_system_faces.len() != promoted_faces;
            has_partial_span = true;
            line.build(&mut self.font_system, text, &attrs_list, shaping, 4);
        }
        let has_split_word = has_several_scripts(text)
            && split_words_at_scripts(&mut line, &mut self.font_system, text, &attrs_list);
        if let Some(shared_words) = shared_words {
            self.font_system.shape_run_cache = if promoted_any {
                Default::default()
            } else {
                shared_words
            };
        } else {
            self.trim_shaped_words(text.len());
        }
        if has_partial_span || has_split_word {
            order_runs_in_rtl_words(&mut line);
        }
        line
    }

    /// The font of a glyph that was shaped with the attributes that `metadata` stands for.
    fn font_of_glyph(
        &mut self,
        metadata: usize,
        id: cosmic_text::fontdb::ID,
        weight: Weight,
    ) -> Option<FontId> {
        let font_id = span_font_id(metadata);
        let is_own = |loaded: &LoadedFont| {
            loaded.font.id() == id && (loaded.weight_axis.is_none() || loaded.weight == weight)
        };
        if self.loaded_fonts.get(font_id.0).is_some_and(is_own) {
            return Some(font_id);
        }
        self.font_id_for_cosmic_id(id, weight)
            .inspect_err(|error| {
                log::warn!("failed to resolve cosmic font id {id:?}: {error:#}");
            })
            .ok()
    }

    fn draws_in_color(&self, font_id: FontId, character: char) -> bool {
        self.glyph_for_char(font_id, character)
            .is_some_and(|glyph| self.loaded_font(font_id).face_info.is_color_glyph(glyph))
    }

    // An application can choose an emoji font without colors on purpose.
    fn font_handles_emoji(&self, font_id: FontId, family: &str, character: char) -> bool {
        self.draws_in_color(font_id, character)
            || (is_emoji_family(family) && self.glyph_for_char(font_id, character).is_some())
    }

    fn ensure_emoji_faces(&mut self) {
        if self.emoji_faces.is_some() {
            return;
        }
        let mut faces: Vec<EmojiFaceCandidate> = self
            .font_system
            .db()
            .faces()
            .filter_map(|face| {
                let (family, _) = face.families.first()?;
                is_emoji_family(family).then(|| EmojiFaceCandidate {
                    family: SharedString::from(family.clone()),
                    state: EmojiFaceState::Unloaded {
                        id: face.id,
                        weight: face.weight,
                        from_system_db: false,
                    },
                })
            })
            .collect();
        if !self.system_db.is_empty() {
            faces.extend(self.system_db.faces().filter_map(|face| {
                if self.promoted_system_faces.contains_key(&face.id) {
                    return None;
                }
                let (family, _) = face.families.first()?;
                is_emoji_family(family).then(|| EmojiFaceCandidate {
                    family: SharedString::from(family.clone()),
                    state: EmojiFaceState::Unloaded {
                        id: face.id,
                        weight: face.weight,
                        from_system_db: true,
                    },
                })
            }));
        }
        self.emoji_faces = Some(faces);
    }

    fn find_color_emoji_font(&mut self, character: char) -> Option<(FontId, SharedString)> {
        self.ensure_emoji_faces();
        let count = self.emoji_faces.as_ref().map_or(0, Vec::len);
        for index in 0..count {
            let state = self.emoji_faces.as_ref()?[index].state;
            let font_id = match state {
                EmojiFaceState::Loaded(font_id) => Some(font_id),
                EmojiFaceState::Unavailable => None,
                EmojiFaceState::Unloaded {
                    id,
                    weight,
                    from_system_db,
                } => {
                    let loaded = if from_system_db {
                        self.promote_system_face(id);
                        self.promoted_system_faces
                            .get(&id)
                            .copied()
                            .flatten()
                            .and_then(|promoted_id| {
                                self.font_id_for_cosmic_id(promoted_id, weight).log_err()
                            })
                    } else {
                        self.font_id_for_cosmic_id(id, weight).log_err()
                    };
                    if let Some(faces) = self.emoji_faces.as_mut() {
                        faces[index].state = match loaded {
                            Some(font_id) => EmojiFaceState::Loaded(font_id),
                            None => EmojiFaceState::Unavailable,
                        };
                    }
                    loaded
                }
            };
            if let Some(font_id) = font_id
                && self.draws_in_color(font_id, character)
            {
                let family = self.emoji_faces.as_ref()?[index].family.clone();
                return Some((font_id, family));
            }
        }
        None
    }

    /// The font that draws an emoji of text in `font_id` in color. Returns `None` if there is none,
    /// or if `font_id` itself is used.
    fn emoji_fallback(
        &mut self,
        font_id: FontId,
        properties: &FontMatchProperties,
        character: char,
    ) -> Option<(FontId, SharedString)> {
        if self.font_handles_emoji(font_id, &properties.primary_family_name, character) {
            return None;
        }
        for candidate in &*properties.fallback_chain {
            if !self.user_fallback_covers_char(candidate, character) {
                continue;
            }
            let raw_id = candidate.loaded_font_id.load(Ordering::Relaxed);
            if raw_id < UNAVAILABLE_FALLBACK
                && self.font_handles_emoji(FontId(raw_id), &candidate.family, character)
            {
                return Some((FontId(raw_id), candidate.family.clone()));
            }
        }
        self.find_color_emoji_font(character)
    }

    /// Gives the emoji of a run a font that draws them in color, if there is one. The first font
    /// that has an emoji is often a text font, which draws it as a black outline.
    fn add_emoji_spans(
        &mut self,
        text: &str,
        run_start: usize,
        run: &FontRun,
        properties: &FontMatchProperties,
        attrs_list: &mut AttrsList,
    ) {
        let run_text = text.get(run_start..run_start + run.len);
        let run_text = run_text.unwrap_or_default();
        if run_text.is_ascii() || !run_text.contains(starts_or_requests_emoji) {
            return;
        }
        for (offset, grapheme) in run_text.grapheme_indices(true) {
            let Some(character) = grapheme.chars().next() else {
                continue;
            };
            if !has_emoji_presentation(grapheme) {
                continue;
            }
            let fallback = self.emoji_fallback(run.font_id, properties, character);
            if let Some((font_id, family)) = fallback {
                let start = run_start + offset;
                attrs_list.add_span(
                    start..start + grapheme.len(),
                    &self.fallback_attributes(properties, font_id, &family),
                );
            }
        }
    }

    fn trim_shaped_words(&mut self, text_len: usize) {
        self.shaped_text_len += text_len;
        if text_len > SHAPED_TEXT_BEFORE_TRIM {
            self.clear_shaped_words();
        } else if self.shaped_text_len > SHAPED_TEXT_BEFORE_TRIM {
            self.font_system.shape_run_cache.trim(0);
            self.simple_words.trim();
            self.shaped_text_len = 0;
        }
    }

    fn clear_shaped_words(&mut self) {
        self.font_system.shape_run_cache = Default::default();
        self.simple_words = Default::default();
        self.shaped_text_len = 0;
    }

    fn promote_system_face(&mut self, id: cosmic_text::fontdb::ID) -> bool {
        if self.promoted_system_faces.contains_key(&id) {
            return false;
        }
        let Some(source) = self.system_db.face(id).map(|face| face.source.clone()) else {
            return false;
        };
        let same_source_faces: SmallVec<[(cosmic_text::fontdb::ID, u32); 4]> = match &source {
            cosmic_text::fontdb::Source::File(path)
            | cosmic_text::fontdb::Source::SharedFile(path, _) => self
                .system_db
                .faces()
                .filter_map(|face| {
                    matches!(
                        &face.source,
                        cosmic_text::fontdb::Source::File(other)
                            | cosmic_text::fontdb::Source::SharedFile(other, _)
                            if other == path
                    )
                    .then_some((face.id, face.index))
                })
                .collect(),
            cosmic_text::fontdb::Source::Binary(data) => self
                .system_db
                .faces()
                .filter_map(|face| {
                    matches!(
                        &face.source,
                        cosmic_text::fontdb::Source::Binary(other) if Arc::ptr_eq(other, data)
                    )
                    .then_some((face.id, face.index))
                })
                .collect(),
        };
        let promoted_ids = self.font_system.db_mut().load_font_source(source);
        for (system_id, face_index) in same_source_faces {
            let matched = promoted_ids
                .iter()
                .copied()
                .find(|promoted_id| {
                    self.font_system
                        .db()
                        .face(*promoted_id)
                        .is_some_and(|face| face.index == face_index)
                })
                .or_else(|| promoted_ids.first().copied());
            self.promoted_system_faces.insert(system_id, matched);
        }
        if promoted_ids.is_empty() {
            return false;
        }
        self.clear_shaped_words();
        true
    }

    fn promote_system_family(&mut self, name: &str) {
        if self.system_db.is_empty() || self.promoted_system_families.contains(name) {
            return;
        }
        let ids: SmallVec<[cosmic_text::fontdb::ID; 4]> = self
            .system_db
            .faces()
            .filter(|face| {
                !self.promoted_system_faces.contains_key(&face.id)
                    && face.families.iter().any(|(family, _)| family == name)
            })
            .map(|face| face.id)
            .collect();
        for id in ids {
            self.promote_system_face(id);
        }
        self.promoted_system_families.insert(name.to_owned());
    }

    fn ensure_default_system_font_promoted(&mut self) {
        if self.system_db.is_empty() {
            return;
        }
        let sans_serif = self
            .font_system
            .db()
            .family_name(&Family::SansSerif)
            .to_owned();
        self.promote_system_family(&sans_serif);
        if self.font_system.db().is_empty() {
            let first_id = self.system_db.faces().next().map(|face| face.id);
            if let Some(first_id) = first_id {
                self.promote_system_face(first_id);
            }
        }
    }

    fn system_face_matches_weight_and_char(
        &mut self,
        id: cosmic_text::fontdb::ID,
        weight: Weight,
        character: char,
        require_weight_match: bool,
    ) -> bool {
        let Some(face_weight) = self.system_db.face(id).map(|face| face.weight) else {
            return false;
        };
        let coverage = self.system_face_coverage(id);
        if require_weight_match
            && face_weight != weight
            && !weight_in_axis(coverage.weight_axis, weight)
        {
            return false;
        }
        coverage.contains(character)
    }

    /// Promotes the best face in `system_db` that has `character`, if it matches better than
    /// `best_active_rank`. `None` for `family_name` stands for all families.
    #[allow(clippy::too_many_arguments)]
    fn promote_better_system_face(
        &mut self,
        family_name: Option<&'static str>,
        character: char,
        weight: Weight,
        style: Style,
        stretch: Stretch,
        best_active_rank: Option<SystemFaceRank>,
        excluded_sources: &[ExcludedFace],
    ) -> Option<SystemFallbackOutcome> {
        let key = SystemFallbackFacesKey {
            family_name,
            weight: weight.0,
            style,
            stretch,
        };
        let faces = self.system_fallback_faces.entry(key).or_insert_with(|| {
            let forbidden = PlatformFallback.forbidden_fallback();
            let faces = self.system_db.faces().filter(|face| match family_name {
                Some(family_name) => face_has_family(face, family_name),
                None => !face_in_any_family(face, forbidden),
            });
            let mut faces = faces.collect::<Vec<_>>();
            faces.sort_by_cached_key(|face| system_face_sort_key(face, weight, style, stretch));
            faces.iter().map(|face| face.id).collect()
        });
        for &id in &*faces.clone() {
            let Some(face) = self.system_db.face(id) else {
                continue;
            };
            if best_active_rank
                .is_some_and(|rank| system_face_rank(face, weight, style, stretch) >= rank)
            {
                break;
            }
            if !self.promoted_system_faces.contains_key(&id)
                && !is_excluded_face(face, excluded_sources)
                && self.system_face_matches_weight_and_char(
                    id,
                    weight,
                    character,
                    family_name.is_some(),
                )
                // The file of a font may be gone since the system fonts were listed.
                && self.promote_system_face(id)
            {
                return Some(SystemFallbackOutcome::Promoted);
            }
        }
        None
    }

    fn promote_system_fallback_in_family(
        &mut self,
        family_name: &'static str,
        character: char,
        weight: Weight,
        style: Style,
        stretch: Stretch,
        current_active_face: Option<cosmic_text::fontdb::ID>,
        excluded_sources: &[ExcludedFace],
    ) -> Option<SystemFallbackOutcome> {
        let active_db = self.font_system.db();
        let mut best_active_rank = None;
        if let Some(active_id) = current_active_face
            && let Some(face) = active_db.face(active_id)
            && !is_excluded_face(face, excluded_sources)
            && face_has_family(face, family_name)
            && db_face_matches_weight(active_db, active_id, weight)
        {
            best_active_rank = Some(system_face_rank(face, weight, style, stretch));
        } else {
            let mut active_candidates: SmallVec<[cosmic_text::fontdb::ID; 4]> = active_db
                .faces()
                .filter(|face| {
                    !is_excluded_face(face, excluded_sources) && face_has_family(face, family_name)
                })
                .map(|face| face.id)
                .collect();
            active_candidates.sort_by_key(|&id| {
                system_face_sort_key(active_db.face(id).unwrap(), weight, style, stretch)
            });
            for id in active_candidates {
                if db_face_matches_weight_and_char(active_db, id, weight, character, true) {
                    best_active_rank = Some(system_face_rank(
                        active_db.face(id).unwrap(),
                        weight,
                        style,
                        stretch,
                    ));
                    break;
                }
            }
        }

        self.promote_better_system_face(
            Some(family_name),
            character,
            weight,
            style,
            stretch,
            best_active_rank,
            excluded_sources,
        )
        .or(best_active_rank.map(|_| SystemFallbackOutcome::Covered))
    }

    #[allow(clippy::too_many_arguments)]
    fn promote_system_fallback_for_char(
        &mut self,
        character: char,
        scripts: &[Script],
        weight: Weight,
        style: Style,
        stretch: Stretch,
        current_active_face: Option<cosmic_text::fontdb::ID>,
        excluded_sources: &[ExcludedFace],
    ) -> SystemFallbackOutcome {
        let fallback = PlatformFallback;
        let locale = self.font_system.locale().to_owned();

        for &script in scripts {
            for &family_name in fallback.script_fallback(script, &locale) {
                if let Some(outcome) = self.promote_system_fallback_in_family(
                    family_name,
                    character,
                    weight,
                    style,
                    stretch,
                    current_active_face,
                    excluded_sources,
                ) {
                    return outcome;
                }
            }
        }

        for &family_name in fallback.common_fallback() {
            if let Some(outcome) = self.promote_system_fallback_in_family(
                family_name,
                character,
                weight,
                style,
                stretch,
                current_active_face,
                excluded_sources,
            ) {
                return outcome;
            }
        }

        let forbidden = fallback.forbidden_fallback();
        let current_rank = current_active_face.and_then(|active_id| {
            let face = self.font_system.db().face(active_id)?;
            (!face_in_any_family(face, forbidden))
                .then(|| system_face_rank(face, weight, style, stretch))
        });

        if let Some(outcome) = self.promote_better_system_face(
            None,
            character,
            weight,
            style,
            stretch,
            current_rank,
            excluded_sources,
        ) {
            return outcome;
        }

        if current_active_face.is_none() && excluded_sources.is_empty() {
            SystemFallbackOutcome::Uncovered
        } else {
            SystemFallbackOutcome::Covered
        }
    }

    fn promote_missing_system_fallbacks(
        &mut self,
        text: &str,
        covered_len: usize,
        attrs_list: &AttrsList,
        spans: &[ShapeSpan],
    ) -> bool {
        if self.system_db.is_empty() {
            return false;
        }

        let mut word_scripts = SmallVec::<[Script; 4]>::new();
        for span in spans {
            for word in &span.words {
                let mut needs_check = false;
                for glyph in &word.glyphs {
                    if glyph.glyph_id == 0 || glyph.start >= covered_len {
                        needs_check = true;
                        break;
                    }
                    let expected_font_id = span_font_id(glyph.metadata);
                    if self
                        .loaded_fonts
                        .get(expected_font_id.0)
                        .is_none_or(|loaded| loaded.font.id() != glyph.font_id)
                    {
                        needs_check = true;
                        break;
                    }
                }
                if !needs_check {
                    continue;
                }

                let mut word_scripts_computed = false;
                let mut collect_word_scripts = |scripts: &mut SmallVec<[Script; 4]>| {
                    if word_scripts_computed {
                        return;
                    }
                    word_scripts_computed = true;
                    scripts.clear();
                    for g in &word.glyphs {
                        if let Some(cluster) = text.get(g.start..g.end) {
                            for ch in cluster.chars() {
                                match ch.script() {
                                    Script::Common
                                    | Script::Inherited
                                    | Script::Latin
                                    | Script::Unknown => {}
                                    script if !scripts.contains(&script) => {
                                        scripts.push(script);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                };

                for glyph in &word.glyphs {
                    let expected_font_id =
                        (glyph.start < covered_len).then(|| span_font_id(glyph.metadata));
                    if glyph.glyph_id != 0 {
                        if let Some(id) = expected_font_id {
                            if self
                                .loaded_fonts
                                .get(id.0)
                                .is_some_and(|loaded| loaded.font.id() == glyph.font_id)
                            {
                                continue;
                            }
                        } else {
                            let sans_serif = self.font_system.db().family_name(&Family::SansSerif);
                            if self
                                .font_system
                                .db()
                                .face(glyph.font_id)
                                .is_some_and(|face| face_has_family(face, sans_serif))
                            {
                                continue;
                            }
                        }
                    }

                    let Some(cluster) = text.get(glyph.start..glyph.end) else {
                        continue;
                    };
                    let mut span_attrs = None;
                    let current_active_face = (glyph.glyph_id != 0).then_some(glyph.font_id);

                    for ch in cluster.chars() {
                        if is_ignorable_fallback_char(ch)
                            || self.uncovered_system_chars.contains(&ch)
                        {
                            continue;
                        }
                        let (weight, style, stretch) = *span_attrs.get_or_insert_with(|| {
                            let attrs = attrs_list.get_span(glyph.start);
                            (attrs.weight, attrs.style, attrs.stretch)
                        });
                        let probe_script = match ch.script() {
                            Script::Common
                            | Script::Inherited
                            | Script::Latin
                            | Script::Unknown => {
                                collect_word_scripts(&mut word_scripts);
                                word_scripts.first().copied()
                            }
                            script => Some(script),
                        };
                        let probe_key = SystemFallbackProbeKey {
                            character: ch,
                            script: probe_script,
                            weight: weight.0,
                            style,
                            stretch,
                        };
                        if self.probed_system_fallbacks.contains(&probe_key) {
                            continue;
                        }
                        if expected_font_id
                            .is_some_and(|id| charmap_covers(&self.loaded_fonts, id, ch))
                        {
                            continue;
                        }
                        collect_word_scripts(&mut word_scripts);

                        let outcome = self.promote_system_fallback_for_char(
                            ch,
                            &word_scripts,
                            weight,
                            style,
                            stretch,
                            current_active_face,
                            &[],
                        );
                        self.probed_system_fallbacks.insert(probe_key);
                        match outcome {
                            SystemFallbackOutcome::Promoted => return true,
                            SystemFallbackOutcome::Covered => {}
                            SystemFallbackOutcome::Uncovered => {
                                self.uncovered_system_chars.insert(ch);
                            }
                        }
                    }
                }
            }
        }

        false
    }

    /// Gives the letters that `spans` draw in a fallback font a face of a preferred family.
    ///
    /// cosmic-text 0.19 skips a family that lacks the weight of the text, and then takes the
    /// font with the nearest weight, whatever its family. Chinese letters of semibold text
    /// come from a serif font then, and "▶" is drawn as a color emoji. Returns whether
    /// `attrs_list` has changed.
    fn prefer_fallback_families(
        &mut self,
        text: &str,
        covered_len: usize,
        attrs_list: &mut AttrsList,
        spans: &[ShapeSpan],
    ) -> bool {
        let mut chosen = Vec::new();
        for word in spans.iter().flat_map(|span| &span.words) {
            for glyph in &word.glyphs {
                if glyph.glyph_id == 0 || glyph.start >= covered_len {
                    continue;
                }
                let own_font_id = span_font_id(glyph.metadata);
                let is_own = |loaded: &LoadedFont| loaded.font.id() == glyph.font_id;
                if self.loaded_fonts.get(own_font_id.0).is_some_and(is_own) {
                    continue;
                }
                let cluster = text.get(glyph.start..glyph.end).unwrap_or_default();
                let Some(character) = cluster.chars().next() else {
                    continue;
                };
                if charmap_covers(&self.loaded_fonts, own_font_id, character) {
                    continue;
                }
                let word_scripts = word.glyphs.iter().flat_map(|glyph| {
                    letter_scripts(text.get(glyph.start..glyph.end).unwrap_or_default())
                });
                let script = letter_scripts(cluster)
                    .chain(word_scripts)
                    .find(|&script| script != Script::Latin);
                let attrs = attrs_list.get_span(glyph.start);
                let key = SystemFallbackProbeKey {
                    character,
                    script,
                    weight: attrs.weight.0,
                    style: attrs.style,
                    stretch: attrs.stretch,
                };
                let face = self.face_of_preferred_family(key, glyph.font_id);
                if let Some(face) = face.filter(|face| face.id != glyph.font_id) {
                    chosen.push((glyph.start..glyph.end, face));
                }
            }
        }

        let mut has_changed = false;
        for (range, PreferredFace { id, family }) in chosen {
            let Some(face) = self.font_system.db().face(id) else {
                continue;
            };
            let attrs = cosmic_text::AttrsOwned::new(&attrs_list.get_span(range.start));
            let attrs = attrs
                .as_attrs()
                .family(Family::Name(family))
                .weight(face.weight)
                .style(face.style)
                .stretch(face.stretch);
            attrs_list.add_span(range, &attrs);
            has_changed = true;
        }
        has_changed
    }

    /// The face nearest to the weight of `key`, from the first preferred family that has its
    /// character. `None` if a preferred family has the exact weight, which cosmic-text finds.
    /// `chosen` is the face that cosmic-text draws the character with.
    fn face_of_preferred_family(
        &mut self,
        key: SystemFallbackProbeKey,
        chosen: cosmic_text::fontdb::ID,
    ) -> Option<PreferredFace> {
        if let Some(&face) = self.faces_of_preferred_families.get(&key) {
            return face;
        }
        let script_families = key.script.map_or(&[][..], |script| {
            PlatformFallback.script_fallback(script, self.font_system.locale())
        });
        let families = [script_families, PlatformFallback.common_fallback()].concat();
        if self
            .font_system
            .db()
            .face(chosen)
            .is_some_and(|face| face.weight.0 == key.weight && face_in_any_family(face, &families))
        {
            self.faces_of_preferred_families.insert(key, None);
            return None;
        }
        let mut nearest = None;
        for family in families {
            let Some((id, from_system_db, has_weight)) = self.nearest_face(family, key) else {
                continue;
            };
            if has_weight {
                nearest = None;
                break;
            }
            nearest = nearest.or(Some((id, from_system_db, family)));
        }
        let face = nearest.and_then(|(id, from_system_db, family)| {
            let id = self.resolve_active_database_id(id, from_system_db)?;
            Some(PreferredFace { id, family })
        });
        self.faces_of_preferred_families.insert(key, face);
        face
    }

    /// The face of `family` that has the character of `key` and is nearest to its weight, whether
    /// it is a face of `system_db`, and whether it has that weight.
    fn nearest_face(
        &mut self,
        family: &str,
        key: SystemFallbackProbeKey,
    ) -> Option<(cosmic_text::fontdb::ID, bool, bool)> {
        let weight = Weight(key.weight);
        let rank = |face| system_face_sort_key(face, weight, key.style, key.stretch);
        let active_faces = self.font_system.db().faces();
        let system_faces = self
            .system_db
            .faces()
            .filter(|face| !self.promoted_system_faces.contains_key(&face.id));
        let mut faces = active_faces
            .map(|face| (face, false))
            .chain(system_faces.map(|face| (face, true)))
            .filter(|(face, _)| face_has_family(face, family))
            .map(|(face, from_system_db)| (rank(face), face.id, from_system_db))
            .collect::<SmallVec<[_; 4]>>();
        faces.sort_unstable();
        let mut nearest = None;
        for (_, id, from_system_db) in faces {
            let mut covers = |require_weight_match| {
                if from_system_db {
                    self.system_face_matches_weight_and_char(
                        id,
                        weight,
                        key.character,
                        require_weight_match,
                    )
                } else {
                    let db = self.font_system.db();
                    db_face_matches_weight_and_char(
                        db,
                        id,
                        weight,
                        key.character,
                        require_weight_match,
                    )
                }
            };
            if covers(true) {
                return Some((id, from_system_db, true));
            }
            if nearest.is_none() && covers(false) {
                nearest = Some((id, from_system_db, false));
            }
        }
        nearest
    }

    fn missing_glyphs(
        &self,
        text: &str,
        font_runs: &[FontRun],
        missing_text_indices: impl IntoIterator<Item = usize>,
    ) -> Vec<MissingGlyph> {
        MissingGlyph::for_text_indices(text, font_runs, missing_text_indices, |font_id| {
            self.fallback_font_class(font_id)
        })
    }

    fn fallback_font_class(&self, font_id: FontId) -> FallbackFontClass {
        self.loaded_font(font_id).face_info.fallback_class()
    }
}

/// Whether a font family is named after emoji, such as Noto Color Emoji, Twemoji and OpenMoji.
fn is_emoji_family(family: &str) -> bool {
    family.contains("moji") || family.contains("Moji")
}

fn span_metadata(font_id: FontId, right_to_left: bool) -> usize {
    font_id.0 << 1 | usize::from(right_to_left)
}

fn span_font_id(metadata: usize) -> FontId {
    FontId(metadata >> 1)
}

/// Records the direction of right-to-left text in its attributes. The shaped word cache of
/// cosmic-text is keyed by text and attributes but not by direction, while mirrored characters
/// such as brackets have different glyphs in each.
///
/// Font runs cover the text up to `covered_len`. The rest keeps its default attributes, since a
/// span of its own could split a word that starts in the last run. Returns whether the line must
/// not share shaped words with other lines, because its attributes do not fully tell direction.
fn mark_right_to_left_spans(text: &str, covered_len: usize, attrs_list: &mut AttrsList) -> bool {
    use unicode_bidi::BidiClass::{AL, AN, LRE, LRO, R, RLE, RLI, RLO, WS};

    if text.is_ascii()
        || !text
            .chars()
            .any(|ch| matches!(unicode_bidi::bidi_class(ch), R | AL | AN | RLE | RLI | RLO))
    {
        return false;
    }

    let bidi = unicode_bidi::BidiInfo::new(text, None);
    let has_override = bidi
        .original_classes
        .iter()
        .any(|class| matches!(class, LRE | LRO | RLE | RLO));
    let is_isolated = has_override || covered_len < text.len();
    let levels = shaped_levels(&bidi);
    let mut marked = Vec::new();
    let mut spans = attrs_list.spans_iter().peekable();
    let mut end = 0;
    for run in levels.chunk_by(|a, b| a.is_rtl() == b.is_rtl()) {
        let start = end;
        end += run.len();
        // Without overrides, words of right-to-left letters are never shaped left to right.
        let is_unambiguous = !is_isolated
            && bidi.original_classes[start..end]
                .iter()
                .all(|class| matches!(class, R | AL | WS));
        if run[0].is_ltr() || is_unambiguous {
            continue;
        }

        // Оба набора диапазонов упорядочены по смещению в тексте. Один шрифт
        // может покрывать несколько RTL-фрагментов, разделённых LTR-текстом.
        while let Some(&(span, attrs)) = spans.peek() {
            if span.start >= end {
                break;
            }
            let range = span.start.max(start)..span.end.min(end);
            if !range.is_empty() {
                let mut attrs = attrs.clone();
                attrs.metadata = span_metadata(span_font_id(attrs.metadata), true);
                marked.push((range, attrs));
            }
            if span.end > end {
                break;
            }
            spans.next();
        }
    }
    drop(spans);
    for (range, attrs) in marked {
        attrs_list.add_span(range, &attrs.as_attrs());
    }
    is_isolated
}

/// The bidi levels cosmic-text shapes a line with, which differ from `BidiInfo::reordered_levels`
/// in how they treat boundary neutrals.
fn shaped_levels(bidi: &unicode_bidi::BidiInfo) -> Vec<unicode_bidi::Level> {
    use unicode_bidi::BidiClass::{B, BN, FSI, LRE, LRI, LRO, PDF, PDI, RLE, RLI, RLO, S, WS};

    let mut levels = bidi.levels.clone();
    for paragraph in &bidi.paragraphs {
        let mut reset_from = Some(paragraph.range.start);
        for (offset, ch) in bidi.text[paragraph.range.clone()].char_indices() {
            let index = paragraph.range.start + offset;
            match bidi.original_classes[index] {
                RLE | LRE | RLO | LRO | PDF | BN => {}
                B | S => {
                    let from = reset_from.take().unwrap_or(index);
                    levels[from..index + ch.len_utf8()].fill(paragraph.level);
                }
                WS | FSI | LRI | RLI | PDI => {
                    reset_from.get_or_insert(index);
                }
                _ => reset_from = None,
            }
        }
        if let Some(from) = reset_from {
            levels[from..paragraph.range.end].fill(paragraph.level);
        }
    }
    levels
}

#[inline(always)]
fn is_paragraph_separator(character: char) -> bool {
    // Looking up the bidi class would take a binary search for each character.
    matches!(
        character,
        '\n' | '\r' | '\u{1c}'..='\u{1e}' | '\u{85}' | '\u{2029}'
    )
}

fn contains_paragraph_separator(text: &str) -> bool {
    if text
        .bytes()
        .any(|byte| matches!(byte, b'\n' | b'\r' | 0x1c | 0x1d | 0x1e))
    {
        return true;
    }

    !text.is_ascii() && text.chars().any(is_paragraph_separator)
}

fn take_font_runs(
    runs: &mut Peekable<impl Iterator<Item = FontRun>>,
    mut len: usize,
) -> SmallVec<[FontRun; 4]> {
    let mut clipped = SmallVec::new();
    while len > 0
        && let Some(run) = runs.peek_mut()
    {
        let taken = run.len.min(len);
        if taken > 0 {
            clipped.push(FontRun {
                len: taken,
                font_id: run.font_id,
            });
            len -= taken;
            run.len -= taken;
        }
        if run.len == 0 {
            runs.next();
        }
    }
    clipped
}

#[cfg(feature = "font-kit")]
fn find_best_match(
    font: &Font,
    candidates: &[FamilyCandidate],
    state: &CosmicTextSystemState,
) -> Result<usize> {
    let candidate_properties = candidates
        .iter()
        .map(|candidate| {
            let face_info = state
                .face_for(candidate.database_id, candidate.from_system_db)
                .context("font face not found in database")?;
            let mut properties = face_info_into_properties(face_info);
            properties.weight = font_kit::properties::Weight(candidate.weight.0.into());
            Ok(properties)
        })
        .collect::<Result<SmallVec<[_; 4]>>>()?;

    let ix =
        font_kit::matching::find_best_match(&candidate_properties, &font_into_properties(font))
            .context("requested font family contains no font matching the other parameters")?;

    Ok(ix)
}

#[cfg(not(feature = "font-kit"))]
fn find_best_match(
    font: &Font,
    candidates: &[FamilyCandidate],
    state: &CosmicTextSystemState,
) -> Result<usize> {
    if candidates.is_empty() {
        anyhow::bail!("requested font family contains no font matching the other parameters");
    }
    if candidates.len() == 1 {
        return Ok(0);
    }

    let target_weight = cosmic_weight(font.weight).0;
    let target_italic = matches!(
        font.style,
        gpui::FontStyle::Italic | gpui::FontStyle::Oblique
    );

    let mut best_index = 0;
    let mut best_rank = None;

    for (index, candidate) in candidates.iter().enumerate() {
        let face_info = state
            .face_for(candidate.database_id, candidate.from_system_db)
            .context("font face not found in database")?;

        let is_italic = matches!(
            face_info.style,
            cosmic_text::Style::Italic | cosmic_text::Style::Oblique
        );
        let rank = (
            stretch_rank(face_info.stretch),
            is_italic != target_italic,
            weight_rank(target_weight, candidate.weight.0),
        );

        if best_rank.is_none_or(|best_rank| rank < best_rank) {
            best_rank = Some(rank);
            best_index = index;
        }
    }

    Ok(best_index)
}

/// Where `stretch` comes in the order CSS tries the widths of a family for text of normal
/// width: the lowest rank wins. <https://www.w3.org/TR/css-fonts-4/#font-style-matching>
#[cfg(not(feature = "font-kit"))]
fn stretch_rank(stretch: Stretch) -> (bool, u16) {
    let normal = Stretch::Normal.to_number();
    let width = stretch.to_number();
    (width > normal, width.abs_diff(normal))
}

/// Where `weight` comes in the order CSS tries the weights of a family for `target`: the
/// lowest rank wins. <https://www.w3.org/TR/css-fonts-4/#font-style-matching>
fn weight_rank(target: u16, weight: u16) -> (u8, u16) {
    let pass = match target {
        400..=500 if (target..=500).contains(&weight) => 0,
        400..=500 if weight < target => 1,
        400..=500 => 2,
        ..400 => u8::from(weight > target),
        _ => u8::from(weight < target),
    };
    (pass, weight.abs_diff(target))
}

/// Whether a face can be a primary font even without an `'m'` glyph.
fn is_allowed_bad_primary_name(post_script_name: &str) -> bool {
    // HACK: To let the storybook run and render Windows caption icons. We should actually do better font fallback.
    matches!(post_script_name, "SegoeFluentIcons" | "Segoe Fluent Icons")
}

/// Returns the weights to load a face at, and its weight axis if it has one:
/// the weights of a variable face's named instances, or the face's own weight.
fn weights_of_data(
    own: cosmic_text::Weight,
    data: &[u8],
    face_index: u32,
) -> SmallVec<[(cosmic_text::Weight, Option<WeightAxis>); 4]> {
    let variable = swash::FontRef::from_index(data, face_index as usize).and_then(|font| {
        let weight_axis = WeightAxis::of(font)?;
        let axis = font.variations().position(|axis| axis.tag() == WGHT)?;
        let mut weights: SmallVec<[(cosmic_text::Weight, Option<WeightAxis>); 4]> = SmallVec::new();
        for instance in font.instances() {
            if let Some(value) = instance.values().nth(axis) {
                let weight = cosmic_text::Weight(value.round() as u16);
                weights.push((weight_axis.clamp(weight), Some(weight_axis)));
            }
        }
        if weights.is_empty() {
            weights.push((weight_axis.clamp(own), Some(weight_axis)));
        }
        weights.sort_by_key(|(weight, _)| weight.0);
        weights.dedup();
        Some(weights)
    });
    if let Some(weights) = variable {
        weights
    } else {
        smallvec::smallvec![(own, None)]
    }
}

/// walks `text[run_offset..run_offset + run_len]` and groups codepoints into
/// spans. inheriting codepoints stay in the current span so shaping clusters
/// like emoji zwj sequences and combining marks are not torn apart.
fn compute_run_spans_with_slots(
    text: &str,
    run_offset: usize,
    run_len: usize,
    fallback_count: usize,
    primary_covers: &mut impl FnMut(char) -> bool,
    fallback_covers: &mut impl FnMut(usize, char) -> bool,
) -> SmallVec<[(usize, usize, Option<usize>); 4]> {
    let mut spans = SmallVec::new();
    let run_end = run_offset + run_len;
    if run_end <= run_offset {
        return spans;
    }
    if fallback_count == 0 {
        spans.push((run_offset, run_end, None));
        return spans;
    }
    let run_text = &text[run_offset..run_end];
    let mut span_start = run_offset;
    let mut span_slot: Option<usize> = None;
    let mut ascii_checked = 0u128;
    let mut ascii_primary = 0u128;
    let mut visit = |abs: usize, ch: char, grapheme: &str| {
        let mut next_slot = if ch.is_ascii() {
            let bit = 1u128 << (ch as u8);
            if ascii_checked & bit == 0 {
                ascii_checked |= bit;
                if primary_covers(ch) {
                    ascii_primary |= bit;
                }
            }
            if ascii_primary & bit != 0 {
                None
            } else {
                pick_fallback_slot(ch, span_slot, fallback_count, fallback_covers)
            }
        } else {
            pick_covering_slot(
                ch,
                span_slot,
                fallback_count,
                primary_covers,
                fallback_covers,
            )
        };
        // A span of its own would break the joining of an Arabic word.
        if grapheme.len() > ch.len_utf8() && !matches!(ch.script(), Script::Arabic | Script::Syriac)
        {
            let covered = match next_slot {
                None => covers_grapheme(grapheme, &mut *primary_covers),
                Some(ix) => covers_grapheme(grapheme, |ch| fallback_covers(ix, ch)),
            };
            if !covered {
                next_slot = span_slot
                    .into_iter()
                    .chain(0..fallback_count)
                    .find(|&ix| covers_grapheme(grapheme, |ch| fallback_covers(ix, ch)))
                    .or(next_slot);
            }
        }
        if next_slot == span_slot {
            return;
        }
        if abs > span_start {
            spans.push((span_start, abs, span_slot));
        }
        span_start = abs;
        span_slot = next_slot;
    };
    if run_text.is_ascii() {
        let bytes = run_text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            visit(run_offset + i, b as char, "");
            if b == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
                i += 2;
            } else {
                i += 1;
            }
        }
    } else {
        for (grapheme_idx, grapheme) in run_text.grapheme_indices(true) {
            let ch = grapheme.chars().next().unwrap_or('\0');
            visit(run_offset + grapheme_idx, ch, grapheme);
        }
    }
    if span_start < run_end {
        spans.push((span_start, run_end, span_slot));
    }
    spans
}

/// Whether a font draws all of `grapheme`. Shaping composes a letter with its marks where it can,
/// so a font with an "é" needs no combining accent for it.
fn covers_grapheme(grapheme: &str, mut covers: impl FnMut(char) -> bool) -> bool {
    let mut chars = grapheme.chars();
    let Some(mut letter) = chars.next() else {
        return true;
    };
    covers(letter)
        && chars.all(|mark| {
            let composed = <char as swash::text::Codepoint>::compose(letter, mark);
            if let Some(composed) = composed.filter(|&ch| covers(ch)) {
                letter = composed;
                return true;
            }
            is_ignorable_fallback_char(mark) || covers(mark)
        })
}

fn pick_fallback_slot(
    ch: char,
    current: Option<usize>,
    fallback_count: usize,
    fallback_covers: &mut impl FnMut(usize, char) -> bool,
) -> Option<usize> {
    if let Some(ix) = current
        && fallback_covers(ix, ch)
    {
        return Some(ix);
    }

    (0..fallback_count).find(|&ix| fallback_covers(ix, ch))
}

fn pick_covering_slot(
    ch: char,
    current: Option<usize>,
    fallback_count: usize,
    primary_covers: &mut impl FnMut(char) -> bool,
    fallback_covers: &mut impl FnMut(usize, char) -> bool,
) -> Option<usize> {
    if primary_covers(ch) {
        return None;
    }
    pick_fallback_slot(ch, current, fallback_count, fallback_covers)
}

fn charmap_covers(loaded_fonts: &[LoadedFont], id: FontId, ch: char) -> bool {
    loaded_fonts
        .get(id.0)
        .is_some_and(|LoadedFont { font, charmap, .. }| {
            charmap.is_some_and(|charmap| charmap.map(font, ch).is_some())
        })
}

fn cosmic_font_features(features: &FontFeatures) -> CosmicFontFeatures {
    let mut result = CosmicFontFeatures::new();
    for &(tag, value) in features.tag_value_list() {
        result.set(cosmic_text::FeatureTag::new(&tag.to_bytes()), value);
    }
    result
}

#[cfg(feature = "font-kit")]
fn font_into_properties(font: &gpui::Font) -> font_kit::properties::Properties {
    font_kit::properties::Properties {
        style: match font.style {
            gpui::FontStyle::Normal => font_kit::properties::Style::Normal,
            gpui::FontStyle::Italic => font_kit::properties::Style::Italic,
            gpui::FontStyle::Oblique => font_kit::properties::Style::Oblique,
        },
        weight: font_kit::properties::Weight(font.weight.0),
        stretch: Default::default(),
    }
}

#[cfg(feature = "font-kit")]
fn face_info_into_properties(
    face_info: &cosmic_text::fontdb::FaceInfo,
) -> font_kit::properties::Properties {
    font_kit::properties::Properties {
        style: match face_info.style {
            cosmic_text::Style::Normal => font_kit::properties::Style::Normal,
            cosmic_text::Style::Italic => font_kit::properties::Style::Italic,
            cosmic_text::Style::Oblique => font_kit::properties::Style::Oblique,
        },
        weight: font_kit::properties::Weight(face_info.weight.0.into()),
        stretch: match face_info.stretch {
            cosmic_text::Stretch::Condensed => font_kit::properties::Stretch::CONDENSED,
            cosmic_text::Stretch::Expanded => font_kit::properties::Stretch::EXPANDED,
            cosmic_text::Stretch::ExtraCondensed => font_kit::properties::Stretch::EXTRA_CONDENSED,
            cosmic_text::Stretch::ExtraExpanded => font_kit::properties::Stretch::EXTRA_EXPANDED,
            cosmic_text::Stretch::Normal => font_kit::properties::Stretch::NORMAL,
            cosmic_text::Stretch::SemiCondensed => font_kit::properties::Stretch::SEMI_CONDENSED,
            cosmic_text::Stretch::SemiExpanded => font_kit::properties::Stretch::SEMI_EXPANDED,
            cosmic_text::Stretch::UltraCondensed => font_kit::properties::Stretch::ULTRA_CONDENSED,
            cosmic_text::Stretch::UltraExpanded => font_kit::properties::Stretch::ULTRA_EXPANDED,
        },
    }
}

/// The glyphs of a face drawn in color: swash draws `COLR` version 0 layers and bitmaps,
/// `paint_graph` draws `COLR` version 1 paint graphs if the face has TrueType outlines, and
/// `svg_glyph` draws OpenType `SVG ` color glyphs.
fn color_glyph_support(data: &[u8], face_index: u32) -> ColorGlyphSupport {
    let face = FontRef::from_index(data, face_index);
    let colr = if face.is_ok_and(|face| face.glyf().is_ok()) {
        ColrSupport::LayersAndPaintGraphs
    } else {
        ColrSupport::Layers
    };
    ColorGlyphSupport {
        colr,
        bitmaps: ColorBitmapSupport::Drawn,
        svg: ColorSvgSupport::Drawn,
    }
}

/// The `cmap` subtable a face maps characters to glyphs with: the one HarfRust shapes with.
///
/// Swash's charmap reads only formats 4 and 12, so it maps nothing in a face whose only
/// Unicode subtable is format 13, as in last-resort fonts that draw every character as one
/// glyph. See <https://github.com/dfrg/swash/issues/162>.
///
/// Skrifa's `Charmap` reads format 13 from version 0.50, but cosmic-text 0.19, and its main
/// branch, allow Skrifa 0.40 to 0.44. Once cosmic-text allows 0.50, replace this type with
/// Skrifa's `Charmap`.
#[derive(Clone, Copy, Debug)]
struct Charmap {
    subtable_start: usize,
    subtable_end: usize,
    encoding: CmapEncoding,
}

/// How a `cmap` subtable encodes characters.
#[derive(Clone, Copy, Debug)]
enum CmapEncoding {
    Unicode,
    /// A symbol font's subtable, which maps U+0000..=U+00FF at U+F000..=U+F0FF.
    Symbol,
}

impl Charmap {
    /// The subtable HarfRust picks for the face at `face_index` of `data`. Faces whose only
    /// subtable is a Mac Roman one map no characters.
    fn of(data: &[u8], face_index: u32) -> Option<Self> {
        let font = FontRef::from_index(data, face_index).ok()?;
        let (_, record, subtable) = font.cmap().ok()?.best_subtable()?;
        let encoding = match record.platform_id() {
            PlatformId::Macintosh => return None,
            _ if record.is_symbol() => CmapEncoding::Symbol,
            _ => CmapEncoding::Unicode,
        };
        let bytes = subtable.offset_data().as_bytes();
        let subtable_start = bytes.as_ptr().addr() - data.as_ptr().addr();
        Some(Self {
            subtable_start,
            subtable_end: subtable_start + bytes.len(),
            encoding,
        })
    }

    /// The glyph `font` draws `character` with, if the subtable maps it.
    fn map(self, font: &CosmicTextFont, character: char) -> Option<GlyphId> {
        self.map_data(font.data(), character)
    }

    fn map_data(self, data: &[u8], character: char) -> Option<GlyphId> {
        let bytes = data.get(self.subtable_start..self.subtable_end)?;
        let subtable = CmapSubtable::read(bytes.into()).ok()?;
        let code_point = u32::from(character);
        let glyph_id = subtable
            .map_codepoint(code_point)
            .or_else(|| match self.encoding {
                CmapEncoding::Symbol if code_point <= 0xFF => {
                    subtable.map_codepoint(0xF000 + code_point)
                }
                CmapEncoding::Symbol | CmapEncoding::Unicode => None,
            })?
            .to_u32();
        (glyph_id != 0).then_some(GlyphId(glyph_id))
    }
}

struct SystemFaceCoverage {
    weight_axis: Option<(f32, f32)>,
    encoding: CmapEncoding,
    ranges: Box<[(u32, u32)]>,
}

impl Default for SystemFaceCoverage {
    fn default() -> Self {
        Self {
            weight_axis: None,
            encoding: CmapEncoding::Unicode,
            ranges: Box::new([]),
        }
    }
}

impl SystemFaceCoverage {
    fn from_face_data(data: &[u8], face_index: u32) -> Self {
        let weight_axis = font_weight_axis(data, face_index);
        let Some(charmap) = Charmap::of(data, face_index) else {
            return Self {
                weight_axis,
                ..Self::default()
            };
        };
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        let mut sorted = true;
        let mut push_range = |start: u32, end: u32| {
            if start > end {
                return;
            }
            if let Some(last) = ranges.last_mut() {
                if start < last.0 {
                    sorted = false;
                    ranges.push((start, end));
                } else if start <= last.1.saturating_add(1) {
                    last.1 = last.1.max(end);
                } else {
                    ranges.push((start, end));
                }
            } else {
                ranges.push((start, end));
            }
        };
        if let Some(bytes) = data.get(charmap.subtable_start..charmap.subtable_end)
            && let std::result::Result::Ok(subtable) = CmapSubtable::read(bytes.into())
        {
            match subtable {
                CmapSubtable::Format0(table) => {
                    for (cp, &glyph_id) in table.glyph_id_array().iter().enumerate() {
                        if glyph_id != 0 {
                            push_range(cp as u32, cp as u32);
                        }
                    }
                }
                CmapSubtable::Format12(table) => {
                    for group in table.groups() {
                        let mut start = group.start_char_code();
                        let end = group.end_char_code();
                        if group.start_glyph_id() == 0 {
                            start = start.saturating_add(1);
                        }
                        push_range(start, end);
                    }
                }
                CmapSubtable::Format13(table) => {
                    for group in table.groups() {
                        if group.glyph_id() != 0 {
                            push_range(group.start_char_code(), group.end_char_code());
                        }
                    }
                }
                other => {
                    for (cp, glyph_id) in other.iter() {
                        if glyph_id.to_u32() != 0 {
                            push_range(cp, cp);
                        }
                    }
                }
            }
        }
        if !sorted {
            ranges.sort_unstable();
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
            for (start, end) in ranges {
                if let Some(last) = merged.last_mut()
                    && start <= last.1.saturating_add(1)
                {
                    last.1 = last.1.max(end);
                } else {
                    merged.push((start, end));
                }
            }
            ranges = merged;
        }
        Self {
            weight_axis,
            encoding: charmap.encoding,
            ranges: ranges.into_boxed_slice(),
        }
    }

    fn contains(&self, character: char) -> bool {
        let cp = u32::from(character);
        let has = |target: u32| {
            let idx = self.ranges.partition_point(|&(start, _)| start <= target);
            idx > 0 && target <= self.ranges[idx - 1].1
        };
        has(cp) || (matches!(self.encoding, CmapEncoding::Symbol) && cp <= 0xFF && has(0xF000 + cp))
    }
}

fn is_ignorable_fallback_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{FE00}'..='\u{FE0F}'
                | '\u{FEFF}'
                | '\u{E0100}'..='\u{E01EF}'
        )
}

fn is_excluded_face(
    face: &cosmic_text::fontdb::FaceInfo,
    excluded_sources: &[ExcludedFace],
) -> bool {
    excluded_sources
        .iter()
        .any(|excluded| excluded.matches(face))
}

fn face_has_family(face: &cosmic_text::fontdb::FaceInfo, family_name: &str) -> bool {
    face.families.iter().any(|(name, _)| name == family_name)
}

fn face_in_any_family(face: &cosmic_text::fontdb::FaceInfo, families: &[&str]) -> bool {
    families
        .iter()
        .any(|family_name| face_has_family(face, family_name))
}

type SystemFaceRank = (bool, u16, u16, u8, u16, u16);

fn system_face_rank(
    face: &cosmic_text::fontdb::FaceInfo,
    weight: Weight,
    style: Style,
    stretch: Stretch,
) -> SystemFaceRank {
    let not_emoji = !face.post_script_name.contains("Emoji");
    let font_weight_diff = weight.0.abs_diff(face.weight.0);
    let font_stretch_diff = stretch.to_number().abs_diff(face.stretch.to_number());
    let font_style_diff = match (style, face.style) {
        (Style::Normal, Style::Normal)
        | (Style::Italic, Style::Italic)
        | (Style::Oblique, Style::Oblique) => 0,
        (Style::Italic, Style::Oblique) | (Style::Oblique, Style::Italic) => 1,
        (Style::Normal, Style::Italic)
        | (Style::Normal, Style::Oblique)
        | (Style::Italic, Style::Normal)
        | (Style::Oblique, Style::Normal) => 2,
    };
    (
        not_emoji,
        font_weight_diff,
        font_stretch_diff,
        font_style_diff,
        face.weight.0,
        face.stretch.to_number(),
    )
}

fn system_face_sort_key(
    face: &cosmic_text::fontdb::FaceInfo,
    weight: Weight,
    style: Style,
    stretch: Stretch,
) -> (bool, u16, u16, u8, u16, u16, cosmic_text::fontdb::ID) {
    let (not_emoji, weight_diff, stretch_diff, style_diff, face_weight, face_stretch) =
        system_face_rank(face, weight, style, stretch);
    (
        not_emoji,
        weight_diff,
        stretch_diff,
        style_diff,
        face_weight,
        face_stretch,
        face.id,
    )
}

fn font_weight_axis(data: &[u8], face_index: u32) -> Option<(f32, f32)> {
    let font_ref = FontRef::from_index(data, face_index).ok()?;
    let axis = font_ref.axes().get_by_tag(SkrifaTag::new(b"wght"))?;
    Some((axis.min_value(), axis.max_value()))
}

fn weight_in_axis(axis: Option<(f32, f32)>, weight: Weight) -> bool {
    let w = f32::from(weight.0);
    axis.is_some_and(|(min, max)| w >= min && w <= max)
}

fn db_face_matches_weight(
    db: &cosmic_text::fontdb::Database,
    id: cosmic_text::fontdb::ID,
    weight: Weight,
) -> bool {
    let Some(face) = db.face(id) else {
        return false;
    };
    face.weight == weight
        || db
            .with_face_data(id, |data, face_index| {
                weight_in_axis(font_weight_axis(data, face_index), weight)
            })
            .unwrap_or(false)
}

fn db_face_matches_weight_and_char(
    db: &cosmic_text::fontdb::Database,
    id: cosmic_text::fontdb::ID,
    weight: Weight,
    character: char,
    require_weight_match: bool,
) -> bool {
    let Some(face) = db.face(id) else {
        return false;
    };
    let weight_exact = face.weight == weight;
    db.with_face_data(id, |data, face_index| {
        if require_weight_match
            && !weight_exact
            && !weight_in_axis(font_weight_axis(data, face_index), weight)
        {
            return false;
        }
        Charmap::of(data, face_index)
            .is_some_and(|charmap| charmap.map_data(data, character).is_some())
    })
    .unwrap_or(false)
}

fn charmap_of(db: &cosmic_text::fontdb::Database, id: cosmic_text::fontdb::ID) -> Option<Charmap> {
    db.with_face_data(id, Charmap::of).flatten()
}

/// Whether `byte` is a vertical tab or a form feed. They break a line as a line feed does, but fonts
/// have no glyph for them, so shaping would draw a box.
fn is_unmapped_line_break(byte: u8) -> bool {
    matches!(byte, 0x0b | 0x0c)
}

/// Removes the boxes for vertical tabs and form feeds, and moves what is to the right of them left.
fn remove_unmapped_line_breaks(
    text: &str,
    line_is_rtl: bool,
    layout: &mut cosmic_text::LayoutLine,
) {
    let is_box =
        |glyph: &cosmic_text::LayoutGlyph| is_unmapped_line_break(text.as_bytes()[glyph.start]);
    let mut removed = 0.;
    let move_left = |glyph: &mut cosmic_text::LayoutGlyph| {
        glyph.x -= removed;
        if is_box(glyph) {
            removed += glyph.w;
        }
    };
    // cosmic-text lays a right-to-left line out from its right edge.
    if line_is_rtl {
        layout.glyphs.iter_mut().rev().for_each(move_left);
    } else {
        layout.glyphs.iter_mut().for_each(move_left);
    }
    layout.glyphs.retain(|glyph| !is_box(glyph));
    layout.w -= removed;
}

/// Whether a face can draw text, unlike the faces of emoji and icons.
fn has_letters(face: &cosmic_text::fontdb::FaceInfo) -> bool {
    use cosmic_text::skrifa::MetadataProvider as _;
    let mut db = cosmic_text::fontdb::Database::new();
    let ids = db.load_font_source(face.source.clone());
    ids.into_iter().any(|id| {
        db.with_face_data(id, |data, face_index| {
            face_index == face.index
                && FontRef::from_index(data, face_index)
                    .is_ok_and(|font| font.charmap().map('m').is_some())
        })
        .unwrap_or(false)
    })
}

fn font_face_info(db: &cosmic_text::fontdb::Database, id: cosmic_text::fontdb::ID) -> FontFaceInfo {
    db.with_face_data(id, |data, face_index| {
        FontFaceInfo::from_font_data(data, face_index, color_glyph_support(data, face_index))
    })
    .unwrap_or_default()
}

/// The scripts of the letters in `text`. Digits, punctuation and marks take those of their
/// neighbors.
fn letter_scripts(text: &str) -> impl Iterator<Item = Script> {
    text.chars()
        .map(|ch| ch.script())
        .filter(|script| !matches!(script, Script::Common | Script::Inherited | Script::Unknown))
}

/// Whether `text` may have letters of a script with shaping rules of its own. Latin, Cyrillic,
/// Greek, Chinese and Japanese letters look the same whichever script they are shaped as.
fn has_complex_script(text: &str) -> bool {
    !text.is_ascii()
        && text.chars().any(|ch| {
            matches!(
                ch,
                '\u{590}'..='\u{1cff}'
                    | '\u{a800}'..='\u{abff}'
                    | '\u{fb1d}'..='\u{fdff}'
                    | '\u{fe70}'..='\u{fefc}'
                    | '\u{10800}'..='\u{11fff}'
                    | '\u{1e800}'..='\u{1efff}'
            )
        })
}

fn has_several_scripts(text: &str) -> bool {
    has_complex_script(text) && !letter_scripts(text).all_equal()
}

/// cosmic-text 0.19 shapes a word with the rules of its first script. Letters of another script
/// that follow without a space then lose their ligatures, and vowel signs their place. Shape the
/// part in each script on its own. Returns whether it changed a word.
fn split_words_at_scripts(
    line: &mut ShapeLine,
    font_system: &mut FontSystem,
    text: &str,
    attrs_list: &AttrsList,
) -> bool {
    let mut has_split = false;
    for span in &mut line.spans {
        for word in &mut span.words {
            let start = word.glyphs.iter().map(|glyph| glyph.start).min();
            let end = word.glyphs.iter().map(|glyph| glyph.end).max();
            let Some((start, end)) = start.zip(end) else {
                continue;
            };
            if !has_several_scripts(&text[start..end]) {
                continue;
            }
            let mut script = None;
            let mut starts = SmallVec::<[usize; 4]>::new();
            for (offset, grapheme) in text[start..end].grapheme_indices(true) {
                let Some(own) = letter_scripts(grapheme).next() else {
                    continue;
                };
                if script.replace(own).is_some_and(|previous| previous != own) {
                    starts.push(start + offset);
                }
            }
            has_split = true;
            word.glyphs.clear();
            starts.push(end);
            let mut part_start = start;
            for part_end in starts {
                let mut part = ShapeWord::new(
                    font_system,
                    text,
                    attrs_list,
                    part_start..part_end,
                    span.level,
                    word.blank,
                    cosmic_text::Shaping::Advanced,
                );
                word.glyphs.append(&mut part.glyphs);
                part_start = part_end;
            }
            if line.rtl {
                word.glyphs.reverse();
            }
        }
    }
    has_split
}

/// cosmic-text 0.19 appends runs in source order even though each RTL run
/// is shaped in visual order. Repair this before layout assigns positions.
/// Remove this workaround once we use a version of cosmic-text that fixes
/// <https://github.com/pop-os/cosmic-text/issues/564>.
fn order_runs_in_rtl_words(line: &mut ShapeLine) {
    for span in &mut line.spans {
        if !span.level.is_rtl() {
            continue;
        }
        for word in &mut span.words {
            // ShapeSpan reverses each word on RTL lines. Restore that order
            // across runs, keeping glyphs with the same cluster start together.
            if line.rtl {
                word.glyphs.sort_by_key(|glyph| glyph.start);
            } else {
                word.glyphs
                    .sort_by_key(|glyph| std::cmp::Reverse(glyph.start));
            }
        }
    }
}

#[cfg(test)]
mod missing_glyph_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// One contiguous slice of a `FontRun` that maps to a single slot. `slot` is
    /// `None` for the primary font and `Some(ix)` for `fallback_chain[ix]`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct RunSpan {
        start: usize,
        end: usize,
        slot: Option<usize>,
        font_id: FontId,
    }

    fn compute_run_spans(
        text: &str,
        run_offset: usize,
        run_len: usize,
        primary: FontId,
        fallback_chain: &[(FontId, SharedString)],
        covers: &impl Fn(FontId, char) -> bool,
    ) -> SmallVec<[RunSpan; 4]> {
        let mut primary_covers = |ch: char| covers(primary, ch);
        let mut fallback_covers = |slot: usize, ch: char| covers(fallback_chain[slot].0, ch);
        compute_run_spans_with_slots(
            text,
            run_offset,
            run_len,
            fallback_chain.len(),
            &mut primary_covers,
            &mut fallback_covers,
        )
        .into_iter()
        .map(|(start, end, slot)| RunSpan {
            start,
            end,
            slot,
            font_id: slot_font_id(slot, primary, fallback_chain),
        })
        .collect()
    }

    fn slot_font_id(
        slot: Option<usize>,
        primary: FontId,
        fallback_chain: &[(FontId, SharedString)],
    ) -> FontId {
        match slot {
            None => primary,
            Some(ix) => fallback_chain[ix].0,
        }
    }

    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn all_font_names_tracks_available_families() -> Result<()> {
        let text_system = gpui::TextSystem::new(Arc::new(
            CosmicTextSystem::new_without_system_fonts("IBM Plex Sans"),
        ));
        assert!(text_system.all_font_names().is_empty());

        text_system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../../assets/fonts/lilex/Lilex-Regular.ttf"
        ))])?;
        assert_eq!(text_system.all_font_names(), ["Lilex"]);

        text_system.add_fonts(vec![
            Cow::Borrowed(IBM_PLEX),
            Cow::Borrowed(include_bytes!("../../../assets/fonts/lilex/Lilex-Bold.ttf")),
        ])?;
        assert_eq!(text_system.all_font_names(), ["IBM Plex Sans", "Lilex"]);
        Ok(())
    }

    fn fid(i: usize) -> FontId {
        FontId(i)
    }

    fn chain(ids: &[usize]) -> SmallVec<[(FontId, SharedString); 4]> {
        ids.iter()
            .map(|&i| (fid(i), SharedString::from(format!("fb{i}"))))
            .collect()
    }

    fn span(start: usize, end: usize, slot: Option<usize>, font_id: FontId) -> RunSpan {
        RunSpan {
            start,
            end,
            slot,
            font_id,
        }
    }

    const IBM_PLEX: &[u8] =
        include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");
    const LILEX: &[u8] = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");
    const NOTO_HEBREW: &[u8] =
        include_bytes!("../../gpui_visual_tests/fonts/noto/NotoSansHebrew-Regular.ttf");
    const NOTO_DEVANAGARI: &[u8] =
        include_bytes!("../../gpui_visual_tests/fonts/noto/NotoSansDevanagari-Regular.ttf");

    #[test]
    fn ltr_word_keeps_script_order_on_an_rtl_line() -> Result<()> {
        let system = text_system()?;
        system.add_fonts(vec![
            Cow::Borrowed(NOTO_HEBREW),
            Cow::Borrowed(NOTO_DEVANAGARI),
        ])?;
        let font_id = system.font_id(&gpui::font("IBM Plex Sans"))?;
        let text = "של PDFकिताब";
        let len = text.len();
        let layout = system.layout_line(text, gpui::px(16.), &[FontRun { len, font_id }]);
        let positions = |range: std::ops::Range<usize>| {
            layout
                .runs
                .iter()
                .flat_map(|run| &run.glyphs)
                .filter(move |glyph| range.contains(&glyph.index))
                .map(|glyph| glyph.position.x)
        };
        let pdf_right = positions("של ".len().."של PDF".len()).max().unwrap();
        let deva_left = positions("של PDF".len()..len).min().unwrap();
        assert!(pdf_right < deva_left, "{pdf_right:?} >= {deva_left:?}");
        Ok(())
    }

    #[test]
    fn letters_after_another_script_keep_their_shapes() -> Result<()> {
        const NOTO_ARABIC: &[u8] =
            include_bytes!("../../gpui_visual_tests/fonts/noto/NotoSansArabic-Regular.ttf");
        let text_system = text_system()?;
        text_system.add_fonts(vec![
            Cow::Borrowed(IBM_PLEX),
            Cow::Borrowed(NOTO_ARABIC),
            Cow::Borrowed(NOTO_DEVANAGARI),
            Cow::Borrowed(NOTO_HEBREW),
        ])?;
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let size = gpui::px(16.);
        let glyphs = |text: &str, from: usize| {
            let len = text.len();
            let layout = text_system.layout_line(text, size, &[FontRun { len, font_id }]);
            let glyphs = layout.runs.iter().flat_map(|run| {
                run.glyphs
                    .iter()
                    .filter(|glyph| glyph.index >= from)
                    .map(|glyph| (run.font_id, glyph.id, glyph.index - from))
            });
            (glyphs.collect::<Vec<_>>(), f32::from(layout.width))
        };
        // The vowel sign of "कि" is drawn before its letter, and Arabic letters are joined.
        for (before, after) in [
            ("PDF", "किताब"),
            ("PDF", "क्षि"),
            ("Файл", "हिन्दी"),
            ("«PDF", "श्री»"),
            ("हिन्दी", "PDF"),
            ("של", "سلام"),
            ("سلام", "של"),
            ("PDF של", "سلام"),
        ] {
            let text = format!("{before}{after}");
            let (_, before_width) = glyphs(before, 0);
            let (alone, after_width) = glyphs(after, 0);
            let (together, width) = glyphs(&text, before.len());
            assert_eq!(together, alone, "{text}");
            assert!((width - before_width - after_width).abs() < 0.01, "{text}");
        }
        Ok(())
    }

    #[test]
    fn generic_monospace_uses_an_available_monospace_family() -> Result<()> {
        let text_system = text_system()?;
        assert_eq!(
            text_system.generic_font_family(GenericFontFamily::Monospace),
            None
        );
        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        assert_eq!(
            text_system.generic_font_family(GenericFontFamily::Monospace),
            Some("Lilex".into())
        );
        Ok(())
    }

    #[test]
    fn fallback_font_prefers_configured_faces_and_skips_exclusions() -> Result<()> {
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        const FORMAT_13_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestFormat13.ttf");
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![
            Cow::Borrowed(COLOR_FONT),
            Cow::Borrowed(LILEX),
            Cow::Borrowed(FORMAT_13_FONT),
        ])?;
        let primary = text_system.font_id(&Font {
            fallbacks: Some(FontFallbacks::from_fonts(vec![
                "GpuiTestFormat13".into(),
                "Lilex".into(),
            ])),
            ..gpui::font("GpuiTestColor")
        })?;
        let first = text_system.font_id(&gpui::font("GpuiTestFormat13"))?;
        let second = text_system.font_id(&gpui::font("Lilex"))?;
        assert_eq!(text_system.fallback_font(primary, 'b', &[]), Some(first));
        assert_eq!(
            text_system.fallback_font(primary, 'b', &[first]),
            Some(second)
        );
        assert_eq!(
            text_system.fallback_font(primary, 'b', &[first, second]),
            None
        );
        Ok(())
    }

    #[test]
    fn fallback_font_exports_the_selected_color_face() -> Result<()> {
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![Cow::Borrowed(COLOR_FONT), Cow::Borrowed(LILEX)])?;
        let primary = text_system.font_id(&gpui::font("Lilex"))?;
        let fallback = text_system
            .fallback_font(primary, 'A', &[])
            .context("no color fallback")?;
        assert_ne!(primary, fallback);
        assert!(text_system.glyph_for_char(fallback, 'A').is_some());
        assert!(
            text_system
                .fallback_font(primary, 'A', &[fallback])
                .is_none()
        );
        assert!(text_system.font_data(fid(usize::MAX)).is_none());

        let FontData { data, index } = text_system.font_data(fallback).context("no font data")?;
        drop(text_system);
        assert_eq!(index, 0);
        assert_eq!((*data).as_ref(), COLOR_FONT);
        Ok(())
    }

    /// Replaces a font's family name with another one of the same length.
    pub(super) fn rename_family(data: &[u8], from: &str, to: &str) -> Vec<u8> {
        let [from, to] = [from, to].map(|name| {
            let bytes = name.encode_utf16().flat_map(u16::to_be_bytes);
            bytes.collect::<Vec<_>>()
        });
        let mut data = data.to_vec();
        for start in 0..data.len() {
            if data[start..].starts_with(&from) {
                data[start..start + from.len()].copy_from_slice(&to);
            }
        }
        data
    }

    /// A font named `family`, which has as many letters as "GpuiTestColor". Lilex has its only
    /// emoji "©" too, but not in color.
    fn color_emoji_font(family: &str) -> Vec<u8> {
        const FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        let mut font = rename_family(FONT, "GpuiTestColor", family);
        // The last and first characters of the segments of `cmap`, then what to add to get glyphs.
        let [from, to] = [
            [
                0x41_u16, 0x6d, 0xffff, 0, 0x41, 0x6d, 0xffff, 0xffc0, 0xff96,
            ],
            [0x6d, 0xa9, 0xffff, 0, 0x6d, 0xa9, 0xffff, 0xff96, 0xff58],
        ]
        .map(|segments| segments.map(u16::to_be_bytes).concat());
        let start = font.windows(from.len()).position(|bytes| bytes == from);
        let start = start.expect("the font has the letters \"A\" and \"m\"");
        font[start..start + to.len()].copy_from_slice(&to);
        font
    }

    #[test]
    fn emoji_use_a_font_that_draws_them_in_color() -> Result<()> {
        let text = "A©\u{fe0f}A";
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Owned(color_emoji_font("GpuiTestColor")),
            Cow::Owned(rename_family(LILEX, "Lilex", "Emoji")),
            Cow::Owned(color_emoji_font("GpuiTestEmoji")),
        ])?;
        // Loaded as fallbacks first, the fonts would have a second ID.
        for family in text_system.all_font_names() {
            text_system.font_id(&gpui::font(family))?;
        }

        for (family, fallback, emoji_family) in [
            ("Lilex", Some("GpuiTestColor"), "GpuiTestColor"),
            ("Lilex", None, "GpuiTestEmoji"),
            // An emoji font without colors is an application's own choice.
            ("Emoji", None, "Emoji"),
            ("Lilex", Some("Emoji"), "Emoji"),
        ] {
            let emoji_font_id = text_system.font_id(&gpui::font(emoji_family))?;
            let font_id = text_system.font_id(&Font {
                fallbacks: fallback.map(|name| FontFallbacks::from_fonts(vec![name.into()])),
                ..gpui::font(family)
            })?;
            let run = FontRun {
                len: text.len(),
                font_id,
            };
            let layout = text_system.layout_line(text, gpui::px(16.), &[run]);
            let font_at = |index| {
                let mut runs = layout.runs.iter();
                runs.find(|run| run.glyphs.iter().any(|glyph| glyph.index == index))
                    .map(|run| run.font_id)
            };
            assert_eq!(
                [0, 1, 6].map(font_at),
                [Some(font_id), Some(emoji_font_id), Some(font_id)],
                "{family} with {fallback:?}"
            );
        }
        Ok(())
    }

    fn loaded_family_names(text_system: &CosmicTextSystem) -> Vec<String> {
        let state = text_system.0.read();
        state
            .loaded_fonts
            .iter()
            .filter_map(|loaded| {
                let face = state.font_system.db().face(loaded.font.id())?;
                Some(face.families.first()?.0.clone())
            })
            .collect()
    }

    fn run_family_at(
        text_system: &CosmicTextSystem,
        layout: &gpui::LineLayout,
        index: usize,
    ) -> Option<String> {
        let font_id = layout
            .runs
            .iter()
            .find(|run| run.glyphs.iter().any(|glyph| glyph.index == index))
            .map(|run| run.font_id)?;
        let state = text_system.0.read();
        let db_id = state.loaded_font(font_id).font.id();
        let face = state.font_system.db().face(db_id)?;
        Some(face.families.first()?.0.clone())
    }

    #[test]
    fn text_presentation_emoji_does_not_load_system_emoji_fonts() -> Result<()> {
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Owned(rename_family(COLOR_FONT, "GpuiTestColor", "GpuiTestEmoji")),
        ])?;
        let font_id = text_system.font_id(&gpui::font("Lilex"))?;
        let text = "😀\u{fe0e}";
        let run = FontRun {
            len: text.len(),
            font_id,
        };
        let _ = text_system.layout_line(text, gpui::px(16.), &[run]);

        let state = text_system.0.read();
        assert!(state.emoji_faces.is_none());
        drop(state);
        assert!(
            !loaded_family_names(&text_system)
                .iter()
                .any(|name| name == "GpuiTestEmoji")
        );
        Ok(())
    }

    #[test]
    fn primary_and_fallback_color_fonts_do_not_load_system_emoji_fonts() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Owned(color_emoji_font("GpuiTestColor")),
            Cow::Owned(color_emoji_font("UnusedEmoji01")),
        ])?;

        let primary_color = text_system.font_id(&gpui::font("GpuiTestColor"))?;
        let text = "©\u{fe0f}";
        let _ = text_system.layout_line(
            text,
            gpui::px(16.),
            &[FontRun {
                len: text.len(),
                font_id: primary_color,
            }],
        );
        assert!(text_system.0.read().emoji_faces.is_none());
        assert!(
            !loaded_family_names(&text_system)
                .iter()
                .any(|name| name == "UnusedEmoji01")
        );

        let with_fallback = text_system.font_id(&Font {
            fallbacks: Some(FontFallbacks::from_fonts(vec!["GpuiTestColor".into()])),
            ..gpui::font("Lilex")
        })?;
        let layout = text_system.layout_line(
            text,
            gpui::px(16.),
            &[FontRun {
                len: text.len(),
                font_id: with_fallback,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &layout, 0).as_deref(),
            Some("GpuiTestColor")
        );
        assert!(text_system.0.read().emoji_faces.is_none());
        assert!(
            !loaded_family_names(&text_system)
                .iter()
                .any(|name| name == "UnusedEmoji01")
        );
        Ok(())
    }

    #[test]
    fn system_emoji_fallback_loads_only_until_first_color_match() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Owned(rename_family(LILEX, "Lilex", "Emoji")),
            Cow::Owned(color_emoji_font("FirstEmoji001")),
            Cow::Owned(color_emoji_font("SecondEmoji02")),
        ])?;
        let font_id = text_system.font_id(&gpui::font("Lilex"))?;
        let text = "A©\u{fe0f}A";
        let layout = text_system.layout_line(
            text,
            gpui::px(16.),
            &[FontRun {
                len: text.len(),
                font_id,
            }],
        );

        assert_eq!(
            run_family_at(&text_system, &layout, 1).as_deref(),
            Some("FirstEmoji001")
        );
        let loaded = loaded_family_names(&text_system);
        assert!(loaded.iter().any(|name| name == "Emoji"));
        assert!(loaded.iter().any(|name| name == "FirstEmoji001"));
        assert!(!loaded.iter().any(|name| name == "SecondEmoji02"));

        let state = text_system.0.read();
        let faces = state.emoji_faces.as_ref().expect("emoji faces cached");
        let second = faces
            .iter()
            .find(|candidate| candidate.family == "SecondEmoji02")
            .expect("second emoji face listed");
        assert!(matches!(second.state, EmojiFaceState::Unloaded { .. }));
        Ok(())
    }

    #[test]
    fn add_fonts_invalidates_cached_emoji_face_candidates() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        let font_id = text_system.font_id(&gpui::font("Lilex"))?;
        let text = "©\u{fe0f}";
        let _ = text_system.layout_line(
            text,
            gpui::px(16.),
            &[FontRun {
                len: text.len(),
                font_id,
            }],
        );
        assert_eq!(
            text_system.0.read().emoji_faces.as_ref().map(Vec::len),
            Some(0)
        );

        text_system.add_fonts(vec![Cow::Owned(color_emoji_font("LateEmojiFont"))])?;
        assert!(text_system.0.read().emoji_faces.is_none());
        let layout = text_system.layout_line(
            text,
            gpui::px(16.),
            &[FontRun {
                len: text.len(),
                font_id,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &layout, 0).as_deref(),
            Some("LateEmojiFont")
        );
        Ok(())
    }

    const PAINT_GRAPH_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColorV1.ttf");

    #[test]
    fn paint_graph_without_true_type_outlines_is_text() -> Result<()> {
        let mut font = PAINT_GRAPH_FONT.to_vec();
        let mut tags = font.windows(4);
        let tag = tags.position(|tag| tag == b"glyf").context("no outlines")?;
        // The tables have to stay in the order of their tags.
        font[tag..tag + 4].copy_from_slice(b"gone");
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![Cow::Owned(font)])?;
        let font_id = text_system.font_id(&gpui::font("GpuiTestColorV1"))?;
        let runs = [FontRun { len: 1, font_id }];
        let layout = text_system.layout_line("A", gpui::px(16.), &runs);
        assert!(!layout.runs[0].glyphs[0].is_emoji);
        Ok(())
    }

    #[test]
    fn paint_graph_keeps_its_color_at_soft_edges() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![Cow::Borrowed(PAINT_GRAPH_FONT)])?;
        let font_id = text_system.font_id(&gpui::font("GpuiTestColorV1"))?;
        let params = RenderGlyphParams {
            font_id,
            glyph_id: text_system
                .glyph_for_char(font_id, 'A')
                .context("no glyph for 'A'")?,
            font_size: gpui::px(24.),
            subpixel_variant: Default::default(),
            scale_factor: 1.,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        };
        let bounds = text_system.glyph_raster_bounds(&params)?;
        let (_, pixels) = text_system.rasterize_glyph(&params, bounds)?;

        // The glyph is dark red, and its sides fall between pixels.
        let visible = pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[3] > 64)
            .collect::<Vec<_>>();
        assert!(visible.iter().any(|pixel| pixel[3] < 255));
        for pixel in visible {
            // Pixels are BGRA with straight alpha.
            assert!(
                matches!(pixel, [0, 0, 120..=136, _]),
                "expected dark red, got {pixel:?}"
            );
        }
        Ok(())
    }

    /// Every code point of `Bidi_Class=B`, each of which starts a new bidi
    /// paragraph and so can split one line into mixed-direction paragraphs.
    const SEPARATORS: &[char] = &[
        '\u{000a}', '\u{000d}', '\u{001c}', '\u{001d}', '\u{001e}', '\u{0085}', '\u{2029}',
    ];

    fn text_system() -> Result<CosmicTextSystem> {
        let text_system = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");
        text_system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        Ok(text_system)
    }

    #[test]
    fn font_bounds_match_unscaled_head_corners() -> Result<()> {
        let system = text_system()?;
        system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        for (family, min, max) in [
            ("IBM Plex Sans", point(-260., -245.), point(1241., 1119.)),
            ("Lilex", point(-1715., -372.), point(848., 1119.)),
        ] {
            let id = system.font_id(&gpui::font(family))?;
            assert_eq!(
                system.font_metrics(id).bounding_box,
                Bounds::from_corners(min, max)
            );
        }
        Ok(())
    }

    /// The OS/2 table has cap and x heights since version 2. DejaVu, for example, has version 1.
    #[test]
    fn fonts_without_cap_and_x_heights_use_the_heights_of_their_letters() -> Result<()> {
        let mut font = rename_family(IBM_PLEX, "IBM Plex Sans", "IBM Plex Old1");
        let record = font
            .windows(4)
            .position(|tag| tag == b"OS/2")
            .context("missing OS/2 table")?;
        let offset = u32::from_be_bytes(font[record + 8..record + 12].try_into()?) as usize;
        font[offset..offset + 2].copy_from_slice(&1u16.to_be_bytes());
        let system = text_system()?;
        system.add_fonts(vec![Cow::Owned(font)])?;

        for family in ["IBM Plex Sans", "IBM Plex Old1"] {
            let metrics = system.font_metrics(system.font_id(&gpui::font(family))?);
            assert_eq!(
                (metrics.cap_height, metrics.x_height),
                (698., 516.),
                "{family}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "test-support")]
    #[test]
    fn masked_lines_preserve_visible_ink() -> Result<()> {
        use gpui::{
            AppContext as _, ContentMask, Context, FontStyle, FontWeight, IntoElement, Render,
            Styled as _, TextAlign, TextRun, Window, black, canvas, font, px,
        };

        struct Sample;
        impl Render for Sample {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                canvas(
                    |_, _, _| (),
                    |_, _, window, cx| {
                        let italic = Font {
                            style: FontStyle::Italic,
                            ..font("IBM Plex Sans")
                        };
                        let bold = Font {
                            weight: FontWeight::BOLD,
                            ..font("GpuiTestVariable")
                        };
                        let regular = font("IBM Plex Sans");
                        for (font, text, y, height, x_clip, y_clip) in [
                            (italic, "j", 10., 50., 20.0..60., 10.0..70.),
                            (bold, "l", 80., 50., 68.0..70., 80.0..140.),
                            (regular, "p", 150., 160., 20.0..120., 225.0..295.),
                        ] {
                            let run = TextRun {
                                font,
                                len: 1,
                                color: black(),
                                ..Default::default()
                            };
                            let line =
                                window
                                    .text_system()
                                    .shape_line(text.into(), px(40.), &[run], None);
                            let origin = point(px(60.), px(y));
                            let bounds = Bounds::from_corners(
                                point(px(x_clip.start), px(y_clip.start)),
                                point(px(x_clip.end), px(y_clip.end)),
                            );
                            window.with_content_mask(Some(ContentMask { bounds }), |window| {
                                let glyph = &line.runs[0].glyphs[0];
                                let baseline =
                                    (px(height) - line.ascent - line.descent) / 2. + line.ascent;
                                window
                                    .paint_glyph(
                                        origin + point(px(0.), baseline) + glyph.position,
                                        line.runs[0].font_id,
                                        glyph.id,
                                        line.font_size,
                                        black(),
                                    )
                                    .unwrap();
                                line.paint(origin, px(height), TextAlign::Left, None, window, cx)
                                    .unwrap();
                            });
                        }
                    },
                )
                .size_full()
            }
        }

        let system = text_system()?;
        system.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Italic.ttf"
            )),
            Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestVariable.ttf")),
        ])?;
        let mut cx = gpui::TestAppContext::builder()
            .with_text_system(Arc::new(system))
            .build();
        let window =
            cx.open_headless_window(size(px(200.), px(320.)), |_, cx| cx.new(|_| Sample))?;
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            let mut sprites = window.rendered_scene().monochrome_sprites.clone();
            assert_eq!(sprites.len(), 6);
            sprites.sort_by_key(|sprite| sprite.content_mask.bounds.top());
            for pair in sprites.chunks_exact(2) {
                assert_eq!(pair[0].bounds, pair[1].bounds);
                assert_eq!(pair[0].tile, pair[1].tile);
            }
        })?;
        Ok(())
    }

    #[test]
    fn typographic_bounds_preserve_bearings_and_empty_outlines() -> Result<()> {
        let system = text_system()?;
        let id = system.font_id(&gpui::font("IBM Plex Sans"))?;
        let space = system.glyph_for_char(id, ' ').context("missing space")?;
        assert!(system.advance(id, space)?.width > 0.);
        assert_eq!(system.typographic_bounds(id, space)?, Bounds::default());

        let glyph = system.glyph_for_char(id, 'p').context("missing p")?;
        let bounds = system.typographic_bounds(id, glyph)?;
        assert!(bounds.origin.x > 0.);
        assert!(bounds.origin.y < 0.);
        assert!(bounds.size.width > 0.);
        assert!(bounds.size.width < system.advance(id, glyph)?.width);
        Ok(())
    }

    #[test]
    fn system_rendering_mode_reports_changes() -> Result<()> {
        let text_system = text_system()?;
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let recommended = || text_system.recommended_rendering_mode(font_id, gpui::px(14.));

        assert_eq!(recommended(), TextRenderingMode::Subpixel);
        assert!(!text_system.set_system_rendering_mode(SystemTextRenderingMode::Subpixel));
        assert!(text_system.set_system_rendering_mode(SystemTextRenderingMode::Grayscale));
        assert_eq!(recommended(), TextRenderingMode::Grayscale);
        assert!(!text_system.set_system_rendering_mode(SystemTextRenderingMode::Grayscale));
        assert!(text_system.set_system_rendering_mode(SystemTextRenderingMode::Subpixel));
        assert_eq!(recommended(), TextRenderingMode::Subpixel);
        Ok(())
    }

    #[test]
    fn cached_font_resolution_does_not_wait_for_cold_lookups() -> Result<()> {
        for family in ["IBM Plex Sans", "Missing Font"] {
            let platform_text_system = Arc::new(text_system()?);
            let text_system = gpui::TextSystem::new(platform_text_system.clone());
            let cached = gpui::font(family);
            let expected = platform_text_system.font_id(&gpui::font("IBM Plex Sans"))?;
            assert_eq!(text_system.resolve_font(&cached), expected);
            let (sender, receiver) = mpsc::channel();

            thread::scope(|scope| {
                let backend = platform_text_system.0.read();
                let deadline = Instant::now() + Duration::from_secs(5);
                let cold = scope.spawn(|| text_system.resolve_font(&cached.clone().bold()));
                while platform_text_system.0.try_read().is_some() && Instant::now() < deadline {
                    thread::yield_now();
                }
                let cold_waiting = platform_text_system.0.try_read().is_none();
                let warm = scope.spawn(|| sender.send(text_system.resolve_font(&cached)));
                let result =
                    receiver.recv_timeout(deadline.saturating_duration_since(Instant::now()));
                drop(backend);
                let cold_result = cold.join();
                let warm_result = warm.join();

                assert!(cold_waiting);
                assert_eq!(result.expect("cached lookup blocked"), expected);
                assert_eq!(cold_result.expect("cold lookup panicked"), expected);
                warm_result
                    .expect("warm lookup panicked")
                    .expect("receiver dropped");
            });
        }
        Ok(())
    }

    #[test]
    fn adding_fonts_retries_cached_font_failures() -> Result<()> {
        let platform_text_system = Arc::new(CosmicTextSystem::new_without_system_fonts("Lilex"));
        let text_system = gpui::TextSystem::new(platform_text_system.clone());
        text_system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        let original_fallback = platform_text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let requests = [
            gpui::Font::default(),
            gpui::font("Lilex"),
            gpui::font("Missing Font"),
        ];
        for requested in &requests {
            assert_eq!(text_system.resolve_font(requested), original_fallback);
        }
        assert_eq!(
            text_system.get_font_for_id(original_fallback),
            Some(gpui::font("IBM Plex Sans"))
        );

        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        for (requested, resolved) in requests.iter().zip([".SystemUIFont", "Lilex", "Lilex"]) {
            let installed = platform_text_system.font_id(&gpui::font(resolved))?;
            assert_ne!(installed, original_fallback);
            assert_eq!(text_system.resolve_font(requested), installed);
        }
        Ok(())
    }

    #[test]
    fn exact_family_spelling_wins_over_another_case() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Owned(rename_family(LILEX, "Lilex", "LILEX")),
        ])?;
        let face = |family: &'static str| -> Result<_> {
            let font_id = text_system.font_id(&gpui::font(family))?;
            Ok(text_system.0.read().loaded_fonts[font_id.0].font.id())
        };
        assert_ne!(face("Lilex")?, face("LILEX")?);
        Ok(())
    }

    #[test]
    fn font_properties_describe_the_selected_face() -> Result<()> {
        let text_system = text_system()?;
        let regular = gpui::font("IBM Plex Sans");
        let regular_id = text_system.font_id(&regular)?;
        for (weight, style) in [
            (gpui::FontWeight::MEDIUM, gpui::FontStyle::Normal),
            (gpui::FontWeight::BOLD, gpui::FontStyle::Italic),
            (gpui::FontWeight::NORMAL, gpui::FontStyle::Oblique),
        ] {
            let requested = Font {
                weight,
                style,
                ..regular.clone()
            };
            let font_id = text_system.font_id(&requested)?;
            // Slanted text has a font of its own, drawn with the same face.
            assert_eq!(font_id == regular_id, style == gpui::FontStyle::Normal);
            assert_eq!(
                text_system.font_weight_and_style(font_id)?,
                (gpui::FontWeight::NORMAL, gpui::FontStyle::Normal)
            );
        }
        Ok(())
    }

    /// `data` with the weight class of its `OS/2` table set to `weight`.
    pub(super) fn with_weight(data: &[u8], weight: u16) -> Result<Vec<u8>> {
        with_os2_field(data, 4, weight)
    }

    /// `data` with the width class of its `OS/2` table set to `width`.
    fn with_width(data: &[u8], width: u16) -> Result<Vec<u8>> {
        with_os2_field(data, 6, width)
    }

    /// `data` with the field at `field_offset` of its `OS/2` table set to `value`.
    fn with_os2_field(data: &[u8], field_offset: usize, value: u16) -> Result<Vec<u8>> {
        with_table_field(data, b"OS/2", field_offset, value)
    }

    /// `data` with the field at `field_offset` of its table `tag` set to `value`.
    fn with_table_field(
        data: &[u8],
        tag: &[u8; 4],
        field_offset: usize,
        value: u16,
    ) -> Result<Vec<u8>> {
        let record = data
            .windows(4)
            .position(|bytes| bytes == tag)
            .context("missing table")?;
        let offset = data
            .get(record + 8..record + 12)
            .context("truncated font")?;
        let field = u32::from_be_bytes(offset.try_into()?) as usize + field_offset;
        let mut data = data.to_vec();
        data.get_mut(field..field + 2)
            .context("truncated table")?
            .copy_from_slice(&value.to_be_bytes());
        Ok(data)
    }

    #[test]
    fn missing_weights_are_matched_in_css_order() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        text_system.add_fonts(vec![
            Cow::Owned(with_weight(LILEX, 300)?),
            Cow::Owned(with_weight(LILEX, 500)?),
            Cow::Owned(with_weight(LILEX, 700)?),
        ])?;
        for (requested, expected) in [
            (100., 300.),
            (400., 500.),
            (500., 500.),
            (600., 700.),
            (900., 700.),
        ] {
            let font_id = text_system.font_id(&Font {
                weight: gpui::FontWeight(requested),
                ..gpui::font("Lilex")
            })?;
            let (weight, _) = text_system.font_weight_and_style(font_id)?;
            assert_eq!(weight, gpui::FontWeight(expected), "requested {requested}");
        }
        Ok(())
    }

    #[test]
    fn a_face_of_normal_width_is_preferred() -> Result<()> {
        for (widths, expected) in [
            (&[Stretch::Condensed, Stretch::Normal][..], Stretch::Normal),
            (&[Stretch::Expanded, Stretch::Normal], Stretch::Normal),
            (
                &[Stretch::SemiExpanded, Stretch::Condensed],
                Stretch::Condensed,
            ),
        ] {
            let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
            for width in widths {
                let font = with_width(LILEX, width.to_number())?;
                text_system.add_fonts(vec![Cow::Owned(font)])?;
            }
            let font_id = text_system.font_id(&gpui::font("Lilex"))?;
            let state = text_system.0.read();
            let face_id = state.loaded_font(font_id).font.id();
            let face = state.font_system.db().face(face_id).context("no face")?;
            assert_eq!(face.stretch, expected, "{widths:?}");
        }
        Ok(())
    }

    fn layout_text(text_system: &CosmicTextSystem, text: &str) -> Result<LineLayout> {
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let runs = [FontRun {
            len: text.len(),
            font_id,
        }];
        Ok(text_system.layout_line(text, gpui::px(14.0), &runs))
    }

    #[test]
    fn missing_glyph_sink_can_read_font_state() -> Result<()> {
        struct Sink(
            std::sync::Weak<CosmicTextSystem>,
            mpsc::Sender<MissingGlyph>,
        );

        impl MissingGlyphSink for Sink {
            fn report(&self, glyphs: Vec<MissingGlyph>) {
                assert!(self.0.upgrade().unwrap().0.try_read().is_some());
                for glyph in glyphs {
                    self.1.send(glyph).unwrap();
                }
            }
        }

        let system = Arc::new(text_system()?);
        let (sender, receiver) = mpsc::channel();
        system.set_missing_glyph_sink(Some(Arc::new(Sink(Arc::downgrade(&system), sender))));
        layout_text(&system, "\u{05d0}")?;
        assert_eq!(receiver.try_recv()?.grapheme(), "\u{05d0}");
        Ok(())
    }

    #[test]
    fn rtl_span_marking_preserves_fonts_across_direction_changes() {
        let text = "a א-ב c א-ב d";
        let first = fid(7);
        let second = fid(9);
        let font_boundary = "a א-".len();
        let mut attrs_list = AttrsList::new(&Attrs::new());
        attrs_list.add_span(
            0..font_boundary,
            &Attrs::new().metadata(span_metadata(first, false)),
        );
        attrs_list.add_span(
            font_boundary..text.len(),
            &Attrs::new().metadata(span_metadata(second, false)),
        );

        assert!(!mark_right_to_left_spans(text, text.len(), &mut attrs_list));

        let mut start = 0;
        for (fragment, font_id, right_to_left) in [
            ("a ", first, false),
            ("א-", first, true),
            ("ב", second, true),
            (" c ", second, false),
            ("א-ב", second, true),
            (" d", second, false),
        ] {
            let end = start + fragment.len();
            assert_eq!(&text[start..end], fragment);
            for byte in start..end {
                assert_eq!(
                    attrs_list.get_span(byte).metadata,
                    span_metadata(font_id, right_to_left),
                    "Байт {byte} во фрагменте {fragment:?}",
                );
            }
            start = end;
        }
        assert_eq!(start, text.len());
    }

    #[test]
    fn italic_text_is_slanted_when_the_family_has_no_italic_face() -> Result<()> {
        let system = text_system()?;
        system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        let text = "Hill";
        let line = |font: &Font| -> Result<_> {
            let font_id = system.font_id(font)?;
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            let layout = system.layout_line(text, gpui::px(32.), &runs);
            assert_eq!(layout.runs.len(), 1);
            assert_eq!(layout.runs[0].font_id, font_id);
            let glyph = layout.runs[0].glyphs.iter().next().context("no glyph")?.id;
            let bounds = system.typographic_bounds(font_id, glyph)?;
            let raster = system.glyph_raster_bounds(&RenderGlyphParams {
                font_id,
                glyph_id: glyph,
                font_size: gpui::px(32.),
                subpixel_variant: point(0, 0),
                scale_factor: 1.,
                is_emoji: false,
                subpixel_rendering: false,
                dilation: 0,
            })?;
            Ok((font_id, layout.width, bounds, raster))
        };
        // The upright text keeps its face, whichever is used first.
        let slanted = line(&gpui::font("Lilex").italic())?;
        let upright = line(&gpui::font("Lilex"))?;
        assert_ne!(slanted.0, upright.0);
        assert_eq!(slanted.1, upright.1);
        assert_eq!(slanted.2.size.height, upright.2.size.height);
        let shift = slanted.2.size.width - upright.2.size.width;
        assert!((shift - upright.2.size.height * 0.25).abs() < 1., "{shift}");
        assert_eq!(slanted.3.size.height, upright.3.size.height);
        assert!(slanted.3.size.width.0 >= upright.3.size.width.0 + 5);

        // A family with an italic face uses it.
        system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Italic.ttf"
        ))])?;
        let italic = system.font_id(&gpui::font("IBM Plex Sans").italic())?;
        assert!(!system.0.read().loaded_font(italic).slanted);
        Ok(())
    }

    #[test]
    fn adjacent_spans_that_use_the_same_fallback_share_one_run() -> Result<()> {
        let system = text_system()?;
        system.add_fonts(vec![Cow::Borrowed(LILEX), Cow::Borrowed(NOTO_HEBREW)])?;
        let runs = [
            FontRun {
                len: "א".len(),
                font_id: system.font_id(&gpui::font("IBM Plex Sans"))?,
            },
            FontRun {
                len: "ב".len(),
                font_id: system.font_id(&gpui::font("Lilex"))?,
            },
        ];
        let layout = system.layout_line("אב", gpui::px(16.), &runs);
        assert_eq!(layout.runs.len(), 1);
        assert_eq!(
            run_family_at(&system, &layout, 0).as_deref(),
            Some("Noto Sans Hebrew")
        );
        assert!(
            layout.runs[0]
                .glyphs
                .iter()
                .map(|glyph| glyph.index)
                .eq(["א".len(), 0])
        );
        Ok(())
    }

    #[test]
    fn rtl_layout_preserves_glyph_order_within_a_cluster() -> Result<()> {
        let text_system = text_system()?;
        text_system.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../gpui_visual_tests/fonts/noto/NotoSansArabic-Regular.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../gpui_visual_tests/fonts/noto/NotoSansHebrew-Regular.ttf"
            )),
        ])?;
        let font_id = text_system.font_id(&Font {
            fallbacks: Some(FontFallbacks::from_fonts(vec![
                "Noto Sans Arabic".into(),
                "Noto Sans Hebrew".into(),
            ])),
            ..gpui::font("IBM Plex Sans")
        })?;
        // Exercise both a single shaping run and a switch to Hebrew mid-word.
        for text in ["الأسطر", "الأسطرא"] {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            let layout = text_system.layout_line(text, gpui::px(16.), &runs);
            let (last_index, _) = text.char_indices().next_back().unwrap();
            assert_eq!(layout.runs[0].glyphs[0].index, last_index);
            // Noto Sans Arabic shapes أ as a base followed by a raised hamza.
            // Sorting by x or reversing all glyphs would put the mark first.
            let alef = text.find('أ').unwrap();
            let cluster = layout
                .runs
                .iter()
                .flat_map(|run| &run.glyphs)
                .filter(|glyph| glyph.index == alef)
                .collect::<Vec<_>>();
            assert_eq!(cluster.len(), 2);
            assert!(cluster[0].position.y > cluster[1].position.y, "{cluster:?}");
        }
        Ok(())
    }

    #[test]
    fn marked_letters_start_at_their_own_left_edge() -> Result<()> {
        let (text_system, font_id) = hebrew_text_system()?;
        let layout_line = |text: &str| {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            text_system.layout_line(text, gpui::px(16.), &runs)
        };
        // A mark must not move the edge of its letter when the letter reads against the line.
        let marked = [
            layout_line("a \u{5d1}\u{5b8}\u{5d1}").x_for_index(2),
            layout_line("\u{5d0} x\u{301} \u{5d0}").x_for_index(3),
        ];
        let plain = [
            layout_line("a \u{5d1}\u{5d1}").x_for_index(2),
            layout_line("\u{5d0} x \u{5d0}").x_for_index(3),
        ];
        assert_eq!(marked, plain);
        Ok(())
    }

    #[test]
    fn clusters_in_right_to_left_lines_start_at_their_leftmost_letter() -> Result<()> {
        let text_system = text_system()?;
        text_system.add_fonts(vec![
            Cow::Borrowed(NOTO_HEBREW),
            Cow::Borrowed(include_bytes!(
                "../../gpui_visual_tests/fonts/noto/NotoSansDevanagari-Regular.ttf"
            )),
        ])?;
        let font_id = text_system.font_id(&Font {
            fallbacks: Some(FontFallbacks::from_fonts(vec![
                "Noto Sans Hebrew".into(),
                "Noto Sans Devanagari".into(),
            ])),
            ..gpui::font("IBM Plex Sans")
        })?;
        // The vowel sign is drawn before its consonant, and no font here joins the emoji.
        for (text, cluster) in [
            ("\u{5d0} नि \u{5d1}", "नि"),
            (
                "\u{5d0} \u{1f469}\u{200d}\u{1f469} \u{5d1}",
                "\u{1f469}\u{200d}\u{1f469}",
            ),
        ] {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            let layout = text_system.layout_line(text, gpui::px(16.), &runs);
            let start = text.find(cluster).unwrap();
            let glyphs = layout
                .runs
                .iter()
                .flat_map(|run| &run.glyphs)
                .filter(|glyph| glyph.index == start)
                .collect::<Vec<_>>();
            assert!(glyphs.len() > 1, "{text:?}: {glyphs:?}");
            let left = glyphs.iter().map(|glyph| glyph.position.x);
            let left = left.reduce(Pixels::min).unwrap();
            assert_eq!(layout.x_for_index(start), left, "{text:?}: {glyphs:?}");

            let selected = layout.selection_bounds_for_range(0..text.len(), gpui::px(20.));
            let selected_width: Pixels = selected.iter().map(|bounds| bounds.size.width).sum();
            assert!(
                (selected_width - layout.width).abs() < gpui::px(0.01),
                "{text:?}: {selected_width} of {} is selected",
                layout.width
            );
        }
        Ok(())
    }

    fn hebrew_text_system() -> Result<(CosmicTextSystem, FontId)> {
        let text_system = text_system()?;
        text_system.add_fonts(vec![Cow::Borrowed(NOTO_HEBREW)])?;
        let font_id = text_system.font_id(&Font {
            fallbacks: Some(FontFallbacks::from_fonts(vec!["Noto Sans Hebrew".into()])),
            ..gpui::font("IBM Plex Sans")
        })?;
        Ok((text_system, font_id))
    }

    #[test]
    fn shaped_words_are_reused_only_in_the_same_direction() -> Result<()> {
        let (warm, font_id) = hebrew_text_system()?;
        let layout_line = |text_system: &CosmicTextSystem, text: &str| {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            text_system.layout_line(text, gpui::px(16.), &runs)
        };
        for text in [
            "(a) (b) [a] <a>",
            "(\u{05d0}) (\u{05d1}) [\u{05d0}] <\u{05d0}>",
            "a (b) \u{05d0} (\u{05d1}) ( a (\u{05d0} b) (",
            "\u{05d0} (\u{05d1}) a (b) ) 12 (",
            "\u{202e}(a) b\u{202c} (a) b",
            "\u{05d0} \u{2067}\u{2067}",
            "\u{2060}\u{2060}",
            "a \u{05d0}\u{200b}\u{2060}\u{2060}",
            "a\u{2067}\u{05d0} \u{2067}\u{2067}",
            "a \u{202d}\u{05d0}\u{05d1}\u{202c} b",
            "\u{0661} (\u{0662}) \u{0661}(\u{0662} (",
            "(a) (b) [a] <a>",
        ] {
            let (cold, _) = hebrew_text_system()?;
            let expected = format!("{:?}", layout_line(&cold, text));
            for _ in 0..2 {
                let layout = layout_line(&warm, text);
                assert_eq!(format!("{layout:?}"), expected, "{text:?}");
            }
        }

        // Only the first character has a font run.
        for text in ["a (", "\u{05d0} ("] {
            let runs = [FontRun {
                len: text.chars().next().unwrap().len_utf8(),
                font_id,
            }];
            let (cold, _) = hebrew_text_system()?;
            let expected = cold.layout_line(text, gpui::px(16.), &runs);
            let layout = warm.layout_line(text, gpui::px(16.), &runs);
            assert_eq!(format!("{layout:?}"), format!("{expected:?}"), "{text:?}");
        }

        // A word that starts in a font run is not split where the run ends.
        warm.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../../assets/fonts/ibm-plex-sans/IBMPlexSans-SemiBold.ttf"
        ))])?;
        for text in ["\u{05d0} ((", "\u{05d0} ( )"] {
            let runs = [FontRun {
                len: "\u{05d0} (".len(),
                font_id: warm.font_id(&gpui::font("IBM Plex Sans").bold())?,
            }];
            let layout = warm.layout_line(text, gpui::px(16.), &runs);
            let mut bracket_fonts = layout.runs.iter().flat_map(|run| {
                let brackets = run
                    .glyphs
                    .iter()
                    .filter(|glyph| text[glyph.index..].starts_with(['(', ')']));
                brackets.map(|_| run.font_id)
            });
            assert!(bracket_fonts.all_equal(), "{text:?}");
        }

        let bracket = |text: &str| {
            let layout = layout_line(&warm, text);
            let index = text.find('(').unwrap();
            let mut glyphs = layout.runs.iter().flat_map(|run| &run.glyphs);
            glyphs.find(|glyph| glyph.index == index).unwrap().id
        };
        assert_ne!(bracket("a ( b"), bracket("\u{05d0} ( \u{05d1}"));
        Ok(())
    }

    #[test]
    fn shaped_words_are_trimmed_and_follow_font_changes() -> Result<()> {
        let text_system = text_system()?;
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let is_cached = |word: &str| {
            let mut state = text_system.0.write();
            let properties = state.font_match_properties(font_id).unwrap();
            let attrs = properties.attributes(font_id, &properties.primary_family_name);
            let key = cosmic_text::ShapeRunKey {
                text: word.to_string(),
                default_attrs: cosmic_text::AttrsOwned::new(&Attrs::new()),
                attrs_spans: vec![(0..word.len(), cosmic_text::AttrsOwned::new(&attrs))],
            };
            state.font_system.shape_run_cache.get(&key).is_some()
        };
        // A tab keeps these lines out of the cache of simple ones.
        layout_text(&text_system, "first\t")?;
        assert!(is_cached("first"));
        for line in 0..4_000 {
            layout_text(&text_system, &format!("line {line} of the text\t"))?;
        }
        assert!(is_cached("text"));
        assert!(!is_cached("first"));
        layout_text(&text_system, &"word\t".repeat(SHAPED_TEXT_BEFORE_TRIM))?;
        assert!(!is_cached("word"));

        let has_missing_glyph = || -> Result<bool> {
            let layout = layout_text(&text_system, "\u{05d0}\u{05d1}")?;
            let mut glyphs = layout.runs.iter().flat_map(|run| &run.glyphs);
            Ok(glyphs.any(|glyph| glyph.id == GlyphId(0)))
        };
        assert!(has_missing_glyph()?);
        text_system.add_fonts(vec![Cow::Borrowed(NOTO_HEBREW)])?;
        assert!(!has_missing_glyph()?);
        Ok(())
    }

    #[test]
    fn rtl_layout_keeps_a_leading_number() -> Result<()> {
        let text_system = text_system()?;
        text_system.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../gpui_visual_tests/fonts/noto/NotoSansArabic-Regular.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../gpui_visual_tests/fonts/noto/NotoSansHebrew-Regular.ttf"
            )),
        ])?;
        let font_id = text_system.font_id(&Font {
            fallbacks: Some(FontFallbacks::from_fonts(vec![
                "Noto Sans Arabic".into(),
                "Noto Sans Hebrew".into(),
            ])),
            ..gpui::font("IBM Plex Sans")
        })?;
        let layout = |text: &str| {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            text_system.layout_line(text, gpui::px(16.), &runs)
        };
        for text in [
            "12 עברי",
            "12,345.67 עברי",
            "$50 עברי",
            "12:30 עברי",
            "03-1234567 עברי",
            "050 123 עברי",
            "1. עברי",
            "50% مرحبا",
            "22/12/2026 مرحبا",
            "עברי 12",
            "abc 12 עברי",
        ] {
            let mut indices = layout(text)
                .runs
                .iter()
                .flat_map(|run| &run.glyphs)
                .map(|glyph| glyph.index)
                .collect::<Vec<_>>();
            indices.sort_unstable();
            indices.dedup();
            let characters = text.char_indices().map(|(index, _)| index);
            assert_eq!(indices, characters.collect::<Vec<_>>(), "{text:?}");
        }
        let (whole, number, word) = (layout("12 עברי"), layout("12"), layout(" עברי"));
        let difference = whole.width - number.width - word.width;
        assert!(f32::from(difference).abs() < 0.01, "{difference:?}");
        Ok(())
    }

    #[test]
    fn adding_fonts_does_not_reload_loaded_fonts() -> Result<()> {
        let platform_text_system = Arc::new(text_system()?);
        let text_system = Arc::new(gpui::TextSystem::new(platform_text_system.clone()));
        let window_text_system = gpui::WindowTextSystem::new(text_system.clone());
        let text: SharedString = "cached text".into();
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("IBM Plex Sans"),
            ..Default::default()
        }];

        window_text_system.shape_line(text.clone(), gpui::px(14.0), &runs, None);
        let loaded_font_count = platform_text_system.0.read().loaded_fonts.len();

        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        window_text_system.shape_line(text, gpui::px(14.0), &runs, None);

        assert_eq!(
            platform_text_system.0.read().loaded_fonts.len(),
            loaded_font_count
        );
        Ok(())
    }

    /// Lines with no separator take the fast path and must be shaped exactly as
    /// they were before paragraph splitting existed.
    #[test]
    fn layout_line_without_separators_takes_fast_path() -> Result<()> {
        let text_system = text_system()?;

        for text in [
            "hello world",
            "\u{05d0}\u{05d1}\u{05d2}",
            "mixed \u{05d0}\u{05d1}",
        ] {
            assert!(!contains_paragraph_separator(text), "{text:?}");
            let layout = layout_text(&text_system, text)?;
            assert_eq!(layout.len, text.len(), "{text:?}");
            assert!(layout.width > Pixels::ZERO, "{text:?}");
        }

        Ok(())
    }

    #[test]
    fn empty_font_runs_leave_nonempty_line_metrics_unchanged() -> Result<()> {
        let system = CosmicTextSystem::new_without_system_fonts("Lilex");
        system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
        ])?;
        let letter = FontRun {
            len: 1,
            font_id: system.font_id(&gpui::font("GpuiTestColor"))?,
        };
        let empty = FontRun {
            len: 0,
            font_id: system.font_id(&gpui::font("Lilex"))?,
        };
        let metrics = |runs: &[FontRun]| {
            let layout = system.layout_line("A", gpui::px(20.), runs);
            (layout.ascent, layout.descent)
        };
        assert_eq!(metrics(&[empty, letter]), metrics(&[letter]));
        Ok(())
    }

    #[test]
    fn paragraph_separator_detection() {
        for separator in SEPARATORS {
            assert!(is_paragraph_separator(*separator), "{separator:?}");
            assert!(contains_paragraph_separator(&format!("a{separator}b")));
        }

        for character in '\0'..=char::MAX {
            assert_eq!(
                is_paragraph_separator(character),
                unicode_bidi::bidi_class(character) == unicode_bidi::BidiClass::B,
                "{character:?}"
            );
        }

        for text in [
            "",
            "plain ascii",
            "\u{05d0}",
            "tab\there",
            "emoji \u{1f600}",
        ] {
            assert!(!contains_paragraph_separator(text), "{text:?}");
        }
    }

    #[test]
    fn segments_share_font_runs_and_skip_empty_runs() {
        let runs = [
            FontRun {
                len: 3,
                font_id: fid(1),
            },
            FontRun {
                len: 0,
                font_id: fid(3),
            },
            FontRun {
                len: 4,
                font_id: fid(2),
            },
        ];

        let mut runs = runs.into_iter().peekable();
        assert_eq!(
            take_font_runs(&mut runs, 2).as_slice(),
            &[FontRun {
                len: 2,
                font_id: fid(1)
            }]
        );
        assert!(take_font_runs(&mut runs, 0).is_empty());
        assert_eq!(
            take_font_runs(&mut runs, 3).as_slice(),
            &[
                FontRun {
                    len: 1,
                    font_id: fid(1)
                },
                FontRun {
                    len: 2,
                    font_id: fid(2)
                },
            ]
        );
        assert_eq!(
            take_font_runs(&mut runs, 3).as_slice(),
            &[FontRun {
                len: 2,
                font_id: fid(2)
            }]
        );
        assert!(take_font_runs(&mut runs, 1).is_empty());
    }

    #[test]
    fn an_empty_line_can_be_the_first_one_laid_out() {
        let system = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");

        let layout = system.layout_line("", gpui::px(14.), &[]);

        assert_eq!((layout.len, layout.width), (0, Pixels::ZERO));
        assert!(layout.runs.is_empty());
    }

    #[test]
    fn primary_wins_over_current_fallback_when_primary_covers() {
        let primary = fid(0);
        let fb = chain(&[1, 2]);
        let covers = |id: FontId, _: char| id == fid(0) || id == fid(1);
        assert_eq!(
            pick_covering_slot(
                'a',
                Some(0),
                fb.len(),
                &mut |ch| covers(primary, ch),
                &mut |ix, ch| covers(fb[ix].0, ch),
            ),
            None
        );
    }

    #[test]
    fn primary_preferred_over_fallback_when_both_cover() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |_: FontId, _: char| true;
        assert_eq!(
            pick_covering_slot(
                'a',
                None,
                fb.len(),
                &mut |ch| covers(primary, ch),
                &mut |ix, ch| covers(fb[ix].0, ch),
            ),
            None
        );
    }

    #[test]
    fn falls_through_chain_in_order() {
        let primary = fid(0);
        let fb = chain(&[1, 2, 3]);
        // only fallback 2 at index 1 covers.
        let covers = |id: FontId, _: char| id == fid(2);
        assert_eq!(
            pick_covering_slot(
                '字',
                None,
                fb.len(),
                &mut |ch| covers(primary, ch),
                &mut |ix, ch| covers(fb[ix].0, ch),
            ),
            Some(1)
        );
    }

    #[test]
    fn no_coverage_returns_primary() {
        let primary = fid(0);
        let fb = chain(&[1, 2]);
        let covers = |_: FontId, _: char| false;
        // nothing covers. return `None` so the `cosmic-text` built in script
        // fallback can take over during shaping.
        assert_eq!(
            pick_covering_slot(
                '\u{1F600}',
                Some(1),
                fb.len(),
                &mut |ch| covers(primary, ch),
                &mut |ix, ch| covers(fb[ix].0, ch),
            ),
            None
        );
    }

    #[test]
    fn empty_chain_always_returns_primary() {
        let primary = fid(0);
        let fb: SmallVec<[(FontId, SharedString); 4]> = SmallVec::new();
        let covers = |_: FontId, _: char| false;
        assert_eq!(
            pick_covering_slot(
                'a',
                None,
                fb.len(),
                &mut |ch| covers(primary, ch),
                &mut |ix, ch| covers(fb[ix].0, ch),
            ),
            None
        );
    }

    #[test]
    fn slot_font_id_resolution() {
        let primary = fid(7);
        let fb = chain(&[10, 20]);
        assert_eq!(slot_font_id(None, primary, &fb), fid(7));
        assert_eq!(slot_font_id(Some(0), primary, &fb), fid(10));
        assert_eq!(slot_font_id(Some(1), primary, &fb), fid(20));
    }

    #[test]
    fn run_spans_with_no_chain_emit_one_primary_span() {
        let primary = fid(0);
        let fb: SmallVec<[(FontId, SharedString); 4]> = SmallVec::new();
        let covers = |_: FontId, _: char| false;
        let text = "hello";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), None, primary)]);
    }

    #[test]
    fn run_spans_ascii_caches_primary_coverage_and_handles_crlf() {
        use std::cell::Cell;
        let primary = fid(0);
        let fb = chain(&[1]);
        let calls = Cell::new(0usize);
        let text = "aaa\r\nbbb!!!";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &|font, ch| {
            if font == primary {
                calls.set(calls.get() + 1);
                ch != '!'
            } else {
                true
            }
        });
        // Distinct ASCII heads: 'a', '\r', 'b', '!' -> cached in u128; '!' misses primary and calls fallback lookup once per '!'.
        assert_eq!(calls.get(), 4);
        assert_eq!(
            spans.as_slice(),
            &[span(0, 8, None, primary), span(8, 11, Some(0), fid(1))]
        );
    }

    #[test]
    fn run_spans_use_byte_offsets_for_multibyte_chars() {
        let primary = fid(0);
        let fb = chain(&[1]);
        // primary covers ascii. fallback covers cjk.
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                !ch.is_ascii()
            }
        };
        let text = "a字b";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        // '字' is 3 bytes so split is at 1 then 4.
        assert_eq!(
            spans.as_slice(),
            &[
                span(0, 1, None, primary),
                span(1, 4, Some(0), fid(1)),
                span(4, 5, None, primary),
            ]
        );
    }

    #[test]
    fn run_spans_respect_run_offset() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                !ch.is_ascii()
            }
        };
        // outer text has a prefix that is not part of this run.
        let text = "xx字y";
        let run_offset = 2;
        let run_len = text.len() - run_offset;
        let spans = compute_run_spans(text, run_offset, run_len, primary, &fb, &covers);
        assert_eq!(
            spans.as_slice(),
            &[span(2, 5, Some(0), fid(1)), span(5, 6, None, primary)]
        );
    }

    #[test]
    fn run_spans_keep_combining_marks_with_base_in_fallback() {
        let primary = fid(0);
        let fb = chain(&[1]);
        // primary covers ascii only. fallback covers the base char.
        // combining mark must stay in the fallback span even when fallback
        // does not advertise coverage of it.
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                ch == '\u{0905}'
            }
        };
        // \u{0905} devanagari short a + \u{0902} candrabindu mark.
        let text = "\u{0905}\u{0902}";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn a_letter_and_its_marks_use_a_fallback_that_covers_both() {
        let primary = fid(0);
        let fb = chain(&[1, 2]);
        let covers = |id: FontId, ch: char| match id.0 {
            0 => matches!(ch, 'a' | 'é' | 'e' | '\u{0628}'),
            1 => matches!(ch, 'a' | 'e' | '\u{0628}'),
            _ => true,
        };
        let spans = |text| compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        let letter = "a".len();
        let marked = "a\u{0301}".len();
        assert_eq!(
            spans("aa\u{0301}a").as_slice(),
            &[
                span(0, letter, None, primary),
                span(letter, letter + marked, Some(1), fid(2)),
                span(letter + marked, letter + marked + letter, None, primary),
            ]
        );
        for text in ["e\u{0301}", "a\u{fe0f}", "\u{0628}\u{064e}\u{0628}"] {
            assert_eq!(
                spans(text).as_slice(),
                &[span(0, text.len(), None, primary)],
                "{text:?}"
            );
        }
    }

    #[test]
    fn marks_the_font_lacks_are_drawn_in_the_fallback_font() -> Result<()> {
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        let system = text_system()?;
        system.add_fonts(vec![Cow::Borrowed(LILEX), Cow::Borrowed(COLOR_FONT)])?;
        for family in ["Lilex", "IBM Plex Sans"] {
            let font_id = system.font_id(&gpui::Font {
                fallbacks: Some(FontFallbacks::from_fonts(vec![family.into()])),
                ..gpui::font("GpuiTestColor")
            })?;
            let text = "A\u{301}";
            let run = FontRun {
                font_id,
                len: text.len(),
            };
            let layout = system.layout_line(text, gpui::px(16.), &[run]);
            assert_eq!(run_family_at(&system, &layout, 0).as_deref(), Some(family));
        }
        Ok(())
    }

    #[test]
    fn run_spans_keep_zwj_inside_emoji_cluster() {
        let primary = fid(0);
        let fb = chain(&[1]);
        // only fallback covers the emoji codepoints. zwj must not split.
        let covers = |id: FontId, ch: char| id == fid(1) && ch != '\u{200D}';
        // family zwj sequence woman zwj girl.
        let text = "\u{1F469}\u{200D}\u{1F467}";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_collapse_adjacent_same_slot() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                !ch.is_ascii()
            }
        };
        let text = "字字字";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_empty_run_returns_no_spans() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |_: FontId, _: char| true;
        let spans = compute_run_spans("anything", 3, 0, primary, &fb, &covers);
        assert!(spans.is_empty());
    }

    #[test]
    fn weights_of_reads_face_data_without_populating_font_cache() {
        const VARIABLE_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestVariable.ttf");
        const STATIC_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Bold.ttf");

        let text_system = CosmicTextSystem::new_without_system_fonts("Lilex");
        let variable_data: Arc<dyn AsRef<[u8]> + Sync + Send> = Arc::new(VARIABLE_FONT);
        let static_data: Arc<dyn AsRef<[u8]> + Sync + Send> = Arc::new(STATIC_FONT);

        let (variable_id, static_id) =
            {
                let mut state = text_system.0.write();
                let variable_ids = state.font_system.db_mut().load_font_source(
                    cosmic_text::fontdb::Source::Binary(Arc::clone(&variable_data)),
                );
                let static_ids = state.font_system.db_mut().load_font_source(
                    cosmic_text::fontdb::Source::Binary(Arc::clone(&static_data)),
                );
                (variable_ids[0], static_ids[0])
            };

        let variable_refs_before = Arc::strong_count(&variable_data);
        let static_refs_before = Arc::strong_count(&static_data);

        let state = text_system.0.read();
        let variable_weights = state.weights_of(variable_id);
        let static_weights = state.weights_of(static_id);
        assert!(
            variable_weights.iter().all(|(_, axis)| axis.is_some()),
            "expected variable font weight axis, got {variable_weights:?}"
        );
        assert!(!variable_weights.is_empty());
        assert_eq!(
            static_weights.as_slice(),
            &[(cosmic_text::Weight::BOLD, None)]
        );
        assert_eq!(Arc::strong_count(&variable_data), variable_refs_before);
        assert_eq!(Arc::strong_count(&static_data), static_refs_before);
    }

    #[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
    #[test]
    fn resolves_the_configured_ui_family_only_when_requested() -> Result<()> {
        let system = CosmicTextSystem::new("sans-serif");
        assert!(system.0.read().font_system.db().is_empty());
        system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        system.font_id(&gpui::font("IBM Plex Sans"))?;
        let resolved = || {
            matches!(
                &system.0.read().system_font_fallback,
                SystemFontFamily::Fontconfig { name, .. } if name.get().is_some()
            )
        };
        assert!(!resolved());
        system.font_id(&Font::default())?;
        assert!(resolved());
        Ok(())
    }

    #[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
    #[test]
    fn fontconfig_is_asked_for_the_ui_family_before_it_is_needed() {
        let system = CosmicTextSystem::new("sans-serif");
        let start = std::time::Instant::now();
        loop {
            match &system.0.read().system_font_fallback {
                SystemFontFamily::Fontconfig { preferred, name } => {
                    assert!(name.get().is_none());
                    if let Some(preferred) = preferred.get() {
                        assert_eq!(*preferred, fontconfig::sans_serif_family());
                        return;
                    }
                }
                SystemFontFamily::Named(name) => panic!("{name} doesn't come from Fontconfig"),
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(30));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[cfg(all(feature = "fontconfig", target_os = "linux", not(target_env = "ohos")))]
    #[test]
    fn the_answer_fontconfig_gave_early_is_the_ui_family() {
        let mut db = cosmic_text::fontdb::Database::new();
        db.load_font_data(include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf").to_vec());
        let family = SystemFontFamily::Fontconfig {
            preferred: Arc::new(std::sync::OnceLock::from(Some("Lilex".to_owned()))),
            name: Default::default(),
        };
        assert_eq!(family.name(&db), "Lilex");
    }

    #[test]
    fn system_fonts_are_promoted_only_when_used() -> Result<()> {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db
            .load_font_file(manifest_dir.join("../../assets/fonts/lilex/Lilex-Regular.ttf"))?;
        system_db.load_font_file(
            manifest_dir.join("../gpui_visual_tests/fonts/noto/NotoSansHebrew-Regular.ttf"),
        )?;
        system_db.load_font_file(
            manifest_dir.join("../gpui_visual_tests/fonts/noto/NotoSansArabic-Regular.ttf"),
        )?;

        let text_system =
            CosmicTextSystem::from_locale_and_system_db("en-US".to_string(), system_db, "Lilex");
        text_system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;

        assert_eq!(
            text_system.all_font_names(),
            [
                "IBM Plex Sans",
                "Lilex",
                "Noto Sans Arabic",
                "Noto Sans Hebrew"
            ]
        );
        assert_eq!(
            text_system.generic_font_family(GenericFontFamily::Monospace),
            Some("Lilex".into())
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 1);

        let primary = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        assert_eq!(text_system.0.read().font_system.db().len(), 1);

        let ascii = text_system.layout_line(
            "hello world",
            gpui::px(14.0),
            &[FontRun {
                len: "hello world".len(),
                font_id: primary,
            }],
        );
        assert!(
            ascii
                .runs
                .iter()
                .flat_map(|r| &r.glyphs)
                .all(|g| g.id != GlyphId(0))
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 1);

        let missing_cjk = "hello \u{4e00}\u{4e01}";
        let _ = text_system.layout_line(
            missing_cjk,
            gpui::px(14.0),
            &[FontRun {
                len: missing_cjk.len(),
                font_id: primary,
            }],
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 1);

        let hebrew = "\u{05d0}\u{05d1}";
        let shaped_hebrew = text_system.layout_line(
            hebrew,
            gpui::px(14.0),
            &[FontRun {
                len: hebrew.len(),
                font_id: primary,
            }],
        );
        assert!(
            shaped_hebrew
                .runs
                .iter()
                .flat_map(|r| &r.glyphs)
                .all(|g| g.id != GlyphId(0))
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 2);

        let lilex = text_system.font_id(&gpui::font("Lilex"))?;
        assert_ne!(lilex, primary);
        assert_eq!(text_system.0.read().font_system.db().len(), 3);

        let arabic_fb = text_system
            .fallback_font(primary, '\u{0645}', &[])
            .context("expected Arabic system fallback")?;
        assert!(text_system.glyph_for_char(arabic_fb, '\u{0645}').is_some());
        assert_eq!(text_system.0.read().font_system.db().len(), 4);
        assert!(
            text_system
                .0
                .read()
                .system_db
                .faces()
                .all(|face| matches!(face.source, cosmic_text::fontdb::Source::File(_)))
        );
        Ok(())
    }

    #[test]
    fn lazy_system_fonts_match_eager_fallback_layout() -> Result<()> {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let files = [
            manifest_dir.join("../../assets/fonts/lilex/Lilex-Regular.ttf"),
            manifest_dir.join("../../assets/fonts/lilex/Lilex-Bold.ttf"),
            manifest_dir.join("../gpui_visual_tests/fonts/noto/NotoSansHebrew-Regular.ttf"),
            manifest_dir.join("../gpui_visual_tests/fonts/noto/NotoSansArabic-Regular.ttf"),
        ];

        let mut lazy_db = cosmic_text::fontdb::Database::new();
        for path in &files {
            lazy_db.load_font_file(path)?;
        }
        let lazy =
            CosmicTextSystem::from_locale_and_system_db("en-US".to_string(), lazy_db, "Lilex");
        lazy.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;

        let eager = CosmicTextSystem::new_without_system_fonts("Lilex");
        {
            let mut state = eager.0.write();
            for path in &files {
                state.font_system.db_mut().load_font_file(path)?;
            }
        }
        eager.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;

        let lazy_primary = lazy.font_id(&gpui::font("IBM Plex Sans"))?;
        let eager_primary = eager.font_id(&gpui::font("IBM Plex Sans"))?;
        for text in [
            "hello world",
            "hello \u{4e00}\u{4e01}",
            "\u{05d0}\u{05d1} \u{0645}\u{0631}\u{062d}\u{0628}\u{0627}",
            "12 \u{05e2}\u{05d1}\u{05e8}\u{05d9} mixed",
        ] {
            let lazy_layout = lazy.layout_line(
                text,
                gpui::px(16.0),
                &[FontRun {
                    len: text.len(),
                    font_id: lazy_primary,
                }],
            );
            let eager_layout = eager.layout_line(
                text,
                gpui::px(16.0),
                &[FontRun {
                    len: text.len(),
                    font_id: eager_primary,
                }],
            );
            assert_eq!(lazy_layout.width, eager_layout.width, "{text:?}");
            assert_eq!(lazy_layout.ascent, eager_layout.ascent, "{text:?}");
            assert_eq!(lazy_layout.descent, eager_layout.descent, "{text:?}");
            let glyphs = |layout: &LineLayout| {
                layout
                    .runs
                    .iter()
                    .flat_map(|run| run.glyphs.iter())
                    .map(|g| (g.id, g.index, g.position, g.is_emoji))
                    .collect::<Vec<_>>()
            };
            assert_eq!(glyphs(&lazy_layout), glyphs(&eager_layout), "{text:?}");
        }
        Ok(())
    }

    /// The family of the font that draws `text`, for text in the font `family`.
    fn drawn_family(system: &CosmicTextSystem, text: &str, family: &str) -> Result<String> {
        let font_id = system.font_id(&gpui::font(family.to_string()))?;
        let len = text.len();
        let layout = system.layout_line(text, gpui::px(14.), &[FontRun { len, font_id }]);
        run_family_at(system, &layout, 0).context("no family")
    }

    /// This font has all the letters and symbols that the tests use.
    const TOFU: &[u8] = include_bytes!("../../gpui_visual_tests/fonts/GpuiVisualTofu.ttf");

    #[test]
    fn system_fallback_faces_are_ranked_once() -> Result<()> {
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db.load_font_data(NOTO_DEVANAGARI.to_vec());
        system_db.load_font_data(TOFU.to_vec());
        for weight in [700, 300, 400, 400] {
            system_db.load_font_data(with_weight(NOTO_HEBREW, weight)?);
        }
        let system = CosmicTextSystem::from_locale_and_system_db(
            "en-US".to_string(),
            system_db,
            "IBM Plex Sans",
        );
        system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        let faces = || system.0.read().system_fallback_faces.clone();
        let mut ranked = None;
        for (letter, symbol) in [("\u{5d0}", "\u{2500}"), ("\u{5d1}", "\u{2502}")] {
            assert_eq!(
                drawn_family(&system, letter, "IBM Plex Sans")?,
                "Noto Sans Hebrew"
            );
            // No fallback family has this one.
            assert_eq!(
                drawn_family(&system, symbol, "IBM Plex Sans")?,
                "GpuiVisualTofu"
            );
            // No other face is better.
            assert_eq!(system.0.read().font_system.db().len(), 3);
            let ranked = ranked.get_or_insert_with(faces);
            assert_eq!(faces().len(), ranked.len());
            for (key, faces) in faces() {
                assert!(Arc::ptr_eq(&faces, &ranked[&key]), "{key:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn system_fallback_faces_are_ranked_for_the_face_of_the_text() -> Result<()> {
        // The weight, width or selection in the OS/2 table, its value in the font of the text and
        // in the closer fallback, and the fallback for Hebrew. A Hebrew font is always preferred.
        for (field, value, closer_value, hebrew) in [
            (4, 700, 600, "Noto Sans Hebrew"),
            (6, 3, 4, "Noto Sans Hebrew"),
            (62, 1, 1, "Noto Sans Hebrew"),
        ] {
            let mut system_db = cosmic_text::fontdb::Database::new();
            let closer = rename_family(TOFU, "GpuiVisualTofu", "GpuiVisualSofa");
            system_db.load_font_data(TOFU.to_vec());
            system_db.load_font_data(with_os2_field(&closer, field, closer_value)?);
            system_db.load_font_data(NOTO_HEBREW.to_vec());
            let system = CosmicTextSystem::from_locale_and_system_db(
                "en-US".to_string(),
                system_db,
                "IBM Plex Sans",
            );
            let other = rename_family(IBM_PLEX, "IBM Plex Sans", "IBM Plex Some");
            system.add_fonts(vec![
                Cow::Borrowed(IBM_PLEX),
                Cow::Owned(with_os2_field(&other, field, value)?),
            ])?;
            // cosmic-text picks the closer weight first, which loads that font as well.
            let loaded = || system.0.read().font_system.db().len() - usize::from(field == 4);
            for letter in ["\u{5d0}", "\u{5d1}"] {
                assert_eq!(
                    drawn_family(&system, letter, "IBM Plex Some")?,
                    hebrew,
                    "field {field}"
                );
                assert_eq!(loaded(), 3, "field {field}");
            }
            for symbol in ["\u{2500}", "\u{2502}"] {
                assert_eq!(
                    drawn_family(&system, symbol, "IBM Plex Sans")?,
                    "GpuiVisualTofu",
                    "field {field}"
                );
                assert_eq!(loaded(), 4, "field {field}");
            }
            assert_eq!(
                drawn_family(&system, "\u{2500}", "IBM Plex Some")?,
                "GpuiVisualSofa",
                "field {field}"
            );
        }
        Ok(())
    }

    #[test]
    fn excluded_system_fallback_faces_are_skipped() -> Result<()> {
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db.load_font_data(TOFU.to_vec());
        system_db.load_font_data(rename_family(TOFU, "GpuiVisualTofu", "GpuiVisualSofa"));
        let system = CosmicTextSystem::from_locale_and_system_db(
            "en-US".to_string(),
            system_db,
            "IBM Plex Sans",
        );
        system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        let primary = system.font_id(&gpui::font("IBM Plex Sans"))?;
        let mut excluded = Vec::new();
        for _ in 0..2 {
            let fallback = system.fallback_font(primary, '\u{2500}', &excluded);
            excluded.push(fallback.context("no fallback")?);
        }
        assert_ne!(excluded[0], excluded[1]);
        assert_eq!(system.fallback_font(primary, '\u{2500}', &excluded), None);
        Ok(())
    }

    #[test]
    fn system_emoji_fonts_are_promoted_lazily_one_at_a_time() -> Result<()> {
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db.load_font_data(color_emoji_font("FirstEmoji001"));
        system_db.load_font_data(color_emoji_font("SecondEmoji02"));

        let text_system =
            CosmicTextSystem::from_locale_and_system_db("en-US".to_string(), system_db, "Lilex");
        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        let font_id = text_system.font_id(&gpui::font("Lilex"))?;
        assert_eq!(text_system.0.read().font_system.db().len(), 1);

        let text = "A©\u{fe0f}A";
        let layout = text_system.layout_line(
            text,
            gpui::px(16.),
            &[FontRun {
                len: text.len(),
                font_id,
            }],
        );

        assert_eq!(
            run_family_at(&text_system, &layout, 1).as_deref(),
            Some("FirstEmoji001")
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 2);
        let state = text_system.0.read();
        let faces = state.emoji_faces.as_ref().expect("emoji faces cached");
        let second = faces
            .iter()
            .find(|candidate| candidate.family == "SecondEmoji02")
            .expect("second system emoji face listed");
        assert!(matches!(
            second.state,
            EmojiFaceState::Unloaded {
                from_system_db: true,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn lazy_system_family_case_and_variable_weights_stay_lazy() -> Result<()> {
        const VARIABLE_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestVariable.ttf");
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db.load_font_data(LILEX.to_vec());
        system_db.load_font_data(rename_family(LILEX, "Lilex", "LILEX"));
        system_db.load_font_data(VARIABLE_FONT.to_vec());

        let text_system =
            CosmicTextSystem::from_locale_and_system_db("en-US".to_string(), system_db, "Lilex");
        assert_eq!(text_system.0.read().font_system.db().len(), 0);

        let exact = text_system.font_id(&gpui::font("Lilex"))?;
        assert_eq!(text_system.0.read().font_system.db().len(), 1);

        let bold_var = text_system.font_id(&gpui::Font {
            weight: gpui::FontWeight::BOLD,
            ..gpui::font("GpuiTestVariable")
        })?;
        assert_ne!(bold_var, exact);
        assert_eq!(text_system.0.read().font_system.db().len(), 2);
        {
            let state = text_system.0.read();
            let loaded = &state.loaded_fonts[bold_var.0];
            assert!(loaded.weight_axis.is_some());
            assert_eq!(loaded.weight, cosmic_text::Weight::BOLD);
        }

        let mut ci_db = cosmic_text::fontdb::Database::new();
        ci_db.load_font_data(LILEX.to_vec());
        ci_db.load_font_data(VARIABLE_FONT.to_vec());
        let ci_system =
            CosmicTextSystem::from_locale_and_system_db("en-US".to_string(), ci_db, "Lilex");
        let lower = ci_system.font_id(&gpui::font("lilex"))?;
        assert_eq!(ci_system.0.read().font_system.db().len(), 1);
        assert!(ci_system.glyph_for_char(lower, 'a').is_some());
        Ok(())
    }

    #[test]
    fn font_id_loads_only_selected_face_and_defers_explicit_fallbacks() -> Result<()> {
        const REGULAR_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Regular.ttf");
        const BOLD_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Bold.ttf");
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");

        let text_system = CosmicTextSystem::new_without_system_fonts("GpuiTestFallback");
        text_system.add_fonts(vec![
            Cow::Borrowed(REGULAR_FONT),
            Cow::Borrowed(BOLD_FONT),
            Cow::Borrowed(COLOR_FONT),
        ])?;

        let mut regular = gpui::font("GpuiTestFallback");
        regular.weight = gpui::FontWeight::NORMAL;
        regular.fallbacks = Some(gpui::FontFallbacks::from_fonts(vec![
            "GpuiTestColor".to_string(),
        ]));
        let regular_id = text_system.font_id(&regular)?;

        let layout = text_system.layout_line(
            "m",
            gpui::px(14.),
            &[FontRun {
                len: 1,
                font_id: regular_id,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &layout, 0).as_deref(),
            Some("GpuiTestFallback")
        );
        assert_eq!(text_system.0.read().loaded_fonts.len(), 1);

        let mut bold = regular.clone();
        bold.weight = gpui::FontWeight::BOLD;
        let _bold_id = text_system.font_id(&bold)?;
        assert_eq!(text_system.0.read().loaded_fonts.len(), 2);
        assert!(
            !loaded_family_names(&text_system)
                .iter()
                .any(|name| name == "GpuiTestColor")
        );

        let fallback_char = "A";
        let fallback_layout = text_system.layout_line(
            fallback_char,
            gpui::px(14.),
            &[FontRun {
                len: fallback_char.len(),
                font_id: regular_id,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &fallback_layout, 0).as_deref(),
            Some("GpuiTestColor")
        );
        assert_eq!(text_system.0.read().loaded_fonts.len(), 3);
        let chain_before =
            Arc::clone(&text_system.0.read().loaded_fonts[regular_id.0].user_fallback_chain);
        assert_eq!(text_system.font_id(&regular)?, regular_id);
        let state = text_system.0.read();
        let chain_after = &state.loaded_fonts[regular_id.0].user_fallback_chain;
        assert!(Arc::ptr_eq(&chain_before, chain_after));
        assert!(chain_after[0].loaded_font_id.load(Ordering::Relaxed) < UNAVAILABLE_FALLBACK);
        Ok(())
    }

    #[test]
    fn fallback_faces_have_the_width_of_the_primary_font() -> Result<()> {
        const PRIMARY_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Regular.ttf");
        const FALLBACK_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        const CONDENSED: u16 = 3;

        let record = FALLBACK_FONT
            .windows(4)
            .position(|tag| tag == b"OS/2")
            .context("no OS/2 table")?;
        let table = u32::from_be_bytes(FALLBACK_FONT[record + 8..record + 12].try_into()?) as usize;
        let mut condensed = FALLBACK_FONT.to_vec();
        condensed[table + 6..table + 8].copy_from_slice(&CONDENSED.to_be_bytes());

        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db.load_font_data(PRIMARY_FONT.to_vec());
        system_db.load_font_data(condensed);
        system_db.load_font_data(FALLBACK_FONT.to_vec());
        let text_system = CosmicTextSystem::from_locale_and_system_db(
            "en-US".to_string(),
            system_db,
            "GpuiTestFallback",
        );
        let font_id = text_system.font_id(&Font {
            fallbacks: Some(FontFallbacks::from_fonts(vec!["GpuiTestColor".into()])),
            ..gpui::font("GpuiTestFallback")
        })?;
        let layout = text_system.layout_line("A", gpui::px(14.), &[FontRun { len: 1, font_id }]);

        let state = text_system.0.read();
        let face_id = state.loaded_font(layout.runs[0].font_id).font.id();
        let face = state.font_system.db().face(face_id).context("no face")?;
        assert_eq!(face.families[0].0, "GpuiTestColor");
        assert_eq!(face.stretch, Stretch::Normal);
        Ok(())
    }

    #[test]
    fn fallback_weights_are_tried_in_the_order_of_the_main_font() -> Result<()> {
        const PRIMARY_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Regular.ttf");
        const FALLBACK_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");

        for (weights, requested, expected) in [
            ([500, 700], 600., 700),
            ([700, 500], 600., 700),
            ([300, 500], 400., 500),
            ([500, 300], 400., 500),
            ([600, 400], 500., 400),
        ] {
            let family_font = |family: &'static str| Font {
                weight: gpui::FontWeight(requested),
                fallbacks: Some(FontFallbacks::from_fonts(vec!["GpuiTestColor".into()])),
                ..gpui::font(family)
            };
            let mut system_db = cosmic_text::fontdb::Database::new();
            system_db.load_font_data(PRIMARY_FONT.to_vec());
            for weight in weights {
                system_db.load_font_data(with_weight(FALLBACK_FONT, weight)?);
            }
            let text_system = CosmicTextSystem::from_locale_and_system_db(
                "en-US".to_string(),
                system_db,
                "GpuiTestFallback",
            );
            let weight_of = |family| -> Result<_> {
                let font_id = text_system.font_id(&family_font(family))?;
                let run = FontRun { len: 1, font_id };
                let layout = text_system.layout_line("A", gpui::px(14.), &[run]);
                let state = text_system.0.read();
                let face_id = state.loaded_font(layout.runs[0].font_id).font.id();
                let face = state.font_system.db().face(face_id).context("no face")?;
                assert_eq!(face.families[0].0, "GpuiTestColor");
                Ok(face.weight.0)
            };
            let as_fallback = weight_of("GpuiTestFallback")?;
            let as_main_font = weight_of("GpuiTestColor")?;
            assert_eq!(
                (as_fallback, as_main_font),
                (expected, expected),
                "{requested} from {weights:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn slanted_text_uses_a_slanted_fallback_face() -> Result<()> {
        const PRIMARY_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Regular.ttf");
        const FALLBACK_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");

        let with_style = |data: &[u8], style: Style| {
            let selection = match style {
                Style::Normal => 0,
                Style::Italic => 1,
                Style::Oblique => 1 << 9,
            };
            // The oblique bit is defined since version 4 of the table.
            with_os2_field(&with_os2_field(data, 0, 4)?, 62, selection)
        };

        for (style, fallback_styles, expected) in [
            (
                Style::Italic,
                [Style::Normal, Style::Oblique],
                Style::Oblique,
            ),
            (
                Style::Oblique,
                [Style::Normal, Style::Italic],
                Style::Italic,
            ),
            (
                Style::Italic,
                [Style::Oblique, Style::Italic],
                Style::Italic,
            ),
            (
                Style::Normal,
                [Style::Oblique, Style::Normal],
                Style::Normal,
            ),
        ] {
            let mut system_db = cosmic_text::fontdb::Database::new();
            system_db.load_font_data(with_style(PRIMARY_FONT, style)?);
            for style in fallback_styles {
                system_db.load_font_data(with_style(FALLBACK_FONT, style)?);
            }
            let text_system = CosmicTextSystem::from_locale_and_system_db(
                "en-US".to_string(),
                system_db,
                "GpuiTestFallback",
            );
            let font_id = text_system.font_id(&Font {
                fallbacks: Some(FontFallbacks::from_fonts(vec!["GpuiTestColor".into()])),
                ..gpui::font("GpuiTestFallback")
            })?;
            let layout =
                text_system.layout_line("A", gpui::px(14.), &[FontRun { len: 1, font_id }]);

            let state = text_system.0.read();
            let face_id = state.loaded_font(layout.runs[0].font_id).font.id();
            let face = state.font_system.db().face(face_id).context("no face")?;
            assert_eq!(face.families[0].0, "GpuiTestColor");
            assert_eq!(face.style, expected, "{style:?} {fallback_styles:?}");
        }
        Ok(())
    }

    #[test]
    fn unused_second_fallback_family_is_not_loaded_when_first_covers_character() -> Result<()> {
        const PRIMARY_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Regular.ttf");
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        const SECOND_FALLBACK_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Bold.ttf");

        let text_system = CosmicTextSystem::new_without_system_fonts("GpuiTestFallback");
        text_system.add_fonts(vec![
            Cow::Borrowed(PRIMARY_FONT),
            Cow::Owned(rename_family(COLOR_FONT, "GpuiTestColor", "GpuiTestFback")),
            Cow::Owned(rename_family(
                SECOND_FALLBACK_FONT,
                "GpuiTestFallback",
                "GpuiTestFallTwoB",
            )),
        ])?;

        let mut font = gpui::font("GpuiTestFallback");
        font.fallbacks = Some(gpui::FontFallbacks::from_fonts(vec![
            "GpuiTestFback".to_string(),
            "GpuiTestFallTwoB".to_string(),
        ]));
        let font_id = text_system.font_id(&font)?;
        assert_eq!(text_system.0.read().loaded_fonts.len(), 1);

        let fallback_char = "A";
        let layout = text_system.layout_line(
            fallback_char,
            gpui::px(14.),
            &[FontRun {
                len: fallback_char.len(),
                font_id,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &layout, 0).as_deref(),
            Some("GpuiTestFback")
        );
        let loaded = loaded_family_names(&text_system);
        assert!(loaded.iter().any(|name| name == "GpuiTestFback"));
        assert!(!loaded.iter().any(|name| name == "GpuiTestFallTwoB"));
        Ok(())
    }

    #[test]
    fn variants_of_a_glyph_share_one_hinted_outline() -> Result<()> {
        let system = text_system()?;
        let font_id = system.font_id(&gpui::font("IBM Plex Sans"))?;
        let letter = |ch, font_size| -> Result<Vec<RenderGlyphParams>> {
            let glyph_id = system.glyph_for_char(font_id, ch).context("no glyph")?;
            let variants = [false, true].into_iter().flat_map(|subpixel_rendering| {
                (0..SUBPIXEL_VARIANTS_X).map(move |x| (subpixel_rendering, x))
            });
            let params = variants.map(|(subpixel_rendering, x)| RenderGlyphParams {
                font_id,
                glyph_id,
                font_size: gpui::px(font_size),
                subpixel_variant: point(x, 0),
                scale_factor: 1.,
                is_emoji: false,
                subpixel_rendering,
                dilation: 0,
            });
            Ok(params.collect())
        };
        let draw = |system: &CosmicTextSystem, params: &RenderGlyphParams| {
            let bounds = system.glyph_raster_bounds(params)?;
            anyhow::Ok((bounds, system.rasterize_glyph(params, bounds)?))
        };
        let outline_count = || {
            let rasterizer = system.1.lock();
            let count = rasterizer.outlines.len();
            count
        };

        let variants = letter('g', 16.)?;
        let first = variants
            .iter()
            .map(|params| draw(&system, params))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(outline_count(), 1);
        for (params, drawn) in variants.iter().zip(&first) {
            let fresh_system = text_system()?;
            fresh_system.font_id(&gpui::font("IBM Plex Sans"))?;
            assert!(draw(&fresh_system, params)? == *drawn, "{params:?}");
        }

        // Many other sizes push the outline out.
        for step in 0..1200 {
            draw(&system, &letter('x', 17. + step as f32 / 16.)?[0])?;
        }
        assert!(outline_count() < 1200);
        for (params, (bounds, bitmap)) in variants.iter().zip(&first) {
            draw(&system, &letter('x', 17.)?[0])?;
            assert!(
                system.rasterize_glyph(params, *bounds)? == *bitmap,
                "{params:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn outline_raster_bounds_and_bitmaps_match_swash_render() -> Result<()> {
        let system = text_system()?;
        system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Italic.ttf"
            )),
            Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestVariable.ttf")),
            Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
        ])?;

        let fonts = [
            system.font_id(&gpui::font("IBM Plex Sans"))?,
            system.font_id(&gpui::font("Lilex"))?,
            system.font_id(&Font {
                style: gpui::FontStyle::Italic,
                ..gpui::font("IBM Plex Sans")
            })?,
            system.font_id(&Font {
                weight: gpui::FontWeight::BOLD,
                ..gpui::font("GpuiTestVariable")
            })?,
            system.font_id(&gpui::font("GpuiTestColor"))?,
        ];

        let mut oracle_ctx = ScaleContext::new();
        for font_id in fonts {
            let (font_ref_holder, coords) = {
                let state = system.0.read();
                let loaded = state.loaded_font(font_id);
                (Arc::clone(&loaded.font), loaded.coords.clone())
            };
            let is_color_font = font_id == fonts[4];
            let chars: Vec<char> = if is_color_font {
                vec!['A', ' ']
            } else {
                (' '..='~').step_by(3).collect()
            };
            for ch in chars {
                let Some(glyph_id) = system.glyph_for_char(font_id, ch) else {
                    continue;
                };
                for &(font_size, scale_factor) in &[(12.0, 1.0), (16.25, 2.0), (24.0, 1.5)] {
                    for subpixel_x in 0..SUBPIXEL_VARIANTS_X {
                        for subpixel_rendering in [false, true] {
                            let params = RenderGlyphParams {
                                font_id,
                                glyph_id,
                                font_size: gpui::px(font_size),
                                subpixel_variant: point(subpixel_x, 0),
                                scale_factor,
                                is_emoji: is_color_font,
                                subpixel_rendering,
                                dilation: 0,
                            };

                            let mut scaler = oracle_ctx
                                .builder(font_ref_holder.as_swash())
                                .size(font_size * scale_factor)
                                .hint(true)
                                .normalized_coords(&coords)
                                .build();
                            let sources: &[Source] = if params.is_emoji {
                                &[
                                    Source::ColorOutline(0),
                                    Source::ColorBitmap(StrikeWith::BestFit),
                                    Source::Outline,
                                ]
                            } else {
                                &[Source::Bitmap(StrikeWith::ExactSize), Source::Outline]
                            };
                            let mut renderer = Render::new(sources);
                            let offset = subpixel_offset(&params);
                            if params.subpixel_rendering {
                                renderer.format(Format::subpixel_bgra()).offset(offset);
                            } else {
                                renderer.format(Format::Alpha).offset(offset);
                            }
                            let oracle_image = renderer.render(&mut scaler, glyph_id.0 as u16);
                            let expected_bounds =
                                oracle_image.as_ref().map_or_else(Bounds::default, |img| {
                                    placement_to_bounds(img.placement)
                                });

                            let actual_bounds = system.glyph_raster_bounds(&params)?;
                            if subpixel_rendering && !is_color_font && !expected_bounds.is_zero() {
                                // Swash cuts off ink of the outer colors, but not of a gray mask.
                                let (size, pixels) =
                                    system.rasterize_glyph(&params, actual_bounds)?;
                                for (color, shift) in [(0, -0.3), (1, 0.), (2, 0.3)] {
                                    let mask = Render::new(sources)
                                        .format(Format::Alpha)
                                        .offset(offset + Vector::new(shift, 0.))
                                        .render(&mut scaler, glyph_id.0 as u16)
                                        .context("missing mask")?;
                                    let mask_bounds = placement_to_bounds(mask.placement);
                                    let mut mask = mask.data.into_iter();
                                    for (ix, pixel) in pixels.chunks_exact(4).enumerate() {
                                        let ix = ix as i32;
                                        let position = actual_bounds.origin
                                            + point(
                                                DevicePixels(ix % size.width.0),
                                                DevicePixels(ix / size.width.0),
                                            );
                                        let expected = if mask_bounds.contains(&position) {
                                            mask.next().context("the mask is smaller")?
                                        } else {
                                            0
                                        };
                                        assert!(
                                            pixel[color].abs_diff(expected) <= 1,
                                            "{pixel:?} {expected} {params:?}"
                                        );
                                    }
                                    assert_eq!(mask.next(), None, "{params:?}");
                                }
                                continue;
                            }
                            assert_eq!(actual_bounds, expected_bounds, "{params:?}");

                            if !actual_bounds.is_zero() {
                                let actual_bitmap =
                                    system.rasterize_glyph(&params, actual_bounds)?;
                                let mut oracle_image = oracle_image.unwrap();
                                let expected_bytes = match oracle_image.content {
                                    swash::scale::image::Content::Color
                                    | swash::scale::image::Content::SubpixelMask => {
                                        let premultiplied = match oracle_image.source {
                                            Source::ColorOutline(_) => true,
                                            Source::ColorBitmap(_)
                                            | Source::Bitmap(_)
                                            | Source::Outline => false,
                                        };
                                        for pixel in oracle_image.data.chunks_exact_mut(4) {
                                            if premultiplied {
                                                swap_rgba_pa_to_bgra(pixel);
                                            } else {
                                                pixel.swap(0, 2);
                                            }
                                        }
                                        oracle_image.data
                                    }
                                    swash::scale::image::Content::Mask => {
                                        if params.is_emoji {
                                            oracle_image
                                                .data
                                                .iter()
                                                .flat_map(|&a| [0, 0, 0, a])
                                                .collect()
                                        } else if params.subpixel_rendering {
                                            oracle_image
                                                .data
                                                .iter()
                                                .flat_map(|&a| [a, a, a, a])
                                                .collect()
                                        } else {
                                            oracle_image.data
                                        }
                                    }
                                };
                                assert_eq!(
                                    actual_bitmap,
                                    (expected_bounds.size, expected_bytes),
                                    "bitmap mismatch for {params:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn subpixel_glyphs_keep_the_ink_of_every_color() -> Result<()> {
        let (system, letter) = only_letter(IBM_PLEX, 14.)?;
        for scale_factor in [1., 1.25, 1.5] {
            for glyph_id in (0..200).step_by(7).map(GlyphId) {
                for subpixel_x in 0..SUBPIXEL_VARIANTS_X {
                    let params = RenderGlyphParams {
                        glyph_id,
                        subpixel_variant: point(subpixel_x, 0),
                        scale_factor,
                        subpixel_rendering: true,
                        ..letter
                    };
                    if system.glyph_raster_bounds(&params)?.is_zero() {
                        continue;
                    }
                    let (_, pixels) = draw_glyph(&system, &params)?;
                    let ink = |color: usize| {
                        let colors = pixels.iter().skip(color).step_by(4);
                        colors.map(|&value| i32::from(value)).sum::<i32>()
                    };
                    let ink = [ink(0), ink(1), ink(2)];
                    assert!(
                        ink.iter().all(|color| (color - ink[1]).abs() * 20 < ink[1]),
                        "{ink:?} {params:?}"
                    );
                }
            }
        }
        Ok(())
    }

    /// A letter of the only font in `data`.
    fn only_letter(data: &[u8], font_size: f32) -> Result<(CosmicTextSystem, RenderGlyphParams)> {
        let system = CosmicTextSystem::new_without_system_fonts("Lilex");
        system.add_fonts(vec![Cow::Owned(data.to_vec())])?;
        let family = system.all_font_names().pop().context("no font")?;
        let font_id = system.font_id(&Font {
            weight: gpui::FontWeight::BOLD,
            ..gpui::font(family)
        })?;
        let params = RenderGlyphParams {
            font_id,
            glyph_id: system.glyph_for_char(font_id, 'm').context("missing m")?,
            font_size: gpui::px(font_size),
            subpixel_variant: Default::default(),
            scale_factor: 1.,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        Ok((system, params))
    }

    fn draw_glyph(
        system: &CosmicTextSystem,
        params: &RenderGlyphParams,
    ) -> Result<(Bounds<DevicePixels>, Vec<u8>)> {
        let bounds = system.glyph_raster_bounds(params)?;
        let (_, pixels) = system.rasterize_glyph(params, bounds)?;
        Ok((bounds, pixels))
    }

    #[test]
    fn sizes_with_the_same_hinting_share_a_raster_size() -> Result<()> {
        for data in [IBM_PLEX, LILEX] {
            let (system, letter) = only_letter(data, 14.)?;
            for scale_factor in [1., 1.25, 1.5, 2.] {
                let with_size = |pixel_size: f32| RenderGlyphParams {
                    font_size: gpui::px(pixel_size / scale_factor),
                    scale_factor,
                    ..letter
                };
                let shared_size = with_size(14.).font_size;
                assert_ne!(system.glyph_raster_size(&with_size(14.6)), shared_size);
                for pixel_size in [13.6, 14.4] {
                    let params = with_size(pixel_size);
                    assert_eq!(system.glyph_raster_size(&params), shared_size);
                    for glyph_id in (0..200).step_by(30).map(GlyphId) {
                        for subpixel_x in 0..SUBPIXEL_VARIANTS_X {
                            for subpixel_rendering in [false, true] {
                                let params = RenderGlyphParams {
                                    glyph_id,
                                    subpixel_variant: point(subpixel_x, 0),
                                    subpixel_rendering,
                                    ..params
                                };
                                let shared = RenderGlyphParams {
                                    font_size: shared_size,
                                    ..params
                                };
                                if system.glyph_raster_bounds(&params)?.is_zero() {
                                    assert!(system.glyph_raster_bounds(&shared)?.is_zero());
                                    continue;
                                }
                                assert!(
                                    draw_glyph(&system, &params)? == draw_glyph(&system, &shared)?,
                                    "{params:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sizes_with_pixels_of_their_own_keep_them() -> Result<()> {
        const VARIABLE_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestVariable.ttf");
        // Bit 3 of the flags asks for whole sizes.
        let fractional_sizes = with_table_field(IBM_PLEX, b"head", 16, 0b0001)?;
        let without_instructions = with_table_field(VARIABLE_FONT, b"head", 16, 0b1001)?;
        for (data, font_size) in [
            (&fractional_sizes[..], 13.6),
            (&without_instructions, 13.6),
            // These fonts turn their hinting off in small and in large sizes.
            (IBM_PLEX, 8.4),
            (LILEX, 240.4),
        ] {
            let (system, letter) = only_letter(data, font_size)?;
            assert_eq!(system.glyph_raster_size(&letter), letter.font_size);
            let whole = RenderGlyphParams {
                font_size: letter.font_size.round(),
                ..letter
            };
            assert!(draw_glyph(&system, &letter)? != draw_glyph(&system, &whole)?);
        }

        // Rounded, this size would be zero.
        let (system, tiny) = only_letter(LILEX, 0.4)?;
        assert_eq!(system.glyph_raster_size(&tiny), tiny.font_size);
        let emoji = RenderGlyphParams {
            font_size: gpui::px(13.6),
            is_emoji: true,
            ..tiny
        };
        assert_eq!(system.glyph_raster_size(&emoji), emoji.font_size);

        // The tables have to stay in the order of their tags.
        let mut with_bitmaps = IBM_PLEX.to_vec();
        for (tag, bitmap_tag) in [(b"DSIG", b"EBDT"), (b"GDEF", b"EBLC")] {
            let mut tags = with_bitmaps.windows(4);
            let record = tags.position(|bytes| bytes == tag).context("no table")?;
            with_bitmaps[record..record + 4].copy_from_slice(bitmap_tag);
        }
        let (system, letter) = only_letter(&with_bitmaps, 13.6)?;
        assert_eq!(system.glyph_raster_size(&letter), letter.font_size);
        Ok(())
    }

    /// Fonts such as Anonymous Pro have bitmaps of width 0 for spaces.
    #[test]
    fn bitmaps_without_columns_draw_nothing() -> Result<()> {
        let (_, letter) = only_letter(IBM_PLEX, 12.)?;
        let glyph = u16::try_from(letter.glyph_id.0)?;
        let glyphs = [glyph, glyph + 1].map(u16::to_be_bytes);
        // The height and width of the bitmaps for the letter and the next glyph, then the width that
        // the letter gets.
        for (bitmaps, bitmap_width) in [
            ([Some([0, 0]), None], Some(0)),
            ([Some([1, 0]), None], Some(0)),
            ([Some([1, 2]), None], Some(2)),
            // Without a bitmap, the letter gets its outline.
            ([None, Some([1, 0])], None),
            ([None, Some([1, 2])], None),
        ] {
            // The version, then small metrics and rows of whole bytes for each bitmap.
            let mut images = vec![0, 2, 0, 0];
            let ends = bitmaps.map(|bitmap| {
                if let Some([height, width]) = bitmap {
                    images.extend([height, width, 0, 1, 0]);
                    images.extend(vec![0b1100_0000; (width.min(1) * height).into()]);
                }
                [0, images.len() as u8 - 4]
            });
            let sizes = [
                // One size, whose table of glyphs starts behind it and is 24 bytes long.
                &[0, 2, 0, 0, 0, 0, 0, 1][..],
                &[0, 0, 0, 56, 0, 0, 0, 24, 0, 0, 0, 1, 0, 0, 0, 0],
                &[0; 24],
                // The first and the last glyph, 12 by 12 pixels per em, one bit per pixel.
                &[glyphs[0], glyphs[1], [12, 12], [1, 1]].concat(),
                &[glyphs[0], glyphs[1], [0, 0], [0, 8]].concat(),
                // The bitmaps start behind the version. Each one ends where the next one starts.
                &[0, 3, 0, 1, 0, 0, 0, 4],
                &[[0, 0], ends[0], ends[1], [0, 0]].concat(),
            ]
            .concat();
            let mut font = IBM_PLEX.to_vec();
            for (tag, bitmap_tag, table) in [(b"DSIG", b"EBDT", images), (b"GDEF", b"EBLC", sizes)]
            {
                let mut tags = font.windows(4);
                let record = tags.position(|bytes| bytes == tag).context("no table")?;
                let location = [font.len() as u32, table.len() as u32].map(u32::to_be_bytes);
                font[record..record + 4].copy_from_slice(bitmap_tag);
                font[record + 8..record + 16].copy_from_slice(location.as_flattened());
                font.extend(table);
            }

            // Only the first two sizes have bitmaps.
            for (font_size, bitmap_width) in
                [(12., bitmap_width), (12.9, bitmap_width), (13., None)]
            {
                let width = |font| -> Result<i32> {
                    let (system, letter) = only_letter(font, font_size)?;
                    Ok(system.glyph_raster_bounds(&letter)?.size.width.0)
                };
                let expected = bitmap_width.map_or_else(|| width(IBM_PLEX), Ok)?;
                assert_eq!(width(&font)?, expected, "{bitmaps:?}, {font_size}");
            }
        }
        Ok(())
    }

    #[test]
    fn missing_explicit_fallbacks_do_not_allocate_second_font_id() -> Result<()> {
        const REGULAR_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Regular.ttf");
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");

        let text_system = CosmicTextSystem::new_without_system_fonts("GpuiTestFallback");
        text_system.add_fonts(vec![Cow::Borrowed(REGULAR_FONT)])?;

        let mut regular = gpui::font("GpuiTestFallback");
        regular.weight = gpui::FontWeight::NORMAL;
        regular.fallbacks = Some(gpui::FontFallbacks::from_fonts(vec![
            "DoesNotExist1".to_string(),
        ]));
        let mut bold = regular.clone();
        bold.weight = gpui::FontWeight::BOLD;

        let regular_id = text_system.font_id(&regular)?;
        let bold_id = text_system.font_id(&bold)?;
        assert_eq!(bold_id, regular_id);
        assert_eq!(text_system.0.read().loaded_fonts.len(), 1);

        text_system.add_fonts(vec![Cow::Owned(rename_family(
            COLOR_FONT,
            "GpuiTestColor",
            "DoesNotExist1",
        ))])?;
        let bold_after_add = text_system.font_id(&bold)?;
        assert_ne!(bold_after_add, regular_id);
        assert_eq!(
            text_system.0.read().loaded_fonts[bold_after_add.0].requested_weight,
            cosmic_text::Weight::BOLD
        );
        Ok(())
    }

    #[test]
    fn system_family_and_explicit_fallbacks_promote_only_used_faces() -> Result<()> {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db
            .load_font_file(manifest_dir.join("../../assets/fonts/lilex/Lilex-Regular.ttf"))?;
        system_db.load_font_file(manifest_dir.join("../../assets/fonts/lilex/Lilex-Bold.ttf"))?;
        system_db.load_font_file(
            manifest_dir.join("../gpui_visual_tests/fonts/noto/NotoSansHebrew-Regular.ttf"),
        )?;
        system_db.load_font_file(
            manifest_dir.join("../gpui_visual_tests/fonts/noto/NotoSansArabic-Regular.ttf"),
        )?;

        let text_system =
            CosmicTextSystem::from_locale_and_system_db("en-US".to_string(), system_db, "Lilex");
        assert_eq!(text_system.0.read().font_system.db().len(), 0);

        let mut font = gpui::font("Lilex");
        font.weight = gpui::FontWeight::NORMAL;
        font.fallbacks = Some(gpui::FontFallbacks::from_fonts(vec![
            "Noto Sans Hebrew".to_string(),
            "Noto Sans Arabic".to_string(),
        ]));
        let font_id = text_system.font_id(&font)?;
        assert_eq!(text_system.0.read().font_system.db().len(), 1);
        assert_eq!(text_system.0.read().loaded_fonts.len(), 1);

        let ascii = text_system.layout_line(
            "hello",
            gpui::px(14.),
            &[FontRun {
                len: "hello".len(),
                font_id,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &ascii, 0).as_deref(),
            Some("Lilex")
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 1);
        assert_eq!(text_system.0.read().loaded_fonts.len(), 1);

        let arabic = "\u{0645}";
        let arabic_layout = text_system.layout_line(
            arabic,
            gpui::px(14.),
            &[FontRun {
                len: arabic.len(),
                font_id,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &arabic_layout, 0).as_deref(),
            Some("Noto Sans Arabic")
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 2);
        assert_eq!(text_system.0.read().loaded_fonts.len(), 2);

        let hebrew = "\u{05d0}";
        let hebrew_layout = text_system.layout_line(
            hebrew,
            gpui::px(14.),
            &[FontRun {
                len: hebrew.len(),
                font_id,
            }],
        );
        assert_eq!(
            run_family_at(&text_system, &hebrew_layout, 0).as_deref(),
            Some("Noto Sans Hebrew")
        );
        assert_eq!(text_system.0.read().font_system.db().len(), 3);
        assert_eq!(text_system.0.read().loaded_fonts.len(), 3);
        Ok(())
    }

    #[test]
    fn warm_raster_bounds_does_not_wait_on_state_write_lock() -> Result<()> {
        let system = Arc::new(text_system()?);
        let font_id = system.font_id(&gpui::font("IBM Plex Sans"))?;
        let glyph_id = system.glyph_for_char(font_id, 'A').context("missing A")?;
        let params = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size: gpui::px(16.0),
            subpixel_variant: Default::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let expected_bounds = system.glyph_raster_bounds(&params)?;
        let expected_typo = system.typographic_bounds(font_id, glyph_id)?;

        let (sender, receiver) = mpsc::channel();
        thread::scope(|scope| {
            let _state_guard = system.0.write();
            let handle = scope.spawn(|| {
                let bounds = system.glyph_raster_bounds(&params).unwrap();
                let (bitmap_size, bytes) = system.rasterize_glyph(&params, bounds).unwrap();
                let typo = system.typographic_bounds(font_id, glyph_id).unwrap();
                sender
                    .send((bounds, bitmap_size, !bytes.is_empty(), typo))
                    .unwrap();
            });
            let result = receiver
                .recv_timeout(Duration::from_secs(5))
                .expect("warm rasterization blocked on state write lock");
            assert_eq!(
                result,
                (expected_bounds, expected_bounds.size, true, expected_typo)
            );
            drop(_state_guard);
            handle.join().unwrap();
        });
        Ok(())
    }

    #[test]
    fn rasterizer_mirror_follows_lazy_fallback_loaded_during_layout() -> Result<()> {
        const REGULAR_FONT: &[u8] =
            include_bytes!("../../gpui/test_fonts/GpuiTestFallback-Regular.ttf");
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");

        let text_system = CosmicTextSystem::new_without_system_fonts("GpuiTestFallback");
        text_system.add_fonts(vec![Cow::Borrowed(REGULAR_FONT), Cow::Borrowed(COLOR_FONT)])?;

        let mut primary = gpui::font("GpuiTestFallback");
        primary.fallbacks = Some(gpui::FontFallbacks::from_fonts(vec![
            "GpuiTestColor".to_string(),
        ]));
        let primary_id = text_system.font_id(&primary)?;
        let primary_glyph = text_system
            .glyph_for_char(primary_id, 'm')
            .context("missing primary glyph")?;
        let primary_params = RenderGlyphParams {
            font_id: primary_id,
            glyph_id: primary_glyph,
            font_size: gpui::px(16.0),
            subpixel_variant: Default::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        assert!(!text_system.glyph_raster_bounds(&primary_params)?.is_zero());
        assert_eq!(text_system.1.lock().fonts.len(), 1);

        // Lay out a character covered only by the deferred fallback so `loaded_fonts`
        // grows during `layout_line`.
        let fallback_layout = text_system.layout_line(
            "A",
            gpui::px(16.0),
            &[FontRun {
                len: 1,
                font_id: primary_id,
            }],
        );
        let fallback_run = fallback_layout
            .runs
            .first()
            .context("missing fallback run")?;
        let fallback_font_id = fallback_run.font_id;
        assert_ne!(fallback_font_id, primary_id);
        assert_eq!(text_system.0.read().loaded_fonts.len(), 2);

        let fallback_glyph = fallback_run.glyphs[0].id;
        let fallback_params = RenderGlyphParams {
            font_id: fallback_font_id,
            glyph_id: fallback_glyph,
            font_size: gpui::px(16.0),
            subpixel_variant: Default::default(),
            scale_factor: 2.0,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        };
        let bounds = text_system.glyph_raster_bounds(&fallback_params)?;
        assert!(!bounds.is_zero());
        let (size, bytes) = text_system.rasterize_glyph(&fallback_params, bounds)?;
        assert_eq!(size, bounds.size);
        assert!(!bytes.is_empty());
        assert_eq!(text_system.1.lock().fonts.len(), 2);
        let _ = text_system.typographic_bounds(fallback_font_id, fallback_glyph)?;
        Ok(())
    }

    #[test]
    fn layout_line_with_empty_font_runs_resolves_default_font() -> Result<()> {
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db.load_font_data(IBM_PLEX.to_vec());
        system_db.set_sans_serif_family("IBM Plex Sans");

        let system = CosmicTextSystem::from_locale_and_system_db(
            "en-US".to_string(),
            system_db,
            "IBM Plex Sans",
        );
        assert!(system.0.read().loaded_fonts.is_empty());
        assert!(system.0.read().font_system.db().is_empty());

        let layout = system.layout_line("abc", gpui::px(14.), &[]);
        assert_eq!(layout.len, 3);
        assert!(layout.width > Pixels::ZERO);
        assert!(layout.ascent > Pixels::ZERO);
        assert_eq!(layout.runs.len(), 1);
        assert_eq!(layout.runs[0].glyphs.len(), 3);
        assert!(layout.runs[0].glyphs.iter().all(|g| g.id != GlyphId(0)));
        assert_eq!(
            run_family_at(&system, &layout, 0).as_deref(),
            Some("IBM Plex Sans")
        );
        let font_id = layout.runs[0].font_id;
        assert_eq!(system.0.read().loaded_fonts.len(), 1);
        assert!(system.font_metrics(font_id).units_per_em > 0);
        let bounds = system.glyph_raster_bounds(&RenderGlyphParams {
            font_id,
            glyph_id: layout.runs[0].glyphs[0].id,
            font_size: gpui::px(14.),
            subpixel_variant: Default::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        })?;
        assert!(!bounds.is_zero());

        let no_system_db = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");
        no_system_db.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        assert!(no_system_db.0.read().loaded_fonts.is_empty());

        let added_layout = no_system_db.layout_line("abc", gpui::px(14.), &[]);
        assert_eq!(added_layout.len, 3);
        assert_eq!(added_layout.runs.len(), 1);
        assert_eq!(added_layout.runs[0].glyphs.len(), 3);
        assert_eq!(
            run_family_at(&no_system_db, &added_layout, 0).as_deref(),
            Some("IBM Plex Sans")
        );
        assert_eq!(no_system_db.0.read().loaded_fonts.len(), 1);

        let mut sep_db = cosmic_text::fontdb::Database::new();
        sep_db.load_font_data(IBM_PLEX.to_vec());
        sep_db.set_sans_serif_family("IBM Plex Sans");
        let sep_system = CosmicTextSystem::from_locale_and_system_db(
            "en-US".to_string(),
            sep_db,
            "IBM Plex Sans",
        );
        let sep_layout = sep_system.layout_line("ab\ncd", gpui::px(14.), &[]);
        assert_eq!(sep_layout.len, "ab\ncd".len());
        assert!(sep_layout.width > Pixels::ZERO);
        let sep_glyphs: usize = sep_layout.runs.iter().map(|run| run.glyphs.len()).sum();
        assert_eq!(sep_glyphs, 4);
        assert_eq!(
            run_family_at(&sep_system, &sep_layout, 0).as_deref(),
            Some("IBM Plex Sans")
        );
        assert_eq!(
            run_family_at(&sep_system, &sep_layout, 3).as_deref(),
            Some("IBM Plex Sans")
        );
        Ok(())
    }

    #[test]
    fn layout_line_with_partial_font_runs_resolves_uncovered_tail() -> Result<()> {
        let mut system_db = cosmic_text::fontdb::Database::new();
        system_db.load_font_data(IBM_PLEX.to_vec());
        system_db.load_font_data(LILEX.to_vec());
        system_db.set_sans_serif_family("IBM Plex Sans");

        let system = CosmicTextSystem::from_locale_and_system_db(
            "en-US".to_string(),
            system_db,
            "IBM Plex Sans",
        );
        let lilex_id = system.font_id(&gpui::font("Lilex"))?;
        assert_eq!(system.0.read().loaded_fonts.len(), 1);

        let layout = system.layout_line(
            "ab cd",
            gpui::px(14.),
            &[FontRun {
                len: 2,
                font_id: lilex_id,
            }],
        );
        assert_eq!(layout.len, 5);
        assert!(layout.width > Pixels::ZERO);
        let total_glyphs: usize = layout.runs.iter().map(|run| run.glyphs.len()).sum();
        assert_eq!(total_glyphs, 5);
        assert_eq!(run_family_at(&system, &layout, 0).as_deref(), Some("Lilex"));
        assert_eq!(
            run_family_at(&system, &layout, 3).as_deref(),
            Some("IBM Plex Sans")
        );
        let tail_run = layout
            .runs
            .iter()
            .find(|run| run.glyphs.iter().any(|glyph| glyph.index == 3))
            .context("missing run for uncovered tail")?;
        assert_ne!(tail_run.font_id, lilex_id);
        assert_eq!(system.0.read().loaded_fonts.len(), 2);
        let tail_glyph = tail_run
            .glyphs
            .iter()
            .find(|glyph| glyph.index == 3)
            .context("missing glyph for uncovered tail")?;
        assert_ne!(tail_glyph.id, GlyphId(0));
        let bounds = system.glyph_raster_bounds(&RenderGlyphParams {
            font_id: tail_run.font_id,
            glyph_id: tail_glyph.id,
            font_size: gpui::px(14.),
            subpixel_variant: Default::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        })?;
        assert!(!bounds.is_zero());
        Ok(())
    }

    #[test]
    fn fallback_variable_font_clamps_out_of_range_weights() -> Result<()> {
        const COLOR_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        const VARIABLE_FONT: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestVariable.ttf");
        const STATIC_FALLBACK: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestWithoutM.ttf");

        let system = CosmicTextSystem::new_without_system_fonts("GpuiTestColor");
        system.add_fonts(vec![
            Cow::Owned(with_weight(COLOR_FONT, 100)?),
            Cow::Owned(with_weight(COLOR_FONT, 200)?),
            Cow::Owned(with_weight(COLOR_FONT, 400)?),
            Cow::Owned(with_weight(COLOR_FONT, 550)?),
            Cow::Owned(with_weight(COLOR_FONT, 700)?),
            Cow::Owned(with_weight(COLOR_FONT, 800)?),
            Cow::Owned(with_weight(COLOR_FONT, 900)?),
            Cow::Borrowed(VARIABLE_FONT),
            Cow::Borrowed(STATIC_FALLBACK),
        ])?;

        let primary_at = |weight: f32| {
            system.font_id(&Font {
                weight: gpui::FontWeight(weight),
                ..gpui::font("GpuiTestColor")
            })
        };
        let fallback_run_font = |primary_id: FontId, text: &str| -> Result<FontId> {
            let layout = system.layout_line(
                text,
                gpui::px(16.),
                &[FontRun {
                    len: text.len(),
                    font_id: primary_id,
                }],
            );
            layout
                .runs
                .iter()
                .find(|run| run.glyphs.iter().any(|glyph| glyph.index == 1))
                .map(|run| run.font_id)
                .context("missing fallback run")
        };

        let primary_900 = primary_at(900.)?;
        let primary_800 = primary_at(800.)?;
        let primary_700 = primary_at(700.)?;
        let primary_550 = primary_at(550.)?;
        let primary_200 = primary_at(200.)?;
        let primary_100 = primary_at(100.)?;

        let fb_900 = fallback_run_font(primary_900, "Al")?;
        let (var_id, fb_900_weight, fb_900_requested, var_axis, fb_900_font) = {
            let state = system.0.read();
            let loaded = state.loaded_font(fb_900);
            (
                loaded.font.id(),
                loaded.weight,
                loaded.requested_weight,
                loaded.weight_axis,
                Arc::clone(&loaded.font),
            )
        };
        assert_eq!(var_axis, Some(WeightAxis { min: 400, max: 700 }));
        assert_eq!(fb_900_weight, cosmic_text::Weight(700));
        assert_eq!(fb_900_requested, cosmic_text::Weight(700));
        assert_eq!(
            system.font_weight_and_style(fb_900)?,
            (gpui::FontWeight(700.), gpui::FontStyle::Normal)
        );
        {
            let mut state = system.0.write();
            let clamped_font = state
                .font_system
                .get_font(var_id, cosmic_text::Weight(700))
                .context("missing clamped variable font")?;
            assert!(Arc::ptr_eq(&fb_900_font, &clamped_font));
            assert_eq!(
                state.font_ids_by_cosmic_id.get(&(var_id, 900)),
                Some(&fb_900)
            );
            assert_eq!(
                state.font_ids_by_cosmic_id.get(&(var_id, 700)),
                Some(&fb_900)
            );
        }

        let fb_800 = fallback_run_font(primary_800, "Al")?;
        let fb_700 = fallback_run_font(primary_700, "Al")?;
        assert_eq!(fb_800, fb_900);
        assert_eq!(fb_700, fb_900);
        assert_eq!(system.fallback_font(primary_900, 'l', &[]), Some(fb_900));
        assert_eq!(system.fallback_font(primary_800, 'l', &[]), Some(fb_900));
        {
            let mut state = system.0.write();
            assert_eq!(
                state.font_ids_by_cosmic_id.get(&(var_id, 800)),
                Some(&fb_900)
            );
            assert_eq!(
                state.font_id_for_cosmic_id(var_id, cosmic_text::Weight(900))?,
                fb_900
            );
            assert_eq!(
                state.font_id_for_cosmic_id(var_id, cosmic_text::Weight(800))?,
                fb_900
            );
            assert_eq!(
                state.font_id_for_cosmic_id(var_id, cosmic_text::Weight(700))?,
                fb_900
            );
            assert_eq!(
                state
                    .loaded_fonts
                    .iter()
                    .filter(|loaded| loaded.font.id() == var_id)
                    .count(),
                1
            );
        }

        let preloaded_400 = system.font_id(&Font {
            weight: gpui::FontWeight(400.),
            ..gpui::font("GpuiTestVariable")
        })?;
        let fb_100 = fallback_run_font(primary_100, "Al")?;
        let fb_200 = fallback_run_font(primary_200, "Al")?;
        assert_eq!(fb_100, preloaded_400);
        assert_eq!(fb_200, preloaded_400);
        assert_eq!(
            system.font_weight_and_style(fb_100)?,
            (gpui::FontWeight(400.), gpui::FontStyle::Normal)
        );
        {
            let state = system.0.read();
            assert_eq!(
                state.font_ids_by_cosmic_id.get(&(var_id, 100)),
                Some(&preloaded_400)
            );
            assert_eq!(
                state.font_ids_by_cosmic_id.get(&(var_id, 200)),
                Some(&preloaded_400)
            );
            assert_eq!(
                state.font_ids_by_cosmic_id.get(&(var_id, 400)),
                Some(&preloaded_400)
            );
            assert_eq!(
                state
                    .loaded_fonts
                    .iter()
                    .filter(|loaded| loaded.font.id() == var_id)
                    .count(),
                2
            );
        }

        let fb_550 = fallback_run_font(primary_550, "Al")?;
        assert_ne!(fb_550, fb_900);
        assert_ne!(fb_550, preloaded_400);
        assert_eq!(
            system.font_weight_and_style(fb_550)?,
            (gpui::FontWeight(550.), gpui::FontStyle::Normal)
        );
        assert_eq!(
            system
                .0
                .read()
                .loaded_fonts
                .iter()
                .filter(|loaded| loaded.font.id() == var_id)
                .count(),
            3
        );

        let static_900 = fallback_run_font(primary_900, "Ax")?;
        let static_100 = fallback_run_font(primary_100, "Ax")?;
        assert_eq!(static_900, static_100);
        assert_eq!(
            system.font_weight_and_style(static_900)?,
            (gpui::FontWeight(400.), gpui::FontStyle::Normal)
        );
        assert!(
            system
                .0
                .read()
                .loaded_font(static_900)
                .weight_axis
                .is_none()
        );

        Ok(())
    }

    #[test]
    fn non_positive_or_non_finite_sizes_and_overflowing_placements_are_empty() -> Result<()> {
        let system = text_system()?;
        let font_id = system.font_id(&gpui::font("IBM Plex Sans"))?;
        let glyph_id = system.glyph_for_char(font_id, 'A').context("no 'A'")?;

        for is_emoji in [false, true] {
            for (font_size, scale_factor) in [
                (0.0, 1.0),
                (-10.0, 1.0),
                (f32::NAN, 1.0),
                (f32::INFINITY, 1.0),
                (f32::NEG_INFINITY, 1.0),
                (16.0, 0.0),
                (16.0, -2.0),
                (16.0, f32::NAN),
                (16.0, f32::INFINITY),
            ] {
                let params = RenderGlyphParams {
                    font_id,
                    glyph_id,
                    font_size: gpui::px(font_size),
                    subpixel_variant: Default::default(),
                    scale_factor,
                    is_emoji,
                    subpixel_rendering: false,
                    dilation: 0,
                };
                let raster_size = system.glyph_raster_size(&params);
                assert_eq!(f32::from(raster_size).to_bits(), font_size.to_bits());
                let bounds = system.glyph_raster_bounds(&params)?;
                assert!(
                    bounds.is_zero(),
                    "expected empty bounds for is_emoji={is_emoji}, font_size={font_size}, scale_factor={scale_factor}, got {bounds:?}"
                );
            }
        }

        // `placement_to_bounds` must not panic on `-i32::MIN` or wrap oversized `u32` dimensions.
        for placement in [
            Placement {
                left: 0,
                top: i32::MIN,
                width: 1,
                height: 1,
            },
            Placement {
                left: 0,
                top: 0,
                width: u32::MAX,
                height: 1,
            },
            Placement {
                left: 0,
                top: 0,
                width: 1,
                height: u32::MAX,
            },
            Placement {
                left: i32::MAX,
                top: 0,
                width: 1,
                height: 1,
            },
            Placement {
                left: 0,
                top: -i32::MAX,
                width: 1,
                height: 1,
            },
        ] {
            assert!(
                placement_to_bounds(placement).is_zero(),
                "expected empty bounds for {placement:?}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod svg_glyph_tests;
