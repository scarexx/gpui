use anyhow::{Context as _, anyhow};
use core_foundation::{
    array::{CFArray, CFArrayRef},
    attributed_string::CFMutableAttributedString,
    base::{CFRange, CFType, TCFType},
    data::CFData,
    number::CFNumber,
    string::CFString,
};
use core_foundation_sys::{
    base::{CFIndex, kCFAllocatorDefault},
    string::{CFStringCreateWithBytes, CFStringCreateWithCharacters, kCFStringEncodingASCII},
};
use core_graphics::{
    base::{CGFloat, CGGlyph, kCGImageAlphaPremultipliedLast},
    color_space::CGColorSpace,
    context::{CGContext, CGTextDrawingMode},
    geometry::{CGPoint, CGRect, CGSize},
};
use core_text::{
    font::{CTFont, CTFontNameSpecifier},
    font_collection::CTFontCollectionRef,
    font_descriptor::{
        CTFontDescriptor, CTFontTraits, kCTFontOrientationDefault, kCTFontSlantTrait,
        kCTFontSymbolicTrait, kCTFontWeightTrait, kCTFontWidthTrait,
    },
    line::CTLine,
    run::CTRun,
    string_attributes::{kCTFontAttributeName, kCTParagraphStyleAttributeName},
};
use font_kit::{
    font::Font as FontKitFont,
    handle::Handle,
    metrics::Metrics,
    properties::{Style as FontkitStyle, Weight as FontkitWeight},
    source::SystemSource,
    sources::mem::MemSource,
};
use gpui::{
    Bounds, ColorBitmapSupport, ColorGlyphSupport, ColorSvgSupport, ColrSupport, DevicePixels,
    FallbackFontClass, Font, FontData, FontFaceInfo, FontFallbacks, FontFeatures, FontId,
    FontMetrics, FontRun, FontStyle, FontWeight, GenericFontFamily, GlyphId, LineLayout,
    MissingGlyph, MissingGlyphSink, Pixels, PlatformTextSystem, RenderGlyphParams, Result,
    SUBPIXEL_VARIANTS_X, ShapedGlyph, ShapedGlyphs, ShapedRun, SharedString, Size,
    TextRenderingMode, UNSMOOTHED_GLYPH, point, px, size, swap_rgba_pa_to_bgra,
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use gpui_util::font_data_cache::FontDataCache;
use objc2_core_text::{
    CTParagraphStyle, CTParagraphStyleSetting, CTParagraphStyleSpecifier, CTRunStatus,
};
use parking_lot::{RwLock, RwLockReadGuard, RwLockUpgradableReadGuard};
use pathfinder_geometry::{rect::RectF, vector::Vector2F};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    char,
    convert::TryFrom,
    ops::Range,
    ptr::NonNull,
    sync::{Arc, OnceLock},
};
use unicode_segmentation::UnicodeSegmentation;

#[cfg(target_os = "macos")]
use gpui::{Hsla, Rgba};

use crate::open_type::{
    AddedFace, WeightAxis, apply_features_and_fallbacks, find_fallback, normalized_weight,
    serialize_face,
};
use crate::shaped_words::{ShapedWordCache, WordLayoutOutcome};

#[allow(non_upper_case_globals)]
const kCGImageAlphaOnly: u32 = 7;

/// Loads each font in `bytes` as its own handle: the named instances of a
/// variable font (Regular, Bold, ...), the fonts of a collection, or the one
/// font of any other font file. Each handle comes with the face's descriptor,
/// which Core Text needs to fall back to the face.
///
/// Loading the data as a single font would offer only a variable font's
/// default instance and a collection's first font.
///
/// Faces without a family or PostScript name are skipped: font-kit's
/// `MemSource` reads both through Core Text accessors that panic when a name
/// is missing.
fn fonts_in_data(bytes: Cow<'static, [u8]>) -> Result<Vec<(Handle, AddedFace)>> {
    unsafe extern "C" {
        fn CTFontManagerCreateFontDescriptorsFromData(
            data: core_foundation::data::CFDataRef,
        ) -> CFArrayRef;
    }
    let data = CFData::from_arc(Arc::new(bytes));
    // SAFETY: `data` is a valid CFData. The function follows the Create Rule,
    // so the returned array is owned here and wrapped exactly once.
    let descriptors = unsafe {
        let array_ref = CTFontManagerCreateFontDescriptorsFromData(data.as_concrete_TypeRef());
        if array_ref.is_null() {
            return Err(anyhow!("Could not load font data."));
        }
        CFArray::<CTFontDescriptor>::wrap_under_create_rule(array_ref)
    };
    if descriptors.is_empty() {
        return Err(anyhow!("Font data contains no fonts."));
    }
    Ok(descriptors
        .iter()
        .filter_map(|descriptor| {
            let native_font = core_text::font::new_from_descriptor(&descriptor, 16.0);
            let Some(family) = native_font.get_string_by_name_key(CTFontNameSpecifier::Family)
            else {
                log::warn!("skipping an added font without a family name");
                return None;
            };
            if native_font
                .get_string_by_name_key(CTFontNameSpecifier::PostScript)
                .is_none()
            {
                log::warn!("skipping an added font in family {family:?} without a PostScript name");
                return None;
            }
            let added_face =
                AddedFace::new(CTFontDescriptor::clone(&descriptor), family, &native_font);
            // SAFETY: `native_font` is a valid Core Text font that keeps its own
            // reference to the font data.
            let font =
                unsafe { font_kit::loaders::core_text::Font::from_native_font(&native_font) };
            Some((Handle::from_native(&font), added_face))
        })
        .collect())
}

/// Apple text system using CoreText for font shaping.
pub struct AppleTextSystem {
    pub(crate) state: RwLock<AppleTextSystemState>,
    // Cached glyph measurement and drawing need not wait for line layout.
    pub(crate) sized_fonts: SizedFonts,
    pub(crate) shaped_words: ShapedWordCache,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct FontKey {
    font_family: SharedString,
    font_features: FontFeatures,
    font_fallbacks: Option<FontFallbacks>,
}

/// A loaded face with features and fallbacks.
#[derive(PartialEq, Eq, Hash)]
struct VariantKey {
    face: FontId,
    features: FontFeatures,
    fallbacks: Option<FontFallbacks>,
    /// Fallbacks can name faces the app added, so they are looked up again once there are more.
    added_faces: usize,
}

struct TabParagraphStyle(CFType);

// This contains only immutable CTParagraphStyle objects, which Core Text permits
// sharing across threads.
unsafe impl Send for TabParagraphStyle {}
unsafe impl Sync for TabParagraphStyle {}

#[derive(Clone)]
pub(crate) struct LoadedFont {
    pub(crate) font: FontKitFont,
    pub(crate) face_info: FontFaceInfo,
    pub(crate) metrics: font_kit::metrics::Metrics,
    pub(crate) has_custom_features: bool,
    weight_axis: Option<WeightAxis>,
    scales_linearly: OnceLock<bool>,
}

impl LoadedFont {
    pub(crate) fn scales_linearly(&self) -> bool {
        *self
            .scales_linearly
            .get_or_init(|| crate::shaped_words::font_scales_linearly(&self.font.native_font()))
    }
}

/// The source font, the size and the name of a font that Core Text chose.
type FallbackKey = (Option<FontId>, Pixels, String);

pub(crate) struct AppleTextSystemState {
    memory_source: MemSource,
    added_faces: Vec<AddedFace>,
    system_source: SystemSource,
    pub(crate) fonts: Vec<LoadedFont>,
    serialized_faces: FontDataCache<FontId>,
    font_selections: FxHashMap<Font, FontId>,
    font_ids_by_postscript_name: FxHashMap<String, FontId>,
    /// The fonts Core Text last chose for a source font, a size and a name, as a name alone can
    /// stand for more than one.
    fallback_ids: FxHashMap<FallbackKey, (CTFont, FontId)>,
    /// The faces of whole families, loaded without features and fallbacks.
    font_ids_by_font_key: FxHashMap<FontKey, SmallVec<[FontId; 4]>>,
    variants: FxHashMap<VariantKey, FontId>,
    /// The source face includes its features and fallbacks. The coordinate is clamped.
    variations: FxHashMap<(FontId, u64), FontId>,
    tab_paragraph_styles: FxHashMap<(FontId, Pixels), TabParagraphStyle>,
    shaped_runs: ShapedRunCache,
    missing_glyph_sink: Option<Arc<dyn MissingGlyphSink>>,
}

/// Share fonts across layout, measurement and drawing. Core Text rebuilds
/// its glyph advance cache for every new `CTFont`.
#[derive(Default)]
pub(crate) struct SizedFonts(RwLock<FxHashMap<(FontId, u32), CTFont>>);

/// Font sizes can animate, so the cache is cleared rather than left to grow.
pub(crate) const MAX_SIZED_FONTS: usize = 256;

/// Sentinel size bits used for unit-em entries of linearly scalable fonts.
pub(crate) const LINEAR_CACHE_SIZE_BITS: u32 = 0;

/// Minimum font size eligible for unit-em linear cache normalization.
pub(crate) const MIN_LINEAR_FONT_SIZE: f32 = 1.0;

/// Shaped ASCII font runs, shared by the lines they appear in. Highlighted code repeats most of
/// its runs, and an edited line keeps all but one.
///
/// Runs unused while a whole generation fills up are dropped with the previous generation.
#[derive(Default)]
struct ShapedRunCache {
    current: ShapedRunGeneration,
    previous: ShapedRunGeneration,
}

#[derive(Default)]
struct ShapedRunGeneration {
    /// Runs by font and cache size key (`LINEAR_CACHE_SIZE_BITS` for unit-em linear fonts, or
    /// exact size bits otherwise), then by text. `None` marks a run that depends on its line.
    runs: FxHashMap<(FontId, u32), FxHashMap<Box<str>, Option<ShapedFontRun>>>,
    text_len: usize,
}

/// How much text a generation of [`ShapedRunCache`] holds, about 700 KiB with its glyphs.
const MAX_SHAPED_RUN_TEXT: usize = 16 * 1024;

/// Longer lines are always shaped whole, so that a single line can't fill the cache.
const MAX_LINE_FROM_SHAPED_RUNS: usize = MAX_SHAPED_RUN_TEXT / 4;

/// A font run of an ASCII line.
#[derive(Clone, Copy)]
struct AsciiRun<'a> {
    text: &'a str,
    font_id: FontId,
    font_size: Pixels,
    scales_linearly: bool,
}

/// The glyphs of a font run, with positions and indices relative to its start.
struct ShapedFontRun {
    glyphs: Box<[ShapedRunGlyph]>,
    width: CGFloat,
}

struct ShapedRunGlyph {
    id: CGGlyph,
    index: u16,
    is_emoji: bool,
    position: CGPoint,
}

impl ShapedRunCache {
    /// Marks the run as used. Returns whether it is cached.
    fn touch(&mut self, run: &AsciiRun) -> bool {
        let font = run.cache_key();
        if self.get(run).is_some() {
            return true;
        }
        let Some((text, shaped)) = self
            .previous
            .runs
            .get_mut(&font)
            .and_then(|runs| runs.remove_entry(run.text))
        else {
            return false;
        };
        self.insert(font, text, shaped);
        true
    }

    fn insert(&mut self, font: (FontId, u32), text: Box<str>, shaped: Option<ShapedFontRun>) {
        let text_len = text.len();
        let replaced = self
            .current
            .runs
            .entry(font)
            .or_default()
            .insert(text, shaped);
        if replaced.is_none() {
            self.current.text_len += text_len;
        }
    }

    fn get(&self, run: &AsciiRun) -> Option<&Option<ShapedFontRun>> {
        self.current.runs.get(&run.cache_key())?.get(run.text)
    }

    /// Makes room for another line. The runs of a line are never dropped while it is laid out.
    fn start_line(&mut self) {
        if self.current.text_len >= MAX_SHAPED_RUN_TEXT {
            self.previous = std::mem::take(&mut self.current);
        }
    }
}

impl AsciiRun<'_> {
    #[inline]
    fn uses_linear_cache(&self) -> bool {
        self.scales_linearly && f32::from(self.font_size) >= MIN_LINEAR_FONT_SIZE
    }

    #[inline]
    fn cache_key(&self) -> (FontId, u32) {
        if self.uses_linear_cache() {
            (self.font_id, LINEAR_CACHE_SIZE_BITS)
        } else {
            (self.font_id, f32::from(self.font_size).to_bits())
        }
    }
}

impl AppleTextSystem {
    /// Create a new AppleTextSystem.
    pub fn new() -> Self {
        Self {
            state: RwLock::new(AppleTextSystemState {
                memory_source: MemSource::empty(),
                added_faces: Vec::new(),
                system_source: SystemSource::new(),
                fonts: Vec::new(),
                serialized_faces: FontDataCache::default(),
                font_selections: FxHashMap::default(),
                font_ids_by_postscript_name: FxHashMap::default(),
                fallback_ids: FxHashMap::default(),
                font_ids_by_font_key: FxHashMap::default(),
                variants: FxHashMap::default(),
                variations: FxHashMap::default(),
                tab_paragraph_styles: FxHashMap::default(),
                shaped_runs: ShapedRunCache::default(),
                missing_glyph_sink: None,
            }),
            sized_fonts: SizedFonts::default(),
            shaped_words: ShapedWordCache::default(),
        }
    }
}

impl Default for AppleTextSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl PlatformTextSystem for AppleTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.state.write().add_fonts(fonts)
    }

    fn all_font_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        let collection = core_text::font_collection::create_for_all_families();
        // NOTE: We intentionally avoid using `collection.get_descriptors()` here because
        // it has a memory leak bug in core-text v21.0.0. The upstream code uses
        // `wrap_under_get_rule` but `CTFontCollectionCreateMatchingFontDescriptors`
        // follows the Create Rule (caller owns the result), so it should use
        // `wrap_under_create_rule`. We call the function directly with correct memory management.
        unsafe extern "C" {
            fn CTFontCollectionCreateMatchingFontDescriptors(
                collection: CTFontCollectionRef,
            ) -> CFArrayRef;
        }
        let descriptors: Option<CFArray<CTFontDescriptor>> = unsafe {
            let array_ref =
                CTFontCollectionCreateMatchingFontDescriptors(collection.as_concrete_TypeRef());
            if array_ref.is_null() {
                None
            } else {
                Some(CFArray::wrap_under_create_rule(array_ref))
            }
        };
        let Some(descriptors) = descriptors else {
            return names;
        };
        for descriptor in descriptors.into_iter() {
            names.extend(lenient_font_attributes::family_name(&descriptor));
        }
        if let Ok(fonts_in_memory) = self.state.read().memory_source.all_families() {
            names.extend(fonts_in_memory);
        }
        names
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let lock = self.state.upgradable_read();
        if let Some(font_id) = lock.font_selections.get(font) {
            Ok(*font_id)
        } else {
            let mut lock = RwLockUpgradableReadGuard::upgrade(lock);
            let family_key = FontKey {
                font_family: font.family.clone(),
                font_features: FontFeatures::default(),
                font_fallbacks: None,
            };
            let candidates = if let Some(font_ids) = lock.font_ids_by_font_key.get(&family_key) {
                font_ids.as_slice()
            } else {
                let font_ids = lock.load_family(&font.family)?;
                lock.font_ids_by_font_key
                    .insert(family_key.clone(), font_ids);
                lock.font_ids_by_font_key[&family_key].as_ref()
            };

            let candidate_properties = candidates
                .iter()
                .map(|font_id| font_properties(&lock.fonts[font_id.0].font))
                .collect::<SmallVec<[_; 4]>>();

            let ix = font_kit::matching::find_best_match(
                &candidate_properties,
                &font_kit::properties::Properties {
                    style: fontkit_style(font.style),
                    weight: fontkit_weight(font.weight),
                    stretch: Default::default(),
                },
            )?;

            let font_id = candidates[ix];
            let font_id = lock.variant(font_id, font)?;
            let font_id = lock.instance_for_weight(font_id, font.weight);
            lock.font_selections.insert(font.clone(), font_id);
            Ok(font_id)
        }
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        font_kit_metrics_to_metrics(self.state.read().fonts[font_id.0].font.metrics())
    }

    fn generic_font_family(&self, family: GenericFontFamily) -> Option<SharedString> {
        let family = match family {
            GenericFontFamily::Serif => "Times New Roman",
            GenericFontFamily::SansSerif => "Helvetica",
            GenericFontFamily::Monospace => "Menlo",
            GenericFontFamily::Cursive => "Snell Roundhand",
            GenericFontFamily::Fantasy => "Papyrus",
        };
        Some(family.into())
    }

    fn font_data(&self, font_id: FontId) -> Option<FontData> {
        let state = self.state.read();
        if let Some(data) = state.serialized_faces.get(&font_id) {
            return Some(FontData { data, index: 0 });
        }
        let font = state.fonts.get(font_id.0)?.font.native_font();
        drop(state);
        let bytes = serialize_face(&font)?;
        let data = self.state.write().serialized_faces.insert(font_id, bytes);
        Some(FontData { data, index: 0 })
    }

    fn fallback_font(
        &self,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        let lock = self.state.upgradable_read();
        let font = lock.fonts.get(font_id.0)?.font.native_font();
        // A face can have several IDs for different feature and fallback settings.
        let excluded_names = std::iter::once(&font_id)
            .chain(excluded)
            .filter_map(|id| lock.fonts.get(id.0)?.font.postscript_name())
            .collect::<SmallVec<[_; 4]>>();
        let (fallback, fallback_name) = find_fallback(&font, character, |candidate| {
            let candidate = candidate.get_string_by_name_key(CTFontNameSpecifier::PostScript)?;
            if candidate == LAST_RESORT_POSTSCRIPT_NAME || excluded_names.contains(&candidate) {
                return None;
            }
            Some(candidate)
        })?;
        if let Some(id) = lock.font_ids_by_postscript_name.get(&fallback_name) {
            return Some(*id);
        }
        Some(RwLockUpgradableReadGuard::upgrade(lock).id_for_native_font(&fallback))
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        Ok(bounds_from_rect(
            self.state.read().fonts[font_id.0]
                .font
                .typographic_bounds(glyph_id.0)?,
        ))
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.state.read().advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.state.read().glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let _ = CGGlyph::try_from(params.glyph_id.0)
            .map_err(|_| anyhow::anyhow!("glyph id {} exceeds u16 range", params.glyph_id.0))?;
        Ok(self.raster_bounds(params))
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.draw_glyph(params, raster_bounds)
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.state.write().missing_glyph_sink = sink;
    }

    fn layout_line(&self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        AppleTextSystemState::layout_line(
            &self.state,
            text,
            font_size,
            font_runs,
            &self.sized_fonts,
            Some(&self.shaped_words),
        )
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        TextRenderingMode::Grayscale
    }

    #[cfg(target_os = "macos")]
    fn glyph_dilation_for_color(&self, color: Hsla) -> u8 {
        // When font smoothing is enabled, CoreGraphics thickens glyph strokes by an amount that
        // depends on the foreground color's luminance. We replicate the logic used by CoreGraphics
        // to select between the different levels of dilation.
        if !font_smoothing_allowed_by_user() {
            return 0;
        }
        let rgba: Rgba = color.into();
        let luminance = 0.2126 * rgba.r + 0.7152 * rgba.g + 0.0722 * rgba.b;
        let level = ((4.0 * luminance) + 0.5).floor() as i32;
        level.clamp(0, 4) as u8
    }
}

#[cfg(target_os = "macos")]
fn font_smoothing_allowed_by_user() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        use core_foundation_sys::preferences::{
            CFPreferencesCopyAppValue, kCFPreferencesCurrentApplication,
        };

        let key = CFString::new("AppleFontSmoothing");
        let value_ref = unsafe {
            CFPreferencesCopyAppValue(key.as_concrete_TypeRef(), kCFPreferencesCurrentApplication)
        };
        if value_ref.is_null() {
            return true;
        }
        let value = unsafe { CFType::wrap_under_create_rule(value_ref) };
        let Some(number) = value.downcast_into::<CFNumber>() else {
            return true;
        };
        // Only an explicit value of `0` means that font smoothing is disabled.
        number.to_i64() != Some(0)
    })
}

impl AppleTextSystemState {
    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        let mut handles = Vec::new();
        let mut added_faces = Vec::new();
        let mut families = FxHashSet::default();
        for bytes in fonts {
            for (handle, added_face) in fonts_in_data(bytes)? {
                families.insert(added_face.family.clone());
                handles.push(handle);
                added_faces.push(added_face);
            }
        }
        if handles.is_empty() {
            return Ok(());
        }
        self.memory_source.add_fonts(handles.into_iter())?;
        self.added_faces.extend(added_faces);
        self.font_selections
            .retain(|font, _| font.fallbacks.is_none() && !families.contains(font.family.as_str()));
        self.font_ids_by_font_key.retain(|key, _| {
            key.font_fallbacks.is_none() && !families.contains(key.font_family.as_str())
        });
        Ok(())
    }

    fn load_family(&mut self, name: &str) -> Result<SmallVec<[FontId; 4]>> {
        let name = gpui::font_name_with_fallbacks(name, ".AppleSystemUIFont");

        let mut font_ids = SmallVec::new();
        let mut postscript_names_seen = FxHashSet::default();
        let (family, added) = match self.memory_source.select_family_by_name(name) {
            Ok(family) => (family, true),
            Err(_) => (self.system_source.select_family_by_name(name)?, false),
        };
        for font in family.fonts() {
            let mut font = font.load()?;

            apply_features_and_fallbacks(&mut font, &FontFeatures::default(), None, &[])?;
            let native_font = font.native_font();
            let full_name = native_font.get_string_by_name_key(CTFontNameSpecifier::Full);
            let postscript_name =
                native_font.get_string_by_name_key(CTFontNameSpecifier::PostScript);
            // This block contains a precautionary fix to guard against loading fonts
            // that might cause panics due to `.unwrap()`s up the chain.
            {
                // We use the 'm' character for text measurements in various spots
                // (e.g., the editor). However, at time of writing some of those usages
                // will panic if the font has no 'm' glyph.
                //
                // Therefore, we check up front that the font has the necessary glyph.
                let has_m_glyph = font.glyph_for_char('m').is_some();

                // HACK: The 'Segoe Fluent Icons' font does not have an 'm' glyph,
                // but we need to be able to load it for rendering Windows icons in
                // the Storybook (on macOS).
                let is_segoe_fluent_icons = full_name.as_deref() == Some("Segoe Fluent Icons");

                if !has_m_glyph && !is_segoe_fluent_icons {
                    // I spent far too long trying to track down why a font missing the 'm'
                    // character wasn't loading. This log statement will hopefully save
                    // someone else from suffering the same fate.
                    log::warn!("font {full_name:?} has no 'm' character and was not loaded");
                    continue;
                }
            }

            // font.properties() expects all four traits to be present and numeric.
            if !has_required_font_traits(&native_font.all_traits()) {
                log::error!(
                    "Failed to read traits for font {full_name:?} (PostScript name {postscript_name:?})"
                );
                continue;
            }

            let Some(postscript_name) = postscript_name else {
                log::warn!(
                    "font {full_name:?} in family {name:?} has no PostScript name; skipping"
                );
                continue;
            };
            // Dedup is scoped to this single `load_family` call (issue #55472).
            // The same family can be reloaded later, after `add_fonts`; a global
            // check against `font_ids_by_postscript_name` would skip every
            // already-registered font and leave the second call's `font_ids` empty.
            if !postscript_names_seen.insert(postscript_name.clone()) {
                log::warn!(
                    "skipping duplicate font {full_name:?} with PostScript name \
                     {postscript_name:?} in family {name:?}",
                );
                continue;
            }
            let font_id = FontId(self.fonts.len());
            font_ids.push(font_id);
            // Only app-added fonts use CSS weights as axis coordinates. Installed
            // fonts keep their named instances: SF's Ultralight is at 31, not 100.
            let weight_axis = if added {
                WeightAxis::of(&native_font)
            } else {
                None
            };
            self.font_ids_by_postscript_name
                .insert(postscript_name, font_id);
            self.fonts.push(LoadedFont {
                face_info: font_face_info(&font),
                metrics: font.metrics(),
                font,
                has_custom_features: false,
                weight_axis,
                scales_linearly: OnceLock::new(),
            });
        }
        Ok(font_ids)
    }

    /// The loaded `face` with the features and fallbacks of `font`. Loading a whole family again
    /// for them would take milliseconds, and an app often uses them for one of its faces only.
    fn variant(&mut self, face: FontId, font: &Font) -> Result<FontId> {
        if font.features == FontFeatures::default() && font.fallbacks.is_none() {
            return Ok(face);
        }
        let key = VariantKey {
            face,
            features: font.features.clone(),
            fallbacks: font.fallbacks.clone(),
            added_faces: self.added_faces.len(),
        };
        if let Some(font_id) = self.variants.get(&key) {
            return Ok(*font_id);
        }
        let mut loaded = self.fonts[face.0].clone();
        loaded.has_custom_features = font.features != FontFeatures::default();
        apply_features_and_fallbacks(
            &mut loaded.font,
            &font.features,
            font.fallbacks.as_ref(),
            &self.added_faces,
        )?;
        let font_id = FontId(self.fonts.len());
        if let Some(name) = loaded.font.postscript_name() {
            self.font_ids_by_postscript_name.insert(name, font_id);
        }
        self.fonts.push(loaded);
        self.variants.insert(key, font_id);
        Ok(font_id)
    }

    fn instance_for_weight(&mut self, font_id: FontId, weight: FontWeight) -> FontId {
        let Some(axis) = self.fonts[font_id.0]
            .weight_axis
            .and_then(|axis| axis.at_weight(weight))
        else {
            return font_id;
        };
        *self
            .variations
            .entry((font_id, axis.current.to_bits()))
            .or_insert_with(|| {
                let id = FontId(self.fonts.len());
                let source = &self.fonts[font_id.0];
                let font = axis.apply(&source.font);
                self.fonts.push(LoadedFont {
                    metrics: font.metrics(),
                    font,
                    face_info: source.face_info.clone(),
                    has_custom_features: source.has_custom_features,
                    weight_axis: Some(axis),
                    scales_linearly: OnceLock::new(),
                });
                id
            })
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        Ok(size_from_vector2f(
            self.fonts[font_id.0].font.advance(glyph_id.0)?,
        ))
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.fonts[font_id.0].font.glyph_for_char(ch).map(GlyphId)
    }

    /// The ID of a font Core Text shaped a run with. Fonts without a PostScript name share an ID,
    /// as GPUI has no other name to tell them apart by.
    fn id_for_native_font(&mut self, requested_font: &CTFont) -> FontId {
        // Fonts with an optical size axis can share a name at one size and have two at another. The
        // name of the font we keep tells them apart, and is the same for every requested size.
        let native_font = requested_font.clone_with_font_size(16.0);
        let postscript_name = native_font
            .get_string_by_name_key(CTFontNameSpecifier::PostScript)
            .unwrap_or_default();
        if let Some(font_id) = self.font_ids_by_postscript_name.get(&postscript_name) {
            *font_id
        } else {
            let font_id = FontId(self.fonts.len());
            self.font_ids_by_postscript_name
                .insert(postscript_name, font_id);
            // SAFETY: a valid Core Text font; font-kit keeps its own reference.
            let font =
                unsafe { font_kit::loaders::core_text::Font::from_native_font(&native_font) };
            self.fonts.push(LoadedFont {
                face_info: font_face_info(&font),
                metrics: font.metrics(),
                font,
                has_custom_features: false,
                weight_axis: None,
                scales_linearly: OnceLock::new(),
            });
            font_id
        }
    }

    /// The ID of a font that Core Text already chose for the same source font, size and name.
    fn known_fallback(&self, key: &FallbackKey, font: &CTFont) -> Option<FontId> {
        let (known, font_id) = self.fallback_ids.get(key)?;
        (known == font).then_some(*font_id)
    }

    /// Remembers the ID of a font that Core Text chose. Threads that meet a new font at the same
    /// time get one ID.
    fn id_for_fallback(&mut self, key: FallbackKey, font: CTFont) -> FontId {
        if let Some(font_id) = self.known_fallback(&key, &font) {
            return font_id;
        }
        let font_id = self.id_for_native_font(&font);
        // Font sizes can animate, as for `sized_fonts`.
        if self.fallback_ids.len() >= MAX_SIZED_FONTS && !self.fallback_ids.contains_key(&key) {
            self.fallback_ids.clear();
        }
        self.fallback_ids.insert(key, (font, font_id));
        font_id
    }

    /// Resolves a Core Text fallback `CTFont` to its `FontId` and whether it is `LastResort`.
    pub(crate) fn resolve_fallback_font(
        state: &RwLock<Self>,
        fonts: &mut RwLockReadGuard<'_, Self>,
        source_font: Option<FontId>,
        font_size: Pixels,
        font: CTFont,
    ) -> (FontId, bool) {
        let name = font
            .get_string_by_name_key(CTFontNameSpecifier::PostScript)
            .unwrap_or_default();
        let is_last_resort = name == LAST_RESORT_POSTSCRIPT_NAME;
        let key = (source_font, font_size, name);
        let font_id = match fonts.known_fallback(&key, &font) {
            Some(font_id) => font_id,
            None => RwLockReadGuard::unlocked(fonts, || state.write().id_for_fallback(key, font)),
        };
        (font_id, is_last_resort)
    }

    fn fallback_font_class(&self, font_id: FontId) -> FallbackFontClass {
        self.fonts[font_id.0].face_info.fallback_class()
    }

    fn is_color_glyph(&self, font_id: FontId, glyph_id: GlyphId) -> bool {
        self.fonts
            .get(font_id.0)
            .is_some_and(|loaded| loaded.face_info.is_color_glyph(glyph_id))
    }
}

/// Maximum width or height of a rasterized glyph bitmap in device pixels, matching
/// `system_symbol`, `gpui_renderer_wgpu`, and `gpui_platform_windows`.
const MAX_GLYPH_DIM: i32 = 4096;

/// Converts scaled glyph device-pixel bounds, expands by 1 pixel on each side for antialiasing,
/// and rejects non-finite, inverted, overflowing, or oversized dimensions.
fn checked_raster_bounds(
    left: CGFloat,
    top: CGFloat,
    right: CGFloat,
    bottom: CGFloat,
    subpixel_variant: gpui::Point<u8>,
) -> Option<Bounds<DevicePixels>> {
    if !left.is_finite()
        || !top.is_finite()
        || !right.is_finite()
        || !bottom.is_finite()
        || right < left
        || bottom < top
    {
        return None;
    }
    let left = checked_f64_to_i32(left.floor())?.checked_sub(1)?;
    let top = checked_f64_to_i32(top.floor())?.checked_sub(1)?;
    let right = checked_f64_to_i32(right.ceil())?.checked_add(1)?;
    let bottom = checked_f64_to_i32(bottom.ceil())?.checked_add(1)?;
    let width = right.checked_sub(left)?;
    let height = bottom.checked_sub(top)?;
    if width <= 0 || height <= 0 {
        return None;
    }
    let pad_x = i32::from(subpixel_variant.x > 0);
    let pad_y = i32::from(subpixel_variant.y > 0);
    if width.checked_add(pad_x)? > MAX_GLYPH_DIM || height.checked_add(pad_y)? > MAX_GLYPH_DIM {
        return None;
    }
    left.checked_neg()?;
    top.checked_add(height)?;
    Some(Bounds {
        origin: point(DevicePixels(left), DevicePixels(top)),
        size: gpui::size(DevicePixels(width), DevicePixels(height)),
    })
}

fn checked_f64_to_i32(value: CGFloat) -> Option<i32> {
    (value.is_finite() && value >= f64::from(i32::MIN) && value <= f64::from(i32::MAX))
        .then_some(value as i32)
}

impl AppleTextSystem {
    fn raster_bounds(&self, params: &RenderGlyphParams) -> Bounds<DevicePixels> {
        let font_size = f32::from(params.font_size);
        if !font_size.is_finite()
            || font_size <= 0.0
            || !params.scale_factor.is_finite()
            || params.scale_factor <= 0.0
        {
            return Bounds::default();
        }
        let Ok(glyph_id) = CGGlyph::try_from(params.glyph_id.0) else {
            return Bounds::default();
        };
        // Optical sizing changes the outline, so measure the font we draw rather
        // than scaling the bounds of the base font.
        let Some(rect) = self.sized_fonts.try_with(
            params.font_id,
            params.font_size,
            || {
                self.state
                    .read()
                    .fonts
                    .get(params.font_id.0)
                    .map(|loaded| loaded.font.native_font())
            },
            |font| font.get_bounding_rects_for_glyphs(kCTFontOrientationDefault, &[glyph_id]),
        ) else {
            return Bounds::default();
        };
        // Color layers can draw ink even when the base glyph has no outline.
        if !params.is_emoji && rect.size.width == 0.0 && rect.size.height == 0.0 {
            return Bounds::default();
        }
        // Core Text's y axis points up. Flip it, round outward in device pixels,
        // and leave one pixel on each side for antialiasing.
        let scale = CGFloat::from(params.scale_factor);
        let rect = self.include_color_layers(rect, params);
        let left = rect.origin.x * scale;
        let top = -(rect.origin.y + rect.size.height) * scale;
        let right = (rect.origin.x + rect.size.width) * scale;
        let bottom = -rect.origin.y * scale;
        checked_raster_bounds(left, top, right, bottom, params.subpixel_variant).unwrap_or_default()
    }

    /// Core Text measures only the base glyph of a `COLR` glyph, which its color layers can extend
    /// past, so take the bounds of the whole font.
    fn include_color_layers(&self, rect: CGRect, params: &RenderGlyphParams) -> CGRect {
        if !params.is_emoji {
            return rect;
        }
        let Some(all) = self.sized_fonts.try_with(
            params.font_id,
            params.font_size,
            || {
                self.state
                    .read()
                    .fonts
                    .get(params.font_id.0)
                    .map(|loaded| loaded.font.native_font())
            },
            |font| {
                font.get_font_table(u32::from_be_bytes(*b"COLR"))
                    .map(|_| font.bounding_box())
            },
        ) else {
            return rect;
        };
        let Some(all) = all else {
            return rect;
        };
        if !all.origin.x.is_finite()
            || !all.origin.y.is_finite()
            || !all.size.width.is_finite()
            || !all.size.height.is_finite()
            || all.size.width < 0.0
            || all.size.height < 0.0
        {
            return rect;
        }
        let left = rect.origin.x.min(all.origin.x);
        let bottom = rect.origin.y.min(all.origin.y);
        let right = (rect.origin.x + rect.size.width).max(all.origin.x + all.size.width);
        let top = (rect.origin.y + rect.size.height).max(all.origin.y + all.size.height);
        CGRect::new(
            &CGPoint::new(left, bottom),
            &CGSize::new(right - left, top - bottom),
        )
    }

    fn draw_glyph(
        &self,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        let font_size = f32::from(params.font_size);
        anyhow::ensure!(
            font_size.is_finite() && font_size > 0.0,
            "glyph font size must be finite and positive"
        );
        anyhow::ensure!(
            params.scale_factor.is_finite() && params.scale_factor > 0.0,
            "glyph scale factor must be finite and positive"
        );
        let glyph_id = CGGlyph::try_from(params.glyph_id.0)
            .map_err(|_| anyhow::anyhow!("glyph id {} exceeds u16 range", params.glyph_id.0))?;
        if glyph_bounds.size.width.0 <= 0 || glyph_bounds.size.height.0 <= 0 {
            anyhow::bail!("glyph bounds are empty");
        }
        // Add an extra pixel when the subpixel variant isn't zero to make room for anti-aliasing.
        let width_px = glyph_bounds
            .size
            .width
            .0
            .checked_add(i32::from(params.subpixel_variant.x > 0))
            .context("glyph bitmap width overflowed")?;
        let height_px = glyph_bounds
            .size
            .height
            .0
            .checked_add(i32::from(params.subpixel_variant.y > 0))
            .context("glyph bitmap height overflowed")?;
        anyhow::ensure!(
            width_px <= MAX_GLYPH_DIM && height_px <= MAX_GLYPH_DIM,
            "glyph bitmap size ({width_px}x{height_px}) exceeds maximum dimension {MAX_GLYPH_DIM}"
        );
        let bitmap_size = gpui::size(DevicePixels(width_px), DevicePixels(height_px));

        let width = width_px as usize;
        let height = height_px as usize;
        let pixel_size = if params.is_emoji { 4 } else { 1 };
        let stride = width
            .checked_mul(pixel_size)
            .context("glyph bitmap stride overflowed")?;
        let byte_len = stride
            .checked_mul(height)
            .context("glyph bitmap byte length overflowed")?;

        let subpixel_shift = params
            .subpixel_variant
            .map(|v| v as f32 / SUBPIXEL_VARIANTS_X as f32);
        // Core Graphics snaps color bitmaps to whole pixels. When the bottom edge falls
        // halfway, it rounds up for text drawn above the origin and down at the origin.
        // Lift the baseline a little so a cached glyph lands where a line of text would.
        let lift = if params.is_emoji {
            1. / (1024. * params.scale_factor as CGFloat)
        } else {
            0.
        };
        let glyph_position = CGPoint::new(
            (subpixel_shift.x / params.scale_factor) as CGFloat,
            (subpixel_shift.y / params.scale_factor) as CGFloat + lift,
        );
        anyhow::ensure!(
            glyph_position.x.is_finite() && glyph_position.y.is_finite(),
            "glyph subpixel offset is not finite"
        );

        let sized_font = self
            .sized_fonts
            .try_with(
                params.font_id,
                params.font_size,
                || {
                    self.state
                        .read()
                        .fonts
                        .get(params.font_id.0)
                        .map(|loaded| loaded.font.native_font())
                },
                CTFont::clone,
            )
            .context("invalid font id")?;

        let draw = |cx: CGContext| {
            // Map Core Text's baseline into the top-left-based raster bounds.
            cx.translate(
                -f64::from(glyph_bounds.origin.x.0),
                f64::from(glyph_bounds.origin.y.0) + f64::from(glyph_bounds.size.height.0),
            );
            cx.scale(
                params.scale_factor as CGFloat,
                params.scale_factor as CGFloat,
            );

            if params.dilation == UNSMOOTHED_GLYPH {
                cx.set_should_smooth_fonts(false);
                cx.set_gray_fill_color(0.0, 1.0);
            } else if cfg!(target_os = "macos") && params.dilation > 0 {
                let luminance = params.dilation as f64 * 0.25;
                cx.set_should_smooth_fonts(true);
                cx.set_gray_fill_color(luminance, 1.0);
            } else {
                cx.set_gray_fill_color(0.0, 1.0);
            }
            sized_font.draw_glyphs(&[glyph_id], &[glyph_position], cx);
        };

        // Keep a small, independent bitmap per format on each rasterizing thread.
        // Core Graphics owns the storage, released with the thread-local context.
        const SIDE: usize = 128;
        thread_local! {
            static MASK: std::cell::RefCell<CGContext> = std::cell::RefCell::new(glyph_context(None, SIDE, SIDE, false));
            static COLOR: std::cell::RefCell<CGContext> = std::cell::RefCell::new(glyph_context(None, SIDE, SIDE, true));
        }
        let mut bytes = if width <= SIDE && height <= SIDE {
            let scratch = if params.is_emoji { &COLOR } else { &MASK };
            scratch.with_borrow_mut(|cx| {
                let row = SIDE * pixel_size;
                let offset = (SIDE - height) * row;
                // The origin is at the bottom left, but the first row is at the top.
                for line in cx.data()[offset..].chunks_exact_mut(row) {
                    line[..stride].fill(0);
                }
                cx.save();
                draw(cx.clone());
                cx.restore();
                let mut bytes = Vec::with_capacity(byte_len);
                for line in cx.data()[offset..].chunks_exact(row) {
                    bytes.extend_from_slice(&line[..stride]);
                }
                bytes
            })
        } else {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(byte_len)
                .context("allocating glyph bitmap")?;
            bytes.resize(byte_len, 0);
            draw(glyph_context(
                Some(&mut bytes),
                width,
                height,
                params.is_emoji,
            ));
            bytes
        };

        if params.is_emoji {
            // Convert from RGBA with premultiplied alpha to BGRA with straight alpha.
            for pixel in bytes.chunks_exact_mut(4) {
                swap_rgba_pa_to_bgra(pixel);
            }
        }

        Ok((bitmap_size, bytes))
    }
}

fn glyph_context(bytes: Option<&mut [u8]>, width: usize, height: usize, color: bool) -> CGContext {
    let (space, alpha, stride) = if color {
        (
            CGColorSpace::create_device_rgb(),
            kCGImageAlphaPremultipliedLast,
            4 * width,
        )
    } else {
        (CGColorSpace::create_device_gray(), kCGImageAlphaOnly, width)
    };
    let cx = CGContext::create_bitmap_context(
        bytes.map(|b| b.as_mut_ptr().cast()),
        width,
        height,
        8,
        stride,
        &space,
        alpha,
    );
    cx.set_text_drawing_mode(CGTextDrawingMode::CGTextFill);
    cx.set_allows_antialiasing(true);
    cx.set_should_antialias(true);
    cx.set_allows_font_subpixel_positioning(true);
    cx.set_should_subpixel_position_fonts(true);
    cx.set_allows_font_subpixel_quantization(false);
    cx.set_should_subpixel_quantize_fonts(false);

    cx
}

impl SizedFonts {
    pub(crate) fn get(
        &self,
        font_id: FontId,
        size: Pixels,
        base_font: impl FnOnce() -> CTFont,
    ) -> CTFont {
        self.with(font_id, size, base_font, CTFont::clone)
    }

    fn with<R>(
        &self,
        font_id: FontId,
        size: Pixels,
        base_font: impl FnOnce() -> CTFont,
        f: impl FnOnce(&CTFont) -> R,
    ) -> R {
        self.try_with(font_id, size, || Some(base_font()), f)
            .expect("base font exists")
    }

    fn try_with<R>(
        &self,
        font_id: FontId,
        size: Pixels,
        base_font: impl FnOnce() -> Option<CTFont>,
        f: impl FnOnce(&CTFont) -> R,
    ) -> Option<R> {
        let key = (font_id, f32::from(size).to_bits());
        let cached = self.0.read().get(&key).cloned();
        if let Some(font) = cached {
            return Some(f(&font));
        }
        // Layout already holds the state lock. Never acquire it from inside
        // the cache lock when resolving a fallback face for rasterization.
        let base = base_font()?;
        let font = {
            let mut fonts = self.0.write();
            if let Some(font) = fonts.get(&key) {
                font.clone()
            } else {
                if fonts.len() >= MAX_SIZED_FONTS {
                    fonts.clear();
                }
                let font = base.clone_with_font_size(size.into());
                fonts.insert(key, font.clone());
                font
            }
        };
        Some(f(&font))
    }
}

impl AppleTextSystemState {
    /// Assembles an ASCII line of several font runs from the runs shaped for earlier lines.
    ///
    /// Core Text gives the same glyphs either way: `layout_line` alternates the font size, so
    /// adjacent runs are never joined or kerned, and ASCII needs no reordering. Returns `None` if
    /// the line is long or has tabs or characters its fonts lack.
    fn layout_line_from_shaped_runs(
        state: &RwLock<Self>,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        sized_fonts: &SizedFonts,
    ) -> Option<LineLayout> {
        if font_runs.len() < 2
            || text.len() > MAX_LINE_FROM_SHAPED_RUNS
            || font_runs.iter().map(|run| run.len).sum::<usize>() != text.len()
            || text.bytes().any(|byte| byte.is_ascii_control())
        {
            return None;
        }
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;
        let mut line_runs = SmallVec::<[AsciiRun; 16]>::new();
        {
            let state = state.read();
            let mut rest = text;
            for run in font_runs {
                let loaded = &state.fonts[run.font_id.0];
                let metrics = &loaded.metrics;
                let font_scale = if metrics.units_per_em > 0 {
                    f32::from(font_size) / metrics.units_per_em as f32
                } else {
                    0.0
                };
                max_ascent = max_ascent.max(metrics.ascent * font_scale);
                max_descent = max_descent.max(-metrics.descent * font_scale);
                if run.len == 0 {
                    continue;
                }
                let run_text;
                (run_text, rest) = rest.split_at(run.len);
                line_runs.push(AsciiRun {
                    text: run_text,
                    font_id: run.font_id,
                    font_size: if line_runs.len() % 2 == 1 {
                        px(f32::from(font_size).next_up())
                    } else {
                        font_size
                    },
                    scales_linearly: loaded.scales_linearly(),
                });
            }
            // Cached runs need no cache mutation while the generation has room.
            if state.shaped_runs.current.text_len < MAX_SHAPED_RUN_TEXT {
                let mut resolved = SmallVec::<[_; 16]>::new();
                let mut all_cached = true;
                for run in &line_runs {
                    if let Some(shaped) = state.shaped_runs.get(run) {
                        resolved.push((run, shaped));
                    } else {
                        all_cached = false;
                        break;
                    }
                }
                if all_cached {
                    return Self::line_layout_from_resolved(
                        &resolved,
                        font_size,
                        max_ascent,
                        max_descent,
                        text.len(),
                    );
                }
            }
        }

        let missing_runs: SmallVec<[AsciiRun<'_>; 16]> = {
            let mut state = state.write();
            state.shaped_runs.start_line();
            let mut first_missing = None;
            for (ix, run) in line_runs.iter().enumerate() {
                if state.shaped_runs.get(run).is_none() {
                    first_missing = Some(ix);
                    break;
                }
            }
            let Some(ix) = first_missing else {
                let mut resolved = SmallVec::<[_; 16]>::new();
                for run in &line_runs {
                    resolved.push((run, state.shaped_runs.get(run)?));
                }
                return Self::line_layout_from_resolved(
                    &resolved,
                    font_size,
                    max_ascent,
                    max_descent,
                    text.len(),
                );
            };

            let mut missing = SmallVec::<[AsciiRun<'_>; 16]>::new();
            for &run in &line_runs[ix..] {
                if state.shaped_runs.touch(&run) {
                    continue;
                }
                let key = run.cache_key();
                if !missing
                    .iter()
                    .any(|existing| existing.cache_key() == key && existing.text == run.text)
                {
                    missing.push(run);
                }
            }
            if missing.is_empty() {
                let mut resolved = SmallVec::<[_; 16]>::new();
                for run in &line_runs {
                    resolved.push((run, state.shaped_runs.get(run)?));
                }
                return Self::line_layout_from_resolved(
                    &resolved,
                    font_size,
                    max_ascent,
                    max_descent,
                    text.len(),
                );
            }
            missing
        };

        // Pack deduplicated missing runs into as few `CTLine`s as possible while ensuring no two
        // adjacent runs in the same `CTLine` share `(font_id, shaping_size)` so Core Text never
        // merges or kerns across them. Linearly scalable runs can freely alternate between
        // `font_size` and `font_size.next_up()` so they always fit in one batch.
        let mut batches = SmallVec::<[SmallVec<[AsciiRun<'_>; 16]>; 4]>::new();
        let alt_size = px(f32::from(font_size).next_up());
        for mut run in missing_runs {
            let placed = batches.iter_mut().any(|batch| {
                let last = batch.last().unwrap();
                if last.font_id == run.font_id && last.font_size == run.font_size {
                    if run.uses_linear_cache() {
                        run.font_size = if last.font_size == font_size {
                            alt_size
                        } else {
                            font_size
                        };
                        batch.push(run);
                        true
                    } else {
                        false
                    }
                } else {
                    batch.push(run);
                    true
                }
            });
            if !placed {
                let mut batch = SmallVec::new();
                batch.push(run);
                batches.push(batch);
            }
        }

        let shaped_batches: SmallVec<
            [(
                SmallVec<[AsciiRun<'_>; 16]>,
                SmallVec<[Option<ShapedFontRun>; 16]>,
            ); 4],
        > = batches
            .into_iter()
            .map(|batch| {
                let shaped = Self::shape_ascii_runs(state, &batch, sized_fonts);
                (batch, shaped)
            })
            .collect();

        let mut state = state.write();
        for (batch, shaped) in shaped_batches {
            state.insert_shaped_ascii_runs(&batch, shaped);
        }
        let mut resolved = SmallVec::<[_; 16]>::new();
        for run in &line_runs {
            resolved.push((run, state.shaped_runs.get(run)?));
        }
        Self::line_layout_from_resolved(&resolved, font_size, max_ascent, max_descent, text.len())
    }

    fn line_layout_from_resolved(
        resolved: &[(&AsciiRun<'_>, &Option<ShapedFontRun>)],
        font_size: Pixels,
        max_ascent: f32,
        max_descent: f32,
        text_len: usize,
    ) -> Option<LineLayout> {
        let mut runs = Vec::new();
        let mut width: CGFloat = 0.0;
        let mut start = 0;
        for group in resolved.chunk_by(|a, b| a.0.font_id == b.0.font_id) {
            let count = group.iter().try_fold(0, |count, (_, shaped)| {
                Some(count + shaped.as_ref()?.glyphs.len())
            })?;
            let mut glyphs = ShapedGlyphs::with_capacity(count);
            for (run, shaped) in group {
                let shaped = shaped.as_ref()?;
                if run.uses_linear_cache() {
                    let scale = CGFloat::from(f32::from(run.font_size));
                    for glyph in &shaped.glyphs {
                        let position = glyph.position;
                        glyphs.push(ShapedGlyph {
                            id: GlyphId(glyph.id.into()),
                            position: point(
                                (width + position.x * scale) as f32,
                                -(position.y * scale) as f32,
                            )
                            .map(px),
                            index: start + usize::from(glyph.index),
                            is_emoji: glyph.is_emoji,
                        });
                    }
                    width += shaped.width * scale;
                } else {
                    for glyph in &shaped.glyphs {
                        let position = glyph.position;
                        glyphs.push(ShapedGlyph {
                            id: GlyphId(glyph.id.into()),
                            position: point((width + position.x) as f32, -position.y as f32)
                                .map(px),
                            index: start + usize::from(glyph.index),
                            is_emoji: glyph.is_emoji,
                        });
                    }
                    width += shaped.width;
                }
                start += run.text.len();
            }
            runs.push(ShapedRun {
                font_id: group[0].0.font_id,
                glyphs,
            });
        }
        Some(LineLayout {
            runs,
            font_size,
            width: width.into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            len: text_len,
        })
    }

    fn insert_shaped_ascii_runs(
        &mut self,
        runs: &[AsciiRun],
        results: impl IntoIterator<Item = Option<ShapedFontRun>>,
    ) {
        for (run, mut shaped) in runs.iter().zip(results) {
            if let Some(shaped) = &mut shaped {
                let face_info = &self.fonts[run.font_id.0].face_info;
                for glyph in shaped.glyphs.iter_mut() {
                    glyph.is_emoji = face_info.is_color_glyph(GlyphId(glyph.id.into()));
                }
            }
            self.shaped_runs
                .insert(run.cache_key(), run.text.into(), shaped);
        }
    }

    /// Shapes adjacent runs of a line in one Core Text line. Runs that need a fallback font are
    /// cached as `None`, since the fallback is up to the whole line.
    fn shape_ascii_runs(
        state: &RwLock<Self>,
        runs: &[AsciiRun],
        sized_fonts: &SizedFonts,
    ) -> SmallVec<[Option<ShapedFontRun>; 16]> {
        let text: String = runs.iter().map(|run| run.text).collect();
        let mut string = CFMutableAttributedString::new();
        string.replace_str(
            &utf16_cf_string_with_ascii(&text, true),
            CFRange::init(0, 0),
        );
        struct Source {
            range: Range<usize>,
            font: CTFont,
            glyphs: Vec<ShapedRunGlyph>,
            width: CGFloat,
            inv_scale: CGFloat,
            is_complete: bool,
        }
        let mut start = 0;
        let mut sources: SmallVec<[Source; 16]> = runs
            .iter()
            .map(|run| {
                let range = start..start + run.text.len();
                start = range.end;
                let font = sized_fonts.get(run.font_id, run.font_size, || {
                    state.read().fonts[run.font_id.0].font.native_font()
                });
                let cf_range = CFRange::init(range.start as CFIndex, range.len() as CFIndex);
                // SAFETY: the range covers this run in the attributed string.
                unsafe {
                    string.set_attribute(cf_range, kCTFontAttributeName, &font);
                }
                let inv_scale = if run.uses_linear_cache() {
                    1.0 / CGFloat::from(f32::from(run.font_size))
                } else {
                    1.0
                };
                Source {
                    glyphs: Vec::with_capacity(range.len()),
                    range,
                    font,
                    width: 0.0,
                    inv_scale,
                    is_complete: true,
                }
            })
            .collect();

        let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
        // The left edge of the current Core Text run in the line.
        let mut line_x: CGFloat = 0.0;
        for glyph_run in line.glyph_runs().iter() {
            let indices = glyph_run.string_indices();
            let Some(&first) = indices.first() else {
                continue;
            };
            let source_ix = sources.partition_point(|source| source.range.end <= first as usize);
            let source = &mut sources[source_ix];
            let run_width = glyph_run.get_typographic_bounds().width;
            let uses_requested_font = glyph_run.attributes().is_some_and(|attributes| {
                // SAFETY: `kCTFontAttributeName` is an immutable string constant.
                attributes
                    .find(unsafe { kCTFontAttributeName })
                    .and_then(|font| font.downcast::<CTFont>())
                    .is_some_and(|font| font == source.font)
            });
            source.is_complete &= uses_requested_font;
            let source_x = line_x - source.width;
            let inv_scale = source.inv_scale;
            for ((&id, position), &index) in glyph_run
                .glyphs()
                .iter()
                .zip(glyph_run.positions().iter())
                .zip(indices.iter())
            {
                source.is_complete &= id != 0 && id != INVALID_GLYPH;
                source.glyphs.push(ShapedRunGlyph {
                    id,
                    index: (index as usize - source.range.start) as u16,
                    is_emoji: false,
                    position: CGPoint::new(
                        (position.x - source_x) * inv_scale,
                        position.y * inv_scale,
                    ),
                });
            }
            source.width += run_width;
            line_x += run_width;
        }
        sources
            .into_iter()
            .map(|source| {
                source.is_complete.then(|| ShapedFontRun {
                    glyphs: source.glyphs.into(),
                    width: source.width * source.inv_scale,
                })
            })
            .collect()
    }

    /// Core Text sets the line while no lock is held, so several threads can lay out text at once.
    pub(crate) fn layout_line(
        state: &RwLock<Self>,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        sized_fonts: &SizedFonts,
        shaped_words: Option<&ShapedWordCache>,
    ) -> LineLayout {
        // Core Text would shape the text at the size its base font was loaded with, and
        // non-finite sizes would poison cached font runs and layout metrics.
        if !f32::from(font_size).is_finite() || font_size <= Pixels::ZERO {
            return LineLayout {
                font_size,
                len: text.len(),
                ..Default::default()
            };
        }
        let text_is_ascii = text.is_ascii();
        if text_is_ascii
            && font_runs.len() > 1
            && let Some(layout) = AppleTextSystemState::layout_line_from_shaped_runs(
                state,
                text,
                font_size,
                font_runs,
                sized_fonts,
            )
        {
            return layout;
        }
        let (line, requested_fonts, max_ascent, max_descent) =
            match shaped_words.map_or(WordLayoutOutcome::Skipped, |cache| {
                cache.layout_line(
                    state,
                    text,
                    text_is_ascii,
                    font_size,
                    font_runs,
                    sized_fonts,
                )
            }) {
                WordLayoutOutcome::LaidOut(layout) => return layout,
                WordLayoutOutcome::FallbackLine {
                    line,
                    sized_font,
                    run_index,
                    utf16_len,
                    max_ascent,
                    max_descent,
                } => {
                    // Preserve exact `requested_fonts` indexing matching `font_runs` (including any
                    // empty runs before `run_index`).
                    let mut requested_fonts =
                        SmallVec::<[(CFIndex, CTFont); 4]>::with_capacity(font_runs.len());
                    for ix in 0..font_runs.len() {
                        let end = if ix < run_index { 0 } else { utf16_len };
                        requested_fonts.push((end, sized_font.clone()));
                    }
                    (line, requested_fonts, max_ascent, max_descent)
                }
                WordLayoutOutcome::Skipped => Self::shape_line_with_core_text(
                    state,
                    text,
                    text_is_ascii,
                    font_size,
                    font_runs,
                    sized_fonts,
                ),
            };
        Self::extract_line_layout(
            state,
            text,
            text_is_ascii,
            font_size,
            font_runs,
            &line,
            &requested_fonts,
            max_ascent,
            max_descent,
        )
    }

    fn shape_line_with_core_text(
        state: &RwLock<Self>,
        text: &str,
        text_is_ascii: bool,
        font_size: Pixels,
        font_runs: &[FontRun],
        sized_fonts: &SizedFonts,
    ) -> (CTLine, SmallVec<[(CFIndex, CTFont); 4]>, f32, f32) {
        // Construct the attributed string, converting UTF8 ranges to UTF16 ranges.
        let mut string = CFMutableAttributedString::new();
        let mut requested_fonts = SmallVec::<[(CFIndex, CTFont); 4]>::new();
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;
        {
            string.replace_str(
                &utf16_cf_string_with_ascii(text, text_is_ascii),
                CFRange::init(0, 0),
            );
            let mut text = text;
            let mut utf16_start = 0;
            // CoreText merges adjacent runs that end up in equal fonts, including runs of
            // different fonts that fall back to the same one, so every other run that draws
            // text is set a hair larger to keep ligatures from forming across them. The first
            // run keeps its exact size: SF tracks by its exact point size, and a nudged size
            // draws wider or narrower than AppKit sets the same text.
            let mut break_ligature = false;
            let state = state.read();
            for run in font_runs {
                let text_run;
                (text_run, text) = text.split_at(run.len);

                let length = if text_is_ascii || text_run.is_ascii() {
                    text_run.len() as CFIndex
                } else {
                    text_run.encode_utf16().count() as CFIndex
                };
                let cf_range = CFRange::init(utf16_start, length);
                utf16_start += length;
                let loaded = &state.fonts[run.font_id.0];
                let font = &loaded.font;

                let font_metrics = &loaded.metrics;
                let font_scale = if font_metrics.units_per_em > 0 {
                    f32::from(font_size) / font_metrics.units_per_em as f32
                } else {
                    0.0
                };
                max_ascent = max_ascent.max(font_metrics.ascent * font_scale);
                max_descent = max_descent.max(-font_metrics.descent * font_scale);

                let font_size = if break_ligature {
                    px(f32::from(font_size).next_up())
                } else {
                    font_size
                };
                let sized_font = sized_fonts.get(run.font_id, font_size, || font.native_font());
                // SAFETY: the range covers this run in the attributed string.
                unsafe {
                    string.set_attribute(cf_range, kCTFontAttributeName, &sized_font);
                }
                requested_fonts.push((utf16_start, sized_font));
                // Files often start with a byte order mark, which draws nothing, so a run of just
                // that mark at the start of the line doesn't take the exact size from the text
                // after it.
                let leading_byte_order_mark = cf_range.location == 0 && text_run == "\u{feff}";
                if length > 0 && !leading_byte_order_mark {
                    break_ligature = !break_ligature;
                }
            }
        }
        if text.as_bytes().contains(&b'\t')
            && let Some(first_run) = font_runs.first()
        {
            let key = (first_run.font_id, font_size);
            let cached_paragraph_style = state
                .read()
                .tab_paragraph_styles
                .get(&key)
                .map(|paragraph_style| paragraph_style.0.clone());
            let paragraph_style = match cached_paragraph_style {
                Some(paragraph_style) => paragraph_style,
                None => {
                    let font = state.read().fonts[first_run.font_id.0]
                        .font
                        .native_font()
                        .clone_with_font_size(font_size.into());
                    let mut space = CFMutableAttributedString::new();
                    space.replace_str(&CFString::new(" "), CFRange::init(0, 0));
                    unsafe {
                        space.set_attribute(CFRange::init(0, 1), kCTFontAttributeName, &font);
                    }
                    let space = CTLine::new_with_attributed_string(space.as_concrete_TypeRef());
                    let interval = 4.0 * space.get_typographic_bounds().width;
                    let tab_stops = CFArray::<CFType>::from_CFTypes(&[]);
                    let tab_stops = tab_stops.as_concrete_TypeRef();
                    let settings = [
                        CTParagraphStyleSetting {
                            spec: CTParagraphStyleSpecifier::TabStops,
                            valueSize: std::mem::size_of_val(&tab_stops),
                            value: NonNull::from(&tab_stops).cast(),
                        },
                        CTParagraphStyleSetting {
                            spec: CTParagraphStyleSpecifier::DefaultTabInterval,
                            valueSize: std::mem::size_of_val(&interval),
                            value: NonNull::from(&interval).cast(),
                        },
                    ];
                    let paragraph_style =
                        unsafe { CTParagraphStyle::new(settings.as_ptr(), settings.len()) };
                    let paragraph_style = TabParagraphStyle(unsafe {
                        CFType::wrap_under_get_rule(
                            (&*paragraph_style as *const CTParagraphStyle).cast(),
                        )
                    });
                    let mut state = state.write();
                    // Font sizes can animate, as for `sized_fonts`.
                    if state.tab_paragraph_styles.len() >= MAX_SIZED_FONTS
                        && !state.tab_paragraph_styles.contains_key(&key)
                    {
                        state.tab_paragraph_styles.clear();
                    }
                    state
                        .tab_paragraph_styles
                        .entry(key)
                        .or_insert(paragraph_style)
                        .0
                        .clone()
                }
            };
            unsafe {
                string.set_attribute(
                    CFRange::init(0, string.char_len()),
                    kCTParagraphStyleAttributeName,
                    &paragraph_style,
                );
            }
        }
        // Retrieve the glyphs from the shaped line, converting UTF16 offsets to UTF8 offsets.
        let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
        (line, requested_fonts, max_ascent, max_descent)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_line_layout(
        state: &RwLock<Self>,
        text: &str,
        text_is_ascii: bool,
        font_size: Pixels,
        font_runs: &[FontRun],
        line: &CTLine,
        requested_fonts: &[(CFIndex, CTFont)],
        max_ascent: f32,
        max_descent: f32,
    ) -> LineLayout {
        let glyph_runs = line.glyph_runs();
        let mut runs = <Vec<ShapedRun>>::with_capacity(glyph_runs.len() as usize);
        let mut ix_converter = StringIndexConverter::new(text);
        let mut missing_text_indices = Vec::new();
        let mut hanging_space_x = 0.;
        let joins_characters = !text_is_ascii && text.chars().any(may_join_another);
        let letter_starts = if joins_characters {
            text.grapheme_indices(true).map(|(ix, _)| ix).collect()
        } else {
            Vec::new()
        };
        let mut run_glyphs = Vec::new();
        let mut fonts = state.read();
        let missing_glyph_sink = fonts.missing_glyph_sink.clone();
        for run in glyph_runs.into_iter() {
            let attributes = run.attributes().unwrap();
            let font = unsafe {
                attributes
                    .get(kCTFontAttributeName)
                    .downcast::<CTFont>()
                    .unwrap()
            };
            // PostScript names don't distinguish feature and fallback configurations.
            // Use the source run's ID unless Core Text substituted a different font.
            let indices = run.string_indices();
            let Some(&first) = indices.first() else {
                continue;
            };
            let source = requested_fonts.partition_point(|(end, _)| *end <= first);
            let (font_id, is_last_resort) = if requested_fonts
                .get(source)
                .is_some_and(|(_, requested)| *requested == font)
            {
                (font_runs[source].font_id, false)
            } else {
                let source_font = font_runs.get(source).map(|run| run.font_id);
                let (font_id, is_last_resort) =
                    Self::resolve_fallback_font(state, &mut fonts, source_font, font_size, font);
                (font_id, missing_glyph_sink.is_some() && is_last_resort)
            };

            let glyphs = match runs.last_mut() {
                Some(run) if run.font_id == font_id => &mut run.glyphs,
                Some(run) if run.glyphs.is_empty() => {
                    run.font_id = font_id;
                    &mut run.glyphs
                }
                _ => {
                    runs.push(ShapedRun {
                        font_id,
                        glyphs: ShapedGlyphs::with_capacity(
                            run.glyph_count().try_into().unwrap_or(0),
                        ),
                    });
                    &mut runs.last_mut().unwrap().glyphs
                }
            };
            for ((&glyph_id, position), &glyph_utf16_ix) in run
                .glyphs()
                .iter()
                .zip(run.positions().iter())
                .zip(indices.iter())
            {
                if glyph_id == INVALID_GLYPH {
                    continue;
                }
                let glyph_utf16_ix = usize::try_from(glyph_utf16_ix).unwrap();
                let utf8_ix = if text_is_ascii {
                    glyph_utf16_ix
                } else {
                    ix_converter.seek_utf16_ix(glyph_utf16_ix);
                    ix_converter.utf8_ix
                };
                if is_last_resort || glyph_id == 0 {
                    missing_text_indices.push(utf8_ix);
                }
                if position.x < hanging_space_x && text[utf8_ix..].starts_with(char::is_whitespace)
                {
                    hanging_space_x = position.x;
                }
                let glyph = ShapedGlyph {
                    id: GlyphId(glyph_id as u32),
                    position: point(position.x as f32, -position.y as f32).map(px),
                    index: utf8_ix,
                    is_emoji: fonts.is_color_glyph(font_id, GlyphId(glyph_id.into())),
                };
                if joins_characters {
                    run_glyphs.push(glyph);
                } else {
                    glyphs.push(glyph);
                }
            }
            if joins_characters {
                join_clusters(
                    text,
                    &letter_starts,
                    &mut run_glyphs,
                    is_right_to_left(&run),
                );
                for glyph in run_glyphs.drain(..) {
                    glyphs.push(glyph);
                }
            }
        }
        if runs.last().is_some_and(|run| run.glyphs.is_empty()) {
            runs.pop();
        }
        // Core Text hangs the spaces at the end of a right-to-left line over its left edge, but
        // counts them in the width.
        if hanging_space_x < 0. {
            for run in &mut runs {
                run.glyphs.translate(0, px(-hanging_space_x as f32));
            }
        }
        let missing_glyphs = missing_glyph_sink.as_ref().map(|_| {
            MissingGlyph::for_text_indices(text, font_runs, missing_text_indices, |font_id| {
                fonts.fallback_font_class(font_id)
            })
        });
        drop(fonts);
        if let (Some(sink), Some(missing_glyphs)) = (missing_glyph_sink, missing_glyphs)
            && !missing_glyphs.is_empty()
        {
            sink.report(missing_glyphs);
        }
        let typographic_bounds = line.get_typographic_bounds();
        LineLayout {
            runs,
            font_size,
            width: typographic_bounds.width.into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            len: text.len(),
        }
    }
}

pub(crate) fn is_right_to_left(run: &CTRun) -> bool {
    // SAFETY: Both types stand for the same Core Text object, which `run` keeps alive.
    let status = unsafe { (*run.as_concrete_TypeRef().cast::<objc2_core_text::CTRun>()).status() };
    status.contains(CTRunStatus::RightToLeft)
}

/// Whether any character across `[first_utf8_ix..=last_utf8_ix]` (including the full character
/// at `last_utf8_ix`) may join with an adjacent character.
#[inline]
pub(crate) fn run_span_may_join(text: &str, first_utf8_ix: usize, last_utf8_ix: usize) -> bool {
    let last_end = text[last_utf8_ix..]
        .chars()
        .next()
        .map_or(last_utf8_ix, |ch| last_utf8_ix + ch.len_utf8());
    text[first_utf8_ix..last_end].chars().any(may_join_another)
}

/// Whether a character may form one letter with the one before or after it. Most text has none, and
/// each of its characters stands alone: Latin, Greek and Cyrillic letters, punctuation, symbols, and
/// Chinese, Japanese and Korean characters.
pub(crate) fn may_join_another(character: char) -> bool {
    !matches!(
        character,
        '\0'..='\u{2ff}'
            | '\u{370}'..='\u{482}'
            | '\u{48a}'..='\u{590}'
            | '\u{200e}'..='\u{20cf}'
            | '\u{2100}'..='\u{2bff}'
            | '\u{3000}'..='\u{3029}'
            | '\u{3030}'..='\u{3098}'
            | '\u{309b}'..='\u{9fff}'
            | '\u{ac00}'..='\u{d7a3}'
            | '\u{ff01}'..='\u{ff9d}'
    )
}

/// Whether the character at `index` always belongs to the letter before it.
fn is_mark(text: &str, index: usize) -> bool {
    let Some(character) = text[index..].chars().next() else {
        return false;
    };
    let mut with_letter = [b'a'; 5];
    let len = 1 + character.encode_utf8(&mut with_letter[1..]).len();
    str::from_utf8(&with_letter[..len]).is_ok_and(|text| text.graphemes(true).count() == 1)
}

/// Gives all glyphs of a cluster in a run the index of its first character, as the other platforms'
/// text systems do. `letter_starts` are the starts of all letters of the text.
///
/// Core Text gives each glyph the index of its own character. A mark over a letter has another
/// index than the letter then, and Indic scripts draw some characters before the ones they follow
/// in the text, such as the vowel sign of हि. Carets and hits need whole letters in the order in
/// which the run reads.
pub(crate) fn join_clusters(
    text: &str,
    letter_starts: &[usize],
    glyphs: &mut [ShapedGlyph],
    is_right_to_left: bool,
) {
    let mut indices = glyphs
        .iter()
        .map(|glyph| glyph.index)
        .collect::<SmallVec<[usize; 64]>>();
    indices.sort_unstable();
    let Some(&run_start) = indices.first() else {
        return;
    };
    // The letter of a mark in another font is in another run.
    let letter_start = |index| {
        letter_starts[letter_starts.partition_point(|&start| start <= index) - 1].max(run_start)
    };
    indices.dedup_by_key(|index| letter_start(*index));
    // The second letter of a ligature, like the alef of لا, has no glyph but those of its marks. They
    // belong to the first letter. A letter with other glyphs stays a letter, like र्टी without a
    // glyph for its first character.
    indices.retain(|index| *index == letter_start(*index) || !is_mark(text, *index));
    let starts = indices
        .into_iter()
        .map(letter_start)
        .collect::<SmallVec<[usize; 64]>>();
    let cluster_start = |index| starts[starts.partition_point(|&start| start <= index) - 1];

    if is_right_to_left {
        // The left edge of a cluster is the one of its first glyph. Marks come before their letter,
        // and so do dots that a font draws as glyphs of their own.
        for letter in glyphs.chunk_by_mut(|a, b| cluster_start(a.index) == cluster_start(b.index)) {
            letter.reverse();
            letter.sort_by_key(|glyph| glyph.index);
            let start = cluster_start(letter[0].index);
            for glyph in letter {
                glyph.index = start;
            }
        }
        return;
    }

    // Join the letters that trade places. A cluster starts where all glyphs before it are of
    // earlier text and all others are not.
    let mut following = SmallVec::<[usize; 32]>::from_elem(0, glyphs.len());
    let mut smallest = usize::MAX;
    for (glyph, following) in glyphs.iter_mut().zip(&mut following).rev() {
        glyph.index = cluster_start(glyph.index);
        smallest = smallest.min(glyph.index);
        *following = smallest;
    }
    let mut cluster = smallest;
    let mut largest = None;
    for (glyph, following) in glyphs.iter_mut().zip(following) {
        if largest.is_some_and(|largest| largest < following) {
            cluster = following;
        }
        largest = largest.max(Some(glyph.index));
        glyph.index = cluster;
    }
}

/// The font Core Text falls back to once no other font covers a character. It draws a placeholder
/// for every character, so its glyphs aren't missing by id.
const LAST_RESORT_POSTSCRIPT_NAME: &str = "LastResort";

/// `kCGFontIndexInvalid`: the id Core Text gives a glyph that draws nothing, such as one for a
/// byte order mark at the start of a line. No font has a glyph with this id.
pub(crate) const INVALID_GLYPH: CGGlyph = 0xFFFF;

/// Shapes `text` with a single already-sized `CTFont` into a `CTLine`.
pub(crate) fn shape_single_font_line(text: &str, text_is_ascii: bool, font: &CTFont) -> CTLine {
    let mut string = CFMutableAttributedString::new();
    string.replace_str(
        &utf16_cf_string_with_ascii(text, text_is_ascii),
        CFRange::init(0, 0),
    );
    let range = CFRange::init(0, string.char_len());
    // SAFETY: `range` covers the entire attributed string and `kCTFontAttributeName` is a valid
    // Core Text attribute key.
    unsafe {
        string.set_attribute(range, kCTFontAttributeName, font);
    }
    CTLine::new_with_attributed_string(string.as_concrete_TypeRef())
}

/// `text` as a `CFString` of its UTF-16 code units. `CFString::new` decodes UTF-8 and drops a
/// leading U+FEFF as a byte order mark, which would shift every UTF-16 index after it.
pub(crate) fn utf16_cf_string(text: &str) -> CFString {
    utf16_cf_string_with_ascii(text, text.is_ascii())
}

fn utf16_cf_string_with_ascii(text: &str, is_ascii: bool) -> CFString {
    if is_ascii {
        // SAFETY: `text` contains only ASCII bytes (no leading U+FEFF) and outlives the call, which copies them.
        let string = unsafe {
            CFStringCreateWithBytes(
                kCFAllocatorDefault,
                text.as_ptr(),
                text.len() as CFIndex,
                kCFStringEncodingASCII,
                0,
            )
        };
        // SAFETY: `CFStringCreateWithBytes` returns a new string the caller owns.
        return unsafe { CFString::wrap_under_create_rule(string) };
    }
    let utf16: SmallVec<[u16; 128]> = text.encode_utf16().collect();
    // SAFETY: `utf16` holds `utf16.len()` code units and outlives the call, which copies them.
    let string = unsafe {
        CFStringCreateWithCharacters(kCFAllocatorDefault, utf16.as_ptr(), utf16.len() as CFIndex)
    };
    // SAFETY: `CFStringCreateWithCharacters` returns a new string the caller owns.
    unsafe { CFString::wrap_under_create_rule(string) }
}

#[derive(Debug, Clone)]
pub(crate) struct StringIndexConverter<'a> {
    text: &'a str,
    /// Index in UTF-8 bytes
    pub(crate) utf8_ix: usize,
    /// Index in UTF-16 code units
    utf16_ix: usize,
}

impl<'a> StringIndexConverter<'a> {
    pub(crate) fn new(text: &'a str) -> Self {
        Self {
            text,
            utf8_ix: 0,
            utf16_ix: 0,
        }
    }

    pub(crate) fn seek_utf16_ix(&mut self, utf16_target: usize) {
        if self.utf16_ix < utf16_target {
            for c in self.text[self.utf8_ix..].chars() {
                self.utf8_ix += c.len_utf8();
                self.utf16_ix += c.len_utf16();
                if self.utf16_ix >= utf16_target {
                    break;
                }
            }
        } else if self.utf16_ix > utf16_target {
            // Right-to-left runs visit clusters in descending text order.
            for (ix, c) in self.text[..self.utf8_ix].char_indices().rev() {
                let previous = self.utf16_ix - c.len_utf16();
                if previous < utf16_target {
                    break;
                }
                self.utf8_ix = ix;
                self.utf16_ix = previous;
            }
        }
    }
}

/// The glyphs Core Text draws in color, which include `COLR` version 1 paint graphs.
const COLOR_GLYPH_SUPPORT: ColorGlyphSupport = ColorGlyphSupport {
    colr: ColrSupport::LayersAndPaintGraphs,
    bitmaps: ColorBitmapSupport::DrawnAndMirrored,
    svg: ColorSvgSupport::NotDrawn,
};

fn has_required_font_traits(traits: &CTFontTraits) -> bool {
    // SAFETY: Core Text exports these keys as immutable string constants.
    let keys = unsafe {
        [
            kCTFontSymbolicTrait,
            kCTFontWidthTrait,
            kCTFontWeightTrait,
            kCTFontSlantTrait,
        ]
    };
    keys.into_iter().all(|key| {
        traits
            .find(key)
            .is_some_and(|value| value.downcast::<CFNumber>().is_some())
    })
}

/// Core Text tells only whether a font has color glyphs, not which ones, so the tables are read
/// directly.
fn font_face_info(font: &FontKitFont) -> FontFaceInfo {
    let font = font.native_font();
    FontFaceInfo::from_tables(
        |tag| font.get_font_table(u32::from_be_bytes(tag)),
        COLOR_GLYPH_SUPPORT,
    )
}

fn font_kit_metrics_to_metrics(metrics: Metrics) -> FontMetrics {
    FontMetrics {
        units_per_em: metrics.units_per_em,
        ascent: metrics.ascent,
        descent: metrics.descent,
        line_gap: metrics.line_gap,
        underline_position: metrics.underline_position,
        underline_thickness: metrics.underline_thickness,
        cap_height: metrics.cap_height,
        x_height: metrics.x_height,
        bounding_box: bounds_from_rect(metrics.bounding_box),
    }
}

fn bounds_from_rect(rect: RectF) -> Bounds<f32> {
    Bounds {
        origin: point(rect.origin_x(), rect.origin_y()),
        size: size(rect.width(), rect.height()),
    }
}

// impl From<Vector2I> for Size<DevicePixels> {
//     fn from(value: Vector2I) -> Self {
//         size(value.x().into(), value.y().into())
//     }
// }

// impl From<RectI> for Bounds<i32> {
//     fn from(rect: RectI) -> Self {
//         Bounds {
//             origin: point(rect.origin_x(), rect.origin_y()),
//             size: size(rect.width(), rect.height()),
//         }
//     }
// }

// impl From<Point<u32>> for Vector2I {
//     fn from(size: Point<u32>) -> Self {
//         Vector2I::new(size.x as i32, size.y as i32)
//     }
// }

fn size_from_vector2f(vec: Vector2F) -> Size<f32> {
    size(vec.x(), vec.y())
}

/// The properties of a face with the CSS weight of Apple's Medium, Heavy and Black. font-kit reads
/// them as 530, 780 and 810, so asking for 500 or 800 would select Regular or Black.
fn font_properties(font: &FontKitFont) -> font_kit::properties::Properties {
    let mut properties = font.properties();
    let weight = normalized_weight(&font.native_font());
    for (apple_weight, css_weight) in [(0.23, 500.), (0.56, 800.), (0.62, 900.)] {
        if (weight - apple_weight).abs() < 0.005 {
            properties.weight = FontkitWeight(css_weight);
        }
    }
    properties
}

fn fontkit_weight(value: FontWeight) -> FontkitWeight {
    FontkitWeight(value.0)
}

fn fontkit_style(style: FontStyle) -> FontkitStyle {
    match style {
        FontStyle::Normal => FontkitStyle::Normal,
        FontStyle::Italic => FontkitStyle::Italic,
        FontStyle::Oblique => FontkitStyle::Oblique,
    }
}

#[cfg(test)]
mod variant_tests {
    use super::{
        AppleTextSystem, FontFallbacks, FontFeatures, FontId, FontRun, FontWeight, LoadedFont,
        PlatformTextSystem, apply_features_and_fallbacks,
    };
    use gpui::{font, px};
    use std::borrow::Cow;

    #[test]
    fn features_and_fallbacks_load_only_the_face_in_use() {
        let text_system = AppleTextSystem::new();
        let loaded = || text_system.state.read().fonts.len();
        let plain = font(".SystemUIFont");
        let plain_id = text_system.font_id(&plain).unwrap();
        let family = loaded();
        assert!(family > 1);

        let mut digits = plain.clone();
        digits.features = FontFeatures::new([("tnum".parse().unwrap(), 1)]);
        let digits_id = text_system.font_id(&digits).unwrap();
        assert_ne!(digits_id, plain_id);
        assert_eq!(loaded(), family + 1);
        let mut bold = digits.clone();
        bold.weight = FontWeight::BOLD;
        assert_ne!(text_system.font_id(&bold).unwrap(), digits_id);
        assert_eq!(loaded(), family + 2);
        let mut with_fallbacks = digits.clone();
        with_fallbacks.fallbacks = Some(FontFallbacks::from_fonts(vec!["Menlo".into()]));
        assert_ne!(text_system.font_id(&with_fallbacks).unwrap(), digits_id);
        assert_eq!(loaded(), family + 3);

        let mut zeros = plain.clone();
        zeros.features = FontFeatures::new([("zero".parse().unwrap(), 1)]);
        assert_ne!(text_system.font_id(&zeros).unwrap(), digits_id);
        assert_eq!(loaded(), family + 4);

        for (font, id) in [(&plain, plain_id), (&digits, digits_id)] {
            assert_eq!(text_system.font_id(font).unwrap(), id);
        }
        assert_eq!(loaded(), family + 4);
    }

    #[test]
    fn weights_that_select_the_same_face_share_its_variant() {
        let text_system = AppleTextSystem::new();
        let mut font = font("Helvetica");
        font.features = FontFeatures::new([("liga".parse().unwrap(), 0)]);
        let id = text_system.font_id(&font).unwrap();
        let loaded = text_system.state.read().fonts.len();
        font.weight = FontWeight(410.);
        assert_eq!(text_system.font_id(&font).unwrap(), id);
        assert_eq!(text_system.state.read().fonts.len(), loaded);
    }

    #[test]
    fn features_and_fallbacks_match_a_face_loaded_with_them() {
        let text = "0123 1/2 office fi 11:11 \u{e000}";
        let line = |text_system: &AppleTextSystem, font_id| {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            let layout = text_system.layout_line(text, px(17.), &runs);
            layout
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter())
                .map(|glyph| (glyph.id, glyph.index, glyph.position))
                .collect::<Vec<_>>()
        };
        let mut lines = Vec::new();
        for (family, features, fallback) in [
            (".SystemUIFont", vec![], None),
            (".SystemUIFont", vec![("tnum", 1)], None),
            (".SystemUIFont", vec![("frac", 1), ("tnum", 1)], None),
            ("Helvetica", vec![("liga", 0)], None),
            ("Helvetica", vec![], Some("Menlo")),
        ] {
            let mut font = font(family);
            font.features = FontFeatures::new(
                features
                    .iter()
                    .map(|(tag, value)| (tag.parse().unwrap(), *value)),
            );
            font.fallbacks = fallback.map(|name| FontFallbacks::from_fonts(vec![name.into()]));
            let text_system = AppleTextSystem::new();
            let font_id = text_system.font_id(&font).unwrap();
            let made = line(&text_system, font_id);

            // Load the same face again, and give it the features and fallbacks directly.
            let mut state = text_system.state.write();
            let name = state.fonts[font_id.0].font.postscript_name().unwrap();
            let family = gpui::font_name_with_fallbacks(family, ".AppleSystemUIFont");
            let handles = state.system_source.select_family_by_name(family).unwrap();
            let mut face = handles
                .fonts()
                .iter()
                .map(|handle| handle.load().unwrap())
                .find(|face| face.postscript_name().as_ref() == Some(&name))
                .unwrap();
            apply_features_and_fallbacks(&mut face, &font.features, font.fallbacks.as_ref(), &[])
                .unwrap();
            let direct_id = FontId(state.fonts.len());
            let direct = LoadedFont {
                font: face,
                ..state.fonts[font_id.0].clone()
            };
            state.fonts.push(direct);
            drop(state);
            assert_eq!(made, line(&text_system, direct_id), "{font:?}");
            lines.push(made);
        }
        assert_ne!(lines[0], lines[1]);
        assert_ne!(lines[1], lines[2]);
    }

    #[test]
    fn fallbacks_find_a_family_that_is_added_later() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestColor.ttf"
            ))])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.features = FontFeatures::new([("liga".parse().unwrap(), 0)]);
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        let before = fonts.font_id(&primary).unwrap();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
            ))])
            .unwrap();
        primary.weight = FontWeight::BOLD;
        let after = fonts.font_id(&primary).unwrap();
        assert_ne!(before, after);
        let regular = fonts.font_id(&font("GpuiTestFallback")).unwrap();
        assert_eq!(fonts.fallback_font(after, 'y', &[]), Some(regular));
    }
}

#[cfg(test)]
mod fallback_name_tests {
    use super::{
        AppleTextSystem, CTFontNameSpecifier, FontRun, FontWeight, MAX_SIZED_FONTS,
        PlatformTextSystem, find_fallback,
    };
    use gpui::{FontId, Pixels, RenderGlyphParams, font, point, px};

    const TEXT: &str = "、。「」・";
    const WEIGHTS: [FontWeight; 2] = [FontWeight::EXTRA_BOLD, FontWeight::BLACK];
    const SIZE: Pixels = px(28.);

    fn font_id(fonts: &AppleTextSystem, weight: FontWeight) -> FontId {
        let mut look = font(".SystemUIFont");
        look.weight = weight;
        fonts.font_id(&look).unwrap()
    }

    /// The pictures of the text's glyphs, laid out and drawn at one size.
    fn draw(fonts: &AppleTextSystem, weight: FontWeight, size: Pixels) -> Vec<Vec<u8>> {
        let runs = [FontRun {
            len: TEXT.len(),
            font_id: font_id(fonts, weight),
        }];
        let line = fonts.layout_line(TEXT, size, &runs);
        let glyphs = line.runs.iter().flat_map(|run| {
            let font_id = run.font_id;
            run.glyphs.iter().map(move |glyph| (font_id, glyph.id))
        });
        glyphs
            .map(|(font_id, glyph_id)| {
                let params = RenderGlyphParams {
                    font_id,
                    glyph_id,
                    font_size: size,
                    subpixel_variant: point(0, 0),
                    scale_factor: 2.,
                    is_emoji: false,
                    subpixel_rendering: false,
                    dilation: 0,
                };
                let bounds = fonts.glyph_raster_bounds(&params).unwrap();
                fonts.rasterize_glyph(&params, bounds).unwrap().1
            })
            .collect()
    }

    /// Whether Core Text has one name for the fallbacks of both weights.
    fn fallbacks_share_a_name() -> bool {
        let fonts = AppleTextSystem::new();
        let names = WEIGHTS.map(|weight| {
            let font_id = font_id(&fonts, weight);
            let font = fonts.state.read().fonts[font_id.0].font.native_font();
            let font = font.clone_with_font_size(SIZE.into());
            TEXT.chars()
                .filter_map(|character| {
                    let name = |font: &super::CTFont| {
                        font.get_string_by_name_key(CTFontNameSpecifier::PostScript)
                    };
                    Some(find_fallback(&font, character, name)?.1)
                })
                .collect::<Vec<_>>()
        });
        names[0].iter().zip(&names[1]).any(|(a, b)| a == b)
    }

    #[test]
    fn a_fallback_keeps_its_weight_after_another_of_the_same_name() {
        let alone = WEIGHTS.map(|weight| draw(&AppleTextSystem::new(), weight, SIZE));
        if !fallbacks_share_a_name() || alone[0] == alone[1] {
            eprintln!("SKIPPED: no two fallbacks of {TEXT} share a name on this macOS");
            return;
        }
        let kept = [[0, 1], [1, 0]].map(|[first, second]| {
            let fonts = AppleTextSystem::new();
            assert!(draw(&fonts, WEIGHTS[first], SIZE) == alone[first]);
            draw(&fonts, WEIGHTS[second], SIZE) == alone[second]
        });
        assert_eq!(kept, [true; 2], "black after extra bold, and the reverse");
    }

    #[test]
    fn a_fallback_with_one_name_per_size_range_has_one_id() {
        let fonts = AppleTextSystem::new();
        draw(&fonts, FontWeight::EXTRA_BOLD, SIZE);
        let count = fonts.state.read().fonts.len();
        for size in [9., 13., 19., 20., 34., 72.].map(px) {
            let after_another_size = draw(&fonts, FontWeight::EXTRA_BOLD, size);
            let alone = draw(&AppleTextSystem::new(), FontWeight::EXTRA_BOLD, size);
            assert!(after_another_size == alone, "{size:?}");
        }
        assert_eq!(fonts.state.read().fonts.len(), count);
    }

    #[test]
    fn fallbacks_of_one_name_and_size_keep_their_own_ids() {
        let fonts = AppleTextSystem::new();
        let source = font_id(&fonts, FontWeight::NORMAL);
        let ids = ["Helvetica", "Menlo"].map(|family| {
            let id = fonts.font_id(&font(family)).unwrap();
            let native = fonts.state.read().fonts[id.0].font.native_font();
            (id, native)
        });
        let mut state = fonts.state.write();
        for (id, native) in ids.iter().chain(&ids) {
            let key = (Some(source), SIZE, "same".to_string());
            assert_eq!(state.id_for_fallback(key.clone(), native.clone()), *id);
            assert_eq!(state.known_fallback(&key, native), Some(*id));
            for (_, other) in ids.iter().filter(|(other, _)| other != id) {
                assert_eq!(state.known_fallback(&key, other), None);
            }
        }
    }

    #[test]
    fn known_fallbacks_stay_bounded_while_the_font_size_animates() {
        let fonts = AppleTextSystem::new();
        let runs = [FontRun {
            len: TEXT.len(),
            font_id: font_id(&fonts, FontWeight::NORMAL),
        }];
        for step in 0..MAX_SIZED_FONTS + 10 {
            fonts.layout_line(TEXT, px(10. + step as f32 / 64.), &runs);
            assert!(fonts.state.read().fallback_ids.len() <= MAX_SIZED_FONTS);
        }
    }
}

#[cfg(test)]
mod parallel_layout_tests {
    use super::{AppleTextSystem, FontRun, FontWeight, PlatformTextSystem};
    use gpui::{Pixels, font, px};
    use std::{
        sync::{Arc, Barrier, mpsc},
        thread,
        time::Duration,
    };

    const TEXTS: [&str; 10] = [
        "office fi 0123",
        "Привет, мир",
        "عندما نلتقي",
        "日本語 テスト",
        "👨\u{200d}👩\u{200d}👧 👍🏽 🎉",
        "नमस्ते",
        "สวัสดี",
        "שלום abc",
        "a\tb\tc",
        "mixed 日本 مرحبا 🎉 text",
    ];

    /// The line with the names of its fonts, as the font IDs follow the order of their first use.
    fn line(fonts: &AppleTextSystem, text: &str, size: Pixels, weight: FontWeight) -> String {
        let mut regular = font(".SystemUIFont");
        regular.weight = weight;
        let regular = fonts.font_id(&regular).unwrap();
        let mut bold = font("Helvetica");
        bold.weight = FontWeight::BOLD;
        let bold = fonts.font_id(&bold).unwrap();
        let split = text.char_indices().nth(2).unwrap().0;
        let runs = [
            FontRun {
                len: split,
                font_id: bold,
            },
            FontRun {
                len: text.len() - split,
                font_id: regular,
            },
        ];
        let mut out = String::new();
        for runs in [
            &runs[..],
            &[FontRun {
                len: text.len(),
                font_id: regular,
            }],
        ] {
            let line = fonts.layout_line(text, size, runs);
            out += &format!("{:?} {:?} {:?} ", line.width, line.ascent, line.descent);
            for run in &line.runs {
                let state = fonts.state.read();
                out += &format!("{:?} ", state.fonts[run.font_id.0].font.postscript_name());
                for glyph in run.glyphs.iter() {
                    out += &format!(
                        "{} {} {:?} {}, ",
                        glyph.id.0, glyph.index, glyph.position, glyph.is_emoji
                    );
                }
            }
        }
        out
    }

    #[test]
    fn threads_lay_out_text_like_one_thread() {
        const THREADS: usize = 8;
        // The fallbacks for Japanese in the last two looks share a name at that size.
        let looks = [
            (px(13.), FontWeight::NORMAL),
            (px(17.), FontWeight::NORMAL),
            (px(28.), FontWeight::EXTRA_BOLD),
            (px(28.), FontWeight::BLACK),
        ];
        let one = AppleTextSystem::new();
        let expected: Vec<_> = TEXTS
            .iter()
            .flat_map(|text| looks.map(|look| (*text, look)))
            .map(|(text, look)| (text, look, line(&one, text, look.0, look.1)))
            .collect();
        for round in 0..40 {
            // Every round finds the fallback fonts for the first time.
            let fonts = AppleTextSystem::new();
            for (size, weight) in looks {
                line(&fonts, "warm", size, weight);
            }
            let first_fallback = fonts.state.read().fonts.len();
            let barrier = Barrier::new(THREADS);
            thread::scope(|scope| {
                for offset in 0..THREADS {
                    let (fonts, expected, barrier) = (&fonts, &expected, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        for ix in 0..expected.len() {
                            // Half of the threads set the same texts at the same time.
                            let ix = (ix + offset / 2 * round) % expected.len();
                            let (text, (size, weight), expected) = &expected[ix];
                            assert_eq!(&line(fonts, text, *size, *weight), expected);
                        }
                    });
                }
            });
            let state = fonts.state.read();
            let mut names: Vec<_> = state.fonts[first_fallback..]
                .iter()
                .map(|loaded| loaded.font.postscript_name().unwrap())
                .collect();
            let count = names.len();
            assert!(count > 3);
            names.sort();
            names.dedup();
            assert_eq!(names.len(), count, "a fallback font has two IDs");
        }
    }

    #[test]
    fn a_line_is_laid_out_while_another_thread_reads_the_fonts() {
        let fonts = Arc::new(AppleTextSystem::new());
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let text = "日本語 and more";
        let runs = [FontRun {
            len: text.len(),
            font_id,
        }];
        let expected = fonts.layout_line(text, px(13.), &runs).width;
        let reading = fonts.state.read();
        let (sender, receiver) = mpsc::channel();
        let laying_out = thread::spawn({
            let fonts = fonts.clone();
            move || sender.send(fonts.layout_line(text, px(13.), &runs).width)
        });
        let width = receiver.recv_timeout(Duration::from_secs(10));
        drop(reading);
        laying_out.join().unwrap().unwrap();
        assert_eq!(width, Ok(expected));
    }

    #[test]
    fn cached_styled_lines_are_laid_out_while_another_thread_reads_the_fonts() {
        let fonts = Arc::new(AppleTextSystem::new());
        let regular = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let bold = fonts.font_id(&font("Helvetica")).unwrap();
        let styled = "let answer = 42;";
        let tabbed = "a\tb\tc";
        let styled_runs = [
            FontRun {
                len: "let ".len(),
                font_id: bold,
            },
            FontRun {
                len: styled.len() - "let ".len(),
                font_id: regular,
            },
        ];
        let tabbed_runs = [FontRun {
            len: tabbed.len(),
            font_id: regular,
        }];
        let expected = [
            fonts.layout_line(styled, px(16.), &styled_runs).width,
            fonts.layout_line(tabbed, px(16.), &tabbed_runs).width,
        ];
        let reading = fonts.state.read();
        let (sender, receiver) = mpsc::channel();
        let laying_out = thread::spawn({
            let fonts = fonts.clone();
            move || {
                let widths = [
                    fonts.layout_line(styled, px(16.), &styled_runs).width,
                    fonts.layout_line(tabbed, px(16.), &tabbed_runs).width,
                ];
                sender.send(widths)
            }
        });
        let widths = receiver.recv_timeout(Duration::from_secs(10));
        drop(reading);
        laying_out.join().unwrap().unwrap();
        assert_eq!(widths, Ok(expected));
    }
}

// Some fonts may have no attributes despite `core_text` requiring them (and panicking).
// This is the same version as `core_text` has without `expect` calls.
mod lenient_font_attributes {
    use core_foundation::{
        base::{CFRetain, CFType, TCFType},
        string::{CFString, CFStringRef},
    };
    use core_text::font_descriptor::{
        CTFontDescriptor, CTFontDescriptorCopyAttribute, kCTFontFamilyNameAttribute,
    };

    pub(super) fn family_name(descriptor: &CTFontDescriptor) -> Option<String> {
        unsafe { get_string_attribute(descriptor, kCTFontFamilyNameAttribute) }
    }

    fn get_string_attribute(
        descriptor: &CTFontDescriptor,
        attribute: CFStringRef,
    ) -> Option<String> {
        unsafe {
            let value = CTFontDescriptorCopyAttribute(descriptor.as_concrete_TypeRef(), attribute);
            if value.is_null() {
                return None;
            }

            let value = CFType::wrap_under_create_rule(value);
            assert!(value.instance_of::<CFString>());
            let s = wrap_under_get_rule(value.as_CFTypeRef() as CFStringRef);
            Some(s.to_string())
        }
    }

    unsafe fn wrap_under_get_rule(reference: CFStringRef) -> CFString {
        unsafe {
            assert!(!reference.is_null(), "Attempted to create a NULL object.");
            let reference = CFRetain(reference as *const ::std::os::raw::c_void) as CFStringRef;
            TCFType::wrap_under_create_rule(reference)
        }
    }
}

#[cfg(test)]
mod optical_size_tests {
    use super::*;
    use gpui::{font, px};

    #[test]
    fn test_fallback_font_follows_the_optical_size() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        for text in ["שלום", "Բարեւ"] {
            let runs = [FontRun {
                font_id,
                len: text.len(),
            }];
            fonts.layout_line(text, px(12.), &runs);
            let line = fonts.layout_line(text, px(32.), &runs);

            let mut width = 0.;
            for run in &line.runs {
                let native = fonts.state.read().fonts[run.font_id.0]
                    .font
                    .native_font()
                    .clone_with_font_size(32.);
                let glyphs = run
                    .glyphs
                    .iter()
                    .map(|glyph| glyph.id.0 as u16)
                    .collect::<Vec<_>>();
                // SAFETY: `glyphs` holds `glyphs.len()` glyphs, and no advances are asked for.
                width += unsafe {
                    native.get_advances_for_glyphs(
                        0,
                        glyphs.as_ptr(),
                        std::ptr::null_mut(),
                        glyphs.len() as _,
                    )
                };
            }
            let expected = f32::from(line.width);
            assert!(
                (width as f32 - expected).abs() < 1.,
                "{text}: glyphs are {width} px wide in a {expected} px line"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CFNumber, CFString, CTFontTraits, MAX_GLYPH_DIM, MAX_SHAPED_RUN_TEXT, MAX_SIZED_FONTS,
        checked_raster_bounds, has_required_font_traits, join_clusters, kCTFontSlantTrait,
        kCTFontSymbolicTrait, kCTFontWeightTrait, kCTFontWidthTrait, may_join_another,
    };
    use crate::AppleTextSystem;
    use core_foundation::base::TCFType;
    use core_text::font::CTFontNameSpecifier;
    use gpui::{
        DevicePixels, FontFallbacks, FontId, FontRun, FontWeight, GlyphId, LineLayout,
        PlatformTextSystem, RenderGlyphParams, ShapedGlyph, font, point, px,
    };
    use std::{borrow::Cow, sync::Arc};
    use unicode_segmentation::{GraphemeCursor, UnicodeSegmentation};

    #[test]
    fn required_font_traits_must_be_present_and_numeric() {
        // SAFETY: Core Text owns these constant strings for the lifetime of the process.
        let mut pairs = unsafe {
            [
                CFString::wrap_under_get_rule(kCTFontSymbolicTrait),
                CFString::wrap_under_get_rule(kCTFontWidthTrait),
                CFString::wrap_under_get_rule(kCTFontWeightTrait),
                CFString::wrap_under_get_rule(kCTFontSlantTrait),
            ]
        }
        .map(|key| (key, CFNumber::from(0).as_CFType()));

        let valid = |pairs: &[_]| has_required_font_traits(&CTFontTraits::from_CFType_pairs(pairs));
        assert!(!valid(&pairs[..3]));
        assert!(valid(&pairs));
        pairs[3].1 = CFString::new("invalid").as_CFType();
        assert!(!valid(&pairs));
    }

    #[test]
    fn test_font_data_reopens_the_selected_face() {
        let fonts = AppleTextSystem::new();
        let mut font = font("Helvetica");
        font.weight = FontWeight::BOLD;
        let id = fonts.font_id(&font).unwrap();
        let data = fonts.font_data(id).unwrap();
        assert_eq!(data.index, 0);
        assert!(Arc::ptr_eq(&data.data, &fonts.font_data(id).unwrap().data));
        let reopened = core_text::font::new_from_buffer(data.data.as_ref().as_ref()).unwrap();
        let native = fonts.state.read().fonts[id.0].font.native_font();
        assert_eq!(
            reopened.get_string_by_name_key(CTFontNameSpecifier::PostScript),
            native.get_string_by_name_key(CTFontNameSpecifier::PostScript),
        );
    }

    #[test]
    fn fallback_skips_an_excluded_face_after_its_features_change() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Bold.ttf"
                )),
            ])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        let primary = fonts.font_id(&primary).unwrap();
        let mut fallback = font("GpuiTestFallback");
        let regular = fonts.font_id(&fallback).unwrap();
        assert_eq!(fonts.fallback_font(primary, 'y', &[]), Some(regular));

        fallback.features = gpui::FontFeatures::disable_ligatures();
        assert_ne!(fonts.font_id(&fallback).unwrap(), regular);
        fallback.weight = FontWeight::BOLD;
        let bold = fonts.font_id(&fallback).unwrap();
        assert_eq!(fonts.fallback_font(primary, 'y', &[regular]), Some(bold));
    }

    #[test]
    fn test_fallback_font_skips_excluded_face_in_app_cascade() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Bold.ttf"
                )),
            ])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        let primary = fonts.font_id(&primary).unwrap();
        let mut fallback = font("GpuiTestFallback");
        let regular = fonts.font_id(&fallback).unwrap();
        fallback.weight = FontWeight::BOLD;
        let bold = fonts.font_id(&fallback).unwrap();

        assert_eq!(fonts.glyph_for_char(primary, 'y'), None);
        assert_eq!(fonts.fallback_font(primary, 'y', &[]), Some(regular));
        assert_eq!(fonts.fallback_font(primary, 'y', &[regular]), Some(bold));
    }

    #[test]
    fn add_fonts_does_not_keep_faces_when_a_batch_fails() {
        let batch = || -> Vec<Cow<'static, [u8]>> {
            vec![
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
                )),
                Cow::Borrowed(b"not a font"),
            ]
        };
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestColor.ttf"
            ))])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        assert!(fonts.add_fonts(batch()).is_err());
        let primary = fonts.font_id(&primary).unwrap();
        let fallback_family = fonts.fallback_font(primary, 'y', &[]).map(|id| {
            fonts.state.read().fonts[id.0]
                .font
                .native_font()
                .family_name()
        });
        assert_ne!(fallback_family.as_deref(), Some("GpuiTestFallback"));

        let fonts = AppleTextSystem::new();
        assert!(fonts.add_fonts(batch()).is_err());
        assert!(fonts.state.read().added_faces.is_empty());
    }

    #[test]
    fn test_layout_line_sets_a_lone_run_at_its_exact_size() {
        use core_foundation::attributed_string::CFMutableAttributedString;
        use core_foundation::base::{CFRange, TCFType};
        use core_foundation::string::CFString;
        use core_text::line::CTLine;
        use core_text::string_attributes::kCTFontAttributeName;

        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let text = "Hamburgefonstiv 0123 Wafer";
        let bom = "\u{feff}";
        let with_bom = format!("{bom}{text}");
        for size in [11., 17., 22.] {
            let exact = fonts.state.read().fonts[font_id.0]
                .font
                .native_font()
                .clone_with_font_size(size as f64);
            let mut string = CFMutableAttributedString::new();
            string.replace_str(&CFString::new(text), CFRange::init(0, 0));
            let range = CFRange::init(0, string.char_len());
            unsafe { string.set_attribute(range, kCTFontAttributeName, &exact) };
            let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
            let width = line.get_typographic_bounds().width as f32;

            let layout = fonts.layout_line(
                text,
                px(size),
                &[FontRun {
                    font_id,
                    len: text.len(),
                }],
            );
            assert_eq!(f32::from(layout.width), width, "{size} px");

            // A run of only a BOM draws nothing, so it must not count as the previous run.
            let layout = fonts.layout_line(
                &with_bom,
                px(size),
                &[
                    FontRun {
                        font_id,
                        len: bom.len(),
                    },
                    FontRun {
                        font_id,
                        len: text.len(),
                    },
                ],
            );
            assert_eq!(f32::from(layout.width), width, "{size} px after a BOM run");
        }
    }

    #[test]
    fn tab_paragraph_styles_stay_bounded_while_the_font_size_animates() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for step in 0..MAX_SIZED_FONTS + 10 {
            fonts.layout_line(
                "a\tc",
                px(10. + step as f32 * 0.1),
                &[FontRun { font_id, len: 3 }],
            );
        }
        assert!(fonts.state.read().tab_paragraph_styles.len() <= MAX_SIZED_FONTS);
    }

    #[test]
    fn test_tab_paragraph_styles_are_cached_by_font_and_size() {
        let fonts = AppleTextSystem::new();
        let font_ids = [
            fonts.font_id(&font("Helvetica")).unwrap(),
            fonts.font_id(&font("Times")).unwrap(),
        ];
        let mut entry_count = 0;
        for font_id in font_ids {
            for font_size in [px(12.), px(24.)] {
                fonts.layout_line("abc", font_size, &[FontRun { font_id, len: 3 }]);
                assert_eq!(fonts.state.read().tab_paragraph_styles.len(), entry_count);
                fonts.layout_line("a\tc", font_size, &[FontRun { font_id, len: 3 }]);
                entry_count += 1;
                let style = {
                    let state = fonts.state.read();
                    assert_eq!(state.tab_paragraph_styles.len(), entry_count);
                    state
                        .tab_paragraph_styles
                        .get(&(font_id, font_size))
                        .map(|style| style.0.as_CFTypeRef())
                };
                assert!(style.is_some());
                for text in ["def", "\t", "a\tb"] {
                    fonts.layout_line(
                        text,
                        font_size,
                        &[FontRun {
                            font_id,
                            len: text.len(),
                        }],
                    );
                    let state = fonts.state.read();
                    assert_eq!(state.tab_paragraph_styles.len(), entry_count);
                    assert_eq!(
                        state
                            .tab_paragraph_styles
                            .get(&(font_id, font_size))
                            .map(|style| style.0.as_CFTypeRef()),
                        style
                    );
                }
            }
        }
    }

    #[test]
    fn test_system_ui_font_works_as_a_fallback() {
        let fonts = AppleTextSystem::new();
        // Courier lacks these characters.
        let text = "₽→ы";
        let shape = |fallback: &str| {
            let mut primary = font("Courier");
            primary.fallbacks = Some(FontFallbacks::from_fonts(vec![fallback.into()]));
            let font_id = fonts.font_id(&primary).unwrap();
            let len = text.len();
            fonts
                .layout_line(text, px(16.), &[FontRun { font_id, len }])
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph.id)))
                .collect::<Vec<_>>()
        };
        assert_eq!(shape(".SystemUIFont"), shape(".AppleSystemUIFont"));
    }

    #[test]
    fn test_layout_line_shapes_repeated_runs_like_the_whole_line() {
        const TOKENS: [&str; 20] = [
            "self", ".", "(", ")", " ", "    ", "->", "=>", "!=", "::", "fi", "ffi", "AV", "To",
            "let", "0x1F", "//", "\"a b\"", "www", "-",
        ];
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!(
                    "../../../assets/fonts/lilex/Lilex-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
            ])
            .unwrap();
        // The last font lacks most of the characters.
        let font_ids = ["Lilex", ".SystemUIFont", "Helvetica", "GpuiTestColor"]
            .map(|family| fonts.font_id(&font(family)).unwrap());
        let mut seed = 1u32;
        let mut random = |end: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) as usize % end
        };
        for line_index in 0..2_000 {
            let font_size = px([12., 13.5, 15.][random(3)]);
            let mut text = String::new();
            let mut runs = Vec::new();
            for _ in 0..2 + random(6) {
                let start = text.len();
                for _ in 0..random(3) {
                    text.push_str(TOKENS[random(TOKENS.len())]);
                }
                // Most lines use one font, like highlighted code.
                let font_id = font_ids[if line_index % 2 == 0 {
                    line_index / 2 % font_ids.len()
                } else {
                    random(font_ids.len())
                }];
                let len = text.len() - start;
                runs.push(FontRun { font_id, len });
            }
            let line = fonts.layout_line(&text, font_size, &runs);

            // Only ASCII runs are shaped on their own, so another letter has the whole line shaped.
            runs.push(FontRun {
                font_id: font_ids[0],
                len: "é".len(),
            });
            let whole = fonts.layout_line(&format!("{text}é"), font_size, &runs);

            let glyphs = |line: &LineLayout| {
                line.runs
                    .iter()
                    .flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph.clone())))
                    .collect::<Vec<_>>()
            };
            let mut expected = glyphs(&whole);
            let (_, end) = expected.pop().unwrap();
            let actual = glyphs(&line);
            assert_eq!(actual.len(), expected.len(), "{text:?} {runs:?}");
            for ((font_id, glyph), (expected_font_id, expected)) in actual.iter().zip(&expected) {
                assert_eq!(font_id, expected_font_id, "{text:?} {runs:?}");
                assert_eq!(glyph.id, expected.id, "{text:?} {runs:?}");
                assert_eq!(glyph.index, expected.index, "{text:?} {runs:?}");
                assert_eq!(glyph.is_emoji, expected.is_emoji, "{text:?} {runs:?}");
                let offset = glyph.position - expected.position;
                assert!(
                    offset.x.abs() < px(0.001) && offset.y.abs() < px(0.001),
                    "{text:?} {runs:?}: {glyph:?} instead of {expected:?}"
                );
            }
            assert!(
                (line.width - end.position.x).abs() < px(0.001),
                "{text:?} {runs:?}"
            );
        }
    }

    #[test]
    fn test_layout_line_reuses_sized_fonts() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let runs = [FontRun { font_id, len: 2 }, FontRun { font_id, len: 3 }];
        fonts.layout_line("fi fl", px(16.), &runs);
        let first = fonts.sized_fonts.0.read().clone();
        fonts.layout_line("fi fl", px(16.), &runs);
        let second = fonts.sized_fonts.0.read().clone();

        // The exact size and its `next_up()` neighbour for the second run.
        assert_eq!(first.len(), 2);
        for (key, font) in &first {
            // `CTFont`'s `==` is `CFEqual`, which holds for a rebuilt copy too.
            assert_eq!(
                font.as_concrete_TypeRef(),
                second[key].as_concrete_TypeRef()
            );
        }
    }

    #[test]
    fn test_mirrored_emoji_keep_their_color() {
        let fonts = AppleTextSystem::new();
        let system_font = fonts.font_id(&font(".SystemUIFont")).unwrap();
        for text in ["🚶", "🚶‍➡️", "🏃🏽‍➡️", "🧑‍🦽‍➡️"] {
            let run = FontRun {
                len: text.len(),
                font_id: system_font,
            };
            let line = fonts.layout_line(text, px(26.), &[run]);
            if line.runs.iter().map(|run| run.glyphs.len()).sum::<usize>() != 1 {
                // Apple Color Emoji has mirrored emoji since macOS 14.4.
                continue;
            }
            let (font_id, glyph) = (line.runs[0].font_id, &line.runs[0].glyphs[0]);
            assert!(glyph.is_emoji, "{text}");
            let params = RenderGlyphParams {
                font_id,
                glyph_id: glyph.id,
                font_size: px(26.),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: glyph.is_emoji,
                subpixel_rendering: false,
                dilation: 0,
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let (_, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
            assert!(
                bitmap
                    .chunks_exact(4)
                    .any(|pixel| pixel[3] == 255 && pixel[0].abs_diff(pixel[2]) > 64),
                "{text}"
            );
        }
    }

    #[test]
    fn test_layout_line_bounds_its_sized_fonts() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for step in 0..MAX_SIZED_FONTS + 10 {
            let size = px(10. + step as f32 / 64.);
            fonts.layout_line("a", size, &[FontRun { font_id, len: 1 }]);
        }
        assert!(fonts.sized_fonts.0.read().len() <= MAX_SIZED_FONTS);
    }

    #[test]
    fn test_shaped_runs_merge_across_empty_runs_and_promote_fallback() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestColor.ttf"
            ))])
            .unwrap();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let color = fonts.font_id(&font("GpuiTestColor")).unwrap();
        let mut runs = [
            FontRun { font_id, len: 2 },
            FontRun {
                font_id: color,
                len: 0,
            },
            FontRun { font_id, len: 2 },
        ];
        for _ in 0..2 {
            let line = fonts.layout_line("abcd", px(16.), &runs);
            assert_eq!(line.runs.len(), 1);
            assert_eq!(
                line.runs[0]
                    .glyphs
                    .iter()
                    .map(|g| g.index)
                    .collect::<Vec<_>>(),
                [0, 1, 2, 3]
            );
        }
        runs[0].font_id = color;
        fonts.layout_line("abcd", px(16.), &runs);
        fonts.state.write().shaped_runs.current.text_len = MAX_SHAPED_RUN_TEXT;
        for _ in 0..2 {
            let line = fonts.layout_line("abcd", px(16.), &runs);
            assert_ne!(line.runs[0].font_id, color);
            let state = fonts.state.read();
            let current = &state.shaped_runs.current;
            let key = (
                color,
                if state.fonts[color.0].scales_linearly() {
                    super::LINEAR_CACHE_SIZE_BITS
                } else {
                    16f32.to_bits()
                },
            );
            assert!(current.runs[&key]["ab"].is_none());
            assert_eq!(current.text_len, 4);
        }
    }

    #[test]
    fn test_shaped_runs_are_kept_while_used_and_bounded() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let cache_size_key = if fonts.state.read().fonts[font_id.0].scales_linearly() {
            super::LINEAR_CACHE_SIZE_BITS
        } else {
            16f32.to_bits()
        };
        let mut kept = None;
        for step in 0..MAX_SHAPED_RUN_TEXT {
            let runs = [FontRun { font_id, len: 3 }, FontRun { font_id, len: 5 }];
            fonts.layout_line(&format!("let{step:05}"), px(16.), &runs);

            let state = fonts.state.read();
            let cache = &state.shaped_runs;
            assert!(cache.current.text_len <= MAX_SHAPED_RUN_TEXT + 8);
            assert!(cache.previous.text_len <= MAX_SHAPED_RUN_TEXT + 8);
            let run = [&cache.current, &cache.previous]
                .into_iter()
                .find_map(|generation| {
                    generation
                        .runs
                        .get(&(font_id, cache_size_key))?
                        .get("let")?
                        .as_ref()
                })
                .unwrap();
            let glyphs = run.glyphs.as_ptr();
            assert_eq!(*kept.get_or_insert(glyphs), glyphs);
        }
    }

    #[test]
    fn test_rasterization_caches_fonts_not_sized_by_layout() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        // Like a fallback face, this font has no layout entry at the requested size.
        let params = RenderGlyphParams {
            font_id,
            glyph_id: fonts.glyph_for_char(font_id, 'o').unwrap(),
            font_size: px(30.),
            scale_factor: 2.,
            subpixel_variant: Default::default(),
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let key = (font_id, f32::from(params.font_size).to_bits());
        let bounds = fonts.glyph_raster_bounds(&params).unwrap();
        let measured = fonts.sized_fonts.0.read()[&key].clone();
        fonts.rasterize_glyph(&params, bounds).unwrap();
        assert_eq!(
            measured.as_concrete_TypeRef(),
            fonts.sized_fonts.0.read()[&key].as_concrete_TypeRef()
        );

        // Cached bounds may outlive the sized font.
        fonts.sized_fonts.0.write().clear();
        fonts.rasterize_glyph(&params, bounds).unwrap();
        assert!(fonts.sized_fonts.0.read().contains_key(&key));
    }

    #[test]
    fn test_glyph_context_reuse() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let mut params = RenderGlyphParams {
            font_id,
            glyph_id: fonts.glyph_for_char(font_id, 'j').unwrap(),
            font_size: px(16.),
            scale_factor: 1.,
            subpixel_variant: point(2, 0),
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let rasterize =
            |p: &RenderGlyphParams| fonts.rasterize_glyph(p, fonts.raster_bounds(p)).unwrap();
        let first = rasterize(&params);
        let original = params.clone();
        params.glyph_id = fonts.glyph_for_char(font_id, 'W').unwrap();
        params.scale_factor = 3.;
        params.dilation = 3;
        rasterize(&params);
        assert_eq!(rasterize(&original), first);
    }

    #[test]
    fn test_unsmoothed_glyphs_are_thinner() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let ink = |dilation| {
            let params = RenderGlyphParams {
                font_id,
                glyph_id: fonts.glyph_for_char(font_id, 'o').unwrap(),
                font_size: px(13.),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: false,
                subpixel_rendering: false,
                dilation,
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let (_, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
            bitmap.iter().map(|&a| a as u32).sum::<u32>()
        };
        assert!(ink(gpui::UNSMOOTHED_GLYPH) > 0);
        assert!(ink(gpui::UNSMOOTHED_GLYPH) <= ink(0));
        assert!(ink(gpui::UNSMOOTHED_GLYPH) < ink(4));
    }

    #[test]
    fn test_emoji_sit_where_a_line_of_text_puts_them() {
        let fonts = AppleTextSystem::new();
        let text = "😀";
        let system_font = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let run = FontRun {
            len: text.len(),
            font_id: system_font,
        };
        let line = fonts.layout_line(text, px(26.), &[run]);
        let (font_id, glyph) = (line.runs[0].font_id, &line.runs[0].glyphs[0]);
        assert!(glyph.is_emoji);
        let glyph_id = glyph.id;
        for font_size in [12., 13., 15., 18., 22., 26., 30., 32.] {
            let params = RenderGlyphParams {
                font_id,
                glyph_id,
                font_size: px(font_size),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: true,
                subpixel_rendering: false,
                dilation: 0,
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let (size, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
            let rows = |bitmap: &[u8], width: usize| {
                bitmap
                    .chunks_exact(width * 4)
                    .rposition(|row| row.chunks_exact(4).any(|pixel| pixel[3] > 0))
                    .unwrap() as i32
            };
            let last = rows(&bitmap, size.width.0 as usize) + bounds.origin.y.0;

            const SIDE: usize = 128;
            const BASELINE: i32 = 32;
            let mut context = crate::text_system::glyph_context(None, SIDE, SIDE, true);
            context.scale(2., 2.);
            let native = fonts.state.read().fonts[font_id.0]
                .font
                .native_font()
                .clone_with_font_size(font_size as f64);
            native.draw_glyphs(
                &[glyph_id.0 as _],
                &[core_graphics::geometry::CGPoint::new(
                    8.,
                    BASELINE as f64 / 2.,
                )],
                context.clone(),
            );
            let line = rows(context.data(), SIDE) - (SIDE as i32 - BASELINE);
            assert_eq!(last, line, "{font_size}");
        }
    }

    #[test]
    fn test_round_glyphs_fit_their_raster_bounds() {
        let fonts = AppleTextSystem::new();
        const MARGIN: usize = 16;
        for (weight, ch) in [(FontWeight::NORMAL, 'o'), (FontWeight::BOLD, '0')] {
            let mut system_font = font(".SystemUIFont");
            system_font.weight = weight;
            let font_id = fonts.font_id(&system_font).unwrap();
            let glyph_id = fonts.glyph_for_char(font_id, ch).unwrap();
            for (font_size, scale_factor) in
                [(16., 1.), (30., 2.), (48., 2.), (128., 2.), (96., 3.)]
            {
                let label = format!("{ch:?} at {font_size} px, {scale_factor}x, weight {weight:?}");
                let params = RenderGlyphParams {
                    font_id,
                    glyph_id,
                    font_size: px(font_size),
                    subpixel_variant: point(0, 0),
                    scale_factor,
                    is_emoji: false,
                    subpixel_rendering: false,
                    dilation: 0,
                };
                let bounds = fonts.glyph_raster_bounds(&params).unwrap();
                let (bitmap_size, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
                // Render with room on every side to expose ink clipped by the normal bounds.
                let wide = bounds.dilate(DevicePixels(MARGIN as i32));
                let (wide_size, wide_bitmap) = fonts.rasterize_glyph(&params, wide).unwrap();
                assert!(wide_bitmap.iter().any(|&a| a != 0), "{label}: blank glyph");

                let width = bitmap_size.width.0 as usize;
                let wide_width = wide_size.width.0 as usize;
                let mut padded = vec![0; wide_bitmap.len()];
                for (y, row) in bitmap.chunks_exact(width).enumerate() {
                    let start = (y + MARGIN) * wide_width + MARGIN;
                    padded[start..start + width].copy_from_slice(row);
                }
                assert!(padded == wide_bitmap, "{label}: clipped or shifted glyph");
            }
        }
    }

    #[test]
    fn test_named_weights_select_their_faces() {
        let fonts = AppleTextSystem::new();
        for (family, weight, face) in [
            (".SystemUIFont", FontWeight::NORMAL, "Regular"),
            (".SystemUIFont", FontWeight::MEDIUM, "Medium"),
            (".SystemUIFont", FontWeight::SEMIBOLD, "Semibold"),
            (".SystemUIFont", FontWeight::BOLD, "Bold"),
            (".SystemUIFont", FontWeight::EXTRA_BOLD, "Heavy"),
            (".SystemUIFont", FontWeight::BLACK, "Black"),
            ("Helvetica Neue", FontWeight::MEDIUM, "Medium"),
            ("Avenir Next", FontWeight::MEDIUM, "Medium"),
        ] {
            let mut font = font(family);
            font.weight = weight;
            let id = fonts.font_id(&font).unwrap();
            let name = fonts.state.read().fonts[id.0].font.postscript_name();
            let name = name.unwrap();
            assert!(name.ends_with(&format!("-{face}")), "{weight:?}: {name}");
        }
    }

    #[test]
    fn test_text_with_a_font_size_of_zero_takes_no_space() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for lengths in [&[5][..], &[2, 3]] {
            let runs: Vec<_> = lengths
                .iter()
                .map(|&len| FontRun { font_id, len })
                .collect();
            let layout = fonts.layout_line("a\tbcd", px(0.), &runs);
            assert_eq!((layout.width, layout.len), (px(0.), 5));
            assert!(layout.runs.is_empty());
        }
    }

    #[test]
    fn test_color_layers_fit_their_raster_bounds() {
        let color: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        let color_v1: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColorV1.ttf");
        for (family, data) in [("GpuiTestColor", color), ("GpuiTestColorV1", color_v1)] {
            let fonts = AppleTextSystem::new();
            fonts.add_fonts(vec![Cow::Borrowed(data)]).unwrap();
            let font_id = fonts.font_id(&font(family)).unwrap();
            let params = RenderGlyphParams {
                font_id,
                glyph_id: fonts.glyph_for_char(font_id, 'A').unwrap(),
                font_size: px(48.),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: true,
                subpixel_rendering: false,
                dilation: 0,
            };
            let ink = |bounds| {
                let (_, pixels) = fonts.rasterize_glyph(&params, bounds).unwrap();
                pixels.chunks_exact(4).filter(|pixel| pixel[3] > 0).count()
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let all = ink(bounds.dilate(DevicePixels(200)));
            assert_eq!(ink(bounds), all, "{family}: clipped glyph");
        }
    }

    #[test]
    fn characters_that_stand_alone_have_letter_boundaries_on_both_sides() {
        for character in ('\0'..=char::MAX).filter(|&character| !may_join_another(character)) {
            let text = format!("a{character}a");
            for index in [1, 1 + character.len_utf8()] {
                let mut cursor = GraphemeCursor::new(index, text.len(), true);
                assert_eq!(
                    cursor.is_boundary(&text, 0),
                    Ok(true),
                    "{character:?} at {index}"
                );
            }
        }
    }

    #[test]
    fn carets_around_arabic_words_stand_at_their_edges() {
        let system = AppleTextSystem::new();
        let font_id = system.font_id(&font(".SystemUIFont")).unwrap();
        // The system font draws the dots of في with glyphs of their own, and لإ with one glyph.
        for word in ["في", "ل\u{652}إ\u{650}س", "الْإِسْلَامُ"] {
            let len = word.len();
            let layout = system.layout_line(word, px(16.), &[FontRun { len, font_id }]);
            let caret = |index| {
                let bounds = layout.caret_bounds_for_index(index, px(20.));
                bounds.unwrap().origin.x
            };
            assert_eq!((caret(0), caret(len)), (layout.width, px(0.)), "{word}");
        }
    }

    #[test]
    fn letters_that_trade_places_join_and_others_stay_apart() {
        // Returns the place of each glyph in the run before, and its cluster.
        let clusters = |text: &str, indices: &[usize], is_right_to_left| {
            let mut glyphs = indices
                .iter()
                .enumerate()
                .map(|(ix, &index)| ShapedGlyph {
                    id: GlyphId(ix as u32),
                    position: point(px(ix as f32), px(0.)),
                    index,
                    is_emoji: false,
                })
                .collect::<Vec<_>>();
            let letter_starts = text.grapheme_indices(true).map(|(ix, _)| ix);
            join_clusters(
                text,
                &letter_starts.collect::<Vec<_>>(),
                &mut glyphs,
                is_right_to_left,
            );
            glyphs
                .iter()
                .map(|glyph| (glyph.id.0, glyph.index))
                .collect::<Vec<_>>()
        };
        // The first letter of ರ್ಮ is drawn after the second, and they are two graphemes.
        assert_eq!(
            clusters("ಅರ್ಮಅ", &[0, 9, 3, 12], false),
            [(0, 0), (1, 3), (2, 3), (3, 12)]
        );
        // The last of three letters is drawn before the others, so all of them join.
        assert_eq!(
            clusters("abcde", &[0, 3, 1, 2, 4], false),
            [(0, 0), (1, 1), (2, 1), (3, 1), (4, 4)]
        );
        // A run of its own for the last letter and its mark.
        assert_eq!(clusters("कमि", &[6, 3], false), [(0, 3), (1, 3)]);
        // Only the letter tells the left edge of its cluster, so it comes before its marks.
        assert_eq!(
            clusters("ש\u{5b8}\u{5c1}ל", &[6, 2, 4, 0], true),
            [(0, 6), (3, 0), (1, 0), (2, 0)]
        );
        // Some fonts draw the dots of a letter with a glyph of their own.
        assert_eq!(clusters("ن", &[0, 0], true), [(1, 0), (0, 0)]);
        assert_eq!(
            clusters("زن\u{650}", &[4, 2, 2, 0, 0], true),
            [(2, 2), (1, 2), (0, 2), (4, 0), (3, 0)]
        );
        // The system font draws lam and alef with one glyph, which gets the index of the lam. The
        // mark on the alef belongs to it too.
        assert_eq!(
            clusters("ل\u{652}إ\u{650}س", &[8, 6, 2, 0], true),
            [(0, 8), (3, 0), (2, 0), (1, 0)]
        );
        // One glyph for three letters, with marks on the second and third.
        assert_eq!(
            clusters("لل\u{651}ه\u{650}", &[8, 4, 0], true),
            [(2, 0), (1, 0), (0, 0)]
        );
        // Core Text gives no glyph of र्टी the index of the र, but it is a letter of its own.
        assert_eq!(
            clusters("पार्टी", &[0, 3, 12, 15], false),
            [(0, 0), (1, 0), (2, 6), (3, 6)]
        );
        // The vowel sign of the third letter is drawn before the ligature with the second.
        assert_eq!(
            clusters("ಸ್ತ್ರೀ", &[0, 3, 9, 15], false),
            [(0, 0), (1, 0), (2, 0), (3, 0)]
        );
        // The letter of the mark is in another run.
        assert_eq!(clusters("a\u{301}b", &[1, 3], false), [(0, 1), (1, 3)]);
        assert_eq!(clusters("", &[], false), []);
    }

    #[test]
    fn test_linear_shaped_runs_share_cache_across_sizes_and_match_core_text() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!(
                    "../../../assets/fonts/lilex/Lilex-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!(
                    "../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"
                )),
            ])
            .unwrap();
        let lilex = fonts.font_id(&font("Lilex")).unwrap();
        let plex = fonts.font_id(&font("IBM Plex Sans")).unwrap();
        let system = fonts.font_id(&font(".SystemUIFont")).unwrap();

        let zoom_sizes = [11.0f32, 11.0997, 13.4925, 16.0, 20.0, 27.5];
        for (label, font_id, expect_linear) in [
            ("Lilex", lilex, true),
            ("IBM Plex Sans", plex, true),
            (".SystemUIFont", system, false),
        ] {
            let line_a = "fn layout_line(text: &str, font_size: Pixels) -> LineLayout {";
            let runs_a = [
                FontRun { font_id, len: 3 },
                FontRun { font_id, len: 11 },
                FontRun { font_id, len: 1 },
                FontRun { font_id, len: 12 },
                FontRun { font_id, len: 18 },
                FontRun {
                    font_id,
                    len: line_a.len() - 45,
                },
            ];
            // Partial-hit line sharing several runs with `line_a` and adding multiple new runs
            // (including duplicates) to exercise missing-run deduplication and batching.
            let line_b = "fn fresh_one(text: &str, fresh_two: Pixels) -> fresh_one {";
            let runs_b = [
                FontRun { font_id, len: 3 },
                FontRun { font_id, len: 9 },
                FontRun { font_id, len: 1 },
                FontRun { font_id, len: 12 },
                FontRun { font_id, len: 9 },
                FontRun { font_id, len: 13 },
                FontRun { font_id, len: 9 },
                FontRun {
                    font_id,
                    len: line_b.len() - 56,
                },
            ];

            for &size in &zoom_sizes {
                let font_size = px(size);
                for (text, runs) in [(line_a, &runs_a[..]), (line_b, &runs_b[..])] {
                    let actual = fonts.layout_line(text, font_size, runs);
                    // Append a non-ASCII char so the whole line shapes directly through Core Text.
                    let mut ref_runs = runs.to_vec();
                    ref_runs.push(FontRun {
                        font_id,
                        len: "é".len(),
                    });
                    let whole = fonts.layout_line(&format!("{text}é"), font_size, &ref_runs);
                    let actual_glyphs: Vec<_> = actual
                        .runs
                        .iter()
                        .flat_map(|r| r.glyphs.iter().map(|g| (r.font_id, g.clone())))
                        .collect();
                    let mut expected_glyphs: Vec<_> = whole
                        .runs
                        .iter()
                        .flat_map(|r| r.glyphs.iter().map(|g| (r.font_id, g.clone())))
                        .collect();
                    let (_, end_glyph) = expected_glyphs.pop().unwrap();
                    assert_eq!(
                        actual_glyphs.len(),
                        expected_glyphs.len(),
                        "{label} {size}px {text:?}"
                    );
                    for ((af, ag), (ef, eg)) in actual_glyphs.iter().zip(&expected_glyphs) {
                        assert_eq!(af, ef, "{label} {size}px");
                        assert_eq!(ag.id, eg.id, "{label} {size}px");
                        assert_eq!(ag.index, eg.index, "{label} {size}px");
                        assert_eq!(ag.is_emoji, eg.is_emoji, "{label} {size}px");
                        let diff = ag.position - eg.position;
                        assert!(
                            diff.x.abs() < px(0.001) && diff.y.abs() < px(0.001),
                            "{label} {size}px: {ag:?} vs {eg:?}"
                        );
                    }
                    assert!(
                        (actual.width - end_glyph.position.x).abs() < px(0.001),
                        "{label} {size}px width {} vs {}",
                        f32::from(actual.width),
                        f32::from(end_glyph.position.x)
                    );
                }
            }

            let size_buckets = fonts
                .state
                .read()
                .shaped_runs
                .current
                .runs
                .keys()
                .filter(|&&(fid, _)| fid == font_id)
                .count();
            if expect_linear {
                assert_eq!(
                    size_buckets, 1,
                    "{label} should share a single unit-em ShapedRunCache bucket across all zoom sizes"
                );
            } else {
                assert!(
                    size_buckets > 1,
                    "{label} must keep separate per-size ShapedRunCache buckets"
                );
            }
        }
    }

    #[test]
    fn test_invalid_oversized_and_overflowing_glyph_and_layout_inputs_are_rejected() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let glyph_id = fonts.glyph_for_char(font_id, 'A').unwrap();
        let make = |font_size: f32, scale_factor: f32, is_emoji: bool| RenderGlyphParams {
            font_id,
            glyph_id,
            font_size: px(font_size),
            subpixel_variant: point(0, 0),
            scale_factor,
            is_emoji,
            subpixel_rendering: false,
            dilation: 0,
        };

        // Non-positive, non-finite, and oversized sizes must return empty raster bounds and
        // never leak Core Text's default 12pt face or overflow `Bounds::dilate`.
        for is_emoji in [false, true] {
            for (font_size, scale_factor) in [
                (0.0, 1.0),
                (-16.0, 1.0),
                (f32::NAN, 1.0),
                (f32::INFINITY, 1.0),
                (f32::NEG_INFINITY, 1.0),
                (16.0, 0.0),
                (16.0, -1.0),
                (16.0, f32::NAN),
                (16.0, f32::INFINITY),
                (16.0, f32::NEG_INFINITY),
                (10_000.0, 1.0),
                (4096.0, 2.0),
            ] {
                let params = make(font_size, scale_factor, is_emoji);
                let bounds = fonts.glyph_raster_bounds(&params).unwrap();
                assert!(
                    bounds.size.width.0 == 0 && bounds.size.height.0 == 0,
                    "expected empty bounds for is_emoji={is_emoji}, font_size={font_size}, scale_factor={scale_factor}, got {bounds:?}"
                );
                if !font_size.is_finite()
                    || font_size <= 0.0
                    || !scale_factor.is_finite()
                    || scale_factor <= 0.0
                {
                    let valid_bounds = gpui::Bounds::new(
                        point(DevicePixels(0), DevicePixels(0)),
                        gpui::size(DevicePixels(4), DevicePixels(4)),
                    );
                    assert!(
                        fonts.rasterize_glyph(&params, valid_bounds).is_err(),
                        "expected rasterize_glyph Err for is_emoji={is_emoji}, font_size={font_size}, scale_factor={scale_factor}"
                    );
                }
            }
        }

        // Direct `rasterize_glyph` calls with negative, zero, overflowing, or oversized bounds
        // must return `Err` instead of panicking or OOMing.
        let valid_params = make(16.0, 1.0, false);
        for bad_bounds in [
            gpui::Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                gpui::size(DevicePixels(0), DevicePixels(8)),
            ),
            gpui::Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                gpui::size(DevicePixels(-7), DevicePixels(-9)),
            ),
            gpui::Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                gpui::size(DevicePixels(i32::MAX), DevicePixels(4)),
            ),
            gpui::Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                gpui::size(DevicePixels(MAX_GLYPH_DIM + 1), DevicePixels(4)),
            ),
            gpui::Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                gpui::size(DevicePixels(4), DevicePixels(MAX_GLYPH_DIM + 1)),
            ),
        ] {
            assert!(
                fonts.rasterize_glyph(&valid_params, bad_bounds).is_err(),
                "expected Err for {bad_bounds:?}"
            );
        }

        // Subpixel padding pushing width over `MAX_GLYPH_DIM` is also rejected.
        let mut padded_params = valid_params.clone();
        padded_params.subpixel_variant = point(1, 0);
        assert!(
            fonts
                .rasterize_glyph(
                    &padded_params,
                    gpui::Bounds::new(
                        point(DevicePixels(0), DevicePixels(0)),
                        gpui::size(DevicePixels(MAX_GLYPH_DIM), DevicePixels(4)),
                    ),
                )
                .is_err()
        );

        // Subnormal positive scale that would overflow `subpixel_shift / scale_factor` to
        // infinity is rejected instead of passing `INFINITY` to CoreText.
        let mut subnormal_scale = padded_params;
        subnormal_scale.scale_factor = f32::from_bits(1);
        assert!(
            fonts
                .rasterize_glyph(
                    &subnormal_scale,
                    gpui::Bounds::new(
                        point(DevicePixels(0), DevicePixels(0)),
                        gpui::size(DevicePixels(4), DevicePixels(4)),
                    ),
                )
                .is_err()
        );

        // Extreme origins like `i32::MIN` must not panic in baseline translation.
        assert!(
            fonts
                .rasterize_glyph(
                    &valid_params,
                    gpui::Bounds::new(
                        point(DevicePixels(i32::MIN), DevicePixels(0)),
                        gpui::size(DevicePixels(4), DevicePixels(4)),
                    ),
                )
                .is_ok()
        );

        // Out-of-range glyph IDs and unknown font IDs are rejected cleanly.
        let mut bad_glyph = valid_params.clone();
        bad_glyph.glyph_id = GlyphId(u32::from(u16::MAX) + 1);
        assert!(fonts.glyph_raster_bounds(&bad_glyph).is_err());
        assert!(
            fonts
                .rasterize_glyph(
                    &bad_glyph,
                    gpui::Bounds::new(
                        point(DevicePixels(0), DevicePixels(0)),
                        gpui::size(DevicePixels(4), DevicePixels(4)),
                    ),
                )
                .is_err()
        );

        let mut bad_font = valid_params;
        bad_font.font_id = FontId(usize::MAX);
        assert_eq!(
            fonts.glyph_raster_bounds(&bad_font).unwrap(),
            gpui::Bounds::default()
        );
        assert!(
            fonts
                .rasterize_glyph(
                    &bad_font,
                    gpui::Bounds::new(
                        point(DevicePixels(0), DevicePixels(0)),
                        gpui::size(DevicePixels(4), DevicePixels(4)),
                    ),
                )
                .is_err()
        );

        // Non-finite and negative font sizes in `layout_line` must produce an empty layout and
        // never poison `SizedFonts`.
        let cached_before = fonts.sized_fonts.0.read().len();
        let runs = [FontRun { font_id, len: 3 }];
        for size in [0.0, -16.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let layout = fonts.layout_line("abc", px(size), &runs);
            assert!(
                layout.runs.is_empty() && layout.width == px(0.0) && layout.len == 3,
                "expected empty layout for font_size={size}, got width={:?} runs={}",
                layout.width,
                layout.runs.len()
            );
        }
        assert_eq!(fonts.sized_fonts.0.read().len(), cached_before);

        // Helper boundary checks for `checked_raster_bounds`.
        assert!(checked_raster_bounds(0.0, 0.0, 10.0, 10.0, point(0, 0)).is_some());
        assert!(
            checked_raster_bounds(0.0, 0.0, (MAX_GLYPH_DIM - 2) as f64, 1.0, point(0, 0)).is_some()
        );
        assert!(
            checked_raster_bounds(0.0, 0.0, (MAX_GLYPH_DIM - 2) as f64, 1.0, point(1, 0)).is_none()
        );
        assert!(
            checked_raster_bounds(0.0, 0.0, (MAX_GLYPH_DIM - 1) as f64, 1.0, point(0, 0)).is_none()
        );
        assert!(checked_raster_bounds(10.0, 0.0, 5.0, 10.0, point(0, 0)).is_none());
        assert!(checked_raster_bounds(f64::NAN, 0.0, 10.0, 10.0, point(0, 0)).is_none());
        assert!(
            checked_raster_bounds(
                f64::from(i32::MIN),
                0.0,
                f64::from(i32::MIN) + 4.0,
                4.0,
                point(0, 0)
            )
            .is_none()
        );
    }
}
