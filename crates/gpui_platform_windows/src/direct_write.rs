mod colr_v1;
mod d2d_color_glyph;
mod fallback_fonts;
mod glyph_batches;
mod plain_emoji;
mod plain_text;
mod shaped_words;
mod shaping_locale;
mod simple_text;
mod svg_glyph;

use std::{
    borrow::Cow,
    cell::Cell,
    ffi::{c_uint, c_void},
    hash::{Hash, Hasher},
    mem::ManuallyDrop,
    ops::Deref,
    ptr, slice,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result};
use gpui_util::{
    ResultExt,
    collections::{FxHashMap, FxHashSet},
    defer,
    font_data_cache::FontDataCache,
    maybe,
};
use parking_lot::{Mutex, RwLock, RwLockUpgradableReadGuard, RwLockWriteGuard};
use smallvec::SmallVec;
use unicode_segmentation::UnicodeSegmentation as _;
use windows::{
    Win32::{
        Foundation::*,
        Globalization::GetUserDefaultLocaleName,
        Graphics::{DirectWrite::*, Gdi::LOGFONTW},
        System::SystemServices::LOCALE_NAME_MAX_LENGTH,
        UI::WindowsAndMessaging::*,
    },
    core::*,
};
use windows_numerics::Vector2;

use gpui::*;

use fallback_fonts::FallbackFonts;
use glyph_batches::GlyphBatches;
use plain_emoji::KnownEmoji;
use plain_text::{PlainTextAnalyzer, PlainTextScratch};
use shaped_words::ShapedWords;

pub(crate) struct FontRenderingParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    #[cfg(feature = "d3d11")]
    subpixel_enhanced_contrast: f32,
    #[cfg(feature = "d3d11")]
    is_bgr: bool,
}

#[cfg(feature = "d3d11")]
impl From<&FontRenderingParams> for gpui_renderer_d3d11::FontRenderingParams {
    fn from(params: &FontRenderingParams) -> Self {
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        } = *params;
        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        }
    }
}

/// Returns the process-wide snapshot of DirectWrite's default rendering parameters.
pub(crate) fn system_font_rendering_params() -> &'static FontRenderingParams {
    static PARAMS: OnceLock<FontRenderingParams> = OnceLock::new();
    PARAMS.get_or_init(|| unsafe {
        let factory: IDWriteFactory5 = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).unwrap();
        let params: IDWriteRenderingParams1 =
            factory.CreateRenderingParams().unwrap().cast().unwrap();
        FontRenderingParams {
            gamma_ratios: gpui::get_gamma_correction_ratios(params.GetGamma()),
            grayscale_enhanced_contrast: params.GetGrayscaleEnhancedContrast(),
            #[cfg(feature = "d3d11")]
            subpixel_enhanced_contrast: params.GetEnhancedContrast(),
            #[cfg(feature = "d3d11")]
            is_bgr: params.GetPixelGeometry() == DWRITE_PIXEL_GEOMETRY_BGR,
        }
    })
}

struct FontInfo {
    font_family_h: HSTRING,
    font_face: IDWriteFontFace3,
    face_info: FontFaceInfo,
    features: IDWriteTypography,
    fallback_families: Option<FontFallbacks>,
    fallbacks: Option<IDWriteFontFallback>,
    font_collection: IDWriteFontCollection1,
    tab_interval_em: OnceLock<f32>,
    simple_text_needs_no_typography: OnceLock<bool>,
    language_drops_features: OnceLock<bool>,
    draws_own_face: AtomicBool,
    shaped_words: Mutex<ShapedWords>,
    known_emoji: Mutex<KnownEmoji>,
}

impl FontInfo {
    fn glyph_for_char(&self, ch: char) -> Option<GlyphId> {
        let codepoint = ch as u32;
        let mut glyph_index = 0u16;
        // SAFETY: Both pointers are to a single live value, as the count says.
        unsafe {
            self.font_face
                .GetGlyphIndices(&raw const codepoint, 1, &raw mut glyph_index)
                .log_err()
        }
        // DirectWrite maps a character the face lacks to glyph 0.
        .filter(|()| glyph_index != 0)
        .map(|()| GlyphId(glyph_index as u32))
    }
}

pub(crate) struct DirectWriteTextSystem {
    components: DirectWriteComponents,
    state: RwLock<DirectWriteState>,
}

struct DirectWriteComponents {
    locale: HSTRING,
    factory: IDWriteFactory5,
    in_memory_loader: IDWriteInMemoryFontFileLoader,
    builder: IDWriteFontSetBuilder1,
    text_renderer: TextRendererWrapper,
    plain_text: PlainTextAnalyzer,
    system_ui_font_name: SharedString,
    system_subpixel_rendering: bool,
}

impl Drop for DirectWriteComponents {
    fn drop(&mut self) {
        unsafe {
            let _ = self
                .factory
                .UnregisterFontFileLoader(&self.in_memory_loader);
        }
    }
}

struct DirectWriteState {
    system_font_collection: IDWriteFontCollection1,
    custom_font_collection: IDWriteFontCollection1,
    fonts: Vec<FontInfo>,
    font_files: FontDataCache<FontFileKey>,
    font_to_font_id: FxHashMap<Font, FontId>,
    font_info_cache: FxHashMap<usize, FontId>,
    /// Segoe UI Emoji, looked up on first use. It has no `FontId` here: that would replace the id
    /// of the same face served by DirectWrite, and a line shaped again would get another id.
    emoji_font: OnceLock<Option<FontInfo>>,
    measured: Mutex<Option<MeasuredGlyph>>,
    glyph_batches: Mutex<GlyphBatches>,
    fallback_fonts: FallbackFonts,
    missing_glyph_sink: Option<Arc<dyn MissingGlyphSink>>,
}

#[derive(Default)]
struct LineScratch {
    plain_text: PlainTextScratch,
    text: Vec<u16>,
    glyph_utf16_starts: Vec<usize>,
    run_order: Vec<(f32, usize)>,
    index_converter: StringIndexConverter,
    served_fonts: Vec<(usize, FontInfo)>,
}

const MAX_KEPT_SCRATCH: usize = 16 * 1024;

thread_local! {
    static LINE_SCRATCH: Cell<LineScratch> = Cell::default();
}

impl DirectWriteTextSystem {
    pub(crate) fn new() -> Result<Self> {
        let factory: IDWriteFactory5 = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)? };
        // The `IDWriteInMemoryFontFileLoader` here is supported starting from
        // Windows 10 Creators Update, which consequently requires the entire
        // `DirectWriteTextSystem` to run on `win10 1703`+.
        let in_memory_loader = unsafe { factory.CreateInMemoryFontFileLoader()? };
        unsafe { factory.RegisterFontFileLoader(&in_memory_loader)? };
        let builder = unsafe { factory.CreateFontSetBuilder()? };
        let mut locale = [0u16; LOCALE_NAME_MAX_LENGTH as usize];
        unsafe { GetUserDefaultLocaleName(&mut locale) };
        let locale = HSTRING::from_wide(&locale);
        let text_renderer = TextRendererWrapper::new();
        let plain_text = PlainTextAnalyzer::new(&factory)?;

        let system_subpixel_rendering = get_system_subpixel_rendering();
        let system_ui_font_name = get_system_ui_font_name();
        let components = DirectWriteComponents {
            locale,
            factory,
            in_memory_loader,
            builder,
            text_renderer,
            plain_text,
            system_ui_font_name,
            system_subpixel_rendering,
        };

        let system_font_collection = unsafe {
            let mut result = None;
            components
                .factory
                .GetSystemFontCollection(false, &mut result, false)?;
            result.context("Failed to get system font collection")?
        };
        let custom_font_set = unsafe { components.builder.CreateFontSet()? };
        let custom_font_collection = unsafe {
            components
                .factory
                .CreateFontCollectionFromFontSet(&custom_font_set)?
        };

        Ok(Self {
            components,
            state: RwLock::new(DirectWriteState {
                system_font_collection,
                custom_font_collection,
                fonts: Vec::new(),
                font_files: FontDataCache::default(),
                font_to_font_id: FxHashMap::default(),
                font_info_cache: FxHashMap::default(),
                emoji_font: OnceLock::new(),
                measured: Mutex::new(None),
                glyph_batches: Mutex::default(),
                fallback_fonts: FallbackFonts::default(),
                missing_glyph_sink: None,
            }),
        })
    }
}

impl PlatformTextSystem for DirectWriteTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.state.write().add_fonts(&self.components, fonts)
    }

    fn all_font_names(&self) -> Vec<String> {
        self.state.read().all_font_names(&self.components)
    }

    fn generic_font_family(&self, family: GenericFontFamily) -> Option<SharedString> {
        Some(
            match family {
                GenericFontFamily::Serif => "Times New Roman",
                GenericFontFamily::SansSerif => "Arial",
                GenericFontFamily::Monospace => "Consolas",
                GenericFontFamily::Cursive => "Segoe Script",
                GenericFontFamily::Fantasy => "Impact",
            }
            .into(),
        )
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let lock = self.state.upgradable_read();
        if let Some(font_id) = lock.font_to_font_id.get(font) {
            Ok(*font_id)
        } else {
            RwLockUpgradableReadGuard::upgrade(lock)
                .select_and_cache_font(&self.components, font)
                .with_context(|| format!("Failed to select font: {:?}", font))
        }
    }

    fn font_data(&self, font_id: FontId) -> Option<FontData> {
        let face = self.state.read().fonts.get(font_id.0)?.font_face.clone();
        let key = FontFileKey::for_face(&face)?;
        // SAFETY: The face remains live throughout the call.
        let index = unsafe { face.GetIndex() };
        if let Some(data) = self.state.read().font_files.get(&key) {
            return Some(FontData { data, index });
        }
        let bytes = key.read()?;
        let data = self.state.write().font_files.insert(key, bytes);
        Some(FontData { data, index })
    }

    fn fallback_font(
        &self,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        self.state
            .write()
            .fallback_font(&self.components, font_id, character, excluded)
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        self.state.read().font_metrics(font_id)
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        self.state.read().get_typographic_bounds(font_id, glyph_id)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> anyhow::Result<Size<f32>> {
        self.state.read().get_advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.state.read().glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(
        &self,
        params: &RenderGlyphParams,
    ) -> anyhow::Result<Bounds<DevicePixels>> {
        self.state.read().raster_bounds(&self.components, params)
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> anyhow::Result<(Size<DevicePixels>, Vec<u8>)> {
        self.state
            .read()
            .rasterize_glyph(&self.components, params, raster_bounds)
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.state.write().missing_glyph_sink = sink;
    }

    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        if !font_size.as_f32().is_finite() || font_size <= Pixels::ZERO {
            return glyphless_layout(text, Pixels::ZERO);
        }
        let mut scratch = LINE_SCRATCH.take();
        scratch.plain_text.has_new_text = false;
        let mut state = self.state.read();
        let mut layout = state
            .layout_line(&self.components, &mut scratch, text, font_size, runs)
            .log_err()
            .unwrap_or_else(|| glyphless_layout(text, font_size));
        if !scratch.served_fonts.is_empty() {
            let first_served = state.fonts.len();
            drop(state);
            let mut writer = self.state.write();
            writer.cache_served_fonts(first_served, &mut scratch.served_fonts, &mut layout);
            state = RwLockWriteGuard::downgrade(writer);
        }
        let has_new_text = scratch.plain_text.has_new_text;
        if scratch.text.capacity() <= MAX_KEPT_SCRATCH {
            LINE_SCRATCH.set(scratch);
        }
        state.report_missing_glyphs(text, runs, &layout);
        if has_new_text
            // Threads that lay out lines at the same time don't wait for each other.
            && let Some(mut batches) = state.glyph_batches.try_lock()
        {
            batches.add_line(&layout);
        }
        layout
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        if self.components.system_subpixel_rendering {
            TextRenderingMode::Subpixel
        } else {
            TextRenderingMode::Grayscale
        }
    }
}

impl DirectWriteState {
    /// Reports the graphemes of `layout` that fell back to the `.notdef` glyph, which DirectWrite
    /// shapes once no font in the fallback chain covers a character.
    fn report_missing_glyphs(&self, text: &str, font_runs: &[FontRun], layout: &LineLayout) {
        let Some(sink) = &self.missing_glyph_sink else {
            return;
        };
        let missing_text_indices = layout
            .runs
            .iter()
            .flat_map(|run| run.glyphs.iter())
            .filter(|glyph| glyph.id == GlyphId(0))
            .map(|glyph| glyph.index);
        let missing_glyphs =
            MissingGlyph::for_text_indices(text, font_runs, missing_text_indices, |font_id| {
                self.fallback_font_class(font_id)
            });
        if !missing_glyphs.is_empty() {
            sink.report(missing_glyphs);
        }
    }

    fn fallback_font_class(&self, font_id: FontId) -> FallbackFontClass {
        self.fonts[font_id.0].face_info.fallback_class()
    }

    fn fallback_font(
        &mut self,
        components: &DirectWriteComponents,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        let base = self.fonts.get(font_id.0)?;
        let text = SmallVec::from_slice(character.encode_utf16(&mut [0; 2]));
        let len = text.len() as u32;
        let han_forms = self.han_forms(components, character.encode_utf8(&mut [0; 4]));
        let source: IDWriteTextAnalysisSource = FallbackAnalysisSource {
            text,
            locale: self.han_locale(components, han_forms).clone(),
        }
        .into();
        let map = |fallback: &IDWriteFontFallback| {
            let mut mapped_length = 0;
            let mut mapped_font = None;
            let mut scale = 1.0;
            // SAFETY: The source owns `len` UTF-16 units and the locale. All COM
            // inputs are live, and the out pointers are valid for the call.
            unsafe {
                fallback.MapCharacters(
                    &source,
                    0,
                    len,
                    &base.font_collection,
                    &base.font_family_h,
                    base.font_face.GetWeight(),
                    base.font_face.GetStyle(),
                    base.font_face.GetStretch(),
                    &mut mapped_length,
                    &mut mapped_font,
                    &mut scale,
                )
            }
            .log_err()?;
            if mapped_length != len {
                return None;
            }
            let font = mapped_font?;
            // SAFETY: `font` is a live mapped font and the face reference is
            // compared only with references obtained from live cached faces.
            unsafe {
                let face: IDWriteFontFace3 = font.CreateFontFace().log_err()?.cast().log_err()?;
                let reference = face.GetFontFaceReference().log_err()?;
                for id in std::iter::once(&font_id).chain(excluded) {
                    let Some(info) = self.fonts.get(id.0) else {
                        continue;
                    };
                    let excluded = info.font_face.GetFontFaceReference().log_err()?;
                    if reference.Equals(&excluded).as_bool() {
                        return None;
                    }
                }
                Some((font, face))
            }
        };
        let (font, font_face) = base.fallbacks.as_ref().and_then(map).or_else(|| {
            // SAFETY: The factory remains live while obtaining the system fallback.
            let fallback = unsafe { components.factory.GetSystemFontFallback() }.log_err()?;
            map(&fallback)
        })?;

        let key = font_face.cast::<IUnknown>().log_err()?.as_raw().addr();
        if let Some(&id) = self.font_info_cache.get(&key)
            && self.fonts[id.0].font_face == font_face
        {
            return Some(id);
        }
        // SAFETY: The mapped font's family and collection are live COM objects.
        let (names, font_collection) = unsafe {
            let family = font.GetFontFamily().log_err()?;
            let names = family.GetFamilyNames().log_err()?;
            let font_collection = family.GetFontCollection().log_err()?.cast().log_err()?;
            (names, font_collection)
        };
        let font_family_h = HSTRING::from(get_name(names, &components.locale).log_err()?);
        let features = Self::generate_font_features(&components.factory, &FontFeatures::default())
            .log_err()?;
        Some(self.cache_font_info(
            FontInfo {
                font_family_h,
                face_info: font_face_info(&font_face),
                font_face,
                features,
                fallback_families: None,
                fallbacks: None,
                font_collection,
                tab_interval_em: OnceLock::new(),
                simple_text_needs_no_typography: OnceLock::new(),
                language_drops_features: OnceLock::new(),
                draws_own_face: AtomicBool::new(false),
                shaped_words: Mutex::default(),
                known_emoji: Mutex::default(),
            },
            key,
        ))
    }

    /// Describes the face that DirectWrite drew a glyph run with. The glyph ids of the run are only
    /// valid for that face, and another face can have the same family, weight and style: the
    /// regular file emboldened by DirectWrite has the attributes of the bold file.
    fn served_font(
        &self,
        components: &DirectWriteComponents,
        font_face: &IDWriteFontFace3,
    ) -> Option<FontInfo> {
        // SAFETY: `font_face` is a live COM object.
        let names = unsafe { font_face.GetFamilyNames() }.log_err()?;
        let font_family_h = HSTRING::from(get_name(names, &components.locale).log_err()?);
        let features = Self::generate_font_features(&components.factory, &FontFeatures::default())
            .log_err()?;
        // SAFETY: The collection and `font_face` are live COM objects.
        let is_custom = unsafe {
            self.custom_font_collection
                .GetFontFromFontFace(font_face)
                .is_ok()
        };
        let font_collection = if is_custom {
            self.custom_font_collection.clone()
        } else {
            self.system_font_collection.clone()
        };
        Some(FontInfo {
            font_family_h,
            face_info: font_face_info(font_face),
            font_face: font_face.clone(),
            features,
            fallback_families: None,
            fallbacks: None,
            font_collection,
            tab_interval_em: OnceLock::new(),
            simple_text_needs_no_typography: OnceLock::new(),
            language_drops_features: OnceLock::new(),
            draws_own_face: AtomicBool::new(false),
            shaped_words: Mutex::default(),
            known_emoji: Mutex::default(),
        })
    }

    fn cache_served_fonts(
        &mut self,
        first_served: usize,
        served_fonts: &mut Vec<(usize, FontInfo)>,
        layout: &mut LineLayout,
    ) {
        let font_ids: SmallVec<[FontId; 4]> = served_fonts
            .drain(..)
            .map(|(key, info)| match self.font_info_cache.get(&key) {
                Some(&font_id) => font_id,
                None => self.cache_font_info(info, key),
            })
            .collect();
        for run in &mut layout.runs {
            if let Some(served) = run.font_id.0.checked_sub(first_served) {
                run.font_id = font_ids[served];
            }
        }
    }

    fn font_info<'a>(
        &'a self,
        served_fonts: &'a [(usize, FontInfo)],
        font_id: FontId,
    ) -> &'a FontInfo {
        match font_id.0.checked_sub(self.fonts.len()) {
            Some(served) => &served_fonts[served].1,
            None => &self.fonts[font_id.0],
        }
    }

    /// Entries of `font_info_cache` are keyed by the address of a face, so `info` has to own the
    /// face with that address. DirectWrite would otherwise reuse the address for another face.
    fn cache_font_info(&mut self, info: FontInfo, font_face_key: usize) -> FontId {
        let font_id = FontId(self.fonts.len());
        self.fonts.push(info);
        self.font_info_cache.insert(font_face_key, font_id);
        font_id
    }

    fn select_and_cache_font(
        &mut self,
        components: &DirectWriteComponents,
        font: &Font,
    ) -> Option<FontId> {
        let select_font = |this: &mut DirectWriteState, font: &Font| -> Option<FontId> {
            let info = [&this.custom_font_collection, &this.system_font_collection]
                .into_iter()
                .find_map(|font_collection| {
                    DirectWriteState::make_font_from_font_collection(
                        font,
                        font_collection,
                        &components.factory,
                        &this.system_font_collection,
                        &this.custom_font_collection,
                        &components.system_ui_font_name,
                    )
                })?;

            let font_face_key = info.font_face.cast::<IUnknown>().unwrap().as_raw().addr();
            Some(this.cache_font_info(info, font_face_key))
        };

        let mut font_id = select_font(self, font);
        if font_id.is_none() {
            // Reselect from the current system collection, which picks up fonts
            // installed since it was fetched. Don't force a check for updates
            // (`checkForUpdates`): that blocks the UI thread for milliseconds on
            // every missing font, while the font cache service reports
            // installations without it.
            let mut collection = None;
            // SAFETY: `collection` is a valid out pointer for the duration of the call.
            let font_collection_updated = unsafe {
                components
                    .factory
                    .GetSystemFontCollection(false, &mut collection, false)
            }
            .log_err()
            .is_some();
            if font_collection_updated && let Some(collection) = collection {
                self.system_font_collection = collection;
            }
            font_id = select_font(self, font);
        };
        let font_id = font_id?;
        self.font_to_font_id.insert(font.clone(), font_id);
        Some(font_id)
    }

    fn add_fonts(
        &mut self,
        components: &DirectWriteComponents,
        fonts: Vec<Cow<'static, [u8]>>,
    ) -> Result<()> {
        if fonts.is_empty() {
            return Ok(());
        }
        *self.measured.get_mut() = None;
        for font_data in fonts {
            match font_data {
                Cow::Borrowed(data) => unsafe {
                    let font_file = components
                        .in_memory_loader
                        .CreateInMemoryFontFileReference(
                            &components.factory,
                            data.as_ptr().cast(),
                            data.len() as _,
                            None,
                        )?;
                    components.builder.AddFontFile(&font_file)?;
                },
                Cow::Owned(data) => unsafe {
                    let font_file = components
                        .in_memory_loader
                        .CreateInMemoryFontFileReference(
                            &components.factory,
                            data.as_ptr().cast(),
                            data.len() as _,
                            None,
                        )?;
                    components.builder.AddFontFile(&font_file)?;
                },
            }
        }
        let set = unsafe { components.builder.CreateFontSet()? };
        let collection = unsafe { components.factory.CreateFontCollectionFromFontSet(&set)? };
        self.custom_font_collection = collection;
        self.font_to_font_id.clear();

        Ok(())
    }

    /// Builds the fallback for a font's fallback families, each looked up
    /// among the fonts added with `add_fonts` first, then the system's.
    fn generate_font_fallbacks(
        fallbacks: &FontFallbacks,
        factory: &IDWriteFactory5,
        system_font_collection: &IDWriteFontCollection1,
        custom_font_collection: &IDWriteFontCollection1,
    ) -> Result<Option<IDWriteFontFallback>> {
        let fallback_list = fallbacks.fallback_list();
        if fallback_list.is_empty() {
            return Ok(None);
        }
        unsafe {
            let builder = factory.CreateFontFallbackBuilder()?;
            let font_sets = [
                (custom_font_collection, custom_font_collection.GetFontSet()?),
                (system_font_collection, system_font_collection.GetFontSet()?),
            ];
            let mut unicode_ranges = Vec::new();
            for family_name in fallback_list {
                let family_name = HSTRING::from(family_name);
                let Some((collection, family_name, fonts)) =
                    font_sets.iter().find_map(|(collection, font_set)| {
                        let matching_fonts = |family: &HSTRING| {
                            font_set
                                .GetMatchingFonts(
                                    family,
                                    DWRITE_FONT_WEIGHT_NORMAL,
                                    DWRITE_FONT_STRETCH_NORMAL,
                                    DWRITE_FONT_STYLE_NORMAL,
                                )
                                .log_err()
                        };
                        let mut family_name = family_name.clone();
                        let mut fonts = matching_fonts(&family_name)?;
                        if fonts.GetFontCount() == 0
                            && let Some(wws_family) =
                                wws_family_for_typographic_family(font_set, &family_name)
                                    .or_else(|| Some(win32_family(font_set, &family_name)?.1))
                        {
                            fonts = matching_fonts(&wws_family)?;
                            family_name = wws_family;
                        }
                        (fonts.GetFontCount() > 0).then_some((*collection, family_name, fonts))
                    })
                else {
                    continue;
                };
                // DirectWrite picks the face for a run's weight and style among
                // the family's fonts, so map every character any face covers.
                unicode_ranges.clear();
                for index in 0..fonts.GetFontCount() {
                    let Some(font) = fonts
                        .GetFontFaceReference(index)
                        .and_then(|font_face| font_face.CreateFontFace())
                        .log_err()
                    else {
                        continue;
                    };
                    let mut count = 0;
                    font.GetUnicodeRanges(None, &mut count).ok();
                    let start = unicode_ranges.len();
                    unicode_ranges.resize_with(start + count as usize, Default::default);
                    if font
                        .GetUnicodeRanges(Some(&mut unicode_ranges[start..]), &mut count)
                        .log_err()
                        .is_none()
                    {
                        unicode_ranges.truncate(start);
                    }
                }
                merge_unicode_ranges(&mut unicode_ranges);
                if unicode_ranges.is_empty() {
                    continue;
                }
                // Without a collection, DirectWrite looks the family up
                // among the system's fonts only.
                let collection: IDWriteFontCollection = collection.cast()?;
                builder.AddMapping(
                    &unicode_ranges,
                    &[family_name.as_ptr()],
                    &collection,
                    None,
                    None,
                    1.0,
                )?;
            }
            let system_fallbacks = factory.GetSystemFontFallback()?;
            builder.AddMappings(&system_fallbacks)?;
            Ok(Some(builder.CreateFontFallback()?))
        }
    }

    fn generate_font_features(
        factory: &IDWriteFactory5,
        font_features: &FontFeatures,
    ) -> Result<IDWriteTypography> {
        let direct_write_features = unsafe { factory.CreateTypography()? };
        apply_font_features(&direct_write_features, font_features)?;
        Ok(direct_write_features)
    }

    fn make_font_from_font_collection(
        &Font {
            ref family,
            ref features,
            ref fallbacks,
            weight,
            style,
        }: &Font,
        collection: &IDWriteFontCollection1,
        factory: &IDWriteFactory5,
        system_font_collection: &IDWriteFontCollection1,
        custom_font_collection: &IDWriteFontCollection1,
        system_ui_font_name: &SharedString,
    ) -> Option<FontInfo> {
        let family = gpui::font_name_with_fallbacks_shared(family, system_ui_font_name);
        let fontset = unsafe { collection.GetFontSet().log_err()? };
        let font_family_h = HSTRING::from(family.as_str());
        let matching_fonts = |fontset: &IDWriteFontSet, family: &HSTRING| unsafe {
            fontset
                .GetMatchingFonts(
                    family,
                    font_weight_to_dwrite(weight),
                    DWRITE_FONT_STRETCH_NORMAL,
                    font_style_to_dwrite(style),
                )
                .log_err()
        };
        let mut font = matching_fonts(&fontset, &font_family_h)?;
        let mut font_family_h = font_family_h;
        if unsafe { font.GetFontCount() } == 0 {
            if let Some(wws_family) = wws_family_for_typographic_family(&fontset, &font_family_h) {
                font = matching_fonts(&fontset, &wws_family)?;
                font_family_h = wws_family;
            } else if let Some((fonts, wws_family)) = win32_family(&fontset, &font_family_h) {
                let named = matching_fonts(&fonts, &wws_family)?;
                // Look the face up in the whole family, as the layout does. Otherwise the bold of
                // "Segoe UI Light" would be a simulation here and "Segoe UI Bold" in the layout.
                font = unsafe {
                    let named = named.GetFontFaceReference(0).log_err()?;
                    let named = named.CreateFontFace().log_err()?;
                    let (weight, stretch) = (named.GetWeight(), named.GetStretch());
                    fontset
                        .GetMatchingFonts(&wws_family, weight, stretch, named.GetStyle())
                        .log_err()?
                };
                font_family_h = wws_family;
            }
        }
        let total_number = unsafe { font.GetFontCount() };
        for index in 0..total_number {
            let res = maybe!({
                let font_face_ref = unsafe { font.GetFontFaceReference(index).log_err()? };
                let font_face = unsafe { font_face_ref.CreateFontFace().log_err()? };
                let direct_write_features =
                    Self::generate_font_features(factory, features).log_err()?;
                let fallback_families = fallbacks.clone();
                let fallbacks = fallbacks.as_ref().and_then(|fallbacks| {
                    Self::generate_font_fallbacks(
                        fallbacks,
                        factory,
                        system_font_collection,
                        custom_font_collection,
                    )
                    .log_err()
                    .flatten()
                });
                let font_info = FontInfo {
                    font_family_h: font_family_h.clone(),
                    face_info: font_face_info(&font_face),
                    font_face,
                    features: direct_write_features,
                    fallback_families,
                    fallbacks,
                    font_collection: collection.clone(),
                    tab_interval_em: OnceLock::new(),
                    simple_text_needs_no_typography: OnceLock::new(),
                    language_drops_features: OnceLock::new(),
                    draws_own_face: AtomicBool::new(false),
                    shaped_words: Mutex::default(),
                    known_emoji: Mutex::default(),
                };
                Some(font_info)
            });
            if res.is_some() {
                return res;
            }
        }
        None
    }

    fn layout_line(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> Result<LineLayout> {
        if !font_size.as_f32().is_finite() || font_size <= Pixels::ZERO {
            return Ok(glyphless_layout(text, Pixels::ZERO));
        }
        if font_runs
            .iter()
            .any(|run| self.fonts.get(run.font_id.0).is_none())
        {
            return Ok(glyphless_layout(text, font_size));
        }
        let tab_interval = if let Some(first_run) = font_runs.first() {
            let font_id = first_run.font_id;
            let cached_interval = &self.fonts[font_id.0].tab_interval_em;
            let interval = match cached_interval.get() {
                Some(interval) => *interval,
                None => {
                    let space = self.glyph_for_char(font_id, ' ').unwrap_or(GlyphId(0));
                    let advance = self.get_advance(font_id, space)?.width;
                    let units_per_em = self.font_metrics(font_id).units_per_em;
                    let interval = if units_per_em > 0 {
                        4.0 * advance / units_per_em as f32
                    } else {
                        0.0
                    };
                    *cached_interval.get_or_init(|| interval)
                }
            };
            // DirectWrite rejects a tab stop of zero or non-finite values.
            (interval.is_finite() && interval > 0.0)
                .then(|| font_size * interval)
                .filter(|tab| tab.as_f32().is_finite() && *tab > Pixels::ZERO)
        } else {
            None
        };
        if !text.contains(is_line_separator) {
            return self.layout_line_without_separators(
                components,
                scratch,
                text,
                font_size,
                font_runs,
                tab_interval,
            );
        }

        // DirectWrite honors mandatory breaks even without wrapping. Keep each
        // separator at a segment's end so no subsequent text moves to a new baseline.
        let mut layout = glyphless_layout(text, font_size);
        let mut remaining_runs = font_runs;
        let mut run_offset = 0;
        let mut text_offset = 0;
        let mut segment_runs = SmallVec::<[FontRun; 4]>::new();
        for segment in text.split_inclusive(is_line_separator) {
            segment_runs.clear();
            let mut remaining_bytes = segment.len();
            while remaining_bytes > 0 {
                let Some(run) = remaining_runs.first() else {
                    break;
                };
                let len = remaining_bytes.min(run.len - run_offset);
                if len > 0 {
                    segment_runs.push(FontRun {
                        len,
                        font_id: run.font_id,
                    });
                }
                remaining_bytes -= len;
                run_offset += len;
                if run_offset == run.len {
                    remaining_runs = &remaining_runs[1..];
                    run_offset = 0;
                }
            }

            let segment_layout = self.layout_line_without_separators(
                components,
                scratch,
                segment,
                font_size,
                &segment_runs,
                tab_interval,
            )?;
            for mut run in segment_layout.runs {
                run.glyphs.translate(text_offset, layout.width);
                if let Some(last) = layout.runs.last_mut()
                    && last.font_id == run.font_id
                {
                    last.glyphs.append(&mut run.glyphs);
                } else {
                    layout.runs.push(run);
                }
            }
            layout.width += segment_layout.width;
            layout.ascent = layout.ascent.max(segment_layout.ascent);
            layout.descent = layout.descent.max(segment_layout.descent);
            text_offset += segment.len();
        }
        Ok(layout)
    }

    fn layout_line_without_separators(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        tab_interval: Option<Pixels>,
    ) -> Result<LineLayout> {
        if font_runs.is_empty() {
            return Ok(glyphless_layout(text, font_size));
        }
        if let Some(layout) =
            self.layout_plain_text(components, scratch, text, font_size, font_runs)
        {
            return Ok(layout);
        }
        self.layout_text(
            components,
            scratch,
            text,
            font_size,
            font_runs,
            tab_interval,
        )
    }

    /// Lays a line out with an `IDWriteTextLayout`.
    fn layout_text(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        tab_interval: Option<Pixels>,
    ) -> Result<LineLayout> {
        // A paragraph's base direction is that of its first strong character (UAX #9, rules P2
        // and P3). Callers pass one paragraph at a time.
        let right_to_left = unicode_bidi::get_base_direction(text) == unicode_bidi::Direction::Rtl;
        let named = self.name_fallback_fonts(components, text, font_runs);
        let needs_typography = right_to_left
            || !self.needs_no_typography(text, font_runs, named.emoji_need_no_typography);
        unsafe {
            scratch.text.clear();
            scratch.text.extend(text.encode_utf16());
            let text_wide = &*scratch.text;

            // A text layout has one fallback for all of its text.
            let runs_share_fallbacks = font_runs.iter().all(|run| {
                self.fonts[run.font_id.0].fallback_families
                    == self.fonts[font_runs[0].font_id.0].fallback_families
            });

            let mut utf8_offset = 0usize;
            let mut utf16_offset = 0u32;
            let mut requested_fonts = SmallVec::<[(u32, FontId); 4]>::new();
            let first_run = &font_runs[0];
            let shared_font = font_runs.len() > 1
                && font_runs
                    .iter()
                    .all(|run| run.font_id == first_run.font_id && run.len != 0)
                && font_runs.iter().map(|run| run.len).sum::<usize>() == text.len();
            let base_font = &self.fonts[first_run.font_id.0];
            let base_weight = base_font.font_face.GetWeight();
            let base_style = base_font.font_face.GetStyle();
            let base_stretch = base_font.font_face.GetStretch();
            let text_layout = {
                let format: IDWriteTextFormat1 = components
                    .factory
                    .CreateTextFormat(
                        &base_font.font_family_h,
                        &base_font.font_collection,
                        base_weight,
                        base_style,
                        base_stretch,
                        font_size.as_f32(),
                        &components.locale,
                    )?
                    .cast()?;
                if runs_share_fallbacks && let Some(ref fallbacks) = base_font.fallbacks {
                    format.SetFontFallback(fallbacks)?;
                }
                if let Some(tab_interval) = tab_interval {
                    format.SetIncrementalTabStop(tab_interval.as_f32())?;
                }
                // DirectWrite lays every paragraph out left to right unless told otherwise.
                if right_to_left {
                    format.SetReadingDirection(DWRITE_READING_DIRECTION_RIGHT_TO_LEFT)?;
                    format.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP)?;
                }

                // A right-to-left paragraph starts at the layout's right edge, so an infinite
                // width would put it at infinity. It doesn't wrap, so start with no width and set
                // the text's width once its fonts are set.
                let max_width = if right_to_left { 0.0 } else { f32::INFINITY };
                let layout = components.factory.CreateTextLayout(
                    text_wide,
                    &format,
                    max_width,
                    f32::INFINITY,
                )?;
                let current_text = &text[utf8_offset..(utf8_offset + first_run.len)];
                utf8_offset += first_run.len;
                let current_text_utf16_length = current_text.encode_utf16().count() as u32;
                let text_range = DWRITE_TEXT_RANGE {
                    startPosition: utf16_offset,
                    length: if shared_font {
                        text_wide.len() as u32
                    } else {
                        current_text_utf16_length
                    },
                };
                if needs_typography {
                    layout.SetTypography(&base_font.features, text_range)?;
                }
                utf16_offset += current_text_utf16_length;

                requested_fonts.push((text_range.length, first_run.font_id));
                layout
            };

            let metric_runs = if shared_font {
                &font_runs[..1]
            } else {
                font_runs
            };
            let (ascent, descent) = self.ascent_and_descent(font_size, metric_runs);
            let mut break_ligatures = true;
            for run in &font_runs[1..] {
                if run.len == 0 {
                    continue;
                }
                let font_info = &self.fonts[run.font_id.0];
                let current_text = &text[utf8_offset..(utf8_offset + run.len)];
                utf8_offset += run.len;
                let current_text_utf16_length = current_text.encode_utf16().count() as u32;

                let text_range = DWRITE_TEXT_RANGE {
                    startPosition: utf16_offset,
                    length: current_text_utf16_length,
                };
                utf16_offset += current_text_utf16_length;
                if break_ligatures {
                    text_layout.SetFontSize(font_size.as_f32().next_up(), text_range)?;
                }
                if !shared_font {
                    requested_fonts.push((utf16_offset, run.font_id));
                    if font_info.font_collection != base_font.font_collection {
                        text_layout.SetFontCollection(&font_info.font_collection, text_range)?;
                    }
                    if font_info.font_family_h != base_font.font_family_h {
                        text_layout.SetFontFamilyName(&font_info.font_family_h, text_range)?;
                    }
                    let style = font_info.font_face.GetStyle();
                    if style != base_style {
                        text_layout.SetFontStyle(style, text_range)?;
                    }
                    let weight = font_info.font_face.GetWeight();
                    if weight != base_weight {
                        text_layout.SetFontWeight(weight, text_range)?;
                    }
                    let stretch = font_info.font_face.GetStretch();
                    if stretch != base_stretch {
                        text_layout.SetFontStretch(stretch, text_range)?;
                    }
                    if needs_typography {
                        text_layout.SetTypography(&font_info.features, text_range)?;
                    }
                }
                break_ligatures = !break_ligatures;
            }
            if !runs_share_fallbacks {
                self.set_fallback_fonts(components, &text_layout, text, text_wide, font_runs)?;
            }
            named.set_fonts(&text_layout)?;
            self.leave_out_languages(components, &text_layout, text, font_runs)?;
            // A right-to-left line already has a width, measured with the typography.
            if needs_typography && !right_to_left {
                for range in named.without_typography(text_wide) {
                    text_layout.SetTypography(None, range)?;
                }
            }

            scratch.index_converter.reset(text);
            let (mut width, mut runs) = self.draw_text_layout(
                components,
                scratch,
                &text_layout,
                right_to_left,
                &requested_fonts,
            )?;
            if !named.emoji_are_in_color && text.contains(starts_or_requests_emoji) {
                let monochrome_emoji = monochrome_emoji(
                    text,
                    &runs,
                    || self.emoji_font(components),
                    |position, font_id| {
                        self.is_app_fallback(
                            &scratch.served_fonts,
                            position,
                            font_id,
                            &requested_fonts,
                        )
                    },
                );
                if !monochrome_emoji.is_empty()
                    && let Some(emoji_font) = self.emoji_font(components)
                {
                    for range in monochrome_emoji {
                        text_layout.SetFontCollection(&emoji_font.font_collection, range)?;
                        text_layout.SetFontFamilyName(&emoji_font.font_family_h, range)?;
                    }
                    (width, runs) = self.draw_text_layout(
                        components,
                        scratch,
                        &text_layout,
                        right_to_left,
                        &requested_fonts,
                    )?;
                }
            }
            if text.contains(starts_or_requests_emoji) {
                join_emoji_glyphs(text, &mut runs);
            }

            Ok(LineLayout {
                font_size,
                width,
                ascent,
                descent,
                runs,
                len: text.len(),
            })
        }
    }

    /// Takes the line's ascent and descent from the requested fonts only. DirectWrite's line
    /// metrics also cover fallback fonts, so typing a character drawn with a taller fallback font
    /// would move the whole line's baseline. DirectWrite puts a font's line gap above the baseline,
    /// so the ascent includes it here too.
    fn ascent_and_descent(&self, font_size: Pixels, font_runs: &[FontRun]) -> (Pixels, Pixels) {
        font_runs
            .iter()
            .fold((Pixels::ZERO, Pixels::ZERO), |(ascent, descent), run| {
                let metrics = self.font_metrics(run.font_id);
                let scale = font_size / metrics.units_per_em as f32;
                (
                    ascent.max(scale * (metrics.ascent + metrics.line_gap)),
                    descent.max(scale * -metrics.descent),
                )
            })
    }

    /// Sets the fonts of the characters that the fonts of `font_runs` lack, each from the
    /// fallbacks of its own run.
    fn set_fallback_fonts(
        &self,
        components: &DirectWriteComponents,
        layout: &IDWriteTextLayout,
        text: &str,
        text_wide: &[u16],
        font_runs: &[FontRun],
    ) -> Result<()> {
        let source: IDWriteTextAnalysisSource = FallbackAnalysisSource {
            text: text_wide.iter().copied().collect(),
            locale: components.locale.clone(),
        }
        .into();
        let mut utf8_offset = 0;
        let mut position = 0;
        for run in font_runs {
            let run_text = &text[utf8_offset..utf8_offset + run.len];
            utf8_offset += run.len;
            let run_end = position + run_text.encode_utf16().count() as u32;
            let base = &self.fonts[run.font_id.0];
            let Some(fallbacks) = &base.fallbacks else {
                position = run_end;
                continue;
            };
            // SAFETY: The source owns the UTF-16 text of the whole line and the locale. All COM
            // inputs are live, the out pointers are valid for the calls, and the ranges are
            // within the text of `layout`.
            unsafe {
                let base_reference = base.font_face.GetFontFaceReference()?;
                while position < run_end {
                    let mut mapped_length = 0;
                    let mut mapped_font = None;
                    let mut scale = 1.0;
                    fallbacks.MapCharacters(
                        &source,
                        position,
                        run_end - position,
                        &base.font_collection,
                        &base.font_family_h,
                        base.font_face.GetWeight(),
                        base.font_face.GetStyle(),
                        base.font_face.GetStretch(),
                        &mut mapped_length,
                        &mut mapped_font,
                        &mut scale,
                    )?;
                    if mapped_length == 0 {
                        break;
                    }
                    let range = DWRITE_TEXT_RANGE {
                        startPosition: position,
                        length: mapped_length,
                    };
                    position += mapped_length;
                    // Only the system's fallbacks, which the layout uses anyway, scale fonts.
                    let Some(font) = mapped_font.filter(|_| scale == 1.0) else {
                        continue;
                    };
                    let reference = font.cast::<IDWriteFont3>()?.GetFontFaceReference()?;
                    if reference.Equals(&base_reference).as_bool() {
                        continue;
                    }
                    let family = font.GetFontFamily()?;
                    let family_name = get_name(family.GetFamilyNames()?, &components.locale)?;
                    layout.SetFontCollection(&family.GetFontCollection()?, range)?;
                    layout.SetFontFamilyName(&HSTRING::from(family_name), range)?;
                    layout.SetFontWeight(font.GetWeight(), range)?;
                    layout.SetFontStyle(font.GetStyle(), range)?;
                    layout.SetFontStretch(font.GetStretch(), range)?;
                }
            }
            position = run_end;
        }
        Ok(())
    }

    /// Returns the width and the glyphs of a layout whose fonts are set.
    fn draw_text_layout(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        text_layout: &IDWriteTextLayout,
        right_to_left: bool,
        requested_fonts: &[(u32, FontId)],
    ) -> Result<(Pixels, Vec<ShapedRun>)> {
        if right_to_left {
            let mut metrics = DWRITE_TEXT_METRICS::default();
            // SAFETY: `text_layout` is a live COM object and `metrics` outlives the call.
            unsafe {
                text_layout.GetMetrics(&mut metrics)?;
                text_layout.SetMaxWidth(metrics.widthIncludingTrailingWhitespace)?;
            }
        }

        scratch.run_order.clear();
        let mut renderer_context = RendererContext {
            text_system: self,
            components,
            scratch,
            runs: Vec::new(),
            runs_in_visual_order: true,
            layout: text_layout,
            requested_fonts,
            width: 0.0,
        };
        // SAFETY: `Draw` passes the context to our renderer's callbacks and doesn't keep it. The
        // context outlives the call and nothing else uses it until `Draw` returns.
        unsafe {
            text_layout.Draw(
                Some((&raw mut renderer_context).cast::<c_void>().cast_const()),
                &components.text_renderer.0,
                0.0,
                0.0,
            )?;
        }
        let width = px(renderer_context.width);
        Ok((width, renderer_context.finish_runs()))
    }

    /// Returns whether the text at the UTF-16 offset `position` is drawn with a fallback font
    /// that the app both added and listed for that text.
    fn is_app_fallback(
        &self,
        served_fonts: &[(usize, FontInfo)],
        position: u32,
        font_id: FontId,
        requested_fonts: &[(u32, FontId)],
    ) -> bool {
        let source = requested_fonts.partition_point(|(end, _)| *end <= position);
        let Some(&(_, requested)) = requested_fonts.get(source) else {
            return false;
        };
        let font = self.font_info(served_fonts, font_id);
        requested != font_id
            && self.fonts[requested.0]
                .fallback_families
                .as_ref()
                .is_some_and(|families| {
                    let drawn = font.font_family_h.to_string();
                    families
                        .fallback_list()
                        .iter()
                        .any(|family| family.eq_ignore_ascii_case(&drawn))
                })
            // SAFETY: The collection and the face are live COM objects.
            && unsafe {
                self.custom_font_collection
                    .GetFontFromFontFace(&font.font_face)
                    .is_ok()
            }
    }

    fn emoji_font(&self, components: &DirectWriteComponents) -> Option<&FontInfo> {
        self.emoji_font
            .get_or_init(|| {
                Self::make_font_from_font_collection(
                    &font(EMOJI_FONT_FAMILY),
                    &self.system_font_collection,
                    &components.factory,
                    &self.system_font_collection,
                    &self.custom_font_collection,
                    &components.system_ui_font_name,
                )
            })
            .as_ref()
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        let Some(font_info) = self.fonts.get(font_id.0) else {
            return FontMetrics {
                units_per_em: 0,
                ascent: 0.0,
                descent: 0.0,
                line_gap: 0.0,
                underline_position: 0.0,
                underline_thickness: 0.0,
                cap_height: 0.0,
                x_height: 0.0,
                bounding_box: Bounds::default(),
            };
        };
        unsafe {
            let mut metrics = std::mem::zeroed();
            font_info.font_face.GetMetrics(&mut metrics);

            FontMetrics {
                units_per_em: metrics.Base.designUnitsPerEm as _,
                ascent: metrics.Base.ascent as _,
                descent: -(metrics.Base.descent as f32),
                line_gap: metrics.Base.lineGap as _,
                underline_position: metrics.Base.underlinePosition as _,
                underline_thickness: metrics.Base.underlineThickness as _,
                cap_height: metrics.Base.capHeight as _,
                x_height: metrics.Base.xHeight as _,
                bounding_box: font_bounding_box(&metrics),
            }
        }
    }

    fn with_glyph_run<R>(
        &self,
        params: &RenderGlyphParams,
        glyph_ids: &[u16],
        f: impl FnOnce(&DWRITE_GLYPH_RUN, Vector2) -> R,
    ) -> R {
        let font = &self.fonts[params.font_id.0];
        // All glyphs are at the origin.
        let advances: SmallVec<[f32; 1]> = SmallVec::from_elem(0.0, glyph_ids.len());
        let glyph_run = DWRITE_GLYPH_RUN {
            fontFace: ManuallyDrop::new(Some(unsafe { std::ptr::read(&***font.font_face) })),
            fontEmSize: params.font_size.as_f32() * params.scale_factor,
            glyphCount: glyph_ids.len() as u32,
            glyphIndices: glyph_ids.as_ptr(),
            glyphAdvances: advances.as_ptr(),
            glyphOffsets: ptr::null(),
            isSideways: BOOL(0),
            bidiLevel: 0,
        };
        let baseline_origin = Vector2::new(
            params.subpixel_variant.x as f32 / SUBPIXEL_VARIANTS_X as f32,
            params.subpixel_variant.y as f32 / gpui::SUBPIXEL_VARIANTS_Y as f32,
        );
        f(&glyph_run, baseline_origin)
    }

    fn rendering_mode(
        &self,
        params: &RenderGlyphParams,
    ) -> Result<(DWRITE_RENDERING_MODE1, DWRITE_GRID_FIT_MODE)> {
        let font = &self.fonts[params.font_id.0];
        let mut rendering_mode = DWRITE_RENDERING_MODE1::default();
        let mut grid_fit_mode = DWRITE_GRID_FIT_MODE::default();
        unsafe {
            font.font_face.GetRecommendedRenderingMode(
                params.font_size.as_f32() * params.scale_factor,
                96.0,
                96.0,
                None,
                false,
                DWRITE_OUTLINE_THRESHOLD_ANTIALIASED,
                DWRITE_MEASURING_MODE_NATURAL,
                None,
                &mut rendering_mode,
                &mut grid_fit_mode,
            )?;
        }
        // We rasterize into bitmaps, which outline rendering can't produce.
        let rendering_mode = match rendering_mode {
            DWRITE_RENDERING_MODE1_OUTLINE => DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC,
            mode => mode,
        };
        Ok((rendering_mode, grid_fit_mode))
    }

    /// Lets Windows rasterize the glyph of `params`, and the new glyphs that were laid out after
    /// it, in one run. It keeps the pictures for the requests that follow. Returns the run if
    /// there is more than one picture.
    fn rasterize_batch(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
    ) -> Result<Option<IDWriteGlyphRunAnalysis>> {
        if self.fonts.get(params.font_id.0).is_none() || checked_em_size(params).is_none() {
            return Ok(None);
        }
        let batch = self.glyph_batches.lock().take(params);
        let mut glyph_ids = Vec::with_capacity(batch.len());
        let mut params = params.clone();
        for glyph_id in batch {
            let Ok(glyph_index) = u16::try_from(glyph_id.0) else {
                continue;
            };
            if !params.is_emoji {
                glyph_ids.push(glyph_index);
                continue;
            }
            params.glyph_id = glyph_id;
            self.for_each_color_layer(components, &params, |layer| {
                let DWRITE_GLYPH_RUN {
                    glyphIndices: glyphs,
                    glyphCount: count,
                    ..
                } = layer.glyphRun;
                // SAFETY: DirectWrite returned as many glyphs as it says.
                glyph_ids.extend_from_slice(unsafe {
                    slice_from_nullable(glyphs, count as usize, "a color layer has no glyphs")?
                });
                Ok(())
            })?;
        }
        if glyph_ids.len() < 2 {
            return Ok(None);
        }
        // `color_layers` doesn't ask for subpixels either.
        params.subpixel_rendering &= !params.is_emoji;
        self.glyph_analysis(components, &params, &glyph_ids)
            .map(Some)
    }

    fn glyph_analysis(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        glyph_ids: &[u16],
    ) -> Result<IDWriteGlyphRunAnalysis> {
        let (rendering_mode, grid_fit_mode) = self.rendering_mode(params)?;
        let antialias_mode = if params.subpixel_rendering {
            DWRITE_TEXT_ANTIALIAS_MODE_CLEARTYPE
        } else {
            DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE
        };
        self.with_glyph_run(params, glyph_ids, |glyph_run, origin| unsafe {
            Ok(components.factory.CreateGlyphRunAnalysis(
                glyph_run,
                None,
                rendering_mode,
                DWRITE_MEASURING_MODE_NATURAL,
                grid_fit_mode,
                antialias_mode,
                origin.X,
                origin.Y,
            )?)
        })
    }

    fn color_glyph(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
    ) -> Result<Option<ColorGlyph>> {
        let glyph_id = params.glyph_id.0 as u16;
        let glyph_ids = [glyph_id];
        let font_face = &self.fonts[params.font_id.0].font_face;
        self.with_glyph_run(params, &glyph_ids, |glyph_run, origin| {
            // `IDWriteFactory4::TranslateColorGlyphRun` rejects `COLR_PAINT_TREE` with
            // `E_INVALIDARG`, so probe and draw `COLR` v1 paint graphs through Direct2D first.
            if let Some(renderer) = colr_v1::renderer()
                && let Some((bounds, pixels)) =
                    renderer.render_glyph(font_face, glyph_run, glyph_id, origin)?
            {
                return Ok(Some(ColorGlyph::Bitmap { bounds, pixels }));
            }
            let color_runs = match unsafe {
                components.factory.TranslateColorGlyphRun(
                    origin,
                    glyph_run,
                    None,
                    COLOR_GLYPH_FORMATS,
                    DWRITE_MEASURING_MODE_NATURAL,
                    None,
                    0,
                )
            } {
                Ok(color_runs) => color_runs,
                Err(error) if error.code() == DWRITE_E_NOCOLOR => return Ok(None),
                Err(error) => return Err(error.into()),
            };
            let mut layers = Vec::new();
            let mut bitmap = None;
            let em_size = glyph_run.fontEmSize;
            while unsafe { color_runs.MoveNext() }?.as_bool() {
                let color_run = unsafe { &*color_runs.GetCurrentRun()? };
                let image_format = strip_outline_formats(color_run.glyphImageFormat);
                if image_format == DWRITE_GLYPH_IMAGE_FORMATS_COLR {
                    layers.push(self.color_layer(components, params, &color_run.Base)?);
                } else if layers.is_empty()
                    && bitmap.is_none()
                    && image_format == DWRITE_GLYPH_IMAGE_FORMATS_SVG
                {
                    if let Some(renderer) = svg_glyph::renderer() {
                        let layer = &color_run.Base;
                        let run_glyph_id = color_run_glyph_id(layer, params.glyph_id);
                        let baseline_origin =
                            Vector2::new(layer.baselineOriginX, layer.baselineOriginY);
                        bitmap = renderer.render_glyph(
                            &layer.glyphRun,
                            run_glyph_id,
                            baseline_origin,
                        )?;
                    }
                } else if layers.is_empty()
                    && bitmap.is_none()
                    && let Some(format) = bitmap_image_format(image_format)
                {
                    let layer = &color_run.Base;
                    let run_glyph_id = color_run_glyph_id(layer, params.glyph_id);
                    let font_face = (*layer.glyphRun.fontFace)
                        .as_ref()
                        .context("color bitmap glyph run has no font face")?
                        .cast::<IDWriteFontFace4>()?;
                    let baseline_origin =
                        Vector2::new(layer.baselineOriginX, layer.baselineOriginY);
                    bitmap = decode_bitmap_glyph(
                        &font_face,
                        run_glyph_id,
                        format,
                        em_size,
                        baseline_origin,
                    )?;
                }
            }
            if !layers.is_empty() {
                Ok(Some(ColorGlyph::Layers(layers)))
            } else if let Some((bounds, pixels)) = bitmap {
                Ok(Some(ColorGlyph::Bitmap { bounds, pixels }))
            } else {
                Ok(None)
            }
        })
    }

    #[cfg(test)]
    fn has_color_glyph(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        paint_reader: Option<&IDWritePaintReader>,
    ) -> Result<bool> {
        let glyph_id = params.glyph_id.0 as u16;
        if let Some(reader) = paint_reader
            && colr_v1::ColrV1Renderer::reader_has_paint_glyph(reader, glyph_id)
        {
            return Ok(true);
        }
        let glyph_ids = [glyph_id];
        self.with_glyph_run(params, &glyph_ids, |glyph_run, origin| {
            let color_runs = match unsafe {
                components.factory.TranslateColorGlyphRun(
                    origin,
                    glyph_run,
                    None,
                    COLOR_GLYPH_FORMATS,
                    DWRITE_MEASURING_MODE_NATURAL,
                    None,
                    0,
                )
            } {
                Ok(color_runs) => color_runs,
                Err(error) if error.code() == DWRITE_E_NOCOLOR => return Ok(false),
                Err(error) => return Err(error.into()),
            };
            while unsafe { color_runs.MoveNext() }?.as_bool() {
                let color_run = unsafe { &*color_runs.GetCurrentRun()? };
                let image_format = strip_outline_formats(color_run.glyphImageFormat);
                if image_format == DWRITE_GLYPH_IMAGE_FORMATS_COLR
                    || (image_format == DWRITE_GLYPH_IMAGE_FORMATS_SVG
                        && svg_glyph::renderer().is_some())
                    || bitmap_image_format(image_format).is_some()
                {
                    return Ok(true);
                }
            }
            Ok(false)
        })
    }

    #[cfg(test)]
    fn color_layers(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
    ) -> Result<Vec<ColorLayer>> {
        let mut layers = Vec::new();
        self.for_each_color_layer(components, params, |layer| {
            layers.push(self.color_layer(components, params, layer)?);
            Ok(())
        })?;
        Ok(layers)
    }

    fn color_layer(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        layer: &DWRITE_COLOR_GLYPH_RUN,
    ) -> Result<ColorLayer> {
        let (rendering_mode, grid_fit_mode) = self.rendering_mode(params)?;
        // SAFETY: The caller got `layer` from DirectWrite, which keeps its glyph run for the call.
        let analysis = unsafe {
            components.factory.CreateGlyphRunAnalysis(
                &layer.glyphRun,
                None,
                rendering_mode,
                DWRITE_MEASURING_MODE_NATURAL,
                grid_fit_mode,
                DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE,
                layer.baselineOriginX,
                layer.baselineOriginY,
            )?
        };
        // A layer in the text color has no `runColor`, and color glyphs are
        // rasterized without a text color.
        let color = if u32::from(layer.paletteIndex) == DWRITE_NO_PALETTE_INDEX {
            Rgba {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            }
        } else {
            Rgba {
                r: layer.runColor.r,
                g: layer.runColor.g,
                b: layer.runColor.b,
                a: layer.runColor.a,
            }
        };
        Ok(ColorLayer { color, analysis })
    }

    /// Calls `f` with each layer of a color glyph. A glyph without colors has none.
    fn for_each_color_layer(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        mut f: impl FnMut(&DWRITE_COLOR_GLYPH_RUN) -> Result<()>,
    ) -> Result<()> {
        let glyph_ids = [params.glyph_id.0 as u16];
        self.with_glyph_run(params, &glyph_ids, |glyph_run, origin| {
            let color_runs = match unsafe {
                components.factory.TranslateColorGlyphRun(
                    origin,
                    glyph_run,
                    None,
                    DWRITE_GLYPH_IMAGE_FORMATS_COLR,
                    DWRITE_MEASURING_MODE_NATURAL,
                    None,
                    0,
                )
            } {
                Ok(color_runs) => color_runs,
                Err(error) if error.code() == DWRITE_E_NOCOLOR => return Ok(()),
                Err(error) => return Err(error.into()),
            };
            while unsafe { color_runs.MoveNext() }?.as_bool() {
                let color_run = unsafe { &*color_runs.GetCurrentRun()? };
                let image_format = strip_outline_formats(color_run.glyphImageFormat);
                if image_format == DWRITE_GLYPH_IMAGE_FORMATS_COLR {
                    f(&color_run.Base)?;
                }
            }
            Ok(())
        })
    }

    fn raster_bounds(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
    ) -> Result<Bounds<DevicePixels>> {
        let glyph_id = checked_glyph_id(params.glyph_id)?;
        if self.fonts.get(params.font_id.0).is_none() || checked_em_size(params).is_none() {
            return Ok(Bounds::default());
        }
        // Every picture is asked for again below, which reports its errors.
        if let Err(error) = self.rasterize_batch(components, params) {
            log::debug!("Failed to rasterize glyphs together: {error:#}");
        }
        let color_layers = if params.is_emoji {
            match self
                .color_glyph(components, params)
                .context("Failed to measure color glyph")
                .log_err()
                .flatten()
            {
                Some(ColorGlyph::Bitmap { bounds, pixels }) => {
                    if checked_raster_rect(bounds, 4).is_err() {
                        return Ok(Bounds::default());
                    }
                    const MAX_HANDOFF_PIXELS: i64 = 256 * 256;
                    let pixel_count =
                        i64::from(bounds.size.width.0) * i64::from(bounds.size.height.0);
                    let mut next =
                        (1..=MAX_HANDOFF_PIXELS)
                            .contains(&pixel_count)
                            .then(|| MeasuredGlyph {
                                params: params.clone(),
                                bounds,
                                analysis: GlyphAnalysis::ColorBitmap(pixels),
                            });
                    if let Some(mut slot) = self.measured.try_lock() {
                        std::mem::swap(&mut *slot, &mut next);
                    }
                    return Ok(bounds);
                }
                Some(ColorGlyph::Layers(layers)) => layers,
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let glyph_ids = [glyph_id];
        let monochrome = if color_layers.is_empty() {
            Some(self.glyph_analysis(components, params, &glyph_ids)?)
        } else {
            None
        };
        let analyses = monochrome
            .iter()
            .chain(color_layers.iter().map(|layer| &layer.analysis));
        let texture_type = if params.subpixel_rendering {
            DWRITE_TEXTURE_CLEARTYPE_3x1
        } else {
            DWRITE_TEXTURE_ALIASED_1x1
        };

        let mut union: Option<Bounds<DevicePixels>> = None;
        for analysis in analyses {
            let rect = unsafe { analysis.GetAlphaTextureBounds(texture_type)? };
            let raw_width = i64::from(rect.right) - i64::from(rect.left);
            let raw_height = i64::from(rect.bottom) - i64::from(rect.top);
            if raw_width <= 0 || raw_height <= 0 {
                continue;
            }
            let Some(bounds) = checked_texture_bounds(rect) else {
                return Ok(Bounds::default());
            };
            union = match union {
                None => Some(bounds),
                Some(existing) => match checked_union_bounds(existing, bounds) {
                    Some(combined) => Some(combined),
                    None => return Ok(Bounds::default()),
                },
            };
        }
        let bounds = union.unwrap_or_default();
        if !bounds.is_empty() && checked_raster_rect(bounds, 4).is_err() {
            return Ok(Bounds::default());
        }
        const MAX_HANDOFF_PIXELS: i64 = 256 * 256;
        const MAX_HANDOFF_LAYERS: usize = 64;
        let pixels = i64::from(bounds.size.width.0) * i64::from(bounds.size.height.0);
        let mut next = if (1..=MAX_HANDOFF_PIXELS).contains(&pixels)
            && color_layers.len() <= MAX_HANDOFF_LAYERS
            && (!params.is_emoji || !color_layers.is_empty())
        {
            Some(MeasuredGlyph {
                params: params.clone(),
                bounds,
                analysis: match monochrome {
                    Some(analysis) => GlyphAnalysis::Monochrome(analysis),
                    None => GlyphAnalysis::Color(color_layers),
                },
            })
        } else {
            None
        };
        if let Some(mut slot) = self.measured.try_lock() {
            std::mem::swap(&mut *slot, &mut next);
        }
        Ok(bounds)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.fonts.get(font_id.0)?.glyph_for_char(ch)
    }

    fn rasterize_glyph(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        let glyph_id = checked_glyph_id(params.glyph_id)?;
        anyhow::ensure!(
            self.fonts.get(params.font_id.0).is_some(),
            "invalid font id {:?}",
            params.font_id
        );
        anyhow::ensure!(
            checked_em_size(params).is_some(),
            "invalid glyph font size {:?} or scale factor {}",
            params.font_size,
            params.scale_factor
        );
        let bytes_per_pixel = if params.is_emoji || params.subpixel_rendering {
            4
        } else {
            1
        };
        checked_raster_rect(glyph_bounds, bytes_per_pixel)?;

        let measured = self.measured.try_lock().and_then(|mut slot| {
            slot.take_if(|entry| entry.params == *params && entry.bounds == glyph_bounds)
        });
        let analysis = measured.map(|entry| entry.analysis);
        let glyph_ids = [glyph_id];
        if params.is_emoji {
            match analysis {
                Some(GlyphAnalysis::ColorBitmap(pixels)) => {
                    return Ok((glyph_bounds.size, pixels));
                }
                Some(GlyphAnalysis::Color(layers)) => {
                    if !layers.is_empty()
                        && let Ok(bitmap) = self.rasterize_color(layers, glyph_bounds)
                    {
                        return Ok((glyph_bounds.size, bitmap));
                    }
                }
                Some(GlyphAnalysis::Monochrome(_)) | None => match self
                    .color_glyph(components, params)
                {
                    Ok(Some(ColorGlyph::Bitmap { bounds, pixels })) if bounds == glyph_bounds => {
                        return Ok((glyph_bounds.size, pixels));
                    }
                    Ok(Some(ColorGlyph::Layers(layers))) => {
                        if let Ok(bitmap) = self.rasterize_color(layers, glyph_bounds) {
                            return Ok((glyph_bounds.size, bitmap));
                        }
                    }
                    Ok(Some(ColorGlyph::Bitmap { .. })) | Ok(None) => {}
                    Err(error) => {
                        log::debug!("Failed to rasterize color glyph: {error:#}");
                    }
                },
            }
            let analysis = self.glyph_analysis(components, params, &glyph_ids)?;
            let mask = self.rasterize_monochrome(analysis, params, glyph_bounds)?;
            let pixels = mask
                .into_iter()
                .flat_map(|alpha| [0, 0, 0, alpha])
                .collect();
            return Ok((glyph_bounds.size, pixels));
        }
        let analysis = match analysis {
            Some(GlyphAnalysis::Monochrome(analysis)) => analysis,
            Some(GlyphAnalysis::Color(_) | GlyphAnalysis::ColorBitmap(_)) | None => {
                self.glyph_analysis(components, params, &glyph_ids)?
            }
        };
        let mask = self.rasterize_monochrome(analysis, params, glyph_bounds)?;
        Ok((glyph_bounds.size, mask))
    }

    fn rasterize_monochrome(
        &self,
        glyph_analysis: IDWriteGlyphRunAnalysis,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<Vec<u8>> {
        if !params.subpixel_rendering {
            let (rect, _pixel_count, byte_len) = checked_raster_rect(glyph_bounds, 1)?;
            let mut bitmap_data = vec![0u8; byte_len];
            unsafe {
                glyph_analysis.CreateAlphaTexture(
                    DWRITE_TEXTURE_ALIASED_1x1,
                    &rect,
                    &mut bitmap_data,
                )?;
            }

            return Ok(bitmap_data);
        }

        let (rect, pixel_count, byte_len) = checked_raster_rect(glyph_bounds, 4)?;
        let rgb_len = pixel_count
            .checked_mul(3)
            .context("glyph subpixel byte size overflow")?;
        let mut bitmap_data = vec![0u8; byte_len];

        unsafe {
            glyph_analysis.CreateAlphaTexture(
                DWRITE_TEXTURE_CLEARTYPE_3x1,
                &rect,
                &mut bitmap_data[..rgb_len],
            )?;
        }

        // The output buffer expects RGBA data, so pad the alpha channel with zeros.
        for pixel_ix in (0..pixel_count).rev() {
            let src = pixel_ix * 3;
            let dst = pixel_ix * 4;
            (
                bitmap_data[dst],
                bitmap_data[dst + 1],
                bitmap_data[dst + 2],
                bitmap_data[dst + 3],
            ) = (
                bitmap_data[src],
                bitmap_data[src + 1],
                bitmap_data[src + 2],
                0,
            );
        }

        Ok(bitmap_data)
    }

    fn rasterize_color(
        &self,
        layers: Vec<ColorLayer>,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<Vec<u8>> {
        checked_raster_rect(glyph_bounds, 4)?;
        let mut bitmap = ColorGlyphBitmap::try_new(glyph_bounds.size)?;
        let rendering_params = system_font_rendering_params();
        let mut coverage = Vec::new();
        for layer in layers {
            let layer_bounds = unsafe {
                layer
                    .analysis
                    .GetAlphaTextureBounds(DWRITE_TEXTURE_ALIASED_1x1)?
            };
            let raw_width = i64::from(layer_bounds.right) - i64::from(layer_bounds.left);
            let raw_height = i64::from(layer_bounds.bottom) - i64::from(layer_bounds.top);
            if raw_width <= 0 || raw_height <= 0 {
                continue;
            }
            let Some(checked_layer) = checked_texture_bounds(layer_bounds) else {
                anyhow::bail!("color glyph layer bounds exceed raster limit");
            };
            let layer_size = size(checked_layer.size.width.0, checked_layer.size.height.0);
            let layer_pixels = (layer_size.width as usize)
                .checked_mul(layer_size.height as usize)
                .context("color glyph layer size overflow")?;
            coverage.clear();
            coverage.resize(layer_pixels, 0);
            unsafe {
                layer.analysis.CreateAlphaTexture(
                    DWRITE_TEXTURE_ALIASED_1x1,
                    &layer_bounds,
                    &mut coverage,
                )?
            };
            let offset_x = layer_bounds
                .left
                .checked_sub(glyph_bounds.origin.x.0)
                .context("color glyph layer x offset overflow")?;
            let offset_y = layer_bounds
                .top
                .checked_sub(glyph_bounds.origin.y.0)
                .context("color glyph layer y offset overflow")?;
            bitmap.composite(
                layer.color,
                bounds(point(offset_x, offset_y), layer_size),
                &coverage,
                rendering_params,
            );
        }
        Ok(bitmap.into_straight_bgra())
    }

    fn get_typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        let font = &self
            .fonts
            .get(font_id.0)
            .context("invalid font id")?
            .font_face;
        let glyph_indices = [checked_glyph_id(glyph_id)?];
        unsafe {
            let mut metrics = [DWRITE_GLYPH_METRICS::default()];
            font.GetDesignGlyphMetrics(glyph_indices.as_ptr(), 1, metrics.as_mut_ptr(), false)?;

            let metrics = &metrics[0];
            let advance_width = i64::from(metrics.advanceWidth);
            let advance_height = i64::from(metrics.advanceHeight);
            let left_side_bearing = i64::from(metrics.leftSideBearing);
            let right_side_bearing = i64::from(metrics.rightSideBearing);
            let top_side_bearing = i64::from(metrics.topSideBearing);
            let bottom_side_bearing = i64::from(metrics.bottomSideBearing);
            let vertical_origin_y = i64::from(metrics.verticalOriginY);

            let y_offset = vertical_origin_y + bottom_side_bearing - advance_height;
            let width = advance_width - (left_side_bearing + right_side_bearing);
            let height = advance_height - (top_side_bearing + bottom_side_bearing);

            Ok(Bounds {
                origin: Point {
                    x: left_side_bearing as f32,
                    y: y_offset as f32,
                },
                size: Size {
                    width: width as f32,
                    height: height as f32,
                },
            })
        }
    }

    fn get_advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        let font = &self
            .fonts
            .get(font_id.0)
            .context("invalid font id")?
            .font_face;
        let glyph_indices = [checked_glyph_id(glyph_id)?];
        unsafe {
            let mut metrics = [DWRITE_GLYPH_METRICS::default()];
            font.GetDesignGlyphMetrics(glyph_indices.as_ptr(), 1, metrics.as_mut_ptr(), false)?;

            let metrics = &metrics[0];

            Ok(Size {
                width: metrics.advanceWidth as f32,
                height: 0.0,
            })
        }
    }

    fn all_font_names(&self, components: &DirectWriteComponents) -> Vec<String> {
        let mut result =
            get_font_names_from_collection(&self.system_font_collection, &components.locale);
        result.extend(get_font_names_from_collection(
            &self.custom_font_collection,
            &components.locale,
        ));
        // Fonts are found by their typographic family names too.
        for collection in [&self.system_font_collection, &self.custom_font_collection] {
            result.extend(get_typographic_names_from_collection(
                collection,
                &components.locale,
            ));
        }
        result.sort_unstable();
        result.dedup();
        result
    }
}

struct MeasuredGlyph {
    params: RenderGlyphParams,
    bounds: Bounds<DevicePixels>,
    analysis: GlyphAnalysis,
}

enum GlyphAnalysis {
    Monochrome(IDWriteGlyphRunAnalysis),
    Color(Vec<ColorLayer>),
    ColorBitmap(Vec<u8>),
}

enum ColorGlyph {
    Layers(Vec<ColorLayer>),
    Bitmap {
        bounds: Bounds<DevicePixels>,
        pixels: Vec<u8>,
    },
}

struct ColorLayer {
    color: Rgba,
    analysis: IDWriteGlyphRunAnalysis,
}

const COLOR_GLYPH_FORMATS: DWRITE_GLYPH_IMAGE_FORMATS = DWRITE_GLYPH_IMAGE_FORMATS(
    DWRITE_GLYPH_IMAGE_FORMATS_COLR.0
        | DWRITE_GLYPH_IMAGE_FORMATS_SVG.0
        | DWRITE_GLYPH_IMAGE_FORMATS_PNG.0
        | DWRITE_GLYPH_IMAGE_FORMATS_JPEG.0
        | DWRITE_GLYPH_IMAGE_FORMATS_TIFF.0
        | DWRITE_GLYPH_IMAGE_FORMATS_PREMULTIPLIED_B8G8R8A8.0,
);

fn color_run_glyph_id(layer: &DWRITE_COLOR_GLYPH_RUN, fallback: GlyphId) -> u16 {
    if layer.glyphRun.glyphCount > 0 && !layer.glyphRun.glyphIndices.is_null() {
        // SAFETY: DirectWrite guarantees `glyphCount` valid entries.
        unsafe { *layer.glyphRun.glyphIndices }
    } else {
        fallback.0 as u16
    }
}

const MAX_BITMAP_GLYPH_DIM: u32 = 4096;
const MAX_BITMAP_GLYPH_ORIGIN: f32 = 4. * MAX_BITMAP_GLYPH_DIM as f32;
const MAX_BITMAP_GLYPH_BYTES: u64 = 16 * 1024 * 1024;
const MAX_GLYPH_DIM: i32 = MAX_BITMAP_GLYPH_DIM as i32;
const MAX_GLYPH_BYTES: usize = MAX_BITMAP_GLYPH_BYTES as usize;
const MAX_GLYPH_PIXELS: usize = MAX_GLYPH_BYTES / 4;

fn checked_em_size(params: &RenderGlyphParams) -> Option<f32> {
    let font_size = params.font_size.as_f32();
    let scale_factor = params.scale_factor;
    if !font_size.is_finite()
        || font_size <= 0.0
        || !scale_factor.is_finite()
        || scale_factor <= 0.0
    {
        return None;
    }
    let em_size = font_size * scale_factor;
    (em_size.is_finite() && em_size > 0.0).then_some(em_size)
}

fn checked_glyph_id(glyph_id: GlyphId) -> Result<u16> {
    u16::try_from(glyph_id.0).map_err(|_| anyhow::anyhow!("glyph id {} out of range", glyph_id.0))
}

fn checked_texture_bounds(rect: RECT) -> Option<Bounds<DevicePixels>> {
    let width = i64::from(rect.right) - i64::from(rect.left);
    let height = i64::from(rect.bottom) - i64::from(rect.top);
    if width <= 0
        || height <= 0
        || width > i64::from(MAX_GLYPH_DIM)
        || height > i64::from(MAX_GLYPH_DIM)
    {
        return None;
    }
    let bytes = width.checked_mul(height)?.checked_mul(4)?;
    if bytes > MAX_GLYPH_BYTES as i64 {
        return None;
    }
    Some(Bounds {
        origin: point(DevicePixels(rect.left), DevicePixels(rect.top)),
        size: size(DevicePixels(width as i32), DevicePixels(height as i32)),
    })
}

fn checked_union_bounds(
    a: Bounds<DevicePixels>,
    b: Bounds<DevicePixels>,
) -> Option<Bounds<DevicePixels>> {
    let left = i64::from(a.origin.x.0).min(i64::from(b.origin.x.0));
    let top = i64::from(a.origin.y.0).min(i64::from(b.origin.y.0));
    let right = (i64::from(a.origin.x.0) + i64::from(a.size.width.0))
        .max(i64::from(b.origin.x.0) + i64::from(b.size.width.0));
    let bottom = (i64::from(a.origin.y.0) + i64::from(a.size.height.0))
        .max(i64::from(b.origin.y.0) + i64::from(b.size.height.0));
    let rect = RECT {
        left: i32::try_from(left).ok()?,
        top: i32::try_from(top).ok()?,
        right: i32::try_from(right).ok()?,
        bottom: i32::try_from(bottom).ok()?,
    };
    checked_texture_bounds(rect)
}

fn checked_raster_rect(
    glyph_bounds: Bounds<DevicePixels>,
    bytes_per_pixel: usize,
) -> Result<(RECT, usize, usize)> {
    let width = glyph_bounds.size.width.0;
    let height = glyph_bounds.size.height.0;
    anyhow::ensure!(width > 0 && height > 0, "glyph bounds are empty");
    anyhow::ensure!(
        width <= MAX_GLYPH_DIM && height <= MAX_GLYPH_DIM,
        "glyph dimensions {}x{} exceed maximum {}",
        width,
        height,
        MAX_GLYPH_DIM
    );
    let right = glyph_bounds
        .origin
        .x
        .0
        .checked_add(width)
        .context("glyph bounds right coordinate overflow")?;
    let bottom = glyph_bounds
        .origin
        .y
        .0
        .checked_add(height)
        .context("glyph bounds bottom coordinate overflow")?;
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .context("glyph pixel count overflow")?;
    anyhow::ensure!(
        pixel_count <= MAX_GLYPH_PIXELS,
        "glyph pixel count {pixel_count} exceeds maximum {MAX_GLYPH_PIXELS}"
    );
    let byte_len = pixel_count
        .checked_mul(bytes_per_pixel)
        .context("glyph byte size overflow")?;
    anyhow::ensure!(
        byte_len <= MAX_GLYPH_BYTES,
        "glyph buffer size {byte_len} exceeds maximum {MAX_GLYPH_BYTES}"
    );
    Ok((
        RECT {
            left: glyph_bounds.origin.x.0,
            top: glyph_bounds.origin.y.0,
            right,
            bottom,
        },
        pixel_count,
        byte_len,
    ))
}

fn strip_outline_formats(format: DWRITE_GLYPH_IMAGE_FORMATS) -> DWRITE_GLYPH_IMAGE_FORMATS {
    DWRITE_GLYPH_IMAGE_FORMATS(
        format.0 & !(DWRITE_GLYPH_IMAGE_FORMATS_TRUETYPE.0 | DWRITE_GLYPH_IMAGE_FORMATS_CFF.0),
    )
}

fn bitmap_image_format(format: DWRITE_GLYPH_IMAGE_FORMATS) -> Option<DWRITE_GLYPH_IMAGE_FORMATS> {
    match strip_outline_formats(format) {
        DWRITE_GLYPH_IMAGE_FORMATS_PNG
        | DWRITE_GLYPH_IMAGE_FORMATS_JPEG
        | DWRITE_GLYPH_IMAGE_FORMATS_TIFF
        | DWRITE_GLYPH_IMAGE_FORMATS_PREMULTIPLIED_B8G8R8A8 => Some(strip_outline_formats(format)),
        _ => None,
    }
}

/// Borrowed image bytes and metrics returned by `IDWriteFontFace4::GetGlyphImageData`.
struct GlyphImageData<'a> {
    font_face: &'a IDWriteFontFace4,
    data: DWRITE_GLYPH_IMAGE_DATA,
    context: *mut c_void,
}

impl<'a> GlyphImageData<'a> {
    fn get(
        font_face: &'a IDWriteFontFace4,
        glyph_id: u16,
        pixels_per_em: u32,
        format: DWRITE_GLYPH_IMAGE_FORMATS,
    ) -> Result<Self> {
        let mut data = DWRITE_GLYPH_IMAGE_DATA::default();
        let mut context = ptr::null_mut();
        // SAFETY: `data` and `context` are valid out pointers for the call. Any returned context
        // is released on drop via `ReleaseGlyphImageData`.
        unsafe {
            font_face.GetGlyphImageData(
                glyph_id,
                pixels_per_em,
                format,
                &mut data,
                &mut context,
            )?;
        }
        Ok(Self {
            font_face,
            data,
            context,
        })
    }

    fn bytes(&self) -> Option<&[u8]> {
        if self.data.imageData.is_null() || self.data.imageDataSize == 0 {
            return None;
        }
        // SAFETY: DirectWrite keeps `imageDataSize` bytes alive until `ReleaseGlyphImageData`.
        Some(unsafe {
            slice::from_raw_parts(self.data.imageData.cast(), self.data.imageDataSize as usize)
        })
    }
}

impl Drop for GlyphImageData<'_> {
    fn drop(&mut self) {
        // SAFETY: `context` came from `GetGlyphImageData` on this face and is released only here.
        unsafe { self.font_face.ReleaseGlyphImageData(self.context) };
    }
}

/// Computes the scaled raster bounds of a bitmap glyph from DirectWrite's strike metrics.
///
/// `horizontal_left_origin` gives the baseline origin in the bitmap's top-down pixel coordinates,
/// so the unscaled bitmap starts at `(-horizontal_left_origin.x, -horizontal_left_origin.y)`
/// relative to `baseline_origin`.
fn scale_bitmap_bounds(
    src_width: u32,
    src_height: u32,
    horizontal_left_origin: POINT,
    strike_ppem: u32,
    em_size: f32,
    baseline_origin: Vector2,
) -> Option<Bounds<DevicePixels>> {
    if src_width == 0 || src_height == 0 || !em_size.is_finite() || em_size <= 0.0 {
        return None;
    }
    let scale = if strike_ppem > 0 {
        em_size / strike_ppem as f32
    } else {
        1.0
    };
    let width = (src_width as f32 * scale).round();
    let height = (src_height as f32 * scale).round();
    if width < 1.0
        || height < 1.0
        || width > MAX_BITMAP_GLYPH_DIM as f32
        || height > MAX_BITMAP_GLYPH_DIM as f32
    {
        return None;
    }
    let origin_x = (baseline_origin.X - horizontal_left_origin.x as f32 * scale).round();
    let origin_y = (baseline_origin.Y - horizontal_left_origin.y as f32 * scale).round();
    // The edges of glyphs are added up, which must not overflow for the numbers of a broken font.
    let origins = -MAX_BITMAP_GLYPH_ORIGIN..=MAX_BITMAP_GLYPH_ORIGIN;
    if !origins.contains(&origin_x) || !origins.contains(&origin_y) {
        return None;
    }
    Some(bounds(
        point(DevicePixels(origin_x as i32), DevicePixels(origin_y as i32)),
        size(DevicePixels(width as i32), DevicePixels(height as i32)),
    ))
}

fn decode_bitmap_glyph(
    font_face: &IDWriteFontFace4,
    glyph_id: u16,
    format: DWRITE_GLYPH_IMAGE_FORMATS,
    em_size: f32,
    baseline_origin: Vector2,
) -> Result<Option<(Bounds<DevicePixels>, Vec<u8>)>> {
    if !em_size.is_finite() || em_size <= 0.0 {
        return Ok(None);
    }
    let requested_ppem = em_size.round().clamp(1.0, u32::MAX as f32) as u32;
    let image = GlyphImageData::get(font_face, glyph_id, requested_ppem, format)?;
    let Some(bytes) = image.bytes() else {
        return Ok(None);
    };
    let strike_ppem = image.data.pixelsPerEm;
    let origin = image.data.horizontalLeftOrigin;
    let pixel_size = image.data.pixelSize;

    let (bounds, mut pbgra) = if format == DWRITE_GLYPH_IMAGE_FORMATS_PREMULTIPLIED_B8G8R8A8 {
        let Some(bounds) = scale_bitmap_bounds(
            pixel_size.width,
            pixel_size.height,
            origin,
            strike_ppem,
            em_size,
            baseline_origin,
        ) else {
            return Ok(None);
        };
        let byte_len = u64::from(pixel_size.width)
            .checked_mul(u64::from(pixel_size.height))
            .and_then(|pixels| pixels.checked_mul(4))
            .context("bitmap glyph byte size overflow")?;
        anyhow::ensure!(
            byte_len <= MAX_BITMAP_GLYPH_BYTES && bytes.len() as u64 >= byte_len,
            "raw bitmap glyph data is truncated or exceeds the decode limit"
        );
        let raw = &bytes[..byte_len as usize];
        let target_width = bounds.size.width.0 as u32;
        let target_height = bounds.size.height.0 as u32;
        let pixels = if (target_width, target_height) != (pixel_size.width, pixel_size.height) {
            crate::wic::scale_pbgra(
                pixel_size.width,
                pixel_size.height,
                raw,
                target_width,
                target_height,
                MAX_BITMAP_GLYPH_DIM,
                MAX_BITMAP_GLYPH_BYTES,
            )?
            .pbgra
        } else {
            raw.to_vec()
        };
        (bounds, pixels)
    } else {
        let hinted_bounds = scale_bitmap_bounds(
            pixel_size.width,
            pixel_size.height,
            origin,
            strike_ppem,
            em_size,
            baseline_origin,
        );
        let target_size =
            hinted_bounds.map(|bounds| (bounds.size.width.0 as u32, bounds.size.height.0 as u32));
        let frame = crate::wic::decode_first_frame_pbgra(
            bytes,
            target_size,
            MAX_BITMAP_GLYPH_BYTES,
            MAX_BITMAP_GLYPH_DIM,
        )?;
        let Some(bounds) = hinted_bounds else {
            let Some(bounds) = scale_bitmap_bounds(
                frame.width,
                frame.height,
                origin,
                strike_ppem,
                em_size,
                baseline_origin,
            ) else {
                return Ok(None);
            };
            let target_width = bounds.size.width.0 as u32;
            let target_height = bounds.size.height.0 as u32;
            let mut pixels = if (target_width, target_height) != (frame.width, frame.height) {
                crate::wic::scale_pbgra(
                    frame.width,
                    frame.height,
                    &frame.pbgra,
                    target_width,
                    target_height,
                    MAX_BITMAP_GLYPH_DIM,
                    MAX_BITMAP_GLYPH_BYTES,
                )?
                .pbgra
            } else {
                frame.pbgra
            };
            premultiplied_to_straight_bgra(&mut pixels);
            return Ok(Some((bounds, pixels)));
        };
        (bounds, frame.pbgra)
    };
    premultiplied_to_straight_bgra(&mut pbgra);
    Ok(Some((bounds, pbgra)))
}

/// Converts premultiplied BGRA pixels to straight BGRA in place.
fn premultiplied_to_straight_bgra(pixels: &mut [u8]) {
    let (pixels, _) = pixels.as_chunks_mut::<4>();
    for pixel in pixels {
        let alpha = u32::from(pixel[3]);
        if alpha == 0 {
            pixel[0] = 0;
            pixel[1] = 0;
            pixel[2] = 0;
        } else if alpha < 255 {
            let half = alpha / 2;
            for channel in &mut pixel[..3] {
                let value = u32::from(*channel).min(alpha);
                *channel = ((value * 255 + half) / alpha) as u8;
            }
        }
    }
}

struct ColorGlyphBitmap {
    width: usize,
    height: usize,
    blue: Vec<f32>,
    green: Vec<f32>,
    red: Vec<f32>,
    alpha: Vec<f32>,
}

impl ColorGlyphBitmap {
    fn try_new(size: Size<DevicePixels>) -> Result<Self> {
        let (_, len, _) = checked_raster_rect(Bounds::new(Point::default(), size), 4)?;
        Ok(Self {
            width: size.width.0 as usize,
            height: size.height.0 as usize,
            blue: vec![0.0; len],
            green: vec![0.0; len],
            red: vec![0.0; len],
            alpha: vec![0.0; len],
        })
    }

    fn composite(
        &mut self,
        color: Rgba,
        bounds: Bounds<i32>,
        coverage: &[u8],
        rendering_params: &FontRenderingParams,
    ) {
        if bounds.size.width <= 0 || bounds.size.height <= 0 {
            return;
        }
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            ..
        } = *rendering_params;
        let Rgba {
            r: red,
            g: green,
            b: blue,
            a: color_alpha,
        } = color;
        let brightness = color_brightness([red, green, blue]);
        let contrast = light_on_dark_contrast(grayscale_enhanced_contrast, brightness);

        let width = i64::from(self.width as i32);
        let height = i64::from(self.height as i32);
        let origin_x = i64::from(bounds.origin.x);
        let origin_y = i64::from(bounds.origin.y);
        let left = origin_x.clamp(0, width);
        let right = (origin_x + i64::from(bounds.size.width)).clamp(left, width);
        let top = origin_y.clamp(0, height);
        let bottom = (origin_y + i64::from(bounds.size.height)).clamp(top, height);
        let len = (right - left) as usize;
        if len == 0 {
            return;
        }
        let skipped_columns = (left - origin_x) as usize;
        let stride = bounds.size.width as usize;
        for y in top..bottom {
            let Some(coverage_start) = ((y - origin_y) as usize)
                .checked_mul(stride)
                .and_then(|row| row.checked_add(skipped_columns))
            else {
                return;
            };
            let pixel_start = y as usize * self.width + left as usize;
            let pixels = pixel_start..pixel_start + len;
            // Equal-length slices let the compiler drop the bounds checks in the loop below.
            let (
                Some(coverage_row),
                Some(blue_row),
                Some(green_row),
                Some(red_row),
                Some(alpha_row),
            ) = (
                coverage.get(coverage_start..coverage_start + len),
                self.blue.get_mut(pixels.clone()),
                self.green.get_mut(pixels.clone()),
                self.red.get_mut(pixels.clone()),
                self.alpha.get_mut(pixels),
            )
            else {
                log::error!("color glyph layer coverage is smaller than its bounds");
                return;
            };
            for index in 0..len {
                let corrected = apply_alpha_correction(
                    enhance_contrast(coverage_row[index] as f32 / 255.0, contrast),
                    brightness,
                    gamma_ratios,
                );
                let alpha = (corrected * color_alpha).clamp(0.0, 1.0);
                let remaining = 1.0 - alpha;
                blue_row[index] = blue * alpha + blue_row[index] * remaining;
                green_row[index] = green * alpha + green_row[index] * remaining;
                red_row[index] = red * alpha + red_row[index] * remaining;
                alpha_row[index] = alpha + alpha_row[index] * remaining;
            }
        }
    }

    fn into_straight_bgra(self) -> Vec<u8> {
        let len = self.alpha.len();
        let mut bytes = vec![0u8; len * 4];
        let (blue, green, red, alpha) = (
            &self.blue[..len],
            &self.green[..len],
            &self.red[..len],
            &self.alpha[..len],
        );
        for (index, pixel) in bytes.chunks_exact_mut(4).enumerate() {
            let pixel_alpha = alpha[index].clamp(0.0, 1.0);
            let unpremultiply = if pixel_alpha > 0.0 {
                1.0 / pixel_alpha
            } else {
                0.0
            };
            pixel[0] = to_unorm8(blue[index] * unpremultiply);
            pixel[1] = to_unorm8(green[index] * unpremultiply);
            pixel[2] = to_unorm8(red[index] * unpremultiply);
            pixel[3] = to_unorm8(pixel_alpha);
        }
        bytes
    }
}

fn to_unorm8(value: f32) -> u8 {
    // Not `round()`, since SSE2 has no rounding instruction.
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

// These mirror the functions of the same names in `gpui_renderer_d3d11`'s `shaders.hlsl`.

fn color_brightness([red, green, blue]: [f32; 3]) -> f32 {
    red * 0.30 + green * 0.59 + blue * 0.11
}

fn light_on_dark_contrast(enhanced_contrast: f32, brightness: f32) -> f32 {
    enhanced_contrast * (4.0 * (0.75 - brightness)).clamp(0.0, 1.0)
}

fn enhance_contrast(alpha: f32, contrast: f32) -> f32 {
    alpha * (contrast + 1.0) / (alpha * contrast + 1.0)
}

fn apply_alpha_correction(alpha: f32, brightness: f32, gamma_ratios: [f32; 4]) -> f32 {
    let brightness_adjustment = gamma_ratios[0] * brightness + gamma_ratios[1];
    let correction =
        brightness_adjustment * alpha + (gamma_ratios[2] * brightness + gamma_ratios[3]);
    alpha + alpha * (1.0 - alpha) * correction
}

struct TextRendererWrapper(IDWriteTextRenderer);

impl TextRendererWrapper {
    fn new() -> Self {
        TextRendererWrapper(TextRenderer.into())
    }
}

#[implement(IDWriteTextRenderer)]
struct TextRenderer;

struct RendererContext<'t, 'a, 'b> {
    text_system: &'t DirectWriteState,
    components: &'a DirectWriteComponents,
    scratch: &'t mut LineScratch,
    runs: Vec<ShapedRun>,
    runs_in_visual_order: bool,
    layout: &'b IDWriteTextLayout,
    requested_fonts: &'b [(u32, FontId)],
    width: f32,
}

impl RendererContext<'_, '_, '_> {
    fn push_run(&mut self, left: f32, run: ShapedRun) {
        let order = &mut self.scratch.run_order;
        if order
            .last()
            .is_some_and(|(previous_left, _)| previous_left.total_cmp(&left).is_gt())
        {
            self.runs_in_visual_order = false;
        }
        order.push((left, self.runs.len()));
        self.runs.push(run);
    }

    fn finish_runs(mut self) -> Vec<ShapedRun> {
        if self.runs_in_visual_order {
            return self.runs;
        }

        // A style boundary can split an RTL span into callbacks delivered rightmost first.
        let order = &mut self.scratch.run_order;
        order.sort_unstable_by(|(left_a, source_a), (left_b, source_b)| {
            left_a
                .total_cmp(left_b)
                .then_with(|| source_a.cmp(source_b))
        });
        // Each entry names the source for that destination. Follow each cycle in place,
        // marking destinations as fixed so later iterations skip them.
        for start in 0..order.len() {
            let mut destination = start;
            loop {
                let source = std::mem::replace(&mut order[destination].1, destination);
                if source == start {
                    break;
                }
                self.runs.swap(destination, source);
                destination = source;
            }
        }
        self.runs
    }
}

#[allow(non_snake_case)]
impl IDWritePixelSnapping_Impl for TextRenderer_Impl {
    fn IsPixelSnappingDisabled(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
    ) -> windows::core::Result<BOOL> {
        Ok(BOOL(0))
    }

    fn GetCurrentTransform(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        transform: *mut DWRITE_MATRIX,
    ) -> windows::core::Result<()> {
        unsafe {
            *transform = DWRITE_MATRIX {
                m11: 1.0,
                m12: 0.0,
                m21: 0.0,
                m22: 1.0,
                dx: 0.0,
                dy: 0.0,
            };
        }
        Ok(())
    }

    fn GetPixelsPerDip(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
    ) -> windows::core::Result<f32> {
        Ok(1.0)
    }
}

#[allow(non_snake_case)]
impl IDWriteTextRenderer_Impl for TextRenderer_Impl {
    fn DrawGlyphRun(
        &self,
        clientdrawingcontext: *const ::core::ffi::c_void,
        baselineoriginx: f32,
        _baselineoriginy: f32,
        _measuringmode: DWRITE_MEASURING_MODE,
        glyphrun: *const DWRITE_GLYPH_RUN,
        glyphrundescription: *const DWRITE_GLYPH_RUN_DESCRIPTION,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        let glyphrun = unsafe { &*glyphrun };
        let glyph_count = glyphrun.glyphCount as usize;
        let desc = unsafe { &*glyphrundescription };
        let text = match glyph_count {
            0 => Some(unsafe {
                slice_from_nullable(
                    desc.string.as_ptr(),
                    desc.stringLength as usize,
                    "DirectWrite returned a null run string",
                )?
            }),
            _ => None,
        };
        let context = unsafe { &mut *(clientdrawingcontext.cast::<RendererContext>().cast_mut()) };
        let Some(font_face) = glyphrun.fontFace.as_ref() else {
            return Ok(());
        };
        // This `cast()` action here should never fail since we are running on Win10+, and
        // `IDWriteFontFace3` requires Win10
        let Ok(font_face) = &font_face.cast::<IDWriteFontFace3>() else {
            return Err(Error::new(
                DWRITE_E_UNSUPPORTEDOPERATION,
                "Failed to cast font face",
            ));
        };

        let font_face_key = font_face.cast::<IUnknown>().unwrap().as_raw().addr();
        // Different feature and fallback settings can share one DirectWrite face.
        let source = context
            .requested_fonts
            .partition_point(|(end, _)| *end <= desc.textPosition);
        let font_id = context
            .requested_fonts
            .get(source)
            .map(|&(_, id)| id)
            .filter(|id| {
                let font = &context.text_system.fonts[id.0];
                let draws_own_face = font.font_face == *font_face;
                if draws_own_face && !font.draws_own_face.load(Ordering::Relaxed) {
                    // DirectWrite splits lines in symbol fonts differently.
                    // SAFETY: `font_face` is a live COM object.
                    let is_symbol_font = unsafe { font_face.IsSymbolFont() }.as_bool();
                    font.draws_own_face
                        .store(!is_symbol_font, Ordering::Relaxed);
                }
                draws_own_face
            })
            .or_else(|| {
                context
                    .text_system
                    .font_info_cache
                    .get(&font_face_key)
                    .copied()
            })
            // DirectWrite can serve a face that we did not create, usually from font fallback.
            .or_else(|| {
                let served_fonts = &mut context.scratch.served_fonts;
                let served = match served_fonts
                    .iter()
                    .position(|(key, _)| *key == font_face_key)
                {
                    Some(served) => served,
                    None => {
                        let info = context
                            .text_system
                            .served_font(context.components, font_face)?;
                        served_fonts.push((font_face_key, info));
                        served_fonts.len() - 1
                    }
                };
                Some(FontId(context.text_system.fonts.len() + served))
            })
            .ok_or_else(|| Error::new(DWRITE_E_NOFONT, "Failed to create font"))?;

        if let Some(text) = text {
            // Tabs have layout advances but no glyph advances. Keep invisible
            // glyphs so LineLayout can map their byte indices to caret positions.
            let mut glyphs = Vec::new();
            let mut run_left = f32::INFINITY;
            for (offset, &character) in text.iter().enumerate() {
                if character != u16::from(b'\t') {
                    continue;
                }
                let position = desc.textPosition + offset as u32;
                let mut x = 0.0;
                let mut y = 0.0;
                let mut metrics = DWRITE_HIT_TEST_METRICS::default();
                let mut space = 0;
                unsafe {
                    context.layout.HitTestTextPosition(
                        position,
                        false,
                        &mut x,
                        &mut y,
                        &mut metrics,
                    )?;
                    font_face.GetGlyphIndices(&u32::from(b' '), 1, &mut space)?;
                }
                glyphs.push(ShapedGlyph {
                    id: GlyphId(u32::from(space)),
                    position: point(px(metrics.left), px(0.0)),
                    index: context
                        .scratch
                        .index_converter
                        .utf8_ix_for_utf16_ix(position as usize),
                    is_emoji: false,
                });
                context.width = context.width.max(metrics.left + metrics.width);
                run_left = run_left.min(metrics.left);
            }
            if !glyphs.is_empty() {
                if glyphrun.bidiLevel % 2 == 1 {
                    glyphs.reverse();
                }
                let glyphs = ShapedGlyphs::from_vec(glyphs);
                context.push_run(run_left, ShapedRun { font_id, glyphs });
            }
        } else {
            let face_info = &context
                .text_system
                .font_info(&context.scratch.served_fonts, font_id)
                .face_info;
            let glyph_ids = unsafe {
                slice_from_nullable(
                    glyphrun.glyphIndices,
                    glyph_count,
                    "DirectWrite returned a null glyph indices array",
                )?
            };
            let glyph_advances = unsafe {
                slice_from_nullable(
                    glyphrun.glyphAdvances,
                    glyph_count,
                    "DirectWrite returned a null glyph advances array",
                )?
            };
            // Without a typography, DirectWrite leaves the offsets of simple text out.
            let glyph_offsets = (!glyphrun.glyphOffsets.is_null()).then(|| {
                // SAFETY: A non-null array has an offset for each glyph of the run and outlives
                // this call.
                unsafe { slice::from_raw_parts(glyphrun.glyphOffsets, glyph_count) }
            });
            let cluster_map = unsafe {
                slice_from_nullable(
                    desc.clusterMap,
                    desc.stringLength as usize,
                    "DirectWrite returned a null cluster map",
                )?
            };

            let glyph_utf16_starts = glyph_utf16_start_indices(
                cluster_map,
                glyph_count,
                &mut context.scratch.glyph_utf16_starts,
            );
            // At odd bidi levels the glyphs extend leftwards from the baseline origin.
            let is_rtl = glyphrun.bidiLevel % 2 == 1;
            // DirectWrite then puts each glyph's right edge at the pen, so a glyph starts its own
            // advance to the left. Kerning and marks only change how far the pen moves on.
            let design_advances = if is_rtl {
                design_advances(font_face, glyph_ids, glyphrun.fontEmSize)?
            } else {
                Vec::new()
            };
            let mut advance = 0.0;
            let glyphs = glyph_ids.iter().enumerate().map(|(glyph_idx, glyph_id)| {
                let id = GlyphId(*glyph_id as u32);
                let utf16_idx = desc.textPosition as usize + glyph_utf16_starts[glyph_idx];
                let is_emoji = face_info.is_color_glyph(id)
                    && !requests_text_presentation(&context.scratch.text, utf16_idx);
                let glyph_advance = glyph_advances[glyph_idx];
                let offset =
                    glyph_offsets.map_or_else(Default::default, |offsets| offsets[glyph_idx]);
                let x = if is_rtl {
                    baselineoriginx - advance - design_advances[glyph_idx] - offset.advanceOffset
                } else {
                    baselineoriginx + advance + offset.advanceOffset
                };
                advance += glyph_advance;
                ShapedGlyph {
                    id,
                    position: point(px(x), px(-offset.ascenderOffset)),
                    index: context
                        .scratch
                        .index_converter
                        .utf8_ix_for_utf16_ix(utf16_idx),
                    is_emoji,
                }
            });
            let glyphs = if is_rtl {
                // Reversed, the glyphs go from left to right. A letter still comes before its marks,
                // because GPUI takes the edge of a cluster from its first glyph.
                let mut glyphs: Vec<_> = glyphs.collect();
                reorder_rtl_glyphs(&mut glyphs, glyph_advances);
                ShapedGlyphs::from_vec(glyphs)
            } else {
                glyphs.collect()
            };
            let mut space = 0;
            if glyphs.iter().any(|glyph| glyph.is_emoji) {
                // SAFETY: Both pointers are to one value, as the count says.
                unsafe { font_face.GetGlyphIndices(&u32::from(b' '), 1, &mut space)? };
            }
            let glyphs = if space != 0 {
                let mut glyphs = glyphs.into_vec();
                add_emoji_edges(
                    &mut glyphs,
                    glyph_utf16_starts,
                    glyph_advances,
                    baselineoriginx,
                    is_rtl,
                    GlyphId(u32::from(space)),
                );
                ShapedGlyphs::from_vec(glyphs)
            } else {
                glyphs
            };
            let (left, right) = if is_rtl {
                (baselineoriginx - advance, baselineoriginx)
            } else {
                (baselineoriginx, baselineoriginx + advance)
            };
            context.width = context.width.max(right);
            context.push_run(left, ShapedRun { font_id, glyphs });
        }
        Ok(())
    }

    fn DrawUnderline(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        _baselineoriginx: f32,
        _baselineoriginy: f32,
        _underline: *const DWRITE_UNDERLINE,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(
            E_NOTIMPL,
            "DrawUnderline unimplemented",
        ))
    }

    fn DrawStrikethrough(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        _baselineoriginx: f32,
        _baselineoriginy: f32,
        _strikethrough: *const DWRITE_STRIKETHROUGH,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(
            E_NOTIMPL,
            "DrawStrikethrough unimplemented",
        ))
    }

    fn DrawInlineObject(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        _originx: f32,
        _originy: f32,
        _inlineobject: windows::core::Ref<IDWriteInlineObject>,
        _issideways: BOOL,
        _isrighttoleft: BOOL,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(
            E_NOTIMPL,
            "DrawInlineObject unimplemented",
        ))
    }
}

fn reorder_rtl_glyphs(glyphs: &mut [ShapedGlyph], advances: &[f32]) {
    let mut start = 0;
    for (i, &advance) in advances.iter().enumerate().skip(1) {
        if advance != 0.0 || glyphs[i].index != glyphs[i - 1].index {
            glyphs[start..i].reverse();
            start = i;
        }
    }
    glyphs[start..].reverse();
    glyphs.reverse();
}

/// The advances the font gives `glyphs`, in DIPs, before kerning and mark positioning.
fn design_advances(
    font_face: &IDWriteFontFace3,
    glyphs: &[u16],
    em_size: f32,
) -> windows::core::Result<Vec<f32>> {
    let mut metrics = DWRITE_FONT_METRICS1::default();
    let mut advances = vec![0; glyphs.len()];
    // SAFETY: `glyphs` and `advances` have the same length, and all the buffers outlive the calls.
    unsafe {
        font_face.GetMetrics(&mut metrics);
        font_face.GetDesignGlyphAdvances(
            glyphs.len() as u32,
            glyphs.as_ptr(),
            advances.as_mut_ptr(),
            false,
        )?;
    }
    let scale = em_size / f32::from(metrics.Base.designUnitsPerEm);
    Ok(advances
        .into_iter()
        .map(|advance| advance as f32 * scale)
        .collect())
}

/// DirectWrite can choose a color glyph even when the base character is followed by VS15.
fn requests_text_presentation(text: &[u16], cluster_start: usize) -> bool {
    text.get(cluster_start..)
        .is_some_and(|tail| char::decode_utf16(tail.iter().copied()).nth(1) == Some(Ok('\u{FE0E}')))
}

/// The color emoji font that comes with Windows.
const EMOJI_FONT_FAMILY: &str = "Segoe UI Emoji";

/// Returns the UTF-16 ranges of the emoji in `text` that `runs` draw in black although
/// `emoji_font` has them in color.
///
/// DirectWrite picks the first font that maps a character, whether or not it should look like
/// an emoji. Segoe UI maps the `1` of `1️⃣`, and the system fallback has `⭐` in Segoe UI Symbol.
///
/// Leaves out emoji drawn with a font for which `is_app_fallback` returns true at their UTF-16
/// offset. The app chose that font for them.
fn monochrome_emoji<'a>(
    text: &str,
    runs: &[ShapedRun],
    emoji_font: impl Fn() -> Option<&'a FontInfo>,
    is_app_fallback: impl Fn(u32, FontId) -> bool,
) -> Vec<DWRITE_TEXT_RANGE> {
    let font_at = |index: usize| {
        runs.iter()
            .find(|run| run.glyphs.iter().any(|glyph| glyph.index == index))
            .map(|run| run.font_id)
    };
    let color_glyph_indices: FxHashSet<usize> = runs
        .iter()
        .flat_map(|run| run.glyphs.iter())
        .filter(|glyph| glyph.is_emoji)
        .map(|glyph| glyph.index)
        .collect();
    let has_color_glyph = |character: char| {
        // The digits, `#` and `*` get their color from the keycap around them.
        character.is_ascii()
            || emoji_font().is_some_and(|emoji_font| {
                emoji_font
                    .glyph_for_char(character)
                    .is_some_and(|glyph_id| emoji_font.face_info.is_color_glyph(glyph_id))
            })
    };
    let mut utf16_offset = 0;
    text.grapheme_indices(true)
        .filter_map(|(index, grapheme)| {
            let range = DWRITE_TEXT_RANGE {
                startPosition: utf16_offset,
                length: grapheme.encode_utf16().count() as u32,
            };
            utf16_offset += range.length;
            (has_emoji_presentation(grapheme)
                && !color_glyph_indices.contains(&index)
                && grapheme.chars().next().is_some_and(has_color_glyph)
                && !font_at(index)
                    .is_some_and(|font_id| is_app_fallback(range.startPosition, font_id)))
            .then_some(range)
        })
        .collect()
}

/// Gives all glyphs of an emoji the index of its start, so that no caret goes inside it.
///
/// Segoe UI Emoji draws a flag as two letters, and people with different skin tones one by one.
fn join_emoji_glyphs(text: &str, runs: &mut [ShapedRun]) {
    let emoji: Vec<_> = text
        .grapheme_indices(true)
        .filter(|(_, grapheme)| grapheme.contains(starts_or_requests_emoji))
        .map(|(start, grapheme)| start..start + grapheme.len())
        .collect();
    for run in runs {
        let mut glyphs = std::mem::take(&mut run.glyphs).into_vec();
        for glyph in &mut glyphs {
            let following = emoji.partition_point(|range| range.end <= glyph.index);
            if let Some(range) = emoji.get(following)
                && range.start < glyph.index
            {
                glyph.index = range.start;
            }
        }
        run.glyphs = ShapedGlyphs::from_vec(glyphs);
    }
}

/// Interprets an optional DirectWrite array pointer as a slice, treating a
/// null pointer with a zero length as an empty slice. A null pointer with a
/// nonzero length fails with `null_error_message`.
///
/// # Safety
///
/// When `ptr` is non-null, the caller must guarantee that it points to a valid
/// array of at least `len` elements that outlives the returned slice.
unsafe fn slice_from_nullable<'a, T>(
    ptr: *const T,
    len: usize,
    null_error_message: &str,
) -> windows::core::Result<&'a [T]> {
    if ptr.is_null() {
        if len != 0 {
            return Err(Error::new(E_INVALIDARG, null_error_message));
        }
        Ok(&[])
    } else {
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }
}

/// Maps UTF-16 offsets to UTF-8 byte offsets in any order, since right-to-left
/// glyph runs visit their clusters in descending text order.
#[derive(Default)]
struct StringIndexConverter {
    /// Empty for ASCII text, where UTF-16 and UTF-8 offsets are equal.
    utf16_to_utf8: Vec<usize>,
    len: usize,
}

impl StringIndexConverter {
    fn reset(&mut self, text: &str) {
        self.len = text.len();
        self.utf16_to_utf8.clear();
        if text.is_ascii() {
            return;
        }
        self.utf16_to_utf8.push(0);
        for (utf8_ix, c) in text.char_indices() {
            self.utf16_to_utf8
                .extend(std::iter::repeat_n(utf8_ix + c.len_utf8(), c.len_utf16()));
        }
    }

    fn utf8_ix_for_utf16_ix(&self, utf16_ix: usize) -> usize {
        if self.utf16_to_utf8.is_empty() {
            return utf16_ix.min(self.len);
        }
        self.utf16_to_utf8
            .get(utf16_ix)
            .copied()
            .unwrap_or(self.len)
    }
}

/// Returns the UTF-16 offset, relative to the run, of the cluster each glyph
/// belongs to. Unlike walking the cluster map forwards, this also handles
/// right-to-left runs, where cluster glyph indices descend.
fn glyph_utf16_start_indices<'a>(
    cluster_map: &[u16],
    glyph_count: usize,
    glyph_utf16_starts: &'a mut Vec<usize>,
) -> &'a [usize] {
    glyph_utf16_starts.clear();
    glyph_utf16_starts.resize(glyph_count, usize::MAX);
    for (utf16_ix, &glyph_ix) in cluster_map.iter().enumerate() {
        if let Some(start) = glyph_utf16_starts.get_mut(glyph_ix as usize) {
            *start = (*start).min(utf16_ix);
        }
    }

    // Glyphs that don't start a cluster belong to the preceding glyph's cluster.
    let mut previous = 0;
    for start in glyph_utf16_starts.iter_mut() {
        if *start == usize::MAX {
            *start = previous;
        } else {
            previous = *start;
        }
    }
    glyph_utf16_starts
}

/// GPUI takes the edge of a cluster from its first glyph, but a font can draw the first part of an
/// emoji away from the edge. Such a cluster gets a `space` glyph at its edge, which draws nothing.
///
/// `glyphs` are in visual order, and `starts` and `advances` in the order of the glyph run.
fn add_emoji_edges(
    glyphs: &mut Vec<ShapedGlyph>,
    starts: &[usize],
    advances: &[f32],
    origin: f32,
    is_rtl: bool,
    space: GlyphId,
) {
    let mut indices: Vec<usize> = glyphs.iter().map(|glyph| glyph.index).collect();
    indices.sort_unstable();
    indices.dedup();

    let mut pen = origin;
    let mut advances = advances.iter();
    let clusters = starts.chunk_by(|a, b| a == b);
    let mut edges: Vec<(usize, Option<f32>)> = indices
        .into_iter()
        .zip(clusters)
        .map(|(index, cluster)| {
            let width: f32 = advances.by_ref().take(cluster.len()).sum();
            let start = pen;
            pen += if is_rtl { -width } else { width };
            (index, Some(start.min(pen)))
        })
        .collect();

    let mut with_edges = Vec::with_capacity(glyphs.len());
    for glyph in glyphs.drain(..) {
        if let Ok(at) = edges.binary_search_by_key(&glyph.index, |&(index, _)| index)
            // Only the first glyph of a cluster takes the edge.
            && let Some(edge) = edges[at].1.take()
            && glyph.is_emoji
            && (glyph.position.x - px(edge)).abs() > px(0.01)
        {
            with_edges.push(ShapedGlyph {
                id: space,
                position: point(px(edge), px(0.0)),
                index: glyph.index,
                is_emoji: false,
            });
        }
        with_edges.push(glyph);
    }
    *glyphs = with_edges;
}

fn font_style_to_dwrite(style: FontStyle) -> DWRITE_FONT_STYLE {
    match style {
        FontStyle::Normal => DWRITE_FONT_STYLE_NORMAL,
        FontStyle::Italic => DWRITE_FONT_STYLE_ITALIC,
        FontStyle::Oblique => DWRITE_FONT_STYLE_OBLIQUE,
    }
}

fn font_weight_to_dwrite(weight: FontWeight) -> DWRITE_FONT_WEIGHT {
    DWRITE_FONT_WEIGHT(weight.0 as i32)
}

fn get_font_names_from_collection(
    collection: &IDWriteFontCollection1,
    locale: &HSTRING,
) -> Vec<String> {
    unsafe {
        let mut result = Vec::new();
        let family_count = collection.GetFontFamilyCount();
        for index in 0..family_count {
            let Some(font_family) = collection.GetFontFamily(index).log_err() else {
                continue;
            };
            let Some(localized_family_name) = font_family.GetFamilyNames().log_err() else {
                continue;
            };
            let Some(family_name) = get_name(localized_family_name, locale).log_err() else {
                continue;
            };
            result.push(family_name);
        }

        result
    }
}

/// Sorts `ranges` and merges the ones that overlap or touch.
fn merge_unicode_ranges(ranges: &mut Vec<DWRITE_UNICODE_RANGE>) {
    ranges.sort_unstable_by_key(|range| range.first);
    let mut merged: Vec<DWRITE_UNICODE_RANGE> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        match merged.last_mut() {
            Some(last) if range.first <= last.last.saturating_add(1) => {
                last.last = last.last.max(range.last);
            }
            _ => merged.push(range),
        }
    }
    *ranges = merged;
}

/// Returns the weight-stretch-style family name of the fonts in `fontset` whose
/// typographic family name is `typographic_family`.
///
/// `IDWriteFontSet::GetMatchingFonts` and text formats only match the
/// weight-stretch-style family name. A font with axes other than weight,
/// stretch and style, such as a variable font with a `MONO` axis, puts those
/// axes' instance names in that name ("Google Sans Code Monospace"), so its
/// typographic family name ("Google Sans Code") alone matches nothing.
fn wws_family_for_typographic_family(
    fontset: &IDWriteFontSet,
    typographic_family: &HSTRING,
) -> Option<HSTRING> {
    let property = DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FAMILY_NAME;
    wws_family(&fonts_with_property(fontset, property, typographic_family)?)
}

/// Returns the fonts in `fontset` whose Win32 family name is `name`, and their
/// weight-stretch-style family name.
///
/// GDI and most font pickers give a family at most a regular, a bold and their italic faces, so
/// they name the others separately: the condensed "Arial" is "Arial Narrow".
fn win32_family(fontset: &IDWriteFontSet, name: &HSTRING) -> Option<(IDWriteFontSet, HSTRING)> {
    let fonts = fonts_with_property(fontset, DWRITE_FONT_PROPERTY_ID_WIN32_FAMILY_NAME, name)?;
    let family = wws_family(&fonts)?;
    Some((fonts, family))
}

fn fonts_with_property(
    fontset: &IDWriteFontSet,
    id: DWRITE_FONT_PROPERTY_ID,
    value: &HSTRING,
) -> Option<IDWriteFontSet> {
    let property = DWRITE_FONT_PROPERTY {
        propertyId: id,
        propertyValue: PCWSTR(value.as_ptr()),
        localeName: PCWSTR::null(),
    };
    // SAFETY: `property` borrows `value`, which outlives the call.
    unsafe { fontset.GetMatchingFonts2(&[property]).log_err() }
}

/// The weight-stretch-style family name of the first font in `fonts`.
fn wws_family(fonts: &IDWriteFontSet) -> Option<HSTRING> {
    // SAFETY: `fonts` is a valid font set returned by DirectWrite.
    let families = unsafe {
        fonts
            .GetPropertyValues(DWRITE_FONT_PROPERTY_ID_WEIGHT_STRETCH_STYLE_FAMILY_NAME)
            .log_err()?
    };
    // SAFETY: `families` is a valid string list, and `name` has room for the
    // string and its null terminator.
    unsafe {
        if families.GetCount() == 0 {
            return None;
        }
        let len = families.GetStringLength(0).log_err()?;
        let mut name = vec![0u16; len as usize + 1];
        families.GetString(0, &mut name).log_err()?;
        Some(HSTRING::from_wide(&name[..len as usize]))
    }
}

/// The typographic family names of a collection's fonts, in the locale's
/// language where a font has it.
fn get_typographic_names_from_collection(
    collection: &IDWriteFontCollection1,
    locale: &HSTRING,
) -> impl Iterator<Item = String> {
    // SAFETY: `collection` is a valid font collection, and `locale` outlives
    // the call.
    let names = unsafe {
        maybe!({
            collection
                .GetFontSet()
                .log_err()?
                .GetPropertyValues2(DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FAMILY_NAME, locale)
                .log_err()
        })
    };
    names.into_iter().flat_map(|names| {
        // SAFETY: `names` is a valid string list.
        let count = unsafe { names.GetCount() };
        (0..count).filter_map(move |index| {
            // SAFETY: `index` is below the list's count, and `name` has room
            // for the string and its null terminator.
            unsafe {
                let length = names.GetStringLength(index).log_err()? as usize;
                let mut name = vec![0u16; length + 1];
                names.GetString(index, &mut name).log_err()?;
                Some(String::from_utf16_lossy(&name[..length]))
            }
        })
    })
}

/// A DirectWrite file reference is unique only within its loader.
#[derive(PartialEq, Eq)]
struct FontFileKey {
    loader: IDWriteFontFileLoader,
    reference: Vec<u8>,
}

impl Hash for FontFileKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // COM identity is checked by equality, not by interface pointer address.
        let Self {
            loader: _,
            reference,
        } = self;
        reference.hash(state);
    }
}

impl FontFileKey {
    fn for_face(face: &IDWriteFontFace3) -> Option<Self> {
        let mut count = 0;
        // SAFETY: The out pointers are writable and the reference key is
        // copied while the file that owns the returned bytes is still live.
        unsafe {
            face.GetFiles(&mut count, None).ok()?;
            if count != 1 {
                return None;
            }
            let mut file = None;
            face.GetFiles(&mut count, Some(&mut file)).ok()?;
            let file = file?;
            let mut key = ptr::null_mut();
            let mut size = 0;
            file.GetReferenceKey(&mut key, &mut size).ok()?;
            if key.is_null() || size as usize > isize::MAX as usize {
                return None;
            }
            Some(Self {
                loader: file.GetLoader().ok()?,
                reference: slice::from_raw_parts(key.cast::<u8>(), size as usize).to_vec(),
            })
        }
    }

    fn read(&self) -> Option<Vec<u8>> {
        // SAFETY: The key was copied from this loader's file with a u32 length.
        let stream = unsafe {
            self.loader
                .CreateStreamFromKey(self.reference.as_ptr().cast(), self.reference.len() as u32)
        }
        .ok()?;
        // SAFETY: `stream` is a live font file stream.
        let size = unsafe { stream.GetFileSize().ok()? };
        if size == 0 || size > isize::MAX as u64 {
            return None;
        }
        let mut data = ptr::null_mut();
        let mut context = ptr::null_mut();
        // SAFETY: The requested fragment is within the file size and both out
        // pointers are writable.
        unsafe { stream.ReadFileFragment(&mut data, 0, size, &mut context) }.ok()?;
        // SAFETY: This context belongs to a successful read on this stream.
        let _fragment = defer(|| unsafe { stream.ReleaseFileFragment(context) });
        if data.is_null() {
            return None;
        }
        // SAFETY: DirectWrite owns this `size`-byte fragment until `_fragment` is
        // dropped. Copy it so returned data does not borrow DirectWrite memory.
        Some(unsafe { slice::from_raw_parts(data.cast::<u8>(), size as usize) }.to_vec())
    }
}

#[implement(IDWriteTextAnalysisSource)]
struct FallbackAnalysisSource {
    text: SmallVec<[u16; 2]>,
    locale: HSTRING,
}

impl FallbackAnalysisSource {
    fn len(&self) -> u32 {
        self.text.len() as u32
    }
}

#[allow(non_snake_case)]
impl IDWriteTextAnalysisSource_Impl for FallbackAnalysisSource_Impl {
    fn GetTextAtPosition(
        &self,
        position: u32,
        text: *mut *mut u16,
        length: *mut u32,
    ) -> windows::core::Result<()> {
        let len = self.len().saturating_sub(position);
        let start = if len == 0 {
            ptr::null_mut()
        } else {
            self.text[position as usize..].as_ptr().cast_mut()
        };
        write_analysis_text(text, length, start, len)
    }

    fn GetTextBeforePosition(
        &self,
        position: u32,
        text: *mut *mut u16,
        length: *mut u32,
    ) -> windows::core::Result<()> {
        let (start, len) = if position == 0 || position > self.len() {
            (ptr::null_mut(), 0)
        } else {
            (self.text.as_ptr().cast_mut(), position)
        };
        write_analysis_text(text, length, start, len)
    }

    fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
        DWRITE_READING_DIRECTION_LEFT_TO_RIGHT
    }

    fn GetLocaleName(
        &self,
        position: u32,
        length: *mut u32,
        locale: *mut *mut u16,
    ) -> windows::core::Result<()> {
        write_analysis_text(
            locale,
            length,
            self.locale.as_ptr().cast_mut(),
            self.len().saturating_sub(position),
        )
    }

    fn GetNumberSubstitution(
        &self,
        position: u32,
        length: *mut u32,
        substitution: OutRef<IDWriteNumberSubstitution>,
    ) -> windows::core::Result<()> {
        if length.is_null() {
            return Err(Error::from_hresult(E_POINTER));
        }
        // SAFETY: DirectWrite supplies writable storage for this out parameter.
        unsafe { length.write(self.len().saturating_sub(position)) };
        substitution.write(None)
    }
}

fn write_analysis_text(
    text: *mut *mut u16,
    length: *mut u32,
    start: *mut u16,
    len: u32,
) -> windows::core::Result<()> {
    if text.is_null() || length.is_null() {
        return Err(Error::from_hresult(E_POINTER));
    }
    // SAFETY: DirectWrite supplies writable storage for these out parameters.
    unsafe {
        text.write(start);
        length.write(len);
    }
    Ok(())
}

/// Features that apply unless a font's features turn them off.
///
/// A layout given an `IDWriteTypography` applies only the features it lists, besides the ones
/// DirectWrite always applies, so these are listed explicitly. They match the features CoreText
/// and HarfBuzz apply to every script; DirectWrite applies `curs`, `abvm` and `blwm` only to some
/// scripts on its own. See [`simple_text`] for when a layout needs no typography.
const DEFAULT_FEATURES: [FontFeatureTag; 7] = [
    FontFeatureTag::expect_valid(*b"liga"),
    FontFeatureTag::expect_valid(*b"clig"),
    FontFeatureTag::CALT,
    FontFeatureTag::expect_valid(*b"kern"),
    FontFeatureTag::expect_valid(*b"curs"),
    FontFeatureTag::expect_valid(*b"abvm"),
    FontFeatureTag::expect_valid(*b"blwm"),
];

// https://learn.microsoft.com/en-us/windows/win32/api/dwrite/ne-dwrite-dwrite_font_feature_tag
fn apply_font_features(
    direct_write_features: &IDWriteTypography,
    features: &FontFeatures,
) -> Result<()> {
    let tag_values = features.tag_value_list();
    let defaults = DEFAULT_FEATURES
        .into_iter()
        .filter(|default| !tag_values.iter().any(|(tag, _)| tag == default))
        .map(|default| (default, 1));
    for (tag, value) in tag_values.iter().copied().chain(defaults) {
        let feature = DWRITE_FONT_FEATURE {
            nameTag: DWRITE_FONT_FEATURE_TAG(u32::from_le_bytes(tag.to_bytes())),
            parameter: value,
        };
        // SAFETY: `feature` is a plain value DirectWrite copies.
        unsafe { direct_write_features.AddFontFeature(feature)? };
    }
    Ok(())
}

#[inline]
fn get_name(string: IDWriteLocalizedStrings, locale: &HSTRING) -> Result<String> {
    let mut locale_name_index = 0u32;
    let mut exists = BOOL(0);
    unsafe { string.FindLocaleName(locale, &mut locale_name_index, &mut exists as _)? };
    if !exists.as_bool() {
        unsafe {
            string.FindLocaleName(
                DEFAULT_LOCALE_NAME,
                &mut locale_name_index as _,
                &mut exists as _,
            )?
        };
        if !exists.as_bool() {
            // Some fonts are named only in the language they were made for, such as a Chinese
            // font with just a Traditional Chinese name. Take the first name they have.
            // SAFETY: `string` is a valid `IDWriteLocalizedStrings` owned by this function.
            let count = unsafe { string.GetCount() };
            anyhow::ensure!(count > 0, "No localised string for {locale}");
            locale_name_index = 0;
        }
    }

    let name_length = unsafe { string.GetStringLength(locale_name_index) }? as usize;
    let mut name_vec = vec![0u16; name_length + 1];
    unsafe {
        string.GetString(locale_name_index, &mut name_vec)?;
    }

    Ok(String::from_utf16_lossy(&name_vec[..name_length]))
}

fn get_system_subpixel_rendering() -> bool {
    let mut value = c_uint::default();
    let result = unsafe {
        SystemParametersInfoW(
            SPI_GETFONTSMOOTHINGTYPE,
            0,
            Some((&mut value) as *mut c_uint as *mut c_void),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS::default(),
        )
    };
    if result.log_err().is_some() {
        value == FE_FONTSMOOTHINGCLEARTYPE
    } else {
        true
    }
}

fn get_system_ui_font_name() -> SharedString {
    unsafe {
        let mut info: LOGFONTW = std::mem::zeroed();
        let font_family = if SystemParametersInfoW(
            SPI_GETICONTITLELOGFONT,
            std::mem::size_of::<LOGFONTW>() as u32,
            Some(&mut info as *mut _ as _),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
        .log_err()
        .is_none()
        {
            // https://learn.microsoft.com/en-us/windows/win32/uxguide/vis-fonts
            // Segoe UI is the Windows font intended for user interface text strings.
            "Segoe UI".into()
        } else {
            let font_name = String::from_utf16_lossy(&info.lfFaceName);
            font_name.trim_matches(char::from(0)).to_owned().into()
        };
        log::info!("Use {} as UI font.", font_family);
        font_family
    }
}

/// The glyphs DirectWrite draws in color: `COLR` version 0 layers, `COLR` version 1 paint graphs
/// (when supported by Direct2D on this Windows version), OpenType `SVG ` color glyphs (when
/// `ID2D1DeviceContext4` is available), and color bitmaps (`CBDT` and `sbix`: `PNG`, `JPEG`,
/// `TIFF`, and `PREMULTIPLIED_B8G8R8A8`).
fn color_glyph_support() -> ColorGlyphSupport {
    ColorGlyphSupport {
        colr: if colr_v1::renderer().is_some() {
            ColrSupport::LayersAndPaintGraphs
        } else {
            ColrSupport::Layers
        },
        bitmaps: ColorBitmapSupport::Drawn,
        svg: if svg_glyph::renderer().is_some() {
            ColorSvgSupport::Drawn
        } else {
            ColorSvgSupport::NotDrawn
        },
    }
}

fn font_face_info(font_face: &IDWriteFontFace3) -> FontFaceInfo {
    FontFaceInfo::from_tables(|tag| FontTable::new(font_face, tag), color_glyph_support())
}

/// A table of a font face, borrowed from DirectWrite.
///
/// DirectWrite maps system fonts into memory, so only the parts of a table that are read get
/// loaded. The `COLR` table of Segoe UI Emoji takes 7 MB, and its version 0 glyph records 20 KB.
struct FontTable<'a> {
    font_face: &'a IDWriteFontFace3,
    data: *const u8,
    len: usize,
    context: *mut c_void,
}

impl<'a> FontTable<'a> {
    /// Returns the table with the given tag, if the face has it.
    fn new(font_face: &'a IDWriteFontFace3, tag: [u8; 4]) -> Option<Self> {
        let mut data = ptr::null_mut();
        let mut size = 0;
        let mut context = ptr::null_mut();
        let mut exists = BOOL(0);
        // SAFETY: the out pointers are valid for the duration of the call.
        unsafe {
            font_face.TryGetFontTable(
                u32::from_le_bytes(tag),
                &mut data,
                &mut size,
                &mut context,
                &mut exists,
            )
        }
        .log_err()?;
        exists.as_bool().then(|| Self {
            font_face,
            data: data.cast(),
            len: size as usize,
            context,
        })
    }
}

impl Deref for FontTable<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        if self.data.is_null() {
            return &[];
        }
        // SAFETY: DirectWrite keeps the `len` bytes at `data` alive and unchanged until the table
        // context is released, which happens on drop.
        unsafe { slice::from_raw_parts(self.data, self.len) }
    }
}

impl Drop for FontTable<'_> {
    fn drop(&mut self) {
        // SAFETY: `context` came from `TryGetFontTable` on this face and is released only here.
        unsafe { self.font_face.ReleaseFontTable(self.context) };
    }
}

const DEFAULT_LOCALE_NAME: PCWSTR = windows::core::w!("en-US");

fn glyphless_layout(text: &str, font_size: Pixels) -> LineLayout {
    LineLayout {
        font_size,
        len: text.len(),
        ..Default::default()
    }
}

fn font_bounding_box(metrics: &DWRITE_FONT_METRICS1) -> Bounds<f32> {
    Bounds::from_corners(
        Point::new(
            f32::from(metrics.glyphBoxLeft),
            f32::from(metrics.glyphBoxBottom),
        ),
        Point::new(
            f32::from(metrics.glyphBoxRight),
            f32::from(metrics.glyphBoxTop),
        ),
    )
}

fn is_line_separator(character: char) -> bool {
    matches!(
        character,
        '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

#[cfg(test)]
mod batch_tests;
#[cfg(test)]
mod color_bitmap_tests;
#[cfg(test)]
mod colr_v1_tests;
#[cfg(test)]
mod emoji_line_tests;
#[cfg(test)]
mod font_bounds_tests;
#[cfg(test)]
mod parallel_tests;
#[cfg(test)]
mod svg_glyph_tests;

#[cfg(test)]
mod tests {
    use super::{
        DirectWriteTextSystem, FontTable, get_font_names_from_collection,
        get_typographic_names_from_collection,
    };
    use std::{borrow::Cow, collections::BTreeSet, sync::Arc};
    use unicode_segmentation::UnicodeSegmentation as _;

    use crate::direct_write::{StringIndexConverter, glyph_utf16_start_indices};
    use anyhow::{Context, Result};
    use gpui::{
        Font, FontFallbacks, FontRun, FontStyle, FontWeight, GlyphId, PlatformTextSystem,
        RenderGlyphParams, px,
    };
    use itertools::Itertools as _;
    use windows::{
        Win32::Graphics::DirectWrite::{
            DWRITE_FONT_STRETCH_NORMAL, DWRITE_TEXT_METRICS, DWRITE_UNICODE_RANGE,
        },
        core::{IUnknown, Interface},
    };

    #[test]
    fn unshaped_lines_preserve_cursor_boundaries() -> Result<()> {
        let system = Arc::new(DirectWriteTextSystem::new()?);
        let window = gpui::WindowTextSystem::new(Arc::new(gpui::TextSystem::new(system)));
        let text = "éabc";
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("Segoe UI"),
            ..Default::default()
        }];
        // A zero font size makes DirectWrite reject the text format.
        for (size, runs) in [(px(0.), &runs[..]), (px(14.), &[][..])] {
            let line = window.shape_line(text.into(), size, runs, None);
            assert!(line.runs.is_empty());
            let mut cursor = line.cursor();
            assert_eq!(cursor.take_until(2).text.as_ref(), "é");
            assert_eq!(cursor.take_until(text.len()).text.as_ref(), "abc");
            assert_eq!(line.x_for_index(2), px(0.));
            assert_eq!(line.closest_index_for_x(px(1.)), text.len());
        }
        Ok(())
    }

    #[test]
    fn fallback_glyphs_belong_to_the_face_that_directwrite_served() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        // The bold file of this family has no Cyrillic, so DirectWrite emboldens the regular file.
        // That face has the same attributes as the bold file but other glyph ids.
        let font_id = system.font_id(&Font {
            family: "Microsoft JhengHei".into(),
            weight: FontWeight::BOLD,
            ..Default::default()
        })?;
        let text = "Привет";
        let layout = system.layout_line(
            text,
            px(16.),
            &[FontRun {
                len: text.len(),
                font_id,
            }],
        );
        let mut compared = 0;
        for run in &layout.runs {
            for glyph in &run.glyphs {
                let character = text[glyph.index..].chars().next().context("glyph index")?;
                assert_eq!(
                    system.glyph_for_char(run.font_id, character),
                    Some(glyph.id),
                    "{character}"
                );
                compared += 1;
            }
        }
        assert_eq!(compared, text.chars().count());

        let state = system.state.read();
        for (&key, font_id) in &state.font_info_cache {
            let face = state.fonts[font_id.0].font_face.cast::<IUnknown>()?;
            assert_eq!(face.as_raw().addr(), key);
        }
        Ok(())
    }

    #[test]
    fn italic_fallback_glyphs_belong_to_the_font_of_their_run() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        system.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/lilex/Lilex-Regular.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/lilex/Lilex-Italic.ttf"
            )),
        ])?;
        let font_id = system.font_id(&Font {
            family: "Consolas".into(),
            style: gpui::FontStyle::Italic,
            fallbacks: Some(FontFallbacks::from_fonts(vec!["Lilex".into()])),
            ..Default::default()
        })?;
        // Powerline symbols, which Consolas doesn't have. Lilex's regular and italic files have
        // them at different glyph ids.
        let text = "\u{e0b0}\u{e0b2}";
        let layout = system.layout_line(
            text,
            px(16.),
            &[FontRun {
                len: text.len(),
                font_id,
            }],
        );
        let mut compared = 0;
        for run in &layout.runs {
            assert_ne!(run.font_id, font_id);
            for glyph in &run.glyphs {
                let character = text[glyph.index..].chars().next().context("no character")?;
                assert_eq!(
                    system.glyph_for_char(run.font_id, character),
                    Some(glyph.id),
                    "the run's font has another glyph for {character:?}"
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 2);
        Ok(())
    }

    #[test]
    fn font_data_owns_custom_font_stream_bytes() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");
        system.add_fonts(vec![Cow::Owned(font.to_vec())])?;
        let id = system.font_id(&gpui::font("Lilex"))?;
        let data = system.font_data(id).context("missing custom font data")?;
        let cached = system.font_data(id).context("missing cached font data")?;
        assert!(Arc::ptr_eq(&data.data, &cached.data));
        drop(system);

        assert_eq!(data.index, 0);
        assert!(data.data.as_ref().as_ref() == font);
        Ok(())
    }

    #[test]
    fn font_data_preserves_collection_face_index() -> Result<()> {
        let collection = test_font_collection([
            include_bytes!("../../gpui/test_fonts/GpuiTestFeatures.ttf"),
            include_bytes!("../../gpui/test_fonts/GpuiTestWithoutM.ttf"),
        ]);
        let system = DirectWriteTextSystem::new()?;
        system.add_fonts(vec![Cow::Owned(collection.clone())])?;
        let load = |family| {
            let id = system.font_id(&gpui::font(family))?;
            system
                .font_data(id)
                .with_context(|| format!("missing {family} data"))
        };
        let first = load("GpuiTestFeatures")?;
        let second = load("GpuiTestWithoutM")?;
        assert_eq!((first.index, second.index), (0, 1));
        assert!(first.data.as_ref().as_ref() == collection);
        assert!(Arc::ptr_eq(&first.data, &second.data));
        Ok(())
    }

    fn test_font_collection(fonts: [&[u8]; 2]) -> Vec<u8> {
        let mut collection = b"ttcf".to_vec();
        collection.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        collection.extend_from_slice(&(fonts.len() as u32).to_be_bytes());
        let directory_start = collection.len();
        collection.resize(directory_start + 4 * fonts.len(), 0);
        for (index, font) in fonts.into_iter().enumerate() {
            collection.resize(collection.len().next_multiple_of(4), 0);
            let start = collection.len();
            let offset = u32::try_from(start).unwrap();
            let entry = directory_start + 4 * index;
            collection[entry..entry + 4].copy_from_slice(&offset.to_be_bytes());
            collection.extend_from_slice(font);
            // TTC table offsets are relative to the collection, not the face.
            let table_count = usize::from(u16::from_be_bytes(font[4..6].try_into().unwrap()));
            let tables = &mut collection[start + 12..start + 12 + table_count * 16];
            for record in tables.chunks_exact_mut(16) {
                let table_offset = u32::from_be_bytes(record[8..12].try_into().unwrap());
                record[8..12].copy_from_slice(&(offset + table_offset).to_be_bytes());
            }
        }
        collection
    }

    #[test]
    fn fallback_font_uses_configured_font_and_respects_exclusions() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");
        system.add_fonts(vec![Cow::Borrowed(font)])?;
        let base = system.font_id(&Font {
            family: "Consolas".into(),
            fallbacks: Some(FontFallbacks::from_fonts(vec!["Lilex".into()])),
            ..Default::default()
        })?;
        let character = '\u{e0b0}';
        assert_eq!(system.glyph_for_char(base, character), None);
        let fallback = system
            .fallback_font(base, character, &[])
            .context("missing configured fallback")?;
        let data = system
            .font_data(fallback)
            .context("missing fallback data")?;
        assert!(data.data.as_ref().as_ref() == font);
        assert_eq!(system.fallback_font(base, character, &[]), Some(fallback));
        assert_ne!(
            system.fallback_font(base, character, &[fallback]),
            Some(fallback)
        );
        Ok(())
    }

    #[test]
    fn rasterization_consumes_only_the_matching_glyph_analysis() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font = system.font_id(&gpui::font("Segoe UI"))?;
        let emoji = system.font_id(&gpui::font("Segoe UI Emoji"))?;
        let params = |font_id, ch, is_emoji, subpixel_rendering| RenderGlyphParams {
            font_id,
            glyph_id: system.glyph_for_char(font_id, ch).unwrap(),
            font_size: px(17.),
            scale_factor: 1.5,
            subpixel_variant: gpui::point(1, 0),
            is_emoji,
            subpixel_rendering,
            dilation: 0,
        };
        let other = params(font, 'A', false, false);
        let other_bounds = system.glyph_raster_bounds(&other)?;
        for glyph in [
            params(font, 'W', false, false),
            params(font, 'W', false, true),
            params(emoji, '\u{1f600}', true, false),
        ] {
            let bounds = system.glyph_raster_bounds(&glyph)?;
            assert!(!bounds.is_empty());
            let pending = || {
                system
                    .state
                    .read()
                    .measured
                    .lock()
                    .as_ref()
                    .is_some_and(|m| m.params == glyph)
            };
            assert!(pending());
            let _ = system.rasterize_glyph(&other, other_bounds)?;
            assert!(pending());
            let matched = system.rasterize_glyph(&glyph, bounds)?;
            assert!(!pending());
            assert!(matched.1.iter().any(|byte| *byte != 0));
            assert_eq!(matched, system.rasterize_glyph(&glyph, bounds)?);
            system.glyph_raster_bounds(&glyph)?;
            system.glyph_raster_bounds(&other)?;
            assert!(!pending());
            assert_eq!(matched, system.rasterize_glyph(&glyph, bounds)?);
        }
        let font = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");
        system.add_fonts(vec![Cow::Borrowed(font)])?;
        assert!(system.state.read().measured.lock().is_none());
        Ok(())
    }

    #[test]
    fn raster_bounds_skip_empty_oversized_and_uncolored_emoji_runs() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&gpui::font("Segoe UI"))?;
        let mut glyph = RenderGlyphParams {
            font_id,
            glyph_id: system.glyph_for_char(font_id, 'W').unwrap(),
            font_size: px(17.),
            scale_factor: 1.,
            subpixel_variant: Default::default(),
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let empty = || system.state.read().measured.lock().is_none();
        let bounds = system.glyph_raster_bounds(&glyph)?;
        let mut wider = bounds;
        wider.size.width.0 += 1;
        system.rasterize_glyph(&glyph, wider)?;
        assert!(!empty());
        let (_, mask) = system.rasterize_glyph(&glyph, bounds)?;
        assert!(empty());

        glyph.is_emoji = true;
        assert_eq!(system.glyph_raster_bounds(&glyph)?, bounds);
        assert!(empty());
        let (_, pixels) = system.rasterize_glyph(&glyph, bounds)?;
        assert_eq!(
            pixels,
            mask.into_iter()
                .flat_map(|alpha| [0, 0, 0, alpha])
                .collect::<Vec<_>>()
        );

        glyph.is_emoji = false;
        glyph.font_size = px(512.);
        let large = system.glyph_raster_bounds(&glyph)?;
        assert!(large.size.width.0 * large.size.height.0 > 256 * 256);
        assert!(empty());

        glyph.font_size = px(17.);
        system.glyph_raster_bounds(&glyph)?;
        assert!(!empty());
        glyph.glyph_id = system.glyph_for_char(font_id, ' ').unwrap();
        assert!(system.glyph_raster_bounds(&glyph)?.is_empty());
        assert!(empty());
        Ok(())
    }

    #[test]
    fn glyph_for_char_reports_a_missing_character() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&gpui::font("Consolas"))?;
        assert_eq!(system.glyph_for_char(font_id, '\u{e0b0}'), None);
        Ok(())
    }

    #[test]
    fn fallback_font_maps_supplementary_character() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let base = system.font_id(&gpui::font("Consolas"))?;
        let character = '\u{1f600}';
        let fallback = system
            .fallback_font(base, character, &[])
            .context("missing system emoji fallback")?;
        assert_ne!(fallback, base);
        assert!(
            system
                .glyph_for_char(fallback, character)
                .is_some_and(|glyph| glyph != GlyphId(0))
        );
        assert_eq!(system.fallback_font(base, character, &[fallback]), None);
        Ok(())
    }

    #[test]
    fn mixed_runs_restore_the_initial_face_and_features() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        fonts.add_fonts(vec![
            Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestFeatures.ttf")),
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/lilex/Lilex-Regular.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/lilex/Lilex-Italic.ttf"
            )),
        ])?;
        let regular = fonts.font_id(&gpui::font("Lilex"))?;
        let italic = fonts.font_id(&gpui::font("Lilex").italic())?;
        let bold = fonts.font_id(&Font {
            weight: FontWeight::BOLD,
            ..gpui::font("Arial")
        })?;
        let features = fonts.font_id(&Font {
            features: gpui::FontFeatures::new([("ss01".parse()?, 1)]),
            ..gpui::font("GpuiTestFeatures")
        })?;
        let plain = fonts.font_id(&gpui::font("GpuiTestFeatures"))?;
        let single = |font_id| {
            let line = fonts.layout_line("k", px(16.), &[FontRun { font_id, len: 1 }]);
            (line.runs[0].font_id, line.runs[0].glyphs[0].id)
        };
        assert_ne!(single(regular).0, single(italic).0);
        assert_ne!(single(features).1, single(plain).1);
        for first in [italic, bold, features] {
            let ids = [first, regular, bold, italic, features, plain, first];
            let runs = ids.map(|font_id| FontRun { font_id, len: 1 });
            let line = fonts.layout_line("kkkkkkk", px(16.), &runs);
            let actual = line
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph.id)))
                .collect::<Vec<_>>();
            assert_eq!(actual, ids.map(single));
        }
        Ok(())
    }

    #[test]
    fn styled_runs_keep_their_font_features_after_a_surrogate_pair() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        fonts.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../gpui/test_fonts/GpuiTestFeatures.ttf"
        ))])?;
        let font = gpui::font("GpuiTestFeatures");
        let plain = fonts.font_id(&font)?;
        let styled = fonts.font_id(&Font {
            features: gpui::FontFeatures::new([("ss01".parse()?, 1)]),
            ..font
        })?;
        let text = "k😀kkk";
        let glyphs = |font_id: gpui::FontId, lengths: &[usize]| {
            let runs = lengths
                .iter()
                .map(|&len| FontRun { font_id, len })
                .collect::<Vec<_>>();
            let line = fonts.layout_line(text, px(16.), &runs);
            line.runs
                .iter()
                .flat_map(|run| {
                    run.glyphs
                        .iter()
                        .map(|glyph| (glyph.index, glyph.id, run.font_id))
                })
                .collect::<Vec<_>>()
        };
        let expected = glyphs(styled, &[text.len()]);
        assert_ne!(expected[0].1, glyphs(plain, &[text.len()])[0].1);
        assert_eq!(glyphs(styled, &[1, "😀".len(), 1, 1, 1]), expected);
        Ok(())
    }

    #[test]
    fn tab_interval_cache_does_not_grow_with_fractional_sizes() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let font_id = fonts.font_id(&Font {
            family: "Consolas".into(),
            ..Default::default()
        })?;
        let runs = [FontRun { font_id, len: 3 }];
        for step in 0..128 {
            let font_size = px(12.0 + step as f32 / 64.0);
            let layout = fonts.layout_line("abc", font_size, &runs);
            assert!(layout.width > px(0.0));
        }
        let state = fonts.state.read();
        assert_eq!(state.fonts.len(), 1);
        assert!(state.fonts[font_id.0].tab_interval_em.get().is_some());
        Ok(())
    }

    #[test]
    fn tab_intervals_scale_with_the_initial_font_across_segments() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let font = |family: &'static str| {
            fonts.font_id(&Font {
                family: family.into(),
                ..Default::default()
            })
        };
        let mono = font("Consolas")?;
        let proportional = font("Segoe UI")?;
        for (font_id, other) in [(mono, proportional), (proportional, mono)] {
            let space = fonts.glyph_for_char(font_id, ' ').context("space glyph")?;
            let advance = fonts.advance(font_id, space)?.width;
            let interval = 4.0 * advance / fonts.font_metrics(font_id).units_per_em as f32;
            for font_size in [px(12.0), px(24.0), px(13.375), px(12.0)] {
                for text in ["abc", "def", "\t", "a\tb"] {
                    let layout = fonts.layout_line(
                        text,
                        font_size,
                        &[FontRun {
                            font_id,
                            len: text.len(),
                        }],
                    );
                    assert_eq!(
                        fonts.state.read().fonts[font_id.0]
                            .tab_interval_em
                            .get()
                            .copied(),
                        Some(interval)
                    );
                    if text == "\t" {
                        assert_eq!(layout.width, font_size * interval);
                    }
                }
                let text = "\t\u{2028}\t";
                let layout = fonts.layout_line(
                    text,
                    font_size,
                    &[
                        FontRun { font_id, len: 1 },
                        FontRun {
                            font_id: other,
                            len: text.len() - 1,
                        },
                    ],
                );
                assert_eq!(layout.width, font_size * interval * 2.0);
            }
        }
        Ok(())
    }

    /// Icon fonts often have no space, and their `.notdef` has no width either.
    #[test]
    fn a_font_without_a_space_width_does_not_hide_its_line() -> Result<()> {
        let mut icons = include_bytes!("../../gpui/test_fonts/GpuiTestWithoutM.ttf").to_vec();
        let record = icons.windows(4).position(|tag| tag == b"hmtx");
        let record = record.context("missing hmtx table")?;
        let table = u32::from_be_bytes(icons[record + 8..record + 12].try_into()?) as usize;
        // The font stores one advance for all of its glyphs.
        icons[table..table + 2].fill(0);

        let system = DirectWriteTextSystem::new()?;
        system.add_fonts(vec![Cow::Owned(icons)])?;
        let [icons, segoe] = ["GpuiTestWithoutM", "Segoe UI"].map(|family| {
            system.font_id(&Font {
                family: family.into(),
                ..Default::default()
            })
        });
        let (icons, segoe) = (icons?, segoe?);
        for text in ["x", "x Home", "x\tHome"] {
            let runs = [(icons, 1), (segoe, text.len() - 1)];
            let layout = system.layout_line(
                text,
                px(16.),
                &runs.map(|(font_id, len)| FontRun { font_id, len }),
            );
            let glyphs = layout.runs.iter().flat_map(|run| &run.glyphs);
            let indices: Vec<_> = glyphs.map(|glyph| glyph.index).collect();
            assert_eq!(indices, Vec::from_iter(0..text.len()), "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn test_merge_unicode_ranges() {
        let range = |first, last| DWRITE_UNICODE_RANGE { first, last };
        let mut ranges = vec![
            range(0x80, 0xff),
            range(0x20, 0x7e),
            range(0x7f, 0x7f),
            range(0x100, 0x120),
            range(0x200, 0x210),
            range(0x205, 0x208),
        ];
        super::merge_unicode_ranges(&mut ranges);
        let ranges: Vec<_> = ranges.iter().map(|r| (r.first, r.last)).collect();
        assert_eq!(ranges, [(0x20, 0x120), (0x200, 0x210)]);
    }

    #[test]
    fn families_are_found_by_typographic_name() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        // Typographic names no weight-stretch-style family has, such as
        // Windows 11's Segoe UI Variable, whose optical size axis splits it
        // into "Segoe UI Variable Text" and others.
        let typographic_only: Vec<String> = {
            let state = fonts.state.read();
            let locale = &fonts.components.locale;
            let wws_names = get_font_names_from_collection(&state.system_font_collection, locale);
            get_typographic_names_from_collection(&state.system_font_collection, locale)
                .filter(|name| !wws_names.contains(name))
                .collect()
        };
        let all_font_names = fonts.all_font_names();
        for family in typographic_only {
            assert!(all_font_names.contains(&family), "{family} is not listed");
            for weight in [FontWeight::NORMAL, FontWeight::BOLD] {
                fonts.font_id(&Font {
                    family: family.clone().into(),
                    weight,
                    ..Default::default()
                })?;
            }
        }
        Ok(())
    }

    /// Most Windows programs list the semibold IBM Plex Sans as the family "IBM Plex Sans SmBld",
    /// like "Segoe UI Semibold" or "Arial Narrow".
    #[test]
    fn families_are_found_by_the_names_other_programs_show() -> Result<()> {
        let regular = include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");
        let semibold =
            include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-SemiBold.ttf");
        let mut condensed = semibold.to_vec();
        let record = condensed.windows(4).position(|tag| tag == b"OS/2");
        let record = record.context("missing OS/2 table")?;
        let table = u32::from_be_bytes(condensed[record + 8..record + 12].try_into()?) as usize;
        // usWidthClass
        condensed[table + 6..table + 8].copy_from_slice(&3u16.to_be_bytes());

        for (width, semibold) in [("normal", semibold.to_vec()), ("condensed", condensed)] {
            let system = DirectWriteTextSystem::new()?;
            system.add_fonts(vec![Cow::Borrowed(regular), Cow::Owned(semibold)])?;
            let [regular, semibold] = ["IBM Plex Sans", "IBM Plex Sans SmBld"].map(|family| {
                system.font_id(&Font {
                    family: family.into(),
                    ..Default::default()
                })
            });
            let (regular, semibold) = (regular?, semibold?);
            assert_ne!(regular, semibold);
            for fonts in [[semibold, regular], [regular, semibold]] {
                let runs = fonts.map(|font_id| FontRun { font_id, len: 2 });
                let layout = system.layout_line("abcd", px(16.), &runs);
                let drawn: Vec<_> = layout.runs.iter().map(|run| run.font_id).collect();
                assert_eq!(drawn, fonts, "{width}");
            }
        }

        let system = DirectWriteTextSystem::new()?;
        let bold = system.font_id(&Font {
            family: "Segoe UI Light".into(),
            weight: FontWeight::BOLD,
            ..Default::default()
        })?;
        let runs = [FontRun {
            font_id: bold,
            len: 2,
        }];
        let layout = system.layout_line("ab", px(16.), &runs);
        assert_eq!(layout.runs[0].font_id, bold);

        system.add_fonts(vec![
            Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestWithoutM.ttf")),
            Cow::Borrowed(semibold),
        ])?;
        let without_m = system.font_id(&Font {
            family: "GpuiTestWithoutM".into(),
            fallbacks: Some(FontFallbacks::from_fonts(vec![
                "IBM Plex Sans SmBld".into(),
            ])),
            ..Default::default()
        })?;
        let runs = [FontRun {
            font_id: without_m,
            len: 1,
        }];
        let layout = system.layout_line("m", px(16.), &runs);
        let state = system.state.read();
        let drawn = &state.fonts[layout.runs[0].font_id.0].font_family_h;
        assert_eq!(drawn.to_string(), "IBM Plex Sans");
        Ok(())
    }

    #[test]
    fn test_cluster_map() {
        let mut scratch = Vec::new();
        assert_eq!(glyph_utf16_start_indices(&[0], 1, &mut scratch), [0]);
        assert_eq!(
            glyph_utf16_start_indices(&[0, 1, 2], 3, &mut scratch),
            [0, 1, 2]
        );
        // 👨‍👩‍👧‍👦👩‍💻
        let cluster_map = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4];
        assert_eq!(
            glyph_utf16_start_indices(&cluster_map, 5, &mut scratch),
            [0, 0, 0, 0, 11]
        );
        // 👩‍💻
        let allocation = scratch.as_ptr();
        assert_eq!(
            glyph_utf16_start_indices(&[0, 0, 0, 0, 0], 1, &mut scratch),
            [0]
        );
        assert_eq!(scratch.as_ptr(), allocation);
    }

    #[test]
    fn rtl_order_keeps_marks_with_their_advancing_glyph() {
        let mut glyphs = [0, 0, 0, 2, 2, 2, 5, 7]
            .into_iter()
            .enumerate()
            .map(|(i, index)| gpui::ShapedGlyph {
                id: GlyphId(i as u32),
                position: gpui::point(px(0.), px(0.)),
                index,
                is_emoji: false,
            })
            .collect::<Vec<_>>();
        let advances = [4., 0., 0., 0., 5., 0., 0., 3.];
        super::reorder_rtl_glyphs(&mut glyphs, &advances);
        let ids = glyphs.iter().map(|glyph| glyph.id.0).collect::<Vec<_>>();
        assert_eq!(ids, [7, 6, 4, 5, 3, 0, 1, 2]);
    }

    #[test]
    fn splitting_an_rtl_run_preserves_visual_order() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        let text = "aאבb";
        for lengths in [&[text.len()][..], &["aא".len(), "בb".len()]] {
            let runs: Vec<_> = lengths
                .iter()
                .map(|&len| FontRun { len, font_id })
                .collect();
            let layout = system.layout_line(text, px(16.), &runs);
            let glyphs: Vec<_> = layout.runs.iter().flat_map(|run| &run.glyphs).collect();
            assert_eq!(
                glyphs.iter().map(|glyph| glyph.index).collect::<Vec<_>>(),
                [0, 3, 1, 5],
                "font run lengths: {lengths:?}"
            );
            let x = (glyphs[2].position.x + glyphs[3].position.x) * 0.5;
            assert_eq!(layout.index_for_x(x), Some(1));
        }
        Ok(())
    }

    #[test]
    fn arabic_combining_marks_sit_where_directwrite_draws_them() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&Font {
            family: "Times New Roman".into(),
            ..Default::default()
        })?;
        let shape = |text: &str| {
            system.layout_line(
                text,
                px(16.),
                &[FontRun {
                    font_id,
                    len: text.len(),
                }],
            )
        };
        let base = shape("\u{0621}");
        let base_id = base
            .runs
            .iter()
            .flat_map(|run| &run.glyphs)
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing hamza glyph"))?
            .id;
        let cluster = shape("\u{0621}\u{0654}");
        let mut glyphs = cluster.runs.iter().flat_map(|run| &run.glyphs);
        let (Some(first), Some(second), None) = (glyphs.next(), glyphs.next(), glyphs.next())
        else {
            anyhow::bail!("expected a base glyph and a combining mark");
        };
        let (base, mark) = if first.id == base_id {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(base.id, base_id);
        assert_ne!(mark.id, base_id);
        let offset = mark.position.x - base.position.x;
        // The offset DirectWrite's ComputeGlyphOrigins reports.
        assert!(
            (offset - px(1.0625)).abs() < px(0.1),
            "mark offset: {offset:?}"
        );
        Ok(())
    }

    /// A zero-width non-joiner is a rounding error or a kerning distance away from the letter
    /// before it, on either side.
    #[test]
    fn zero_width_non_joiners_stay_in_visual_order() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../gpui_visual_tests/fonts/noto/NotoSansArabic-Regular.ttf"
        ))])?;
        let words = ["می\u{200c}خواهم", "نمی\u{200c}دانم", "گفتگو\u{200c}ها"];
        for family in ["Noto Sans Arabic", "Segoe UI"] {
            let font_id = system.font_id(&Font {
                family: family.into(),
                ..Default::default()
            })?;
            for text in words {
                let runs = [FontRun {
                    len: text.len(),
                    font_id,
                }];
                for size in 9..=40 {
                    let layout = system.layout_line(text, px(size as f32), &runs);
                    let glyphs = layout.runs.iter().flat_map(|run| &run.glyphs);
                    let indices: Vec<_> = glyphs.map(|glyph| glyph.index).collect();
                    assert!(
                        indices.is_sorted_by(|a, b| a >= b),
                        "{text:?} in {family} at {size} px: {indices:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rtl_clusters_start_at_their_left_edge() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let shape = |family: &'static str, text: &str| -> Result<gpui::LineLayout> {
            let font_id = system.font_id(&Font {
                family: family.into(),
                ..Default::default()
            })?;
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            Ok(system.layout_line(text, px(16.), &runs))
        };
        let family = "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}\u{200d}\u{1f466}";
        let hands = "\u{1f469}\u{1f3fb}\u{200d}\u{1f91d}\u{200d}\u{1f468}\u{1f3ff}";
        for (font, cluster) in [
            // A letter whose mark is drawn to its left.
            ("Courier New", "\u{05e2}\u{05b2}"),
            // Emoji drawn from several glyphs, on top of each other or side by side.
            ("Segoe UI", family),
            ("Segoe UI", hands),
        ] {
            let edge = shape(font, &format!("א{cluster}ב"))?.x_for_index("א".len());
            let expected = shape(font, "ב")?.width;
            assert!(
                (edge - expected).abs() < px(0.01),
                "{cluster:?} starts at {edge:?}, expected {expected:?}"
            );
        }

        // The boy stands in front of the woman.
        let ids = |text: &str| -> Result<Vec<GlyphId>> {
            let layout = shape("Segoe UI", text)?;
            let glyphs = layout.runs.iter().flat_map(|run| &run.glyphs);
            Ok(glyphs.map(|glyph| glyph.id).collect())
        };
        let (people, rtl) = (ids(family)?, ids(&format!("א{family}ב"))?);
        if let [_man, woman, _girl, boy] = people[..] {
            let place = |id| rtl.iter().position(|glyph| *glyph == id);
            assert!(place(woman) < place(boy), "{people:?} became {rtl:?}");
        }
        Ok(())
    }

    #[test]
    fn rtl_runs_are_laid_out_in_visual_order() -> Result<()> {
        let platform_text_system = DirectWriteTextSystem::new()?;
        let font_id = platform_text_system.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        let font_size = px(16.0);
        let tab_interval = platform_text_system
            .layout_line("    ", font_size, &[FontRun { font_id, len: 4 }])
            .width;
        // Each case lists the logical character positions in left-to-right visual
        // order. A line's base direction is that of its first strong character.
        for (text, visual_char_order) in [
            ("abc", vec![0, 1, 2]),
            ("שלום", vec![3, 2, 1, 0]),
            ("ab שלום cd", vec![0, 1, 2, 6, 5, 4, 3, 7, 8, 9]),
            ("سمك abc", vec![4, 5, 6, 3, 2, 1, 0]),
            ("aאבb", vec![0, 2, 1, 3]),
            ("a\tאב\tb", vec![0, 1, 3, 2, 4, 5]),
        ] {
            let layout = platform_text_system.layout_line(
                text,
                font_size,
                &[FontRun {
                    len: text.len(),
                    font_id,
                }],
            );
            let glyphs = layout.runs.iter().flat_map(|run| &run.glyphs);
            let positions = glyphs.clone().map(|glyph| glyph.position.x);
            assert!(
                positions.clone().is_sorted(),
                "{text:?}: glyph x positions are not ascending: {:?}",
                positions.collect::<Vec<_>>()
            );

            let char_starts = text.char_indices().map(|(ix, _)| ix).collect::<Vec<_>>();
            let mut visual_indices = glyphs
                .map(|glyph| char_starts.binary_search(&glyph.index).unwrap())
                .collect::<Vec<_>>();
            visual_indices.dedup();
            assert_eq!(visual_indices, visual_char_order, "{text:?}");

            let mut native_metrics = DWRITE_TEXT_METRICS::default();
            unsafe {
                let state = platform_text_system.state.read();
                let font = &state.fonts[font_id.0];
                let format = platform_text_system.components.factory.CreateTextFormat(
                    &font.font_family_h,
                    &font.font_collection,
                    font.font_face.GetWeight(),
                    font.font_face.GetStyle(),
                    DWRITE_FONT_STRETCH_NORMAL,
                    font_size.as_f32(),
                    &platform_text_system.components.locale,
                )?;
                format.SetIncrementalTabStop(tab_interval.as_f32())?;
                platform_text_system
                    .components
                    .factory
                    .CreateTextLayout(
                        &text.encode_utf16().collect::<Vec<_>>(),
                        &format,
                        f32::INFINITY,
                        f32::INFINITY,
                    )?
                    .GetMetrics(&mut native_metrics)?;
            }
            assert!(
                (layout.width - px(native_metrics.widthIncludingTrailingWhitespace)).abs()
                    < px(0.001),
                "{text:?}: width {:?} != native {}",
                layout.width,
                native_metrics.widthIncludingTrailingWhitespace
            );
        }
        Ok(())
    }

    /// Segoe UI Emoji on Windows 10 draws the first person of a family away from the edge.
    #[test]
    fn emoji_start_at_the_edge_of_their_cluster() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        let shape = |text: &str| {
            let run = FontRun {
                len: text.len(),
                font_id,
            };
            system.layout_line(text, px(16.), &[run])
        };
        let family = "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}\u{200d}\u{1f466}";
        let couple = "\u{1f469}\u{200d}\u{2764}\u{fe0f}\u{200d}\u{1f468}";
        // DirectWrite splits the couple into two clusters.
        for (left, emoji, right) in [
            ("a", family, "b"),
            ("ב", family, "א"),
            ("a", couple, "b"),
            ("ב", couple, "א"),
            ("a", "\u{1f600}", "b"),
            ("ב", "\u{1f600}", "א"),
        ] {
            let (before, after) = if left == "a" {
                (left, right)
            } else {
                (right, left)
            };
            let text = format!("{before}{emoji}{emoji}{after}");
            let layout = shape(&text);
            let (left, width) = (shape(left).width, shape(emoji).width);

            let mut edges = [0, emoji.len()].map(|ix| layout.x_for_index(before.len() + ix));
            edges.sort_by(|a, b| a.as_f32().total_cmp(&b.as_f32()));
            for (edge, expected) in edges.into_iter().zip([left, left + width]) {
                assert!(
                    (edge - expected).abs() < px(0.01),
                    "an emoji of {text:?} starts at {edge:?}, expected {expected:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn carets_go_around_emoji_drawn_with_several_glyphs() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"
        ))])?;
        let couple = "🧑🏻\u{200d}❤\u{fe0f}\u{200d}🧑🏿";
        // These start with a sign that fonts for text have too, in black.
        let black_signs = [
            "☝🏽",
            "✌🏽",
            "⛹🏽",
            "🏳\u{fe0f}\u{200d}🌈",
            "❤\u{fe0f}\u{200d}🔥",
        ];
        let emoji = ["🇺🇦", "🫱🏻\u{200d}🫲🏿", couple]
            .into_iter()
            .chain(black_signs);
        for (emoji, family) in
            emoji.cartesian_product(["Segoe UI", "Segoe UI Symbol", "IBM Plex Sans", "Consolas"])
        {
            let font_id = system.font_id(&gpui::font(family))?;
            for (before, after) in [("", ""), ("a", "b"), ("א", "ב")] {
                let text = format!("{before}{emoji}{emoji}{after}");
                let runs = [FontRun {
                    len: text.len(),
                    font_id,
                }];
                let layout = system.layout_line(&text, px(16.), &runs);
                let graphemes = text.grapheme_indices(true).map(|(index, _)| index);
                let expected = BTreeSet::from_iter(graphemes.chain([text.len()]));
                let clicks = (0..=layout.width.as_f32() as u32)
                    .map(|x| layout.closest_index_for_x(px(x as f32)));
                assert_eq!(
                    BTreeSet::from_iter(clicks),
                    expected,
                    "{text:?} in {family}"
                );

                // Segoe UI Emoji has no colors for flags.
                if emoji == "🇺🇦" {
                    continue;
                }
                let letters = before.len()..text.len() - after.len();
                for run in &layout.runs {
                    let mut glyphs = run.glyphs.iter();
                    assert_eq!(
                        glyphs.any(|glyph| letters.contains(&glyph.index)),
                        run.glyphs.iter().any(|glyph| glyph.is_emoji),
                        "{text:?} in {family} is partly black"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn emoji_edges_leave_the_emoji_in_place() {
        let glyph = |id, x: f32, index, is_emoji| gpui::ShapedGlyph {
            id: GlyphId(id),
            position: gpui::point(px(x), px(0.)),
            index,
            is_emoji,
        };
        let edges =
            |glyphs: &[gpui::ShapedGlyph], starts: &[usize], advances: &[f32], origin, rtl| {
                let mut glyphs = glyphs.to_vec();
                super::add_emoji_edges(&mut glyphs, starts, advances, origin, rtl, GlyphId(9));
                glyphs
                    .iter()
                    .map(|glyph| {
                        (
                            glyph.id.0,
                            glyph.position.x.as_f32(),
                            glyph.index,
                            glyph.is_emoji,
                        )
                    })
                    .collect::<Vec<_>>()
            };
        // An emoji of two glyphs, one that starts at its edge, and a letter.
        assert_eq!(
            edges(
                &[
                    glyph(1, 2., 0, true),
                    glyph(2, 5., 0, true),
                    glyph(3, 10., 8, true),
                    glyph(4, 21., 12, false),
                ],
                &[0, 0, 4, 6],
                &[4., 6., 10., 5.],
                0.,
                false,
            ),
            [
                (9, 0., 0, false),
                (1, 2., 0, true),
                (2, 5., 0, true),
                (3, 10., 8, true),
                (4, 21., 12, false),
            ]
        );
        assert_eq!(
            edges(
                &[
                    glyph(4, 1., 12, false),
                    glyph(3, 5., 8, true),
                    glyph(2, 17., 0, true),
                    glyph(1, 20., 0, true),
                ],
                &[0, 0, 4, 6],
                &[4., 6., 10., 5.],
                25.,
                true,
            ),
            [
                (4, 1., 12, false),
                (3, 5., 8, true),
                (9, 15., 0, false),
                (2, 17., 0, true),
                (1, 20., 0, true),
            ]
        );
    }

    #[test]
    fn carets_beside_tabs_of_a_right_to_left_line_go_leftwards() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        for text in ["\t\tאב", "א\t\t\tב"] {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            let layout = system.layout_line(text, px(16.), &runs);
            let carets: Vec<_> = text
                .char_indices()
                .map(|(index, _)| index)
                .chain([text.len()])
                .filter_map(|index| layout.caret_bounds_for_index(index, px(20.)))
                .map(|caret| caret.origin.x)
                .collect();
            assert_eq!(carets.len(), text.chars().count() + 1);
            assert!(
                carets.is_sorted_by(|a, b| a > b),
                "{text:?} has carets at {carets:?}"
            );
            assert_eq!(carets[0], layout.width, "{text:?}");
            assert_eq!(layout.closest_index_for_x(layout.width), 0, "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn test_cluster_map_handles_rtl_clusters() {
        let mut scratch = Vec::new();
        assert_eq!(
            glyph_utf16_start_indices(&[4, 3, 2, 1, 0], 5, &mut scratch),
            [4, 3, 2, 1, 0]
        );
        assert_eq!(
            glyph_utf16_start_indices(&[2, 2, 0], 3, &mut scratch),
            [2, 2, 0]
        );
    }

    #[test]
    fn test_string_index_converter_handles_descending_utf16_indices() {
        let text = "a😀ب";
        let mut converter = StringIndexConverter::default();
        converter.reset(text);
        assert_eq!(converter.utf8_ix_for_utf16_ix(4), text.len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(3), "a😀".len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(2), "a😀".len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(1), "a".len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(99), text.len());

        let capacity = converter.utf16_to_utf8.capacity();
        converter.reset("abc");
        assert_eq!(converter.utf8_ix_for_utf16_ix(2), 2);
        assert_eq!(converter.utf8_ix_for_utf16_ix(1), 1);
        assert_eq!(converter.utf8_ix_for_utf16_ix(99), 3);
        converter.reset("é");
        assert_eq!(converter.utf8_ix_for_utf16_ix(1), 2);
        assert_eq!(converter.utf16_to_utf8.capacity(), capacity);
    }

    #[test]
    fn font_names_fall_back_to_the_first_name() -> Result<()> {
        use windows::{
            Win32::{
                Foundation::{E_INVALIDARG, ERROR_INSUFFICIENT_BUFFER},
                Graphics::DirectWrite::{IDWriteLocalizedStrings, IDWriteLocalizedStrings_Impl},
            },
            core::{BOOL, HSTRING, PCWSTR, PWSTR, implement},
        };

        /// Family names by locale, as DirectWrite hands them out.
        #[implement(IDWriteLocalizedStrings)]
        struct LocalizedNames(Vec<(&'static str, &'static str)>);

        impl LocalizedNames {
            fn entry(&self, index: u32) -> windows::core::Result<(&'static str, &'static str)> {
                self.0
                    .get(index as usize)
                    .copied()
                    .ok_or_else(|| E_INVALIDARG.into())
            }
        }

        fn write_wide(text: &str, buffer: PWSTR, size: u32) -> windows::core::Result<()> {
            let wide: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
            if wide.len() > size as usize {
                return Err(ERROR_INSUFFICIENT_BUFFER.to_hresult().into());
            }
            // SAFETY: the caller's buffer holds `size` UTF-16 units, at least `wide.len()`.
            unsafe { std::ptr::copy_nonoverlapping(wide.as_ptr(), buffer.0, wide.len()) };
            Ok(())
        }

        impl IDWriteLocalizedStrings_Impl for LocalizedNames_Impl {
            fn GetCount(&self) -> u32 {
                self.0.len() as u32
            }

            fn FindLocaleName(
                &self,
                locale_name: &PCWSTR,
                index: *mut u32,
                exists: *mut BOOL,
            ) -> windows::core::Result<()> {
                // SAFETY: the caller passes a NUL-terminated locale name.
                let locale_name = unsafe { locale_name.to_string() }?;
                let found = self
                    .0
                    .iter()
                    .position(|(locale, _)| locale.eq_ignore_ascii_case(&locale_name));
                // SAFETY: the caller passes valid pointers for both results. Like DirectWrite,
                // a locale that isn't there answers `UINT_MAX`.
                unsafe {
                    *index = found.map_or(u32::MAX, |found| found as u32);
                    *exists = found.is_some().into();
                }
                Ok(())
            }

            fn GetLocaleNameLength(&self, index: u32) -> windows::core::Result<u32> {
                Ok(self.entry(index)?.0.encode_utf16().count() as u32)
            }

            fn GetLocaleName(
                &self,
                index: u32,
                locale_name: PWSTR,
                size: u32,
            ) -> windows::core::Result<()> {
                write_wide(self.entry(index)?.0, locale_name, size)
            }

            fn GetStringLength(&self, index: u32) -> windows::core::Result<u32> {
                Ok(self.entry(index)?.1.encode_utf16().count() as u32)
            }

            fn GetString(&self, index: u32, buffer: PWSTR, size: u32) -> windows::core::Result<()> {
                write_wide(self.entry(index)?.1, buffer, size)
            }
        }

        let simplified_chinese = HSTRING::from("zh-CN");
        let names: IDWriteLocalizedStrings =
            LocalizedNames(vec![("zh-tw", "測試字型"), ("en-us", "Test Font")]).into();
        assert_eq!(super::get_name(names, &simplified_chinese)?, "Test Font");
        // Some fonts are named only in the language they were made for.
        let names: IDWriteLocalizedStrings = LocalizedNames(vec![("zh-tw", "測試字型")]).into();
        assert_eq!(super::get_name(names, &simplified_chinese)?, "測試字型");
        let names: IDWriteLocalizedStrings = LocalizedNames(Vec::new()).into();
        assert!(super::get_name(names, &simplified_chinese).is_err());
        Ok(())
    }

    #[test]
    fn font_tables_are_borrowed_from_directwrite() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let font_id = fonts.font_id(&Font {
            family: "Segoe UI Emoji".into(),
            ..Default::default()
        })?;
        let state = fonts.state.read();
        let font_face = &state.fonts[font_id.0].font_face;
        let first = FontTable::new(font_face, *b"COLR").context("no COLR table")?;
        let second = FontTable::new(font_face, *b"COLR").context("no COLR table")?;
        assert!(!first.is_empty());
        assert_eq!(first.as_ptr_range(), second.as_ptr_range());
        assert!(FontTable::new(font_face, *b"none").is_none());
        Ok(())
    }

    /// Glyphs are shaped as emoji exactly when `color_layers`, which draws them, finds `COLR`
    /// layers for them. Checks every glyph of the system emoji font, whose `COLR` table also
    /// has version 1 paint graphs.
    #[test]
    fn emoji_font_color_glyphs_are_the_glyphs_drawn_in_color() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let font_id = fonts.font_id(&Font {
            family: "Segoe UI Emoji".into(),
            ..Default::default()
        })?;
        let state = fonts.state.read();
        let font = &state.fonts[font_id.0];
        assert_eq!(font.font_family_h, "Segoe UI Emoji");
        // SAFETY: `font_face` is a valid font face the state owns.
        let glyph_count = unsafe { font.font_face.GetGlyphCount() };
        let paint_reader = super::colr_v1::renderer()
            .and_then(|renderer| renderer.create_paint_reader(&font.font_face));
        let mut mismatches = Vec::new();
        let mut color_glyph_count = 0;
        for glyph_id in (0..u32::from(glyph_count)).map(GlyphId) {
            let params = RenderGlyphParams {
                font_id,
                glyph_id,
                font_size: px(16.),
                subpixel_variant: Default::default(),
                scale_factor: 1.,
                is_emoji: true,
                subpixel_rendering: false,
                dilation: 0,
            };
            let drawn_in_color =
                state.has_color_glyph(&fonts.components, &params, paint_reader.as_ref())?;
            let is_color_glyph = font.face_info.is_color_glyph(glyph_id);
            color_glyph_count += usize::from(is_color_glyph);
            if drawn_in_color != is_color_glyph {
                mismatches.push((glyph_id, is_color_glyph));
            }
        }
        assert!(color_glyph_count > 1000, "{color_glyph_count} color glyphs");
        assert_eq!(mismatches, []);
        Ok(())
    }

    /// The old per-glyph check didn't find `❤` with `IDWriteFontFace4::GetGlyphImageFormats`,
    /// so cover it and other emoji DirectWrite picks the emoji font for, in text and emoji
    /// presentation.
    #[test]
    fn emoji_are_shaped_as_color_glyphs() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        for family in ["Segoe UI", "Consolas"] {
            let font_id = fonts.font_id(&Font {
                family: family.into(),
                ..Default::default()
            })?;
            for text in [
                "\u{2764}",
                "\u{2764}\u{FE0F}",
                "\u{1F600}",
                "\u{1F44D}\u{1F3FD}",
            ] {
                let layout = fonts.layout_line(
                    text,
                    px(16.),
                    &[FontRun {
                        font_id,
                        len: text.len(),
                    }],
                );
                let glyphs = layout
                    .runs
                    .iter()
                    .flat_map(|run| &run.glyphs)
                    .collect::<Vec<_>>();
                let [glyph] = glyphs[..] else {
                    panic!("expected one glyph for {text:?} in {family}, got {glyphs:?}");
                };
                assert!(glyph.is_emoji, "{text:?} in {family} isn't an emoji");
            }
        }
        Ok(())
    }

    fn is_emoji_by_grapheme(
        fonts: &DirectWriteTextSystem,
        text: &str,
        runs: &[FontRun],
    ) -> Vec<(usize, bool)> {
        fonts
            .layout_line(text, px(16.), runs)
            .runs
            .iter()
            .flat_map(|run| &run.glyphs)
            .map(|glyph| (glyph.index, glyph.is_emoji))
            .collect()
    }

    /// DirectWrite takes these from a font that draws them in black: the base font when it maps
    /// the first character, and otherwise Segoe UI Symbol.
    #[test]
    fn emoji_presentation_is_drawn_in_color() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        for (family, weight, style) in [
            ("Segoe UI", FontWeight::NORMAL, FontStyle::Normal),
            ("Segoe UI", FontWeight::BOLD, FontStyle::Italic),
            ("Consolas", FontWeight::NORMAL, FontStyle::Normal),
        ] {
            let font_id = fonts.font_id(&Font {
                family: family.into(),
                weight,
                style,
                ..Default::default()
            })?;
            for emoji in [
                "\u{2B50}",
                "\u{2B1B}",
                "\u{25B6}\u{FE0F}",
                "\u{2665}\u{FE0F}",
                "\u{A9}\u{FE0F}",
                "1\u{FE0F}\u{20E3}",
                "#\u{FE0F}\u{20E3}",
            ] {
                let text = format!("ж{emoji}b");
                let run = FontRun {
                    font_id,
                    len: text.len(),
                };
                assert_eq!(
                    is_emoji_by_grapheme(&fonts, &text, &[run]),
                    [(0, false), (2, true), (2 + emoji.len(), false)],
                    "{emoji:?} in {family} {weight:?} {style:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn text_presentation_is_not_drawn_in_color() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let font_id = fonts.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        for text in [
            "1",
            "1\u{FE0F}",
            "\u{A9}",
            "\u{2665}",
            "\u{2B50}\u{FE0E}",
            "ж\u{FE0F}",
        ] {
            let run = FontRun {
                font_id,
                len: text.len(),
            };
            let glyphs = is_emoji_by_grapheme(&fonts, text, &[run]);
            assert!(!glyphs.is_empty(), "{text:?} has no glyphs");
            assert!(
                glyphs.iter().all(|(_, is_emoji)| !is_emoji),
                "{text:?} is drawn in color"
            );
        }
        Ok(())
    }

    #[test]
    fn text_presentation_only_affects_the_selected_glyph() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let font_id = fonts.font_id(&Font {
            family: "Segoe UI Emoji".into(),
            ..Default::default()
        })?;
        let text = "\u{2B50}\u{FE0F}\u{1F5A5}\u{FE0E}\u{2B50}\u{FE0E}\u{2B50}";
        let run = FontRun {
            font_id,
            len: text.len(),
        };
        assert_eq!(
            is_emoji_by_grapheme(&fonts, text, &[run]),
            [(0, true), (6, false), (13, false), (19, true)]
        );
        Ok(())
    }

    #[test]
    fn emoji_presentation_is_drawn_in_color_in_any_run_and_direction() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let [segoe, consolas] = ["Segoe UI", "Consolas"].map(|family| {
            fonts
                .font_id(&Font {
                    family: family.into(),
                    ..Default::default()
                })
                .unwrap()
        });

        let text = "a\u{2B50}b1\u{FE0F}\u{20E3}";
        let runs = [
            FontRun {
                font_id: segoe,
                len: "a\u{2B50}".len(),
            },
            FontRun {
                font_id: consolas,
                len: "b1\u{FE0F}\u{20E3}".len(),
            },
        ];
        assert_eq!(
            is_emoji_by_grapheme(&fonts, text, &runs),
            [(0, false), (1, true), (4, false), (5, true)]
        );

        // The emoji are wider than the glyphs they replace. The line still starts at zero and
        // ends at its width.
        let text = "ש\u{2B50}ש1\u{FE0F}\u{20E3}";
        let layout = fonts.layout_line(
            text,
            px(16.),
            &[FontRun {
                font_id: segoe,
                len: text.len(),
            }],
        );
        let glyphs = layout
            .runs
            .iter()
            .flat_map(|run| &run.glyphs)
            .collect::<Vec<_>>();
        assert_eq!(
            glyphs
                .iter()
                .map(|glyph| (glyph.index, glyph.is_emoji))
                .collect::<Vec<_>>(),
            [(7, true), (5, false), (2, true), (0, false)]
        );
        assert!(
            glyphs[0].position.x.abs() < px(0.01),
            "the line starts at {:?}",
            glyphs[0].position.x
        );
        assert!(glyphs[3].position.x < layout.width);
        Ok(())
    }

    #[test]
    fn invalid_oversized_and_overflowing_glyph_and_layout_inputs_are_rejected() -> Result<()> {
        use super::{
            ColorGlyphBitmap, MAX_GLYPH_DIM, checked_texture_bounds, checked_union_bounds,
        };
        use gpui::{Bounds, DevicePixels, FontId, Pixels, point, size};
        use windows::Win32::Foundation::RECT;

        let fonts = DirectWriteTextSystem::new()?;
        let segoe = fonts.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        let glyph_id = fonts
            .glyph_for_char(segoe, 'A')
            .context("Segoe UI missing 'A'")?;

        let valid_params = RenderGlyphParams {
            font_id: segoe,
            glyph_id,
            font_size: px(16.0),
            subpixel_variant: point(0, 0),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: true,
            dilation: 0,
        };
        let valid_bounds = fonts.glyph_raster_bounds(&valid_params)?;
        assert!(!valid_bounds.is_empty());

        // Non-finite, non-positive, and overflowed font_size / scale_factor inputs must return
        // empty raster bounds and Err from rasterize_glyph without panicking or OOMing.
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
                (f32::MAX, 2.0),
            ] {
                let params = RenderGlyphParams {
                    font_size: px(font_size),
                    scale_factor,
                    is_emoji,
                    ..valid_params.clone()
                };
                let bounds = fonts.glyph_raster_bounds(&params)?;
                assert!(
                    bounds.is_empty(),
                    "expected empty bounds for is_emoji={is_emoji}, font_size={font_size}, scale_factor={scale_factor}, got {bounds:?}"
                );
                assert!(
                    fonts.rasterize_glyph(&params, valid_bounds).is_err(),
                    "expected rasterize_glyph Err for is_emoji={is_emoji}, font_size={font_size}, scale_factor={scale_factor}"
                );
            }
        }

        // Direct rasterize_glyph calls with empty, negative, overflowing, or oversized bounds
        // must fail cleanly instead of panicking or allocating gigabytes.
        for bad_bounds in [
            Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                size(DevicePixels(0), DevicePixels(10)),
            ),
            Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                size(DevicePixels(-4), DevicePixels(10)),
            ),
            Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                size(DevicePixels(10), DevicePixels(-4)),
            ),
            Bounds::new(
                point(DevicePixels(i32::MAX), DevicePixels(0)),
                size(DevicePixels(4), DevicePixels(4)),
            ),
            Bounds::new(
                point(DevicePixels(0), DevicePixels(i32::MAX)),
                size(DevicePixels(4), DevicePixels(4)),
            ),
            Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                size(DevicePixels(MAX_GLYPH_DIM + 1), DevicePixels(8)),
            ),
            Bounds::new(
                point(DevicePixels(0), DevicePixels(0)),
                size(DevicePixels(4096), DevicePixels(4096)),
            ),
        ] {
            for (is_emoji, subpixel) in [(false, false), (false, true), (true, false)] {
                let params = RenderGlyphParams {
                    is_emoji,
                    subpixel_rendering: subpixel,
                    ..valid_params.clone()
                };
                assert!(
                    fonts.rasterize_glyph(&params, bad_bounds).is_err(),
                    "expected Err for bounds={bad_bounds:?} is_emoji={is_emoji} subpixel={subpixel}"
                );
            }
        }

        // Out-of-range glyph IDs and font IDs must not truncate or panic.
        let bad_glyph = RenderGlyphParams {
            glyph_id: GlyphId(u32::from(u16::MAX) + 1),
            ..valid_params
        };
        assert!(fonts.glyph_raster_bounds(&bad_glyph).is_err());
        assert!(fonts.rasterize_glyph(&bad_glyph, valid_bounds).is_err());
        assert!(fonts.typographic_bounds(segoe, bad_glyph.glyph_id).is_err());
        assert!(fonts.advance(segoe, bad_glyph.glyph_id).is_err());

        let bad_font = FontId(999_999);
        let bad_font_params = RenderGlyphParams {
            font_id: bad_font,
            ..valid_params
        };
        assert_eq!(
            fonts.glyph_raster_bounds(&bad_font_params)?,
            Bounds::default()
        );
        assert!(
            fonts
                .rasterize_glyph(&bad_font_params, valid_bounds)
                .is_err()
        );
        assert!(fonts.glyph_for_char(bad_font, 'A').is_none());
        assert!(fonts.typographic_bounds(bad_font, glyph_id).is_err());
        assert!(fonts.advance(bad_font, glyph_id).is_err());
        let bad_metrics = fonts.font_metrics(bad_font);
        assert_eq!(bad_metrics.units_per_em, 0);
        assert_eq!(bad_metrics.ascent, 0.0);
        assert_eq!(bad_metrics.descent, 0.0);

        // ColorGlyphBitmap must reject empty, negative, overflowing, and oversized canvases.
        assert!(ColorGlyphBitmap::try_new(size(DevicePixels(0), DevicePixels(8))).is_err());
        assert!(ColorGlyphBitmap::try_new(size(DevicePixels(-4), DevicePixels(8))).is_err());
        assert!(ColorGlyphBitmap::try_new(size(DevicePixels(4096), DevicePixels(4096))).is_err());

        // Non-finite, zero, negative font sizes or invalid font runs in layout_line must return
        // an empty layout without crashing.
        let runs = [FontRun {
            font_id: segoe,
            len: 3,
        }];
        for bad_size in [0.0, -12.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let layout = fonts.layout_line("abc", px(bad_size), &runs);
            assert!(
                layout.runs.is_empty() && layout.width == Pixels::ZERO,
                "expected empty layout for font_size={bad_size}, got {layout:?}"
            );
        }
        let bad_run_layout = fonts.layout_line(
            "abc",
            px(16.0),
            &[FontRun {
                font_id: bad_font,
                len: 3,
            }],
        );
        assert!(bad_run_layout.runs.is_empty());

        // Boundary checks for helper guards.
        assert!(
            checked_texture_bounds(RECT {
                left: 0,
                top: 0,
                right: 16,
                bottom: 16
            })
            .is_some()
        );
        assert!(
            checked_texture_bounds(RECT {
                left: 10,
                top: 0,
                right: 5,
                bottom: 16
            })
            .is_none()
        );
        assert!(
            checked_texture_bounds(RECT {
                left: i32::MIN,
                top: 0,
                right: i32::MAX,
                bottom: 16
            })
            .is_none()
        );
        assert!(
            checked_texture_bounds(RECT {
                left: 0,
                top: 0,
                right: 4096,
                bottom: 4096
            })
            .is_none()
        );
        assert!(
            checked_union_bounds(
                Bounds::new(
                    point(DevicePixels(-2000), DevicePixels(0)),
                    size(DevicePixels(10), DevicePixels(10))
                ),
                Bounds::new(
                    point(DevicePixels(3000), DevicePixels(0)),
                    size(DevicePixels(10), DevicePixels(10))
                ),
            )
            .is_none()
        );

        Ok(())
    }
}
