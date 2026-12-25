//! Keeps the glyphs of words, so that DirectWrite shapes a word only until it is known.
//!
//! DirectWrite says after which characters a text can be cut without a change to any glyph. Words
//! are kept if they can be cut from the text around them. Whether that holds next to a space
//! depends on the font and on the characters around the space: Arial kerns "A" with a space, but
//! not "n". So a space only separates two words once DirectWrite has said so for its neighbors.
//!
//! For lines that fall outside the plain-text fast path (Chinese, Japanese, Korean, symbols, and
//! emoji), [`MultiFontWordCache`] caches space-delimited words together with their resolved
//! fallback/color-emoji run metadata, verified against `IDWriteTextLayout`.
//!
//! For fonts whose glyph IDs and metrics scale strictly linearly with font size (audited via
//! [`font_scales_linearly`]), primary-font words and space metrics are stored normalized to unit
//! em and scaled on read, so zooming reuses cached shapes across arbitrary font sizes.

use std::{
    hash::{BuildHasher as _, Hash},
    mem,
    ops::Range,
    sync::atomic::Ordering,
};

use gpui::{
    FontId, FontRun, GlyphId, LineLayout, Pixels, ShapedGlyph, ShapedGlyphs, ShapedRun, point, px,
};
use gpui_util::collections::{FxBuildHasher, FxHashMap};
use parking_lot::RwLock;
use smallvec::SmallVec;
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FONT_SIMULATIONS_NONE, DWRITE_SHAPING_TEXT_PROPERTIES, IDWriteFontFace3,
};

use super::{
    DirectWriteComponents, DirectWriteState, FontInfo, FontTable, LineScratch,
    fallback_fonts::HanForms,
    plain_text::{PlacedGlyph, Script},
};

const SPACE: u16 = b' ' as u16;
/// Sentinel size bits used for unit-em entries of linearly scalable fonts.
pub(super) const LINEAR_CACHE_SIZE_BITS: u32 = 0;
/// Minimum font size eligible for unit-em linear cache normalization.
pub(super) const MIN_LINEAR_FONT_SIZE: f32 = 1.0;

/// How much text is laid out before the words that it didn't have are dropped.
const TEXT_BEFORE_TRIM: usize = 32 * 1024;
const MAX_WORD_LEN: usize = 64;
const MAX_KEPT_SPACES: usize = 4096;

/// Limits for [`MultiFontWordCache`].
const MAX_MULTI_WORD_BYTES: usize = 192;
const MAX_MULTI_GEN_TEXT_BYTES: usize = 64 * 1024;
const MAX_MULTI_FONT_SIZES: usize = 64;
const MAX_MULTI_SPACE_METRICS: usize = 128;
const SEEN_FINGERPRINT_SLOTS: usize = 1024;
const MIN_CACHED_BYTES_FOR_PARTIAL: usize = 8;

/// Tolerance when comparing scaled/merged word metrics against `IDWriteTextLayout` `f32` outputs.
const METRIC_TOLERANCE: f64 = 1e-3;

/// Returns whether DirectWrite scales `font_face`'s glyph IDs and glyph coordinates strictly
/// linearly with font size (allowing unit-em caching across font sizes).
///
/// Rejects symbol fonts, simulated faces, variable fonts (`fvar`/`avar`), tracking (`trak`),
/// bitmap strike tables (`sbix`/`CBDT`/`CBLC`/`EBLC`/`EBDT`/`bloc`/`bdat`), color tables
/// (`COLR`/`SVG `), OpenType `FeatureVariations`, and any `GPOS` Device/VariationIndex/Anchor-3
/// adjustments.
pub(super) fn font_scales_linearly(font_face: &IDWriteFontFace3) -> bool {
    // SAFETY: `font_face` is a live COM object.
    unsafe {
        if font_face.IsSymbolFont().as_bool()
            || font_face.GetSimulations() != DWRITE_FONT_SIMULATIONS_NONE
        {
            return false;
        }
    }
    const NON_LINEAR_TABLES: [[u8; 4]; 12] = [
        *b"fvar", *b"avar", *b"trak", *b"sbix", *b"CBDT", *b"CBLC", *b"EBLC", *b"EBDT", *b"bloc",
        *b"bdat", *b"COLR", *b"SVG ",
    ];
    for tag in NON_LINEAR_TABLES {
        if FontTable::new(font_face, tag).is_some() {
            return false;
        }
    }
    if let Some(gsub) = FontTable::new(font_face, *b"GSUB")
        && ot_has_feature_variations(&gsub) != Some(false)
    {
        return false;
    }
    if let Some(gpos) = FontTable::new(font_face, *b"GPOS")
        && gpos_is_linearly_scalable(&gpos) != Some(true)
    {
        return false;
    }
    true
}

fn ot_has_feature_variations(bytes: &[u8]) -> Option<bool> {
    if u16_be(bytes, 0)? != 1 {
        return None;
    }
    let minor = u16_be(bytes, 2)?;
    Some(minor >= 1 && u32_be(bytes, 10)? != 0)
}

fn gpos_is_linearly_scalable(bytes: &[u8]) -> Option<bool> {
    const DEVICE_VALUE_MASK: u16 = 0x00F0;

    if ot_has_feature_variations(bytes)? {
        return Some(false);
    }
    let ll = bytes.get(usize::from(u16_be(bytes, 8)?)..)?;
    for lookup_ix in 0..usize::from(u16_be(ll, 0)?) {
        let lookup = ll.get(usize::from(u16_be(ll, 2 + lookup_ix * 2)?)..)?;
        let ltype = u16_be(lookup, 0)?;
        for s in 0..usize::from(u16_be(lookup, 4)?) {
            let mut sub = lookup.get(usize::from(u16_be(lookup, 6 + s * 2)?)..)?;
            let mut eff_type = ltype;
            if ltype == 9 {
                eff_type = u16_be(sub, 2)?;
                sub = sub.get(u32_be(sub, 4)? as usize..)?;
            }
            match eff_type {
                1 => {
                    if (u16_be(sub, 4)? & DEVICE_VALUE_MASK) != 0 {
                        return Some(false);
                    }
                }
                2 => {
                    if ((u16_be(sub, 4)? | u16_be(sub, 6)?) & DEVICE_VALUE_MASK) != 0 {
                        return Some(false);
                    }
                }
                3 => {
                    for i in 0..usize::from(u16_be(sub, 4)?) {
                        let entry = usize::from(u16_be(sub, 6 + i * 4)?);
                        let exit = usize::from(u16_be(sub, 8 + i * 4)?);
                        if !gpos_anchor_is_linear(sub, entry)? || !gpos_anchor_is_linear(sub, exit)?
                        {
                            return Some(false);
                        }
                    }
                }
                4 | 6 => {
                    let class_count = usize::from(u16_be(sub, 6)?);
                    let mark_array = sub.get(usize::from(u16_be(sub, 8)?)..)?;
                    let base_array = sub.get(usize::from(u16_be(sub, 10)?)..)?;
                    if !gpos_mark_array_is_linear(mark_array)?
                        || !gpos_anchor_matrix_is_linear(base_array, class_count)?
                    {
                        return Some(false);
                    }
                }
                5 => {
                    let class_count = usize::from(u16_be(sub, 6)?);
                    let mark_array = sub.get(usize::from(u16_be(sub, 8)?)..)?;
                    let lig_array = sub.get(usize::from(u16_be(sub, 10)?)..)?;
                    if !gpos_mark_array_is_linear(mark_array)? {
                        return Some(false);
                    }
                    for i in 0..usize::from(u16_be(lig_array, 0)?) {
                        let lig_attach =
                            lig_array.get(usize::from(u16_be(lig_array, 2 + i * 2)?)..)?;
                        if !gpos_anchor_matrix_is_linear(lig_attach, class_count)? {
                            return Some(false);
                        }
                    }
                }
                7 | 8 => {}
                _ => return None,
            }
        }
    }
    Some(true)
}

#[inline]
fn gpos_anchor_is_linear(base: &[u8], offset: usize) -> Option<bool> {
    if offset == 0 {
        return Some(true);
    }
    let format = u16_be(base, offset)?;
    Some(format == 1 || format == 2)
}

fn gpos_mark_array_is_linear(mark_array: &[u8]) -> Option<bool> {
    for i in 0..usize::from(u16_be(mark_array, 0)?) {
        let anchor_off = usize::from(u16_be(mark_array, 2 + i * 4 + 2)?);
        if !gpos_anchor_is_linear(mark_array, anchor_off)? {
            return Some(false);
        }
    }
    Some(true)
}

fn gpos_anchor_matrix_is_linear(matrix: &[u8], class_count: usize) -> Option<bool> {
    let row_count = usize::from(u16_be(matrix, 0)?);
    let total = row_count.checked_mul(class_count)?;
    for i in 0..total {
        let anchor_off = usize::from(u16_be(matrix, 2 + i * 2)?);
        if !gpos_anchor_is_linear(matrix, anchor_off)? {
            return Some(false);
        }
    }
    Some(true)
}

#[inline]
fn u16_be(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

#[inline]
fn u32_be(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// The words of one font (used by the plain-text `IDWriteTextAnalyzer2` fast path).
#[derive(Default)]
pub(super) struct ShapedWords {
    /// By the cache size key (`LINEAR_CACHE_SIZE_BITS` for linearly scalable fonts, or exact
    /// size bits otherwise) and script.
    sets: FxHashMap<(u32, Script), WordSet>,
    seen: SeenWords,
    text_len: usize,
}

#[derive(Default)]
struct WordSet {
    words: FxHashMap<Box<[u16]>, Word>,
    /// Whether a text can be cut on both sides of a space, by the characters next to the space.
    spaces: FxHashMap<[u16; 2], bool>,
    space: Option<Box<[StoredGlyph]>>,
}

struct Word {
    /// The starts are relative to the word. When stored under `LINEAR_CACHE_SIZE_BITS`, advances
    /// and offsets are normalized to unit em (divided by `font_size`) in `f64` so scaling back to
    /// the original size rounds bit-for-bit to the exact `f32` value DirectWrite produced.
    glyphs: Box<[StoredGlyph]>,
    is_used: bool,
}

#[derive(Clone, Copy)]
struct StoredGlyph {
    id: u16,
    start: usize,
    advance: f64,
    advance_offset: f64,
    ascender_offset: f64,
}

impl StoredGlyph {
    fn from_placed(glyph: PlacedGlyph, start: usize, size: f64) -> Self {
        Self {
            id: glyph.id,
            start,
            advance: f64::from(glyph.advance) / size,
            advance_offset: f64::from(glyph.offset.advanceOffset) / size,
            ascender_offset: f64::from(glyph.offset.ascenderOffset) / size,
        }
    }

    fn to_placed(self, start: usize, size: f64) -> PlacedGlyph {
        PlacedGlyph {
            id: self.id,
            start,
            advance: (self.advance * size) as f32,
            offset: windows::Win32::Graphics::DirectWrite::DWRITE_GLYPH_OFFSET {
                advanceOffset: (self.advance_offset * size) as f32,
                ascenderOffset: (self.ascender_offset * size) as f32,
            },
        }
    }
}

/// What DirectWrite returned for a part of a text.
pub(super) struct ShapedText<'a> {
    pub(super) clusters: &'a [u16],
    pub(super) properties: &'a [DWRITE_SHAPING_TEXT_PROPERTIES],
    /// The starts are relative to the whole text.
    pub(super) glyphs: &'a [PlacedGlyph],
}

impl ShapedText<'_> {
    /// Whether the part can be cut before the character at `index`.
    fn can_cut_before(&self, index: usize) -> bool {
        // The third bit of the C bit field is `canBreakShapingAfter`.
        index == 0
            || index == self.properties.len()
            || self.properties[index - 1]._bitfield & 0b100 != 0
    }

    fn glyphs_of(&self, range: Range<usize>) -> Option<&[PlacedGlyph]> {
        let glyph_index = |index| match self.clusters.get(index) {
            Some(&glyph) => usize::from(glyph),
            None => self.glyphs.len(),
        };
        self.glyphs
            .get(glyph_index(range.start)..glyph_index(range.end))
    }
}

/// Remembers which words came up, by a bit for the hash of each. Most words of a text come up only
/// once, and keeping them would take longer than it saves.
#[derive(Default)]
struct SeenWords(Vec<u64>);

impl SeenWords {
    fn replace(&mut self, size: u32, word: &[u16]) -> bool {
        self.0.resize(1024, 0);
        let hash = FxBuildHasher.hash_one((size, word));
        let bit = 1 << (hash % 64);
        let bits = &mut self.0[(hash >> 6) as usize % 1024];
        let is_seen = *bits & bit != 0;
        *bits |= bit;
        is_seen
    }
}

/// The word or space that starts at `start`.
fn token_from(text: &[u16], start: usize) -> Range<usize> {
    let len = text[start..].iter().position(|&unit| unit == SPACE);
    start..len.map_or(text.len(), |len| start + len.max(1))
}

/// The word or space that ends at `end`.
fn token_until(text: &[u16], end: usize) -> Range<usize> {
    let space = text[..end].iter().rposition(|&unit| unit == SPACE);
    space.map_or(0, |space| (space + 1).min(end - 1))..end
}

/// The characters next to a space, or zeros at the ends of the text.
fn neighbors(text: &[u16], space: usize) -> [u16; 2] {
    let before = space.checked_sub(1).map_or(0, |index| text[index]);
    [before, text.get(space + 1).copied().unwrap_or(0)]
}

#[inline]
fn cache_size_key(size: f32, scales_linearly: bool) -> (u32, bool) {
    if scales_linearly && size >= MIN_LINEAR_FONT_SIZE {
        (LINEAR_CACHE_SIZE_BITS, true)
    } else {
        (size.to_bits(), false)
    }
}

impl WordSet {
    /// The glyphs of a word or space that can be cut from the text around it.
    fn known(&mut self, text: &[u16], token: Range<usize>) -> Option<&[StoredGlyph]> {
        if text[token.start] == SPACE {
            let is_apart = *self.spaces.get(&neighbors(text, token.start))?;
            return self.space.as_deref().filter(|_| is_apart);
        }
        let word = self.words.get_mut(&text[token])?;
        word.is_used = true;
        Some(&word.glyphs)
    }
}

impl ShapedWords {
    /// Finds the known words at both ends of a text. Returns the part between them, which has to
    /// be shaped.
    ///
    /// `before` and `after` are empty, and get the glyphs of the text before and after that part.
    /// Those in `after` are in reverse order. When `scales_linearly` is true and `size >= 1.0`,
    /// cached unit-em metrics are scaled by `size` into `before`/`after`.
    pub(super) fn place(
        &mut self,
        size: f32,
        scales_linearly: bool,
        script: Script,
        text: &[u16],
        before: &mut Vec<PlacedGlyph>,
        after: &mut Vec<PlacedGlyph>,
    ) -> Range<usize> {
        self.trim(text.len());
        let (size_key, use_linear) = cache_size_key(size, scales_linearly);
        let scale = if use_linear { f64::from(size) } else { 1.0 };
        let set = self.sets.entry((size_key, script)).or_default();
        // A space that isn't known to be apart is shaped together with the words next to it, so
        // the last word has to go back if such a space follows.
        let mut unknown = 0..text.len();
        let mut last = (0, 0);
        while unknown.start < text.len() {
            let token = token_from(text, unknown.start);
            let Some(glyphs) = set.known(text, token.clone()) else {
                if text[token.start] == SPACE {
                    unknown.start = last.0;
                    before.truncate(last.1);
                }
                break;
            };
            last = (token.start, before.len());
            before.extend(
                glyphs
                    .iter()
                    .map(|glyph| glyph.to_placed(token.start + glyph.start, scale)),
            );
            unknown.start = token.end;
        }
        let mut last = (text.len(), 0);
        while unknown.start < unknown.end {
            let token = token_until(text, unknown.end);
            let Some(glyphs) = set.known(text, token.clone()) else {
                if text[token.start] == SPACE {
                    unknown.end = last.0;
                    after.truncate(last.1);
                }
                break;
            };
            last = (token.end, after.len());
            let glyphs = glyphs.iter().rev();
            after.extend(glyphs.map(|glyph| glyph.to_placed(token.start + glyph.start, scale)));
            unknown.end = token.start;
        }
        unknown
    }

    /// Learns from the part of a text that [`Self::place`] didn't know.
    pub(super) fn learn(
        &mut self,
        size: f32,
        scales_linearly: bool,
        script: Script,
        text: &[u16],
        part: Range<usize>,
        shaped: &ShapedText,
    ) {
        let (size_key, use_linear) = cache_size_key(size, scales_linearly);
        let norm_div = if use_linear { f64::from(size) } else { 1.0 };
        let set = self.sets.entry((size_key, script)).or_default();
        let mut end = part.start;
        while end < part.end {
            let token = token_from(&text[..part.end], end);
            end = token.end;
            let in_part = token.start - part.start..token.end - part.start;
            let is_apart =
                shaped.can_cut_before(in_part.start) && shaped.can_cut_before(in_part.end);
            let word = &text[token.clone()];
            if word[0] == SPACE {
                let neighbors = neighbors(text, token.start);
                *set.spaces.entry(neighbors).or_insert(true) &= is_apart;
                if !is_apart || set.space.is_some() {
                    continue;
                }
            } else if !is_apart || word.len() > MAX_WORD_LEN || !self.seen.replace(size_key, word) {
                continue;
            } else if let Some(word) = set.words.get_mut(word) {
                word.is_used = true;
                continue;
            }
            let Some(glyphs) = shaped.glyphs_of(in_part) else {
                continue;
            };
            let glyphs = glyphs
                .iter()
                .map(|&glyph| StoredGlyph::from_placed(glyph, glyph.start - token.start, norm_div));
            let glyphs = glyphs.collect::<Box<[_]>>();
            if word[0] == SPACE {
                set.space = Some(glyphs);
            } else {
                let is_used = true;
                set.words.insert(word.into(), Word { glyphs, is_used });
            }
        }
    }

    fn trim(&mut self, text_len: usize) {
        self.text_len += text_len;
        if self.text_len <= TEXT_BEFORE_TRIM {
            return;
        }
        self.text_len = text_len;
        self.seen.0.clear();
        self.sets.retain(|_, set| {
            set.words.retain(|_, word| mem::take(&mut word.is_used));
            if set.spaces.len() > MAX_KEPT_SPACES {
                set.spaces.clear();
            }
            !set.words.is_empty()
        });
    }

    #[cfg(test)]
    pub(super) fn size_bucket_count(&self) -> usize {
        self.sets.len()
    }
}

// ---------------------------------------------------------------------------
// Multi-font CJK, symbol, and emoji word cache (backed by `IDWriteTextLayout`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MultiCacheKey {
    size_bits: u32,
    han_forms: HanForms,
    alpha_script: Script,
}

#[derive(Clone, Copy, PartialEq)]
struct MultiSpaceMetrics {
    space_glyph: u16,
    space_width: f64,
    multi_space_step: f64,
    space_y: f32,
}

impl MultiSpaceMetrics {
    #[inline]
    fn scaled(self, scale: f64) -> Self {
        if scale == 1.0 {
            return self;
        }
        Self {
            space_glyph: self.space_glyph,
            space_width: self.space_width * scale,
            multi_space_step: self.multi_space_step * scale,
            space_y: (f64::from(self.space_y) * scale) as f32,
        }
    }
}

#[derive(Clone, Copy)]
enum MultiSpaceEntry {
    Supported(MultiSpaceMetrics),
    Unsupported,
}

#[derive(Clone, Copy, PartialEq)]
struct CachedWordGlyph {
    id: u16,
    index: u16,
    x: f64,
    y: f32,
}

#[derive(Clone, PartialEq, Eq)]
enum WordFallbackRuns {
    /// Every glyph uses the same `(font_id, is_emoji)` pair.
    Uniform { font_id: FontId, is_emoji: bool },
    /// Run-length encoded `(font_id, is_emoji, glyph_count)` segments summing to `glyphs.len()`.
    Mixed(Box<[(FontId, bool, u16)]>),
}

#[derive(Clone)]
struct CachedMultiWord {
    glyphs: Box<[CachedWordGlyph]>,
    /// `None` when every glyph uses the line's primary `font_id` with `!is_emoji`.
    fallback_runs: Option<Box<WordFallbackRuns>>,
    /// Kerning/tracking delta added to the preceding space (`f64::NAN` if not yet observed).
    left_space_kern: f64,
    /// Advance from word start to a following space (`f64::NAN` if not yet observed).
    width_before_space: f64,
    /// Advance from word start to end of line (`f64::NAN` if not yet observed).
    width_end: f64,
    /// Bitmask of observed `(has_left_space, has_right_space)` contexts.
    seen_contexts: u8,
}

#[inline]
fn context_bit(has_left_space: bool, has_right_space: bool) -> u8 {
    1u8 << ((u8::from(has_left_space) << 1) | u8::from(has_right_space))
}

#[inline]
fn metric_compatible(a: f64, b: f64) -> bool {
    (a - b).abs() <= METRIC_TOLERANCE
}

impl CachedMultiWord {
    #[inline]
    fn is_primary(&self) -> bool {
        self.fallback_runs.is_none()
    }

    fn normalized(mut self, inv_scale: f64) -> Self {
        for g in self.glyphs.iter_mut() {
            g.x *= inv_scale;
            g.y = (f64::from(g.y) * inv_scale) as f32;
        }
        if !self.left_space_kern.is_nan() {
            self.left_space_kern *= inv_scale;
        }
        if !self.width_before_space.is_nan() {
            self.width_before_space *= inv_scale;
        }
        if !self.width_end.is_nan() {
            self.width_end *= inv_scale;
        }
        self
    }

    #[inline]
    fn matches_context(&self, has_left_space: bool, has_right_space: bool) -> bool {
        let bit = context_bit(has_left_space, has_right_space);
        if self.seen_contexts & bit != 0 {
            return true;
        }
        (!has_left_space || !self.left_space_kern.is_nan())
            && if has_right_space {
                !self.width_before_space.is_nan()
            } else {
                !self.width_end.is_nan()
            }
    }

    /// Merges newly observed boundary metrics into an existing entry. Returns `false` if the
    /// internal glyph sequence, resolved fonts, or any already-observed boundary metric differs,
    /// signaling that this word should be marked uncacheable.
    fn merge_from(&mut self, other: &Self) -> bool {
        if self.fallback_runs != other.fallback_runs || self.glyphs.len() != other.glyphs.len() {
            return false;
        }
        for (a, b) in self.glyphs.iter().zip(other.glyphs.iter()) {
            if a.id != b.id
                || a.index != b.index
                || !metric_compatible(a.x, b.x)
                || !metric_compatible(f64::from(a.y), f64::from(b.y))
            {
                return false;
            }
        }
        if !other.left_space_kern.is_nan() {
            if self.left_space_kern.is_nan() {
                self.left_space_kern = other.left_space_kern;
            } else if !metric_compatible(self.left_space_kern, other.left_space_kern) {
                return false;
            }
        }
        if !other.width_before_space.is_nan() {
            if self.width_before_space.is_nan() {
                self.width_before_space = other.width_before_space;
            } else if !metric_compatible(self.width_before_space, other.width_before_space) {
                return false;
            }
        }
        if !other.width_end.is_nan() {
            if self.width_end.is_nan() {
                self.width_end = other.width_end;
            } else if !metric_compatible(self.width_end, other.width_end) {
                return false;
            }
        }
        self.seen_contexts |= other.seen_contexts;
        true
    }
}

#[derive(Clone, Copy)]
struct WordSpan {
    start: usize,
    end: usize,
    has_left_space: bool,
    has_right_space: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum WordCharClass {
    Common = 0,
    Cjk = 1,
    EmojiBase = 2,
    Latin = 3,
    Greek = 4,
    Coptic = 5,
    Cyrillic = 6,
    EmojiModifier = 7,
    Zwj = 8,
}

#[inline]
fn word_char_class(character: char) -> Option<WordCharClass> {
    if character <= '\u{052F}' {
        return match character {
            'A'..='Z'
            | 'a'..='z'
            | '\u{00AA}'
            | '\u{00BA}'
            | '\u{00C0}'..='\u{00D6}'
            | '\u{00D8}'..='\u{00F6}'
            | '\u{00F8}'..='\u{02B8}'
            | '\u{02E0}'..='\u{02E4}' => Some(WordCharClass::Latin),
            ' '..='~'
            | '\u{00A0}'..='\u{00AC}'
            | '\u{00AE}'..='\u{00BF}'
            | '\u{00D7}'
            | '\u{00F7}'
            | '\u{02B9}'..='\u{02DF}'
            | '\u{02E5}'..='\u{02FF}' => Some(WordCharClass::Common),
            '\u{0370}'..='\u{03E1}' | '\u{03F0}'..='\u{03FF}' => Some(WordCharClass::Greek),
            '\u{03E2}'..='\u{03EF}' => Some(WordCharClass::Coptic),
            '\u{0400}'..='\u{0482}' | '\u{048A}'..='\u{052F}' => Some(WordCharClass::Cyrillic),
            _ => None,
        };
    }
    match character {
        '\u{2010}'..='\u{2027}'
        | '\u{2030}'..='\u{205E}'
        | '\u{20AC}'
        | '\u{2100}'..='\u{2BFF}' => Some(WordCharClass::Common),
        '\u{3001}'..='\u{3029}'
        | '\u{3030}'..='\u{3098}'
        | '\u{309B}'..='\u{9FFF}'
        | '\u{AC00}'..='\u{D7A3}'
        | '\u{FF01}'..='\u{FF9D}' => Some(WordCharClass::Cjk),
        '\u{1F000}'..='\u{1F3FA}' | '\u{1F400}'..='\u{1FAFF}' => Some(WordCharClass::EmojiBase),
        '\u{1F3FB}'..='\u{1F3FF}' | '\u{FE0E}' | '\u{FE0F}' | '\u{20E3}' => {
            Some(WordCharClass::EmojiModifier)
        }
        '\u{200D}' => Some(WordCharClass::Zwj),
        _ => None,
    }
}

/// Checks whether `text` is safe for multi-font LTR word caching and returns its single alphabetic
/// script (if any) plus whether it contains East Asian characters.
///
/// Rejects RTL, bidi controls, Indic/Thai/complex shaping scripts, combining marks, ZWNJ, control
/// characters, fullwidth spaces, mixing two alphabetic scripts on one line, and emoji modifiers or
/// ZWJ adjacent to a space or line edge.
/// Note: DirectWrite `Script` only distinguishes `Common`, `Latin`, and `Cyrillic` for the
/// fast `IDWriteTextAnalyzer2` partial-hit path; Greek/Coptic lines return `alpha_script = None`
/// (still cacheable via `layout_text`, never sent to the ASCII analyzer fast path).
fn classify_cacheable_ltr_text(text: &str) -> Option<(Option<Script>, bool)> {
    if text.is_empty() {
        return None;
    }
    let mut alpha_class = WordCharClass::Common;
    let mut has_east_asian = false;
    // 0 = start or immediately after space, 1 = normal character, 2 = immediately after ZWJ.
    let mut prev_state = 0u8;
    for character in text.chars() {
        if character == ' ' {
            if prev_state == 2 {
                return None;
            }
            prev_state = 0;
            continue;
        }
        let class = word_char_class(character)?;
        let code = class as u8;
        if code <= WordCharClass::EmojiBase as u8 {
            if class == WordCharClass::Cjk {
                has_east_asian = true;
            }
            prev_state = 1;
        } else if code <= WordCharClass::Cyrillic as u8 {
            prev_state = 1;
            if alpha_class != class {
                if alpha_class != WordCharClass::Common {
                    return None;
                }
                alpha_class = class;
            }
        } else if class == WordCharClass::EmojiModifier {
            if prev_state != 1 {
                return None;
            }
        } else {
            if prev_state != 1 {
                return None;
            }
            prev_state = 2;
        }
    }
    if prev_state == 2 {
        return None;
    }
    let script = match alpha_class {
        WordCharClass::Common => Some(Script::Common),
        WordCharClass::Latin => Some(Script::Latin),
        WordCharClass::Cyrillic => Some(Script::Cyrillic),
        _ => None,
    };
    Some((script, has_east_asian))
}

#[derive(Default)]
struct MultiGeneration {
    sets: FxHashMap<MultiCacheKey, FxHashMap<Box<str>, Option<CachedMultiWord>>>,
    text_bytes: usize,
}

impl MultiGeneration {
    fn clear(&mut self) {
        self.sets.clear();
        self.text_bytes = 0;
    }
}

struct MultiWordCacheState {
    space_metrics: FxHashMap<u32, MultiSpaceEntry>,
    current: MultiGeneration,
    previous: MultiGeneration,
    seen: Box<[u16; SEEN_FINGERPRINT_SLOTS]>,
}

impl Default for MultiWordCacheState {
    fn default() -> Self {
        Self {
            space_metrics: FxHashMap::default(),
            current: MultiGeneration::default(),
            previous: MultiGeneration::default(),
            seen: Box::new([0; SEEN_FINGERPRINT_SLOTS]),
        }
    }
}

#[inline]
fn word_fingerprint(key: MultiCacheKey, word: &str) -> (usize, u16) {
    let hash = FxBuildHasher.hash_one((key, word));
    let slot = (hash as usize) & (SEEN_FINGERPRINT_SLOTS - 1);
    let tag = ((hash >> 16) as u16).max(1);
    (slot, tag)
}

impl MultiWordCacheState {
    fn record_seen(&mut self, key: MultiCacheKey, word: &str) -> bool {
        let (slot, tag) = word_fingerprint(key, word);
        let pair = slot & !1;
        if self.seen[pair] == tag || self.seen[pair + 1] == tag {
            true
        } else {
            self.seen[pair + 1] = self.seen[pair];
            self.seen[pair] = tag;
            false
        }
    }

    fn contains_word(&self, key: MultiCacheKey, word: &str) -> bool {
        self.current
            .sets
            .get(&key)
            .is_some_and(|m| m.contains_key(word))
            || self
                .previous
                .sets
                .get(&key)
                .is_some_and(|m| m.contains_key(word))
    }

    fn insert_space_metrics(&mut self, size_key: u32, entry: MultiSpaceEntry) {
        if self.space_metrics.len() >= MAX_MULTI_SPACE_METRICS
            && !self.space_metrics.contains_key(&size_key)
        {
            self.space_metrics.clear();
        }
        self.space_metrics.insert(size_key, entry);
    }

    fn maybe_rotate(&mut self, extra_bytes: usize) {
        if self.current.text_bytes + extra_bytes > MAX_MULTI_GEN_TEXT_BYTES
            || self.current.sets.len() > MAX_MULTI_FONT_SIZES
        {
            mem::swap(&mut self.current, &mut self.previous);
            self.current.clear();
        }
    }

    fn insert_word(&mut self, key: MultiCacheKey, word: &str, value: Option<CachedMultiWord>) {
        if word.len() > MAX_MULTI_WORD_BYTES {
            return;
        }
        self.maybe_rotate(word.len());
        let map = self.current.sets.entry(key).or_default();
        if let Some(slot) = map.get_mut(word) {
            match (slot.as_mut(), value) {
                (None, _) => {}
                (Some(_), None) => *slot = None,
                (Some(existing), Some(new_word)) => {
                    if !existing.merge_from(&new_word) {
                        *slot = None;
                    }
                }
            }
            return;
        }
        // Carry forward previously observed boundary metrics when promoting from `previous`.
        let merged = match (
            self.previous.sets.get(&key).and_then(|m| m.get(word)),
            value,
        ) {
            (Some(None), _) => None,
            (Some(Some(prev)), Some(new_word)) => {
                let mut combined = prev.clone();
                if combined.merge_from(&new_word) {
                    Some(combined)
                } else {
                    None
                }
            }
            (_, other) => other,
        };
        map.insert(word.into(), merged);
        self.current.text_bytes += word.len();
    }

    fn promote_from_previous(&mut self, words: &[(MultiCacheKey, &str)]) {
        for &(key, word_text) in words {
            if self
                .current
                .sets
                .get(&key)
                .is_some_and(|m| m.contains_key(word_text))
            {
                continue;
            }
            let Some(cloned) = self
                .previous
                .sets
                .get(&key)
                .and_then(|m| m.get(word_text))
                .cloned()
            else {
                continue;
            };
            self.maybe_rotate(word_text.len());
            self.current
                .sets
                .entry(key)
                .or_default()
                .insert(word_text.into(), cloned);
            self.current.text_bytes += word_text.len();
        }
    }
}

/// Thread-safe per-font cache of shaped words for lines containing CJK, symbols, or emoji.
///
/// Full hits acquire only a shared read lock and make zero DirectWrite calls.
#[derive(Default)]
pub(super) struct MultiFontWordCache(RwLock<MultiWordCacheState>);

impl MultiFontWordCache {
    pub(super) fn clear(&self) {
        let mut state = self.0.write();
        state.space_metrics.clear();
        state.current.clear();
        state.previous.clear();
        state.seen.fill(0);
    }

    #[cfg(test)]
    pub(super) fn is_word_cached(
        &self,
        font_size: f32,
        scales_linearly: bool,
        han_forms: HanForms,
        alpha_script: Script,
        word: &str,
    ) -> bool {
        let (linear_key, _) = cache_size_key(font_size, scales_linearly);
        let exact_key = font_size.to_bits();
        let cache = self.0.read();
        [&cache.current, &cache.previous]
            .into_iter()
            .any(|generation| {
                [linear_key, exact_key].into_iter().any(|size_bits| {
                    let key = MultiCacheKey {
                        size_bits,
                        han_forms,
                        alpha_script,
                    };
                    generation
                        .sets
                        .get(&key)
                        .and_then(|m| m.get(word))
                        .is_some_and(Option::is_some)
                })
            })
    }

    #[cfg(test)]
    pub(super) fn space_metrics_count(&self) -> usize {
        self.0.read().space_metrics.len()
    }
}

struct RawGlyph {
    font_id: FontId,
    id: u16,
    index: usize,
    x: f64,
    y: f32,
    is_emoji: bool,
}

fn split_words(text: &str) -> SmallVec<[WordSpan; 32]> {
    let mut words = SmallVec::<[WordSpan; 32]>::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let has_left_space = start > 0;
        while i < bytes.len() && bytes[i] != b' ' {
            i += 1;
        }
        let end = i;
        let has_right_space = end < bytes.len();
        words.push(WordSpan {
            start,
            end,
            has_left_space,
            has_right_space,
        });
    }
    words
}

fn extract_raw_glyphs(layout: &LineLayout, max_font_id: usize) -> Option<SmallVec<[RawGlyph; 64]>> {
    let mut raw = SmallVec::<[RawGlyph; 64]>::new();
    for run in &layout.runs {
        if run.font_id.0 >= max_font_id {
            return None;
        }
        for g in &run.glyphs {
            let id = u16::try_from(g.id.0).ok()?;
            if id == 0 {
                return None;
            }
            raw.push(RawGlyph {
                font_id: run.font_id,
                id,
                index: g.index,
                x: f64::from(g.position.x.as_f32()),
                y: g.position.y.as_f32(),
                is_emoji: g.is_emoji,
            });
        }
    }
    raw.sort_by_key(|g| g.index);
    Some(raw)
}

fn harvest_word_at(
    raw: &[RawGlyph],
    start_ix: usize,
    primary_font_id: FontId,
    line_width: f64,
    space: MultiSpaceMetrics,
    span: WordSpan,
) -> Option<CachedMultiWord> {
    let word_len = span.end - span.start;
    if word_len > MAX_MULTI_WORD_BYTES {
        return None;
    }
    let mut end_ix = start_ix;
    while end_ix < raw.len() && raw[end_ix].index < span.end {
        if raw[end_ix].index < span.start {
            return None;
        }
        end_ix += 1;
    }
    if end_ix == start_ix {
        return None;
    }
    let word_origin = raw[start_ix].x;

    let left_space_kern = if span.has_left_space {
        let prev = start_ix.checked_sub(1).and_then(|ix| raw.get(ix))?;
        if prev.font_id != primary_font_id
            || prev.is_emoji
            || prev.id != space.space_glyph
            || prev.index != span.start - 1
            || prev.y != 0.0
        {
            return None;
        }
        word_origin - prev.x - space.space_width
    } else {
        f64::NAN
    };

    let (width_before_space, width_end) = if span.has_right_space {
        let next = raw.get(end_ix)?;
        if next.font_id != primary_font_id
            || next.is_emoji
            || next.id != space.space_glyph
            || next.index != span.end
            || next.y != 0.0
        {
            return None;
        }
        (next.x - word_origin, f64::NAN)
    } else {
        if end_ix != raw.len() {
            return None;
        }
        (f64::NAN, line_width - word_origin)
    };

    let word_slice = &raw[start_ix..end_ix];
    let mut run_segments = SmallVec::<[(FontId, bool, u16); 4]>::new();
    for g in word_slice {
        match run_segments.last_mut() {
            Some((fid, is_emoji, count))
                if *fid == g.font_id && *is_emoji == g.is_emoji && *count < u16::MAX =>
            {
                *count += 1;
            }
            _ => run_segments.push((g.font_id, g.is_emoji, 1)),
        }
    }
    let fallback_runs = match run_segments.as_slice() {
        [(fid, false, _)] if *fid == primary_font_id => None,
        [(fid, is_emoji, _)] => Some(Box::new(WordFallbackRuns::Uniform {
            font_id: *fid,
            is_emoji: *is_emoji,
        })),
        _ => Some(Box::new(WordFallbackRuns::Mixed(
            run_segments.into_boxed_slice(),
        ))),
    };

    let glyphs: Box<[CachedWordGlyph]> = word_slice
        .iter()
        .map(|g| CachedWordGlyph {
            id: g.id,
            index: (g.index - span.start) as u16,
            x: g.x - word_origin,
            y: g.y,
        })
        .collect();

    Some(CachedMultiWord {
        glyphs,
        fallback_runs,
        left_space_kern,
        width_before_space,
        width_end,
        seen_contexts: context_bit(span.has_left_space, span.has_right_space),
    })
}

fn harvest_selected_words(
    cache: &mut MultiWordCacheState,
    primary_font_id: FontId,
    primary_key: MultiCacheKey,
    use_linear: bool,
    inv_scale: f64,
    text: &str,
    words: &[WordSpan],
    to_harvest: &[(usize, MultiCacheKey)],
    raw: &[RawGlyph],
    line_width: f64,
    space: MultiSpaceMetrics,
) {
    let mut raw_cursor = 0usize;
    for &(word_ix, target_key) in to_harvest {
        let span = words[word_ix];
        let word_str = &text[span.start..span.end];
        let already_covered = cache
            .current
            .sets
            .get(&target_key)
            .and_then(|m| m.get(word_str))
            .is_some_and(|slot| {
                slot.as_ref()
                    .is_none_or(|w| w.matches_context(span.has_left_space, span.has_right_space))
            });
        if already_covered {
            continue;
        }
        while raw_cursor < raw.len() && raw[raw_cursor].index < span.start {
            raw_cursor += 1;
        }
        let word = harvest_word_at(raw, raw_cursor, primary_font_id, line_width, space, span).map(
            |w| {
                if use_linear && target_key == primary_key && w.is_primary() {
                    w.normalized(inv_scale)
                } else {
                    w
                }
            },
        );
        if word.is_some() {
            cache.insert_word(target_key, word_str, word);
        }
    }
}

#[inline(always)]
fn push_spaces(
    glyphs: &mut ShapedGlyphs,
    space: MultiSpaceMetrics,
    space_y: f32,
    scale: f64,
    byte_pos: usize,
    space_count: usize,
    x: &mut f64,
) {
    let glyph_id = GlyphId(u32::from(space.space_glyph));
    for k in 0..space_count {
        glyphs.push(ShapedGlyph {
            id: glyph_id,
            position: point(px((*x * scale) as f32), px(space_y)),
            index: byte_pos + k,
            is_emoji: false,
        });
        *x += if k + 1 < space_count {
            space.multi_space_step
        } else {
            space.space_width
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_line_from_words<'a>(
    font_id: FontId,
    font_size: Pixels,
    ascent: Pixels,
    descent: Pixels,
    text_len: usize,
    stored_space: MultiSpaceMetrics,
    space: MultiSpaceMetrics,
    uniform_scale: f64,
    words: &[WordSpan],
    all_primary: bool,
    mut get_word: impl FnMut(usize) -> (&'a CachedMultiWord, f64),
    total_glyphs: usize,
) -> LineLayout {
    if all_primary {
        let mut glyphs = ShapedGlyphs::with_capacity(total_glyphs);
        let mut x = 0.0f64;
        let mut byte_pos = 0usize;
        if uniform_scale == 1.0 {
            for (word_ix, &span) in words.iter().enumerate() {
                if byte_pos < span.start {
                    push_spaces(
                        &mut glyphs,
                        space,
                        space.space_y,
                        1.0,
                        byte_pos,
                        span.start - byte_pos,
                        &mut x,
                    );
                }
                let (word, scale) = get_word(word_ix);
                if span.has_left_space {
                    x += word.left_space_kern * scale;
                }
                let scale_f32 = scale as f32;
                for g in word.glyphs.iter() {
                    glyphs.push(ShapedGlyph {
                        id: GlyphId(u32::from(g.id)),
                        position: point(px(g.x.mul_add(scale, x) as f32), px(g.y * scale_f32)),
                        index: span.start + usize::from(g.index),
                        is_emoji: false,
                    });
                }
                x += if span.has_right_space {
                    word.width_before_space
                } else {
                    word.width_end
                } * scale;
                byte_pos = span.end;
            }
            if byte_pos < text_len {
                push_spaces(
                    &mut glyphs,
                    space,
                    space.space_y,
                    1.0,
                    byte_pos,
                    text_len - byte_pos,
                    &mut x,
                );
            }
        } else {
            let scale_f32 = uniform_scale as f32;
            let space_y = (f64::from(stored_space.space_y) * uniform_scale) as f32;
            for (word_ix, &span) in words.iter().enumerate() {
                if byte_pos < span.start {
                    push_spaces(
                        &mut glyphs,
                        stored_space,
                        space_y,
                        uniform_scale,
                        byte_pos,
                        span.start - byte_pos,
                        &mut x,
                    );
                }
                let (word, _) = get_word(word_ix);
                if span.has_left_space {
                    x += word.left_space_kern;
                }
                let word_x = x * uniform_scale;
                for g in word.glyphs.iter() {
                    glyphs.push(ShapedGlyph {
                        id: GlyphId(u32::from(g.id)),
                        position: point(
                            px(g.x.mul_add(uniform_scale, word_x) as f32),
                            px(g.y * scale_f32),
                        ),
                        index: span.start + usize::from(g.index),
                        is_emoji: false,
                    });
                }
                x += if span.has_right_space {
                    word.width_before_space
                } else {
                    word.width_end
                };
                byte_pos = span.end;
            }
            if byte_pos < text_len {
                push_spaces(
                    &mut glyphs,
                    stored_space,
                    space_y,
                    uniform_scale,
                    byte_pos,
                    text_len - byte_pos,
                    &mut x,
                );
            }
            x *= uniform_scale;
        }
        return LineLayout {
            runs: if glyphs.is_empty() {
                Vec::new()
            } else {
                vec![ShapedRun { font_id, glyphs }]
            },
            font_size,
            width: px(x as f32),
            ascent,
            descent,
            len: text_len,
        };
    }

    let mut runs = Vec::<ShapedRun>::with_capacity(4);
    let mut x = 0.0f64;
    let mut byte_pos = 0usize;

    fn push_run_glyphs(
        runs: &mut Vec<ShapedRun>,
        run_font_id: FontId,
        extra: usize,
    ) -> &mut ShapedGlyphs {
        if runs.last().is_none_or(|run| run.font_id != run_font_id) {
            runs.push(ShapedRun {
                font_id: run_font_id,
                glyphs: ShapedGlyphs::with_capacity(extra),
            });
        }
        &mut runs.last_mut().unwrap().glyphs
    }

    for (word_ix, &span) in words.iter().enumerate() {
        if byte_pos < span.start {
            let space_count = span.start - byte_pos;
            let glyphs = push_run_glyphs(&mut runs, font_id, space_count);
            push_spaces(
                glyphs,
                space,
                space.space_y,
                1.0,
                byte_pos,
                space_count,
                &mut x,
            );
        }
        let (word, scale) = get_word(word_ix);
        if span.has_left_space {
            x += word.left_space_kern * scale;
        }
        let scale_f32 = scale as f32;
        match word.fallback_runs.as_deref() {
            None => {
                let glyphs = push_run_glyphs(&mut runs, font_id, word.glyphs.len());
                for g in word.glyphs.iter() {
                    glyphs.push(ShapedGlyph {
                        id: GlyphId(u32::from(g.id)),
                        position: point(px(g.x.mul_add(scale, x) as f32), px(g.y * scale_f32)),
                        index: span.start + usize::from(g.index),
                        is_emoji: false,
                    });
                }
            }
            Some(WordFallbackRuns::Uniform {
                font_id: run_font_id,
                is_emoji,
            }) => {
                let glyphs = push_run_glyphs(&mut runs, *run_font_id, word.glyphs.len());
                for g in word.glyphs.iter() {
                    glyphs.push(ShapedGlyph {
                        id: GlyphId(u32::from(g.id)),
                        position: point(px(g.x.mul_add(scale, x) as f32), px(g.y * scale_f32)),
                        index: span.start + usize::from(g.index),
                        is_emoji: *is_emoji,
                    });
                }
            }
            Some(WordFallbackRuns::Mixed(segments)) => {
                let mut offset = 0usize;
                for &(run_font_id, is_emoji, count) in segments.iter() {
                    let count = usize::from(count);
                    let glyphs = push_run_glyphs(&mut runs, run_font_id, count);
                    for g in &word.glyphs[offset..offset + count] {
                        glyphs.push(ShapedGlyph {
                            id: GlyphId(u32::from(g.id)),
                            position: point(px(g.x.mul_add(scale, x) as f32), px(g.y * scale_f32)),
                            index: span.start + usize::from(g.index),
                            is_emoji,
                        });
                    }
                    offset += count;
                }
            }
        }
        x += if span.has_right_space {
            word.width_before_space
        } else {
            word.width_end
        } * scale;
        byte_pos = span.end;
    }

    if byte_pos < text_len {
        let space_count = text_len - byte_pos;
        let glyphs = push_run_glyphs(&mut runs, font_id, space_count);
        push_spaces(
            glyphs,
            space,
            space.space_y,
            1.0,
            byte_pos,
            space_count,
            &mut x,
        );
    }

    LineLayout {
        runs,
        font_size,
        width: px(x as f32),
        ascent,
        descent,
        len: text_len,
    }
}

impl DirectWriteState {
    fn compute_multi_space_metrics(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        font_id: FontId,
        font_size: Pixels,
    ) -> MultiSpaceEntry {
        let font_runs = [FontRun { font_id, len: 1 }];
        let Ok(one) = self.layout_text(components, scratch, " ", font_size, &font_runs, None)
        else {
            return MultiSpaceEntry::Unsupported;
        };
        let [one_run] = one.runs.as_slice() else {
            return MultiSpaceEntry::Unsupported;
        };
        if one_run.font_id != font_id || one_run.glyphs.len() != 1 {
            return MultiSpaceEntry::Unsupported;
        }
        let g = &one_run.glyphs[0];
        if g.is_emoji || g.id.0 == 0 || g.position.x != px(0.0) {
            return MultiSpaceEntry::Unsupported;
        }
        let Ok(space_glyph) = u16::try_from(g.id.0) else {
            return MultiSpaceEntry::Unsupported;
        };
        let space_y = g.position.y.as_f32();
        let space_width = f64::from(one.width.as_f32());
        if !(space_width.is_finite() && space_width > 0.0) {
            return MultiSpaceEntry::Unsupported;
        }

        let two_runs = [FontRun { font_id, len: 2 }];
        let Ok(two) = self.layout_text(components, scratch, "  ", font_size, &two_runs, None)
        else {
            return MultiSpaceEntry::Unsupported;
        };
        let [two_run] = two.runs.as_slice() else {
            return MultiSpaceEntry::Unsupported;
        };
        if two_run.font_id != font_id || two_run.glyphs.len() != 2 {
            return MultiSpaceEntry::Unsupported;
        }
        let g0 = &two_run.glyphs[0];
        let g1 = &two_run.glyphs[1];
        if g0.id != g.id
            || g1.id != g.id
            || g0.is_emoji
            || g1.is_emoji
            || g0.position.x != px(0.0)
            || g0.position.y != g.position.y
            || g1.position.y != g.position.y
        {
            return MultiSpaceEntry::Unsupported;
        }
        let multi_space_step = f64::from(g1.position.x.as_f32());
        let expected_two_width = multi_space_step + space_width;
        if !metric_compatible(f64::from(two.width.as_f32()), expected_two_width) {
            return MultiSpaceEntry::Unsupported;
        }
        MultiSpaceEntry::Supported(MultiSpaceMetrics {
            space_glyph,
            space_width,
            multi_space_step,
            space_y,
        })
    }

    /// Attempts to lay out a single-run line containing CJK, symbols, or emoji from cached words.
    ///
    /// On cold lines, invokes `layout_text` once and harvests eligible repeated words without ever
    /// calling DirectWrite twice. On partial hits, shapes only the missing words (using the fast
    /// `IDWriteTextAnalyzer2` path when all missing words are pure ASCII). On full hits, assembles
    /// the entire `LineLayout` under a shared read lock with zero DirectWrite calls.
    pub(super) fn layout_multi_font_words(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        tab_interval: Option<Pixels>,
    ) -> Option<LineLayout> {
        let [only_run] = font_runs else {
            return None;
        };
        if only_run.len != text.len() {
            return None;
        }
        let (alpha_script_opt, has_east_asian) = classify_cacheable_ltr_text(text)?;
        // Greek/Coptic lines use Script::Common as bucket tag (and never use ASCII analyzer path).
        let alpha_script = alpha_script_opt.unwrap_or(Script::Common);
        let font_id = only_run.font_id;
        let font = &self.fonts[font_id.0];
        if !font.draws_own_face.load(Ordering::Relaxed) {
            return None;
        }
        let size_f32 = font_size.as_f32();
        if !size_f32.is_finite() || size_f32 <= 0.0 {
            return None;
        }
        let scales_linearly = font.scales_linearly();
        let (space_size_key, use_linear) = cache_size_key(size_f32, scales_linearly);
        let exact_size_key = size_f32.to_bits();
        let linear_scale = if use_linear {
            f64::from(size_f32)
        } else {
            1.0
        };
        let han_forms = if has_east_asian {
            self.han_forms(components, text)
        } else {
            HanForms::None
        };
        let primary_key = MultiCacheKey {
            size_bits: space_size_key,
            han_forms,
            alpha_script,
        };
        let exact_key = MultiCacheKey {
            size_bits: exact_size_key,
            han_forms,
            alpha_script,
        };

        let words = split_words(text);
        let (ascent, descent) = self.ascent_and_descent(font_size, font_runs);

        // Phase 1: Shared read lookup. Zero DirectWrite calls and zero write lock on full hits.
        let cached_space;
        let mut hit_count = 0usize;
        let mut missing_bytes = 0usize;
        let mut missing_indices = SmallVec::<[usize; 16]>::new();
        let mut to_promote = SmallVec::<[(MultiCacheKey, &str); 16]>::new();

        {
            let cache = font.multi_font_words.0.read();
            cached_space = cache.space_metrics.get(&space_size_key).copied();
            if matches!(cached_space, Some(MultiSpaceEntry::Unsupported)) {
                return None;
            }
            if let Some(MultiSpaceEntry::Supported(stored_space)) = cached_space {
                if words.is_empty() {
                    let space = stored_space.scaled(linear_scale);
                    let mut glyphs = ShapedGlyphs::with_capacity(text.len());
                    let mut x = 0.0f64;
                    push_spaces(
                        &mut glyphs,
                        space,
                        space.space_y,
                        1.0,
                        0,
                        text.len(),
                        &mut x,
                    );
                    scratch.plain_text.has_new_text = false;
                    return Some(LineLayout {
                        runs: vec![ShapedRun { font_id, glyphs }],
                        font_size,
                        width: px(x as f32),
                        ascent,
                        descent,
                        len: text.len(),
                    });
                }

                let cur_primary = cache.current.sets.get(&primary_key);
                let prev_primary = cache.previous.sets.get(&primary_key);
                let cur_exact = if use_linear {
                    cache.current.sets.get(&exact_key)
                } else {
                    None
                };
                let prev_exact = if use_linear {
                    cache.previous.sets.get(&exact_key)
                } else {
                    None
                };

                if cur_primary.is_some()
                    || prev_primary.is_some()
                    || cur_exact.is_some()
                    || prev_exact.is_some()
                {
                    let mut resolved = SmallVec::<[(&CachedMultiWord, f64); 32]>::new();
                    let mut all_hit = true;
                    let mut all_primary = true;
                    let mut total_word_glyphs = 0usize;
                    let mut total_word_bytes = 0usize;

                    for (word_ix, span) in words.iter().enumerate() {
                        let word_str = &text[span.start..span.end];
                        total_word_bytes += word_str.len();
                        let entry = if let Some(e) = cur_primary.and_then(|m| m.get(word_str)) {
                            Some((e, false, primary_key, linear_scale))
                        } else if let Some(e) = prev_primary.and_then(|m| m.get(word_str)) {
                            Some((e, true, primary_key, linear_scale))
                        } else if let Some(e) = cur_exact.and_then(|m| m.get(word_str)) {
                            Some((e, false, exact_key, 1.0))
                        } else if let Some(e) = prev_exact.and_then(|m| m.get(word_str)) {
                            Some((e, true, exact_key, 1.0))
                        } else {
                            None
                        };

                        match entry {
                            Some((None, _, _, _)) => return None,
                            Some((Some(w), from_prev, hit_key, scale))
                                if w.matches_context(span.has_left_space, span.has_right_space) =>
                            {
                                hit_count += 1;
                                if from_prev {
                                    to_promote.push((hit_key, word_str));
                                }
                                if all_hit {
                                    total_word_glyphs += w.glyphs.len();
                                    all_primary &= w.is_primary();
                                    resolved.push((w, scale));
                                }
                            }
                            _ => {
                                all_hit = false;
                                missing_bytes += word_str.len();
                                missing_indices.push(word_ix);
                            }
                        }
                    }

                    if all_hit {
                        let space_count = text.len() - total_word_bytes;
                        let layout = assemble_line_from_words(
                            font_id,
                            font_size,
                            ascent,
                            descent,
                            text.len(),
                            stored_space,
                            if all_primary && use_linear {
                                stored_space
                            } else {
                                stored_space.scaled(linear_scale)
                            },
                            if all_primary && use_linear {
                                linear_scale
                            } else {
                                1.0
                            },
                            &words,
                            all_primary,
                            |ix| resolved[ix],
                            total_word_glyphs + space_count,
                        );
                        drop(resolved);
                        drop(cache);
                        if !to_promote.is_empty()
                            && let Some(mut cache) = font.multi_font_words.0.try_write()
                        {
                            cache.promote_from_previous(&to_promote);
                        }
                        scratch.plain_text.has_new_text = false;
                        return Some(layout);
                    }
                }
            }
        }

        // Phase 2: Partial hit — shape ONLY the deduplicated missing words.
        let cached_bytes = text.len().saturating_sub(missing_bytes);
        if hit_count > 0
            && cached_bytes >= MIN_CACHED_BYTES_FOR_PARTIAL
            && missing_bytes * 2 < text.len()
            && let Some(MultiSpaceEntry::Supported(stored_space)) = cached_space
            && let Some(layout) = self.layout_multi_partial_hit(
                components,
                scratch,
                font,
                font_id,
                primary_key,
                exact_key,
                alpha_script_opt,
                use_linear,
                linear_scale,
                font_size,
                ascent,
                descent,
                stored_space.scaled(linear_scale),
                text,
                &words,
                &missing_indices,
                &to_promote,
            )
        {
            scratch.plain_text.has_new_text = true;
            return Some(layout);
        }

        // Phase 3: Cold / mostly-miss line. Shape the whole line once via `IDWriteTextLayout`.
        let layout = self
            .layout_text(
                components,
                scratch,
                text,
                font_size,
                font_runs,
                tab_interval,
            )
            .ok()?;
        scratch.plain_text.has_new_text = true;
        // Skip harvesting if DirectWrite introduced a brand-new face whose permanent `FontId`
        // will only be assigned after `layout_line` returns.
        if !scratch.served_fonts.is_empty() || words.is_empty() {
            return Some(layout);
        }
        let Some(raw) = extract_raw_glyphs(&layout, self.fonts.len()) else {
            return Some(layout);
        };
        let line_width = f64::from(layout.width.as_f32());

        let mut to_harvest = SmallVec::<[(usize, MultiCacheKey); 16]>::new();
        {
            let Some(mut cache) = font.multi_font_words.0.try_write() else {
                return Some(layout);
            };
            let current_space = cached_space
                .or_else(|| cache.space_metrics.get(&space_size_key).copied());
            if matches!(current_space, Some(MultiSpaceEntry::Unsupported)) {
                return Some(layout);
            }
            let mut raw_cursor = 0usize;
            for (word_ix, &span) in words.iter().enumerate() {
                let word_str = &text[span.start..span.end];
                if word_str.len() > MAX_MULTI_WORD_BYTES {
                    continue;
                }
                let target_key = if use_linear {
                    while raw_cursor < raw.len() && raw[raw_cursor].index < span.start {
                        raw_cursor += 1;
                    }
                    let mut end_ix = raw_cursor;
                    let mut is_primary = end_ix < raw.len() && raw[end_ix].index < span.end;
                    while end_ix < raw.len() && raw[end_ix].index < span.end {
                        if raw[end_ix].font_id != font_id || raw[end_ix].is_emoji {
                            is_primary = false;
                        }
                        end_ix += 1;
                    }
                    if is_primary { primary_key } else { exact_key }
                } else {
                    exact_key
                };
                if cache.contains_word(target_key, word_str)
                    || cache.record_seen(target_key, word_str)
                {
                    to_harvest.push((word_ix, target_key));
                }
            }
            if to_harvest.is_empty() {
                return Some(layout);
            }
            if let Some(MultiSpaceEntry::Supported(stored_space)) = current_space {
                harvest_selected_words(
                    &mut cache,
                    font_id,
                    primary_key,
                    use_linear,
                    1.0 / linear_scale,
                    text,
                    &words,
                    &to_harvest,
                    &raw,
                    line_width,
                    stored_space.scaled(linear_scale),
                );
                return Some(layout);
            }
        }

        // Compute `space_metrics` once per `(font_id, space_size_key)` outside cache locks.
        let computed = self.compute_multi_space_metrics(components, scratch, font_id, font_size);
        let stored_entry = match computed {
            MultiSpaceEntry::Supported(space) if use_linear => {
                MultiSpaceEntry::Supported(space.scaled(1.0 / linear_scale))
            }
            other => other,
        };
        if let Some(mut cache) = font.multi_font_words.0.try_write() {
            cache.insert_space_metrics(space_size_key, stored_entry);
            if let MultiSpaceEntry::Supported(space) = computed {
                harvest_selected_words(
                    &mut cache,
                    font_id,
                    primary_key,
                    use_linear,
                    1.0 / linear_scale,
                    text,
                    &words,
                    &to_harvest,
                    &raw,
                    line_width,
                    space,
                );
            }
        }
        Some(layout)
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_multi_partial_hit(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        font: &FontInfo,
        font_id: FontId,
        primary_key: MultiCacheKey,
        exact_key: MultiCacheKey,
        alpha_script_opt: Option<Script>,
        use_linear: bool,
        linear_scale: f64,
        font_size: Pixels,
        ascent: Pixels,
        descent: Pixels,
        space: MultiSpaceMetrics,
        text: &str,
        words: &[WordSpan],
        missing_indices: &[usize],
        to_promote: &[(MultiCacheKey, &str)],
    ) -> Option<LineLayout> {
        let mut batch_words = SmallVec::<[(&str, bool, bool, bool); 16]>::new();
        let mut miss_to_batch = SmallVec::<[usize; 16]>::with_capacity(missing_indices.len());
        let mut all_missing_ascii = true;

        for &word_ix in missing_indices {
            let span = words[word_ix];
            let word_str = &text[span.start..span.end];
            all_missing_ascii &= word_str.is_ascii();
            if let Some(batch_ix) = batch_words.iter().position(|(w, _, _, _)| *w == word_str) {
                let entry = &mut batch_words[batch_ix];
                entry.1 |= span.has_left_space;
                entry.2 |= span.has_right_space;
                entry.3 = true;
                miss_to_batch.push(batch_ix);
            } else {
                let batch_ix = batch_words.len();
                batch_words.push((word_str, span.has_left_space, span.has_right_space, false));
                miss_to_batch.push(batch_ix);
            }
        }

        // Order so any word with `!has_left_space` goes first, maximizing single-space packing.
        let mut batch_text = String::with_capacity(text.len());
        let mut batch_spans = SmallVec::<[WordSpan; 16]>::with_capacity(batch_words.len());
        for (ix, &(word_str, has_left, has_right, _)) in batch_words.iter().enumerate() {
            if ix > 0 || has_left {
                batch_text.push(' ');
            }
            let start = batch_text.len();
            batch_text.push_str(word_str);
            let end = batch_text.len();
            if has_right {
                batch_text.push(' ');
            }
            batch_spans.push(WordSpan {
                start,
                end,
                has_left_space: has_left || ix > 0,
                has_right_space: has_right,
            });
        }

        // Fast path: when all missing tokens are pure ASCII (e.g. "32." message prefixes in CJK
        // and symbol chats) and the font draws its own face with default typography, shape them
        // directly via `IDWriteTextAnalyzer2` without constructing an `IDWriteTextLayout`.
        let (raw, line_width) = if all_missing_ascii
            && let Some(script) = alpha_script_opt
            && font.draws_own_face.load(Ordering::Relaxed)
            && self.simple_text_needs_no_typography_for(font_id)
            && let Some((placed, width)) = scratch.plain_text.shape_ascii_batch(
                components,
                font,
                font_size.as_f32(),
                script,
                &batch_text,
            )
        {
            let mut raw = SmallVec::<[RawGlyph; 64]>::with_capacity(placed.len());
            let mut x = 0.0f64;
            for g in placed {
                if g.id == 0 || font.face_info.is_color_glyph(GlyphId(u32::from(g.id))) {
                    return None;
                }
                raw.push(RawGlyph {
                    font_id,
                    id: g.id,
                    index: g.start,
                    x: x + f64::from(g.offset.advanceOffset),
                    y: -g.offset.ascenderOffset,
                    is_emoji: false,
                });
                x += f64::from(g.advance);
            }
            (raw, width)
        } else {
            let batch_runs = [FontRun {
                font_id,
                len: batch_text.len(),
            }];
            let batch_layout = self
                .layout_text(components, scratch, &batch_text, font_size, &batch_runs, None)
                .ok()?;
            if !scratch.served_fonts.is_empty() {
                return None;
            }
            let raw = extract_raw_glyphs(&batch_layout, self.fonts.len())?;
            (raw, f64::from(batch_layout.width.as_f32()))
        };

        let mut fresh_words = SmallVec::<[CachedMultiWord; 16]>::with_capacity(batch_spans.len());
        let mut raw_cursor = 0usize;
        for &span in &batch_spans {
            while raw_cursor < raw.len() && raw[raw_cursor].index < span.start {
                raw_cursor += 1;
            }
            let Some(shaped) =
                harvest_word_at(&raw, raw_cursor, font_id, line_width, space, span)
            else {
                return None;
            };
            fresh_words.push(shaped);
        }

        let layout = {
            let cache = font.multi_font_words.0.read();
            let cur_primary = cache.current.sets.get(&primary_key);
            let prev_primary = cache.previous.sets.get(&primary_key);
            let (cur_exact, prev_exact) = if use_linear {
                (
                    cache.current.sets.get(&exact_key),
                    cache.previous.sets.get(&exact_key),
                )
            } else {
                (None, None)
            };

            let mut resolved = SmallVec::<[(&CachedMultiWord, f64); 32]>::with_capacity(words.len());
            let mut miss_cursor = 0usize;
            let mut all_primary = true;
            let mut total_word_glyphs = 0usize;
            let mut total_word_bytes = 0usize;

            for (word_ix, span) in words.iter().enumerate() {
                let word_str = &text[span.start..span.end];
                total_word_bytes += word_str.len();
                let (word_ref, word_scale) = if miss_cursor < missing_indices.len()
                    && missing_indices[miss_cursor] == word_ix
                {
                    let batch_ix = miss_to_batch[miss_cursor];
                    miss_cursor += 1;
                    (&fresh_words[batch_ix], 1.0)
                } else {
                    let (cached, scale) = cur_primary
                        .and_then(|m| m.get(word_str))
                        .or_else(|| prev_primary.and_then(|m| m.get(word_str)))
                        .map(|e| (e, linear_scale))
                        .or_else(|| {
                            cur_exact
                                .and_then(|m| m.get(word_str))
                                .or_else(|| prev_exact.and_then(|m| m.get(word_str)))
                                .map(|e| (e, 1.0))
                        })?;
                    let cached = cached.as_ref()?;
                    if !cached.matches_context(span.has_left_space, span.has_right_space) {
                        return None;
                    }
                    (cached, scale)
                };
                total_word_glyphs += word_ref.glyphs.len();
                all_primary &= word_ref.is_primary();
                resolved.push((word_ref, word_scale));
            }

            let space_count = text.len() - total_word_bytes;
            assemble_line_from_words(
                font_id,
                font_size,
                ascent,
                descent,
                text.len(),
                space,
                space,
                1.0,
                words,
                all_primary,
                |ix| resolved[ix],
                total_word_glyphs + space_count,
            )
        };

        if let Some(mut cache) = font.multi_font_words.0.try_write() {
            if !to_promote.is_empty() {
                cache.promote_from_previous(to_promote);
            }
            let inv_scale = 1.0 / linear_scale;
            for ((word_str, _, _, repeated_in_line), shaped) in
                batch_words.into_iter().zip(fresh_words)
            {
                if word_str.len() > MAX_MULTI_WORD_BYTES {
                    continue;
                }
                let (target_key, shaped) = if use_linear && shaped.is_primary() {
                    (primary_key, shaped.normalized(inv_scale))
                } else {
                    (exact_key, shaped)
                };
                if cache.contains_word(target_key, word_str)
                    || repeated_in_line
                    || cache.record_seen(target_key, word_str)
                {
                    cache.insert_word(target_key, word_str, Some(shaped));
                }
            }
        }
        Some(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATIN: Script = Script::Latin;

    /// Shapes the unknown part of a text into one glyph for each character, whose id is the
    /// character. Returns that part and the glyphs of the whole text.
    ///
    /// The text can't be cut between "A" and a space.
    fn lay_out(
        words: &mut ShapedWords,
        size: f32,
        scales_linearly: bool,
        script: Script,
        text: &str,
    ) -> (String, String) {
        let text = text.encode_utf16().collect::<Vec<_>>();
        let (mut glyphs, mut after) = (Vec::new(), Vec::new());
        let part = words.place(size, scales_linearly, script, &text, &mut glyphs, &mut after);
        let unknown = &text[part.clone()];
        if !unknown.is_empty() {
            let clusters = (0..unknown.len() as u16).collect::<Vec<_>>();
            let joined = [[b'A', b' '], [b' ', b'A']].map(|pair| pair.map(u16::from));
            let properties = (1..=unknown.len()).map(|end| {
                let pair = unknown.get(end - 1..=end);
                let can_cut = !joined.iter().any(|joined| pair == Some(joined));
                let _bitfield = u16::from(can_cut) << 2;
                DWRITE_SHAPING_TEXT_PROPERTIES { _bitfield }
            });
            let shaped_glyphs = unknown.iter().zip(part.start..);
            let shaped_glyphs = shaped_glyphs.map(|(&id, start)| PlacedGlyph {
                id,
                start,
                advance: 1.0 * size,
                offset: Default::default(),
            });
            let shaped_glyphs = shaped_glyphs.collect::<Vec<_>>();
            let shaped = ShapedText {
                clusters: &clusters,
                properties: &properties.collect::<Vec<_>>(),
                glyphs: &shaped_glyphs,
            };
            words.learn(size, scales_linearly, script, &text, part.clone(), &shaped);
            glyphs.extend(shaped_glyphs);
        }
        glyphs.extend(after.into_iter().rev());
        let starts = glyphs.iter().map(|glyph| glyph.start);
        assert!(starts.eq(0..text.len()));
        for g in &glyphs {
            assert!((g.advance - size).abs() < 1e-4, "{} vs {size}", g.advance);
        }
        let ids = glyphs.iter().map(|glyph| glyph.id).collect::<Vec<_>>();
        (
            String::from_utf16_lossy(&text[part]),
            String::from_utf16_lossy(&ids),
        )
    }

    #[track_caller]
    fn assert_shapes(words: &mut ShapedWords, text: &str, expected: &str) {
        let (shaped, glyphs) = lay_out(words, 14.0, false, LATIN, text);
        assert_eq!(shaped, expected);
        assert_eq!(glyphs, text);
    }

    #[test]
    fn a_word_is_known_after_it_came_up_twice() {
        let mut words = ShapedWords::default();
        assert_shapes(&mut words, "one two one", "one two one");
        assert_shapes(&mut words, "two one", "two");
        assert_shapes(&mut words, "one two one", "");
        assert_shapes(&mut words, "one new two", "one new two");
        assert_shapes(&mut words, "one new two", "new");
        assert_shapes(&mut words, "one new two", "");
        assert_shapes(&mut words, "one x two y one", "one x two y one");
        assert_shapes(&mut words, "one x two y one", "x two y");
        assert_shapes(&mut words, "", "");
    }

    #[test]
    fn a_space_is_shaped_with_its_words_unless_a_text_can_be_cut_there() {
        let mut words = ShapedWords::default();
        for _ in 0..3 {
            for text in [
                "one two one  one",
                "one xA Ax two",
                "one xA two",
                "xA ",
                " Ax one",
            ] {
                lay_out(&mut words, 14.0, false, LATIN, text);
            }
        }
        assert_shapes(&mut words, "one two", "");
        assert_shapes(&mut words, "one  one", "");
        for _ in 0..3 {
            assert_shapes(&mut words, "one xA Ax two", "xA Ax");
            assert_shapes(&mut words, "one xA two", "xA two");
            assert_shapes(&mut words, "xA ", "xA ");
            assert_shapes(&mut words, " Ax one", " Ax");
        }
    }

    #[test]
    fn words_are_kept_by_size_and_script() {
        let mut words = ShapedWords::default();
        for _ in 0..3 {
            lay_out(&mut words, 14.0, false, LATIN, "one 1");
        }
        assert_eq!(lay_out(&mut words, 14.0, false, LATIN, "one 1").0, "");
        assert_eq!(lay_out(&mut words, 15.0, false, LATIN, "one 1").0, "one 1");
        let script = Script::Cyrillic;
        assert_eq!(lay_out(&mut words, 14.0, false, script, "one 1").0, "one 1");
    }

    #[test]
    fn linear_words_are_shared_across_sizes() {
        let mut words = ShapedWords::default();
        for _ in 0..3 {
            lay_out(&mut words, 14.0, true, LATIN, "one 1");
        }
        assert_eq!(lay_out(&mut words, 11.5, true, LATIN, "one 1").0, "");
        assert_eq!(lay_out(&mut words, 24.25, true, LATIN, "one 1").0, "");
        assert_eq!(words.size_bucket_count(), 1);
    }

    #[test]
    fn words_that_no_line_used_for_a_while_are_dropped() {
        let mut words = ShapedWords::default();
        for _ in 0..3 {
            lay_out(&mut words, 14.0, false, LATIN, "old");
            lay_out(&mut words, 15.0, false, LATIN, "old");
        }
        let long_word = "x".repeat(MAX_WORD_LEN + 1);
        for _ in 0..2 * TEXT_BEFORE_TRIM / (long_word.len() + 5) + 2 {
            lay_out(&mut words, 14.0, false, LATIN, &format!("used {long_word}"));
        }
        assert_eq!(words.sets.len(), 1);
        let kept = words.sets.values().flat_map(|set| set.words.keys());
        let used = "used".encode_utf16().collect::<Box<[_]>>();
        assert_eq!(kept.collect::<Vec<_>>(), [&used]);
    }

    #[test]
    fn synthetic_opentype_linear_guards() {
        let ot_header_v1_1_with_fv: [u8; 14] = [
            0, 1, 0, 1, // major=1, minor=1
            0, 14, 0, 14, 0, 14, // script/feature/lookup offsets
            0, 0, 0, 14, // non-zero FeatureVariations offset
        ];
        assert_eq!(ot_has_feature_variations(&ot_header_v1_1_with_fv), Some(true));
        assert_eq!(gpos_is_linearly_scalable(&ot_header_v1_1_with_fv), Some(false));

        let build_single_pos_gpos = |value_format: u16| -> Vec<u8> {
            let mut b = Vec::new();
            b.extend_from_slice(&[0, 1, 0, 0, 0, 10, 0, 10, 0, 10]);
            b.extend_from_slice(&[0, 1, 0, 4]);
            b.extend_from_slice(&[0, 1, 0, 0, 0, 1, 0, 8]);
            b.extend_from_slice(&[0, 1, 0, 6]);
            b.extend_from_slice(&value_format.to_be_bytes());
            b
        };
        assert_eq!(gpos_is_linearly_scalable(&build_single_pos_gpos(0x0004)), Some(true));
        assert_eq!(gpos_is_linearly_scalable(&build_single_pos_gpos(0x0044)), Some(false));

        let build_cursive_gpos = |anchor_format: u16| -> Vec<u8> {
            let mut b = Vec::new();
            b.extend_from_slice(&[0, 1, 0, 0, 0, 10, 0, 10, 0, 10]);
            b.extend_from_slice(&[0, 1, 0, 4]);
            b.extend_from_slice(&[0, 3, 0, 0, 0, 1, 0, 8]);
            b.extend_from_slice(&[0, 1, 0, 0, 0, 1, 0, 10, 0, 0]);
            b.extend_from_slice(&anchor_format.to_be_bytes());
            b.extend_from_slice(&[0, 0, 0, 0]);
            b
        };
        assert_eq!(gpos_is_linearly_scalable(&build_cursive_gpos(1)), Some(true));
        assert_eq!(gpos_is_linearly_scalable(&build_cursive_gpos(3)), Some(false));
    }

    #[test]
    fn emoji_joiner_and_rtl_boundary_guards_reject_unsafe_text() {
        for accepted in [
            "👍🏽",
            "hello 👍🏽 world",
            "👨‍👩‍👧‍👦",
            "hello 👨‍👩‍👧‍👦 👩‍💻 ❤️ 1\u{20e3}",
            "See you at 東京駅 around six 🎉",
            "✓ Привет ⭐ 😀",
            "0. 今天天气很好，我们一起去公园",
            "0. 今日は天気がいいので、公園",
            "0. 오늘은 날씨가 좋으니 공원에서",
        ] {
            assert!(
                classify_cacheable_ltr_text(accepted).is_some(),
                "expected {accepted:?} to be accepted"
            );
        }
        for rejected in [
            "",
            "\u{200d}👨",
            "👨\u{200d}",
            "👨\u{200d} 👩",
            "👨 \u{200d}👩",
            "👨\u{200d}\u{200d}👩",
            "\u{fe0f}",
            "\u{fe0f}a",
            "a \u{fe0f}",
            "👍 \u{1f3fd}",
            "\u{1f3fd}",
            "1 \u{20e3}",
            "👨\u{200d}\u{fe0f}",
            "e\u{0301}",
            "а\u{0483}",
            "سلام، امروز",
            "می\u{200c}خواهی",
            "שלום",
            "नमस्ते",
            "สวัสดี",
            "\u{1100}\u{1161}",
            "ｶ\u{ff9e}",
            "a\u{3000}b",
            "a\tb",
            "a\nb",
        ] {
            assert!(
                classify_cacheable_ltr_text(rejected).is_none(),
                "expected {rejected:?} to be rejected"
            );
        }
    }

    fn layout_uncached_dwrite(
        fonts: &super::super::DirectWriteTextSystem,
        text: &str,
        font_size: Pixels,
        runs: &[FontRun],
    ) -> LineLayout {
        let state = fonts.state.read();
        let mut scratch = LineScratch::default();
        let layout = state
            .layout_text(&fonts.components, &mut scratch, text, font_size, runs, None)
            .expect("IDWriteTextLayout should succeed");
        drop(state);
        if !scratch.served_fonts.is_empty() {
            let mut writer = fonts.state.write();
            let first = writer.fonts.len();
            let mut layout = layout;
            writer.cache_served_fonts(first, &mut scratch.served_fonts, &mut layout);
            return layout;
        }
        layout
    }

    #[track_caller]
    fn assert_layout_matches(actual: &LineLayout, expected: &LineLayout, context: &str) {
        assert_eq!(actual.len, expected.len, "{context}: len");
        assert_eq!(actual.font_size, expected.font_size, "{context}: font_size");
        assert!(
            (actual.ascent - expected.ascent).abs() < px(1e-3),
            "{context}: ascent {:?} vs {:?}",
            actual.ascent,
            expected.ascent
        );
        assert!(
            (actual.descent - expected.descent).abs() < px(1e-3),
            "{context}: descent {:?} vs {:?}",
            actual.descent,
            expected.descent
        );
        assert!(
            (actual.width - expected.width).abs() < px(1e-2),
            "{context}: width {:?} vs {:?}",
            actual.width,
            expected.width
        );
        fn flat(layout: &LineLayout) -> Vec<(FontId, &ShapedGlyph)> {
            layout
                .runs
                .iter()
                .flat_map(|r| r.glyphs.iter().map(move |g| (r.font_id, g)))
                .collect()
        }
        let a = flat(actual);
        let e = flat(expected);
        assert_eq!(a.len(), e.len(), "{context}: glyph count");
        for ((af, ag), (ef, eg)) in a.iter().zip(&e) {
            assert_eq!(af, ef, "{context}: font_id for {ag:?} vs {eg:?}");
            assert_eq!(ag.id, eg.id, "{context}: glyph id for {ag:?} vs {eg:?}");
            assert_eq!(ag.index, eg.index, "{context}: index for {ag:?} vs {eg:?}");
            assert_eq!(
                ag.is_emoji, eg.is_emoji,
                "{context}: is_emoji for {ag:?} vs {eg:?}"
            );
            let diff = ag.position - eg.position;
            assert!(
                diff.x.abs() < px(1e-2) && diff.y.abs() < px(1e-2),
                "{context}: position {:?} vs {:?}",
                ag.position,
                eg.position
            );
        }
    }

    #[test]
    fn cjk_emoji_and_symbol_words_cache_and_match_directwrite() {
        use gpui::PlatformTextSystem as _;
        use std::borrow::Cow;

        let fonts = super::super::DirectWriteTextSystem::new().unwrap();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"
            ))])
            .unwrap();
        let font_ids = ["Segoe UI", "IBM Plex Sans", "Arial", "Consolas"]
            .map(|family| (family, fonts.font_id(&gpui::font(family)).unwrap()));

        let lines = [
            "0. 今天天气很好，我们一起去公园散步吧，然后再去吃午饭，你觉得怎么样",
            "1. 今天天气很好，我们一起去公园散步吧，然后再去吃午饭，你觉得怎么样",
            "2. 今天天气很好，我们一起去公园散步吧，然后再去吃午饭，你觉得怎么样",
            "32. 今天天气很好，我们一起去公园散步吧，然后再去吃午饭，你觉得怎么样",
            "0. 今日は天気がいいので、公園を散歩してから、お昼ご飯を食べに行きましょう",
            "1. 今日は天気がいいので、公園を散歩してから、お昼ご飯を食べに行きましょう",
            "2. 今日は天気がいいので、公園を散歩してから、お昼ご飯を食べに行きましょう",
            "32. 今日は天気がいいので、公園を散歩してから、お昼ご飯を食べに行きましょう",
            "0. 오늘은 날씨가 좋으니 공원에서 산책하고 점심을 먹으러 갑시다",
            "1. 오늘은 날씨가 좋으니 공원에서 산책하고 점심을 먹으러 갑시다",
            "2. 오늘은 날씨가 좋으니 공원에서 산책하고 점심을 먹으러 갑시다",
            "32. 오늘은 날씨가 좋으니 공원에서 산책하고 점심을 먹으러 갑시다",
            "0. Съешь ещё этих мягких булок, да выпей чаю 😀",
            "1. Съешь ещё этих мягких булок, да выпей чаю 😀",
            "2. Съешь ещё этих мягких булок, да выпей чаю 😀",
            "0. ✓ Съешь ещё этих мягких булок, да выпей чаю ⭐",
            "1. ✓ Съешь ещё этих мягких булок, да выпей чаю ⭐",
            "2. ✓ Съешь ещё этих мягких булок, да выпей чаю ⭐",
            "32. ✓ Съешь ещё этих мягких булок, да выпей чаю ⭐",
            "0 See you at 東京駅 around six, the train leaves at 18:24 🎉",
            "1 See you at 東京駅 around six, the train leaves at 18:24 🎉",
            "2 See you at 東京駅 around six, the train leaves at 18:24 🎉",
            "0 Let me know when you arrive 👍🏽",
            "1 Let me know when you arrive 👍🏽",
            "2 Let me know when you arrive 👍🏽",
            "0 family 👨‍👩‍👧‍👦 dev 👩‍💻 heart ❤️ cluster 👍🏽🎉 end",
            "1 family 👨‍👩‍👧‍👦 dev 👩‍💻 heart ❤️ cluster 👍🏽🎉 end",
            "2 family 👨‍👩‍👧‍👦 dev 👩‍💻 heart ❤️ cluster 👍🏽🎉 end",
            // Partial-hit with a missing token at start, middle, and end.
            "🆕 See you at 東京駅 around six, the train leaves at 18:24 🎉",
            "See you at 大阪駅 around six, the train leaves at 18:24 🎉",
            "See you at 東京駅 around six, the train leaves at 18:24 🚀",
        ];

        for (family, font_id) in font_ids {
            let size = px(14.0);
            // Warm up any lazy served fallback faces first so `expected` and `actual` see the
            // exact same permanent `FontId`s.
            for &text in &lines {
                let runs = [FontRun {
                    font_id,
                    len: text.len(),
                }];
                let _ = layout_uncached_dwrite(&fonts, text, size, &runs);
            }
            for pass in 0..3 {
                for &text in &lines {
                    let runs = [FontRun {
                        font_id,
                        len: text.len(),
                    }];
                    let expected = layout_uncached_dwrite(&fonts, text, size, &runs);
                    let actual = fonts.layout_line(text, size, &runs);
                    assert_layout_matches(
                        &actual,
                        &expected,
                        &format!("{family} pass={pass} {text:?}"),
                    );
                }
            }
            let state = fonts.state.read();
            let font = &state.fonts[font_id.0];
            let linear = font.scales_linearly();
            let cn_forms = state.han_forms(
                &fonts.components,
                "今天天气很好，我们一起去公园散步吧，然后再去吃午饭，你觉得怎么样",
            );
            let jp_forms = state.han_forms(
                &fonts.components,
                "今日は天気がいいので、公園を散歩してから、お昼ご飯を食べに行きましょう",
            );
            let kr_forms = state.han_forms(&fonts.components, "오늘은");
            for (han_forms, script, cached_word) in [
                (
                    cn_forms,
                    Script::Common,
                    "今天天气很好，我们一起去公园散步吧，然后再去吃午饭，你觉得怎么样",
                ),
                (
                    jp_forms,
                    Script::Common,
                    "今日は天気がいいので、公園を散歩してから、お昼ご飯を食べに行きましょう",
                ),
                (kr_forms, Script::Common, "오늘은"),
                (kr_forms, Script::Common, "공원에서"),
                (jp_forms, Script::Latin, "東京駅"),
                (HanForms::None, Script::Cyrillic, "✓"),
                (HanForms::None, Script::Cyrillic, "⭐"),
                (jp_forms, Script::Latin, "🎉"),
                (HanForms::None, Script::Latin, "👍🏽"),
                (HanForms::None, Script::Latin, "👨‍👩‍👧‍👦"),
            ] {
                assert!(
                    font.multi_font_words
                        .is_word_cached(14.0, linear, han_forms, script, cached_word),
                    "expected {cached_word:?} to be cached for {family}"
                );
            }
        }
    }

    #[test]
    fn linear_scalable_font_detection_and_cross_size_parity_windows() {
        use gpui::PlatformTextSystem as _;
        use std::borrow::Cow;

        let fonts = super::super::DirectWriteTextSystem::new().unwrap();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!(
                    "../../../../assets/fonts/lilex/Lilex-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!(
                    "../../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!("../../../gpui/test_fonts/GpuiTestBitmap.ttf")),
                Cow::Borrowed(include_bytes!(
                    "../../../gpui/test_fonts/GpuiTestVariable.ttf"
                )),
                Cow::Borrowed(include_bytes!(
                    "../../../gpui/test_fonts/GpuiTestWeightAxis.ttf"
                )),
            ])
            .unwrap();

        for linear_family in [
            "Lilex",
            "IBM Plex Sans",
            "Segoe UI",
            "Arial",
            "Consolas",
            "Courier New",
        ] {
            let id = fonts.font_id(&gpui::font(linear_family)).unwrap();
            let state = fonts.state.read();
            assert!(
                state.fonts[id.0].scales_linearly(),
                "expected {linear_family} to scale linearly"
            );
        }
        for non_linear_family in [
            "GpuiTestBitmap",
            "GpuiTestVariable",
            "GpuiTestWeightAxis",
            "Segoe UI Emoji",
            "Wingdings",
        ] {
            let Ok(id) = fonts.font_id(&gpui::font(non_linear_family)) else {
                continue;
            };
            let state = fonts.state.read();
            assert!(
                !state.fonts[id.0].scales_linearly(),
                "expected {non_linear_family} to be marked non-linear"
            );
        }

        // Cross-size scaling parity for plain linear fonts (`ShapedWords`) AND mixed linear +
        // fallback/emoji (`MultiFontWordCache`).
        let sizes = [11.0f32, 11.0997, 13.5, 16.0, 21.25, 32.0, 48.0];
        let plex = fonts.font_id(&gpui::font("IBM Plex Sans")).unwrap();
        let segoe = fonts.font_id(&gpui::font("Segoe UI")).unwrap();

        for (label, font_id) in [("IBM Plex Sans", plex), ("Segoe UI", segoe)] {
            let text = "Hello, World! To We Yo AVATAR Wafer fi fl";
            for &size in &sizes {
                let runs = [FontRun {
                    font_id,
                    len: text.len(),
                }];
                for pass in 0..2 {
                    let expected = layout_uncached_dwrite(&fonts, text, px(size), &runs);
                    let actual = fonts.layout_line(text, px(size), &runs);
                    assert_layout_matches(
                        &actual,
                        &expected,
                        &format!("plain linear {label} {size}px pass={pass}"),
                    );
                }
            }
            let state = fonts.state.read();
            let buckets = state.fonts[font_id.0].shaped_words.lock().size_bucket_count();
            assert_eq!(buckets, 1, "{label} should share one unit-em ShapedWords bucket");
        }

        // Mixed linear primary + symbol + CJK + color emoji fallback across sizes.
        let emoji_line = "See you at 東京駅 around six, the train leaves at 18:24 🎉";
        let _ = layout_uncached_dwrite(
            &fonts,
            emoji_line,
            px(16.0),
            &[FontRun {
                font_id: plex,
                len: emoji_line.len(),
            }],
        );
        for &size in &sizes {
            let runs = [FontRun {
                font_id: plex,
                len: emoji_line.len(),
            }];
            for pass in 0..3 {
                let expected = layout_uncached_dwrite(&fonts, emoji_line, px(size), &runs);
                let actual = fonts.layout_line(emoji_line, px(size), &runs);
                assert_layout_matches(
                    &actual,
                    &expected,
                    &format!("mixed linear+emoji {size}px pass={pass}"),
                );
            }
        }
        let state = fonts.state.read();
        assert_eq!(
            state.fonts[plex.0].multi_font_words.space_metrics_count(),
            1,
            "linear font should share a single unit-em space_metrics entry across all sizes"
        );
    }

    #[test]
    fn random_cjk_symbol_emoji_lines_match_directwrite_across_fonts() {
        use gpui::PlatformTextSystem as _;

        const WORDS: [&str; 24] = [
            "the", "The", "To", "AVATAR", "office", "A", "n", "123", "18:24", "hello,", "world!",
            "東京駅", "今日は", "오늘은", "公園", "今天", "我们", "✓", "⭐", "→", "😀", "🎉",
            "👍🏽", "👨‍👩‍👧‍👦",
        ];
        const SPACES: [&str; 4] = [" ", " ", "  ", "   "];
        let fonts = super::super::DirectWriteTextSystem::new().unwrap();
        let font_ids = ["Segoe UI", "Arial", "Consolas", "Times New Roman"]
            .map(|f| (f, fonts.font_id(&gpui::font(f)).unwrap()));
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for (family, font_id) in font_ids {
            // Prime served fallback fonts once.
            let prime = WORDS.join(" ");
            let _ = layout_uncached_dwrite(
                &fonts,
                &prime,
                px(14.0),
                &[FontRun {
                    font_id,
                    len: prime.len(),
                }],
            );
            for i in 0..80 {
                let mut text = String::new();
                let count = 1 + (next() as usize % 6);
                for j in 0..count {
                    if j > 0 {
                        text.push_str(SPACES[next() as usize % SPACES.len()]);
                    }
                    text.push_str(WORDS[next() as usize % WORDS.len()]);
                }
                let size = px([11.5, 14.0, 16.0, 21.25][i % 4]);
                let runs = [FontRun {
                    font_id,
                    len: text.len(),
                }];
                for pass in 0..2 {
                    let expected = layout_uncached_dwrite(&fonts, &text, size, &runs);
                    let actual = fonts.layout_line(&text, size, &runs);
                    assert_layout_matches(
                        &actual,
                        &expected,
                        &format!("{family} line={i} pass={pass} {size:?} {text:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn multi_font_cache_stays_bounded_under_zoom_and_word_stream() {
        use gpui::PlatformTextSystem as _;

        let fonts = super::super::DirectWriteTextSystem::new().unwrap();
        let font_id = fonts.font_id(&gpui::font("Segoe UI")).unwrap();
        for step in 0..(MAX_MULTI_FONT_SIZES + 40) {
            let size = px(10.0 + step as f32 * 0.125);
            let text = "0. 今天天气很好 😀 1. 今天天气很好 😀";
            let runs = [FontRun {
                font_id,
                len: text.len(),
            }];
            let _ = fonts.layout_line(text, size, &runs);
        }
        let state = fonts.state.read();
        let cache = state.fonts[font_id.0].multi_font_words.0.read();
        assert!(cache.space_metrics.len() <= MAX_MULTI_SPACE_METRICS);
        assert!(cache.current.text_bytes <= MAX_MULTI_GEN_TEXT_BYTES + MAX_MULTI_WORD_BYTES);
        assert!(cache.previous.text_bytes <= MAX_MULTI_GEN_TEXT_BYTES + MAX_MULTI_WORD_BYTES);
    }
}
