use std::{mem, ops::Range, sync::atomic::Ordering};

use gpui::{
    FontId, FontRun, GlyphId, LineLayout, Pixels, ShapedGlyph, ShapedGlyphs, ShapedRun, point, px,
};
use gpui_util::ResultExt as _;
use smallvec::SmallVec;
use windows::{
    Win32::Graphics::DirectWrite::*,
    core::{BOOL, HSTRING, Interface as _, PCWSTR, Result},
};

use super::{
    DirectWriteComponents, DirectWriteState, FontInfo, LineScratch, StringIndexConverter,
    glyph_utf16_start_indices,
    plain_emoji::{EmojiGlyph, EmojiRanges, emoji_in_plain_text},
    shaped_words::ShapedText,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Script {
    Common,
    Latin,
    Cyrillic,
}

fn script(character: char) -> Option<Script> {
    match character {
        'A'..='Z' | 'a'..='z' | 'À'..='Ö' | 'Ø'..='ö' | 'ø'..='ɏ' => Some(Script::Latin),
        '\u{400}'..='\u{482}' | '\u{48A}'..='\u{52F}' => Some(Script::Cyrillic),
        ' '..='~'
        | '\u{A0}'
        | '£'
        | '§'
        | '«'
        | '°'
        | '±'
        | '·'
        | '»'
        | '×'
        | '÷'
        | '–'
        | '—'
        | '‘'..='‟'
        | '•'
        | '…'
        | '€'
        | '№' => Some(Script::Common),
        _ => None,
    }
}

pub(super) fn is_plain(character: char) -> bool {
    script(character).is_some()
}

pub(super) struct PlainTextAnalyzer {
    analyzer: IDWriteTextAnalyzer2,
    common: Option<DWRITE_SCRIPT_ANALYSIS>,
    latin: Option<DWRITE_SCRIPT_ANALYSIS>,
    cyrillic: Option<DWRITE_SCRIPT_ANALYSIS>,
}

impl PlainTextAnalyzer {
    pub(super) fn new(factory: &IDWriteFactory5) -> Result<Self> {
        // SAFETY: `factory` is a live COM object.
        let analyzer: IDWriteTextAnalyzer2 = unsafe { factory.CreateTextAnalyzer()? }.cast()?;
        let script = |code: &[u8; 4]| {
            (0..512)
                .map(|script| DWRITE_SCRIPT_ANALYSIS {
                    script,
                    shapes: DWRITE_SCRIPT_SHAPES_DEFAULT,
                })
                .map_while(|analysis| {
                    let mut properties = DWRITE_SCRIPT_PROPERTIES::default();
                    // SAFETY: `properties` outlives the call, and an unknown script id is an error.
                    unsafe { analyzer.GetScriptProperties(analysis, &mut properties) }.ok()?;
                    Some((analysis, properties))
                })
                .find(|(_, properties)| properties.isoScriptCode == u32::from_le_bytes(*code))
                .map(|(analysis, _)| analysis)
        };
        let [common, latin, cyrillic] = [b"Zyyy", b"Latn", b"Cyrl"].map(script);
        Ok(Self {
            analyzer,
            common,
            latin,
            cyrillic,
        })
    }

    /// Returns the features that Latin text can get in a locale, or none if there was an error.
    pub(super) fn latin_features(
        &self,
        font_face: &IDWriteFontFace3,
        locale: &HSTRING,
    ) -> Vec<DWRITE_FONT_FEATURE_TAG> {
        /// More than OpenType has registered.
        const MAX_FEATURES: usize = 512;

        let Some(latin) = self.latin else {
            return Vec::new();
        };
        let mut features = vec![DWRITE_FONT_FEATURE_TAG::default(); MAX_FEATURES];
        let mut count = 0;
        // SAFETY: The analyzer, the face and the locale are live, and the out pointers are valid
        // for the call. DirectWrite writes no more tags than `features` has elements.
        let result = unsafe {
            self.analyzer.GetTypographicFeatures(
                font_face,
                latin,
                locale,
                &mut count,
                &mut features,
            )
        };
        features.truncate(result.log_err().map_or(0, |()| count as usize));
        features
    }

    fn nominal_glyphs(&self, text: &[u16], font: &FontInfo, glyphs: &mut [u16]) -> Option<bool> {
        let glyphs = &mut glyphs[..text.len()];
        let mut start = 0;
        while start < text.len() {
            let (mut simple, mut read) = (BOOL::default(), 0);
            // SAFETY: Both pointers cover the rest of `text`: `glyphs` is as long as `text`, and
            // slicing it checks that.
            unsafe {
                self.analyzer.GetTextComplexity(
                    PCWSTR(text[start..].as_ptr()),
                    (text.len() - start) as u32,
                    &font.font_face,
                    &mut simple,
                    &mut read,
                    Some(glyphs[start..].as_mut_ptr()),
                )
            }
            .log_err()?;
            if !simple.as_bool() || read == 0 {
                return Some(false);
            }
            start += read as usize;
        }
        Some(true)
    }
}

const MAX_KEPT_SCRATCH: usize = 8 * 1024;

/// A glyph with its size and offset in pixels.
#[derive(Clone, Copy)]
pub(super) struct PlacedGlyph {
    pub(super) id: u16,
    /// The first UTF-16 unit of its cluster.
    pub(super) start: usize,
    pub(super) advance: f32,
    pub(super) offset: DWRITE_GLYPH_OFFSET,
}

#[derive(Default)]
pub(super) struct PlainTextScratch {
    text: Vec<u16>,
    glyphs: Vec<u16>,
    design_advances: Vec<i32>,
    clusters: Vec<u16>,
    text_properties: Vec<DWRITE_SHAPING_TEXT_PROPERTIES>,
    glyph_properties: Vec<DWRITE_SHAPING_GLYPH_PROPERTIES>,
    advances: Vec<f32>,
    offsets: Vec<DWRITE_GLYPH_OFFSET>,
    glyph_starts: Vec<usize>,
    /// The glyphs of the part of the line that is laid out, with starts relative to that part.
    placed: Vec<PlacedGlyph>,
    after: Vec<PlacedGlyph>,
    index_converter: StringIndexConverter,
    /// Whether a line has text other than words that the font knows.
    pub(super) has_new_text: bool,
}

impl PlainTextScratch {
    fn place_nominal_glyphs(
        &mut self,
        font: &FontInfo,
        font_size: f32,
        range: Range<usize>,
    ) -> Option<()> {
        self.has_new_text = true;
        let count = range.len();
        self.design_advances.resize(count, 0);
        let mut metrics = DWRITE_FONT_METRICS1::default();
        // SAFETY: `glyphs[range]` and `design_advances` both have `count` elements, and `metrics`
        // outlives the call.
        unsafe {
            font.font_face.GetMetrics(&mut metrics);
            font.font_face.GetDesignGlyphAdvances(
                count as u32,
                self.glyphs[range.clone()].as_ptr(),
                self.design_advances.as_mut_ptr(),
                false,
            )
        }
        .log_err()?;
        let scale = font_size / f32::from(metrics.Base.designUnitsPerEm);
        self.placed.clear();
        let glyphs = self.glyphs[range].iter().zip(&self.design_advances);
        self.placed.extend(
            glyphs
                .enumerate()
                .map(|(start, (&id, &advance))| PlacedGlyph {
                    id,
                    start,
                    advance: advance as f32 * scale,
                    offset: Default::default(),
                }),
        );
        Some(())
    }

    /// Shapes a pure-ASCII batch string directly with `IDWriteTextAnalyzer2` (without constructing
    /// an `IDWriteTextLayout`) and returns the placed glyphs plus total advance width.
    pub(super) fn shape_ascii_batch(
        &mut self,
        components: &DirectWriteComponents,
        font: &FontInfo,
        font_size: f32,
        script: Script,
        batch_text: &str,
    ) -> Option<(&[PlacedGlyph], f64)> {
        if !batch_text.is_ascii() || batch_text.is_empty() {
            return None;
        }
        self.text.clear();
        self.text.extend(batch_text.bytes().map(u16::from));
        self.placed.clear();
        let len = self.text.len();
        self.shape_glyphs(components, font, font_size, script, 0..len, 0)?;
        let width: f64 = self.placed.iter().map(|g| f64::from(g.advance)).sum();
        Some((&self.placed, width))
    }

    /// Shapes only the words that the font doesn't know yet.
    fn shape_words(
        &mut self,
        components: &DirectWriteComponents,
        font: &FontInfo,
        font_size: f32,
        script: Script,
        range: Range<usize>,
    ) -> Option<()> {
        self.placed.clear();
        self.after.clear();
        // Another thread can lay out text in this font. Shaping takes less time than waiting.
        let Some(mut words) = font.shaped_words.try_lock() else {
            self.has_new_text = true;
            return self.shape_glyphs(components, font, font_size, script, range, 0);
        };
        let scales_linearly = font.scales_linearly();
        let text = &self.text[range.clone()];
        let part = words.place(
            font_size,
            scales_linearly,
            script,
            text,
            &mut self.placed,
            &mut self.after,
        );
        if part.is_empty() {
            return Some(());
        }
        self.has_new_text = true;
        let first = self.placed.len();
        let part_of_line = range.start + part.start..range.start + part.end;
        self.shape_glyphs(
            components,
            font,
            font_size,
            script,
            part_of_line,
            part.start,
        )?;
        let shaped = ShapedText {
            clusters: &self.clusters,
            properties: &self.text_properties,
            glyphs: &self.placed[first..],
        };
        words.learn(
            font_size,
            scales_linearly,
            script,
            &self.text[range],
            part,
            &shaped,
        );
        self.placed.extend(self.after.drain(..).rev());
        Some(())
    }

    /// Appends the glyphs of a text to `placed`, with starts from `first_start` on.
    fn shape_glyphs(
        &mut self,
        components: &DirectWriteComponents,
        font: &FontInfo,
        font_size: f32,
        script: Script,
        range: Range<usize>,
        first_start: usize,
    ) -> Option<()> {
        let analyzer = &components.plain_text;
        let locale = font.shaping_locale(components);
        let script = match script {
            Script::Latin => analyzer.latin.as_ref()?,
            Script::Cyrillic => analyzer.cyrillic.as_ref()?,
            Script::Common => analyzer.common.as_ref()?,
        };
        let text = &self.text[range];
        let capacity = text.len() * 3 / 2 + 16;
        self.clusters.resize(text.len(), 0);
        self.text_properties.resize(text.len(), Default::default());
        self.glyph_properties.resize(capacity, Default::default());
        let first = self.text.len();
        self.glyphs.resize(first + capacity, 0);
        let glyphs = &mut self.glyphs[first..];
        let mut count = 0;
        // SAFETY: `clusters` and `text_properties` have an element for each UTF-16 unit of `text`,
        // `glyphs` and `glyph_properties` have `capacity` elements. DirectWrite returns an error
        // instead of writing more glyphs than that.
        unsafe {
            analyzer.analyzer.GetGlyphs(
                PCWSTR(text.as_ptr()),
                text.len() as u32,
                &font.font_face,
                false,
                false,
                script,
                locale,
                None,
                None,
                None,
                0,
                capacity as u32,
                self.clusters.as_mut_ptr(),
                self.text_properties.as_mut_ptr(),
                glyphs.as_mut_ptr(),
                self.glyph_properties.as_mut_ptr(),
                &mut count,
            )
        }
        .log_err()?;
        self.advances.resize(count as usize, 0.0);
        self.offsets.resize(count as usize, Default::default());
        // SAFETY: The inputs are the ones that `GetGlyphs` filled for the same text, and `advances`
        // and `offsets` have an element for each of its `count` glyphs.
        unsafe {
            analyzer.analyzer.GetGlyphPlacements(
                PCWSTR(text.as_ptr()),
                self.clusters.as_ptr(),
                self.text_properties.as_mut_ptr(),
                text.len() as u32,
                glyphs.as_ptr(),
                self.glyph_properties.as_ptr(),
                count,
                &font.font_face,
                font_size,
                false,
                false,
                script,
                locale,
                None,
                None,
                0,
                self.advances.as_mut_ptr(),
                self.offsets.as_mut_ptr(),
            )
        }
        .log_err()?;
        glyph_utf16_start_indices(&self.clusters, count as usize, &mut self.glyph_starts);
        self.placed
            .extend((0..count as usize).map(|index| PlacedGlyph {
                id: glyphs[index],
                start: first_start + self.glyph_starts[index],
                advance: self.advances[index],
                offset: self.offsets[index],
            }));
        Some(())
    }
}

/// A part of a line in one style.
struct StyledRun {
    font_id: FontId,
    range: Range<usize>,
    size: f32,
    glyphs: Glyphs,
}

enum Glyphs {
    /// Each character has the glyph that the font maps it to.
    Nominal,
    Shaped,
    Emoji {
        /// Emoji in one font, as a range of [`LineEmoji`].
        emoji: Range<usize>,
        /// Whether each of them is a single UTF-16 unit, such as `⭐`. DirectWrite doesn't shape
        /// such text.
        nominal: bool,
    },
}

/// An emoji of a line and its first UTF-16 unit.
type LineEmoji = SmallVec<[(EmojiGlyph, usize); 4]>;

/// Adds a part of a line that has no emoji and starts at a UTF-16 unit. Returns its end.
fn push_plain(
    styled: &mut SmallVec<[StyledRun; 8]>,
    font_id: FontId,
    size: f32,
    start: usize,
    text: &str,
) -> usize {
    let end = start + text.chars().count();
    if end > start {
        styled.push(StyledRun {
            font_id,
            range: start..end,
            size,
            glyphs: Glyphs::Shaped,
        });
    }
    end
}

/// Adds the emoji of a line with this index.
fn push_emoji(
    styled: &mut SmallVec<[StyledRun; 8]>,
    font_id: FontId,
    size: f32,
    range: Range<usize>,
    index: usize,
) {
    let is_nominal = range.len() == 1;
    // The parts of a line in different styles that touch have different sizes.
    if let Some(last) = styled.last_mut()
        && let Glyphs::Emoji { emoji, nominal } = &mut last.glyphs
        && (last.font_id, last.size) == (font_id, size)
    {
        last.range.end = range.end;
        emoji.end += 1;
        *nominal &= is_nominal;
        return;
    }
    styled.push(StyledRun {
        font_id,
        range,
        size,
        glyphs: Glyphs::Emoji {
            emoji: index..index + 1,
            nominal: is_nominal,
        },
    });
}

impl DirectWriteState {
    pub(super) fn layout_plain_text(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> Option<LineLayout> {
        if font_runs.iter().map(|run| run.len).sum::<usize>() != text.len()
            || !font_runs.iter().all(|run| {
                self.fonts[run.font_id.0]
                    .draws_own_face
                    .load(Ordering::Relaxed)
            })
        {
            scratch.plain_text.has_new_text = true;
            return None;
        }
        let layout = self.layout_plain_text_with(components, scratch, text, font_size, font_runs);
        let scratch = &mut scratch.plain_text;
        scratch.has_new_text |= layout.is_none();
        if scratch.text.capacity() > MAX_KEPT_SCRATCH {
            *scratch = PlainTextScratch {
                has_new_text: scratch.has_new_text,
                ..Default::default()
            };
        }
        layout
    }

    fn layout_plain_text_with(
        &self,
        components: &DirectWriteComponents,
        scratch: &mut LineScratch,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> Option<LineLayout> {
        let units = &mut scratch.plain_text.text;
        units.clear();
        let mut emoji_ranges = EmojiRanges::new();
        for character in text.chars() {
            if script(character).is_none() {
                emoji_ranges = emoji_in_plain_text(text)?;
                units.clear();
                units.extend(text.encode_utf16());
                break;
            }
            units.push(character as u16);
        }
        if !self.needs_no_typography(text, font_runs, !emoji_ranges.is_empty()) {
            return None;
        }
        let mut styled = SmallVec::<[StyledRun; 8]>::new();
        let mut size = font_size.as_f32();
        let mut next_size = size.next_up();
        let mut utf8_start = 0;
        let mut start = 0;
        let mut emoji = LineEmoji::new();
        for (index, run) in font_runs.iter().enumerate() {
            if run.len == 0 && index > 0 {
                continue;
            }
            if index > 0 {
                mem::swap(&mut size, &mut next_size);
            }
            let font_id = run.font_id;
            let utf8_end = utf8_start + run.len;
            while let Some(range) = emoji_ranges.get(emoji.len())
                && range.start < utf8_end
            {
                let cluster = &text[range.clone()];
                let glyph = self.emoji_glyph(components, scratch, cluster, size, font_id)?;
                let plain = utf8_start..range.start;
                start = push_plain(&mut styled, font_id, size, start, &text[plain]);
                let end = start + cluster.encode_utf16().count();
                push_emoji(&mut styled, glyph.font_id, size, start..end, emoji.len());
                emoji.push((glyph, start));
                start = end;
                utf8_start = range.end;
            }
            start = push_plain(
                &mut styled,
                font_id,
                size,
                start,
                // Nothing, if the last emoji goes on in the next style.
                text.get(utf8_start..utf8_end)?,
            );
            utf8_start = utf8_end;
        }
        let scratch = &mut scratch.plain_text;
        scratch.index_converter.reset(text);
        scratch.glyphs.clear();
        scratch.glyphs.resize(scratch.text.len(), 0);
        for run in &mut styled {
            if matches!(run.glyphs, Glyphs::Shaped)
                && components.plain_text.nominal_glyphs(
                    &scratch.text[run.range.clone()],
                    &self.fonts[run.font_id.0],
                    &mut scratch.glyphs[run.range.clone()],
                )?
            {
                run.glyphs = Glyphs::Nominal;
            }
        }
        let spaces = [' ', '\u{A0}'].map(|space| space as u16);
        let last = scratch.text.iter().rposition(|unit| !spaces.contains(unit));
        let trailing = last.map_or(0, |last| last + 1);

        let mut scripts = SmallVec::<[(usize, Script); 8]>::new();
        let mut analyzed_end = 0;
        let mut runs = Vec::with_capacity(styled.len());
        let mut origin = 0.0;
        let mut width = 0.0f32;
        for (index, run) in styled.iter().enumerate() {
            let font_id = run.font_id;
            let font = &self.fonts[font_id.0];
            let mut start = run.range.start;
            if let Glyphs::Emoji { emoji: run, .. } = &run.glyphs {
                let mut advance = 0.0;
                let glyphs = emoji[run.clone()].iter().map(|(glyph, start)| {
                    let x = origin + advance + glyph.offset.x.as_f32();
                    advance += glyph.advance;
                    ShapedGlyph {
                        id: glyph.id,
                        position: point(px(x), glyph.offset.y),
                        index: scratch.index_converter.utf8_ix_for_utf16_ix(*start),
                        is_emoji: true,
                    }
                });
                let glyphs = glyphs.collect();
                origin += advance;
                width = width.max(origin);
                runs.push(ShapedRun { font_id, glyphs });
                continue;
            }
            let is_shaped = |run: &StyledRun| matches!(run.glyphs, Glyphs::Shaped);
            if is_shaped(run) && start >= analyzed_end {
                // Punctuation after an emoji that DirectWrite shapes takes the script of the text
                // before the emoji.
                let shaped = styled[index..].iter().take_while(|run| match run.glyphs {
                    Glyphs::Nominal => false,
                    Glyphs::Shaped => true,
                    Glyphs::Emoji { nominal, .. } => !nominal,
                });
                analyzed_end = shaped.last()?.range.end;
                scripts.clear();
                for (offset, &unit) in scratch.text[start..analyzed_end].iter().enumerate() {
                    let script = char::from_u32(u32::from(unit)).and_then(script);
                    if let Some(script) = script
                        && script != Script::Common
                        && scripts
                            .last()
                            .is_none_or(|(_, previous)| *previous != script)
                    {
                        scripts.push((start + offset, script));
                    }
                }
            }
            while start < run.range.end {
                let mut end = run.range.end;
                if !is_shaped(run) {
                    scratch.place_nominal_glyphs(font, run.size, start..end)?;
                } else {
                    let next = scripts.partition_point(|(at, _)| *at <= start).max(1);
                    let script = scripts
                        .get(next - 1)
                        .map_or(Script::Common, |(_, script)| *script);
                    end = scripts.get(next).map_or(end, |(at, _)| end.min(*at));
                    scratch.shape_words(components, font, run.size, script, start..end)?;
                }
                let placed = scratch.placed.as_slice();
                if placed.iter().any(|glyph| {
                    glyph.id == 0 || font.face_info.is_color_glyph(GlyphId(u32::from(glyph.id)))
                }) {
                    return None;
                }

                let converter = &scratch.index_converter;
                let split = if start < trailing {
                    placed.partition_point(|glyph| start + glyph.start < trailing)
                } else {
                    placed.len()
                };
                for part in [&placed[..split], &placed[split..]] {
                    if part.is_empty() {
                        continue;
                    }
                    let mut advance = 0.0;
                    let glyphs: ShapedGlyphs = part
                        .iter()
                        .map(|glyph| {
                            let x = origin + advance + glyph.offset.advanceOffset;
                            advance += glyph.advance;
                            ShapedGlyph {
                                id: GlyphId(u32::from(glyph.id)),
                                position: point(px(x), px(-glyph.offset.ascenderOffset)),
                                index: converter.utf8_ix_for_utf16_ix(start + glyph.start),
                                is_emoji: false,
                            }
                        })
                        .collect();
                    origin += advance;
                    width = width.max(origin);
                    runs.push(ShapedRun { font_id, glyphs });
                }
                start = end;
            }
        }

        let (ascent, descent) = self.ascent_and_descent(font_size, font_runs);
        Some(LineLayout {
            font_size,
            width: px(width),
            ascent,
            descent,
            runs,
            len: text.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{borrow::Cow, sync::atomic::Ordering};

    use anyhow::Result;
    use gpui::{Font, FontId, FontRun, FontWeight, LineLayout, PlatformTextSystem, px};

    use super::{super::DirectWriteTextSystem, LineScratch};

    fn text_system() -> Result<(DirectWriteTextSystem, Vec<FontId>)> {
        let fonts = DirectWriteTextSystem::new()?;
        fonts.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../../../assets/fonts/lilex/Lilex-Regular.ttf"
        ))])?;
        let bold = Font {
            weight: FontWeight::BOLD,
            ..gpui::font("Lilex")
        };
        let font_ids = ["Segoe UI", "Arial", "Consolas", "Courier New", "Lilex"]
            .map(gpui::font)
            .iter()
            .chain([&bold])
            .map(|font| fonts.font_id(font))
            .collect::<Result<_>>()?;
        Ok((fonts, font_ids))
    }

    fn layouts(
        fonts: &DirectWriteTextSystem,
        text: &str,
        font_size: f32,
        font_runs: &[FontRun],
    ) -> (LineLayout, Option<LineLayout>) {
        for font in &fonts.state.read().fonts {
            font.draws_own_face.store(false, Ordering::Relaxed);
        }
        let expected = fonts.layout_line(text, px(font_size), font_runs);
        let state = fonts.state.read();
        let mut scratch = LineScratch::default();
        let plain = state.layout_plain_text(
            &fonts.components,
            &mut scratch,
            text,
            px(font_size),
            font_runs,
        );
        (expected, plain)
    }

    #[test]
    fn plain_lines_match_the_lines_of_a_text_layout() -> Result<()> {
        let (fonts, font_ids) = text_system()?;
        for text in [
            "a",
            "The quick brown fox jumps over the lazy dog",
            "office waffle fjord, \"AVATAR\" -> != 0123 Te To",
            "Zażółć gęślą jaźń ŁÓDŹ",
            "Съешь ещё этих мягких булок, ТУ ГА",
            "Привет, Hello! 10:30 (утро) — «Yes», AV",
            "WAVA  ",
            "Да\u{A0}",
        ] {
            for (index, &font_id) in font_ids.iter().enumerate() {
                let len = text.len();
                let whole = [FontRun { font_id, len }];
                let words = text
                    .split_inclusive(' ')
                    .enumerate()
                    .map(|(word, part)| FontRun {
                        font_id: font_ids[(index + word) % font_ids.len()],
                        len: part.len(),
                    })
                    .collect::<Vec<_>>();
                for font_runs in [&whole[..], &words] {
                    for font_size in [14.0, 11.5] {
                        let (expected, plain) = layouts(&fonts, text, font_size, font_runs);
                        let plain = plain.map(|layout| format!("{layout:?}"));
                        assert_eq!(plain, Some(format!("{expected:?}")), "{text:?}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn known_words_give_the_lines_of_a_text_layout() -> Result<()> {
        let (fonts, font_ids) = text_system()?;
        let lines = [
            "The office AVATAR, To me",
            "To the office: AVATAR A n A",
            "  To  me To  A ",
            "n A n The 1 office",
            "Да, To me ТУ ГА да The ГА ТУ",
            "ТУ ГА: да ТУ  ГА",
        ];
        let mut scratch = LineScratch::default();
        for round in 0..4 {
            for font_id in &font_ids {
                for font_size in [14.0, 11.5] {
                    for text in lines {
                        let len = text.len();
                        let font_runs = [FontRun {
                            font_id: *font_id,
                            len,
                        }];
                        let (expected, _) = layouts(&fonts, text, font_size, &font_runs);
                        let plain = fonts.state.read().layout_plain_text(
                            &fonts.components,
                            &mut scratch,
                            text,
                            px(font_size),
                            &font_runs,
                        );
                        let plain = plain.map(|layout| format!("{layout:?}"));
                        assert_eq!(plain, Some(format!("{expected:?}")), "{text:?}, {round}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn known_words_with_letters_in_color_use_a_text_layout() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        fonts.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../../gpui/test_fonts/GpuiTestColor.ttf"
        ))])?;
        let font_id = fonts.font_id(&gpui::font("GpuiTestColor"))?;
        let font_runs = [FontRun { font_id, len: 2 }];
        for _ in 0..4 {
            let (expected, plain) = layouts(&fonts, "AA", 14.0, &font_runs);
            assert!(expected.runs[0].glyphs.iter().all(|glyph| glyph.is_emoji));
            assert!(plain.is_none());
        }
        Ok(())
    }

    #[test]
    fn lines_in_symbol_fonts_use_a_text_layout() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let text = "ab9: ";
        for family in ["Symbol", "Webdings", "Wingdings"] {
            let font_id = fonts.font_id(&gpui::font(family))?;
            let len = text.len();
            let (_, plain) = layouts(&fonts, text, 14.0, &[FontRun { font_id, len }]);
            assert!(plain.is_none(), "{family}");
        }
        Ok(())
    }

    #[test]
    fn neutral_characters_join_the_script_that_directwrite_gives_them() -> Result<()> {
        let (fonts, font_ids) = text_system()?;
        let [segoe, arial] = [font_ids[0], font_ids[1]];
        for (first, second) in [
            ("ab", " ГА"),
            ("AB", " ГА"),
            ("аб", "/5 To"),
            ("AV", "/5 ГА To"),
        ] {
            let text = format!("{first}{second}");
            let font_runs = [(segoe, first), (arial, second)].map(|(font_id, part)| FontRun {
                font_id,
                len: part.len(),
            });
            let (expected, plain) = layouts(&fonts, &text, 14.0, &font_runs);
            let plain = plain.map(|layout| format!("{layout:?}"));
            assert_eq!(plain, Some(format!("{expected:?}")), "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn other_lines_use_a_text_layout() -> Result<()> {
        let (fonts, font_ids) = text_system()?;
        for text in [
            "a\tb",
            "a\nb",
            "a\u{200B}b",
            "e\u{301}",
            "שלום",
            "سلام",
            "日本",
            "ok 1\u{fe0f}\u{20e3}",
            "ok →",
        ] {
            let len = text.len();
            let font_id = font_ids[0];
            let (_, plain) = layouts(&fonts, text, 14.0, &[FontRun { font_id, len }]);
            assert!(plain.is_none(), "{text:?}");
        }
        Ok(())
    }
}
