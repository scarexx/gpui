//! Layouts without a typography. DirectWrite lays simple text out several times faster without
//! one, and most of the text of an app is simple.

use std::{cell::Cell, iter, ptr, slice};

use gpui::{FontId, FontRun};
use gpui_util::ResultExt as _;
use windows::{Win32::Graphics::DirectWrite::*, core::BOOL};

use super::{DEFAULT_FEATURES, DirectWriteState, FontInfo};

impl DirectWriteState {
    /// Whether DirectWrite shapes a line the same without the typographies of its fonts.
    ///
    /// The whole line decides, because punctuation takes the script of the text around it.
    ///
    /// `emoji_need_none` tells whether that is known for the fonts of its emoji.
    pub(super) fn needs_no_typography(
        &self,
        text: &str,
        font_runs: &[FontRun],
        emoji_need_none: bool,
    ) -> bool {
        text.chars()
            .all(|character| is_simple(character) || emoji_need_none && is_in_emoji(character))
            && font_runs
                .iter()
                .all(|run| self.simple_text_needs_no_typography(run.font_id))
    }

    pub(super) fn simple_text_needs_no_typography_for(&self, font_id: FontId) -> bool {
        self.simple_text_needs_no_typography(font_id)
    }

    fn simple_text_needs_no_typography(&self, font_id: FontId) -> bool {
        let font = &self.fonts[font_id.0];
        *font.simple_text_needs_no_typography.get_or_init(|| {
            // The features also apply to glyphs from the fallback fonts.
            font.fallbacks.is_none()
                && has_default_features(font)
                && !has_unapplied_features(&font.font_face)
        })
    }
}

/// Whether the typography of a font has only the features every font gets.
pub(super) fn has_default_features(font: &FontInfo) -> bool {
    // SAFETY: The typography is a live COM object and the index is below its feature count.
    unsafe {
        let count = font.features.GetFontFeatureCount();
        count as usize == DEFAULT_FEATURES.len()
            && (0..count).all(|index| {
                font.features
                    .GetFontFeature(index)
                    .log_err()
                    .is_some_and(|feature| feature.parameter == 1)
            })
    }
}

/// Whether a character belongs to Latin, Greek, Cyrillic, Armenian, Chinese or Japanese text or
/// is a symbol.
///
/// Without a typography, DirectWrite shapes such text with the default features, except for
/// [`UNAPPLIED_FEATURES`]. It leaves out more in other scripts, such as `kern` and `mark` in
/// Hangul and `clig` in Arabic.
///
/// It also keeps the advances of letters that a font's `GDEF` table calls marks, such as `Ɓ` in
/// Courier New. A typography removes them, so that the next letter overlaps.
pub(super) fn is_simple(character: char) -> bool {
    matches!(
        character,
        '\0'..='\u{58F}' // Latin, Greek, Cyrillic and Armenian
            | '\u{1E00}'..='\u{2BFF}' // Latin and Greek Extended, punctuation and symbols
            | '\u{2E00}'..='\u{312F}' // CJK radicals and punctuation, kana and Bopomofo
            | '\u{3190}'..='\u{31FF}' // CJK strokes and kana extensions
            | '\u{3300}'..='\u{9FFF}' // CJK ideographs
            | '\u{FF00}'..='\u{FF9F}' // Fullwidth Latin and halfwidth kana
    )
}

/// Whether a character that isn't simple is only used in emoji.
fn is_in_emoji(character: char) -> bool {
    matches!(
        character,
        '\u{FE0E}' | '\u{FE0F}' // Presentation selectors
            | '\u{1F000}'..='\u{1FAFF}'
            | '\u{E0020}'..='\u{E007F}' // Tags of regional flags
    )
}

/// The features of each table that DirectWrite applies to simple text only in a layout with a
/// typography. Bahnschrift, for example, raises a hyphen between capitals with `calt` in `GPOS`.
const UNAPPLIED_FEATURES: [([u8; 4], &[[u8; 4]]); 2] = [
    (
        *b"GSUB",
        &[
            *b"rclt", *b"curs", *b"abvm", *b"blwm", *b"kern", *b"mark", *b"mkmk", *b"dist",
        ],
    ),
    (
        *b"GPOS",
        &[
            *b"rclt", *b"curs", *b"abvm", *b"blwm", *b"ccmp", *b"locl", *b"rlig", *b"rvrn",
            *b"calt", *b"clig", *b"liga",
        ],
    ),
];

/// Whether a face has any [`UNAPPLIED_FEATURES`]. A table that can't be read counts as having
/// them.
pub(super) fn has_unapplied_features(font_face: &IDWriteFontFace3) -> bool {
    UNAPPLIED_FEATURES.into_iter().any(|(tag, unapplied)| {
        with_table(font_face, tag, |table| {
            table.is_none_or(|table| table_has_features(table, unapplied, true).unwrap_or(true))
        })
        .unwrap_or(false)
    })
}

/// Whether a face has a feature that some text gets by default, or a table that can't be read.
/// Without one, a typography with the default features changes nothing in any script.
pub(super) fn has_default_features_in_any_script(font_face: &IDWriteFontFace3) -> bool {
    let features = UNAPPLIED_FEATURES.map(|(_, features)| features).concat();
    [*b"GSUB", *b"GPOS"].into_iter().any(|tag| {
        with_table(font_face, tag, |table| {
            table.is_none_or(|table| table_has_features(table, &features, false).unwrap_or(true))
        })
        .unwrap_or(false)
    })
}

/// Calls `read` with a table of a face, or with `None` if reading it failed. Returns `None` if the
/// face lacks the table.
fn with_table<R>(
    font_face: &IDWriteFontFace3,
    tag: [u8; 4],
    read: impl FnOnce(Option<&[u8]>) -> R,
) -> Option<R> {
    let (mut data, mut context) = (ptr::null_mut(), ptr::null_mut());
    let (mut size, mut exists) = (0, BOOL::default());
    // SAFETY: The out pointers are valid for the duration of the call.
    let result = unsafe {
        font_face.TryGetFontTable(
            u32::from_le_bytes(tag),
            &mut data,
            &mut size,
            &mut context,
            &mut exists,
        )
    };
    if result.log_err().is_none() {
        return Some(read(None));
    }
    if !exists.as_bool() {
        return None;
    }
    let table = if data.is_null() {
        &[]
    } else {
        // SAFETY: DirectWrite keeps the `size` bytes at `data` alive until the release below.
        unsafe { slice::from_raw_parts(data.cast::<u8>(), size as usize) }
    };
    let value = read(Some(table));
    // SAFETY: `context` came from the call above and is released once, after the last use of
    // `table`.
    unsafe { font_face.ReleaseFontTable(context) };
    Some(value)
}

/// Whether a `GSUB` or `GPOS` table has one of `wanted` or a required feature in a script, or
/// `None` if the table is malformed.
///
/// `except_arabic` leaves Arabic out, whose text always gets the typography. Segoe UI, Arial and
/// other fonts of Windows have `rclt` only there.
fn table_has_features(table: &[u8], wanted: &[[u8; 4]], except_arabic: bool) -> Option<bool> {
    const NO_REQUIRED_FEATURE: usize = 0xFFFF;

    // The largest tables take 2,000 reads. Overlapping records could take billions.
    let reads_left = Cell::new(u16::MAX);
    let read = |offset: usize| {
        reads_left.set(reads_left.get().checked_sub(1)?);
        let bytes = table.get(offset..offset + 2)?;
        Some(usize::from(u16::from_be_bytes([bytes[0], bytes[1]])))
    };
    let tag = |offset: usize| table.get(offset..offset + 4);

    let scripts = read(4).filter(|&offset| offset != 0)?;
    let features = read(6).filter(|&offset| offset != 0)?;
    for script_index in 0..read(scripts)? {
        let record = scripts + 2 + 6 * script_index;
        if except_arabic && tag(record)? == b"arab" {
            continue;
        }
        let script = scripts + read(record + 4)?;
        let languages = (0..read(script + 2)?).map(|index| script + 8 + 6 * index);
        for language in iter::once(script).chain(languages) {
            let language = match read(language)? {
                // The script has no default language.
                0 => continue,
                offset => script + offset,
            };
            if read(language + 2)? != NO_REQUIRED_FEATURE {
                return Some(true);
            }
            for index in 0..read(language + 4)? {
                let feature = read(language + 6 + 2 * index)?;
                let feature = tag(features + 2 + 6 * feature)?;
                if wanted.iter().any(|wanted| wanted == feature) {
                    return Some(true);
                }
            }
        }
    }
    Some(false)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use anyhow::Result;
    use gpui::{Font, FontFallbacks, FontFeatures, FontRun, PlatformTextSystem, px};

    use super::{super::DirectWriteTextSystem, is_simple, table_has_features, with_table};

    #[test]
    fn simple_text_leaves_out_scripts_that_need_a_typography() {
        for simple in ['a', 'ł', 'я', 'Ω', 'Ա', 'ế', '—', '中', 'か', 'ア', '，'] {
            assert!(is_simple(simple), "{simple}");
        }
        for complex in ['ש', 'ب', 'न', 'ท', 'ᄀ', 'ㄱ', '한', '\u{FE0F}', '👋'] {
            assert!(!is_simple(complex), "{complex}");
        }
    }

    /// Fails if simple text gets a typography, as long as Courier New calls `Ɓ` a mark.
    #[test]
    fn letters_that_a_font_calls_marks_keep_their_advances() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let font_id = fonts.font_id(&gpui::font("Courier New"))?;
        let width = |text: &str| {
            let len = text.len();
            fonts
                .layout_line(text, px(16.), &[FontRun { font_id, len }])
                .width
        };
        assert_eq!(width("Ɓa"), width("Ba"));
        Ok(())
    }

    #[test]
    fn simple_text_needs_features_that_directwrite_does_not_apply() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        fonts.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../../gpui/test_fonts/GpuiTestFeatures.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../../../assets/fonts/lilex/Lilex-Regular.ttf"
            )),
        ])?;
        let consolas = gpui::font("Consolas");
        let with_features = |features: &[(&str, u32)]| -> Result<Font> {
            let features = features
                .iter()
                .map(|&(tag, value)| Ok((tag.parse()?, value)));
            Ok(Font {
                features: FontFeatures::new(features.collect::<Result<Vec<_>>>()?),
                ..consolas.clone()
            })
        };
        for (font, expected) in [
            (consolas.clone(), true),
            // This one has `rclt`, but only for Arabic.
            (gpui::font("Segoe UI"), true),
            (gpui::font("Lilex"), true),
            (gpui::font("GpuiTestFeatures"), false),
            (with_features(&[("ss01", 1)])?, false),
            (with_features(&[("calt", 0)])?, false),
            (
                Font {
                    fallbacks: Some(FontFallbacks::from_fonts(vec!["GpuiTestFeatures".into()])),
                    ..consolas.clone()
                },
                false,
            ),
        ] {
            let font_id = fonts.font_id(&font)?;
            let state = fonts.state.read();
            assert_eq!(
                state.simple_text_needs_no_typography(font_id),
                expected,
                "{font:?}"
            );
        }

        let font_id = fonts.font_id(&gpui::font("Lilex"))?;
        let state = fonts.state.read();
        with_table(&state.fonts[font_id.0].font_face, *b"GSUB", |table| {
            let table = table.unwrap();
            assert_eq!(table_has_features(table, &[*b"zero"], true), Some(true));
            assert_eq!(table_has_features(table, &[*b"rclt"], true), Some(false));
            let feature_list = usize::from(u16::from_be_bytes([table[6], table[7]]));
            for len in 0..feature_list {
                let table = &table[..len];
                assert_eq!(table_has_features(table, &[*b"rclt"], true), None, "{len}");
            }
        })
        .unwrap();
        Ok(())
    }

    /// A layout with a feature of its own always has a typography, so this finds what DirectWrite
    /// leaves out without one. No test font has `zzzz`.
    fn assert_default_features_apply(
        fonts: &DirectWriteTextSystem,
        family: &'static str,
        text: &str,
        context: &str,
    ) -> Result<()> {
        let own_feature = FontFeatures::new([("zzzz".parse()?, 1)]);
        let font_id = |features| {
            fonts.font_id(&Font {
                features,
                ..gpui::font(family)
            })
        };
        let ids = [font_id(FontFeatures::default())?, font_id(own_feature)?];
        let [without_typography, with_typography] = ids.map(|font_id| {
            let len = text.len();
            let line = fonts.layout_line(text, px(16.), &[FontRun { font_id, len }]);
            assert!(line.width > px(0.), "{family}, {text:?}, {context}");
            let runs = line.runs.into_iter().map(|run| {
                // Both fonts have the same face, and a run can name either.
                let fallback = (!ids.contains(&run.font_id)).then_some(run.font_id);
                let glyphs = run.glyphs.into_iter();
                let glyphs = glyphs.map(|glyph| (glyph.index, glyph.id, glyph.position));
                (fallback, glyphs.collect::<Vec<_>>())
            });
            (line.width, runs.collect::<Vec<_>>())
        });
        assert_eq!(
            without_typography, with_typography,
            "{family}, {text:?}, {context}"
        );
        Ok(())
    }

    #[test]
    fn default_features_apply_to_every_script() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        fonts.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../../../assets/fonts/lilex/Lilex-Regular.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"
            )),
        ])?;
        for family in ["Lilex", "IBM Plex Sans", "Segoe UI", "Consolas"] {
            for text in [
                "office waffle fjord, \"AVATAR\" -> != 0123",
                "Zażółć e\u{301} x\u{304}",
                "Съешь ещё этих булок, ТУ",
                "Ξεσκεπάζω την ψυχοφθόρα",
                "今天天气「很好」、テキスト",
                "한국어. 문장, 「가」 AV",
                "שָׁלוֹם עולם",
                "السَّلامُ عليكم",
                "नमस्ते क्षत्रिय",
                "สวัสดีครับ ที่นี่",
                "ok 😀⭐ 1\u{fe0f}\u{20e3}",
            ] {
                assert_default_features_apply(&fonts, family, text, "")?;
            }
        }
        Ok(())
    }

    #[test]
    fn default_features_apply_from_either_table() -> Result<()> {
        let substitution = "ss01";
        let positioning = "kern";
        let default_features = [
            "ccmp", "locl", "rlig", "rvrn", "calt", "clig", "liga", "rclt", "kern", "mark", "mkmk",
            "curs", "dist", "abvm", "blwm",
        ];
        let latin = default_features
            .into_iter()
            .flat_map(|tag| [('a', substitution, tag), ('a', positioning, tag)]);
        // Hangul and Arabic, where DirectWrite leaves out features that it applies to Latin.
        let others = ['\u{ac00}', '\u{628}'].map(|first| (first, substitution, substitution));
        for (first, old, new) in latin.chain(others) {
            let fonts = DirectWriteTextSystem::new()?;
            fonts.add_fonts(vec![Cow::Owned(features_font(first, old, new))])?;
            let text = (first..).take(22).collect::<String>();
            let context = format!("{old} renamed to {new}");
            assert_default_features_apply(&fonts, "GpuiTestFeatures", &text, &context)?;
        }
        Ok(())
    }

    /// Returns `GpuiTestFeatures` with its letters moved to the characters from `first` on, `old`
    /// renamed to `new`, and none of the other features that make each layout use a typography.
    fn features_font(first: char, old: &str, new: &str) -> Vec<u8> {
        let mut font = include_bytes!("../../../gpui/test_fonts/GpuiTestFeatures.ttf").to_vec();
        let mut replace = |old: &[u8], new: &[u8]| {
            let starts = (0..font.len()).filter(|&start| font[start..].starts_with(old));
            let starts = starts.collect::<Vec<_>>();
            assert!(!starts.is_empty());
            for start in starts {
                font[start..start + old.len()].copy_from_slice(new);
            }
        };
        // The ends, starts and glyph offsets of the segments in the `cmap` table, which maps the
        // 22 letters to the glyphs from 2 on.
        let segments = |first: u16| {
            let (last, glyphs) = (first + 21, 2u16.wrapping_sub(first));
            [0x20, last, 0xFFFF, 0, 0x20, first, 0xFFFF, 0xFFE1, glyphs]
                .map(u16::to_be_bytes)
                .concat()
        };
        replace(&segments('a' as u16), &segments(first as u16));
        for (index, tag) in ["rclt", "curs", "abvm", "blwm"].into_iter().enumerate() {
            replace(tag.as_bytes(), format!("ss1{index}").as_bytes());
        }
        replace(old.as_bytes(), new.as_bytes());
        font
    }
}
