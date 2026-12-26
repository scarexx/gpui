use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    io::Write as _,
};

use anyhow::{Context as _, Result};
use gpui::{
    ColorBitmapSupport, ColorGlyphSupport, ColorSvgSupport, ColrSupport, DevicePixels, Font,
    FontFaceInfo, FontRun, GlyphId, PlatformTextSystem as _, RenderGlyphParams, point, px,
};

use super::{CosmicTextSystem, PendingGlyph};

fn render_params(
    font_id: gpui::FontId,
    glyph_id: GlyphId,
    font_size: f32,
    scale_factor: f32,
) -> RenderGlyphParams {
    RenderGlyphParams {
        font_id,
        glyph_id,
        font_size: px(font_size),
        subpixel_variant: point(0, 0),
        scale_factor,
        is_emoji: true,
        subpixel_rendering: false,
        dilation: 0,
    }
}

fn distinct_rgba_count(bgra: &[u8]) -> usize {
    let (pixels, _) = bgra.as_chunks::<4>();
    pixels
        .iter()
        .filter(|pixel| pixel[3] > 0)
        .copied()
        .collect::<BTreeSet<_>>()
        .len()
}

fn gzip_compress(data: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(data).unwrap();
    encoder.finish().unwrap()
}

/// Builds a minimal valid TrueType font with blank `glyf` outlines and an OpenType `SVG ` table.
///
/// `chars` maps each BMP character to a glyph ID (starting at 1), and `svg_records` defines
/// `(start_glyph_id, end_glyph_id, document_bytes)`.
fn build_svg_test_font(family: &str, chars: &[char], svg_records: &[(u16, u16, &[u8])]) -> Vec<u8> {
    fn pad4(bytes: &mut Vec<u8>) {
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
    }

    fn checksum(bytes: &[u8]) -> u32 {
        let mut sum = 0u32;
        for chunk in bytes.chunks(4) {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            sum = sum.wrapping_add(u32::from_be_bytes(word));
        }
        sum
    }

    let num_glyphs = (1 + chars.len()) as u16;
    let mut tables: BTreeMap<[u8; 4], Vec<u8>> = BTreeMap::new();

    // head (54 bytes)
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head[36..38].copy_from_slice(&0i16.to_be_bytes()); // xMin
    head[38..40].copy_from_slice(&(-200i16).to_be_bytes()); // yMin
    head[40..42].copy_from_slice(&1000i16.to_be_bytes()); // xMax
    head[42..44].copy_from_slice(&800i16.to_be_bytes()); // yMax
    head[50..52].copy_from_slice(&0i16.to_be_bytes()); // indexToLocFormat (short)
    tables.insert(*b"head", head);

    // hhea (36 bytes)
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascent
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descent
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());
    tables.insert(*b"hhea", hhea);

    // maxp (version 1.0, 32 bytes)
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
    tables.insert(*b"maxp", maxp);

    // hmtx: advance 1000 for all glyphs
    let mut hmtx = Vec::new();
    for _ in 0..num_glyphs {
        hmtx.extend_from_slice(&1000u16.to_be_bytes());
        hmtx.extend_from_slice(&0i16.to_be_bytes());
    }
    tables.insert(*b"hmtx", hmtx);

    // loca + glyf: intentionally blank placeholder outlines for every glyph (loca offsets all 0;
    // 4-byte glyf pad so ttf-parser does not reject a zero-length SFNT table record).
    tables.insert(*b"loca", vec![0u8; (num_glyphs as usize + 1) * 2]);
    tables.insert(*b"glyf", vec![0u8; 4]);

    let mut sorted_chars: Vec<(u16, u16)> = chars
        .iter()
        .enumerate()
        .map(|(i, &ch)| {
            (
                u16::try_from(u32::from(ch)).expect("BMP char"),
                (i + 1) as u16,
            )
        })
        .collect();
    sorted_chars.sort_by_key(|&(cp, _)| cp);
    let first_char = sorted_chars.first().map_or(0, |&(cp, _)| cp);
    let last_char = sorted_chars.last().map_or(0, |&(cp, _)| cp);

    // OS/2 (version 3, 96 bytes)
    let mut os2 = vec![0u8; 96];
    os2[0..2].copy_from_slice(&3u16.to_be_bytes());
    os2[4..6].copy_from_slice(&400u16.to_be_bytes());
    os2[6..8].copy_from_slice(&5u16.to_be_bytes());
    os2[62..64].copy_from_slice(&0x0040u16.to_be_bytes()); // REGULAR
    os2[64..66].copy_from_slice(&first_char.to_be_bytes());
    os2[66..68].copy_from_slice(&last_char.to_be_bytes());
    os2[68..70].copy_from_slice(&800i16.to_be_bytes());
    os2[70..72].copy_from_slice(&(-200i16).to_be_bytes());
    os2[74..76].copy_from_slice(&800u16.to_be_bytes());
    os2[76..78].copy_from_slice(&200u16.to_be_bytes());
    tables.insert(*b"OS/2", os2);

    // post (format 3.0, 32 bytes)
    let mut post = vec![0u8; 32];
    post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
    tables.insert(*b"post", post);

    // cmap format 4
    let seg_count = sorted_chars.len() + 1;
    let seg_count_x2 = (seg_count * 2) as u16;
    let max_pow2 = seg_count.next_power_of_two() / 2;
    let entry_selector = (max_pow2.max(1)).trailing_zeros() as u16;
    let search_range = (max_pow2.max(1) * 2) as u16;
    let range_shift = seg_count_x2.saturating_sub(search_range);
    let mut cmap4 = Vec::new();
    cmap4.extend_from_slice(&4u16.to_be_bytes());
    cmap4.extend_from_slice(&(16u16 + seg_count_x2 * 4).to_be_bytes());
    cmap4.extend_from_slice(&0u16.to_be_bytes());
    cmap4.extend_from_slice(&seg_count_x2.to_be_bytes());
    cmap4.extend_from_slice(&search_range.to_be_bytes());
    cmap4.extend_from_slice(&entry_selector.to_be_bytes());
    cmap4.extend_from_slice(&range_shift.to_be_bytes());
    for &(cp, _) in &sorted_chars {
        cmap4.extend_from_slice(&cp.to_be_bytes());
    }
    cmap4.extend_from_slice(&0xFFFFu16.to_be_bytes());
    cmap4.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
    for &(cp, _) in &sorted_chars {
        cmap4.extend_from_slice(&cp.to_be_bytes());
    }
    cmap4.extend_from_slice(&0xFFFFu16.to_be_bytes());
    for &(cp, gid) in &sorted_chars {
        let delta = gid.wrapping_sub(cp) as i16;
        cmap4.extend_from_slice(&delta.to_be_bytes());
    }
    cmap4.extend_from_slice(&1i16.to_be_bytes());
    for _ in 0..seg_count {
        cmap4.extend_from_slice(&0u16.to_be_bytes());
    }
    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&3u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&12u32.to_be_bytes());
    cmap.extend_from_slice(&cmap4);
    tables.insert(*b"cmap", cmap);

    // name table
    let records = [
        (1u16, family.to_string()),
        (2, "Regular".to_string()),
        (3, format!("{family}-Regular")),
        (4, family.to_string()),
        (5, "Version 1.0".to_string()),
        (6, family.replace(' ', "")),
    ];
    let mut strings = Vec::new();
    let mut name = Vec::new();
    name.extend_from_slice(&0u16.to_be_bytes());
    name.extend_from_slice(&(records.len() as u16).to_be_bytes());
    name.extend_from_slice(&(6u16 + (records.len() * 12) as u16).to_be_bytes());
    for (name_id, text) in &records {
        let encoded: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
        name.extend_from_slice(&3u16.to_be_bytes());
        name.extend_from_slice(&1u16.to_be_bytes());
        name.extend_from_slice(&0x0409u16.to_be_bytes());
        name.extend_from_slice(&name_id.to_be_bytes());
        name.extend_from_slice(&(encoded.len() as u16).to_be_bytes());
        name.extend_from_slice(&(strings.len() as u16).to_be_bytes());
        strings.extend_from_slice(&encoded);
    }
    name.extend_from_slice(&strings);
    tables.insert(*b"name", name);

    // OpenType SVG table
    let mut svg = Vec::new();
    svg.extend_from_slice(&0u16.to_be_bytes()); // version
    svg.extend_from_slice(&10u32.to_be_bytes()); // svgDocumentListOffset
    svg.extend_from_slice(&0u32.to_be_bytes()); // reserved (uint32 per OpenType SVG spec)
    svg.extend_from_slice(&(svg_records.len() as u16).to_be_bytes());
    let mut doc_bytes = Vec::new();
    let docs_start = 2u32 + 12u32 * svg_records.len() as u32;
    for &(start, end, doc) in svg_records {
        let offset = docs_start + doc_bytes.len() as u32;
        svg.extend_from_slice(&start.to_be_bytes());
        svg.extend_from_slice(&end.to_be_bytes());
        svg.extend_from_slice(&offset.to_be_bytes());
        svg.extend_from_slice(&(doc.len() as u32).to_be_bytes());
        doc_bytes.extend_from_slice(doc);
    }
    svg.extend_from_slice(&doc_bytes);
    tables.insert(*b"SVG ", svg);

    // Assemble SFNT
    let num_tables = tables.len() as u16;
    let max_pow2 = num_tables.next_power_of_two() / 2;
    let entry_selector = max_pow2.trailing_zeros() as u16;
    let search_range = max_pow2 * 16;
    let range_shift = num_tables * 16 - search_range;

    let mut font = Vec::new();
    font.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    font.extend_from_slice(&num_tables.to_be_bytes());
    font.extend_from_slice(&search_range.to_be_bytes());
    font.extend_from_slice(&entry_selector.to_be_bytes());
    font.extend_from_slice(&range_shift.to_be_bytes());

    let dir_end = 12 + tables.len() * 16;
    let mut body = Vec::new();
    let mut head_offset = 0usize;
    for (tag, data) in &tables {
        let offset = dir_end + body.len();
        if tag == b"head" {
            head_offset = offset;
        }
        font.extend_from_slice(tag);
        font.extend_from_slice(&checksum(data).to_be_bytes());
        font.extend_from_slice(&(offset as u32).to_be_bytes());
        font.extend_from_slice(&(data.len() as u32).to_be_bytes());
        body.extend_from_slice(data);
        pad4(&mut body);
    }
    font.extend_from_slice(&body);
    let adjust = 0xB1B0_AFBAu32.wrapping_sub(checksum(&font));
    font[head_offset + 8..head_offset + 12].copy_from_slice(&adjust.to_be_bytes());
    font
}

const SOLID_RED_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph1" x="100" y="-700" width="800" height="600" fill="#ff0000"/></svg>"##;

const GRADIENT_TRANSFORM_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ff0000"/>
      <stop offset="100%" stop-color="#0000ff"/>
    </linearGradient>
  </defs>
  <g id="glyph1" transform="translate(50, -700)">
    <rect x="0" y="0" width="900" height="600" fill="url(#grad)"/>
  </g>
</svg>"##;

const CURRENT_COLOR_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph1" x="100" y="-600" width="600" height="500" fill="currentColor" fill-opacity="0.5"/></svg>"##;

const OVERHANG_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph1" x="-250" y="-950" width="1600" height="1200" fill="#00ff00"/></svg>"##;

const VIEWBOX_SHIFT_AND_SCALE_SVG: &[u8] =
    br##"<svg id="glyph1" xmlns="http://www.w3.org/2000/svg" viewBox="0 1000 2000 2000">
  <rect x="200" y="600" width="1600" height="1200" fill="#ff00ff"/>
</svg>"##;

const SHARED_MULTI_GLYPH_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="clip-box">
      <rect x="100" y="-600" width="600" height="500"/>
    </clipPath>
    <g id="shared-shape">
      <rect x="0" y="-800" width="1000" height="800"/>
    </g>
  </defs>
  <g id="glyph1"><rect x="100" y="-600" width="600" height="500" fill="#ff0000"/></g>
  <g id="glyph2"><rect x="100" y="-600" width="600" height="500" fill="#0000ff"/></g>
  <g id="glyph3" clip-path="url(#clip-box)" fill="#00ff00"><use href="#shared-shape"/></g>
</svg>"##;

const MALFORMED_SVG: &[u8] = b"<svg xmlns='http://www.w3.org/2000/svg'><rect unclosed";

#[test]
fn svg_solid_red_glyph_renders_across_scales_with_handoff_and_parity() -> Result<()> {
    let font_data = build_svg_test_font("GpuiTestSvgSolid", &['A', 'm'], &[(1, 1, SOLID_RED_SVG)]);
    let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgSolid");
    fonts.add_fonts(vec![Cow::Owned(font_data)])?;
    let font_id = fonts.font_id(&Font {
        family: "GpuiTestSvgSolid".into(),
        ..Default::default()
    })?;
    let a_id = fonts
        .glyph_for_char(font_id, 'A')
        .context("missing 'A' in GpuiTestSvgSolid")?;

    assert!(
        fonts
            .0
            .read()
            .loaded_font(font_id)
            .face_info
            .is_color_glyph(a_id),
        "SVG glyph must be classified as a color glyph"
    );

    // Both simple-line ("A") and complex-line ("A\u{200e}") shaping must route 'A' as emoji
    // (polychrome sprite).
    for text in ["A", "A\u{200e}"] {
        let layout = fonts.layout_line(
            text,
            px(24.0),
            &[FontRun {
                font_id,
                len: text.len(),
            }],
        );
        let shaped: Vec<_> = layout.runs.iter().flat_map(|r| &r.glyphs).collect();
        assert!(!shaped.is_empty());
        assert!(
            shaped[0].is_emoji,
            "expected is_emoji=true for {text:?}, got {:?}",
            shaped[0]
        );
    }

    for (font_size, scale_factor) in [(16.0, 1.0), (32.0, 1.0), (24.0, 2.0)] {
        let params = render_params(font_id, a_id, font_size, scale_factor);
        let bounds = fonts.glyph_raster_bounds(&params)?;
        assert!(
            !bounds.is_empty(),
            "empty bounds for SVG 'A' at {font_size}@{scale_factor}"
        );
        let em_size = font_size * scale_factor;
        let expected_x = (0.1 * em_size).round() as i32;
        let expected_y = (-0.7 * em_size).round() as i32;
        let expected_w = (0.8 * em_size).round() as i32;
        let expected_h = (0.6 * em_size).round() as i32;
        assert!(
            (bounds.origin.x.0 - expected_x).abs() <= 1
                && (bounds.origin.y.0 - expected_y).abs() <= 1
                && (bounds.size.width.0 - expected_w).abs() <= 2
                && (bounds.size.height.0 - expected_h).abs() <= 2,
            "unexpected bounds {bounds:?} at em={em_size} (expected origin ~({expected_x}, {expected_y}), size ~{expected_w}x{expected_h})"
        );
        assert!(
            bounds.origin.y.0 < 0,
            "SVG 'A' should sit above baseline: {bounds:?}"
        );
        assert!(
            matches!(&fonts.1.lock().pending_glyph, PendingGlyph::Image(key) if key == &params),
            "expected PendingGlyph::Image handoff for SVG 'A' at {font_size}@{scale_factor}"
        );

        let (raster_size, pixels) = fonts.rasterize_glyph(&params, bounds)?;
        assert_eq!(raster_size, bounds.size);
        let (bgra, _) = pixels.as_chunks::<4>();
        let opaque: Vec<_> = bgra.iter().filter(|p| p[3] > 200).collect();
        assert!(!opaque.is_empty());
        for pixel in opaque {
            let [b, g, r, _a] = *pixel;
            assert!(
                b <= 2 && g <= 2 && r >= 250,
                "expected straight red BGRA for SVG 'A', got {pixel:?}"
            );
        }

        // Uncached path (after pending_glyph was consumed) must match cached path byte-for-byte.
        let uncached = fonts.rasterize_glyph(&params, bounds)?;
        assert_eq!((raster_size, pixels), uncached);
    }
    Ok(())
}

#[test]
fn svg_gradient_transform_current_color_overhang_and_viewbox_render_accurately() -> Result<()> {
    // Linear gradient + transform
    {
        let font_data = build_svg_test_font(
            "GpuiTestSvgGradient",
            &['A', 'm'],
            &[(1, 1, GRADIENT_TRANSFORM_SVG)],
        );
        let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgGradient");
        fonts.add_fonts(vec![Cow::Owned(font_data)])?;
        let font_id = fonts.font_id(&Font {
            family: "GpuiTestSvgGradient".into(),
            ..Default::default()
        })?;
        let a_id = fonts.glyph_for_char(font_id, 'A').unwrap();
        let params = render_params(font_id, a_id, 32.0, 1.0);
        let bounds = fonts.glyph_raster_bounds(&params)?;
        assert!(!bounds.is_empty());
        let (_, pixels) = fonts.rasterize_glyph(&params, bounds)?;
        let (bgra, _) = pixels.as_chunks::<4>();
        let has_red = bgra
            .iter()
            .any(|&[b, _g, r, a]| a > 200 && r > 180 && b < 80);
        let has_blue = bgra
            .iter()
            .any(|&[b, _g, r, a]| a > 200 && b > 180 && r < 80);
        assert!(
            has_red && has_blue && distinct_rgba_count(&pixels) > 8,
            "gradient SVG should render red-to-blue ramp (distinct={})",
            distinct_rgba_count(&pixels)
        );
    }

    // currentColor foreground (opaque black default, 0.5 fill-opacity -> straight black @ ~128 alpha)
    {
        let font_data = build_svg_test_font(
            "GpuiTestSvgCurrentColor",
            &['A', 'm'],
            &[(1, 1, CURRENT_COLOR_SVG)],
        );
        let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgCurrentColor");
        fonts.add_fonts(vec![Cow::Owned(font_data)])?;
        let font_id = fonts.font_id(&Font {
            family: "GpuiTestSvgCurrentColor".into(),
            ..Default::default()
        })?;
        let a_id = fonts.glyph_for_char(font_id, 'A').unwrap();
        let params = render_params(font_id, a_id, 24.0, 1.0);
        let bounds = fonts.glyph_raster_bounds(&params)?;
        assert!(!bounds.is_empty());
        let (_, pixels) = fonts.rasterize_glyph(&params, bounds)?;
        let (bgra, _) = pixels.as_chunks::<4>();
        assert!(
            bgra.iter()
                .any(|&[b, g, r, a]| b <= 4 && g <= 4 && r <= 4 && (100..=155).contains(&a)),
            "expected semi-transparent black for currentColor SVG"
        );
    }

    // Blank glyf outline overhanging outside [0..advance, -ascent..descent]
    {
        let font_data =
            build_svg_test_font("GpuiTestSvgOverhang", &['A', 'm'], &[(1, 1, OVERHANG_SVG)]);
        let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgOverhang");
        fonts.add_fonts(vec![Cow::Owned(font_data)])?;
        let font_id = fonts.font_id(&Font {
            family: "GpuiTestSvgOverhang".into(),
            ..Default::default()
        })?;
        let a_id = fonts.glyph_for_char(font_id, 'A').unwrap();
        let params = render_params(font_id, a_id, 20.0, 1.0);
        let bounds = fonts.glyph_raster_bounds(&params)?;
        // (-250, -950) width 1600, height 1200 at 20px => origin (-5, -19), size 32x24
        assert!(
            (bounds.origin.x.0 - (-5)).abs() <= 1
                && (bounds.origin.y.0 - (-19)).abs() <= 1
                && (bounds.size.width.0 - 32).abs() <= 2
                && (bounds.size.height.0 - 24).abs() <= 2,
            "overhanging SVG glyph clipped or misplaced: {bounds:?}"
        );
        let (_, pixels) = fonts.rasterize_glyph(&params, bounds)?;
        let (bgra, _) = pixels.as_chunks::<4>();
        assert!(
            bgra.iter()
                .any(|&[b, g, r, a]| a > 200 && g > 240 && r < 10 && b < 10)
        );
    }

    // Root `<svg id="glyph1" viewBox="0 1000 2000 2000">`:
    // viewBox shifts y by -1000 and scales by 1000 / 2000 = 0.5 into the 1000x1000 em square,
    // mapping rect (200, 600, 1600, 1200) -> design units (100, -200, 800, 600) -> at 20px:
    // origin (2, -4), size 16x12.
    {
        let font_data = build_svg_test_font(
            "GpuiTestSvgViewBox",
            &['A', 'm'],
            &[(1, 1, VIEWBOX_SHIFT_AND_SCALE_SVG)],
        );
        let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgViewBox");
        fonts.add_fonts(vec![Cow::Owned(font_data)])?;
        let font_id = fonts.font_id(&Font {
            family: "GpuiTestSvgViewBox".into(),
            ..Default::default()
        })?;
        let a_id = fonts.glyph_for_char(font_id, 'A').unwrap();
        let params = render_params(font_id, a_id, 20.0, 1.0);
        let bounds = fonts.glyph_raster_bounds(&params)?;
        assert_eq!(bounds.origin, point(DevicePixels(2), DevicePixels(-4)));
        assert_eq!(bounds.size.width.0, 16);
        assert_eq!(bounds.size.height.0, 12);
        let (_, pixels) = fonts.rasterize_glyph(&params, bounds)?;
        let (bgra, _) = pixels.as_chunks::<4>();
        assert!(
            bgra.iter()
                .any(|&[b, g, r, a]| a > 200 && r > 240 && b > 240 && g < 10)
        );
    }
    Ok(())
}

#[test]
fn svg_multi_glyph_shared_document_renders_distinct_colors_and_preserves_defs() -> Result<()> {
    let font_data = build_svg_test_font(
        "GpuiTestSvgShared",
        &['A', 'B', 'C', 'm'],
        &[(1, 3, SHARED_MULTI_GLYPH_SVG)],
    );
    let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgShared");
    fonts.add_fonts(vec![Cow::Owned(font_data)])?;
    let font_id = fonts.font_id(&Font {
        family: "GpuiTestSvgShared".into(),
        ..Default::default()
    })?;
    let a_id = fonts.glyph_for_char(font_id, 'A').unwrap();
    let b_id = fonts.glyph_for_char(font_id, 'B').unwrap();
    let c_id = fonts.glyph_for_char(font_id, 'C').unwrap();
    for gid in [a_id, b_id, c_id] {
        assert!(
            fonts
                .0
                .read()
                .loaded_font(font_id)
                .face_info
                .is_color_glyph(gid)
        );
    }

    let a_params = render_params(font_id, a_id, 20.0, 1.0);
    let a_bounds = fonts.glyph_raster_bounds(&a_params)?;
    let (_, a_pixels) = fonts.rasterize_glyph(&a_params, a_bounds)?;
    let (a_bgra, _) = a_pixels.as_chunks::<4>();
    assert!(
        a_bgra
            .iter()
            .all(|&[b, g, r, a]| a == 0 || (r > 240 && g < 10 && b < 10)),
        "glyph1 ('A') in shared SVG document should be purely red"
    );

    let b_params = render_params(font_id, b_id, 20.0, 1.0);
    let b_bounds = fonts.glyph_raster_bounds(&b_params)?;
    let (_, b_pixels) = fonts.rasterize_glyph(&b_params, b_bounds)?;
    let (b_bgra, _) = b_pixels.as_chunks::<4>();
    assert!(
        b_bgra
            .iter()
            .all(|&[b, g, r, a]| a == 0 || (b > 240 && g < 10 && r < 10)),
        "glyph2 ('B') in shared SVG document should be purely blue"
    );

    // glyph3 ('C') uses `<defs>` clipPath (600x500 -> 12x10 at 20px) and `<use href="#shared-shape"/>`.
    let c_params = render_params(font_id, c_id, 20.0, 1.0);
    let c_bounds = fonts.glyph_raster_bounds(&c_params)?;
    assert_eq!(c_bounds.size.width.0, 12);
    assert_eq!(c_bounds.size.height.0, 10);
    let (_, c_pixels) = fonts.rasterize_glyph(&c_params, c_bounds)?;
    let (c_bgra, _) = c_pixels.as_chunks::<4>();
    assert!(
        c_bgra
            .iter()
            .all(|&[b, g, r, a]| a == 0 || (g > 240 && r < 10 && b < 10)),
        "glyph3 ('C') in shared SVG document should be purely green and clipped by <defs>"
    );
    Ok(())
}

#[test]
fn svg_malformed_xml_and_missing_glyph_id_fallback_gracefully_without_panic() -> Result<()> {
    // Record 1..=1 has malformed XML; record 2..=3 points to SOLID_RED_SVG which only defines
    // `id="glyph1"`, so both glyph 2 and glyph 3 lack matching `id="glyphN"`.
    let font_data = build_svg_test_font(
        "GpuiTestSvgMalformed",
        &['A', 'B', 'C', 'm'],
        &[(1, 1, MALFORMED_SVG), (2, 3, SOLID_RED_SVG)],
    );
    let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgMalformed");
    fonts.add_fonts(vec![Cow::Owned(font_data)])?;
    let font_id = fonts.font_id(&Font {
        family: "GpuiTestSvgMalformed".into(),
        ..Default::default()
    })?;
    for ch in ['A', 'B', 'C'] {
        let gid = fonts.glyph_for_char(font_id, ch).unwrap();
        let params = render_params(font_id, gid, 24.0, 1.0);
        let bounds = fonts.glyph_raster_bounds(&params)?;
        assert!(
            bounds.is_empty(),
            "malformed or missing-id SVG with blank outline should yield empty bounds for {ch:?}, got {bounds:?}"
        );
    }
    Ok(())
}

#[test]
fn svgz_gzip_compressed_glyph_renders_and_rejects_zip_bombs() -> Result<()> {
    let svgz = gzip_compress(SOLID_RED_SVG);
    assert!(svgz.starts_with(&[0x1F, 0x8B]));

    // Build a >4 MiB gzip bomb for glyph 2 ('B').
    let mut bomb_encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    bomb_encoder.write_all(b"<svg xmlns=\"http://www.w3.org/2000/svg\">")?;
    let padding = vec![b' '; 64 * 1024];
    for _ in 0..70 {
        bomb_encoder.write_all(&padding)?;
    }
    bomb_encoder
        .write_all(b"<rect id=\"glyph2\" width=\"100\" height=\"100\" fill=\"#00ff00\"/></svg>")?;
    let bomb_svgz = bomb_encoder.finish()?;
    assert!(bomb_svgz.len() < 16 * 1024);

    let font_data = build_svg_test_font(
        "GpuiTestSvgz",
        &['A', 'B', 'm'],
        &[(1, 1, &svgz), (2, 2, &bomb_svgz)],
    );
    let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgz");
    fonts.add_fonts(vec![Cow::Owned(font_data)])?;
    let font_id = fonts.font_id(&Font {
        family: "GpuiTestSvgz".into(),
        ..Default::default()
    })?;

    // Valid SVGZ renders red pixels.
    let a_id = fonts.glyph_for_char(font_id, 'A').unwrap();
    let a_params = render_params(font_id, a_id, 24.0, 1.0);
    let a_bounds = fonts.glyph_raster_bounds(&a_params)?;
    assert!(!a_bounds.is_empty());
    let (_, a_pixels) = fonts.rasterize_glyph(&a_params, a_bounds)?;
    let (a_bgra, _) = a_pixels.as_chunks::<4>();
    assert!(
        a_bgra
            .iter()
            .any(|&[b, g, r, a]| a > 200 && r > 240 && g < 10 && b < 10),
        "SVGZ rendered non-red pixels"
    );

    // Oversized SVGZ zip bomb is safely rejected.
    let b_id = fonts.glyph_for_char(font_id, 'B').unwrap();
    let b_params = render_params(font_id, b_id, 24.0, 1.0);
    let b_bounds = fonts.glyph_raster_bounds(&b_params)?;
    assert!(b_bounds.is_empty());
    Ok(())
}

#[test]
fn svg_color_glyph_detection_and_emoji_fallback_match_font_face_info() -> Result<()> {
    const LILEX: &[u8] = include_bytes!("../../../../assets/fonts/lilex/Lilex-Regular.ttf");

    // Glyph 1 ('A') and Glyph 3 ('©') have SVG records; Glyph 2 ('B'), Glyph 4 ('m'), and Glyph 0
    // (.notdef) do not.
    let copyright_svg = br##"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph3" x="100" y="-700" width="800" height="600" fill="#ff8800"/></svg>"##;
    let font_data = build_svg_test_font(
        "SvgTestEmoji",
        &['A', 'B', '©', 'm'],
        &[(1, 1, SOLID_RED_SVG), (3, 3, copyright_svg)],
    );
    let expected_info = FontFaceInfo::from_font_data(
        &font_data,
        0,
        ColorGlyphSupport {
            colr: ColrSupport::LayersAndPaintGraphs,
            bitmaps: ColorBitmapSupport::Drawn,
            svg: ColorSvgSupport::Drawn,
        },
    );

    let fonts = CosmicTextSystem::new_without_system_fonts("Lilex");
    fonts.add_fonts(vec![Cow::Borrowed(LILEX), Cow::Owned(font_data)])?;
    let svg_font_id = fonts.font_id(&Font {
        family: "SvgTestEmoji".into(),
        ..Default::default()
    })?;

    {
        let state = fonts.0.read();
        let loaded = state.loaded_font(svg_font_id);
        for gid in (0u32..5).map(GlyphId) {
            assert_eq!(
                loaded.face_info.is_color_glyph(gid),
                expected_info.is_color_glyph(gid),
                "FontFaceInfo parity mismatch for {gid:?}"
            );
        }
        assert!(state.draws_in_color(svg_font_id, 'A'));
        assert!(!state.draws_in_color(svg_font_id, 'B'));
        assert!(state.draws_in_color(svg_font_id, '©'));
        assert!(!state.draws_in_color(svg_font_id, 'm'));
    }

    // Shaping "©\u{fe0f}" against monochrome Lilex promotes SvgTestEmoji as the color emoji
    // fallback because its OpenType `SVG ` glyph draws '©' in color.
    let lilex_id = fonts.font_id(&gpui::font("Lilex"))?;
    let text = "©\u{fe0f}";
    let layout = fonts.layout_line(
        text,
        px(20.0),
        &[FontRun {
            font_id: lilex_id,
            len: text.len(),
        }],
    );
    assert_eq!(layout.runs.len(), 1);
    assert_eq!(layout.runs[0].font_id, svg_font_id);
    assert!(layout.runs[0].glyphs[0].is_emoji);
    Ok(())
}

#[test]
fn svg_semi_transparent_color_embedded_png_and_oversized_bounds_behave_accurately() -> Result<()> {
    // 1) Semi-transparent red (`fill="#ff0000" fill-opacity="0.5"`) must unpremultiply back to
    //    straight red BGRA (`[0, 0, ~255, ~128]`), never darkened `[0, 0, ~128, ~128]`.
    let semi_red_svg = br##"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph1" x="100" y="-600" width="600" height="500" fill="#ff0000" fill-opacity="0.5"/></svg>"##;

    // 2) Embedded 1x1 blue PNG data URL renders blue, while external file href and SVG-in-<image>
    //    are ignored per OpenType `SVG ` security rules.
    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, 1, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&[0, 0, 255, 255])?;
    }
    let b64 = base64_encode(&png_bytes);
    let embedded_png_svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg">
            <g id="glyph2">
                <image x="100" y="-600" width="600" height="500" href="data:image/png;base64,{b64}"/>
                <image x="100" y="-600" width="600" height="500" href="/etc/hosts"/>
                <image x="100" y="-600" width="600" height="500" href="data:image/svg+xml,&lt;svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'&gt;&lt;rect width='10' height='10' fill='lime'/&gt;&lt;/svg&gt;"/>
            </g>
        </svg>"#
    );

    // 3) Oversized SVG rect exceeding MAX_BITMAP_GLYPH_DIM (4096px) is safely rejected.
    let huge_svg = br##"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph3" x="0" y="-500000" width="500000" height="500000" fill="#00ff00"/></svg>"##;

    let font_data = build_svg_test_font(
        "GpuiTestSvgExtra",
        &['A', 'B', 'C', 'm'],
        &[
            (1, 1, semi_red_svg),
            (2, 2, embedded_png_svg.as_bytes()),
            (3, 3, huge_svg),
        ],
    );
    let fonts = CosmicTextSystem::new_without_system_fonts("GpuiTestSvgExtra");
    fonts.add_fonts(vec![Cow::Owned(font_data)])?;
    let font_id = fonts.font_id(&Font {
        family: "GpuiTestSvgExtra".into(),
        ..Default::default()
    })?;

    // Check 1: straight BGRA unpremultiplication
    let a_id = fonts.glyph_for_char(font_id, 'A').unwrap();
    let a_params = render_params(font_id, a_id, 20.0, 1.0);
    let a_bounds = fonts.glyph_raster_bounds(&a_params)?;
    let (_, a_pixels) = fonts.rasterize_glyph(&a_params, a_bounds)?;
    let (a_bgra, _) = a_pixels.as_chunks::<4>();
    assert!(
        a_bgra
            .iter()
            .any(|&[b, g, r, a]| b <= 2 && g <= 2 && r >= 250 && (120..=136).contains(&a)),
        "expected straight semi-transparent red BGRA, got {:?}",
        &a_bgra[..a_bgra.len().min(4)]
    );

    // Check 2: embedded PNG data URL renders pure blue; external & nested-SVG images ignored
    let b_id = fonts.glyph_for_char(font_id, 'B').unwrap();
    let b_params = render_params(font_id, b_id, 20.0, 1.0);
    let b_bounds = fonts.glyph_raster_bounds(&b_params)?;
    assert!(!b_bounds.is_empty());
    let (_, b_pixels) = fonts.rasterize_glyph(&b_params, b_bounds)?;
    let (b_bgra, _) = b_pixels.as_chunks::<4>();
    assert!(
        b_bgra
            .iter()
            .all(|&[b, g, r, a]| a == 0 || (b > 240 && g < 10 && r < 10)),
        "embedded PNG SVG glyph should render pure blue"
    );

    // Check 3: oversized SVG glyph rejected without allocating huge pixmap
    let c_id = fonts.glyph_for_char(font_id, 'C').unwrap();
    let c_params = render_params(font_id, c_id, 24.0, 1.0);
    let c_bounds = fonts.glyph_raster_bounds(&c_params)?;
    assert!(c_bounds.is_empty());

    Ok(())
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}
