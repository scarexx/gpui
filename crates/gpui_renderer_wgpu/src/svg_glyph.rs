//! Draws OpenType `SVG ` color glyphs via `usvg` and `resvg`.
//!
//! Each record in the font's `SVG ` table maps an inclusive glyph ID range
//! (`startGlyphID..=endGlyphID`) to a plain-text UTF-8 or gzip-compressed (`SVGZ`) SVG 1.1
//! document. Within that document, the element carrying `id="glyph{glyph_id}"` defines the glyph
//! in SVG's Y-down coordinate space with `(0, 0)` on the baseline and an initial viewport of
//! `unitsPerEm` by `unitsPerEm`.

use std::{borrow::Cow, fmt::Write as _, io::Read as _, sync::Arc};

use gpui::{Bounds, DevicePixels, Point, bounds, point, size};
use skrifa::{
    FontRef, MetadataProvider as _, Tag,
    color::Color as PaletteColor,
    raw::{
        FontRead as _,
        tables::{head::Head, maxp::Maxp},
    },
};
use swash::{
    scale::{
        Source,
        image::{Content, Image},
    },
    zeno::Placement,
};
use tiny_skia::{Pixmap, Transform};

const SVG_NS: &str = "http://www.w3.org/2000/svg";

/// Maximum width or height of a rendered SVG glyph bitmap in device pixels.
pub(crate) const MAX_BITMAP_GLYPH_DIM: u32 = 4096;

/// Maximum absolute coordinate of a rendered SVG glyph origin or edge in device pixels.
const MAX_BITMAP_GLYPH_ORIGIN: f32 = 4.0 * MAX_BITMAP_GLYPH_DIM as f32;

/// Maximum byte size of a rendered SVG glyph bitmap (4 bytes per pixel).
const MAX_BITMAP_GLYPH_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum uncompressed SVG document byte size accepted from an OpenType `SVG ` table.
/// Bounds both uncompressed documents and `SVGZ` gzip streams against zip bombs.
const MAX_SVG_DOCUMENT_BYTES: usize = 4 * 1024 * 1024;

/// Maximum XML node count accepted when parsing an OpenType `SVG ` document.
const MAX_SVG_XML_NODES: u32 = 65_536;

/// Maximum nesting depth accepted by `usvg` when converting an OpenType `SVG ` document.
const MAX_SVG_TREE_DEPTH: u32 = 256;

/// Maximum number of shapes, layers and filters that are drawn for one glyph. Definitions that
/// are drawn several times, such as masks and patterns, count each time.
const MAX_GLYPH_DRAWS: u64 = 16_384;

/// Maximum number of filter primitives in an OpenType `SVG ` document, and what one filter counts
/// among `MAX_GLYPH_DRAWS`.
const MAX_FILTER_PRIMITIVES: u64 = 64;

/// Maximum number of drawn shapes times pixels of the glyph, which bounds the time to draw it.
const MAX_GLYPH_DRAWN_PIXELS: u64 = 1 << 27;

/// Renders an OpenType `SVG ` color glyph into premultiplied-RGBA `swash::scale::image::Image`
/// (`Source::ColorOutline(0)` so `CosmicTextSystem::rasterize_glyph` unpremultiplies and swaps to
/// straight BGRA in one pass).
///
/// Returns `None` when the face has no valid `SVG ` entry for `glyph_id`, the SVG document is
/// malformed, `id="glyph{glyph_id}"` is absent, or the glyph exceeds size/allocation limits, so the
/// caller can fall back to other glyph sources. Returns `Some(Image::new())` when a valid SVG glyph
/// produces no visible ink.
pub(crate) fn render(
    font_data: &[u8],
    face_index: u32,
    glyph_id: u16,
    pixels_per_em: f32,
) -> Option<Image> {
    if !pixels_per_em.is_finite() || pixels_per_em <= 0.0 {
        return None;
    }
    let font = FontRef::from_index(font_data, face_index).ok()?;
    let svg_table = font.table_data(Tag::new(b"SVG "))?.as_bytes();
    let head = Head::read(font.table_data(Tag::new(b"head"))?.as_bytes().into()).ok()?;
    let maxp = Maxp::read(font.table_data(Tag::new(b"maxp"))?.as_bytes().into()).ok()?;
    let num_glyphs = maxp.num_glyphs();
    let units_per_em = head.units_per_em();
    if num_glyphs == 0 || !(16..=16384).contains(&units_per_em) {
        return None;
    }

    let raw_doc = svg_document_for_glyph(svg_table, num_glyphs, glyph_id)?;
    let decoded = decode_svg_document(raw_doc)?;
    let palettes = font.color_palettes();
    let palette = palettes.get(0);
    let palette_colors = palette.as_ref().map(|p| p.colors()).unwrap_or_default();
    let resolved = resolve_cpal_variables(&decoded, palette_colors);
    let tree = parse_glyph_tree(&resolved, glyph_id, units_per_em)?;
    let mut draws_left = MAX_GLYPH_DRAWS;
    if !take_draws(tree.root(), &mut draws_left) || !images_fit_limits(tree.root()) {
        return None;
    }

    let Some(layer_bbox) = tree.root().abs_layer_bounding_box() else {
        return Some(Image::new());
    };
    let scale = pixels_per_em / f32::from(units_per_em);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let target = pixel_bounds_from_rect(
        layer_bbox.left() * scale,
        layer_bbox.top() * scale,
        layer_bbox.right() * scale,
        layer_bbox.bottom() * scale,
    )?;

    let width = u32::try_from(target.size.width.0).ok()?;
    let height = u32::try_from(target.size.height.0).ok()?;
    let byte_len = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(4))?;
    if width == 0
        || height == 0
        || width > MAX_BITMAP_GLYPH_DIM
        || height > MAX_BITMAP_GLYPH_DIM
        || byte_len > MAX_BITMAP_GLYPH_BYTES
        || (MAX_GLYPH_DRAWS - draws_left) * (byte_len / 4) > MAX_GLYPH_DRAWN_PIXELS
    {
        return None;
    }

    let mut pixmap = Pixmap::new(width, height)?;
    let render_transform = Transform::from_scale(scale, scale)
        .post_translate(-(target.origin.x.0 as f32), -(target.origin.y.0 as f32));
    resvg::render(&tree, render_transform, &mut pixmap.as_mut());

    let Some((tight_bounds, rgba_pa)) =
        trim_transparent_rgba(target.origin, width, height, pixmap.take())
    else {
        return Some(Image::new());
    };
    let top = tight_bounds.origin.y.0.checked_neg()?;
    let tight_width = u32::try_from(tight_bounds.size.width.0).ok()?;
    let tight_height = u32::try_from(tight_bounds.size.height.0).ok()?;

    Some(Image {
        source: Source::ColorOutline(0),
        content: Content::Color,
        placement: Placement {
            left: tight_bounds.origin.x.0,
            top,
            width: tight_width,
            height: tight_height,
        },
        data: rgba_pa,
    })
}

/// Looks up the raw SVG (or `SVGZ`) document slice for `glyph_id` in an OpenType `SVG ` table,
/// matching the exact 10-byte header and bounds rules of `FontFaceInfo`.
pub(crate) fn svg_document_for_glyph(
    table: &[u8],
    num_glyphs: u16,
    glyph_id: u16,
) -> Option<&[u8]> {
    // OpenType `SVG ` header is 10 bytes: `uint16 version`, `Offset32 svgDocumentListOffset`,
    // `uint32 reserved`. (Parsed directly because `read-fonts 0.47` defines `reserved` as `u16`.)
    const SVG_HEADER_LEN: usize = 10;
    const SVG_RECORD_LEN: usize = 12;

    if num_glyphs == 0 || glyph_id >= num_glyphs || table.len() < SVG_HEADER_LEN {
        return None;
    }
    let version = u16::from_be_bytes([table[0], table[1]]);
    let list_offset =
        usize::try_from(u32::from_be_bytes([table[2], table[3], table[4], table[5]])).ok()?;
    if version != 0 || list_offset < SVG_HEADER_LEN {
        return None;
    }
    let list_bytes = table.get(list_offset..)?;
    if list_bytes.len() < 2 {
        return None;
    }
    let num_entries = usize::from(u16::from_be_bytes([list_bytes[0], list_bytes[1]]));
    if num_entries == 0 {
        return None;
    }
    let records_len = num_entries.checked_mul(SVG_RECORD_LEN)?;
    let header_end = 2usize.checked_add(records_len)?;
    let records_bytes = list_bytes.get(2..header_end)?;

    for record in records_bytes.chunks_exact(SVG_RECORD_LEN) {
        let start = u16::from_be_bytes([record[0], record[1]]);
        let end = u16::from_be_bytes([record[2], record[3]]);
        if start > end || !(start..=end).contains(&glyph_id) {
            continue;
        }
        let Ok(doc_offset) = usize::try_from(u32::from_be_bytes([
            record[4], record[5], record[6], record[7],
        ])) else {
            continue;
        };
        let Ok(doc_len) = usize::try_from(u32::from_be_bytes([
            record[8], record[9], record[10], record[11],
        ])) else {
            continue;
        };
        let Some(doc_end) = doc_offset.checked_add(doc_len) else {
            continue;
        };
        if doc_len > 0 && doc_offset >= header_end && doc_end <= list_bytes.len() {
            return list_bytes.get(doc_offset..doc_end);
        }
    }
    None
}

/// Decodes a plain-text UTF-8 or gzip-compressed (`SVGZ`, `0x1F 0x8B` magic) SVG document with a
/// strict `MAX_SVG_DOCUMENT_BYTES` output cap.
fn decode_svg_document(raw_bytes: &[u8]) -> Option<Cow<'_, str>> {
    if raw_bytes.starts_with(&[0x1F, 0x8B]) {
        let decoder = flate2::read::GzDecoder::new(raw_bytes);
        let limit = (MAX_SVG_DOCUMENT_BYTES + 1) as u64;
        let initial_cap = raw_bytes.len().saturating_mul(2).min(64 * 1024);
        let mut decoded = Vec::with_capacity(initial_cap);
        decoder.take(limit).read_to_end(&mut decoded).ok()?;
        if decoded.len() > MAX_SVG_DOCUMENT_BYTES {
            return None;
        }
        if decoded.starts_with(&[0xEF, 0xBB, 0xBF]) {
            decoded.drain(..3);
        }
        String::from_utf8(decoded).ok().map(Cow::Owned)
    } else {
        if raw_bytes.len() > MAX_SVG_DOCUMENT_BYTES {
            return None;
        }
        let bytes = raw_bytes
            .strip_prefix(&[0xEF, 0xBB, 0xBF])
            .unwrap_or(raw_bytes);
        std::str::from_utf8(bytes).ok().map(Cow::Borrowed)
    }
}

/// Resolves OpenType `SVG ` CPAL CSS variables (`var(--color<N>)` and `var(--color<N>, fallback)`)
/// against palette 0 when present, or the fallback color when `CPAL` is absent or out of range.
fn resolve_cpal_variables<'a>(svg: &'a str, palette: &[PaletteColor]) -> Cow<'a, str> {
    if !svg.contains("var(") {
        return Cow::Borrowed(svg);
    }

    let mut out = String::with_capacity(svg.len());
    let mut rest = svg;
    while let Some(var_pos) = rest.find("var(") {
        out.push_str(&rest[..var_pos]);
        let after_open = &rest[var_pos + 4..];
        let Some(close_offset) = find_matching_paren(after_open) else {
            out.push_str(&rest[var_pos..]);
            return Cow::Owned(out);
        };
        let args = &after_open[..close_offset];
        if let Some(replacement) = expand_cpal_var(args, palette) {
            out.push_str(&replacement);
        } else {
            out.push_str(&rest[var_pos..var_pos + 4 + close_offset + 1]);
        }
        rest = &after_open[close_offset + 1..];
    }
    out.push_str(rest);
    Cow::Owned(out)
}

fn find_matching_paren(text: &str) -> Option<usize> {
    let mut depth = 1usize;
    for (idx, ch) in text.char_indices() {
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn expand_cpal_var(args: &str, palette: &[PaletteColor]) -> Option<String> {
    let (name, fallback) = match args.split_once(',') {
        Some((name, fallback)) => (name.trim(), Some(fallback.trim())),
        None => (args.trim(), None),
    };
    let digits = name.strip_prefix("--color")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if let Ok(index) = digits.parse::<usize>()
        && let Some(color) = palette.get(index)
    {
        return Some(if color.alpha == 255 {
            format!("#{:02x}{:02x}{:02x}", color.red, color.green, color.blue)
        } else {
            format!(
                "#{:02x}{:02x}{:02x}{:02x}",
                color.red, color.green, color.blue, color.alpha
            )
        });
    }
    let fallback = fallback.filter(|fb| !fb.is_empty())?;
    Some(fallback.to_owned())
}

/// Parses an OpenType `SVG ` document and isolates `id="glyph{glyph_id}"` using the OpenType
/// `SVG ` `<defs>` + `<use>` model while setting the initial viewport to
/// `units_per_em` by `units_per_em`.
fn parse_glyph_tree(svg: &str, glyph_id: u16, units_per_em: u16) -> Option<usvg::Tree> {
    let upem = f32::from(units_per_em);
    let default_size = usvg::Size::from_wh(upem, upem)?;
    let options = usvg::Options {
        default_size,
        // OpenType `SVG ` forbids `<text>` and `<switch>` elements in glyph descriptions.
        style_sheet: Some("text, switch { display: none !important; }".to_owned()),
        max_depth: MAX_SVG_TREE_DEPTH,
        ..usvg::Options::default()
    };
    let resolvers = usvg::Resolvers {
        image_href: usvg::ImageHrefResolver {
            // OpenType `SVG ` allows embedded PNG and JPEG data URLs, and forbids SVG-in-`<image>`
            // and external resource references.
            resolve_data: Box::new(|mime, data, _, _| resolve_embedded_raster(mime, data)),
            resolve_string: Box::new(|_, _, _| None),
        },
        ..usvg::Resolvers::default()
    };

    let xml_options = || usvg::roxmltree::ParsingOptions {
        allow_dtd: true,
        nodes_limit: MAX_SVG_XML_NODES,
        ..usvg::roxmltree::ParsingOptions::default()
    };
    let xml = usvg::roxmltree::Document::parse_with_options(svg, xml_options()).ok()?;
    let root = xml.root_element();
    if root.tag_name().name() != "svg"
        || !matches!(root.tag_name().namespace(), None | Some(SVG_NS))
    {
        return None;
    }

    let filter_primitives = xml
        .descendants()
        .filter(|node| node.is_element() && node.tag_name().name().starts_with("fe"))
        .count();
    if filter_primitives as u64 > MAX_FILTER_PRIMITIVES {
        return None;
    }

    let target_id = format!("glyph{glyph_id}");
    let target = xml
        .descendants()
        .find(|node| node.is_element() && node.attribute("id") == Some(target_id.as_str()))?;

    // When `viewBox` is set on `<svg>`, `usvg` resolves omitted or `%` `width`/`height` against
    // the `viewBox` dimensions instead of `Options::default_size`. In OpenType `SVG `, the initial
    // viewport is always `unitsPerEm x unitsPerEm`, so resolve omitted/`%` dimensions against
    // `upem` explicitly.
    let has_viewbox = root.attribute("viewBox").is_some();
    let override_width = if has_viewbox {
        resolve_viewport_dim(root.attribute("width"), upem)?
    } else {
        None
    };
    let override_height = if has_viewbox {
        resolve_viewport_dim(root.attribute("height"), upem)?
    } else {
        None
    };

    if target == root && override_width.is_none() && override_height.is_none() {
        return usvg::Tree::from_xmltree(&xml, &options, &resolvers).ok();
    }

    let root_range = root.range();
    let after_attrs = root
        .attributes()
        .next_back()
        .map_or(root_range.start, |attr| attr.range().end);
    let rel_gt = svg.get(after_attrs..root_range.end)?.find('>')?;
    let gt_pos = after_attrs + rel_gt;
    let is_self_closing =
        gt_pos > root_range.start && svg.as_bytes().get(gt_pos - 1) == Some(&b'/');
    let tag_attrs_end = if is_self_closing { gt_pos - 1 } else { gt_pos };

    let mut rewritten = String::with_capacity(svg.len() + 160);
    let mut cursor = 0usize;
    for attr in root.attributes() {
        let skip = (override_width.is_some()
            && attr.namespace().is_none()
            && attr.name() == "width")
            || (override_height.is_some() && attr.namespace().is_none() && attr.name() == "height");
        if skip {
            let range = attr.range();
            rewritten.push_str(svg.get(cursor..range.start)?);
            cursor = range.end;
        }
    }
    rewritten.push_str(svg.get(cursor..tag_attrs_end)?);
    if let Some(width) = override_width {
        let _ = write!(rewritten, " width=\"{width}\"");
    }
    if let Some(height) = override_height {
        let _ = write!(rewritten, " height=\"{height}\"");
    }

    if is_self_closing {
        rewritten.push_str("/>");
        rewritten.push_str(svg.get(root_range.end..)?);
    } else {
        let open_end = gt_pos + 1;
        let close_rel = svg.get(open_end..root_range.end)?.rfind("</")?;
        let close_start = open_end + close_rel;
        let inner = svg.get(open_end..close_start)?;
        rewritten.push('>');
        if target == root {
            rewritten.push_str(inner);
        } else {
            let _ = write!(
                rewritten,
                "<defs xmlns=\"{SVG_NS}\">{inner}</defs><use xmlns=\"{SVG_NS}\" href=\"#{target_id}\"/>"
            );
        }
        rewritten.push_str(svg.get(close_start..)?);
    }

    let rewritten_xml =
        usvg::roxmltree::Document::parse_with_options(&rewritten, xml_options()).ok()?;
    usvg::Tree::from_xmltree(&rewritten_xml, &options, &resolvers).ok()
}

/// Resolves an omitted or percentage `<svg>` viewport dimension against `upem`.
///
/// Returns `Some(Some(px))` when the attribute should be replaced with `px`, `Some(None)` when an
/// explicit non-percentage attribute should be preserved, or `None` when a percentage is invalid.
fn resolve_viewport_dim(attr: Option<&str>, upem: f32) -> Option<Option<f32>> {
    let Some(raw) = attr else {
        return Some(Some(upem));
    };
    let trimmed = raw.trim();
    if let Some(pct_str) = trimmed.strip_suffix('%') {
        let pct: f32 = pct_str.trim().parse().ok()?;
        let resolved = upem * (pct / 100.0);
        if resolved.is_finite() && resolved > 0.0 {
            Some(Some(resolved))
        } else {
            None
        }
    } else {
        Some(None)
    }
}

fn resolve_embedded_raster(mime: &str, data: Arc<Vec<u8>>) -> Option<usvg::ImageKind> {
    if data.len() > MAX_SVG_DOCUMENT_BYTES {
        return None;
    }
    let is_png = data.starts_with(b"\x89PNG\r\n\x1a\n");
    let is_jpeg = data.starts_with(&[0xFF, 0xD8, 0xFF]);
    match mime {
        "image/png" if is_png => Some(usvg::ImageKind::PNG(data)),
        "image/jpeg" | "image/jpg" if is_jpeg => Some(usvg::ImageKind::JPEG(data)),
        "text/plain" if is_png => Some(usvg::ImageKind::PNG(data)),
        "text/plain" if is_jpeg => Some(usvg::ImageKind::JPEG(data)),
        _ => None,
    }
}

/// Subtracts what drawing `group` takes from `left`. Returns false as soon as nothing is left.
fn take_draws(group: &usvg::Group, left: &mut u64) -> bool {
    let filters = group.filters().len() as u64 * MAX_FILTER_PRIMITIVES;
    let draws = 1 + group.children().len() as u64 + filters;
    let Some(rest) = left.checked_sub(draws) else {
        return false;
    };
    *left = rest;
    group.children().iter().all(|node| {
        let mut fits = match node {
            usvg::Node::Group(sub) => take_draws(sub, left),
            usvg::Node::Text(text) => take_draws(text.flattened(), left),
            usvg::Node::Path(_) | usvg::Node::Image(_) => true,
        };
        node.subroots(|root| fits = fits && take_draws(root, left));
        fits
    })
}

/// Verifies that every embedded raster image in `group` (including clip paths, masks, patterns,
/// and filter `feImage` subtrees) fits within `MAX_BITMAP_GLYPH_DIM` and `MAX_BITMAP_GLYPH_BYTES`
/// before `resvg` decodes it.
fn images_fit_limits(group: &usvg::Group) -> bool {
    for node in group.children() {
        match node {
            usvg::Node::Group(sub) => {
                if !group_aux_fits_limits(sub) || !images_fit_limits(sub) {
                    return false;
                }
            }
            usvg::Node::Path(path) => {
                if !paint_fits_limits(path.fill().map(usvg::Fill::paint))
                    || !paint_fits_limits(path.stroke().map(usvg::Stroke::paint))
                {
                    return false;
                }
            }
            usvg::Node::Image(image) => {
                let width = image.size().width();
                let height = image.size().height();
                if !width.is_finite()
                    || !height.is_finite()
                    || width <= 0.0
                    || height <= 0.0
                    || width > MAX_BITMAP_GLYPH_DIM as f32
                    || height > MAX_BITMAP_GLYPH_DIM as f32
                {
                    return false;
                }
                let pixels = (width.ceil() as u64).saturating_mul(height.ceil() as u64);
                if pixels.saturating_mul(4) > MAX_BITMAP_GLYPH_BYTES {
                    return false;
                }
            }
            usvg::Node::Text(text) => {
                if !images_fit_limits(text.flattened()) {
                    return false;
                }
            }
        }
    }
    true
}

fn group_aux_fits_limits(group: &usvg::Group) -> bool {
    if let Some(clip) = group.clip_path() {
        if !images_fit_limits(clip.root()) {
            return false;
        }
        if let Some(sub_clip) = clip.clip_path()
            && !images_fit_limits(sub_clip.root())
        {
            return false;
        }
    }
    if let Some(mask) = group.mask() {
        if !images_fit_limits(mask.root()) {
            return false;
        }
        if let Some(sub_mask) = mask.mask()
            && !images_fit_limits(sub_mask.root())
        {
            return false;
        }
    }
    for filter in group.filters() {
        for node in filter.nodes() {
            if let usvg::filtra_types::Primitive::Image(root) = &node.primitive
                && !images_fit_limits(root)
            {
                return false;
            }
        }
    }
    true
}

fn paint_fits_limits(paint: Option<&usvg::Paint>) -> bool {
    match paint {
        Some(usvg::Paint::Pattern(pattern)) => images_fit_limits(pattern.root()),
        Some(
            usvg::Paint::Color(_) | usvg::Paint::LinearGradient(_) | usvg::Paint::RadialGradient(_),
        )
        | None => true,
    }
}

/// Converts a floating-point pixel rectangle relative to the glyph baseline origin into an integer
/// pixel target expanded by 1 pixel on each side for anti-aliased edges, rejecting empty,
/// non-finite, oversized, or overflowing bounds.
pub(crate) fn pixel_bounds_from_rect(
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
) -> Option<Bounds<DevicePixels>> {
    if !left.is_finite()
        || !top.is_finite()
        || !right.is_finite()
        || !bottom.is_finite()
        || right <= left
        || bottom <= top
    {
        return None;
    }
    let left = left.floor() - 1.0;
    let top = top.floor() - 1.0;
    let right = right.ceil() + 1.0;
    let bottom = bottom.ceil() + 1.0;
    if !left.is_finite() || !top.is_finite() || !right.is_finite() || !bottom.is_finite() {
        return None;
    }
    let origins = -MAX_BITMAP_GLYPH_ORIGIN..=MAX_BITMAP_GLYPH_ORIGIN;
    if !origins.contains(&left)
        || !origins.contains(&top)
        || !origins.contains(&right)
        || !origins.contains(&bottom)
    {
        return None;
    }
    let width = right - left;
    let height = bottom - top;
    if width < 1.0
        || height < 1.0
        || width > MAX_BITMAP_GLYPH_DIM as f32
        || height > MAX_BITMAP_GLYPH_DIM as f32
    {
        return None;
    }
    let origin_x = left as i32;
    let origin_y = top as i32;
    let width_px = width as i32;
    let height_px = height as i32;
    origin_x.checked_add(width_px)?;
    origin_y.checked_add(height_px)?;
    origin_y.checked_neg()?;
    Some(bounds(
        point(DevicePixels(origin_x), DevicePixels(origin_y)),
        size(DevicePixels(width_px), DevicePixels(height_px)),
    ))
}

/// Trims fully transparent (`alpha == 0`) outer border rows and columns from a premultiplied RGBA
/// bitmap, returning updated tight bounds and pixels.
fn trim_transparent_rgba(
    origin: Point<DevicePixels>,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
) -> Option<(Bounds<DevicePixels>, Vec<u8>)> {
    let width_usize = usize::try_from(width).ok()?;
    let height_usize = usize::try_from(height).ok()?;
    let stride = width_usize.checked_mul(4)?;
    let required = stride.checked_mul(height_usize)?;
    if width_usize == 0 || height_usize == 0 || rgba.len() < required {
        return None;
    }

    let mut min_x = width_usize;
    let mut min_y = height_usize;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut found = false;

    for (y, row) in rgba[..required].chunks_exact(stride).enumerate() {
        let (pixels, _) = row.as_chunks::<4>();
        for (x, pixel) in pixels.iter().enumerate() {
            if pixel[3] != 0 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }
    if !found {
        return None;
    }

    let trim_w = max_x.checked_sub(min_x)?.checked_add(1)?;
    let trim_h = max_y.checked_sub(min_y)?.checked_add(1)?;
    let new_x = origin.x.0.checked_add(i32::try_from(min_x).ok()?)?;
    let new_y = origin.y.0.checked_add(i32::try_from(min_y).ok()?)?;
    let new_w = i32::try_from(trim_w).ok()?;
    let new_h = i32::try_from(trim_h).ok()?;
    new_x.checked_add(new_w)?;
    new_y.checked_add(new_h)?;
    new_y.checked_neg()?;

    let trimmed_bounds = bounds(
        point(DevicePixels(new_x), DevicePixels(new_y)),
        size(DevicePixels(new_w), DevicePixels(new_h)),
    );
    if trim_w == width_usize && trim_h == height_usize {
        return Some((trimmed_bounds, rgba));
    }

    let dst_stride = trim_w.checked_mul(4)?;
    let dst_len = dst_stride.checked_mul(trim_h)?;
    let mut trimmed = Vec::with_capacity(dst_len);
    let src_x = min_x.checked_mul(4)?;
    for y in min_y..=max_y {
        let row_start = y.checked_mul(stride)?;
        let start = row_start.checked_add(src_x)?;
        let end = start.checked_add(dst_stride)?;
        trimmed.extend_from_slice(&rgba[start..end]);
    }
    Some((trimmed_bounds, trimmed))
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use super::*;

    fn build_svg_table(
        version: u16,
        list_offset: u32,
        records: &[(u16, u16, u32, u32)],
        docs: &[u8],
    ) -> Vec<u8> {
        let mut table = Vec::new();
        table.extend(version.to_be_bytes());
        table.extend(list_offset.to_be_bytes());
        table.extend(0u32.to_be_bytes());
        if list_offset as usize > table.len() {
            table.resize(list_offset as usize, 0);
        }
        table.extend((records.len() as u16).to_be_bytes());
        for &(start, end, offset, len) in records {
            table.extend(start.to_be_bytes());
            table.extend(end.to_be_bytes());
            table.extend(offset.to_be_bytes());
            table.extend(len.to_be_bytes());
        }
        table.extend(docs);
        table
    }

    #[test]
    fn a_glyph_that_takes_long_to_draw_is_refused() {
        let fits = |defs: &str, glyph: &str| {
            let svg = format!(
                "<svg xmlns=\"{SVG_NS}\"><defs>{defs}</defs><g id=\"glyph1\">{glyph}</g></svg>"
            );
            parse_glyph_tree(&svg, 1, 1000)
                .is_some_and(|tree| take_draws(tree.root(), &mut { MAX_GLYPH_DRAWS }))
        };
        let circle = "<circle cx=\"500\" cy=\"500\" r=\"400\" opacity=\"0.5\"/>";
        assert!(fits("", &circle.repeat(4_000)));
        assert!(!fits("", &circle.repeat(17_000)));

        let mask = |shapes: usize| format!("<mask id=\"m\">{}</mask>", circle.repeat(shapes));
        let masked = "<g mask=\"url(#m)\"><rect width=\"900\" height=\"900\"/></g>";
        assert!(fits(&mask(100), &masked.repeat(10)));
        assert!(!fits(&mask(100), &masked.repeat(200)));

        let filter = |steps: usize| {
            let step = "<feGaussianBlur stdDeviation=\"9\"/>";
            format!("<filter id=\"f\">{}</filter>", step.repeat(steps))
        };
        let filtered = "<g filter=\"url(#f)\"><rect width=\"900\" height=\"900\"/></g>";
        assert!(fits(&filter(4), filtered));
        assert!(!fits(&filter(65), filtered));
    }

    #[test]
    fn svg_table_lookup_enforces_header_and_record_bounds() {
        let doc_a = b"<svg id='glyph1'/>";
        let doc_b = b"<svg id='glyph3'/>";
        let mut docs = Vec::new();
        docs.extend_from_slice(doc_a);
        docs.extend_from_slice(doc_b);
        let header_end = 2 + 12 * 2;
        let table = build_svg_table(
            0,
            10,
            &[
                (1, 2, header_end, doc_a.len() as u32),
                (3, 3, header_end + doc_a.len() as u32, doc_b.len() as u32),
            ],
            &docs,
        );

        assert_eq!(svg_document_for_glyph(&table, 5, 0), None);
        assert_eq!(svg_document_for_glyph(&table, 5, 1), Some(&doc_a[..]));
        assert_eq!(svg_document_for_glyph(&table, 5, 2), Some(&doc_a[..]));
        assert_eq!(svg_document_for_glyph(&table, 5, 3), Some(&doc_b[..]));
        assert_eq!(svg_document_for_glyph(&table, 3, 3), None);
        assert_eq!(svg_document_for_glyph(&table, 0, 1), None);

        // Version != 0, list_offset < 10, truncated header, overlapping header offset, overflow.
        let bad_version = build_svg_table(1, 10, &[(1, 1, 14, doc_a.len() as u32)], doc_a);
        assert_eq!(svg_document_for_glyph(&bad_version, 5, 1), None);

        let bad_list_offset = build_svg_table(0, 8, &[(1, 1, 14, doc_a.len() as u32)], doc_a);
        assert_eq!(svg_document_for_glyph(&bad_list_offset, 5, 1), None);

        let doc_inside_records = build_svg_table(0, 10, &[(1, 1, 10, 4)], doc_a);
        assert_eq!(svg_document_for_glyph(&doc_inside_records, 5, 1), None);

        let inverted_range = build_svg_table(0, 10, &[(3, 1, 14, doc_a.len() as u32)], doc_a);
        assert_eq!(svg_document_for_glyph(&inverted_range, 5, 2), None);

        let overflow_end = build_svg_table(0, 10, &[(1, 1, u32::MAX, 4)], doc_a);
        assert_eq!(svg_document_for_glyph(&overflow_end, 5, 1), None);
    }

    #[test]
    fn svgz_decoder_rejects_oversized_zip_bomb() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        // Compress > MAX_SVG_DOCUMENT_BYTES of zeroes into a tiny ~4 KiB gzip stream.
        let chunk = vec![b' '; 64 * 1024];
        for _ in 0..((MAX_SVG_DOCUMENT_BYTES / chunk.len()) + 2) {
            encoder.write_all(&chunk).unwrap();
        }
        let bomb = encoder.finish().unwrap();
        assert!(bomb.len() < 16 * 1024);
        assert!(decode_svg_document(&bomb).is_none());
    }

    #[test]
    fn pixel_bounds_guard_overflow_and_invalid_inputs() {
        let bounds = pixel_bounds_from_rect(1.2, -15.4, 17.8, 2.1).unwrap();
        assert_eq!(bounds.origin, point(DevicePixels(0), DevicePixels(-17)));
        assert_eq!(bounds.size.width.0, 19);
        assert_eq!(bounds.size.height.0, 21);

        for (l, t, r, b) in [
            (5.0, 0.0, 5.0, 10.0),
            (f32::NAN, 0.0, 10.0, 10.0),
            (0.0, f32::NEG_INFINITY, 10.0, 10.0),
            (0.0, 0.0, (MAX_BITMAP_GLYPH_DIM as f32) + 1.0, 10.0),
            (0.0, 0.0, 10.0, (MAX_BITMAP_GLYPH_DIM as f32) + 1.0),
            (i32::MAX as f32, 0.0, (i32::MAX as f32) + 5.0, 10.0),
            (
                MAX_BITMAP_GLYPH_ORIGIN + 10.0,
                0.0,
                MAX_BITMAP_GLYPH_ORIGIN + 20.0,
                10.0,
            ),
        ] {
            assert!(
                pixel_bounds_from_rect(l, t, r, b).is_none(),
                "expected None for ({l}, {t}, {r}, {b})"
            );
        }
    }

    #[test]
    fn cpal_variable_resolution_handles_palette_and_fallbacks() {
        let palette = [
            PaletteColor {
                red: 0x12,
                green: 0x34,
                blue: 0x56,
                alpha: 0xFF,
            },
            PaletteColor {
                red: 0xAA,
                green: 0xBB,
                blue: 0xCC,
                alpha: 0x80,
            },
        ];
        let svg = r#"<svg><rect fill="var(--color0, yellow)" stroke="var(--color1, rgb(1, 2, 3))"/><rect fill="var(--color9, rgb(0, 255, 0))"/></svg>"#;
        let resolved = resolve_cpal_variables(svg, &palette);
        assert_eq!(
            resolved,
            r##"<svg><rect fill="#123456" stroke="#aabbcc80"/><rect fill="rgb(0, 255, 0)"/></svg>"##
        );
    }
}
