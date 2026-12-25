//! Painting many primitives: draw-order assignment (`BoundsTree`), `Scene::finish`
//! sorting and batching, and, through a window, everything from paint to GPU submission.
//!
//! The `random` cases are the general workload: seeded rectangles of every size,
//! scattered and overlapping, painted as a mix of quads, shadows, underlines, filled paths
//! and text. `SEED` and `ITERATIONS` choose the seeds as for `#[gpui::test]`. The fixed
//! patterns isolate the geometry that decides an ordering structure's best and worst
//! cases, such as many primitives overlapping one another (`overlap`, `nested`) or sharing
//! one axis (`stripes`), so a change in `random` can be traced to the shape that caused it.
//! `editor` instead puts text runs over row backgrounds, selections and diagnostics
//! and paints an overlapping completion menu last. Counts refer to input records;
//! a single text record expands to multiple glyphs.

use std::{cell::Cell, collections::HashMap, fmt, hint::black_box, rc::Rc, time::Duration};

use gpui::{
    App, AtlasChanges, AtlasTextureId, AtlasTextureKind, AtlasTile, Background, BenchAppContext,
    Bounds, BoxShadow, ContentMask, Context, Corners, DamageRegion, DevicePixels, FrameDamage,
    FrameTarget, Hitbox, HitboxBehavior, Hsla, IntoElement, PaintCustom, PaintedPath, Path,
    PathBuilder, Pixels, Quad, Render, Scene, SharedString, Styled, TextAlign, TextRun, TileId,
    TransformationMatrix, UnderlineStyle, Window, canvas, fill, hsla, point,
    private::rand::{Rng as _, SeedableRng as _, rngs::StdRng},
    px, size,
};

#[derive(Clone, Copy)]
enum Pattern {
    Grid,
    Stripes,
    Overlap,
    Nested,
    Clusters,
    Overlay,
    Editor,
    Random { seed: u64 },
}

struct Case {
    pattern: Pattern,
    count: usize,
}

impl fmt::Display for Case {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.pattern {
            Pattern::Grid => "grid",
            Pattern::Stripes => "stripes",
            Pattern::Overlap => "overlap",
            Pattern::Nested => "nested",
            Pattern::Clusters => "clusters",
            Pattern::Overlay => "overlay",
            Pattern::Editor => "editor",
            Pattern::Random { seed } => {
                return write!(formatter, "random-{}-seed-{seed}", self.count);
            }
        };
        write!(formatter, "{name}-{}", self.count)
    }
}

fn cases() -> Vec<Case> {
    let (seeds, _) = gpui::calculate_seeds(2, &[]);
    let seeds = seeds.collect::<Vec<_>>();
    [256, 1_024, 4_096]
        .into_iter()
        .flat_map(|count| {
            seeds
                .iter()
                .map(|&seed| Pattern::Random { seed })
                .chain([
                    Pattern::Grid,
                    Pattern::Stripes,
                    Pattern::Overlap,
                    Pattern::Nested,
                    Pattern::Clusters,
                    Pattern::Overlay,
                    Pattern::Editor,
                ])
                .map(move |pattern| Case { pattern, count })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[derive(Clone)]
enum Kind {
    Quad,
    Shadow,
    Underline,
    /// Built and binned before timing, since binning would otherwise dominate what these
    /// cases are for. The window paints `path`, and the scene takes a copy of `painted`.
    Path {
        path: Path,
        painted: PaintedPath,
    },
    Text(SharedString),
}

#[derive(Clone)]
struct Rectangle {
    bounds: Bounds<Pixels>,
    background: Background,
    color: Hsla,
    kind: Kind,
}

fn random_rectangles(seed: u64, count: usize, extent: f32) -> Rc<[Rectangle]> {
    let mut rng = StdRng::seed_from_u64(seed);
    // Log-uniform sizes: mostly small primitives, with a long tail of large ones that
    // overlap many others, as in a real window.
    let (smallest, largest) = (2f32.ln(), (extent * 0.6).ln());
    (0..count)
        .map(|_| {
            let width = rng.random_range(smallest..largest).exp();
            let height = rng.random_range(smallest..largest).exp();
            let origin = point(
                px(32. + rng.random_range(0.0..extent - width)),
                px(32. + rng.random_range(0.0..extent - height)),
            );
            let bounds = Bounds::new(origin, size(px(width), px(height)));
            let color = hsla(rng.random_range(0.0..1.0), 0.8, 0.5, 1.);
            let kind = match rng.random_range(0..20) {
                0..9 => Kind::Quad,
                9..11 => Kind::Shadow,
                11..13 => Kind::Underline,
                13..16 => triangle(bounds).map_or(Kind::Quad, |path| Kind::Path {
                    painted: PaintedPath::new(path.clone(), 1., scene_content_mask(), color.into()),
                    path,
                }),
                _ => {
                    let length = rng.random_range(1..12);
                    Kind::Text("Ag3 Wq7 fixture"[..length].to_string().into())
                }
            };
            Rectangle {
                bounds,
                background: color.into(),
                color,
                kind,
            }
        })
        .collect::<Vec<_>>()
        .into()
}

fn triangle(bounds: Bounds<Pixels>) -> Option<Path> {
    let mut path = PathBuilder::fill();
    path.move_to(bounds.origin);
    path.line_to(bounds.top_right());
    path.line_to(bounds.bottom_left() + point(bounds.size.width / 2., px(0.)));
    path.close();
    path.build().ok()
}

// Completion list, documentation, then a tooltip over the documentation.
fn overlay_count(count: usize) -> usize {
    match count {
        256 => 1,
        1024 => 2,
        4096 => 3,
        _ => unreachable!(),
    }
}

fn editor_rectangles(count: usize, extent: f32) -> Rc<[Rectangle]> {
    let mut output = Vec::with_capacity(count);
    let mut push = |x: f32, y: f32, width: f32, height: f32, rgb, kind| {
        let color = Hsla::from(gpui::rgb(rgb));
        output.push(Rectangle {
            bounds: Bounds::new(point(px(x + 32.), px(y + 32.)), size(px(width), px(height))),
            background: color.into(),
            color,
            kind,
        });
    };
    let rows = 32;
    let line = extent / rows as f32;
    // Scale text density rather than repeating the whole frame on top of itself.
    let overlays = overlay_count(count);
    let text_budget = count - rows * 2 - 16 - overlays * 16;
    for row in 0..rows {
        let runs = text_budget / rows + usize::from(row < text_budget % rows);
        let y = row as f32 * line;
        push(
            0.,
            y,
            extent,
            line,
            if row == 7 { 0x354465 } else { 0x21252b },
            Kind::Quad,
        );
        push(
            4.,
            y,
            24.,
            line,
            0x798392,
            Kind::Text(format!("{row:02}").into()),
        );
        let text_runs = runs.min(32);
        let width = (extent - 48.) / text_runs as f32;
        // The largest case also models a minimap: many small highlight blocks
        // above the row background, without overprinting extra glyphs.
        for block in 0..runs - text_runs {
            let x = 36. + (block % 31) as f32 * 12.;
            push(
                x,
                y + 1. + (block / 31) as f32 * 4.,
                9.,
                2.,
                0x343945,
                Kind::Quad,
            );
        }
        for run in 0..text_runs {
            let x = 36. + run as f32 * width;
            let (token, color) = match (row + run) % 4 {
                0 => ("let", 0xc678dd),
                1 => ("item", 0xd5dce7),
                2 => ("=", 0x56b6c2),
                _ => ("42;", 0xd19a66),
            };
            let len = ((width / 8.).floor() as usize).clamp(1, token.len());
            push(
                x,
                y,
                width,
                12.,
                color,
                Kind::Text(token[..len].to_owned().into()),
            );
        }
        if row < rows / 2 {
            push(36., y + line - 2., 54., 1., 0xed727c, Kind::Underline);
        }
    }
    for (layer, label) in ["completion_item", "Documentation", "Go to definition"]
        .into_iter()
        .take(overlays)
        .enumerate()
    {
        // Each shadow crosses text in the preceding layer. This forces a new
        // ordering boundary rather than just adding more glyphs to one batch.
        let left = 64. + layer as f32 * 84.;
        let top = 72. + layer as f32 * 48.;
        push(left, top, 220., 160., 0x151619, Kind::Shadow);
        push(left, top, 220., 160., 0x343945, Kind::Quad);
        for row in 0..7 {
            let y = top + 4. + row as f32 * 21.;
            push(
                left + 4.,
                y,
                212.,
                21.,
                if row == 2 { 0x415b80 } else { 0x343945 },
                Kind::Quad,
            );
            push(left + 14., y, 180., 14., 0xe2e7eb, Kind::Text(label.into()));
        }
    }
    assert_eq!(output.len(), count);
    output.into()
}

fn rectangles(case: &Case, extent: f32) -> Rc<[Rectangle]> {
    if let Pattern::Editor = case.pattern {
        return editor_rectangles(case.count, extent);
    }
    if let Pattern::Random { seed } = case.pattern {
        return random_rectangles(seed, case.count, extent);
    }
    let columns = (case.count as f32).sqrt().ceil() as usize;
    let cell = extent / columns as f32;
    let stripe_count = (extent / 4.).floor() as usize;
    (0..case.count)
        .map(|index| {
            let grid_origin = point(
                px(32. + (index % columns) as f32 * cell),
                px(32. + (index / columns) as f32 * cell),
            );
            let bounds = match case.pattern {
                Pattern::Grid => Bounds::new(grid_origin, size(px(cell * 0.4), px(cell * 0.4))),
                Pattern::Stripes => Bounds::new(
                    point(px(32.), px(32. + (index % stripe_count) as f32 * 4.)),
                    size(px(extent), px(2.)),
                ),
                Pattern::Overlap => {
                    Bounds::new(point(px(32.), px(32.)), size(px(extent), px(extent)))
                }
                Pattern::Nested => {
                    let inset = extent * 0.3 * index as f32 / case.count as f32;
                    Bounds::new(
                        point(px(32. + inset), px(32. + inset)),
                        size(px(extent - 2. * inset), px(extent - 2. * inset)),
                    )
                }
                Pattern::Clusters => {
                    let origin = 32. + (index % 2) as f32 * extent * 0.55;
                    Bounds::new(
                        point(px(origin), px(origin)),
                        size(px(extent * 0.4), px(extent * 0.4)),
                    )
                }
                Pattern::Overlay if index % 64 == 0 => {
                    Bounds::new(point(px(32.), px(32.)), size(px(extent), px(extent)))
                }
                Pattern::Editor => unreachable!(),
                Pattern::Overlay | Pattern::Random { .. } => {
                    Bounds::new(grid_origin, size(px(cell * 0.4), px(cell * 0.4)))
                }
            };
            let color = hsla(index as f32 / case.count as f32, 1., 0.5, 1.);
            Rectangle {
                bounds,
                background: color.into(),
                color,
                kind: Kind::Quad,
            }
        })
        .collect::<Vec<_>>()
        .into()
}

struct OrderingView {
    rectangles: Rc<[Rectangle]>,
}

impl Render for OrderingView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let rectangles = self.rectangles.clone();
        canvas(
            |_, _, _| {},
            move |_, _, window, cx| {
                for rectangle in rectangles.iter() {
                    paint(rectangle, window, cx);
                }
            },
        )
        .size_full()
    }
}

fn paint(rectangle: &Rectangle, window: &mut Window, cx: &mut App) {
    match &rectangle.kind {
        Kind::Quad => window.paint_quad(fill(rectangle.bounds, rectangle.background)),
        Kind::Shadow => window.paint_drop_shadows(
            rectangle.bounds,
            Corners::all(px(4.)),
            &[BoxShadow {
                color: rectangle.color,
                offset: point(px(0.), px(2.)),
                blur_radius: px(6.),
                spread_radius: px(0.),
                inset: false,
            }],
        ),
        Kind::Underline => window.paint_underline(
            rectangle.bounds.origin,
            rectangle.bounds.size.width,
            &UnderlineStyle {
                thickness: rectangle.bounds.size.height.min(px(4.)),
                color: Some(rectangle.color),
                wavy: false,
            },
        ),
        Kind::Path { path, .. } => window.paint_path(path.clone(), rectangle.color),
        // Shaped every frame, as the text element does; the line layout cache makes
        // repeated shaping a lookup.
        Kind::Text(text) => {
            let font_size = rectangle.bounds.size.height.clamp(px(8.), px(32.));
            let run = TextRun {
                len: text.len(),
                font: window.text_style().font(),
                color: rectangle.color,
                background_color: None,
                underline: None,
                strikethrough: None,
            };
            let line = window
                .text_system()
                .shape_line(text.clone(), font_size, &[run], None);
            line.paint(
                rectangle.bounds.origin,
                font_size,
                TextAlign::Left,
                None,
                window,
                cx,
            )
            .expect("benchmark text must paint");
        }
    }
}

/// Stands in for one glyph's atlas tile. Spread over a few textures, as glyphs of
/// different sizes and fonts are, so batching by texture is exercised.
fn glyph_tile(index: usize) -> AtlasTile {
    AtlasTile {
        texture_id: AtlasTextureId {
            index: (index % 3) as u32,
            kind: AtlasTextureKind::Monochrome,
        },
        tile_id: TileId(index as u32),
        padding: 0,
        bounds: Bounds::new(
            point(DevicePixels(0), DevicePixels(0)),
            size(DevicePixels(16), DevicePixels(16)),
        ),
    }
}

fn scene_content_mask() -> ContentMask<Pixels> {
    ContentMask {
        bounds: Bounds::new(point(px(0.), px(0.)), size(px(1_024.), px(1_024.))),
    }
}

fn build_scene(scene: &mut Scene, rectangles: &[Rectangle]) {
    insert_primitives(scene, rectangles);
    scene.finish();
}

fn insert_primitives(scene: &mut Scene, rectangles: &[Rectangle]) {
    scene.clear();
    let content_mask = scene_content_mask().scale(1.);
    for (index, rectangle) in rectangles.iter().enumerate() {
        let bounds = rectangle.bounds.scale(1.);
        match &rectangle.kind {
            Kind::Quad => scene.insert_primitive(gpui::Quad {
                order: 0,
                border_style: Default::default(),
                corner_curve: Default::default(),
                bounds,
                content_mask,
                background: rectangle.background,
                border_color: Default::default(),
                corner_radii: Default::default(),
                border_widths: Default::default(),
            }),
            Kind::Shadow => scene.insert_primitive(gpui::Shadow {
                order: 0,
                blur_radius: gpui::ScaledPixels(6.),
                bounds: bounds.dilate(gpui::ScaledPixels(18.)),
                corner_radii: Corners::default(),
                content_mask,
                color: rectangle.color,
                shape_bounds: bounds,
                shape_corner_radii: Corners::all(gpui::ScaledPixels(4.)),
                inset: false.into(),
                corner_curve: Default::default(),
                pad: 0,
            }),
            Kind::Underline => scene.insert_primitive(gpui::Underline {
                order: 0,
                wave_thickness: gpui::ScaledPixels(0.),
                bounds,
                content_mask,
                color: rectangle.color,
                thickness: bounds.size.height.min(gpui::ScaledPixels(4.)),
                wavy: Default::default(),
            }),
            Kind::Path { painted, .. } => scene.insert_primitive(painted.clone()),
            Kind::Text(text) => {
                let glyph_size = bounds.size.height.min(gpui::ScaledPixels(32.));
                for glyph in 0..text.len() {
                    let origin = bounds.origin
                        + point(glyph_size * (glyph as f32 * 0.6), gpui::ScaledPixels(0.));
                    scene.insert_primitive(gpui::MonochromeSprite {
                        order: 0,
                        animation: gpui::SpriteAnimationId::NONE,
                        tile: glyph_tile(index + glyph),
                        bounds: Bounds::new(origin, size(glyph_size * 0.6, glyph_size)),
                        content_mask,
                        color: rectangle.color,
                        transformation: TransformationMatrix::unit(),
                    });
                }
            }
        }
    }
}

fn scene_finish(criterion: &mut criterion::Criterion<gpui::BenchMeasurement>) {
    let mut group = criterion.benchmark_group("Primitives/finish");
    for case in cases() {
        let mut fixture = None;
        group.bench_function(case.to_string(), |bencher| {
            let rectangles = fixture.get_or_insert_with(|| rectangles(&case, 512.));
            bencher.iter_batched_ref(
                || {
                    let mut scene = Scene::default();
                    insert_primitives(&mut scene, rectangles);
                    scene
                },
                |scene| scene.finish(),
                criterion::BatchSize::LargeInput,
            );
        });
    }
    // The overlay follows text on its card. The next disjoint card starts at a lower order.
    for count in [128, 512, 2048] {
        let cards = backdrop_cards(count, 0);
        let prepare = || {
            let mut scene = Scene::default();
            scene.set_composite_recording(true);
            for card in &cards {
                scene.push_composite_group();
                scene.insert_primitive(card.base);
                scene.insert_primitive(gpui::Underline {
                    order: 0,
                    bounds: card.base.bounds,
                    content_mask: card.base.content_mask,
                    color: hsla(0.6, 0.8, 0.5, 1.),
                    thickness: gpui::ScaledPixels(1.),
                    wave_thickness: gpui::ScaledPixels(0.),
                    wavy: Default::default(),
                });
                scene.insert_primitive(card.cover);
                scene.pop_composite_group();
            }
            scene
        };
        group.bench_function(format!("grouped-cards-{count}"), |bencher| {
            assert!(!prepare().quads.is_sorted_by_key(|quad| quad.order));
            bencher.iter_batched_ref(
                prepare,
                |scene| scene.finish(),
                criterion::BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

#[derive(Clone, Copy)]
enum DamageChange {
    DistantColors,
    AllColors,
    OneColor,
    RotateBlocks,
}

const DAMAGE_CELL_PITCH: usize = 16;
const DAMAGE_QUAD_INSET: usize = 2;
const DAMAGE_QUAD_SIZE: usize = 8;

fn damage_scene(side: usize, order_offset: usize, recolor: impl Fn(usize) -> bool) -> Scene {
    let count = side * side;
    let rectangles = (0..count)
        .map(|index| {
            let cell = (index + order_offset) % count;
            let x = cell % side * DAMAGE_CELL_PITCH + DAMAGE_QUAD_INSET;
            let y = cell / side * DAMAGE_CELL_PITCH + DAMAGE_QUAD_INSET;
            let color = hsla(if recolor(cell) { 0.6 } else { 0.1 }, 0.8, 0.5, 1.);
            Rectangle {
                bounds: Bounds::new(
                    point(px(x as f32), px(y as f32)),
                    size(px(DAMAGE_QUAD_SIZE as f32), px(DAMAGE_QUAD_SIZE as f32)),
                ),
                background: color.into(),
                color,
                kind: Kind::Quad,
            }
        })
        .collect::<Vec<_>>();
    let mut scene = Scene::default();
    build_scene(&mut scene, &rectangles);
    scene
}

fn damage_cell_region(side: usize, cell: usize) -> DamageRegion {
    let x = (cell % side * DAMAGE_CELL_PITCH + DAMAGE_QUAD_INSET) as i32;
    let y = (cell / side * DAMAGE_CELL_PITCH + DAMAGE_QUAD_INSET) as i32;
    // Учитываем запас в один пиксель для сглаживания краёв.
    DamageRegion {
        left: x - 1,
        top: y - 1,
        right: x + DAMAGE_QUAD_SIZE as i32 + 1,
        bottom: y + DAMAGE_QUAD_SIZE as i32 + 1,
    }
}

fn frame_damage_advance(criterion: &mut criterion::Criterion<gpui::BenchMeasurement>) {
    let mut group = criterion.benchmark_group("FrameDamage/advance");
    let atlas = AtlasChanges::default();
    // Две правки на концах последовательности оставляют между ними длинный ряд совпадений.
    for (name, side, change) in [
        ("distant-colors", 8, DamageChange::DistantColors),
        ("distant-colors", 32, DamageChange::DistantColors),
        ("distant-colors", 64, DamageChange::DistantColors),
        ("all-colors", 8, DamageChange::AllColors),
        ("all-colors", 32, DamageChange::AllColors),
        ("all-colors", 64, DamageChange::AllColors),
        ("one-color", 64, DamageChange::OneColor),
        ("rotate-blocks", 32, DamageChange::RotateBlocks),
    ] {
        let count = side * side;
        let extent = (side * DAMAGE_CELL_PITCH) as u32;
        let target = FrameTarget {
            width: extent,
            height: extent,
            clear_color: [0., 0., 0., 1.],
        };
        let mut fixture = None;
        let report = bench_metrics::MetricReport::new();
        group.bench_function(criterion::BenchmarkId::new(name, count), |bencher| {
            let (scenes, frame_damage, next) = fixture.get_or_insert_with(|| {
                let offset = match change {
                    DamageChange::RotateBlocks => count / 4,
                    _ => 0,
                };
                let scenes = [
                    damage_scene(side, 0, |_| false),
                    damage_scene(side, offset, |cell| match change {
                        DamageChange::DistantColors => cell == 0 || cell == count - 1,
                        DamageChange::AllColors => true,
                        DamageChange::OneColor => cell == count / 2,
                        DamageChange::RotateBlocks => false,
                    }),
                ];
                assert!(scenes.iter().all(|scene| scene.len() == count));

                let mut frame_damage = FrameDamage::default();
                frame_damage.advance(&scenes[0], &atlas, target, 1);
                for scene in [&scenes[1], &scenes[0]] {
                    let damage = frame_damage.advance(scene, &atlas, target, 1);
                    let regions = damage.separate_regions();
                    match change {
                        DamageChange::DistantColors => {
                            assert_eq!(regions.len(), 2);
                            assert!(regions.contains(&damage_cell_region(side, 0)));
                            assert!(regions.contains(&damage_cell_region(side, count - 1)));
                        }
                        DamageChange::OneColor => {
                            assert_eq!(regions.as_slice(), &[damage_cell_region(side, count / 2)]);
                        }
                        DamageChange::AllColors | DamageChange::RotateBlocks => {
                            let changed_count = if offset == 0 { count } else { offset };
                            let first = damage_cell_region(side, 0);
                            let last = damage_cell_region(side, changed_count - 1);
                            assert_eq!(
                                damage.bounds,
                                DamageRegion {
                                    right: last.right,
                                    bottom: last.bottom,
                                    ..first
                                },
                            );
                            for cell in 0..changed_count {
                                let expected = damage_cell_region(side, cell);
                                assert!(regions.iter().any(|r| r.intersect(expected) == expected));
                            }
                        }
                    }
                }
                (scenes, frame_damage, 1)
            });
            report.iter(bencher, || {
                let damage = frame_damage.advance(&scenes[*next], &atlas, target, 1);
                *next ^= 1;
                black_box(damage)
            });
        });
        report.print("  ");
    }
    group.finish();
}

fn damage_path(index: usize, contours_side: usize) -> Path {
    let origin = point(px((index % 32 * 32) as f32), px((index / 32 * 32) as f32));
    let mut path = PathBuilder::fill();
    for row in 0..contours_side {
        for column in 0..contours_side {
            let contour = origin + point(px((column * 8 + 4) as f32), px((row * 8 + 4) as f32));
            let at = |x, y| contour + point(px(x), px(y));
            path.move_to(at(0., -2.));
            path.curve_to(at(2., 0.), at(2., -2.));
            path.curve_to(at(0., 2.), at(2., 2.));
            path.curve_to(at(-2., 0.), at(-2., 2.));
            path.curve_to(at(0., -2.), at(-2., -2.));
            path.close();
        }
    }
    path.build().expect("замкнутые контуры пути")
}

fn frame_damage_paths(criterion: &mut criterion::Criterion<gpui::BenchMeasurement>) {
    let mut group = criterion.benchmark_group("FrameDamage/paths");
    let mask = scene_content_mask();
    let target = FrameTarget {
        width: mask.bounds.size.width.as_f32() as u32,
        height: mask.bounds.size.height.as_f32() as u32,
        clear_color: [0., 0., 0., 1.],
    };
    for (name, count, contours_side, reuse) in [
        ("warm-icons", 1, 3, true),
        ("warm-icons", 128, 3, true),
        ("warm-icons", 1_024, 3, true),
        ("warm-complex", 1, 16, true),
        ("fresh-complex-with-scene-build", 1, 16, false),
    ] {
        let report = gpui::MetricReport::new();
        let mut fixture = None;
        group.bench_function(criterion::BenchmarkId::new(name, count), |bencher| {
            let advance = fixture.get_or_insert_with(|| {
                let paths: Vec<_> = (0..count)
                    .map(|index| damage_path(index, contours_side))
                    .collect();
                let build_scene = move |variant| {
                    let mut scene = Scene::default();
                    for (index, path) in paths.iter().enumerate() {
                        let hue = if index == 0 && variant == 1 { 0.6 } else { 0.1 };
                        let color = hsla(hue, 0.8, 0.5, 1.);
                        scene.insert_primitive(PaintedPath::new(
                            path.clone(),
                            1.,
                            mask,
                            color.into(),
                        ));
                    }
                    scene.finish();
                    scene
                };
                let atlas = AtlasChanges::default();
                let mut frame_damage = FrameDamage::default();
                let first = build_scene(0);
                assert_eq!(first.paths.len(), count);
                assert!(first.paths.iter().all(|path| path.tile_count() > 0));
                let bounds = first.paths[0].bounds();
                let expected = DamageRegion {
                    left: bounds.left().as_f32().floor() as i32 - 1,
                    top: bounds.top().as_f32().floor() as i32 - 1,
                    right: bounds.right().as_f32().ceil() as i32 + 1,
                    bottom: bounds.bottom().as_f32().ceil() as i32 + 1,
                };
                frame_damage.advance(&first, &atlas, target, 1);
                let scenes = if reuse {
                    // При одинаковой маске обе сцены держат одни и те же тайлы.
                    Some([first, build_scene(1)])
                } else {
                    drop(first);
                    None
                };
                let mut advance = move |variant: usize| {
                    let fresh;
                    let scene = match &scenes {
                        Some(scenes) => &scenes[variant],
                        None => {
                            // Замер включает построение PaintedPath и Scene и освобождение
                            // сцены: к следующему кадру у Path остаётся лишь слабая ссылка на тайлы.
                            fresh = build_scene(variant);
                            &fresh
                        }
                    };
                    frame_damage.advance(scene, &atlas, target, 1)
                };
                assert!(advance(0).separate_regions().is_empty());
                for variant in [1, 0] {
                    assert_eq!(advance(variant).separate_regions().as_slice(), &[expected]);
                }
                let mut next = 1;
                move || {
                    let damage = advance(next);
                    next ^= 1;
                    black_box(damage)
                }
            });
            report.iter(bencher, advance);
        });
        report.print("  ");
    }
    group.finish();
}

fn scene_ordering(criterion: &mut criterion::Criterion<gpui::BenchMeasurement>) {
    let mut group = criterion.benchmark_group("Primitives/scene");
    for case in cases() {
        let mut fixture = None;
        let report = bench_metrics::MetricReport::new();
        group.bench_function(case.to_string(), |bencher| {
            // Criterion invokes this closure only for selected cases. In particular,
            // --list and a paint-only filter must not build every scene.
            let (rectangles, scene) =
                fixture.get_or_insert_with(|| (rectangles(&case, 512.), Scene::default()));
            report.iter(bencher, || {
                build_scene(scene, rectangles);
                std::hint::black_box(&*scene);
            });
        });
        report.print("  ");
        if let Some((_, scene)) = &fixture {
            scene.report_scene_stats(format_args!("Primitives/scene/{case}"));
        }
    }
    group.finish();
    scene_backdrop(criterion);
    frame_damage_advance(criterion);
    frame_damage_paths(criterion);
}

struct BackdropCard {
    base: Quad,
    effect: Option<PaintCustom>,
    cover: Quad,
}

fn backdrop_cards(count: usize, effects: usize) -> Vec<BackdropCard> {
    const STEP: u32 = 96;
    const EFFECT_SIZE: f32 = 88.;
    let columns = count.isqrt();
    let frame = [columns as u32 * STEP, count.div_ceil(columns) as u32 * STEP];
    let bounds =
        |x, y, extent| Bounds::new(point(px(x), px(y)), size(px(extent), px(extent))).scale(1.);
    (0..count)
        .map(|index| {
            let x = (index % columns) as f32 * STEP as f32;
            let y = (index / columns) as f32 * STEP as f32;
            let clip = ContentMask {
                bounds: bounds(x, y, EFFECT_SIZE),
            };
            // Подложка полностью скрыта перекрытием, а край эффекта виден.
            BackdropCard {
                base: Quad {
                    bounds: bounds(x + 16., y + 16., 16.),
                    content_mask: clip,
                    background: hsla(0.6, 0.8, 0.5, 0.8).into(),
                    ..Default::default()
                },
                effect: (index >= count - effects).then(|| {
                    PaintCustom::backdrop_effect(
                        Rc::new(gpui::test_effects::inversion(
                            [x, y, EFFECT_SIZE, EFFECT_SIZE],
                            frame,
                        )),
                        clip,
                    )
                }),
                cover: Quad {
                    bounds: bounds(x, y, 80.),
                    content_mask: clip,
                    background: gpui::black().into(),
                    ..Default::default()
                },
            }
        })
        .collect()
}

fn insert_backdrop_cards(scene: &mut Scene, cards: &[BackdropCard]) {
    for card in cards {
        scene.insert_primitive(card.base);
        if let Some(effect) = &card.effect {
            scene.insert_primitive(effect.clone());
        }
        scene.insert_primitive(card.cover);
    }
}

fn check_backdrop_scene(scene: &Scene, cards: &[BackdropCard], effects: usize) {
    let quads: HashMap<_, _> = scene
        .quads
        .iter()
        .map(|quad| (quad.bounds, quad.order))
        .collect();
    let customs: HashMap<_, _> = scene
        .customs
        .iter()
        .map(|custom| (custom.bounds, custom.order))
        .collect();
    assert_eq!(scene.quads.len(), quads.len());
    assert_eq!(scene.customs.len(), effects);
    for card in cards {
        let cover_order = quads[&card.cover.bounds];
        if let Some(effect) = &card.effect {
            let base_order = quads[&card.base.bounds];
            let effect_order = customs[&effect.bounds];
            assert!(base_order <= effect_order && effect_order < cover_order);
        }
    }
    if effects < cards.len() {
        assert!(scene.quads.len() < cards.len() * 2);
    }
}

fn scene_backdrop(criterion: &mut criterion::Criterion<gpui::BenchMeasurement>) {
    let mut group = criterion.benchmark_group("Primitives/backdrop");
    for (count, effects) in [
        (16, 16),
        (64, 64),
        (256, 256),
        (1_024, 1_024),
        (4_096, 4_096),
        (1_024, 0),
        (1_024, 1),
    ] {
        let case = format!("{count}-cards-{effects}-effects");
        let mut fixture = None;
        let report = bench_metrics::MetricReport::new();
        group.bench_function(criterion::BenchmarkId::new("finish", &case), |bencher| {
            let cards = fixture.get_or_insert_with(|| backdrop_cards(count, effects));
            let prepare = || {
                let mut scene = Scene::default();
                insert_backdrop_cards(&mut scene, cards);
                scene
            };
            let mut scene = prepare();
            scene.finish();
            check_backdrop_scene(&scene, cards, effects);

            let mut iterations = 0;
            report.discard_pending();
            bencher.iter_batched_ref(
                || {
                    iterations += 1;
                    prepare()
                },
                Scene::finish,
                criterion::BatchSize::LargeInput,
            );
            report.record_sample(iterations);
        });
        report.print("  ");

        let report = bench_metrics::MetricReport::new();
        group.bench_function(criterion::BenchmarkId::new("scene", &case), |bencher| {
            let cards = fixture.get_or_insert_with(|| backdrop_cards(count, effects));
            let mut scene = Scene::default();
            report.iter(bencher, || {
                scene.clear();
                insert_backdrop_cards(&mut scene, cards);
                scene.finish();
                black_box(&scene);
            });
            check_backdrop_scene(&scene, cards, effects);
        });
        report.print("  ");
    }
    group.finish();
}

// Like line painting, give each row a single layer. Keep glyphs on one atlas
// texture so sorting doesn't obscure the cost of recording and replaying them.
fn insert_lines(scene: &mut Scene, lines: usize) {
    let content_mask = scene_content_mask().scale(1.);
    for row in 0..lines {
        scene.push_layer();
        for column in 0..80 {
            let mut tile = glyph_tile(row * 80 + column);
            tile.texture_id.index = 0;
            scene.insert_primitive(gpui::MonochromeSprite {
                order: 0,
                animation: gpui::SpriteAnimationId::NONE,
                tile,
                bounds: Bounds::new(
                    point(px(column as f32 * 8.), px(row as f32 * 16.)),
                    size(px(8.), px(15.)),
                )
                .scale(1.),
                content_mask,
                color: Hsla::default(),
                transformation: TransformationMatrix::unit(),
            });
        }
        scene.pop_layer();
    }
}

fn text_lines(criterion: &mut criterion::Criterion<gpui::BenchMeasurement>) {
    let mut group = criterion.benchmark_group("Primitives/lines");
    for lines in [4, 32, 64] {
        let report = bench_metrics::MetricReport::new();
        group.bench_function(format!("record-{lines}"), |bencher| {
            let mut scene = Scene::default();
            let mut build = || {
                scene.clear();
                insert_lines(&mut scene, lines);
                scene.finish();
                std::hint::black_box(&scene);
            };
            build(); // Warm the reusable frame buffers.
            report.iter(bencher, build);
            assert_eq!(scene.monochrome_sprites.len(), lines * 80);
            for (index, sprite) in scene.monochrome_sprites.iter().enumerate() {
                assert_eq!(sprite.tile.tile_id, TileId(index as u32));
                assert_eq!(sprite.order, 1);
            }
        });
        report.print("  ");
    }
    group.finish();
}

#[gpui::bench(inputs = cases(), input_name = "case", group = "Primitives/paint", fps = 120)]
fn paint_rectangles(case: &Case, cx: &mut BenchAppContext) {
    let mut window = cx.add_empty_window();
    let extent = window.update(|window, _| {
        let viewport = window.viewport_size();
        (viewport.width.as_f32().min(viewport.height.as_f32()) - 64.).min(512.)
    });
    let rectangles = rectangles(case, extent);
    let root =
        window.update(|window, cx| window.replace_root(cx, |_, _| OrderingView { rectangles }));
    cx.run_until_idle();
    window.update(|window, _| window.refresh());
    cx.run_until_idle();
    cx.bench_renderer(root, |_, _, cx| cx.notify());
    window.update(|window, _| {
        if matches!(case.pattern, Pattern::Editor) {
            let scene = window.rendered_scene();
            let counts = scene.primitive_counts();
            assert!(
                counts.shadows == overlay_count(case.count)
                    && counts.underlines == 16
                    && counts.monochrome_sprites + counts.subpixel_sprites > 100,
                "incomplete editor frame: {counts:?}"
            );
            // Each popup must cover text drawn since the previous shadow,
            // including the first popup over the editor. Don't fix a batch count.
            assert!(
                scene.shadows.windows(2).all(|pair| {
                    pair[0].shape_bounds.intersects(&pair[1].shape_bounds)
                        && pair[0].order < pair[1].order
                }),
                "editor overlays must overlap across draw orders"
            );
            let mut previous = None;
            for shadow in &scene.shadows {
                let covers = |order, bounds| {
                    previous.is_none_or(|lower| order >= lower)
                        && order < shadow.order
                        && shadow.shape_bounds.intersects(bounds)
                };
                assert!(
                    scene
                        .monochrome_sprites
                        .iter()
                        .any(|s| covers(s.order, &s.bounds))
                        || scene
                            .subpixel_sprites
                            .iter()
                            .any(|s| covers(s.order, &s.bounds)),
                    "{case}: overlay at order {} does not cover preceding text",
                    shadow.order
                );
                previous = Some(shadow.order);
            }
        }
        window
            .rendered_scene()
            .report_scene_stats(format_args!("Primitives/paint/{case}"));
    });
    window.update(|window, _| window.remove_window());
    cx.run_until_idle();
}

#[derive(Clone, Copy)]
enum Repaint {
    Recolor(usize),
    Reclip,
    Rebuild,
}

impl Repaint {
    fn count(self) -> usize {
        match self {
            Self::Recolor(count) => count,
            Self::Reclip | Self::Rebuild => 2_000,
        }
    }
}

impl fmt::Display for Repaint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Recolor(_) => "recolor",
            Self::Reclip => "reclip",
            Self::Rebuild => "rebuild",
        };
        write!(f, "{name}-{}", self.count())
    }
}

// Как в примере paths_bench, но без наложения всех звёзд на одни и те же пиксели.
fn star(index: usize) -> Path {
    let origin = point(px((index % 50 * 20) as f32), px((index / 50 * 20) as f32));
    let mut path = PathBuilder::fill();
    path.move_to(origin + point(px(10.), px(2.)));
    for (x, y) in [
        (12., 8.),
        (18., 8.),
        (13., 12.),
        (15., 18.),
        (10., 14.),
        (5., 18.),
        (7., 12.),
        (2., 8.),
        (8., 8.),
    ] {
        path.line_to(origin + point(px(x), px(y)));
    }
    path.close();
    path.build().expect("контур звезды")
}

struct Stars {
    case: Repaint,
    paths: Rc<[Path]>,
    alternate: bool,
}

impl Stars {
    fn color(&self) -> Hsla {
        hsla(if self.alternate { 0.1 } else { 0.6 }, 1., 0.5, 1.)
    }
}

impl Render for Stars {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let paths = self.paths.clone();
        let case = self.case;
        let color = self.color();
        let width = if matches!(case, Repaint::Reclip) && self.alternate {
            990.
        } else {
            1_000.
        };
        let mask = ContentMask {
            bounds: Bounds::new(point(px(0.), px(0.)), size(px(width), px(800.))),
        };
        canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                window.with_content_mask(Some(mask), |window| {
                    for index in 0..case.count() {
                        let path = match case {
                            Repaint::Rebuild => star(index),
                            Repaint::Recolor(_) | Repaint::Reclip => paths[index].clone(),
                        };
                        window.paint_path(path, color);
                    }
                });
            },
        )
        .size_full()
    }
}

fn repaints() -> Vec<Repaint> {
    vec![
        Repaint::Recolor(32),
        Repaint::Recolor(256),
        Repaint::Recolor(2_000),
        Repaint::Reclip,
        Repaint::Rebuild,
    ]
}

#[gpui::bench(inputs = repaints(), input_name = "case", group = "PathRepaint", fps = 120)]
fn repaint_paths(case: &Repaint, cx: &mut BenchAppContext) {
    let mut window = cx.add_empty_window();
    window.simulate_resize(size(px(1_000.), px(800.)));
    let root = window.update(|window, cx| {
        window.replace_root(cx, |_, _| Stars {
            case: *case,
            paths: (0..case.count()).map(star).collect(),
            alternate: false,
        })
    });
    cx.run_until_idle();
    cx.bench_renderer(root.clone(), |view, _, cx| {
        view.alternate = !view.alternate;
        cx.notify();
    });
    window.update(|window, cx| {
        let paths = &window.rendered_scene().paths;
        assert_eq!(paths.len(), case.count());
        let color = Background::from(root.read(cx).color());
        let (mut paints, mut curves, mut tiles) = (Vec::new(), Vec::new(), Vec::new());
        for path in paths {
            assert!(path.tile_count() > 0);
            path.append_to(&mut paints, &mut curves, &mut tiles);
        }
        assert!(paints.iter().all(|paint| paint.color == color));
    });
    if let Repaint::Reclip = case {
        for (alternate, width) in [(true, 990.), (false, 1_000.)] {
            root.update(cx, |view, cx| {
                view.alternate = alternate;
                cx.notify();
            });
            cx.run_until_idle();
            window.update(|window, _| {
                let expected = px(width).scale(window.scale_factor()).ceil();
                let paths = &window.rendered_scene().paths;
                assert_eq!(paths.len(), case.count());
                for path in paths {
                    assert_eq!(path.content_mask().bounds.size.width, expected);
                }
            });
        }
    }
    window.update(|window, _| window.remove_window());
    cx.run_until_idle();
}

fn bin_winding_paths(criterion: &mut criterion::Criterion<gpui::BenchMeasurement>) {
    let diagonals: fn(usize) -> [(f32, f32); 4] = |index| {
        // Перемежаем удалённые X даже в коротком префиксе полос.
        let shift = (index as u32).reverse_bits() >> 22;
        let x = -40. + shift as f32 / 32.;
        let end_x = x + 120. + ((index * 7) % 17) as f32 * 0.5;
        [(x, -6.), (end_x, 108.), (end_x + 2., 108.), (x + 2., -6.)]
    };
    const ISLANDS: usize = 256;
    let sparse: fn(usize) -> [(f32, f32); 4] = |index| {
        let slot = (197 * index) % ISLANDS;
        let x = (slot % 32) as f32 * 52.;
        let y = (slot / 32) as f32 * 56. + (slot % 9) as f32 * 1.25;
        [(x, y), (x + 5., y + 1.), (x + 4., y + 5.), (x - 1., y + 4.)]
    };
    let mask = ContentMask {
        bounds: Bounds::new(point(px(-64.), px(-16.)), size(px(1_792.), px(512.))),
    };
    let mut group = criterion.benchmark_group("PathBinning/winding");
    for (name, count, contour) in [
        ("diagonals", 64, diagonals),
        ("diagonals", 256, diagonals),
        ("diagonals", 768, diagonals),
        ("sparse", ISLANDS, sparse),
    ] {
        let id = criterion::BenchmarkId::new(name, count);
        let report = bench_metrics::MetricReport::new();
        let mut fixture = None;
        group.bench_function(id, |bencher| {
            let path = fixture.get_or_insert_with(|| {
                let mut builder = PathBuilder::fill();
                for index in 0..count {
                    let [(x, y), rest @ ..] = contour(index);
                    builder.move_to(point(px(x), px(y)));
                    for (x, y) in rest {
                        builder.line_to(point(px(x), px(y)));
                    }
                    builder.close();
                }
                let path = builder.build().expect("замкнутые контуры");
                assert!(
                    PaintedPath::new(path.clone(), 1., mask, gpui::black().into()).tile_count() > 0
                );
                path
            });
            report.iter(bencher, || {
                // Слабый кэш живёт только пока кто-то держит тайлы.
                drop(std::hint::black_box(PaintedPath::new(
                    path.clone(),
                    1.,
                    mask,
                    gpui::black().into(),
                )));
            });
        });
        report.print("  ");
    }
    group.finish();
}

#[derive(Clone, Copy)]
enum HoverQuery {
    Top,
    Bottom,
    Blocked,
    Empty,
}

struct HoverCase {
    query: HoverQuery,
    count: usize,
}

impl fmt::Display for HoverCase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.query {
            HoverQuery::Top => "top",
            HoverQuery::Bottom => "bottom",
            HoverQuery::Blocked => "blocked",
            HoverQuery::Empty => "empty",
        };
        write!(formatter, "{name}-{}", self.count)
    }
}

fn hover_cases() -> impl Iterator<Item = HoverCase> {
    [32, 512, 4_096].into_iter().flat_map(|count| {
        [
            HoverQuery::Top,
            HoverQuery::Bottom,
            HoverQuery::Blocked,
            HoverQuery::Empty,
        ]
        .map(|query| HoverCase { query, count })
    })
}

struct HoverGrid {
    count: usize,
    targets: Rc<Cell<Option<[Hitbox; 3]>>>,
}

impl Render for HoverGrid {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let count = self.count;
        let targets = self.targets.clone();
        canvas(
            move |bounds, window, _| {
                let cell = |index: usize| {
                    let offset = point(px((index % 64) as f32 * 4.), px((index / 64) as f32 * 4.));
                    Bounds::new(bounds.origin + offset, size(px(4.), px(2.)))
                };
                let bottom = window.insert_hitbox(cell(0), HitboxBehavior::Normal);
                for index in 1..count - 1 {
                    window.insert_hitbox(cell(index), HitboxBehavior::Normal);
                }
                let blocker = window.insert_hitbox(
                    Bounds::new(bounds.origin + point(px(2.), px(0.)), size(px(2.), px(2.))),
                    HitboxBehavior::BlockMouseExceptScroll,
                );
                let top = window.insert_hitbox(cell(count - 1), HitboxBehavior::Normal);
                targets.set(Some([top, bottom, blocker]));
            },
            |_, _, _, _| {},
        )
        .size_full()
    }
}

#[gpui::bench(inputs = hover_cases(), input_name = "case", group = "Hitbox/is_hovered_at")]
fn hover_hitbox_query(case: &HoverCase, cx: &mut BenchAppContext) {
    let mut window = cx.add_empty_window();
    let targets = Rc::new(Cell::new(None));
    window.update(|window, cx| {
        window.replace_root(cx, |_, _| HoverGrid {
            count: case.count,
            targets: targets.clone(),
        });
    });
    cx.run_until_idle();

    let [top, bottom, blocker] = targets.take().expect("сетка hitbox отрисована");
    let top_point = top.origin + point(px(1.), px(1.));
    let bottom_point = bottom.origin + point(px(1.), px(1.));
    let blocked_point = blocker.origin + point(px(1.), px(1.));
    let empty_point = bottom.origin + point(px(1.), px(3.));
    window.update(|window, _| {
        assert!(top.is_hovered_at(top_point, window));
        assert!(bottom.is_hovered_at(bottom_point, window));
        assert!(blocker.is_hovered_at(blocked_point, window));
        assert!(!bottom.is_hovered_at(blocked_point, window));
        assert!(!bottom.is_hovered_at(empty_point, window));
    });

    let (hitbox, position) = match case.query {
        HoverQuery::Top => (&top, top_point),
        HoverQuery::Bottom => (&bottom, bottom_point),
        HoverQuery::Blocked => (&bottom, blocked_point),
        HoverQuery::Empty => (&bottom, empty_point),
    };
    cx.bench_iter(|_| {
        window.update(|window, _| {
            // Один вход в контекст окна на 256 запросов.
            for _ in 0..256 {
                let (hitbox, position) = black_box((hitbox, position));
                black_box(hitbox.is_hovered_at(position, window));
            }
        });
    });
}

gpui::bench_group!(
    name = benches;
    config = criterion::Criterion::default()
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1))
        .sample_size(20);
    targets = paint_rectangles, scene_ordering, scene_finish, text_lines, repaint_paths, bin_winding_paths, hover_hitbox_query
);
gpui::bench_main!(benches);
