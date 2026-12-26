use std::{path::Path, sync::Arc};

use crate::{
    App, Asset, AssetLogger, Bounds, Element, GlobalElementId, Hitbox, InspectorElementId,
    InteractiveElement, Interactivity, LayoutId, ParsedSvg, Pixels, SharedString, StyleRefinement,
    Styled, TimedTransformation, Transformation, Window, element::ElementBox,
    scene::SpriteAnimation, svg_renderer::SvgContent,
};
use gpui_util::{ResultExt, collections::FxHashSet};

/// An SVG element.
pub struct Svg {
    interactivity: ElementBox<Interactivity>,
    transformation: Option<TimedTransformation>,
    path: Option<SharedString>,
    external_path: Option<SharedString>,
    data: Option<Arc<[u8]>>,
}

/// Create a new SVG element.
#[track_caller]
pub fn svg() -> Svg {
    Svg {
        interactivity: Interactivity::boxed(),
        transformation: None,
        path: None,
        external_path: None,
        data: None,
    }
}

impl Svg {
    /// Set the path to the SVG file for this element.
    pub fn path(mut self, path: impl Into<SharedString>) -> Self {
        self.path = Some(path.into());
        self.external_path = None;
        self.data = None;
        self
    }

    /// Set the filesystem path of the SVG. Relative image references are
    /// resolved against the directory containing this file.
    pub fn external_path(mut self, path: impl Into<SharedString>) -> Self {
        self.external_path = Some(path.into());
        self.path = None;
        self.data = None;
        self
    }

    /// Set the raw SVG data for this element.
    /// The SVG will be rendered directly from the provided bytes.
    pub fn data(mut self, data: &[u8]) -> Self {
        self.data = Some(Arc::from(data));
        self
    }

    /// Transform the SVG element with the given transformation.
    /// Note that this won't effect the hitbox or layout of the element, only the rendering.
    pub fn with_transformation(mut self, transformation: Transformation) -> Self {
        self.transformation = Some(transformation.into());
        self
    }

    /// Continuously animate the SVG between two transformations, phase-locked to the
    /// app's shared animation clock like [`crate::Animation::repeat_synced`].
    ///
    /// The SVG is painted once. On later frames the window moves it in the scene it
    /// already has and presents that again, instead of re-rendering this view.
    ///
    /// This replaces [`Self::with_transformation`], and like it doesn't affect layout
    /// or hit testing. The SVG is still clipped and ordered by the bounds of its
    /// starting transformation, so keep its motion close to them.
    pub fn with_timed_transformation(mut self, transformation: TimedTransformation) -> Self {
        self.transformation = Some(transformation);
        self
    }

    pub(crate) fn needs_dispatch_node(&self) -> bool {
        self.interactivity.needs_dispatch_node()
    }
}

impl Element for Svg {
    type RequestLayoutState = ();
    type PrepaintState = Option<Hitbox>;

    fn id(&self) -> Option<crate::ElementId> {
        self.interactivity.element_id.clone()
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        self.interactivity.source_location()
    }

    fn a11y_role(&self) -> Option<accesskit::Role> {
        self.interactivity.a11y_role()
    }

    fn write_a11y_info(&self, node: &mut accesskit::Node) {
        self.interactivity.write_a11y_info(node);
    }

    fn a11y_synthetic_children(
        &mut self,
        _prepaint: &mut Self::PrepaintState,
        builder: &mut crate::A11ySubtreeBuilder,
    ) {
        if let Some(f) = self.interactivity.take_a11y_synthetic_children() {
            f(builder);
        }
    }

    fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let layout_id = self.interactivity.request_layout_keeping_style(
            global_id,
            inspector_id,
            window,
            cx,
            |style, window, cx| window.request_layout_with_style(style, None, cx),
        );
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Hitbox> {
        self.interactivity
            .update_scroll_anchor(bounds.origin, window);
        self.interactivity.prepaint(
            global_id,
            inspector_id,
            bounds,
            // Scroll clamping adds the padding, and an SVG has no children to scroll.
            Default::default(),
            window,
            cx,
            |_, _, hitbox, _, _| hitbox,
        )
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        hitbox: &mut Option<Hitbox>,
        window: &mut Window,
        cx: &mut App,
    ) where
        Self: Sized,
    {
        self.interactivity.paint_visible_svg(
            global_id,
            inspector_id,
            bounds,
            hitbox.as_ref(),
            window,
            cx,
            |style, window, cx| {
                let scale_factor = window.scale_factor();
                let animation = self
                    .transformation
                    .filter(|timed| timed.is_animated() && !cx.reduce_motion());
                // Without an animation, such as with reduced motion, the SVG is
                // drawn at its starting transformation.
                let pose = self.transformation.map(|timed| timed.initial());
                let transform = |center| {
                    let matrix = pose
                        .map(|pose| pose.into_matrix(center, scale_factor))
                        .unwrap_or_default();
                    let animation =
                        animation.map(|timed| SpriteAnimation::new(timed, center, scale_factor));
                    (matrix, animation)
                };
                // The scene applies an animated sprite's alpha after each draw and before
                // each present, on top of the color it is inserted with.
                let alpha = match animation {
                    Some(_) => 1.,
                    None => pose.map_or(1., |pose| pose.alpha_factor()),
                };

                if let Some(data) = self.data.as_deref() {
                    if let Some(color) = style.text.color {
                        window
                            .paint_animated_svg(
                                bounds,
                                SvgContent::Bytes(data),
                                transform,
                                color.opacity(alpha),
                                cx,
                            )
                            .unwrap_or_else(|error| log_error_once(data, error, cx));
                    }
                } else if let Some((path, color)) =
                    self.external_path.as_ref().zip(style.text.color)
                {
                    let Some(Ok(svg)) = window.use_asset::<AssetLogger<SvgAsset>>(path, cx) else {
                        return;
                    };

                    window
                        .paint_animated_svg(
                            bounds,
                            SvgContent::Parsed {
                                document: &svg.document,
                                atlas_path: &svg.atlas_path,
                            },
                            transform,
                            color.opacity(alpha),
                            cx,
                        )
                        .unwrap_or_else(|error| log_error_once(&svg.atlas_path, error, cx));
                } else if let Some((path, color)) = self.path.as_ref().zip(style.text.color) {
                    window
                        .paint_animated_svg(
                            bounds,
                            SvgContent::Embedded(path),
                            transform,
                            color.opacity(alpha),
                            cx,
                        )
                        .unwrap_or_else(|error| log_error_once(path, error, cx));
                }
            },
        )
    }
}

impl Styled for Svg {
    fn style(&mut self) -> &mut StyleRefinement {
        self.interactivity.discard_resolved_style();
        &mut self.interactivity.base_style
    }
}

impl InteractiveElement for Svg {
    fn interactivity(&mut self) -> &mut Interactivity {
        self.interactivity.discard_resolved_style();
        &mut self.interactivity
    }
}

impl Interactivity {
    fn paint_visible_svg(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        hitbox: Option<&Hitbox>,
        window: &mut Window,
        cx: &mut App,
        paint: impl FnOnce(&crate::Style, &mut Window, &mut App),
    ) {
        self.paint(
            global_id,
            inspector_id,
            bounds,
            hitbox,
            window,
            cx,
            |style, window, cx| {
                if style.display != crate::Display::None {
                    paint(style, window, cx);
                }
            },
        );
    }
}

struct SvgAsset {
    atlas_path: SharedString,
    document: ParsedSvg,
}

impl Asset for SvgAsset {
    type Source = SharedString;
    type Output = Result<Arc<Self>, Arc<anyhow::Error>>;

    fn load(
        source: Self::Source,
        cx: &mut App,
    ) -> impl Future<Output = Self::Output> + Send + 'static {
        let file_system = cx.file_system().clone();
        let renderer = cx.svg_renderer();
        async move {
            let document = renderer
                .load_svg(Path::new(source.as_ref()), &*file_system)
                .await?;
            Ok(Arc::new(Self {
                atlas_path: format!("__external_svg__{source}").into(),
                document,
            }))
        }
    }
}

/// Hashes of the paths and data of the SVGs whose error has been logged.
#[derive(Default)]
struct FailedSvgs(FxHashSet<u64>);

impl crate::Global for FailedSvgs {}

/// How many SVGs are remembered. An app that generates SVGs can make any number of broken ones.
const MAX_FAILED_SVGS: usize = 1000;

/// Logs why an SVG wasn't drawn, unless an earlier frame did. Every frame with this SVG fails.
fn log_error_once(svg: impl std::hash::Hash, error: anyhow::Error, cx: &mut App) {
    use std::hash::{BuildHasher as _, BuildHasherDefault, DefaultHasher};

    let svg = BuildHasherDefault::<DefaultHasher>::default().hash_one(svg);
    if cx
        .try_global::<FailedSvgs>()
        .is_some_and(|failed| failed.0.contains(&svg))
    {
        return;
    }
    let failed = &mut cx.default_global::<FailedSvgs>().0;
    if failed.len() >= MAX_FAILED_SVGS {
        failed.clear();
    }
    failed.insert(svg);
    Err::<(), _>(error).log_err();
}

#[cfg(test)]
mod tests {
    use super::{SvgAsset, SvgContent};
    use crate::{
        Bounds, Context, DevicePixels, Easing, ImageAssetLoader, ImageCacheError, IntoElement,
        Render, Resource, SpriteAnimationId, Styled, TestAppContext, TimedTransformation,
        Transformation, TransformationMatrix, Window, canvas, div,
        file_system::{FileSystem, ReadLimit},
        point,
        prelude::*,
        px, red, size, svg,
    };
    use futures::future::BoxFuture;
    use std::{
        cell::{Cell, RefCell},
        f32::consts::FRAC_PI_2,
        fmt, io,
        path::{Path, PathBuf},
        rc::Rc,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    #[derive(Default)]
    struct VirtualFiles {
        reads: parking_lot::Mutex<Vec<PathBuf>>,
    }

    const LINKED_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="16">
        <image href="tile.svg" width="16" height="16"/>
        <image href="./tile.svg" x="16" width="16" height="16"/>
        <image href="missing.png" width="16" height="16"/>
        <image href="https://example.com/image.png" width="16" height="16"/>
    </svg>"#;

    const TILE: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <rect width="8" height="16"/>
        <image href="nested.svg" width="16" height="16"/>
    </svg>"#;

    #[crate::test]
    fn svg_source_setters_replace_previous_source(cx: &mut TestAppContext) {
        #[derive(Default)]
        struct OverrideFiles {
            reads: parking_lot::Mutex<Vec<PathBuf>>,
        }

        impl FileSystem for OverrideFiles {
            fn read<'a>(
                &'a self,
                path: &'a Path,
                _: ReadLimit,
            ) -> BoxFuture<'a, io::Result<Vec<u8>>> {
                Box::pin(async move {
                    if !path.to_string_lossy().starts_with("virtual/icon-") {
                        return Err(io::ErrorKind::NotFound.into());
                    }
                    self.reads.lock().push(path.to_owned());
                    Ok(br#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="16"><rect width="32" height="16"/></svg>"#.to_vec())
                })
            }
        }

        const DATA_SQUARE: &[u8] =
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16"/></svg>"#;

        struct EmbeddedSvg(&'static [u8]);

        impl crate::AssetSource for EmbeddedSvg {
            fn load(&self, path: &str) -> anyhow::Result<Option<std::borrow::Cow<'static, [u8]>>> {
                Ok((path == "embedded.svg").then_some(std::borrow::Cow::Borrowed(self.0)))
            }

            fn list(&self, _: &str) -> anyhow::Result<Vec<crate::SharedString>> {
                Ok(Vec::new())
            }
        }

        struct Icon {
            build: fn() -> crate::Svg,
        }

        impl Render for Icon {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                (self.build)().size(px(16.)).text_color(red())
            }
        }

        const EMBEDDED_BAR: &[u8] =
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="4"><rect width="16" height="4"/></svg>"#;

        let files = Arc::new(OverrideFiles::default());
        cx.update(|app| app.set_file_system(files.clone()));
        cx.update(|cx| {
            cx.svg_renderer = crate::SvgRenderer::new(
                Arc::new(EmbeddedSvg(EMBEDDED_BAR)),
                cx.text_system().clone(),
            );
        });

        let (view, mut cx) = cx.add_window_view(|_, _| Icon { build: svg });
        cx.update(|window, _| window.set_scale_factor(1.));

        type Case = (&'static str, fn() -> crate::Svg, f32, bool);
        let cases: [Case; 10] = [
            (
                "external_path -> path",
                || {
                    svg()
                        .external_path("virtual/icon-1.svg")
                        .path("embedded.svg")
                },
                4.,
                false,
            ),
            (
                "external_path -> data",
                || svg().external_path("virtual/icon-2.svg").data(DATA_SQUARE),
                16.,
                false,
            ),
            (
                "data -> path",
                || svg().data(DATA_SQUARE).path("embedded.svg"),
                4.,
                false,
            ),
            (
                "path -> data",
                || svg().path("embedded.svg").data(DATA_SQUARE),
                16.,
                false,
            ),
            (
                "data -> external_path",
                || svg().data(DATA_SQUARE).external_path("virtual/icon-5.svg"),
                8.,
                true,
            ),
            (
                "path -> external_path",
                || {
                    svg()
                        .path("embedded.svg")
                        .external_path("virtual/icon-6.svg")
                },
                8.,
                true,
            ),
            (
                "external_path -> data -> path",
                || {
                    svg()
                        .external_path("virtual/icon-7.svg")
                        .data(DATA_SQUARE)
                        .path("embedded.svg")
                },
                4.,
                false,
            ),
            (
                "path -> data -> external_path",
                || {
                    svg()
                        .path("embedded.svg")
                        .data(DATA_SQUARE)
                        .external_path("virtual/icon-8.svg")
                },
                8.,
                true,
            ),
            (
                "path -> external_path -> data",
                || {
                    svg()
                        .path("embedded.svg")
                        .external_path("virtual/icon-9.svg")
                        .data(DATA_SQUARE)
                },
                16.,
                false,
            ),
            (
                "external_path -> path -> data",
                || {
                    svg()
                        .external_path("virtual/icon-10.svg")
                        .path("embedded.svg")
                        .data(DATA_SQUARE)
                },
                16.,
                false,
            ),
        ];

        for (label, build, expected_height, expects_external_read) in cases {
            files.reads.lock().clear();
            view.update(&mut cx, |view, cx| {
                view.build = build;
                cx.notify();
            });
            cx.update(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            });
            cx.run_until_parked();
            cx.update(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            });
            let reads_external = !files.reads.lock().is_empty();
            assert_eq!(
                reads_external, expects_external_read,
                "{label}: external read mismatch"
            );
            cx.update(|window, _| {
                let [sprite] = window.rendered_frame.scene.monochrome_sprites.as_slice() else {
                    panic!("{label}: expected one painted SVG sprite");
                };
                assert_eq!(sprite.bounds.size.height.0, expected_height, "{label}");
            });
        }
    }

    impl FileSystem for VirtualFiles {
        fn read<'a>(
            &'a self,
            path: &'a Path,
            limit: ReadLimit,
        ) -> BoxFuture<'a, io::Result<Vec<u8>>> {
            Box::pin(async move {
                if path == Path::new("virtual/image.svg") {
                    assert_eq!(limit, ReadLimit::Bytes(128 * 1024 * 1024));
                } else if path == Path::new("virtual/icon.svg") {
                    assert_eq!(limit, ReadLimit::Unlimited);
                } else if path.starts_with("virtual") {
                    self.reads.lock().push(path.to_owned());
                    if path == Path::new("virtual/tile.svg") {
                        return Ok(TILE.to_vec());
                    }
                    assert_eq!(
                        limit,
                        ReadLimit::Bytes(128 * 1024 * 1024 - TILE.len() as u64)
                    );
                    return Err(io::ErrorKind::NotFound.into());
                } else {
                    return Err(io::ErrorKind::PermissionDenied.into());
                }
                Ok(LINKED_SVG.to_vec())
            })
        }
    }

    #[crate::test]
    fn svg_that_cannot_be_drawn_is_reported_once(cx: &mut TestAppContext) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Debug, Default)]
        struct Unreadable(Arc<AtomicUsize>);

        impl std::fmt::Display for Unreadable {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fetch_add(1, Ordering::Relaxed);
                f.write_str("unreadable")
            }
        }

        impl std::error::Error for Unreadable {}

        impl crate::AssetSource for Unreadable {
            fn load(&self, _: &str) -> anyhow::Result<Option<std::borrow::Cow<'static, [u8]>>> {
                Err(self.clone().into())
            }

            fn list(&self, _: &str) -> anyhow::Result<Vec<crate::SharedString>> {
                Ok(Vec::new())
            }
        }

        struct Icons;

        impl Render for Icons {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().children(
                    ["first.svg", "second.svg"]
                        .map(|path| svg().path(path).size(px(16.)).text_color(red())),
                )
            }
        }

        let errors = Unreadable::default();
        cx.update(|cx| {
            let source = Arc::new(errors.clone());
            cx.svg_renderer = crate::SvgRenderer::new(source, cx.text_system().clone());
        });
        let window = cx.add_window(|_, _| Icons);
        for _ in 0..3 {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .unwrap();
        }
        assert_eq!(errors.0.load(Ordering::Relaxed), 2);
    }

    #[crate::test]
    fn failed_svgs_are_forgotten_above_the_limit(cx: &mut TestAppContext) {
        cx.update(|cx| {
            for svg in 0..=super::MAX_FAILED_SVGS {
                super::log_error_once(svg, anyhow::anyhow!("broken"), cx);
                let expected = svg % super::MAX_FAILED_SVGS + 1;
                assert_eq!(cx.global::<super::FailedSvgs>().0.len(), expected);
            }
        });
    }

    #[crate::test]
    fn path_assets_use_the_app_file_system(cx: &mut TestAppContext) {
        let files = Arc::new(VirtualFiles::default());
        cx.update(|app| app.set_file_system(files.clone()));
        let image = Resource::from(PathBuf::from("virtual/image.svg"));
        let icon = "virtual/icon.svg".into();
        let denied = Resource::from(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/image/app-icon.png"),
        );
        cx.update(|cx| {
            assert!(cx.fetch_asset::<ImageAssetLoader>(&image).is_none());
            assert!(cx.fetch_asset::<SvgAsset>(&icon).is_none());
            assert!(cx.fetch_asset::<ImageAssetLoader>(&denied).is_none());
        });
        cx.run_until_parked();
        cx.update(|cx| {
            let image = cx.fetch_asset::<ImageAssetLoader>(&image).unwrap().unwrap();
            let pixels = image.as_bytes(0).unwrap();
            assert_eq!(pixels[3], 255);
            assert_eq!(pixels[pixels.len() - 1], 0);
            let svg = cx.fetch_asset::<SvgAsset>(&icon).unwrap().unwrap();
            assert_ne!(svg.atlas_path, SvgContent::Embedded(&svg.atlas_path).atlas_path());
            for width in [32, 64] {
                let dimensions = size(DevicePixels(width), DevicePixels(width / 2));
                let alpha = svg.document.render_alpha_mask(dimensions, DevicePixels(64)).unwrap().bytes;
                assert_eq!(alpha[width as usize / 2], 255);
                assert_eq!(alpha[width as usize - 1], 0);
            }
            let result = cx.fetch_asset::<ImageAssetLoader>(&denied);
            assert!(matches!(
                result,
                Some(Err(ImageCacheError::Io(error))) if error.kind() == io::ErrorKind::PermissionDenied
            ));
        });
        let reads = files.reads.lock();
        assert_eq!(reads.len(), 4);
        assert_eq!(
            reads
                .iter()
                .filter(|path| *path == Path::new("virtual/tile.svg"))
                .count(),
            2
        );
    }

    #[crate::test]
    fn failed_external_svg_is_reported_once(cx: &mut TestAppContext) {
        #[derive(Clone, Debug, Default)]
        struct Unreadable(Arc<AtomicUsize>);

        impl fmt::Display for Unreadable {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fetch_add(1, Ordering::Relaxed);
                f.write_str("unreadable")
            }
        }

        impl std::error::Error for Unreadable {}

        impl FileSystem for Unreadable {
            fn read<'a>(&'a self, _: &'a Path, _: ReadLimit) -> BoxFuture<'a, io::Result<Vec<u8>>> {
                Box::pin(async move { Err(io::Error::other(self.clone())) })
            }
        }

        struct Icon;

        impl Render for Icon {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                svg()
                    .external_path("icon.svg")
                    .size(px(16.))
                    .text_color(red())
            }
        }

        let error = Unreadable::default();
        cx.update(|cx| cx.set_file_system(Arc::new(error.clone())));
        let (icon, mut cx) = cx.add_window_view(|_, _| Icon);
        let cx = &mut cx;
        cx.run_until_parked();
        for _ in 0..3 {
            icon.update(cx, |_, cx| cx.notify());
            cx.run_until_parked();
        }
        assert_eq!(error.0.load(Ordering::Relaxed), 1);
    }

    #[crate::test]
    fn svg_image_from_path_rasterizes_at_painted_size(cx: &mut TestAppContext) {
        struct LinkedImage;

        impl Render for LinkedImage {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                crate::img(Path::new("virtual/image.svg"))
                    .w(px(96.))
                    .h(px(48.))
            }
        }

        cx.update(|app| app.set_file_system(Arc::new(VirtualFiles::default())));
        let (_, mut window) = cx.add_window_view(|_, _| LinkedImage);
        window.run_until_parked();
        window.run_frame();
        window.update(|window, _| {
            let sprite = window.rendered_frame.scene.polychrome_sprites[0];
            assert_eq!(
                sprite.tile.bounds.size,
                sprite.bounds.size.map(DevicePixels::from)
            );
        });
    }

    #[crate::test]
    fn monochrome_svg_bounds_are_independent_of_mask_resolution(cx: &mut TestAppContext) {
        struct Icon {
            data: &'static [u8],
            width: f32,
            height: f32,
        }

        impl Render for Icon {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                svg()
                    .data(self.data)
                    .w(px(self.width))
                    .h(px(self.height))
                    .text_color(red())
            }
        }

        let wide = Icon {
            data: br#"<svg xmlns="http://www.w3.org/2000/svg" width="5000" height="100"><rect width="5000" height="100"/></svg>"#,
            width: 5000.,
            height: 100.,
        };
        let fractional = Icon {
            data: br#"<svg xmlns="http://www.w3.org/2000/svg" width="3" height="1"><rect width="3" height="1"/></svg>"#,
            width: 10.,
            height: 2.,
        };
        for (icon, expected) in [
            (wide, (0., 0., 5000., 100.)),
            (fractional, (0., -1., 10., 4.)),
        ] {
            let (_, mut window) = cx.add_window_view(move |_, _| icon);
            window.update(|window, cx| {
                window.set_scale_factor(1.);
                let mut first_tile = None;
                for _ in 0..2 {
                    window.draw(cx).clear(cx);
                    let sprite = window.rendered_frame.scene.monochrome_sprites[0];
                    let bounds = sprite.bounds;
                    assert_eq!(
                        (
                            bounds.origin.x.0,
                            bounds.origin.y.0,
                            bounds.size.width.0,
                            bounds.size.height.0
                        ),
                        expected
                    );
                    assert_eq!(sprite.tile, *first_tile.get_or_insert(sprite.tile));
                }
            });
        }
    }

    const SQUARE_SVG: &[u8] =
        br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="8" height="16"/></svg>"#;

    #[crate::test]
    fn painting_new_svg_bytes_at_the_same_path_updates_the_mask(cx: &mut TestAppContext) {
        let cx = &mut cx.add_empty_window();
        cx.simulate_scale_factor_change(1.);
        let mut paint = |data: &'static [u8]| {
            cx.draw(point(px(0.), px(0.)), size(px(32.), px(32.)), |_, _| {
                canvas(
                    |_, _, _| (),
                    move |_, _, window, cx| {
                        window
                            .paint_svg(
                                Bounds::new(point(px(0.), px(0.)), size(px(16.), px(16.))),
                                "preview.svg".into(),
                                Some(data),
                                TransformationMatrix::unit(),
                                red(),
                                cx,
                            )
                            .unwrap();
                    },
                )
            });
            cx.update(|window, _| window.rendered_frame.scene.monochrome_sprites[0])
        };
        let square = paint(SQUARE_SVG);
        let wide = paint(br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="8"><rect width="16" height="8"/></svg>"#);
        assert_eq!(square.bounds.size.height.0, 16.);
        assert_eq!(wide.bounds.size.height.0, 8.);
        assert_ne!(wide.tile, square.tile);
        assert_eq!(paint(SQUARE_SVG).tile, square.tile);
        cx.draw(point(px(0.), px(0.)), size(px(32.), px(32.)), |_, _| {
            svg().data(SQUARE_SVG).size(px(16.)).text_color(red())
        });
        cx.update(|window, _| {
            assert_eq!(
                window.rendered_frame.scene.monochrome_sprites[0].tile,
                square.tile
            );
        });
    }

    #[crate::test]
    fn painting_an_svg_over_no_area_succeeds(cx: &mut TestAppContext) {
        let cx = &mut cx.add_empty_window();
        let results = Rc::new(RefCell::new(Vec::new()));
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            let results = results.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, cx| {
                    for (width, height) in [(0., 16.), (16., 0.), (0., 0.), (16., 16.)] {
                        let result = window.paint_svg(
                            Bounds::new(point(px(0.), px(0.)), size(px(width), px(height))),
                            "square.svg".into(),
                            Some(SQUARE_SVG),
                            TransformationMatrix::unit(),
                            red(),
                            cx,
                        );
                        results.borrow_mut().push(result.is_ok());
                    }
                },
            )
        });
        assert_eq!(*results.borrow(), [true; 4]);
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.monochrome_sprites.len(), 1);
        });
    }

    struct AnimatedSvgView {
        transformation: TimedTransformation,
        renders: Rc<Cell<usize>>,
    }

    impl Render for AnimatedSvgView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div().child(
                svg()
                    .data(SQUARE_SVG)
                    .size(px(16.))
                    .text_color(red())
                    .with_timed_transformation(self.transformation),
            )
        }
    }

    struct Pose {
        rotation_scale: [[f32; 2]; 2],
        center_offset: [f32; 2],
        alpha: f32,
    }

    /// Opens a window showing `transformation` and returns a function that
    /// delivers a frame `advance` later and reports the animated sprite's pose,
    /// along with the number of times the view has rendered.
    fn animate(
        transformation: TimedTransformation,
        cx: &mut TestAppContext,
    ) -> (impl FnMut(Duration) -> Pose, Rc<Cell<usize>>) {
        let renders = Rc::new(Cell::new(0));
        let (_, mut cx) = cx.add_window_view({
            let renders = renders.clone();
            move |_, _| AnimatedSvgView {
                transformation,
                renders,
            }
        });
        cx.run_until_parked();
        let pose_after = move |advance: Duration| {
            cx.advance_clock(advance);
            cx.update(|window, cx| {
                window.run_next_frame_callbacks(cx);
                window.advance_scene_animations(cx);
                let sprite = window
                    .rendered_frame
                    .scene
                    .monochrome_sprites
                    .iter()
                    .find(|sprite| sprite.animation != SpriteAnimationId::NONE)
                    .expect("the SVG should be painted as an animated sprite");
                let center = sprite.bounds.center();
                let [[a, b], [c, d]] = sprite.transformation.rotation_scale;
                let [x, y] = sprite.transformation.translation;
                Pose {
                    rotation_scale: sprite.transformation.rotation_scale,
                    center_offset: [
                        a * center.x.0 + b * center.y.0 + x - center.x.0,
                        c * center.x.0 + d * center.y.0 + y - center.y.0,
                    ],
                    alpha: sprite.color.a,
                }
            })
        };
        (pose_after, renders)
    }

    #[crate::test]
    fn svg_rotation_keeps_the_painted_center_at_fractional_scale(cx: &mut TestAppContext) {
        let cx = &mut cx.add_empty_window();
        cx.simulate_scale_factor_change(1.25);
        let wide = br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="10"><rect width="16" height="10"/></svg>"#;
        let offset = point(px(4.), px(2.));
        let pose = Transformation::translate(offset);
        for animated in [false, true] {
            cx.draw(point(px(2.), px(2.)), size(px(16.), px(16.)), |_, _| {
                let icon = svg().data(wide).size(px(16.)).text_color(red());
                if animated {
                    icon.with_timed_transformation(TimedTransformation::rotation(
                        Duration::from_secs(1),
                        pose,
                    ))
                } else {
                    icon.with_transformation(pose.with_rotation(crate::turns(0.5)))
                }
            });
            cx.update(|window, _| {
                let expected_offset = offset.scale(window.scale_factor());
                let scene = &mut window.rendered_frame.scene;
                scene.advance_animations(Duration::from_millis(500));
                let sprite = &scene.monochrome_sprites[0];
                assert!(sprite.transformation.rotation_scale[0][0] < 0.);
                let actual = sprite
                    .transformation
                    .transform_bounds(sprite.bounds)
                    .center();
                let expected = sprite.bounds.center() + expected_offset;
                assert!(
                    (actual.x.0 - expected.x.0).abs() < 1e-4,
                    "{actual:?} vs {expected:?}"
                );
                assert!(
                    (actual.y.0 - expected.y.0).abs() < 1e-4,
                    "{actual:?} vs {expected:?}"
                );
            });
        }
    }

    #[crate::test]
    fn test_rotation_advances_without_rerendering(cx: &mut TestAppContext) {
        let (mut pose_after, renders) = animate(
            TimedTransformation::rotation(Duration::from_secs(1), Transformation::default()),
            cx,
        );
        let renders_before_frames = renders.get();

        for quarter in 0..4 {
            let pose = pose_after(if quarter == 0 {
                Duration::ZERO
            } else {
                Duration::from_millis(250)
            });
            let (sin, cos) = (quarter as f32 * FRAC_PI_2).sin_cos();
            let expected = [[cos, -sin], [sin, cos]];
            for (actual, expected) in pose
                .rotation_scale
                .as_flattened()
                .iter()
                .zip(expected.as_flattened())
            {
                assert!((actual - expected).abs() < 1e-5, "quarter {quarter}");
            }
            assert!(pose.center_offset.iter().all(|offset| offset.abs() < 1e-3));
        }
        assert_eq!(renders.get(), renders_before_frames);
    }

    #[crate::test]
    fn svg_hidden_at_paint_is_not_painted_or_animated(cx: &mut TestAppContext) {
        struct IconRow;

        impl Render for IconRow {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let spin = TimedTransformation::rotation(
                    Duration::from_secs(1),
                    Transformation::default(),
                );
                div().group("row").size(px(48.)).child(
                    svg()
                        .data(SQUARE_SVG)
                        .size(px(16.))
                        .text_color(red())
                        .with_timed_transformation(spin)
                        .group_hover("row", |style| style.hidden()),
                )
            }
        }

        let (_, cx) = &mut cx.add_window_view(|_, _| IconRow);
        for (x, visible) in [(100., true), (8., false), (100., true)] {
            cx.simulate_mouse_move(crate::point(px(x), px(8.)), None, crate::Modifiers::none());
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let scene = &window.rendered_frame.scene;
                assert_eq!(scene.monochrome_sprites.len(), usize::from(visible));
                assert_eq!(scene.animation_frame_interval().is_some(), visible);
            });
        }
    }

    #[crate::test]
    fn test_timed_transformation_eases_each_value_separately(cx: &mut TestAppContext) {
        let (mut pose_after, renders) = animate(
            TimedTransformation::new(Duration::from_secs(1))
                .from(Transformation::alpha(0.4))
                .to(Transformation::scale(size(1.5, 1.5)).with_alpha(0.))
                .with_scale_easing(Easing::EaseOutQuint),
            cx,
        );
        let renders_before_frames = renders.get();

        let pose = pose_after(Duration::ZERO);
        assert!((pose.rotation_scale[0][0] - 1.).abs() < 1e-5);
        assert!((pose.alpha - 0.4).abs() < 1e-5);

        // Halfway through, the scale has eased most of the way out while the
        // alpha has faded exactly half.
        let pose = pose_after(Duration::from_millis(500));
        assert!((pose.rotation_scale[0][0] - (1. + 0.5 * (1. - 0.5f32.powi(5)))).abs() < 1e-5);
        assert!((pose.alpha - 0.2).abs() < 1e-5);
        assert_eq!(renders.get(), renders_before_frames);
    }

    #[crate::test]
    fn test_svg_that_starts_at_zero_scale_appears(cx: &mut TestAppContext) {
        let (mut pose_after, _) = animate(
            TimedTransformation::new(Duration::from_secs(1))
                .from(Transformation::scale(size(0., 0.))),
            cx,
        );
        assert!((pose_after(Duration::from_millis(500)).rotation_scale[0][0] - 0.5).abs() < 1e-5);
    }

    #[crate::test]
    fn test_heartbeat_returns_to_its_start(cx: &mut TestAppContext) {
        let (mut pose_after, _) = animate(
            TimedTransformation::new(Duration::from_secs(1))
                .to(Transformation::scale(size(1.12, 0.)))
                .with_scale_easing(Easing::Heartbeat),
            cx,
        );

        assert_eq!(pose_after(Duration::ZERO).rotation_scale[0][0], 1.);
        let first_beat = pose_after(Duration::from_millis(200)).rotation_scale;
        assert_eq!(first_beat[0][0], 1.12);
        assert_eq!(first_beat[1][1], 0.);
        // Each call advances the clock further, to 400ms and then 999ms.
        let second_beat = pose_after(Duration::from_millis(200)).rotation_scale[0][0];
        assert!(second_beat > 1.05 && second_beat < 1.09);
        assert!((pose_after(Duration::from_millis(599)).rotation_scale[0][0] - 1.).abs() < 1e-3);
    }

    #[crate::test]
    fn test_drawn_scene_shows_the_current_pose(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, _| AnimatedSvgView {
            transformation: TimedTransformation::new(Duration::from_secs(1))
                .from(Transformation::alpha(0.4))
                .to(Transformation::scale(size(2., 2.)).with_alpha(0.)),
            renders: Default::default(),
        });
        let cx = &mut cx;
        let mut drawn_after = |advance: Duration| {
            cx.advance_clock(advance);
            cx.update(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                let [sprite] = window.rendered_frame.scene.monochrome_sprites.as_slice() else {
                    panic!("the SVG should be painted as one sprite");
                };
                (sprite.transformation.rotation_scale[0][0], sprite.color.a)
            })
        };

        // Nothing presents these frames, as when a test captures a screenshot.
        assert_eq!(drawn_after(Duration::ZERO), (1., 0.4));
        assert_eq!(drawn_after(Duration::from_millis(500)), (1.5, 0.2));
    }

    #[crate::test]
    fn test_scene_presents_as_often_as_its_least_capped_animation(cx: &mut TestAppContext) {
        let spin = TimedTransformation::rotation(Duration::from_secs(1), Transformation::default());
        let (_, mut cx) = cx.add_window_view(move |_, _| CappedView { spin });
        cx.run_until_parked();
        cx.update(|window, _| {
            assert_eq!(
                window.rendered_frame.scene.animation_frame_interval(),
                Some(Duration::from_millis(50))
            );
        });
    }

    struct CappedView {
        spin: TimedTransformation,
    }

    impl Render for CappedView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let icon = || svg().data(SQUARE_SVG).size(px(16.)).text_color(red());
            div()
                .child(icon().with_timed_transformation(self.spin.with_max_fps(10.)))
                .child(icon().with_timed_transformation(self.spin.with_max_fps(20.)))
                .child(icon().with_transformation(Transformation::alpha(0.5)))
        }
    }

    #[gpui::test]
    fn icon_thinner_than_a_pixel_is_painted(cx: &mut TestAppContext) {
        struct Line;

        impl Render for Line {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                svg()
                    .data(br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 1"><path d="M0 0h100v1H0z"/></svg>"#)
                    .size(px(16.))
                    .text_color(red())
            }
        }

        let (_, mut cx) = cx.add_window_view(|_, _| Line);
        let cx = &mut cx;
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.scene.monochrome_sprites.len(), 1);
        });
    }
}
