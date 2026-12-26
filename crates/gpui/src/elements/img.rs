use crate::{
    AnyElement, AnyImageCache, App, AvailableSpace, Bounds, DefiniteLength, Element, ElementId,
    Entity, GlobalElementId, Hitbox, ImageCache, ImageId, ImageSource, InspectorElementId,
    InteractiveElement, Interactivity, LayoutId, Length, ObjectFit, Pixels, Stateful,
    StatefulInteractiveElement, Style, StyleRefinement, Styled, Task, Window,
    element::ElementBox,
    elements::animation::{NextFrame, render_at},
    px, size,
};
use gpui_scheduler::Instant;
use gpui_util::ResultExt;
use std::{
    ops::{Deref, DerefMut},
    time::Duration,
};

/// The delay before showing the loading state.
pub const LOADING_DELAY: Duration = Duration::from_millis(200);

/// The style of an image element.
pub struct ImageStyle {
    grayscale: bool,
    object_fit: ObjectFit,
    loading: Option<Box<dyn Fn() -> AnyElement>>,
    fallback: Option<Box<dyn Fn() -> AnyElement>>,
}

impl Default for ImageStyle {
    fn default() -> Self {
        Self {
            grayscale: false,
            object_fit: ObjectFit::Contain,
            loading: None,
            fallback: None,
        }
    }
}

/// Style an image element.
pub trait StyledImage: Sized {
    /// Get a mutable [ImageStyle] from the element.
    fn image_style(&mut self) -> &mut ImageStyle;

    /// Set the image to be displayed in grayscale.
    fn grayscale(mut self, grayscale: bool) -> Self {
        self.image_style().grayscale = grayscale;
        self
    }

    /// Set the object fit for the image.
    fn object_fit(mut self, object_fit: ObjectFit) -> Self {
        self.image_style().object_fit = object_fit;
        self
    }

    /// Set a fallback function that will be invoked to render an error view should
    /// the image fail to load.
    fn with_fallback(mut self, fallback: impl Fn() -> AnyElement + 'static) -> Self {
        self.image_style().fallback = Some(Box::new(fallback));
        self
    }

    /// Set a fallback function that will be invoked to render a view while the image
    /// is still being loaded.
    fn with_loading(mut self, loading: impl Fn() -> AnyElement + 'static) -> Self {
        self.image_style().loading = Some(Box::new(loading));
        self
    }
}

impl StyledImage for Img {
    fn image_style(&mut self) -> &mut ImageStyle {
        &mut self.style
    }
}

impl StyledImage for Stateful<Img> {
    fn image_style(&mut self) -> &mut ImageStyle {
        &mut self.element.style
    }
}

/// An image element.
pub struct Img {
    interactivity: ElementBox<Interactivity>,
    source: ImageSource,
    style: ImageStyle,
    image_cache: Option<AnyImageCache>,
}

/// Create a new image element.
#[track_caller]
pub fn img(source: impl Into<ImageSource>) -> Img {
    Img {
        interactivity: Interactivity::boxed(),
        source: source.into(),
        style: ImageStyle::default(),
        image_cache: None,
    }
}

impl Img {
    /// Extensions supported by this application's decoder and SVG renderer.
    pub fn extensions_for(cx: &App) -> impl Iterator<Item = &'static str> {
        cx.image_decoder()
            .extensions()
            .iter()
            .copied()
            .chain(std::iter::once("svg"))
    }

    /// Legacy extension list for the built-in decoder.
    #[deprecated(since = "0.4.0", note = "use Img::extensions_for instead")]
    pub fn extensions() -> &'static [&'static str] {
        use crate::ImageDecoder as _;
        static EXTENSIONS: std::sync::LazyLock<Vec<&str>> = std::sync::LazyLock::new(|| {
            let mut extensions = crate::DefaultImageDecoder.extensions().to_vec();
            extensions.push("svg");
            extensions
        });
        &EXTENSIONS
    }

    /// Sets the image cache for the current node.
    ///
    /// If the `image_cache` is not explicitly provided, the function will determine the image cache by:
    ///
    /// 1. Checking if any ancestor node of the current node contains an `ImageCacheElement`, If such a node exists, the image cache specified by that ancestor will be used.
    /// 2. If no ancestor node contains an `ImageCacheElement`, the global image cache will be used as a fallback.
    ///
    /// This mechanism provides a flexible way to manage image caching, allowing precise control when needed,
    /// while ensuring a default behavior when no cache is explicitly specified.
    #[inline]
    pub fn image_cache<I: ImageCache>(self, image_cache: &Entity<I>) -> Self {
        Self {
            image_cache: Some(image_cache.clone().into()),
            ..self
        }
    }
}

impl Deref for Stateful<Img> {
    type Target = Img;

    fn deref(&self) -> &Self::Target {
        &self.element
    }
}

impl DerefMut for Stateful<Img> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.element
    }
}

/// The image state between frames
#[derive(Default)]
struct ImgState {
    /// The image that `frame_index` and `last_frame_time` belong to.
    image_id: Option<ImageId>,
    frame_index: usize,
    remaining_repeats: Option<u32>,
    last_frame_time: Option<Instant>,
    started_loading: Option<(Instant, Option<Task<()>>)>,
    /// The re-render that shows the next frame, and when it is due.
    next_frame: Option<(Instant, Task<()>)>,
}

/// The image layout state between frames
pub struct ImgLayoutState {
    frame_index: usize,
    next_frame: NextFrame,
    pending_next_frame: Option<(Instant, Task<()>)>,
    replacement: Option<AnyElement>,
}

fn request_intrinsic_image_layout(
    image_size: crate::Size<Pixels>,
    style: &Style,
    window: &mut Window,
) -> LayoutId {
    use crate::taffy::{LayoutRequest, LeafMeasurement};
    use crate::util::round_to_device_pixel;

    // Пропорция применяется после flex-shrink, когда известен размер в пикселях.
    let by_width = style.size.height == Length::Auto;
    let mut cloned_style = None;
    let style = if style.aspect_ratio.is_some()
        || style.min_size.width == Length::Auto
        || style.min_size.height == Length::Auto
    {
        let mut layout_style = style.clone();
        layout_style.aspect_ratio = None;
        if layout_style.min_size.width == Length::Auto {
            layout_style.min_size.width = px(0.).into();
        }
        if layout_style.min_size.height == Length::Auto {
            layout_style.min_size.height = px(0.).into();
        }
        cloned_style.insert(layout_style)
    } else {
        style
    };

    let scale = window.scale_factor();
    let ratio = image_size.width / image_size.height;
    let ratio = (ratio.is_finite() && ratio > 0.).then_some(ratio);
    // Если процент не определён, абсолютные ограничения всё равно действуют.
    let (extent, set, min, max) = if by_width {
        (
            image_size.width,
            style.size.width,
            style.min_size.width,
            style.max_size.width,
        )
    } else {
        (
            image_size.height,
            style.size.height,
            style.min_size.height,
            style.max_size.height,
        )
    };
    let mut limited = extent;
    if let Length::Definite(DefiniteLength::Absolute(set)) = set {
        limited = set.to_pixels(window.rem_size());
    }
    if let Length::Definite(DefiniteLength::Absolute(max)) = max {
        limited = limited.min(max.to_pixels(window.rem_size()));
    }
    if let Length::Definite(DefiniteLength::Absolute(min)) = min {
        limited = limited.max(min.to_pixels(window.rem_size()));
    }
    let fallback = if limited != extent && ratio.is_some() {
        image_size.map(|d| px(d.0 * limited.0 / extent.0))
    } else {
        image_size
    };
    let intrinsic = fallback.map(|d| px(round_to_device_pixel(d.0, scale) / scale));
    let depends_on_parent_height = !by_width && [set, min, max].into_iter().any(is_percentage);
    window.request_keyed_measure(
        LayoutRequest::replaced(style, false),
        (intrinsic, ratio, by_width, depends_on_parent_height),
        // В ComputeSize Taffy сравнивает только ширину родителя. Одинаковая
        // высота может быть как результатом stretch, так и вычисленным процентом.
        |key, previous| !key.3 && key == previous,
        |&(intrinsic, ratio, by_width, _), _, available, _, window, _| {
            let scale = window.scale_factor();
            let to_device = |side: Pixels| round_to_device_pixel(side.0, scale);
            let mut size = intrinsic;
            // Rounding the set side must not change the other one.
            if let Some(ratio) = ratio {
                if by_width {
                    if let AvailableSpace::Definite(width) = available.width
                        && to_device(width) != to_device(size.width)
                    {
                        size.height = px(to_device(width / ratio) / scale);
                    }
                } else if let AvailableSpace::Definite(height) = available.height
                    && to_device(height) != to_device(size.height)
                {
                    size.width = px(to_device(height * ratio) / scale);
                }
            }
            LeafMeasurement {
                size,
                first_baseline: None,
            }
        },
    )
}

/// Whether an image with one set side can be measured after layout has limited or shrunk that
/// side. Otherwise layout gets both sides and the ratio. It needs them to limit both sides by
/// the limits of the other one and to fit a parent to the `flex_basis` of the image.
fn can_measure_other_side(style: &Style) -> bool {
    let (min, max) = (style.min_size, style.max_size);
    if max.width != Length::Auto && max.height != Length::Auto {
        return true;
    }
    let has_other_limits = if style.size.height == Length::Auto {
        min.height != Length::Auto || max.height != Length::Auto
    } else {
        // While the image is measured, the height of the parent isn't always known.
        min.width != Length::Auto
            || max.width != Length::Auto
            || is_percentage(min.height)
            || is_percentage(max.height)
    };
    !has_other_limits && style.flex_basis == Length::Auto
}

impl Element for Img {
    type RequestLayoutState = ImgLayoutState;
    type PrepaintState = Option<Hitbox>;

    fn id(&self) -> Option<ElementId> {
        self.interactivity.element_id.clone()
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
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
        let mut layout_state = ImgLayoutState {
            frame_index: 0,
            next_frame: NextFrame::Done,
            pending_next_frame: None,
            replacement: None,
        };

        window.with_optional_state_mut::<ImgState, _>(global_id, |mut state, window| {
            let mut frame_index = state.as_ref().map(|state| state.frame_index).unwrap_or(0);

            let layout_id = self.interactivity.request_layout_keeping_style(
                global_id,
                inspector_id,
                window,
                cx,
                |style, window, cx| {
                    let mut replacement_id = None;
                    let mut percentage_ratio = None;

                    let cache = window.resolve_image_cache(self.image_cache.as_ref());
                    match self.source.use_data(cache, window, cx) {
                        Some(Ok(data)) if data.frame_count() > 0 => {
                            let frame_count = data.frame_count();

                            if let Some(state) = &mut state {
                                if state.image_id != Some(data.id) {
                                    state.image_id = Some(data.id);
                                    state.frame_index = 0;
                                    state.remaining_repeats = data.repeat_count;
                                    state.last_frame_time = None;
                                    state.next_frame = None;
                                }
                                if frame_count > 1 && !cx.reduce_motion() {
                                    if window.is_window_active() {
                                        let current_time = cx.background_executor().now();
                                        if let Some(last_frame_time) = state.last_frame_time {
                                            let elapsed = current_time
                                                .saturating_duration_since(last_frame_time);
                                            let frame_duration =
                                                data.frame_duration(state.frame_index);

                                            if elapsed >= frame_duration {
                                                state.frame_index =
                                                    (state.frame_index + 1) % frame_count;
                                                if state.frame_index == 0
                                                    && let Some(left) = &mut state.remaining_repeats
                                                {
                                                    *left -= 1;
                                                }
                                                // Carry a late redraw into the next frame, but
                                                // don't replay the time lost in a stall.
                                                let late = elapsed - frame_duration;
                                                let next_duration =
                                                    data.frame_duration(state.frame_index);
                                                state.last_frame_time =
                                                    Some(if late < next_duration {
                                                        current_time - late
                                                    } else {
                                                        current_time
                                                    });
                                            }
                                        } else {
                                            state.last_frame_time = Some(current_time);
                                        }
                                    } else {
                                        state.last_frame_time = None;
                                    }
                                } else {
                                    state.last_frame_time = None;
                                }
                                if state.remaining_repeats == Some(0)
                                    && state.frame_index == frame_count - 1
                                {
                                    state.last_frame_time = None;
                                }
                                state.started_loading = None;
                                frame_index = state.frame_index;
                            }

                            let image_size = data.render_size(frame_index);
                            let image_ratio = image_size.width / image_size.height;
                            // As in CSS, the image's ratio doesn't apply when both sides
                            // are set. Taffy would grow the height to fit it.
                            let both_sides_set = style.aspect_ratio.is_none()
                                && style.size.width != Length::Auto
                                && style.size.height != Length::Auto;

                            // Layout limits each side on its own and then grows the height
                            // to fit the ratio, so shrink an automatically sized image into
                            // its pixel limits here.
                            let both_auto = style.size.width == Length::Auto
                                && style.size.height == Length::Auto;
                            let image_size = if style.aspect_ratio.is_none() && both_auto {
                                fit_within(image_size, &style.max_size, window.rem_size())
                            } else {
                                image_size
                            };

                            let mut aspect_ratio = style.aspect_ratio;
                            let mut width = style.size.width;
                            let mut height = style.size.height;
                            let mut style_modified = false;

                            // With one dimension and an explicit ratio, leave the other
                            // dimension automatic so layout can resolve it against the parent.
                            let use_intrinsic_size = aspect_ratio.is_none() || both_auto;
                            if aspect_ratio.is_none() && !both_sides_set {
                                aspect_ratio = Some(image_ratio);
                                style_modified = true;
                            }

                            let resolve_now =
                                use_intrinsic_size && (both_auto || !can_measure_other_side(style));
                            if resolve_now && width == Length::Auto {
                                match style.size.height {
                                    Length::Definite(DefiniteLength::Absolute(abs_length))
                                        if image_size.height > Pixels::ZERO =>
                                    {
                                        let height_px = abs_length.to_pixels(window.rem_size());
                                        width = Length::Definite(
                                            px(image_size.width.0 * height_px.0
                                                / image_size.height.0)
                                            .into(),
                                        );
                                        style_modified = true;
                                    }
                                    Length::Definite(DefiniteLength::Absolute(_)) => {}
                                    Length::Definite(DefiniteLength::Fraction(_)) => {}
                                    Length::Auto => {
                                        width = Length::Definite(image_size.width.into());
                                        style_modified = true;
                                    }
                                }
                            }

                            // With two auto sides and an explicit ratio, layout only needs
                            // the intrinsic width. A fixed height would prevent shrinking.
                            if resolve_now
                                && height == Length::Auto
                                && !style.aspect_ratio.is_some_and(|r| r.is_finite() && r > 0.)
                            {
                                match style.size.width {
                                    Length::Definite(DefiniteLength::Absolute(abs_length))
                                        if image_size.width > Pixels::ZERO =>
                                    {
                                        let width_px = abs_length.to_pixels(window.rem_size());
                                        height = Length::Definite(
                                            px(image_size.height.0 * width_px.0
                                                / image_size.width.0)
                                            .into(),
                                        );
                                        style_modified = true;
                                    }
                                    Length::Definite(DefiniteLength::Absolute(_)) => {}
                                    Length::Definite(DefiniteLength::Fraction(_)) => {}
                                    Length::Auto => {
                                        height = Length::Definite(image_size.height.into());
                                        style_modified = true;
                                    }
                                }
                            }

                            if both_sides_set
                                && [width, height].into_iter().any(|side| match side {
                                    Length::Definite(DefiniteLength::Fraction(_)) => true,
                                    Length::Definite(DefiniteLength::Absolute(_))
                                    | Length::Auto => false,
                                })
                            {
                                percentage_ratio = Some(image_ratio);
                            }

                            if let Some(state) = &mut state
                                && let Some(last_frame_time) = state.last_frame_time
                            {
                                let frame_duration = data.frame_duration(frame_index);
                                if frame_duration.is_zero() {
                                    layout_state.next_frame = NextFrame::Immediate;
                                } else if let Some(due) =
                                    last_frame_time.checked_add(frame_duration)
                                {
                                    layout_state.next_frame = NextFrame::At(due);
                                }
                            }
                            if style.aspect_ratio.is_none()
                                && (width == Length::Auto || height == Length::Auto)
                            {
                                return request_intrinsic_image_layout(image_size, style, window);
                            }
                            if style.aspect_ratio.is_none()
                                && both_auto
                                && has_percentage_limits(style)
                            {
                                let image_size = data.render_size(frame_index);
                                return request_limited_image_layout(image_size, style, window);
                            }
                            if style.aspect_ratio.is_none()
                                && both_auto
                                && height_can_follow_width(style)
                                && image_ratio.is_finite()
                                && image_ratio > 0.
                            {
                                return request_natural_image_layout(
                                    image_size,
                                    image_ratio,
                                    style,
                                    window,
                                );
                            }
                            if style_modified {
                                let mut layout_style = style.clone();
                                layout_style.aspect_ratio = aspect_ratio;
                                layout_style.size.width = width;
                                layout_style.size.height = height;
                                return window.request_layout_with_style(
                                    crate::taffy::LayoutRequest::with_sides_following_ratio(
                                        &layout_style,
                                    ),
                                    None,
                                    cx,
                                );
                            }
                        }
                        Some(_) => {
                            if let Some(fallback) = self.style.fallback.as_ref() {
                                let mut element = fallback();
                                let text_style = style.text_style().cloned();
                                replacement_id =
                                    Some(window.with_text_style(text_style, |window| {
                                        element.request_layout(window, cx)
                                    }));
                                layout_state.replacement = Some(element);
                            }
                            if let Some(state) = &mut state {
                                state.started_loading = None;
                            }
                        }
                        None => {
                            if let Some(state) = &mut state {
                                let now = cx.background_executor().now();
                                let (started_at, wake) =
                                    state.started_loading.get_or_insert((now, None));
                                let elapsed = now.saturating_duration_since(*started_at);
                                match self.style.loading.as_ref() {
                                    Some(loading) if elapsed >= LOADING_DELAY => {
                                        *wake = None;
                                        let mut element = loading();
                                        let text_style = style.text_style().cloned();
                                        replacement_id =
                                            Some(window.with_text_style(text_style, |window| {
                                                element.request_layout(window, cx)
                                            }));
                                        layout_state.replacement = Some(element);
                                    }
                                    Some(_) if wake.is_none() => {
                                        let current_view = window.current_view();
                                        let timer =
                                            cx.background_executor().timer(LOADING_DELAY - elapsed);
                                        *wake = Some(window.spawn(cx, async move |cx| {
                                            timer.await;
                                            cx.update(move |_, cx| cx.notify(current_view)).ok();
                                        }));
                                    }
                                    Some(_) => {}
                                    None => *wake = None,
                                }
                            } else if let Some(loading) = self.style.loading.as_ref() {
                                // Without an id there's no state to time the delay with.
                                let mut element = loading();
                                let text_style = style.text_style().cloned();
                                replacement_id =
                                    Some(window.with_text_style(text_style, |window| {
                                        element.request_layout(window, cx)
                                    }));
                                layout_state.replacement = Some(element);
                            }
                        }
                    }

                    match percentage_ratio {
                        Some(ratio) => request_percentage_layout(style, ratio, window),
                        None => window.request_layout_with_style(style, replacement_id, cx),
                    }
                },
            );

            layout_state.frame_index = frame_index;
            if let Some(state) = &mut state {
                let pending_next_frame = state.next_frame.take();
                if matches!(layout_state.next_frame, NextFrame::At(_)) {
                    layout_state.pending_next_frame = pending_next_frame;
                }
            }

            (layout_id, layout_state)
        })
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        self.interactivity
            .update_scroll_anchor(bounds.origin, window);
        self.interactivity.prepaint(
            global_id,
            inspector_id,
            bounds,
            // Scroll clamping adds the padding, and an image has no children to scroll.
            Default::default(),
            window,
            cx,
            |style, _, hitbox, window, cx| {
                let mut pending_next_frame = request_layout.pending_next_frame.take();
                // A hidden element's children get no layout, so they can't be drawn.
                if style.display == crate::Display::None {
                    request_layout.replacement = None;
                    return hitbox;
                }
                // A clipped image can't show its next frame. Whatever brings it into
                // view redraws the window.
                if !bounds.intersect(&window.content_mask().bounds).is_empty() {
                    match request_layout.next_frame {
                        NextFrame::Done => {}
                        NextFrame::Immediate => window.request_animation_frame(),
                        NextFrame::At(due) => window.with_optional_state_mut::<ImgState, _>(
                            global_id,
                            |state, window| {
                                if let Some(state) = state {
                                    render_at(&mut pending_next_frame, due, window, cx);
                                    state.next_frame = pending_next_frame;
                                }
                            },
                        ),
                    }
                }
                if let Some(replacement) = &mut request_layout.replacement {
                    replacement.prepaint(window, cx);
                }

                hitbox
            },
        )
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        layout_state: &mut Self::RequestLayoutState,
        hitbox: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.interactivity.paint(
            global_id,
            inspector_id,
            bounds,
            hitbox.as_ref(),
            window,
            cx,
            |style, window, cx| {
                let cache = window.resolve_image_cache(self.image_cache.as_ref());
                // A custom source can return a different image than it did during layout.
                if let Some(Ok(data)) = self.source.use_data(cache, window, cx)
                    && let Some(last_frame) = data.frame_count().checked_sub(1)
                {
                    let frame_index = layout_state.frame_index.min(last_frame);
                    let new_bounds = self
                        .style
                        .object_fit
                        .fit(bounds, data.render_size(frame_index));
                    let corner_radii = style.corner_radii.to_pixels(window.rem_size());
                    window
                        .paint_image(
                            bounds,
                            new_bounds,
                            corner_radii,
                            data,
                            frame_index,
                            self.style.grayscale,
                        )
                        .log_err();
                } else if let Some(replacement) = &mut layout_state.replacement {
                    replacement.paint(window, cx);
                }
            },
        )
    }
}

/// Lays out a loaded image whose sides are both set, at least one as a percentage.
/// A percentage of an indefinite size behaves as `auto`, which the image's ratio sizes.
fn request_percentage_layout(style: &Style, ratio: f32, window: &mut Window) -> LayoutId {
    use crate::taffy::LeafMeasurement;

    // Measuring the image must not keep flex and grid items from shrinking it.
    let mut cloned_style = None;
    let style = if style.min_size.width == Length::Auto || style.min_size.height == Length::Auto {
        let mut layout_style = style.clone();
        if layout_style.min_size.width == Length::Auto {
            layout_style.min_size.width = px(0.).into();
        }
        if layout_style.min_size.height == Length::Auto {
            layout_style.min_size.height = px(0.).into();
        }
        cloned_style.insert(layout_style)
    } else {
        style
    };

    // Layout only reads the measured length of a side it could not resolve.
    window.request_keyed_measure(
        style,
        ratio,
        |key, previous| key == previous,
        move |&ratio, _, available_space, _, _, _| {
            let definite = |space| match space {
                AvailableSpace::Definite(length) => length,
                AvailableSpace::MinContent | AvailableSpace::MaxContent => Pixels::ZERO,
            };
            LeafMeasurement {
                size: size(
                    definite(available_space.height) * ratio,
                    definite(available_space.width) / ratio,
                ),
                first_baseline: None,
            }
        },
    )
}

impl Styled for Img {
    fn style(&mut self) -> &mut StyleRefinement {
        self.interactivity.discard_resolved_style();
        &mut self.interactivity.base_style
    }
}

impl InteractiveElement for Img {
    fn interactivity(&mut self) -> &mut Interactivity {
        self.interactivity.discard_resolved_style();
        &mut self.interactivity
    }
}

impl StatefulInteractiveElement for Img {}

fn is_percentage(length: Length) -> bool {
    matches!(length, Length::Definite(DefiniteLength::Fraction(_)))
}

/// Whether both sides have a maximum and at least one of them is only known during layout.
/// Images with a percentage minimum are left out, since layout enlarges them by their ratio.
fn has_percentage_limits(style: &Style) -> bool {
    let (min, max) = (style.min_size, style.max_size);
    max.width != Length::Auto
        && max.height != Length::Auto
        && (is_percentage(max.width) || is_percentage(max.height))
        && !is_percentage(min.width)
        && !is_percentage(min.height)
}

/// Lays out a loaded image with automatic sides and percentage limits. Layout limits each
/// side on its own, so this measures the size at which the image fits both limits.
fn request_limited_image_layout(
    image_size: crate::Size<Pixels>,
    style: &Style,
    window: &mut Window,
) -> LayoutId {
    use crate::taffy::{LayoutRequest, LeafMeasurement};
    use crate::util::{ceil_to_device_pixel, round_to_device_pixel};

    let scale_factor = window.scale_factor();
    let image_size =
        image_size.map(|side| px(round_to_device_pixel(side.0, scale_factor) / scale_factor));
    let min_size = without_automatic_minimum(style.min_size);
    let has_fixed_height = matches!(
        style.max_size.height,
        Length::Definite(DefiniteLength::Absolute(_))
    );
    let mut layout_style = style.clone();
    layout_style.min_size = min_size;
    window.request_keyed_measure(
        LayoutRequest::replaced(&layout_style, false),
        (image_size, min_size, has_fixed_height),
        // Taffy looks up a measured size without comparing the height of the parent.
        |key, previous| key.2 && key == previous,
        |&(image_size, min_size, _), _, available_space, _, window, _| {
            let limits = available_space.map(|space| match space {
                AvailableSpace::Definite(length) => length.into(),
                AvailableSpace::MinContent | AvailableSpace::MaxContent => Length::Auto,
            });
            let size = fit_within(image_size, &limits, window.rem_size());
            let size = grow_to(&min_size, size, window.rem_size());
            // Layout may measure one side after setting the other to this size. Rounding it up
            // keeps it from limiting the image any further.
            let scale_factor = window.scale_factor();
            LeafMeasurement {
                size: size
                    .map(|side| px(ceil_to_device_pixel(side.0, scale_factor) / scale_factor)),
                first_baseline: None,
            }
        },
    )
}

/// Whether [`request_natural_image_layout`] can lay out an image with automatic sides. A
/// percentage limit that has to limit the other side too needs the ratio in the style. Only a
/// maximum width doesn't, as long as no flex column can set the height.
fn height_can_follow_width(style: &Style) -> bool {
    let column_sets_height = style.flex_grow > 0. || style.flex_basis != Length::Auto;
    !is_percentage(style.min_size.width)
        && !is_percentage(style.min_size.height)
        && !is_percentage(style.max_size.height)
        && !(is_percentage(style.max_size.width) && column_sets_height)
}

/// Lays out a loaded image with automatic sides at its own width. A flex row can still change
/// that width, so the height is measured from the width that the image ends up with.
fn request_natural_image_layout(
    image_size: crate::Size<Pixels>,
    ratio: f32,
    style: &Style,
    window: &mut Window,
) -> LayoutId {
    use crate::taffy::{LayoutRequest, LeafMeasurement};
    use crate::util::round_to_device_pixel;

    let rem_size = window.rem_size();
    let image_size = grow_to(&style.min_size, image_size, rem_size);
    // Layout doesn't know the ratio, so a limit of one side has to limit both.
    let limit_both = |limits: crate::Size<Length>| match (limits.width, limits.height) {
        (Length::Definite(DefiniteLength::Absolute(width)), Length::Auto) => {
            size(limits.width, (width.to_pixels(rem_size) / ratio).into())
        }
        (Length::Auto, Length::Definite(DefiniteLength::Absolute(height))) => {
            size((height.to_pixels(rem_size) * ratio).into(), limits.height)
        }
        (Length::Auto, Length::Auto | Length::Definite(DefiniteLength::Fraction(_)))
        | (Length::Definite(DefiniteLength::Fraction(_)), Length::Auto)
        | (Length::Definite(_), Length::Definite(_)) => limits,
    };
    let mut layout_style = style.clone();
    layout_style.size.width = image_size.width.into();
    layout_style.min_size = without_automatic_minimum(limit_both(style.min_size));
    layout_style.max_size = limit_both(style.max_size);
    window.request_keyed_measure(
        LayoutRequest::replaced(&layout_style, false),
        (image_size, ratio),
        |key, previous| key == previous,
        |&(image_size, ratio), _, available_space, _, window, _| {
            let scale_factor = window.scale_factor();
            let to_device = |side: Pixels| round_to_device_pixel(side.0, scale_factor);
            let mut height = image_size.height;
            // Rounding the width must not change the height of an image at its own width.
            if let AvailableSpace::Definite(width) = available_space.width
                && to_device(width) != to_device(image_size.width)
            {
                height = width / ratio;
            }
            LeafMeasurement {
                size: size(image_size.width, height).map(|side| px(to_device(side) / scale_factor)),
                first_baseline: None,
            }
        },
    )
}

/// Measuring an image must not keep flex and grid items from shrinking it.
fn without_automatic_minimum(min_size: crate::Size<Length>) -> crate::Size<Length> {
    min_size.map(|min| match min {
        Length::Auto => Pixels::ZERO.into(),
        Length::Definite(_) => min,
    })
}

/// Enlarges `size`, keeping its ratio, until it reaches the sides of `min_size` set as lengths.
fn grow_to(
    min_size: &crate::Size<Length>,
    size: crate::Size<Pixels>,
    rem_size: Pixels,
) -> crate::Size<Pixels> {
    let scale = [(min_size.width, size.width), (min_size.height, size.height)]
        .into_iter()
        .fold(1.0_f32, |scale, (min, side)| match min {
            Length::Definite(DefiniteLength::Absolute(min)) if side > Pixels::ZERO => {
                scale.max(min.to_pixels(rem_size) / side)
            }
            Length::Definite(_) | Length::Auto => scale,
        });
    size.map(|side| side * scale)
}

/// Shrinks `size`, keeping its ratio, until it fits the sides of `max_size` set as lengths.
fn fit_within(
    size: crate::Size<Pixels>,
    max_size: &crate::Size<Length>,
    rem_size: Pixels,
) -> crate::Size<Pixels> {
    let scale = [(max_size.width, size.width), (max_size.height, size.height)]
        .into_iter()
        .fold(1.0_f32, |scale, (max, side)| match max {
            Length::Definite(DefiniteLength::Absolute(max)) => {
                let max = max.to_pixels(rem_size).max(Pixels::ZERO);
                if side > Pixels::ZERO {
                    scale.min(max / side)
                } else {
                    scale
                }
            }
            Length::Definite(DefiniteLength::Fraction(_)) | Length::Auto => scale,
        });
    size.map(|side| side * scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RenderImage;
    use crate::{
        AppContext as _, Context, Corners, DevicePixels, IntoElement, ParentElement as _, Render,
        Size, TestAppContext, canvas, div, point, px, relative, size,
    };
    use std::sync::Arc;

    const TEST_IMG_ID: &str = "test-img";

    fn test_image(frame_count: usize) -> Arc<RenderImage> {
        Arc::new(RenderImage::for_test(frame_count, 1, 1))
    }

    fn test_image_with_size(width: u32, height: u32) -> Arc<RenderImage> {
        Arc::new(RenderImage::for_test(1, width, height))
    }

    /// Overwrites the cached `frame_index` of the sibling `img` during paint.
    fn seed_frame_index(frame_index: usize) -> impl IntoElement {
        canvas(
            |_, _, _| (),
            move |_, _, window, _| {
                window.with_global_id(TEST_IMG_ID.into(), |id, window| {
                    window.with_element_state::<ImgState, _>(id, |state, _| {
                        let mut state = state.expect("img state should be initialized");
                        state.frame_index = frame_index;
                        ((), state)
                    });
                });
            },
        )
    }

    #[gpui::test]
    fn zero_frame_image_does_not_panic_on_paint(cx: &mut TestAppContext) {
        cx.add_empty_window()
            .draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                img(ImageSource::Render(test_image(0))).into_any_element()
            });
    }

    #[gpui::test]
    fn an_image_without_frames_paints_its_fallback(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        for frames in [0, 1] {
            window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                img(test_image(frames))
                    .size(px(20.))
                    .with_fallback(|| div().size_full().bg(crate::black()).into_any_element())
            });
            window.update(|window, _| {
                let scene = &window.rendered_frame.scene;
                assert_eq!(scene.quads.len(), usize::from(frames == 0));
                assert_eq!(scene.polychrome_sprites.len(), frames);
            });
        }
    }

    #[gpui::test]
    fn hidden_img_does_not_draw_its_fallback_or_loading_element(cx: &mut TestAppContext) {
        struct View;

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let text = || div().child("No image").into_any_element();
                div()
                    .child(
                        img(ImageSource::Render(test_image(0)))
                            .hidden()
                            .with_fallback(text),
                    )
                    .child(
                        img(ImageSource::Custom(Arc::new(|_, _| None)))
                            .id(TEST_IMG_ID)
                            .hidden()
                            .with_loading(text),
                    )
            }
        }

        let (_, mut window) = cx.add_window_view(|_, _| View);
        let window = &mut window;
        window.update(|window, cx| window.draw(cx).clear(cx));
        window.advance_clock(LOADING_DELAY);
        window.run_until_parked();
        window.update(|window, cx| window.draw(cx).clear(cx));
    }

    fn test_svg_image(cx: &TestAppContext) -> Arc<RenderImage> {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><rect x="4" y="4" width="16" height="16" fill="#f00"/></svg>"##;
        cx.read(App::svg_renderer)
            .render_single_frame(svg, 1.0)
            .expect("test SVG should render")
    }

    fn capped_svg_with_bitmap(cx: &TestAppContext, width: u32, height: u32) -> Arc<RenderImage> {
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
                <image href="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==" width="1" height="1"/>
            </svg>"#
        );
        cx.read(App::svg_renderer)
            .render_single_frame(svg.as_bytes(), 1.)
            .expect("test SVG should render")
    }

    #[gpui::test]
    fn capped_svg_contain_paints_from_the_start_of_its_natural_bounds(cx: &mut TestAppContext) {
        let image = capped_svg_with_bitmap(cx, 32768, 1);
        let window = &mut cx.add_empty_window();
        window.simulate_scale_factor_change(1.);
        window.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, _| {
            img(ImageSource::Render(image.clone())).into_any_element()
        });
        window.update(|window, _| {
            let [sprite] = window.rendered_frame.scene.polychrome_sprites.as_slice() else {
                panic!("contained SVG should paint in the viewport");
            };
            assert_eq!(
                sprite.bounds,
                Bounds::new(point(px(0.), px(0.)), size(px(32768.), px(1.))).scale(1.)
            );
            assert_eq!(sprite.tile.bounds.size, image.size(0));
        });
    }

    #[gpui::test]
    fn capped_svg_cover_crops_according_to_the_logical_aspect_ratio(cx: &mut TestAppContext) {
        let image = capped_svg_with_bitmap(cx, 16384, 3);
        assert_eq!(image.size(0), size(DevicePixels(8192), DevicePixels(1)));
        let window = &mut cx.add_empty_window();
        window.simulate_scale_factor_change(1.);
        let bounds = Bounds::new(point(px(10.), px(20.)), size(px(80.), px(10.)));
        window.draw(bounds.origin, bounds.size, |_, _| {
            img(ImageSource::Render(image))
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        });
        window.update(|window, _| {
            let [sprite] = window.rendered_frame.scene.polychrome_sprites.as_slice() else {
                panic!("covered SVG should paint within the element bounds");
            };
            assert_eq!(sprite.bounds, bounds.scale(1.));
            assert_eq!(
                sprite.tile.bounds.size,
                size(DevicePixels(12), DevicePixels(1))
            );
        });
    }

    #[gpui::test]
    fn svg_with_embedded_bitmap_reuses_the_loaded_frame(cx: &mut TestAppContext) {
        let bitmap = r#"<image width="8" height="8" href="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="/>"#;
        for content in [
            format!(r#"<g opacity=".8">{bitmap}</g>"#),
            format!(
                r#"<defs>
                <mask id="a" mask="url(#b)"><rect width="8" height="8" fill="white"/></mask>
                <mask id="b" mask="url(#c)"><rect width="8" height="8" fill="white"/></mask>
                <mask id="c">{bitmap}</mask>
            </defs><rect width="8" height="8" mask="url(#a)"/>"#
            ),
        ] {
            let svg = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8">{content}</svg>"#
            );
            let image = cx
                .read(App::svg_renderer)
                .render_single_frame(svg.as_bytes(), 1.)
                .unwrap();
            let mut window = cx.add_empty_window();
            window.simulate_scale_factor_change(1.);
            window.update(|window, cx| {
                window.replace_root(cx, |_, _| SvgImageView {
                    image: image.clone(),
                    sizes: vec![size(px(32.), px(32.)), size(px(64.), px(64.))],
                });
                window.draw(cx).clear(cx);
                let sprites = &window.rendered_frame.scene.polychrome_sprites;
                assert_eq!(sprites.len(), 2);
                assert_eq!(sprites[0].tile.bounds.size, image.size(0));
                assert_eq!(sprites[0].tile, sprites[1].tile);
                assert!(image.svg.is_none());
            });
        }
    }

    struct SvgImageView {
        image: Arc<RenderImage>,
        sizes: Vec<Size<Pixels>>,
    }

    impl Render for SvgImageView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().flex().children(self.sizes.iter().map(|&size| {
                img(ImageSource::Render(self.image.clone()))
                    .w(size.width)
                    .h(size.height)
                    .object_fit(ObjectFit::Fill)
            }))
        }
    }

    #[gpui::test]
    fn large_svg_raster_caps_pixels_without_changing_layout(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let mut window = cx.add_empty_window();
        window.simulate_scale_factor_change(4.);
        window.update(|window, cx| {
            window.replace_root(cx, |_, _| SvgImageView {
                image,
                sizes: vec![size(px(1280.), px(1280.))],
            });
            window.draw(cx).clear(cx);
        });
        window.run_until_parked();
        window.update(|window, _| {
            let sprite = window.rendered_frame.scene.polychrome_sprites[0];
            assert_eq!(
                sprite.bounds.size.map(DevicePixels::from),
                size(DevicePixels(5120), DevicePixels(5120))
            );
            assert_eq!(
                sprite.tile.bounds.size,
                size(DevicePixels(4096), DevicePixels(4096))
            );
        });
    }

    #[gpui::test]
    fn thin_svg_image_still_paints_when_capped(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let (_, mut window) = cx.add_window_view(|_, _| SvgImageView {
            image: image.clone(),
            sizes: vec![size(px(1.), px(10_000.))],
        });
        window.run_until_parked();
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            let tile = window.rendered_frame.scene.polychrome_sprites[0].tile;
            assert_eq!(tile.bounds.size, size(DevicePixels(1), DevicePixels(8192)));
        });
    }

    #[gpui::test]
    fn svg_image_reuses_nine_sizes_per_window(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let sizes: Vec<_> = (12..21)
            .map(|width| size(px(width as f32), px(width as f32)))
            .collect();
        for scale in [1., 2.] {
            let (_, mut window) = cx.add_window_view(|_, _| SvgImageView {
                image: image.clone(),
                sizes: sizes.clone(),
            });
            window.simulate_scale_factor_change(scale);
            window.run_until_parked();
            let mut tiles = || {
                window.update(|window, cx| {
                    window.draw(cx).clear(cx);
                    window
                        .rendered_frame
                        .scene
                        .polychrome_sprites
                        .iter()
                        .map(|sprite| {
                            assert_eq!(
                                sprite.tile.bounds.size,
                                sprite.bounds.size.map(DevicePixels::from)
                            );
                            (sprite.tile.texture_id, sprite.tile.bounds)
                        })
                        .collect::<Vec<_>>()
                })
            };
            let first = tiles();
            assert_eq!(first.len(), sizes.len());
            assert_eq!(tiles(), first);
        }
    }

    #[gpui::test]
    fn dropping_svg_image_drops_its_painted_rasters(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let (view, mut window) = cx.add_window_view(|_, _| SvgImageView {
            image: image.clone(),
            sizes: vec![size(px(40.), px(40.))],
        });
        window.run_until_parked();
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.has_image_atlas_entry(&image));
            window.drop_image(image.clone()).unwrap();
            assert!(window.has_image_atlas_entry(&image));
            view.update(cx, |view, cx| {
                view.sizes.clear();
                cx.notify();
            });
            window.draw(cx).clear(cx);
            assert!(!window.has_image_atlas_entry(&image));
        });
    }

    #[gpui::test]
    fn clipped_svg_image_is_cropped_at_its_snapped_edges(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let window = &mut cx.add_empty_window();
        let snap = |bounds: Bounds<Pixels>, scale_factor: f32| {
            [bounds.left(), bounds.top(), bounds.right(), bounds.bottom()]
                .map(|edge| crate::util::round_to_device_pixel(edge.0, scale_factor) as i32)
        };
        let mut misaligned = Vec::new();
        for scale_factor in [1.25, 1.5] {
            window.simulate_scale_factor_change(scale_factor);
            for (x, y, width) in [(0.3, 0.7, 20.4), (1.5, 0.5, 17.3), (2.7, 3.3, 21.1)] {
                // A square image centered in and clipped by a shorter box, as `ObjectFit::Cover` does.
                let bounds = Bounds::new(point(px(x), px(y)), size(px(width), px(13.)));
                let image_bounds = ObjectFit::Cover.get_bounds(bounds, image.size(0));
                let paint = |window: &mut crate::VisualTestContext| {
                    window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                        let image = image.clone();
                        canvas(
                            |_, _, _| (),
                            move |_, _, window, _| {
                                for clip in [image_bounds, bounds] {
                                    window
                                        .paint_image(
                                            clip,
                                            image_bounds,
                                            Corners::default(),
                                            image.clone(),
                                            0,
                                            false,
                                        )
                                        .unwrap();
                                }
                            },
                        )
                        .size_full()
                        .into_any_element()
                    })
                };
                paint(window);
                window.run_until_parked();
                paint(window);
                let (full_tile, clipped) = window.update(|window, _| {
                    let sprites = &window.rendered_frame.scene.polychrome_sprites;
                    let [.., full, clipped] = sprites.as_slice() else {
                        panic!("both paints should insert a sprite");
                    };
                    (full.tile.bounds, *clipped)
                });

                let [image_left, image_top, ..] = snap(image_bounds, scale_factor);
                let [left, top, right, bottom] = snap(bounds, scale_factor);
                assert_eq!(
                    clipped.bounds.origin.map(|value| value.0 as i32),
                    point(left, top),
                );
                let crop = (
                    clipped.tile.bounds.origin.x.0 - full_tile.origin.x.0,
                    clipped.tile.bounds.origin.y.0 - full_tile.origin.y.0,
                    clipped.tile.bounds.size.width.0,
                    clipped.tile.bounds.size.height.0,
                );
                let expected = (
                    left - image_left,
                    top - image_top,
                    right - left,
                    bottom - top,
                );
                if crop != expected {
                    misaligned.push((scale_factor, x, y, width, crop, expected));
                }
            }
        }
        assert!(
            misaligned.is_empty(),
            "(scale, x, y, width, crop, expected) not texel for texel: {misaligned:?}"
        );
    }

    #[gpui::test]
    fn cover_keeps_bitmap_texels_aligned_at_fractional_scale(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let scale = 1.5;
        window.simulate_scale_factor_change(scale);
        let image = test_image_with_size(24, 24);
        let mut paint = |x, y, width, height| {
            window.draw(
                point(px(x / scale), px(y / scale)),
                size(px(width / scale), px(height / scale)),
                |_, _| {
                    img(ImageSource::Render(image.clone()))
                        .size_full()
                        .aspect_ratio(width / height)
                        .object_fit(ObjectFit::Cover)
                        .into_any_element()
                },
            );
            let sprite =
                window.update(|window, _| window.rendered_frame.scene.polychrome_sprites[0]);
            assert_eq!(
                sprite.bounds.size.map(DevicePixels::from),
                size(DevicePixels(width as i32), DevicePixels(height as i32))
            );
            sprite
        };
        let full = paint(13., 13., 24., 24.);
        assert_eq!(
            full.bounds.size.map(DevicePixels::from),
            full.tile.bounds.size
        );
        // Cover centers the 24-pixel bitmap in a 23-pixel box, putting an edge at 13.5.
        for crop in [paint(14., 13., 23., 24.), paint(13., 14., 24., 23.)] {
            let offset = (crop.bounds.origin - full.bounds.origin).map(DevicePixels::from);
            assert_eq!(crop.tile.bounds.origin, full.tile.bounds.origin + offset);
            assert_eq!(
                crop.tile.bounds.size,
                crop.bounds.size.map(DevicePixels::from)
            );
        }
    }

    #[gpui::test]
    fn image_object_fit_cover_crops_to_element_bounds(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        let image = test_image_with_size(200, 100);
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(image.clone()))
                .size_full()
                .object_fit(ObjectFit::Fill)
                .into_any_element()
        });
        let full_tile_bounds = window.update(|window, _| {
            window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("fill image should paint a sprite")
                .tile
                .bounds
        });

        window.draw(point(px(10.), px(20.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(image))
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        });

        let (rendered_bounds, rendered_tile_bounds, scale_factor) = window.update(|window, _| {
            let sprite = window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("cover image should paint a sprite");
            (sprite.bounds, sprite.tile.bounds, window.scale_factor())
        });
        assert_eq!(
            rendered_bounds,
            Bounds {
                origin: point(px(10.).scale(scale_factor), px(20.).scale(scale_factor)),
                size: size(px(100.).scale(scale_factor), px(100.).scale(scale_factor)),
            }
        );
        assert_eq!(
            (
                rendered_tile_bounds.origin.x.0 - full_tile_bounds.origin.x.0,
                rendered_tile_bounds.origin.y.0 - full_tile_bounds.origin.y.0,
                rendered_tile_bounds.size.width.0,
                rendered_tile_bounds.size.height.0,
            ),
            (50, 0, 100, 100),
        );
    }

    #[gpui::test]
    fn zero_max_size_keeps_image_and_sibling_layout_finite(cx: &mut TestAppContext) {
        let image = test_image_with_size(40, 20);
        let negative_max = size(
            Length::Definite(DefiniteLength::Absolute(px(-10.).into())),
            Length::Auto,
        );
        assert_eq!(
            fit_within(size(px(40.), px(20.)), &negative_max, px(16.)),
            size(px(0.), px(0.))
        );

        for max_size in [
            (
                "max-width",
                img(ImageSource::Render(image.clone())).max_w(px(0.)),
            ),
            (
                "max-height",
                img(ImageSource::Render(image.clone())).max_h(px(0.)),
            ),
            (
                "negative max-width",
                img(ImageSource::Render(image.clone())).max_w(px(-10.)),
            ),
            (
                "negative max-height",
                img(ImageSource::Render(image)).max_h(px(-10.)),
            ),
        ] {
            let window = &mut cx.add_empty_window();
            window.draw(point(px(0.), px(0.)), size(px(200.), px(100.)), |_, _| {
                div()
                    .flex()
                    .child(max_size.1.debug_selector(|| "image".into()))
                    .child(
                        div()
                            .w(px(20.))
                            .h(px(20.))
                            .debug_selector(|| "sibling".into()),
                    )
            });

            let image_bounds = window.debug_bounds("image").unwrap();
            let sibling_bounds = window.debug_bounds("sibling").unwrap();
            assert_eq!(image_bounds.size, size(px(0.), px(0.)), "{0}", max_size.0);
            assert_eq!(
                sibling_bounds.origin,
                point(px(0.), px(0.)),
                "{0}",
                max_size.0
            );
            assert!(sibling_bounds.origin.x.0.is_finite() && sibling_bounds.origin.y.0.is_finite());
        }

        let window = &mut cx.add_empty_window();
        window.draw(point(px(0.), px(0.)), size(px(200.), px(100.)), |_, _| {
            div().child(
                img(ImageSource::Render(test_image_with_size(400, 200)))
                    .max_w(px(100.))
                    .debug_selector(|| "ordinary".into()),
            )
        });
        assert_eq!(
            window.debug_bounds("ordinary").unwrap().size,
            size(px(100.), px(50.))
        );

        let window = &mut cx.add_empty_window();
        window.draw(point(px(0.), px(0.)), size(px(200.), px(100.)), |_, _| {
            div().child(
                img(ImageSource::Render(test_image_with_size(40, 20)))
                    .w(px(100.))
                    .max_h(px(0.))
                    .debug_selector(|| "fixed-width".into()),
            )
        });
        assert_eq!(
            window.debug_bounds("fixed-width").unwrap().size,
            size(px(0.), px(0.))
        );
    }

    #[gpui::test]
    fn image_of_automatic_size_fits_within_its_pixel_max_size(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let wide = test_image_with_size(400, 200);
        let tall = test_image_with_size(200, 400);
        let small = test_image_with_size(40, 20);
        let limited = |image: &Arc<RenderImage>| {
            img(ImageSource::Render(image.clone()))
                .max_w(px(100.))
                .max_h(px(100.))
        };
        for (case, element, expected) in [
            ("wide", limited(&wide), size(px(100.), px(50.))),
            ("tall", limited(&tall), size(px(50.), px(100.))),
            ("already fits", limited(&small), size(px(40.), px(20.))),
            (
                "percentage width",
                limited(&tall).max_w_full(),
                size(px(50.), px(100.)),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(400.), px(400.)), |_, _| {
                div()
                    .w(px(400.))
                    .h(px(400.))
                    .child(element.object_fit(ObjectFit::Fill))
                    .into_any_element()
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .unwrap();
                assert_eq!(
                    sprite.bounds.size,
                    expected.scale(window.scale_factor()),
                    "{case}"
                );
            });
        }
    }

    #[gpui::test]
    fn image_of_automatic_size_fits_within_its_percentage_max_size(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = || {
            img(ImageSource::Render(test_image_with_size(200, 100)))
                .object_fit(ObjectFit::Fill)
                .max_w_full()
                .max_h_full()
        };
        let block = |width: f32, height: f32| div().w(px(width)).h(px(height));
        let assert_painted_size =
            |window: &mut crate::VisualTestContext, case: &str, expected: (f32, f32)| {
                window.update(|window, _| {
                    let [sprite] = window.rendered_frame.scene.polychrome_sprites.as_slice() else {
                        panic!("{case}: expected one image");
                    };
                    assert_eq!(
                        sprite.bounds.size,
                        size(px(expected.0), px(expected.1)).scale(window.scale_factor()),
                        "{case}"
                    );
                });
            };
        for (case, parent, expected) in [
            ("narrow", block(100., 300.).child(image()), (100., 50.)),
            ("low", block(300., 40.).child(image()), (80., 40.)),
            // Only the height of the parent differs from the frame before.
            ("lower", block(300., 30.).child(image()), (60., 30.)),
            (
                "already fits",
                block(300., 300.).child(image()),
                (200., 100.),
            ),
            (
                "only the height is limited",
                block(100., 300.).child(
                    img(ImageSource::Render(test_image_with_size(200, 100)))
                        .object_fit(ObjectFit::Fill)
                        .max_h_full(),
                ),
                (200., 100.),
            ),
            (
                "flex row",
                block(300., 40.).flex().child(image()),
                (80., 40.),
            ),
            (
                "flex row with room",
                block(400., 300.).flex().child(image()),
                (200., 100.),
            ),
            (
                "flex column",
                block(300., 40.).flex().flex_col().child(image()),
                (80., 40.),
            ),
            (
                "flat image in a flex column",
                block(100., 300.).flex().flex_col().child(
                    img(ImageSource::Render(test_image_with_size(500, 21)))
                        .object_fit(ObjectFit::Fill)
                        .max_w_full()
                        .max_h_full(),
                ),
                (100., 4.5),
            ),
            (
                "grid",
                block(300., 40.).grid().grid_rows(1).child(image()),
                (80., 40.),
            ),
            (
                "absolute",
                block(300., 40.).relative().child(image().absolute()),
                (80., 40.),
            ),
            (
                "automatic parent height",
                div().w(px(100.)).child(image()),
                (100., 50.),
            ),
            (
                "pixel limit that doesn't bind",
                block(300., 40.).child(image().max_w(px(150.))),
                (80., 40.),
            ),
            (
                "pixel limit that binds",
                block(300., 40.).child(image().max_w(px(60.))),
                (60., 30.),
            ),
            (
                "padding",
                block(300., 40.).child(image().p(px(10.))),
                (80., 40.),
            ),
            (
                "minimum",
                block(300., 300.).child(image().min_h(px(125.))),
                (250., 125.),
            ),
            (
                "percentage minimum",
                block(300., 300.).child(image().min_w_full()),
                (300., 150.),
            ),
            (
                "shrunk by a flex row",
                block(100., 40.)
                    .flex()
                    .child(image())
                    .child(div().w(px(60.)).flex_none()),
                (40., 20.),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(400.), px(400.)), |_, _| {
                parent.into_any_element()
            });
            assert_painted_size(window, case, expected);
        }
        // Without a parent, only the maximum in pixels limits the width.
        window.draw(
            point(px(0.), px(0.)),
            size(
                AvailableSpace::MaxContent,
                AvailableSpace::Definite(px(40.)),
            ),
            |_, _| image().max_w(px(60.)).into_any_element(),
        );
        assert_painted_size(window, "without a parent", (60., 30.));
    }

    #[gpui::test]
    fn image_of_automatic_size_takes_its_height_from_its_width(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image =
            || img(ImageSource::Render(test_image_with_size(200, 100))).object_fit(ObjectFit::Fill);
        let row = |width: f32| div().flex().w(px(width)).h(px(80.));
        let column = |width: f32| row(width).flex_col();
        let rigid = || div().flex_none().size(px(60.));
        for (case, parent, expected) in [
            // These keep their own size, or layout knows their ratio.
            ("wide row", row(300.).child(image()), (200., 100.)),
            ("rigid", row(100.).child(image().flex_none()), (200., 100.)),
            (
                "absolute",
                row(100.).child(image().absolute().inset_0()),
                (200., 100.),
            ),
            (
                "minimum height",
                row(400.).child(image().min_h(px(150.))),
                (300., 150.),
            ),
            (
                "minimum height in percent",
                row(400.).child(image().min_h(relative(2.))),
                (320., 160.),
            ),
            (
                "maximum height in percent",
                row(400.).child(image().max_h_full()),
                (160., 80.),
            ),
            (
                "minimum width in a low column",
                column(400.).child(image().min_w(px(300.))),
                (300., 150.),
            ),
            (
                "minimum width in percent in a low column",
                column(300.).child(image().min_w_full()),
                (300., 150.),
            ),
            (
                "maximum width in percent in a column",
                column(100.)
                    .items_start()
                    .child(image().flex_grow(1.).max_w_full()),
                (100., 50.),
            ),
            (
                "maximum width in percent and a flex basis in a column",
                column(100.)
                    .items_start()
                    .child(image().flex_basis(px(70.)).max_w_full()),
                (100., 50.),
            ),
            // The height of these follows from the width that the row gives them.
            ("narrow row", row(100.).child(image()), (100., 50.)),
            (
                "narrow wrapping row",
                row(100.).flex_wrap().child(image()),
                (100., 50.),
            ),
            (
                "next to a rigid item",
                row(100.).child(rigid()).child(image()),
                (40., 20.),
            ),
            (
                "maximum width in percent",
                row(100.).child(rigid()).child(image().max_w_full()),
                (40., 20.),
            ),
            (
                "maxima in pixels",
                row(100.)
                    .child(rigid())
                    .child(image().max_w(px(120.)).max_h(px(30.))),
                (40., 20.),
            ),
            ("stretched", row(400.).child(image().flex_1()), (400., 200.)),
            (
                "stretched up to a maximum height",
                row(400.).child(image().flex_1().max_h(px(50.))),
                (100., 50.),
            ),
            // Both sides of this one grow until they reach their minima.
            (
                "minima of both sides",
                row(400.).child(image().min_w(px(210.)).min_h(px(150.))),
                (300., 150.),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(1000.), px(1000.)), |_, _| {
                div().size_full().flex().items_start().child(parent)
            });
            window.update(|window, _| {
                let bounds = window.rendered_frame.scene.polychrome_sprites[0].bounds;
                let expected = size(px(expected.0), px(expected.1)).scale(window.scale_factor());
                assert_eq!(bounds.size, expected, "{case}");
            });
        }
    }

    #[gpui::test]
    fn image_of_automatic_size_rounds_each_natural_side_to_device_pixels(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        window.simulate_scale_factor_change(1.25);
        window.draw(point(px(0.), px(0.)), size(px(1000.), px(1000.)), |_, _| {
            div()
                .flex()
                .child(img(ImageSource::Render(test_image_with_size(3, 401))))
        });
        window.update(|window, _| {
            // 3.75 by 501.25 device pixels
            assert_eq!(
                window.rendered_frame.scene.polychrome_sprites[0]
                    .bounds
                    .size,
                size(px(4.), px(501.)).scale(1.)
            );
        });
    }

    #[gpui::test]
    fn unreached_percentage_max_size_keeps_the_size_of_an_image(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        window.simulate_scale_factor_change(1.25);
        let image =
            || img(ImageSource::Render(test_image_with_size(201, 101))).object_fit(ObjectFit::Fill);
        let sizes = [image(), image().max_w_full().max_h_full()].map(|element| {
            window.draw(point(px(0.), px(0.)), size(px(400.), px(400.)), |_, _| {
                div().size_full().child(element).into_any_element()
            });
            window.update(|window, _| {
                window.rendered_frame.scene.polychrome_sprites[0]
                    .bounds
                    .size
            })
        });
        assert_eq!(sizes[0], sizes[1]);
    }

    #[gpui::test]
    fn svg_image_keeps_its_display_size_when_not_scaled(cx: &mut TestAppContext) {
        // The SVG is 24x24, and its raster has twice as many pixels along each axis.
        let image = test_svg_image(cx);
        let window = &mut cx.add_empty_window();
        for (object_fit, origin) in [
            (ObjectFit::None, point(px(0.), px(0.))),
            (ObjectFit::ScaleDown, point(px(38.), px(38.))),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                img(ImageSource::Render(image.clone()))
                    .size_full()
                    .object_fit(object_fit)
                    .into_any_element()
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect("SVG image should paint a sprite");
                assert_eq!(
                    sprite.bounds,
                    Bounds::new(origin, size(px(24.), px(24.))).scale(window.scale_factor()),
                );
            });
        }
    }

    #[gpui::test]
    fn image_crop_narrower_than_half_a_texel_keeps_one_texel(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        window.draw(point(px(0.), px(0.)), size(px(2.), px(32.)), |_, _| {
            img(ImageSource::Render(test_image_with_size(1, 4)))
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        });

        window.update(|window, _| {
            let sprite = window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("narrow image should paint a sprite");
            assert_eq!(
                sprite.tile.bounds.size,
                size(DevicePixels(1), DevicePixels(4))
            );
        });
    }

    #[gpui::test]
    fn image_crop_at_far_edge_stays_inside_source_tile(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        let image = test_image_with_size(4, 4);
        window.draw(point(px(0.), px(0.)), size(px(16.), px(16.)), |_, _| {
            canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let image_bounds = Bounds::new(bounds.origin, size(px(16.), px(16.)));
                    let crop = Bounds::new(
                        bounds.origin + point(px(14.), px(14.)),
                        size(px(2.), px(2.)),
                    );
                    for bounds in [image_bounds, crop] {
                        window
                            .paint_image(
                                bounds,
                                image_bounds,
                                Corners::default(),
                                image.clone(),
                                0,
                                false,
                            )
                            .unwrap();
                    }
                },
            )
            .size_full()
        });

        window.update(|window, _| {
            let [full, cropped] = window.rendered_frame.scene.polychrome_sprites.as_slice() else {
                panic!("expected full and cropped sprites");
            };
            assert_eq!(
                cropped.tile.bounds,
                Bounds::new(
                    full.tile.bounds.origin + point(DevicePixels(3), DevicePixels(3)),
                    size(DevicePixels(1), DevicePixels(1)),
                )
            );
        });
    }

    #[gpui::test]
    fn percentage_image_remeasures_when_parent_height_changes(cx: &mut TestAppContext) {
        use std::{cell::RefCell, rc::Rc};

        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(40, 30);
        let measured = Rc::new(RefCell::new(Vec::new()));
        // Одна и та же высота 300 px приходит как свободное место и как 50% от 600.
        for fixed in [false, true, false] {
            let measured = measured.clone();
            window.draw(point(px(0.), px(0.)), size(px(500.), px(300.)), |_, _| {
                let row = div().flex().w(px(500.));
                let row = if fixed { row.h(px(600.)) } else { row };
                row.child(
                    img(image.clone())
                        .h(relative(0.5))
                        .object_fit(ObjectFit::Fill),
                )
                .on_children_prepainted(move |bounds, _, _| {
                    measured.borrow_mut().push(bounds[0].size);
                })
            });
        }
        let natural = size(px(40.), px(30.));
        assert_eq!(
            *measured.borrow(),
            [natural, size(px(400.), px(300.)), natural]
        );
    }

    #[gpui::test]
    fn intrinsic_image_size_in_content_sized_flex_parents(cx: &mut TestAppContext) {
        use std::{cell::RefCell, rc::Rc};

        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(40, 30);
        let row = || {
            div().flex().child(
                img(image.clone())
                    .h(relative(0.5))
                    .object_fit(ObjectFit::Fill),
            )
        };
        let outer = || div().flex().w(px(800.)).h(px(600.));
        let viewport = size(px(800.), px(600.));
        let measured = Rc::new(RefCell::new(Vec::new()));
        for (available, parent) in [
            (size(px(500.), px(500.)), row()),
            (viewport, outer().items_center().child(row())),
            (
                viewport,
                outer().flex_col().items_start().child(
                    div()
                        .flex()
                        .flex_col()
                        .child(img(image.clone()).w_full().object_fit(ObjectFit::Fill)),
                ),
            ),
        ] {
            let measured = measured.clone();
            window.draw(point(px(0.), px(0.)), available, |_, _| {
                parent.on_children_prepainted(move |bounds, _, _| {
                    measured.borrow_mut().push(bounds[0].size);
                })
            });
        }
        // Сначала измеряется сама картинка, затем две обёртки по размеру содержимого.
        assert_eq!(*measured.borrow(), [size(px(40.), px(30.)); 3]);
    }

    #[gpui::test]
    fn percentage_image_in_block_and_flex_parents(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(40, 30);
        let wide = || img(test_image_with_size(200, 100)).object_fit(ObjectFit::Fill);
        for (case, parent, expected) in [
            (
                "процент от неопределённой высоты",
                div().w(px(400.)).child(
                    img(image.clone())
                        .h(relative(0.5))
                        .object_fit(ObjectFit::Fill),
                ),
                size(px(40.), px(30.)),
            ),
            (
                "ограничение высоты при неопределённом проценте",
                div().flex().child(
                    img(image.clone())
                        .h(relative(0.5))
                        .min_h(px(60.))
                        .max_h(px(60.))
                        .object_fit(ObjectFit::Fill),
                ),
                size(px(80.), px(60.)),
            ),
            (
                "сжатие рядом с фиксированным элементом",
                div()
                    .flex()
                    .w(px(100.))
                    .child(wide().w_full())
                    .child(div().w(px(60.)).flex_none()),
                size(px(40.), px(20.)),
            ),
            (
                "автоматическая высота во flex-строке",
                div()
                    .flex()
                    .w(px(240.))
                    .h(px(180.))
                    .child(img(image).w(relative(0.5)).object_fit(ObjectFit::Fill)),
                size(px(120.), px(90.)),
            ),
            (
                "отступы в процентах от ширины родителя",
                div()
                    .w(px(200.))
                    .child(wide().w(relative(0.5)).pl(relative(0.1))),
                size(px(100.), px(50.)),
            ),
            (
                "сжатие по высоте с явным минимумом",
                div()
                    .flex()
                    .flex_col()
                    .h(px(100.))
                    .child(wide().h_full().min_h(px(60.)))
                    .child(div().h(px(60.)).flex_none()),
                size(px(120.), px(60.)),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(500.), px(500.)), |_, _| {
                parent.into_any_element()
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect(case);
                assert_eq!(
                    sprite.bounds.size,
                    expected.scale(window.scale_factor()),
                    "{case}"
                );
            });
        }
    }

    #[gpui::test]
    fn image_keeps_intrinsic_size_when_percentages_cannot_resolve(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(40, 30);
        for element in [
            img(image.clone()).w(relative(0.5)),
            img(image.clone()).h(relative(0.5)),
            img(image).w(relative(0.5)).border(px(0.4)).p(px(0.4)),
        ] {
            window.draw(
                point(px(0.), px(0.)),
                crate::AvailableSpace::min_size(),
                |_, _| {
                    div()
                        .child(element.object_fit(ObjectFit::Fill))
                        .into_any_element()
                },
            );
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .unwrap();
                assert_eq!(
                    sprite.bounds.size,
                    size(px(40.), px(30.)).scale(window.scale_factor())
                );
            });
        }
    }

    #[gpui::test]
    fn automatic_image_side_uses_the_constrained_length(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(200, 100);
        let wide = || img(image.clone()).object_fit(ObjectFit::Fill);
        for (case, element) in [
            ("width", wide().w(px(240.)).max_w(px(120.)).max_h(px(100.))),
            ("height", wide().h(px(120.)).max_h(px(60.)).max_w(px(200.))),
            (
                "relative max width",
                wide().w(px(240.)).max_w(relative(0.5)).max_h(px(100.)),
            ),
            (
                "relative max height",
                wide().h(px(120.)).max_h(relative(0.5)).max_w(px(200.)),
            ),
        ] {
            let parent = size(px(240.), px(120.));
            window.draw(point(px(0.), px(0.)), parent, |_, _| {
                div().w(parent.width).h(parent.height).child(element)
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect(case);
                assert_eq!(
                    sprite.bounds.size,
                    size(px(120.), px(60.)).scale(window.scale_factor()),
                    "{case}"
                );
            });
        }
    }

    #[gpui::test]
    fn automatic_image_side_follows_what_layout_makes_of_the_set_one(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = || img(test_image_with_size(200, 100)).object_fit(ObjectFit::Fill);
        let row = |width: f32| div().flex().w(px(width));
        let column = |height: f32| div().flex().flex_col().w(px(700.)).h(px(height));
        let fixed = |side: f32| div().size(px(side)).flex_none();
        for (case, parent, expected) in [
            (
                "row with room",
                row(400.).child(image().w(px(300.))),
                (300., 150.),
            ),
            (
                "too narrow row",
                row(100.).child(image().w(px(300.))),
                (100., 50.),
            ),
            (
                "row beside a rigid item",
                row(100.).child(image().w(px(300.))).child(fixed(60.)),
                (40., 20.),
            ),
            (
                "image that fills a row",
                row(400.).child(image().w(px(100.)).flex_grow(1.)),
                (400., 200.),
            ),
            (
                "minimum width",
                row(100.).child(image().w(px(300.)).min_w(px(160.))),
                (160., 80.),
            ),
            (
                "column with room",
                column(400.).child(image().h(px(300.))),
                (600., 300.),
            ),
            (
                "too low column",
                column(100.).child(image().h(px(300.))),
                (200., 100.),
            ),
            (
                "column beside a rigid item",
                column(100.).child(image().h(px(300.))).child(fixed(60.)),
                (80., 40.),
            ),
            (
                "image that fills a column",
                column(300.).child(image().h(px(100.)).flex_grow(1.)),
                (600., 300.),
            ),
            (
                "set height and percentage maxima",
                row(400.).child(image().h(px(150.)).max_w_full().max_h_full()),
                (300., 150.),
            ),
            (
                "limited height and two maxima",
                row(400.).child(image().h(px(150.)).max_w(px(300.)).max_h(px(50.))),
                (100., 50.),
            ),
            (
                "maximum height beside a set width",
                row(400.).child(image().w(px(300.)).max_h(px(100.))),
                (200., 100.),
            ),
            (
                "minimum height beside a set width",
                row(400.).child(image().w(px(100.)).min_h(px(100.))),
                (200., 100.),
            ),
            (
                "maximum width beside a set height",
                row(400.).child(image().h(px(150.)).max_w(px(200.))),
                (200., 100.),
            ),
            (
                "minimum width beside a set height",
                row(400.).child(image().h(px(50.)).min_w(px(200.))),
                (200., 100.),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(700.), px(700.)), |_, _| {
                parent
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect(case);
                assert_eq!(
                    sprite.bounds.size,
                    size(px(expected.0), px(expected.1)).scale(window.scale_factor()),
                    "{case}"
                );
            });
        }
    }

    #[gpui::test]
    fn parents_fit_an_image_with_one_set_side(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = || img(test_image_with_size(200, 100));
        let parent = || div().debug_selector(|| "parent".into());
        let column = || parent().flex().flex_col();
        for (case, tree, expected) in [
            (
                "column that limits a set width",
                div().w(px(100.)).child(
                    column()
                        .child(image().w(px(300.)).max_w_full())
                        .child(div().h(px(20.))),
                ),
                (100., 70.),
            ),
            (
                "row that shrinks a set width",
                div()
                    .w(px(100.))
                    .child(parent().flex().child(image().w(px(300.)))),
                (100., 50.),
            ),
            (
                "maximum height in percent",
                div()
                    .flex()
                    .h(px(60.))
                    .child(parent().child(image().h(px(300.)).max_h_full())),
                (120., 60.),
            ),
            (
                "minimum height in percent",
                div()
                    .flex()
                    .h(px(60.))
                    .child(parent().child(image().h(px(30.)).min_h_full())),
                (120., 60.),
            ),
            (
                "flex basis beside a set width",
                div()
                    .w(px(400.))
                    .child(column().child(image().w(px(300.)).flex_basis(px(30.)))),
                (400., 30.),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(400.), px(400.)), |_, _| tree);
            let bounds = window.debug_bounds("parent").expect(case);
            assert_eq!(bounds.size, size(px(expected.0), px(expected.1)), "{case}");
        }
    }

    #[gpui::test]
    fn the_other_side_of_an_image_is_rounded_to_the_nearest_pixel(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        window.simulate_scale_factor_change(1.25);
        let image =
            |width, height| img(test_image_with_size(width, height)).object_fit(ObjectFit::Fill);
        let parent = || div().size(px(200.));
        for (parent, expected) in [
            // 33 pixels are 41.25 device pixels. The other side still belongs to 33 pixels.
            (parent().child(image(40, 90).w(px(33.))), (41., 93.)),
            (parent().child(image(90, 40).h(px(33.))), (93., 41.)),
            // Half a device pixel is rounded down.
            (parent().child(image(200, 100).w(px(60.))), (75., 37.)),
            // 70 device pixels belong to 31.1 device pixels.
            (
                div()
                    .w(px(56.))
                    .child(image(90, 40).w(px(100.)).max_w_full()),
                (70., 31.),
            ),
            (
                div()
                    .flex()
                    .flex_col()
                    .h(px(56.))
                    .child(image(40, 90).h(px(100.))),
                (31., 70.),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(200.), px(200.)), |_, _| {
                parent
            });
            window.update(|window, _| {
                let sprites = &window.rendered_frame.scene.polychrome_sprites;
                let size = sprites.last().unwrap().bounds.size;
                assert_eq!((size.width.0, size.height.0), expected);
            });
        }
    }

    #[gpui::test]
    fn aspect_ratio_sizes_the_auto_axis(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(40, 80);
        let intrinsic = test_image_with_size(40, 30);
        let with_ratio = || img(ImageSource::Render(image.clone())).aspect_ratio(4. / 3.);
        for element in [
            with_ratio().w(relative(0.5)),
            with_ratio().h(relative(0.5)),
            with_ratio().w(px(120.)),
            with_ratio().h(px(90.)),
            img(test_image_with_size(120, 240)).aspect_ratio(4. / 3.),
            img(ImageSource::Render(intrinsic.clone())).w(relative(0.5)),
            img(ImageSource::Render(intrinsic)).h(relative(0.5)),
        ] {
            let container = size(px(240.), px(180.));
            window.draw(point(px(0.), px(0.)), container, |_, _| {
                div()
                    .w(container.width)
                    .h(container.height)
                    .child(element.object_fit(ObjectFit::Fill))
                    .into_any_element()
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect("loaded image should paint a sprite");
                assert_eq!(
                    sprite.bounds.size,
                    size(px(120.), px(90.)).scale(window.scale_factor())
                );
            });
        }
    }

    #[gpui::test]
    fn image_without_set_sides_keeps_its_ratio_at_its_minimum_width(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(100, 50);
        let wide = || img(ImageSource::Render(image.clone()));
        for (case, element) in [
            ("minimum width", wide().min_w(px(200.))),
            (
                "minimum width over a set width",
                wide().w(px(100.)).min_w(px(200.)),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(200.), px(200.)), |_, _| {
                div()
                    .child(element.object_fit(ObjectFit::Fill))
                    .into_any_element()
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect("loaded image should paint a sprite");
                assert_eq!(
                    sprite.bounds.size,
                    size(px(200.), px(100.)).scale(window.scale_factor()),
                    "{case}"
                );
            });
        }
    }

    #[gpui::test]
    fn set_sides_are_not_overridden_by_the_intrinsic_ratio(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let image = test_image_with_size(200, 100);
        let wide = || img(ImageSource::Render(image.clone()));
        let definite = || div().w(px(400.)).h(px(100.));

        for (case, parent, element, expected) in [
            (
                "lengths",
                definite(),
                wide().w(px(300.)).h(px(50.)),
                size(px(300.), px(50.)),
            ),
            (
                "percentage and length",
                definite(),
                wide().w_full().h(px(50.)),
                size(px(400.), px(50.)),
            ),
            (
                "percentages",
                definite(),
                wide().size_full(),
                size(px(400.), px(100.)),
            ),
            // A percentage of an indefinite size behaves as `auto`.
            (
                "indefinite height",
                div().w(px(400.)),
                wide().size_full(),
                size(px(400.), px(200.)),
            ),
            (
                "indefinite width",
                div().absolute(),
                wide().w_full().h(px(50.)),
                size(px(100.), px(50.)),
            ),
        ] {
            window.draw(point(px(0.), px(0.)), size(px(500.), px(500.)), |_, _| {
                div()
                    .child(parent.child(element.object_fit(ObjectFit::Fill)))
                    .into_any_element()
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect("loaded image should paint a sprite");
                assert_eq!(
                    sprite.bounds.size,
                    expected.scale(window.scale_factor()),
                    "{case}"
                );
            });
        }
    }

    #[gpui::test]
    fn explicit_aspect_ratio_is_not_overridden_by_intrinsic_ratio(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();

        // A portrait image in a square container
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            div()
                .size(px(100.))
                .overflow_hidden()
                .child(
                    img(ImageSource::Render(test_image_with_size(100, 200)))
                        .size_full()
                        .aspect_square()
                        .object_fit(ObjectFit::Contain),
                )
                .into_any_element()
        });

        let (rendered_bounds, scale_factor) = window.update(|window, _| {
            let sprite = window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("contained image should paint a sprite");
            (sprite.bounds, window.scale_factor())
        });

        // The element stays 100x100, so the image is letterboxed horizontally
        assert_eq!(
            rendered_bounds,
            Bounds {
                origin: point(px(25.).scale(scale_factor), px(0.).scale(scale_factor)),
                size: size(px(50.).scale(scale_factor), px(100.).scale(scale_factor)),
            }
        );
    }

    #[gpui::test]
    fn svg_image_object_fit_uses_the_display_size(cx: &mut TestAppContext) {
        // The SVG is 24x24, and is rasterized at twice that size.
        let image = test_svg_image(cx);
        let window = &mut cx.add_empty_window();
        let cases: [(&str, fn() -> ObjectFit, Bounds<Pixels>); 2] = [
            (
                "none",
                || ObjectFit::None,
                Bounds::new(point(px(0.), px(0.)), size(px(24.), px(24.))),
            ),
            (
                "scale down",
                || ObjectFit::ScaleDown,
                Bounds::new(point(px(3.), px(3.)), size(px(24.), px(24.))),
            ),
        ];
        for (name, object_fit, expected) in cases {
            let paint = |window: &mut crate::VisualTestContext| {
                window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                    img(ImageSource::Render(image.clone()))
                        .size(px(30.))
                        .object_fit(object_fit())
                        .into_any_element()
                })
            };
            paint(window);
            window.run_until_parked();
            paint(window);
            window.update(|window, _| {
                let sprites = &window.rendered_frame.scene.polychrome_sprites;
                let sprite = sprites.last().expect("the image should paint a sprite");
                assert_eq!(
                    sprite.bounds,
                    expected.scale(window.scale_factor()),
                    "{name}"
                );
            });
        }
    }

    #[gpui::test]
    fn image_object_fit_cover_clamps_corner_radii_to_visible_bounds(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(test_image_with_size(200, 100)))
                .size_full()
                .rounded(px(100.))
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        });

        let (corner_radius, expected_corner_radius) = window.update(|window, _| {
            (
                window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .map(|sprite| sprite.corner_radii.top_left),
                px(50.).scale(window.scale_factor()),
            )
        });
        assert_eq!(corner_radius, Some(expected_corner_radius));
    }

    #[gpui::test]
    fn rounded_image_radii_fit_snapped_bounds(cx: &mut TestAppContext) {
        struct RoundedImages {
            wide: Arc<RenderImage>,
            tall: Arc<RenderImage>,
        }

        impl Render for RoundedImages {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let sides = [17., 18., 19., 21., 23., 25., 29., 31.];
                div().size_full().children(
                    [self.wide.clone(), self.tall.clone()]
                        .into_iter()
                        .enumerate()
                        .flat_map(|(row, image)| {
                            sides.into_iter().enumerate().map(move |(column, side)| {
                                img(ImageSource::Render(image.clone()))
                                    .absolute()
                                    .left(px(column as f32 * 40.))
                                    .top(px(row as f32 * 40.))
                                    .size(px(side))
                                    .rounded_full()
                            })
                        }),
                )
            }
        }

        let window = cx.add_window(|_, _| RoundedImages {
            wide: test_image_with_size(16, 11),
            tall: test_image_with_size(11, 16),
        });
        for scale_factor in [1., 1.25, 1.5, 1.75, 2., 2.5, 3.] {
            cx.platform()
                .expect_window(window.into())
                .simulate_scale_factor_change(scale_factor);
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let sprites = &window.rendered_frame.scene.polychrome_sprites;
                assert_eq!(sprites.len(), 16);
                for sprite in sprites {
                    assert_eq!(
                        sprite.corner_radii,
                        sprite
                            .corner_radii
                            .clamp_radii_for_quad_size(sprite.bounds.size),
                        "scale={scale_factor}, bounds={:?}",
                        sprite.bounds,
                    );
                }
            })
            .unwrap();
        }
    }

    #[gpui::test]
    fn stale_frame_index_is_clamped_when_image_changes(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();

        // Assert that a cached frame_index from a previous multi-frame image
        // does not cause an out-of-bounds panic when the image is replaced
        // with one that has fewer frames.
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            div()
                .child(img(ImageSource::Render(test_image(5))).id(TEST_IMG_ID))
                .child(seed_frame_index(4))
                .into_any_element()
        });
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(test_image(1)))
                .id(TEST_IMG_ID)
                .into_any_element()
        });
    }

    #[gpui::test]
    fn image_source_can_change_between_layout_and_paint(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        let animation = test_image(5);
        let still = test_image(1);
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            div()
                .child(img(animation.clone()).id(TEST_IMG_ID))
                .child(seed_frame_index(1))
                .into_any_element()
        });

        let source = ImageSource::Custom(Arc::new({
            let still = still.clone();
            move |window, _| {
                Some(Ok(if window.invalidator.is_paint() {
                    still.clone()
                } else {
                    animation.clone()
                }))
            }
        }));
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(source)
                .id(TEST_IMG_ID)
                .size(px(24.))
                .object_fit(ObjectFit::Fill)
                .into_any_element()
        });
        window.update(|window, _| assert!(window.has_image_frame_atlas_entry(still.id, 0)));
    }

    #[gpui::test]
    fn replaced_animation_starts_at_its_first_frame(cx: &mut TestAppContext) {
        struct View(Arc<RenderImage>);

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                img(ImageSource::Render(self.0.clone())).id(TEST_IMG_ID)
            }
        }

        let delay = Duration::from_millis(100);
        let animation = || {
            Arc::new(RenderImage::from_frames([0, 1, 2].map(|shade| {
                crate::ImageFrame::from_bgra(1, 1, vec![shade, 0, 0, 255], delay).expect("frame")
            })))
        };
        let (first, second) = (animation(), animation());
        let (view, mut window) = cx.add_window_view(|_, _| View(first.clone()));
        let window = &mut window;
        window.update(|window, _| window.activate_window());
        window.run_until_parked();
        window.update(|window, cx| window.draw(cx).clear(cx));
        window.advance_clock(delay);
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.has_image_frame_atlas_entry(first.id, 1));
        });

        view.update(window, |view, cx| {
            view.0 = second.clone();
            cx.notify();
        });
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.has_image_frame_atlas_entry(second.id, 0));
            assert!(!window.has_image_frame_atlas_entry(second.id, 1));
        });
    }

    fn record_frame_index(observed: Arc<std::sync::atomic::AtomicUsize>) -> impl IntoElement {
        canvas(
            |_, _, _| (),
            move |_, _, window, _| {
                window.with_global_id(TEST_IMG_ID.into(), |id, window| {
                    window.with_element_state::<ImgState, _>(id, |state, _| {
                        let state = state.expect("img state should be initialized");
                        observed.store(state.frame_index, std::sync::atomic::Ordering::SeqCst);
                        ((), state)
                    });
                });
            },
        )
    }

    #[gpui::test]
    fn pending_images_redraw_at_the_loading_delay_only_for_a_placeholder(cx: &mut TestAppContext) {
        struct SlowImage;

        impl crate::Asset for SlowImage {
            type Source = (bool, bool);
            type Output = Arc<RenderImage>;

            fn load(
                _: Self::Source,
                cx: &mut App,
            ) -> impl Future<Output = Self::Output> + Send + 'static {
                let timer = cx.background_executor().timer(LOADING_DELAY * 2);
                async move {
                    timer.await;
                    test_image_with_size(16, 16)
                }
            }
        }

        struct View {
            source: (bool, bool),
            placeholder: bool,
            renders: usize,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                let source = self.source;
                let image = img(move |window: &mut Window, cx: &mut App| {
                    window.use_asset::<SlowImage>(&source, cx).map(Ok)
                })
                .id(TEST_IMG_ID)
                .size(px(16.));
                if self.placeholder {
                    image.with_loading(|| div().size_full().bg(crate::black()).into_any_element())
                } else {
                    image
                }
            }
        }

        for (initial, pending) in [(false, false), (true, true), (true, false), (false, true)] {
            let window = cx.open_window(size(px(100.), px(100.)), |_, _| View {
                source: (initial, pending),
                placeholder: initial,
                renders: 0,
            });
            let snapshot = |cx: &mut TestAppContext| {
                cx.run_until_parked();
                window
                    .update(cx, |view, window, _| {
                        let scene = &window.rendered_frame.scene;
                        (
                            view.renders,
                            scene.quads.len(),
                            scene.polychrome_sprites.len(),
                        )
                    })
                    .unwrap()
            };
            assert_eq!(snapshot(cx), (1, 0, 0));
            cx.advance_clock(LOADING_DELAY / 2);
            if initial != pending {
                window
                    .update(cx, |view, _, cx| {
                        view.placeholder = pending;
                        cx.notify();
                    })
                    .unwrap();
                cx.run_frame();
            }
            let before = 1 + usize::from(initial != pending);
            assert_eq!(snapshot(cx), (before, 0, 0));
            cx.advance_clock(LOADING_DELAY / 2);
            cx.run_frame();
            let after = before + usize::from(pending);
            assert_eq!(
                snapshot(cx),
                (after, usize::from(pending), 0),
                "{initial} -> {pending}"
            );
            cx.advance_clock(LOADING_DELAY);
            cx.run_frame();
            assert_eq!(snapshot(cx), (after + 1, 0, 1));
        }
    }

    #[gpui::test]
    fn img_without_an_id_draws_its_loading_placeholder(cx: &mut TestAppContext) {
        struct View;

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                img(ImageSource::Custom(Arc::new(|_, _| None)))
                    .size(px(16.))
                    .with_loading(|| div().size_full().bg(crate::black()).into_any_element())
            }
        }

        let (_, mut window) = cx.add_window_view(|_, _| View);
        let window = &mut window;
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
        });
    }

    #[gpui::test]
    fn img_loading_placeholder_appears_after_loading_delay(cx: &mut TestAppContext) {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct LoadingImageView {
            resolved: Arc<AtomicBool>,
            loading_rendered: Arc<AtomicBool>,
            image: Arc<RenderImage>,
        }

        impl Render for LoadingImageView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let resolved = self.resolved.clone();
                let image = self.image.clone();
                let loading_rendered = self.loading_rendered.clone();
                img(ImageSource::Custom(Arc::new(move |_, _| {
                    resolved.load(Ordering::SeqCst).then(|| Ok(image.clone()))
                })))
                .id(TEST_IMG_ID)
                .size(px(16.))
                .with_loading(move || {
                    loading_rendered.store(true, Ordering::SeqCst);
                    div().size(px(16.)).into_any_element()
                })
            }
        }

        let resolved = Arc::new(AtomicBool::new(false));
        let loading_rendered = Arc::new(AtomicBool::new(false));
        let (_, mut window) = cx.add_window_view(|_, _| LoadingImageView {
            resolved: resolved.clone(),
            loading_rendered: loading_rendered.clone(),
            image: test_image_with_size(16, 16),
        });
        let window = &mut window;

        window.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!loading_rendered.load(Ordering::SeqCst));

        window.advance_clock(LOADING_DELAY - Duration::from_millis(1));
        window.run_until_parked();
        window.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!loading_rendered.load(Ordering::SeqCst));

        window.advance_clock(Duration::from_millis(1));
        window.run_until_parked();
        window.update(|window, cx| window.draw(cx).clear(cx));
        assert!(loading_rendered.load(Ordering::SeqCst));

        loading_rendered.store(false, Ordering::SeqCst);
        resolved.store(true, Ordering::SeqCst);
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.scene.polychrome_sprites.len(), 1);
        });
        assert!(!loading_rendered.load(Ordering::SeqCst));
    }

    #[gpui::test]
    fn animated_img_advances_frames_with_executor_clock(cx: &mut TestAppContext) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let delay = Duration::from_millis(100);
        let frame_0 =
            crate::ImageFrame::from_bgra(1, 1, vec![0, 0, 255, 255], delay).expect("frame 0");
        let frame_1 =
            crate::ImageFrame::from_bgra(1, 1, vec![255, 0, 0, 255], delay).expect("frame 1");
        let image = Arc::new(RenderImage::from_frames([frame_0, frame_1]));
        let observed = Arc::new(AtomicUsize::new(usize::MAX));

        struct AnimatedImageView {
            image: Arc<RenderImage>,
            observed: Arc<AtomicUsize>,
        }

        impl Render for AnimatedImageView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .child(img(ImageSource::Render(self.image.clone())).id(TEST_IMG_ID))
                    .child(record_frame_index(self.observed.clone()))
            }
        }

        let (_, mut window) = cx.add_window_view(|_, _| AnimatedImageView {
            image,
            observed: observed.clone(),
        });
        let window = &mut window;
        window.update(|window, _| window.activate_window());
        window.run_until_parked();

        window.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(observed.load(Ordering::SeqCst), 0);

        window.advance_clock(Duration::from_millis(50));
        window.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(observed.load(Ordering::SeqCst), 0);

        window.advance_clock(Duration::from_millis(50));
        window.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(observed.load(Ordering::SeqCst), 1);

        window.advance_clock(delay);
        window.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(observed.load(Ordering::SeqCst), 0);
    }

    #[cfg(feature = "image")]
    #[gpui::test]
    fn finite_gif_stops_on_the_last_frame(cx: &mut TestAppContext) {
        use crate::{DefaultImageDecoder, ImageDecodeLimits, ImageDecoder as _};
        use image::codecs::gif::{GifEncoder, Repeat};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut bytes = Vec::new();
        {
            let mut encoder = GifEncoder::new(&mut bytes);
            encoder.set_repeat(Repeat::Finite(1)).expect("повтор");
            let frames = [0, 255].map(|shade| {
                image::Frame::new(image::RgbaImage::from_pixel(
                    1,
                    1,
                    image::Rgba([shade, 0, 0, 255]),
                ))
            });
            encoder.encode_frames(frames).expect("кадры GIF");
        }
        let image = DefaultImageDecoder
            .decode(&bytes, None, ImageDecodeLimits::default())
            .expect("декодирование GIF")
            .expect("формат GIF");

        struct View(Arc<RenderImage>, Arc<AtomicUsize>);

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .child(img(self.0.clone()).id(TEST_IMG_ID))
                    .child(record_frame_index(self.1.clone()))
            }
        }

        let delay = image.frame_duration(0);
        let observed = Arc::new(AtomicUsize::new(usize::MAX));
        let (_, mut window) = cx.add_window_view(|_, _| View(Arc::new(image), observed.clone()));
        let window = &mut window;
        window.update(|window, _| window.activate_window());
        window.run_until_parked();
        for expected in [0, 1, 0, 1, 1, 1] {
            window.update(|window, cx| window.draw(cx).clear(cx));
            assert_eq!(observed.load(Ordering::SeqCst), expected);
            window.advance_clock(delay);
        }
    }

    #[gpui::test]
    fn animated_img_renders_once_per_image_frame(cx: &mut TestAppContext) {
        use std::{cell::Cell, rc::Rc};

        struct View {
            image: Arc<RenderImage>,
            renders: Rc<Cell<usize>>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                img(ImageSource::Render(self.image.clone())).id(TEST_IMG_ID)
            }
        }

        let frames = [0, 1, 2].map(|shade| {
            crate::ImageFrame::from_bgra(1, 1, vec![shade, 0, 0, 255], Duration::from_millis(100))
                .expect("frame")
        });
        let image = Arc::new(RenderImage::from_frames(frames));
        let renders = Rc::new(Cell::new(0));
        let (_, mut window) = cx.add_window_view(|_, _| View {
            image: image.clone(),
            renders: renders.clone(),
        });
        let window = &mut window;
        window.update(|window, _| window.activate_window());
        window.run_until_parked();
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            window.run_next_frame_callbacks(cx);
        });
        renders.set(0);

        // Display frames arrive every 10 ms for 200 ms.
        for _ in 0..20 {
            window.advance_clock(Duration::from_millis(10));
            window.run_until_parked();
            window.update(|window, cx| window.run_next_frame_callbacks(cx));
            cx.run_frame();
        }
        assert_eq!(renders.get(), 2);
        window.update(|window, _| {
            assert!(window.has_image_frame_atlas_entry(image.id, 2));
        });
    }

    #[gpui::test]
    fn animated_img_does_not_replay_frames_after_a_stall(cx: &mut TestAppContext) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct View {
            image: Arc<RenderImage>,
            observed: Arc<AtomicUsize>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .child(img(ImageSource::Render(self.image.clone())).id(TEST_IMG_ID))
                    .child(record_frame_index(self.observed.clone()))
            }
        }

        let frames = [0, 1, 2].map(|shade| {
            crate::ImageFrame::from_bgra(1, 1, vec![shade, 0, 0, 255], Duration::from_millis(100))
                .expect("frame")
        });
        let image = Arc::new(RenderImage::from_frames(frames));
        let observed = Arc::new(AtomicUsize::new(usize::MAX));
        let (_, mut window) = cx.add_window_view(|_, _| View {
            image,
            observed: observed.clone(),
        });
        let window = &mut window;
        window.update(|window, _| window.activate_window());
        window.run_until_parked();
        window.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(observed.load(Ordering::SeqCst), 0);

        // Move only the clock, so that no timer renders the view during a stall.
        let mut frame_after = |millis| {
            let clock = window.scheduler().clock();
            clock.advance(Duration::from_millis(millis));
            window.update(|window, cx| window.draw(cx).clear(cx));
            observed.load(Ordering::SeqCst)
        };
        assert_eq!(frame_after(1000), 1, "a stall advances a single frame");
        assert_eq!(frame_after(16), 1, "the lost time should not be replayed");
        assert_eq!(frame_after(84), 2);
        assert_eq!(frame_after(130), 0);
        assert_eq!(frame_after(70), 1, "a late redraw keeps the frame timing");
    }

    fn animated_test_image(delays: &[Duration]) -> Arc<RenderImage> {
        Arc::new(RenderImage::from_frames(delays.iter().enumerate().map(
            |(ix, &delay)| {
                crate::ImageFrame::from_bgra(1, 1, vec![ix as u8, 0, 0, 255], delay).expect("frame")
            },
        )))
    }

    #[gpui::test]
    fn animated_img_cancels_pending_timer_when_hidden(cx: &mut TestAppContext) {
        use std::{cell::Cell, rc::Rc};

        #[derive(Clone, Copy)]
        enum VisibilityMode {
            Visible,
            SelfHidden,
            ParentHidden,
        }

        struct View {
            image: Arc<RenderImage>,
            mode: VisibilityMode,
            renders: Rc<Cell<usize>>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                let image = img(ImageSource::Render(self.image.clone()))
                    .id(TEST_IMG_ID)
                    .size(px(16.));
                match self.mode {
                    VisibilityMode::Visible => div().child(image),
                    VisibilityMode::SelfHidden => div().child(image.hidden()),
                    VisibilityMode::ParentHidden => div().hidden().child(image),
                }
            }
        }

        let delay = Duration::from_millis(100);
        let mut spurious_renders = Vec::new();
        for (case, hidden_mode) in [
            ("self hidden", VisibilityMode::SelfHidden),
            ("parent hidden", VisibilityMode::ParentHidden),
        ] {
            let renders = Rc::new(Cell::new(0));
            let (view, mut window) = cx.add_window_view(|_, _| View {
                image: animated_test_image(&[delay, delay]),
                mode: VisibilityMode::Visible,
                renders: renders.clone(),
            });
            let window = &mut window;
            window.update(|window, _| window.activate_window());
            window.run_until_parked();

            renders.set(0);
            view.update(window, |view, cx| {
                view.mode = hidden_mode;
                cx.notify();
            });
            window.run_until_parked_with_frame();
            assert!(renders.get() > 0, "{case}: hiding should redraw once");

            renders.set(0);
            window.advance_clock(delay);
            window.run_until_parked();
            spurious_renders.push((case, renders.get()));

            view.update(window, |view, cx| {
                view.mode = VisibilityMode::Visible;
                cx.notify();
            });
            window.run_until_parked();
            renders.set(0);
            window.advance_clock(delay);
            window.run_until_parked_with_frame();
            assert_eq!(renders.get(), 1, "{case}: unhiding should resume animation");
        }
        assert_eq!(spurious_renders, [("self hidden", 0), ("parent hidden", 0)]);
    }

    #[gpui::test]
    fn animated_img_cancels_pending_timer_when_clipped(cx: &mut TestAppContext) {
        use std::{cell::Cell, rc::Rc};

        struct View {
            image: Arc<RenderImage>,
            offset: Pixels,
            renders: Rc<Cell<usize>>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                div().size(px(20.)).overflow_hidden().child(
                    img(ImageSource::Render(self.image.clone()))
                        .id(TEST_IMG_ID)
                        .absolute()
                        .left(self.offset)
                        .size(px(10.)),
                )
            }
        }

        let delay = Duration::from_millis(100);
        let renders = Rc::new(Cell::new(0));
        let (view, mut window) = cx.add_window_view(|_, _| View {
            image: animated_test_image(&[delay, delay]),
            offset: px(0.),
            renders: renders.clone(),
        });
        let window = &mut window;
        window.update(|window, _| window.activate_window());
        window.run_until_parked();

        renders.set(0);
        view.update(window, |view, cx| {
            view.offset = px(50.);
            cx.notify();
        });
        window.run_until_parked_with_frame();
        assert!(renders.get() > 0);

        renders.set(0);
        window.advance_clock(delay);
        window.run_until_parked();
        assert_eq!(renders.get(), 0);

        view.update(window, |view, cx| {
            view.offset = px(0.);
            cx.notify();
        });
        window.run_until_parked();
        renders.set(0);
        window.advance_clock(delay);
        window.run_until_parked_with_frame();
        assert_eq!(renders.get(), 1);
    }

    #[gpui::test]
    fn animated_img_cancels_pending_timer_when_paused_or_source_changes(cx: &mut TestAppContext) {
        use std::{cell::Cell, rc::Rc};

        #[derive(Clone)]
        enum SourceMode {
            Animated(Arc<RenderImage>),
            ZeroFrames(Arc<RenderImage>),
            Error,
            Loading,
        }

        struct View {
            mode: SourceMode,
            renders: Rc<Cell<usize>>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                let mode = self.mode.clone();
                let source = ImageSource::Custom(Arc::new(move |_, _| match &mode {
                    SourceMode::Animated(image) | SourceMode::ZeroFrames(image) => {
                        Some(Ok(image.clone()))
                    }
                    SourceMode::Error => Some(Err(crate::ImageCacheError::Io(Arc::new(
                        std::io::Error::other("load failed"),
                    )))),
                    SourceMode::Loading => None,
                }));
                img(source).id(TEST_IMG_ID).size(px(16.))
            }
        }

        let delay = Duration::from_millis(100);
        let mut spurious_renders = Vec::new();
        for case in [
            "deactivated",
            "reduce_motion",
            "error",
            "zero_frames",
            "loading",
        ] {
            cx.update(|cx| cx.set_reduce_motion(false));
            let renders = Rc::new(Cell::new(0));
            let (view, mut window) = cx.add_window_view(|_, _| View {
                mode: SourceMode::Animated(animated_test_image(&[delay, delay])),
                renders: renders.clone(),
            });
            let window = &mut window;
            window.update(|window, _| window.activate_window());
            window.run_until_parked_with_frame();

            renders.set(0);
            match case {
                "deactivated" => {
                    window.deactivate_window();
                    window.run_until_parked_with_frame();
                }
                "reduce_motion" => {
                    window.update(|_, cx| cx.set_reduce_motion(true));
                    window.run_until_parked_with_frame();
                }
                "error" => {
                    view.update(window, |view, cx| {
                        view.mode = SourceMode::Error;
                        cx.notify();
                    });
                    window.run_until_parked_with_frame();
                }
                "zero_frames" => {
                    view.update(window, |view, cx| {
                        view.mode = SourceMode::ZeroFrames(test_image(0));
                        cx.notify();
                    });
                    window.run_until_parked_with_frame();
                }
                "loading" => {
                    view.update(window, |view, cx| {
                        view.mode = SourceMode::Loading;
                        cx.notify();
                    });
                    window.run_until_parked_with_frame();
                }
                _ => unreachable!(),
            }
            assert!(renders.get() > 0, "{case}: transition should redraw once");

            renders.set(0);
            window.advance_clock(delay);
            window.run_until_parked_with_frame();
            spurious_renders.push((case, renders.get()));
        }
        cx.update(|cx| cx.set_reduce_motion(false));
        assert_eq!(
            spurious_renders,
            [
                ("deactivated", 0),
                ("reduce_motion", 0),
                ("error", 0),
                ("zero_frames", 0),
                ("loading", 0),
            ]
        );
    }

    #[gpui::test]
    fn animated_img_cancels_pending_timer_on_zero_duration_frame(cx: &mut TestAppContext) {
        use std::{cell::Cell, rc::Rc};

        struct View {
            image: Arc<RenderImage>,
            renders: Rc<Cell<usize>>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                img(ImageSource::Render(self.image.clone()))
                    .id(TEST_IMG_ID)
                    .size(px(16.))
            }
        }

        let delay = Duration::from_millis(100);
        let renders = Rc::new(Cell::new(0));
        let (_, mut window) = cx.add_window_view(|_, _| View {
            image: animated_test_image(&[delay, Duration::ZERO]),
            renders: renders.clone(),
        });
        let window = &mut window;
        window.update(|window, _| window.activate_window());
        window.run_until_parked_with_frame();

        // Advance only the clock so the 100 ms timer hasn't run yet, then draw directly
        // to transition onto the zero-duration frame (`NextFrame::Immediate`).
        window.scheduler().clock().advance(delay);
        window.update(|window, cx| window.draw(cx).clear(cx));

        renders.set(0);
        window.run_until_parked();
        assert_eq!(renders.get(), 0);

        window.run_frame();
        window.run_until_parked();
        assert_eq!(renders.get(), 1);
    }

    #[gpui::test]
    fn each_phase_uses_the_current_style(cx: &mut TestAppContext) {
        use std::{cell::RefCell, rc::Rc};

        type Change = fn(&mut Img, &crate::FocusHandle, &mut Window, &mut App);

        /// Changes what the style of an `img` resolves to between its phases.
        struct Changing {
            img: Img,
            focus: crate::FocusHandle,
            before_prepaint: Change,
            before_paint: Change,
        }

        impl Element for Changing {
            type RequestLayoutState = <Img as Element>::RequestLayoutState;
            type PrepaintState = <Img as Element>::PrepaintState;

            fn id(&self) -> Option<ElementId> {
                None
            }

            fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
                None
            }

            fn request_layout(
                &mut self,
                id: Option<&GlobalElementId>,
                inspector_id: Option<&InspectorElementId>,
                window: &mut Window,
                cx: &mut App,
            ) -> (LayoutId, Self::RequestLayoutState) {
                self.img.request_layout(id, inspector_id, window, cx)
            }

            fn prepaint(
                &mut self,
                id: Option<&GlobalElementId>,
                inspector_id: Option<&InspectorElementId>,
                bounds: Bounds<Pixels>,
                layout: &mut Self::RequestLayoutState,
                window: &mut Window,
                cx: &mut App,
            ) -> Self::PrepaintState {
                (self.before_prepaint)(&mut self.img, &self.focus, window, cx);
                self.img
                    .prepaint(id, inspector_id, bounds, layout, window, cx)
            }

            fn paint(
                &mut self,
                id: Option<&GlobalElementId>,
                inspector_id: Option<&InspectorElementId>,
                bounds: Bounds<Pixels>,
                layout: &mut Self::RequestLayoutState,
                hitbox: &mut Self::PrepaintState,
                window: &mut Window,
                cx: &mut App,
            ) {
                (self.before_paint)(&mut self.img, &self.focus, window, cx);
                self.img
                    .paint(id, inspector_id, bounds, layout, hitbox, window, cx)
            }
        }

        let keep: Change = |_, _, _, _| {};
        let restyle: Change = |img, _, _, _| {
            img.style().text.color = Some(crate::red());
            img.style().corner_radii.top_left = Some(px(6.).into());
        };
        let restyle_base: Change = |img, _, _, _| {
            img.interactivity().base_style.text.color = Some(crate::red());
            img.interactivity().base_style.corner_radii.top_left = Some(px(6.).into());
        };
        let focus: Change = |_, handle, window, cx| window.focus(handle, cx);
        let (black, red, blue) = (crate::black(), crate::red(), crate::blue());

        let cx = &mut cx.add_empty_window();
        let image = test_image_with_size(16, 16);
        for (before_prepaint, before_paint, prepainted, painted, radius) in [
            (keep, keep, black, black, px(2.)),
            (restyle, keep, red, red, px(6.)),
            (keep, restyle, black, red, px(6.)),
            (keep, restyle_base, black, red, px(6.)),
            (focus, keep, blue, blue, px(10.)),
            (keep, focus, black, blue, px(10.)),
            (restyle, focus, red, blue, px(10.)),
        ] {
            let colors = Rc::new(RefCell::new(Vec::new()));
            let element_colors = colors.clone();
            cx.update(|window, cx| window.blur(cx));
            cx.draw(point(px(0.), px(0.)), size(px(50.), px(50.)), |_, cx| {
                let focus = cx.focus_handle();
                let prepaint_colors = element_colors.clone();
                Changing {
                    img: img(test_image(0))
                        .size_full()
                        .track_focus(&focus)
                        .focus(|style| style.text_color(crate::blue()))
                        .with_fallback(move || {
                            let prepaint_colors = prepaint_colors.clone();
                            let paint_colors = element_colors.clone();
                            canvas(
                                move |_, window, _| {
                                    prepaint_colors.borrow_mut().push(window.text_style().color)
                                },
                                move |_, _, window, _| {
                                    paint_colors.borrow_mut().push(window.text_style().color)
                                },
                            )
                            .into_any_element()
                        }),
                    focus,
                    before_prepaint,
                    before_paint,
                }
            });
            assert_eq!(*colors.borrow(), [prepainted, painted]);

            cx.update(|window, cx| window.blur(cx));
            cx.draw(point(px(0.), px(0.)), size(px(50.), px(50.)), |_, cx| {
                let focus = cx.focus_handle();
                Changing {
                    img: img(image.clone())
                        .size(px(32.))
                        .rounded(px(2.))
                        .track_focus(&focus)
                        .focus(|style| style.rounded(px(10.))),
                    focus,
                    before_prepaint,
                    before_paint,
                }
            });
            cx.update(|window, _| {
                let sprite = window.rendered_frame.scene.polychrome_sprites[0];
                assert_eq!(
                    sprite.corner_radii.top_left,
                    radius.scale(window.scale_factor())
                );
            });
        }
    }
}
