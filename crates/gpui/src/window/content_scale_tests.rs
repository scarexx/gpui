use crate::{
    Bounds, Corners, Edges, ElementInputHandler, Empty, EntityInputHandler, ExternalDragPayload,
    ExternalPaths, FileDragPaths, FileDropEvent, FocusHandle, InputEvent, LongPressEvent,
    Modifiers, MouseButton, MouseDownEvent, MouseExitEvent, MouseMoveEvent, MousePressureEvent,
    MouseUpEvent, PinchEvent, Pixels, PlatformInput, Point, ScrollDelta, ScrollEvent, ScrollHandle,
    TestAppContext, TouchDragEvent, TouchEvent, TouchPhase, UTF16Selection, VisualTestContext,
    Window, WindowBounds, WindowControlArea, WindowInsets, WindowKind, WindowOptions, canvas, div,
    point,
    popup::{PopupAnchor, PopupConstraintAdjustment, PopupGravity, PopupOptions},
    prelude::*,
    px, size,
};
use futures::FutureExt as _;
use std::{cell::Cell, cell::RefCell, ops::Range, path::PathBuf, rc::Rc};

const SCALE: f32 = 1.25;

/// Opens a window of 800 by 600 pixels of the display that shows its content larger.
fn open_scaled<V: Render + 'static>(cx: &mut TestAppContext, view: V) -> VisualTestContext {
    let window = cx.open_window(size(px(800.), px(600.)), |window, cx| {
        window.set_content_scale(SCALE, cx);
        view
    });
    let cx = VisualTestContext::from_window(window.into(), cx);
    cx.run_until_parked();
    cx
}

fn scaled(x: f32, y: f32) -> Point<Pixels> {
    point(px(x), px(y)) * SCALE
}

#[gpui::test]
fn content_scale_keeps_the_window_and_changes_its_viewport(cx: &mut TestAppContext) {
    let window = cx.open_window(size(px(800.), px(600.)), |_, _| Empty);
    let mut cx = VisualTestContext::from_window(window.into(), cx);
    let measure = |cx: &mut VisualTestContext| {
        cx.run_until_parked();
        cx.update(|window, _| {
            let sizes = (window.bounds().size, window.viewport_size());
            (sizes.0, sizes.1, window.scale_factor())
        })
    };
    let area = |width, height| size(px(width), px(height));
    let cx = &mut cx;
    assert_eq!(cx.update(|window, _| window.content_scale()), 1.);
    assert_eq!(measure(cx), (area(800., 600.), area(800., 600.), 2.));

    let changes = Rc::new(Cell::new(0));
    let view = window.entity(&cx.cx).unwrap();
    cx.update(|window, cx| {
        let changes = changes.clone();
        view.update(cx, |_, cx| {
            cx.observe_window_bounds(window, move |_, _, _| changes.set(changes.get() + 1))
                .detach();
        });
    });
    cx.run_until_parked();
    cx.platform_window().place_pointer(point(px(100.), px(50.)));
    cx.update(|window, cx| window.set_content_scale(SCALE, cx));
    assert_eq!(measure(cx), (area(800., 600.), area(640., 480.), 2.5));
    assert_eq!(changes.get(), 1);
    let pointer = cx.update(|window, _| window.mouse_position());
    assert_eq!(pointer, point(px(80.), px(40.)));
    // The same scale again and scales that make no sense change nothing.
    for scale in [SCALE, 0., -1., f32::NAN, f32::INFINITY] {
        cx.update(|window, cx| window.set_content_scale(scale, cx));
    }
    assert_eq!(measure(cx), (area(800., 600.), area(640., 480.), 2.5));
    assert_eq!(changes.get(), 1);

    cx.platform_window().simulate_resize(area(400., 300.));
    assert_eq!(measure(cx), (area(400., 300.), area(320., 240.), 2.5));
    cx.platform_window().simulate_scale_factor_change(1.);
    assert_eq!(measure(cx), (area(400., 300.), area(320., 240.), 1.25));
    cx.update(|window, _| window.resize(area(640., 480.)));
    assert_eq!(measure(cx), (area(800., 600.), area(640., 480.), 1.25));
    cx.update(|window, cx| window.set_content_scale(1., cx));
    assert_eq!(measure(cx), (area(800., 600.), area(800., 600.), 1.));
}

#[gpui::test]
fn window_controls_are_found_in_the_pixels_of_scaled_content(cx: &mut TestAppContext) {
    struct TitleBar;

    impl Render for TitleBar {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .w(px(200.))
                .h(px(32.))
                .window_control_area(WindowControlArea::Drag)
                .child(
                    div()
                        .size(px(32.))
                        .window_control_area(WindowControlArea::Close),
                )
        }
    }

    let cx = open_scaled(cx, TitleBar);
    let platform_window = cx.platform_window();
    for (position, expected) in [
        (scaled(30., 30.), Some(WindowControlArea::Close)),
        (scaled(190., 30.), Some(WindowControlArea::Drag)),
        (scaled(210., 30.), None),
    ] {
        platform_window.place_pointer(position);
        assert_eq!(platform_window.simulate_window_control_hit_test(), expected);
    }
}

#[gpui::test]
fn events_arrive_in_the_pixels_of_scaled_content(cx: &mut TestAppContext) {
    let mut cx = open_scaled(cx, Empty);
    let (position, modifiers) = (scaled(80., 40.), Modifiers::default());
    let paths = ExternalPaths(Default::default());
    let elsewhere = MouseMoveEvent::default().to_platform_input();
    for event in [
        MouseMoveEvent {
            position,
            ..Default::default()
        }
        .to_platform_input(),
        MouseDownEvent {
            position,
            ..Default::default()
        }
        .to_platform_input(),
        MouseUpEvent {
            position,
            ..Default::default()
        }
        .to_platform_input(),
        FileDropEvent::Entered { position, paths }.to_platform_input(),
        FileDropEvent::Pending { position }.to_platform_input(),
        FileDropEvent::Submit { position }.to_platform_input(),
    ] {
        let platform_window = cx.platform_window();
        platform_window.simulate_input(elsewhere.clone());
        platform_window.simulate_input(event.clone());
        let arrived = cx.update(|window, _| window.mouse_position());
        assert_eq!(arrived, point(px(80.), px(40.)), "{event:?}");
    }

    // These don't move the pointer the window knows of.
    let start_position = scaled(16., 8.);
    for event in [
        MouseExitEvent {
            position,
            modifiers,
            ..Default::default()
        }
        .to_platform_input(),
        MousePressureEvent {
            position,
            ..Default::default()
        }
        .to_platform_input(),
        PinchEvent {
            position,
            ..Default::default()
        }
        .to_platform_input(),
        ScrollEvent {
            position,
            delta: ScrollDelta::Pixels(start_position),
            ..Default::default()
        }
        .to_platform_input(),
        LongPressEvent {
            phase: TouchPhase::Started,
            start_position,
            position,
        }
        .to_platform_input(),
        TouchDragEvent {
            phase: TouchPhase::Started,
            start_position,
            position,
        }
        .to_platform_input(),
        TouchEvent {
            position,
            predicted_position: Some(start_position),
            ..Default::default()
        }
        .to_platform_input(),
    ] {
        let mut unscaled = event;
        unscaled.unscale(SCALE);
        let (position, start) = match &unscaled {
            PlatformInput::MouseExited(event) => (event.position, None),
            PlatformInput::MousePressure(event) => (event.position, None),
            PlatformInput::Pinch(event) => (event.position, None),
            PlatformInput::Scroll(event) => match event.delta {
                ScrollDelta::Pixels(delta) => (event.position, Some(delta)),
                _ => unreachable!(),
            },
            PlatformInput::LongPress(event) => (event.position, Some(event.start_position)),
            PlatformInput::TouchDrag(event) => (event.position, Some(event.start_position)),
            PlatformInput::Touch(event) => (event.position, event.predicted_position),
            _ => unreachable!(),
        };
        assert_eq!(position, point(px(80.), px(40.)), "{unscaled:?}");
        let expected = point(px(16.), px(8.));
        assert_eq!(start.unwrap_or(expected), expected, "{unscaled:?}");
    }
}

#[gpui::test]
fn clicks_and_scrolls_reach_what_scaled_content_shows_there(cx: &mut TestAppContext) {
    struct Page(ScrollHandle, Rc<Cell<usize>>);

    impl Render for Page {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let clicks = self.1.clone();
            div()
                .relative()
                .size_full()
                .child(
                    div()
                        .id("button")
                        .absolute()
                        .left(px(100.))
                        .top(px(200.))
                        .size(px(20.))
                        .on_click(move |_, _, _| clicks.set(clicks.get() + 1)),
                )
                .child(
                    div()
                        .id("list")
                        .absolute()
                        .left(px(500.))
                        .top(px(0.))
                        .size(px(100.))
                        .overflow_y_scroll()
                        .track_scroll(&self.0)
                        .child(div().h(px(1000.))),
                )
        }
    }

    let (scroll, clicks) = (ScrollHandle::new(), Rc::new(Cell::new(0)));
    let mut cx = open_scaled(cx, Page(scroll.clone(), clicks.clone()));
    for (x, y, expected) in [
        (99., 210., 0),
        (101., 201., 1),
        (119., 219., 2),
        (121., 210., 2),
    ] {
        cx.simulate_click(scaled(x, y), Modifiers::default());
        assert_eq!(clicks.get(), expected, "at {x}, {y}");
    }
    // The content follows the finger, so it moves as far on the display as without a scale.
    cx.simulate_scroll(scaled(590., 90.), point(px(0.), px(-50.)));
    assert_eq!(scroll.offset().y, px(-40.));
}

#[gpui::test]
fn drags_enter_and_leave_scaled_content_at_the_edge_of_the_window(cx: &mut TestAppContext) {
    struct Files(PathBuf, Rc<RefCell<Vec<&'static str>>>);

    impl Render for Files {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let area = |name: &'static str| {
                let drops = self.1.clone();
                div()
                    .size(px(100.))
                    .on_drop(move |_: &ExternalPaths, _, _| drops.borrow_mut().push(name))
            };
            div()
                .size_full()
                .child(area("first"))
                .child(area("second"))
                .child(
                    div()
                        .id("file")
                        .size(px(100.))
                        .on_drag(self.0.clone(), |_, _, _, cx| cx.new(|_| Empty))
                        .external_drag_payload(|path: &PathBuf, _, _| {
                            let entry = (path.clone(), false);
                            Some(ExternalDragPayload::Files(FileDragPaths::new([entry])))
                        }),
                )
        }
    }

    let drops = Rc::new(RefCell::new(Vec::new()));
    let path = std::env::temp_dir().join("scaled-drag");
    let mut cx = open_scaled(cx, Files(path.clone(), drops.clone()));

    // Without the scale the first drop would hit the second area and the second one the file.
    for y in [95., 195.] {
        let position = scaled(50., y);
        let paths = ExternalPaths([path.clone()].into_iter().collect());
        cx.simulate_event(FileDropEvent::Entered { position, paths });
        cx.simulate_event(FileDropEvent::Pending { position });
        cx.simulate_event(FileDropEvent::Submit { position });
    }
    assert_eq!(*drops.borrow(), ["first", "second"]);

    let platform_window = cx.platform_window();
    platform_window.set_start_external_drag_result(true);
    let pressed = MouseButton::Left;
    cx.simulate_mouse_down(scaled(50., 250.), pressed, Modifiers::default());
    cx.simulate_mouse_move(scaled(60., 260.), pressed, Modifiers::default());
    assert!(cx.update(|_, cx| cx.has_active_drag()));
    // Still inside of the window, but right of the 640 pixels its content is laid out in.
    cx.simulate_mouse_move(point(px(790.), px(300.)), pressed, Modifiers::default());
    assert_eq!(platform_window.external_drag_files(), []);
    cx.simulate_mouse_move(point(px(801.), px(300.)), pressed, Modifiers::default());
    assert_eq!(platform_window.external_drag_files(), [(path, false)]);
}

struct Field {
    focus: FocusHandle,
    asked: Rc<Cell<Point<Pixels>>>,
}

impl Render for Field {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (view, focus) = (cx.entity(), self.focus.clone());
        let paint = move |bounds, _, window: &mut Window, cx: &mut crate::App| {
            window.handle_input(&focus, ElementInputHandler::new(bounds, view), cx);
        };
        div()
            .size_full()
            .track_focus(&self.focus)
            .child(canvas(|_, _, _| {}, paint).size_full())
    }
}

impl EntityInputHandler for Field {
    fn text_for_range(
        &mut self,
        _: Range<usize>,
        _: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<String> {
        None
    }

    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: 3..3,
            reversed: false,
        })
    }

    fn marked_text_range(&self, _: &mut Window, _: &mut Context<Self>) -> Option<Range<usize>> {
        None
    }

    fn unmark_text(&mut self, _: &mut Window, _: &mut Context<Self>) {}

    fn replace_text_in_range(
        &mut self,
        _: Option<Range<usize>>,
        _: &str,
        _: &mut Window,
        _: &mut Context<Self>,
    ) {
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        _: Option<Range<usize>>,
        _: &str,
        _: Option<Range<usize>>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) {
    }

    fn bounds_for_range(
        &mut self,
        range: Range<usize>,
        element: Bounds<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let origin = point(px(8. * range.start as f32), element.bottom() - px(16.));
        Some(Bounds::new(origin, size(px(4.), px(16.))))
    }

    fn character_index_for_point(
        &mut self,
        point: Point<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<usize> {
        self.asked.set(point);
        Some(5)
    }
}

#[gpui::test]
fn the_input_method_finds_the_caret_of_scaled_content(cx: &mut TestAppContext) {
    let asked = Rc::new(Cell::new(Point::default()));
    let window = cx.open_window(size(px(800.), px(600.)), |window, cx| {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        window.set_content_scale(SCALE, cx);
        let asked = asked.clone();
        Field { focus, asked }
    });
    let mut cx = VisualTestContext::from_window(window.into(), cx);
    cx.run_until_parked();

    let mut platform_window = cx.platform_window();
    let caret = |scale: f32| {
        let size = size(px(4. * scale), px(16. * scale));
        Bounds::new(point(px(24. * scale), px(600.) - size.height), size)
    };
    // The place is sent without a request of the app, and only after the new layout.
    for scale in [2., SCALE] {
        cx.update(|window, cx| window.set_content_scale(scale, cx));
        cx.run_frame();
        cx.run_frame();
        assert_eq!(platform_window.ime_position(), Some(caret(scale)));
    }

    let mut handler = crate::PlatformWindow::take_input_handler(&mut platform_window).unwrap();
    assert_eq!(handler.ime_candidate_bounds(), Some(caret(SCALE)));
    assert_eq!(handler.bounds_for_range(3..3), Some(caret(SCALE)));
    let whole = Bounds::new(Point::default(), size(px(800.), px(600.)));
    assert_eq!(handler.element_bounds(), Some(whole));
    assert!(handler.accepts_text_at(point(px(799.), px(599.))));
    assert!(!handler.accepts_text_at(point(px(801.), px(599.))));
    assert_eq!(handler.character_index_for_point(scaled(40., 48.)), Some(5));
    assert_eq!(asked.get(), point(px(40.), px(48.)));
}

#[gpui::test]
fn the_platform_gets_and_gives_places_in_its_own_pixels(cx: &mut TestAppContext) {
    let mut cx = open_scaled(cx, Empty);
    let platform_window = cx.platform_window();
    let shown = Bounds::new(point(px(16.), px(8.)), size(px(80.), px(40.)));
    let on_display = Bounds::new(point(px(20.), px(10.)), size(px(100.), px(50.)));

    platform_window.simulate_visual_viewport_change(on_display);
    platform_window.simulate_insets_change(WindowInsets {
        safe_area: Edges::all(px(10.)),
        ime: Edges::all(px(20.)),
        corner_radii: Corners::all(px(40.)),
    });
    cx.update(|window, _| {
        assert_eq!(window.visual_viewport_bounds(), shown);
        let insets = window.insets();
        assert_eq!(insets.safe_area, Edges::all(px(8.)));
        assert_eq!(insets.ime, Edges::all(px(16.)));
        assert_eq!(insets.corner_radii, Corners::all(px(32.)));
        // The keyboard covers 16 pixels at each edge of the content.
        let visible = Bounds::new(point(px(16.), px(16.)), size(px(80.), px(32.)));
        assert_eq!(window.fully_visible_bounds(), visible);

        window.show_window_menu(shown.origin);
        window.set_input_region(Some(&[shown]));
    });
    let menu = platform_window.window_menu_position();
    assert_eq!(menu, Some(on_display.origin));
    assert_eq!(platform_window.input_region(), Some(vec![on_display]));
    cx.update(|window, _| window.set_input_region(None));
    assert_eq!(platform_window.input_region(), None);

    // The inset is sent again with each scale, because the window knows it.
    cx.update(|window, _| window.set_client_inset(px(8.)));
    assert_eq!(platform_window.client_inset(), Some(px(10.)));
    cx.update(|window, cx| window.set_content_scale(2., cx));
    assert_eq!(platform_window.client_inset(), Some(px(16.)));
    assert_eq!(cx.update(|window, _| window.client_inset()), Some(px(8.)));
}

#[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
#[gpui::test]
fn wayland_gets_the_lengths_of_scaled_content_in_its_own_pixels(cx: &mut TestAppContext) {
    let mut cx = open_scaled(cx, Empty);
    let platform_window = cx.platform_window();
    cx.update(|window, _| window.set_client_corner_radii(Corners::all(px(8.))));
    let radii = platform_window.client_corner_radii();
    assert_eq!(radii, Some(Corners::all(px(10.))));
    // 0 and -1 have meanings of their own.
    for (zone, expected) in [(32., 40.), (0., 0.), (-1., -1.)] {
        cx.update(|window, _| window.set_exclusive_zone(px(zone)));
        assert_eq!(platform_window.exclusive_zone(), Some(px(expected)));
    }
}

#[gpui::test]
fn popups_stay_at_their_anchor_in_scaled_content(cx: &mut TestAppContext) {
    let mut cx = open_scaled(cx, Empty);
    let anchor = Bounds::new(point(px(16.), px(8.)), size(px(80.), px(40.)));
    let popup = cx.update(|window, cx| {
        let options = PopupOptions {
            parent: window.window_handle(),
            anchor_rect: anchor,
            anchor: PopupAnchor::BottomLeft,
            gravity: PopupGravity::BottomRight,
            constraint_adjustment: PopupConstraintAdjustment::default(),
            offset: point(px(0.), px(4.)),
            grab: false,
        };
        let bounds = Bounds::new(Point::default(), size(px(200.), px(100.)));
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            kind: WindowKind::AnchoredPopup(options),
            ..Default::default()
        };
        cx.open_window(options, |_, cx| cx.new(|_| Empty))
    });
    cx.run_until_parked();
    let popup = popup.now_or_never().unwrap().unwrap();
    let platform_window = cx.platform().expect_window(popup.into());
    let requested = platform_window.requested_popup().unwrap();
    let on_display = Bounds::new(point(px(20.), px(10.)), size(px(100.), px(50.)));
    assert_eq!(requested.anchor_rect, on_display);
    assert_eq!(requested.offset, point(px(0.), px(5.)));
}

#[gpui::test]
fn set_min_size_uses_display_pixels_and_grows_only_windowed_resizable_windows(
    cx: &mut TestAppContext,
) {
    let mut scaled = open_scaled(cx, Empty);
    let platform_window = scaled.platform_window();
    let initial_min = size(px(900.), px(500.));
    scaled.update(|window, _| window.set_min_size(Some(initial_min)));
    scaled.run_until_parked();
    assert_eq!(platform_window.min_size(), Some(initial_min));
    scaled.update(|window, _| {
        assert_eq!(window.bounds().size, size(px(900.), px(600.)));
        assert_eq!(window.viewport_size(), size(px(720.), px(480.)));
    });

    let smaller_min = size(px(400.), px(300.));
    scaled.update(|window, _| window.set_min_size(Some(smaller_min)));
    scaled.run_until_parked();
    assert_eq!(platform_window.min_size(), Some(smaller_min));
    assert_eq!(
        scaled.update(|window, _| window.bounds().size),
        size(px(900.), px(600.))
    );

    scaled.update(|window, _| window.set_min_size(None));
    scaled.run_until_parked();
    assert_eq!(platform_window.min_size(), None);
    assert_eq!(
        scaled.update(|window, _| window.bounds().size),
        size(px(900.), px(600.))
    );
    drop(scaled);

    let small = Bounds::new(Point::default(), size(px(300.), px(200.)));
    let larger = size(px(500.), px(400.));
    for (window_bounds, is_resizable) in [
        (WindowBounds::Windowed(small), false),
        (WindowBounds::Maximized(small), true),
        (WindowBounds::Fullscreen(small), true),
    ] {
        let window = cx.update(|cx| {
            cx.open_window(
                WindowOptions {
                    window_bounds: Some(window_bounds),
                    is_resizable,
                    ..Default::default()
                },
                |_, cx| cx.new(|_| Empty),
            )
        });
        cx.run_until_parked();
        let window = window.now_or_never().unwrap().unwrap();
        window
            .update(cx, |_, window, _| window.set_min_size(Some(larger)))
            .unwrap();
        cx.run_until_parked();
        let platform_window = cx.platform().expect_window(window.into());
        assert_eq!(platform_window.min_size(), Some(larger));
        assert_eq!(
            window
                .update(cx, |_, window, _| window.bounds().size)
                .unwrap(),
            small.size
        );
    }
}
