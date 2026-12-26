use gpui::{Empty, InputHandler, UTF16Selection, WindowHandle, WindowId};
use gpui_renderer_wgpu::{GpuContext, WgpuContext, WgpuRenderer};

use super::*;
use crate::linux::wayland::client::test_client::{RegistryEvent, TestClient};

impl WaylandWindow {
    /// A window that is never drawn, because a test has no GPU.
    pub(in crate::linux::wayland) fn without_renderer(
        id: u64,
        globals: Globals,
        client: WaylandClientStatePtr,
        kind: WindowKind,
        parent: Option<WaylandWindowStatePtr>,
        popup_grab: Option<(u32, wl_seat::WlSeat)>,
    ) -> Self {
        let bounds = Bounds::new(Point::default(), size(px(800.), px(600.)));
        let params = WindowParams {
            window_bounds: WindowBounds::Windowed(bounds),
            titlebar: None,
            kind,
            is_movable: true,
            app_owns_titlebar_drag: false,
            is_resizable: true,
            is_minimizable: true,
            focus: true,
            show: true,
            icon: None,
            display_id: None,
            app_id: None,
            window_min_size: None,
        };
        let surface = globals.compositor.create_surface(&globals.qh, ());
        let surface_state = WaylandSurfaceState::new(
            &surface,
            &globals,
            &params,
            parent.clone(),
            popup_grab,
            None,
        )
        .unwrap();
        let frame_ping = globals.frame_ping.clone();
        let state = WaylandWindowState {
            surface_state,
            parent,
            children: FxHashMap::default(),
            surface,
            title: String::new(),
            app_id: None,
            appearance: WindowAppearance::Light,
            kde_blur: None,
            background_effects: None,
            viewport: None,
            crop: None,
            fractional_scale: None,
            outputs: FxHashMap::default(),
            display: None,
            globals,
            common: WindowState::new(None, WindowVisibility::Visible),
            is_bgr: false,
            has_horizontal_subpixels: true,
            is_movable: true,
            is_resizable: true,
            is_minimizable: true,
            content_hint:
                wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3::ContentHint::None,
            bounds,
            pending_client_resize: None,
            unanswered_resizes: Vec::new(),
            scale: 1.0,
            buffer_scale: None,
            ime_focus: None,
            decorations: WindowDecorations::Client,
            fullscreen: false,
            maximized: false,
            tiling: Tiling::default(),
            window_bounds: bounds,
            was_untiled: false,
            client,
            handle: WindowHandle::<Empty>::new(WindowId::from(id)).into(),
            presentation: PresentationState::Unpresented,
            pending_frame_callback: None,
            in_progress_configure: None,
            deferred_configure: None,
            resize_throttle: false,
            resize_pause: None,
            in_progress_window_controls: None,
            window_controls: WindowControls::default(),
            client_inset: None,
            client_corner_radii: Corners::default(),
        };
        Self(WaylandWindowStatePtr {
            state: Rc::new(RefCell::new(state)),
            events: Rc::default(),
            frame_loop: Rc::new(Cell::new(FrameLoop::Unconfigured)),
            frame_ping,
        })
    }
}

#[test]
fn request_frame_callback_can_register_window_callbacks() {
    let client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let frames = Rc::new(Cell::new(0));
    let replacement_frames = Rc::new(Cell::new(0));

    window.on_request_frame(Box::new({
        let window = Rc::downgrade(&window);
        let frames = frames.clone();
        let replacement_frames = replacement_frames.clone();
        move |_| {
            let count = frames.get() + 1;
            frames.set(count);
            let window = window.upgrade().expect("window is alive");
            window.on_should_close(Box::new(|| false));
            if count == 2 {
                let replacement_frames = replacement_frames.clone();
                window.on_request_frame(Box::new(move |_| {
                    replacement_frames.set(replacement_frames.get() + 1);
                }));
            }
        }
    }));

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(frames.get(), 1);
    assert!(!window.0.handle_toplevel_event(xdg_toplevel::Event::Close));

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(frames.get(), 2);

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(frames.get(), 2);
    assert_eq!(replacement_frames.get(), 1);
}

#[test]
fn a_closed_window_leaves_the_accessibility_tree_while_one_opened_from_it_is_open() {
    let client = TestClient::connect();
    let first = client.open_window();
    first.a11y_init(gpui::A11yCallbacks {
        activation: Box::new(|| None),
        action: Box::new(|_| {}),
        deactivation: Box::new(|| {}),
    });
    let second = client.open_window_of_kind(WindowKind::Normal, Some(&first));
    let is_accessible = |window: &WaylandWindowStatePtr| {
        let state = window.state.borrow();
        state.common.a11y.is_initialized()
    };
    assert!(is_accessible(&first.0));

    drop(first);

    let first = second.borrow().parent.clone().expect("the closed window");
    assert!(!is_accessible(&first));
}

#[test]
fn a11y_init_syncs_existing_focus_and_updates_focus_before_callbacks() {
    let client = TestClient::connect();
    let window = client.open_window();
    window.0.set_focused(true);

    window.a11y_init(gpui::A11yCallbacks {
        activation: Box::new(|| None),
        action: Box::new(|_| {}),
        deactivation: Box::new(|| {}),
    });
    assert_eq!(window.borrow().common.a11y.last_focus, Some(true));

    let observed_in_callback = Rc::new(RefCell::new(Vec::new()));
    let state_ptr = window.0.clone();
    window.on_active_status_change(Box::new({
        let observed = observed_in_callback.clone();
        move |active| {
            let a11y_focus = state_ptr.state.borrow().common.a11y.last_focus;
            observed.borrow_mut().push((active, a11y_focus));
            if !active {
                state_ptr.set_focused(true);
            }
        }
    }));

    window.0.set_focused(false);
    assert_eq!(*observed_in_callback.borrow(), vec![(false, Some(false))]);
    assert!(window.borrow().common.active);
    assert_eq!(window.borrow().common.a11y.last_focus, Some(true));
}

#[test]
fn a11y_update_window_bounds_reports_scaled_wayland_size_with_zero_origin() {
    let client = TestClient::connect();
    let window = client.open_window();
    // Simulate a caller-supplied origin that Wayland compositors do not expose.
    window.borrow_mut().bounds.origin = point(px(120.), px(80.));
    window.a11y_init(gpui::A11yCallbacks {
        activation: Box::new(|| None),
        action: Box::new(|_| {}),
        deactivation: Box::new(|| {}),
    });

    for (scale, expected) in [
        (1.0_f32, accesskit::Rect::new(0.0, 0.0, 800.0, 600.0)),
        (1.5_f32, accesskit::Rect::new(0.0, 0.0, 1200.0, 900.0)),
        (2.0_f32, accesskit::Rect::new(0.0, 0.0, 1600.0, 1200.0)),
    ] {
        window
            .0
            .set_size_and_scale(Some(size(px(800.), px(600.))), Some(scale));
        window.a11y_update_window_bounds();
        assert_eq!(window.borrow().common.a11y.last_bounds, Some(expected));
    }
}

#[test]
fn window_controls_appearance_callback_can_register_window_callbacks() {
    let client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let calls = Rc::new(Cell::new(0));
    let replacement_calls = Rc::new(Cell::new(0));

    window.on_appearance_changed(Box::new({
        let window = Rc::downgrade(&window);
        let calls = calls.clone();
        let replacement_calls = replacement_calls.clone();
        move || {
            let count = calls.get() + 1;
            calls.set(count);
            let window = window.upgrade().expect("window is alive");
            window.on_should_close(Box::new(|| false));
            if count == 2 {
                let replacement_calls = replacement_calls.clone();
                window.on_appearance_changed(Box::new(move || {
                    replacement_calls.set(replacement_calls.get() + 1);
                }));
            }
        }
    }));

    let maximize = (xdg_toplevel::WmCapabilities::Maximize as u32)
        .to_ne_bytes()
        .to_vec();
    for serial in 1..=3 {
        window
            .0
            .handle_toplevel_event(xdg_toplevel::Event::WmCapabilities {
                capabilities: maximize.clone(),
            });
        window
            .0
            .handle_xdg_surface_event(xdg_surface::Event::Configure { serial });
    }

    assert!(window.window_controls().maximize);
    assert_eq!(calls.get(), 2);
    assert_eq!(replacement_calls.get(), 1);
    assert!(!window.0.handle_toplevel_event(xdg_toplevel::Event::Close));
}

#[test]
fn should_close_callback_can_reregister_itself() {
    let client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let first_calls = Rc::new(Cell::new(0));
    let second_calls = Rc::new(Cell::new(0));
    let closed = Rc::new(Cell::new(false));

    window.on_close(Box::new({
        let closed = closed.clone();
        move || closed.set(true)
    }));
    window.on_should_close(Box::new({
        let window = Rc::downgrade(&window);
        let first_calls = first_calls.clone();
        let second_calls = second_calls.clone();
        move || {
            let count = first_calls.get() + 1;
            first_calls.set(count);
            if count == 2 {
                let window = window.upgrade().expect("window is alive");
                let second_calls = second_calls.clone();
                window.on_should_close(Box::new(move || {
                    second_calls.set(second_calls.get() + 1);
                    true
                }));
            }
            false
        }
    }));

    assert!(!window.0.handle_toplevel_event(xdg_toplevel::Event::Close));
    assert_eq!(first_calls.get(), 1);
    assert!(!closed.get());

    assert!(!window.0.handle_toplevel_event(xdg_toplevel::Event::Close));
    assert_eq!(first_calls.get(), 2);
    assert!(!closed.get());

    assert!(window.0.handle_toplevel_event(xdg_toplevel::Event::Close));
    assert_eq!(first_calls.get(), 2);
    assert_eq!(second_calls.get(), 1);
    assert!(closed.get());
}

#[test]
fn close_callback_can_register_window_callbacks() {
    let client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let close_calls = Rc::new(Cell::new(0));

    window.on_close(Box::new({
        let window = Rc::downgrade(&window);
        let close_calls = close_calls.clone();
        move || {
            close_calls.set(close_calls.get() + 1);
            window
                .upgrade()
                .expect("window is alive")
                .on_should_close(Box::new(|| false));
        }
    }));

    window.0.close();
    window.0.close();

    assert_eq!(close_calls.get(), 1);
    assert!(!window.0.handle_toplevel_event(xdg_toplevel::Event::Close));
}

#[test]
fn a_zero_dimension_of_a_configure_leaves_only_that_one_to_the_window() {
    let client = TestClient::connect();
    let window = client.open_window();
    window.set_client_inset(px(10.));
    let configure = |serial, width, height, states: &[xdg_toplevel::State]| {
        window
            .0
            .handle_toplevel_event(xdg_toplevel::Event::Configure {
                width,
                height,
                states: states
                    .iter()
                    .flat_map(|state| (*state as u32).to_ne_bytes())
                    .collect(),
            });
        window
            .0
            .handle_xdg_surface_event(xdg_surface::Event::Configure { serial });
        window.bounds().size
    };

    // A tiling compositor gives a new window its height and asks for a width.
    assert_eq!(configure(1, 0, 1000, &[]), size(px(800.), px(1020.)));
    assert_eq!(configure(2, 500, 0, &[]), size(px(520.), px(1020.)));

    let maximized = [xdg_toplevel::State::Maximized];
    assert_eq!(
        configure(3, 1920, 1080, &maximized),
        size(px(1920.), px(1080.))
    );
    assert_eq!(configure(4, 0, 700, &[]), size(px(520.), px(720.)));
    assert_eq!(configure(5, 0, 0, &[]), size(px(520.), px(720.)));
}

#[test]
fn a_window_opens_no_larger_than_the_space_for_it() {
    let client = TestClient::connect();
    let bounds = |window: &WaylandWindow, width, height| {
        window
            .0
            .handle_toplevel_event(xdg_toplevel::Event::ConfigureBounds { width, height });
    };

    let window = client.open_window();
    window.set_client_inset(px(10.));
    bounds(&window, 1000, 500);
    send_toplevel_configure(&window, 0, 0, &[], 1);
    assert_eq!(window.bounds().size, size(px(800.), px(520.)));
    assert_eq!(
        window.window_bounds().get_bounds().size,
        size(px(800.), px(520.))
    );

    // The user can make the window larger than one monitor.
    send_toplevel_configure(&window, 1500, 700, &[], 2);
    send_toplevel_configure(&window, 0, 0, &[], 3);
    assert_eq!(window.bounds().size, size(px(1520.), px(720.)));

    // The compositor does not know the space, or it chose the size.
    let window = client.open_window();
    bounds(&window, 0, 0);
    send_toplevel_configure(&window, 0, 0, &[], 4);
    assert_eq!(window.bounds().size, size(px(800.), px(600.)));
    let window = client.open_window();
    bounds(&window, 1000, 500);
    send_toplevel_configure(&window, 700, 550, &[], 5);
    assert_eq!(window.bounds().size, size(px(700.), px(550.)));
}

#[test]
fn a_window_that_opens_hidden_is_no_larger_than_the_space_for_it() {
    let client = TestClient::connect();
    let window = client.open_window();
    window.0.frame_loop.set(FrameLoop::UnconfiguredHidden);
    window
        .0
        .handle_toplevel_event(xdg_toplevel::Event::ConfigureBounds {
            width: 1000,
            height: 500,
        });
    window.0.prepare_configure();
    send_toplevel_configure(&window, 0, 0, &[], 1);
    assert_eq!(window.bounds().size, size(px(800.), px(500.)));

    window.0.show();
    assert_eq!(window.bounds().size, size(px(800.), px(500.)));
}

#[test]
fn a_window_opens_no_smaller_than_its_minimum() {
    let client = TestClient::connect();
    let open = |min_size| {
        let window = client.open_window();
        window.set_client_inset(px(10.));
        match &mut window.0.state.borrow_mut().surface_state {
            WaylandSurfaceState::Xdg(xdg) => xdg.min_size = min_size,
            _ => unreachable!("a normal window has a toplevel"),
        }
        window
    };

    // Compositors leave the first size to the window, also when it is below the minimum.
    let window = open(size(px(1000.), px(300.)));
    send_toplevel_configure(&window, 0, 0, &[], 1);
    assert_eq!(window.bounds().size, size(px(1000.), px(600.)));
    assert_eq!(
        window.window_bounds().get_bounds().size,
        size(px(1000.), px(600.))
    );

    // The minimum also counts where the space is smaller.
    let window = open(size(px(300.), px(700.)));
    window
        .0
        .handle_toplevel_event(xdg_toplevel::Event::ConfigureBounds {
            width: 600,
            height: 500,
        });
    send_toplevel_configure(&window, 0, 0, &[], 2);
    assert_eq!(window.bounds().size, size(px(620.), px(700.)));

    // A window that has exactly its minimum size keeps it.
    let window = open(size(px(800.), px(600.)));
    send_toplevel_configure(&window, 0, 0, &[], 3);
    assert_eq!(window.bounds().size, size(px(800.), px(600.)));
}

#[test]
fn restoring_a_maximized_window_respects_a_new_minimum() {
    let client = TestClient::connect();
    let mut window = client.open_window();
    send_toplevel_configure(&window, 360, 240, &[], 1);
    assert_eq!(window.bounds().size, size(px(360.), px(240.)));

    let maximized = [xdg_toplevel::State::Maximized];
    send_toplevel_configure(&window, 1920, 1080, &maximized, 2);
    window.set_min_size(Some(size(px(480.), px(320.))));
    window.set_min_size(None);
    send_toplevel_configure(&window, 0, 0, &[], 3);
    assert_eq!(window.bounds().size, size(px(360.), px(240.)));

    send_toplevel_configure(&window, 1920, 1080, &maximized, 4);
    window.set_min_size(Some(size(px(480.), px(320.))));
    send_toplevel_configure(&window, 0, 0, &[], 5);
    assert_eq!(window.bounds().size, size(px(480.), px(320.)));
}

fn send_toplevel_configure(
    window: &WaylandWindow,
    width: i32,
    height: i32,
    states: &[xdg_toplevel::State],
    serial: u32,
) {
    let state_bytes: Vec<u8> = states
        .iter()
        .flat_map(|state| (*state as u32).to_ne_bytes())
        .collect();
    window
        .0
        .handle_toplevel_event(xdg_toplevel::Event::Configure {
            width,
            height,
            states: state_bytes,
        });
    window
        .0
        .handle_xdg_surface_event(xdg_surface::Event::Configure { serial });
}

fn ack_serials(client: &TestClient, xdg_surface: u32) -> Vec<u32> {
    client
        .requests(xdg_surface, xdg_surface::REQ_ACK_CONFIGURE_OPCODE)
        .into_iter()
        .map(|arguments| arguments[0])
        .collect()
}

fn last_ack(client: &TestClient, xdg_surface: u32) -> Option<u32> {
    client
        .last_request(xdg_surface, xdg_surface::REQ_ACK_CONFIGURE_OPCODE)
        .map(|arguments| arguments[0])
}

fn last_geometry(client: &TestClient, xdg_surface: u32) -> Option<Vec<u32>> {
    client.last_request(xdg_surface, xdg_surface::REQ_SET_WINDOW_GEOMETRY_OPCODE)
}

#[test]
fn a_configure_that_changes_nothing_draws_no_frame() {
    let client = TestClient::connect();
    let window = client.open_window();
    let xdg_surface = window
        .0
        .xdg_surface()
        .expect("an xdg_surface")
        .id()
        .protocol_id();
    let surface = window.0.surface().id().protocol_id();
    let commits = || {
        client
            .requests(surface, wl_surface::REQ_COMMIT_OPCODE)
            .len()
    };
    // There is no renderer here, so this stands for the frame that it would present.
    let present = || {
        let mut state = window.0.state.borrow_mut();
        state.presentation = PresentationState::Presented;
        state.common.redraw_requested = false;
    };
    let redraws = || window.0.state.borrow().common.redraw_requested;
    send_toplevel_configure(&window, 800, 600, &[], 1);
    present();

    let before = commits();
    let activated = [xdg_toplevel::State::Activated];
    send_toplevel_configure(&window, 800, 600, &activated, 2);
    assert!(!redraws());
    assert_eq!(last_ack(&client, xdg_surface), Some(2));
    assert_eq!(commits(), before + 1);
    send_toplevel_configure(&window, 0, 0, &[], 3);
    assert!(!redraws());
    assert_eq!(last_ack(&client, xdg_surface), Some(3));

    // Another size, another mode, another tiled edge, and a resize that the user drags.
    let changes: [(i32, &[xdg_toplevel::State]); 5] = [
        (900, &[]),
        (900, &[xdg_toplevel::State::Maximized]),
        (900, &[]),
        (900, &[xdg_toplevel::State::TiledLeft]),
        (900, &[xdg_toplevel::State::Resizing]),
    ];
    for (serial, (width, states)) in (4..).zip(changes) {
        present();
        send_toplevel_configure(&window, width, 600, states, serial);
        assert!(redraws(), "configure {serial}");
    }
}

#[test]
fn a_tiled_window_keeps_the_size_to_restore() {
    use xdg_toplevel::State::{
        Fullscreen, Maximized, TiledBottom, TiledLeft, TiledRight, TiledTop,
    };

    let client = TestClient::connect();
    let restored = |window: &WaylandWindow| window.window_bounds().get_bounds().size;
    let window = client.open_window();
    send_toplevel_configure(&window, 800, 600, &[], 1);
    let half = [TiledTop, TiledLeft, TiledBottom];
    for (serial, state) in [(2, Maximized), (4, Fullscreen)] {
        send_toplevel_configure(&window, 960, 1080, &half, serial);
        assert_eq!(restored(&window), size(px(960.), px(1080.)));
        send_toplevel_configure(&window, 1920, 1080, &[state], serial + 1);
        assert_eq!(restored(&window), size(px(800.), px(600.)), "{state:?}");
    }

    // A tiling compositor never gives the window a size of its own.
    let window = client.open_window();
    let tiled = [TiledTop, TiledLeft, TiledRight, TiledBottom];
    send_toplevel_configure(&window, 960, 1080, &tiled, 1);
    send_toplevel_configure(&window, 1920, 1080, &[Fullscreen], 2);
    assert_eq!(restored(&window), size(px(960.), px(1080.)));
}

#[test]
fn throttled_resize_configure_applies_and_acks_on_next_frame() {
    let client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let xdg_surface = window
        .0
        .xdg_surface()
        .expect("an xdg_surface")
        .id()
        .protocol_id();
    let observed_frames = Rc::new(RefCell::new(Vec::new()));

    window.on_request_frame(Box::new({
        let window = Rc::downgrade(&window);
        let observed_frames = observed_frames.clone();
        move |options| {
            let window = window.upgrade().expect("window is alive");
            observed_frames
                .borrow_mut()
                .push((window.content_size(), options.force_render));
        }
    }));

    send_toplevel_configure(&window, 800, 600, &[], 1);
    assert_eq!(window.content_size(), size(px(800.), px(600.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(1));
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 800, 600])
    );

    send_toplevel_configure(&window, 900, 700, &[xdg_toplevel::State::Resizing], 2);
    assert_eq!(window.content_size(), size(px(900.), px(700.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(2));
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 900, 700])
    );

    send_toplevel_configure(&window, 1000, 800, &[xdg_toplevel::State::Resizing], 3);
    assert_eq!(window.content_size(), size(px(900.), px(700.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(2));
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 900, 700])
    );

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(window.content_size(), size(px(1000.), px(800.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(3));
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 1000, 800])
    );
    assert_eq!(
        observed_frames.borrow().last().copied(),
        Some((size(px(1000.), px(800.)), true))
    );

    send_toplevel_configure(&window, 1050, 820, &[xdg_toplevel::State::Resizing], 4);
    send_toplevel_configure(&window, 1100, 840, &[xdg_toplevel::State::Resizing], 5);
    assert_eq!(window.content_size(), size(px(1000.), px(800.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(3));

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(window.content_size(), size(px(1100.), px(840.)));
    assert_eq!(ack_serials(&client, xdg_surface), vec![1, 2, 3, 5]);
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 1100, 840])
    );
}

#[test]
fn non_throttled_configure_cancels_deferred_resize_configure() {
    let client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let xdg_surface = window
        .0
        .xdg_surface()
        .expect("an xdg_surface")
        .id()
        .protocol_id();

    send_toplevel_configure(&window, 800, 600, &[], 1);
    send_toplevel_configure(&window, 900, 700, &[xdg_toplevel::State::Resizing], 2);
    send_toplevel_configure(&window, 1000, 800, &[xdg_toplevel::State::Resizing], 3);
    assert_eq!(window.content_size(), size(px(900.), px(700.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(2));

    send_toplevel_configure(&window, 950, 750, &[xdg_toplevel::State::Activated], 4);
    assert_eq!(window.content_size(), size(px(950.), px(750.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(4));
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 950, 750])
    );

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(window.content_size(), size(px(950.), px(750.)));
    assert_eq!(ack_serials(&client, xdg_surface), vec![1, 2, 4]);
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 950, 750])
    );
}

#[test]
fn throttled_resize_configure_defers_state_mutations_until_frame() {
    let client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let xdg_surface = window
        .0
        .xdg_surface()
        .expect("an xdg_surface")
        .id()
        .protocol_id();

    send_toplevel_configure(&window, 800, 600, &[], 1);
    send_toplevel_configure(&window, 900, 700, &[xdg_toplevel::State::Resizing], 2);

    send_toplevel_configure(
        &window,
        950,
        750,
        &[
            xdg_toplevel::State::Resizing,
            xdg_toplevel::State::TiledLeft,
        ],
        3,
    );
    assert!(!window.is_maximized());
    assert_eq!(
        window.window_decorations(),
        Decorations::Client {
            tiling: Tiling::default(),
        }
    );
    assert_eq!(window.content_size(), size(px(900.), px(700.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(2));

    send_toplevel_configure(
        &window,
        1000,
        800,
        &[
            xdg_toplevel::State::Resizing,
            xdg_toplevel::State::Maximized,
        ],
        4,
    );
    assert!(!window.is_maximized());
    assert_eq!(
        window.window_decorations(),
        Decorations::Client {
            tiling: Tiling::default(),
        }
    );
    assert_eq!(window.content_size(), size(px(900.), px(700.)));
    assert_eq!(last_ack(&client, xdg_surface), Some(2));

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert!(window.is_maximized());
    assert_eq!(
        window.window_decorations(),
        Decorations::Client {
            tiling: Tiling::tiled(),
        }
    );
    assert_eq!(window.content_size(), size(px(1000.), px(800.)));
    assert_eq!(ack_serials(&client, xdg_surface), vec![1, 2, 4]);
    assert_eq!(
        last_geometry(&client, xdg_surface),
        Some(vec![0, 0, 1000, 800])
    );
}

#[test]
fn the_compositor_paces_frames_that_draw_nothing() {
    let mut client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let surface = window.0.surface().id().protocol_id();
    window.0.state.borrow_mut().presentation = PresentationState::Presented;
    let frames = Rc::new(Cell::new(0));
    window.on_request_frame(Box::new({
        let window = Rc::downgrade(&window);
        let frames = frames.clone();
        move |_| {
            frames.set(frames.get() + 1);
            // As for an `on_next_frame` callback that waits for a later frame.
            window.upgrade().expect("window is alive").schedule_frame();
        }
    }));

    window.0.frame(None, FrameRequestSource::NativeCallback);
    for frame in 1..=3 {
        assert_eq!(frames.get(), frame);
        assert_eq!(window.0.frame_loop.get(), FrameLoop::AwaitingCallback);
        let requested = client.requests(surface, wl_surface::REQ_FRAME_OPCODE);
        assert_eq!(requested.len(), frame);
        let commits = client.requests(surface, wl_surface::REQ_COMMIT_OPCODE);
        assert_eq!(commits.len(), frame);
        client.emit(requested[frame - 1][0], wl_callback::EVT_DONE_OPCODE, &[0]);
    }
    assert_eq!(frames.get(), 4);
}

// Such a frame isn't committed, so the compositor doesn't answer its request for a callback.
#[test]
fn a_window_draws_again_after_a_frame_that_lost_the_gpu() {
    let mut client = TestClient::connect();
    let window = Rc::new(client.open_window());
    window.0.state.borrow_mut().presentation = PresentationState::Presented;
    let frames = Rc::new(Cell::new(0));
    window.on_request_frame(Box::new({
        let window = Rc::downgrade(&window);
        let frames = frames.clone();
        move |_| {
            frames.set(frames.get() + 1);
            let window = window.upgrade().expect("window is alive");
            window.0.frame_loop.set(FrameLoop::AwaitingCallback);
            let (gpu, _) = WgpuContext::new_headless().unwrap();
            gpu.errors().simulate_device_loss();
            let context = GpuContext::default();
            context.replace(Some(gpu));
            let config = WgpuSurfaceConfig {
                size: size(DevicePixels(800), DevicePixels(600)),
                transparent: false,
                preferred_present_mode: None,
            };
            let handle = RawWindow {
                window: std::ptr::null_mut(),
                display: std::ptr::null_mut(),
            };
            let renderer = WgpuRenderer::new(context, &handle, config, None).unwrap();
            window.borrow_mut().common.renderer = Some(Renderer::Wgpu(renderer));
        }
    }));

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(frames.get(), 1);
    assert_eq!(window.0.frame_loop.get(), FrameLoop::Parked);
    let started = Instant::now();
    while frames.get() == 1 && started.elapsed() < Duration::from_secs(10) {
        client.wait_for_event();
    }
    assert_eq!(frames.get(), 2);
}

/// Opens a window whose compositor supports viewports and fractional scales, and returns the
/// number of its viewport.
fn open_cropped_window(client: &TestClient) -> (Rc<WaylandWindow>, u32) {
    let window = Rc::new(client.open_window());
    let viewport = {
        let mut state = window.borrow_mut();
        let state = &mut *state;
        let queue = &state.globals.qh;
        let viewporter = state.globals.viewporter.as_ref().expect("a viewporter");
        let viewport = viewporter.get_viewport(&state.surface, queue, ());
        let scales = state.globals.fractional_scale_manager();
        let scales = scales.expect("a fractional scale manager");
        state.fractional_scale =
            Some(scales.get_fractional_scale(&state.surface, queue, state.surface.id()));
        let number = viewport.id().protocol_id();
        state.viewport = Some(viewport);
        number
    };
    send_toplevel_configure(&window, 800, 600, &[], 1);
    (window, viewport)
}

const CROPPING: &[RegistryEvent] = &[
    RegistryEvent::Global(6, "wp_viewporter", 1),
    RegistryEvent::Global(7, "wp_fractional_scale_manager_v1", 1),
];

#[test]
fn a_resize_ends_with_its_state_or_after_a_pause() {
    let mut client = TestClient::connect_with_foreground_executor(CROPPING);
    let (window, _) = open_cropped_window(&client);
    let is_resizing = || window.borrow().resize_pause.is_some();
    let resize = |width, states: &[xdg_toplevel::State], serial| {
        window.borrow_mut().resize_throttle = false;
        window.borrow_mut().common.redraw_requested = false;
        send_toplevel_configure(&window, width, 600, states, serial);
    };
    let resizing = xdg_toplevel::State::Resizing;
    assert!(!is_resizing());

    for (serial, end) in [
        (2, &[][..]),
        (4, &[xdg_toplevel::State::Maximized]),
        (6, &[xdg_toplevel::State::Fullscreen]),
        (8, &[xdg_toplevel::State::TiledLeft]),
    ] {
        resize(900, &[resizing], serial);
        assert!(is_resizing());
        // The size stays the same, so only the end of the resize asks for a frame.
        resize(900, end, serial + 1);
        assert!(!is_resizing());
        assert!(window.0.redraws());
    }

    resize(950, &[resizing], 10);
    window.borrow_mut().common.redraw_requested = false;
    let deadline = Instant::now() + 20 * RESIZE_PAUSE;
    while is_resizing() {
        assert!(Instant::now() < deadline, "the resize never ended");
        client.dispatch();
        std::thread::yield_now();
    }
    assert!(window.0.redraws());
}

#[test]
fn a_window_closed_during_a_resize_is_freed() {
    let mut client = TestClient::connect_with_foreground_executor(CROPPING);
    let (window, _) = open_cropped_window(&client);
    send_toplevel_configure(&window, 900, 600, &[xdg_toplevel::State::Resizing], 2);
    let state = Rc::downgrade(&window.0.state);
    assert!(window.borrow().resize_pause.is_some());
    drop(window);
    client.dispatch();
    assert!(state.upgrade().is_none());
}

#[test]
fn windows_without_viewports_keep_exact_buffers() {
    let client = TestClient::connect_with_foreground_executor(&[]);
    let window = client.open_window();
    send_toplevel_configure(&window, 900, 600, &[xdg_toplevel::State::Resizing], 1);
    assert!(window.borrow().resize_pause.is_none());
}

#[test]
fn a_viewport_shows_the_drawn_part_of_a_buffer() {
    let client = TestClient::connect_with_foreground_executor(CROPPING);
    let (window, number) = open_cropped_window(&client);
    let viewport = window.borrow().viewport.clone();
    let part = |width, height| Some(size(DevicePixels(width), DevicePixels(height)));
    let mut current = None;
    for crop in [None, part(640, 480), part(640, 480), part(320, 200), None] {
        set_crop(viewport.as_ref(), &mut current, crop);
        assert_eq!(current, crop);
    }
    // Numbers have 8 bits after the point.
    let fixed = |value: i32| (value * 256) as u32;
    assert_eq!(
        client.requests(number, wp_viewport::REQ_SET_SOURCE_OPCODE),
        [
            [0, 0, fixed(640), fixed(480)],
            [0, 0, fixed(320), fixed(200)],
            [fixed(-1); 4],
        ]
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::linux::wayland) enum FieldHook {
    Edit,
    Accepts,
    Selected,
    Marked,
    Bounds,
}

pub(in crate::linux::wayland) struct Field {
    name: &'static str,
    marked: bool,
    typed: Rc<RefCell<Vec<String>>>,
    hook: Option<(FieldHook, Box<dyn FnOnce()>)>,
}

impl Field {
    pub(in crate::linux::wayland) fn new(
        name: &'static str,
        typed: Rc<RefCell<Vec<String>>>,
        hook: Option<(FieldHook, Box<dyn FnOnce()>)>,
    ) -> Self {
        Self {
            name,
            marked: false,
            typed,
            hook,
        }
    }

    fn fire(&mut self, hook: FieldHook) {
        if self.hook.as_ref().is_some_and(|(kind, _)| *kind == hook)
            && let Some((_, callback)) = self.hook.take()
        {
            callback();
        }
    }
}

impl InputHandler for Field {
    fn accepts_text_input(&mut self, _: &mut gpui::Window, _: &mut gpui::App) -> bool {
        self.fire(FieldHook::Accepts);
        true
    }

    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut gpui::Window,
        _: &mut gpui::App,
    ) -> Option<UTF16Selection> {
        self.fire(FieldHook::Selected);
        Some(UTF16Selection {
            range: 0..0,
            reversed: false,
        })
    }

    fn marked_text_range(
        &mut self,
        _: &mut gpui::Window,
        _: &mut gpui::App,
    ) -> Option<std::ops::Range<usize>> {
        self.fire(FieldHook::Marked);
        self.marked.then_some(0..1)
    }

    fn text_for_range(
        &mut self,
        _: std::ops::Range<usize>,
        _: &mut Option<std::ops::Range<usize>>,
        _: &mut gpui::Window,
        _: &mut gpui::App,
    ) -> Option<String> {
        Some(String::new())
    }

    fn replace_text_in_range(
        &mut self,
        _: Option<std::ops::Range<usize>>,
        text: &str,
        _: &mut gpui::Window,
        _: &mut gpui::App,
    ) {
        self.marked = false;
        self.typed
            .borrow_mut()
            .push(format!("{} {text}", self.name));
        self.fire(FieldHook::Edit);
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        _: Option<std::ops::Range<usize>>,
        _: &str,
        _: Option<std::ops::Range<usize>>,
        _: &mut gpui::Window,
        _: &mut gpui::App,
    ) {
        self.marked = true;
    }

    fn unmark_text(&mut self, _: &mut gpui::Window, _: &mut gpui::App) {
        self.marked = false;
    }

    fn bounds_for_range(
        &mut self,
        _: std::ops::Range<usize>,
        _: &mut gpui::Window,
        _: &mut gpui::App,
    ) -> Option<Bounds<Pixels>> {
        self.fire(FieldHook::Bounds);
        Some(Bounds::new(Point::default(), size(px(10.), px(20.))))
    }

    fn character_index_for_point(
        &mut self,
        _: Point<Pixels>,
        _: &mut gpui::Window,
        _: &mut gpui::App,
    ) -> Option<usize> {
        None
    }
}

#[gpui::test]
fn a_dialog_allows_composition_to_end_but_blocks_new_text(cx: &mut gpui::TestAppContext) {
    let client = TestClient::connect();
    let test_window = cx.add_window(|_, _| Empty);
    for end in [ImeInput::UnmarkText, ImeInput::DeleteText] {
        let mut window = client.open_window();
        let typed = Rc::new(RefCell::new(Vec::new()));
        let field = Field::new("field", typed.clone(), None);
        window.set_input_handler(
            test_window
                .update(cx, |_, window, cx| {
                    PlatformInputHandler::new(window.to_async(cx), Box::new(field))
                })
                .unwrap(),
        );
        window
            .0
            .handle_ime(ImeInput::SetMarkedText("a".into(), None));
        assert!(window.0.is_marked());
        let dialog = client.open_window_of_kind(WindowKind::Dialog, Some(&window));
        window.0.add_child(dialog.0.surface().id(), true);
        window.0.handle_ime(ImeInput::InsertText("b".into()));
        assert!(typed.borrow().is_empty());
        window.0.handle_ime(end);
        assert!(!window.0.is_marked());
        window
            .0
            .handle_ime(ImeInput::SetMarkedText("c".into(), None));
        assert!(!window.0.is_marked());
    }
}

/// An edit can redraw the window, which takes the handler of the focused field and sets it again.
#[gpui::test]
fn text_goes_to_the_field_that_an_edit_focused(cx: &mut gpui::TestAppContext) {
    #[derive(Clone, Copy, Debug)]
    enum Focus {
        Stays,
        Moves,
        Leaves,
    }

    let client = TestClient::connect();
    let test_window = cx.add_window(|_, _| Empty);
    for composed in [true, false] {
        for (focus, second) in [
            (Focus::Stays, &["search b"][..]),
            (Focus::Moves, &["message b"]),
            (Focus::Leaves, &[]),
        ] {
            let window = Rc::new(RefCell::new(client.open_window()));
            let typed = Rc::new(RefCell::new(Vec::new()));
            let mut handler = |name, on_edit: Option<Box<dyn FnOnce()>>| {
                let field = Field::new(
                    name,
                    typed.clone(),
                    on_edit.map(|callback| (FieldHook::Edit, callback)),
                );
                test_window
                    .update(cx, |_, window, cx| {
                        PlatformInputHandler::new(window.to_async(cx), Box::new(field))
                    })
                    .unwrap()
            };
            let message = handler("message", None);
            let on_edit = Box::new({
                let window = window.clone();
                move || {
                    let mut window = window.borrow_mut();
                    match focus {
                        Focus::Stays => {}
                        Focus::Moves => {
                            window.take_input_handler();
                            window.set_input_handler(message);
                        }
                        Focus::Leaves => {
                            window.callbacks().input_handler.clear();
                        }
                    }
                }
            });
            let search = handler("search", Some(on_edit));
            window.borrow_mut().set_input_handler(search);

            let state = window.borrow().0.clone();
            let type_text = |text: &str| {
                if composed {
                    state.handle_ime(ImeInput::InsertText(text.into()));
                } else {
                    state.handle_input(PlatformInput::KeyDown(gpui::KeyDownEvent {
                        keystroke: gpui::Keystroke {
                            key: text.into(),
                            key_char: Some(text.into()),
                            ..Default::default()
                        },
                        is_held: false,
                        prefer_character_input: false,
                    }));
                }
            };
            type_text("a");
            type_text("b");
            let expected = [&["search a"], second].concat();
            assert_eq!(
                *typed.borrow(),
                expected,
                "composed: {composed}, focus {focus:?}"
            );
        }
    }
}

#[gpui::test]
fn ime_queries_respect_reentrant_focus_changes(cx: &mut gpui::TestAppContext) {
    #[derive(Clone, Copy, Debug)]
    enum Focus {
        Moves,
        Leaves,
    }

    let client = TestClient::connect();
    let test_window = cx.add_window(|_, _| Empty);
    for (name, hook, query) in [
        (
            "update_ime_enabled",
            FieldHook::Accepts,
            (|state: &WaylandWindowStatePtr| state.update_ime_enabled())
                as fn(&WaylandWindowStatePtr),
        ),
        ("accepts_ime", FieldHook::Accepts, |s| {
            let _ = s.accepts_ime();
        }),
        ("surrounding_text", FieldHook::Selected, |s| {
            let _ = s.surrounding_text();
        }),
        ("is_marked", FieldHook::Marked, |s| {
            let _ = s.is_marked();
        }),
        ("get_ime_area", FieldHook::Bounds, |s| {
            let _ = s.get_ime_area();
        }),
    ] {
        for (focus, expected) in [(Focus::Moves, &["message b"][..]), (Focus::Leaves, &[])] {
            let window = Rc::new(RefCell::new(client.open_window()));
            window.borrow().0.set_focused(true);
            let typed = Rc::new(RefCell::new(Vec::new()));
            let mut make = |label, hook| {
                test_window
                    .update(cx, |_, win, cx| {
                        PlatformInputHandler::new(
                            win.to_async(cx),
                            Box::new(Field::new(label, typed.clone(), hook)),
                        )
                    })
                    .unwrap()
            };
            let message = make("message", None);
            let trigger: Box<dyn FnOnce()> = Box::new({
                let window = window.clone();
                move || {
                    let mut window = window.borrow_mut();
                    window.take_input_handler();
                    match focus {
                        Focus::Moves => window.set_input_handler(message),
                        Focus::Leaves => window.callbacks().input_handler.clear(),
                    }
                }
            });
            let search = make("search", Some((hook, trigger)));
            window.borrow_mut().set_input_handler(search);

            let state = window.borrow().0.clone();
            query(&state);
            state.handle_input(PlatformInput::KeyDown(gpui::KeyDownEvent {
                keystroke: gpui::Keystroke {
                    key: "b".into(),
                    key_char: Some("b".into()),
                    ..Default::default()
                },
                is_held: false,
                prefer_character_input: false,
            }));
            assert_eq!(*typed.borrow(), expected, "query: {name}, focus: {focus:?}");
        }
    }
}

// Sway answers a frame of a new size with both at once.
#[test]
fn a_frame_has_the_size_that_came_with_its_callback() {
    let mut client = TestClient::connect();
    let window = Rc::new(client.open_window());
    let surface = window.0.surface().id().protocol_id();
    let xdg_surface = window.0.xdg_surface().expect("an xdg_surface").id();
    let toplevel = window.0.toplevel().expect("an xdg_toplevel").id();
    window.0.state.borrow_mut().presentation = PresentationState::Presented;
    let sizes = Rc::new(RefCell::new(Vec::new()));
    window.on_request_frame(Box::new({
        let window = Rc::downgrade(&window);
        let sizes = sizes.clone();
        move |_| {
            let window = window.upgrade().expect("window is alive");
            sizes.borrow_mut().push(window.content_size());
            window.schedule_frame();
        }
    }));

    window.0.frame(None, FrameRequestSource::NativeCallback);
    let callback = client.requests(surface, wl_surface::REQ_FRAME_OPCODE)[0][0];
    client.queue(callback, wl_callback::EVT_DONE_OPCODE, &[0]);
    let configure = [900, 700, 0];
    client.queue(
        toplevel.protocol_id(),
        xdg_toplevel::EVT_CONFIGURE_OPCODE,
        &configure,
    );
    client.queue(
        xdg_surface.protocol_id(),
        xdg_surface::EVT_CONFIGURE_OPCODE,
        &[1],
    );
    client.dispatch();
    let expected = [size(px(800.), px(600.)), size(px(900.), px(700.))];
    assert_eq!(*sizes.borrow(), expected);
}

#[test]
fn a_hidden_window_gives_back_its_buffers() {
    use wayland_client::protocol::{wl_buffer, wl_shm_pool};

    let mut client = TestClient::connect_with_foreground_executor(&[]);
    let window = client.open_window();
    let surface_id = window.0.surface().id().protocol_id();
    {
        let mut state = window.borrow_mut();
        let cpu_surface = WaylandCpuSurface::new(state.surface.clone(), state.globals.clone());
        let device_size = state.bounds.to_device_pixels(state.scale).size;
        state.common.renderer = Some(Renderer::new_cpu(cpu_surface, device_size, true));
    }

    let waits = || window.borrow().common.buffer_release.is_hidden();
    let has_buffers = || {
        let mut state = window.borrow_mut();
        state
            .common
            .renderer
            .as_mut()
            .and_then(Renderer::cpu_surface)
            .as_deref()
            .is_some_and(WaylandCpuSurface::has_buffers)
    };
    let buffer_ids = || {
        let mut state = window.borrow_mut();
        state
            .common
            .renderer
            .as_mut()
            .and_then(Renderer::cpu_surface)
            .as_deref()
            .map(WaylandCpuSurface::buffer_ids)
            .unwrap_or_default()
    };
    let mut wait_until = |done: &dyn Fn() -> bool| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline);
            client.dispatch();
            std::thread::yield_now();
        }
    };
    let mut scene = Scene::default();
    scene.finish();

    send_toplevel_configure(&window, 800, 600, &[], 1);
    assert!(window.visibility().is_visible());
    assert!(!waits());
    window.draw(&scene);
    assert!(has_buffers());
    assert!(!waits());

    send_toplevel_configure(&window, 800, 600, &[xdg_toplevel::State::Suspended], 2);
    assert!(!window.visibility().is_visible());
    assert!(waits());
    assert!(has_buffers());

    send_toplevel_configure(&window, 800, 600, &[], 3);
    assert!(window.visibility().is_visible());
    assert!(!waits());
    assert!(has_buffers());

    send_toplevel_configure(&window, 800, 600, &[xdg_toplevel::State::Suspended], 4);
    assert!(!window.visibility().is_visible());
    assert!(waits());
    assert!(has_buffers());
    let (buffer_id, pool_id) = buffer_ids()[0];

    window.borrow_mut().common.redraw_requested = false;
    gpui::BufferRelease::set_delay(Duration::ZERO);
    window
        .0
        .keep_buffers_while(WindowVisibility::Hidden, &mut window.borrow_mut());
    gpui::BufferRelease::set_delay(Duration::from_secs(30));
    wait_until(&|| !has_buffers());
    assert!(window.0.redraws());
    assert_eq!(
        client
            .requests(buffer_id, wl_buffer::REQ_DESTROY_OPCODE)
            .len(),
        1
    );
    assert_eq!(
        client
            .requests(pool_id, wl_shm_pool::REQ_DESTROY_OPCODE)
            .len(),
        1
    );
    let attaches = client.requests(surface_id, wl_surface::REQ_ATTACH_OPCODE);
    assert!(!attaches.is_empty());
    assert!(attaches.iter().all(|arguments| arguments[0] != 0));

    window.borrow_mut().common.buffer_release = Default::default();
    window.draw_if_changed(&scene);
    assert!(has_buffers());
    assert!(waits());
    let (restored_buffer_id, restored_pool_id) = buffer_ids()[0];
    assert_ne!(restored_buffer_id, buffer_id);
    assert_ne!(restored_pool_id, pool_id);
    let attaches = client.requests(surface_id, wl_surface::REQ_ATTACH_OPCODE);
    assert!(attaches.iter().all(|arguments| arguments[0] != 0));

    let state = Rc::downgrade(&window.0.state);
    let ptr = window.0.clone();
    drop(window);
    assert!(!ptr.state.borrow().common.buffer_release.is_hidden());
    drop(ptr);
    client.dispatch();
    assert!(state.upgrade().is_none());
}

#[test]
fn show_cancels_buffer_release_for_a_hidden_window() {
    let client = TestClient::connect_with_foreground_executor(&[]);
    let window = client.open_window();
    window.0.frame_loop.set(FrameLoop::Hidden);
    window
        .0
        .keep_buffers_while(WindowVisibility::Hidden, &mut window.borrow_mut());
    assert!(window.borrow().common.buffer_release.is_hidden());

    window.0.show();
    assert!(!window.borrow().common.buffer_release.is_hidden());
    assert_eq!(window.0.frame_loop.get(), FrameLoop::Scheduled);
}

#[test]
fn a_configure_without_a_size_keeps_the_resize_that_waits_for_a_frame() {
    let client = TestClient::connect();
    let window = client.open_window();
    window.0.state.borrow_mut().resize_throttle = true;
    window
        .0
        .handle_toplevel_event(xdg_toplevel::Event::Configure {
            width: 640,
            height: 480,
            states: (xdg_toplevel::State::Resizing as u32)
                .to_ne_bytes()
                .to_vec(),
        });
    window
        .0
        .handle_xdg_surface_event(xdg_surface::Event::Configure { serial: 1 });
    window
        .0
        .handle_xdg_surface_event(xdg_surface::Event::Configure { serial: 2 });

    window.0.frame(None, FrameRequestSource::NativeCallback);
    assert_eq!(window.borrow().bounds.size, size(px(640.), px(480.)));
}
