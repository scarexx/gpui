//! Only run by linux-window-tests.sh on a private Xvfb or Sway display.
#[cfg(feature = "x11")]
use super::{LinuxCommon, SystemPowerEvent};
use super::{LinuxPlatform, display_mode_tests::run_app};
#[cfg(feature = "x11")]
use crate::linux::X11Connection;
use async_process::Command;
use futures::{
    FutureExt, StreamExt,
    channel::{mpsc, oneshot},
};
#[cfg(feature = "x11")]
use gpui::PlatformWindow;
use gpui::{
    App, AsyncApp, ClipboardItem, ClipboardKind, FocusHandle, Image, ImageFormat, KeyBinding,
    MouseButton, Pixels, Point, ScrollDelta, ScrollSource, Window, WindowHandle, WindowOptions,
    WindowVisibility, WindowingModes, div, point, prelude::*, px,
};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeSet,
    rc::Rc,
    time::Duration,
};

#[cfg(feature = "x11")]
mod candidate_window;
mod compose;
#[cfg(feature = "x11")]
mod file_drop;
#[cfg(feature = "wayland")]
mod text_drag_out;

thread_local! {
    static NEEDLESS_LIBRARIES: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_input_and_clipboard() {
    #[cfg(feature = "x11")]
    if std::env::var("GPUI_TEST_COMPOSITOR").as_deref() == Ok("X11") {
        // Take cursors from the X server's font, in case no cursor theme is installed.
        super::change_environment("XCURSOR_THEME", Some("core"));
    }
    run_app(Rc::new(LinuxPlatform::new(WindowingModes::all())), |cx| {
        Box::pin(async move {
            // All checks together take more than 30 seconds on a busy computer.
            let timeout = cx.background_executor().timer(Duration::from_secs(120));
            let exercise = async {
                #[cfg(feature = "x11")]
                check_rapid_key_taps(cx).await;
                exercise_display(cx).await;
            };
            futures::select! {
                _ = exercise.fuse() => {},
                _ = timeout.fuse() => panic!("timed out waiting for display events"),
            }
        })
    });
    // Not checked in the app, because a panic there can crash in the Wayland teardown.
    let libraries = NEEDLESS_LIBRARIES.take();
    assert!(libraries.is_empty(), "loaded {libraries:?} without a GPU");
    #[cfg(feature = "x11")]
    if std::env::var("GPUI_TEST_COMPOSITOR").as_deref() == Ok("X11") {
        check_refresh_rate_after_mode_change();
        check_refresh_loop_stops_while_idle();
    }
}

/// A window whose event loop only runs when the test dispatches it.
#[cfg(feature = "x11")]
struct ManualX11Window {
    window: Box<dyn PlatformWindow>,
    id: u32,
    client: X11Connection,
    common: Rc<RefCell<LinuxCommon>>,
    event_loop: calloop::EventLoop<'static, ()>,
}

#[cfg(feature = "x11")]
fn open_manual_x11_window() -> ManualX11Window {
    use gpui::{Bounds, Empty, GraphicalEnvironment, WindowBounds, WindowKind, WindowParams, size};

    let event_loop = calloop::EventLoop::try_new().unwrap();
    let (common, main_receiver, power_receiver) = LinuxCommon::new(event_loop.get_signal());
    let common = Rc::new(RefCell::new(common));
    LinuxCommon::register_sources(&common, &event_loop.handle(), main_receiver, power_receiver)
        .unwrap();
    let client = X11Connection::attach(
        event_loop.handle(),
        common.clone(),
        &GraphicalEnvironment::detect(),
    )
    .unwrap();
    let params = WindowParams {
        window_bounds: WindowBounds::Windowed(Bounds::new(
            Point::default(),
            size(px(100.), px(100.)),
        )),
        titlebar: None,
        kind: WindowKind::Normal,
        is_movable: true,
        app_owns_titlebar_drag: false,
        is_resizable: true,
        is_minimizable: true,
        focus: false,
        show: true,
        icon: None,
        display_id: None,
        app_id: None,
        window_min_size: None,
    };
    let handle = WindowHandle::<Empty>::new(1.into());
    let mut window = client.open_window(handle.into(), params).unwrap();
    window.map_window().unwrap();
    let RawWindowHandle::Xcb(raw) = window.window_handle().unwrap().as_raw() else {
        panic!("expected an XCB window");
    };
    ManualX11Window {
        id: raw.window.get(),
        window,
        client,
        common,
        event_loop,
    }
}

// The monitor's refresh rate changes in its settings, or a laptop is docked.
#[cfg(feature = "x11")]
fn check_refresh_rate_after_mode_change() {
    use x11rb::{
        connection::Connection as _,
        protocol::randr::{ConnectionExt as _, ModeInfo, SetConfig},
    };

    let ManualX11Window {
        mut event_loop,
        common,
        client,
        id,
        window,
    } = open_manual_x11_window();
    let mut wait_for = |wanted: &dyn Fn(Duration) -> bool| {
        for _ in 0..500 {
            // An idle window has no refresh loop.
            window.schedule_frame();
            event_loop
                .dispatch(Some(Duration::from_millis(10)), &mut ())
                .unwrap();
            if let Some(interval) = client.refresh_interval(id)
                && wanted(interval)
            {
                break;
            }
        }
        client.refresh_interval(id).unwrap()
    };
    let before = wait_for(&|_| true);

    let (connection, screen) = x11rb::connect(None).unwrap();
    let root = connection.setup().roots[screen].root;
    let resources = connection
        .randr_get_screen_resources_current(root)
        .unwrap()
        .reply()
        .unwrap();
    let crtc = resources.crtcs[0];
    let timestamp = resources.config_timestamp;
    let monitor = connection
        .randr_get_crtc_info(crtc, timestamp)
        .unwrap()
        .reply()
        .unwrap();
    let (htotal, vtotal) = (monitor.width + 320, monitor.height + 38);
    let name = b"gpui-test-144hz";
    let mode = ModeInfo {
        width: monitor.width,
        height: monitor.height,
        dot_clock: u32::from(htotal) * u32::from(vtotal) * 144,
        htotal,
        vtotal,
        name_len: name.len() as u16,
        ..Default::default()
    };
    let mode = connection
        .randr_create_mode(root, mode, name)
        .unwrap()
        .reply()
        .unwrap()
        .mode;
    for &output in &monitor.outputs {
        connection
            .randr_add_output_mode(output, mode)
            .unwrap()
            .check()
            .unwrap();
    }
    let show = |mode| {
        let reply = connection
            .randr_set_crtc_config(
                crtc,
                0,
                timestamp,
                monitor.x,
                monitor.y,
                mode,
                monitor.rotation,
                &monitor.outputs,
            )
            .unwrap()
            .reply()
            .unwrap();
        assert_eq!(reply.status, SetConfig::SUCCESS);
    };
    let at_144_hz = Duration::from_micros(1_000_000 / 144);
    assert_ne!(before, at_144_hz);
    show(mode);
    let after = wait_for(&|interval| interval == at_144_hz);
    show(monitor.mode);
    for &output in &monitor.outputs {
        connection
            .randr_delete_output_mode(output, mode)
            .unwrap()
            .check()
            .unwrap();
    }
    connection
        .randr_destroy_mode(mode)
        .unwrap()
        .check()
        .unwrap();
    assert_eq!(after, at_144_hz);
    check_activation_time(&common.borrow(), window.as_ref());
}

// The window manager compares the time with the user's last click elsewhere.
#[cfg(feature = "x11")]
fn check_activation_time(common: &crate::linux::LinuxCommon, window: &dyn gpui::PlatformWindow) {
    use x11rb::{
        connection::Connection as _,
        protocol::{
            Event,
            xproto::{ChangeWindowAttributesAux, ConnectionExt as _, EventMask},
        },
    };

    let (connection, screen) = x11rb::connect(None).unwrap();
    let root = connection.setup().roots[screen].root;
    let events = ChangeWindowAttributesAux::new().event_mask(EventMask::SUBSTRUCTURE_NOTIFY);
    connection
        .change_window_attributes(root, &events)
        .unwrap()
        .check()
        .unwrap();
    let activation_time = || {
        window.activate();
        loop {
            if let Event::ClientMessage(message) = connection.wait_for_event().unwrap() {
                return message.data.as_data32()[1];
            }
        }
    };
    let notifications = &common.system_notifications;
    notifications.set_activation_token("host;1766512345;678901;2215_TIME4123456");
    assert_eq!(activation_time(), 4123456);
    assert_eq!(activation_time(), x11rb::CURRENT_TIME);
}

mod wake;
#[cfg(feature = "x11")]
mod window_manager;

// The timer of the refresh loop must not wake an app whose window has nothing to draw.
#[cfg(feature = "x11")]
fn check_refresh_loop_stops_while_idle() {
    use gpui::{Scene, WindowBackgroundAppearance};
    use std::time::Instant;
    use x11rb::{
        protocol::xproto::{AtomEnum, ClientMessageEvent, ConnectionExt as _, EventMask, PropMode},
        wrapper::ConnectionExt as _,
    };

    let ManualX11Window {
        mut event_loop,
        common,
        client,
        id,
        window,
    } = open_manual_x11_window();
    let refreshes = Rc::new(Cell::new(0));
    window.on_request_frame(Box::new({
        let refreshes = refreshes.clone();
        move |_| refreshes.set(refreshes.get() + 1)
    }));
    let closes = Rc::new(Cell::new(0));
    window.on_should_close(Box::new({
        let closes = closes.clone();
        move || {
            closes.set(closes.get() + 1);
            false
        }
    }));
    let mut dispatch_until = |done: &dyn Fn() -> bool| {
        let started = Instant::now();
        while !done() && started.elapsed() < Duration::from_secs(30) {
            event_loop
                .dispatch(Some(Duration::from_millis(10)), &mut ())
                .unwrap();
        }
        done()
    };
    let is_running = || client.refresh_interval(id).is_some();
    assert!(dispatch_until(&is_running));
    assert!(dispatch_until(&|| !is_running()));

    let (connection, _) = x11rb::connect(None).unwrap();
    let connection = Rc::new(connection);
    let atom = |name: &[u8]| {
        let cookie = connection.intern_atom(false, name).unwrap();
        cookie.reply().unwrap().atom
    };
    let delete_window = ClientMessageEvent::new(
        32,
        id,
        atom(b"WM_PROTOCOLS"),
        [atom(b"WM_DELETE_WINDOW"), 0, 0, 0, 0],
    );
    let ask_to_close = {
        let connection = connection.clone();
        move || {
            connection
                .send_event(false, id, EventMask::NO_EVENT, delete_window)
                .unwrap();
            connection.sync().unwrap();
        }
    };

    // The GPU driver waits for the end of each frame, and must not take the window's events.
    for round in 1..=50 {
        window.draw(&Scene::default());
        ask_to_close();
        assert!(dispatch_until(&|| closes.get() == round), "frame {round}");
    }

    // The request of a callback reads an event into xcb's queue, where it doesn't wake the event
    // loop, and no timer looks for it.
    let xcb_connection = (*client).0.borrow().xcb_connection.clone();
    let callbacks = common.borrow().callbacks.clone();
    callbacks.system_wake.set(Box::new({
        let xcb_connection = xcb_connection.clone();
        move || {
            ask_to_close();
            xcb_connection.sync().unwrap();
        }
    }));
    common
        .borrow()
        .power_sender
        .send(SystemPowerEvent::Wake)
        .unwrap();
    assert!(dispatch_until(&|| closes.get() == 51));

    let edge_constraints = atom(b"_GTK_EDGE_CONSTRAINTS");
    let wm_state = atom(b"_NET_WM_STATE");
    let maximized_vertically = atom(b"_NET_WM_STATE_MAXIMIZED_VERT");
    let set_property = move |property, type_: AtomEnum, value| {
        connection
            .change_property32(PropMode::REPLACE, id, property, type_, &[value])
            .unwrap()
            .check()
            .unwrap();
    };
    let demands: [(&str, &dyn Fn()); 4] = [
        ("a scheduled frame", &|| window.schedule_frame()),
        ("a requested redraw", &|| {
            client.get_window(id).unwrap().request_redraw()
        }),
        ("a new background", &|| {
            window.set_background_appearance(WindowBackgroundAppearance::Transparent)
        }),
        ("new edge constraints", &|| {
            set_property(edge_constraints, AtomEnum::CARDINAL, 1)
        }),
    ];
    for (name, demand) in demands {
        let before = refreshes.get();
        demand();
        assert!(dispatch_until(&|| refreshes.get() > before), "{name}");
        assert!(dispatch_until(&|| !is_running()), "{name}");
    }

    // The window is tiled during the last refresh, so its loop reads the event right before it
    // would stop.
    refreshes.set(0);
    window.on_request_frame(Box::new({
        let refreshes = refreshes.clone();
        move |_| {
            refreshes.set(refreshes.get() + 1);
            if refreshes.get() == 2 {
                set_property(wm_state, AtomEnum::ATOM, maximized_vertically);
                xcb_connection.sync().unwrap();
            }
        }
    }));
    window.schedule_frame();
    assert!(dispatch_until(&|| refreshes.get() > 2));
}

#[cfg(feature = "x11")]
#[test]
#[ignore = "requires a private display"]
fn isolated_display_single_clipboard_buffer() {
    if std::env::var("GPUI_TEST_COMPOSITOR").as_deref() != Ok("X11") {
        return;
    }
    assert_eq!(
        std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
        std::env::var("DISPLAY").unwrap()
    );
    let platform = LinuxPlatform::new(WindowingModes::all());
    let client = crate::linux::X11Connection::attach(
        platform.loop_handle.clone(),
        platform.common.clone(),
        &gpui::GraphicalEnvironment::detect(),
    )
    .unwrap();
    let kind = ClipboardKind::Standard;
    for item in [
        ClipboardItem::new_string_with_json_metadata("a\r\n🦀".into(), vec![3, 4]),
        Image::from_bytes(ImageFormat::PNG, PNG.to_vec()).into(),
    ] {
        client.write_clipboard(kind, item.clone());
        let read = || client.read_clipboard(kind, &platform.clipboard_image_preferences.borrow());
        assert_eq!(read().as_ref(), Some(&item));
        assert_eq!(read().as_ref(), Some(&item));
        let state = (*client).0.borrow();
        let cached = state.clipboard_item.as_ref().unwrap();
        let capacity = match cached.entries() {
            [gpui::ClipboardEntry::String(string)] => string.text.capacity(),
            [gpui::ClipboardEntry::Image(image)] => image.bytes.capacity(),
            _ => panic!("missing cached clipboard entry"),
        };
        assert_eq!(capacity, 0, "the client kept a second buffer");
    }
}

async fn exercise_display(cx: &mut AsyncApp) {
    // Neither --ignored nor the window manager opt-in authorizes global input.
    let compositor = cx.update(|cx| cx.compositor_name());
    let display = match compositor {
        "X11" => "DISPLAY",
        "Wayland" => "WAYLAND_DISPLAY",
        other => panic!("unexpected compositor {other}"),
    };
    assert_eq!(std::env::var("GPUI_TEST_COMPOSITOR").unwrap(), compositor);
    assert_eq!(
        std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
        std::env::var(display).unwrap()
    );

    #[cfg(feature = "x11")]
    if compositor == "X11" {
        check_input_method_text();
    }

    let (events, mut received) = mpsc::unbounded();
    let handle = open_window(cx, point(px(40.), px(40.)), move |focus| Probe {
        focus,
        events,
        copy: None,
    })
    .await;
    NEEDLESS_LIBRARIES.set(needless_libraries());
    let image = Image::from_bytes(ImageFormat::PNG, PNG.to_vec());
    let mixed = ClipboardItem {
        entries: vec![image.clone().into(), TEXT.to_owned().into()],
    };
    let text_target = ("UTF8_STRING", TEXT.as_bytes());
    let image_target = ("image/png", PNG);
    #[cfg(all(target_os = "linux", feature = "x11"))]
    if compositor == "X11" {
        for kind in [ClipboardKind::Standard, ClipboardKind::Primary] {
            check_replaced_copy(handle, &mut received, kind, cx).await;
        }
    }
    for (item, targets) in [
        (ClipboardItem::new_string(TEXT.into()), &[text_target][..]),
        (ClipboardItem::new_image(&image), &[image_target][..]),
        (mixed, &[image_target, text_target][..]),
    ] {
        handle
            .update(cx, |probe, _, _| probe.copy = Some(item))
            .unwrap();
        press_keys(handle, &["F8"], cx).await;
        assert_eq!(received.next().await, Some(Event::Down("f8".into(), false)));
        assert_eq!(received.next().await, Some(Event::Up("f8".into())));
        for &(target, expected) in targets {
            assert_eq!(paste(compositor, target).await, expected);
        }
    }

    #[cfg(feature = "x11")]
    if compositor == "X11" {
        window_manager::check(handle, cx).await;
    }
    if compositor == "X11" {
        let offered = String::from_utf8(paste(compositor, "TARGETS").await).unwrap();
        for target in [
            "text/plain;charset=utf-8",
            "text/plain;charset=UTF-8",
            "text/plain",
        ] {
            assert!(
                offered.lines().any(|name| name == target),
                "missing {target}"
            );
            assert_eq!(paste(compositor, target).await, TEXT.as_bytes());
        }
        #[cfg(feature = "x11")]
        check_selection_requests(cx).await;
        check_selection(cx);
        #[cfg(feature = "x11")]
        check_desktop_settings(handle, cx).await;
        #[cfg(feature = "x11")]
        check_input_region(handle, cx);
        #[cfg(feature = "x11")]
        check_monitors(cx).await;
        #[cfg(feature = "x11")]
        check_display_resize(handle, cx);
        #[cfg(feature = "x11")]
        check_failed_dialog(handle, &mut received, cx).await;
        #[cfg(feature = "x11")]
        check_held_key(handle, &mut received, cx).await;
        #[cfg(feature = "x11")]
        check_key_held_during_focus_change(handle, &mut received, cx).await;
        #[cfg(feature = "x11")]
        check_incremental_paste(cx).await;
        #[cfg(feature = "x11")]
        check_attention(handle, &mut received, cx).await;
        #[cfg(feature = "x11")]
        check_keyboard_grab(handle, &mut received, cx).await;
        check_pointer(handle, &mut received, cx).await;
        #[cfg(feature = "x11")]
        check_pointer_grab(handle, &mut received, cx).await;
        #[cfg(feature = "x11")]
        check_pointer_in_moved_window(cx).await;
        check_minimize_without_unmapping(cx).await;
        #[cfg(feature = "x11")]
        check_arrow_cursor(cx).await;
        #[cfg(feature = "x11")]
        file_drop::check(cx).await;
        #[cfg(feature = "x11")]
        file_drop::check_content(cx).await;
        #[cfg(feature = "x11")]
        file_drop::check_promised(cx).await;
    }
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
    #[cfg(feature = "x11")]
    if compositor == "X11" {
        contents::check(cx).await;
    }
    compose::check(cx).await;
    check_shifted_digit_bindings(cx).await;
}

/// GL and Mesa's Vulkan drivers for GPUs, as far as they are loaded although lavapipe draws the
/// window because this machine has no GPU. GL could only offer another software renderer.
fn needless_libraries() -> BTreeSet<String> {
    let mut nodes = std::fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten();
    let has_gpu = std::path::Path::new("/dev/dxg").exists()
        || nodes.any(|node| node.file_name().to_string_lossy().starts_with("renderD"));
    // Other systems don't have this file.
    let mapped = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    if has_gpu || !mapped.contains("libvulkan_lvp") {
        return BTreeSet::new();
    }
    let files = mapped.lines().filter_map(|line| line.rsplit('/').next());
    // Vulkan loaders before 1.3.234, such as the one of Ubuntu 22.04, can't skip drivers.
    let loader = files
        .clone()
        .find_map(|file| file.strip_prefix("libvulkan.so.1.3.")?.parse::<u32>().ok());
    let skips_drivers = loader.is_none_or(|version| version >= 234);
    files
        .filter(|file| {
            let is_driver = file.starts_with("libvulkan_") && !file.starts_with("libvulkan_lvp");
            file.starts_with("libEGL") || skips_drivers && is_driver
        })
        .map(str::to_owned)
        .collect()
}

#[cfg(feature = "x11")]
fn check_input_region(handle: WindowHandle<Probe>, cx: &mut AsyncApp) {
    use x11rb::protocol::shape;

    let (connection, _) = x11rb::connect(None).unwrap();
    let id = x11_window(handle, cx).parse().unwrap();
    let input = || {
        shape::get_rectangles(&connection, id, shape::SK::INPUT)
            .unwrap()
            .reply()
            .unwrap()
            .rectangles
            .into_iter()
            .map(|r| (r.x, r.y, r.width, r.height))
            .collect::<Vec<_>>()
    };
    let original = input();
    handle
        .update(cx, |_, window, _| {
            let rect = gpui::Bounds::new(point(px(12.), px(8.)), gpui::size(px(80.), px(40.)));
            window.set_input_region(Some(&[rect]));
            let device = rect.to_device_pixels(window.scale_factor());
            assert_eq!(
                input(),
                [(
                    device.origin.x.0 as i16,
                    device.origin.y.0 as i16,
                    device.size.width.0 as u16,
                    device.size.height.0 as u16,
                )]
            );
            window.set_input_region(Some(&[]));
            assert!(input().is_empty());
            window.set_input_region(None);
            assert_eq!(input(), original);
        })
        .unwrap();
}

// A smaller mode, a rotation or another monitor resizes the X screen while the app runs.
#[cfg(feature = "x11")]
fn check_display_resize(handle: WindowHandle<Probe>, cx: &mut AsyncApp) {
    use x11rb::{
        connection::Connection as _,
        protocol::randr::{ConnectionExt as _, SetConfig},
    };

    let (connection, screen) = x11rb::connect(None).unwrap();
    let screen = &connection.setup().roots[screen];
    let (width, height) = (screen.width_in_pixels, screen.height_in_pixels);
    let resources = connection
        .randr_get_screen_resources_current(screen.root)
        .unwrap()
        .reply()
        .unwrap();
    let crtc = resources.crtcs[0];
    let timestamp = resources.config_timestamp;
    let monitor = connection
        .randr_get_crtc_info(crtc, timestamp)
        .unwrap()
        .reply()
        .unwrap();
    let show = |mode, outputs: &[u32]| {
        let rotation = monitor.rotation;
        let reply = connection
            .randr_set_crtc_config(crtc, 0, timestamp, 0, 0, mode, rotation, outputs)
            .unwrap()
            .reply()
            .unwrap();
        assert_eq!(reply.status, SetConfig::SUCCESS);
    };
    let resize = |width, height| {
        connection
            .randr_set_screen_size(screen.root, width, height, 270, 200)
            .unwrap()
            .check()
            .unwrap();
    };
    let reported = |cx: &mut AsyncApp| {
        let size = handle.update(cx, |_, window, cx| {
            let bounds = cx.primary_display().unwrap().bounds();
            bounds.size.to_device_pixels(window.scale_factor())
        });
        let size = size.unwrap();
        (size.width.0 as u16, size.height.0 as u16)
    };

    assert_eq!(reported(cx), (width, height));
    // The screen can't be smaller than what a monitor shows of it.
    show(x11rb::NONE, &[]);
    resize(width - 100, height - 60);
    let resized = reported(cx);
    resize(width, height);
    show(monitor.mode, &monitor.outputs);
    assert_eq!(resized, (width - 100, height - 60));
}

// Notifications, centered windows and restored positions need the area of one monitor, and an X
// screen spans all of them.
#[cfg(feature = "x11")]
async fn check_monitors(cx: &mut AsyncApp) {
    use gpui::{Bounds, Empty, PlatformDisplay, WindowBounds, size};
    use x11rb::{
        connection::Connection as _,
        protocol::{
            randr::{ConnectionExt as _, MonitorInfo},
            xproto::ConnectionExt as _,
        },
    };

    let (connection, screen) = x11rb::connect(None).unwrap();
    let screen = &connection.setup().roots[screen];
    let resources = connection
        .randr_get_screen_resources_current(screen.root)
        .unwrap()
        .reply()
        .unwrap();
    let displays = |cx: &mut AsyncApp| cx.update(|cx| cx.displays());
    let whole = displays(cx).remove(0);
    let half = screen.width_in_pixels / 2;
    let names = ["gpui-test-left", "gpui-test-right"].map(|name| {
        let atom = connection.intern_atom(false, name.as_bytes()).unwrap();
        atom.reply().unwrap().atom
    });
    for (index, name) in names.into_iter().enumerate() {
        let monitor = MonitorInfo {
            name,
            primary: index == 1,
            x: (index as u16 * half) as i16,
            width: half,
            height: screen.height_in_pixels - 100,
            // The server adds a monitor for an output that isn't part of one.
            outputs: resources.outputs[index..].to_vec(),
            ..Default::default()
        };
        connection
            .randr_set_monitor(screen.root, monitor)
            .unwrap()
            .check()
            .unwrap();
    }

    let found = displays(cx);
    let [right, left] = &found[..] else {
        panic!("unexpected displays {found:?}");
    };
    assert_eq!(left.bounds().origin, Point::default());
    assert_eq!(right.bounds().origin, left.bounds().top_right());
    assert_eq!(right.bounds().size, left.bounds().size);
    assert_ne!(right.uuid().unwrap(), left.uuid().unwrap());
    let primary = cx.update(|cx| cx.primary_display()).unwrap();
    assert_eq!(primary.id(), right.id());

    let on = |display: &Rc<dyn PlatformDisplay>| {
        Bounds::centered_at(display.bounds().center(), size(px(100.), px(100.)))
    };
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(on(left))),
        focus: false,
        show: false,
        ..Default::default()
    };
    let window = cx
        .open_window(options, |_, cx| cx.new(|_| Empty))
        .await
        .unwrap();
    let (send, mut shown_on) = mpsc::unbounded();
    let subscription = window
        .update(cx, |_, window, cx| {
            assert_eq!(window.display(cx).unwrap().id(), left.id());
            window.observe_window_display(move |window, cx| {
                // It is on none while GPUI learns that its monitor is gone.
                if let Some(display) = window.display(cx) {
                    let _ = send.unbounded_send(display.id());
                }
            })
        })
        .unwrap();
    window
        .update(cx, |_, window, _| window.set_bounds(on(right), None))
        .unwrap();
    while shown_on.next().await != Some(right.id()) {}

    for name in names {
        connection
            .randr_delete_monitor(screen.root, name)
            .unwrap()
            .check()
            .unwrap();
    }
    while shown_on.next().await != Some(whole.id()) {}
    drop(subscription);
    window
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

#[cfg(feature = "x11")]
async fn check_failed_dialog(
    handle: WindowHandle<Probe>,
    received: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    // The icon does not fit in an X11 request, so the dialog cannot be created.
    let icon = gpui::BgraImage::from_bgra(2048, 2048, vec![0; 2048 * 2048 * 4]).unwrap();
    let options = WindowOptions {
        kind: gpui::WindowKind::Dialog,
        icon: Some(std::sync::Arc::new(icon)),
        ..Default::default()
    };
    let dialog = cx
        .open_window(options, |_, cx| cx.new(|_| gpui::Empty))
        .await;
    assert!(dialog.is_err());

    press_keys(handle, &["F8"], cx).await;
    assert_eq!(received.next().await, Some(Event::Down("f8".into(), false)));
    assert_eq!(received.next().await, Some(Event::Up("f8".into())));
}

#[cfg(feature = "x11")]
async fn check_held_key(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    use x11rb::protocol::xproto::{
        ConnectionExt as _, EventMask, InputFocus, KEY_PRESS_EVENT, KEY_RELEASE_EVENT,
        KeyPressEvent,
    };

    let id = x11_window(handle, cx);
    let xdotool = async |args: &[&str]| {
        let status = Command::new("xdotool").args(args).status().await.unwrap();
        assert!(status.success());
    };
    xdotool(&["windowfocus", &id, "keydown", "F8"]).await;
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
    // The server repeats a key that stays down.
    for _ in 0..20 {
        assert_eq!(events.next().await, Some(Event::Down("f8".into(), true)));
    }

    // Release it while nothing has the focus, so the window misses the release.
    let (connection, _) = x11rb::connect(None).unwrap();
    connection
        .set_input_focus(InputFocus::NONE, x11rb::NONE, x11rb::CURRENT_TIME)
        .unwrap()
        .check()
        .unwrap();
    xdotool(&["keyup", "F8"]).await;

    press_keys(handle, &["F8"], cx).await;
    let mut event = events.next().await;
    // Skip the repeats sent before the focus moved.
    while event == Some(Event::Down("f8".into(), true)) {
        event = events.next().await;
    }
    assert_eq!(event, Some(Event::Down("f8".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("f8".into())));

    // Queue both releases before yielding to the event loop. On Xvfb's US
    // keymap, 38 is A and 56 is B.
    let window = id.parse().unwrap();
    for (response_type, detail) in [
        (KEY_PRESS_EVENT, 38),
        (KEY_PRESS_EVENT, 56),
        (KEY_RELEASE_EVENT, 56),
        (KEY_RELEASE_EVENT, 38),
        (KEY_PRESS_EVENT, 56),
        (KEY_RELEASE_EVENT, 56),
    ] {
        let key = KeyPressEvent {
            response_type,
            detail,
            event: window,
            ..Default::default()
        };
        connection
            .send_event(false, window, EventMask::NO_EVENT, key)
            .unwrap()
            .check()
            .unwrap();
    }
    assert_eq!(events.next().await, Some(Event::Down("a".into(), false)));
    assert_eq!(events.next().await, Some(Event::Down("b".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("b".into())));
    assert_eq!(events.next().await, Some(Event::Up("a".into())));
    assert_eq!(events.next().await, Some(Event::Down("b".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("b".into())));
}

// A key that stays down is pressed once, no matter which window or program had the focus or the
// keyboard in the meantime.
#[cfg(feature = "x11")]
async fn check_key_held_during_focus_change(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    use x11rb::{
        connection::Connection as _,
        protocol::xproto::{ConnectionExt as _, GrabMode, GrabStatus, InputFocus},
    };

    let id = x11_window(handle, cx);
    let xdotool = async |args: &[&str]| {
        let status = Command::new("xdotool").args(args).status().await.unwrap();
        assert!(status.success());
    };
    let (connection, screen) = x11rb::connect(None).unwrap();
    let root = connection.setup().roots[screen].root;
    xdotool(&["windowfocus", &id, "keydown", "F8"]).await;
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
    for is_grab in [false, true] {
        if is_grab {
            let mode = GrabMode::ASYNC;
            let grab = connection
                .grab_keyboard(false, root, x11rb::CURRENT_TIME, mode, mode)
                .unwrap()
                .reply()
                .unwrap();
            assert_eq!(grab.status, GrabStatus::SUCCESS);
            connection
                .ungrab_keyboard(x11rb::CURRENT_TIME)
                .unwrap()
                .check()
                .unwrap();
        } else {
            connection
                .set_input_focus(InputFocus::NONE, x11rb::NONE, x11rb::CURRENT_TIME)
                .unwrap()
                .check()
                .unwrap();
            xdotool(&["windowfocus", &id]).await;
        }
        for _ in 0..5 {
            let event = events.next().await;
            let held = Some(Event::Down("f8".into(), true));
            assert_eq!(event, held, "keyboard grab: {is_grab}");
        }
    }
    xdotool(&["keyup", "F8"]).await;
    while events.next().await != Some(Event::Up("f8".into())) {}
}

// Window managers and launchers grab the keyboard for their shortcuts. The focus only moves if
// they also set it.
#[cfg(feature = "x11")]
async fn check_keyboard_grab(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    use x11rb::{
        connection::Connection as _,
        protocol::xproto::{ConnectionExt as _, GrabMode, GrabStatus, InputFocus},
    };

    let id = x11_window(handle, cx);
    let xdotool = async |args: &[&str]| {
        let status = Command::new("xdotool").args(args).status().await.unwrap();
        assert!(status.success());
    };
    let (connection, screen) = x11rb::connect(None).unwrap();
    let root = connection.setup().roots[screen].root;
    let (send, mut activations) = mpsc::unbounded();
    let _subscription = handle
        .update(cx, |_, window, cx| {
            cx.observe_window_activation(window, move |_, window, cx| {
                let is_reported = cx.active_window() == Some(handle.into());
                let _ = send.unbounded_send((window.is_window_active(), is_reported));
            })
        })
        .unwrap();

    for (move_focus, expected) in [
        (false, &[][..]),
        (true, &[(false, false), (true, true)][..]),
    ] {
        xdotool(&["windowfocus", &id, "keydown", "F8"]).await;
        assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
        let mode = GrabMode::ASYNC;
        let grab = connection
            .grab_keyboard(false, root, x11rb::CURRENT_TIME, mode, mode)
            .unwrap()
            .reply()
            .unwrap();
        assert_eq!(grab.status, GrabStatus::SUCCESS);
        if move_focus {
            connection
                .set_input_focus(InputFocus::NONE, x11rb::NONE, x11rb::CURRENT_TIME)
                .unwrap()
                .check()
                .unwrap();
        }
        // The release goes to the client that holds the grab.
        xdotool(&["keyup", "F8"]).await;
        connection
            .ungrab_keyboard(x11rb::CURRENT_TIME)
            .unwrap()
            .check()
            .unwrap();

        press_keys(handle, &["F8"], cx).await;
        let mut event = events.next().await;
        // Skip the repeats sent before the grab.
        while event == Some(Event::Down("f8".into(), true)) {
            event = events.next().await;
        }
        // A window that kept the focus hears of the release when the grab ends.
        if !move_focus {
            assert_eq!(event, Some(Event::Up("f8".into())));
            event = events.next().await;
        }
        assert_eq!(event, Some(Event::Down("f8".into(), false)));
        assert_eq!(events.next().await, Some(Event::Up("f8".into())));
        let changes: Vec<_> = std::iter::from_fn(|| activations.try_recv().ok()).collect();
        assert_eq!(changes, expected, "focus moved: {move_focus}");
    }
}

// Many window managers, such as Openbox, don't report the focus in `_NET_WM_STATE`. The display
// has no window manager here, so nothing reports it.
#[cfg(feature = "x11")]
async fn check_attention(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    use x11rb::protocol::xproto::{ConnectionExt as _, InputFocus};

    let (connection, _) = x11rb::connect(None).unwrap();
    let id = x11_window(handle, cx).parse().unwrap();
    let request_attention = |cx: &mut AsyncApp| {
        handle
            .update(cx, |_, window, _| window.request_attention())
            .unwrap();
    };
    let is_urgent = || {
        let hints = x11rb::properties::WmHints::get(&connection, id).unwrap();
        hints.reply().unwrap().is_some_and(|hints| hints.urgent)
    };

    press_keys(handle, &["F8"], cx).await;
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("f8".into())));
    request_attention(cx);
    assert!(!is_urgent(), "a focused window has the user's attention");

    connection
        .set_input_focus(InputFocus::NONE, x11rb::NONE, x11rb::CURRENT_TIME)
        .unwrap()
        .check()
        .unwrap();
    let (send, unfocused) = oneshot::channel();
    let mut send = Some(send);
    let subscription = handle
        .update(cx, |_, window, cx| {
            cx.observe_window_activation(window, move |_, _, _| {
                if let Some(send) = send.take() {
                    let _ = send.send(());
                }
            })
        })
        .unwrap();
    unfocused.await.unwrap();
    drop(subscription);
    request_attention(cx);
    assert!(is_urgent());
    press_keys(handle, &["F8"], cx).await;
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("f8".into())));
    assert!(!is_urgent(), "the focus did not withdraw the request");
}

const TEXT: &str = "GPUI\n世界 🦀";
const PNG: &[u8] = include_bytes!("../../../../gpui/examples/image/app-icon.png");

// Another program copies or selects something, and the memory of the app's own item is free again.
#[cfg(all(target_os = "linux", feature = "x11"))]
async fn check_replaced_copy(
    handle: WindowHandle<Probe>,
    received: &mut mpsc::UnboundedReceiver<Event>,
    kind: ClipboardKind,
    cx: &mut AsyncApp,
) {
    const SIZE: usize = 64 << 20;
    let used = || {
        let status = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap();
        let line = status
            .lines()
            .find_map(|line| line.strip_prefix("Anonymous:"));
        let kib = line.unwrap().trim().trim_end_matches(" kB");
        kib.parse::<usize>().unwrap() << 10
    };
    let before = used();
    let item = ClipboardItem::new_string("x".repeat(SIZE));
    cx.update(|cx| cx.write_clipboard(kind, item));
    // By the second press, the app knows that the clipboard has a new owner: itself.
    for _ in 0..2 {
        press_keys(handle, &["F8"], cx).await;
        assert_eq!(received.next().await, Some(Event::Down("f8".into(), false)));
        assert_eq!(received.next().await, Some(Event::Up("f8".into())));
    }
    assert!(used() >= before + SIZE);
    #[allow(deprecated, reason = "`main` has a newer name for it")]
    let own = cx.update(|cx| cx.read_clipboard(kind));
    assert_eq!(own.unwrap().text().unwrap().len(), SIZE);

    // The program stays in the background to serve its copy, so it must not keep our output open.
    let selection = match kind {
        ClipboardKind::Standard => "clipboard",
        ClipboardKind::Primary => "primary",
    };
    let copy = format!("echo other | xclip -selection {selection} >/dev/null 2>&1");
    let copied = Command::new("sh").args(["-c", &copy]).status().await;
    assert!(copied.unwrap().success());
    while used() > before + SIZE / 2 {
        let pause = Duration::from_millis(10);
        cx.background_executor().timer(pause).await;
    }
}

// Ask a second client for the bytes, not GPUI's cached selection.
async fn paste(compositor: &str, target: &str) -> Vec<u8> {
    let output = if compositor == "Wayland" {
        Command::new("wl-paste")
            .args(["--no-newline", "--type", target])
            .output()
            .await
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-out", "-target", target])
            .kill_on_drop(true)
            .output()
            .await
    }
    .unwrap();
    assert!(
        output.status.success(),
        "{target}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

// Clipboard managers request all targets at once to save the clipboard of an application.
#[cfg(feature = "x11")]
async fn check_selection_requests(cx: &mut AsyncApp) {
    use std::time::Instant;
    use x11rb::{
        connection::{Connection as _, RequestConnection as _},
        protocol::{
            Event as XEvent, xfixes,
            xproto::{AtomEnum, ConnectionExt as _, CreateWindowAux, PropMode, WindowClass},
        },
        wrapper::ConnectionExt as _,
    };

    let (connection, screen) = x11rb::connect(None).unwrap();
    let window = connection.generate_id().unwrap();
    connection
        .create_window(
            0,
            window,
            connection.setup().roots[screen].root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_ONLY,
            0,
            &CreateWindowAux::new(),
        )
        .unwrap();
    let atom = |name: &str| {
        let cookie = connection.intern_atom(false, name.as_bytes()).unwrap();
        cookie.reply().unwrap().atom
    };
    let multiple = atom("MULTIPLE");
    let text = atom("UTF8_STRING");
    let image = atom("image/png");
    let timestamp = atom("TIMESTAMP");
    let targets = atom("TARGETS");
    let mut pairs = [
        image, image, text, text, timestamp, timestamp, targets, targets,
    ];
    let acquired_at = Cell::new(None);
    xfixes::query_version(&connection, 1, 0)
        .unwrap()
        .reply()
        .unwrap();
    xfixes::select_selection_input(
        &connection,
        window,
        atom("CLIPBOARD"),
        xfixes::SelectionEventMask::SET_SELECTION_OWNER,
    )
    .unwrap()
    .check()
    .unwrap();
    cx.update(|cx| {
        cx.write_clipboard(
            ClipboardKind::Standard,
            ClipboardItem::new_string(TEXT.into()),
        )
    });
    connection
        .change_property32(
            PropMode::REPLACE,
            window,
            multiple,
            atom("ATOM_PAIR"),
            &pairs,
        )
        .unwrap();
    let clipboard = atom("CLIPBOARD");
    let request = |target, property| {
        connection
            .convert_selection(window, clipboard, target, property, x11rb::CURRENT_TIME)
            .unwrap();
        connection.flush().unwrap();
        let asked = Instant::now();
        loop {
            match connection.poll_for_event().unwrap() {
                Some(XEvent::XfixesSelectionNotify(event)) => {
                    acquired_at.set(Some(event.selection_timestamp));
                }
                Some(XEvent::SelectionNotify(event)) => break event.property,
                _ => {}
            }
            assert!(asked.elapsed() < Duration::from_secs(5), "no answer");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let read = |property| {
        let cookie = connection.get_property(true, window, property, AtomEnum::ANY, 0, 1024);
        cookie.unwrap().reply().unwrap()
    };

    // Older clients omit the destination property for a single target.
    assert_eq!(request(text, x11rb::NONE), text);
    assert_eq!(read(text).value, TEXT.as_bytes());
    assert_eq!(request(image, x11rb::NONE), x11rb::NONE);

    // MULTIPLE still needs a list, even when one exists under the target's name.
    assert_eq!(request(multiple, x11rb::NONE), x11rb::NONE);
    assert_eq!(request(multiple, multiple), multiple, "the request failed");
    assert_eq!(read(text).value, TEXT.as_bytes());
    let converted = read(multiple).value32().unwrap().collect::<Vec<_>>();
    pairs[0] = x11rb::NONE;
    assert_eq!(converted, pairs);
    assert!(
        read(targets)
            .value32()
            .unwrap()
            .any(|target| target == timestamp)
    );
    let reply = read(timestamp);
    assert_eq!(reply.type_, u32::from(AtomEnum::INTEGER));
    assert_eq!(
        reply.value32().unwrap().collect::<Vec<_>>(),
        [acquired_at.get().unwrap()]
    );

    // Leave a manager's INCR request pending. A second client must still be able
    // to paste the entire selection, even when it won't fit in one X11 request.
    let oversized = TEXT.repeat(connection.maximum_request_bytes() / TEXT.len() + 1);
    cx.update(|cx| {
        cx.write_clipboard(
            ClipboardKind::Standard,
            ClipboardItem::new_string(oversized.clone()),
        )
    });
    connection
        .change_property32(
            PropMode::REPLACE,
            window,
            multiple,
            atom("ATOM_PAIR"),
            &[text, text],
        )
        .unwrap();
    assert_eq!(request(multiple, multiple), multiple);
    let header = read(text);
    assert_eq!(header.type_, atom("INCR"));
    assert_eq!(
        header.value32().unwrap().next(),
        Some(oversized.len() as u32)
    );
    let pasted = paste("X11", "UTF8_STRING").await;
    assert_eq!(pasted.len(), oversized.len());
    assert!(pasted == oversized.as_bytes());

    // Closing the first requestor mid-transfer must not stop the clipboard worker.
    drop(connection);
    cx.update(|cx| {
        cx.write_clipboard(
            ClipboardKind::Standard,
            ClipboardItem::new_string(TEXT.into()),
        )
    });
    assert_eq!(paste("X11", "UTF8_STRING").await, TEXT.as_bytes());
}

#[derive(Debug, PartialEq)]
enum Event {
    Down(String, bool),
    Up(String),
    Press(Point<i32>, usize),
    Drag(Point<i32>, bool),
    Release(Point<i32>, bool, usize),
    Scroll(Point<i32>, ScrollSource, Point<f32>),
    PreciseScroll,
}

// The text of an input method comes in the event itself, or in a property if it is long.
#[cfg(feature = "x11")]
fn check_input_method_text() {
    use crate::linux::x11::rewrite_message;
    use x11rb::{
        connection::Connection as _,
        protocol::xproto::{
            AtomEnum, ClientMessageEvent, ConnectionExt as _, CreateWindowAux, PropMode,
            WindowClass,
        },
        wrapper::ConnectionExt as _,
        xcb_ffi::XCBConnection,
    };
    use xim::{CommitData, Request, XimWrite as _};

    let (connection, screen) = XCBConnection::connect(None).unwrap();
    let root = connection.setup().roots[screen].root;
    let window = connection.generate_id().unwrap();
    let (class, aux) = (WindowClass::INPUT_ONLY, CreateWindowAux::new());
    connection
        .create_window(0, window, root, 0, 0, 1, 1, 0, class, 0, &aux)
        .unwrap();
    let atom = |name: &[u8]| {
        let cookie = connection.intern_atom(false, name).unwrap();
        cookie.reply().unwrap().atom
    };
    let (protocol, property) = (atom(b"_XIM_PROTOCOL"), atom(b"GPUI_TEST"));
    let commit = |text: &[u8]| {
        let request = Request::Commit {
            input_method_id: 1,
            input_context_id: 1,
            data: CommitData::Chars {
                commited: text.to_vec(),
                syncronous: false,
            },
        };
        let mut message = vec![0; request.size()];
        xim::write(&request, &mut message);
        message
    };
    // `xim` reads a message like this.
    let read = |event: &ClientMessageEvent| {
        let [length, property, ..] = event.data.as_data32();
        let cookie = connection.get_property(true, window, property, AtomEnum::ANY, 0, length);
        cookie.unwrap().reply().unwrap().value
    };

    let mut short = commit(b"\xe9");
    short.resize(20, 0);
    let short: [u8; 20] = short.try_into().unwrap();
    let mut event = ClientMessageEvent::new(8, window, protocol, short);
    rewrite_message(&mut event, &connection).unwrap();
    assert_eq!(read(&event), commit("\x1b%Gé\x1b%@".as_bytes()));

    let long = commit(b"vi\x1b%G\xe1\xbb\x87\x1b%@t");
    connection
        .change_property8(PropMode::APPEND, window, property, AtomEnum::STRING, &long)
        .unwrap();
    let data = [long.len() as u32, property, 0, 0, 0];
    let sent = ClientMessageEvent::new(32, window, protocol, data);
    let mut event = sent;
    rewrite_message(&mut event, &connection).unwrap();
    assert_eq!(read(&event), commit("\x1b%Gviệt\x1b%@".as_bytes()));
    assert!(read(&sent).is_empty());
}

// XInput reports fractional coordinates for xdotool's integer device pixels.
fn device_point(position: Point<Pixels>, scale: f32) -> Point<i32> {
    position.map(|v| (v.as_f32() * scale).round() as i32)
}

#[cfg(feature = "x11")]
mod contents;

struct Probe {
    focus: FocusHandle,
    events: mpsc::UnboundedSender<Event>,
    copy: Option<ClipboardItem>,
}

#[cfg(feature = "x11")]
async fn check_rapid_key_taps(cx: &mut AsyncApp) {
    use x11rb::protocol::{
        xkb::{self, ConnectionExt as _},
        xproto::{
            ConnectionExt as _, EventMask, KEY_PRESS_EVENT, KEY_RELEASE_EVENT, KeyPressEvent,
        },
    };

    if cx.update(|cx| cx.compositor_name()) != "X11" {
        return;
    }
    assert_eq!(std::env::var("GPUI_TEST_COMPOSITOR").as_deref(), Ok("X11"));
    assert_eq!(
        std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
        std::env::var("DISPLAY").unwrap()
    );

    let (connection, _) = x11rb::connect(None).unwrap();
    assert!(
        connection
            .xkb_use_extension(1, 0)
            .unwrap()
            .reply()
            .unwrap()
            .supported
    );
    let flag = xkb::PerClientFlag::DETECTABLE_AUTO_REPEAT;
    let reply = connection
        .xkb_per_client_flags(
            xkb::ID::USE_CORE_KBD.into(),
            flag,
            flag,
            xkb::BoolCtrl::default(),
            xkb::BoolCtrl::default(),
            xkb::BoolCtrl::default(),
        )
        .unwrap()
        .reply()
        .unwrap();
    if !reply.supported.contains(flag) || !reply.value.contains(flag) {
        eprintln!("X11 server did not enable detectable auto-repeat; skipping the rapid-tap test");
        return;
    }

    let (events, mut received) = mpsc::unbounded();
    let handle = open_window(cx, point(px(40.), px(40.)), move |focus| Probe {
        focus,
        events,
        copy: None,
    })
    .await;
    press_keys(handle, &["F8"], cx).await;
    assert_eq!(received.next().await, Some(Event::Down("f8".into(), false)));
    assert_eq!(received.next().await, Some(Event::Up("f8".into())));

    let window = x11_window(handle, cx).parse().unwrap();
    // Queue two taps 1 ms apart before returning to GPUI's event loop.
    for (response_type, time) in [
        (KEY_PRESS_EVENT, 100),
        (KEY_RELEASE_EVENT, 101),
        (KEY_PRESS_EVENT, 102),
        (KEY_RELEASE_EVENT, 103),
    ] {
        let key = KeyPressEvent {
            response_type,
            detail: 56, // B in the private Xvfb keymap.
            event: window,
            time,
            ..Default::default()
        };
        connection
            .send_event(false, window, EventMask::NO_EVENT, key)
            .unwrap()
            .check()
            .unwrap();
    }
    for event in [
        Event::Down("b".into(), false),
        Event::Up("b".into()),
        Event::Down("b".into(), false),
        Event::Up("b".into()),
    ] {
        assert_eq!(received.next().await, Some(event));
    }
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

impl Render for Probe {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .track_focus(&self.focus)
            .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, _, cx| {
                // Wayland needs a selection serial from a real input event.
                if let Some(item) = this.copy.take() {
                    cx.write_clipboard(ClipboardKind::Standard, item);
                }
                let _ = this
                    .events
                    .unbounded_send(Event::Down(event.keystroke.key.clone(), event.is_held));
                cx.stop_propagation();
            }))
            .on_key_up(cx.listener(|this, event: &gpui::KeyUpEvent, _, _| {
                let _ = this
                    .events
                    .unbounded_send(Event::Up(event.keystroke.key.clone()));
            }))
            .child(drag_target(self.events.clone()))
            .on_scroll(cx.listener(|this, event: &gpui::ScrollEvent, window, _| {
                let at = device_point(event.position, window.scale_factor());
                let _ = this.events.unbounded_send(match event.delta {
                    ScrollDelta::Lines(lines) => Event::Scroll(at, event.source, lines),
                    ScrollDelta::Pixels(_) | ScrollDelta::Pages(_) => Event::PreciseScroll,
                });
            }))
    }
}

/// The compositor doesn't draw what is behind an opaque window.
#[cfg(feature = "x11")]
#[test]
#[ignore = "requires a private X11 display"]
fn isolated_display_marks_opaque_windows() {
    use gpui::WindowBackgroundAppearance::{Opaque, Transparent};
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};

    run_app(Rc::new(LinuxPlatform::new(WindowingModes::all())), |cx| {
        Box::pin(async move {
            let handle = open_window(cx, point(px(40.), px(40.)), |_| gpui::EmptyView).await;
            let window = x11_window(handle, cx).parse().unwrap();
            let (connection, _) = x11rb::connect(None).unwrap();
            let property = connection
                .intern_atom(false, b"_NET_WM_OPAQUE_REGION")
                .unwrap()
                .reply()
                .unwrap()
                .atom;
            let region = || {
                let region = connection
                    .get_property(false, window, property, AtomEnum::CARDINAL, 0, 8)
                    .unwrap()
                    .reply()
                    .unwrap();
                region.value32().into_iter().flatten().collect::<Vec<_>>()
            };
            for (background, width) in [(Opaque, 360.), (Opaque, 480.), (Transparent, 480.)] {
                let size = gpui::size(px(width), px(240.));
                let expected = handle
                    .update(cx, |_, window, _| {
                        window.resize(size);
                        window.set_background_appearance(background);
                        window.refresh();
                        let size = size.to_device_pixels(window.scale_factor());
                        vec![0, 0, size.width.0 as u32, size.height.0 as u32]
                    })
                    .unwrap();
                let expected = if background == Opaque {
                    expected
                } else {
                    vec![]
                };
                for _ in 0..50 {
                    let (send, drawn) = oneshot::channel();
                    handle
                        .update(cx, |_, window, _| {
                            window.on_next_frame(move |_, _| {
                                let _ = send.send(());
                            });
                        })
                        .unwrap();
                    drawn.await.unwrap();
                    if region() == expected {
                        break;
                    }
                }
                assert_eq!(region(), expected);
            }
        })
    });
}

fn drag_target(events: mpsc::UnboundedSender<Event>) -> impl IntoElement {
    gpui::canvas(
        |bounds, window, _| window.insert_hitbox(bounds, gpui::HitboxBehavior::Normal),
        move |bounds, hitbox, window, _| {
            let presses = events.clone();
            window.on_mouse_event(move |event: &gpui::MouseDownEvent, phase, window, _| {
                if phase.bubble() && event.button == MouseButton::Left && hitbox.is_hovered(window)
                {
                    window.capture_pointer(hitbox.id);
                    let at = device_point(event.position, window.scale_factor());
                    let _ = presses.unbounded_send(Event::Press(at, event.click_count));
                }
            });
            let moves = events.clone();
            window.on_mouse_event(move |event: &gpui::MouseMoveEvent, phase, window, _| {
                if phase.bubble()
                    && event.pressed_button == Some(MouseButton::Left)
                    && !bounds.contains(&event.position)
                {
                    let _ = moves.unbounded_send(Event::Drag(
                        device_point(event.position, window.scale_factor()),
                        window.captured_hitbox().is_some(),
                    ));
                }
            });
            window.on_mouse_event(move |event: &gpui::MouseUpEvent, phase, window, _| {
                if phase.bubble() && event.button == MouseButton::Left {
                    let _ = events.unbounded_send(Event::Release(
                        device_point(event.position, window.scale_factor()),
                        window.captured_hitbox().is_some(),
                        event.click_count,
                    ));
                }
            });
        },
    )
    .size(px(96.))
}

#[cfg(feature = "x11")]
mod input_method;

async fn open_window<V: Render + 'static>(
    cx: &mut AsyncApp,
    origin: Point<Pixels>,
    build: impl FnOnce(FocusHandle) -> V + 'static,
) -> WindowHandle<V> {
    let (send, ready) = oneshot::channel();
    let options = WindowOptions {
        app_id: Some("gpui-native-test".into()),
        window_bounds: Some(gpui::WindowBounds::Windowed(gpui::Bounds::new(
            origin,
            gpui::size(px(360.), px(240.)),
        ))),
        show: true,
        focus: true,
        ..Default::default()
    };
    let handle = cx
        .open_window(options, move |window, cx| {
            let focus = cx.focus_handle();
            focus.focus(window, cx);
            // Wait until the compositor has received the first buffer.
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| {
                    let _ = send.send(());
                });
            });
            cx.new(|_| build(focus))
        })
        .await
        .unwrap();
    ready.await.unwrap();
    handle
}

// A window without a cursor of its own shows the one of the root window.
#[cfg(feature = "x11")]
async fn check_arrow_cursor(cx: &mut AsyncApp) {
    use x11rb::{
        connection::Connection as _,
        protocol::{
            xfixes::ConnectionExt as _,
            xproto::{ChangeWindowAttributesAux, ConnectionExt as _},
        },
    };

    let (connection, screen) = x11rb::connect(None).unwrap();
    connection
        .xfixes_query_version(5, 0)
        .unwrap()
        .reply()
        .unwrap();
    let shown_cursor = || {
        let reply = connection.xfixes_get_cursor_image().unwrap().reply();
        reply.unwrap().cursor_image
    };
    let root = connection.setup().roots[screen].root;
    let (font, cursor) = (
        connection.generate_id().unwrap(),
        connection.generate_id().unwrap(),
    );
    connection.open_font(font, b"cursor").unwrap();
    // The glyph of `XC_watch` and its mask.
    connection
        .create_glyph_cursor(
            cursor, font, font, 150, 151, 0, 0, 0, 0xffff, 0xffff, 0xffff,
        )
        .unwrap();
    let set_root_cursor = |cursor| {
        connection
            .change_window_attributes(root, &ChangeWindowAttributesAux::new().cursor(cursor))
            .unwrap()
            .check()
            .unwrap();
    };
    set_root_cursor(cursor);
    let status = Command::new("xdotool")
        .args(["mousemove", "600", "400"])
        .status()
        .await
        .unwrap();
    assert!(status.success());
    let root_cursor = shown_cursor();

    let handle = open_window(cx, point(px(440.), px(320.)), |_| gpui::EmptyView).await;
    let mut frames = 0;
    // The cursor is set with a frame that is drawn after the pointer entered the window.
    while frames < 3 {
        let (send, frame) = oneshot::channel();
        handle
            .update(cx, |_, window, _| {
                frames += usize::from(window.is_window_hovered());
                window.on_next_frame(move |_, _| {
                    let _ = send.send(());
                });
            })
            .unwrap();
        frame.await.unwrap();
    }
    assert!(shown_cursor() != root_cursor, "shows the root cursor");
    set_root_cursor(x11rb::NONE);
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

async fn check_pointer(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    let scale = handle
        .update(cx, |_, window, _| window.scale_factor())
        .unwrap();
    let position = device_point(point(px(64.), px(80.)), scale);
    let end = device_point(point(px(160.), px(120.)), scale);
    let id = x11_window(handle, cx);
    // Click at the same local position in a different window before starting the drag.
    let other = open_window(cx, point(px(440.), px(320.)), |_| gpui::EmptyView).await;
    let other_id = x11_window(other, cx);
    let status = Command::new("xdotool")
        .args([
            "mousemove",
            "--window",
            &other_id,
            &position.x.to_string(),
            &position.y.to_string(),
        ])
        .args(["mousedown", "1", "mouseup", "1"])
        .args([
            "mousemove",
            "--window",
            &id,
            &position.x.to_string(),
            &position.y.to_string(),
        ])
        .args(["mousedown", "1"])
        .args([
            "mousemove",
            "--window",
            &id,
            &end.x.to_string(),
            &end.y.to_string(),
        ])
        .args(["mouseup", "1"])
        .args(["click", "4", "click", "5", "click", "6", "click", "7"])
        .args(["keydown", "shift", "click", "4", "click", "6", "click", "7"])
        .args(["keyup", "shift"])
        .status()
        .await
        .unwrap();
    assert!(status.success());
    assert_eq!(events.next().await, Some(Event::Press(position, 1)));
    assert_eq!(events.next().await, Some(Event::Drag(end, true)));
    assert_eq!(events.next().await, Some(Event::Release(end, true, 1)));
    other
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
    assert!(
        handle
            .update(cx, |_, window, _| window.captured_hitbox().is_none())
            .unwrap()
    );
    let lines = super::SCROLL_LINES;
    for delta in [
        point(0., lines),
        point(0., -lines),
        point(lines, 0.),
        point(-lines, 0.),
        // With Shift held.
        point(lines, 0.),
        point(lines, 0.),
        point(-lines, 0.),
    ] {
        assert_eq!(
            events.next().await,
            Some(Event::Scroll(end, ScrollSource::Pointer, delta))
        );
    }
}

// A window does not hear that the pointer crosses it while another client grabs the pointer, or
// while a button that was pressed elsewhere is held.
#[cfg(feature = "x11")]
async fn check_pointer_grab(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    use x11rb::{
        connection::Connection as _,
        protocol::{
            xinput::{self, ConnectionExt as _, GrabOwner, XIEventMask},
            xproto::{ConnectionExt as _, CreateWindowAux, GrabMode, GrabStatus, WindowClass},
        },
    };

    let (send, mut other_events) = mpsc::unbounded();
    let other = open_window(cx, point(px(440.), px(40.)), move |focus| Probe {
        focus,
        events: send,
        copy: None,
    })
    .await;
    let xdotool = async |args: &[&str]| {
        let status = Command::new("xdotool").args(args).status().await.unwrap();
        assert!(status.success());
    };
    let ids = [handle, other].map(|handle| x11_window(handle, cx));
    let hovered = |cx: &mut AsyncApp| {
        [handle, other].map(|handle| {
            handle
                .update(cx, |_, window, _| window.is_window_hovered())
                .unwrap()
        })
    };

    xdotool(&["mousemove", "--window", &ids[0], "99", "99"]).await;
    press_keys(handle, &["F8"], cx).await;
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("f8".into())));
    assert_eq!(hovered(cx), [true, false]);

    let (connection, screen) = x11rb::connect(None).unwrap();
    let root = connection.setup().roots[screen].root;
    connection
        .xinput_xi_query_version(2, 0)
        .unwrap()
        .reply()
        .unwrap();
    // The ID of the first master pointer, which `xdotool` moves.
    const POINTER: u16 = 2;
    let grab = connection
        .xinput_xi_grab_device(
            root,
            x11rb::CURRENT_TIME,
            x11rb::NONE,
            POINTER,
            GrabMode::ASYNC,
            GrabMode::ASYNC,
            GrabOwner::NO_OWNER,
            &[0],
        )
        .unwrap()
        .reply()
        .unwrap();
    assert_eq!(grab.status, GrabStatus::SUCCESS);
    xdotool(&["mousemove", "--window", &ids[1], "99", "99"]).await;
    connection
        .xinput_xi_ungrab_device(x11rb::CURRENT_TIME, POINTER)
        .unwrap()
        .check()
        .unwrap();
    press_keys(other, &["F8"], cx).await;
    assert_eq!(
        other_events.next().await,
        Some(Event::Down("f8".into(), false))
    );
    assert_eq!(hovered(cx), [false, true]);

    // Press a button in a window of another client and release it over a GPUI window.
    let source = connection.generate_id().unwrap();
    connection
        .create_window(
            x11rb::COPY_DEPTH_FROM_PARENT,
            source,
            root,
            440,
            320,
            200,
            200,
            0,
            WindowClass::INPUT_OUTPUT,
            x11rb::COPY_FROM_PARENT,
            &CreateWindowAux::new(),
        )
        .unwrap();
    connection
        .xinput_xi_select_events(
            source,
            &[xinput::EventMask {
                deviceid: POINTER,
                mask: vec![XIEventMask::BUTTON_PRESS],
            }],
        )
        .unwrap();
    connection.map_window(source).unwrap().check().unwrap();
    let source = source.to_string();
    xdotool(&["mousemove", "--window", &source, "99", "99"]).await;
    xdotool(&["mousedown", "1"]).await;
    xdotool(&["mousemove", "--window", &ids[0], "99", "99"]).await;
    xdotool(&["mouseup", "1"]).await;
    press_keys(handle, &["F8"], cx).await;
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
    assert_eq!(hovered(cx), [true, false]);

    other
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

// The server sends no event for the pointer when a window manager moves the window under it.
#[cfg(feature = "x11")]
async fn check_pointer_in_moved_window(cx: &mut AsyncApp) {
    struct Moves(mpsc::UnboundedSender<(Point<Pixels>, Option<MouseButton>)>);

    impl Render for Moves {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let moves = self.0.clone();
            div().size_full().on_mouse_move(move |event, _, _| {
                let _ = moves.unbounded_send((event.position, event.pressed_button));
            })
        }
    }

    let (send, moves) = mpsc::unbounded();
    // The pointer enters the window with a move, and both have its position.
    let mut last = None;
    let mut moves = moves
        .filter(move |position| std::future::ready(last.replace(*position) != Some(*position)));
    let handle = open_window(cx, point(px(440.), px(40.)), |_| Moves(send)).await;
    let id = x11_window(handle, cx);
    let steps: [(String, &[(f32, f32, Option<MouseButton>)]); 3] = [
        (
            format!("mousemove --window {id} 100 100"),
            &[(100., 100., None)],
        ),
        (
            format!("windowmove --relative {id} 40 20 mousemove --window {id} 110 100"),
            &[(60., 80., None), (110., 100., None)],
        ),
        (
            format!("mousedown 1 windowmove --relative {id} 40 20"),
            &[(70., 80., Some(MouseButton::Left))],
        ),
    ];
    for (arguments, expected) in steps {
        let xdotool = Command::new("xdotool").args(arguments.split(' ')).status();
        assert!(xdotool.await.unwrap().success());
        for &(x, y, pressed_button) in expected {
            let expected = (point(px(x), px(y)), pressed_button);
            assert_eq!(moves.next().await, Some(expected));
        }
    }
    let release = Command::new("xdotool").args(["mouseup", "1"]).status();
    assert!(release.await.unwrap().success());
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

struct CountRenders(Rc<Cell<usize>>);

impl Render for CountRenders {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.0.set(self.0.get() + 1);
        div().size_full()
    }
}

// The desktop's settings change the scale and the mouse cursor while the app runs.
#[cfg(feature = "x11")]
async fn check_desktop_settings(first: WindowHandle<Probe>, cx: &mut AsyncApp) {
    use x11rb::{
        connection::Connection as _,
        properties::WmSizeHints,
        protocol::{
            shape,
            xfixes::ConnectionExt as _,
            xproto::{AtomEnum, ConnectionExt as _, PropMode},
        },
        wrapper::ConnectionExt as _,
    };

    let bounds = |x, y, width, height| {
        gpui::Bounds::new(point(px(x), px(y)), gpui::size(px(width), px(height)))
    };
    let (connection, _) = x11rb::connect(None).unwrap();
    let root = connection.setup().roots[0].root;
    let set_resources = |resources: &str| {
        let (property, kind) = (AtomEnum::RESOURCE_MANAGER, AtomEnum::STRING);
        let bytes = resources.as_bytes();
        connection
            .change_property8(PropMode::REPLACE, root, property, kind, bytes)
            .unwrap()
            .check()
            .unwrap();
    };
    let open_limited = async |cx: &mut AsyncApp| {
        let options = WindowOptions {
            window_bounds: Some(gpui::WindowBounds::Windowed(bounds(440., 40., 200., 100.))),
            window_min_size: Some(gpui::size(px(120.), px(80.))),
            focus: false,
            ..Default::default()
        };
        let window = cx.open_window(options, |_, cx| cx.new(|_| Clickable));
        window.await.unwrap()
    };
    // The size on the screen and the smallest size that the window manager allows.
    let device_sizes = |id: &str| {
        let id = id.parse().unwrap();
        let size = connection.get_geometry(id).unwrap().reply().unwrap();
        let hints = WmSizeHints::get_normal_hints(&connection, id).unwrap();
        let hints = hints.reply().unwrap().unwrap();
        ((size.width, size.height), hints.min_size)
    };
    let input_region = |id: &str| {
        let id = id.parse().unwrap();
        let shape = shape::get_rectangles(&connection, id, shape::SK::INPUT).unwrap();
        let input = shape.reply().unwrap().rectangles[0];
        (input.x, input.y, input.width, input.height)
    };
    let atom = |name: &[u8]| {
        let cookie = connection.intern_atom(false, name).unwrap();
        cookie.reply().unwrap().atom
    };
    let values = |id: &str, property: &[u8]| {
        let (id, property) = (id.parse().unwrap(), atom(property));
        let cookie = connection.get_property(false, id, property, AtomEnum::ANY, 0, 4);
        let reply = cookie.unwrap().reply().unwrap();
        reply.value32().unwrap().collect::<Vec<_>>()
    };
    // The app sets the inset once, and all that depends on it follows the scale.
    let check_client_inset = |inset: u32, blurred: [u32; 4], cx: &mut AsyncApp| {
        let id = x11_window(first, cx);
        assert_eq!(values(&id, b"_GTK_FRAME_EXTENTS"), [inset; 4]);
        assert_eq!(values(&id, b"_KDE_NET_WM_BLUR_BEHIND_REGION"), blurred);
        let bounds = first.update(cx, |_, window, _| {
            (window.bounds(), window.inner_window_bounds().get_bounds())
        });
        let (outer, inner) = bounds.unwrap();
        assert_eq!(inner, outer.inset(px(10.)));
    };

    let second = open_limited(cx).await;
    let (first_id, second_id) = (x11_window(first, cx), x11_window(second, cx));
    let (send, mut changes) = mpsc::unbounded();
    observe_scale(0, first, send.clone(), cx);
    observe_scale(1, second, send, cx);
    let set_region = |region: Option<&[gpui::Bounds<Pixels>]>, cx: &mut AsyncApp| {
        let set = first.update(cx, |_, window, _| window.set_input_region(region));
        set.unwrap();
    };
    set_region(Some(&[bounds(12., 8., 80., 40.)]), cx);
    first
        .update(cx, |_, window, _| {
            window.set_background_appearance(gpui::WindowBackgroundAppearance::Blurred);
            window.set_client_inset(px(10.));
        })
        .unwrap();
    check_client_inset(10, [10, 10, 340, 220], cx);
    let (send, mut displays) = mpsc::unbounded();
    let _observer = cx.update(|cx| {
        cx.observe_displays(move |_, _| {
            let _ = send.unbounded_send(());
        })
    });

    set_resources("Xft.dpi:\t192\n");
    let halved = [bounds(20., 20., 360., 240.), bounds(220., 20., 200., 100.)];
    settle(&mut changes, 2., halved).await;
    assert_eq!(device_sizes(&first_id), ((720, 480), None));
    assert_eq!(device_sizes(&second_id), ((400, 200), Some((240, 160))));
    check_client_inset(20, [20, 20, 680, 440], cx);
    next_frames(first, 2, cx).await;
    assert_eq!(input_region(&first_id), (24, 16, 160, 80));
    displays.next().await.unwrap();
    let display = cx.update(|cx| cx.displays()[0].bounds());
    assert_eq!(display.size, gpui::size(px(512.), px(384.)));
    let third = open_limited(cx).await;
    let third_id = x11_window(third, cx);
    assert_eq!(device_sizes(&third_id), ((400, 200), Some((240, 160))));
    third
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();

    // The same scale again, as after a change of another setting, tells the windows nothing.
    set_resources("Xft.dpi:\t192\nXft.antialias:\t1\n");
    next_frames(first, 2, cx).await;
    assert!(changes.try_recv().is_err());
    set_resources("Xft.dpi:\t144\n");
    let (x, y) = (440. / 1.5, 40. / 1.5);
    let smaller = [bounds(y, y, 360., 240.), bounds(x, y, 200., 100.)];
    settle(&mut changes, 1.5, smaller).await;
    assert_eq!(device_sizes(&first_id), ((540, 360), None));
    assert_eq!(device_sizes(&second_id), ((300, 150), Some((180, 120))));
    check_client_inset(15, [15, 15, 510, 330], cx);

    // The window manager decides the size of a fullscreen window, so its logical size changes.
    let state = atom(b"_NET_WM_STATE");
    let fullscreen = atom(b"_NET_WM_STATE_FULLSCREEN");
    let id = second_id.parse().unwrap();
    connection
        .change_property32(PropMode::REPLACE, id, state, AtomEnum::ATOM, &[fullscreen])
        .unwrap()
        .check()
        .unwrap();
    let is_fullscreen = |cx: &mut AsyncApp| {
        let state = second.update(cx, |_, window, _| window.is_fullscreen());
        state.unwrap()
    };
    while !is_fullscreen(cx) {
        next_frames(second, 1, cx).await;
    }
    while changes.try_recv().is_ok() {}
    set_resources("Xft.dpi:\t96\n");
    let original = [bounds(40., 40., 360., 240.), bounds(440., 40., 300., 150.)];
    settle(&mut changes, 1., original).await;
    assert_eq!(device_sizes(&first_id), ((360, 240), None));
    assert_eq!(device_sizes(&second_id), ((300, 150), Some((120, 80))));
    check_client_inset(10, [10, 10, 340, 220], cx);
    // Without fullscreen, it is at the same place on the screen again.
    let restored = second.update(cx, |_, window, _| window.window_bounds());
    let same_place = bounds(440., 40., 200., 100.);
    assert_eq!(
        restored.unwrap(),
        gpui::WindowBounds::Fullscreen(same_place)
    );
    next_frames(first, 2, cx).await;
    assert_eq!(input_region(&first_id), (12, 8, 80, 40));
    set_region(None, cx);
    first
        .update(cx, |_, window, _| {
            window.set_client_inset(px(0.));
            window.set_background_appearance(gpui::WindowBackgroundAppearance::Opaque);
        })
        .unwrap();

    // Each loaded cursor has its own serial number, also without an installed cursor theme.
    connection.xfixes_query_version(5, 0).unwrap();
    let mut x = 500;
    let mut move_pointer = async |cx: &mut AsyncApp| {
        x ^= 1;
        connection
            .warp_pointer(x11rb::NONE, root, 0, 0, 0, 0, x, 80)
            .unwrap()
            .check()
            .unwrap();
        next_frames(second, 2, cx).await;
        let cursor = connection.xfixes_get_cursor_image().unwrap().reply();
        cursor.unwrap().cursor_serial
    };
    let is_hovered = |cx: &mut AsyncApp| {
        let hovered = second.update(cx, |_, window, _| window.is_window_hovered());
        hovered.unwrap()
    };
    while !is_hovered(cx) {
        move_pointer(cx).await;
    }
    let mut shown = move_pointer(cx).await;
    for resources in [
        "Xcursor.size:\t48\n",
        "Xcursor.size:\t48\nXcursor.theme:\tother\n",
    ] {
        set_resources(resources);
        let previous = shown;
        for _ in 0..60 {
            shown = move_pointer(cx).await;
            if shown != previous {
                break;
            }
        }
        assert_ne!(shown, previous, "the old cursor with {resources:?}");
    }
    set_resources("Xcursor.size:\t48\nXcursor.theme:\tother\nXft.antialias:\t1\n");
    for _ in 0..3 {
        assert_eq!(move_pointer(cx).await, shown);
    }

    connection
        .delete_property(root, AtomEnum::RESOURCE_MANAGER.into())
        .unwrap()
        .check()
        .unwrap();
    second
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

#[cfg(feature = "x11")]
struct Clickable;

#[cfg(feature = "x11")]
impl Render for Clickable {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().cursor_pointer()
    }
}

#[cfg(feature = "x11")]
type Change = (usize, f32, gpui::Bounds<Pixels>);

#[cfg(feature = "x11")]
fn observe_scale<V: Render + 'static>(
    index: usize,
    window: WindowHandle<V>,
    changes: mpsc::UnboundedSender<Change>,
    cx: &mut AsyncApp,
) {
    let subscribe = window.update(cx, |_, window, cx| {
        cx.observe_window_bounds(window, move |_, window, _| {
            let _ = changes.unbounded_send((index, window.scale_factor(), window.bounds()));
        })
        .detach();
    });
    subscribe.unwrap();
}

// Waits until both windows have these bounds. Until then they report only the new scale.
#[cfg(feature = "x11")]
async fn settle(
    changes: &mut mpsc::UnboundedReceiver<Change>,
    scale: f32,
    expected: [gpui::Bounds<Pixels>; 2],
) {
    let mut current = [None; 2];
    while current != expected.map(Some) {
        let (window, reported, bounds) = changes.next().await.unwrap();
        assert_eq!(reported, scale);
        current[window] = Some(bounds);
    }
}

#[cfg(feature = "x11")]
async fn next_frames<V: Render + 'static>(
    window: WindowHandle<V>,
    count: usize,
    cx: &mut AsyncApp,
) {
    for _ in 0..count {
        let (send, frame) = oneshot::channel();
        let request = window.update(cx, |_, window, _| {
            window.on_next_frame(move |_, _| {
                let _ = send.send(());
            });
        });
        request.unwrap();
        frame.await.unwrap();
    }
}

// Simulate a compositing window manager that keeps minimized windows mapped.
async fn check_minimize_without_unmapping(cx: &mut AsyncApp) {
    use WindowVisibility::{Hidden, Visible};

    let renders = Rc::new(Cell::new(0));
    let handle = open_window(cx, point(px(440.), px(40.)), {
        let renders = renders.clone();
        move |_| CountRenders(renders)
    })
    .await;
    let id = x11_window(handle, cx);
    let (send, mut changes) = mpsc::unbounded();
    let _subscription = handle
        .update(cx, |_, window, _| {
            window.observe_window_visibility(move |state, _, _| {
                let _ = send.unbounded_send(state);
            })
        })
        .unwrap();

    let set_state = async |args: &[&str]| {
        let status = Command::new("xprop")
            .args(["-id", &id, "-f", "_NET_WM_STATE", "32a"])
            .args(args)
            .status()
            .await
            .unwrap();
        assert!(status.success());
    };
    set_state(&["-set", "_NET_WM_STATE", "_NET_WM_STATE_HIDDEN"]).await;
    assert_eq!(changes.next().await, Some(Hidden));

    let (send, next_frame) = oneshot::channel();
    handle
        .update(cx, |_, window, _| {
            window.on_next_frame(move |window, _| {
                let visibility = window.visibility();
                let before = renders.get();
                window.on_next_frame(move |_, _| {
                    let _ = send.send((visibility, before, renders.get()));
                });
            });
        })
        .unwrap();

    // Remapping sends Expose before the window manager clears the hidden state.
    let status = Command::new("xdotool")
        .args(["windowunmap", "--sync", &id, "windowmap", "--sync", &id])
        .status()
        .await
        .unwrap();
    assert!(status.success());

    // Wait for a later MapNotify on the same connection so GPUI processes
    // the Expose while still hidden. Keep the windows apart so neither is
    // obscured.
    let other = open_window(cx, point(px(440.), px(320.)), |_| gpui::EmptyView).await;
    assert!(changes.try_recv().is_err(), "remapping ended minimization");

    set_state(&["-remove", "_NET_WM_STATE"]).await;
    assert_eq!(changes.next().await, Some(Visible));
    let (visibility, before, after) = next_frame.await.unwrap();
    assert_eq!(visibility, Visible, "received a frame while minimized");
    assert!(after > before, "did not repaint after a hidden Expose");
    for window in [gpui::AnyWindowHandle::from(handle), other.into()] {
        window
            .update(cx, |_, window, _| window.remove_window())
            .unwrap();
    }
}

// Offer the clipboard in segments, as an owner does with data too large to send at once.
#[cfg(feature = "x11")]
async fn check_incremental_paste(cx: &mut AsyncApp) {
    use x11rb::{
        connection::Connection as _,
        protocol::{
            Event as XEvent,
            xproto::{
                AtomEnum, ChangeWindowAttributesAux, ConnectionExt as _, CreateWindowAux,
                EventMask, PropMode, Property, SELECTION_NOTIFY_EVENT, SelectionNotifyEvent,
                WindowClass,
            },
        },
        wrapper::ConnectionExt as _,
    };

    let (connection, screen) = x11rb::connect(None).unwrap();
    let window = connection.generate_id().unwrap();
    connection
        .create_window(
            0,
            window,
            connection.setup().roots[screen].root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_ONLY,
            0,
            &CreateWindowAux::new(),
        )
        .unwrap();
    let atom = |name: &str| {
        let cookie = connection.intern_atom(false, name.as_bytes()).unwrap();
        cookie.reply().unwrap().atom
    };
    let targets = atom("TARGETS");
    let text = atom("UTF8_STRING");
    let incr = atom("INCR");
    connection
        .set_selection_owner(window, atom("CLIPBOARD"), x11rb::CURRENT_TIME)
        .unwrap()
        .check()
        .unwrap();

    let owner = cx.background_executor().spawn(async move {
        let mut segments = [&b"first "[..], b"second", b""].into_iter();
        let mut transfer = None;
        loop {
            match connection.wait_for_event().unwrap() {
                XEvent::SelectionRequest(request) => {
                    let (requestor, property) = (request.requestor, request.property);
                    if request.target == targets {
                        connection
                            .change_property32(
                                PropMode::REPLACE,
                                requestor,
                                property,
                                AtomEnum::ATOM,
                                &[targets, text],
                            )
                            .unwrap();
                    } else {
                        // The requestor deletes the property to ask for each segment.
                        connection
                            .change_window_attributes(
                                requestor,
                                &ChangeWindowAttributesAux::new()
                                    .event_mask(EventMask::PROPERTY_CHANGE),
                            )
                            .unwrap();
                        connection
                            .change_property32(PropMode::REPLACE, requestor, property, incr, &[0])
                            .unwrap();
                        transfer = Some((requestor, property));
                    }
                    let notify = SelectionNotifyEvent {
                        response_type: SELECTION_NOTIFY_EVENT,
                        sequence: request.sequence,
                        time: request.time,
                        requestor,
                        selection: request.selection,
                        target: request.target,
                        property,
                    };
                    connection
                        .send_event(false, requestor, EventMask::NO_EVENT, notify)
                        .unwrap();
                }
                XEvent::PropertyNotify(event)
                    if event.state == Property::DELETE
                        && transfer == Some((event.window, event.atom)) =>
                {
                    let Some(segment) = segments.next() else {
                        break;
                    };
                    // The pause between segments is the behavior under test.
                    std::thread::sleep(Duration::from_millis(100));
                    // Wait for the server, so that closing cannot discard the last segment.
                    connection
                        .change_property8(
                            PropMode::REPLACE,
                            event.window,
                            event.atom,
                            text,
                            segment,
                        )
                        .unwrap()
                        .check()
                        .unwrap();
                    if segment.is_empty() {
                        break;
                    }
                }
                _ => {}
            }
            connection.flush().unwrap();
        }
    });

    let pasted = cx.update(|cx| cx.read_clipboard(ClipboardKind::Standard));
    assert_eq!(
        pasted.and_then(|item| item.text()).as_deref(),
        Some("first second")
    );
    owner.await;
}

gpui::actions!(display_tests, [ShiftedOne, ShiftedTwo]);

struct ShiftedDigits {
    focus: FocusHandle,
    pressed: mpsc::UnboundedSender<u32>,
}

impl Render for ShiftedDigits {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .track_focus(&self.focus)
            .on_action(cx.listener(|this, _: &ShiftedOne, _, _| {
                let _ = this.pressed.unbounded_send(1);
            }))
            .on_action(cx.listener(|this, _: &ShiftedTwo, _, _| {
                let _ = this.pressed.unbounded_send(2);
            }))
    }
}

async fn check_shifted_digit_bindings(cx: &mut AsyncApp) {
    fn load_bindings(cx: &mut App) {
        cx.clear_key_bindings();
        let one = KeyBinding::load("alt-shift-1", Box::new(ShiftedOne), None, false, None, cx);
        let two = KeyBinding::load("ctrl-shift-2", Box::new(ShiftedTwo), None, false, None, cx);
        cx.bind_keys([one.unwrap(), two.unwrap()]);
    }

    let (layout_changed, mut layouts) = mpsc::unbounded();
    let _reload = cx.update(|cx| {
        load_bindings(cx);
        cx.on_keyboard_layout_change(move |cx| {
            load_bindings(cx);
            let _ = layout_changed.unbounded_send(cx.keyboard_layout().name().to_owned());
        })
    });
    let (send, mut pressed) = mpsc::unbounded();
    let handle = open_window(cx, point(px(40.), px(40.)), move |focus| ShiftedDigits {
        focus,
        pressed: send,
    })
    .await;

    // wtype uploads a new keymap each time, so on Wayland every press also
    // needs the mapper of the new keymap.
    press_keys(handle, &["alt+shift+1"], cx).await;
    assert_eq!(pressed.next().await, Some(1));
    press_keys(handle, &["ctrl+shift+2"], cx).await;
    assert_eq!(pressed.next().await, Some(2));

    if cx.update(|cx| cx.compositor_name() == "X11") {
        // Shift+2 types `@` on the US layout and `"` on the German one.
        for (layout, variant, name) in [("de", "", "German"), ("us", "intl", "English")] {
            let status = Command::new("setxkbmap")
                .args(["-layout", layout, "-variant", variant])
                .status()
                .await
                .unwrap();
            assert!(status.success());
            while !layouts.next().await.unwrap().starts_with(name) {}
            press_keys(handle, &["ctrl+shift+2"], cx).await;
            assert_eq!(pressed.next().await, Some(2), "{layout}");
        }
    }
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

fn x11_window<V: gpui::Render + 'static>(handle: WindowHandle<V>, cx: &mut AsyncApp) -> String {
    handle
        .update(cx, |_, window, _| {
            let RawWindowHandle::Xcb(raw) =
                HasWindowHandle::window_handle(window).unwrap().as_raw()
            else {
                panic!("expected an XCB window");
            };
            raw.window.to_string()
        })
        .unwrap()
}

// Translate xdotool's `alt+shift+1` into holding, pressing and releasing.
fn wtype_args(keys: &str) -> Vec<&str> {
    let mut modifiers: Vec<_> = keys.split('+').collect();
    let key = modifiers.pop().unwrap();
    let hold = modifiers.iter().flat_map(|modifier| ["-M", *modifier]);
    let release = modifiers.iter().flat_map(|modifier| ["-m", *modifier]);
    hold.chain(["-k", key]).chain(release).collect()
}

/// Waits until the window is active or not, and returns whether that was a change. Fails if the
/// window closes.
async fn activation_changes_to<V: gpui::Render + 'static>(
    handle: WindowHandle<V>,
    active: bool,
    cx: &mut AsyncApp,
) -> anyhow::Result<bool> {
    let (send, changed) = futures::channel::oneshot::channel();
    let subscription = handle.update(cx, |_, window, cx| {
        if window.is_window_active() == active {
            return None;
        }
        let mut send = Some(send);
        Some(cx.observe_window_activation(window, move |_, window, _| {
            if window.is_window_active() == active
                && let Some(send) = send.take()
            {
                let _ = send.send(());
            }
        }))
    })?;
    let Some(_subscription) = subscription else {
        return Ok(false);
    };
    changed.await?;
    Ok(true)
}

async fn press_keys<V: gpui::Render + 'static>(
    handle: WindowHandle<V>,
    keys: &[&str],
    cx: &mut AsyncApp,
) {
    let status = if cx.update(|cx| cx.compositor_name() == "Wayland") {
        // A headless seat can have no keyboard until wtype creates one. Its
        // stdin command blocks after uploading the keymap. Close the pipe to
        // send keys only once the compositor has focused our window.
        let mut keyboard = Command::new("wtype")
            .arg("-")
            .args(keys.iter().flat_map(|key| wtype_args(key)))
            .stdin(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let brings_focus = activation_changes_to(handle, true, cx).await.unwrap();
        drop(keyboard.stdin.take());
        let status = keyboard.status().await;
        if brings_focus {
            // The seat loses its keyboard with wtype. The next keys would be lost
            // too if they were sent while the window still counts as active.
            activation_changes_to(handle, false, cx).await.ok();
        }
        status
    } else {
        Command::new("xdotool")
            .args(["windowfocus", &x11_window(handle, cx), "key"])
            .args(keys)
            .status()
            .await
    };
    assert!(status.unwrap().success());
}

#[cfg(feature = "x11")]
#[test]
#[ignore = "requires a private X11 display"]
fn x11_initial_window_position_hints() {
    use gpui::{Bounds, Empty, WindowBounds, size};
    use x11rb::{
        properties::{WmSizeHints, WmSizeHintsSpecification},
        protocol::xproto::Gravity,
    };

    assert_eq!(
        std::env::var("GPUI_TEST_ISOLATED_DISPLAY").ok(),
        Some(std::env::var("DISPLAY").unwrap()),
    );

    run_app(Rc::new(LinuxPlatform::new(WindowingModes::X11)), |cx| {
        Box::pin(async move {
            let (connection, _) = x11rb::connect(None).unwrap();
            let origin = point(px(310.), px(240.));
            let bounds = Bounds::new(origin, size(px(360.), px(240.)));
            let min_size = size(px(140.), px(110.));
            let mut maximum_sizes = Vec::new();

            for window_bounds in [
                None,
                Some(WindowBounds::Windowed(bounds)),
                Some(WindowBounds::Maximized(bounds)),
                Some(WindowBounds::Fullscreen(bounds)),
            ] {
                let window = cx
                    .open_window(
                        WindowOptions {
                            window_bounds,
                            window_min_size: Some(min_size),
                            focus: false,
                            ..Default::default()
                        },
                        |_, cx| cx.new(|_| Empty),
                    )
                    .await
                    .unwrap();
                let id = x11_window(window, cx).parse().unwrap();
                let scale = window
                    .update(cx, |_, window, _| window.scale_factor())
                    .unwrap();
                let hints = WmSizeHints::get_normal_hints(&connection, id)
                    .unwrap()
                    .reply()
                    .unwrap()
                    .unwrap();

                let actual_position = hints.position.map(|(specification, x, y)| {
                    assert!(matches!(
                        specification,
                        WmSizeHintsSpecification::ProgramSpecified
                    ));
                    (x, y)
                });
                let expected_position = window_bounds.map(|_| {
                    let origin = bounds.to_device_pixels(scale).origin;
                    (origin.x.0, origin.y.0)
                });
                assert_eq!(actual_position, expected_position);
                assert_eq!(hints.win_gravity, window_bounds.map(|_| Gravity::STATIC));
                let min_size = min_size.to_device_pixels(scale);
                assert_eq!(hints.min_size, Some((min_size.width.0, min_size.height.0)));
                assert!(hints.max_size.is_some());
                maximum_sizes.push(hints.max_size);
            }
            assert_eq!(maximum_sizes, [maximum_sizes[0]; 4]);
        })
    });
}

fn check_selection(cx: &AsyncApp) {
    cx.update(|cx| {
        let text = "héllo\n世界 🦀";
        for item in [
            ClipboardItem::new_string_with_json_metadata(text.into(), vec![3, 4]),
            // Same text, so a stale metadata hash would still match.
            ClipboardItem::new_string(text.into()),
            ClipboardItem::new_string(String::new()),
            ClipboardItem::new_string("replacement".into()),
        ] {
            cx.write_clipboard(ClipboardKind::Standard, item.clone());
            assert_eq!(cx.read_clipboard(ClipboardKind::Standard), Some(item));
        }

        let item = ClipboardItem::new_string_with_json_metadata(text.into(), vec![3, 4]);
        cx.write_clipboard(ClipboardKind::Primary, item.clone());
        assert_eq!(cx.read_clipboard(ClipboardKind::Primary), Some(item));

        let image = Image::from_bytes(ImageFormat::PNG, PNG.to_vec());
        cx.write_clipboard(
            ClipboardKind::Standard,
            ClipboardItem::new_string("before".into()),
        );
        cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_image(&image));
        let result = cx
            .read_clipboard(ClipboardKind::Standard)
            .expect("missing clipboard image");
        let [gpui::ClipboardEntry::Image(actual)] = result.entries() else {
            panic!("expected only an image");
        };
        assert_eq!(actual.format, image.format);
        assert!(actual.bytes().starts_with(image.bytes()));
        let after = ClipboardItem::new_string("after".into());
        cx.write_clipboard(ClipboardKind::Standard, after.clone());
        assert_eq!(cx.read_clipboard(ClipboardKind::Standard), Some(after));

        let paths = ["/one file.txt", "/資料/two.txt"];
        let item = ClipboardItem {
            entries: vec![
                gpui::ClipboardEntry::ExternalPaths(gpui::ExternalPaths(
                    paths.iter().map(std::path::PathBuf::from).collect(),
                )),
                paths.join("\n").into(),
            ],
        };
        cx.write_clipboard(ClipboardKind::Standard, item.clone());
        assert_eq!(cx.read_clipboard(ClipboardKind::Standard), Some(item));
    });
}

#[cfg(feature = "x11")]
#[test]
#[ignore = "requires an isolated X11 display"]
fn isolated_display_x11_text_follows_the_xft_resources() {
    use gpui::{FontId, Platform as _, PlatformTextSystem, TextRenderingMode, px};

    thread_local! {
        static TEXT_SYSTEM: std::cell::RefCell<Option<std::sync::Arc<dyn PlatformTextSystem>>> =
            const { std::cell::RefCell::new(None) };
    }

    assert_eq!(std::env::var("GPUI_TEST_COMPOSITOR").as_deref(), Ok("X11"));
    assert_eq!(
        std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
        std::env::var("DISPLAY").unwrap()
    );
    // What `xrdb -merge` does, which the machine of a test may not have.
    fn set_resources(resources: &str) {
        use x11rb::{
            connection::Connection as _,
            protocol::xproto::{AtomEnum, PropMode},
            wrapper::ConnectionExt as _,
        };

        let (connection, screen) = x11rb::connect(None).unwrap();
        let root = connection.setup().roots[screen].root;
        connection
            .change_property8(
                PropMode::REPLACE,
                root,
                AtomEnum::RESOURCE_MANAGER,
                AtomEnum::STRING,
                resources.as_bytes(),
            )
            .unwrap();
        connection.sync().unwrap();
    }

    set_resources("Xft.rgba:\tnone\n");
    let platform = Rc::new(LinuxPlatform::new(WindowingModes::all()));
    TEXT_SYSTEM.set(Some(platform.text_system()));
    run_app(platform, |cx| {
        Box::pin(async move {
            assert_eq!(cx.update(|cx| cx.compositor_name()), "X11");
            let text_system = TEXT_SYSTEM.take().unwrap();
            let mode = || text_system.recommended_rendering_mode(FontId(0), px(14.));
            assert_eq!(mode(), TextRenderingMode::Grayscale);
            set_resources("Xft.rgba:\trgb\n");
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            while mode() != TextRenderingMode::Subpixel && std::time::Instant::now() < deadline {
                cx.background_executor()
                    .timer(Duration::from_millis(20))
                    .await;
            }
            assert_eq!(mode(), TextRenderingMode::Subpixel);
        })
    });
}

#[cfg(feature = "x11")]
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_x11_windows_take_the_apps_appearance() {
    use gpui::WindowAppearance::{Dark, Light};
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};

    run_app(Rc::new(LinuxPlatform::new(WindowingModes::X11)), |cx| {
        Box::pin(async move {
            let (observer, _) = x11rb::connect(None).unwrap();
            let property = observer
                .intern_atom(false, b"_GTK_THEME_VARIANT")
                .unwrap()
                .reply()
                .unwrap()
                .atom;
            let title_bar = |window| {
                let value = observer
                    .get_property(false, window, property, AtomEnum::ANY, 0, 8)
                    .unwrap()
                    .reply()
                    .unwrap()
                    .value;
                String::from_utf8(value).unwrap()
            };
            let first = open_window(cx, point(px(40.), px(40.)), |_| gpui::EmptyView).await;
            let first_id = x11_window(first, cx).parse().unwrap();
            assert_eq!(title_bar(first_id), "");

            cx.update(|cx| cx.set_window_appearance(Some(Dark)));
            let second = open_window(cx, point(px(80.), px(80.)), |_| gpui::EmptyView).await;
            let second_id = x11_window(second, cx).parse().unwrap();
            for (window, id) in [(first, first_id), (second, second_id)] {
                assert_eq!(title_bar(id), "dark");
                let appearance = window.update(cx, |_, window, _| window.appearance());
                assert_eq!(appearance.unwrap(), Dark);
            }
            assert_eq!(cx.update(|cx| cx.window_appearance()), Dark);

            cx.update(|cx| cx.set_window_appearance(None));
            cx.background_executor()
                .timer(Duration::from_millis(50))
                .await;
            assert_eq!(title_bar(first_id), "");
            let appearance = first.update(cx, |_, window, _| window.appearance());
            assert_eq!(appearance.unwrap(), Light);
        })
    });
}

#[cfg(feature = "x11")]
#[test]
#[ignore = "requires an isolated X11 display"]
fn isolated_display_x11_window_title() {
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};

    assert_eq!(std::env::var("GPUI_TEST_COMPOSITOR").as_deref(), Ok("X11"));
    assert_eq!(
        std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
        std::env::var("DISPLAY").unwrap()
    );
    run_app(Rc::new(LinuxPlatform::new(WindowingModes::all())), |cx| {
        Box::pin(async move {
            assert_eq!(cx.update(|cx| cx.compositor_name()), "X11");
            let options = WindowOptions {
                titlebar: Some(gpui::TitlebarOptions {
                    title: Some("Café".into()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let handle = cx
                .open_window(options, |_, cx| cx.new(|_| gpui::Empty))
                .await
                .unwrap();
            let id = x11_window(handle, cx).parse().unwrap();
            let (observer, _) = x11rb::connect(None).unwrap();
            let atom = |name: &[u8]| {
                observer
                    .intern_atom(false, name)
                    .unwrap()
                    .reply()
                    .unwrap()
                    .atom
            };
            let net_name = atom(b"_NET_WM_NAME");
            let utf8 = atom(b"UTF8_STRING");
            let wm_name = AtomEnum::WM_NAME;
            let string = AtomEnum::STRING;
            let assert_title = |stage: &str, title: &str, legacy: &[u8]| {
                let modern = observer
                    .get_property(false, id, net_name, utf8, 0, 64)
                    .unwrap()
                    .reply()
                    .unwrap();
                let fallback = observer
                    .get_property(false, id, wm_name, string, 0, 64)
                    .unwrap()
                    .reply()
                    .unwrap();
                assert_eq!((modern.type_, modern.format), (utf8, 8));
                assert_eq!(modern.value, title.as_bytes(), "_NET_WM_NAME");
                assert_eq!((fallback.type_, fallback.format), (string.into(), 8));
                assert_eq!(
                    fallback.value, legacy,
                    "WM_NAME after {stage} for {title:?}"
                );
            };
            assert_title("creation", "Café", b"Caf\xe9");
            for (title, legacy) in [
                ("Café", &b"Caf\xe9"[..]),
                ("Café 東京", &b"Caf\xe9 ??"[..]),
                ("", &b""[..]),
            ] {
                handle
                    .update(cx, |_, window, _| window.set_window_title(title))
                    .unwrap();
                assert_title("update", title, legacy);
            }
        })
    });
}

#[cfg(feature = "wayland")]
mod decoration_negotiation {
    use super::*;
    use crate::linux::wayland::decoration_test_support::{DecorationMode, SurfaceAcknowledgement};
    use gpui::{Context, Decorations, Empty, WindowDecorations};
    use std::cell::RefCell;
    use wayland_backend::protocol::WEnum;

    struct Observation {
        before: bool,
        pending: bool,
        after: bool,
        acknowledgement: SurfaceAcknowledgement,
    }

    thread_local! {
        static SCENARIO_INPUT: RefCell<Option<(Rc<LinuxPlatform>, bool)>> = const { RefCell::new(None) };
        static OBSERVATION: RefCell<Option<Observation>> = const { RefCell::new(None) };
    }

    #[test]
    #[ignore = "requires a private Sway display"]
    fn isolated_sway_decoration_negotiation() {
        assert_eq!(
            std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
            std::env::var("WAYLAND_DISPLAY").unwrap()
        );
        assert!(std::env::var_os("WAYLAND_SOCKET").is_none());
        let (expect_server, expect_configure) =
            match std::env::var("GPUI_TEST_SWAY_WINDOW").as_deref() {
                Ok("tiled") => (true, None),
                Ok("floating") => (false, Some(WEnum::Value(DecorationMode::ClientSide))),
                _ => panic!("GPUI_TEST_SWAY_WINDOW must be tiled or floating"),
            };
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::WAYLAND));
        SCENARIO_INPUT.set(Some((platform.clone(), expect_configure.is_some())));
        run_app(platform, scenario);
        let result = OBSERVATION
            .take()
            .expect("timed out waiting for configure/ack on the probe surface");
        assert!(
            result.before,
            "Sway must start with server-side decorations"
        );
        assert!(
            result.pending,
            "the request changed the mode before configure"
        );
        assert_eq!(
            result.acknowledgement.decoration, expect_configure,
            "decoration event paired with the acknowledged surface configure"
        );
        assert_eq!(result.after, expect_server, "mode after Sway's reply");
    }

    fn scenario(cx: &mut AsyncApp) -> futures::future::LocalBoxFuture<'_, ()> {
        Box::pin(async move {
            let (platform, waits_for_decoration) = SCENARIO_INPUT.take().unwrap();
            let timeout = cx.background_executor().timer(Duration::from_secs(10));
            futures::select! {
                _ = observe_decoration(cx, platform, waits_for_decoration).fuse() => {},
                _ = timeout.fuse() => {},
            }
        })
    }

    async fn observe_decoration(
        cx: &mut AsyncApp,
        platform: Rc<LinuxPlatform>,
        waits_for_decoration: bool,
    ) {
        let (surface, opened) = oneshot::channel();
        let window = cx
            .open_window(
                WindowOptions {
                    app_id: Some(
                        if waits_for_decoration {
                            "gpui-decoration-floating"
                        } else {
                            "gpui-decoration-tiled"
                        }
                        .into(),
                    ),
                    window_decorations: Some(WindowDecorations::Server),
                    ..Default::default()
                },
                move |window, cx| {
                    let connection = platform.connection.borrow();
                    let crate::linux::DisplayConnection::Wayland(connection) = &*connection else {
                        panic!("probe window must use Wayland");
                    };
                    let probe =
                        connection.decoration_test_surface(gpui::Window::window_handle(window));
                    let initial = probe.observe();
                    assert!(surface.send((probe, initial)).is_ok());
                    cx.new(|_| DecorationProbeView)
                },
            )
            .await
            .unwrap();
        let (probe, mut initial) = opened.await.expect("probe surface");
        let server = Some(WEnum::Value(DecorationMode::ServerSide));
        loop {
            let acknowledgement = initial.next().await.expect("initial probe surface ack");
            if acknowledgement.decoration == server {
                break;
            }
        }
        probe.sync().await.expect("Wayland sync before request");
        let mut acknowledgements = probe.observe();
        println!("Probe surface: xdg_surface@{}", probe.surface_id());
        let (before, pending) = window
            .update(cx, |_, window, _| {
                let before = matches!(window.window_decorations(), Decorations::Server);
                println!("Before the request: server-side={before}");
                window.request_decorations(WindowDecorations::Client);
                let pending = matches!(window.window_decorations(), Decorations::Server);
                println!("Immediately after the request: server-side={pending}");
                (before, pending)
            })
            .unwrap();

        let acknowledgement = loop {
            let acknowledgement = acknowledgements.next().await.expect("probe surface ack");
            if !waits_for_decoration || acknowledgement.decoration.is_some() {
                break acknowledgement;
            }
        };
        probe.sync().await.expect("Wayland sync after ack");
        let after = window
            .update(cx, |_, window, _| {
                matches!(window.window_decorations(), Decorations::Server)
            })
            .unwrap();
        println!(
            "Probe acknowledgement: xdg_surface@{} ack_configure({})",
            probe.surface_id(),
            acknowledgement.serial
        );
        println!("After the compositor reply: server-side={after}");
        OBSERVATION.set(Some(Observation {
            before,
            pending,
            after,
            acknowledgement,
        }));
    }

    struct DecorationProbeView;

    impl Render for DecorationProbeView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            Empty
        }
    }
}
