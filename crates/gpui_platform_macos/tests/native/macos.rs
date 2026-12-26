use crate::input::ime::{Edit, field};
use crate::test;
use block2::RcBlock;
use futures::{StreamExt, channel::mpsc};
use gpui::{
    Action, AppContext, Bounds, WindowBounds, WindowKind, WindowOptions, WindowVisibility, point,
    px, size,
};
use gpui::{AsyncApp, EmptyView, Window, WindowHandle};
use gpui::{Menu, MenuItem, SystemMenuType};
use objc2::rc::{Retained, autoreleasepool};
use objc2::{MainThreadMarker, class, msg_send};
use objc2_app_kit::{NSApplication, NSCursor, NSMenu, NSView};
use objc2_foundation::{NSNotification, NSNotificationCenter, NSNotificationName, NSPoint};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::{cell::RefCell, rc::Rc, sync::Arc};

pub(crate) fn native_view(window: &Window) -> objc2::rc::Retained<NSView> {
    let RawWindowHandle::AppKit(raw) = HasWindowHandle::window_handle(window).unwrap().as_raw()
    else {
        panic!("expected an AppKit view");
    };
    // SAFETY: GPUI owns a live NSView for this update on the main thread.
    unsafe { objc2::rc::Retained::retain(raw.ns_view.cast::<NSView>().as_ptr()) }.unwrap()
}

/// Bounds can change before AppKit finishes animating a transition. Wait for
/// the specific window's completion notification before requesting the inverse.
async fn change_and_wait(
    handle: WindowHandle<EmptyView>,
    name: &NSNotificationName,
    change: impl FnOnce(&mut Window),
    cx: &mut AsyncApp,
) {
    let center = NSNotificationCenter::defaultCenter();
    let (send, mut received) = mpsc::unbounded();
    let block = RcBlock::new(move |_: std::ptr::NonNull<NSNotification>| {
        let _ = send.unbounded_send(());
    });
    let observer = handle
        .update(cx, |_, window, _| {
            let view = native_view(window);
            let native = view.window().expect("view is attached to its window");
            // SAFETY: The object matches the window notification. The center copies
            // the block, which only sends on a thread-safe channel.
            let observer = unsafe {
                center.addObserverForName_object_queue_usingBlock(
                    Some(name),
                    Some(&native),
                    None,
                    &block,
                )
            };
            change(window);
            observer
        })
        .unwrap();
    received.next().await.unwrap();
    // SAFETY: This is the registration token returned by this center above.
    unsafe { center.removeObserver(observer.as_ref()) };
}

#[test]
fn runs_on_appkit_main_thread() {
    let main = MainThreadMarker::new().expect("native tests must run on the main thread");
    assert!(NSApplication::sharedApplication(main).isRunning());
}

#[test]
async fn services_submenu_is_registered_with_appkit(cx: &mut AsyncApp) {
    let main = MainThreadMarker::new().expect("menus must be used on the main thread");
    let services = MenuItem::os_submenu("Services", SystemMenuType::Services);
    cx.update(|cx| cx.set_menus([Menu::new("App").items([services])]));

    let app = NSApplication::sharedApplication(main);
    let submenu = app
        .mainMenu()
        .and_then(|menu_bar| menu_bar.itemAtIndex(0)?.submenu())
        .and_then(|menu| menu.itemAtIndex(0)?.submenu())
        .expect("the Services submenu is in the menu bar");
    let registered = app.servicesMenu().expect("a Services menu is registered");
    assert!(std::ptr::eq(&*registered, &*submenu));
}

#[test]
async fn hover_follows_tracking_events_without_focus(cx: &mut AsyncApp) {
    use objc2_app_kit::{NSEvent, NSEventModifierFlags, NSEventType};
    use objc2_foundation::NSPoint;

    let handle = open_window(false, cx).await;
    let view = handle
        .update(cx, |_, window, _| native_view(window))
        .unwrap();
    let number = view.window().unwrap().windowNumber();
    for (kind, hovered) in [
        (NSEventType::MouseEntered, true),
        (NSEventType::MouseExited, false),
    ] {
        // SAFETY: The event carries no user data and targets the live test window.
        let event = unsafe {
            NSEvent::enterExitEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_trackingNumber_userData(
                kind, NSPoint::ZERO, NSEventModifierFlags::empty(), 0., number, None, 0, 0, std::ptr::null_mut(),
            )
        }.unwrap();
        if hovered {
            view.mouseEntered(&event);
        } else {
            view.mouseExited(&event);
        }
        cx.foreground_executor().spawn(async {}).await;
        handle
            .update(cx, |_, window, _| {
                assert!(!window.is_window_active());
                assert_eq!(window.is_window_hovered(), hovered);
            })
            .unwrap();
    }
}

#[test]
async fn window_title_round_trip(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    handle
        .update(cx, |_, window, _| {
            for title in ["GPUI – native", "Inbox\0 – 🦀", ""] {
                window.set_window_title(title);
                assert_eq!(window.window_title(), title);
            }
        })
        .unwrap();
}

gpui::actions!(native_menu, [Print]);

#[test]
async fn disabled_menus_cannot_be_opened(cx: &mut AsyncApp) {
    let main = MainThreadMarker::new().expect("menus must be used on the main thread");
    cx.update(|cx| {
        cx.on_action(|_: &Print, _| {});
        cx.set_menus([
            Menu::new("App"),
            Menu::new("File").items([
                MenuItem::submenu(Menu::new("Recent").disabled(true)),
                MenuItem::submenu(Menu::new("Export")),
                MenuItem::action("Print", Print),
                MenuItem::action("Print Selection", Print).disabled(true),
            ]),
            Menu::new("Tools").disabled(true),
        ])
    });

    let menu_bar = NSApplication::sharedApplication(main)
        .mainMenu()
        .expect("a menu bar is installed");
    let file = menu_bar
        .itemAtIndex(1)
        .and_then(|item| item.submenu())
        .expect("the File menu");
    // Runs the same item validation as opening the menu does.
    menu_bar.update();
    file.update();

    let enabled = |menu: &NSMenu, count| {
        (0..count)
            .map(|index| menu.itemAtIndex(index).expect("menu item").isEnabled())
            .collect::<Vec<_>>()
    };
    assert_eq!(enabled(&file, 4), [false, true, true, false]);
    assert_eq!(enabled(&menu_bar, 3), [true, true, false]);
}

#[derive(Clone, PartialEq, Action)]
#[action(namespace = native_menu, no_json)]
struct OpenChat {
    name: &'static str,
    alive: Arc<()>,
}

#[test]
async fn an_open_dock_menu_keeps_its_actions_when_it_is_rebuilt(cx: &mut AsyncApp) {
    let main = MainThreadMarker::new().expect("menus must be used on the main thread");
    let opened = Rc::new(RefCell::new(Vec::new()));
    let alive = Arc::new(());
    cx.update(|cx| {
        let opened = opened.clone();
        cx.on_action(move |chat: &OpenChat, _| opened.borrow_mut().push(chat.name));
    });
    let set_dock_menu = |name| {
        let alive = alive.clone();
        let item = MenuItem::action(name, OpenChat { name, alive });
        cx.update(|cx| cx.set_dock_menu(vec![item]));
    };
    let dock_menu = || -> Retained<NSMenu> {
        let app = NSApplication::sharedApplication(main);
        let delegate = app.delegate().expect("the app has a delegate");
        // SAFETY: The delegate implements this method, which returns a menu.
        unsafe { msg_send![&*delegate, applicationDockMenu: &*app] }
    };

    autoreleasepool(|_| {
        set_dock_menu("Alice");
        // The Dock keeps the menu it shows and reports the items of that one.
        let open = dock_menu();
        for name in ["Bob", "Carol", "Dave"] {
            set_dock_menu(name);
        }
        open.performActionForItemAtIndex(0);
        dock_menu().performActionForItemAtIndex(0);
    });
    assert_eq!(*opened.borrow(), ["Alice", "Dave"]);
    // Only the current menu still holds an action.
    assert_eq!(Arc::strong_count(&alive), 2);
}

#[test]
async fn window_reports_metal_device(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    let specs = handle
        .update(cx, |_, window, _| window.gpu_specs())
        .unwrap()
        .unwrap();
    assert!(!specs.device_name.is_empty());
    assert_eq!(specs.driver_name, "Metal");
    assert!(!specs.driver_info.is_empty());
}

#[test]
async fn should_close_handler_can_replace_itself(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    let calls = Rc::new(RefCell::new(Vec::new()));
    let native = handle
        .update(cx, |_, window, cx| {
            window.on_window_should_close(cx, {
                let calls = calls.clone();
                move |window, cx| {
                    calls.borrow_mut().push("first");
                    let calls = calls.clone();
                    window.on_window_should_close(cx, move |_, _| {
                        calls.borrow_mut().push("second");
                        false
                    });
                    false
                }
            });
            native_view(window).window().unwrap()
        })
        .unwrap();

    // AppKit asks the handler synchronously, so the app must not be borrowed.
    for _ in 0..3 {
        native.performClose(None);
    }
    assert_eq!(*calls.borrow(), ["first", "second", "second"]);
}

#[test]
async fn window_resize_cursors_are_distinct_from_column_and_row_cursors(cx: &mut AsyncApp) {
    MainThreadMarker::new().expect("cursors must be used on the main thread");
    // SAFETY: These `NSCursor` class methods return cursors, and this runs on the
    // main thread. GPUI uses the same private methods for its window resize styles.
    let (east_west, north_south): (Retained<NSCursor>, Retained<NSCursor>) = unsafe {
        (
            msg_send![class!(NSCursor), _windowResizeEastWestCursor],
            msg_send![class!(NSCursor), _windowResizeNorthSouthCursor],
        )
    };
    #[expect(
        deprecated,
        reason = "GPUI uses these cursors for its column and row styles"
    )]
    let (column, row) = (
        NSCursor::resizeLeftRightCursor(),
        NSCursor::resizeUpDownCursor(),
    );

    // `debug_state` maps AppKit's current cursor back to the style GPUI sets it for.
    let original = NSCursor::currentCursor();
    let styles = [&east_west, &column, &north_south, &row].map(|cursor| {
        cursor.set();
        cx.update(|cx| cx.debug_state())["platform"]["current_cursor_style"].clone()
    });
    original.set();

    assert_eq!(
        styles,
        [
            "ResizeLeftRight",
            "ResizeColumn",
            "ResizeUpDown",
            "ResizeRow"
        ]
    );
}

#[test]
async fn tab_bar_visibility_matches_appkit(cx: &mut AsyncApp) {
    let options = WindowOptions {
        show: true,
        tabbing_identifier: Some("gpui-native-test".into()),
        ..crate::desktop::window_options()
    };
    let handle = cx
        .open_window(options, |_, cx| cx.new(|_| EmptyView))
        .await
        .unwrap();
    let mut shown = [false; 3];
    for (toggles, shown) in shown.iter_mut().enumerate() {
        *shown = handle
            .update(cx, |_, window, _| {
                let reported = window.tab_bar_visible();
                let native = native_view(window).window().unwrap();
                // SAFETY: `tabGroup` returns an object or nil, and `isTabBarVisible` a BOOL.
                let native_shown: bool = unsafe {
                    let group: Option<Retained<objc2::runtime::AnyObject>> =
                        msg_send![&native, tabGroup];
                    msg_send![&group.unwrap(), isTabBarVisible]
                };
                assert_eq!(reported, native_shown);
                if toggles < 2 {
                    native.toggleTabBar(None);
                }
                reported
            })
            .unwrap();
        cx.foreground_executor().spawn(async {}).await;
    }
    assert_ne!(shown[0], shown[1]);
    assert_eq!(shown[0], shown[2]);
}

async fn open_window(show: bool, cx: &mut AsyncApp) -> WindowHandle<EmptyView> {
    let options = WindowOptions {
        show,
        ..crate::desktop::window_options()
    };
    cx.open_window(options, |_, cx| cx.new(|_| EmptyView))
        .await
        .unwrap()
}

#[test]
async fn the_input_region_limits_which_clicks_a_window_gets(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    handle
        .update(cx, |_, window, _| {
            let view = native_view(window);
            let native = view.window().unwrap();
            // SAFETY: The view is attached to its window, whose views stay alive.
            let superview = unsafe { view.superview() }.unwrap();
            let height = f32::from(window.viewport_size().height);
            let hits = |x: f32, y: f32| {
                let position = NSPoint::new(x.into(), (height - y).into());
                view.hitTest(superview.convertPoint_fromView(position, None))
                    .is_some()
            };
            let rect = Bounds::new(point(px(20.), px(15.)), size(px(60.), px(40.)));

            assert!(!native.ignoresMouseEvents() && hits(10., 10.));
            window.set_input_region(Some(&[rect]));
            assert!(!native.ignoresMouseEvents());
            assert!(hits(21., 16.) && hits(79., 54.));
            assert!(!hits(10., 10.) && !hits(50., 60.) && !hits(81., 35.));
            window.set_input_region(Some(&[]));
            assert!(native.ignoresMouseEvents() && !hits(50., 35.));
            window.set_input_region(None);
            assert!(!native.ignoresMouseEvents() && hits(10., 10.));
        })
        .unwrap();
}

#[test]
async fn a_window_opens_with_at_least_its_minimum_size(cx: &mut AsyncApp) {
    let min_size = size(px(400.), px(300.));
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(
            point(px(100.), px(100.)),
            size(px(200.), px(500.)),
        ))),
        window_min_size: Some(min_size),
        ..crate::desktop::window_options()
    };
    let handle = cx
        .open_window(options, |_, cx| cx.new(|_| EmptyView))
        .await
        .unwrap();
    let content = handle
        .update(cx, |_, window, _| window.viewport_size())
        .unwrap();
    assert_eq!(content.width, min_size.width);
    assert!(content.height > min_size.height, "{content:?}");
}

#[test]
async fn set_min_size_updates_and_clears_content_min_size(cx: &mut AsyncApp) {
    let handle = cx
        .open_window(crate::desktop::window_options(), |_, cx| {
            cx.new(|_| EmptyView)
        })
        .await
        .unwrap();
    let content_min_size = |window: &Window| {
        let native = native_view(window).window().unwrap();
        // SAFETY: `native` is this open window's `NSWindow` on the main thread.
        let min = unsafe { native.contentMinSize() };
        size(px(min.width as f32), px(min.height as f32))
    };

    handle
        .update(cx, |_, window, _| {
            let default_min = content_min_size(window);

            let opening = size(px(720.), px(560.));
            window.set_min_size(Some(opening));
            assert_eq!(content_min_size(window), opening);

            let conference = size(px(380.), px(380.));
            window.set_min_size(Some(conference));
            assert_eq!(content_min_size(window), conference);

            window.set_min_size(None);
            assert_eq!(content_min_size(window), default_min);
        })
        .unwrap();
}

#[test]
async fn the_window_stack_includes_floating_windows(cx: &mut AsyncApp) {
    let mut handles = Vec::new();
    for kind in [WindowKind::Normal, WindowKind::Floating, WindowKind::PopUp] {
        let options = WindowOptions {
            kind,
            ..crate::desktop::window_options()
        };
        let handle = cx
            .open_window(options, |_, cx| cx.new(|_| EmptyView))
            .await
            .unwrap();
        handle
            .update(cx, |_, window, _| {
                let native = native_view(window).window().unwrap();
                // AppKit takes floating windows off the screen while the app is inactive.
                native.setHidesOnDeactivate(false);
                native.orderFront(None);
            })
            .unwrap();
        handles.push(handle);
    }
    let [normal, floating, _popup] = handles[..] else {
        unreachable!();
    };
    let mut stack = cx.update(|cx| cx.window_stack().unwrap());
    stack.retain(|window| handles.iter().any(|handle| *window == (*handle).into()));
    assert_eq!(stack, [floating.into(), normal.into()]);
}

#[test(window_manager)]
async fn hidden_fullscreen_window_waits_for_activation(cx: &mut AsyncApp) {
    let mut options = crate::desktop::window_options();
    let bounds = options.window_bounds.unwrap().get_bounds();
    options.window_bounds = Some(WindowBounds::Fullscreen(bounds));
    let handle = cx
        .open_window(options, |_, cx| cx.new(|_| EmptyView))
        .await
        .unwrap();
    cx.foreground_executor().spawn(async {}).await;
    handle
        .update(cx, |_, window, _| {
            assert!(!native_view(window).window().unwrap().isVisible());
            assert!(!window.is_fullscreen());
            assert_eq!(
                window.window_bounds(),
                WindowBounds::Fullscreen(window.bounds())
            );
        })
        .unwrap();
    check_fullscreen_restore(handle, |window| window.activate_window(), cx).await;
}

#[test(window_manager)]
async fn fullscreen_restores_windowed_bounds(cx: &mut AsyncApp) {
    let handle = open_window(true, cx).await;
    check_fullscreen_restore(handle, |window| window.toggle_fullscreen(), cx).await;
}

async fn check_fullscreen_restore(
    handle: WindowHandle<EmptyView>,
    enter_fullscreen: impl FnOnce(&mut Window),
    cx: &mut AsyncApp,
) {
    let initial = handle.update(cx, |_, window, _| window.bounds()).unwrap();
    // SAFETY: Both notification names are available on every supported macOS.
    let (enter, exit) = unsafe {
        (
            objc2_app_kit::NSWindowDidEnterFullScreenNotification,
            objc2_app_kit::NSWindowDidExitFullScreenNotification,
        )
    };
    change_and_wait(handle, enter, enter_fullscreen, cx).await;
    let frame = handle
        .update(cx, |_, window, _| {
            assert!(window.is_fullscreen());
            assert_eq!(window.window_bounds(), WindowBounds::Fullscreen(initial));
            let frame = window.bounds();
            assert_ne!(frame.size, initial.size);
            window.set_bounds(initial, None);
            frame
        })
        .unwrap();
    cx.foreground_executor().spawn(async {}).await;
    assert_eq!(
        handle.update(cx, |_, window, _| window.bounds()).unwrap(),
        frame
    );
    change_and_wait(handle, exit, |window| window.toggle_fullscreen(), cx).await;
    handle
        .update(cx, |_, window, _| {
            assert!(!window.is_fullscreen());
            // AppKit may reposition the restored window against the menu bar.
            assert_eq!(window.bounds().size, initial.size);
            assert_eq!(
                window.window_bounds(),
                WindowBounds::Windowed(window.bounds())
            );
        })
        .unwrap();
}

async fn minimize(handle: WindowHandle<EmptyView>, cx: &mut AsyncApp) {
    // A covered AppKit window may already be hidden before minimization.
    // SAFETY: This notification is available on every supported macOS.
    let name = unsafe { objc2_app_kit::NSWindowDidMiniaturizeNotification };
    change_and_wait(handle, name, |window| window.minimize_window(), cx).await;
    wait_for_visibility(handle, WindowVisibility::Hidden, cx).await;
}

// GPUI can publish the visibility change after the AppKit notification.
async fn wait_for_visibility(
    handle: WindowHandle<EmptyView>,
    expected: WindowVisibility,
    cx: &mut AsyncApp,
) {
    let (send, changed) = futures::channel::oneshot::channel();
    let subscription = handle
        .update(cx, |_, window, _| {
            if window.visibility() == expected {
                return None;
            }
            let mut send = Some(send);
            Some(window.observe_window_visibility(move |visibility, _, _| {
                if visibility == expected
                    && let Some(send) = send.take()
                {
                    let _ = send.send(());
                }
            }))
        })
        .unwrap();
    if let Some(_subscription) = subscription {
        changed.await.unwrap();
    }
}

#[test]
async fn closing_a_window_cancels_its_prompts(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    let (native, mut answers) = handle
        .update(cx, |_, window, cx| {
            let native = native_view(window).window().unwrap();
            // AppKit shows a hidden window to attach a sheet to it.
            native.setAlphaValue(0.);
            let answers = ["shown", "queued"]
                .map(|message| window.prompt(gpui::PromptLevel::Info, message, None, &["Ok"], cx));
            (native, answers)
        })
        .unwrap();
    cx.foreground_executor().spawn(async {}).await;
    let sheets = native.sheets();
    sheets.iter().for_each(|sheet| sheet.setAlphaValue(0.));
    assert_eq!(sheets.len(), 2);
    for answer in &mut answers {
        assert_eq!(answer.try_recv(), Ok(None));
    }

    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
    cx.foreground_executor().spawn(async {}).await;
    // A sheet that is still attached keeps the closed window alive.
    assert_eq!(native.sheets().len(), 0);
    for answer in &mut answers {
        assert_eq!(answer.try_recv(), Err(futures::channel::oneshot::Canceled));
    }
}

#[test]
async fn closing_a_window_keeps_its_attached_gpui_window(cx: &mut AsyncApp) {
    let parent = open_window(false, cx).await;
    let dialog = open_window(false, cx).await;
    let [parent_native, dialog_native] = [parent, dialog].map(|handle| {
        let native = handle
            .update(cx, |_, window, _| native_view(window).window().unwrap())
            .unwrap();
        native.setAlphaValue(0.);
        native
    });
    parent_native.beginSheet_completionHandler(&dialog_native, None);

    parent
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
    cx.foreground_executor().spawn(async {}).await;
    // A dialog ends its own sheet, and until then the sheet keeps the parent alive for it.
    assert_eq!(dialog_native.sheetParent().as_ref(), Some(&parent_native));
    parent_native.endSheet(&dialog_native);
}

#[test(window_manager)]
async fn closing_a_minimized_window_releases_its_root(cx: &mut AsyncApp) {
    let handle = open_window(true, cx).await;
    minimize(handle, cx).await;
    let root = handle
        .update(cx, |_, window, cx| {
            window.remove_window();
            cx.weak_entity()
        })
        .unwrap();
    assert!(root.upgrade().is_none());
}

#[test]
async fn maximized_state_matches_appkit_for_near_and_offset_frames(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    handle
        .update(cx, |_, window, _| {
            let native = native_view(window).window().unwrap();
            let work_area = native.screen().unwrap().visibleFrame();
            // Keep the top edge fixed, as when the Dock changes height.
            let mut shorter = work_area;
            shorter.origin.y += 2.;
            shorter.size.height -= 2.;
            let mut offset = work_area;
            offset.origin.x += 20.;
            for frame in [shorter, offset] {
                native.setFrame_display(frame, false);
                assert_eq!(
                    window.is_maximized(),
                    native.isZoomed(),
                    "frame {:?}, work area {work_area:?}",
                    native.frame()
                );
            }
        })
        .unwrap();
}

#[test]
async fn windows_that_cannot_be_resized_are_not_maximized(cx: &mut AsyncApp) {
    let window_options = || WindowOptions {
        show: false,
        ..crate::desktop::window_options()
    };
    for options in [
        WindowOptions {
            is_resizable: false,
            ..window_options()
        },
        WindowOptions {
            titlebar: None,
            ..window_options()
        },
    ] {
        let handle = cx
            .open_window(options, |_, cx| cx.new(|_| EmptyView))
            .await
            .unwrap();
        handle
            .update(cx, |_, window, _| assert!(!window.is_maximized()))
            .unwrap();
    }
}

#[test(window_manager)]
async fn activation_restores_a_minimized_window_and_resumes_frames(cx: &mut AsyncApp) {
    let handle = open_window(true, cx).await;
    minimize_and_restore(handle, RestoreState::Windowed, cx).await;
    let (send, maximized) = futures::channel::oneshot::channel();
    let subscription = handle
        .update(cx, |_, window, cx| {
            let mut send = Some(send);
            let subscription = cx.observe_window_bounds(window, move |_, window, _| {
                if window.is_maximized()
                    && let Some(send) = send.take()
                {
                    let _ = send.send(());
                }
            });
            window.zoom_window();
            subscription
        })
        .unwrap();
    maximized.await.unwrap();
    drop(subscription);
    minimize_and_restore(handle, RestoreState::Zoomed, cx).await;
}

enum RestoreState {
    Windowed,
    Zoomed,
}

async fn minimize_and_restore(
    handle: WindowHandle<EmptyView>,
    state: RestoreState,
    cx: &mut AsyncApp,
) {
    let initial = handle.update(cx, |_, window, _| window.bounds()).unwrap();
    minimize(handle, cx).await;
    // SAFETY: This notification is available on every supported macOS.
    let name = unsafe { objc2_app_kit::NSWindowDidDeminiaturizeNotification };
    change_and_wait(handle, name, |window| window.activate_window(), cx).await;
    wait_for_visibility(handle, WindowVisibility::Visible, cx).await;
    let (send, frame) = futures::channel::oneshot::channel();
    handle
        .update(cx, |_, window, _| {
            window.on_next_frame(move |window, _| {
                let _ = send.send((window.bounds(), window.visibility(), window.is_maximized()));
            });
        })
        .unwrap();
    let (bounds, visibility, maximized) = frame.await.unwrap();
    assert_eq!(visibility, WindowVisibility::Visible);
    match state {
        RestoreState::Windowed => {
            assert_eq!(bounds, initial);
            assert!(!maximized);
        }
        // The Dock can change the zoomed frame during minimization.
        RestoreState::Zoomed => assert!(maximized, "restored {bounds:?}, initially {initial:?}"),
    }
}

#[test]
async fn appkit_preserves_utf16_ranges_and_unmarks_without_a_commit(cx: &mut AsyncApp) {
    use objc2::msg_send;
    use objc2_foundation::{NSRange, NSString};

    let (handle, mut edits) = field(cx).await;
    let view = handle
        .update(cx, |_, window, _| crate::macos::native_view(window))
        .unwrap();
    let text = NSString::from_str("🦀あ");
    // SAFETY: GPUI's retained view implements these NSTextInputClient methods.
    // The NSString and NSRange values live through the synchronous calls.
    unsafe {
        let _: () = msg_send![&*view, setMarkedText: &*text, selectedRange: NSRange::new(2, 1), replacementRange: NSRange::new(0, 0)];
        let marked: NSRange = msg_send![&*view, markedRange];
        assert_eq!(marked, NSRange::new(0, 3));
        let _: () = msg_send![&*view, unmarkText];
        let marked: bool = msg_send![&*view, hasMarkedText];
        assert!(!marked);
    }
    assert_eq!(
        edits.next().await,
        Some(Edit::Mark {
            replacement: Some(0..0),
            text: "🦀あ".into(),
            selection: Some(2..3),
        })
    );
    assert_eq!(edits.next().await, Some(Edit::Unmark));
    assert!(
        edits.try_recv().is_err(),
        "unmark must not also commit text"
    );
}

#[test]
async fn display_link_rebuild_handles_reentrant_state_changes(cx: &mut AsyncApp) {
    use gpui_platform_apple::display_link::{CADisplayLink, DisplayLinkFrames};
    use objc2::Message;
    use objc2_foundation::{NSOperatingSystemVersion, NSProcessInfo};
    use std::cell::RefCell;

    if !NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(NSOperatingSystemVersion {
        majorVersion: 14,
        minorVersion: 0,
        patchVersion: 0,
    }) {
        return;
    }

    let main = MainThreadMarker::new().expect("native tests must run on the main thread");
    let handle = open_window(false, cx).await;
    let view = handle
        .update(cx, |_, window, _| native_view(window))
        .unwrap();

    // SAFETY: `view` is a live `NSView` on the main thread, and `DisplayLinkFrames`
    // supplies a target implementing `selector`.
    let make_link = |target: &objc2::runtime::AnyObject, selector| unsafe {
        view.displayLinkWithTarget_selector(target, selector)
    };

    // Re-entrant wake during rebuild must neither panic on a RefCell borrow nor
    // be overwritten by the pre-rebuild paused state.
    let frames = DisplayLinkFrames::new(main, make_link, || {});
    frames.resume();
    frames.begin_frame();
    assert!(frames.end_frame(), "idle tick pauses the display link");
    assert!(frames.debug_state().paused);
    frames.rebuild(|target, selector| {
        frames.wake();
        make_link(target, selector)
    });
    let state = frames.debug_state();
    assert!(state.attached);
    assert!(state.active);
    assert!(
        !state.paused,
        "wake during rebuild must keep the new link running"
    );
    assert!(state.woken);

    // Re-entrant stop during rebuild must keep the new link paused.
    frames.rebuild(|target, selector| {
        frames.stop();
        make_link(target, selector)
    });
    let state = frames.debug_state();
    assert!(state.attached);
    assert!(!state.active);
    assert!(
        state.paused,
        "stop during rebuild must leave the new link paused"
    );

    // A nested rebuild must win over the outer one and preserve its resumed state.
    let inner_link: RefCell<Option<Retained<CADisplayLink>>> = RefCell::new(None);
    let outer_link: RefCell<Option<Retained<CADisplayLink>>> = RefCell::new(None);
    frames.rebuild(|target, selector| {
        frames.rebuild(|inner_target, inner_selector| {
            let link = make_link(inner_target, inner_selector);
            *inner_link.borrow_mut() = Some(link.retain());
            link
        });
        frames.resume();
        let link = make_link(target, selector);
        link.setPaused(true);
        *outer_link.borrow_mut() = Some(link.retain());
        link
    });
    let inner_link = inner_link.into_inner().expect("inner rebuild ran");
    let outer_link = outer_link.into_inner().expect("outer rebuild ran");
    let state = frames.debug_state();
    assert!(state.attached);
    assert!(state.active);
    assert!(
        !state.paused,
        "outer rebuild must not overwrite state from a nested rebuild"
    );
    assert!(!inner_link.isPaused());
    assert!(
        outer_link.isPaused(),
        "stale outer link must not be resumed over the nested rebuild"
    );
    frames.stop();
    assert!(
        inner_link.isPaused(),
        "stopping frames must control the link installed by the nested rebuild"
    );
    frames.resume();
    assert!(
        !inner_link.isPaused(),
        "resuming frames must control the link installed by the nested rebuild"
    );
    assert!(outer_link.isPaused());

    // Re-entrant invalidation during rebuild must discard the newly created link
    // and prevent a subsequent resume from reactivating it.
    let discarded_link: RefCell<Option<Retained<CADisplayLink>>> = RefCell::new(None);
    frames.rebuild(|target, selector| {
        frames.invalidate();
        let link = make_link(target, selector);
        link.setPaused(true);
        *discarded_link.borrow_mut() = Some(link.retain());
        link
    });
    let discarded_link = discarded_link.into_inner().expect("create ran");
    frames.resume();
    let state = frames.debug_state();
    assert!(
        !state.attached,
        "invalidation during rebuild must remain invalidated"
    );
    assert!(
        !state.active,
        "resume must not reactivate an invalidated link"
    );
    assert!(
        discarded_link.isPaused(),
        "discarded link created during invalidation must not be unpaused"
    );
}

#[cfg(feature = "test-support")]
#[test]
async fn a_hidden_window_gives_back_its_buffers(cx: &mut AsyncApp) {
    use gpui::BufferRelease;
    use objc2::runtime::AnyObject;
    use objc2_foundation::NSSize;
    use std::time::Duration;

    let handle = open_window(false, cx).await;
    let view = handle
        .update(cx, |_, window, _| native_view(window))
        .unwrap();
    let native = view.window().unwrap();
    let layer = view.layer().unwrap();
    // SAFETY: The layer of a GPUI view is a CAMetalLayer, and these only read its properties.
    let drawable_size = || -> NSSize { unsafe { msg_send![&*layer, drawableSize] } };
    // SAFETY: As above. The device is alive for as long as the layer.
    let allocated = || -> usize {
        unsafe {
            let device: *mut AnyObject = msg_send![&*layer, device];
            msg_send![device, currentAllocatedSize]
        }
    };
    // SAFETY: As above.
    let contents = || unsafe { layer.contents() }.map(|contents| Retained::as_ptr(&contents));
    let draw = |cx: &mut AsyncApp| {
        let (send, drawn) = futures::channel::oneshot::channel();
        handle
            .update(cx, |_, window, _| {
                window.refresh();
                window.on_next_frame(move |window, _| {
                    window.refresh();
                    window.on_next_frame(move |_, _| {
                        let _ = send.send(());
                    });
                });
            })
            .unwrap();
        drawn
    };
    let pause = |cx: &mut AsyncApp| cx.background_executor().timer(Duration::from_millis(300));

    // A corner that windows of other apps leave free more often.
    native.setFrameOrigin(objc2_foundation::NSPoint::ZERO);
    BufferRelease::set_delay(Duration::from_secs(2));
    for _ in 0..2 {
        native.orderBack(None);
        wait_for_visibility(handle, WindowVisibility::Visible, cx).await;
        for _ in 0..3 {
            draw(cx).await.unwrap();
        }
        let size = drawable_size();
        let one = size.width as usize * size.height as usize * 4;
        let (shown, picture) = (allocated(), contents());
        assert!(picture.is_some());

        // The window comes back before the time is over.
        native.orderOut(None);
        wait_for_visibility(handle, WindowVisibility::Hidden, cx).await;
        native.orderBack(None);
        wait_for_visibility(handle, WindowVisibility::Visible, cx).await;
        cx.background_executor()
            .timer(Duration::from_millis(2300))
            .await;
        assert!(allocated() + one > shown, "a visible window lost buffers");

        native.orderOut(None);
        wait_for_visibility(handle, WindowVisibility::Hidden, cx).await;
        pause(cx).await;
        assert!(allocated() + one > shown, "the window was only just hidden");
        cx.background_executor()
            .timer(Duration::from_millis(2300))
            .await;
        assert!(allocated() + one <= shown, "{} of {shown}", allocated());
        assert_eq!(drawable_size(), size);
        assert_eq!(contents(), picture);
    }
    // Closing the window drops a timer that is still running.
    native.orderBack(None);
    wait_for_visibility(handle, WindowVisibility::Visible, cx).await;
    native.orderOut(None);
    wait_for_visibility(handle, WindowVisibility::Hidden, cx).await;
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
    cx.background_executor()
        .timer(Duration::from_millis(2300))
        .await;
    BufferRelease::set_delay(Duration::from_secs(30));
}

#[test]
async fn unchanged_frames_skip_metal_presentation(cx: &mut AsyncApp) {
    use gpui::{
        AnyWindowHandle, AtlasKey, ContentMask, DevicePixels, DrawOutcome, ImageId, Platform as _,
        Quad, RenderImageParams, ScaledPixels, Scene, WindowBackgroundAppearance, WindowParams,
    };
    use std::borrow::Cow;

    fn scene_with_quad(x: f32) -> Scene {
        let mut scene = Scene::default();
        let bounds = Bounds::new(
            point(ScaledPixels(x), ScaledPixels(0.)),
            size(ScaledPixels(40.), ScaledPixels(40.)),
        );
        scene.insert_primitive(Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();
        scene
    }

    let handle: AnyWindowHandle = open_window(false, cx).await.into();
    let platform = gpui_platform_macos::MacPlatform::new(false);
    let mut window = platform
        .open_window(
            handle,
            WindowParams {
                window_bounds: WindowBounds::Windowed(Bounds::new(
                    point(px(120.), px(120.)),
                    size(px(240.), px(160.)),
                )),
                titlebar: None,
                kind: WindowKind::Normal,
                is_movable: true,
                app_owns_titlebar_drag: false,
                is_resizable: true,
                is_minimizable: true,
                focus: false,
                show: false,
                icon: None,
                display_id: None,
                app_id: None,
                window_min_size: None,
                tabbing_identifier: None,
                use_display_p3: false,
            },
        )
        .unwrap();

    fn present_until_ready(draw: impl Fn() -> DrawOutcome, step: &str) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut outcome = draw();
        while outcome == DrawOutcome::Deferred && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
            outcome = draw();
        }
        assert_eq!(outcome, DrawOutcome::Presented, "{step}: draw must present");
    }

    fn assert_presents_once(window: &dyn gpui::PlatformWindow, scene: &Scene, step: &str) {
        present_until_ready(|| window.draw_if_changed(scene), step);
        assert_eq!(
            window.draw_if_changed(scene),
            DrawOutcome::Unchanged,
            "{step}: repeated identical scene must skip presentation"
        );
        assert_eq!(
            window.draw_if_changed(scene),
            DrawOutcome::Unchanged,
            "{step}: further identical scene must keep skipping"
        );
    }

    let first = scene_with_quad(0.);
    let moved = scene_with_quad(24.);

    assert_presents_once(window.as_ref(), &first, "initial frame");
    assert_presents_once(window.as_ref(), &moved, "moved quad");
    assert_presents_once(window.as_ref(), &first, "restored quad");

    // Forced draw() still presents even when the scene matches, then draw_if_changed skips again.
    present_until_ready(|| window.draw(&first), "forced draw");
    assert_eq!(window.draw_if_changed(&first), DrawOutcome::Unchanged);

    // Resizing runs on the foreground queue and invalidates the shown frame.
    window.resize(size(px(360.), px(240.)));
    platform.foreground_executor().spawn(async {}).await;
    assert_eq!(window.content_size(), size(px(360.), px(240.)));
    assert_presents_once(window.as_ref(), &first, "after resize");

    // Changing transparency invalidates the shown frame.
    window.set_background_appearance(WindowBackgroundAppearance::Transparent);
    assert_presents_once(window.as_ref(), &first, "after transparency change");

    // Writing to the sprite atlas and removing the texture slot both invalidate the shown frame.
    let key = AtlasKey::Image(RenderImageParams {
        image_id: ImageId(901),
        frame_index: 0,
    });
    window
        .sprite_atlas()
        .get_or_insert_with(key.clone(), &mut || {
            Ok(Some((
                size(DevicePixels(4), DevicePixels(4)),
                Cow::Borrowed(&[255u8; 4 * 4 * 4]),
            )))
        })
        .unwrap();
    assert_presents_once(window.as_ref(), &first, "after atlas upload");

    window.sprite_atlas().remove(&key);
    assert_presents_once(window.as_ref(), &first, "after atlas texture removal");

    // Display link stays paused after skipping unchanged frames on an idle window.
    let debug = window.debug_state();
    if debug["frame_source"]["kind"] == "CADisplayLink" {
        assert_eq!(debug["frame_source"]["paused"], true, "{debug}");
    }

    drop(window);
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}
