use super::{
    super::WindowsDragDropHandler, drop_files_global, inspect_window_on, with_custom_title_bar,
};
use crate::{
    WindowsPlatform,
    messages::WM_GPUI_FORCE_UPDATE_WINDOW,
    system_settings::WheelScrollAmount,
    window::{WindowsWindow, WindowsWindowInner},
};
use futures::{FutureExt, StreamExt, channel::mpsc};
use gpui::{
    App, Bounds, DispatchEventResult, FileDragPaths, FileDropEvent, InputHandler, MouseButton,
    Pixels, PlatformInput, PlatformInputHandler, PlatformWindow as _, Point, ScrollDelta,
    ScrollSource, UTF16Selection, Window, WindowBounds, point, px, size,
};
use std::{
    cell::{Cell, RefCell},
    mem::ManuallyDrop,
    ops::Range,
    path::PathBuf,
    rc::Rc,
    time::Duration,
};
use windows::{
    Win32::{
        Foundation::{HGLOBAL, HWND, LPARAM, POINT, POINTL, WPARAM},
        Graphics::{Dwm::DwmFlush, Gdi::ClientToScreen},
        System::{
            Com::{
                DVASPECT_CONTENT, FORMATETC, IDataObject, STGMEDIUM, STGMEDIUM_0, TYMED_HGLOBAL,
            },
            Memory::{GMEM_MOVEABLE, GMEM_ZEROINIT, GlobalAlloc},
            Ole::{
                CF_HDROP, CF_UNICODETEXT, CLIPBOARD_FORMAT, DROPEFFECT, DROPEFFECT_COPY,
                DROPEFFECT_NONE, IDropTarget,
            },
            SystemServices::{MK_CONTROL, MK_LBUTTON, MK_RBUTTON, MK_SHIFT, MK_XBUTTON1},
        },
        UI::{
            Input::{
                KeyboardAndMouse::{GetCapture, VK_F8, VK_RETURN},
                Pointer::POINTER_FLAGS,
            },
            Shell::SHCreateDataObject,
            WindowsAndMessaging::*,
        },
    },
    core::Owned,
};

#[test]
fn handled_keys_end_the_pending_dead_key() -> anyhow::Result<()> {
    use windows::{
        Win32::UI::Input::KeyboardAndMouse::{
            ActivateKeyboardLayout, GetKeyboardLayoutList, GetKeyboardState, HKL, KLF_NOTELLSHELL,
            LoadKeyboardLayoutW, MAPVK_VK_TO_VSC, MapVirtualKeyW, SetKeyboardState,
            UnloadKeyboardLayout, VK_A, VK_BACK, VK_CONTROL, VK_E, VK_ESCAPE, VK_F9, VK_LEFT,
            VK_OEM_7, VK_Q, VK_TAB,
        },
        core::w,
    };

    // Each case presses the dead key `'`, then `key` with or without control, then `e`.
    let cases = [
        (VK_BACK, false, "'<backspace>e"),
        (VK_RETURN, false, "'<enter>e"),
        (VK_BACK, true, "'<backspace>e"),
        (VK_RETURN, true, "'<enter>e"),
        (VK_ESCAPE, false, "'<escape>e"),
        // The window doesn't handle Tab, so Windows translates it as well.
        (VK_TAB, false, "'e"),
        // The app gets the accent with these letters, so the next letter has none.
        (VK_A, false, "<a (Some(\"á\"), false)>e"),
        (VK_Q, false, "<q (Some(\"'q\"), false)>e"),
        // Windows keeps the dead key pending for these two.
        (VK_LEFT, false, "<left>é"),
        (VK_A, true, "<a>é"),
    ];
    let expected = cases.map(|(.., expected)| expected);

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let typed = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let (send, mut received) = mpsc::unbounded();
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(
                    cx.clone(),
                    Box::new(Commit(send.clone())),
                ));
            inner.state.callbacks.input.set(Box::new(move |event| {
                let mut propagate = true;
                if let PlatformInput::KeyDown(event) = event
                    && let key @ ("a" | "backspace" | "enter" | "escape" | "left" | "q" | "f8") =
                        event.keystroke.key.as_str()
                {
                    propagate = false;
                    // With a character and this preference, a text field skips key bindings.
                    let types = (
                        event.keystroke.key_char.as_ref(),
                        event.prefer_character_input,
                    );
                    let _ = send.unbounded_send(match types {
                        (None, false) => format!("<{key}>"),
                        types => format!("<{key} {types:?}>"),
                    });
                }
                DispatchEventResult {
                    propagate,
                    default_prevented: false,
                }
            }));

            let mut saved = [0; 256];
            // SAFETY: The array has 256 entries.
            unsafe { GetKeyboardState(&mut saved).unwrap() };
            let mut typed = Vec::new();
            // SAFETY: Windows fills at most the length of the list, and the identifier is static.
            let (layout, known, previous) = unsafe {
                let mut layouts = vec![HKL::default(); GetKeyboardLayoutList(None) as usize];
                GetKeyboardLayoutList(Some(&mut layouts));
                let us_international = w!("00020409");
                let layout = LoadKeyboardLayoutW(us_international, KLF_NOTELLSHELL).unwrap();
                let previous = ActivateKeyboardLayout(layout, KLF_NOTELLSHELL).unwrap();
                (layout, layouts.contains(&layout), previous)
            };
            for (key, control, _) in cases {
                let mut text = String::new();
                // Windows queues the character that a key types behind the F8 that follows the key.
                // F9 types nothing, and its F8 comes after the last character.
                let keys = [
                    (VK_OEM_7, false),
                    (key, control),
                    (VK_E, false),
                    (VK_F9, false),
                ];
                for (vkey, control) in keys {
                    let mut state = [0; 256];
                    state[VK_CONTROL.0 as usize] = if control { 0x80 } else { 0 };
                    // SAFETY: The array has 256 entries and changes only this thread's keys. The
                    // messages target a live test HWND and carry only values.
                    unsafe {
                        SetKeyboardState(&state).unwrap();
                        // The message loop translates the key. The F8 tells when it is done.
                        for vkey in [vkey, VK_F8] {
                            let scan_code = MapVirtualKeyW(vkey.0.into(), MAPVK_VK_TO_VSC);
                            let lparam = LPARAM(1 | (scan_code as isize) << 16);
                            PostMessageW(Some(hwnd), WM_KEYDOWN, WPARAM(vkey.0.into()), lparam)
                                .unwrap();
                        }
                    }
                    while let Some(event) = received.next().await
                        && event != "<f8>"
                    {
                        // Typing an empty text would delete the selection.
                        text.push_str(if event.is_empty() { "<empty>" } else { &event });
                    }
                }
                typed.push(text);
            }
            // SAFETY: As above. This thread stops using the layout before it is unloaded.
            unsafe {
                SetKeyboardState(&saved).unwrap();
                ActivateKeyboardLayout(previous, KLF_NOTELLSHELL).unwrap();
                // Windows would keep a loaded layout in the user's list after the process ends.
                if !known {
                    UnloadKeyboardLayout(layout).unwrap();
                }
            }
            typed
        },
    )?;
    assert_eq!(typed, expected);
    Ok(())
}

#[test]
fn function_key_messages_reach_the_window_in_order() -> anyhow::Result<()> {
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (down, up) = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |_, hwnd, _| {
            let (send, mut received) = mpsc::unbounded();
            let inner = platform.window_for_test(hwnd).unwrap();
            inner.state.callbacks.input.set(Box::new(move |event| {
                if matches!(event, PlatformInput::KeyDown(_) | PlatformInput::KeyUp(_)) {
                    let _ = send.unbounded_send(event);
                }
                DispatchEventResult {
                    propagate: false,
                    default_prevented: false,
                }
            }));
            // Key down goes through the message loop's accelerator translation.
            let key = WPARAM(VK_F8.0.into());
            let down = 1 | (0x42 << 16);
            // SAFETY: Both messages target a live test HWND and carry only values.
            unsafe {
                PostMessageW(Some(hwnd), WM_KEYDOWN, key, LPARAM(down)).unwrap();
                PostMessageW(Some(hwnd), WM_KEYUP, key, LPARAM(down | (3 << 30))).unwrap();
            }
            (received.next().await, received.next().await)
        },
    )?;
    assert!(
        matches!(down, Some(PlatformInput::KeyDown(event)) if event.keystroke.key == "f8" && !event.is_held)
    );
    assert!(matches!(up, Some(PlatformInput::KeyUp(event)) if event.keystroke.key == "f8"));
    Ok(())
}

#[test]
fn a_key_reaches_the_app_once_from_any_message_loop() -> anyhow::Result<()> {
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let results = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |_, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            [(true, true), (true, false), (false, true), (false, false)].map(
                |(foreign, handled)| {
                    let keys = Rc::new(RefCell::new(Vec::new()));
                    inner.state.callbacks.input.set(Box::new({
                        let keys = keys.clone();
                        move |event| {
                            if let PlatformInput::KeyDown(event) = event {
                                keys.borrow_mut().push(event.keystroke.key);
                            }
                            DispatchEventResult {
                                propagate: !handled,
                                default_prevented: false,
                            }
                        }
                    }));
                    let mut msg = MSG::default();
                    let mut take = |message| {
                        // SAFETY: This only takes messages of the live test HWND from this thread's queue.
                        let found = unsafe {
                            PeekMessageW(&mut msg, Some(hwnd), message, message, PM_REMOVE)
                        };
                        found.as_bool().then_some(msg)
                    };
                    // SAFETY: The message targets a live test HWND and carries only values.
                    unsafe {
                        let key = WPARAM(VK_RETURN.0.into());
                        PostMessageW(Some(hwnd), WM_KEYDOWN, key, LPARAM(1 | (0x1c << 16)))
                            .unwrap();
                    }
                    if foreign {
                        let msg = take(WM_KEYDOWN).unwrap();
                        // SAFETY: The message was retrieved on this thread.
                        unsafe {
                            _ = TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                    } else {
                        while keys.borrow().is_empty() {
                            platform.dispatch_next_message_for_test(Duration::MAX);
                        }
                    }
                    let characters = std::iter::from_fn(|| take(WM_CHAR)).count();
                    (keys.take(), characters)
                },
            )
        },
    )?;
    let expected = [0, 1, 0, 1].map(|characters| (vec!["enter".into()], characters));
    assert_eq!(results, expected);
    Ok(())
}

#[test]
fn handled_side_button_messages_return_true() -> anyhow::Result<()> {
    use gpui::NavigationDirection::{Back, Forward};
    use windows::Win32::System::SystemServices::MK_XBUTTON2;

    let (events, results) = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let events = Rc::new(RefCell::new(Vec::new()));
        inner.state.callbacks.input.set(Box::new({
            let events = events.clone();
            move |event| {
                match event {
                    PlatformInput::MouseDown(e) => events.borrow_mut().push((e.button, true)),
                    PlatformInput::MouseUp(e) => events.borrow_mut().push((e.button, false)),
                    _ => {}
                }
                DispatchEventResult {
                    propagate: false,
                    default_prevented: true,
                }
            }
        }));
        let mut results = Vec::new();
        for (button, flag) in [(XBUTTON1, MK_XBUTTON1), (XBUTTON2, MK_XBUTTON2)] {
            let id = (button as usize) << 16;
            for (msg, flags) in [(WM_XBUTTONDOWN, flag.0 as usize), (WM_XBUTTONUP, 0)] {
                // SAFETY: Only scalar mouse messages go to this test's own HWND.
                let result = unsafe { SendMessageW(hwnd, msg, Some(WPARAM(id | flags)), None) };
                results.push(result.0);
            }
        }
        (events.take(), results)
    })?;
    assert_eq!(
        events,
        [
            (MouseButton::Navigate(Back), true),
            (MouseButton::Navigate(Back), false),
            (MouseButton::Navigate(Forward), true),
            (MouseButton::Navigate(Forward), false),
        ]
    );
    assert_eq!(results, [1, 1, 1, 1]);
    Ok(())
}

#[test]
fn held_modifiers_are_released_when_the_window_loses_focus() -> anyhow::Result<()> {
    use gpui::Modifiers;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardState, SetKeyboardState, VK_CONTROL,
    };

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (held, released) = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let mut saved = [0; 256];
            // SAFETY: Both arrays have 256 entries. Only this thread's input state changes.
            unsafe {
                GetKeyboardState(&mut saved).unwrap();
                let mut control = saved;
                control[VK_CONTROL.0 as usize] |= 0x80;
                SetKeyboardState(&control).unwrap();
            }
            inner.handle_keydown_msg(WPARAM(VK_CONTROL.0.into()), LPARAM(1));
            let held = cx.update(|window, _| window.modifiers()).unwrap();
            let inactive = Some(WPARAM(WA_INACTIVE as usize));
            // SAFETY: The message targets the live test window and carries only integers.
            unsafe { SendMessageW(hwnd, WM_ACTIVATE, inactive, Some(LPARAM(0))) };
            // The window reports activation changes from a foreground task.
            cx.spawn(async |_| {}).await;
            let released = cx.update(|window, _| window.modifiers()).unwrap();
            // SAFETY: The array has 256 entries.
            unsafe { SetKeyboardState(&saved).unwrap() };
            (held, released)
        },
    )?;
    assert_eq!(held, Modifiers::control());
    assert_eq!(released, Modifiers::none());
    Ok(())
}

#[test]
fn capture_lasts_until_the_last_button_is_released() -> anyhow::Result<()> {
    let back = (XBUTTON1 as usize) << 16;
    let (left, right, x1) = (
        MK_LBUTTON.0 as usize,
        MK_RBUTTON.0 as usize,
        MK_XBUTTON1.0 as usize,
    );
    // Each step is a message, its `wParam`, and whether the window owns the capture afterwards.
    // The flags in `wParam` name the buttons that are down after the message.
    let sequences = [
        vec![
            (WM_LBUTTONDOWN, left, true),
            (WM_RBUTTONDOWN, left | right, true),
            (WM_RBUTTONUP, left, true),
            (WM_LBUTTONUP, 0, false),
        ],
        vec![
            (WM_LBUTTONDOWN, left, true),
            (WM_RBUTTONDOWN, left | right, true),
            (WM_LBUTTONUP, right, true),
            (WM_RBUTTONUP, 0, false),
        ],
        vec![
            (WM_LBUTTONDOWN, left, true),
            (WM_XBUTTONDOWN, back | left | x1, true),
            (WM_XBUTTONUP, back | left, true),
            (WM_LBUTTONUP, 0, false),
        ],
        // Shift and control are reported in the same flags, but they aren't buttons.
        vec![
            (WM_LBUTTONDOWN, left, true),
            (WM_LBUTTONUP, (MK_SHIFT | MK_CONTROL).0 as usize, false),
        ],
    ];
    for steps in sequences {
        let (expected, captured): (Vec<_>, Vec<_>) =
            with_custom_title_bar(move |_, hwnd, _, _| {
                steps
                    .into_iter()
                    .map(|(message, flags, expected)| {
                        let position = LPARAM(64 | (80 << 16));
                        // SAFETY: The HWND belongs to this UI thread. The messages contain only
                        // packed integer coordinates and button flags.
                        let captured = unsafe {
                            SendMessageW(hwnd, message, Some(WPARAM(flags)), Some(position));
                            GetCapture() == hwnd
                        };
                        ((message, expected), (message, captured))
                    })
                    .unzip()
            })?;
        assert_eq!(captured, expected);
    }
    Ok(())
}

#[test]
fn returning_to_the_same_position_delivers_one_mouse_move() -> anyhow::Result<()> {
    use windows::Win32::UI::Controls::WM_MOUSELEAVE;

    let moves = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let moves = Rc::new(RefCell::new(Vec::new()));
        inner.state.callbacks.input.set(Box::new({
            let moves = moves.clone();
            move |event| {
                match event {
                    PlatformInput::MouseMove(e) => moves.borrow_mut().push(Some(e.position)),
                    PlatformInput::MouseExited(_) => moves.borrow_mut().push(None),
                    _ => {}
                }
                DispatchEventResult::default()
            }
        }));
        let position = LPARAM(16 | (32 << 16));
        // SAFETY: The test owns this hidden window. No message carries pointers.
        unsafe {
            SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(position));
            SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(position));
            SendMessageW(hwnd, WM_MOUSELEAVE, None, None);
            SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(position));
            SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(position));
        }
        moves.take()
    })?;
    assert!(
        matches!(moves.as_slice(), [Some(first), None, Some(last)] if first == last),
        "{moves:?}"
    );
    Ok(())
}

#[test]
fn a_repeated_title_bar_move_is_ignored_unless_a_press_came_before() -> anyhow::Result<()> {
    use gpui::Platform as _;

    let steps = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let moves = Rc::new(Cell::new(0));
        inner.state.callbacks.input.set(Box::new({
            let moves = moves.clone();
            move |event| {
                if matches!(event, PlatformInput::MouseMove(_)) {
                    moves.set(moves.get() + 1);
                }
                DispatchEventResult {
                    propagate: true,
                    default_prevented: false,
                }
            }
        }));
        let send = |message, x: isize| {
            let position = LPARAM(x | (16 << 16));
            inner.handle_msg(hwnd, message, WPARAM(HTCAPTION as usize), position)
        };
        send(WM_NCMOUSEMOVE, 16);
        [(false, 16), (false, 17), (true, 17)].map(|(press, x)| {
            if press {
                assert_eq!(send(WM_NCLBUTTONDOWN, x), None);
            }
            platform.hide_cursor_until_mouse_moves();
            moves.set(0);
            send(WM_NCMOUSEMOVE, x);
            (moves.get(), platform.is_cursor_visible())
        })
    })?;
    assert_eq!(steps, [(0, false), (1, true), (1, true)]);
    Ok(())
}

#[test]
fn title_bar_tab_drag_holds_the_capture_until_release() -> anyhow::Result<()> {
    use gpui::{
        AppContext, Context, Empty, InteractiveElement, IntoElement, ParentElement, Render,
        StatefulInteractiveElement, Styled, WindowControlArea, div,
    };

    struct TitleBar;
    impl Render for TitleBar {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .window_control_area(WindowControlArea::Drag)
                .child(
                    div()
                        .id("tab")
                        .size_full()
                        // Without this, Windows moves the window instead.
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .on_drag((), |_, _, _, cx| cx.new(|_| Empty)),
                )
        }
    }

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (captured, dragging, released, dropped) = inspect_window_on(
        platform,
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            cx.update(|window, cx| {
                window.replace_root(cx, |_, _| TitleBar);
                window.draw(cx).clear(cx);
            })
            .unwrap();
            let mut press = POINT { x: 32, y: 32 };
            // SAFETY: The test HWND is live and press is writable.
            unsafe { ClientToScreen(hwnd, &mut press).ok().unwrap() };
            let press = LPARAM((press.x as u16 as u32 | (press.y as u32) << 16) as isize);
            let outside = LPARAM(-32i16 as u16 as isize | (32 << 16));
            let held = WPARAM(MK_LBUTTON.0 as usize);

            // SAFETY: The HWND belongs to this UI thread and the messages carry only integers.
            let captured = unsafe {
                let caption = Some(WPARAM(HTCAPTION as usize));
                SendMessageW(hwnd, WM_NCLBUTTONDOWN, caption, Some(press));
                GetCapture() == hwnd
            };
            // With the capture, Windows reports the pointer outside the window as client messages.
            // SAFETY: As above.
            unsafe { SendMessageW(hwnd, WM_MOUSEMOVE, Some(held), Some(outside)) };
            let dragging = cx.update(|_, cx| cx.has_active_drag()).unwrap();
            // SAFETY: As above.
            let released = unsafe {
                SendMessageW(hwnd, WM_LBUTTONUP, None, Some(outside));
                GetCapture().is_invalid()
            };
            let dropped = !cx.update(|_, cx| cx.has_active_drag()).unwrap();
            (captured, dragging, released, dropped)
        },
    )?;
    assert!(
        captured,
        "a drag from the title bar stops at the window edge"
    );
    assert!(dragging && released && dropped);
    Ok(())
}

#[test]
fn caption_drag_starts_while_the_left_button_is_held() -> anyhow::Result<()> {
    use gpui::{
        AppContext, Context, Empty, InteractiveElement, IntoElement, Render,
        StatefulInteractiveElement, Styled, WindowControlArea, div,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardState, SetKeyboardState, VK_LBUTTON,
    };

    struct Tab;
    impl Render for Tab {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("tab")
                .size_full()
                .window_control_area(WindowControlArea::Drag)
                .on_drag((), |_, _, _, cx| cx.new(|_| Empty))
        }
    }

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (dragging, exits) = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            cx.update(|window, cx| {
                window.replace_root(cx, |_, _| Tab);
                window.draw(cx).clear(cx);
            })
            .unwrap();
            // Deliver the press to GPUI without entering the native window move loop.
            let inner = platform.window_for_test(hwnd).unwrap();
            let mut dispatch = inner.state.callbacks.input.take().unwrap();
            let exits = Rc::new(RefCell::new(Vec::new()));
            let observed = exits.clone();
            inner.state.callbacks.input.set(Box::new(move |event| {
                if let PlatformInput::MouseExited(exit) = &event {
                    observed.borrow_mut().push(exit.pressed_button);
                }
                let mut result = dispatch(event);
                result.propagate = false;
                result
            }));

            let caption = Some(WPARAM(HTCAPTION as usize));
            let screen = |x| {
                let mut point = POINT { x, y: 32 };
                // SAFETY: The test HWND is live and point is writable.
                unsafe { ClientToScreen(hwnd, &mut point).ok().unwrap() };
                LPARAM((point.x as u16 as u32 | (point.y as u32) << 16) as isize)
            };
            let (down, moved) = (screen(32), screen(96));
            // SendMessageW does not update the thread's keyboard state.
            // SAFETY: Both arrays have 256 entries. Only this thread's input state
            // changes and both messages target its own live HWND.
            unsafe {
                let mut saved = [0; 256];
                GetKeyboardState(&mut saved).unwrap();
                let mut held = saved;
                held[VK_LBUTTON.0 as usize] |= 0x80;
                SetKeyboardState(&held).unwrap();
                SendMessageW(hwnd, WM_NCLBUTTONDOWN, caption, Some(down));
                SendMessageW(hwnd, WM_NCMOUSEMOVE, caption, Some(moved));
                inner.handle_msg(hwnd, WM_NCMOUSELEAVE, WPARAM(0), LPARAM(0));
                SetKeyboardState(&saved).unwrap();
            }
            (
                cx.update(|_, cx| cx.has_active_drag()).unwrap(),
                exits.take(),
            )
        },
    )?;
    assert!(dragging);
    assert_eq!(exits, [Some(MouseButton::Left)]);
    Ok(())
}

#[test]
fn title_bar_reports_the_back_and_forward_buttons() -> anyhow::Result<()> {
    use gpui::NavigationDirection::{Back, Forward};

    let events = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let events = Rc::new(RefCell::new(Vec::new()));
        inner.state.callbacks.input.set(Box::new({
            let events = events.clone();
            move |event| {
                events.borrow_mut().extend(match event {
                    PlatformInput::MouseDown(event) => Some(("down", event.button)),
                    PlatformInput::MouseUp(event) => Some(("up", event.button)),
                    _ => None,
                });
                DispatchEventResult {
                    propagate: false,
                    default_prevented: false,
                }
            }
        }));
        for (message, button) in [
            (WM_NCXBUTTONDOWN, XBUTTON1),
            (WM_NCXBUTTONUP, XBUTTON1),
            (WM_NCXBUTTONDBLCLK, XBUTTON1),
            (WM_NCXBUTTONUP, XBUTTON1),
            (WM_NCXBUTTONDOWN, XBUTTON2),
            (WM_NCXBUTTONUP, XBUTTON2),
        ] {
            let flags = WPARAM(HTCAPTION as usize | (button as usize) << 16);
            // SAFETY: The messages target the live test window and carry only integers.
            unsafe { SendMessageW(hwnd, message, Some(flags), Some(LPARAM(0x0010_0010))) };
        }
        events.take()
    })?;
    let [back, forward] = [Back, Forward].map(MouseButton::Navigate);
    assert_eq!(
        events,
        [
            ("down", back),
            ("up", back),
            ("down", back),
            ("up", back),
            ("down", forward),
            ("up", forward),
        ]
    );
    Ok(())
}

#[test]
fn a_windows_key_release_has_the_name_of_its_press() -> anyhow::Result<()> {
    use gpui::Modifiers;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardState, MAPVK_VK_TO_VSC, MapVirtualKeyW, SetKeyboardState, VIRTUAL_KEY, VK_0,
        VK_9, VK_SHIFT,
    };

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let result = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |_, hwnd, _| {
            let mods = Modifiers::none();
            let shift = Modifiers {
                shift: true,
                ..mods
            };
            let (key, down, base, shifted) = (VK_0.0..=VK_9.0).find_map(|value| {
                let key = VIRTUAL_KEY(value);
                // SAFETY: Mapping only reads the calling thread's keyboard layout.
                let scan = unsafe { MapVirtualKeyW(value.into(), MAPVK_VK_TO_VSC) };
                let down = LPARAM(1 | ((scan as isize & 0xff) << 16));
                let base = crate::keyboard::parse_normal_key(key, down, mods)?.0.key;
                let shifted = crate::keyboard::parse_normal_key(key, down, shift)?.0.key;
                (base != shifted).then_some((WPARAM(value.into()), down, base, shifted))
            })?;
            let inner = platform.window_for_test(hwnd).unwrap();
            let events = Rc::new(RefCell::new(Vec::new()));
            inner.state.callbacks.input.set(Box::new({
                let events = events.clone();
                move |event| {
                    match event {
                        PlatformInput::KeyDown(event) => events.borrow_mut().push((
                            true,
                            event.is_held,
                            event.keystroke.key,
                            event.keystroke.modifiers,
                        )),
                        PlatformInput::KeyUp(event) => events.borrow_mut().push((
                            false,
                            false,
                            event.keystroke.key,
                            event.keystroke.modifiers,
                        )),
                        _ => {}
                    }
                    DispatchEventResult {
                        propagate: false,
                        default_prevented: false,
                    }
                }
            }));

            struct RestoreKeyboard([u8; 256]);
            impl Drop for RestoreKeyboard {
                fn drop(&mut self) {
                    // SAFETY: The saved array has 256 entries and belongs to this thread.
                    let _ = unsafe { SetKeyboardState(&self.0) };
                }
            }

            let mut saved = [0; 256];
            // SAFETY: The buffer has 256 entries.
            unsafe { GetKeyboardState(&mut saved) }.ok()?;
            let _restore = RestoreKeyboard(saved);
            let mut shifted_state = [0; 256];
            shifted_state[VK_SHIFT.0 as usize] = 0x80;
            let up = LPARAM(down.0 | (3 << 30));
            // SAFETY: These arrays change only the calling thread's keyboard state.
            unsafe { SetKeyboardState(&shifted_state) }.ok()?;
            inner.handle_keydown_msg(key, down);
            unsafe { SetKeyboardState(&[0; 256]) }.ok()?;
            inner.handle_keydown_msg(key, LPARAM(down.0 | (1 << 30)));
            inner.handle_msg(hwnd, WM_KEYUP, key, up);
            inner.handle_keydown_msg(key, down);
            inner.handle_msg(hwnd, WM_KEYUP, key, up);
            unsafe { SetKeyboardState(&shifted_state) }.ok()?;
            inner.handle_keydown_msg(key, down);
            unsafe { SetKeyboardState(&[0; 256]) }.ok()?;
            inner.handle_msg(hwnd, WM_SYSKEYUP, key, up);
            Some((base, shifted, events.take()))
        },
    )?;
    let (base, shifted, events) = result.ok_or_else(|| {
        anyhow::anyhow!("could not exercise a shifted digit on the test keyboard")
    })?;
    let mods = Modifiers::none();
    assert_eq!(
        events,
        [
            (true, false, shifted.clone(), mods),
            (true, true, base.clone(), mods),
            (false, false, shifted.clone(), mods),
            (true, false, base.clone(), mods),
            (false, false, base, mods),
            (true, false, shifted.clone(), mods),
            (false, false, shifted, mods),
        ]
    );
    Ok(())
}

#[test]
fn client_drag_captures_until_release_and_wheels_use_screen_coordinates() -> anyhow::Result<()> {
    let (captured, released, events, scale) =
        with_custom_title_bar(|window, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let wheel_settings = &inner.system_settings().mouse_wheel_settings;
            wheel_settings
                .wheel_scroll_lines
                .set(WheelScrollAmount::Units(3));
            wheel_settings
                .wheel_scroll_chars
                .set(WheelScrollAmount::Units(3));
            let events = Rc::new(RefCell::new(Vec::new()));
            inner.state.callbacks.input.set(Box::new({
                let events = events.clone();
                move |event| {
                    events.borrow_mut().push(event);
                    DispatchEventResult {
                        propagate: false,
                        default_prevented: false,
                    }
                }
            }));
            let coords = |x: i32, y: i32| LPARAM(((x & 0xffff) | (y << 16)) as isize);
            let mut screen = POINT { x: 64, y: 80 };
            // SAFETY: The HWND belongs to this UI thread. The messages contain only
            // packed integer coordinates, button flags and signed wheel deltas.
            unsafe {
                SendMessageW(hwnd, WM_LBUTTONDOWN, Some(WPARAM(1)), Some(coords(64, 80)));
                SendMessageW(hwnd, WM_MOUSEMOVE, Some(WPARAM(1)), Some(coords(160, 120)));
                let captured = GetCapture() == hwnd;
                SendMessageW(hwnd, WM_LBUTTONUP, None, Some(coords(160, 120)));
                let released = GetCapture().is_invalid();
                ClientToScreen(hwnd, &mut screen).ok().unwrap();
                for message in [WM_MOUSEWHEEL, WM_MOUSEHWHEEL] {
                    for delta in [120i16, -120] {
                        SendMessageW(
                            hwnd,
                            message,
                            Some(WPARAM((delta as u16 as usize) << 16)),
                            Some(coords(screen.x, screen.y)),
                        );
                    }
                }
                let min = WPARAM((i16::MIN as u16 as usize) << 16);
                inner.handle_msg(hwnd, WM_MOUSEHWHEEL, min, coords(screen.x, screen.y));
                (captured, released, events, window.scale_factor())
            }
        })?;
    assert!(captured && released);
    let mut events = events.take().into_iter();
    let start = point(px(64. / scale), px(80. / scale));
    let end = point(px(160. / scale), px(120. / scale));
    assert!(
        matches!(events.next(), Some(PlatformInput::MouseDown(e)) if e.button == MouseButton::Left && e.position == start)
    );
    assert!(
        matches!(events.next(), Some(PlatformInput::MouseMove(e)) if e.pressed_button == Some(MouseButton::Left) && e.position == end)
    );
    assert!(
        matches!(events.next(), Some(PlatformInput::MouseUp(e)) if e.button == MouseButton::Left && e.position == end)
    );
    for (horizontal, sign) in [(false, 1.), (false, -1.), (true, -1.), (true, 1.)] {
        let Some(PlatformInput::Scroll(event)) = events.next() else {
            panic!("missing wheel event")
        };
        assert_eq!(event.position, start);
        assert_eq!(event.source, ScrollSource::Pointer);
        let ScrollDelta::Lines(delta) = event.delta else {
            panic!("expected discrete wheel")
        };
        let (axis, other) = if horizontal || event.modifiers.shift {
            (delta.x, delta.y)
        } else {
            (delta.y, delta.x)
        };
        assert_eq!(other, 0.);
        assert_eq!(axis.signum(), sign);
    }
    let Some(PlatformInput::Scroll(event)) = events.next() else {
        panic!("missing minimum horizontal wheel delta");
    };
    assert!(matches!(event.delta, ScrollDelta::Lines(d) if d == point(32768.0/120.0*3.0,0.0)));
    Ok(())
}

#[test]
fn wheel_messages_use_the_wheel_settings_and_modifiers() -> anyhow::Result<()> {
    let events = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let settings = &inner.system_settings().mouse_wheel_settings;
        settings.wheel_scroll_chars.set(WheelScrollAmount::Units(5));
        let events = Rc::new(RefCell::new(Vec::new()));
        inner.state.callbacks.input.set(Box::new({
            let events = events.clone();
            move |event| {
                if let PlatformInput::Scroll(event) = event {
                    events.borrow_mut().push((
                        event.delta,
                        event.modifiers.shift,
                        event.modifiers.control,
                    ));
                }
                DispatchEventResult {
                    propagate: false,
                    default_prevented: false,
                }
            }
        }));
        for (message, setting, delta, flags) in [
            (WM_MOUSEWHEEL, WheelScrollAmount::Page, 120i16, 0),
            (WM_MOUSEWHEEL, WheelScrollAmount::Page, -60, 0),
            (WM_MOUSEWHEEL, WheelScrollAmount::Units(3), 60, MK_CONTROL.0),
            (WM_MOUSEWHEEL, WheelScrollAmount::Units(0), 120, 0),
            (WM_MOUSEWHEEL, WheelScrollAmount::Page, 60, MK_SHIFT.0),
            (
                WM_MOUSEHWHEEL,
                WheelScrollAmount::Units(3),
                120,
                (MK_CONTROL | MK_SHIFT).0,
            ),
            (WM_MOUSEHWHEEL, WheelScrollAmount::Units(3), -60, 0),
        ] {
            settings.wheel_scroll_lines.set(setting);
            let wheel = WPARAM(((delta as u16 as usize) << 16) | flags as usize);
            // SAFETY: Only the hidden test window receives the packed wheel delta.
            unsafe { SendMessageW(hwnd, message, Some(wheel), Some(LPARAM(0))) };
        }
        events.take()
    })?;
    let [
        (ScrollDelta::Pages(up), false, false),
        (ScrollDelta::Pages(down), false, false),
        (ScrollDelta::Lines(lines), false, true),
        (ScrollDelta::Lines(disabled), false, false),
        (ScrollDelta::Lines(shifted), true, false),
        (ScrollDelta::Lines(horizontal), true, true),
        (ScrollDelta::Lines(reverse), false, false),
    ] = events.as_slice()
    else {
        panic!("unexpected wheel events: {events:?}")
    };
    assert_eq!(*up, point(0., 1.));
    assert_eq!(*down, point(0., -0.5));
    assert_eq!(*lines, point(0., 1.5));
    assert_eq!(*disabled, point(0., 0.));
    assert_eq!(*shifted, point(2.5, 0.));
    assert_eq!(*horizontal, point(-5., 0.));
    assert_eq!(*reverse, point(2.5, 0.));
    Ok(())
}

#[test]
fn character_messages_honor_the_repeat_count() -> anyhow::Result<()> {
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let text = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let (send, mut commits) = mpsc::unbounded();
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(
                    cx.clone(),
                    Box::new(Commit(send)),
                ));
            for (ch, count) in [('a', 1), ('ж', 3), ('😀', 2), ('b', 0)] {
                for &unit in ch.encode_utf16(&mut [0; 2]).iter() {
                    // SAFETY: The test owns this window. WM_CHAR carries a UTF-16 unit and flags.
                    unsafe {
                        SendMessageW(
                            hwnd,
                            WM_CHAR,
                            Some(WPARAM(unit as usize)),
                            Some(LPARAM((0x1e << 16) | count)),
                        );
                    }
                }
            }
            let mut text = String::new();
            while let Ok(commit) = commits.try_recv() {
                text.push_str(&commit);
            }
            text
        },
    )?;
    assert_eq!(text, "aжжж😀😀b");
    Ok(())
}

#[test]
fn page_scroll_wheel_setting_scrolls_one_page() -> anyhow::Result<()> {
    let (up, down) = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let delta = Rc::new(Cell::new(None));
        inner.state.callbacks.input.set(Box::new({
            let delta = delta.clone();
            move |event| {
                if let PlatformInput::Scroll(event) = event {
                    delta.set(Some(event.delta));
                }
                DispatchEventResult {
                    propagate: false,
                    default_prevented: false,
                }
            }
        }));
        inner
            .system_settings()
            .mouse_wheel_settings
            .wheel_scroll_lines
            .set(WheelScrollAmount::Page);
        let notch = |steps: i16| WPARAM((steps as u16 as usize) << 16);
        // SAFETY: The messages carry no pointers and target this live HWND.
        unsafe {
            SendMessageW(hwnd, WM_MOUSEWHEEL, Some(notch(120)), Some(LPARAM(0)));
        }
        let up = delta.take();
        // SAFETY: Same as above.
        unsafe {
            SendMessageW(hwnd, WM_MOUSEWHEEL, Some(notch(-120)), Some(LPARAM(0)));
        }
        let down = delta.take();
        (up, down)
    })?;
    assert!(
        matches!(up, Some(ScrollDelta::Pages(delta)) if delta == point(0.0, 1.0)),
        "expected one page up, got {up:?}"
    );
    assert!(
        matches!(down, Some(ScrollDelta::Pages(delta)) if delta == point(0.0, -1.0)),
        "expected one page down, got {down:?}"
    );
    Ok(())
}

#[test]
fn wheel_scroll_delta_keeps_lines_and_uses_pages_for_pagescroll() {
    use crate::window::events::wheel_scroll_delta;

    assert!(matches!(
        wheel_scroll_delta(true, 1.0, WheelScrollAmount::Page),
        ScrollDelta::Pages(delta) if delta == point(1.0, 0.0)
    ));
    assert!(matches!(
        wheel_scroll_delta(true, -1.0, WheelScrollAmount::Page),
        ScrollDelta::Pages(delta) if delta == point(-1.0, 0.0)
    ));
    assert!(matches!(
        wheel_scroll_delta(false, 2.0, WheelScrollAmount::Page),
        ScrollDelta::Pages(delta) if delta == point(0.0, 2.0)
    ));
    assert!(matches!(
        wheel_scroll_delta(true, 2.0, WheelScrollAmount::Units(3)),
        ScrollDelta::Lines(delta) if delta == point(6.0, 0.0)
    ));
    assert!(matches!(
        wheel_scroll_delta(false, 2.0, WheelScrollAmount::Units(3)),
        ScrollDelta::Lines(delta) if delta == point(0.0, 6.0)
    ));
}

#[test]
fn client_mouse_events_use_message_modifiers() -> anyhow::Result<()> {
    use windows::Win32::System::SystemServices::{MK_CONTROL, MK_LBUTTON, MK_SHIFT, MK_XBUTTON1};
    let modifiers = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let modifiers = Rc::new(RefCell::new(Vec::new()));
        inner.state.callbacks.input.set(Box::new({
            let modifiers = modifiers.clone();
            move |event| {
                let keys = match event {
                    PlatformInput::MouseDown(e) => e.modifiers,
                    PlatformInput::MouseMove(e) => e.modifiers,
                    PlatformInput::MouseUp(e) => e.modifiers,
                    _ => return DispatchEventResult::default(),
                };
                modifiers.borrow_mut().push((keys.shift, keys.control));
                DispatchEventResult::default()
            }
        }));
        let back = u32::from(XBUTTON1) << 16;
        for (msg, flags) in [
            (WM_LBUTTONDOWN, MK_LBUTTON.0 | MK_SHIFT.0),
            (WM_MOUSEMOVE, MK_LBUTTON.0 | MK_SHIFT.0 | MK_CONTROL.0),
            (WM_LBUTTONUP, MK_CONTROL.0),
            (WM_XBUTTONDOWN, back | MK_XBUTTON1.0 | MK_SHIFT.0),
            (WM_XBUTTONUP, back),
        ] {
            // SAFETY: The test owns this window. These mouse messages carry only scalar values.
            unsafe {
                SendMessageW(
                    hwnd,
                    msg,
                    Some(WPARAM(flags as usize)),
                    Some(LPARAM(0x00100010)),
                );
            }
        }
        modifiers.take()
    })?;
    assert_eq!(
        modifiers,
        [
            (true, false),
            (true, true),
            (false, true),
            (true, false),
            (false, false)
        ]
    );
    Ok(())
}

#[test]
fn a_late_release_does_not_end_another_windows_capture() -> anyhow::Result<()> {
    use gpui::{AppContext, Empty, WindowOptions};
    use windows::Win32::System::SystemServices::MK_LBUTTON;
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (transferred, retained, released) = inspect_window_on(
        platform,
        WindowBounds::Windowed,
        None,
        async move |cx, first, _| {
            let second = cx
                .open_window(
                    WindowOptions {
                        show: false,
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| Empty),
                )
                .await
                .unwrap();
            let other = second
                .update(cx, |_, window, _| super::window_hwnd(window))
                .unwrap();
            let left = Some(WPARAM(MK_LBUTTON.0 as usize));
            // SAFETY: Both windows belong to the test thread. These messages carry only scalars.
            unsafe {
                SendMessageW(first, WM_LBUTTONDOWN, left, None);
                SendMessageW(other, WM_LBUTTONDOWN, left, None);
                let transferred = GetCapture() == other;
                SendMessageW(first, WM_LBUTTONUP, None, None);
                let retained = GetCapture() == other;
                SendMessageW(other, WM_LBUTTONUP, None, None);
                (transferred, retained, GetCapture().is_invalid())
            }
        },
    )?;
    assert!(transferred, "the second window did not take capture");
    assert!(
        retained,
        "the first window released the second window's capture"
    );
    assert!(released, "the second window kept capture after its release");
    Ok(())
}

#[test]
fn crossing_the_title_bar_reports_one_exit() -> anyhow::Result<()> {
    use windows::Win32::UI::Controls::WM_MOUSELEAVE;

    let exits = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let exits = Rc::new(RefCell::new(0));
        inner.state.callbacks.input.set(Box::new({
            let exits = exits.clone();
            move |event| {
                if let PlatformInput::MouseExited(_) = event {
                    *exits.borrow_mut() += 1;
                }
                DispatchEventResult::default()
            }
        }));
        // A fast exit through the frame can queue both leave messages before
        // either is dispatched. The pointer is outside this hidden window.
        // SAFETY: The moves and leaves target only the test HWND and carry integers.
        let once = unsafe {
            SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(LPARAM(0x0010_0010)));
            SendMessageW(
                hwnd,
                WM_NCMOUSEMOVE,
                Some(WPARAM(HTCAPTION as usize)),
                Some(LPARAM(0x0001_0010)),
            );
            SendMessageW(hwnd, WM_MOUSELEAVE, None, None);
            SendMessageW(hwnd, WM_NCMOUSELEAVE, None, None);
            let once = exits.take();
            // Re-entering arms the next exit, even at the same position.
            SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(LPARAM(0x0010_0010)));
            SendMessageW(hwnd, WM_MOUSELEAVE, None, None);
            once
        };
        [once, exits.take()]
    })?;
    assert_eq!(exits, [1, 1]);
    Ok(())
}

#[test]
fn deactivation_interrupts_a_surrogate_pair() -> anyhow::Result<()> {
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let text = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let (send, mut commits) = mpsc::unbounded();
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(
                    cx.clone(),
                    Box::new(Commit(send)),
                ));
            // SAFETY: Only integer character and activation messages reach the test HWND.
            for (msg, value, flags) in [
                (WM_CHAR, 0xd83d, 1),
                (WM_ACTIVATE, WA_INACTIVE as usize, 0),
                (WM_ACTIVATE, WA_ACTIVE as usize, 0),
                (WM_CHAR, 0xde00, 1),
                (WM_CHAR, 0xd83d, 1),
                (WM_CHAR, 0xde00, 1),
            ] {
                unsafe { SendMessageW(hwnd, msg, Some(WPARAM(value)), Some(LPARAM(flags))) };
            }
            let mut text = String::new();
            while let Ok(commit) = commits.try_recv() {
                text.push_str(&commit);
            }
            text
        },
    )?;
    assert_eq!(text, "😀");
    Ok(())
}

#[test]
fn unichar_accepts_unicode_scalars_and_reports_support() -> anyhow::Result<()> {
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (supported, text) = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let (send, mut commits) = mpsc::unbounded();
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(
                    cx.clone(),
                    Box::new(Commit(send)),
                ));
            // SAFETY: The live test window receives only integer character values and counts.
            let send = |value, count| unsafe {
                SendMessageW(hwnd, WM_UNICHAR, Some(WPARAM(value)), Some(LPARAM(count))).0
            };
            let supported = send(UNICODE_NOCHAR as usize, 0);
            for (value, count) in [
                ('Ж' as usize, 1),
                ('😀' as usize, 2),
                (0xd800, 1),
                (0x110000, 1),
                (9, 1),
            ] {
                assert_eq!(send(value, count), 0);
            }
            let mut text = String::new();
            while let Ok(commit) = commits.try_recv() {
                text.push_str(&commit);
            }
            (supported, text)
        },
    )?;
    assert_eq!((supported, text.as_str()), (1, "Ж😀😀"));
    Ok(())
}

#[test]
fn disabled_windows_refuse_file_drops() -> anyhow::Result<()> {
    use super::super::{drag_data, drag_formats, file_drop_target};
    use gpui::{ExternalDragPayload, FileDragPaths, FileDropEvent};
    use windows::Win32::{
        Foundation::POINTL,
        System::{
            Ole::{DROPEFFECT_COPY, DROPEFFECT_NONE},
            SystemServices::MK_LBUTTON,
        },
        UI::Input::KeyboardAndMouse::EnableWindow,
    };

    let results = with_custom_title_bar(|_, hwnd, _, platform| -> anyhow::Result<_> {
        let inner = platform.window_for_test(hwnd).unwrap();
        let (_, target) = file_drop_target(&inner);
        let files = FileDragPaths::new([(std::path::PathBuf::from(r"C:\Temp\file.txt"), false)]);
        let data = drag_data(drag_formats(&ExternalDragPayload::Files(files))?)?;
        let events = Rc::new(RefCell::new(Vec::new()));
        inner.state.callbacks.input.set(Box::new({
            let events = events.clone();
            move |input| {
                if let PlatformInput::FileDrop(event) = input {
                    events.borrow_mut().push(event);
                }
                DispatchEventResult::default()
            }
        }));
        let pos = POINTL { x: 64, y: 80 };
        let mut results = Vec::new();
        // Block the window at each step, then try a fresh drag with it enabled.
        for block in 0..=3 {
            let mut effects = [DROPEFFECT_COPY; 3];
            // SAFETY: The target belongs to this hidden HWND. The data object and
            // output variables remain live for all three synchronous COM calls.
            unsafe {
                if block == 0 {
                    let _ = EnableWindow(hwnd, false);
                }
                target.DragEnter(&data, MK_LBUTTON, pos, &mut effects[0])?;
                if block == 1 {
                    let _ = EnableWindow(hwnd, false);
                }
                target.DragOver(MK_LBUTTON, pos, &mut effects[1])?;
                if block == 2 {
                    let _ = EnableWindow(hwnd, false);
                }
                target.Drop(&data, MK_LBUTTON, pos, &mut effects[2])?;
                let _ = EnableWindow(hwnd, true);
            }
            results.push((effects, events.take()));
        }
        Ok(results)
    })??;
    for (accepted, (effects, events)) in results.into_iter().enumerate() {
        let mut expected = [DROPEFFECT_NONE; 3];
        expected[..accepted].fill(DROPEFFECT_COPY);
        assert_eq!(effects, expected, "{events:?}");
        match accepted {
            0 => assert!(events.is_empty()),
            1 | 2 => {
                assert_eq!(events.len(), accepted + 1);
                assert!(matches!(events.last(), Some(FileDropEvent::Exited)));
            }
            _ => assert!(matches!(events.last(), Some(FileDropEvent::Submit { .. }))),
        }
    }
    Ok(())
}

#[test]
fn text_is_dropped_on_a_window_that_accepts_it() -> anyhow::Result<()> {
    use super::super::file_drop_target;
    use gpui::{ClipboardItem, ExternalContentKinds, FileDropEvent};
    use windows::Win32::{
        Foundation::{HGLOBAL, POINTL},
        System::{
            Com::{
                DVASPECT_CONTENT, FORMATETC, IDataObject, STGMEDIUM, STGMEDIUM_0, TYMED_HGLOBAL,
            },
            Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock},
            Ole::{CF_UNICODETEXT, DROPEFFECT_COPY, DROPEFFECT_NONE},
            SystemServices::MK_LBUTTON,
        },
        UI::Shell::SHCreateDataObject,
    };

    let results = with_custom_title_bar(|_, hwnd, _, platform| -> anyhow::Result<_> {
        let inner = platform.window_for_test(hwnd).unwrap();
        let (_, target) = file_drop_target(&inner);
        let text: Vec<u16> = "a\r\ncat\0".encode_utf16().collect();
        // SAFETY: The allocation holds the whole text, and the data object owns it after `SetData`.
        let data: IDataObject = unsafe {
            let global: HGLOBAL = GlobalAlloc(GMEM_MOVEABLE, text.len() * 2)?;
            let memory = GlobalLock(global).cast::<u16>();
            anyhow::ensure!(!memory.is_null(), "no memory");
            memory.copy_from_nonoverlapping(text.as_ptr(), text.len());
            let _ = GlobalUnlock(global);
            let format = FORMATETC {
                cfFormat: CF_UNICODETEXT.0,
                ptd: std::ptr::null_mut(),
                dwAspect: DVASPECT_CONTENT.0,
                lindex: -1,
                tymed: TYMED_HGLOBAL.0 as _,
            };
            let medium = STGMEDIUM {
                tymed: TYMED_HGLOBAL.0 as _,
                u: STGMEDIUM_0 { hGlobal: global },
                pUnkForRelease: std::mem::ManuallyDrop::new(None),
            };
            let data: IDataObject = SHCreateDataObject(None, None, None::<&IDataObject>)?;
            data.SetData(&format, &medium, true)?;
            data
        };
        let events = Rc::new(RefCell::new(Vec::new()));
        inner.state.callbacks.input.set(Box::new({
            let events = events.clone();
            move |input| {
                if let PlatformInput::FileDrop(event) = input {
                    events.borrow_mut().push(event);
                }
                DispatchEventResult::default()
            }
        }));
        let pos = POINTL { x: 64, y: 80 };
        let mut results = Vec::new();
        for text in [false, true] {
            let image = true;
            let accepted = ExternalContentKinds { image, text };
            inner.state.accepted_content.set(accepted);
            let mut effects = [DROPEFFECT_COPY; 3];
            // SAFETY: The data object and the effects outlive all three synchronous COM calls.
            unsafe {
                target.DragEnter(&data, MK_LBUTTON, pos, &mut effects[0])?;
                target.DragOver(MK_LBUTTON, pos, &mut effects[1])?;
                target.Drop(&data, MK_LBUTTON, pos, &mut effects[2])?;
            }
            results.push((effects, events.take()));
        }
        Ok(results)
    })??;
    let [(refused, no_events), (accepted, events)] = &results[..] else {
        panic!("two drags");
    };
    assert_eq!(*refused, [DROPEFFECT_NONE; 3]);
    assert!(no_events.is_empty());
    assert_eq!(*accepted, [DROPEFFECT_COPY; 3]);
    let [
        FileDropEvent::ContentEntered { kinds, .. },
        FileDropEvent::Pending { .. },
        FileDropEvent::ContentSubmit { item, .. },
    ] = &events[..]
    else {
        panic!("unexpected events: {events:?}");
    };
    assert!(kinds.text && !kinds.image);
    assert_eq!(*item, ClipboardItem::new_string("a\ncat".into()));
    Ok(())
}

#[test]
fn ime_character_commits_to_the_window_input_handler() -> anyhow::Result<()> {
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let text = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let (send, mut commits) = mpsc::unbounded();
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(
                    cx.clone(),
                    Box::new(Commit(send)),
                ));
            // SAFETY: DefWindowProcW turns this UTF-16 unit into WM_CHAR on the live Unicode HWND.
            unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_CHAR,
                    Some(WPARAM('é' as usize)),
                    Some(LPARAM(1)),
                );
            }
            // DefWindowProcW can post WM_CHAR rather than dispatching it inline.
            let timeout = cx.background_executor().timer(Duration::from_secs(10));
            futures::select! {
                text = commits.next().fuse() => text,
                _ = timeout.fuse() => None,
            }
        },
    )?;
    assert_eq!(text.as_deref(), Some("é"));
    Ok(())
}

#[test]
fn character_after_focus_change_during_input() -> anyhow::Result<()> {
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let received = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            // The real window closes when it is dropped, not this second handle to it.
            let mut window = ManuallyDrop::new(WindowsWindow {
                inner: inner.clone(),
            });
            let mut received = Vec::new();
            for blur in [false, true] {
                let (first, mut old) = mpsc::unbounded();
                let (second, mut new) = mpsc::unbounded();
                let field = |send| PlatformInputHandler::new(cx.clone(), Box::new(Commit(send)));
                window.set_input_handler(field(first));
                inner.with_input_handler(|handler| {
                    handler.replace_text_in_range(None, "a");
                    if blur {
                        window.callbacks().input_handler.clear();
                    } else {
                        window.set_input_handler(field(second));
                    }
                });
                inner.handle_msg(hwnd, WM_CHAR, WPARAM('b' as usize), LPARAM(1));
                received.push((
                    old.try_recv().ok(),
                    old.try_recv().ok(),
                    new.try_recv().ok(),
                ));
            }
            received
        },
    )?;
    assert_eq!(
        received,
        [
            (Some("a".to_owned()), None, Some("b".to_owned())),
            (Some("a".to_owned()), None, None),
        ]
    );
    Ok(())
}

struct Commit(mpsc::UnboundedSender<String>);

impl InputHandler for Commit {
    fn replace_text_in_range(
        &mut self,
        _: Option<Range<usize>>,
        text: &str,
        _: &mut Window,
        _: &mut App,
    ) {
        let _ = self.0.unbounded_send(text.into());
    }
    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut App,
    ) -> Option<UTF16Selection> {
        None
    }
    fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
        None
    }
    fn text_for_range(
        &mut self,
        _: Range<usize>,
        _: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<String> {
        None
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        _: Option<Range<usize>>,
        _: &str,
        _: Option<Range<usize>>,
        _: &mut Window,
        _: &mut App,
    ) {
    }
    fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}
    fn bounds_for_range(
        &mut self,
        _: Range<usize>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<Bounds<Pixels>> {
        None
    }
    fn character_index_for_point(
        &mut self,
        _: Point<Pixels>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<usize> {
        None
    }
}

#[test]
fn ime_cancellation_only_removes_marked_text() -> anyhow::Result<()> {
    use windows::Win32::UI::Input::Ime::{GCS_COMPSTR, GCS_RESULTSTR};

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (clears, missing, composing, committed, combined) = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let edit = |flags: u32, text: Option<&str>, marked: Option<Range<usize>>| {
                let (send, mut edits) = mpsc::unbounded();
                // The field either still marks "kana" or has ended composition
                // and selected "ABC" before the IME clears its text.
                let repeat_cancel = text == Some("") && marked.is_none();
                let field = TextInput {
                    send,
                    text: "kanaABCDE".encode_utf16().collect(),
                    selected: if marked.is_some() { 4..4 } else { 4..7 },
                    marked,
                };
                inner
                    .state
                    .callbacks
                    .input_handler
                    .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));
                // Supply IMM's response independently of installed input methods.
                let handled = inner.handle_ime_composition_inner(
                    LPARAM(flags as isize),
                    |kind| {
                        assert_ne!(kind.0 & flags, 0);
                        if kind == GCS_COMPSTR && flags & GCS_RESULTSTR.0 != 0 {
                            return Some(Vec::new());
                        }
                        text.map(|text| text.encode_utf16().collect())
                    },
                    || (Vec::new(), 0),
                );
                if repeat_cancel {
                    inner.handle_msg(hwnd, WM_IME_COMPOSITION, WPARAM(0), LPARAM(0));
                }
                inner.handle_msg(hwnd, WM_CHAR, WPARAM('Ж' as usize), LPARAM(1));
                let mut changes = Vec::new();
                while let Ok(change) = edits.try_recv() {
                    changes.push(change);
                }
                (handled, changes)
            };
            (
                [0, GCS_COMPSTR.0]
                    .map(|flags| [Some(0..4), None].map(|marked| edit(flags, Some(""), marked))),
                edit(GCS_COMPSTR.0, None, None),
                edit(GCS_COMPSTR.0, Some("新"), None),
                edit(GCS_RESULTSTR.0, Some("新"), None),
                edit(GCS_RESULTSTR.0 | GCS_COMPSTR.0, Some("新"), Some(0..4)),
            )
        },
    )?;
    for [active, ended] in clears {
        assert_eq!(active.0, Some(0));
        assert_eq!(active.1, ["ABCDE", "ЖABCDE"]);
        assert_eq!(ended.0, Some(0));
        assert_eq!(ended.1, ["kanaЖDE"]);
    }
    assert_eq!(missing.0, None);
    assert_eq!(missing.1, ["kanaЖDE"]);
    assert_eq!(composing.0, Some(0));
    assert_eq!(composing.1, ["kana新DE", "kanaЖDE"]);
    assert_eq!(committed.0, Some(0));
    assert_eq!(committed.1, ["kana新DE", "kana新ЖDE"]);
    assert_eq!(combined.0, Some(0));
    assert_eq!(combined.1, ["新ABCDE", "新ЖABCDE"]);
    Ok(())
}

#[test]
fn a_composition_that_ends_without_a_result_leaves_no_text() -> anyhow::Result<()> {
    use windows::Win32::UI::Input::Ime::{GCS_COMPSTR, GCS_RESULTSTR, IME_COMPOSITION_STRING};

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let [cancelled, committed, ended_first, cancelled_by_gpui] = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            enum Step {
                Compose(IME_COMPOSITION_STRING, &'static str),
                End,
                CancelByGpui,
            }
            let typed = || Step::Compose(GCS_COMPSTR, "kana");
            let result = || Step::Compose(GCS_RESULTSTR, "仮名");
            [
                vec![typed(), Step::End],
                vec![typed(), result(), Step::End],
                vec![typed(), Step::End, result()],
                vec![typed(), Step::CancelByGpui, Step::End],
            ]
            .map(|steps| {
                let (send, mut edits) = mpsc::unbounded();
                let field = TextInput {
                    send,
                    text: "ABCDE".encode_utf16().collect(),
                    selected: 2..2,
                    marked: None,
                };
                inner
                    .state
                    .callbacks
                    .input_handler
                    .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));
                for step in steps {
                    match step {
                        Step::Compose(kind, text) => {
                            inner.handle_ime_composition_inner(
                                LPARAM(kind.0 as isize),
                                |_| Some(text.encode_utf16().collect()),
                                || (Vec::new(), 0),
                            );
                        }
                        Step::End => {
                            inner.handle_msg(hwnd, WM_IME_ENDCOMPOSITION, WPARAM(0), LPARAM(0));
                        }
                        Step::CancelByGpui => inner.cancel_ime_composition(hwnd),
                    }
                }
                let mut changes = Vec::new();
                while let Ok(change) = edits.try_recv() {
                    changes.push(change);
                }
                changes
            })
        },
    )?;
    assert_eq!(cancelled, ["ABkanaCDE", "ABCDE"]);
    assert_eq!(committed, ["ABkanaCDE", "AB仮名CDE"]);
    assert_eq!(ended_first, ["ABkanaCDE", "ABCDE", "AB仮名CDE"]);
    assert_eq!(cancelled_by_gpui, ["ABkanaCDE"]);
    Ok(())
}

#[test]
fn the_clause_that_an_input_method_converts_is_selected() -> anyhow::Result<()> {
    use windows::Win32::UI::Input::Ime::{
        ATTR_CONVERTED, ATTR_INPUT, ATTR_TARGET_CONVERTED, ATTR_TARGET_NOTCONVERTED, GCS_COMPATTR,
        GCS_COMPSTR, GCS_CURSORPOS,
    };

    const TYPED: u8 = ATTR_INPUT as u8;
    const DONE: u8 = ATTR_CONVERTED as u8;
    const TARGET: u8 = ATTR_TARGET_CONVERTED as u8;
    const TYPED_TARGET: u8 = ATTR_TARGET_NOTCONVERTED as u8;
    let cases = [
        (vec![DONE, DONE, TARGET, TARGET, DONE], 5, 2..4),
        (vec![DONE, DONE, TYPED, TYPED_TARGET], 3, 3..4),
        (vec![TARGET, DONE, TARGET], 0, 0..1),
        // The caret, next to typed text.
        (vec![TYPED; 3], 1, 1..1),
        (vec![DONE, TYPED], 1, 1..1),
        (vec![TYPED, DONE], 1, 1..1),
        // The end, where the caret is not next to typed text or everything is marked.
        (vec![DONE; 3], 1, 3..3),
        (vec![TARGET; 3], 0, 3..3),
    ];

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let selections = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            cases.map(|(attributes, cursor, expected)| {
                let field = TextInput {
                    send: mpsc::unbounded().0,
                    text: "ab".encode_utf16().collect(),
                    selected: 2..2,
                    marked: None,
                };
                inner
                    .state
                    .callbacks
                    .input_handler
                    .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));
                inner.handle_ime_composition_inner(
                    LPARAM((GCS_COMPSTR.0 | GCS_COMPATTR.0 | GCS_CURSORPOS.0) as isize),
                    |_| Some(vec!['か' as u16; attributes.len()]),
                    || (attributes.clone(), cursor),
                );
                let selection = inner.with_input_handler(|field| field.selected_text_range(true));
                let selection = selection.flatten().unwrap().range;
                // `TextInput` is 10 pixels wide per letter.
                let list = inner.retrieve_caret_rect().unwrap().left as f32;
                let list = (list / inner.state.scale_factor.get() / 10.).round() as usize;
                (selection.start - 2..selection.end - 2, list - 2, expected)
            })
        },
    )?;
    for (selection, list, expected) in selections {
        assert_eq!(list, expected.start);
        assert_eq!(selection, expected);
    }
    Ok(())
}

struct TextInput {
    send: mpsc::UnboundedSender<String>,
    text: Vec<u16>,
    selected: Range<usize>,
    marked: Option<Range<usize>>,
}

impl InputHandler for TextInput {
    fn replace_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        text: &str,
        _: &mut Window,
        _: &mut App,
    ) {
        let range = range
            .or(self.marked.take())
            .unwrap_or(self.selected.clone());
        let end = range.start + text.encode_utf16().count();
        self.text.splice(range, text.encode_utf16());
        self.selected = end..end;
        let _ = self
            .send
            .unbounded_send(String::from_utf16(&self.text).unwrap());
    }
    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut App,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.selected.clone(),
            reversed: false,
        })
    }
    fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
        self.marked.clone()
    }
    fn text_for_range(
        &mut self,
        _: Range<usize>,
        _: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<String> {
        None
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        text: &str,
        selected: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.replace_text_in_range(range, text, window, cx);
        let end = self.selected.end;
        let start = end - text.encode_utf16().count();
        self.marked = (!text.is_empty()).then_some(start..end);
        if let Some(selected) = selected {
            self.selected = start + selected.start..start + selected.end;
        }
    }
    fn unmark_text(&mut self, _: &mut Window, _: &mut App) {
        self.marked = None;
    }
    fn bounds_for_range(
        &mut self,
        range: Range<usize>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<Bounds<Pixels>> {
        let origin = point(px(10. * range.start as f32), px(0.));
        Some(Bounds::new(origin, size(px(1.), px(20.))))
    }
    fn character_index_for_point(
        &mut self,
        _: Point<Pixels>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<usize> {
        None
    }
}

struct DocumentInput {
    text: Vec<u16>,
    selected: Range<usize>,
    marked: Option<Range<usize>>,
    secure: bool,
}

impl DocumentInput {
    fn new(text: &str, selected: Range<usize>, marked: Option<Range<usize>>) -> Self {
        Self {
            text: text.encode_utf16().collect(),
            selected,
            marked,
            secure: false,
        }
    }

    fn secure(text: &str, selected: Range<usize>) -> Self {
        Self {
            text: text.encode_utf16().collect(),
            selected,
            marked: None,
            secure: true,
        }
    }
}

impl InputHandler for DocumentInput {
    fn replace_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        text: &str,
        _: &mut Window,
        _: &mut App,
    ) {
        let range = range
            .or(self.marked.take())
            .unwrap_or(self.selected.clone());
        let end = range.start + text.encode_utf16().count();
        self.text.splice(range, text.encode_utf16());
        self.selected = end..end;
    }

    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut App,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.selected.clone(),
            reversed: false,
        })
    }

    fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
        self.marked.clone()
    }

    fn text_for_range(
        &mut self,
        range: Range<usize>,
        adjusted: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<String> {
        if self.secure {
            return None;
        }
        let mut start = range.start.min(self.text.len());
        let mut end = range.end.min(self.text.len());
        // Mirror Loom's `field.rs`: snap boundaries away from the middle of a surrogate pair.
        if start > 0 && (0xDC00..=0xDFFF).contains(&self.text[start]) {
            start -= 1;
        }
        if end < self.text.len() && (0xDC00..=0xDFFF).contains(&self.text[end]) {
            end += 1;
        }
        end = end.max(start);
        *adjusted = Some(start..end);
        String::from_utf16(&self.text[start..end]).ok()
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        text: &str,
        selected: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.replace_text_in_range(range, text, window, cx);
        let end = self.selected.end;
        let start = end - text.encode_utf16().count();
        self.marked = (!text.is_empty()).then_some(start..end);
        if let Some(selected) = selected {
            self.selected = start + selected.start..start + selected.end;
        }
    }

    fn unmark_text(&mut self, _: &mut Window, _: &mut App) {
        self.marked = None;
    }

    fn bounds_for_range(
        &mut self,
        range: Range<usize>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<Bounds<Pixels>> {
        let width = if range.end > range.start { 12. } else { 1. };
        Some(Bounds::new(
            point(px(10. * range.start as f32), px(5.)),
            size(px(width), px(20.)),
        ))
    }

    fn character_index_for_point(
        &mut self,
        _: Point<Pixels>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<usize> {
        None
    }

    fn set_selected_text_range(&mut self, range: Range<usize>, _: &mut Window, _: &mut App) {
        // A field doesn't select half of a surrogate pair.
        let snap = |ix: usize| match self.text.get(ix) {
            Some(0xDC00..=0xDFFF) => ix - 1,
            _ => ix,
        };
        self.selected = snap(range.start)..snap(range.end);
    }

    fn text_length_utf16(&mut self, _: &mut Window, _: &mut App) -> Option<usize> {
        (!self.secure).then_some(self.text.len())
    }

    fn accepts_text_input(&mut self, _: &mut Window, _: &mut App) -> bool {
        !self.secure
    }
}

fn read_reconvert_buffer(
    buffer: &[u8],
) -> (windows::Win32::UI::Input::Ime::RECONVERTSTRING, String) {
    use windows::Win32::UI::Input::Ime::RECONVERTSTRING;
    // SAFETY: Caller passes a buffer populated by `WM_IME_REQUEST`.
    let header = unsafe { buffer.as_ptr().cast::<RECONVERTSTRING>().read_unaligned() };
    let str_start = header.dwStrOffset as usize;
    let str_end = str_start + (header.dwStrLen as usize) * 2;
    let units: Vec<u16> = buffer[str_start..str_end]
        .chunks_exact(2)
        .map(|chunk| u16::from_ne_bytes([chunk[0], chunk[1]]))
        .collect();
    let terminator = u16::from_ne_bytes([buffer[str_end], buffer[str_end + 1]]);
    assert_eq!(terminator, 0);
    (header, String::from_utf16(&units).unwrap())
}

#[test]
fn ime_request_query_char_position_returns_screen_coordinates() -> anyhow::Result<()> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::UI::Input::Ime::{IMECHARPOSITION, IMR_QUERYCHARPOSITION};

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let scale = inner.state.scale_factor.get();
            let field = DocumentInput::new("ab你好世界", 4..4, Some(2..6));
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));

            let mut origin = POINT::default();
            let mut client = RECT::default();
            // SAFETY: `hwnd` is this live test window.
            unsafe {
                assert!(ClientToScreen(hwnd, &mut origin).as_bool());
                GetClientRect(hwnd, &mut client).unwrap();
            }

            let mut pos = IMECHARPOSITION {
                dwSize: std::mem::size_of::<IMECHARPOSITION>() as u32,
                dwCharPos: 2,
                ..Default::default()
            };
            // SAFETY: `pos` is a valid writable `IMECHARPOSITION` for the synchronous send.
            let ok = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_QUERYCHARPOSITION as usize)),
                    Some(LPARAM((&raw mut pos) as isize)),
                )
            };
            assert_eq!(ok.0, 1);
            assert_eq!(pos.pt.x, origin.x + (40.0 * scale).round() as i32);
            assert_eq!(pos.pt.y, origin.y + (5.0 * scale).round() as i32);
            assert_eq!(
                pos.cLineHeight,
                (25.0 * scale).round() as u32 - (5.0 * scale).round() as u32
            );
            assert_eq!(
                pos.rcDocument,
                RECT {
                    left: origin.x + client.left,
                    top: origin.y + client.top,
                    right: origin.x + client.right,
                    bottom: origin.y + client.bottom,
                }
            );

            // Clamps `dwCharPos` past the end of the composition to `marked.end`.
            pos.dwCharPos = 99;
            // SAFETY: As above.
            let ok = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_QUERYCHARPOSITION as usize)),
                    Some(LPARAM((&raw mut pos) as isize)),
                )
            };
            assert_eq!(ok.0, 1);
            assert_eq!(pos.pt.x, origin.x + (60.0 * scale).round() as i32);

            // Null pointer and wrong `dwSize` are rejected cleanly.
            // SAFETY: Testing null lParam rejection.
            let null_res = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_QUERYCHARPOSITION as usize)),
                    Some(LPARAM(0)),
                )
            };
            assert_eq!(null_res.0, 0);

            pos.dwSize = 4;
            // SAFETY: Testing undersized `dwSize` rejection without reading past `dwSize`.
            let bad_size = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_QUERYCHARPOSITION as usize)),
                    Some(LPARAM((&raw mut pos) as isize)),
                )
            };
            assert_eq!(bad_size.0, 0);
        },
    )?;
    Ok(())
}

#[test]
fn ime_request_document_feed_and_reconvert_string() -> anyhow::Result<()> {
    use windows::Win32::UI::Input::Ime::{
        IMR_CONFIRMRECONVERTSTRING, IMR_DOCUMENTFEED, IMR_RECONVERTSTRING, RECONVERTSTRING,
    };

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let header_size = std::mem::size_of::<RECONVERTSTRING>();

            // 1. IMR_DOCUMENTFEED with active composition and clause selection.
            let field = DocumentInput::new("hi你好世界!", 3..5, Some(2..6));
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));
            // SAFETY: Size probe passes null lParam.
            let required = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_DOCUMENTFEED as usize)),
                    Some(LPARAM(0)),
                )
            }
            .0 as usize;
            let expected_text = "hi你好世界!";
            assert_eq!(
                required,
                header_size + (expected_text.encode_utf16().count() + 1) * 2
            );

            // Undersized buffer is rejected without touching sentinel bytes.
            let mut small = vec![0xAAu8; required - 2];
            let small_len = small.len() as u32;
            small[..4].copy_from_slice(&small_len.to_ne_bytes());
            // SAFETY: `small` holds at least `RECONVERTSTRING` header.
            let rejected = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_DOCUMENTFEED as usize)),
                    Some(LPARAM(small.as_mut_ptr() as isize)),
                )
            };
            assert_eq!(rejected.0, 0);
            assert!(small[header_size..].iter().all(|&b| b == 0xAA));

            // Exact-sized buffer succeeds with UTF-16 lengths and byte offsets.
            let mut buffer = vec![0u8; required];
            buffer[..4].copy_from_slice(&(required as u32).to_ne_bytes());
            // SAFETY: `buffer` holds `required` writable bytes.
            let written = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_DOCUMENTFEED as usize)),
                    Some(LPARAM(buffer.as_mut_ptr() as isize)),
                )
            };
            assert_eq!(written.0 as usize, required);
            let (header, text) = read_reconvert_buffer(&buffer);
            assert_eq!(text, expected_text);
            assert_eq!(header.dwCompStrOffset, 2 * 2);
            assert_eq!(header.dwCompStrLen, 4);
            assert_eq!(header.dwTargetStrOffset, 3 * 2);
            assert_eq!(header.dwTargetStrLen, 2);

            // IMR_CONFIRMRECONVERTSTRING accepts valid header and rejects corrupted offsets.
            // SAFETY: `buffer` contains a valid `RECONVERTSTRING`.
            let confirmed = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_CONFIRMRECONVERTSTRING as usize)),
                    Some(LPARAM(buffer.as_mut_ptr() as isize)),
                )
            };
            assert_eq!(confirmed.0, 1);

            let mut bad_header = header;
            bad_header.dwCompStrLen = 99;
            // SAFETY: `bad_header` is a valid readable struct on the stack.
            let denied = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_CONFIRMRECONVERTSTRING as usize)),
                    Some(LPARAM((&raw mut bad_header) as isize)),
                )
            };
            assert_eq!(denied.0, 0);

            // 2. IMR_RECONVERTSTRING with selection and with empty selection.
            let field = DocumentInput::new("hello 世界", 6..8, None);
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));
            // SAFETY: Size probe passes null lParam.
            let reconv_size = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_RECONVERTSTRING as usize)),
                    Some(LPARAM(0)),
                )
            }
            .0 as usize;
            let mut reconv_buf = vec![0u8; reconv_size];
            reconv_buf[..4].copy_from_slice(&(reconv_size as u32).to_ne_bytes());
            // SAFETY: `reconv_buf` holds `reconv_size` writable bytes.
            let reconv_written = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_RECONVERTSTRING as usize)),
                    Some(LPARAM(reconv_buf.as_mut_ptr() as isize)),
                )
            };
            assert_eq!(reconv_written.0 as usize, reconv_size);
            let (reconv_header, reconv_text) = read_reconvert_buffer(&reconv_buf);
            assert_eq!(reconv_text, "hello 世界");
            assert_eq!(reconv_header.dwCompStrOffset, 6 * 2);
            assert_eq!(reconv_header.dwCompStrLen, 2);
            assert_eq!(reconv_header.dwTargetStrOffset, 6 * 2);
            assert_eq!(reconv_header.dwTargetStrLen, 2);

            let empty_sel = DocumentInput::new("hello", 2..2, None);
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(empty_sel)));
            // SAFETY: Size probe passes null lParam.
            let empty_reconv = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_RECONVERTSTRING as usize)),
                    Some(LPARAM(0)),
                )
            };
            assert_eq!(empty_reconv.0, 0);

            // 3. Surrogate pair at the 64-unit window boundary keeps offsets exact.
            let mut long_text = "a".repeat(63);
            long_text.push('😀');
            long_text.push_str("漢字");
            long_text.push_str(&"b".repeat(80));
            let target_start = 63 + 2; // after 63 ASCII + 2 UTF-16 units of '😀'
            let field = DocumentInput::new(&long_text, target_start..target_start + 2, None);
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));
            // SAFETY: Size probe passes null lParam.
            let long_size = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_DOCUMENTFEED as usize)),
                    Some(LPARAM(0)),
                )
            }
            .0 as usize;
            let mut long_buf = vec![0u8; long_size];
            long_buf[..4].copy_from_slice(&(long_size as u32).to_ne_bytes());
            // SAFETY: `long_buf` holds `long_size` writable bytes.
            let long_written = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_DOCUMENTFEED as usize)),
                    Some(LPARAM(long_buf.as_mut_ptr() as isize)),
                )
            };
            assert_eq!(long_written.0 as usize, long_size);
            let (long_header, slice_text) = read_reconvert_buffer(&long_buf);
            let comp_start = (long_header.dwCompStrOffset / 2) as usize;
            let comp_end = comp_start + long_header.dwCompStrLen as usize;
            let slice_units: Vec<u16> = slice_text.encode_utf16().collect();
            assert_eq!(
                String::from_utf16(&slice_units[comp_start..comp_end]).unwrap(),
                "漢字"
            );

            // 4. Secure/password fields disclose nothing and refuse reconversion.
            let secure = DocumentInput::secure("secret123", 1..5);
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(secure)));
            for request in [IMR_DOCUMENTFEED, IMR_RECONVERTSTRING] {
                // SAFETY: Size probe passes null lParam.
                let res = unsafe {
                    SendMessageW(
                        hwnd,
                        WM_IME_REQUEST,
                        Some(WPARAM(request as usize)),
                        Some(LPARAM(0)),
                    )
                };
                assert_eq!(res.0, 0);
            }
            // SAFETY: Testing secure field rejection for `IMR_CONFIRMRECONVERTSTRING`.
            let secure_confirm = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_CONFIRMRECONVERTSTRING as usize)),
                    Some(LPARAM(buffer.as_mut_ptr() as isize)),
                )
            };
            assert_eq!(secure_confirm.0, 0);
        },
    )?;
    Ok(())
}

#[test]
fn a_reconversion_replaces_the_range_that_the_input_method_chose() -> anyhow::Result<()> {
    use windows::Win32::UI::Input::Ime::{
        GCS_COMPSTR, IMR_CONFIRMRECONVERTSTRING, IMR_RECONVERTSTRING, RECONVERTSTRING,
    };

    // The text, its selection, the range the input method chooses and the text after it converts.
    let cases = [
        ("a漢字b", 1..3, 1..3, Some("aかb")),
        ("a漢字b", 2..3, 1..3, Some("aかb")),
        ("a漢字b", 1..3, 2..3, Some("a漢かb")),
        // Not the start of a character.
        ("a😀字b", 3..4, 2..4, None),
    ];
    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let request = |request: u32, buffer: *mut u32| {
                // SAFETY: `buffer` is null or holds a `RECONVERTSTRING` of the size it states.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_IME_REQUEST,
                        Some(WPARAM(request as usize)),
                        Some(LPARAM(buffer as isize)),
                    )
                }
                .0
            };
            for (text, selected, chosen, expected) in cases {
                let field = DocumentInput::new(text, selected.clone(), None);
                inner
                    .state
                    .callbacks
                    .input_handler
                    .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));
                let size = request(IMR_RECONVERTSTRING, std::ptr::null_mut()) as usize;
                let mut buffer = vec![0u32; size.div_ceil(4)];
                buffer[0] = size as u32;
                assert_eq!(
                    request(IMR_RECONVERTSTRING, buffer.as_mut_ptr()),
                    size as isize
                );

                let header = buffer.as_mut_ptr().cast::<RECONVERTSTRING>();
                // SAFETY: `buffer` is aligned and starts with the header that GPUI wrote.
                unsafe {
                    (*header).dwCompStrOffset = chosen.start as u32 * 2;
                    (*header).dwCompStrLen = chosen.len() as u32;
                    (*header).dwTargetStrOffset = chosen.start as u32 * 2;
                    (*header).dwTargetStrLen = chosen.len() as u32;
                }
                let busy = cx
                    .update(|_, _| request(IMR_CONFIRMRECONVERTSTRING, buffer.as_mut_ptr()))
                    .unwrap();
                assert_eq!(busy, 0, "the application is in an update");
                let accepted = request(IMR_CONFIRMRECONVERTSTRING, buffer.as_mut_ptr());
                assert_eq!(accepted == 1, expected.is_some(), "{text} {chosen:?}");

                let read = |inner: &WindowsWindowInner| {
                    inner
                        .with_input_handler(|field| {
                            let selection = field.selected_text_range(true).unwrap().range;
                            let text = field.text_for_range(0..usize::MAX, &mut None).unwrap();
                            (text, selection)
                        })
                        .unwrap()
                };
                if let Some(expected) = expected {
                    inner.handle_ime_composition_inner(
                        LPARAM(GCS_COMPSTR.0 as isize),
                        |_| Some("か".encode_utf16().collect()),
                        || (Vec::new(), 0),
                    );
                    assert_eq!(read(&inner).0, expected);
                } else {
                    assert_eq!(read(&inner), (text.to_owned(), selected));
                }
            }
        },
    )?;
    Ok(())
}

#[test]
fn dpi_change_and_focus_lost_update_ime_state() -> anyhow::Result<()> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::UI::Input::Ime::{
        COMPOSITIONFORM, GCS_COMPSTR, IMECHARPOSITION, IMR_QUERYCHARPOSITION,
        ImmGetCompositionWindow, ImmGetContext, ImmReleaseContext,
    };

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let window = ManuallyDrop::new(WindowsWindow {
                inner: inner.clone(),
            });
            // `DocumentInput` is 10 pixels wide per letter.
            let native_x = || {
                let mut form = COMPOSITIONFORM::default();
                // SAFETY: `hwnd` is this live test window and `form` is writable.
                unsafe {
                    let context = ImmGetContext(hwnd);
                    let read = ImmGetCompositionWindow(context, &mut form).as_bool();
                    assert!(ImmReleaseContext(hwnd, context).as_bool());
                    assert!(read);
                }
                form.ptCurrentPos.x as f32
            };
            let scale = inner.state.scale_factor.get();
            let field = DocumentInput::new("ab", 2..2, None);
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));

            // Typing a composition sets `ime_composing`.
            inner.handle_ime_composition_inner(
                LPARAM(GCS_COMPSTR.0 as isize),
                |_| Some("你好".encode_utf16().collect()),
                || (Vec::new(), 0),
            );
            assert!(inner.state.ime_composing.get());
            assert_eq!(native_x(), (40. * scale).round());

            // Simulate DPI change to 200% (192 DPI) and verify caret/line height scale.
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: 800,
                bottom: 600,
            };
            inner.handle_msg(
                hwnd,
                WM_DPICHANGED,
                WPARAM((192 << 16) | 192),
                LPARAM((&raw mut rect) as isize),
            );
            assert_eq!(inner.state.scale_factor.get(), 2.0);
            assert_eq!(native_x(), 80.);
            let mut pos = IMECHARPOSITION {
                dwSize: std::mem::size_of::<IMECHARPOSITION>() as u32,
                dwCharPos: 1,
                ..Default::default()
            };
            // SAFETY: `pos` is a valid writable `IMECHARPOSITION`.
            let ok = unsafe {
                SendMessageW(
                    hwnd,
                    WM_IME_REQUEST,
                    Some(WPARAM(IMR_QUERYCHARPOSITION as usize)),
                    Some(LPARAM((&raw mut pos) as isize)),
                )
            };
            assert_eq!(ok.0, 1);
            // At 2.0x scale, height 20px -> 40 physical px.
            assert_eq!(pos.cLineHeight, 40);

            // FocusLost clears active composition state immediately.
            window.text_input_state_changed(gpui::TextInputStateChange::FocusLost);
            assert!(!inner.state.ime_composing.get());
        },
    )?;
    Ok(())
}

#[test]
fn a_reentrant_paint_during_app_update_keeps_active_ime_composition() -> anyhow::Result<()> {
    use windows::Win32::Graphics::Gdi::InvalidateRect;
    use windows::Win32::UI::Input::Ime::GCS_COMPSTR;

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let field = DocumentInput::new("ab", 2..2, None);
            inner
                .state
                .callbacks
                .input_handler
                .set(PlatformInputHandler::new(cx.clone(), Box::new(field)));

            inner.handle_ime_composition_inner(
                LPARAM(GCS_COMPSTR.0 as isize),
                |_| Some("你好".encode_utf16().collect()),
                || (Vec::new(), 0),
            );
            assert!(inner.state.ime_composing.get());

            // A re-entrant WM_PAINT while App is borrowed cannot query the input handler;
            // it must leave the active IME composition intact instead of cancelling it.
            cx.update(|_, _| {
                // SAFETY: The test owns this live HWND on the calling thread.
                unsafe { InvalidateRect(Some(hwnd), None, false) }
                    .ok()
                    .unwrap();
                super::paint(hwnd).unwrap();
                assert!(inner.state.ime_composing.get());
            })
            .unwrap();
            assert!(inner.state.ime_composing.get());
        },
    )?;
    Ok(())
}

#[test]
fn unchanged_ime_caret_rect_skips_redundant_imm_updates_until_invalidated() -> anyhow::Result<()> {
    use windows::Win32::Foundation::{POINT, RECT};
    use windows::Win32::UI::Input::Ime::{
        CFS_POINT, COMPOSITIONFORM, ImmGetCompositionWindow, ImmGetContext, ImmReleaseContext,
        ImmSetCompositionWindow,
    };

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |_, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let window = ManuallyDrop::new(WindowsWindow {
                inner: inner.clone(),
            });
            let read_pos = || {
                let mut form = COMPOSITIONFORM::default();
                // SAFETY: `hwnd` is this live test window and `form` is writable.
                unsafe {
                    let ctx = ImmGetContext(hwnd);
                    let ok = ImmGetCompositionWindow(ctx, &mut form).as_bool();
                    assert!(ImmReleaseContext(hwnd, ctx).as_bool());
                    assert!(ok);
                }
                (form.ptCurrentPos.x, form.ptCurrentPos.y)
            };
            let write_sentinel = |x, y| {
                // SAFETY: `hwnd` is this live test window.
                unsafe {
                    let ctx = ImmGetContext(hwnd);
                    let form = COMPOSITIONFORM {
                        dwStyle: CFS_POINT,
                        ptCurrentPos: POINT { x, y },
                        ..Default::default()
                    };
                    assert!(ImmSetCompositionWindow(ctx, &form).as_bool());
                    assert!(ImmReleaseContext(hwnd, ctx).as_bool());
                }
            };

            let caret_a = RECT {
                left: 40,
                top: 80,
                right: 41,
                bottom: 96,
            };
            inner.update_ime_position(hwnd, caret_a);
            assert_eq!(read_pos(), (40, 80));

            // Overwrite IMM32 directly with a sentinel; calling `update_ime_position` with the
            // identical rounded RECT must skip the redundant IMM32 update.
            write_sentinel(777, 888);
            inner.update_ime_position(hwnd, caret_a);
            assert_eq!(read_pos(), (777, 888));

            // Moving the caret by 1 px must update IMM32 immediately.
            let caret_b = RECT {
                left: 41,
                top: 80,
                right: 42,
                bottom: 96,
            };
            inner.update_ime_position(hwnd, caret_b);
            assert_eq!(read_pos(), (41, 80));

            // Focus loss invalidates the cache so the same RECT is sent again when focus returns.
            write_sentinel(555, 666);
            window.text_input_state_changed(gpui::TextInputStateChange::FocusLost);
            inner.update_ime_position(hwnd, caret_b);
            assert_eq!(read_pos(), (41, 80));
        },
    )?;
    Ok(())
}

/// Drags `global` over the window, then drops it there or leaves, depending on `drop`.
/// Returns the effect that each step answered and the input events that the window got.
fn drag_over_window(
    inner: &Rc<WindowsWindowInner>,
    format: CLIPBOARD_FORMAT,
    global: Owned<HGLOBAL>,
    drop: bool,
) -> windows::core::Result<(Vec<DROPEFFECT>, Vec<PlatformInput>)> {
    let events = Rc::new(RefCell::new(Vec::new()));
    let previous = inner.state.callbacks.input.replace(Some(Box::new({
        let events = events.clone();
        move |event| {
            events.borrow_mut().push(event);
            DispatchEventResult {
                propagate: false,
                default_prevented: false,
            }
        }
    })));
    let target: IDropTarget = WindowsDragDropHandler::new(inner.clone()).into();
    let position = POINTL { x: 64, y: 80 };
    let mut effects = Vec::new();
    // SAFETY: `format` and `medium` describe `global`, a valid moveable global. A successful
    // `SetData` takes ownership of it. The effect outlives each synchronous call.
    unsafe {
        let data: IDataObject = SHCreateDataObject(None, None, None::<&IDataObject>)?;
        let format = FORMATETC {
            cfFormat: format.0,
            ptd: std::ptr::null_mut(),
            dwAspect: DVASPECT_CONTENT.0,
            lindex: -1,
            tymed: TYMED_HGLOBAL.0 as _,
        };
        let medium = STGMEDIUM {
            tymed: TYMED_HGLOBAL.0 as _,
            u: STGMEDIUM_0 { hGlobal: *global },
            pUnkForRelease: ManuallyDrop::new(None),
        };
        data.SetData(&format, &medium, true)?;
        std::mem::forget(global);

        let mut effect = DROPEFFECT_COPY;
        target.DragEnter(&data, MK_LBUTTON, position, &mut effect)?;
        effects.push(effect);
        effect = DROPEFFECT_COPY;
        target.DragOver(MK_LBUTTON, position, &mut effect)?;
        effects.push(effect);
        if drop {
            effect = DROPEFFECT_COPY;
            target.Drop(&data, MK_LBUTTON, position, &mut effect)?;
            effects.push(effect);
        } else {
            target.DragLeave()?;
        }
    }
    inner.state.callbacks.input.replace(previous);
    Ok((effects, events.take()))
}

#[test]
fn drags_with_an_empty_file_list_are_refused() -> anyhow::Result<()> {
    use windows::Win32::{
        System::Memory::{GlobalLock, GlobalUnlock},
        UI::Shell::DROPFILES,
    };

    let (effects, events) = with_custom_title_bar(|_, hwnd, _, platform| -> anyhow::Result<_> {
        let inner = platform.window_for_test(hwnd).unwrap();
        let size = std::mem::size_of::<DROPFILES>();
        // SAFETY: The zeroed allocation holds the header and two terminating
        // UTF-16 zeros. We finish writing the header before unlocking it.
        let files = unsafe {
            let global = Owned::new(GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, size + 4)?);
            let ptr = GlobalLock(*global);
            anyhow::ensure!(!ptr.is_null(), "GlobalLock returned null");
            ptr.cast::<DROPFILES>().write(DROPFILES {
                pFiles: size as u32,
                fWide: true.into(),
                ..Default::default()
            });
            GlobalUnlock(*global).ok();
            global
        };
        Ok(drag_over_window(&inner, CF_HDROP, files, true)?)
    })??;
    assert_eq!(effects, [DROPEFFECT_NONE; 3]);
    assert!(events.is_empty(), "{events:?}");
    Ok(())
}

#[test]
fn one_move_over_the_title_bar_is_enough_to_notice_the_exit() -> anyhow::Result<()> {
    use windows::Win32::UI::Controls::WM_MOUSELEAVE;

    let exits = with_custom_title_bar(|_, hwnd, _, _| {
        let caption = Some(WPARAM(HTCAPTION as usize));
        [
            (WM_MOUSEMOVE, None, WM_MOUSELEAVE),
            (WM_NCMOUSEMOVE, caption, WM_NCMOUSELEAVE),
            (WM_MOUSEMOVE, None, WM_MOUSELEAVE),
        ]
        .map(|(message, hit, leave)| {
            let mut msg = MSG::default();
            // The pointer isn't over the hidden window, so Windows reports the exit as soon
            // as the window asks for it.
            // SAFETY: The messages target the live test window and carry only integers.
            unsafe {
                SendMessageW(hwnd, message, hit, Some(LPARAM(0x0010_0010)));
                PeekMessageW(&mut msg, Some(hwnd), leave, leave, PM_REMOVE).as_bool()
            }
        })
    })?;
    assert_eq!(exits, [true; 3]);
    Ok(())
}

#[test]
fn drags_without_files_are_refused() -> anyhow::Result<()> {
    let (dropped, left) = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let drag_text = |drop| {
            // SAFETY: The zeroed allocation holds an empty null-terminated UTF-16 string.
            let text = unsafe { Owned::new(GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, 2)?) };
            drag_over_window(&inner, CF_UNICODETEXT, text, drop)
        };
        (drag_text(true), drag_text(false))
    })?;
    let (effects, events) = dropped?;
    assert_eq!(effects, [DROPEFFECT_NONE; 3]);
    assert!(events.is_empty(), "{events:?}");
    let (effects, events) = left?;
    assert_eq!(effects, [DROPEFFECT_NONE; 2]);
    assert!(events.is_empty(), "{events:?}");
    Ok(())
}

#[test]
fn text_of_the_window_can_come_back() -> anyhow::Result<()> {
    let (effects, events) = with_custom_title_bar(|_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        // SAFETY: The zeroed allocation holds an empty null-terminated UTF-16 string.
        let text = unsafe { Owned::new(GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, 2)?) };
        inner.state.is_dragging_text.set(true);
        drag_over_window(&inner, CF_UNICODETEXT, text, true)
    })??;
    assert_eq!(effects, [DROPEFFECT_COPY; 3]);
    assert!(
        matches!(
            events.as_slice(),
            [
                PlatformInput::FileDrop(FileDropEvent::Entered { paths, .. }),
                PlatformInput::FileDrop(FileDropEvent::Pending { .. }),
                PlatformInput::FileDrop(FileDropEvent::Submit { .. }),
            ] if paths.paths().is_empty()
        ),
        "{events:?}"
    );
    Ok(())
}

#[test]
fn drags_with_files_are_accepted() -> anyhow::Result<()> {
    let path = PathBuf::from(r"C:\Temp\file.txt");
    let dragged = path.clone();
    let (dropped, left) = with_custom_title_bar(move |_, hwnd, _, platform| {
        let inner = platform.window_for_test(hwnd).unwrap();
        let drag_file = |drop| {
            let files = drop_files_global(&FileDragPaths::new([(dragged.clone(), false)])).unwrap();
            drag_over_window(&inner, CF_HDROP, files, drop)
        };
        (drag_file(true), drag_file(false))
    })?;
    let (effects, events) = dropped?;
    assert_eq!(effects, [DROPEFFECT_COPY; 3]);
    assert!(
        matches!(
            events.as_slice(),
            [
                PlatformInput::FileDrop(FileDropEvent::Entered { paths, .. }),
                PlatformInput::FileDrop(FileDropEvent::Pending { .. }),
                PlatformInput::FileDrop(FileDropEvent::Submit { .. }),
            ] if paths.paths() == [path]
        ),
        "{events:?}"
    );
    let (effects, events) = left?;
    assert_eq!(effects, [DROPEFFECT_COPY; 2]);
    assert!(
        matches!(
            events.as_slice(),
            [
                PlatformInput::FileDrop(FileDropEvent::Entered { .. }),
                PlatformInput::FileDrop(FileDropEvent::Pending { .. }),
                PlatformInput::FileDrop(FileDropEvent::Exited),
            ]
        ),
        "{events:?}"
    );
    Ok(())
}

#[test]
fn losing_capture_cancels_held_client_buttons_without_duplicates() -> anyhow::Result<()> {
    use gpui::{AppContext, Empty, WindowOptions, point, px};
    use windows::Win32::System::SystemServices::{MK_LBUTTON, MK_RBUTTON};

    let platform = Rc::new(WindowsPlatform::for_window_tests()?);
    let (stolen, multi, normal, late_release, missed_second_up, title_bar) = inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, first, _| {
            let second = cx
                .open_window(
                    WindowOptions {
                        show: false,
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| Empty),
                )
                .await
                .unwrap();
            let other = second
                .update(cx, |_, window, _| super::window_hwnd(window))
                .unwrap();
            let inner = platform.window_for_test(first).unwrap();
            let releases = Rc::new(RefCell::new(Vec::new()));
            inner.state.callbacks.input.set(Box::new({
                let releases = releases.clone();
                move |event| {
                    if let PlatformInput::MouseUp(up) = event {
                        releases.borrow_mut().push((up.button, up.position));
                    }
                    DispatchEventResult::default()
                }
            }));
            let left = Some(WPARAM(MK_LBUTTON.0 as usize));
            let both = Some(WPARAM((MK_LBUTTON | MK_RBUTTON).0 as usize));
            // The cancellation is already queued, so it runs first.
            let drain = async || cx.foreground_executor().spawn(async {}).await;
            let take = || std::mem::take(&mut *releases.borrow_mut());

            // 1. Capture stolen while left is held cancels it at (-1, -1).
            // SAFETY: Both windows belong to the test thread and messages carry only scalars.
            unsafe {
                SendMessageW(first, WM_LBUTTONDOWN, left, None);
                SendMessageW(other, WM_LBUTTONDOWN, left, None);
            }
            drain().await;
            let stolen = take();
            // SAFETY: Release the second window's capture before the next scenario.
            unsafe { SendMessageW(other, WM_LBUTTONUP, None, None) };

            // 2. Right released while left stays held; capture loss only cancels left.
            // SAFETY: Both windows belong to the test thread and messages carry only scalars.
            unsafe {
                SendMessageW(first, WM_LBUTTONDOWN, left, None);
                SendMessageW(first, WM_RBUTTONDOWN, both, None);
                SendMessageW(first, WM_RBUTTONUP, left, None);
                SendMessageW(other, WM_LBUTTONDOWN, left, None);
            }
            drain().await;
            let multi = take();
            // SAFETY: Release the second window's capture before the next scenario.
            unsafe { SendMessageW(other, WM_LBUTTONUP, None, None) };

            // 3. Normal release emits exactly one mouse up despite synchronous WM_CAPTURECHANGED.
            // SAFETY: First window belongs to the test thread and messages carry only scalars.
            unsafe {
                SendMessageW(first, WM_LBUTTONDOWN, left, None);
                SendMessageW(first, WM_LBUTTONUP, None, None);
            }
            drain().await;
            let normal = take();

            // 4. Real mouse up arriving after capture loss suppresses the queued cancel.
            // SAFETY: Both windows belong to the test thread and messages carry only scalars.
            unsafe {
                SendMessageW(first, WM_LBUTTONDOWN, left, None);
                SendMessageW(other, WM_LBUTTONDOWN, left, None);
                SendMessageW(first, WM_LBUTTONUP, None, None);
            }
            drain().await;
            let late_release = take();
            // SAFETY: Release the second window's capture.
            unsafe { SendMessageW(other, WM_LBUTTONUP, None, None) };

            // 5. Normal final release with no held flags clears any stale button bit before ReleaseCapture.
            // SAFETY: First window belongs to the test thread and messages carry only scalars.
            unsafe {
                SendMessageW(first, WM_LBUTTONDOWN, left, None);
                SendMessageW(first, WM_RBUTTONDOWN, both, None);
                SendMessageW(first, WM_LBUTTONUP, None, None);
            }
            drain().await;
            let missed_second_up = take();

            // 6. The app handles a press in its own title bar, which takes the capture too.
            let caption = Some(WPARAM(HTCAPTION as usize));
            // SAFETY: Both windows belong to the test thread and messages carry only scalars.
            unsafe {
                SendMessageW(first, WM_NCLBUTTONDOWN, caption, None);
                SendMessageW(other, WM_LBUTTONDOWN, left, None);
            }
            drain().await;
            let title_bar = take();
            // SAFETY: Release the second window's capture.
            unsafe { SendMessageW(other, WM_LBUTTONUP, None, None) };

            (
                stolen,
                multi,
                normal,
                late_release,
                missed_second_up,
                title_bar,
            )
        },
    )?;

    let cancelled = point(px(-1.), px(-1.));
    assert_eq!(stolen, [(MouseButton::Left, cancelled)]);
    assert_eq!(title_bar, [(MouseButton::Left, cancelled)]);
    assert_eq!(
        multi,
        [
            (MouseButton::Right, point(px(0.), px(0.))),
            (MouseButton::Left, cancelled),
        ]
    );
    assert_eq!(normal, [(MouseButton::Left, point(px(0.), px(0.)))]);
    assert_eq!(late_release, [(MouseButton::Left, point(px(0.), px(0.)))]);
    assert_eq!(
        missed_second_up,
        [(MouseButton::Left, point(px(0.), px(0.)))]
    );
    Ok(())
}

/// A finger lands on the topmost window under it that the compositor has a frame of.
fn raise_for_touches(hwnd: HWND, inner: &WindowsWindowInner) -> windows::core::Result<()> {
    let validation = WPARAM(inner.resources.validation_number);
    let flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE;
    // SAFETY: The test owns this live window on its UI thread.
    unsafe {
        SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, flags)?;
        SendMessageW(hwnd, WM_GPUI_FORCE_UPDATE_WINDOW, Some(validation), None);
        DwmFlush()
    }
}

fn inject_touches(contacts: &[(u32, POINT, POINTER_FLAGS)]) -> anyhow::Result<()> {
    use windows::Win32::{
        Foundation::{ERROR_NOT_READY, RECT},
        UI::Input::Pointer::*,
    };

    let samples: Vec<_> = contacts
        .iter()
        .map(|&(id, point, flags)| POINTER_TOUCH_INFO {
            pointerInfo: POINTER_INFO {
                pointerType: PT_TOUCH,
                pointerId: id,
                pointerFlags: flags,
                ptPixelLocation: point,
                ..Default::default()
            },
            touchMask: TOUCH_MASK_CONTACTAREA | TOUCH_MASK_PRESSURE | TOUCH_MASK_ORIENTATION,
            rcContact: RECT {
                left: point.x - 3,
                right: point.x + 3,
                top: point.y - 3,
                bottom: point.y + 3,
            },
            pressure: 512,
            orientation: 90,
            ..Default::default()
        })
        .collect();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        // SAFETY: The initialized samples live through the call.
        match unsafe { InjectTouchInput(&samples) } {
            Err(error)
                if error.code() == ERROR_NOT_READY.to_hresult()
                    && std::time::Instant::now() < deadline => {}
            result => {
                return result.map_err(|error| anyhow::anyhow!("inject {contacts:?}: {error}"));
            }
        }
    }
}

#[test]
#[ignore = "injects touch input into the interactive Windows desktop"]
fn windows_touch_injected_tap_clicks_and_pan_only_scrolls() -> Result<(), String> {
    use anyhow::Context as _;
    use gpui::{Context, InteractiveElement, IntoElement, Render, Styled, TouchPhase, div};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use windows::Win32::UI::Input::Pointer::*;

    #[derive(Default)]
    struct Observed {
        presses: Cell<usize>,
        releases: Cell<usize>,
        drags: Cell<usize>,
        scrolls: Cell<usize>,
    }

    struct Target(Rc<Observed>);

    impl Render for Target {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let press = self.0.clone();
            let release = self.0.clone();
            let drag = self.0.clone();
            let scroll = self.0.clone();
            div()
                .size_full()
                .on_mouse_down(MouseButton::Left, move |_, _, _| {
                    press.presses.update(|n| n + 1)
                })
                .on_mouse_up(MouseButton::Left, move |_, _, _| {
                    release.releases.update(|n| n + 1)
                })
                .on_mouse_move(move |event, _, _| {
                    if event.dragging() {
                        drag.drags.update(|n| n + 1);
                    }
                })
                .on_scroll(move |_, _, _| scroll.scrolls.update(|n| n + 1))
        }
    }

    let platform = Rc::new(WindowsPlatform::for_window_tests().map_err(|error| error.to_string())?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            inner.show_window(SW_SHOW);
            let seen = Rc::new(Observed::default());
            cx.update(|window, cx| {
                window.replace_root(cx, |_, _| Target(seen.clone()));
                window.draw(cx).clear(cx);
            })?;
            raise_for_touches(hwnd, &inner)?;
            let landed = Arc::new(AtomicBool::new(false));
            let started = landed.clone();
            let (send, mut phases) = mpsc::unbounded();
            let mut dispatch = inner.state.callbacks.input.take().unwrap();
            inner.state.callbacks.input.set(Box::new(move |event| {
                if let Some(touch) = event.touch_event() {
                    if touch.phase == TouchPhase::Started {
                        started.store(true, Ordering::Release);
                    }
                    let _ = send.unbounded_send(touch.phase);
                }
                dispatch(event)
            }));
            let mut point = POINT { x: 100, y: 170 };
            // SAFETY: The test owns the live window and point is writable.
            unsafe { ClientToScreen(hwnd, &mut point).ok()? };
            let injector = cx.background_executor().dedicated_executor();
            for distance in [0, -80] {
                let landed = landed.clone();
                landed.store(false, Ordering::Release);
                injector
                    .spawn(async move {
                        // SAFETY: This test injects one contact into its own visible window.
                        if distance == 0 {
                            unsafe { InitializeTouchInjection(2, TOUCH_FEEDBACK_NONE) }
                                .context("initialize touch injection")?;
                        }
                        let contact = POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT;
                        for (flags, dy) in [
                            (contact | POINTER_FLAG_DOWN, 0),
                            (contact | POINTER_FLAG_UPDATE, distance),
                            (POINTER_FLAG_UP, distance),
                        ] {
                            let position = POINT {
                                x: point.x,
                                y: point.y + dy,
                            };
                            let deadline = std::time::Instant::now() + Duration::from_secs(5);
                            loop {
                                inject_touches(&[(1, position, flags)])?;
                                if !flags.contains(POINTER_FLAG_UPDATE)
                                    || landed.load(Ordering::Acquire)
                                    || std::time::Instant::now() >= deadline
                                {
                                    break;
                                }
                            }
                        }
                        anyhow::Ok(())
                    })
                    .await?;
                let timeout = cx
                    .background_executor()
                    .timer(Duration::from_secs(10))
                    .fuse();
                futures::pin_mut!(timeout);
                let mut started = false;
                loop {
                    let phase = futures::select! {
                        phase = phases.next().fuse() => phase.context("touch stream closed")?,
                        _ = timeout => anyhow::bail!("missing touch release for {distance}, started {started}"),
                    };
                    match phase {
                        TouchPhase::Started => {
                            anyhow::ensure!(!started, "duplicate touch");
                            started = true;
                        }
                        TouchPhase::Moved => anyhow::ensure!(started, "move without a touch"),
                        TouchPhase::Ended => {
                            anyhow::ensure!(started, "release without a touch");
                            break;
                        }
                        TouchPhase::Cancelled => anyhow::bail!("cancelled touch for {distance}"),
                    }
                }
                if distance == 0 {
                    anyhow::ensure!(
                        (seen.presses.get(), seen.releases.get()) == (1, 1),
                        "tap: {} presses and {} releases",
                        seen.presses.get(),
                        seen.releases.get()
                    );
                    anyhow::ensure!(seen.scrolls.get() == 0, "tap scrolled");
                }
            }
            let counts = (seen.presses.get(), seen.releases.get(), seen.drags.get());
            anyhow::ensure!(
                counts == (1, 1, 0),
                "presses, releases and drags: {counts:?}"
            );
            anyhow::ensure!(seen.scrolls.get() > 0, "pan did not scroll");
            Ok(())
        },
    )
    .and_then(|result| result)
    .map_err(|error| format!("{error:#}"))
}

#[test]
#[ignore = "injects touch input into the interactive Windows desktop"]
fn windows_touch_injected_fingers_pinch_and_do_not_click() -> Result<(), String> {
    use anyhow::Context as _;
    use gpui::{
        Context, InteractiveElement, IntoElement, PinchEvent, Render, Styled, TouchPhase, div,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use windows::Win32::UI::Input::Pointer::*;

    #[derive(Default)]
    struct Observed {
        pinches: RefCell<Vec<PinchEvent>>,
        others: Cell<usize>,
    }

    struct Target(Rc<Observed>);

    impl Render for Target {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let pinch = self.0.clone();
            let press = self.0.clone();
            let scroll = self.0.clone();
            div()
                .size_full()
                .on_pinch(move |event, _, _| pinch.pinches.borrow_mut().push(event.clone()))
                .on_any_mouse_down(move |_, _, _| press.others.update(|n| n + 1))
                .on_scroll(move |_, _, _| scroll.others.update(|n| n + 1))
        }
    }

    let platform = Rc::new(WindowsPlatform::for_window_tests().map_err(|error| error.to_string())?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            inner.show_window(SW_SHOW);
            let seen = Rc::new(Observed::default());
            cx.update(|window, cx| {
                window.replace_root(cx, |_, _| Target(seen.clone()));
                window.draw(cx).clear(cx);
            })?;
            raise_for_touches(hwnd, &inner)?;
            let landed = Arc::new(AtomicUsize::new(0));
            let started = landed.clone();
            let (send, mut lifts) = mpsc::unbounded();
            let mut dispatch = inner.state.callbacks.input.take().unwrap();
            inner.state.callbacks.input.set(Box::new(move |event| {
                let phase = event.touch_event().map(|touch| touch.phase);
                let result = dispatch(event);
                match phase {
                    Some(TouchPhase::Started) => {
                        started.fetch_add(1, Ordering::Release);
                    }
                    Some(phase @ (TouchPhase::Ended | TouchPhase::Cancelled)) => {
                        let _ = send.unbounded_send(phase);
                    }
                    Some(TouchPhase::Moved) | None => {}
                }
                result
            }));
            let mut middle = POINT { x: 150, y: 170 };
            // SAFETY: The test owns the live window and middle is writable.
            unsafe { ClientToScreen(hwnd, &mut middle).ok()? };
            cx.background_executor()
                .dedicated_executor()
                .spawn(async move {
                    // SAFETY: This test injects two contacts into its own visible window.
                    unsafe { InitializeTouchInjection(2, TOUCH_FEEDBACK_NONE) }
                        .context("initialize touch injection")?;
                    let place = |distance, flags| {
                        let at = |x| POINT { x, y: middle.y };
                        inject_touches(&[
                            (0, at(middle.x - distance), flags),
                            (1, at(middle.x + distance), flags),
                        ])
                    };
                    let contact = POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT;
                    place(30, contact | POINTER_FLAG_DOWN)?;
                    let deadline = std::time::Instant::now() + Duration::from_secs(5);
                    while landed.load(Ordering::Acquire) < 2
                        && std::time::Instant::now() < deadline
                    {
                        place(30, contact | POINTER_FLAG_UPDATE)?;
                    }
                    place(60, contact | POINTER_FLAG_UPDATE)?;
                    place(90, contact | POINTER_FLAG_UPDATE)?;
                    place(90, POINTER_FLAG_UP)
                })
                .await?;
            let timeout = cx
                .background_executor()
                .timer(Duration::from_secs(10))
                .fuse();
            futures::pin_mut!(timeout);
            for finger in 1..=2 {
                let phase = futures::select! {
                    phase = lifts.next().fuse() => phase.context("touch stream closed")?,
                    _ = timeout => anyhow::bail!("finger {finger} did not lift: {:?}", seen.pinches),
                };
                anyhow::ensure!(phase == TouchPhase::Ended, "finger {finger} was cancelled");
            }

            let pinches = seen.pinches.take();
            let phases: Vec<_> = pinches.iter().map(|pinch| pinch.phase).collect();
            let [TouchPhase::Started, moves @ .., TouchPhase::Ended] = phases.as_slice() else {
                anyhow::bail!("pinch: {pinches:?}");
            };
            anyhow::ensure!(
                !moves.is_empty() && moves.iter().all(|phase| *phase == TouchPhase::Moved),
                "pinch: {pinches:?}"
            );
            let zoom: f32 = pinches.iter().map(|pinch| 1. + pinch.delta).product();
            anyhow::ensure!((zoom - 3.).abs() < 0.05, "zoomed by {zoom}: {pinches:?}");
            anyhow::ensure!(seen.others.get() == 0, "the fingers clicked or scrolled");
            Ok(())
        },
    )
    .and_then(|result| result)
    .map_err(|error| format!("{error:#}"))
}

#[test]
#[ignore = "injects pen input into the interactive Windows desktop"]
fn windows_pen_injected_out_of_reach_ends_the_hover() -> Result<(), String> {
    use anyhow::Context as _;
    use windows::Win32::UI::{
        Controls::{
            CreateSyntheticPointerDevice, DestroySyntheticPointerDevice, HSYNTHETICPOINTERDEVICE,
            POINTER_FEEDBACK_NONE, POINTER_TYPE_INFO, POINTER_TYPE_INFO_0,
        },
        Input::Pointer::*,
        WindowsAndMessaging::{PEN_FLAG_NONE, PEN_MASK_NONE, PT_PEN},
    };

    enum Seen {
        Move(Point<Pixels>),
        Exit,
    }

    let platform = Rc::new(WindowsPlatform::for_window_tests().map_err(|error| error.to_string())?);
    inspect_window_on(
        platform.clone(),
        WindowBounds::Windowed,
        None,
        async move |cx, hwnd, _| {
            let inner = platform.window_for_test(hwnd).unwrap();
            inner.show_window(SW_SHOW);
            raise_for_touches(hwnd, &inner)?;
            let (send, mut seen) = mpsc::unbounded();
            inner.state.callbacks.input.set(Box::new(move |event| {
                let _ = match event {
                    PlatformInput::MouseMove(event) => {
                        send.unbounded_send(Seen::Move(event.position))
                    }
                    PlatformInput::MouseExited(_) => send.unbounded_send(Seen::Exit),
                    _ => Ok(()),
                };
                DispatchEventResult::default()
            }));
            let mut origin = POINT::default();
            // SAFETY: The test owns the live window and origin is writable.
            unsafe { ClientToScreen(hwnd, &mut origin).ok()? };
            let injector = cx.background_executor().dedicated_executor();
            // A pen comes near, moves and goes, twice at the same place.
            for _ in 0..2 {
                let (moved, mut moves) = mpsc::unbounded();
                let pen = injector.spawn(async move {
                    // SAFETY: This test injects one pen over its own visible window.
                    let device =
                        unsafe { CreateSyntheticPointerDevice(PT_PEN, 1, POINTER_FEEDBACK_NONE) }
                            .context("create a pen")?
                            .0 as usize;
                    let inject = |flags, x| {
                        let sample = POINTER_TYPE_INFO {
                            r#type: PT_PEN,
                            Anonymous: POINTER_TYPE_INFO_0 {
                                penInfo: POINTER_PEN_INFO {
                                    pointerInfo: POINTER_INFO {
                                        pointerType: PT_PEN,
                                        pointerFlags: flags,
                                        ptPixelLocation: POINT {
                                            x: origin.x + x,
                                            y: origin.y + 170,
                                        },
                                        ..Default::default()
                                    },
                                    penFlags: PEN_FLAG_NONE,
                                    penMask: PEN_MASK_NONE,
                                    ..Default::default()
                                },
                            },
                        };
                        let device = HSYNTHETICPOINTERDEVICE(device as _);
                        // SAFETY: The device is live and the sample is initialized for a pen.
                        unsafe { InjectSyntheticPointerInput(device, &[sample]) }
                            .with_context(|| format!("inject {flags:?}"))
                    };
                    let near = POINTER_FLAG_INRANGE | POINTER_FLAG_UPDATE;
                    let mut result = inject(near, 100).and_then(|()| inject(near, 140));
                    if result.is_ok() {
                        // The pen stays until the window has seen it, or the test has given up.
                        let _ = moves.next().await;
                        result = inject(POINTER_FLAG_UPDATE, 140);
                    }
                    // SAFETY: The device was created above and isn't used again.
                    unsafe { DestroySyntheticPointerDevice(HSYNTHETICPOINTERDEVICE(device as _)) };
                    result
                });
                let timeout = cx
                    .background_executor()
                    .timer(Duration::from_secs(10))
                    .fuse();
                futures::pin_mut!(timeout);
                let mut before = Vec::new();
                loop {
                    let event = futures::select! {
                        event = seen.next().fuse() => event.context("input stream closed")?,
                        _ = timeout => anyhow::bail!("no exit after {before:?}"),
                    };
                    match event {
                        Seen::Exit => break,
                        Seen::Move(position) => {
                            if position == point(px(140.), px(170.)) {
                                let _ = moved.unbounded_send(());
                            }
                            before.push(position);
                        }
                    }
                }
                pen.await?;
                anyhow::ensure!(!before.is_empty(), "the pen did not hover");
                anyhow::ensure!(!inner.state.hovered.get(), "still hovered");
            }

            // Windows repeats the position of the cursor when something moves under it.
            let position = LPARAM((170 << 16) | 140);
            // SAFETY: The test owns this live window on its UI thread.
            unsafe { SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(position)) };
            anyhow::ensure!(!inner.state.hovered.get(), "a repeated position hovers");
            // SAFETY: As above.
            unsafe { SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(LPARAM(position.0 + 1))) };
            anyhow::ensure!(inner.state.hovered.get(), "the mouse does not hover");
            Ok(())
        },
    )
    .and_then(|result| result)
    .map_err(|error| format!("{error:#}"))
}
