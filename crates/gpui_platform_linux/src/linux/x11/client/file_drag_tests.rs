//! Files dragged out of a window, over the windows of another program.
use super::{
    input_tests::{Display, TestWindow, xdotool},
    *,
};
use gpui::{ExternalDragPayload, FileDragPaths, MouseButton, TextDrag};
use std::cell::Cell;
use x11rb::{
    protocol::xproto::{CreateWindowAux, InputFocus, WindowClass},
    rust_connection::RustConnection,
};

const URI_LIST: &str = "file:///tmp/a%20b.txt\r\nfile:///tmp/folder\r\n";

/// How a program answers files over its window.
#[derive(Clone, Copy, PartialEq)]
enum Answer {
    Take,
    Refuse,
    Silence,
}

/// Another program with one window at the top of the screen.
struct Target {
    connection: RustConnection,
    window: xproto::Window,
    answer: Cell<Answer>,
    /// The messages of the drag, without the repeated positions.
    heard: RefCell<Vec<&'static str>>,
    files: RefCell<Option<Vec<u8>>>,
    offered: RefCell<Vec<xproto::Atom>>,
    /// The type that it asks for.
    wanted: Cell<&'static str>,
}

impl Target {
    fn open(left: i16) -> Self {
        let (connection, screen) = RustConnection::connect(None).unwrap();
        let root = connection.setup().roots[screen].root;
        let window = connection.generate_id().unwrap();
        connection
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                window,
                root,
                left,
                0,
                100,
                100,
                0,
                WindowClass::INPUT_OUTPUT,
                x11rb::COPY_FROM_PARENT,
                &CreateWindowAux::new().override_redirect(1),
            )
            .unwrap();
        let target = Self {
            connection,
            window,
            answer: Cell::new(Answer::Take),
            heard: RefCell::default(),
            files: RefCell::default(),
            offered: RefCell::default(),
            wanted: Cell::new("text/uri-list"),
        };
        target.set(window, "XdndAware", AtomEnum::ATOM, 5);
        target.connection.map_window(window).unwrap();
        target.sync();
        target
    }

    fn atom(&self, name: &str) -> xproto::Atom {
        let cookie = self.connection.intern_atom(false, name.as_bytes()).unwrap();
        cookie.reply().unwrap().atom
    }

    fn set(&self, window: xproto::Window, property: &str, kind: AtomEnum, value: u32) {
        let mode = xproto::PropMode::REPLACE;
        self.connection
            .change_property32(mode, window, self.atom(property), kind, &[value])
            .unwrap();
    }

    fn sync(&self) {
        let reply = self.connection.get_input_focus().unwrap().reply();
        reply.unwrap();
    }

    fn send(&self, to: xproto::Window, kind: &str, data: [u32; 5]) {
        let message = ClientMessageEvent::new(32, to, self.atom(kind), data);
        self.connection
            .send_event(false, to, EventMask::NO_EVENT, message)
            .unwrap();
        self.connection.flush().unwrap();
    }

    fn convert(&self, kind: &str, time: xproto::Timestamp) {
        let (selection, kind) = (self.atom("XdndSelection"), self.atom(kind));
        self.connection
            .convert_selection(self.window, selection, kind, kind, time)
            .unwrap();
        self.connection.flush().unwrap();
    }

    fn hear(&self, message: &'static str) {
        let mut heard = self.heard.borrow_mut();
        if message != "position" || heard.last() != Some(&message) {
            heard.push(message);
        }
    }

    /// Handles what has arrived, and returns what it has heard so far.
    fn heard(&self) -> Vec<&'static str> {
        while let Some(event) = self.connection.poll_for_event().unwrap() {
            match event {
                Event::ClientMessage(message) => {
                    let data = message.data.as_data32();
                    let [source, _, _, time, _] = data;
                    assert_eq!(message.window, self.window);
                    if message.type_ == self.atom("XdndEnter") {
                        if self.wanted.get() == "text/uri-list" {
                            assert_eq!(data[1..], [5 << 24, self.atom("text/uri-list"), 0, 0]);
                        } else {
                            let types = ["text/html", "text/plain;charset=utf-8", "UTF8_STRING"];
                            let [first, second, third] = types.map(|name| self.atom(name));
                            assert_eq!(data[1..], [5 << 24 | 1, first, second, third]);
                        }
                        self.hear("enter");
                    } else if message.type_ == self.atom("XdndPosition") {
                        assert_eq!(data[4], self.atom("XdndActionCopy"));
                        assert_ne!(time, x11rb::CURRENT_TIME);
                        self.hear("position");
                        let accepts = match self.answer.get() {
                            Answer::Take => 1,
                            Answer::Refuse => 0,
                            Answer::Silence => continue,
                        };
                        let action = data[4] * accepts;
                        self.send(source, "XdndStatus", [self.window, accepts, 0, 0, action]);
                    } else if message.type_ == self.atom("XdndLeave") {
                        self.hear("leave");
                    } else if message.type_ == self.atom("XdndDrop") {
                        self.hear("drop");
                        self.convert("TARGETS", data[2]);
                        self.convert(self.wanted.get(), data[2]);
                    }
                }
                Event::SelectionNotify(event) => {
                    assert_ne!(event.property, x11rb::NONE);
                    let property = self.connection.get_property(
                        true,
                        self.window,
                        event.property,
                        AtomEnum::ANY,
                        0,
                        u32::MAX / 4,
                    );
                    let property = property.unwrap().reply().unwrap();
                    if event.target == self.atom("TARGETS") {
                        self.offered.replace(property.value32().unwrap().collect());
                        continue;
                    }
                    self.files.replace(Some(property.value));
                    let owner = self.connection.get_selection_owner(event.selection);
                    let source = owner.unwrap().reply().unwrap().owner;
                    let copy = self.atom("XdndActionCopy");
                    self.send(source, "XdndFinished", [self.window, 1, copy, 0, 0]);
                }
                _ => {}
            }
        }
        self.heard.borrow().clone()
    }
}

/// Presses the button in the window and drags two files out of it.
fn drag_out(display: &mut Display, window: &TestWindow) {
    let files = FileDragPaths::new([
        (PathBuf::from("/tmp/a b.txt"), false),
        (PathBuf::from("/tmp/folder"), true),
    ]);
    drag_payload_out(display, window, &ExternalDragPayload::Files(files));
}

fn drag_payload_out(display: &mut Display, window: &TestWindow, payload: &ExternalDragPayload) {
    xdotool(&["mousemove", "50", "50", "mousedown", "1"]);
    display.wait_until("the button is down", || {
        matches!(
            window.input.borrow().last(),
            Some(PlatformInput::MouseDown(_))
        )
    });
    window.input.borrow_mut().clear();
    assert!(window.window.can_start_external_drag());
    assert!(window.window.start_external_drag(payload));
}

/// How often GPUI has heard that the drag is over. It gets no button and no moves meanwhile.
fn ended(window: &TestWindow) -> usize {
    let input = window.input.borrow();
    assert!(!input.iter().any(|input| matches!(
        input,
        PlatformInput::MouseUp(_) | PlatformInput::MouseMove(_) | PlatformInput::KeyDown(_)
    )));
    let ends = input
        .iter()
        .filter(|input| matches!(input, PlatformInput::FileDrop(FileDropEvent::Ended)));
    ends.count()
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_files_are_dragged_to_another_program() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    for has_proxy in [false, true] {
        let target = Target::open(200);
        if has_proxy {
            // The visible window leaves its drops to one that nobody sees.
            let seen = Target::open(200);
            let (kind, proxy) = (AtomEnum::WINDOW, target.window);
            seen.set(seen.window, "XdndProxy", kind, proxy);
            seen.set(proxy, "XdndProxy", kind, proxy);
            seen.sync();
            drag_out(&mut display, &window);
            xdotool(&["mousemove", "250", "50"]);
            let heard = RefCell::new(None);
            display.wait_until("the proxy hears of the files", || {
                heard.replace(target.connection.poll_for_event().unwrap());
                matches!(&*heard.borrow(), Some(Event::ClientMessage(message))
                    if message.window == seen.window)
            });
            assert!(seen.heard().is_empty());
            xdotool(&["mousemove", "150", "50", "mouseup", "1"]);
            display.wait_until("the drag is over", || ended(&window) == 1);
            continue;
        }
        drag_out(&mut display, &window);
        xdotool(&["mousemove", "250", "50"]);
        display.wait_until("the files are over the target", || {
            target.heard() == ["enter", "position"]
        });
        assert_eq!(ended(&window), 0);
        xdotool(&["mousemove", "260", "60", "mouseup", "1"]);
        display.wait_until("the files arrive", || {
            target.heard();
            ended(&window) == 1
        });
        assert_eq!(target.heard(), ["enter", "position", "drop"]);
        assert_eq!(target.files.take().unwrap(), URI_LIST.as_bytes());
        let offered = target.offered.take();
        assert_eq!(
            offered,
            [target.atom("TARGETS"), target.atom("text/uri-list")]
        );
    }
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_text_is_dragged_to_another_program() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    let text = TextDrag::new("näive\ntext").with_format("text/html", *b"<b>text</b>");
    let payload = ExternalDragPayload::Text(text);
    let nothing = ExternalDragPayload::Text(TextDrag::default());
    assert!(!window.window.start_external_drag(&nothing));
    for (wanted, expected) in [
        ("text/html", "<b>text</b>"),
        ("text/plain;charset=utf-8", "näive\ntext"),
        ("UTF8_STRING", "näive\ntext"),
        ("text/plain", "näive\ntext"),
    ] {
        target.wanted.set(wanted);
        target.heard.borrow_mut().clear();
        drag_payload_out(&mut display, &window, &payload);
        xdotool(&["mousemove", "250", "50"]);
        display.wait_until("the text is over the target", || {
            target.heard() == ["enter", "position"]
        });
        xdotool(&["mouseup", "1"]);
        display.wait_until("the text arrives", || {
            target.heard();
            ended(&window) == 1
        });
        assert_eq!(target.files.take().unwrap(), expected.as_bytes());
        let types = [
            "TARGETS",
            "text/html",
            "text/plain;charset=utf-8",
            "UTF8_STRING",
            "text/plain",
        ];
        assert_eq!(target.offered.take(), types.map(|name| target.atom(name)));
    }
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_text_can_come_back_into_its_window() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    target.wanted.set("text/plain");
    let text = TextDrag::new("text").with_format("text/html", *b"<b>text</b>");
    drag_payload_out(&mut display, &window, &ExternalDragPayload::Text(text));
    xdotool(&["mousemove", "250", "50"]);
    display.wait_until("the text is over the target", || {
        target.heard() == ["enter", "position"]
    });
    xdotool(&["mousemove", "50", "50"]);
    display.wait_until("the text is back", || {
        window.input.borrow().iter().any(|input| {
            matches!(input, PlatformInput::FileDrop(FileDropEvent::Entered { paths, .. })
                if paths.paths().is_empty())
        })
    });
    xdotool(&["mouseup", "1"]);
    display.wait_until("the drag is over", || ended(&window) == 1);
    let input = window.input.borrow();
    let drops = input
        .iter()
        .filter(|input| matches!(input, PlatformInput::FileDrop(FileDropEvent::Submit { .. })));
    assert_eq!(drops.count(), 1);
    assert_eq!(target.heard(), ["enter", "position", "leave"]);
    let state = display.client.0.0.borrow();
    assert_eq!(state.pointer.position, point(px(50.), px(50.)));
    assert_eq!(pressed_button_from_mask(state.pointer.buttons), None);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_program_can_refuse_dragged_files() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    target.answer.set(Answer::Refuse);
    drag_out(&mut display, &window);
    xdotool(&["mousemove", "250", "50", "mouseup", "1"]);
    display.wait_until("the drag is over", || {
        target.heard();
        ended(&window) == 1
    });
    display.wait_until("the files leave the target", || {
        target.heard() == ["enter", "position", "leave"]
    });
    assert!(target.files.take().is_none());
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_files_are_dragged_over_several_windows() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let [first, second] = [200, 400].map(Target::open);
    drag_out(&mut display, &window);
    for (x, target) in [("250", &first), ("450", &second), ("250", &first)] {
        target.heard.borrow_mut().clear();
        xdotool(&["mousemove", x, "50"]);
        display.wait_until("the files are over the window", || {
            first.heard();
            second.heard();
            target.heard() == ["enter", "position"]
        });
    }
    assert_eq!(second.heard(), ["enter", "position", "leave"]);
    xdotool(&["mousemove", "350", "50", "mouseup", "1"]);
    display.wait_until("the drag is over", || ended(&window) == 1);
    display.wait_until("the files leave the last window", || {
        first.heard() == ["enter", "position", "leave"]
    });
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_escape_cancels_a_drag_of_files() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    target
        .connection
        .set_input_focus(InputFocus::PARENT, window.id, x11rb::CURRENT_TIME)
        .unwrap();
    target.sync();
    drag_out(&mut display, &window);
    xdotool(&["mousemove", "250", "50"]);
    display.wait_until("the files are over the target", || {
        target.heard() == ["enter", "position"]
    });
    xdotool(&["key", "Escape"]);
    display.wait_until("the drag is over", || ended(&window) == 1);
    // The button is still down, and belongs to the drag until it is released.
    xdotool(&[
        "mousemove",
        "260",
        "60",
        "mouseup",
        "1",
        "mousemove",
        "50",
        "50",
    ]);
    display.wait_until("the files leave the target", || {
        target.heard() == ["enter", "position", "leave"]
    });
    display.wait_until("the pointer is back", || {
        matches!(
            window.input.borrow().last(),
            Some(PlatformInput::MouseMove(_))
        )
    });
    let presses = |input: &PlatformInput| matches!(input, PlatformInput::MouseUp(_));
    assert!(!window.input.borrow().iter().any(presses));

    xdotool(&["mousedown", "1", "mouseup", "1"]);
    display.wait_until("the window gets the next click", || {
        matches!(window.input.borrow().last(), Some(PlatformInput::MouseUp(event))
            if event.button == MouseButton::Left)
    });
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_window_that_closes_takes_its_files_back() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    drag_payload_out(
        &mut display,
        &window,
        &crate::linux::platform::pictured_files(),
    );
    xdotool(&["mousemove", "250", "50"]);
    display.wait_until("the files are over the target", || {
        target.heard() == ["enter", "position"]
    });
    assert!(display.client.0.0.borrow().drag_icon.is_some());
    drop(window);
    display.wait_until("the files leave the target", || {
        target.heard() == ["enter", "position", "leave"]
    });
    assert!(display.client.0.0.borrow().file_drag.is_none());
    assert!(display.client.0.0.borrow().drag_icon.is_none());
    xdotool(&["mouseup", "1"]);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_program_that_does_not_answer_is_given_up() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    target.answer.set(Answer::Silence);
    drag_out(&mut display, &window);
    xdotool(&["mousemove", "250", "50", "mouseup", "1"]);
    let client = display.client.0.clone();
    display.wait_until("the button is up", || {
        client.0.borrow().file_drag_timer.is_some()
    });
    assert_eq!(ended(&window), 0);
    // Runs until the time limit is over, or until the test is stopped.
    while ended(&window) == 0 {
        display.handle_events();
    }
    assert_eq!(ended(&window), 1);
    display.wait_until("the files leave the target", || {
        target.heard() == ["enter", "position", "leave"]
    });
    assert!(target.files.take().is_none());
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_files_are_dragged_again_before_the_last_target_answers() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    target.answer.set(Answer::Silence);
    drag_out(&mut display, &window);
    xdotool(&["mousemove", "250", "50", "mouseup", "1"]);
    let client = display.client.0.clone();
    display.wait_until("the button is up", || {
        client.0.borrow().file_drag_timer.is_some()
    });
    assert_eq!(target.heard(), ["enter", "position"]);

    target.answer.set(Answer::Take);
    drag_out(&mut display, &window);
    display.wait_until("the last files leave the target", || {
        target.heard() == ["enter", "position", "leave"]
    });
    target.heard.borrow_mut().clear();
    xdotool(&["mousemove", "250", "50"]);
    display.wait_until("the files are over the target", || {
        target.heard() == ["enter", "position"]
    });
    xdotool(&["mouseup", "1"]);
    display.wait_until("the files arrive", || {
        target.heard();
        ended(&window) == 1
    });
    assert_eq!(target.files.take().unwrap(), URI_LIST.as_bytes());
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_drag_from_another_window_ends_the_one_before() {
    let mut display = Display::connect();
    let mut other = display.open_window(2);
    let area = Bounds::new(point(px(400.), px(0.)), gpui::size(px(100.), px(100.)));
    other.window.set_bounds(area, None);
    let window = display.open_window(1);
    display.wait_until("the other window has moved", || {
        other.window.bounds().origin.x > px(100.)
    });
    let target = Target::open(200);
    target.answer.set(Answer::Silence);
    drag_out(&mut display, &window);
    xdotool(&["mousemove", "250", "50", "mouseup", "1"]);
    let client = display.client.0.clone();
    display.wait_until("the button is up", || {
        client.0.borrow().file_drag_timer.is_some()
    });
    assert_eq!(ended(&window), 0);

    // The target has not answered yet, and the button goes down in the other window.
    xdotool(&["mousemove", "450", "50", "mousedown", "1"]);
    display.wait_until("the button is down in the other window", || {
        matches!(
            other.input.borrow().last(),
            Some(PlatformInput::MouseDown(_))
        )
    });
    other.input.borrow_mut().clear();
    let files = FileDragPaths::new([(PathBuf::from("/tmp/a b.txt"), false)]);
    assert!(
        other
            .window
            .start_external_drag(&ExternalDragPayload::Files(files))
    );
    display.wait_until("the first window hears that its drag is over", || {
        ended(&window) == 1
    });
    // The drag of the other window goes on.
    assert_eq!(ended(&other), 0);
    xdotool(&["mouseup", "1"]);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_files_are_dragged_to_another_window_of_the_app() {
    let mut display = Display::connect();
    let mut other = display.open_window(2);
    let area = Bounds::new(point(px(200.), px(0.)), gpui::size(px(100.), px(100.)));
    other.window.set_bounds(area, None);
    let window = display.open_window(1);
    display.wait_until("the other window has moved", || {
        other.window.bounds().origin.x > px(100.)
    });
    drag_out(&mut display, &window);
    xdotool(&["mousemove", "250", "50"]);
    let drops = |window: &TestWindow| {
        let input = window.input.borrow();
        let drops = input.iter().filter_map(|input| match input {
            PlatformInput::FileDrop(FileDropEvent::Entered { paths, .. }) => {
                Some(format!("{:?}", paths.paths()))
            }
            PlatformInput::FileDrop(FileDropEvent::Submit { .. }) => Some("dropped".to_owned()),
            PlatformInput::FileDrop(FileDropEvent::Exited) => Some("left".to_owned()),
            _ => None,
        });
        drops.collect::<Vec<_>>()
    };
    let files = r#"["/tmp/a b.txt", "/tmp/folder"]"#;
    display.wait_until("the files are over the other window", || {
        drops(&other) == [files]
    });
    xdotool(&["mouseup", "1"]);
    display.wait_until("the drag is over", || ended(&window) == 1);
    assert_eq!(drops(&other), [files, "dropped"]);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_lost_release_ends_a_drag_of_files() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let paths = FileDragPaths::new([(PathBuf::from("/tmp/file"), false)]);
    let files = ExternalDragPayload::Files(paths);
    // Without a button, nothing would end the drag.
    assert!(!window.window.start_external_drag(&files));
    assert!(
        !window
            .window
            .start_external_drag(&ExternalDragPayload::Files(Default::default()))
    );

    drag_payload_out(
        &mut display,
        &window,
        &crate::linux::platform::pictured_files(),
    );
    assert!(display.client.0.0.borrow().drag_icon.is_some());
    let motion = |buttons| {
        Event::XinputMotion(xinput::MotionEvent {
            event: window.id,
            button_mask: vec![buttons],
            ..Default::default()
        })
    };
    assert!(display.client.handle_file_drag_out(&motion(1 << 1)));
    assert_eq!(ended(&window), 0);
    assert!(display.client.handle_file_drag_out(&motion(0)));
    assert!(display.client.0.0.borrow().drag_icon.is_none());
    assert_eq!(ended(&window), 1);
    assert!(!display.client.handle_file_drag_out(&motion(0)));
    xdotool(&["mouseup", "1"]);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_drag_picture_tracks_the_pointer_above_the_target() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let target = Target::open(200);
    let c = &target.connection;
    let root = c.setup().roots[0].root;
    c.set_input_focus(InputFocus::PARENT, window.id, x11rb::CURRENT_TIME)
        .unwrap();
    target.sync();
    for cancel in [false, true] {
        target.heard.borrow_mut().clear();
        window.input.borrow_mut().clear();
        drag_payload_out(
            &mut display,
            &window,
            &crate::linux::platform::pictured_files(),
        );
        xdotool(&["mousemove", "250", "50"]);
        display.wait_until("target under the drag picture", || {
            target.heard() == ["enter", "position"]
        });
        let children = c.query_tree(root).unwrap().reply().unwrap().children;
        let icon = *children.last().unwrap();
        let geometry = || c.get_geometry(icon).unwrap().reply().unwrap();
        let g = geometry();
        assert_eq!((g.x, g.y, g.width, g.height), (238, 41, 48, 30));
        let pixel = c
            .get_image(xproto::ImageFormat::Z_PIXMAP, icon, 0, 0, 1, 1, u32::MAX)
            .unwrap()
            .reply()
            .unwrap();
        assert_eq!(&pixel.data[..3], &[30, 80, 220]);
        assert_eq!(
            c.query_pointer(root).unwrap().reply().unwrap().child,
            target.window
        );
        xdotool(&["mousemove", "260", "60"]);
        display.wait_until("picture moves", || {
            geometry().x == 248 && geometry().y == 51
        });
        if cancel {
            xdotool(&["key", "Escape"]);
        } else {
            xdotool(&["mouseup", "1"]);
        }
        display.wait_until("drag ends", || {
            target.heard();
            ended(&window) == 1
        });
        assert!(
            !c.query_tree(root)
                .unwrap()
                .reply()
                .unwrap()
                .children
                .contains(&icon)
        );
        if cancel {
            xdotool(&["mouseup", "1"]);
        } else {
            assert_eq!(target.heard(), ["enter", "position", "drop"]);
        }
    }
}
