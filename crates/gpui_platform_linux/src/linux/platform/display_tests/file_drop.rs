//! Drop files on a window from a second X11 client that speaks XDND.
use super::{open_window, x11_window};
use async_process::Command;
use futures::{StreamExt, channel::mpsc};
use gpui::{
    AsyncApp, ClipboardItem, ExternalContent, ExternalContentKinds, ExternalPaths, Image,
    ImageFormat, MouseMoveEvent, Pixels, Point, Window, div, point, prelude::*, px,
};
use std::path::PathBuf;
use x11rb::{
    connection::Connection as _,
    protocol::{
        Event,
        xproto::{
            ChangeWindowAttributesAux, ClientMessageEvent, ConnectionExt as _, CreateWindowAux,
            EventMask, PropMode, Property, SELECTION_NOTIFY_EVENT, SelectionNotifyEvent,
            SelectionRequestEvent, WindowClass,
        },
    },
    rust_connection::RustConnection,
    wrapper::ConnectionExt as _,
};

struct ContentTarget(mpsc::UnboundedSender<Option<ClipboardItem>>);

impl Render for ContentTarget {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size(px(96.))
            .on_drop(cx.listener(|_, _: &ExternalPaths, _, _| panic!("there are no files")))
            .on_drop(cx.listener(|this, content: &ExternalContent, _, _| {
                let _ = this.0.unbounded_send(content.item().cloned());
            }))
    }
}

struct DropTarget {
    drops: mpsc::UnboundedSender<Vec<PathBuf>>,
    drag_moves: mpsc::UnboundedSender<Point<Pixels>>,
}

impl Render for DropTarget {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size(px(96.))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, _| {
                let _ = this.drops.unbounded_send(paths.paths().to_vec());
            }))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, _| {
                if event.dragging() {
                    let _ = this.drag_moves.unbounded_send(event.position);
                }
            }))
    }
}

pub(super) async fn check(cx: &mut AsyncApp) {
    let (drops, mut dropped) = mpsc::unbounded();
    let (drag_moves, mut dragged) = mpsc::unbounded();
    let handle = open_window(cx, point(px(40.), px(40.)), move |_| DropTarget {
        drops,
        drag_moves,
    })
    .await;
    let id = x11_window(handle, cx);
    // The pointer left the drop target after the source sent its last position.
    let outside = handle
        .update(cx, |_, window, _| {
            super::device_point(point(px(200.), px(200.)), window.scale_factor())
        })
        .unwrap();
    let status = Command::new("xdotool")
        .args(["mousemove", "--window", &id])
        .args([outside.x.to_string(), outside.y.to_string()])
        .status()
        .await
        .unwrap();
    assert!(status.success());

    let target = id.parse().unwrap();
    // The offered type decides the first answer, and the data decides all later ones.
    for (offer, data, answers) in [
        ("image/png", &b""[..], &[0, 0, 0][..]),
        ("text/plain", b"selected text", &[0, 0, 0, 0]),
        ("text/plain", b"file:///tmp/file", &[0, 1, 1, 1]),
        ("text/uri-list", b"https://example.invalid/", &[1, 0, 0, 0]),
        ("text/uri-list", b"file:///tmp/file", &[1, 1, 1, 1]),
    ] {
        let drag = async move { drag_offer(target, offer, data) };
        let accepted = cx.background_executor().spawn(drag).await;
        assert_eq!(accepted, answers, "{offer}");
        // Only a drag with files reaches the window.
        let has_files = answers.ends_with(&[1]);
        let moves = std::iter::from_fn(|| dragged.try_recv().ok()).count();
        assert_eq!(moves, if has_files { 2 } else { 0 }, "{offer}");
        assert_eq!(dropped.try_recv().is_ok(), has_files, "{offer}");
    }

    // A dialog keeps files away from the window behind it.
    let status = Command::new("xdotool")
        .args(["windowfocus", "--sync", &id])
        .status()
        .await
        .unwrap();
    assert!(status.success());
    let drag = async move { drag_over(target) };
    let source = cx.background_executor().spawn(drag).await;
    assert!(cx.update(|cx| cx.has_active_drag()));
    let options = gpui::WindowOptions {
        kind: gpui::WindowKind::Dialog,
        ..Default::default()
    };
    let dialog = cx
        .open_window(options, |_, cx| cx.new(|_| gpui::Empty))
        .await
        .unwrap();
    // The files that were over it when the dialog opened leave it.
    let (connection, source) = source;
    send(&connection, target, "XdndLeave", [source, 0, 0, 0, 0]);
    let drag = async move { drag_offer(target, "text/uri-list", b"file:///tmp/file") };
    let accepted = cx.background_executor().spawn(drag).await;
    assert_eq!(accepted, [0, 0, 0, 0]);
    assert!(!cx.update(|cx| cx.has_active_drag()));
    assert!(dropped.try_recv().is_err());
    dialog
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();

    // The URI list is longer than 4096 bytes.
    let paths: Vec<PathBuf> = (0..200)
        .map(|index| format!("/tmp/dropped/ё-file-{index:03}").into())
        .collect();
    let uri_list: String = paths
        .iter()
        .map(|path| format!("file://{}\r\n", path.display()))
        .collect();
    let task = cx.background_executor().spawn(async move {
        [
            Transfer::Direct,
            Transfer::Incremental,
            Transfer::Restart,
            Transfer::Stalled,
            Transfer::Late,
            Transfer::Empty,
            Transfer::Invalid,
        ]
        .map(|transfer| drag_and_drop(target, uri_list.as_bytes(), transfer))
    });
    assert_eq!(task.await, [true, true, true, false, true, false, false]);
    for _ in 0..4 {
        assert_eq!(dropped.next().await.as_ref(), Some(&paths));
    }
    assert!(matches!(dropped.try_recv(), Err(err) if err.is_empty()));
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

#[derive(Clone, Copy)]
enum Transfer {
    Direct,
    Incremental,
    Restart,
    Stalled,
    Late,
    Empty,
    Invalid,
}

fn connect_source() -> (RustConnection, u32) {
    let (connection, screen) = x11rb::connect(None).unwrap();
    let root = connection.setup().roots[screen].root;
    let source = connection.generate_id().unwrap();
    connection
        .create_window(
            x11rb::COPY_DEPTH_FROM_PARENT,
            source,
            root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_OUTPUT,
            x11rb::COPY_FROM_PARENT,
            &CreateWindowAux::new(),
        )
        .unwrap();
    let selection = atom(&connection, "XdndSelection");
    connection
        .set_selection_owner(source, selection, x11rb::CURRENT_TIME)
        .unwrap();
    (connection, source)
}

fn atom(connection: &RustConnection, name: &str) -> u32 {
    connection
        .intern_atom(false, name.as_bytes())
        .unwrap()
        .reply()
        .unwrap()
        .atom
}

/// A point inside the drop target, packed as `XdndPosition` sends it.
fn position_inside(connection: &RustConnection, target: u32) -> u32 {
    let root = connection
        .get_geometry(target)
        .unwrap()
        .reply()
        .unwrap()
        .root;
    let position = connection
        .translate_coordinates(target, root, 32, 32)
        .unwrap()
        .reply()
        .unwrap();
    (position.dst_x as u32) << 16 | position.dst_y as u32
}

fn send(connection: &RustConnection, target: u32, name: &str, data: [u32; 5]) {
    let message = ClientMessageEvent::new(32, target, atom(connection, name), data);
    connection
        .send_event(false, target, EventMask::NO_EVENT, message)
        .unwrap();
    connection.flush().unwrap();
}

fn write(connection: &RustConnection, request: SelectionRequestEvent, data: &[u8]) {
    change(connection, PropMode::REPLACE, request, data);
}

fn change(
    connection: &RustConnection,
    mode: PropMode,
    request: SelectionRequestEvent,
    data: &[u8],
) {
    connection
        .change_property8(
            mode,
            request.requestor,
            request.property,
            request.target,
            data,
        )
        .unwrap();
    connection.flush().unwrap();
}

fn notify(connection: &RustConnection, request: SelectionRequestEvent) {
    let notify = SelectionNotifyEvent {
        response_type: SELECTION_NOTIFY_EVENT,
        sequence: 0,
        time: request.time,
        requestor: request.requestor,
        selection: request.selection,
        target: request.target,
        property: request.property,
    };
    connection
        .send_event(false, request.requestor, EventMask::NO_EVENT, notify)
        .unwrap();
    connection.flush().unwrap();
}

/// Drops an image from a web page and text on a window that accepts them.
pub(super) async fn check_content(cx: &mut AsyncApp) {
    let (drops, mut dropped) = mpsc::unbounded();
    let handle = open_window(cx, point(px(40.), px(40.)), move |_| ContentTarget(drops)).await;
    let accepted = ExternalContentKinds {
        image: true,
        text: true,
    };
    handle
        .update(cx, |_, window, _| window.accept_external_content(accepted))
        .unwrap();
    let target = x11_window(handle, cx).parse().unwrap();

    let address: &[u8] = b"https://example.invalid/cat";
    let pixels = vec![7; 300_000];
    let too_much = vec![7; ExternalContent::MAX_BYTES + 1];
    let image = Image::from_bytes(ImageFormat::PNG, pixels.clone());
    let text = ClipboardItem::new_string("https://example.invalid/cat".into());
    let mut both = ClipboardItem::from(image.clone());
    both.entries.extend(text.clone().into_entries());
    let types = |types: &[(&'static str, Option<&[u8]>)]| {
        let types = types.iter();
        types
            .map(|(name, data)| (*name, data.map(<[u8]>::to_vec)))
            .collect::<Vec<_>>()
    };
    for (offered, before_drop, expected) in [
        (
            types(&[("image/png", Some(&pixels))]),
            0,
            Some(image.into()),
        ),
        (
            types(&[("UTF8_STRING", Some(address))]),
            0,
            Some(text.clone()),
        ),
        (
            types(&[
                ("text/uri-list", Some(address)),
                ("text/html", Some(b"<img>")),
                ("text/plain", Some(address)),
                ("image/png", Some(&pixels)),
            ]),
            1,
            Some(both),
        ),
        (
            types(&[("image/png", None), ("text/plain", Some(address))]),
            0,
            Some(text.clone()),
        ),
        (
            types(&[
                ("image/png", Some(&too_much)),
                ("text/plain", Some(address)),
            ]),
            0,
            Some(text),
        ),
        (types(&[("image/png", None)]), 0, None),
        (types(&[("text/html", Some(b"<img>"))]), 0, None),
    ] {
        let names: Vec<_> = offered.iter().map(|(name, _)| *name).collect();
        let drag = async move { drag_content(target, &offered) };
        let (read, accepted) = cx.background_executor().spawn(drag).await;
        assert_eq!(
            (read, accepted),
            (before_drop, expected.is_some()),
            "{names:?}"
        );
        let item = dropped.try_recv().ok();
        assert_eq!(item, expected.map(Some), "{names:?}");
        assert!(!cx.update(|cx| cx.has_active_drag()), "{names:?}");
    }
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

/// How a source delivers a file that it doesn't have on disk.
#[derive(Clone, Copy, Debug)]
enum Saving {
    /// It writes the files with these names next to the one that the window asks for.
    Writes(&'static [&'static str]),
    /// It can't write there and sends the bytes.
    Sends,
    /// It fails.
    Fails,
    /// It never answers, and another drag begins.
    Leaves,
}

/// Drops files that the source writes only after the drop, such as an attachment of a mail.
pub(super) async fn check_promised(cx: &mut AsyncApp) {
    let (drops, mut dropped) = mpsc::unbounded();
    let (drag_moves, _dragged) = mpsc::unbounded();
    let handle = open_window(cx, point(px(40.), px(40.)), move |_| DropTarget {
        drops,
        drag_moves,
    })
    .await;
    let target = x11_window(handle, cx).parse().unwrap();
    for (name, saving, expected) in [
        (
            "a report.pdf",
            Saving::Writes(&["a report.pdf"]),
            &["a report.pdf"][..],
        ),
        ("../../ё.pdf", Saving::Writes(&["ё.pdf"]), &["ё.pdf"]),
        // Engrampa offers this name and unpacks what was dragged after it has said so.
        (
            "xds.txt",
            Saving::Writes(&["b.txt", "a.txt"]),
            &["a.txt", "b.txt"],
        ),
        ("a report.pdf", Saving::Sends, &["a report.pdf"]),
        ("a report.pdf", Saving::Fails, &[]),
        ("a report.pdf", Saving::Leaves, &[]),
    ] {
        let drag = async move { drag_promised(target, name, saving) };
        let (accepted, folder) = cx.background_executor().spawn(drag).await;
        assert_eq!(accepted, !expected.is_empty(), "{name} {saving:?}");
        let paths = if accepted {
            dropped.next().await.unwrap()
        } else {
            Vec::new()
        };
        assert!(dropped.try_recv().is_err(), "{name} {saving:?}");
        let expected: Vec<_> = expected.iter().map(|name| folder.join(name)).collect();
        assert_eq!(paths, expected, "{name} {saving:?}");
        assert!(!cx.update(|cx| cx.has_active_drag()), "{name} {saving:?}");
        assert_eq!(folder.exists(), accepted, "{name} {saving:?}");
        for path in &paths {
            assert_eq!(std::fs::read(path).unwrap(), b"contents");
        }
        if accepted {
            std::fs::remove_dir_all(folder).unwrap();
        }
    }
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

/// Returns whether the window took the files, and the folder that it chose for them.
fn drag_promised(target: u32, name: &str, saving: Saving) -> (bool, PathBuf) {
    let (connection, source) = connect_source();
    let atom = |name: &str| atom(&connection, name);
    let send = |name: &str, data: [u32; 5]| send(&connection, target, name, data);
    let save = atom("XdndDirectSave0");
    connection
        .change_property8(
            PropMode::REPLACE,
            source,
            save,
            atom("text/plain"),
            name.as_bytes(),
        )
        .unwrap();
    let position = position_inside(&connection, target);
    let position = [source, 0, position, 0, atom("XdndActionCopy")];
    let contents = atom("application/octet-stream");
    send("XdndEnter", [source, 5 << 24, contents, save, 0]);
    send("XdndPosition", position);
    let (status, finished) = (atom("XdndStatus"), atom("XdndFinished"));
    let (mut answers, mut path) = (0, PathBuf::new());
    loop {
        match connection.wait_for_event().unwrap() {
            Event::SelectionRequest(request) if request.target == save => {
                let url = connection
                    .get_property(false, source, save, 0_u32, 0, 4096)
                    .unwrap()
                    .reply()
                    .unwrap();
                let url = url::Url::parse(str::from_utf8(&url.value).unwrap()).unwrap();
                path = url.to_file_path().unwrap();
                let offered = path.file_name().unwrap().to_string_lossy().into_owned();
                let answer = match saving {
                    Saving::Writes(names) if names.contains(&offered.as_str()) => {
                        std::fs::write(&path, "contents").unwrap();
                        b"S"
                    }
                    Saving::Writes(_) => b"S",
                    Saving::Sends => b"F",
                    Saving::Fails => b"E",
                    Saving::Leaves => {
                        std::fs::write(&path, "cont").unwrap();
                        send("XdndEnter", [source, 5 << 24, 0, 0, 0]);
                        continue;
                    }
                };
                write(&connection, request, answer);
                notify(&connection, request);
            }
            Event::SelectionRequest(request) => {
                assert!(matches!(saving, Saving::Sends) && request.target == contents);
                write(&connection, request, b"contents");
                notify(&connection, request);
            }
            Event::ClientMessage(message) if message.type_ == status => {
                assert_eq!(message.data.as_data32()[1] & 1, 1);
                assert_eq!(path, PathBuf::new(), "the window asked before the drop");
                answers += 1;
                match answers {
                    1 => send("XdndPosition", position),
                    2 => send("XdndDrop", [source, 0, 0, 0, 0]),
                    _ => {}
                }
            }
            Event::ClientMessage(message) if message.type_ == finished => {
                let accepted = message.data.as_data32()[1] == 1;
                if let Saving::Writes(names) = saving {
                    for name in names {
                        std::fs::write(path.with_file_name(name), "contents").unwrap();
                    }
                }
                return (accepted, path.parent().unwrap().to_owned());
            }
            _ => {}
        }
    }
}

/// Drops content whose source refuses the types without data. Returns how many types the window
/// asked for before the drop, and whether it took the content.
fn drag_content(target: u32, offered: &[(&str, Option<Vec<u8>>)]) -> (usize, bool) {
    let (connection, source) = connect_source();
    let atom = |name: &str| atom(&connection, name);
    let send = |name: &str, data: [u32; 5]| send(&connection, target, name, data);
    let atoms: Vec<_> = offered.iter().map(|(name, _)| atom(name)).collect();
    connection
        .change_property32(
            PropMode::REPLACE,
            source,
            atom("XdndTypeList"),
            atom("ATOM"),
            &atoms,
        )
        .unwrap();
    let (status, finished) = (atom("XdndStatus"), atom("XdndFinished"));
    let position = position_inside(&connection, target);
    let position = [source, 0, position, 0, atom("XdndActionCopy")];
    send("XdndEnter", [source, 5 << 24 | 1, 0, 0, 0]);
    send("XdndPosition", position);
    let (mut answers, mut read) = (0, 0);
    loop {
        match connection.wait_for_event().unwrap() {
            Event::SelectionRequest(mut request) => {
                let index = atoms.iter().position(|atom| *atom == request.target);
                if answers < 4 {
                    read += 1;
                }
                if let Some(data) = &offered[index.unwrap()].1 {
                    // The server refuses requests that are much larger.
                    let (first, rest) = data.split_at(data.len().min(1 << 20));
                    write(&connection, request, first);
                    for data in rest.chunks(1 << 20) {
                        change(&connection, PropMode::APPEND, request, data);
                    }
                } else {
                    request.property = x11rb::NONE;
                }
                notify(&connection, request);
            }
            Event::ClientMessage(message) if message.type_ == status => {
                answers += 1;
                match answers {
                    1..=3 => send("XdndPosition", position),
                    4 => send("XdndDrop", [source, 0, 0, 0, 0]),
                    _ => {}
                }
            }
            Event::ClientMessage(message) if message.type_ == finished => {
                return (read, message.data.as_data32()[1] == 1);
            }
            _ => {}
        }
    }
}

/// Drags `data` into the window, then moves and drops it as soon as the window answers.
/// Returns the accept bit of every `XdndStatus`, followed by that of `XdndFinished`.
pub(super) fn drag_offer(target: u32, offer: &str, data: &[u8]) -> Vec<u32> {
    let (connection, source) = connect_source();
    let atom = |name: &str| atom(&connection, name);
    let send = |name: &str, data: [u32; 5]| send(&connection, target, name, data);
    let (status, finished) = (atom("XdndStatus"), atom("XdndFinished"));
    let copy = atom("XdndActionCopy");
    let position = position_inside(&connection, target);

    send("XdndEnter", [source, 5 << 24, atom(offer), 0, 0]);
    send("XdndPosition", [source, 0, position, 0, copy]);
    let mut accepted = Vec::new();
    loop {
        match connection.wait_for_event().unwrap() {
            Event::SelectionRequest(request) => {
                write(&connection, request, data);
                notify(&connection, request);
            }
            Event::ClientMessage(message) if message.type_ == status => {
                if accepted.is_empty() {
                    // Holding Shift asks for a move, but the window only reads the files.
                    let action = atom("XdndActionMove");
                    send("XdndPosition", [source, 0, position, 0, action]);
                    send("XdndDrop", [source, 0, 0, 0, 0]);
                }
                let [_, accept, _, _, action] = message.data.as_data32();
                assert_eq!(action, if accept == 1 { copy } else { x11rb::NONE });
                accepted.push(accept);
            }
            Event::ClientMessage(message) if message.type_ == finished => {
                accepted.push(message.data.as_data32()[1]);
                return accepted;
            }
            _ => {}
        }
    }
}

/// Drags a file over the window, and returns when the window accepts it.
fn drag_over(target: u32) -> (RustConnection, u32) {
    let (connection, source) = connect_source();
    let uri_list = atom(&connection, "text/uri-list");
    let copy = atom(&connection, "XdndActionCopy");
    let status = atom(&connection, "XdndStatus");
    let position = position_inside(&connection, target);
    let enter = [source, 5 << 24, uri_list, 0, 0];
    send(&connection, target, "XdndEnter", enter);
    let position = [source, 0, position, 0, copy];
    send(&connection, target, "XdndPosition", position);
    let (mut has_data, mut moved_with_data) = (false, false);
    loop {
        match connection.wait_for_event().unwrap() {
            Event::SelectionRequest(request) => {
                write(&connection, request, b"file:///tmp/file");
                notify(&connection, request);
                has_data = true;
            }
            Event::ClientMessage(message) if message.type_ == status => {
                // The window has read the files once it answers a move that came after them. The
                // first answer after them can be to an earlier move.
                if moved_with_data {
                    return (connection, source);
                }
                send(&connection, target, "XdndPosition", position);
                moved_with_data = has_data;
            }
            _ => {}
        }
    }
}

fn drag_and_drop(target: u32, uri_list: &[u8], transfer: Transfer) -> bool {
    let (connection, source) = connect_source();
    let atom = |name: &str| atom(&connection, name);
    let send = |name: &str, data: [u32; 5]| send(&connection, target, name, data);
    let write = |request, data: &[u8]| write(&connection, request, data);
    let position = position_inside(&connection, target);
    let enter = || {
        send("XdndEnter", [source, 5 << 24, atom("text/uri-list"), 0, 0]);
        send(
            "XdndPosition",
            [source, 0, position, 0, atom("XdndActionCopy")],
        );
    };
    enter();

    let finished = atom("XdndFinished");
    let uri_list = match transfer {
        Transfer::Empty => &[][..],
        Transfer::Invalid => b"https://example.invalid/non-file\r\n",
        Transfer::Direct
        | Transfer::Incremental
        | Transfer::Restart
        | Transfer::Stalled
        | Transfer::Late => uri_list,
    };
    // Граница первого чанка проходит внутри символа UTF-8.
    let split = (b"file:///tmp/dropped/".len() + 1).min(uri_list.len());
    let mut chunks = std::iter::once(&uri_list[..split])
        .chain(uri_list[split..].chunks(1024))
        .filter(|chunk| !chunk.is_empty())
        .chain(std::iter::once(&[][..]));
    let mut request = None;
    let mut canceled: Option<SelectionRequestEvent> = None;
    let mut sent_canceled_chunk = false;
    let mut deleted_terminator = false;
    let mut last_delete_time = x11rb::CURRENT_TIME;
    loop {
        match connection.wait_for_event().unwrap() {
            Event::SelectionRequest(event) => {
                assert!(request.replace(event).is_none());
                if let Some(old) = canceled {
                    assert_ne!(
                        (old.requestor, old.property),
                        (event.requestor, event.property)
                    );
                    if matches!(transfer, Transfer::Restart) {
                        write(old, b"file:///tmp/late-chunk\r\n");
                    }
                }
                if matches!(transfer, Transfer::Direct)
                    || matches!(transfer, Transfer::Late) && canceled.is_some()
                {
                    write(event, uri_list);
                } else {
                    connection
                        .change_window_attributes(
                            event.requestor,
                            &ChangeWindowAttributesAux::new().event_mask(
                                EventMask::PROPERTY_CHANGE | EventMask::STRUCTURE_NOTIFY,
                            ),
                        )
                        .unwrap();
                    connection
                        .change_property32(
                            PropMode::REPLACE,
                            event.requestor,
                            event.property,
                            atom("INCR"),
                            &[uri_list.len().try_into().unwrap()],
                        )
                        .unwrap();
                }
                notify(&connection, event);
                if !matches!(transfer, Transfer::Restart | Transfer::Late)
                    || matches!(transfer, Transfer::Restart) && canceled.is_some()
                {
                    send("XdndDrop", [source, 0, 0, 0, 0]);
                }
            }
            Event::PropertyNotify(event) if event.state == Property::DELETE => {
                let Some(active) = request else { continue };
                if event.window != active.requestor || event.atom != active.property {
                    continue;
                }
                last_delete_time = event.time;
                if matches!(transfer, Transfer::Stalled | Transfer::Late) {
                    continue;
                }
                if matches!(transfer, Transfer::Restart) && canceled.is_none() {
                    if sent_canceled_chunk {
                        send("XdndLeave", [source, 0, 0, 0, 0]);
                        canceled = request.take();
                        enter();
                    } else {
                        write(active, b"file:///tmp/canceled-chunk\r\n");
                        sent_canceled_chunk = true;
                    }
                } else if let Some(chunk) = chunks.next() {
                    write(active, chunk);
                } else {
                    deleted_terminator = true;
                }
            }
            Event::DestroyNotify(event)
                if matches!(transfer, Transfer::Late)
                    && canceled.is_none()
                    && request.is_some_and(|request| request.requestor == event.window) =>
            {
                // После сценария Restart запросы используют дочернее окно. Его закрытие
                // подтверждает, что получатель уже прекратил ждать первый ответ.
                canceled = request.take();
                send("XdndDrop", [source, 0, last_delete_time, 0, 0]);
            }
            Event::ClientMessage(message) if message.type_ == finished => {
                if matches!(
                    transfer,
                    Transfer::Incremental | Transfer::Restart | Transfer::Empty | Transfer::Invalid
                ) {
                    assert!(
                        deleted_terminator,
                        "drop finished before all INCR data was received"
                    );
                }
                return message.data.as_data32()[1] != 0;
            }
            _ => {}
        }
    }
}
