//! Tests with a small compositor that speaks the wire protocol, without a display server.
use super::WaylandConnection;
use crate::linux::{LinuxCommon, wayland::clipboard::TEXT_MIME_TYPES};
use gpui::{
    Bounds, ClipboardEntry, ClipboardItem, ClipboardKind, Empty, ExternalContentKinds,
    ExternalDragPayload, ExternalPaths, FileDragPaths, FileDropEvent, GraphicalEnvironment, Pixels,
    PlatformInput, PlatformWindow, Point, Size, TextDrag, WindowBounds, WindowHandle, WindowKind,
    WindowParams, point, popup::PopupOptions, px, size,
};
use std::{
    any::Any,
    cell::RefCell,
    io::{Read as _, Write as _},
    os::{fd::AsRawFd as _, unix::net::UnixStream},
    path::PathBuf,
    rc::Rc,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};
use url::Url;
use wayland_client::{
    Connection, Proxy as _,
    protocol::{
        wl_data_device,
        wl_data_device_manager::{self, DndAction},
        wl_data_offer, wl_data_source, wl_display, wl_pointer, wl_registry, wl_seat, wl_shm,
        wl_surface,
    },
};
use wayland_protocols::{
    wp::{
        fractional_scale::v1::client::{wp_fractional_scale_manager_v1, wp_fractional_scale_v1},
        linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1,
        primary_selection::zv1::client::{
            zwp_primary_selection_device_manager_v1, zwp_primary_selection_device_v1,
            zwp_primary_selection_source_v1,
        },
        viewporter::client::{wp_viewport, wp_viewporter},
    },
    xdg::shell::client::{xdg_popup, xdg_positioner, xdg_surface, xdg_toplevel, xdg_wm_base},
};

const DISPLAY: u32 = 1;

/// Its arguments are the words of the message, so a string takes several of them.
struct Request {
    object: u32,
    opcode: u16,
    arguments: Vec<u32>,
}

/// A client without an app, so a test decides when it handles its events. Its compositor announces
/// globals, answers round trips and writes every request down. The rest is up to the test.
struct Session {
    event_loop: calloop::EventLoop<'static, ()>,
    client: WaylandConnection,
    socket: UnixStream,
    globals: Vec<(&'static str, u32)>,
    requests: Arc<Mutex<Vec<Request>>>,
    _receivers: Box<dyn Any>,
    _only_session: MutexGuard<'static, ()>,
}

/// NVIDIA's Vulkan driver can crash when two threads open windows at the same time.
static ONLY_SESSION: Mutex<()> = Mutex::new(());

impl Session {
    /// Connects to a compositor that has these globals beside the ones that every window needs.
    fn connect(more_globals: &[(&'static str, u32)]) -> Self {
        Self::connect_to_version(6, more_globals)
    }

    /// Like `connect`, for a compositor with this version of `wl_compositor`.
    fn connect_to_version(version: u32, more_globals: &[(&'static str, u32)]) -> Self {
        let only_session = ONLY_SESSION.lock().unwrap_or_else(PoisonError::into_inner);
        let mut globals = vec![
            ("wl_compositor", version),
            ("wl_shm", 1),
            ("wl_seat", 7),
            ("wl_output", 4),
            ("xdg_wm_base", 6),
        ];
        globals.extend(more_globals);
        let (client, socket) = UnixStream::pair().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        std::thread::spawn({
            let (socket, globals) = (socket.try_clone().unwrap(), globals.clone());
            let requests = requests.clone();
            move || serve(socket, &globals, &requests)
        });

        let event_loop = calloop::EventLoop::try_new().unwrap();
        let (common, main, power) = LinuxCommon::new(event_loop.get_signal());
        let client = WaylandConnection::attach(
            event_loop.handle(),
            Rc::new(RefCell::new(common)),
            &GraphicalEnvironment::default(),
            Some(client),
            None,
        )
        .unwrap();
        Self {
            event_loop,
            client,
            socket,
            globals,
            requests,
            _receivers: Box::new((main, power)),
            _only_session: only_session,
        }
    }

    fn open_window(&self, id: u64, kind: WindowKind) -> Box<dyn PlatformWindow> {
        self.open_window_of_size(id, kind, size(px(800.), px(600.)))
    }

    fn open_window_of_size(
        &self,
        id: u64,
        kind: WindowKind,
        window_size: Size<Pixels>,
    ) -> Box<dyn PlatformWindow> {
        let bounds = Bounds::new(Point::default(), window_size);
        self.open_window_with_bounds(id, kind, WindowBounds::Windowed(bounds))
    }

    fn open_window_with_bounds(
        &self,
        id: u64,
        kind: WindowKind,
        window_bounds: WindowBounds,
    ) -> Box<dyn PlatformWindow> {
        let params = WindowParams {
            window_bounds,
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
        let handle = WindowHandle::<Empty>::new(id.into());
        self.client.open_window(handle.into(), params).unwrap()
    }

    /// The arguments of every such request until now.
    fn requests(&self, object: u32, opcode: u16) -> Vec<Vec<u32>> {
        let backend = self.client.0.borrow().wl_seat.backend().upgrade();
        Connection::from_backend(backend.unwrap())
            .roundtrip()
            .unwrap();
        let requests = self.requests.lock().unwrap();
        requests
            .iter()
            .filter(|request| (request.object, request.opcode) == (object, opcode))
            .map(|request| request.arguments.clone())
            .collect()
    }

    fn last_request(&self, object: u32, opcode: u16) -> Vec<u32> {
        self.requests(object, opcode).pop().unwrap()
    }

    /// The client's object for a global.
    fn bound(&self, interface: &str) -> u32 {
        let name = self.globals.iter().position(|global| global.0 == interface);
        let name = name.unwrap() as u32;
        let registry = self.requests(DISPLAY, wl_display::REQ_GET_REGISTRY_OPCODE)[0][0];
        let binds = self.requests(registry, wl_registry::REQ_BIND_OPCODE);
        let bind = binds.iter().find(|arguments| arguments[0] == name);
        *bind.unwrap().last().unwrap()
    }

    /// Sends an event and lets the client handle it.
    fn emit(&mut self, object: u32, opcode: u16, arguments: &[u32]) {
        send(&mut self.socket, object, opcode, arguments).unwrap();
        self.event_loop.dispatch(Duration::ZERO, &mut ()).unwrap();
    }

    /// Clicks the last window. Only then may the app copy something.
    fn click(&mut self) {
        let wm_base = self.bound("xdg_wm_base");
        let surface = self.last_request(wm_base, xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE)[1];
        let seat = self.bound("wl_seat");
        let capabilities = wl_seat::Capability::Pointer.bits();
        self.emit(seat, wl_seat::EVT_CAPABILITIES_OPCODE, &[capabilities]);
        let pointer = self.last_request(seat, wl_seat::REQ_GET_POINTER_OPCODE)[0];
        let enter = [1, surface, 0, 0];
        self.emit(pointer, wl_pointer::EVT_ENTER_OPCODE, &enter);
        let press = [2, 0, 0x110, wl_pointer::ButtonState::Pressed.into()];
        self.emit(pointer, wl_pointer::EVT_BUTTON_OPCODE, &press);
    }

    /// What another program gets when it asks a data source for this type.
    fn paste(&mut self, source: u32, mime_type: &str) -> String {
        let (mut reader, writer) = UnixStream::pair().unwrap();
        let send = wl_data_source::EVT_SEND_OPCODE;
        let request = message(source, send, &string_arguments(mime_type));
        send_with_file(&self.socket, &request, &writer);
        drop(writer);
        // The client writes when its event loop finds that the file is ready.
        for _ in 0..2 {
            self.event_loop.dispatch(Duration::ZERO, &mut ()).unwrap();
        }
        reader
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut contents = String::new();
        reader.read_to_string(&mut contents).unwrap();
        contents
    }
}

fn serve(
    mut socket: UnixStream,
    globals: &[(&str, u32)],
    requests: &Mutex<Vec<Request>>,
) -> std::io::Result<()> {
    let mut registries = Vec::new();
    loop {
        let mut header = [0; 8];
        socket.read_exact(&mut header)?;
        let [object, size_and_opcode] = [&header[..4], &header[4..]].map(word);
        let mut arguments = vec![0; (size_and_opcode >> 16) as usize - header.len()];
        socket.read_exact(&mut arguments)?;
        let arguments: Vec<u32> = arguments.chunks_exact(4).map(word).collect();
        let opcode = size_and_opcode as u16;
        match (object, opcode) {
            (DISPLAY, wl_display::REQ_SYNC_OPCODE) => send(&mut socket, arguments[0], 0, &[0])?,
            (DISPLAY, wl_display::REQ_GET_REGISTRY_OPCODE) => {
                registries.push(arguments[0]);
                for (name, (interface, version)) in globals.iter().enumerate() {
                    let mut global = vec![name as u32];
                    global.extend(string_arguments(interface));
                    global.push(*version);
                    send(&mut socket, arguments[0], 0, &global)?;
                }
            }
            (registry, wl_registry::REQ_BIND_OPCODE)
                if registries.contains(&registry)
                    && globals[arguments[0] as usize].0 == "wl_shm" =>
            {
                let shm = arguments[arguments.len() - 1];
                for format in [wl_shm::Format::Argb8888, wl_shm::Format::Xrgb8888] {
                    send(
                        &mut socket,
                        shm,
                        wl_shm::EVT_FORMAT_OPCODE,
                        &[format.into()],
                    )?;
                }
            }
            _ => {}
        }
        requests.lock().unwrap().push(Request {
            object,
            opcode,
            arguments,
        });
    }
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// A string is its length, with a zero byte at the end, and its bytes.
fn string(words: &[u32]) -> String {
    let bytes = words[1..].iter().flat_map(|word| word.to_ne_bytes());
    let bytes: Vec<u8> = bytes.take(words[0] as usize - 1).collect();
    String::from_utf8(bytes).unwrap()
}

/// The opposite of `string`.
fn string_arguments(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize((text.len() + 1).next_multiple_of(4), 0);
    let mut arguments = vec![text.len() as u32 + 1];
    arguments.extend(bytes.chunks_exact(4).map(word));
    arguments
}

fn message(object: u32, opcode: u16, arguments: &[u32]) -> Vec<u8> {
    let size = 8 + arguments.len() as u32 * 4;
    let mut message = vec![object, size << 16 | u32::from(opcode)];
    message.extend(arguments);
    message.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn send(
    socket: &mut UnixStream,
    object: u32,
    opcode: u16,
    arguments: &[u32],
) -> std::io::Result<()> {
    socket.write_all(&message(object, opcode, arguments))
}

/// The standard library can't send a file with a message yet.
fn send_with_file(socket: &UnixStream, message: &[u8], file: &UnixStream) {
    let file = file.as_raw_fd();
    let mut data = libc::iovec {
        iov_base: message.as_ptr().cast_mut().cast(),
        iov_len: message.len(),
    };
    // Room for one file, aligned like a `cmsghdr`.
    let mut control = [0_usize; 8];
    // SAFETY: The pointers in `header` stay valid until `sendmsg` returns, and it only reads
    // through them. `control` is larger than `CMSG_SPACE` of one file, so its first header exists.
    let sent = unsafe {
        let size = size_of_val(&file) as u32;
        let mut header: libc::msghdr = std::mem::zeroed();
        header.msg_iov = &mut data;
        header.msg_iovlen = 1;
        header.msg_control = control.as_mut_ptr().cast();
        header.msg_controllen = libc::CMSG_SPACE(size) as _;
        let files = libc::CMSG_FIRSTHDR(&header);
        (*files).cmsg_level = libc::SOL_SOCKET;
        (*files).cmsg_type = libc::SCM_RIGHTS;
        (*files).cmsg_len = libc::CMSG_LEN(size) as _;
        libc::CMSG_DATA(files).cast::<i32>().write_unaligned(file);
        libc::sendmsg(socket.as_raw_fd(), &header, 0)
    };
    assert_eq!(sent, message.len() as isize);
}

// A file manager may choose a move within a disk, which takes the file away from the app.
#[test]
fn dragged_files_are_offered_for_copying_only() {
    let session = Session::connect(&[("wl_data_device_manager", 3)]);
    let window = session.open_window(1, WindowKind::Normal);
    let paths = FileDragPaths::new([(PathBuf::from("/tmp/photo"), false)]);
    assert!(window.start_external_drag(&ExternalDragPayload::Files(paths)));

    let manager = session.bound("wl_data_device_manager");
    let new_source = wl_data_device_manager::REQ_CREATE_DATA_SOURCE_OPCODE;
    let source = session.last_request(manager, new_source)[0];
    let actions = session.requests(source, wl_data_source::REQ_SET_ACTIONS_OPCODE);
    assert_eq!(actions, [[DndAction::Copy.bits()]]);
}

#[test]
fn dragged_text_is_offered_in_its_formats_and_can_come_back() {
    let mut session = Session::connect(&[("wl_data_device_manager", 3)]);
    let window = session.open_window(1, WindowKind::Normal);
    let wm_base = session.bound("xdg_wm_base");
    let surface = session.last_request(wm_base, xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE)[1];
    let _other = session.open_window(2, WindowKind::Normal);
    let other = session.last_request(wm_base, xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE)[1];
    let nothing = ExternalDragPayload::Text(TextDrag::default());
    assert!(!window.start_external_drag(&nothing));
    let text = TextDrag::new("näive\ntext").with_format("text/html", *b"<b>text</b>");
    assert!(window.start_external_drag(&ExternalDragPayload::Text(text)));

    let manager = session.bound("wl_data_device_manager");
    let new_source = wl_data_device_manager::REQ_CREATE_DATA_SOURCE_OPCODE;
    let source = session.last_request(manager, new_source)[0];
    let offers = session.requests(source, wl_data_source::REQ_OFFER_OPCODE);
    let offers: Vec<String> = offers.iter().map(|words| string(words)).collect();
    assert_eq!(offers[0], "text/html");
    assert_eq!(offers[1..], TEXT_MIME_TYPES);
    assert_eq!(session.paste(source, "text/html"), "<b>text</b>");
    for plain in TEXT_MIME_TYPES {
        assert_eq!(session.paste(source, plain), "näive\ntext");
    }

    // Only the window that the text came from takes it back.
    let get_device = wl_data_device_manager::REQ_GET_DATA_DEVICE_OPCODE;
    let device = session.last_request(manager, get_device)[0];
    let offer = 0xff00_0000;
    for (offer, surface, accepted) in [(offer, other, 0), (offer + 1, surface, 1)] {
        session.emit(device, wl_data_device::EVT_DATA_OFFER_OPCODE, &[offer]);
        let mime_type = string_arguments("text/plain");
        session.emit(offer, wl_data_offer::EVT_OFFER_OPCODE, &mime_type);
        let enter = [offer, surface, 0, 0, offer];
        session.emit(device, wl_data_device::EVT_ENTER_OPCODE, &enter);
        let count = |opcode| session.requests(offer, opcode).len();
        assert_eq!(count(wl_data_offer::REQ_ACCEPT_OPCODE), accepted);
        assert_eq!(count(wl_data_offer::REQ_DESTROY_OPCODE), 1 - accepted);
        assert_eq!(count(wl_data_offer::REQ_RECEIVE_OPCODE), 0);
    }
}

#[test]
fn a_window_behind_a_dialog_takes_no_files() {
    let mut session = Session::connect(&[("wl_data_device_manager", 3)]);
    let _window = session.open_window(1, WindowKind::Normal);
    let wm_base = session.bound("xdg_wm_base");
    let surface = session.last_request(wm_base, xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE)[1];
    let _dialog = session.open_window(2, WindowKind::Normal);
    let manager = session.bound("wl_data_device_manager");
    let get_device = wl_data_device_manager::REQ_GET_DATA_DEVICE_OPCODE;
    let device = session.last_request(manager, get_device)[0];

    // Drags files over the window. Returns how often the client accepted and refused them.
    let drag = |session: &mut Session, offer: u32| {
        session.emit(device, wl_data_device::EVT_DATA_OFFER_OPCODE, &[offer]);
        let mime_type = string_arguments("text/uri-list");
        session.emit(offer, wl_data_offer::EVT_OFFER_OPCODE, &mime_type);
        let enter = [offer, surface, 0, 0, offer];
        session.emit(device, wl_data_device::EVT_ENTER_OPCODE, &enter);
        let count = |opcode| session.requests(offer, opcode).len();
        (
            count(wl_data_offer::REQ_ACCEPT_OPCODE),
            count(wl_data_offer::REQ_DESTROY_OPCODE),
        )
    };
    // The first number that a compositor can give to an object.
    let offer = 0xff00_0000;
    assert_eq!(drag(&mut session, offer), (1, 0));
    session.emit(device, wl_data_device::EVT_LEAVE_OPCODE, &[]);

    {
        let state = session.client.0.borrow();
        let window = |of_window: bool| {
            let mut windows = state.windows.iter();
            let found = windows.find(|(id, _)| (id.protocol_id() == surface) == of_window);
            found.unwrap()
        };
        window(true).1.add_child(window(false).0.clone(), true);
    }
    assert_eq!(drag(&mut session, offer + 1), (0, 1));
}

#[test]
fn content_is_only_read_after_a_drop_on_a_window_that_accepts_it() {
    let mut session = Session::connect(&[("wl_data_device_manager", 3)]);
    let window = session.open_window(1, WindowKind::Normal);
    let heard = Rc::new(RefCell::new(Vec::new()));
    window.on_input(Box::new({
        let heard = heard.clone();
        move |input| {
            heard.borrow_mut().push(input);
            Default::default()
        }
    }));
    let wm_base = session.bound("xdg_wm_base");
    let surface = session.last_request(wm_base, xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE)[1];
    let manager = session.bound("wl_data_device_manager");
    let get_device = wl_data_device_manager::REQ_GET_DATA_DEVICE_OPCODE;
    let device = session.last_request(manager, get_device)[0];
    let mut next_offer = 0xff00_0000;
    // Drags an image with its address over the window and drops it. Returns the type that the
    // window accepted, and what it asked for before and after the drop.
    let mut drag = |session: &mut Session| {
        let offer = next_offer;
        next_offer += 1;
        session.emit(device, wl_data_device::EVT_DATA_OFFER_OPCODE, &[offer]);
        for mime_type in ["text/html", "text/plain", "image/webp", "image/png"] {
            let mime_type = string_arguments(mime_type);
            session.emit(offer, wl_data_offer::EVT_OFFER_OPCODE, &mime_type);
        }
        let enter = [offer, surface, 0, 0, offer];
        session.emit(device, wl_data_device::EVT_ENTER_OPCODE, &enter);
        session.emit(device, wl_data_device::EVT_MOTION_OPCODE, &[0, 256, 256]);
        let requests = |session: &Session, opcode, skip: usize| {
            let requests = session.requests(offer, opcode);
            let types = requests.iter().map(|words| string(&words[skip..]));
            types.collect::<Vec<_>>()
        };
        let accepted = requests(session, wl_data_offer::REQ_ACCEPT_OPCODE, 1);
        let before = requests(session, wl_data_offer::REQ_RECEIVE_OPCODE, 0);
        session.emit(device, wl_data_device::EVT_DROP_OPCODE, &[]);
        let after = requests(session, wl_data_offer::REQ_RECEIVE_OPCODE, 0);
        (accepted, before, after)
    };
    let nothing = Vec::<String>::new;
    assert_eq!(drag(&mut session), (nothing(), nothing(), nothing()));
    assert!(heard.borrow().is_empty());

    let mut kinds = ExternalContentKinds {
        image: true,
        text: true,
    };
    for types in [&["image/png", "text/plain"][..], &["image/png"]] {
        window.accept_external_content(kinds);
        let types: Vec<_> = types.iter().map(|name| name.to_string()).collect();
        let (accepted, before, after) = drag(&mut session);
        assert_eq!((accepted, before), (vec!["image/png".into()], nothing()));
        assert_eq!(after, types);
        let heard = heard.take();
        let [
            PlatformInput::FileDrop(FileDropEvent::ContentEntered { kinds: entered, .. }),
            PlatformInput::FileDrop(FileDropEvent::Pending { .. }),
        ] = heard[..]
        else {
            panic!("unexpected input: {heard:?}");
        };
        assert_eq!(entered, kinds);
        kinds.text = false;
    }
}

#[test]
fn a_file_without_a_path_is_only_read_after_the_drop() {
    let mut session = Session::connect(&[("wl_data_device_manager", 3)]);
    // It takes files, but no other content.
    let window = session.open_window(1, WindowKind::Normal);
    let heard = Rc::new(RefCell::new(Vec::new()));
    window.on_input(Box::new({
        let heard = heard.clone();
        move |input| {
            heard.borrow_mut().push(input);
            Default::default()
        }
    }));
    let wm_base = session.bound("xdg_wm_base");
    let surface = session.last_request(wm_base, xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE)[1];
    let manager = session.bound("wl_data_device_manager");
    let get_device = wl_data_device_manager::REQ_GET_DATA_DEVICE_OPCODE;
    let device = session.last_request(manager, get_device)[0];
    let offer = 0xff00_0000;
    let file = r#"application/octet-stream;name="a cat.pdf""#;

    session.emit(device, wl_data_device::EVT_DATA_OFFER_OPCODE, &[offer]);
    for mime_type in ["text/html", file, "text/plain"] {
        let mime_type = string_arguments(mime_type);
        session.emit(offer, wl_data_offer::EVT_OFFER_OPCODE, &mime_type);
    }
    let enter = [offer, surface, 0, 0, offer];
    session.emit(device, wl_data_device::EVT_ENTER_OPCODE, &enter);
    let accepted = session.last_request(offer, wl_data_offer::REQ_ACCEPT_OPCODE);
    assert_eq!(string(&accepted[1..]), file);
    let receive = wl_data_offer::REQ_RECEIVE_OPCODE;
    assert!(session.requests(offer, receive).is_empty());
    let heard = heard.take();
    let [PlatformInput::FileDrop(FileDropEvent::PromiseEntered { paths, .. })] = &heard[..] else {
        panic!("unexpected input: {heard:?}");
    };
    let [path] = paths.paths() else {
        panic!("unexpected paths: {paths:?}");
    };
    assert!(path.ends_with("a cat.pdf") && !path.parent().unwrap().exists());

    session.emit(device, wl_data_device::EVT_DROP_OPCODE, &[]);
    let read = session.requests(offer, receive);
    let read: Vec<_> = read.iter().map(|words| string(words)).collect();
    assert_eq!(read, [file]);
}

#[test]
fn copied_files_can_be_pasted_in_file_managers() {
    let mut session = Session::connect(&[("wl_data_device_manager", 3)]);
    let _window = session.open_window(1, WindowKind::Normal);
    session.click();

    // Copies files and returns the data source and the types that it offers.
    let copy = |session: &Session, item: &ClipboardItem| {
        session.client.write_to_clipboard(item.clone());
        let manager = session.bound("wl_data_device_manager");
        let new_source = wl_data_device_manager::REQ_CREATE_DATA_SOURCE_OPCODE;
        let source = session.last_request(manager, new_source)[0];
        let offers = session.requests(source, wl_data_source::REQ_OFFER_OPCODE);
        let offers: Vec<String> = offers.iter().map(|words| string(words)).collect();
        (source, offers)
    };
    let files = |paths: [&str; 2]| {
        let paths = paths.iter().map(PathBuf::from).collect();
        ClipboardItem::from(ClipboardEntry::ExternalPaths(ExternalPaths(paths)))
    };
    let item = files(["/tmp/資料 100%.txt", "Cargo.toml"]);
    let (source, offers) = copy(&session, &item);
    let file_types = ["text/uri-list", "x-special/gnome-copied-files"];
    assert_eq!(offers[..2], file_types);
    assert_eq!(offers[2..5], TEXT_MIME_TYPES);

    // Other programs have another current directory.
    let directory = std::env::current_dir().unwrap();
    let first = "file:///tmp/%E8%B3%87%E6%96%99%20100%25.txt";
    let second = Url::from_file_path(directory.join("Cargo.toml")).unwrap();
    let uri_list = format!("{first}\r\n{second}\r\n");
    assert_eq!(session.paste(source, file_types[0]), uri_list);
    let copied_files = format!("copy\n{first}\n{second}");
    assert_eq!(session.paste(source, file_types[1]), copied_files);
    let text = item.text().unwrap();
    for mime_type in TEXT_MIME_TYPES {
        assert_eq!(session.paste(source, mime_type), text);
    }

    // A path that isn't one of a file is only text.
    let (_, offers) = copy(&session, &files(["/tmp/one.txt", ""]));
    assert_eq!(offers[..3], TEXT_MIME_TYPES);
}

// An item can be long, and nobody can ask for it once another program has copied something.
#[test]
fn an_item_is_freed_when_another_program_replaces_it() {
    let mut session = Session::connect(&[
        ("wl_data_device_manager", 3),
        ("zwp_primary_selection_device_manager_v1", 1),
    ]);
    let _window = session.open_window(1, WindowKind::Normal);
    session.click();

    for (kind, manager, [new_source, get_device], cancelled, selection) in [
        (
            ClipboardKind::Standard,
            "wl_data_device_manager",
            [
                wl_data_device_manager::REQ_CREATE_DATA_SOURCE_OPCODE,
                wl_data_device_manager::REQ_GET_DATA_DEVICE_OPCODE,
            ],
            wl_data_source::EVT_CANCELLED_OPCODE,
            wl_data_device::EVT_SELECTION_OPCODE,
        ),
        (
            ClipboardKind::Primary,
            "zwp_primary_selection_device_manager_v1",
            [
                zwp_primary_selection_device_manager_v1::REQ_CREATE_SOURCE_OPCODE,
                zwp_primary_selection_device_manager_v1::REQ_GET_DEVICE_OPCODE,
            ],
            zwp_primary_selection_source_v1::EVT_CANCELLED_OPCODE,
            zwp_primary_selection_device_v1::EVT_SELECTION_OPCODE,
        ),
    ] {
        let manager = session.bound(manager);
        let device = session.last_request(manager, get_device)[0];
        // Copies the text and returns its source.
        let copy = |session: &Session, text: &str| {
            let item = ClipboardItem::new_string(text.into());
            session.client.write_clipboard(kind, item);
            session.last_request(manager, new_source)[0]
        };
        let kept = |session: &Session| {
            let state = session.client.0.borrow();
            state.clipboard.own_item(kind).and_then(ClipboardItem::text)
        };

        // The app replaces its own item, and then its window loses the focus.
        let first = copy(&session, "first");
        let second = copy(&session, "second");
        session.emit(first, cancelled, &[]);
        session.emit(device, selection, &[0]);
        assert_eq!(kept(&session).as_deref(), Some("second"));
        session.emit(second, cancelled, &[]);
        assert_eq!(kept(&session), None);

        // The app can still paste an item that the compositor refused.
        let refused = copy(&session, "refused");
        session.emit(refused, cancelled, &[]);
        assert_eq!(kept(&session).as_deref(), Some("refused"));
        session.emit(device, selection, &[0]);
        assert_eq!(kept(&session), None);
    }
}

#[test]
fn the_gpu_of_the_compositor_is_asked_for_on_the_connection_of_the_app() {
    let session = Session::connect(&[("zwp_linux_dmabuf_v1", 4)]);
    let dmabuf = session.bound("zwp_linux_dmabuf_v1");
    let get_feedback = zwp_linux_dmabuf_v1::REQ_GET_DEFAULT_FEEDBACK_OPCODE;
    assert_eq!(session.requests(dmabuf, get_feedback).len(), 1);
}

// The compositor answers the first commit with the size of the window.
#[test]
fn a_window_asks_to_be_maximized_or_fullscreen_before_its_first_commit() {
    let bounds = Bounds::new(Point::default(), size(px(800.), px(600.)));
    for (window_bounds, set_state) in [
        (
            WindowBounds::Maximized(bounds),
            xdg_toplevel::REQ_SET_MAXIMIZED_OPCODE,
        ),
        (
            WindowBounds::Fullscreen(bounds),
            xdg_toplevel::REQ_SET_FULLSCREEN_OPCODE,
        ),
    ] {
        let session = Session::connect(&[]);
        let _window = session.open_window_with_bounds(1, WindowKind::Normal, window_bounds);

        let wm_base = session.bound("xdg_wm_base");
        let get_xdg_surface = xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE;
        let [xdg_surface, surface] = session.last_request(wm_base, get_xdg_surface)[..] else {
            panic!("an xdg_surface and its wl_surface");
        };
        let get_toplevel = xdg_surface::REQ_GET_TOPLEVEL_OPCODE;
        let toplevel = session.last_request(xdg_surface, get_toplevel)[0];
        let requests = session.requests.lock().unwrap();
        let first = |object, opcode| {
            let is_wanted =
                |request: &Request| (request.object, request.opcode) == (object, opcode);
            requests.iter().position(is_wanted)
        };
        let commit = first(surface, wl_surface::REQ_COMMIT_OPCODE).expect("a commit");
        let state = first(toplevel, set_state);
        assert!(
            state.is_some_and(|state| state < commit),
            "{window_bounds:?}"
        );
    }
}

// A popup is drawn once before its first configure. That draw may resize it or give it a shadow.
#[test]
fn a_popup_opens_at_the_size_that_its_first_draw_asks_for() {
    // The popup asks for 800 by 600 when it is created.
    for (screen, inset, resize, expected, expected_repositions) in [
        (1000, 0., None, (800., 600.), 0),
        (1000, 0., Some((300., 250.)), (300., 250.), 1),
        (1000, 10., None, (800., 600.), 1),
        (1000, 10., Some((300., 250.)), (300., 250.), 1),
        // The compositor has the last word.
        (200, 0., Some((300., 250.)), (200., 200.), 1),
    ] {
        let mut session = Session::connect(&[]);
        let _parent = session.open_window(1, WindowKind::Normal);
        // Surfaces have whole sizes, so the fraction isn't a change either.
        let mut popup = session.open_window_of_size(
            2,
            WindowKind::AnchoredPopup(PopupOptions {
                parent: WindowHandle::<Empty>::new(1.into()).into(),
                anchor_rect: Bounds::new(point(px(200.), px(140.)), size(px(1.), px(1.))),
                anchor: Default::default(),
                gravity: Default::default(),
                constraint_adjustment: Default::default(),
                offset: Default::default(),
                grab: false,
            }),
            size(px(800.4), px(600.)),
        );
        popup.set_client_inset(px(inset));
        if let Some((width, height)) = resize {
            popup.resize(size(px(width), px(height)));
        }

        let wm_base = session.bound("xdg_wm_base");
        let surface = session.last_request(wm_base, xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE)[0];
        let xdg_popup = session.last_request(surface, xdg_surface::REQ_GET_POPUP_OPCODE)[0];
        let repositions = |session: &Session| {
            let reposition = xdg_popup::REQ_REPOSITION_OPCODE;
            session.requests(xdg_popup, reposition)
        };
        // Like a compositor, answers with the size of the last positioner.
        let grant = |session: &mut Session, serial| {
            let create = xdg_wm_base::REQ_CREATE_POSITIONER_OPCODE;
            let positioner = session.last_request(wm_base, create)[0];
            let size = session.last_request(positioner, xdg_positioner::REQ_SET_SIZE_OPCODE);
            if let Some(reposition) = repositions(session).pop() {
                let token = reposition[1];
                session.emit(xdg_popup, xdg_popup::EVT_REPOSITIONED_OPCODE, &[token]);
            }
            let size = [0, 0, size[0].min(screen), size[1].min(screen)];
            session.emit(xdg_popup, xdg_popup::EVT_CONFIGURE_OPCODE, &size);
            session.emit(surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[serial]);
        };
        let shown =
            |session: &Session| session.requests(surface, xdg_surface::REQ_ACK_CONFIGURE_OPCODE);

        grant(&mut session, 1);
        if expected_repositions > 0 {
            // The old size again doesn't answer the request.
            session.emit(
                xdg_popup,
                xdg_popup::EVT_CONFIGURE_OPCODE,
                &[0, 0, 800, 600],
            );
            session.emit(surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[2]);
            assert!(shown(&session).is_empty(), "{inset} {resize:?}");
        }
        for serial in 3..6 {
            grant(&mut session, serial);
        }

        assert!(!shown(&session).is_empty(), "{inset} {resize:?}");
        let expected = size(px(expected.0), px(expected.1));
        assert_eq!(popup.content_size(), expected, "{inset} {resize:?}");
        let count = repositions(&session).len();
        assert_eq!(count, expected_repositions, "{inset} {resize:?}");
    }
}

// Before version 6 of `wl_compositor`, a window learns its scale from the output that it enters
// with the first frame.
#[test]
fn a_window_opens_with_the_scale_that_all_outputs_have() {
    use wayland_client::protocol::{wl_compositor, wl_output, wl_surface};

    let mut session = Session::connect_to_version(5, &[]);
    let output = session.bound("wl_output");
    let name = string_arguments("");
    let geometry = [&[0, 0, 600, 340, 0][..], &name, &name, &[0]].concat();
    session.emit(output, wl_output::EVT_GEOMETRY_OPCODE, &geometry);
    let mode = [wl_output::Mode::Current.bits(), 3840, 2160, 60_000];
    session.emit(output, wl_output::EVT_MODE_OPCODE, &mode);
    session.emit(output, wl_output::EVT_SCALE_OPCODE, &[2]);
    session.emit(output, wl_output::EVT_DONE_OPCODE, &[]);

    let window = session.open_window(1, WindowKind::Normal);
    assert_eq!(window.scale_factor(), 2.);
    let compositor = session.bound("wl_compositor");
    let create_surface = wl_compositor::REQ_CREATE_SURFACE_OPCODE;
    let surface = session.last_request(compositor, create_surface)[0];
    let set_buffer_scale = wl_surface::REQ_SET_BUFFER_SCALE_OPCODE;
    assert_eq!(session.last_request(surface, set_buffer_scale), [2]);
}

// The scale can arrive before the size that the popup's first draw asks for.
#[test]
fn a_popup_without_a_size_has_a_valid_viewport() {
    let mut session =
        Session::connect(&[("wp_viewporter", 1), ("wp_fractional_scale_manager_v1", 1)]);
    let _parent = session.open_window(1, WindowKind::Normal);
    let _popup = session.open_window_of_size(
        2,
        WindowKind::AnchoredPopup(PopupOptions {
            parent: WindowHandle::<Empty>::new(1.into()).into(),
            anchor_rect: Bounds::new(point(px(200.), px(140.)), size(px(1.), px(1.))),
            anchor: Default::default(),
            gravity: Default::default(),
            constraint_adjustment: Default::default(),
            offset: Default::default(),
            grab: false,
        }),
        Size::default(),
    );
    let manager = session.bound("wp_fractional_scale_manager_v1");
    let get_scale = wp_fractional_scale_manager_v1::REQ_GET_FRACTIONAL_SCALE_OPCODE;
    let scale = session.last_request(manager, get_scale)[0];
    let viewporter = session.bound("wp_viewporter");
    let viewport = session.last_request(viewporter, wp_viewporter::REQ_GET_VIEWPORT_OPCODE)[0];

    let preferred_scale = wp_fractional_scale_v1::EVT_PREFERRED_SCALE_OPCODE;
    session.emit(scale, preferred_scale, &[180]);

    let set_destination = wp_viewport::REQ_SET_DESTINATION_OPCODE;
    assert_eq!(session.last_request(viewport, set_destination), [1, 1]);
}

#[test]
fn drag_picture_follows_the_surface_scale_and_ends_with_the_drag() {
    use wayland_client::protocol::wl_buffer;
    for (version, end) in [
        (4, wl_data_source::EVT_CANCELLED_OPCODE),
        (6, wl_data_source::EVT_DND_FINISHED_OPCODE),
    ] {
        let mut session = Session::connect_to_version(
            version,
            &[
                ("wl_data_device_manager", 3),
                ("wp_viewporter", 1),
                ("wp_fractional_scale_manager_v1", 1),
            ],
        );
        let window = session.open_window(1, WindowKind::Normal);
        let manager = session.bound("wp_fractional_scale_manager_v1");
        let scale = session.last_request(
            manager,
            wp_fractional_scale_manager_v1::REQ_GET_FRACTIONAL_SCALE_OPCODE,
        )[0];
        session.emit(
            scale,
            wp_fractional_scale_v1::EVT_PREFERRED_SCALE_OPCODE,
            &[180],
        );
        assert!(window.start_external_drag(&crate::linux::platform::pictured_files()));
        let manager = session.bound("wl_data_device_manager");
        let device =
            session.last_request(manager, wl_data_device_manager::REQ_GET_DATA_DEVICE_OPCODE)[0];
        let drag = session.last_request(device, wl_data_device::REQ_START_DRAG_OPCODE);
        let icon = drag[2];
        assert_ne!(icon, 0);
        let attach = session.last_request(icon, wl_surface::REQ_ATTACH_OPCODE);
        let offset = if version >= 5 {
            session.last_request(icon, wl_surface::REQ_OFFSET_OPCODE)
        } else {
            attach[1..].to_vec()
        };
        assert_eq!(offset, [(-8i32) as u32, (-6i32) as u32]);
        let viewport = session.last_request(
            session.bound("wp_viewporter"),
            wp_viewporter::REQ_GET_VIEWPORT_OPCODE,
        );
        assert_eq!(viewport[1], icon);
        assert_eq!(
            session.last_request(viewport[0], wp_viewport::REQ_SET_DESTINATION_OPCODE),
            [32, 20]
        );
        assert_eq!(
            session.requests(icon, wl_surface::REQ_COMMIT_OPCODE).len(),
            1
        );
        session.emit(drag[0], end, &[]);
        assert_eq!(
            session.requests(icon, wl_surface::REQ_DESTROY_OPCODE).len(),
            1
        );
        assert_eq!(
            session
                .requests(attach[0], wl_buffer::REQ_DESTROY_OPCODE)
                .len(),
            1
        );
    }
}
