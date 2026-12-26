//! Shapes of windows and popups, on the wire of a small compositor. No display server is needed.
use super::WaylandConnection;
use crate::linux::LinuxCommon;
use gpui::{
    Bounds, Empty, GraphicalEnvironment, PlatformWindow, Point, WindowBounds, WindowHandle,
    WindowKind, WindowParams, point, popup::PopupOptions, px, size,
};
use std::{
    any::Any,
    cell::RefCell,
    io::{Read as _, Write as _},
    os::unix::net::UnixStream,
    rc::Rc,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};
use wayland_client::{
    Connection, Proxy as _,
    protocol::{wl_display, wl_pointer, wl_registry, wl_seat, wl_shm},
};
use wayland_protocols::xdg::shell::client::{xdg_popup, xdg_positioner, xdg_surface, xdg_wm_base};

const DISPLAY: u32 = 1;

/// Its arguments are the words of the message.
struct Request {
    object: u32,
    opcode: u16,
    arguments: Vec<u32>,
}

/// A client whose compositor announces globals, answers round trips and writes requests down.
struct Client {
    event_loop: calloop::EventLoop<'static, ()>,
    connection: WaylandConnection,
    socket: UnixStream,
    globals: Vec<(&'static str, u32)>,
    requests: Arc<Mutex<Vec<Request>>>,
    /// Whether the windows that are opened later can be moved by the user.
    is_movable: bool,
    /// Whether they can be resized and minimized.
    is_resizable: bool,
    is_minimizable: bool,
    _receivers: Box<dyn Any>,
    _only_client: MutexGuard<'static, ()>,
}

/// GPU drivers can crash when two threads open windows at the same time.
static ONLY_CLIENT: Mutex<()> = Mutex::new(());

impl Client {
    /// Connects to a compositor that has these globals beside the ones that every window needs.
    fn connect(more_globals: &[(&'static str, u32)]) -> Self {
        let only_client = ONLY_CLIENT.lock().unwrap_or_else(PoisonError::into_inner);
        let mut globals = vec![
            ("wl_compositor", 6),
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
        let connection = WaylandConnection::attach(
            event_loop.handle(),
            Rc::new(RefCell::new(common)),
            &GraphicalEnvironment::default(),
            Some(client),
            None,
        )
        .unwrap();
        Self {
            event_loop,
            connection,
            socket,
            globals,
            requests,
            is_movable: true,
            is_resizable: true,
            is_minimizable: true,
            _receivers: Box::new((main, power)),
            _only_client: only_client,
        }
    }

    /// Makes the desktop's choice for a double click on a title bar.
    fn choose_double_click(&self, action: crate::linux::TitlebarDoubleClick) {
        let state = self.connection.0.borrow();
        state.common.borrow_mut().titlebar_double_click = action;
    }

    fn open(
        &self,
        id: u64,
        kind: WindowKind,
        (width, height): (f32, f32),
    ) -> anyhow::Result<Box<dyn PlatformWindow>> {
        let bounds = Bounds::new(Point::default(), size(px(width), px(height)));
        let params = WindowParams {
            window_bounds: WindowBounds::Windowed(bounds),
            titlebar: None,
            kind,
            is_movable: self.is_movable,
            app_owns_titlebar_drag: false,
            is_resizable: self.is_resizable,
            is_minimizable: self.is_minimizable,
            focus: true,
            show: true,
            icon: None,
            display_id: None,
            app_id: None,
            window_min_size: None,
        };
        let handle = WindowHandle::<Empty>::new(id.into());
        self.connection.open_window(handle.into(), params)
    }

    /// Skips the test where nothing can draw a window: GPUI needs a GPU or its software renderer.
    fn open_window(
        &self,
        id: u64,
        kind: WindowKind,
        size: (f32, f32),
    ) -> Option<Box<dyn PlatformWindow>> {
        self.open(id, kind, size)
            .inspect_err(|error| eprintln!("skipped, because no window opens here: {error:#}"))
            .ok()
    }

    /// The arguments of every such request until now.
    fn requests(&self, object: u32, opcode: u16) -> Vec<Vec<u32>> {
        let backend = self.connection.0.borrow().wl_seat.backend().upgrade();
        let connection = Connection::from_backend(backend.unwrap());
        connection.roundtrip().unwrap();
        let requests = self.requests.lock().unwrap();
        requests
            .iter()
            .filter(|request| (request.object, request.opcode) == (object, opcode))
            .map(|request| request.arguments.clone())
            .collect()
    }

    fn last_request(&self, object: u32, opcode: u16) -> Vec<u32> {
        self.requests(object, opcode).pop().expect("a request")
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

    fn last_xdg_surface(&self) -> u32 {
        let get_xdg_surface = xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE;
        self.last_request(self.bound("xdg_wm_base"), get_xdg_surface)[0]
    }

    /// The `wl_surface` of the window that was opened last.
    fn last_surface(&self) -> u32 {
        let get_xdg_surface = xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE;
        self.last_request(self.bound("xdg_wm_base"), get_xdg_surface)[1]
    }

    /// Presses the left mouse button over a surface.
    fn click(&mut self, surface: u32, serial: u32) {
        let seat = self.bound("wl_seat");
        let capabilities = [wl_seat::Capability::Pointer.bits()];
        self.emit(seat, wl_seat::EVT_CAPABILITIES_OPCODE, &capabilities);
        let pointer = self.last_request(seat, wl_seat::REQ_GET_POINTER_OPCODE)[0];
        self.emit(pointer, wl_pointer::EVT_ENTER_OPCODE, &[1, surface, 0, 0]);
        let press = [serial, 0, 0x110, wl_pointer::ButtonState::Pressed.into()];
        self.emit(pointer, wl_pointer::EVT_BUTTON_OPCODE, &press);
    }

    fn last_positioner(&self) -> u32 {
        let create_positioner = xdg_wm_base::REQ_CREATE_POSITIONER_OPCODE;
        self.last_request(self.bound("xdg_wm_base"), create_positioner)[0]
    }
}

fn serve(
    mut socket: UnixStream,
    globals: &[(&str, u32)],
    requests: &Mutex<Vec<Request>>,
) -> std::io::Result<()> {
    loop {
        let mut header = [0; 8];
        socket.read_exact(&mut header)?;
        let [object, size_and_opcode] = [&header[..4], &header[4..]].map(word);
        let mut arguments = vec![0; (size_and_opcode >> 16) as usize - header.len()];
        socket.read_exact(&mut arguments)?;
        let arguments: Vec<u32> = arguments.chunks_exact(4).map(word).collect();
        let opcode = size_and_opcode as u16;
        requests.lock().unwrap().push(Request {
            object,
            opcode,
            arguments: arguments.clone(),
        });
        match (object, opcode) {
            (DISPLAY, wl_display::REQ_SYNC_OPCODE) => send(&mut socket, arguments[0], 0, &[0])?,
            (DISPLAY, wl_display::REQ_GET_REGISTRY_OPCODE) => {
                for (name, (interface, version)) in (0..).zip(globals) {
                    let mut bytes = interface.as_bytes().to_vec();
                    bytes.resize((interface.len() + 1).next_multiple_of(4), 0);
                    let mut global = vec![name, interface.len() as u32 + 1];
                    global.extend(bytes.chunks_exact(4).map(word));
                    global.push(*version);
                    send(&mut socket, arguments[0], 0, &global)?;
                }
            }
            // The software renderer waits for the formats, which `wl_shm` sends when it is bound.
            (_, wl_registry::REQ_BIND_OPCODE)
                if arguments.len() > 4 && arguments[1..4] == [7, SHM[0], SHM[1]] =>
            {
                let shm = arguments[arguments.len() - 1];
                for format in [wl_shm::Format::Argb8888, wl_shm::Format::Xrgb8888] {
                    let format = [format.into()];
                    send(&mut socket, shm, wl_shm::EVT_FORMAT_OPCODE, &format)?;
                }
            }
            _ => {}
        }
    }
}

/// `wl_shm` in two words, as it is sent.
const SHM: [u32; 2] = [u32::from_ne_bytes(*b"wl_s"), u32::from_ne_bytes(*b"hm\0\0")];

fn word(bytes: &[u8]) -> u32 {
    u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn send(
    socket: &mut UnixStream,
    object: u32,
    opcode: u16,
    arguments: &[u32],
) -> std::io::Result<()> {
    let size = 8 + arguments.len() as u32 * 4;
    let mut message = vec![object, size << 16 | u32::from(opcode)];
    message.extend(arguments);
    let bytes: Vec<u8> = message.iter().flat_map(|word| word.to_ne_bytes()).collect();
    socket.write_all(&bytes)
}

fn popup() -> WindowKind {
    popup_in(1, false)
}

fn popup_in(parent: u64, grab: bool) -> WindowKind {
    WindowKind::AnchoredPopup(PopupOptions {
        parent: WindowHandle::<Empty>::new(parent.into()).into(),
        anchor_rect: Bounds::new(point(px(200.), px(140.)), size(px(1.), px(1.))),
        anchor: Default::default(),
        gravity: Default::default(),
        constraint_adjustment: Default::default(),
        offset: Default::default(),
        grab,
    })
}

const SIZE: (f32, f32) = (800., 600.);

#[test]
fn a_blurred_window_leaves_its_shadow_clear_on_kde() {
    use gpui::WindowBackgroundAppearance;
    use wayland_client::protocol::wl_region;
    use wayland_protocols_plasma::blur::client::{org_kde_kwin_blur, org_kde_kwin_blur_manager};

    let client = Client::connect(&[("org_kde_kwin_blur_manager", 1)]);
    let Some(window) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    window.set_client_inset(px(10.));
    window.set_background_appearance(WindowBackgroundAppearance::Blurred);

    let manager = client.bound("org_kde_kwin_blur_manager");
    let blur = client.last_request(manager, org_kde_kwin_blur_manager::REQ_CREATE_OPCODE)[0];
    // Without a region KWin blurs the whole surface, with the shadow around the window.
    let regions = client.requests(blur, org_kde_kwin_blur::REQ_SET_REGION_OPCODE);
    let region = regions.last().expect("a region")[0];
    assert_eq!(
        client.requests(region, wl_region::REQ_ADD_OPCODE),
        [[10, 10, 780, 580]]
    );
    let commits = client.requests(blur, org_kde_kwin_blur::REQ_COMMIT_OPCODE);
    assert_eq!(commits.len(), regions.len());
}

#[test]
fn popups_fill_the_buffer_of_a_fractional_scale() {
    use wayland_protocols::wp::fractional_scale::v1::client::{
        wp_fractional_scale_manager_v1, wp_fractional_scale_v1,
    };

    // The compositor rounds halves up: at 130 %, 325 pixels are 422.5 and take 423.
    let globals = [("wp_viewporter", 1), ("wp_fractional_scale_manager_v1", 1)];
    let mut client = Client::connect(&globals);
    let Some(_parent) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    let manager = client.bound("wp_fractional_scale_manager_v1");
    let get_scale = wp_fractional_scale_manager_v1::REQ_GET_FRACTIONAL_SCALE_OPCODE;
    for (numerator, length, expected) in [(156, 325., 423), (156, 45., 59), (186, 330., 512)] {
        let popup = client.open_window(2, popup(), (300., length)).unwrap();
        let scale = client.last_request(manager, get_scale)[0];
        let preferred_scale = wp_fractional_scale_v1::EVT_PREFERRED_SCALE_OPCODE;
        client.emit(scale, preferred_scale, &[numerator]);
        let buffer = popup.content_size().to_device_pixels(popup.scale_factor());
        assert_eq!(buffer.height.0, expected, "{length} at {numerator}/120");
    }
}

#[test]
fn a_popup_with_a_fractional_shadow_keeps_a_whole_size() {
    let mut client = Client::connect(&[]);
    let Some(_parent) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    let popup = client.open_window(2, popup(), (300., 200.)).unwrap();
    popup.set_client_inset(px(10.25));

    let surface = client.last_xdg_surface();
    let xdg_popup = client.last_request(surface, xdg_surface::REQ_GET_POPUP_OPCODE)[0];
    for serial in 1..4 {
        // Like a compositor, answers with the size of the last positioner.
        let positioner = client.last_positioner();
        let size = client.last_request(positioner, xdg_positioner::REQ_SET_SIZE_OPCODE);
        let repositions = client.requests(xdg_popup, xdg_popup::REQ_REPOSITION_OPCODE);
        if let Some(reposition) = repositions.last() {
            let token = [reposition[1]];
            client.emit(xdg_popup, xdg_popup::EVT_REPOSITIONED_OPCODE, &token);
        }
        let configure = [0, 0, size[0], size[1]];
        client.emit(xdg_popup, xdg_popup::EVT_CONFIGURE_OPCODE, &configure);
        client.emit(surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[serial]);
    }
    // A fraction would be stretched over the whole size that the compositor gets.
    let shown = popup.content_size();
    assert_eq!(shown, shown.map(|length| length.round()));
}

#[test]
fn a_popup_of_a_panel_with_a_shadow_stays_at_its_anchor() {
    use gpui::layer_shell::{Anchor, LayerShellOptions};
    use wayland_protocols_wlr::layer_shell::v1::client::{
        zwlr_layer_shell_v1, zwlr_layer_surface_v1,
    };

    let client = Client::connect(&[("zwlr_layer_shell_v1", 5)]);
    let options = LayerShellOptions {
        anchor: Anchor::TOP,
        ..Default::default()
    };
    let Some(panel) = client.open_window(1, WindowKind::LayerShell(options), SIZE) else {
        return;
    };
    panel.set_client_inset(px(10.));
    let _popup = client.open_window(2, popup(), (300., 200.)).unwrap();

    let layer_shell = client.bound("zwlr_layer_shell_v1");
    let get_surface = zwlr_layer_shell_v1::REQ_GET_LAYER_SURFACE_OPCODE;
    let layer_surface = client.last_request(layer_shell, get_surface)[0];
    let get_popup = zwlr_layer_surface_v1::REQ_GET_POPUP_OPCODE;
    assert_eq!(client.requests(layer_surface, get_popup).len(), 1);
    // A layer surface has no window geometry, so the anchor is relative to the whole of it.
    let set_anchor_rect = xdg_positioner::REQ_SET_ANCHOR_RECT_OPCODE;
    let anchor_rect = client.last_request(client.last_positioner(), set_anchor_rect);
    assert_eq!(anchor_rect, [200, 140, 1, 1]);
}

#[test]
fn a_click_in_a_closed_menu_lets_another_window_take_the_focus() {
    use wayland_protocols::xdg::activation::v1::client::{
        xdg_activation_token_v1, xdg_activation_v1,
    };

    const CLICK: u32 = 7;
    for submenu_closes_first in [true, false] {
        let mut client = Client::connect(&[("xdg_activation_v1", 1)]);
        let Some(mut settings) = client.open_window(4, WindowKind::Normal, SIZE) else {
            return;
        };
        settings.set_app_id("app");
        let _window = client.open_window(1, WindowKind::Normal, SIZE).unwrap();
        let surface = client.last_surface();
        let menu = client.open_window(2, popup_in(1, true), SIZE).unwrap();
        let submenu = client.open_window(3, popup_in(2, true), SIZE).unwrap();
        client.click(client.last_surface(), CLICK);
        if submenu_closes_first {
            drop(submenu);
            drop(menu);
        } else {
            drop(menu);
            drop(submenu);
        }
        settings.activate();

        // Without both, the compositor leaves the focus where it is.
        let get_token = xdg_activation_v1::REQ_GET_ACTIVATION_TOKEN_OPCODE;
        let token = client.last_request(client.bound("xdg_activation_v1"), get_token)[0];
        assert_eq!(
            client.requests(token, xdg_activation_token_v1::REQ_SET_SERIAL_OPCODE),
            [[CLICK, client.bound("wl_seat")]]
        );
        assert_eq!(
            client.requests(token, xdg_activation_token_v1::REQ_SET_SURFACE_OPCODE),
            [[surface]]
        );
    }
}

#[test]
fn the_minimum_size_leaves_out_the_shadow() {
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    let client = Client::connect(&[]);
    let bounds = Bounds::new(Point::default(), size(px(800.), px(600.)));
    let params = WindowParams {
        window_bounds: WindowBounds::Windowed(bounds),
        titlebar: None,
        kind: WindowKind::Normal,
        is_movable: true,
        app_owns_titlebar_drag: false,
        is_resizable: true,
        is_minimizable: true,
        focus: true,
        show: true,
        icon: None,
        display_id: None,
        app_id: None,
        window_min_size: Some(size(px(400.), px(300.))),
    };
    let handle = WindowHandle::<Empty>::new(1.into());
    let window = client
        .connection
        .open_window(handle.into(), params)
        .unwrap();
    let surface = client.last_xdg_surface();
    let toplevel = client.last_request(surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];
    let minimum = || client.last_request(toplevel, xdg_toplevel::REQ_SET_MIN_SIZE_OPCODE);
    assert_eq!(minimum(), [400, 300]);

    // The limits leave out the shadow, so with it the window would stop at 420 by 320.
    window.set_client_inset(px(10.));
    assert_eq!(minimum(), [380, 280]);
    window.set_client_inset(px(0.));
    assert_eq!(minimum(), [400, 300]);
}

#[test]
fn set_min_size_updates_clears_and_commits_toplevel_limits() {
    use wayland_client::protocol::wl_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    let mut client = Client::connect(&[]);
    let bounds = Bounds::new(Point::default(), size(px(800.), px(600.)));
    let params = WindowParams {
        window_bounds: WindowBounds::Windowed(bounds),
        titlebar: None,
        kind: WindowKind::Normal,
        is_movable: true,
        app_owns_titlebar_drag: false,
        is_resizable: true,
        is_minimizable: true,
        focus: true,
        show: true,
        icon: None,
        display_id: None,
        app_id: None,
        window_min_size: Some(size(px(720.), px(560.))),
    };
    let handle = WindowHandle::<Empty>::new(1.into());
    let Ok(mut window) = client.connection.open_window(handle.into(), params) else {
        return;
    };
    let surface = client.last_surface();
    let xdg_surface = client.last_xdg_surface();
    let toplevel = client.last_request(xdg_surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];
    let set_min = xdg_toplevel::REQ_SET_MIN_SIZE_OPCODE;
    let commit = wl_surface::REQ_COMMIT_OPCODE;

    window.set_client_inset(px(10.));
    assert_eq!(client.last_request(toplevel, set_min), [700, 540]);

    let commits = client.requests(surface, commit).len();
    window.set_min_size(Some(size(px(380.), px(380.))));
    assert_eq!(client.last_request(toplevel, set_min), [360, 360]);
    assert_eq!(client.requests(surface, commit).len(), commits + 1);

    let commits = client.requests(surface, commit).len();
    window.set_min_size(None);
    assert_eq!(client.last_request(toplevel, set_min), [0, 0]);
    assert_eq!(client.requests(surface, commit).len(), commits + 1);

    window.set_client_inset(px(0.));
    assert_eq!(client.last_request(toplevel, set_min), [0, 0]);

    const MAXIMIZED: u32 = 1;
    client.emit(
        toplevel,
        xdg_toplevel::EVT_CONFIGURE_OPCODE,
        &[0, 0, 4, MAXIMIZED],
    );
    client.emit(xdg_surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[1]);
    let min_count = client.requests(toplevel, set_min).len();
    let commits = client.requests(surface, commit).len();
    window.set_min_size(Some(size(px(420.), px(320.))));
    assert_eq!(client.requests(toplevel, set_min).len(), min_count);
    assert_eq!(client.requests(surface, commit).len(), commits);

    client.emit(toplevel, xdg_toplevel::EVT_CONFIGURE_OPCODE, &[0, 0, 0]);
    client.emit(xdg_surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[2]);
    assert_eq!(client.last_request(toplevel, set_min), [420, 320]);
}

#[test]
fn set_min_size_leaves_a_non_resizable_window_with_its_fixed_limits() {
    use wayland_client::protocol::wl_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    let mut client = Client::connect(&[]);
    client.is_resizable = false;
    let Some(mut window) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    let surface = client.last_surface();
    let xdg_surface = client.last_xdg_surface();
    let toplevel = client.last_request(xdg_surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];
    let set_min = xdg_toplevel::REQ_SET_MIN_SIZE_OPCODE;
    let set_max = xdg_toplevel::REQ_SET_MAX_SIZE_OPCODE;
    let commit = wl_surface::REQ_COMMIT_OPCODE;

    client.emit(toplevel, xdg_toplevel::EVT_CONFIGURE_OPCODE, &[0, 0, 0]);
    client.emit(xdg_surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[1]);
    assert_eq!(client.last_request(toplevel, set_min), [800, 600]);
    assert_eq!(client.last_request(toplevel, set_max), [800, 600]);

    let min_count = client.requests(toplevel, set_min).len();
    let max_count = client.requests(toplevel, set_max).len();
    let commits = client.requests(surface, commit).len();
    window.set_min_size(Some(size(px(380.), px(380.))));
    window.set_min_size(None);
    assert_eq!(client.requests(toplevel, set_min).len(), min_count);
    assert_eq!(client.requests(toplevel, set_max).len(), max_count);
    assert_eq!(client.requests(surface, commit).len(), commits);

    window.set_client_inset(px(10.));
    assert_eq!(client.last_request(toplevel, set_min), [780, 580]);
    assert_eq!(client.last_request(toplevel, set_max), [780, 580]);
}

#[test]
fn a_new_buffer_scale_waits_for_the_buffer_drawn_at_it() {
    use gpui::Scene;
    use wayland_client::protocol::{wl_compositor, wl_surface};

    let mut client = Client::connect(&[]);
    let window = client
        .open_window(1, WindowKind::Normal, (801., 600.))
        .unwrap();
    let compositor = client.bound("wl_compositor");
    let create_surface = wl_compositor::REQ_CREATE_SURFACE_OPCODE;
    let surface = client.last_request(compositor, create_surface)[0];
    let set_buffer_scale = wl_surface::REQ_SET_BUFFER_SCALE_OPCODE;
    window.draw(&Scene::default());

    let preferred_scale = wl_surface::EVT_PREFERRED_BUFFER_SCALE_OPCODE;
    client.emit(surface, preferred_scale, &[2]);
    assert_eq!(window.scale_factor(), 2.);
    // This commits the surface with the buffer of the old scale. Its 801 columns can't be halved,
    // which the protocol calls an error.
    window.set_input_region(Some(&[]));
    assert!(client.requests(surface, set_buffer_scale).is_empty());

    window.draw(&Scene::default());
    assert_eq!(client.requests(surface, set_buffer_scale), [[2]]);
}

#[test]
fn zooming_a_fullscreen_window_leaves_it_unmaximized() {
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    let mut client = Client::connect(&[]);
    let Some(window) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    let surface = client.last_xdg_surface();
    let toplevel = client.last_request(surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];
    const FULLSCREEN: u32 = 2;
    client.emit(
        toplevel,
        xdg_toplevel::EVT_CONFIGURE_OPCODE,
        &[0, 0, 4, FULLSCREEN],
    );
    client.emit(surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[1]);
    assert!(window.is_fullscreen());

    // The compositor would keep this request until the window leaves fullscreen.
    window.zoom();
    assert!(
        client
            .requests(toplevel, xdg_toplevel::REQ_SET_MAXIMIZED_OPCODE)
            .is_empty()
    );
}

#[test]
fn a_double_click_on_the_title_bar_maximizes_and_restores_the_window() {
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    let mut client = Client::connect(&[]);
    let Some(window) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    let surface = client.last_xdg_surface();
    let toplevel = client.last_request(surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];

    window.titlebar_double_click(true, true);
    let requests = |client: &Client, opcode| client.requests(toplevel, opcode).len();
    assert_eq!(requests(&client, xdg_toplevel::REQ_SET_MAXIMIZED_OPCODE), 1);
    assert_eq!(
        requests(&client, xdg_toplevel::REQ_UNSET_MAXIMIZED_OPCODE),
        0
    );

    const MAXIMIZED: u32 = 1;
    client.emit(
        toplevel,
        xdg_toplevel::EVT_CONFIGURE_OPCODE,
        &[0, 0, 4, MAXIMIZED],
    );
    client.emit(surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[1]);
    window.titlebar_double_click(true, true);
    assert_eq!(
        requests(&client, xdg_toplevel::REQ_UNSET_MAXIMIZED_OPCODE),
        1
    );
    assert_eq!(requests(&client, xdg_toplevel::REQ_SET_MAXIMIZED_OPCODE), 1);
}

#[test]
fn a_double_click_on_the_title_bar_does_what_the_desktop_chose() {
    use crate::linux::TitlebarDoubleClick;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    let client = Client::connect(&[]);
    let Some(window) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    let surface = client.last_xdg_surface();
    let toplevel = client.last_request(surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];
    let asked = |opcode| client.requests(toplevel, opcode).len();
    let maximize = xdg_toplevel::REQ_SET_MAXIMIZED_OPCODE;
    let minimize = xdg_toplevel::REQ_SET_MINIMIZED_OPCODE;

    client.choose_double_click(TitlebarDoubleClick::parse("none"));
    window.titlebar_double_click(true, true);
    assert_eq!((asked(maximize), asked(minimize)), (0, 0));

    client.choose_double_click(TitlebarDoubleClick::parse("minimize"));
    window.titlebar_double_click(true, false);
    assert_eq!(asked(minimize), 0);
    window.titlebar_double_click(true, true);
    assert_eq!((asked(maximize), asked(minimize)), (0, 1));

    client.choose_double_click(TitlebarDoubleClick::parse("toggle-maximize"));
    window.titlebar_double_click(true, true);
    assert_eq!((asked(maximize), asked(minimize)), (1, 1));
}

#[test]
fn a_double_click_on_the_title_bar_leaves_a_window_that_cannot_be_resized() {
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    let client = Client::connect(&[]);
    let Some(window) = client.open_window(1, WindowKind::Normal, SIZE) else {
        return;
    };
    let surface = client.last_xdg_surface();
    let toplevel = client.last_request(surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];

    window.titlebar_double_click(false, true);
    assert!(
        client
            .requests(toplevel, xdg_toplevel::REQ_SET_MAXIMIZED_OPCODE)
            .is_empty()
    );
}

#[test]
fn a_window_offers_only_the_controls_that_work_for_it() {
    for (is_resizable, is_minimizable) in
        [(true, true), (false, true), (true, false), (false, false)]
    {
        let mut client = Client::connect(&[]);
        client.is_resizable = is_resizable;
        client.is_minimizable = is_minimizable;
        let Some(window) = client.open_window(1, WindowKind::Normal, SIZE) else {
            return;
        };
        let controls = window.window_controls();
        let case = format!("resizable {is_resizable}, minimizable {is_minimizable}");
        assert_eq!(controls.maximize, is_resizable, "{case}");
        assert_eq!(controls.minimize, is_minimizable, "{case}");
        assert!(controls.fullscreen && controls.window_menu, "{case}");
    }
}

#[test]
fn a_window_that_cannot_be_moved_does_not_start_a_move() {
    use wayland_protocols::xdg::shell::client::xdg_toplevel;

    for is_movable in [true, false] {
        let mut client = Client::connect(&[]);
        client.is_movable = is_movable;
        let Some(window) = client.open_window(1, WindowKind::Normal, SIZE) else {
            return;
        };
        let surface = client.last_xdg_surface();
        let toplevel = client.last_request(surface, xdg_surface::REQ_GET_TOPLEVEL_OPCODE)[0];
        client.click(client.last_surface(), 7);

        window.start_window_move();
        let moves = client.requests(toplevel, xdg_toplevel::REQ_MOVE_OPCODE);
        assert_eq!(moves.len(), usize::from(is_movable), "{is_movable}");
    }
}
