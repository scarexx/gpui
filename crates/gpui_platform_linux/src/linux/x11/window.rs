use anyhow::{Context as _, anyhow};
use calloop::{
    LoopHandle,
    timer::{TimeoutAction, Timer},
};
use x11rb::connection::RequestConnection;

use crate::linux::{
    ImeInput, Renderer, RendererContext, TitlebarDoubleClick, X11ClientStatePtr,
    window::{WindowEvents, WindowState},
};
use gpui::{
    AnyWindowHandle, Bounds, Decorations, DevicePixels, DisplayId, ExternalDragPayload,
    ForegroundExecutor, InputRegion, Modifiers, Pixels, PlatformDisplay, PlatformInput,
    PlatformInputHandler, PlatformWindow, Point, RequestFrameOptions, ResizeEdge, ScaledPixels,
    Scene, Size, Tiling, WindowAppearance, WindowBackgroundAppearance, WindowBounds,
    WindowDecorations, WindowKind, WindowParams, WindowVisibility, popup::PopupNotSupportedError,
    px,
};
use gpui_renderer_wgpu::{CompositorGpuHint, WgpuSurfaceConfig};

use gpui_util::{ResultExt, collections::FxHashSet, maybe};
use raw_window_handle as rwh;
use x11rb::{
    connection::Connection,
    cookie::{Cookie, VoidCookie},
    errors::ConnectionError,
    properties::{WmHints, WmSizeHints, WmSizeHintsSpecification},
    protocol::{
        shape, sync,
        xinput::{self, ConnectionExt as _},
        xproto::{self, ClientMessageEvent, ConnectionExt, TranslateCoordinatesReply},
    },
    wrapper::ConnectionExt as _,
    xcb_ffi::XCBConnection,
};

use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    fmt::Display,
    num::NonZeroU32,
    ptr::NonNull,
    rc::Rc,
};

use super::{X11Display, XINPUT_ALL_DEVICE_GROUPS, XINPUT_ALL_DEVICES, cpu_surface::X11CpuSurface};

x11rb::atom_manager! {
    #[cfg_attr(test, derive(Default))]
    pub XcbAtoms: AtomsCookie {
        XdndAware,
        XdndStatus,
        XdndEnter,
        XdndLeave,
        XdndPosition,
        XdndSelection,
        XdndDrop,
        XdndFinished,
        XdndTypeList,
        XdndActionCopy,
        XdndProxy,
        TARGETS,
        LibinputTappingEnabled: b"libinput Tapping Enabled",
        TextUriList: b"text/uri-list",
        UTF8_STRING,
        TEXT,
        STRING,
        TEXT_PLAIN_UTF8: b"text/plain;charset=utf-8",
        TEXT_PLAIN: b"text/plain",
        XDND_DATA,
        INCR,
        WM_PROTOCOLS,
        WM_DELETE_WINDOW,
        WM_CHANGE_STATE,
        WM_TRANSIENT_FOR,
        _NET_WM_PID,
        _NET_WM_USER_TIME,
        _NET_WM_NAME,
        _NET_WM_PING,
        WM_CLIENT_MACHINE,
        _NET_WM_ICON,
        _NET_WM_STATE,
        _NET_WM_STATE_MAXIMIZED_VERT,
        _NET_WM_STATE_MAXIMIZED_HORZ,
        _NET_WM_STATE_HIDDEN,
        _NET_WM_STATE_FULLSCREEN,
        _NET_ACTIVE_WINDOW,
        _NET_WM_SYNC_REQUEST,
        _NET_WM_SYNC_REQUEST_COUNTER,
        _NET_WM_BYPASS_COMPOSITOR,
        _NET_WM_OPAQUE_REGION,
        _NET_WM_MOVERESIZE,
        _NET_MOVERESIZE_WINDOW,
        _NET_WM_WINDOW_TYPE,
        _NET_WM_WINDOW_TYPE_DND,
        _NET_WM_WINDOW_TYPE_NOTIFICATION,
        _NET_WM_WINDOW_TYPE_DIALOG,
        _NET_WM_STATE_MODAL,
        _NET_WM_SYNC,
        _NET_SUPPORTED,
        _MOTIF_WM_HINTS,
        _GTK_SHOW_WINDOW_MENU,
        _GTK_FRAME_EXTENTS,
        _GTK_THEME_VARIANT,
        _KDE_NET_WM_BLUR_BEHIND_REGION,
        _GTK_EDGE_CONSTRAINTS,
        _NET_CLIENT_LIST_STACKING,
        _XIM_PROTOCOL,
        _NET_CURRENT_DESKTOP,
        _NET_WORKAREA,
        _XSETTINGS_SETTINGS,
    }
}

impl XcbAtoms {
    /// Whether a window manager asks if the window still responds.
    pub(crate) fn is_ping(&self, message: &ClientMessageEvent) -> bool {
        message.type_ == self.WM_PROTOCOLS && message.data.as_data32()[0] == self._NET_WM_PING
    }
}

fn render_extent(
    geometry: Result<Cookie<'_, Rc<XCBConnection>, xproto::GetGeometryReply>, ConnectionError>,
) -> anyhow::Result<Size<DevicePixels>> {
    let reply = get_reply(|| "X11 GetGeometry failed.", geometry)?;
    Ok(Size {
        width: DevicePixels(reply.width as i32),
        height: DevicePixels(reply.height as i32),
    })
}

fn configure_bounds(
    event: Bounds<i32>,
    translation: Option<anyhow::Result<TranslateCoordinatesReply>>,
    previous_origin: Point<Pixels>,
    scale_factor: f32,
) -> Bounds<Pixels> {
    let logical = |value: i32| px(value as f32 / scale_factor);
    let origin = match translation {
        // Synthetic ConfigureNotify events carry root coordinates (ICCCM §4.1.5).
        None => event.origin.map(logical),
        Some(Ok(reply)) => Point::new(logical(reply.dst_x.into()), logical(reply.dst_y.into())),
        Some(Err(error)) => {
            log::debug!("X11 TranslateCoordinates failed on ConfigureNotify: {error}");
            previous_origin
        }
    };
    Bounds::new(origin, event.size.map(logical))
}

// WM_NORMAL_HINTS are in device pixels, while `window_min_size` is logical.
fn min_size_hint(min_size: Size<Pixels>, scale_factor: f32) -> (i32, i32) {
    let min_size = min_size.to_device_pixels(scale_factor);
    (min_size.width.0, min_size.height.0)
}

fn resize_edge_to_moveresize(edge: ResizeEdge) -> u32 {
    match edge {
        ResizeEdge::TopLeft => 0,
        ResizeEdge::Top => 1,
        ResizeEdge::TopRight => 2,
        ResizeEdge::Right => 3,
        ResizeEdge::BottomRight => 4,
        ResizeEdge::Bottom => 5,
        ResizeEdge::BottomLeft => 6,
        ResizeEdge::Left => 7,
    }
}

#[derive(Debug, PartialEq)]
struct EdgeConstraints {
    top_tiled: bool,
    #[allow(dead_code)]
    top_resizable: bool,

    right_tiled: bool,
    #[allow(dead_code)]
    right_resizable: bool,

    bottom_tiled: bool,
    #[allow(dead_code)]
    bottom_resizable: bool,

    left_tiled: bool,
    #[allow(dead_code)]
    left_resizable: bool,
}

impl EdgeConstraints {
    fn from_reply(reply: &xproto::GetPropertyReply) -> Option<Option<Self>> {
        if reply.value_len == 0 || reply.type_ == x11rb::NONE {
            return Some(None);
        }
        let atom = reply.value32()?.next()?;
        Some(Some(Self::from_atom(atom)))
    }

    fn from_atom(atom: u32) -> Self {
        EdgeConstraints {
            top_tiled: (atom & (1 << 0)) != 0,
            top_resizable: (atom & (1 << 1)) != 0,
            right_tiled: (atom & (1 << 2)) != 0,
            right_resizable: (atom & (1 << 3)) != 0,
            bottom_tiled: (atom & (1 << 4)) != 0,
            bottom_resizable: (atom & (1 << 5)) != 0,
            left_tiled: (atom & (1 << 6)) != 0,
            left_resizable: (atom & (1 << 7)) != 0,
        }
    }

    fn to_tiling(&self) -> Tiling {
        Tiling {
            top: self.top_tiled,
            right: self.right_tiled,
            bottom: self.bottom_tiled,
            left: self.left_tiled,
        }
    }
}

pub(crate) fn clamp_initial_x11_size(size: Size<DevicePixels>) -> (Size<DevicePixels>, bool) {
    if size.width.0 <= 0 || size.height.0 <= 0 {
        (
            Size {
                width: DevicePixels(800),
                height: DevicePixels(600),
            },
            true,
        )
    } else {
        (
            Size {
                width: DevicePixels(size.width.0.clamp(1, u16::MAX as i32)),
                height: DevicePixels(size.height.0.clamp(1, u16::MAX as i32)),
            },
            false,
        )
    }
}

/// The width or height that a request can give a window. The server takes 16 bits of it, so a
/// larger one would end up as a small one, or as zero.
fn x11_extent(device_pixels: i32) -> u32 {
    device_pixels.clamp(1, i32::from(u16::MAX)) as u32
}

pub(crate) fn clamp_x11_resize(size: Size<Pixels>, scale_factor: f32) -> (u32, u32) {
    let device = size.to_device_pixels(scale_factor);
    (x11_extent(device.width.0), x11_extent(device.height.0))
}

#[derive(Copy, Clone, Debug)]
struct Visual {
    id: xproto::Visualid,
    colormap: u32,
    depth: u8,
}

struct VisualSet {
    inherit: Visual,
    opaque: Option<Visual>,
    transparent: Option<Visual>,
    root: u32,
    black_pixel: u32,
}

fn find_visuals(xcb: &XCBConnection, screen_index: usize) -> VisualSet {
    find_visuals_in_screen(&xcb.setup().roots[screen_index])
}

pub(super) fn drag_visual(
    screen: &xproto::Screen,
    composited: bool,
) -> Option<(u8, xproto::Visualid)> {
    let visuals = find_visuals_in_screen(screen);
    let visual = visuals
        .transparent
        .filter(|_| composited)
        .or(visuals.opaque)?;
    Some((visual.depth, visual.id))
}

fn find_visuals_in_screen(screen: &xproto::Screen) -> VisualSet {
    let mut set = VisualSet {
        inherit: Visual {
            id: screen.root_visual,
            colormap: screen.default_colormap,
            depth: screen.root_depth,
        },
        opaque: None,
        transparent: None,
        root: screen.root,
        black_pixel: screen.black_pixel,
    };

    for depth_info in screen.allowed_depths.iter() {
        for visual_type in depth_info.visuals.iter() {
            let visual = Visual {
                id: visual_type.visual_id,
                colormap: 0,
                depth: depth_info.depth,
            };
            log::debug!(
                "Visual id: {}, class: {:?}, depth: {}, bits_per_value: {}, masks: 0x{:x} 0x{:x} 0x{:x}",
                visual_type.visual_id,
                visual_type.class,
                depth_info.depth,
                visual_type.bits_per_rgb_value,
                visual_type.red_mask,
                visual_type.green_mask,
                visual_type.blue_mask,
            );

            if visual_type.class != xproto::VisualClass::TRUE_COLOR
                || (
                    visual_type.red_mask,
                    visual_type.green_mask,
                    visual_type.blue_mask,
                ) != (0xFF0000, 0xFF00, 0xFF)
            {
                continue;
            }
            match depth_info.depth {
                24 if set.opaque.is_none() => set.opaque = Some(visual),
                32 if set.transparent.is_none() => set.transparent = Some(visual),
                _ => {}
            }
        }
    }

    set
}

#[test]
fn find_visuals_selects_only_true_color_visuals() {
    let visual_type = |visual_id, class| xproto::Visualtype {
        visual_id,
        class,
        bits_per_rgb_value: 8,
        red_mask: 0xFF0000,
        green_mask: 0xFF00,
        blue_mask: 0xFF,
        ..Default::default()
    };
    let screen = xproto::Screen {
        root_visual: 1,
        default_colormap: 2,
        root_depth: 24,
        allowed_depths: vec![
            xproto::Depth {
                depth: 24,
                visuals: vec![
                    visual_type(10, xproto::VisualClass::DIRECT_COLOR),
                    visual_type(11, xproto::VisualClass::TRUE_COLOR),
                ],
            },
            xproto::Depth {
                depth: 32,
                visuals: vec![
                    visual_type(20, xproto::VisualClass::DIRECT_COLOR),
                    visual_type(21, xproto::VisualClass::TRUE_COLOR),
                ],
            },
        ],
        ..Default::default()
    };

    let visuals = find_visuals_in_screen(&screen);
    assert_eq!(visuals.transparent.map(|v| (v.id, v.depth)), Some((21, 32)));
    assert_eq!(visuals.opaque.map(|v| (v.id, v.depth)), Some((11, 24)));

    let direct_only_32 = xproto::Screen {
        allowed_depths: vec![
            xproto::Depth {
                depth: 24,
                visuals: vec![visual_type(11, xproto::VisualClass::TRUE_COLOR)],
            },
            xproto::Depth {
                depth: 32,
                visuals: vec![visual_type(20, xproto::VisualClass::DIRECT_COLOR)],
            },
        ],
        ..screen
    };
    let visuals = find_visuals_in_screen(&direct_only_32);
    assert!(visuals.transparent.is_none());
    assert_eq!(visuals.opaque.map(|v| (v.id, v.depth)), Some((11, 24)));
}

#[derive(Debug, Clone, Copy)]
struct RawWindow {
    connection: *mut c_void,
    screen_id: usize,
    window_id: u32,
    visual_id: u32,
}

// Safety: The raw pointers in RawWindow point to X11 connection
// which is valid for the window's lifetime. These are used only for
// passing to wgpu which needs Send+Sync for surface creation.
unsafe impl Send for RawWindow {}
unsafe impl Sync for RawWindow {}

#[derive(Default)]
struct WmState {
    fullscreen: bool,
    hidden: bool,
    maximized_vertical: bool,
    maximized_horizontal: bool,
}

impl WmState {
    fn from_atoms(atoms: &XcbAtoms, values: impl IntoIterator<Item = xproto::Atom>) -> Self {
        let mut state = Self::default();
        for atom in values {
            if atom == atoms._NET_WM_STATE_FULLSCREEN {
                state.fullscreen = true;
            } else if atom == atoms._NET_WM_STATE_HIDDEN {
                state.hidden = true;
            } else if atom == atoms._NET_WM_STATE_MAXIMIZED_VERT {
                state.maximized_vertical = true;
            } else if atom == atoms._NET_WM_STATE_MAXIMIZED_HORZ {
                state.maximized_horizontal = true;
            }
        }
        state
    }

    /// A maximized or fullscreen window reports the bounds it restores to, so that saved
    /// bounds reopen it with the same restore size.
    fn window_bounds(
        &self,
        bounds: Bounds<Pixels>,
        restore_bounds: Bounds<Pixels>,
    ) -> WindowBounds {
        if self.fullscreen {
            WindowBounds::Fullscreen(restore_bounds)
        } else if self.is_maximized() {
            WindowBounds::Maximized(restore_bounds)
        } else {
            WindowBounds::Windowed(bounds)
        }
    }

    /// Whether the size of the window is its own. GNOME maximizes a window that snaps to a side of
    /// the screen in one direction, and Fluxbox maximizes in one direction after the other.
    fn is_normal(&self) -> bool {
        !self.fullscreen && !self.maximized_vertical && !self.maximized_horizontal
    }

    fn is_maximized(&self) -> bool {
        // Iconifying a maximized window adds _NET_WM_STATE_HIDDEN without
        // clearing either maximization atom.
        self.maximized_vertical && self.maximized_horizontal
    }

    /// A fullscreen window isn't zoomed. It would only be seen after it leaves fullscreen.
    fn zoom_action(&self) -> Option<WmHintPropertyState> {
        if self.fullscreen {
            None
        } else if self.maximized_vertical != self.maximized_horizontal {
            Some(WmHintPropertyState::Add)
        } else {
            Some(WmHintPropertyState::Toggle)
        }
    }
}

#[test]
fn zoom_completes_single_axis_maximization() {
    let atoms = XcbAtoms {
        _NET_WM_STATE_MAXIMIZED_VERT: 1,
        _NET_WM_STATE_MAXIMIZED_HORZ: 2,
        ..Default::default()
    };
    let vertical = atoms._NET_WM_STATE_MAXIMIZED_VERT;
    let horizontal = atoms._NET_WM_STATE_MAXIMIZED_HORZ;

    for (values, action) in [
        (&[][..], 2),
        (&[vertical], 1),
        (&[horizontal], 1),
        (&[vertical, horizontal], 2),
    ] {
        let state = WmState::from_atoms(&atoms, values.iter().copied());
        let zoom = state.zoom_action().map(|action| action as u32);
        assert_eq!(zoom, Some(action), "state atoms {values:?}");
    }
}

#[test]
fn a_fullscreen_window_is_not_zoomed() {
    let atoms = XcbAtoms {
        _NET_WM_STATE_FULLSCREEN: 1,
        ..Default::default()
    };
    let state = WmState::from_atoms(&atoms, [atoms._NET_WM_STATE_FULLSCREEN]);
    assert_eq!(state.zoom_action().map(|action| action as u32), None);
}

pub(crate) struct X11WindowState {
    title: String,
    parent: Option<X11WindowStatePtr>,
    children: FxHashSet<xproto::Window>,
    client: X11ClientStatePtr,
    executor: ForegroundExecutor,
    atoms: XcbAtoms,
    x_root_window: xproto::Window,
    x_screen_index: usize,
    visual_id: u32,
    /// The colormap created for this window, unless it uses the screen's.
    colormap: Option<xproto::Colormap>,
    pub(crate) counter_id: sync::Counter,
    pub(crate) last_sync_counter: Option<sync::Int64>,
    /// The answer to the window manager's last resize, which is due after the next frame.
    sync_counter_after_frame: Option<sync::Int64>,
    bounds: Bounds<Pixels>,
    /// The last bounds the window had while not maximized in any direction and not fullscreen.
    restore_bounds: Bounds<Pixels>,
    /// Whether the window got `bounds` while not maximized in any direction and not fullscreen.
    has_normal_bounds: bool,
    scale_factor: f32,
    /// The renderer is taken when the window is dropped. Its GPU objects use the X connection, so
    /// they mustn't outlive the window, which a display mode switch relies on.
    common: WindowState<X11CpuSurface>,
    display: Rc<dyn PlatformDisplay>,
    /// The size of a window that the user can't resize, and the scale factor of its limits.
    fixed_size: Option<(Size<Pixels>, f32)>,
    /// Whether the window was neither maximized nor fullscreen when `fix_size_if_restored` last ran.
    was_restored: bool,
    /// The size to restore after the scale factor changed. The window manager would restore the
    /// old size in device pixels.
    size_when_restored: Option<Size<Pixels>>,
    composed_text: super::ime_text::ComposedText,
    ime_content_check_scheduled: bool,
    appearance: WindowAppearance,
    opaque_region: Option<[u32; 4]>,
    wm_state: WmState,
    /// Mirrors `WindowRef::is_mapped` so `set_bounds` only sends EWMH
    /// `_NET_MOVERESIZE_WINDOW` messages while the window manager manages it.
    is_mapped: bool,
    /// The window was opened with `show: false` and is mapped when it is activated.
    hidden_until_activated: bool,
    /// Window managers don't manage pop-ups, so these get the focus only from the app.
    override_redirect: bool,
    client_side_decorations_supported: bool,
    /// What the app asked for, which the window gets while it is supported.
    requested_decorations: Option<WindowDecorations>,
    supports_net_moveresize_window: bool,
    is_movable: bool,
    is_resizable: bool,
    is_minimizable: bool,
    decorations: WindowDecorations,
    edge_constraints: Option<EdgeConstraints>,
    pub(super) handle: AnyWindowHandle,
    /// The inset between the window edge and its content, in logical pixels.
    client_inset: Pixels,
    /// The last `_GTK_FRAME_EXTENTS` value sent to the server, in device pixels.
    last_insets: [u32; 4],
    min_size: Option<Size<Pixels>>,
    /// The region set by the app, and the scale factor it was sent to the server with.
    input_region: Option<(InputRegion, f32)>,
    /// What `_KDE_NET_WM_BLUR_BEHIND_REGION` holds, or `None` without the property.
    blur_region: Option<Vec<u32>>,
}

impl X11WindowState {
    pub(super) fn screen_index(&self) -> usize {
        self.x_screen_index
    }

    fn is_transparent(&self) -> bool {
        // What an app draws for client decorations includes shadows and round corners.
        self.decorations == WindowDecorations::Client
            || self.common.background_appearance != WindowBackgroundAppearance::Opaque
    }

    fn update_transparency(&mut self) {
        let is_transparent = self.is_transparent();
        if let Some(renderer) = &mut self.common.renderer {
            renderer.update_transparency(is_transparent);
        }
    }
}

/// What a window and its refresh loop tell each other about the next frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NextFrame {
    Unscheduled,
    Scheduled,
    /// The window had nothing to draw, so the loop stopped.
    LoopStopped,
}

#[derive(Clone)]
pub(crate) struct X11WindowStatePtr {
    pub(super) state: Rc<RefCell<X11WindowState>>,
    events: Rc<WindowEvents>,
    next_frame: Rc<Cell<NextFrame>>,
    client: X11ClientStatePtr,
    loop_handle: LoopHandle<'static, ()>,
    xcb: Rc<XCBConnection>,
    renderer_xcb: Rc<XCBConnection>,
    pub(crate) x_window: xproto::Window,
}

impl rwh::HasWindowHandle for RawWindow {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let Some(non_zero) = NonZeroU32::new(self.window_id) else {
            log::error!("RawWindow.window_id zero when getting window handle.");
            return Err(rwh::HandleError::Unavailable);
        };
        let mut handle = rwh::XcbWindowHandle::new(non_zero);
        handle.visual_id = NonZeroU32::new(self.visual_id);
        Ok(unsafe { rwh::WindowHandle::borrow_raw(handle.into()) })
    }
}
impl rwh::HasDisplayHandle for RawWindow {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        let Some(non_zero) = NonNull::new(self.connection) else {
            log::error!("Null RawWindow.connection when getting display handle.");
            return Err(rwh::HandleError::Unavailable);
        };
        let handle = rwh::XcbDisplayHandle::new(Some(non_zero), self.screen_id as i32);
        Ok(unsafe { rwh::DisplayHandle::borrow_raw(handle.into()) })
    }
}

impl rwh::HasWindowHandle for X11Window {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let Some(non_zero) = NonZeroU32::new(self.0.x_window) else {
            return Err(rwh::HandleError::Unavailable);
        };
        let handle = rwh::XcbWindowHandle::new(non_zero);
        Ok(unsafe { rwh::WindowHandle::borrow_raw(handle.into()) })
    }
}

impl rwh::HasDisplayHandle for X11Window {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        let connection =
            as_raw_xcb_connection::AsRawXcbConnection::as_raw_xcb_connection(&*self.0.xcb)
                as *mut _;
        let Some(non_zero) = NonNull::new(connection) else {
            return Err(rwh::HandleError::Unavailable);
        };
        let screen_id = self.0.state.borrow().x_screen_index as i32;
        let handle = rwh::XcbDisplayHandle::new(Some(non_zero), screen_id);
        Ok(unsafe { rwh::DisplayHandle::borrow_raw(handle.into()) })
    }
}

pub(crate) fn xcb_flush(xcb: &XCBConnection) {
    xcb.flush()
        .map_err(handle_connection_error)
        .context("X11 flush failed")
        .log_err();
}

pub(crate) fn check_reply<E, F, C>(
    failure_context: F,
    result: Result<VoidCookie<'_, C>, ConnectionError>,
) -> anyhow::Result<()>
where
    E: Display + Send + Sync + 'static,
    F: FnOnce() -> E,
    C: RequestConnection,
{
    result
        .map_err(handle_connection_error)
        .and_then(|response| response.check().map_err(|reply_error| anyhow!(reply_error)))
        .with_context(failure_context)
}

type WmStateRequest<'a> =
    Result<Cookie<'a, Rc<XCBConnection>, xproto::GetPropertyReply>, ConnectionError>;

pub(crate) fn get_reply<E, F, C, O>(
    failure_context: F,
    result: Result<Cookie<'_, C, O>, ConnectionError>,
) -> anyhow::Result<O>
where
    E: Display + Send + Sync + 'static,
    F: FnOnce() -> E,
    C: RequestConnection,
    O: x11rb::x11_utils::TryParse,
{
    result
        .map_err(handle_connection_error)
        .and_then(|response| response.reply().map_err(|reply_error| anyhow!(reply_error)))
        .with_context(failure_context)
}

/// Returns the time of the click that an activation token is for. On X11 the token is a startup ID.
/// <https://specifications.freedesktop.org/startup-notification/latest/>
fn startup_id_time(token: &str) -> Option<xproto::Timestamp> {
    let (_, time) = token.rsplit_once("_TIME")?;
    time.parse().ok()
}

/// Sets or clears the ICCCM WM_HINTS urgency flag, preserving the other hints.
///
/// Clearing when the flag isn't set is skipped: writing it back would create a
/// WM_HINTS property on windows that never requested attention, and would add an
/// X round trip to every window state change.
fn set_wm_hints_urgency(xcb: &XCBConnection, x_window: xproto::Window, urgent: bool) {
    let mut hints = WmHints::new();
    match WmHints::get(xcb, x_window) {
        Ok(cookie) => match cookie.reply() {
            Ok(Some(existing_hints)) => hints = existing_hints,
            Ok(None) => {}
            Err(error) => {
                log::debug!("failed to read X11 WM_HINTS before setting urgency: {error}")
            }
        },
        Err(error) => {
            log::debug!("failed to request X11 WM_HINTS before setting urgency: {error}")
        }
    }

    if !urgent && !hints.urgent {
        return;
    }

    hints.urgent = urgent;
    check_reply(
        || "X11 ChangeProperty for WM_HINTS urgency failed.",
        hints.set(xcb, x_window),
    )
    .log_err();
    xcb_flush(xcb);
}

/// The value of `_NET_WM_OPAQUE_REGION`, if nothing behind the window shows through it. An app that
/// draws the decorations itself also draws shadows and round corners.
fn opaque_region(
    size: Size<DevicePixels>,
    background: WindowBackgroundAppearance,
    decorations: WindowDecorations,
) -> Option<[u32; 4]> {
    let is_opaque = background == WindowBackgroundAppearance::Opaque
        && decorations == WindowDecorations::Server;
    is_opaque.then_some([0, 0, size.width.0 as u32, size.height.0 as u32])
}

/// Convert X11 connection errors to `anyhow::Error` and panic for unrecoverable errors.
pub(crate) fn handle_connection_error(err: ConnectionError) -> anyhow::Error {
    match err {
        ConnectionError::UnknownError => anyhow!("X11 connection: Unknown error"),
        ConnectionError::UnsupportedExtension => anyhow!("X11 connection: Unsupported extension"),
        ConnectionError::MaximumRequestLengthExceeded => {
            anyhow!("X11 connection: Maximum request length exceeded")
        }
        ConnectionError::FdPassingFailed => {
            panic!("X11 connection: File descriptor passing failed")
        }
        ConnectionError::ParseError(parse_error) => {
            anyhow!(parse_error).context("Parse error in X11 response")
        }
        ConnectionError::InsufficientMemory => panic!("X11 connection: Insufficient memory"),
        ConnectionError::IoError(err) => anyhow!(err).context("X11 connection: IOError"),
        _ => anyhow!(err),
    }
}

impl X11WindowState {
    pub(crate) fn new(
        handle: AnyWindowHandle,
        client: X11ClientStatePtr,
        executor: ForegroundExecutor,
        renderer_context: RendererContext,
        compositor_gpu: Option<CompositorGpuHint>,
        params: WindowParams,
        xcb: &Rc<XCBConnection>,
        renderer_xcb: &XCBConnection,
        client_side_decorations_supported: bool,
        net_moveresize_supported_by_screen: &[bool],
        x_main_screen_index: usize,
        x_window: xproto::Window,
        atoms: &XcbAtoms,
        scale_factor: f32,
        appearance: WindowAppearance,
        parent_window: Option<X11WindowStatePtr>,
        supports_xinput_gestures: bool,
        supports_xinput_touch: bool,
        is_bgr: bool,
    ) -> anyhow::Result<Self> {
        // Native popups are not implemented on X11 yet. Rejecting lets callers fall back to
        // gpui's in-window popovers.
        if let WindowKind::AnchoredPopup(_) = params.kind {
            return Err(PopupNotSupportedError.into());
        }

        let x_screen_index = params
            .display_id
            .map_or(x_main_screen_index, X11Display::screen_index);

        let visual_set = find_visuals(xcb, x_screen_index);

        let visual = match visual_set.transparent {
            Some(visual) => visual,
            None => {
                log::warn!("Unable to find a transparent visual",);
                visual_set.inherit
            }
        };
        log::info!("Using {:?}", visual);

        let owned_colormap = if visual.colormap != 0 {
            None
        } else {
            let id = xcb.generate_id()?;
            log::info!("Creating colormap {}", id);
            check_reply(
                || format!("X11 CreateColormap failed. id: {}", id),
                xcb.create_colormap(xproto::ColormapAlloc::NONE, id, visual_set.root, visual.id),
            )?;
            Some(id)
        };
        let colormap = owned_colormap.unwrap_or(visual.colormap);

        let win_aux = xproto::CreateWindowAux::new()
            // https://stackoverflow.com/questions/43218127/x11-xlib-xcb-creating-a-window-requires-border-pixel-if-specifying-colormap-wh
            .border_pixel(visual_set.black_pixel)
            .colormap(colormap)
            .override_redirect((params.kind == WindowKind::PopUp) as u32)
            .event_mask(
                xproto::EventMask::EXPOSURE
                    | xproto::EventMask::STRUCTURE_NOTIFY
                    | xproto::EventMask::FOCUS_CHANGE
                    | xproto::EventMask::KEY_PRESS
                    | xproto::EventMask::KEY_RELEASE
                    | xproto::EventMask::KEYMAP_STATE
                    | xproto::EventMask::PROPERTY_CHANGE
                    | xproto::EventMask::VISIBILITY_CHANGE,
            );

        let mut bounds = params
            .window_bounds
            .get_bounds()
            .to_device_pixels(scale_factor);
        let (clamped_size, fell_back) = clamp_initial_x11_size(bounds.size);
        if fell_back {
            log::warn!(
                "Window bounds contain a non-positive value. height={}, width={}. Falling back to defaults.",
                bounds.size.height.0,
                bounds.size.width.0
            );
        }
        bounds.size = clamped_size;

        check_reply(
            || {
                format!(
                    "X11 CreateWindow failed. depth: {}, x_window: {}, visual_set.root: {}, bounds.origin.x.0: {}, bounds.origin.y.0: {}, bounds.size.width.0: {}, bounds.size.height.0: {}",
                    visual.depth,
                    x_window,
                    visual_set.root,
                    bounds.origin.x.0,
                    bounds.origin.y.0,
                    bounds.size.width.0,
                    bounds.size.height.0
                )
            },
            xcb.create_window(
                visual.depth,
                x_window,
                visual_set.root,
                bounds.origin.x.0 as i16,
                bounds.origin.y.0 as i16,
                bounds.size.width.0 as u16,
                bounds.size.height.0 as u16,
                0,
                xproto::WindowClass::INPUT_OUTPUT,
                visual.id,
                &win_aux,
            ),
        )?;

        // Collect errors during setup, so that window can be destroyed on failure.
        let setup_result = maybe!({
            let pid = std::process::id();
            check_reply(
                || "X11 ChangeProperty for _NET_WM_PID failed.",
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms._NET_WM_PID,
                    xproto::AtomEnum::CARDINAL,
                    &[pid],
                ),
            )?;

            // A user time of zero asks the window manager not to focus the window when it
            // is mapped.
            if !params.focus {
                check_reply(
                    || "X11 ChangeProperty for _NET_WM_USER_TIME failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_USER_TIME,
                        xproto::AtomEnum::CARDINAL,
                        &[0],
                    ),
                )?;
            }

            let title = params.titlebar.and_then(|titlebar| titlebar.title);
            if let Some(title) = &title {
                check_reply(
                    || "X11 ChangeProperty8 on WM_NAME failed.",
                    xcb.change_property8(
                        xproto::PropMode::REPLACE,
                        x_window,
                        xproto::AtomEnum::WM_NAME,
                        xproto::AtomEnum::STRING,
                        &latin1_window_title(title),
                    ),
                )?;
                check_reply(
                    || "X11 ChangeProperty8 on _NET_WM_NAME failed.",
                    xcb.change_property8(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_NAME,
                        atoms.UTF8_STRING,
                        title.as_bytes(),
                    ),
                )?;
            }

            if params.kind == WindowKind::PopUp {
                check_reply(
                    || "X11 ChangeProperty32 setting window type for pop-up failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_WINDOW_TYPE,
                        xproto::AtomEnum::ATOM,
                        &[atoms._NET_WM_WINDOW_TYPE_NOTIFICATION],
                    ),
                )?;
            }

            if params.kind == WindowKind::Floating || params.kind == WindowKind::Dialog {
                if let Some(parent_window) = parent_window.as_ref().map(|w| w.x_window) {
                    // WM_TRANSIENT_FOR hint indicating the main application window. For floating windows, we set
                    // a parent window (WM_TRANSIENT_FOR) such that the window manager knows where to
                    // place the floating window in relation to the main window.
                    // https://specifications.freedesktop.org/wm-spec/1.4/ar01s05.html
                    check_reply(
                        || "X11 ChangeProperty32 setting WM_TRANSIENT_FOR for floating window failed.",
                        xcb.change_property32(
                            xproto::PropMode::REPLACE,
                            x_window,
                            atoms.WM_TRANSIENT_FOR,
                            xproto::AtomEnum::WINDOW,
                            &[parent_window],
                        ),
                    )?;
                }
            }

            let parent = parent_window.filter(|_| params.kind == WindowKind::Dialog);

            let mut initial_state = Vec::new();
            if params.kind == WindowKind::Dialog {
                // _NET_WM_WINDOW_TYPE_DIALOG indicates that this is a dialog (floating) window
                // https://specifications.freedesktop.org/wm-spec/1.4/ar01s05.html
                check_reply(
                    || "X11 ChangeProperty32 setting window type for dialog window failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_WINDOW_TYPE,
                        xproto::AtomEnum::ATOM,
                        &[atoms._NET_WM_WINDOW_TYPE_DIALOG],
                    ),
                )?;

                // We set the modal state for dialog windows, so that the window manager
                // can handle it appropriately (e.g., prevent interaction with the parent window
                // while the dialog is open).
                initial_state.push(atoms._NET_WM_STATE_MODAL);
            }

            // Window managers ignore state requests for unmapped windows and read the property
            // when the window is mapped. They never manage override-redirect pop-ups.
            if params.kind != WindowKind::PopUp {
                match params.window_bounds {
                    WindowBounds::Windowed(_) => {}
                    WindowBounds::Maximized(_) => initial_state.extend([
                        atoms._NET_WM_STATE_MAXIMIZED_VERT,
                        atoms._NET_WM_STATE_MAXIMIZED_HORZ,
                    ]),
                    WindowBounds::Fullscreen(_) => {
                        initial_state.push(atoms._NET_WM_STATE_FULLSCREEN);
                    }
                }
            }

            if !initial_state.is_empty() {
                check_reply(
                    || "X11 ChangeProperty32 setting the initial window state failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_STATE,
                        xproto::AtomEnum::ATOM,
                        &initial_state,
                    ),
                )?;
            }

            // Window managers offer to kill a window that stops answering pings. They need its
            // host to know that the process ID is one of theirs.
            check_reply(
                || "X11 ChangeProperty for WM_CLIENT_MACHINE failed.",
                xcb.change_property8(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms.WM_CLIENT_MACHINE,
                    xproto::AtomEnum::STRING,
                    std::os::unix::ffi::OsStrExt::as_bytes(&*gethostname::gethostname()),
                ),
            )?;
            check_reply(
                || "X11 ChangeProperty32 setting protocols failed.",
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms.WM_PROTOCOLS,
                    xproto::AtomEnum::ATOM,
                    &[
                        atoms.WM_DELETE_WINDOW,
                        atoms._NET_WM_PING,
                        atoms._NET_WM_SYNC_REQUEST,
                    ],
                ),
            )?;

            get_reply(
                || "X11 sync protocol initialize failed.",
                sync::initialize(xcb, 3, 1),
            )?;
            let sync_request_counter = xcb.generate_id()?;
            check_reply(
                || "X11 sync CreateCounter failed.",
                sync::create_counter(xcb, sync_request_counter, sync::Int64 { lo: 0, hi: 0 }),
            )?;

            check_reply(
                || "X11 ChangeProperty32 setting sync request counter failed.",
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms._NET_WM_SYNC_REQUEST_COUNTER,
                    xproto::AtomEnum::CARDINAL,
                    &[sync_request_counter],
                ),
            )?;

            let mut xi_event_mask = xinput::XIEventMask::MOTION
                | xinput::XIEventMask::BUTTON_PRESS
                | xinput::XIEventMask::BUTTON_RELEASE
                | xinput::XIEventMask::ENTER
                | xinput::XIEventMask::LEAVE;
            if supports_xinput_gestures {
                // x11rb 0.13 doesn't define XIEventMask constants for gesture
                // events, so we construct them from the event opcodes (each
                // XInput event type N maps to mask bit N).
                xi_event_mask |=
                    xinput::XIEventMask::from(1u32 << xinput::GESTURE_PINCH_BEGIN_EVENT)
                        | xinput::XIEventMask::from(1u32 << xinput::GESTURE_PINCH_UPDATE_EVENT)
                        | xinput::XIEventMask::from(1u32 << xinput::GESTURE_PINCH_END_EVENT);
            }
            if supports_xinput_touch {
                xi_event_mask |= xinput::XIEventMask::TOUCH_BEGIN
                    | xinput::XIEventMask::TOUCH_UPDATE
                    | xinput::XIEventMask::TOUCH_END;
            }
            check_reply(
                || "X11 XiSelectEvents failed.",
                xcb.xinput_xi_select_events(
                    x_window,
                    &[xinput::EventMask {
                        deviceid: XINPUT_ALL_DEVICE_GROUPS,
                        mask: vec![xi_event_mask],
                    }],
                ),
            )?;

            check_reply(
                || "X11 XiSelectEvents for device changes failed.",
                xcb.xinput_xi_select_events(
                    x_window,
                    &[xinput::EventMask {
                        deviceid: XINPUT_ALL_DEVICES,
                        mask: vec![
                            xinput::XIEventMask::HIERARCHY | xinput::XIEventMask::DEVICE_CHANGED,
                        ],
                    }],
                ),
            )?;

            xcb_flush(xcb);

            let mut renderer = {
                let raw_window = RawWindow {
                    connection: as_raw_xcb_connection::AsRawXcbConnection::as_raw_xcb_connection(
                        renderer_xcb,
                    ) as *mut _,
                    screen_id: x_screen_index,
                    window_id: x_window,
                    visual_id: visual.id,
                };
                let config = WgpuSurfaceConfig {
                    // Note: this has to be done after the GPU init, or otherwise
                    // the sizes are immediately invalidated.
                    size: render_extent(xcb.get_geometry(x_window))?,
                    // We set it to transparent by default, even if we have client-side
                    // decorations, since an app requests those after it opened the window.
                    // If the window appearance changes, then the renderer will get updated
                    // too
                    transparent: false,
                    preferred_present_mode: None,
                };
                Renderer::new(
                    &renderer_context,
                    &raw_window,
                    config,
                    compositor_gpu,
                    || X11CpuSurface::new(xcb, x_window, visual.id),
                )?
            };

            renderer.set_subpixel_layout(is_bgr);

            // Set max window size hints based on the GPU's maximum texture dimension.
            // This prevents the window from being resized larger than what the GPU can render.
            let max_texture_size = renderer.max_texture_size();
            let mut size_hints = WmSizeHints::new();
            if let Some(size) = params.window_min_size {
                size_hints.min_size = Some(min_size_hint(size, scale_factor));
            }
            size_hints.max_size = Some((max_texture_size as i32, max_texture_size as i32));
            let fixed_size = (!params.is_resizable).then_some(bounds.size);
            // Window managers may refuse to maximize a window that has a fixed size.
            if let Some(size) = fixed_size
                && matches!(params.window_bounds, WindowBounds::Windowed(_))
            {
                let size = X11WindowStatePtr::size_limit(size);
                size_hints.min_size = Some(size);
                size_hints.max_size = Some(size);
            }
            check_reply(
                || {
                    format!(
                        "X11 change of WM_SIZE_HINTS failed. max_size: {:?}",
                        max_texture_size
                    )
                },
                size_hints.set_normal_hints(xcb, x_window),
            )?;

            if let Some(image) = params.icon {
                // https://specifications.freedesktop.org/wm-spec/1.4/ar01s05.html#id-1.6.13
                let property_size = 2 + image.pixels().len();
                let mut property_data: Vec<u32> = Vec::with_capacity(property_size);
                property_data.push(image.size().width.0 as u32);
                property_data.push(image.size().height.0 as u32);
                property_data.extend(image.pixels().iter().copied().map(u32::from_le_bytes));

                check_reply(
                    || "X11 ChangeProperty32 for _NET_ICON_NAME failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_ICON,
                        xproto::AtomEnum::CARDINAL,
                        &property_data,
                    ),
                )?;
            }

            let root_bounds = bounds.map(|value| value.0);
            let display =
                X11Display::showing(root_bounds, xcb, atoms, scale_factor, x_screen_index)?;
            let supports_net_moveresize_window = params.kind != WindowKind::PopUp
                && net_moveresize_supported_by_screen
                    .get(x_screen_index)
                    .copied()
                    .unwrap_or(false);

            Ok(Self {
                title: title.unwrap_or_default().to_string(),
                parent,
                children: FxHashSet::default(),
                client,
                executor,
                display: Rc::new(display),
                fixed_size: fixed_size.map(|size| (size.to_pixels(scale_factor), scale_factor)),
                was_restored: true,
                size_when_restored: None,
                x_root_window: visual_set.root,
                x_screen_index,
                visual_id: visual.id,
                colormap: owned_colormap,
                bounds: bounds.to_pixels(scale_factor),
                restore_bounds: bounds.to_pixels(scale_factor),
                has_normal_bounds: true,
                scale_factor,
                common: WindowState::new(Some(renderer), WindowVisibility::Hidden),
                atoms: *atoms,
                composed_text: Default::default(),
                ime_content_check_scheduled: false,
                wm_state: WmState::default(),
                is_mapped: false,
                hidden_until_activated: !params.show,
                override_redirect: params.kind == WindowKind::PopUp,
                appearance,
                handle,
                opaque_region: None,
                client_side_decorations_supported,
                requested_decorations: None,
                supports_net_moveresize_window,
                is_movable: params.is_movable,
                is_resizable: params.is_resizable,
                is_minimizable: params.is_minimizable,
                decorations: WindowDecorations::Server,
                client_inset: px(0.),
                last_insets: [0, 0, 0, 0],
                min_size: params.window_min_size,
                input_region: None,
                blur_region: None,
                edge_constraints: None,
                counter_id: sync_request_counter,
                last_sync_counter: None,
                sync_counter_after_frame: None,
            })
        });

        if setup_result.is_err() {
            check_reply(
                || "X11 DestroyWindow failed while cleaning it up after setup failure.",
                xcb.destroy_window(x_window),
            )?;
            xcb_flush(xcb);
        }

        setup_result
    }

    fn content_size(&self) -> Size<Pixels> {
        self.bounds.size
    }
}

/// The value of `_MOTIF_WM_HINTS`: flags, functions, decorations, input mode and status.
///
/// https://github.com/rust-windowing/winit/blob/master/src/platform_impl/linux/x11/util/hint.rs#L53-L87
fn motif_hints(decorations: WindowDecorations, is_movable: bool, is_minimizable: bool) -> [u32; 5] {
    const HINTS_FUNCTIONS: u32 = 1 << 0;
    const HINTS_DECORATIONS: u32 = 1 << 1;
    const FUNCTION_RESIZE: u32 = 1 << 1;
    const FUNCTION_MOVE: u32 = 1 << 2;
    const FUNCTION_MINIMIZE: u32 = 1 << 3;
    const FUNCTION_MAXIMIZE: u32 = 1 << 4;
    const FUNCTION_CLOSE: u32 = 1 << 5;

    let mut flags = HINTS_DECORATIONS;
    let mut functions = 0;
    // Without the functions, the window manager offers all of them.
    if !is_movable || !is_minimizable {
        flags |= HINTS_FUNCTIONS;
        functions = FUNCTION_RESIZE | FUNCTION_MAXIMIZE | FUNCTION_CLOSE;
        if is_movable {
            functions |= FUNCTION_MOVE;
        }
        if is_minimizable {
            functions |= FUNCTION_MINIMIZE;
        }
    }
    let decorations = match decorations {
        WindowDecorations::Server => 1,
        WindowDecorations::Client => 0,
    };
    [flags, functions, decorations, 0, 0]
}

pub(crate) struct X11Window(pub(super) X11WindowStatePtr);

impl Drop for X11Window {
    fn drop(&mut self) {
        let mut state = self.0.state.borrow_mut();

        if let Some(parent) = state.parent.as_ref() {
            parent.state.borrow_mut().children.remove(&self.0.x_window);
        }

        // The renderer's GPU objects use the X connection, and a display mode switch closes the
        // connection once no window is left in the client's window map, so both go now.
        state.common.drop_renderer();
        // The window can be dropped during the frame that its window manager waits for.
        state.sync_counter_after_frame.take();
        // A dialog that was opened from this window keeps the state alive.
        state.common.a11y.clear();

        maybe!({
            check_reply(
                || "X11 DestroyWindow failure.",
                self.0.xcb.destroy_window(self.0.x_window),
            )?;
            check_reply(
                || "X11 sync DestroyCounter failed.",
                sync::destroy_counter(&self.0.xcb, state.counter_id),
            )?;
            if let Some(colormap) = state.colormap {
                check_reply(
                    || "X11 FreeColormap failed.",
                    self.0.xcb.free_colormap(colormap),
                )?;
            }
            xcb_flush(&self.0.xcb);

            anyhow::Ok(())
        })
        .log_err();
        let client = state.client.clone();
        let executor = state.executor.clone();
        drop(state);

        client.drop_window(self.0.x_window);
        let this_ptr = self.0.clone();
        executor.spawn(async move { this_ptr.close() }).detach();
    }
}

enum WmHintPropertyState {
    Add = 1,
    Toggle = 2,
}

fn moveresize_data(pointer: xproto::QueryPointerReply, flag: u32) -> [u32; 5] {
    let button = if pointer.mask.contains(xproto::KeyButMask::BUTTON1) {
        1
    } else if pointer.mask.contains(xproto::KeyButMask::BUTTON2) {
        2
    } else if pointer.mask.contains(xproto::KeyButMask::BUTTON3) {
        3
    } else {
        0
    };
    const SOURCE_APPLICATION: u32 = 1;
    [
        pointer.root_x as u32,
        pointer.root_y as u32,
        flag,
        button,
        SOURCE_APPLICATION,
    ]
}

#[test]
fn moveresize_reports_pointer_button_and_application_source() {
    use xproto::KeyButMask;

    for (mask, button) in [
        (KeyButMask::default(), 0),
        (KeyButMask::BUTTON1 | KeyButMask::SHIFT, 1),
        (KeyButMask::BUTTON2, 2),
        (KeyButMask::BUTTON3, 3),
    ] {
        let pointer = xproto::QueryPointerReply {
            root_x: 10,
            root_y: 20,
            mask,
            ..Default::default()
        };
        assert_eq!(moveresize_data(pointer, 8), [10, 20, 8, button, 1]);
    }
}

impl X11Window {
    pub(crate) fn new(
        handle: AnyWindowHandle,
        client: X11ClientStatePtr,
        executor: ForegroundExecutor,
        loop_handle: LoopHandle<'static, ()>,
        renderer_context: RendererContext,
        compositor_gpu: Option<CompositorGpuHint>,
        params: WindowParams,
        xcb: &Rc<XCBConnection>,
        renderer_xcb: &Rc<XCBConnection>,
        client_side_decorations_supported: bool,
        net_moveresize_supported_by_screen: &[bool],
        x_main_screen_index: usize,
        x_window: xproto::Window,
        atoms: &XcbAtoms,
        scale_factor: f32,
        appearance: WindowAppearance,
        parent_window: Option<X11WindowStatePtr>,
        supports_xinput_gestures: bool,
        supports_xinput_touch: bool,
        is_bgr: bool,
    ) -> anyhow::Result<Self> {
        let ptr = X11WindowStatePtr {
            state: Rc::new(RefCell::new(X11WindowState::new(
                handle,
                client.clone(),
                executor,
                renderer_context,
                compositor_gpu,
                params,
                xcb,
                renderer_xcb,
                client_side_decorations_supported,
                net_moveresize_supported_by_screen,
                x_main_screen_index,
                x_window,
                atoms,
                scale_factor,
                appearance,
                parent_window,
                supports_xinput_gestures,
                supports_xinput_touch,
                is_bgr,
            )?)),
            events: Rc::default(),
            next_frame: Rc::new(Cell::new(NextFrame::Unscheduled)),
            client,
            loop_handle,
            xcb: xcb.clone(),
            renderer_xcb: renderer_xcb.clone(),
            x_window,
        };

        let state = ptr.state.borrow_mut();
        ptr.set_wm_properties(state)?;

        // The parent ignores input while a dialog is open, so only add one that opened.
        if let Some(parent) = &ptr.state.borrow().parent {
            parent.add_child(x_window);
        }
        // Nobody sees the window until it is mapped, which can be much later.
        ptr.keep_buffers_while(WindowVisibility::Hidden, &mut ptr.state.borrow_mut());

        Ok(Self(ptr))
    }

    fn set_wm_hints<C: Display + Send + Sync + 'static, F: FnOnce() -> C>(
        &self,
        failure_context: F,
        wm_hint_property_state: WmHintPropertyState,
        prop1: u32,
        prop2: u32,
    ) -> anyhow::Result<()> {
        let state = self.0.state.borrow();
        if state.hidden_until_activated && !state.override_redirect {
            return self.0.change_initial_state(
                &state.atoms,
                wm_hint_property_state,
                [prop1, prop2],
            );
        }
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms._NET_WM_STATE,
            [wm_hint_property_state as u32, prop1, prop2, 1, 0],
        );
        check_reply(
            failure_context,
            self.send_wm_event(state.x_root_window, message),
        )?;
        xcb_flush(&self.0.xcb);
        Ok(())
    }

    fn send_wm_event(
        &self,
        root: xproto::Window,
        message: ClientMessageEvent,
    ) -> Result<VoidCookie<'_, Rc<XCBConnection>>, ConnectionError> {
        self.0.xcb.send_event(
            false,
            root,
            xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
            message,
        )
    }

    fn get_root_position(
        &self,
        position: Point<Pixels>,
    ) -> anyhow::Result<TranslateCoordinatesReply> {
        let state = self.0.state.borrow();
        get_reply(
            || "X11 TranslateCoordinates failed.",
            self.0.xcb.translate_coordinates(
                self.0.x_window,
                state.x_root_window,
                (f32::from(position.x) * state.scale_factor) as i16,
                (f32::from(position.y) * state.scale_factor) as i16,
            ),
        )
    }

    fn send_moveresize(&self, flag: u32) -> anyhow::Result<()> {
        let state = self.0.state.borrow();

        check_reply(
            || "X11 UngrabPointer before move/resize of window failed.",
            self.0.xcb.ungrab_pointer(x11rb::CURRENT_TIME),
        )?;

        let pointer = get_reply(
            || "X11 QueryPointer before move/resize of window failed.",
            self.0.xcb.query_pointer(self.0.x_window),
        )?;
        // Without a button to release, the window would follow the pointer until the next click.
        let buttons =
            xproto::KeyButMask::BUTTON1 | xproto::KeyButMask::BUTTON2 | xproto::KeyButMask::BUTTON3;
        if !pointer.mask.intersects(buttons) {
            return Ok(());
        }
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms._NET_WM_MOVERESIZE,
            moveresize_data(pointer, flag),
        );
        check_reply(
            || "X11 SendEvent to move/resize window failed.",
            self.send_wm_event(state.x_root_window, message),
        )?;

        xcb_flush(&self.0.xcb);
        Ok(())
    }

    fn apply_input_region(&self, region: InputRegion, scale_factor: f32) {
        let scaled = region.scaled_bounds(scale_factor);
        self.0.state.borrow_mut().input_region =
            region.is_restricted().then_some((region, scale_factor));
        let xcb = self.0.xcb.as_ref();
        let window = self.0.x_window;
        let request = match scaled {
            None => shape::mask(
                xcb,
                shape::SO::SET,
                shape::SK::INPUT,
                window,
                0,
                0,
                x11rb::NONE,
            ),
            Some(bounds) => {
                let rectangles = bounds
                    .into_iter()
                    .map(|rect| {
                        Ok(xproto::Rectangle {
                            x: rect.origin.x.0.try_into()?,
                            y: rect.origin.y.0.try_into()?,
                            width: rect.size.width.0.try_into()?,
                            height: rect.size.height.0.try_into()?,
                        })
                    })
                    .collect::<Result<Vec<_>, std::num::TryFromIntError>>();
                let Some(rectangles) = rectangles
                    .context("input region exceeds X11 coordinate limits")
                    .log_err()
                else {
                    return;
                };
                shape::rectangles(
                    xcb,
                    shape::SO::SET,
                    shape::SK::INPUT,
                    xproto::ClipOrdering::UNSORTED,
                    window,
                    0,
                    0,
                    &rectangles,
                )
            }
        };
        check_reply(|| "X11 setting the window input shape failed", request).log_err();
    }
}

impl std::ops::Deref for X11WindowStatePtr {
    type Target = WindowEvents;

    fn deref(&self) -> &Self::Target {
        &self.events
    }
}

impl X11WindowStatePtr {
    crate::linux::window::window_methods!();

    pub(crate) fn should_close(&self) -> bool {
        self.callbacks
            .should_close
            .with(|callback| callback())
            .unwrap_or(true)
    }

    pub(crate) fn property_notify(&self, event: xproto::PropertyNotifyEvent) -> anyhow::Result<()> {
        let state = self.state.borrow_mut();
        if event.atom == state.atoms._NET_WM_STATE {
            let was_fullscreen = state.wm_state.fullscreen;
            let was_vertical = state.wm_state.maximized_vertical;
            let was_horizontal = state.wm_state.maximized_horizontal;
            self.set_wm_properties(state)?;
            self.update_client_inset(&mut self.state.borrow_mut());
            if self.state.borrow().wm_state.fullscreen != was_fullscreen {
                self.notify_resize();
            }
            // The app draws other decorations at tiled edges, even if the size stays the same.
            let mut state = self.state.borrow_mut();
            if state.wm_state.maximized_vertical != was_vertical
                || state.wm_state.maximized_horizontal != was_horizontal
            {
                state.common.redraw_requested = true;
                self.schedule_frame();
            }
        } else if event.atom == state.atoms._GTK_EDGE_CONSTRAINTS {
            self.set_edge_constraints(state)?;
        }
        Ok(())
    }

    fn set_edge_constraints(
        &self,
        mut state: std::cell::RefMut<X11WindowState>,
    ) -> anyhow::Result<()> {
        let reply = get_reply(
            || "X11 GetProperty for _GTK_EDGE_CONSTRAINTS failed.",
            self.xcb.get_property(
                false,
                self.x_window,
                state.atoms._GTK_EDGE_CONSTRAINTS,
                xproto::AtomEnum::CARDINAL,
                0,
                4,
            ),
        )?;

        if let Some(edges) = EdgeConstraints::from_reply(&reply) {
            if state.edge_constraints != edges {
                state.edge_constraints = edges;
                self.update_client_inset(&mut state);
                state.common.redraw_requested = true;
                self.schedule_frame();
            }
        } else {
            log::error!("Failed to parse GTK_EDGE_CONSTRAINTS");
        }

        Ok(())
    }

    fn request_wm_state(&self, atoms: &XcbAtoms) -> WmStateRequest<'_> {
        self.xcb.get_property(
            false,
            self.x_window,
            atoms._NET_WM_STATE,
            xproto::AtomEnum::ATOM,
            0,
            u32::MAX,
        )
    }

    fn read_wm_state(request: WmStateRequest, atoms: &XcbAtoms) -> anyhow::Result<WmState> {
        let reply = get_reply(|| "X11 GetProperty for _NET_WM_STATE failed.", request)?;
        let values = reply
            .value
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        Ok(WmState::from_atoms(atoms, values))
    }

    /// Changes the state that a hidden window opens in. Window managers ignore state requests
    /// for unmapped windows and read the property when the window is mapped.
    fn change_initial_state(
        &self,
        atoms: &XcbAtoms,
        change: WmHintPropertyState,
        changed: [xproto::Atom; 2],
    ) -> anyhow::Result<()> {
        let reply = get_reply(
            || "X11 GetProperty for _NET_WM_STATE failed.",
            self.request_wm_state(atoms),
        )?;
        let mut states: Vec<xproto::Atom> = reply.value32().into_iter().flatten().collect();
        let changed = || changed.into_iter().filter(|atom| *atom != x11rb::NONE);
        let remove = matches!(change, WmHintPropertyState::Toggle)
            && changed().all(|atom| states.contains(&atom));
        states.retain(|state| changed().all(|atom| atom != *state));
        if !remove {
            states.extend(changed());
        }
        check_reply(
            || "X11 ChangeProperty32 changing the initial window state failed.",
            self.xcb.change_property32(
                xproto::PropMode::REPLACE,
                self.x_window,
                atoms._NET_WM_STATE,
                xproto::AtomEnum::ATOM,
                &states,
            ),
        )
    }

    fn set_wm_properties(
        &self,
        mut state: std::cell::RefMut<X11WindowState>,
    ) -> anyhow::Result<()> {
        let wm_state = Self::read_wm_state(self.request_wm_state(&state.atoms), &state.atoms)?;
        let was_maximized = state.wm_state.is_maximized();
        state.wm_state = wm_state;

        // Maximized changes without a geometry change get no ConfigureNotify, so report them as a move.
        let maximized_changed = state.wm_state.is_maximized() != was_maximized;
        self.fix_size_if_restored(&mut state);
        drop(state);
        if maximized_changed {
            self.callbacks.moved.with(|callback| callback());
        }

        Ok(())
    }

    /// Fixes the size of a window that the user can't resize once it is no longer maximized
    /// or fullscreen.
    fn fix_size_if_restored(&self, state: &mut X11WindowState) {
        let restored = !state.wm_state.fullscreen && !state.wm_state.is_maximized();
        if restored
            && !state.was_restored
            && let Some((size, _)) = state.fixed_size
        {
            self.fix_size(state, size);
        }
        if restored && let Some(size) = state.size_when_restored.take() {
            self.request_size(size.to_device_pixels(state.scale_factor));
        }
        state.was_restored = restored;
    }

    /// Lets the window manager give a window that the user can't resize only this size.
    fn fix_size(&self, state: &mut X11WindowState, size: Size<Pixels>) {
        if state.fixed_size.is_some() {
            state.fixed_size = Some((size, state.scale_factor));
            self.set_only_size(Some(size.to_device_pixels(state.scale_factor)));
        }
    }

    /// Keeps the logical size of a window that the user can't resize when the scale factor
    /// changes. Its old limits would keep the window manager from resizing it.
    fn fix_size_after_scale_change(&self) {
        let mut state = self.state.borrow_mut();
        let Some((size, fixed_with)) = state.fixed_size else {
            return;
        };
        if fixed_with == state.scale_factor || !state.was_restored {
            return;
        }
        self.fix_size(&mut state, size);
        self.request_size(size.to_device_pixels(state.scale_factor));
    }

    /// Asks for this size after a change of the scale factor.
    fn request_size(&self, size: Size<DevicePixels>) {
        let (width, height) = Self::size_limit(size);
        let size = xproto::ConfigureWindowAux::new()
            .width(width as u32)
            .height(height as u32);
        check_reply(
            || "X11 ConfigureWindow failed after a change of the scale factor.",
            self.xcb.configure_window(self.x_window, &size),
        )
        .log_err();
    }

    fn size_limit(size: Size<DevicePixels>) -> (i32, i32) {
        (size.width.0.max(1), size.height.0.max(1))
    }

    /// Lets the window have only this size, or any size.
    fn set_only_size(&self, size: Option<Size<DevicePixels>>) {
        maybe!({
            let mut size_hints = WmSizeHints::get_normal_hints(&self.xcb, self.x_window)?
                .reply()?
                .unwrap_or_default();
            size_hints.min_size = size.map(Self::size_limit);
            size_hints.max_size = size_hints.min_size;
            check_reply(
                || "X11 change of WM_NORMAL_HINTS failed.",
                size_hints.set_normal_hints(&self.xcb, self.x_window),
            )
        })
        .log_err();
    }

    /// Asks the window manager to place the window here when it is mapped.
    fn set_position_hint(&self, x: i32, y: i32) -> anyhow::Result<()> {
        let xcb = self.xcb.as_ref();
        let mut hints = WmSizeHints::get_normal_hints(xcb, self.x_window)?
            .reply()?
            .unwrap_or_default();
        hints.position = Some((WmSizeHintsSpecification::ProgramSpecified, x, y));
        hints.win_gravity = Some(xproto::Gravity::STATIC);
        check_reply(
            || "X11 setting the initial position in WM_NORMAL_HINTS failed.",
            hints.set_normal_hints(xcb, self.x_window),
        )
    }

    pub(crate) fn add_child(&self, child: xproto::Window) {
        let mut state = self.state.borrow_mut();
        state.children.insert(child);
    }

    /// Spares the compositor from drawing what an opaque window hides. Every window has an alpha
    /// channel, so the compositor can't tell by itself.
    fn update_opaque_region(&self, state: &mut X11WindowState) {
        let size = state.bounds.size.to_device_pixels(state.scale_factor);
        let region = opaque_region(size, state.common.background_appearance, state.decorations);
        if state.opaque_region == region {
            return;
        }
        let property = state.atoms._NET_WM_OPAQUE_REGION;
        let request = match &region {
            Some(region) => self.xcb.change_property32(
                xproto::PropMode::REPLACE,
                self.x_window,
                property,
                xproto::AtomEnum::CARDINAL,
                region,
            ),
            None => self.xcb.delete_property(self.x_window, property),
        };
        check_reply(|| "X11 update of the opaque region failed.", request).log_err();
        state.opaque_region = region;
    }

    pub(crate) fn is_blocked(&self) -> bool {
        let state = self.state.borrow();
        !state.children.is_empty()
    }

    pub(super) fn wake_gpu_recovery(&self) {
        if self.needs_gpu_recovery() {
            self.request_redraw();
        }
    }

    pub(crate) fn close(&self) {
        let state = self.state.borrow();
        let client = state.client.clone();
        let children = state.children.clone();
        drop(state);

        if let Some(client) = client.get_client() {
            for child in children {
                if let Some(child_window) = client.get_window(child) {
                    child_window.close();
                }
            }
        }

        self.events.close();
    }

    /// Tells the window manager that this window still handles its events.
    pub(crate) fn answer_ping(&self, ping: ClientMessageEvent) {
        let root = self.state.borrow().x_root_window;
        check_reply(
            || "X11 SendEvent to answer a ping failed.",
            self.xcb.send_event(
                false,
                root,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                ClientMessageEvent::new(32, root, ping.type_, ping.data),
            ),
        )
        .log_err();
    }

    /// Asks the window manager to focus this window, and to restore it if it is minimized.
    pub(crate) fn request_activation(&self) {
        let (root, message_type) = {
            let state = self.state.borrow();
            (state.x_root_window, state.atoms._NET_ACTIVE_WINDOW)
        };
        let data = [1, xproto::Time::CURRENT_TIME.into(), 0, 0, 0];
        check_reply(
            || "X11 SendEvent to activate a window failed.",
            self.xcb.send_event(
                false,
                root,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                ClientMessageEvent::new(32, self.x_window, message_type, data),
            ),
        )
        .log_err();
    }

    /// Sends `_GTK_FRAME_EXTENTS` and updates the blur region for the current inset and scale.
    fn update_client_inset(&self, state: &mut X11WindowState) {
        let insets = client_insets(
            state.client_inset,
            state.scale_factor,
            &state.wm_state,
            state.edge_constraints.as_ref(),
        );
        if state.last_insets != insets {
            state.last_insets = insets;

            check_reply(
                || "X11 ChangeProperty for _GTK_FRAME_EXTENTS failed.",
                self.xcb.change_property(
                    xproto::PropMode::REPLACE,
                    self.x_window,
                    state.atoms._GTK_FRAME_EXTENTS,
                    xproto::AtomEnum::CARDINAL,
                    size_of::<u32>() as u8 * 8,
                    4,
                    bytemuck::cast_slice::<u32, u8>(&insets),
                ),
            )
            .log_err();
        }
        self.update_blur_region(state);
    }

    /// Tells KWin where to blur what is behind the window.
    fn update_blur_region(&self, state: &mut X11WindowState) {
        let blurred = state.common.background_appearance == WindowBackgroundAppearance::Blurred;
        let region = blurred.then(|| {
            let size = state.bounds.size.to_device_pixels(state.scale_factor);
            blur_region(size.map(|length| length.0 as u32), state.last_insets)
        });
        if state.blur_region == region {
            return;
        }
        let property = state.atoms._KDE_NET_WM_BLUR_BEHIND_REGION;
        let request = match &region {
            Some(region) => self.xcb.change_property32(
                xproto::PropMode::REPLACE,
                self.x_window,
                property,
                xproto::AtomEnum::CARDINAL,
                region,
            ),
            None => self.xcb.delete_property(self.x_window, property),
        };
        check_reply(|| "X11 update of the blur region failed.", request).log_err();
        state.blur_region = region;
    }

    /// Refreshes the window at the next tick of its refresh loop, or at once when the loop has
    /// stopped.
    fn schedule_frame(&self) {
        if self.next_frame.replace(NextFrame::Scheduled) != NextFrame::LoopStopped {
            return;
        }
        // The client can be borrowed here, so the event loop restarts the refresh loop.
        let (client, x_window) = (self.client.clone(), self.x_window);
        self.loop_handle
            .insert_source(Timer::immediate(), move |_, (), _| {
                if let Some(client) = client.get_client() {
                    client.0.borrow_mut().update_refresh_loop(x_window);
                }
                TimeoutAction::Drop
            })
            .map_err(|err| err.error)
            .log_err();
    }

    /// Whether a frame was scheduled since the last call. When not, the refresh loop has to stop.
    pub(super) fn take_scheduled_frame(&self) -> bool {
        let is_scheduled = self.next_frame.get() == NextFrame::Scheduled;
        self.next_frame.set(if is_scheduled {
            NextFrame::Unscheduled
        } else {
            NextFrame::LoopStopped
        });
        is_scheduled
    }

    /// Calls `update` if the window is drawn on the processor.
    pub(super) fn update_cpu_surface(&self, update: impl FnOnce(&mut X11CpuSurface)) {
        let mut state = self.state.borrow_mut();
        if let Some(surface) = state
            .common
            .renderer
            .as_mut()
            .and_then(Renderer::cpu_surface)
        {
            update(surface);
        }
    }

    pub(crate) fn refresh(&self, mut request_frame_options: RequestFrameOptions) {
        // An Expose can arrive before the window manager clears _NET_WM_STATE_HIDDEN.
        if !self.state.borrow().common.visibility.is_visible() {
            self.request_redraw();
            return;
        }
        self.callbacks.request_frame.with(|callback| {
            // Expose events can present a frame before the refresh timer runs, so every frame
            // request must honor a pending redraw: after device recovery, when the renderer needs
            // one, or after a setting that changes what text paints.
            request_frame_options.force_render |=
                std::mem::take(&mut self.state.borrow_mut().common.redraw_requested);
            callback(request_frame_options);
        });
        self.answer_sync_request(&mut self.state.borrow_mut());
    }

    /// Lets the window manager show the last size it set, and send the next one.
    fn answer_sync_request(&self, state: &mut X11WindowState) {
        if let Some(value) = state.sync_counter_after_frame.take() {
            check_reply(
                || "X11 sync SetCounter failed.",
                sync::set_counter(&self.xcb, state.counter_id, value),
            )
            .log_err();
        }
    }

    /// The focused element if it takes composed text. A list or a password field does not.
    pub(crate) fn ime_focus(&self) -> Option<gpui::FocusId> {
        self.callbacks
            .input_handler
            .query(|input_handler| {
                let accepts_text_input = input_handler.query_accepts_text_input();
                input_handler.focus_id().filter(|_| accepts_text_input)
            })
            .flatten()
    }

    fn schedule_ime_content_check(&self) {
        if !self
            .client
            .get_client()
            .is_some_and(|client| client.is_composing_for_window(self.x_window))
        {
            return;
        }
        let executor = {
            let mut state = self.state.borrow_mut();
            if std::mem::replace(&mut state.ime_content_check_scheduled, true) {
                return;
            }
            state.executor.clone()
        };
        let (client, x_window) = (self.client.clone(), self.x_window);
        executor
            .spawn(async move {
                let Some(client) = client.get_client() else {
                    return;
                };
                let Some(window) = client.get_window(x_window) else {
                    return;
                };
                window.state.borrow_mut().ime_content_check_scheduled = false;
                if client.is_composing_for_window(x_window) && !window.is_marked() {
                    client.end_ime_on_content_changed(&window);
                }
            })
            .detach();
    }

    /// Call this when a composition ends without the input method, which can still send its text.
    /// That copy is ignored.
    pub(crate) fn keep_composed_text(&self) {
        self.state.borrow_mut().composed_text.keep();
    }

    /// Ends a composition in a window that loses the keyboard. The cursor goes behind its text,
    /// which can have it in front, as in the Pinyin of fcitx 5.
    pub(crate) fn commit_composed_text(&self) {
        let is_marked = self.is_marked();
        let text = self.state.borrow_mut().composed_text.commit();
        let ime = match text {
            Some(text) if is_marked => ImeInput::InsertText(text),
            _ => ImeInput::UnmarkText,
        };
        self.callbacks
            .input_handler
            .with(|input_handler| ime.dispatch(input_handler));
    }

    /// Call this when the input method is gone. Then no copy of a composition can follow.
    pub(crate) fn forget_composed_text(&self) {
        self.state.borrow_mut().composed_text = Default::default();
    }

    pub(crate) fn handle_ime(&self, ime: ImeInput) {
        if self.state.borrow_mut().composed_text.is_copy(&ime) {
            return;
        }
        self.events.handle_ime(ime, self.is_blocked());
    }

    /// The window's area in device pixels of the root window.
    pub(crate) fn root_bounds(&self) -> Bounds<i32> {
        let state = self.state.borrow();
        state
            .bounds
            .map(|value| (f32::from(value) * state.scale_factor).round() as i32)
    }

    /// Finds the display that now shows most of the window and lets GPUI check for a change.
    pub(crate) fn update_display(&self) {
        let window = self.root_bounds();
        let mut state = self.state.borrow_mut();
        let display = X11Display::showing(
            window,
            &self.xcb,
            &state.atoms,
            state.scale_factor,
            state.x_screen_index,
        );
        let Some(display) = display.log_err() else {
            return;
        };
        state.display = Rc::new(display);
        drop(state);

        self.callbacks.display_changed.with(|callback| callback());
    }

    pub(crate) fn get_ime_area(&self) -> Option<Bounds<ScaledPixels>> {
        let scale_factor = self.state.borrow().scale_factor;
        self.callbacks
            .input_handler
            .query(PlatformInputHandler::ime_candidate_bounds)
            .flatten()
            .map(|bounds| bounds.scale(scale_factor))
    }

    pub(crate) fn set_bounds(&self, bounds: Bounds<i32>, is_synthetic: bool) -> anyhow::Result<()> {
        let (did_move, is_resize, is_off_display, content_size, scale_factor) = {
            let mut state = self.state.borrow_mut();
            // Real events are parent-relative. Queue all requests before waiting for a reply.
            let translation = (!is_synthetic).then(|| {
                self.xcb
                    .translate_coordinates(self.x_window, state.x_root_window, 0, 0)
            });
            let geometry = self.xcb.get_geometry(self.x_window);
            // The window manager can change the geometry before the PropertyNotify for
            // the new state arrives, so ask for the state now.
            let wm_state = self.request_wm_state(&state.atoms);
            let bounds = configure_bounds(
                bounds,
                translation.map(|cookie| get_reply(|| "X11 TranslateCoordinates failed.", cookie)),
                state.bounds.origin,
                state.scale_factor,
            );
            let is_resize = bounds.size != state.bounds.size;
            let did_move = bounds.origin != state.bounds.origin;
            state.bounds = bounds;

            if did_move || is_resize {
                let wm_state = Self::read_wm_state(wm_state, &state.atoms)?;
                let is_normal = wm_state.is_normal();
                // Fluxbox gives a window the bounds of the display before the fullscreen state.
                let covers_display = state.bounds == state.display.bounds();
                // Openbox first moves a window that leaves fullscreen, and gives it another size
                // or maximizes it again after that.
                if is_normal && !covers_display && (is_resize || state.has_normal_bounds) {
                    state.restore_bounds = state.bounds;
                }
                state.has_normal_bounds = is_normal;
            }

            let gpu_size = render_extent(geometry)?;
            if let Some(renderer) = &mut state.common.renderer {
                renderer.update_drawable_size(gpu_size);
            }
            let result = (
                did_move,
                is_resize,
                (did_move || is_resize) && !bounds.is_contained_within(&state.display.bounds()),
                state.content_size(),
                state.scale_factor,
            );
            if let Some(value) = state.last_sync_counter.take() {
                state.sync_counter_after_frame = Some(value);
                if !is_resize || !state.common.visibility.is_visible() {
                    self.answer_sync_request(&mut state);
                }
            }
            result
        };

        if is_off_display {
            self.update_display();
        }
        if is_resize {
            self.update_blur_region(&mut self.state.borrow_mut());
        }
        if is_resize {
            self.callbacks
                .resize
                .with(|callback| callback(content_size, scale_factor));
        } else if did_move {
            self.callbacks.moved.with(|callback| callback());
        }

        Ok(())
    }

    /// Keeps the logical size, as GTK does, and the position on the screen.
    pub(super) fn set_scale_factor(&self, scale_factor: f32) {
        let mut state = self.state.borrow_mut();
        let old_scale_factor = std::mem::replace(&mut state.scale_factor, scale_factor);
        // Window managers apply a new minimum at once, so it must never exceed the size.
        let grows = scale_factor > old_scale_factor;
        if !grows {
            self.update_min_size(&state).log_err();
        }
        if state.wm_state.fullscreen || state.wm_state.is_maximized() {
            // The window manager decides the size on the screen, and it stays the same.
            let device_bounds = state.bounds.to_device_pixels(old_scale_factor);
            state.bounds = device_bounds.to_pixels(scale_factor);
            // It returns to the same place on the screen, in its logical size.
            let restored = state.restore_bounds.to_device_pixels(old_scale_factor);
            state.restore_bounds.origin = restored.to_pixels(scale_factor).origin;
            state.size_when_restored = Some(state.restore_bounds.size);
        } else {
            // The logical position changes with the ConfigureNotify that follows.
            self.request_size(state.bounds.size.to_device_pixels(scale_factor));
        }
        if grows {
            self.update_min_size(&state).log_err();
        }
        self.update_client_inset(&mut state);
        drop(state);
        self.update_display();
        self.notify_resize();
    }

    fn update_min_size(&self, state: &X11WindowState) -> anyhow::Result<()> {
        if state.fixed_size.is_some() {
            return Ok(());
        }
        let hints = WmSizeHints::get_normal_hints(&*self.xcb, self.x_window)?.reply()?;
        let mut hints = hints.unwrap_or_default();
        hints.min_size = state
            .min_size
            .map(|size| min_size_hint(size, state.scale_factor));
        check_reply(
            || "X11 change of WM_NORMAL_HINTS failed.",
            hints.set_normal_hints(&*self.xcb, self.x_window),
        )
    }

    fn notify_resize(&self) {
        let (content_size, scale_factor) = {
            let state = self.state.borrow();
            (state.content_size(), state.scale_factor)
        };
        self.fix_size_after_scale_change();
        self.callbacks
            .resize
            .with(|callback| callback(content_size, scale_factor));
    }

    pub(crate) fn set_active(&self, focus: bool) {
        self.state.borrow_mut().common.set_active(focus);
        // The urgency hint has no withdrawal signal of its own; ICCCM leaves that to
        // the client, and focus is the conventional means for the user to zero it.
        if focus {
            set_wm_hints_urgency(&self.xcb, self.x_window, false);
        }
        self.callbacks
            .active_status_change
            .with(|callback| callback(focus));
    }

    pub(crate) fn set_mapped(&self, is_mapped: bool) {
        self.state.borrow_mut().is_mapped = is_mapped;
    }

    pub(super) fn is_hidden_by_wm(&self) -> bool {
        self.state.borrow().wm_state.hidden
    }

    fn keep_buffers_while(&self, visibility: WindowVisibility, state: &mut X11WindowState) {
        let window = self.clone();
        let release = async move {
            window.state.borrow_mut().common.release_buffers();
            // An idle window sends nothing else, and the server frees nothing before it is told.
            for connection in [&window.renderer_xcb, &window.xcb] {
                connection
                    .flush()
                    .map_err(handle_connection_error)
                    .log_err();
            }
        };
        let buffers = &mut state.common.buffer_release;
        buffers.keep_while(visibility.is_visible(), &state.executor, release);
    }

    pub(crate) fn set_visibility(&self, visibility: WindowVisibility) {
        if std::mem::replace(&mut self.state.borrow_mut().common.visibility, visibility)
            == visibility
        {
            return;
        }
        let mut state = self.state.borrow_mut();
        if !visibility.is_visible() {
            self.answer_sync_request(&mut state);
        }
        self.keep_buffers_while(visibility, &mut state);
        drop(state);
        self.callbacks
            .visibility_change
            .with(|callback| callback(visibility));
    }

    pub(crate) fn set_appearance(&mut self, appearance: WindowAppearance) {
        let mut state = self.state.borrow_mut();
        state.appearance = appearance;
        state.update_transparency();
        drop(state);
        self.callbacks
            .appearance_changed
            .with(|callback| callback());
    }

    /// Tells the window manager whether to draw its title bar light or dark, or with `None`, to
    /// draw it as it draws others.
    pub(crate) fn set_theme_variant(&self, appearance: Option<WindowAppearance>) {
        let state = self.state.borrow();
        let property = state.atoms._GTK_THEME_VARIANT;
        let result = match appearance {
            Some(appearance) => {
                let variant: &[u8] = match appearance {
                    WindowAppearance::Dark | WindowAppearance::VibrantDark => b"dark",
                    WindowAppearance::Light | WindowAppearance::VibrantLight => b"light",
                };
                check_reply(
                    || "X11 ChangeProperty for _GTK_THEME_VARIANT failed.",
                    self.xcb.change_property8(
                        xproto::PropMode::REPLACE,
                        self.x_window,
                        property,
                        state.atoms.UTF8_STRING,
                        variant,
                    ),
                )
            }
            None => check_reply(
                || "X11 DeleteProperty for _GTK_THEME_VARIANT failed.",
                self.xcb.delete_property(self.x_window, property),
            ),
        };
        result.log_err();
    }

    /// Gives the window the decorations that the app asked for if they work now, or else those of
    /// the window manager.
    pub(super) fn set_client_side_decorations_supported(&self, supported: bool) {
        let mut state = self.state.borrow_mut();
        state.client_side_decorations_supported = supported;
        let requested = state.requested_decorations;
        drop(state);
        if let Some(requested) = requested {
            self.request_decorations(requested);
        }
    }

    fn request_decorations(&self, mut decorations: gpui::WindowDecorations) {
        let mut state = self.state.borrow_mut();
        state.requested_decorations = Some(decorations);

        if matches!(decorations, gpui::WindowDecorations::Client)
            && !state.client_side_decorations_supported
        {
            log::info!(
                "x11: no compositor present, falling back to server-side window decorations"
            );
            decorations = gpui::WindowDecorations::Server;
        }

        let hints_data = motif_hints(decorations, state.is_movable, state.is_minimizable);

        let success = check_reply(
            || "X11 ChangeProperty for _MOTIF_WM_HINTS failed.",
            self.xcb.change_property(
                xproto::PropMode::REPLACE,
                self.x_window,
                state.atoms._MOTIF_WM_HINTS,
                state.atoms._MOTIF_WM_HINTS,
                size_of::<u32>() as u8 * 8,
                5,
                bytemuck::cast_slice::<u32, u8>(&hints_data),
            ),
        )
        .log_err();

        let Some(()) = success else {
            return;
        };

        if state.decorations != decorations {
            state.decorations = decorations;
            state.update_transparency();
            state.common.redraw_requested = true;
            self.schedule_frame();
        }

        drop(state);
        self.callbacks
            .appearance_changed
            .with(|callback| callback());
    }
}

fn latin1_window_title(title: &str) -> Vec<u8> {
    title
        .chars()
        .map(|character| u8::try_from(character).unwrap_or(b'?'))
        .collect()
}

impl PlatformWindow for X11Window {
    crate::linux::window::platform_window_methods!();

    gpui::if_wayland! {
        fn set_exclusive_zone(&self, _zone: Pixels) {}

        fn set_exclusive_edge(&self, _edge: gpui::layer_shell::Anchor) {}

        fn set_client_corner_radii(&self, _radii: gpui::Corners<Pixels>) {}
    }

    fn is_maximized(&self) -> bool {
        self.0.state.borrow().wm_state.is_maximized()
    }

    fn window_bounds(&self) -> WindowBounds {
        let state = self.0.state.borrow();
        state
            .wm_state
            .window_bounds(state.bounds, state.restore_bounds)
    }

    fn inner_window_bounds(&self) -> WindowBounds {
        let state = self.0.state.borrow();
        let mut bounds = state.bounds;
        let [left, right, top, bottom] = active_insets(
            state.client_inset,
            &state.wm_state,
            state.edge_constraints.as_ref(),
        );

        bounds.origin.x += left;
        bounds.origin.y += top;
        bounds.size.width -= left + right;
        bounds.size.height -= top + bottom;

        // The restored window has its shadow back, unless the window manager decorates it.
        let restore_bounds = match state.decorations {
            WindowDecorations::Client => state.restore_bounds.inset(state.client_inset),
            WindowDecorations::Server => state.restore_bounds,
        };
        state.wm_state.window_bounds(bounds, restore_bounds)
    }

    fn content_size(&self) -> Size<Pixels> {
        // After the wgpu migration, X11WindowState::content_size() returns logical pixels
        // (bounds.size is already divided by scale_factor in set_bounds), so no further
        // division is needed here. This matches the Wayland implementation.
        self.0.state.borrow().content_size()
    }

    fn resize(&mut self, size: Size<Pixels>) {
        let mut state = self.0.state.borrow_mut();
        if state.wm_state.fullscreen || state.wm_state.is_maximized() {
            return;
        }
        self.0.fix_size(&mut state, size);
        let (width, height) = clamp_x11_resize(size, state.scale_factor);
        drop(state);

        check_reply(
            || {
                format!(
                    "X11 ConfigureWindow failed. width: {}, height: {}",
                    width, height
                )
            },
            self.0.xcb.configure_window(
                self.0.x_window,
                &xproto::ConfigureWindowAux::new()
                    .width(width)
                    .height(height),
            ),
        )
        .log_err();
        xcb_flush(&self.0.xcb);
    }

    fn set_initial_position_hint(&self) -> anyhow::Result<()> {
        let origin = {
            let state = self.0.state.borrow();
            state.bounds.to_device_pixels(state.scale_factor).origin
        };
        self.0.set_position_hint(origin.x.0, origin.y.0)
    }

    fn set_bounds(&mut self, bounds: Bounds<Pixels>, _display_id: Option<DisplayId>) {
        let (x, y, width, height, use_ewmh, x_root_window, moveresize_atom) = {
            let state = self.0.state.borrow();
            if state.wm_state.fullscreen || state.wm_state.is_maximized() {
                return;
            }
            let bounds = bounds.to_device_pixels(state.scale_factor);
            (
                bounds.origin.x.0,
                bounds.origin.y.0,
                x11_extent(bounds.size.width.0),
                x11_extent(bounds.size.height.0),
                state.supports_net_moveresize_window && state.is_mapped,
                state.x_root_window,
                state.atoms._NET_MOVERESIZE_WINDOW,
            )
        };
        self.0.fix_size(&mut self.0.state.borrow_mut(), bounds.size);
        if self.0.state.borrow().hidden_until_activated {
            self.0.set_position_hint(x, y).log_err();
        }

        // Prefer `_NET_MOVERESIZE_WINDOW` with `StaticGravity` (10) for mapped,
        // WM-managed windows so EWMH reparenting window managers interpret
        // `(x, y)` as the client window's origin rather than the server-side
        // frame's origin. Fall back to `ConfigureWindow` for override-redirect
        // popups, unmapped windows, or when no EWMH window manager advertises
        // support. Both requests are sent without blocking on a round-trip
        // reply; `ConfigureNotify` delivers the authoritative geometry.
        if use_ewmh {
            const STATIC_GRAVITY: u32 = 10;
            const FLAG_X: u32 = 1 << 8;
            const FLAG_Y: u32 = 1 << 9;
            const FLAG_WIDTH: u32 = 1 << 10;
            const FLAG_HEIGHT: u32 = 1 << 11;
            const SOURCE_APPLICATION: u32 = 1 << 12;
            let flags =
                STATIC_GRAVITY | FLAG_X | FLAG_Y | FLAG_WIDTH | FLAG_HEIGHT | SOURCE_APPLICATION;
            let message = ClientMessageEvent::new(
                32,
                self.0.x_window,
                moveresize_atom,
                [flags, x as u32, y as u32, width, height],
            );
            if let Err(error) = self.send_wm_event(x_root_window, message) {
                log::error!(
                    "X11 _NET_MOVERESIZE_WINDOW failed. x: {x}, y: {y}, width: {width}, height: {height}: {error}"
                );
                return;
            }
        } else if let Err(error) = self.0.xcb.configure_window(
            self.0.x_window,
            &xproto::ConfigureWindowAux::new()
                .x(x)
                .y(y)
                .width(width)
                .height(height),
        ) {
            log::error!(
                "X11 ConfigureWindow failed. x: {x}, y: {y}, width: {width}, height: {height}: {error}"
            );
            return;
        }
        xcb_flush(&self.0.xcb);
    }

    fn set_min_size(&mut self, size: Option<Size<Pixels>>) {
        let mut state = self.0.state.borrow_mut();
        state.min_size = size;
        self.0.update_min_size(&state).log_err();
    }

    fn scale_factor(&self) -> f32 {
        self.0.state.borrow().scale_factor
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(self.0.state.borrow().display.clone())
    }

    fn mouse_position(&self) -> Point<Pixels> {
        get_reply(
            || "X11 QueryPointer failed.",
            self.0.xcb.query_pointer(self.0.x_window),
        )
        .log_err()
        .map_or(Point::new(Pixels::ZERO, Pixels::ZERO), |reply| {
            let scale_factor = self.0.state.borrow().scale_factor;
            Point::new(
                px(reply.win_x as f32 / scale_factor),
                px(reply.win_y as f32 / scale_factor),
            )
        })
    }

    fn modifiers(&self) -> Modifiers {
        self.0
            .state
            .borrow()
            .client
            .0
            .upgrade()
            .map(|ref_cell| ref_cell.borrow().modifiers)
            .unwrap_or_default()
    }

    fn capslock(&self) -> gpui::Capslock {
        self.0
            .state
            .borrow()
            .client
            .0
            .upgrade()
            .map(|ref_cell| ref_cell.borrow().capslock)
            .unwrap_or_default()
    }

    fn text_input_state_changed(&self, change: gpui::TextInputStateChange) {
        match change {
            gpui::TextInputStateChange::FocusLost => {
                self.0.client.end_ime_on_focus_lost(&self.0);
            }
            gpui::TextInputStateChange::ContentChanged => {
                self.0.schedule_ime_content_check();
            }
            gpui::TextInputStateChange::FocusGained
            | gpui::TextInputStateChange::SelectionChanged => {}
        }
    }

    fn activate(&self) {
        let show = std::mem::take(&mut self.0.state.borrow_mut().hidden_until_activated);
        if show {
            check_reply(
                || "X11 MapWindow failed.",
                self.0.xcb.map_window(self.0.x_window),
            )
            .log_err();
        }

        // KWin lets an app in the background take the focus only with the time of a click.
        let activation_token = self.0.state.borrow().client.take_activation_token();
        let time = activation_token
            .and_then(|token| startup_id_time(&token))
            .unwrap_or(x11rb::CURRENT_TIME);
        let data = [1, time, 0, 0, 0];
        let message = xproto::ClientMessageEvent::new(
            32,
            self.0.x_window,
            self.0.state.borrow().atoms._NET_ACTIVE_WINDOW,
            data,
        );
        self.0
            .xcb
            .send_event(
                false,
                self.0.state.borrow().x_root_window,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                message,
            )
            .log_err();
        if self.0.state.borrow().override_redirect {
            check_reply(
                || "X11 SetInputFocus to activate a pop-up failed.",
                self.0.xcb.set_input_focus(
                    xproto::InputFocus::PARENT,
                    self.0.x_window,
                    x11rb::CURRENT_TIME,
                ),
            )
            .log_err();
        }
        xcb_flush(&self.0.xcb);
    }

    fn request_attention(&self) {
        if self.is_active() {
            return;
        }

        set_wm_hints_urgency(&self.0.xcb, self.0.x_window, true);
    }

    fn set_title(&mut self, title: &str) {
        check_reply(
            || "X11 ChangeProperty8 on WM_NAME failed.",
            self.0.xcb.change_property8(
                xproto::PropMode::REPLACE,
                self.0.x_window,
                xproto::AtomEnum::WM_NAME,
                xproto::AtomEnum::STRING,
                &latin1_window_title(title),
            ),
        )
        .log_err();

        let updated = check_reply(
            || "X11 ChangeProperty8 on _NET_WM_NAME failed.",
            self.0.xcb.change_property8(
                xproto::PropMode::REPLACE,
                self.0.x_window,
                self.0.state.borrow().atoms._NET_WM_NAME,
                self.0.state.borrow().atoms.UTF8_STRING,
                title.as_bytes(),
            ),
        )
        .log_err();
        if updated.is_some() {
            title.clone_into(&mut self.0.state.borrow_mut().title);
        }
        xcb_flush(&self.0.xcb);
    }

    fn set_app_id(&mut self, app_id: &str) {
        let mut data = Vec::with_capacity(app_id.len() * 2 + 2);
        data.extend(app_id.bytes()); // instance https://unix.stackexchange.com/a/494170
        data.push(b'\0');
        data.extend(app_id.bytes()); // class
        data.push(b'\0');

        check_reply(
            || "X11 ChangeProperty8 for WM_CLASS failed.",
            self.0.xcb.change_property8(
                xproto::PropMode::REPLACE,
                self.0.x_window,
                xproto::AtomEnum::WM_CLASS,
                xproto::AtomEnum::STRING,
                &data,
            ),
        )
        .log_err();
    }

    fn map_window(&mut self) -> anyhow::Result<()> {
        if self.0.state.borrow().hidden_until_activated {
            return Ok(());
        }
        check_reply(
            || "X11 MapWindow failed.",
            self.0.xcb.map_window(self.0.x_window),
        )?;
        Ok(())
    }

    fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        let mut state = self.0.state.borrow_mut();
        if state.common.background_appearance == background_appearance {
            return;
        }
        state.common.background_appearance = background_appearance;
        self.0.update_blur_region(&mut state);
        state.update_transparency();
        state.common.redraw_requested = true;
        self.0.schedule_frame();
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        self.0
            .state
            .borrow()
            .common
            .renderer
            .as_ref()
            .is_some_and(Renderer::supports_subpixel_text)
    }

    fn minimize(&self) {
        let state = self.0.state.borrow();
        const WINDOW_ICONIC_STATE: u32 = 3;
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms.WM_CHANGE_STATE,
            [WINDOW_ICONIC_STATE, 0, 0, 0, 0],
        );
        check_reply(
            || "X11 SendEvent to minimize window failed.",
            self.send_wm_event(state.x_root_window, message),
        )
        .log_err();
    }

    fn window_controls(&self) -> gpui::WindowControls {
        let state = self.0.state.borrow();
        gpui::WindowControls {
            maximize: state.is_resizable,
            minimize: state.is_minimizable,
            ..Default::default()
        }
    }

    /// Does what the desktop does when a title bar is clicked twice.
    fn titlebar_double_click(&self, is_resizable: bool, is_minimizable: bool) {
        match self.0.client.titlebar_double_click() {
            TitlebarDoubleClick::Maximize if is_resizable => self.zoom(),
            TitlebarDoubleClick::Minimize if is_minimizable => self.minimize(),
            TitlebarDoubleClick::Maximize
            | TitlebarDoubleClick::Minimize
            | TitlebarDoubleClick::Nothing => {}
        }
    }

    fn zoom(&self) {
        let state = self.0.state.borrow();
        let Some(action) = state.wm_state.zoom_action() else {
            return;
        };
        self.set_wm_hints(
            || "X11 SendEvent to maximize a window failed.",
            action,
            state.atoms._NET_WM_STATE_MAXIMIZED_VERT,
            state.atoms._NET_WM_STATE_MAXIMIZED_HORZ,
        )
        .log_err();
    }

    fn toggle_fullscreen(&self) {
        let state = self.0.state.borrow();
        // Window managers may refuse fullscreen to a window that has a fixed size.
        if state.fixed_size.is_some() && !state.wm_state.fullscreen {
            self.0.set_only_size(None);
        }
        self.set_wm_hints(
            || "X11 SendEvent to fullscreen a window failed.",
            WmHintPropertyState::Toggle,
            state.atoms._NET_WM_STATE_FULLSCREEN,
            xproto::AtomEnum::NONE.into(),
        )
        .log_err();
    }

    fn is_fullscreen(&self) -> bool {
        self.0.state.borrow().wm_state.fullscreen
    }

    fn draw_if_changed(&self, scene: &Scene) -> gpui::DrawOutcome {
        let state = self.0.state.borrow();
        if !state.common.redraw_requested
            && let Some(renderer) = &state.common.renderer
            && renderer.shows(scene)
        {
            return gpui::DrawOutcome::Unchanged;
        }
        drop(state);
        self.draw(scene)
    }

    fn draw(&self, scene: &Scene) -> gpui::DrawOutcome {
        let scale_factor = self.scale_factor();
        let outdated_region = self
            .0
            .state
            .borrow_mut()
            .input_region
            .take_if(|(_, sent_with)| *sent_with != scale_factor);
        if let Some((region, _)) = outdated_region {
            self.apply_input_region(region, scale_factor);
        }
        let mut inner = self.0.state.borrow_mut();
        let inner = &mut *inner;
        self.0.update_opaque_region(inner);
        let Some(renderer) = &mut inner.common.renderer else {
            return gpui::DrawOutcome::Presented;
        };

        let raw_window = RawWindow {
            connection: as_raw_xcb_connection::AsRawXcbConnection::as_raw_xcb_connection(
                &*self.0.renderer_xcb,
            ) as *mut _,
            screen_id: inner.x_screen_index,
            window_id: self.0.x_window,
            visual_id: inner.visual_id,
        };

        if renderer.device_lost() {
            if let Err(error) = renderer.recover(&raw_window) {
                crate::linux::gpu_recovery::GpuRecovery::log_attempt_error(&error);
                inner.common.redraw_requested = false;
                inner.client.schedule_gpu_recovery();
                return gpui::DrawOutcome::Presented;
            }

            inner.common.redraw_requested = true;
            self.0.schedule_frame();
            return gpui::DrawOutcome::Presented;
        }

        let presented = renderer.restore_surface(&raw_window) && renderer.draw(scene);

        if renderer.needs_redraw() {
            inner.common.redraw_requested = true;
            self.0.schedule_frame();
        }
        if presented {
            self.0.keep_buffers_while(inner.common.visibility, inner);
            gpui::DrawOutcome::Presented
        } else {
            // The surface refused the frame, so the next refresh has to present it again.
            gpui::DrawOutcome::Deferred
        }
    }

    fn show_window_menu(&self, position: Point<Pixels>) {
        let state = self.0.state.borrow();

        check_reply(
            || "X11 UngrabPointer failed.",
            self.0.xcb.ungrab_pointer(x11rb::CURRENT_TIME),
        )
        .log_err();

        let Some(coords) = self.get_root_position(position).log_err() else {
            return;
        };
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms._GTK_SHOW_WINDOW_MENU,
            [
                XINPUT_ALL_DEVICE_GROUPS as u32,
                coords.dst_x as u32,
                coords.dst_y as u32,
                0,
                0,
            ],
        );
        check_reply(
            || "X11 SendEvent to show window menu failed.",
            self.send_wm_event(state.x_root_window, message),
        )
        .log_err();
    }

    fn start_window_move(&self) {
        const MOVERESIZE_MOVE: u32 = 8;
        if self.0.state.borrow().is_movable {
            self.send_moveresize(MOVERESIZE_MOVE).log_err();
        }
    }

    fn can_start_external_drag(&self) -> bool {
        true
    }

    fn start_external_drag(&self, payload: &ExternalDragPayload) -> bool {
        let client = self.0.state.borrow().client.clone();
        client.start_file_drag(self.0.x_window, payload)
    }

    fn start_window_resize(&self, edge: ResizeEdge) {
        self.send_moveresize(resize_edge_to_moveresize(edge))
            .log_err();
    }

    fn window_decorations(&self) -> gpui::Decorations {
        let state = self.0.state.borrow();

        // Client window decorations require compositor support
        if !state.client_side_decorations_supported {
            return Decorations::Server;
        }

        match state.decorations {
            WindowDecorations::Server => Decorations::Server,
            WindowDecorations::Client => {
                let tiling = if state.wm_state.fullscreen {
                    Tiling::tiled()
                } else if let Some(edge_constraints) = &state.edge_constraints {
                    edge_constraints.to_tiling()
                } else {
                    // https://source.chromium.org/chromium/chromium/src/+/main:ui/ozone/platform/x11/x11_window.cc;l=2519;drc=1f14cc876cc5bf899d13284a12c451498219bb2d
                    Tiling {
                        top: state.wm_state.maximized_vertical,
                        bottom: state.wm_state.maximized_vertical,
                        left: state.wm_state.maximized_horizontal,
                        right: state.wm_state.maximized_horizontal,
                    }
                };
                Decorations::Client { tiling }
            }
        }
    }

    fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        let scale_factor = self.scale_factor();
        self.apply_input_region(InputRegion::from_bounds(region), scale_factor);
    }

    fn set_client_inset(&self, inset: Pixels) {
        let mut state = self.0.state.borrow_mut();
        state.client_inset = inset;
        self.0.update_client_inset(&mut state);
    }

    fn request_decorations(&self, decorations: WindowDecorations) {
        self.0.request_decorations(decorations);
    }

    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let state = self.0.state.borrow();
        let client = state.client.clone();
        let bounds = bounds.scale(state.scale_factor);
        drop(state);
        client.update_ime_position(self.0.x_window, bounds);
    }

    fn play_system_bell(&self) {
        // Volume 0% means don't increase or decrease from system volume
        let _ = self.0.xcb.bell(0);
        xcb_flush(&self.0.xcb);
    }

    fn a11y_update_window_bounds(&self) {
        let mut state = self.0.state.borrow_mut();
        let (bounds, scale) = (state.bounds, state.scale_factor);
        state.common.a11y.update_bounds(bounds, scale);
    }
}

/// The active client insets for `[left, right, top, bottom]`, in logical pixels.
fn active_insets(
    inset: Pixels,
    wm_state: &WmState,
    edge_constraints: Option<&EdgeConstraints>,
) -> [Pixels; 4] {
    let zero = px(0.);
    if wm_state.fullscreen {
        [zero; 4]
    } else if let Some(edge_constraints) = edge_constraints {
        [
            if edge_constraints.left_tiled {
                zero
            } else {
                inset
            },
            if edge_constraints.right_tiled {
                zero
            } else {
                inset
            },
            if edge_constraints.top_tiled {
                zero
            } else {
                inset
            },
            if edge_constraints.bottom_tiled {
                zero
            } else {
                inset
            },
        ]
    } else {
        let horizontal = if wm_state.maximized_horizontal {
            zero
        } else {
            inset
        };
        let vertical = if wm_state.maximized_vertical {
            zero
        } else {
            inset
        };
        [horizontal, horizontal, vertical, vertical]
    }
}

/// The device-pixel client insets for `[left, right, top, bottom]`.
fn client_insets(
    inset: Pixels,
    scale_factor: f32,
    wm_state: &WmState,
    edge_constraints: Option<&EdgeConstraints>,
) -> [u32; 4] {
    active_insets(inset, wm_state, edge_constraints)
        .map(|inset| (f32::from(inset) * scale_factor) as u32)
}

/// The rectangle inside of the shadow that a window draws, given the insets `[left, right, top,
/// bottom]`. Without a shadow it is empty, which stands for the whole window at any size.
fn blur_region(size: Size<u32>, [left, right, top, bottom]: [u32; 4]) -> Vec<u32> {
    if [left, right, top, bottom] == [0; 4] {
        return Vec::new();
    }
    let width = size.width.saturating_sub(left + right);
    let height = size.height.saturating_sub(top + bottom);
    vec![left, top, width, height]
}

#[cfg(test)]
mod window_manager_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{BufferRelease, point, size};
    use std::time::Duration;

    fn x11_window() -> (Rc<dyn PlatformWindow>, X11WindowStatePtr) {
        x11_window_with(|_| {})
    }

    fn x11_window_with(
        change: impl FnOnce(&mut WindowParams),
    ) -> (Rc<dyn PlatformWindow>, X11WindowStatePtr) {
        let (_, _, window, state) = x11_window_in_loop(change);
        (window, state)
    }

    /// Also returns the event loop, which runs the window's tasks and handles events for as long
    /// as the connection exists.
    fn x11_window_in_loop(
        change: impl FnOnce(&mut WindowParams),
    ) -> (
        calloop::EventLoop<'static, ()>,
        crate::linux::X11Connection,
        Rc<dyn PlatformWindow>,
        X11WindowStatePtr,
    ) {
        use crate::linux::{LinuxCommon, X11Connection};
        use gpui::{Empty, GraphicalEnvironment, WindowHandle};

        let event_loop = calloop::EventLoop::try_new().unwrap();
        let (common, main, power) = LinuxCommon::new(event_loop.get_signal());
        let common = Rc::new(RefCell::new(common));
        LinuxCommon::register_sources(&common, &event_loop.handle(), main, power).unwrap();
        let client =
            X11Connection::attach(event_loop.handle(), common, &GraphicalEnvironment::detect())
                .unwrap();
        let mut params = WindowParams {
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
            show: false,
            icon: None,
            display_id: None,
            app_id: None,
            window_min_size: None,
        };
        change(&mut params);
        let handle = WindowHandle::<Empty>::new(1.into());
        let window: Rc<dyn PlatformWindow> =
            client.open_window(handle.into(), params).unwrap().into();
        let rwh::RawWindowHandle::Xcb(raw) = window.window_handle().unwrap().as_raw() else {
            panic!("expected an XCB window");
        };
        let state = client.get_window(raw.window.get()).unwrap();
        (event_loop, client, window, state)
    }

    impl X11WindowStatePtr {
        fn wm_state_atoms(&self) -> Vec<xproto::Atom> {
            let state = self.state.borrow();
            let reply = self.request_wm_state(&state.atoms).unwrap().reply();
            reply.unwrap().value32().into_iter().flatten().collect()
        }

        /// Changes `_NET_WM_STATE` like a window manager.
        fn change_wm_state(&self, states: &[xproto::Atom]) {
            let atom = self.state.borrow().atoms._NET_WM_STATE;
            let (mode, kind) = (xproto::PropMode::REPLACE, xproto::AtomEnum::ATOM);
            let request = self
                .xcb
                .change_property32(mode, self.x_window, atom, kind, states);
            request.unwrap().check().unwrap();
            self.property_notify(xproto::PropertyNotifyEvent {
                window: self.x_window,
                atom,
                ..Default::default()
            })
            .unwrap();
        }
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn isolated_display_a_hidden_window_gives_back_its_buffers() {
        let (mut event_loop, _client, window, state) = x11_window_in_loop(|_| {});
        let mut wait_until = |done: &dyn Fn() -> bool| {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !done() {
                assert!(std::time::Instant::now() < deadline, "nothing happened");
                let timeout = Some(Duration::from_millis(1));
                event_loop.dispatch(timeout, &mut ()).unwrap();
            }
        };
        let waits = || state.state.borrow().common.buffer_release.is_hidden();
        let scene = Scene::default();
        let shows = || {
            let state = state.state.borrow();
            state.common.renderer.as_ref().unwrap().shows(&scene)
        };
        let draw = || {
            let drawn = (0..5).any(|_| matches!(window.draw(&scene), gpui::DrawOutcome::Presented));
            assert!(drawn && shows());
        };
        let segment = || {
            let mut state = state.state.borrow_mut();
            state.common.renderer.as_mut()?.cpu_surface()?.segment()
        };
        // An exposed part makes the processor's buffer stale, but it's still there.
        let has_buffers = || segment().is_some() || shows();
        let (other, _) = XCBConnection::connect(None).unwrap();
        let screen = &other.setup().roots[0];
        let (root, depth) = (screen.root, screen.root_depth);
        let context = other.generate_id().unwrap();
        other
            .create_gc(context, root, &xproto::CreateGCAux::new())
            .unwrap();
        // The server draws from the memory of a window for as long as it knows the memory.
        let server_has = |segment| {
            let format = xproto::ImageFormat::Z_PIXMAP.into();
            x11rb::protocol::shm::put_image(
                &other, root, context, 1, 1, 0, 0, 1, 1, 0, 0, depth, format, false, segment, 0,
            )
            .unwrap()
            .check()
            .is_ok()
        };

        assert!(waits(), "the window was never shown");
        for _ in 0..2 {
            state.xcb.map_window(state.x_window).unwrap();
            state.xcb.flush().unwrap();
            wait_until(&|| window.visibility().is_visible());
            assert!(!waits());
            draw();
            assert!(!waits());
            let shown = segment();
            assert!(shown.is_none_or(server_has));

            state.xcb.unmap_window(state.x_window).unwrap();
            state.xcb.flush().unwrap();
            wait_until(&|| !window.visibility().is_visible());
            assert!(waits() && has_buffers(), "the window was only just hidden");
            state.state.borrow_mut().common.redraw_requested = false;
            BufferRelease::set_delay(Duration::ZERO);
            state.keep_buffers_while(WindowVisibility::Hidden, &mut state.state.borrow_mut());
            BufferRelease::set_delay(Duration::from_secs(30));
            wait_until(&|| !has_buffers());
            assert!(state.state.borrow().common.redraw_requested);
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while shown.is_some_and(server_has) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the server was not told"
                );
            }

            // A frame of the hidden window makes buffers that have to go again.
            state.state.borrow_mut().common.buffer_release = Default::default();
            draw();
            assert!(waits());
        }
        drop(window);
        assert!(!waits(), "the timer keeps a closed window");
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn isolated_display_a_button_pressed_before_a_dialog_opened_is_released() {
        let (window, state) = x11_window();
        let buttons = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let buttons = buttons.clone();
            move |input| {
                match input {
                    PlatformInput::MouseDown(event) => {
                        buttons.borrow_mut().push((event.button, true));
                    }
                    PlatformInput::MouseUp(event) => {
                        buttons.borrow_mut().push((event.button, false));
                    }
                    _ => {}
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let press = |button| {
            state.handle_input(PlatformInput::MouseDown(gpui::MouseDownEvent {
                button,
                ..Default::default()
            }));
        };
        let release = |button| {
            state.handle_input(PlatformInput::MouseUp(gpui::MouseUpEvent {
                button,
                ..Default::default()
            }));
        };

        press(gpui::MouseButton::Left);
        state.add_child(state.x_window + 1);
        // The window got neither this press nor its release.
        press(gpui::MouseButton::Right);
        release(gpui::MouseButton::Right);
        release(gpui::MouseButton::Left);
        release(gpui::MouseButton::Left);
        assert_eq!(
            *buttons.borrow(),
            [
                (gpui::MouseButton::Left, true),
                (gpui::MouseButton::Left, false)
            ]
        );
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn a_file_drag_ends_in_a_window_that_a_dialog_blocks() {
        let (window, state) = x11_window();
        let events = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let events = events.clone();
            move |input| {
                if let PlatformInput::FileDrop(event) = input {
                    events.borrow_mut().push(event);
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let send = |event| state.handle_input(PlatformInput::FileDrop(event));
        let position = Point::default();
        state.add_child(state.x_window + 1);

        send(gpui::FileDropEvent::Pending { position });
        assert!(events.borrow().is_empty());
        for event in [
            gpui::FileDropEvent::Submit { position },
            gpui::FileDropEvent::Exited,
            gpui::FileDropEvent::Ended,
        ] {
            send(event);
        }
        assert!(
            matches!(
                events.borrow().as_slice(),
                [
                    gpui::FileDropEvent::Exited,
                    gpui::FileDropEvent::Exited,
                    gpui::FileDropEvent::Ended
                ]
            ),
            "{events:?}"
        );
    }

    #[test]
    fn a_resize_stays_within_what_the_server_takes() {
        let sizes = [(70_000., 10.), (65_536., 0.), (65_535., 1.)];
        let resized =
            sizes.map(|(width, height)| clamp_x11_resize(size(px(width), px(height)), 1.));
        assert_eq!(resized, [(65_535, 10), (65_535, 1), (65_535, 1)]);
    }

    #[test]
    fn startup_ids_end_with_the_time_of_the_click() {
        for (startup_id, time) in [
            ("gnome-shell/Chat/2215-3-host_TIME4123456", Some(4123456)),
            ("host;1766512345;678901;2215_TIME4123456", Some(4123456)),
            ("a_TIME1-b_TIME4123456", Some(4123456)),
            ("a_TIMER", None),
            ("4123456", None),
        ] {
            assert_eq!(startup_id_time(startup_id), time, "{startup_id}");
        }
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn isolated_display_a_window_offers_only_the_controls_that_work_for_it() {
        for (is_resizable, is_minimizable) in
            [(true, true), (false, true), (true, false), (false, false)]
        {
            let (window, _state) = x11_window_with(|params| {
                params.is_resizable = is_resizable;
                params.is_minimizable = is_minimizable;
            });
            let controls = window.window_controls();
            let case = format!("resizable {is_resizable}, minimizable {is_minimizable}");
            assert_eq!(controls.maximize, is_resizable, "{case}");
            assert_eq!(controls.minimize, is_minimizable, "{case}");
            assert!(controls.fullscreen && controls.window_menu, "{case}");
        }
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn restored_windows_keep_their_logical_size_after_a_scale_change() {
        for is_resizable in [true, false] {
            let (_window, state) = x11_window_with(|params| params.is_resizable = is_resizable);
            let size = || {
                let geometry = state.xcb.get_geometry(state.x_window).unwrap();
                let geometry = geometry.reply().unwrap();
                (geometry.width, geometry.height)
            };
            let fullscreen = state.state.borrow().atoms._NET_WM_STATE_FULLSCREEN;
            state.change_wm_state(&[fullscreen]);
            state.set_scale_factor(2.);
            assert_eq!(size(), (100, 100));
            state.change_wm_state(&[]);
            assert_eq!(size(), (200, 200));
        }
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn hidden_windows_open_in_the_state_requested_before() {
        let (window, state) = x11_window_with(|params| params.kind = WindowKind::Dialog);
        let atoms = state.state.borrow().atoms;
        let modal = atoms._NET_WM_STATE_MODAL;
        let maximized = [
            modal,
            atoms._NET_WM_STATE_MAXIMIZED_VERT,
            atoms._NET_WM_STATE_MAXIMIZED_HORZ,
        ];
        assert_eq!(state.wm_state_atoms(), [modal]);

        window.zoom();
        assert_eq!(state.wm_state_atoms(), maximized);
        window.zoom();
        assert_eq!(state.wm_state_atoms(), [modal]);

        window.toggle_fullscreen();
        assert_eq!(
            state.wm_state_atoms(),
            [modal, atoms._NET_WM_STATE_FULLSCREEN]
        );
        window.toggle_fullscreen();
        assert_eq!(state.wm_state_atoms(), [modal]);
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn hidden_windows_open_where_they_were_moved() {
        let (mut window, state) = x11_window();
        let hints = || {
            let request = WmSizeHints::get_normal_hints(&*state.xcb, state.x_window);
            request.unwrap().reply().unwrap().unwrap()
        };
        assert!(hints().position.is_none());
        let bounds = Bounds::new(point(px(40.), px(30.)), size(px(120.), px(90.)));
        Rc::get_mut(&mut window).unwrap().set_bounds(bounds, None);
        let (_, x, y) = hints().position.unwrap();
        assert_eq!((x, y), (40, 30));
        assert_eq!(hints().win_gravity, Some(xproto::Gravity::STATIC));
    }

    #[test]
    fn edge_constraints_read_the_first_cardinal() {
        let reply = xproto::GetPropertyReply {
            format: 32,
            type_: xproto::AtomEnum::CARDINAL.into(),
            value_len: 1,
            value: 65_u32.to_ne_bytes().to_vec(),
            ..Default::default()
        };
        let edges = EdgeConstraints::from_reply(&reply).unwrap().unwrap();
        assert!(edges.top_tiled && edges.left_tiled);
        assert!(!edges.right_tiled && !edges.bottom_tiled);
    }

    #[test]
    fn edge_constraints_clear_on_empty_or_missing_property() {
        let mut reply = xproto::GetPropertyReply::default();
        assert!(matches!(EdgeConstraints::from_reply(&reply), Some(None)));
        reply.format = 32;
        reply.type_ = xproto::AtomEnum::CARDINAL.into();
        assert!(matches!(EdgeConstraints::from_reply(&reply), Some(None)));
    }

    #[test]
    fn edge_constraints_reject_malformed_values() {
        for (format, value_len, bytes) in [(8, 1, 1), (8, 4, 4), (16, 1, 2), (32, 1, 3)] {
            let reply = xproto::GetPropertyReply {
                format,
                type_: xproto::AtomEnum::CARDINAL.into(),
                value_len,
                value: vec![1; bytes],
                ..Default::default()
            };
            assert!(EdgeConstraints::from_reply(&reply).is_none());
        }
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn edge_constraints_follow_x11_property_changes() -> anyhow::Result<()> {
        let (_window, state) = x11_window();
        let atom = state.state.borrow().atoms._GTK_EDGE_CONSTRAINTS;
        let xcb = &state.xcb;
        let id = state.x_window;
        let mode = xproto::PropMode::REPLACE;
        let cardinal = xproto::AtomEnum::CARDINAL;
        let read = || state.set_edge_constraints(state.state.borrow_mut());
        let top_tiled = || {
            state
                .state
                .borrow()
                .edge_constraints
                .as_ref()
                .is_some_and(|edges| edges.top_tiled)
        };

        xcb.change_property32(mode, id, atom, cardinal, &[1])?
            .check()?;
        read()?;
        assert!(top_tiled());
        xcb.change_property8(mode, id, atom, cardinal, &[0])?
            .check()?;
        read()?;
        assert!(top_tiled());
        xcb.delete_property(id, atom)?.check()?;
        read()?;
        assert!(state.state.borrow().edge_constraints.is_none());
        Ok(())
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn hover_state_is_current_during_and_after_notification() {
        let (window, state) = x11_window();
        let notifications = Rc::new(RefCell::new(Vec::new()));
        window.on_hover_status_change(Box::new({
            let window = Rc::downgrade(&window);
            let notifications = notifications.clone();
            move |hovered| {
                assert_eq!(window.upgrade().unwrap().is_hovered(), hovered);
                notifications.borrow_mut().push(hovered);
            }
        }));

        for hovered in [true, false] {
            state.set_hovered(hovered);
            assert_eq!(window.is_hovered(), hovered);
        }
        assert_eq!(*notifications.borrow(), [true, false]);
    }

    #[test]
    fn configure_notify_uses_root_coordinates_and_event_size() {
        let event = Bounds::new(Point::new(6, 9), size(600, 450));
        let previous = Point::new(px(10.), px(20.));
        let translated = TranslateCoordinatesReply {
            dst_x: -30,
            dst_y: 60,
            ..Default::default()
        };
        let bounds = |translation| configure_bounds(event, translation, previous, 1.5);
        let expected = |origin| Bounds::new(origin, size(px(400.), px(300.)));

        assert_eq!(bounds(None), expected(Point::new(px(4.), px(6.))));
        assert_eq!(
            bounds(Some(Ok(translated))),
            expected(Point::new(px(-20.), px(40.)))
        );
        assert_eq!(bounds(Some(Err(anyhow!("BadWindow")))), expected(previous));
    }

    #[test]
    fn motif_hints_leave_out_what_the_window_forbids() {
        const RESIZE_MAXIMIZE_CLOSE: u32 = 0b11_0010;
        const MOVE: u32 = 0b100;
        const MINIMIZE: u32 = 0b1000;
        let server = WindowDecorations::Server;
        let client = WindowDecorations::Client;
        assert_eq!(motif_hints(server, true, true), [2, 0, 1, 0, 0]);
        assert_eq!(motif_hints(client, true, true), [2, 0, 0, 0, 0]);
        assert_eq!(
            motif_hints(server, false, true),
            [3, RESIZE_MAXIMIZE_CLOSE | MINIMIZE, 1, 0, 0]
        );
        assert_eq!(
            motif_hints(client, true, false),
            [3, RESIZE_MAXIMIZE_CLOSE | MOVE, 0, 0, 0]
        );
        assert_eq!(
            motif_hints(server, false, false),
            [3, RESIZE_MAXIMIZE_CLOSE, 1, 0, 0]
        );
    }

    #[test]
    fn blur_leaves_out_the_shadow() {
        assert!(blur_region(size(800, 600), [0; 4]).is_empty());
        assert_eq!(
            blur_region(size(800, 600), [10, 20, 0, 40]),
            [10, 0, 770, 560]
        );
        assert_eq!(blur_region(size(15, 15), [10; 4]), [10, 10, 0, 0]);
    }

    #[test]
    fn only_a_window_without_see_through_parts_is_opaque() {
        use WindowBackgroundAppearance::{Blurred, Opaque, Transparent};
        use WindowDecorations::{Client, Server};

        let size = size(px(400.), px(300.)).to_device_pixels(1.5);
        assert_eq!(opaque_region(size, Opaque, Server), Some([0, 0, 600, 450]));
        assert_eq!(opaque_region(size, Transparent, Server), None);
        assert_eq!(opaque_region(size, Blurred, Server), None);
        assert_eq!(opaque_region(size, Opaque, Client), None);
    }

    #[test]
    fn client_insets_follow_scale_factor_and_tiling() {
        let mut wm_state = WmState::default();
        assert_eq!(active_insets(px(10.25), &wm_state, None), [px(10.25); 4]);
        assert_eq!(client_insets(px(10.), 1., &wm_state, None), [10; 4]);
        assert_eq!(client_insets(px(10.), 1.5, &wm_state, None), [15; 4]);
        assert_eq!(client_insets(px(10.), 2., &wm_state, None), [20; 4]);

        let edges = EdgeConstraints::from_atom((1 << 0) | (1 << 6));
        assert_eq!(
            active_insets(px(10.25), &wm_state, Some(&edges)),
            [px(0.), px(10.25), px(0.), px(10.25)]
        );
        assert_eq!(
            client_insets(px(10.), 2., &wm_state, Some(&edges)),
            [0, 20, 0, 20]
        );

        wm_state.maximized_horizontal = true;
        assert_eq!(client_insets(px(10.), 2., &wm_state, None), [0, 0, 20, 20]);
        wm_state.maximized_vertical = true;
        assert_eq!(client_insets(px(10.), 2., &wm_state, None), [0; 4]);
        wm_state.fullscreen = true;
        assert_eq!(client_insets(px(10.), 2., &wm_state, Some(&edges)), [0; 4]);
    }

    #[test]
    fn min_size_hint_is_in_device_pixels() {
        let min_size = size(px(400.), px(300.));
        assert_eq!(min_size_hint(min_size, 1.), (400, 300));
        assert_eq!(min_size_hint(min_size, 1.5), (600, 450));
        assert_eq!(min_size_hint(min_size, 2.), (800, 600));
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn isolated_display_set_min_size_updates_and_clears_normal_hints() {
        const P_MIN_SIZE: u32 = 1 << 4;

        let read_hints = |state: &X11WindowStatePtr| {
            let hints = WmSizeHints::get_normal_hints(&*state.xcb, state.x_window)
                .unwrap()
                .reply()
                .unwrap()
                .unwrap();
            let reply = state
                .xcb
                .get_property(
                    false,
                    state.x_window,
                    xproto::AtomEnum::WM_NORMAL_HINTS,
                    xproto::AtomEnum::WM_SIZE_HINTS,
                    0,
                    1,
                )
                .unwrap()
                .reply()
                .unwrap();
            let flags = reply.value32().unwrap().next().unwrap();
            (hints, flags)
        };

        let opening = size(px(720.), px(560.));
        let (mut window, state) = x11_window_with(|params| {
            params.window_min_size = Some(opening);
        });
        let scale = window.scale_factor();
        let (hints, flags) = read_hints(&state);
        assert_eq!(hints.min_size, Some(min_size_hint(opening, scale)));
        assert_ne!(flags & P_MIN_SIZE, 0);

        let conference = size(px(380.), px(380.));
        Rc::get_mut(&mut window)
            .unwrap()
            .set_min_size(Some(conference));
        let (hints, flags) = read_hints(&state);
        assert_eq!(hints.min_size, Some(min_size_hint(conference, scale)));
        assert_ne!(flags & P_MIN_SIZE, 0);

        state.set_scale_factor(2.);
        let (hints, _) = read_hints(&state);
        assert_eq!(hints.min_size, Some(min_size_hint(conference, 2.)));

        Rc::get_mut(&mut window).unwrap().set_min_size(None);
        let (hints, flags) = read_hints(&state);
        assert_eq!(hints.min_size, None);
        assert_eq!(flags & P_MIN_SIZE, 0);
        assert!(hints.max_size.is_some());

        state.set_scale_factor(1.);
        let (hints, flags) = read_hints(&state);
        assert_eq!(hints.min_size, None);
        assert_eq!(flags & P_MIN_SIZE, 0);
        drop((window, state));

        let (mut fixed, fixed_state) = x11_window_with(|params| {
            params.is_resizable = false;
        });
        let (before, _) = read_hints(&fixed_state);
        assert!(before.min_size.is_some() && before.min_size == before.max_size);
        Rc::get_mut(&mut fixed).unwrap().set_min_size(Some(opening));
        let (after_set, _) = read_hints(&fixed_state);
        assert_eq!(
            (after_set.min_size, after_set.max_size),
            (before.min_size, before.max_size)
        );
        Rc::get_mut(&mut fixed).unwrap().set_min_size(None);
        let (after_clear, _) = read_hints(&fixed_state);
        assert_eq!(
            (after_clear.min_size, after_clear.max_size),
            (before.min_size, before.max_size)
        );
    }

    #[test]
    fn maximized_and_fullscreen_windows_report_their_restore_bounds() {
        let screen = gpui::Bounds::new(point(px(0.), px(0.)), size(px(1920.), px(1080.)));
        let restore = gpui::Bounds::new(point(px(40.), px(30.)), size(px(800.), px(600.)));
        let state = WmState::default();
        assert_eq!(
            state.window_bounds(screen, restore),
            WindowBounds::Windowed(screen)
        );

        let state = WmState {
            maximized_vertical: true,
            maximized_horizontal: true,
            ..Default::default()
        };
        assert_eq!(
            state.window_bounds(screen, restore),
            WindowBounds::Maximized(restore)
        );

        let state = WmState {
            fullscreen: true,
            ..state
        };
        assert_eq!(
            state.window_bounds(screen, restore),
            WindowBounds::Fullscreen(restore)
        );
    }

    #[test]
    fn minimizing_preserves_maximization() {
        // Example atom ID the window manager uses for _NET_WM_STATE_HIDDEN.
        const HIDDEN: xproto::Atom = 3;
        let atoms = XcbAtoms {
            _NET_WM_STATE_MAXIMIZED_VERT: 1,
            _NET_WM_STATE_MAXIMIZED_HORZ: 2,
            _NET_WM_STATE_HIDDEN: HIDDEN,
            ..Default::default()
        };
        let vertical = atoms._NET_WM_STATE_MAXIMIZED_VERT;
        let horizontal = atoms._NET_WM_STATE_MAXIMIZED_HORZ;

        for (stage, values, maximized) in [
            ("maximized", &[vertical, horizontal][..], true),
            ("minimized", &[HIDDEN, vertical, horizontal], true),
            ("restored from minimize", &[vertical, horizontal], true),
            ("unmaximized", &[], false),
            ("minimized without maximizing", &[HIDDEN], false),
            ("maximized vertically only", &[vertical], false),
            ("maximized horizontally only", &[horizontal], false),
        ] {
            assert_eq!(
                WmState::from_atoms(&atoms, values.iter().copied()).is_maximized(),
                maximized,
                "{stage}"
            );
        }
    }
    #[test]
    #[ignore = "requires an X11 display"]
    fn callbacks_can_reenter_x11_window_callbacks() {
        use crate::linux::{LinuxCommon, X11Connection};
        use gpui::{Empty, GraphicalEnvironment, WindowHandle};

        let event_loop = calloop::EventLoop::try_new().unwrap();
        let (common, _main, _power) = LinuxCommon::new(event_loop.get_signal());
        let client = X11Connection::attach(
            event_loop.handle(),
            Rc::new(RefCell::new(common)),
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
            show: false,
            icon: None,
            display_id: None,
            app_id: None,
            window_min_size: None,
        };
        let handle = WindowHandle::<Empty>::new(1.into());
        let window: Rc<dyn PlatformWindow> =
            client.open_window(handle.into(), params).unwrap().into();
        let rwh::RawWindowHandle::Xcb(raw) = window.window_handle().unwrap().as_raw() else {
            panic!("expected an XCB window");
        };
        let state = client.get_window(raw.window.get()).unwrap();

        let should_close_called = Rc::new(RefCell::new(false));
        window.on_should_close(Box::new({
            let window = window.clone();
            let should_close_called = should_close_called.clone();
            move || {
                *should_close_called.borrow_mut() = true;
                window.on_should_close(Box::new(|| false));
                true
            }
        }));
        assert!(state.should_close());
        assert!(*should_close_called.borrow());
        assert!(!state.should_close());

        let appearance_called = Rc::new(RefCell::new(false));
        let replacement_appearance_called = Rc::new(RefCell::new(false));
        window.on_appearance_changed(Box::new({
            let window = window.clone();
            let appearance_called = appearance_called.clone();
            let replacement_appearance_called = replacement_appearance_called.clone();
            move || {
                *appearance_called.borrow_mut() = true;
                window.on_should_close(Box::new(|| false));
                let replacement_appearance_called = replacement_appearance_called.clone();
                window.on_appearance_changed(Box::new(move || {
                    *replacement_appearance_called.borrow_mut() = true;
                }));
            }
        }));
        window.request_decorations(WindowDecorations::Server);
        assert!(*appearance_called.borrow());
        window.request_decorations(WindowDecorations::Server);
        assert!(*replacement_appearance_called.borrow());

        let state = state;

        let close_called = Rc::new(RefCell::new(false));
        window.on_close(Box::new({
            let window = window.clone();
            let close_called = close_called.clone();
            move || {
                *close_called.borrow_mut() = true;
                window.on_should_close(Box::new(|| false));
            }
        }));
        state.close();
        assert!(*close_called.borrow());
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn isolated_display_a_closed_window_leaves_the_accessibility_tree_while_its_dialog_is_open() {
        let (window, state) = x11_window();
        window.a11y_init(gpui::A11yCallbacks {
            activation: Box::new(|| None),
            action: Box::new(|_| {}),
            deactivation: Box::new(|| {}),
        });
        assert!(state.state.borrow().common.a11y.is_initialized());

        drop(window);
        // The dialog holds its parent like this.
        assert!(!state.state.borrow().common.a11y.is_initialized());
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn isolated_display_x11_a11y_syncs_initial_focus_and_updates_focus_before_callbacks() {
        let (window, state) = x11_window();
        state.set_active(true);
        window.a11y_init(gpui::A11yCallbacks {
            activation: Box::new(|| None),
            action: Box::new(|_| {}),
            deactivation: Box::new(|| {}),
        });
        assert_eq!(state.state.borrow().common.a11y.last_focus, Some(true));

        let observed = Rc::new(RefCell::new(Vec::new()));
        let state_ptr = state.clone();
        window.on_active_status_change(Box::new({
            let observed = observed.clone();
            move |active| {
                let a11y_focus = state_ptr.state.borrow().common.a11y.last_focus;
                observed.borrow_mut().push((active, a11y_focus));
                if !active {
                    state_ptr.set_active(true);
                }
            }
        }));

        state.set_active(false);
        assert_eq!(*observed.borrow(), vec![(false, Some(false))]);
        assert!(state.state.borrow().common.active);
        assert_eq!(state.state.borrow().common.a11y.last_focus, Some(true));
    }
}
