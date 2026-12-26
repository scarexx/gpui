use anyhow::{Context as _, anyhow};
use ashpd::WindowIdentifier;
use calloop::{
    LoopHandle, RegistrationToken,
    generic::{FdWrapper, Generic},
    timer::{TimeoutAction, Timer},
};
use core::str;
use gpui::{Capslock, ClipboardKind, GraphicalEnvironment};
use gpui_util::{
    ResultExt as _,
    collections::{FxHashMap, FxHashSet},
};
use log::Level;
use smallvec::SmallVec;
use std::{
    cell::{RefCell, RefMut},
    collections::BTreeMap,
    ops::{Deref, Range},
    path::PathBuf,
    rc::{Rc, Weak},
    time::{Duration, Instant},
};

use x11rb::{
    connection::{Connection, RequestConnection},
    cursor,
    errors::ConnectionError,
    protocol::randr::ConnectionExt as _,
    protocol::xinput::ConnectionExt,
    protocol::xkb::ConnectionExt as _,
    protocol::xproto::{
        AtomEnum, ChangeWindowAttributesAux, ClientMessageData, ClientMessageEvent,
        ConnectionExt as _, EventMask, NotifyMode, Visibility,
    },
    protocol::{Event, dri3, randr, render, xfixes, xinput, xkb, xproto},
    resource_manager::Database,
    wrapper::ConnectionExt as _,
    xcb_ffi::XCBConnection,
};
use xim::{AttributeName, Client, InputStyle, x11rb::X11rbClient};
use xkbc::x11::ffi::{XKB_X11_MIN_MAJOR_XKB_VERSION, XKB_X11_MIN_MINOR_XKB_VERSION};
use xkbcommon::xkb::{self as xkbc, STATE_LAYOUT_EFFECTIVE};

use super::{
    ButtonOrScroll, ScrollDirection, X11Display, X11WindowStatePtr, XcbAtoms, XimCallbackEvent,
    XimHandler, button_or_scroll_from_event_detail, check_reply,
    clipboard::{self, Clipboard},
    file_drag::FileDrag,
    get_reply, get_valuator_axis_index, handle_connection_error,
    input_order::{InputOrder, Turn},
    modifiers_from_state, pressed_button_from_mask, rewrite_message, xcb_flush,
};

use crate::linux::SystemTextRenderingMode;
use crate::linux::finger_scroll::{FingerScroll, PIXELS_PER_UNIT};
use crate::linux::{
    ClickState, ComposeLoader, DEFAULT_CURSOR_ICON_NAME, TitlebarDoubleClick, apply_composed_text,
    capslock_from_xkb, cursor_style_to_icon_names, keystroke_from_xkb,
    keystroke_underlying_dead_key, log_cursor_icon_warning, modifiers_from_xkb, new_xkb_context,
    open_uri_internal, paths_from_uri_list,
    platform::{SCROLL_LINES, pinch_delta},
    reveal_path_internal, take_compose_state,
    xdg_desktop_portal::{Event as XDPEvent, XDPEventSource},
};
use crate::linux::{
    ComposeField, ImeInput, LinuxCommon, LinuxKeyboardLayout, RendererContext, X11Window,
    modifiers_from_xinput_info,
};

use crate::linux::dropped_content::{
    ContentFormat, DIRECT_SAVE, DragContent, FileSource, deliver_entries, has_delivered,
    wait_for_saved_files,
};
use gpui::{
    AnyWindowHandle, Bounds, ClipboardEntry, ClipboardItem, CursorStyle, ExternalContent,
    ExternalContentKinds, FileDropEvent, FrameRequestSource, Keystroke, Modifiers,
    ModifiersChangedEvent, Pixels, PlatformDisplay, PlatformFrameSignal, PlatformInput,
    PlatformKeyboardLayout, PlatformWindow, Point, RequestFrameOptions, ScrollDelta, Size,
    TouchPhase, Touches, WindowButtonLayout, WindowParams, WindowVisibility, point, px, size,
};
use gpui_renderer_wgpu::CompositorGpuHint;

/// Value for DeviceId parameters which selects all devices.
pub(crate) const XINPUT_ALL_DEVICES: xinput::DeviceId = 0;

/// Value for DeviceId parameters which selects all device groups. Events that
/// occur within the group are emitted by the group itself.
///
/// In XInput 2's interface, these are referred to as "master devices", but that
/// terminology is both archaic and unclear.
pub(crate) const XINPUT_ALL_DEVICE_GROUPS: xinput::DeviceId = 1;

const GPUI_X11_SCALE_FACTOR_ENV: &str = "GPUI_X11_SCALE_FACTOR";
/// How long events are handled before frames, timers and foreground tasks get their turn. Input
/// can arrive as fast as it is handled, and then the queue never gets empty.
const EVENT_TIME_SLICE: Duration = Duration::from_millis(4);
const XDND_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a source can take to write a file, such as one that it has to unpack or to download.
const XDND_SAVE_TIMEOUT: Duration = Duration::from_secs(10 * 60);
const XDND_MAX_BYTES: usize = ExternalContent::MAX_BYTES;
/// The names of the types cost a round trip each.
const XDND_MAX_NAMED_TYPES: usize = 256;

pub(crate) struct WindowRef {
    window: X11WindowStatePtr,
    refresh_state: Option<RefreshState>,
    last_visibility: Visibility,
    is_mapped: bool,
    xdnd_request_abandoned: bool,
}

impl WindowRef {
    pub(crate) fn handle(&self) -> AnyWindowHandle {
        self.window.state.borrow().handle
    }

    /// Compositing window managers can minimize a window without unmapping
    /// it or sending a `VisibilityNotify`.
    fn visibility(&self) -> WindowVisibility {
        if self.is_mapped
            && !self.is_hidden_by_wm()
            && !matches!(self.last_visibility, Visibility::FULLY_OBSCURED)
        {
            WindowVisibility::Visible
        } else {
            WindowVisibility::Hidden
        }
    }
}

impl Deref for WindowRef {
    type Target = X11WindowStatePtr;

    fn deref(&self) -> &Self::Target {
        &self.window
    }
}

enum RefreshState {
    /// The window is hidden or has nothing to draw.
    Stopped { refresh_rate: Duration },
    PeriodicRefresh {
        refresh_rate: Duration,
        event_loop_token: RegistrationToken,
    },
}

#[derive(Debug)]
#[non_exhaustive]
enum EventHandlerError {
    XCBConnectionError(ConnectionError),
    XIMClientError(xim::ClientError),
}

impl std::error::Error for EventHandlerError {}

impl std::fmt::Display for EventHandlerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EventHandlerError::XCBConnectionError(err) => err.fmt(f),
            EventHandlerError::XIMClientError(err) => err.fmt(f),
        }
    }
}

impl From<ConnectionError> for EventHandlerError {
    fn from(err: ConnectionError) -> Self {
        EventHandlerError::XCBConnectionError(err)
    }
}

impl From<xim::ClientError> for EventHandlerError {
    fn from(err: xim::ClientError) -> Self {
        EventHandlerError::XIMClientError(err)
    }
}

struct Xdnd {
    source: xproto::Window,
    target: xproto::Window,
    drag_type: xproto::Atom,
    position: Point<Pixels>,
    data: XdndData,
    drop_received: bool,
    drop_time: xproto::Timestamp,
    /// What to read after the drop if there are no files on disk.
    content: DragContent<xproto::Atom>,
    /// Whether the window knows that the content is dragged over it.
    content_entered: bool,
    /// How to understand the content that is requested.
    requested_content: Option<RequestedContent>,
    received_content: Vec<ClipboardEntry>,
    /// Whether the promised file is on disk.
    file_written: bool,
}

impl Xdnd {
    /// Tells the window about the content at its position.
    fn content_input(&mut self) -> PlatformInput {
        let position = self.position;
        PlatformInput::FileDrop(if std::mem::replace(&mut self.content_entered, true) {
            FileDropEvent::Pending { position }
        } else {
            self.content.enter_event(position)
        })
    }

    /// Takes what to ask for next.
    fn next_content(&mut self) -> Option<(xproto::Atom, RequestedContent)> {
        match &mut self.content {
            DragContent::Entries(entries) => (!entries.is_empty()).then(|| {
                let (drag_type, format) = entries.remove(0);
                (drag_type, RequestedContent::Entry(format))
            }),
            DragContent::File(_, sources) => (!sources.is_empty()).then(|| {
                let (drag_type, source) = sources.remove(0);
                (drag_type, RequestedContent::File(source))
            }),
        }
    }

    fn clear_content(&mut self) {
        match &mut self.content {
            DragContent::Entries(entries) => entries.clear(),
            DragContent::File(_, sources) => sources.clear(),
        }
    }
}

#[derive(Clone, Debug)]
enum RequestedContent {
    Entry(ContentFormat),
    File(FileSource),
}

enum XdndData {
    Unrequested,
    /// The drag has no files. Its content is read after the drop.
    Content,
    Requested(XdndRequest),
    Received,
    RetryOnDrop,
    /// The text of this window is back, and GPUI has yet to hear of it.
    Returned,
    Failed,
}

enum XdndRequestFailure {
    Refused,
    InvalidProperty,
    TimedOut,
}

struct XdndRequest {
    window: xproto::Window,
    time: xproto::Timestamp,
    deadline: Instant,
    timer: Option<RegistrationToken>,
    incremental: Option<XdndIncremental>,
}

impl XdndData {
    fn request_mut(&mut self) -> Option<&mut XdndRequest> {
        match self {
            Self::Requested(request) => Some(request),
            Self::Unrequested
            | Self::Content
            | Self::Received
            | Self::RetryOnDrop
            | Self::Returned
            | Self::Failed => None,
        }
    }
}

#[derive(Default)]
struct XdndIncremental {
    property_type: Option<xproto::Atom>,
    bytes: Vec<u8>,
}

#[derive(Debug)]
struct PointerDeviceState {
    /// Whether libinput drives it and repeats the last scroll value when the fingers lift.
    touchpad: bool,
    horizontal: ScrollAxisState,
    vertical: ScrollAxisState,
}

#[derive(Debug, Default)]
struct ScrollAxisState {
    scrolls_by_button: bool,
    /// Valuator number for looking up this axis's scroll value.
    valuator_number: Option<u16>,
    /// Conversion factor from raw 32.32 fixed point units to lines.
    multiplier: f32,
    /// Last scroll value for calculating scroll delta.
    ///
    /// This gets set to `None` whenever it might be invalid - when devices change, when window focus changes,
    /// or when the pointer enters or leaves a window.
    /// The logic errs on the side of invalidating this, since the consequence is just skipping the delta of one scroll event.
    /// The consequence of not invalidating it can be large invalid deltas, which are much more user visible.
    scroll_value: Option<i64>,
}

/// The pointer as of its last event.
#[derive(Default)]
struct PointerState {
    /// The position that the window under it knows.
    position: Point<Pixels>,
    root: (xinput::Fp1616, xinput::Fp1616),
    buttons: u32,
}

pub(crate) struct X11ClientState {
    /// A weak pointer to this state, for event-loop callbacks registered by its methods.
    this: X11ClientStatePtr,
    pub(crate) loop_handle: LoopHandle<'static, ()>,
    gpu_recovery: crate::linux::gpu_recovery::GpuRecovery,
    /// Long-lived sources this client registered on the loop, removed when its
    /// [`X11Connection`] drops.
    registrations: Vec<RegistrationToken>,
    /// The environment this connection was made in, without its activation token.
    graphical_environment: GraphicalEnvironment,

    click: ClickState,
    /// What the desktop's settings manager says that GPUI follows.
    desktop_settings: DesktopSettings,
    pub(crate) pinch_scale: f32,

    pub(crate) renderer_context: RendererContext,
    pub(crate) compositor_gpu: Option<CompositorGpuHint>,

    pub(crate) scale_factor: f32,

    xkb_context: xkbc::Context,
    pub(crate) xcb_connection: Rc<XCBConnection>,
    /// What the renderer draws through. Mesa waits for the end of a frame in a thread of its own,
    /// which reads any other event of the connection as well, without waking the event loop.
    pub(crate) renderer_connection: Rc<XCBConnection>,
    xkb_device_id: i32,
    client_side_decorations_supported: bool,
    /// The selection that a compositing manager owns while it runs.
    compositor_selection: Option<xproto::Atom>,
    /// Whether each X screen's window manager supports `_NET_MOVERESIZE_WINDOW`,
    /// indexed by screen. Each screen can have its own window manager.
    net_moveresize_supported_by_screen: Rc<[bool]>,
    detectable_auto_repeat: bool,
    pub(crate) x_root_index: usize,
    pub(crate) resource_database: Database,
    pub(crate) atoms: XcbAtoms,
    pub(crate) windows: FxHashMap<xproto::Window, WindowRef>,
    pub(crate) mouse_focused_window: Option<xproto::Window>,
    /// Set while another program has grabbed the pointer, which was over one of our windows.
    pointer_grabbed: Option<xinput::LeaveEvent>,
    pointer: PointerState,
    pub(crate) keyboard_focused_window: Option<xproto::Window>,
    pub(crate) xkb: xkbc::State,
    keyboard_layout: LinuxKeyboardLayout,
    pub(crate) ximc: Option<X11rbClient<Rc<XCBConnection>>>,
    pub(crate) xim_handler: Option<XimHandler>,
    /// The selection that the input method named by `XMODIFIERS` owns while it runs.
    xim_selection: Option<xproto::Atom>,
    /// The selection that the desktop's settings manager owns while it runs.
    xsettings_selection: Option<xproto::Atom>,
    pub(super) modifiers: Modifiers,
    pub(super) capslock: Capslock,
    // TODO: Can the other updates to `modifiers` be removed so that this is unnecessary?
    // capslock logic was done analog to modifiers
    /// The modifiers that the focused window last heard of.
    reported_modifiers: Option<(Modifiers, Capslock)>,

    pub(crate) compose_state: Option<xkbc::compose::State>,
    compose_loader: Option<ComposeLoader>,
    /// Where the compose sequence waits for its next key.
    compose_field: Option<ComposeField>,
    pub(crate) pre_edit_text: Option<String>,
    pub(crate) composing: bool,
    /// The field that had the focus at the last key.
    ime_focus: Option<gpui::FocusId>,
    pub(crate) pre_key_char_down: Option<Keystroke>,
    /// The area and refresh interval of each monitor, as of the last time a window was first
    /// shown.
    monitor_refresh_rates: Vec<(Bounds<i32>, Duration)>,
    /// The last pressed key, until its release. Another press of it is an auto-repeat.
    held_key: Option<xproto::Keycode>,
    /// What the held key typed if it is part of a Compose sequence. It types that again when it
    /// repeats, because Compose would take every repeat for the next key of the sequence.
    composed_repeat: Option<Keystroke>,
    /// The name that each pressed key had, which its release has too.
    pressed_keys: FxHashMap<xproto::Keycode, String>,
    pub(crate) cursor_handle: cursor::Handle,
    pub(crate) cursor_styles: FxHashMap<xproto::Window, CursorStyle>,
    pub(crate) cursor_cache: FxHashMap<CursorStyle, Option<xproto::Cursor>>,
    pub(crate) invisible_cursor_cache: Option<xproto::Cursor>,
    pub(crate) cursor_hidden_window: Option<xproto::Window>,

    pointer_device_states: BTreeMap<xinput::DeviceId, PointerDeviceState>,
    finger_scroll: FingerScroll<xproto::Window>,

    pub(crate) supports_xinput_gestures: bool,
    pub(crate) supports_xinput_touch: bool,
    /// The fingers on touchscreens, with the window each one landed on.
    touches: Touches<xproto::Window>,
    /// Which input devices are touchscreens, as far as they have been asked.
    touch_devices: BTreeMap<xinput::DeviceId, bool>,

    pub(crate) common: Rc<RefCell<LinuxCommon>>,
    pub(crate) clipboard: Clipboard,
    pub(crate) clipboard_item: Option<ClipboardItem>,
    primary_item: Option<ClipboardItem>,
    xdnd_state: Option<Xdnd>,
    /// The drag of files out of one of our windows.
    file_drag: Option<FileDrag>,
    drag_icon: Option<file_drag_out::DragIcon>,
    file_drag_timer: Option<RegistrationToken>,
    dragged: Option<file_drag_out::Dragged>,
    /// The window that is handling a drop.
    drop_target: Option<xproto::Window>,
    /// Whether the event loop is about to handle the events that didn't fit in a time slice.
    resumes_events: bool,
    input_order: InputOrder,
    /// Whether a timer will deliver what the input order holds.
    times_input_order: bool,
}

#[derive(Clone)]
pub(crate) struct X11ClientStatePtr(pub(super) Weak<RefCell<X11ClientState>>);

impl X11ClientStatePtr {
    pub(crate) fn titlebar_double_click(&self) -> TitlebarDoubleClick {
        self.0.upgrade().map_or_else(Default::default, |client| {
            let state = client.borrow();
            state.common.borrow().titlebar_double_click
        })
    }

    pub(super) fn schedule_gpu_recovery(&self) {
        if let Some(client) = self.0.upgrade() {
            self.arm_gpu_recovery(&client.borrow());
        }
    }

    fn arm_gpu_recovery(&self, state: &X11ClientState) {
        state.gpu_recovery.schedule(
            &state.loop_handle,
            self.0.clone(),
            |client| {
                client
                    .windows
                    .values()
                    .map(|window| window.window.clone())
                    .collect()
            },
            X11WindowStatePtr::wake_gpu_recovery,
        );
    }

    pub(super) fn get_client(&self) -> Option<X11Client> {
        self.0.upgrade().map(X11Client)
    }

    pub(super) fn take_activation_token(&self) -> Option<String> {
        let client = self.get_client()?;
        let state = client.0.borrow();
        let common = state.common.borrow();
        common.system_notifications.take_activation_token()
    }

    pub(super) fn drop_window(&self, x_window: u32) {
        let Some(client) = self.get_client() else {
            return;
        };
        let mut state = client.0.borrow_mut();

        if let Some(window_ref) = state.windows.remove(&x_window)
            && let Some(RefreshState::PeriodicRefresh {
                event_loop_token, ..
            }) = window_ref.refresh_state
        {
            state.loop_handle.remove(event_loop_token);
        }
        if state.mouse_focused_window == Some(x_window) {
            state.mouse_focused_window = None;
            state.click.clicks.held.clear();
        }
        let had_focus = state.keyboard_focused_window == Some(x_window);
        if had_focus {
            state.keyboard_focused_window = None;
            state.reported_modifiers = None;
            // The next focused window must not continue the composition of this one.
            state.reset_compose();
        }
        if state.cursor_hidden_window == Some(x_window) {
            state.cursor_hidden_window = None;
        }
        state.cursor_styles.remove(&x_window);
        state.input_order.forget(x_window);
        let holds_input = state.input_order.is_holding();
        let X11ClientState {
            ximc, xim_handler, ..
        } = &mut *state;
        if let (Some(ximc), Some(xim_handler)) = (ximc, xim_handler)
            && let Some(input_context_id) = xim_handler.remove_window(x_window)
        {
            ximc.destroy_ic(xim_handler.im_id, input_context_id)
                .log_err();
        }

        let cancel_drag = state
            .xdnd_state
            .as_ref()
            .is_some_and(|drag| drag.target == x_window);
        drop(state);
        if had_focus {
            client.reset_ime();
        }
        if cancel_drag {
            client.end_xdnd(false);
        }
        client.forget_file_drag(x_window);
        // The app is closing the window, so it gets the input once it has done that.
        if holds_input {
            client.resume_events_later();
        }
    }

    pub(super) fn update_ime_position(
        &self,
        window: xproto::Window,
        bounds: Bounds<gpui::ScaledPixels>,
    ) {
        if let Some(client) = self.get_client() {
            client.set_ime_position(window, bounds);
        }
    }

    pub(super) fn end_ime_on_focus_lost(&self, window: &X11WindowStatePtr) {
        let Some(client) = self.get_client() else {
            return;
        };
        let should_reset = {
            let mut state = client.0.borrow_mut();
            let focus_loss = XimFocusLoss {
                focused_window: state.keyboard_focused_window == Some(window.x_window),
                xim_window: state
                    .xim_handler
                    .as_ref()
                    .is_some_and(|h| h.window == window.x_window),
                composing: state.composing,
                had_ime_focus: state.ime_focus.is_some(),
            };
            if focus_loss.focused_window || focus_loss.xim_window {
                state.ime_focus = None;
                state.reset_compose();
            }
            focus_loss.should_reset()
        };
        if should_reset {
            window.keep_composed_text();
            client.reset_ime();
        }
    }
}

#[derive(Clone, Copy)]
struct XimFocusLoss {
    focused_window: bool,
    xim_window: bool,
    composing: bool,
    had_ime_focus: bool,
}

impl XimFocusLoss {
    fn should_reset(self) -> bool {
        self.focused_window || (self.xim_window && (self.composing || self.had_ime_focus))
    }
}

/// A connection to an X server.
///
/// Not `Clone`: dropping it removes the connection's event-loop sources and forgets its windows.
/// The X connection itself closes once the last [`X11Client`] handle is gone.
pub(crate) struct X11Connection(X11Client);

impl std::ops::Deref for X11Connection {
    type Target = X11Client;

    fn deref(&self) -> &X11Client {
        &self.0
    }
}

impl Drop for X11Connection {
    fn drop(&mut self) {
        let mut state = self.0.0.borrow_mut();
        let mut common = state.common.borrow_mut();
        common.after_runnable = None;
        common.after_wake = None;
        drop(common);
        for token in std::mem::take(&mut state.registrations) {
            state.loop_handle.remove(token);
        }
        let refresh_tokens = state
            .windows
            .values_mut()
            .filter_map(|window| match window.refresh_state.take() {
                Some(RefreshState::PeriodicRefresh {
                    event_loop_token, ..
                }) => Some(event_loop_token),
                _ => None,
            })
            .collect::<Vec<_>>();
        for token in refresh_tokens {
            state.loop_handle.remove(token);
        }
        let windows = std::mem::take(&mut state.windows);
        drop(state);
        drop(windows);
    }
}

impl X11Connection {
    /// Connects to the X server `environment` names and registers its event sources on
    /// `handle`.
    ///
    /// Dropping the connection removes those sources, leaving the loop and `common` usable
    /// without X11.
    pub(crate) fn attach(
        handle: LoopHandle<'static, ()>,
        common: Rc<RefCell<LinuxCommon>>,
        environment: &GraphicalEnvironment,
    ) -> anyhow::Result<Self> {
        let display = environment
            .x11_display
            .as_ref()
            .filter(|display| !display.is_empty())
            .context("DISPLAY is not set")?
            .to_str()
            .context("DISPLAY is not valid UTF-8")?;
        let display_name =
            std::ffi::CString::new(display).context("X display name contains a NUL byte")?;
        let (xcb_connection, x_root_index) = XCBConnection::connect(Some(&display_name))
            .with_context(|| format!("failed to connect to X server {display:?}"))?;
        let (renderer_connection, _) = XCBConnection::connect(Some(&display_name))
            .with_context(|| format!("failed to connect the renderer to X server {display:?}"))?;
        xcb_connection.prefetch_extension_information(xkb::X11_EXTENSION_NAME)?;
        xcb_connection.prefetch_extension_information(randr::X11_EXTENSION_NAME)?;
        xcb_connection.prefetch_extension_information(render::X11_EXTENSION_NAME)?;
        xcb_connection.prefetch_extension_information(xinput::X11_EXTENSION_NAME)?;

        // Announce to X server that XInput up to 2.4 is supported.
        // Version 2.4 is needed for gesture events (GesturePinchBegin/Update/End).
        // The server responds with the highest version it supports; if < 2.4,
        // we must not request gesture event masks in XISelectEvents.
        let xinput_version = get_reply(
            || "XInput XiQueryVersion failed",
            xcb_connection.xinput_xi_query_version(2, 4),
        )?;
        anyhow::ensure!(
            xinput_version.major_version >= 2,
            "XInput version >= 2 required."
        );
        let supports_xinput_gestures = xinput_version.major_version > 2
            || (xinput_version.major_version == 2 && xinput_version.minor_version >= 4);
        // XInput 2.2 added the events of touchscreens.
        let supports_xinput_touch = xinput_version.major_version > 2
            || (xinput_version.major_version == 2 && xinput_version.minor_version >= 2);
        log::info!(
            "XInput version: {}.{}, gesture support: {}, touch support: {}",
            xinput_version.major_version,
            xinput_version.minor_version,
            supports_xinput_gestures,
            supports_xinput_touch,
        );

        let atoms = XcbAtoms::new(&xcb_connection)
            .context("Failed to get XCB atoms")?
            .reply()
            .context("Failed to get XCB atoms")?;

        let pointer_device_states =
            current_pointer_device_states(&xcb_connection, &atoms, &BTreeMap::new())
                .unwrap_or_default();

        // Sent when a monitor changes its mode, or is plugged in or removed.
        for screen in &xcb_connection.setup().roots {
            check_reply(
                || "Failed to select RandR events",
                xcb_connection.randr_select_input(screen.root, randr::NotifyMask::SCREEN_CHANGE),
            )
            .log_err();
        }

        let root = xcb_connection.setup().roots[0].root;
        let compositor_selection = watch_compositor(&xcb_connection, x_root_index);
        let compositor_present = check_compositor_present(&xcb_connection, compositor_selection);
        let supported_atoms = read_net_supported(&xcb_connection, &atoms, root);
        let gtk_frame_extents_supported = supported_atoms.contains(&atoms._GTK_FRAME_EXTENTS);
        let net_moveresize_supported_by_screen: Rc<[bool]> = xcb_connection
            .setup()
            .roots
            .iter()
            .enumerate()
            .map(|(index, screen)| {
                // Screen 0's list was already read above; avoid a second round trip.
                if index == 0 {
                    supported_atoms.contains(&atoms._NET_MOVERESIZE_WINDOW)
                } else {
                    read_net_supported(&xcb_connection, &atoms, screen.root)
                        .contains(&atoms._NET_MOVERESIZE_WINDOW)
                }
            })
            .collect();
        for screen in &xcb_connection.setup().roots {
            // The root window is told when only the list of monitors changes, for example by
            // `xrandr --setmonitor`.
            let mut events = EventMask::STRUCTURE_NOTIFY;
            if screen.root == root {
                // The desktop's settings, such as the scale, are in a property of the first one.
                events |= EventMask::PROPERTY_CHANGE;
            }
            check_reply(
                || "Failed to select the events of the root window",
                xcb_connection.change_window_attributes(
                    screen.root,
                    &ChangeWindowAttributesAux::new().event_mask(events),
                ),
            )
            .log_err();
        }
        let client_side_decorations_supported = compositor_present && gtk_frame_extents_supported;
        log::info!(
            "x11: compositor present: {}, gtk_frame_extents_supported: {}",
            compositor_present,
            gtk_frame_extents_supported
        );

        let xkb = get_reply(
            || "Failed to initialize XKB extension",
            xcb_connection
                .xkb_use_extension(XKB_X11_MIN_MAJOR_XKB_VERSION, XKB_X11_MIN_MINOR_XKB_VERSION),
        )?;
        anyhow::ensure!(xkb.supported, "X server does not support XKB");

        let events = xkb::EventType::STATE_NOTIFY
            | xkb::EventType::MAP_NOTIFY
            | xkb::EventType::NEW_KEYBOARD_NOTIFY;
        let map_notify_parts = xkb::MapPart::KEY_TYPES
            | xkb::MapPart::KEY_SYMS
            | xkb::MapPart::MODIFIER_MAP
            | xkb::MapPart::EXPLICIT_COMPONENTS
            | xkb::MapPart::KEY_ACTIONS
            | xkb::MapPart::KEY_BEHAVIORS
            | xkb::MapPart::VIRTUAL_MODS
            | xkb::MapPart::VIRTUAL_MOD_MAP;
        check_reply(
            || "Failed to select XKB events",
            xcb_connection.xkb_select_events(
                xkb::ID::USE_CORE_KBD.into(),
                0u8.into(),
                events,
                map_notify_parts,
                map_notify_parts,
                &xkb::SelectEventsAux::new(),
            ),
        )?;
        // Otherwise the server reports each repeat of a held key as a release and a press. They
        // look like real ones when they don't arrive together.
        let repeat_flag = xkb::PerClientFlag::DETECTABLE_AUTO_REPEAT;
        let detectable_auto_repeat = get_reply(
            || "Failed to enable detectable auto-repeat",
            xcb_connection.xkb_per_client_flags(
                xkb::ID::USE_CORE_KBD.into(),
                repeat_flag,
                repeat_flag,
                xkb::BoolCtrl::default(),
                xkb::BoolCtrl::default(),
                xkb::BoolCtrl::default(),
            ),
        )
        .log_err()
        .is_some_and(|reply| {
            reply.supported.contains(repeat_flag) && reply.value.contains(repeat_flag)
        });

        let xkb_context = new_xkb_context()?;
        let xkb_device_id = xkbc::x11::get_core_keyboard_device_id(&xcb_connection);
        let xkb_state = read_xkb_state(&xkb_context, &xcb_connection, xkb_device_id)?;
        let compose_loader = ComposeLoader::new(&xkb_context);
        let keyboard_layout = LinuxKeyboardLayout::from_xkb(&xkb_state);

        let xsettings_selection =
            watch_xsettings(&xcb_connection, atoms._XSETTINGS_SETTINGS, x_root_index);
        let resource_database = x11rb::resource_manager::new_from_default(&xcb_connection)
            .context("Failed to create resource database")?;
        let scale_factor = get_scale_factor(&xcb_connection, &resource_database, x_root_index);
        let desktop_settings = desktop_settings(&xcb_connection, x_root_index);
        let mut click = ClickState::default();
        click.set_limits(
            desktop_settings.double_click_interval,
            desktop_settings.double_click_distance,
        );
        if xft_asks_for_grayscale(&resource_database, &desktop_settings) {
            common
                .borrow()
                .text_system
                .set_system_rendering_mode(SystemTextRenderingMode::Grayscale);
        }
        let cursor_handle = cursor::Handle::new(&xcb_connection, x_root_index, &resource_database)
            .context("Failed to initialize cursor theme handler")?
            .reply()
            .context("Failed to initialize cursor theme handler")?;

        let clipboard = Clipboard::new(display).context("Failed to initialize clipboard")?;

        let screen = &xcb_connection.setup().roots[x_root_index];
        watch_clipboard(&xcb_connection, screen.root)
            .context("X11: Failed to watch the clipboard")
            .log_err();
        let compositor_gpu = detect_compositor_gpu(&xcb_connection, screen);
        // A failed question counts as a server with GLX, which changes nothing.
        let has_glx = !matches!(xcb_connection.extension_information("GLX"), Ok(None));
        gpui_renderer_wgpu::set_x_server_has_glx(has_glx);

        let xcb_connection = Rc::new(xcb_connection);

        let xim_selection = watch_input_method(&xcb_connection, x_root_index);

        let background_executor = common.borrow().foreground_executor.background_executor();
        let connection = X11Connection(X11Client(Rc::new_cyclic(|this| {
            RefCell::new(X11ClientState {
                this: X11ClientStatePtr(this.clone()),
                registrations: Vec::new(),
                gpu_recovery: Default::default(),
                graphical_environment: GraphicalEnvironment {
                    activation_token: None,
                    ..environment.clone()
                },
                modifiers: Modifiers::default(),
                capslock: Capslock::default(),
                reported_modifiers: None,
                loop_handle: handle.clone(),
                common,
                click,
                desktop_settings,
                pinch_scale: 1.0,
                renderer_context: RendererContext::new(Default::default()),
                compositor_gpu,
                scale_factor,

                xkb_context,
                xcb_connection,
                renderer_connection: Rc::new(renderer_connection),
                xkb_device_id,
                client_side_decorations_supported,
                compositor_selection,
                net_moveresize_supported_by_screen,
                detectable_auto_repeat,
                x_root_index,
                resource_database,
                atoms,
                windows: FxHashMap::default(),
                mouse_focused_window: None,
                pointer_grabbed: None,
                pointer: PointerState::default(),
                keyboard_focused_window: None,
                xkb: xkb_state,
                keyboard_layout,
                ximc: None,
                xim_handler: None,
                xim_selection,
                xsettings_selection,

                compose_state: None,
                compose_loader: Some(compose_loader),
                compose_field: None,
                pre_edit_text: None,
                pre_key_char_down: None,
                monitor_refresh_rates: Vec::new(),
                held_key: None,
                composed_repeat: None,
                pressed_keys: Default::default(),
                composing: false,
                ime_focus: None,

                cursor_handle,
                cursor_styles: FxHashMap::default(),
                cursor_cache: FxHashMap::default(),
                cursor_hidden_window: None,
                invisible_cursor_cache: None,

                pointer_device_states,
                finger_scroll: FingerScroll::new(),

                supports_xinput_gestures,
                supports_xinput_touch,
                touches: Touches::default(),
                touch_devices: BTreeMap::new(),

                clipboard,
                clipboard_item: None,
                primary_item: None,
                xdnd_state: None,
                file_drag: None,
                drag_icon: None,
                file_drag_timer: None,
                dragged: None,
                drop_target: None,
                resumes_events: false,
                input_order: InputOrder::default(),
                times_input_order: false,
            })
        })));
        // From here on, `Drop` removes whatever was registered if a later step fails.
        connection.register_sources(&handle, background_executor)?;
        connection.connect_xim();
        let xcb_connection = connection.0.0.borrow().xcb_connection.clone();
        xcb_flush(&xcb_connection);
        Ok(connection)
    }
}

#[derive(Clone)]
pub(crate) struct X11Client(pub(crate) Rc<RefCell<X11ClientState>>);

impl X11Client {
    fn register_sources(
        &self,
        handle: &LoopHandle<'static, ()>,
        background_executor: gpui::BackgroundExecutor,
    ) -> anyhow::Result<()> {
        let this = self.0.borrow().this.clone();
        let xcb_connection = self.0.borrow().xcb_connection.clone();

        // Safety: Safe if xcb::Connection always returns a valid fd
        let fd = unsafe { FdWrapper::new(Rc::clone(&xcb_connection)) };
        let token = handle
            .insert_source(
                Generic::new_with_error::<EventHandlerError>(
                    fd,
                    calloop::Interest::READ,
                    calloop::Mode::Level,
                ),
                {
                    let this = this.clone();
                    let xcb_connection = xcb_connection.clone();
                    move |_readiness, _, _| {
                        if let Some(client) = this.get_client() {
                            client.process_x11_events(&xcb_connection)?;
                        }
                        Ok(calloop::PostAction::Continue)
                    }
                },
            )
            .map_err(|err| anyhow!("Failed to initialize X11 event source: {err:?}"))?;
        self.0.borrow_mut().registrations.push(token);

        let token = handle
            .insert_source(XDPEventSource::new(&background_executor), {
                let this = this.clone();
                let xcb_connection = xcb_connection.clone();
                move |event, _, _| {
                    let Some(client) = this.get_client() else {
                        return;
                    };
                    match event {
                        XDPEvent::WindowAppearance(appearance) => {
                            client.with_common(|common| common.appearance = appearance);
                            client.apply_appearance();
                        }
                        XDPEvent::TitlebarDoubleClick(action) => {
                            client.with_common(|common| {
                                common.titlebar_double_click = TitlebarDoubleClick::parse(&action);
                            });
                        }
                        XDPEvent::ButtonLayout(layout_str) => {
                            let layout = WindowButtonLayout::parse(&layout_str)
                                .log_err()
                                .unwrap_or_else(WindowButtonLayout::linux_default);
                            client.with_common(|common| common.button_layout = layout);
                            // Observers run inside the callback and can use the client.
                            let windows = client
                                .0
                                .borrow()
                                .windows
                                .values()
                                .map(|window| window.window.clone())
                                .collect::<Vec<_>>();
                            for window in windows {
                                window.set_button_layout();
                            }
                        }
                        XDPEvent::CursorTheme(_) | XDPEvent::CursorSize(_) => {
                            // We follow these through the resource database.
                        }
                        XDPEvent::TextRenderingMode(mode) => {
                            if client.with_common(|common| {
                                common.text_system.set_system_rendering_mode(mode)
                            }) {
                                for window in client.0.borrow().windows.values() {
                                    window.window.request_redraw();
                                }
                            }
                        }
                        XDPEvent::DoubleClickInterval(_) => {
                            // The settings manager says it, as it does for the X resources.
                        }
                        XDPEvent::TextScaleFactor(_) => {
                            // noop, the desktop already folds this into `Xft.dpi`, which
                            // the scale factor comes from.
                        }
                    }
                    // Observers' requests can read events into xcb's queue.
                    client.process_x11_events(&xcb_connection).log_err();
                }
            })
            .map_err(|err| anyhow!("Failed to initialize XDP event source: {err:?}"))?;
        self.0.borrow_mut().registrations.push(token);

        let common = self.0.borrow().common.clone();
        common.borrow_mut().after_wake = Some(Rc::new({
            let this = this.clone();
            move || {
                if let Some(client) = this.get_client() {
                    for window in client.0.borrow().windows.values() {
                        window.window.upload_again();
                    }
                }
            }
        }));

        // Runnables' requests can read events into xcb's queue, where they don't wake the loop.
        common.borrow_mut().after_runnable = Some(Rc::new(move || {
            if let Some(client) = this.get_client() {
                client.process_x11_events(&xcb_connection).log_err();
            }
        }));
        Ok(())
    }

    pub(crate) fn has_windows(&self) -> bool {
        !self.0.borrow().windows.is_empty()
    }

    pub(crate) fn graphical_environment(&self) -> GraphicalEnvironment {
        self.0.borrow().graphical_environment.clone()
    }

    fn is_synthetic_repeat_release(
        detectable_auto_repeat: bool,
        release: &xproto::KeyReleaseEvent,
        press: &xproto::KeyPressEvent,
    ) -> bool {
        // Detectable auto-repeat delivers releases only when a key is released.
        !detectable_auto_repeat
            && release.detail == press.detail
            && press.time.saturating_sub(release.time) <= 20
    }

    fn process_x11_events(&self, xcb_connection: &XCBConnection) -> Result<(), EventHandlerError> {
        let detectable_auto_repeat = self.0.borrow().detectable_auto_repeat;
        let started_at = Instant::now();
        loop {
            let mut events = Vec::new();
            let mut windows_to_refresh = FxHashSet::default();

            let mut last_key_release = None;

            // event handlers for new keyboard / remapping refresh the state without using event
            // details, this deduplicates them.
            let mut last_keymap_change_event: Option<Event> = None;

            loop {
                match xcb_connection.poll_for_event() {
                    Ok(Some(event)) => {
                        match event {
                            Event::Expose(expose_event) => {
                                if let Some(window) = self.get_window(expose_event.window) {
                                    window.update_cpu_surface(|surface| {
                                        surface.expose(&expose_event);
                                    });
                                }
                                windows_to_refresh.insert(expose_event.window);
                            }
                            Event::ShmCompletion(completion_event) => {
                                if let Some(window) = self.get_window(completion_event.drawable) {
                                    window.update_cpu_surface(|surface| {
                                        surface.copy_completed(completion_event);
                                    });
                                }
                            }
                            Event::KeyRelease(_) => {
                                // Only the latest release can pair with the next press for auto-repeat.
                                if let Some(release_event) = last_key_release.replace(event) {
                                    events.push(release_event);
                                }
                                if let Some(last_keymap_change_event) =
                                    last_keymap_change_event.take()
                                {
                                    events.push(last_keymap_change_event);
                                }
                            }
                            Event::KeyPress(key_press) => {
                                if let Some(last_keymap_change_event) =
                                    last_keymap_change_event.take()
                                {
                                    if let Some(last_key_release) = last_key_release.take() {
                                        events.push(last_key_release);
                                    }
                                    events.push(last_keymap_change_event);
                                }

                                if let Some(Event::KeyRelease(key_release)) =
                                    last_key_release.take()
                                {
                                    if !Self::is_synthetic_repeat_release(
                                        detectable_auto_repeat,
                                        &key_release,
                                        &key_press,
                                    ) {
                                        events.push(Event::KeyRelease(key_release));
                                    }
                                }
                                events.push(Event::KeyPress(key_press));
                            }
                            Event::XkbNewKeyboardNotify(_) | Event::XkbMapNotify(_) => {
                                if let Some(release_event) = last_key_release.take() {
                                    events.push(release_event);
                                }
                                last_keymap_change_event = Some(event);
                            }
                            Event::XinputMotion(motion) => {
                                if let Some(release_event) = last_key_release.take() {
                                    events.push(release_event);
                                }
                                // Many moves can queue up while a frame is drawn.
                                if let Some(Event::XinputMotion(last)) = events.last_mut()
                                    && supersedes_motion(&motion, last)
                                {
                                    *last = motion;
                                } else {
                                    events.push(Event::XinputMotion(motion));
                                }
                            }
                            _ => {
                                if let Some(release_event) = last_key_release.take() {
                                    events.push(release_event);
                                }
                                events.push(event);
                            }
                        }
                    }
                    Ok(None) => {
                        break;
                    }
                    Err(err @ ConnectionError::IoError(..)) => {
                        return Err(EventHandlerError::from(err));
                    }
                    Err(err) => {
                        let err = handle_connection_error(err);
                        log::warn!("error while polling for X11 events: {err:?}");
                        break;
                    }
                }
            }

            if let Some(release_event) = last_key_release.take() {
                events.push(release_event);
            }
            if let Some(keymap_change_event) = last_keymap_change_event.take() {
                events.push(keymap_change_event);
            }

            let should_stop = events.is_empty() && windows_to_refresh.is_empty();
            let events = events.into_iter().inspect(|event| {
                if let Event::XinputLeave(event) = event
                    && event.mode == xinput::NotifyMode::NORMAL
                {
                    let mut state = self.0.borrow_mut();
                    if state.cursor_hidden_window == Some(event.event) {
                        state.restore_cursor_after_hide();
                    }
                }
            });
            if should_stop {
                // The queue is empty, so no answer of the input method is still in it.
                if self.give_up_input_method() {
                    continue;
                }
                break;
            }

            for event in events.into_iter() {
                let mut state = self.0.borrow_mut();
                let turn = input_turn(&event, &state.atoms);
                let event = state.input_order.take_in(turn, event);
                drop(state);
                if let Some(event) = event {
                    self.dispatch_event(event);
                }
                self.deliver_held_input();
            }

            for x_window in windows_to_refresh {
                if let Some(window) = self.get_window(x_window) {
                    window.refresh(RequestFrameOptions {
                        bypass_inactive_throttling: false,
                        require_presentation: true,
                        force_render: false,
                        signal_at: PlatformFrameSignal::capture(Instant::now),
                        signal_source: FrameRequestSource::NativeCallback,
                    });
                }
            }

            if started_at.elapsed() >= EVENT_TIME_SLICE {
                self.resume_events_later();
                break;
            }
        }
        Ok(())
    }

    fn dispatch_event(&self, mut event: Event) {
        if self.handle_file_drag_out(&event) {
            return;
        }
        let mut state = self.0.borrow_mut();
        if !state.has_xim() {
            drop(state);
            self.handle_event(event);
            return;
        }

        let Some((mut ximc, mut xim_handler)) = state.take_xim() else {
            return;
        };
        let xim_connected = xim_handler.connected;
        if let Event::ClientMessage(message) = &mut event
            && message.type_ == state.atoms._XIM_PROTOCOL
            && message.format == 32
        {
            xim_handler
                .messages
                .separate(message, &state.xcb_connection)
                .log_err();
        }
        drop(state);

        if let Event::ClientMessage(message) = &mut event {
            let state = self.0.borrow();
            if message.type_ == state.atoms._XIM_PROTOCOL {
                rewrite_message(message, &state.xcb_connection).log_err();
            }
        }
        let xim_filtered = ximc.filter_event(&event, &mut xim_handler);
        let xim_callback_event = xim_handler.last_callback_event.take();

        let mut state = self.0.borrow_mut();
        state.restore_xim(ximc, xim_handler);
        drop(state);

        if let Some(event) = xim_callback_event {
            self.handle_xim_callback_event(event);
        }

        match xim_filtered {
            Ok(handled) => {
                if handled {
                    return;
                }
                if xim_connected {
                    if let Event::KeyPress(key) = &event {
                        self.send_ime_position(key.event);
                    }
                    self.xim_handle_event(event);
                } else {
                    self.handle_event(event);
                }
            }
            Err(err) => {
                log::error!("XIMClientError: {}", err);
                self.disconnect_xim();
                self.handle_event(event);
            }
        }
    }

    /// Delivers the input that waits for an input method that has been silent for too long.
    fn give_up_input_method(&self) -> bool {
        let mut state = self.0.borrow_mut();
        if !state.input_order.is_holding() {
            return false;
        }
        state.input_order.give_up(Instant::now());
        drop(state);
        self.deliver_held_input()
    }

    /// Delivers the input that waited for the input method, as far as its answers allow.
    fn deliver_held_input(&self) -> bool {
        let mut delivered = false;
        loop {
            let event = self.0.borrow_mut().input_order.next();
            let Some(event) = event else {
                break;
            };
            self.dispatch_event(event);
            delivered = true;
        }

        let mut state = self.0.borrow_mut();
        if !state.input_order.is_holding() || state.times_input_order {
            return delivered;
        }
        let Some(time_left) = state.input_order.time_left(Instant::now()) else {
            return delivered;
        };
        let this = state.this.clone();
        let timer =
            state
                .loop_handle
                .insert_source(Timer::from_duration(time_left), move |_, (), _| {
                    if let Some(client) = this.get_client() {
                        let mut state = client.0.borrow_mut();
                        state.times_input_order = false;
                        let xcb_connection = state.xcb_connection.clone();
                        drop(state);
                        client.process_x11_events(&xcb_connection).log_err();
                    }
                    TimeoutAction::Drop
                });
        state.times_input_order = timer.map_err(|err| err.error).log_err().is_some();
        delivered
    }

    /// Handles more events once the event loop has run what else is due. The connection may have
    /// read them along with a reply, so its socket doesn't wake the loop.
    fn resume_events_later(&self) {
        let mut state = self.0.borrow_mut();
        if state.resumes_events {
            return;
        }
        let this = state.this.clone();
        let timer = state
            .loop_handle
            .insert_source(Timer::immediate(), move |_, (), _| {
                if let Some(client) = this.get_client() {
                    let mut state = client.0.borrow_mut();
                    state.resumes_events = false;
                    let xcb_connection = state.xcb_connection.clone();
                    drop(state);
                    client.process_x11_events(&xcb_connection).log_err();
                }
                TimeoutAction::Drop
            });
        state.resumes_events = timer.map_err(|err| err.error).log_err().is_some();
    }

    /// Connects to the input method if it runs. `enable_ime` follows once it is ready.
    fn connect_xim(&self) {
        let mut state = self.0.borrow_mut();
        let Some(selection) = state.xim_selection else {
            return;
        };
        let reply = get_reply(
            || "Failed to look for the X11 input method",
            state.xcb_connection.get_selection_owner(selection),
        );
        let owner = reply.log_err().map_or(x11rb::NONE, |reply| reply.owner);
        if owner == x11rb::NONE {
            return;
        }
        // `X11rbClient` makes a window for itself, doesn't tell which one, and leaves it behind.
        let Some(other_windows) = state.top_level_windows() else {
            return;
        };
        let xcb_connection = state.xcb_connection.clone();
        let ximc = X11rbClient::init(xcb_connection.clone(), state.x_root_index, None);
        let mut client_window = state.top_level_windows().unwrap_or_default();
        client_window.retain(|window| !other_windows.contains(window));
        let client_window = client_window.pop();
        let Some(ximc) = ximc.log_err() else {
            if let Some(client_window) = client_window {
                xcb_connection.destroy_window(client_window).log_err();
            }
            return;
        };
        let mut xim_handler = XimHandler::new();
        xim_handler.client_window = client_window;
        xim_handler.window = state.keyboard_focused_window.unwrap_or_default();
        state.restore_xim(ximc, xim_handler);

        // fcitx 5 before 5.1.13 can overlook a request that arrives while it starts, until the
        // next event wakes it up.
        let wake_up = ClientMessageEvent::new(32, owner, selection, [0; 5]);
        let this = state.this.clone();
        let executor = state.common.borrow().foreground_executor.clone();
        let background_executor = executor.background_executor();
        executor
            .spawn(async move {
                for attempt in 0..6 {
                    let delay = Duration::from_millis(100 << attempt);
                    background_executor.timer(delay).await;
                    let Some(client) = this.get_client() else {
                        return;
                    };
                    let state = client.0.borrow();
                    if !state.has_xim() || state.has_input_context() {
                        return;
                    }
                    let connection = &state.xcb_connection;
                    connection
                        .send_event(false, owner, EventMask::NO_EVENT, wake_up)
                        .log_err();
                    xcb_flush(connection);
                }
            })
            .detach();
    }

    /// Sends the next keys to the window, and keeps the text of an unfinished composition there.
    fn disconnect_xim(&self) {
        let mut state = self.0.borrow_mut();
        state.ximc = None;
        state.input_order.forget_all();
        let Some(xim_handler) = state.xim_handler.take() else {
            return;
        };
        if let Some(client_window) = xim_handler.client_window {
            state.xcb_connection.destroy_window(client_window).log_err();
        }
        let was_composing = std::mem::take(&mut state.composing);
        drop(state);
        if was_composing && let Some(window) = self.get_window(xim_handler.window) {
            window.handle_ime(ImeInput::UnmarkText);
            window.forget_composed_text();
        }
    }

    pub(crate) fn enable_ime(&self) {
        let mut state = self.0.borrow_mut();
        if !state.has_xim() {
            drop(state);
            self.connect_xim();
            return;
        }
        if !state.has_input_context() {
            return;
        }

        let Some((mut ximc, mut xim_handler)) = state.take_xim() else {
            return;
        };
        let mut ic_attributes = ximc
            .build_ic_attributes()
            .push(AttributeName::InputStyle, InputStyle::PREEDIT_CALLBACKS)
            .push(AttributeName::ClientWindow, xim_handler.window)
            .push(AttributeName::FocusWindow, xim_handler.window);

        let window_id = state.keyboard_focused_window;
        drop(state);
        if let Some(window_id) = window_id {
            let Some(window) = self.get_window(window_id) else {
                log::error!("Failed to get window for IME positioning");
                let mut state = self.0.borrow_mut();
                state.ximc = Some(ximc);
                state.xim_handler = Some(xim_handler);
                return;
            };
            if let Some(scaled_area) = window.get_ime_area() {
                ic_attributes =
                    ic_attributes.nested_list(xim::AttributeName::PreeditAttributes, |b| {
                        b.push(
                            xim::AttributeName::SpotLocation,
                            xim::Point {
                                x: u32::from(scaled_area.origin.x + scaled_area.size.width) as i16,
                                y: u32::from(scaled_area.origin.y + scaled_area.size.height) as i16,
                            },
                        );
                    });
            }
        }
        let im_id = xim_handler.im_id;
        if let Some(input_context_id) = xim_handler.input_context(xim_handler.window) {
            ximc.set_ic_values(im_id, input_context_id, ic_attributes.build())
                .and_then(|()| ximc.set_focus(im_id, input_context_id))
                .log_err();
            xim_handler.focused_ic = Some(input_context_id);
        } else if xim_handler.request_input_context() {
            ximc.create_ic(im_id, ic_attributes.build()).log_err();
        }
        let mut state = self.0.borrow_mut();
        state.restore_xim(ximc, xim_handler);
    }

    /// Tells the input method where the caret is, because the next key can open its window there.
    fn send_ime_position(&self, window: xproto::Window) {
        let mut state = self.0.borrow_mut();
        let client = state.this.clone();
        let X11ClientState {
            ximc, xim_handler, ..
        } = &mut *state;
        if let (Some(ximc), Some(xim_handler)) = (ximc, xim_handler)
            && let Some(input_context_id) = xim_handler.input_context(window)
            && xim_handler.focused_ic.replace(input_context_id) != Some(input_context_id)
        {
            // IBus ignores the place of the caret in a context without the focus.
            ximc.set_focus(xim_handler.im_id, input_context_id)
                .log_err();
        }
        drop(state);
        let area = self
            .get_window(window)
            .and_then(|window| window.get_ime_area());
        if let Some(area) = area {
            client.update_ime_position(window, area);
        }
    }

    pub(crate) fn reset_ime(&self) {
        let mut state = self.0.borrow_mut();
        state.composing = false;
        if let Some(xim_handler) = state.xim_handler.as_mut() {
            xim_handler.clear_preedit();
        }
        if state.has_input_context()
            && let Some(mut ximc) = state.ximc.take()
        {
            let has_focus = state.keyboard_focused_window.is_some();
            if let Some(xim_handler) = state.xim_handler.as_mut() {
                if let Some(input_context_id) = xim_handler.input_context(xim_handler.window) {
                    ximc.reset_ic(xim_handler.im_id, input_context_id).ok();
                    if !has_focus {
                        ximc.unset_focus(xim_handler.im_id, input_context_id).ok();
                        xim_handler.focused_ic = None;
                    }
                }
            } else {
                log::error!("bug: xim handler not set in reset_ime");
            }
            state.ximc = Some(ximc);
        }
    }

    pub(super) fn is_composing_for_window(&self, window: xproto::Window) -> bool {
        let state = self.0.borrow();
        (state.composing
            && state
                .xim_handler
                .as_ref()
                .is_some_and(|h| h.window == window))
            || (state.keyboard_focused_window == Some(window)
                && (state.pre_edit_text.is_some()
                    || state
                        .compose_state
                        .as_ref()
                        .is_some_and(|c| c.status() == xkbc::compose::Status::Composing)))
    }

    pub(super) fn end_ime_on_content_changed(&self, window: &X11WindowStatePtr) {
        let mut state = self.0.borrow_mut();
        let reset_xim = state.composing
            && state
                .xim_handler
                .as_ref()
                .is_some_and(|h| h.window == window.x_window);
        if state.keyboard_focused_window == Some(window.x_window) {
            state.reset_compose();
        }
        drop(state);
        if reset_xim {
            window.keep_composed_text();
            self.reset_ime();
        }
    }

    /// The interval at which a window refreshes, unless its refresh loop has stopped.
    #[cfg(test)]
    pub(crate) fn refresh_interval(&self, win: xproto::Window) -> Option<Duration> {
        // Events that were read along with a reply don't wake the event loop.
        let xcb_connection = self.0.borrow().xcb_connection.clone();
        self.process_x11_events(&xcb_connection).log_err();
        match self.0.borrow().windows.get(&win)?.refresh_state {
            Some(RefreshState::PeriodicRefresh { refresh_rate, .. }) => Some(refresh_rate),
            _ => None,
        }
    }

    pub(crate) fn get_window(&self, win: xproto::Window) -> Option<X11WindowStatePtr> {
        let state = self.0.borrow();
        state
            .windows
            .get(&win)
            .map(|window_reference| window_reference.window.clone())
    }

    fn is_root_window(&self, window: xproto::Window) -> bool {
        let state = self.0.borrow();
        let mut screens = state.xcb_connection.setup().roots.iter();
        screens.any(|screen| screen.root == window)
    }

    fn read_xdnd_data(
        &self,
        window: xproto::Window,
        property: xproto::Atom,
        selection_time: Option<xproto::Timestamp>,
    ) -> Option<()> {
        let mut state = self.0.borrow_mut();
        let atoms = state.atoms;
        if property != atoms.XDND_DATA && !(property == x11rb::NONE && selection_time.is_some()) {
            return None;
        }
        if selection_time.is_none()
            && state
                .windows
                .get(&window)
                .is_some_and(|window| window.xdnd_request_abandoned)
        {
            // Подтверждаем старые чанки, чтобы источник мог закончить передачу.
            state.delete_xdnd_property(window);
            return Some(());
        }
        let connection = state.xcb_connection.clone();
        let drag = state.xdnd_state.as_mut()?;
        let is_content = drag.requested_content.is_some();
        let request = drag.data.request_mut()?;
        if window != request.window || selection_time.is_some() == request.incremental.is_some() {
            return None;
        }
        if property == x11rb::NONE {
            if selection_time == Some(request.time) {
                drop(state);
                self.complete_xdnd_request(Err(XdndRequestFailure::Refused));
            }
            return None;
        }

        let remaining = request
            .incremental
            .as_ref()
            .map(|incr| XDND_MAX_BYTES - incr.bytes.len())
            .or(is_content.then_some(ExternalContent::MAX_BYTES));
        let limit = remaining.map_or(u32::MAX / 4, |bytes| bytes.div_ceil(4) as u32);
        let reply = xdnd_read_property(&connection, window, property, limit)
            .filter(|reply| reply.bytes_after == 0);
        let bytes = match (request.incremental.as_mut(), reply) {
            (None, Some(reply))
                if reply.type_ == atoms.INCR && reply.format == 32 && reply.value_len == 1 =>
            {
                // Удаление свойства подтверждает INCR. Заголовок содержит лишь оценку размера.
                request.incremental = Some(XdndIncremental::default());
                request.deadline = Instant::now() + XDND_TIMEOUT;
                return Some(());
            }
            (None, Some(reply)) if reply.type_ != atoms.INCR && reply.format == 8 => {
                Some(reply.value)
            }
            (Some(incr), Some(reply))
                if reply.type_ != atoms.INCR
                    && reply.format == 8
                    && incr.property_type.is_none_or(|atom| atom == reply.type_) =>
            {
                if reply.value.is_empty() {
                    Some(std::mem::take(&mut incr.bytes))
                } else if reply.value.len() <= XDND_MAX_BYTES - incr.bytes.len()
                    && incr.bytes.try_reserve(reply.value.len()).is_ok()
                {
                    incr.property_type = Some(reply.type_);
                    incr.bytes.extend(reply.value);
                    request.deadline = Instant::now() + XDND_TIMEOUT;
                    return Some(());
                } else {
                    None
                }
            }
            _ => None,
        };
        drop(state);
        self.complete_xdnd_request(bytes.ok_or(XdndRequestFailure::InvalidProperty))
    }

    fn complete_xdnd_request(&self, result: Result<Vec<u8>, XdndRequestFailure>) -> Option<()> {
        let requested_content = {
            let mut state = self.0.borrow_mut();
            state.xdnd_state.as_mut()?.requested_content.take()
        };
        if let Some(requested) = requested_content {
            return self.complete_xdnd_content_request(requested, result);
        }
        let abandoned = matches!(
            &result,
            Err(XdndRequestFailure::InvalidProperty | XdndRequestFailure::TimedOut)
        );
        let timed_out = matches!(&result, Err(XdndRequestFailure::TimedOut));
        let paths = result
            .ok()
            .as_deref()
            .and_then(|bytes| str::from_utf8(bytes).ok())
            .map(|file_list| gpui::ExternalPaths(paths_from_uri_list(file_list)))
            .filter(|paths| !paths.paths().is_empty());
        let mut state = self.0.borrow_mut();
        let drag = state.xdnd_state.as_mut()?;
        let success = paths.is_some();
        let new_data = if success {
            XdndData::Received
        } else if timed_out && !drag.drop_received {
            XdndData::RetryOnDrop
        } else if !timed_out && !drag.content.is_empty() {
            // A web page's address isn't a file, but there can be an image or text with it.
            XdndData::Content
        } else {
            XdndData::Failed
        };
        let has_content = matches!(new_data, XdndData::Content);
        let XdndData::Requested(request) = std::mem::replace(&mut drag.data, new_data) else {
            return None;
        };
        let (target, position) = (drag.target, drag.position);
        let drop_received = drag.drop_received;
        let content_input = (has_content && !drop_received).then(|| drag.content_input());
        state.close_xdnd_request(target, request, abandoned);
        drop(state);

        if has_content && drop_received {
            return self.request_xdnd_content();
        }
        if let Some(input) = content_input
            && let Some(window) = self.get_window(target)
        {
            window.handle_input(input);
        }

        if let Some(paths) = paths
            && let Some(window) = self.get_window(target)
        {
            window.handle_input(PlatformInput::FileDrop(FileDropEvent::Entered {
                position,
                paths,
            }));
        }
        if drop_received {
            self.end_xdnd(success);
        } else {
            self.0.borrow().answer_xdnd_position();
        }
        Some(())
    }

    /// Reads the content of a drop, one type after the other, and ends the drag after the last.
    fn request_xdnd_content(&self) -> Option<()> {
        let mut state = self.0.borrow_mut();
        let mut drag = state.xdnd_state.take()?;
        while let Some((drag_type, requested)) = drag.next_content() {
            let request = state.request_xdnd_content(&drag, drag_type, &requested);
            if let Some(request) = request.log_err() {
                drag.data = XdndData::Requested(request);
                drag.requested_content = Some(requested);
                state.xdnd_state = Some(drag);
                return Some(());
            }
        }
        let success = drag.file_written || !drag.received_content.is_empty();
        state.xdnd_state = Some(drag);
        drop(state);
        self.end_xdnd(success)
    }

    fn complete_xdnd_content_request(
        &self,
        requested: RequestedContent,
        result: Result<Vec<u8>, XdndRequestFailure>,
    ) -> Option<()> {
        let mut state = self.0.borrow_mut();
        let drag = state.xdnd_state.as_mut()?;
        let XdndData::Requested(request) = std::mem::replace(&mut drag.data, XdndData::Content)
        else {
            return None;
        };
        let abandoned = !matches!(result, Ok(_) | Err(XdndRequestFailure::Refused));
        if matches!(result, Err(XdndRequestFailure::TimedOut)) {
            // The source would not send the rest either.
            drag.clear_content();
        }
        match requested {
            RequestedContent::Entry(format) => {
                let entry = result.ok().and_then(|bytes| format.entry(bytes));
                drag.received_content.extend(entry);
            }
            RequestedContent::File(FileSource::DirectSave) => match result.as_deref() {
                Ok([b'S', ..]) => {
                    drag.file_written = true;
                    drag.clear_content();
                }
                Ok([b'E', ..]) => drag.clear_content(),
                // The source can't write there and may send the bytes instead.
                Ok(_) | Err(_) => {}
            },
            RequestedContent::File(FileSource::Contents) => {
                if let (DragContent::File(files, _), Ok(bytes)) = (&drag.content, result)
                    && !bytes.is_empty()
                {
                    let written = files.create_file(0).and_then(|file| {
                        let mut file = file.ok_or(std::io::ErrorKind::InvalidFilename)?;
                        std::io::Write::write_all(&mut file, &bytes)
                    });
                    drag.file_written = written.log_err().is_some();
                }
            }
        }
        let target = drag.target;
        state.close_xdnd_request(target, request, abandoned);
        drop(state);
        self.request_xdnd_content()
    }

    fn end_xdnd(&self, success: bool) -> Option<()> {
        let mut state = self.0.borrow_mut();
        let Xdnd {
            source,
            target,
            position,
            data,
            drop_received,
            content,
            content_entered,
            received_content,
            file_written,
            drag_type: _,
            drop_time: _,
            requested_content: _,
        } = state.xdnd_state.take()?;
        let has_content = file_written || !received_content.is_empty();
        let entered = matches!(data, XdndData::Received) || content_entered || has_content;
        if let XdndData::Requested(request) = data {
            state.close_xdnd_request(target, request, true);
        }
        let connection = state.xcb_connection.clone();
        let atoms = state.atoms;
        let is_blocked = state.is_blocked(target);
        drop(state);

        let window = self.get_window(target).filter(|_| entered);
        let success = success && !is_blocked && window.is_some();
        let events = if !success {
            vec![FileDropEvent::Pending { position }, FileDropEvent::Exited]
        } else if !has_content {
            vec![FileDropEvent::Submit { position }]
        } else {
            match content {
                DragContent::Entries(_) => deliver_entries(received_content, position),
                DragContent::File(files, _) if files.is_written() => files.deliver(position),
                DragContent::File(files, _) => {
                    self.deliver_later(files, target, position);
                    vec![FileDropEvent::Exited]
                }
            }
        };
        let success = success && (file_written || has_delivered(&events));
        if let Some(window) = window {
            if success {
                // GPUI activates the app during the drop.
                self.0.borrow_mut().drop_target = Some(target);
            }
            for event in events {
                window.handle_input(PlatformInput::FileDrop(event));
            }
            if success {
                self.0.borrow_mut().drop_target = None;
            }
        }
        if drop_received {
            xdnd_send_finished(&connection, &atoms, target, source, success);
        }
        Some(())
    }

    /// Delivers files that the source writes only once the drag is over.
    fn deliver_later(
        &self,
        files: gpui::PromisedFiles,
        target: xproto::Window,
        position: Point<Pixels>,
    ) {
        let client = Rc::downgrade(&self.0);
        let executor = self.with_common(|common| common.foreground_executor.clone());
        let timer = executor.background_executor();
        let deliver = async move {
            if !wait_for_saved_files(&files, &timer).await {
                return;
            }
            // Another drag may be over a window by now.
            loop {
                let Some(state) = client.upgrade() else {
                    return;
                };
                if state.borrow().xdnd_state.is_none() {
                    break;
                }
                drop(state);
                timer.timer(Duration::from_millis(100)).await;
            }
            let Some(client) = client.upgrade().map(X11Client) else {
                return;
            };
            let Some(window) = client.get_window(target) else {
                return;
            };
            if client.0.borrow().is_blocked(target) {
                return;
            }
            client.0.borrow_mut().drop_target = Some(target);
            for event in files.deliver(position) {
                window.handle_input(PlatformInput::FileDrop(event));
            }
            client.0.borrow_mut().drop_target = None;
        };
        executor.spawn(deliver).detach();
    }

    fn handle_event(&self, event: Event) -> Option<()> {
        if let Event::PropertyNotify(event) = &event {
            let xsettings = self.0.borrow().atoms._XSETTINGS_SETTINGS;
            if [AtomEnum::RESOURCE_MANAGER.into(), xsettings].contains(&event.atom) {
                self.follow_desktop_settings();
                return Some(());
            }
        }
        if let Event::XfixesSelectionNotify(event) = &event {
            let mut state = self.0.borrow_mut();
            if state.xim_selection == Some(event.selection) {
                drop(state);
                // The input method started, restarted or ended.
                self.disconnect_xim();
                self.connect_xim();
                return Some(());
            }
            if state.compositor_selection == Some(event.selection) {
                drop(state);
                self.follow_compositor();
                return Some(());
            }
            if state.xsettings_selection == Some(event.selection) {
                let connection = state.xcb_connection.clone();
                let settings = state.atoms._XSETTINGS_SETTINGS;
                drop(state);
                // The desktop's settings manager started, or another one replaced it. It may set its
                // settings later.
                if watch_xsettings_of(&connection, event.owner, settings) {
                    self.follow_desktop_settings();
                }
                return Some(());
            }
            let state = &mut *state;
            let item = if event.selection == xproto::Atom::from(AtomEnum::PRIMARY) {
                &mut state.primary_item
            } else {
                &mut state.clipboard_item
            };
            // The event may be older than our last copy, which the app can still paste.
            if item.is_some() && !state.clipboard.owns_selection(event.selection) {
                *item = None;
            }
            return Some(());
        }
        match event {
            Event::UnmapNotify(event) => {
                let mut state = self.0.borrow_mut();
                if let Some(window_ref) = state.windows.get_mut(&event.window) {
                    window_ref.is_mapped = false;
                }
                handle_visibility_changed(state, event.window);
            }
            Event::MapNotify(event) => {
                let mut state = self.0.borrow_mut();
                if let Some(window_ref) = state.windows.get_mut(&event.window) {
                    window_ref.is_mapped = true;
                }
                handle_visibility_changed(state, event.window);
            }
            Event::VisibilityNotify(event) => {
                let mut state = self.0.borrow_mut();
                if let Some(window_ref) = state.windows.get_mut(&event.window) {
                    window_ref.last_visibility = event.state;
                }
                handle_visibility_changed(state, event.window);
            }
            Event::ClientMessage(event) if self.0.borrow().atoms.is_ping(&event) => {
                self.get_window(event.window)?.answer_ping(event);
            }
            Event::ClientMessage(event) => {
                let window = self.get_window(event.window)?;
                let [source, _, arg2, arg3, _] = event.data.as_data32();
                let delete_window_atom = self.0.borrow().atoms.WM_DELETE_WINDOW;

                if source == delete_window_atom {
                    if window.should_close() {
                        // window "x" button clicked by user
                        // Rest of the close logic is handled in drop_window()
                        window.close();
                    }
                    return Some(());
                }

                if source == self.0.borrow().atoms._NET_WM_SYNC_REQUEST {
                    window.state.borrow_mut().last_sync_counter =
                        Some(x11rb::protocol::sync::Int64 {
                            lo: arg2,
                            hi: arg3 as i32,
                        })
                }

                if event.format != 32 {
                    return None;
                }
                let mut state = self.0.borrow_mut();
                let atoms = state.atoms;
                if event.type_ == atoms.XdndEnter {
                    let supported_text = [
                        atoms.TEXT_PLAIN_UTF8,
                        atoms.TEXT_PLAIN,
                        atoms.UTF8_STRING,
                        atoms.TEXT,
                        atoms.STRING,
                    ];
                    let offered = xdnd_offered_atoms(event.data, |source| {
                        get_reply(
                            || "Failed to get XDnD supported atoms",
                            state.xcb_connection.get_property(
                                false,
                                source,
                                atoms.XdndTypeList,
                                AtomEnum::ANY,
                                0,
                                1024,
                            ),
                        )
                        .log_with_level(Level::Warn)
                    });
                    let drag_type = xdnd_preferred_atom(
                        offered.iter().copied(),
                        atoms.TextUriList,
                        &supported_text,
                    );
                    let content =
                        state.offered_xdnd_content(source, &offered, window.accepted_content());
                    // GPUI still has the text that comes back into the window it was dragged out of.
                    let returns = state.dragged.as_ref().is_some_and(|dragged| {
                        dragged.is_text && [source, event.window] == [dragged.source; 2]
                    });
                    drop(state);
                    self.end_xdnd(false);
                    self.0.borrow_mut().xdnd_state = Some(Xdnd {
                        source,
                        target: event.window,
                        drag_type,
                        position: Point::default(),
                        data: if returns {
                            XdndData::Returned
                        } else if drag_type != atoms.TextUriList && !content.is_empty() {
                            XdndData::Content
                        } else if drag_type == x11rb::NONE {
                            XdndData::Failed
                        } else {
                            XdndData::Unrequested
                        },
                        drop_received: false,
                        drop_time: x11rb::CURRENT_TIME,
                        content,
                        content_entered: false,
                        requested_content: None,
                        received_content: Vec::new(),
                        file_written: false,
                    });
                    return Some(());
                }

                let drag = state.xdnd_state.as_ref()?;
                if drag.source != source || drag.target != event.window {
                    return None;
                }
                if event.type_ == atoms.XdndLeave {
                    drop(state);
                    self.end_xdnd(false);
                } else if event.type_ == atoms.XdndPosition && !drag.drop_received {
                    // The pointer may be elsewhere by now, so use the position in the message.
                    let root = state.xcb_connection.setup().roots[state.x_root_index].root;
                    let (root_x, root_y) = ((arg2 >> 16) as i16, arg2 as i16);
                    let position = get_reply(
                        || "Failed to translate XDnD position",
                        state.xcb_connection.translate_coordinates(
                            root,
                            event.window,
                            root_x,
                            root_y,
                        ),
                    )
                    .map(|pos| {
                        Point::new(
                            px(pos.dst_x as f32 / state.scale_factor),
                            px(pos.dst_y as f32 / state.scale_factor),
                        )
                    })
                    .unwrap_or(drag.position);
                    state.start_xdnd_request(arg3);
                    let drag = state.xdnd_state.as_mut()?;
                    drag.position = position;
                    let input = match drag.data {
                        XdndData::Received => {
                            Some(PlatformInput::FileDrop(FileDropEvent::Pending { position }))
                        }
                        XdndData::Returned => {
                            drag.data = XdndData::Received;
                            Some(PlatformInput::FileDrop(FileDropEvent::Entered {
                                position,
                                paths: gpui::ExternalPaths::default(),
                            }))
                        }
                        XdndData::Content => Some(drag.content_input()),
                        XdndData::Unrequested
                        | XdndData::Requested(_)
                        | XdndData::RetryOnDrop
                        | XdndData::Failed => None,
                    };
                    state.answer_xdnd_position();
                    drop(state);
                    if let Some(input) = input {
                        window.handle_input(input);
                    }
                } else if event.type_ == atoms.XdndDrop {
                    let drag = state.xdnd_state.as_mut()?;
                    drag.drop_received = true;
                    drag.drop_time = arg2;
                    state.start_xdnd_request(arg2);
                    let accepted = match state.xdnd_state.as_ref()?.data {
                        XdndData::Unrequested | XdndData::Requested(_) | XdndData::RetryOnDrop => {
                            return None;
                        }
                        XdndData::Content => {
                            drop(state);
                            return self.request_xdnd_content();
                        }
                        XdndData::Received => true,
                        XdndData::Returned | XdndData::Failed => false,
                    };
                    drop(state);
                    self.end_xdnd(accepted);
                }
            }
            Event::SelectionNotify(event) => {
                if event.selection == self.0.borrow().atoms.XdndSelection {
                    self.read_xdnd_data(event.requestor, event.property, Some(event.time));
                }
            }
            // The focus isn't on this window, only the pointer is over it. If the window is unmapped
            // next, no event takes this back and it would stay active.
            Event::FocusIn(event) | Event::FocusOut(event)
                if event.detail == xproto::NotifyDetail::POINTER => {}
            Event::ConfigureNotify(event) if !self.is_root_window(event.window) => {
                let bounds = Bounds {
                    origin: Point {
                        x: event.x.into(),
                        y: event.y.into(),
                    },
                    size: Size {
                        width: event.width.into(),
                        height: event.height.into(),
                    },
                };
                let window = self.get_window(event.window)?;
                let is_synthetic = (event.response_type & 0x80) != 0;
                window
                    .set_bounds(bounds, is_synthetic)
                    .context("X11: Failed to set window bounds")
                    .log_err();
                self.report_pointer(&window);
                self.0
                    .borrow_mut()
                    .follow_monitor_refresh_rate(event.window);
            }
            Event::RandrScreenChangeNotify(randr::ScreenChangeNotifyEvent { root, .. })
            | Event::ConfigureNotify(xproto::ConfigureNotifyEvent { window: root, .. }) => {
                // Without a scale in the desktop's settings, it depends on the monitors.
                self.follow_desktop_settings();
                let mut state = self.0.borrow_mut();
                state.query_monitor_refresh_rates(root).log_err();
                let windows = state.windows.values().map(|window| window.window.clone());
                let windows = windows.collect::<Vec<_>>();
                for window in &windows {
                    state.follow_monitor_refresh_rate(window.x_window);
                }
                let callbacks = state.common.borrow().callbacks.clone();
                // GPUI reads the displays while it handles this.
                drop(state);
                for window in windows {
                    window.update_display();
                }
                callbacks.displays_changed.with(|callback| callback());
            }
            Event::PropertyNotify(event) => {
                if event.state == xproto::Property::NEW_VALUE {
                    self.read_xdnd_data(event.window, event.atom, None);
                }
                let window = self.get_window(event.window)?;
                window
                    .property_notify(event)
                    .context("X11: Failed to handle property notify")
                    .log_err();
                if event.atom == self.0.borrow().atoms._NET_WM_STATE {
                    handle_visibility_changed(self.0.borrow_mut(), event.window);
                }
            }
            // Another client grabbed the keyboard, for example for a global shortcut. The focus
            // stays with the window.
            Event::FocusIn(event) | Event::FocusOut(event)
                if event.mode == NotifyMode::GRAB || event.mode == NotifyMode::UNGRAB =>
            {
                // It often has the pointer too, for example for an overview of all windows.
                if event.mode == NotifyMode::UNGRAB {
                    self.leave_grabbed_pointer(event.event);
                }
            }
            // Follows each FocusIn. A release during a grab or without the focus never arrives,
            // but a key that is still down goes on repeating. The window kept the focus during a
            // grab, so it still waits for the release.
            Event::KeymapNotify(event) => {
                let mut state = self.0.borrow_mut();
                state.held_key.take_if(|key| !is_key_down(&event, *key));
                let released = state
                    .pressed_keys
                    .extract_if(|key, _| !is_key_down(&event, *key))
                    .collect::<Vec<_>>();
                let focused_window = state.keyboard_focused_window;
                let modifiers = modifiers_from_xkb(&state.xkb);
                let releases = released.into_iter().map(|(code, key)| {
                    let mut keystroke = keystroke_from_xkb(&state.xkb, modifiers, code.into());
                    keystroke.key = key;
                    PlatformInput::KeyUp(gpui::KeyUpEvent { keystroke })
                });
                let releases = releases.collect::<Vec<_>>();
                drop(state);
                let window = self.get_window(focused_window?)?;
                for release in releases {
                    window.handle_input(release);
                }
            }
            Event::FocusIn(event) => {
                let window = self.get_window(event.event)?;
                // Modifiers can change while no window has focus, and activation reads them.
                let mut state = self.0.borrow_mut();
                state.modifiers = modifiers_from_xkb(&state.xkb);
                state.capslock = capslock_from_xkb(&state.xkb);
                state.keyboard_focused_window = Some(event.event);
                if let Some(handler) = state.xim_handler.as_mut() {
                    handler.window = event.event;
                }
                drop(state);
                window.set_active(true);
                self.enable_ime();
                self.report_modifiers_change();
            }
            Event::FocusOut(event) => {
                let window = self.get_window(event.event)?;
                self.cancel_finger_scroll();
                let mut state = self.0.borrow_mut();
                // Set last scroll values to `None` so that a large delta isn't created if scrolling is done outside the window (the valuator is global)
                reset_all_pointer_device_scroll_positions(&mut state.pointer_device_states);
                state.keyboard_focused_window = None;
                state.pressed_keys.clear();
                state.reset_compose();
                state.restore_cursor_after_hide();
                let composing = state.composing;
                state.modifiers = Modifiers::default();
                let reported_modifiers = state.reported_modifiers.take();
                drop(state);
                window.set_active(false);
                // The releases go to another window. A window behind a dialog may have missed one
                // before. An app can close the window as soon as it is inactive.
                if let Some((modifiers, capslock)) = reported_modifiers
                    && (modifiers != Modifiers::default() || window.is_blocked())
                    && self.get_window(event.event).is_some()
                {
                    window.handle_input(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                        modifiers: Modifiers::default(),
                        capslock,
                    }));
                }
                self.reset_ime();
                // Not every input method sends the composed text when it is reset. An accent of our
                // own compose state goes.
                if composing {
                    window.commit_composed_text();
                } else {
                    window.handle_ime(ImeInput::DeleteText);
                }
                // The user went to another window through the program that grabbed the pointer, for
                // example through its menu.
                self.leave_grabbed_pointer(event.event);
            }
            Event::XkbNewKeyboardNotify(_) | Event::XkbMapNotify(_) => {
                let mut state = self.0.borrow_mut();
                // Another program can change the keymap again while it is read. Keep the last one
                // then, the next change sends its own event.
                state.xkb = read_xkb_state(
                    &state.xkb_context,
                    &state.xcb_connection,
                    state.xkb_device_id,
                )
                .log_err()?;
                drop(state);
                self.handle_keyboard_layout_change();
            }
            Event::XkbStateNotify(event) => {
                let mut state = self.0.borrow_mut();
                let changed = state.xkb.update_mask(
                    event.base_mods.into(),
                    event.latched_mods.into(),
                    event.locked_mods.into(),
                    event.base_group as u32,
                    event.latched_group as u32,
                    event.locked_group.into(),
                );
                drop(state);
                self.report_modifiers_change();

                // Layout changes also apply while another app has focus.
                if changed & STATE_LAYOUT_EFFECTIVE != 0 {
                    self.handle_keyboard_layout_change();
                }
            }
            Event::KeyPress(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();

                let modifiers = modifiers_from_state(event.state);
                state.modifiers = modifiers;
                state.pre_key_char_down.take();
                let key_event_state = xkb_state_for_key_event(&state.xkb, event.state);

                let keystroke = 'key: {
                    let code = event.detail.into();
                    let mut keystroke = keystroke_from_xkb(&key_event_state, modifiers, code);
                    let keysym = key_event_state.key_get_one_sym(code);

                    let composing = |state: &X11ClientState| {
                        state.compose_state.as_ref().is_some_and(|compose| {
                            matches!(
                                compose.status(),
                                xkbc::Status::Composed | xkbc::Status::Composing
                            )
                        })
                    };
                    let types_text = modifiers.is_subset_of(&Modifiers::shift());
                    if state.held_key == Some(event.detail)
                        && let Some(composed) = &state.composed_repeat
                        && composing(&state)
                    {
                        break 'key if types_text {
                            composed.clone()
                        } else {
                            keystroke
                        };
                    }

                    if keysym.is_modifier_key() {
                        return Some(());
                    }

                    // Keys with other modifiers insert no text, so they don't compose it either.
                    let state_mut = &mut *state;
                    if types_text
                        && let Some(mut compose_state) = take_compose_state(
                            &mut state_mut.compose_state,
                            &mut state_mut.compose_loader,
                        )
                    {
                        if let Some(field) = state.compose_field.take() {
                            drop(state);
                            let continues = field.continues_in(window.compose_field());
                            state = self.0.borrow_mut();
                            if !continues {
                                compose_state.reset();
                                state.pre_edit_text = None;
                            }
                        }
                        let ime_inputs = compose_key_press(
                            &mut compose_state,
                            &mut state.pre_edit_text,
                            &mut keystroke,
                            keysym,
                        );
                        let is_waiting = compose_state.status() == xkbc::Status::Composing;
                        state.compose_state = Some(compose_state);
                        drop(state);
                        for input in ime_inputs {
                            window.handle_ime(input);
                        }
                        let field = is_waiting.then(|| window.compose_field());
                        state = self.0.borrow_mut();
                        state.compose_field = field;
                    }
                    state.composed_repeat =
                        (types_text && composing(&state)).then(|| keystroke.clone());
                    keystroke
                };
                let is_held = state.held_key.replace(event.detail) == Some(event.detail);
                if !is_held {
                    state
                        .pressed_keys
                        .insert(event.detail, keystroke.key.clone());
                }
                drop(state);
                window.handle_input(PlatformInput::KeyDown(gpui::KeyDownEvent {
                    keystroke,
                    is_held,
                    prefer_character_input: false,
                }));
            }
            Event::KeyRelease(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();

                let modifiers = modifiers_from_state(event.state);
                state.modifiers = modifiers;
                let key_event_state = xkb_state_for_key_event(&state.xkb, event.state);

                let keystroke = {
                    let code = event.detail.into();
                    let mut keystroke = keystroke_from_xkb(&key_event_state, modifiers, code);
                    let keysym = key_event_state.key_get_one_sym(code);

                    if keysym.is_modifier_key() {
                        return Some(());
                    }

                    // Shift may be up already, or a dead key composed another character.
                    if let Some(key) = state.pressed_keys.remove(&event.detail) {
                        keystroke.key = key;
                    }
                    keystroke
                };
                state.held_key.take_if(|held| *held == event.detail);
                drop(state);
                window.handle_input(PlatformInput::KeyUp(gpui::KeyUpEvent { keystroke }));
            }
            Event::XinputButtonPress(event) => {
                if matches!(
                    button_or_scroll_from_event_detail(event.detail),
                    Some(ButtonOrScroll::Button(_))
                ) {
                    self.commit_accent_of_other_window(event.event);
                }
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();

                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;

                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                state.pointer = PointerState {
                    position,
                    root: (event.root_x, event.root_y),
                    buttons: event.button_mask.first().unwrap_or(&0) | button_bit(event.detail),
                };

                let button_or_scroll = button_or_scroll_from_event_detail(event.detail);
                // The wheel presses buttons too, but scrolling leaves a composition in place.
                if matches!(button_or_scroll, Some(ButtonOrScroll::Button(_))) {
                    drop(state);
                    self.end_composition_on_press(&window);
                    state = self.0.borrow_mut();
                }
                match button_or_scroll {
                    Some(ButtonOrScroll::Button(button)) => {
                        let window_id = window.state.borrow().handle.window_id();
                        let click_count =
                            state.click.press(window_id, button, position, event.time);

                        drop(state);
                        window.handle_input(PlatformInput::MouseDown(gpui::MouseDownEvent {
                            button,
                            position,
                            modifiers,
                            click_count,
                            first_mouse: false,
                        }));
                    }
                    Some(ButtonOrScroll::Scroll(direction)) => {
                        let scrolls_by_button = state
                            .pointer_device_states
                            .get(&event.sourceid)
                            .is_some_and(|pointer| scrolls_by_button(pointer, &direction));
                        drop(state);
                        // Emulated scroll button presses are sent simultaneously with smooth scrolling XinputMotion events.
                        // Since handling those events does the scrolling, they are skipped here,
                        // unless the motion had no earlier value to take a delta from.
                        if scrolls_by_button
                            || !event
                                .flags
                                .contains(xinput::PointerEventFlags::POINTER_EMULATED)
                        {
                            let scroll_delta = match direction {
                                ScrollDirection::Up => Point::new(0.0, SCROLL_LINES),
                                ScrollDirection::Down => Point::new(0.0, -SCROLL_LINES),
                                ScrollDirection::Left => Point::new(SCROLL_LINES, 0.0),
                                ScrollDirection::Right => Point::new(-SCROLL_LINES, 0.0),
                            };
                            window.handle_input(PlatformInput::Scroll(make_scroll_wheel_event(
                                position,
                                scroll_delta,
                                modifiers,
                            )));
                        }
                    }
                    None => {
                        log::error!("Unknown x11 button: {}", event.detail);
                    }
                }
            }
            Event::XinputButtonRelease(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;

                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                state.pointer = PointerState {
                    position,
                    root: (event.root_x, event.root_y),
                    buttons: event.button_mask.first().unwrap_or(&0) & !button_bit(event.detail),
                };
                match button_or_scroll_from_event_detail(event.detail) {
                    Some(ButtonOrScroll::Button(button)) => {
                        let click_count = state.click.clicks.release(button);
                        drop(state);
                        window.handle_input(PlatformInput::MouseUp(gpui::MouseUpEvent {
                            button,
                            position,
                            modifiers,
                            click_count,
                        }));
                    }
                    Some(ButtonOrScroll::Scroll(_)) => {}
                    None => {}
                }
            }
            Event::XinputMotion(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                // Scrolling arrives as a motion as well, on axes of its own.
                if event.valuator_mask[0] & 3 != 0 {
                    state.restore_cursor_after_hide();
                }
                if window.is_blocked() {
                    // We want to set the cursor to the default arrow
                    // when the window is blocked
                    let style = CursorStyle::Arrow;

                    if state.cursor_styles.get(&window.x_window) != Some(&style)
                        && let Some(cursor) = state.get_cursor_icon(style)
                    {
                        state.cursor_styles.insert(window.x_window, style);
                        check_reply(
                            || "Failed to set cursor style",
                            state.xcb_connection.change_window_attributes(
                                window.x_window,
                                &ChangeWindowAttributesAux {
                                    cursor: Some(cursor),
                                    ..Default::default()
                                },
                            ),
                        )
                        .log_err();
                        state.xcb_connection.flush().log_err();
                    };
                }
                let pressed_button = pressed_button_from_mask(event.button_mask[0]);
                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                state.pointer = PointerState {
                    position,
                    root: (event.root_x, event.root_y),
                    buttons: event.button_mask[0],
                };
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                drop(state);

                if event.valuator_mask[0] & 3 != 0 {
                    window.handle_input(PlatformInput::MouseMove(gpui::MouseMoveEvent {
                        position,
                        pressed_button,
                        modifiers,
                    }));
                }

                state = self.0.borrow_mut();
                let X11ClientState {
                    pointer_device_states,
                    finger_scroll,
                    ..
                } = &mut *state;
                let pointer = pointer_device_states.get_mut(&event.sourceid)?;
                let scroll = motion_scroll(pointer, finger_scroll, &event, position, modifiers)?;
                drop(state);
                window.handle_input(PlatformInput::Scroll(scroll));
            }
            Event::XinputEnter(event) => {
                self.cancel_finger_scroll();
                let is_inside =
                    pointer_entered(event.mode, &mut self.0.borrow_mut().pointer_device_states);
                let window = self.get_window(event.event)?;
                let state = self.0.borrow();
                let previous = state.mouse_focused_window;
                let scale_factor = state.scale_factor;
                drop(state);
                if !is_inside {
                    return None;
                }
                let position = xinput_event_position(event.event_x, event.event_y, scale_factor);
                let left_by_grab = {
                    let mut state = self.0.borrow_mut();
                    state.pointer = PointerState {
                        position,
                        root: (event.root_x, event.root_y),
                        buttons: event.buttons[0],
                    };
                    state.pointer_grabbed.take()
                };
                if previous == Some(event.event) {
                    // The pointer may have stayed where it was during the grab.
                    if left_by_grab.is_some_and(|leave| {
                        (leave.event_x, leave.event_y) == (event.event_x, event.event_y)
                    }) {
                        return None;
                    }
                } else {
                    // The window that had the pointer doesn't hear when it leaves during a grab.
                    if let Some(previous) = previous.and_then(|window| self.get_window(window)) {
                        let root = (event.root_x, event.root_y);
                        let position = position_in_window(&previous, root, scale_factor);
                        self.handle_pointer_leave(previous.x_window, position, &event);
                    }
                    window.set_hovered(true);
                    self.0.borrow_mut().mouse_focused_window = Some(event.event);
                }
                // No motion follows until the pointer moves again, for example after a window in
                // front of this one has closed.
                let modifiers = modifiers_from_xinput_info(event.mods);
                let mut state = self.0.borrow_mut();
                state.modifiers = modifiers;
                state.restore_cursor_after_hide();
                // Its own drag follows the pointer as a drop does, not as moves.
                let is_dragged_out = state
                    .file_drag
                    .as_ref()
                    .is_some_and(|drag| drag.source == event.event && drag.has_button());
                drop(state);
                if is_dragged_out {
                    return None;
                }
                window.handle_input(PlatformInput::MouseMove(gpui::MouseMoveEvent {
                    position,
                    pressed_button: pressed_button_from_mask(event.buttons[0]),
                    modifiers,
                }));
            }
            Event::XinputLeave(event) if event.mode == xinput::NotifyMode::NORMAL => {
                let scale_factor = self.0.borrow().scale_factor;
                let position = xinput_event_position(event.event_x, event.event_y, scale_factor);
                self.handle_pointer_leave(event.event, position, &event);
            }
            // The server doesn't tell us when the pointer leaves the window during the grab.
            Event::XinputLeave(event) if event.mode == xinput::NotifyMode::GRAB => {
                let x_window = event.event;
                self.0.borrow_mut().pointer_grabbed = Some(event);
                self.cancel_finger_scroll();
                // A press has the pointer until the button is up. The window gave it away, for
                // example to be moved, and the release goes to the other program.
                if self.0.borrow().click.clicks.held.pressed_button().is_some() {
                    self.leave_grabbed_pointer(x_window);
                }
            }
            Event::XinputHierarchy(event) => {
                self.cancel_finger_scroll();
                let mut state = self.0.borrow_mut();
                state.touch_devices.clear();
                // Temporarily use `state.pointer_device_states` to only store pointers that still have valid scroll values.
                // Any change to a device invalidates its scroll values.
                for info in event.infos {
                    if is_pointer_device(info.type_) {
                        state.pointer_device_states.remove(&info.deviceid);
                    }
                }
                if let Some(pointer_device_states) = current_pointer_device_states(
                    &state.xcb_connection,
                    &state.atoms,
                    &state.pointer_device_states,
                ) {
                    state.pointer_device_states = pointer_device_states;
                }
            }
            Event::XinputDeviceChanged(event) => {
                if event.reason == xinput::ChangeReason::DEVICE_CHANGE {
                    self.cancel_finger_scroll();
                }
                let mut state = self.0.borrow_mut();
                device_changed(&event, &mut state.pointer_device_states);
            }
            Event::XinputTouchBegin(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                // A touchpad already sends its fingers as scrolls and pinches.
                if window.is_blocked() || !state.is_touchscreen(event.sourceid) {
                    return Some(());
                }
                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                let finger = touch_key(event.sourceid, event.detail);
                let touch =
                    state
                        .touches
                        .down(finger, event.event, position, event.time, Instant::now());
                drop(state);
                window.handle_input(PlatformInput::Touch(touch));
            }
            Event::XinputTouchUpdate(event) => {
                let mut state = self.0.borrow_mut();
                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                let finger = touch_key(event.sourceid, event.detail);
                let (target, touch) = state.touches.moved(finger, position, event.time)?;
                drop(state);
                self.get_window(target)?
                    .handle_input(PlatformInput::Touch(touch));
            }
            Event::XinputTouchEnd(event) => {
                let mut state = self.0.borrow_mut();
                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                let finger = touch_key(event.sourceid, event.detail);
                let tapped = state.touches.tapped(finger, Some(position));
                let (target, touch) = state.touches.up(finger, Some(position), event.time)?;
                drop(state);
                // The app takes a tap for a click, so it ends the composition as a press does.
                if tapped {
                    self.commit_accent_of_other_window(target);
                }
                let window = self.get_window(target)?;
                if tapped {
                    self.end_composition_on_press(&window);
                }
                window.handle_input(PlatformInput::Touch(touch));
            }
            Event::XinputGesturePinchBegin(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                state.pinch_scale = 1.0;
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                drop(state);
                window.handle_input(PlatformInput::Pinch(gpui::PinchEvent {
                    position,
                    delta: 0.0,
                    rotation: gpui::Radians::default(),
                    modifiers,
                    phase: gpui::TouchPhase::Started,
                }));
            }
            Event::XinputGesturePinchUpdate(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                // scale is in FP16.16 format: divide by 65536 to get the float value
                let new_absolute_scale = event.scale as f32 / 65536.0;
                let previous_scale = state.pinch_scale;
                let zoom_delta = pinch_delta(previous_scale, new_absolute_scale);
                state.pinch_scale = new_absolute_scale;
                drop(state);
                window.handle_input(PlatformInput::Pinch(gpui::PinchEvent {
                    position,
                    delta: zoom_delta,
                    rotation: pinch_rotation(event.delta_angle),
                    modifiers,
                    phase: gpui::TouchPhase::Moved,
                }));
            }
            Event::XinputGesturePinchEnd(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                state.pinch_scale = 1.0;
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position =
                    xinput_event_position(event.event_x, event.event_y, state.scale_factor);
                drop(state);
                window.handle_input(PlatformInput::Pinch(gpui::PinchEvent {
                    position,
                    delta: 0.0,
                    rotation: gpui::Radians::default(),
                    modifiers,
                    phase: pinch_end_phase(event.flags),
                }));
            }
            _ => {}
        };

        Some(())
    }

    /// Ends the hover if another client grabbed the pointer over this window. If the pointer is
    /// still there, it enters again when the grab ends.
    fn leave_grabbed_pointer(&self, x_window: xproto::Window) {
        let mut state = self.0.borrow_mut();
        let scale_factor = state.scale_factor;
        let leave = state
            .pointer_grabbed
            .take_if(|leave| leave.event == x_window);
        drop(state);
        if let Some(leave) = leave {
            let position = xinput_event_position(leave.event_x, leave.event_y, scale_factor);
            self.handle_pointer_leave(x_window, position, &leave);
        }
    }

    /// The server tells where the pointer is when it moves, but not when the window moves under it.
    fn report_pointer(&self, window: &X11WindowStatePtr) {
        let mut state = self.0.borrow_mut();
        // The position comes with the end of a grab.
        if state.mouse_focused_window != Some(window.x_window) || state.pointer_grabbed.is_some() {
            return;
        }
        let position = position_in_window(window, state.pointer.root, state.scale_factor);
        if position == state.pointer.position {
            return;
        }
        state.pointer.position = position;
        let input = PlatformInput::MouseMove(gpui::MouseMoveEvent {
            position,
            pressed_button: pressed_button_from_mask(state.pointer.buttons),
            modifiers: state.modifiers,
        });
        drop(state);
        window.handle_input(input);
    }

    /// Without the last scroll values, or during a grab, the lift of the fingers goes unnoticed.
    fn cancel_finger_scroll(&self) -> Option<()> {
        let mut state = self.0.borrow_mut();
        let position = state.pointer.position;
        let modifiers = state.modifiers;
        let (x_window, cancel) = state.finger_scroll.cancel(position, modifiers)?;
        drop(state);
        self.get_window(x_window)?
            .handle_input(PlatformInput::Scroll(cancel));
        Some(())
    }

    fn handle_pointer_leave(
        &self,
        x_window: xproto::Window,
        position: Point<Pixels>,
        event: &xinput::EnterEvent,
    ) -> Option<()> {
        self.cancel_finger_scroll();
        let mut state = self.0.borrow_mut();
        // Set last scroll values to `None` so that a large delta isn't created if scrolling is done outside the window (the valuator is global)
        reset_all_pointer_device_scroll_positions(&mut state.pointer_device_states);
        state.mouse_focused_window = None;
        state.pointer_grabbed = None;
        let focused_window = state.keyboard_focused_window;
        let modifiers = if focused_window == Some(x_window) {
            // Not those of the event, because they can change during a grab.
            modifiers_from_xkb(&state.xkb)
        } else {
            // Another window hears when they are released.
            Modifiers::default()
        };
        if focused_window.is_none_or(|focused| focused == x_window) {
            state.modifiers = modifiers;
        }
        let (pressed_button, mouse_ups) = if event.mode == xinput::NotifyMode::GRAB {
            (None, state.click.clicks.cancel(modifiers))
        } else {
            (pressed_button_from_mask(event.buttons[0]), SmallVec::new())
        };
        drop(state);

        let window = self.get_window(x_window)?;
        for mouse_up in mouse_ups {
            window.handle_input(mouse_up);
        }
        window.handle_input(PlatformInput::MouseExited(gpui::MouseExitEvent {
            pressed_button,
            position,
            modifiers,
        }));
        window.set_hovered(false);
        Some(())
    }

    fn handle_xim_callback_event(&self, event: XimCallbackEvent) {
        match event {
            XimCallbackEvent::XimXEvent(event) => {
                if let Event::KeyPress(key) | Event::KeyRelease(key) = &event {
                    self.0
                        .borrow_mut()
                        .input_order
                        .answered(key, Instant::now());
                }
                self.handle_event(event);
            }
            XimCallbackEvent::XimCommitEvent(window, text) => {
                self.xim_handle_commit(window, text);
            }
            XimCallbackEvent::XimPreeditEvent(window, text, caret) => {
                self.xim_handle_preedit(window, text, caret);
            }
            XimCallbackEvent::XimReadyEvent => {
                if self.0.borrow().keyboard_focused_window.is_some() {
                    self.enable_ime();
                }
            }
        };
    }

    /// Commits an accent that is waiting for its letter in the window with the keyboard focus. A
    /// popup gets a click, but not the focus.
    fn commit_accent_of_other_window(&self, clicked: xproto::Window) {
        let mut state = self.0.borrow_mut();
        if let Some(focused_window) = state.keyboard_focused_window
            && focused_window != clicked
            && let Some(text) = state.pre_edit_text.take()
        {
            if let Some(compose_state) = state.compose_state.as_mut() {
                compose_state.reset();
            }
            drop(state);
            if let Some(window) = self.get_window(focused_window) {
                window.handle_ime(ImeInput::CommitOnPointerPress(text));
            }
        }
    }

    /// Leaves the composed text where it is, before a press of a button or a tap takes the cursor
    /// elsewhere.
    fn end_composition_on_press(&self, window: &X11WindowStatePtr) {
        let mut state = self.0.borrow_mut();
        if let Some(compose_state) = state.compose_state.as_mut() {
            compose_state.reset();
        }
        let xim_window = state.xim_handler.as_ref().map(|handler| handler.window);
        if state.composing && state.ximc.is_some() {
            drop(state);
            self.reset_ime();
            // A popup gets a click, but the text is in the window with the keyboard focus.
            if let Some(window) = xim_window.and_then(|id| self.get_window(id)) {
                window.handle_ime(ImeInput::UnmarkText);
            }
        } else if let Some(text) = state.pre_edit_text.take() {
            drop(state);
            window.handle_ime(ImeInput::CommitOnPointerPress(text));
        }
    }

    /// Returns the window's input context, or asks the input method to make it.
    fn prepare_input_context(&self, window: xproto::Window) -> Option<u16> {
        let mut state = self.0.borrow_mut();
        let xim_handler = state.xim_handler.as_mut()?;
        // Without a window manager, a window can get keys without a focus event.
        xim_handler.window = window;
        let input_context_id = xim_handler.input_context(window);
        drop(state);
        if input_context_id.is_none() {
            self.enable_ime();
        }
        input_context_id
    }

    fn xim_handle_event(&self, event: Event) -> Option<()> {
        if let Event::KeyPress(key) | Event::KeyRelease(key) = &event {
            let window = self.get_window(key.event)?;
            let focus = window.ime_focus();
            let last_focus = std::mem::replace(&mut self.0.borrow_mut().ime_focus, focus);
            let composing = self.0.borrow().composing;
            // A composition belongs to the field that it started in, and ends when the app replaces
            // its text. The input method may show it in a window of its own without telling us.
            if focus != last_focus || (composing && !window.is_marked()) {
                window.keep_composed_text();
                self.reset_ime();
            }
            if focus.is_none() {
                return self.handle_event(event);
            }
        }
        match event {
            Event::KeyPress(key) | Event::KeyRelease(key) => {
                let Some(input_context_id) = self.prepare_input_context(key.event) else {
                    return self.handle_event(event);
                };
                let mut state = self.0.borrow_mut();
                state.pre_key_char_down = Some(keystroke_from_xkb(
                    &state.xkb,
                    state.modifiers,
                    key.detail.into(),
                ));
                let (mut ximc, xim_handler) = state.take_xim()?;
                drop(state);
                ximc.forward_event(
                    xim_handler.im_id,
                    input_context_id,
                    xim::ForwardEventFlag::empty(),
                    &key,
                )
                .context("X11: Failed to forward XIM event")
                .log_err();
                let mut state = self.0.borrow_mut();
                state.input_order.sent(&key, Instant::now());
                state.restore_xim(ximc, xim_handler);
                drop(state);
            }
            event => {
                self.handle_event(event);
            }
        }
        Some(())
    }

    fn xim_handle_commit(&self, window: xproto::Window, text: String) -> Option<()> {
        let Some(window) = self.get_window(window) else {
            log::error!("bug: Failed to get window for XIM commit");
            return None;
        };
        let mut state = self.0.borrow_mut();
        let xim_handler = state.xim_handler.as_ref();
        if xim_handler.is_some_and(|xim_handler| xim_handler.window == window.x_window) {
            state.composing = false;
        }
        drop(state);
        window.handle_ime(ImeInput::InsertText(text));
        Some(())
    }

    fn set_ime_position(&self, window: xproto::Window, bounds: Bounds<gpui::ScaledPixels>) {
        let mut state = self.0.borrow_mut();
        if !state.has_input_context() {
            return;
        }
        let Some((mut ximc, xim_handler)) = state.take_xim() else {
            return;
        };
        drop(state);
        let ic_attributes = ximc
            .build_ic_attributes()
            .push(
                xim::AttributeName::InputStyle,
                xim::InputStyle::PREEDIT_CALLBACKS,
            )
            .push(xim::AttributeName::ClientWindow, window)
            .push(xim::AttributeName::FocusWindow, window)
            .nested_list(xim::AttributeName::PreeditAttributes, |b| {
                b.push(
                    xim::AttributeName::SpotLocation,
                    xim::Point {
                        x: u32::from(bounds.origin.x + bounds.size.width) as i16,
                        y: u32::from(bounds.origin.y + bounds.size.height) as i16,
                    },
                );
            })
            .build();
        if let Some(input_context_id) = xim_handler.input_context(window) {
            let _ = ximc
                .set_ic_values(xim_handler.im_id, input_context_id, ic_attributes)
                .log_err();
        }
        self.0.borrow_mut().restore_xim(ximc, xim_handler);
    }

    fn xim_handle_preedit(
        &self,
        window: xproto::Window,
        text: String,
        caret: Option<Range<usize>>,
    ) -> Option<()> {
        let Some(window) = self.get_window(window) else {
            log::error!("bug: Failed to get window for XIM preedit");
            return None;
        };

        let mut state = self.0.borrow_mut();
        if !state.has_xim() {
            return None;
        }
        if state
            .xim_handler
            .as_ref()
            .is_some_and(|h| h.window == window.x_window)
        {
            state.composing = !text.is_empty();
        }
        drop(state);
        window.handle_ime(ImeInput::SetMarkedText(text, caret));
        // An element can take the finished text only.
        let is_marked = window.is_marked();

        if let Some(scaled_area) = window.get_ime_area() {
            self.set_ime_position(window.x_window, scaled_area);
        }
        let mut state = self.0.borrow_mut();
        if state
            .xim_handler
            .as_ref()
            .is_some_and(|h| h.window == window.x_window)
        {
            state.composing &= is_marked;
        }
        Some(())
    }

    /// Tells the focused window about modifiers that changed since the last report.
    fn report_modifiers_change(&self) -> Option<()> {
        let mut state = self.0.borrow_mut();
        let window = state.keyboard_focused_window?;
        let modifiers = modifiers_from_xkb(&state.xkb);
        let capslock = capslock_from_xkb(&state.xkb);
        let last_report = state.reported_modifiers.replace((modifiers, capslock));
        if last_report == Some((modifiers, capslock)) {
            return None;
        }
        state.modifiers = modifiers;
        state.capslock = capslock;
        drop(state);

        self.get_window(window)?
            .handle_input(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                modifiers,
                capslock,
            }));
        Some(())
    }

    fn handle_keyboard_layout_change(&self) {
        let mut state = self.0.borrow_mut();
        state.composed_repeat = None;
        let layout = LinuxKeyboardLayout::from_xkb(&state.xkb);
        if layout != state.keyboard_layout {
            state.keyboard_layout = layout;
            let callbacks = state.common.borrow().callbacks.clone();
            drop(state);
            callbacks.keyboard_layout_change.with(|callback| callback());
        }
    }
}

impl X11Client {
    /// Gives the open windows the app's appearance, or the desktop's.
    pub(crate) fn apply_appearance(&self) {
        let appearance_override = self.with_common(|common| common.appearance_override);
        let appearance = self.with_common(|common| common.window_appearance());
        // Observers run inside the callback and can use the client.
        let windows = self
            .0
            .borrow()
            .windows
            .values()
            .map(|window| window.window.clone())
            .collect::<Vec<_>>();
        for mut window in windows {
            window.set_theme_variant(appearance_override);
            window.set_appearance(appearance);
        }
        xcb_flush(&self.0.borrow().xcb_connection);
    }

    pub(crate) fn compositor_name(&self) -> &'static str {
        "X11"
    }

    pub(crate) fn with_common<R>(&self, f: impl FnOnce(&mut LinuxCommon) -> R) -> R {
        let common = self.0.borrow().common.clone();
        f(&mut common.borrow_mut())
    }

    pub(crate) fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        let state = self.0.borrow();
        Box::new(state.keyboard_layout.clone())
    }

    pub(crate) fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        let state = self.0.borrow();
        let setup = state.xcb_connection.setup();
        setup
            .roots
            .iter()
            .enumerate()
            .filter_map(|(root_id, _)| {
                let (xcb, atoms) = (&state.xcb_connection, &state.atoms);
                X11Display::on_screen(xcb, atoms, state.scale_factor, root_id).ok()
            })
            .flatten()
            .map(|display| Rc::new(display) as Rc<dyn PlatformDisplay>)
            .collect()
    }

    pub(crate) fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        let state = self.0.borrow();
        let displays = X11Display::on_screen(
            &state.xcb_connection,
            &state.atoms,
            state.scale_factor,
            state.x_root_index,
        )
        .log_err()?;
        Some(Rc::new(displays.into_iter().next()?))
    }

    fn follow_desktop_settings(&self) {
        self.reload_resource_database()
            .context("X11: Failed to follow the desktop's settings")
            .log_err();
    }

    /// Follows a compositor that starts or ends. Without one, nothing blends the shadow that a window
    /// draws around itself.
    fn follow_compositor(&self) {
        let mut state = self.0.borrow_mut();
        let root = state.xcb_connection.setup().roots[0].root;
        let supported = check_compositor_present(&state.xcb_connection, state.compositor_selection)
            && read_net_supported(&state.xcb_connection, &state.atoms, root)
                .contains(&state.atoms._GTK_FRAME_EXTENTS);
        if std::mem::replace(&mut state.client_side_decorations_supported, supported) == supported {
            return;
        }
        let windows = state.windows.values().map(|window| window.window.clone());
        let windows = windows.collect::<Vec<_>>();
        drop(state);
        for window in windows {
            window.set_client_side_decorations_supported(supported);
        }
    }

    /// Follows the scale factor and the mouse cursors when the desktop's settings change them.
    /// They rewrite the whole database for any change, so mostly both stay the same.
    fn reload_resource_database(&self) -> anyhow::Result<()> {
        let mut state = self.0.borrow_mut();
        let database = x11rb::resource_manager::new_from_default(&state.xcb_connection)?;
        let cursors_changed = ["Xcursor.theme", "Xcursor.size"].iter().any(|name| {
            database.get_string(name, "") != state.resource_database.get_string(name, "")
        });
        let desktop = desktop_settings(&state.xcb_connection, state.x_root_index);
        let grayscale = xft_asks_for_grayscale(&database, &desktop);
        let grayscale_changed =
            grayscale != xft_asks_for_grayscale(&state.resource_database, &state.desktop_settings);
        state
            .click
            .set_limits(desktop.double_click_interval, desktop.double_click_distance);
        state.desktop_settings = desktop;
        state.resource_database = database;
        if grayscale_changed {
            let mode = if grayscale {
                SystemTextRenderingMode::Grayscale
            } else {
                SystemTextRenderingMode::Subpixel
            };
            if state
                .common
                .borrow()
                .text_system
                .set_system_rendering_mode(mode)
            {
                for window in state.windows.values() {
                    window.window.request_redraw();
                }
            }
        }
        let scale_factor = get_scale_factor(
            &state.xcb_connection,
            &state.resource_database,
            state.x_root_index,
        );
        let scale_changed = scale_factor != state.scale_factor;
        if scale_changed || cursors_changed {
            state
                .reload_cursors()
                .context("Failed to load the changed cursors")
                .log_err();
        }
        if !scale_changed {
            return Ok(());
        }
        state.scale_factor = scale_factor;
        let windows: Vec<_> = state.windows.values().map(|w| w.window.clone()).collect();
        let callbacks = state.common.borrow().callbacks.clone();
        drop(state);

        for window in windows {
            window.set_scale_factor(scale_factor);
        }
        // GPUI reads the displays while it handles this.
        callbacks.displays_changed.with(|callback| callback());
        Ok(())
    }

    pub(crate) fn open_window(
        &self,
        handle: AnyWindowHandle,
        params: WindowParams,
    ) -> anyhow::Result<Box<dyn PlatformWindow>> {
        let mut state = self.0.borrow_mut();
        let parent_window = state
            .keyboard_focused_window
            .and_then(|focused_window| state.windows.get(&focused_window))
            .map(|w| w.window.clone());
        let x_window = state
            .xcb_connection
            .generate_id()
            .context("X11: Failed to generate window ID")?;

        let xcb_connection = state.xcb_connection.clone();
        // Late events of closed windows, which the GPU driver no longer reads.
        while let Ok(Some(_)) = state.renderer_connection.poll_for_event() {}
        let client_side_decorations_supported = state.client_side_decorations_supported;
        let net_moveresize_supported_by_screen = state.net_moveresize_supported_by_screen.clone();
        let x_root_index = state.x_root_index;
        let atoms = state.atoms;
        let scale_factor = state.scale_factor;
        let appearance = state.common.borrow().window_appearance();
        let appearance_override = state.common.borrow().appearance_override;
        let compositor_gpu = state.compositor_gpu;
        let supports_xinput_gestures = state.supports_xinput_gestures;
        let supports_xinput_touch = state.supports_xinput_touch;
        let is_bgr = state
            .resource_database
            .get_string("Xft.rgba", "Xft.Rgba")
            .is_some_and(|v| v.eq_ignore_ascii_case("bgr"));
        let window = X11Window::new(
            handle,
            X11ClientStatePtr(Rc::downgrade(&self.0)),
            state.common.borrow().foreground_executor.clone(),
            state.loop_handle.clone(),
            state.renderer_context.clone(),
            compositor_gpu,
            params,
            &xcb_connection,
            &state.renderer_connection,
            client_side_decorations_supported,
            &net_moveresize_supported_by_screen,
            x_root_index,
            x_window,
            &atoms,
            scale_factor,
            appearance,
            parent_window,
            supports_xinput_gestures,
            supports_xinput_touch,
            is_bgr,
        )?;
        check_reply(
            || "Failed to set XdndAware property",
            state.xcb_connection.change_property32(
                xproto::PropMode::REPLACE,
                x_window,
                state.atoms.XdndAware,
                AtomEnum::ATOM,
                &[5],
            ),
        )
        .log_err();
        if appearance_override.is_some() {
            window.0.set_theme_variant(appearance_override);
        }
        xcb_flush(&state.xcb_connection);

        let window_ref = WindowRef {
            window: window.0.clone(),
            refresh_state: None,
            last_visibility: Visibility::UNOBSCURED,
            is_mapped: false,
            xdnd_request_abandoned: false,
        };

        state.windows.insert(x_window, window_ref);
        if window.0.needs_gpu_recovery() {
            state.this.arm_gpu_recovery(&state);
        }
        Ok(Box::new(window))
    }

    pub(crate) fn set_cursor_style(&self, style: CursorStyle) {
        let mut state = self.0.borrow_mut();
        let Some(focused_window) = state.mouse_focused_window else {
            return;
        };
        let window = state
            .mouse_focused_window
            .and_then(|w| state.windows.get(&w));

        // A window that never had a style shows the cursor of its parent, not an arrow.
        let should_change = state.cursor_styles.get(&focused_window) != Some(&style)
            && (window.is_none() || window.is_some_and(|w| !w.is_blocked()));

        if !should_change {
            return;
        }

        state.cursor_styles.insert(focused_window, style);

        // Don't clobber the invisible cursor; restore reads back from `cursor_styles`.
        if state.cursor_hidden_window == Some(focused_window) {
            return;
        }

        let Some(cursor) = state.get_cursor_icon(style) else {
            return;
        };

        check_reply(
            || "Failed to set cursor style",
            state.xcb_connection.change_window_attributes(
                focused_window,
                &ChangeWindowAttributesAux {
                    cursor: Some(cursor),
                    ..Default::default()
                },
            ),
        )
        .log_err();
        state.xcb_connection.flush().log_err();
    }

    pub(crate) fn hide_cursor_until_mouse_moves(&self) {
        self.0.borrow_mut().hide_cursor_until_mouse_moves();
    }

    pub(crate) fn is_cursor_visible(&self) -> bool {
        self.0.borrow().cursor_hidden_window.is_none()
    }

    pub(crate) fn open_uri(&self, uri: &str) {
        open_uri_internal(
            self.with_common(|c| c.foreground_executor.background_executor()),
            uri,
            None,
            self.graphical_environment(),
        );
    }

    pub(crate) fn reveal_path(&self, path: PathBuf) {
        reveal_path_internal(
            self.with_common(|c| c.foreground_executor.background_executor()),
            path,
            None,
            self.graphical_environment(),
        );
    }

    pub(crate) fn write_clipboard(&self, kind: ClipboardKind, item: gpui::ClipboardItem) {
        let mut state = self.0.borrow_mut();
        let Some(item) = state
            .clipboard
            .set_owned(item, kind, clipboard::WaitConfig::None)
            .with_context(|| format!("X11: Failed to write to clipboard ({kind:?})"))
            .log_with_level(log::Level::Debug)
        else {
            return;
        };
        match kind {
            ClipboardKind::Standard => state.clipboard_item = Some(item),
            ClipboardKind::Primary => state.primary_item = Some(item),
        }
    }

    pub(crate) fn read_clipboard(
        &self,
        kind: ClipboardKind,
        preferences: &gpui::ClipboardImagePreferences,
    ) -> Option<gpui::ClipboardItem> {
        if let Some(item) = self.cached_clipboard_item(kind)
            && let Some(item) = self.0.borrow().clipboard.restore(item, kind)
        {
            return Some(item);
        }
        self.0
            .borrow()
            .clipboard
            .get_any(kind, preferences)
            .with_context(|| format!("X11: Failed to read from clipboard ({kind:?})"))
            .log_with_level(log::Level::Debug)
    }

    fn cached_clipboard_item(&self, kind: ClipboardKind) -> Option<ClipboardItem> {
        let state = self.0.borrow_mut();
        // if the last copy was from this app, return our cached item
        // which has metadata attached.
        if state.clipboard.is_owner(kind) {
            return match kind {
                ClipboardKind::Standard => state.clipboard_item.clone(),
                ClipboardKind::Primary => state.primary_item.clone(),
            };
        }
        None
    }

    /// Activates the topmost window of the app, unless one of its windows has the focus. During a
    /// drop, activates the window with the files.
    pub(crate) fn activate(&self) {
        let drop_target = self.0.borrow().drop_target;
        if let Some(window) = drop_target.and_then(|target| self.get_window(target)) {
            if self.0.borrow().keyboard_focused_window != drop_target {
                window.request_activation();
            }
            return;
        }
        if self.active_window().is_some() {
            return;
        }
        let topmost = self
            .window_stack()
            .and_then(|windows| windows.into_iter().next());
        let state = self.0.borrow();
        let window = topmost.and_then(|topmost| {
            let mut windows = state.windows.values();
            windows.find(|window| window.handle() == topmost)
        });
        if let Some(window) = window {
            window.window.request_activation();
        }
    }

    pub(crate) fn active_window(&self) -> Option<AnyWindowHandle> {
        let state = self.0.borrow();
        state.keyboard_focused_window.and_then(|focused_window| {
            state
                .windows
                .get(&focused_window)
                .map(|window| window.handle())
        })
    }

    pub(crate) fn window_stack(&self) -> Option<Vec<AnyWindowHandle>> {
        let state = self.0.borrow();
        let screens = &state.xcb_connection.setup().roots;
        let first = state
            .keyboard_focused_window
            .and_then(|window| state.windows.get(&window))
            .map_or(state.x_root_index, |window| {
                window.state.borrow().screen_index()
            });

        let mut handles = Vec::new();
        // Each screen has its own back-to-front stack. Start with the focused screen.
        for screen in screens[first..].iter().chain(&screens[..first]) {
            let reply = state
                .xcb_connection
                .get_property(
                    false,
                    screen.root,
                    state.atoms._NET_CLIENT_LIST_STACKING,
                    xproto::AtomEnum::WINDOW,
                    0,
                    u32::MAX,
                )
                .ok()?
                .reply()
                .ok()?;

            for chunk in reply.value.rchunks_exact(4) {
                let id = u32::from_ne_bytes(chunk.try_into().ok()?);
                if let Some(window) = state.windows.get(&id) {
                    handles.push(window.handle());
                }
            }
        }

        Some(handles)
    }

    pub(crate) fn window_identifier(
        &self,
    ) -> impl Future<Output = Option<WindowIdentifier>> + Send + 'static {
        let state = self.0.borrow();
        state
            .keyboard_focused_window
            .and_then(|focused_window| state.windows.get(&focused_window))
            .map(|window| window.window.x_window as u64)
            .map(|x_window| std::future::ready(Some(WindowIdentifier::from_xid(x_window))))
            .unwrap_or(std::future::ready(None))
    }
}

impl X11ClientState {
    /// Chooses the content that a drag has besides files, if the window accepts any.
    fn offered_xdnd_content(
        &self,
        source: xproto::Window,
        offered: &[xproto::Atom],
        accepted: ExternalContentKinds,
    ) -> DragContent<xproto::Atom> {
        let offered = offered.iter().filter(|atom| **atom != x11rb::NONE);
        let names: Vec<_> = offered
            .take(XDND_MAX_NAMED_TYPES)
            .map(|atom| (*atom, self.xcb_connection.get_atom_name(*atom)))
            .collect();
        let (atoms, names): (Vec<_>, Vec<_>) = names
            .into_iter()
            .filter_map(|(atom, name)| {
                let name = get_reply(|| "Failed to name an XDnD type", name).log_err()?;
                Some((atom, String::from_utf8(name.name).ok()?))
            })
            .unzip();
        let saved = names.iter().position(|name| name == DIRECT_SAVE);
        let file_name = saved.and_then(|saved| {
            let property = self.xcb_connection.get_property(
                false,
                source,
                atoms[saved],
                AtomEnum::ANY,
                0,
                1024,
            );
            let property = get_reply(|| "Failed to get the XDnD file name", property);
            String::from_utf8(property.log_err()?.value).ok()
        });
        DragContent::choose(&names, file_name.as_deref(), accepted, |index| atoms[index])
    }

    /// Asks for a part of the dropped content.
    fn request_xdnd_content(
        &mut self,
        drag: &Xdnd,
        drag_type: xproto::Atom,
        requested: &RequestedContent,
    ) -> anyhow::Result<XdndRequest> {
        let mut timeout = XDND_TIMEOUT;
        if let (DragContent::File(files, _), RequestedContent::File(source)) =
            (&drag.content, requested)
        {
            if !files.folder().exists() {
                files.create_folder()?;
            }
            match source {
                FileSource::DirectSave => {
                    timeout = XDND_SAVE_TIMEOUT;
                    let paths = files.paths();
                    let path = paths.paths().first().context("no file is offered")?;
                    let url = url::Url::from_file_path(path);
                    let url = url.map_err(|()| anyhow::anyhow!("{path:?} has no URL"))?;
                    check_reply(
                        || "Failed to tell the XDnD source where to save",
                        self.xcb_connection.change_property8(
                            xproto::PropMode::REPLACE,
                            drag.source,
                            drag_type,
                            self.atoms.TEXT_PLAIN,
                            url.as_str().as_bytes(),
                        ),
                    )?;
                }
                FileSource::Contents => {}
            }
        }
        self.request_xdnd_data(drag.target, drag_type, drag.drop_time, timeout)
    }

    fn start_xdnd_request(&mut self, time: xproto::Timestamp) {
        let Some(mut drag) = self.xdnd_state.take() else {
            return;
        };
        if matches!(drag.data, XdndData::Unrequested)
            || drag.drop_received && matches!(drag.data, XdndData::RetryOnDrop)
        {
            drag.data = self
                .request_xdnd_data(drag.target, drag.drag_type, time, XDND_TIMEOUT)
                .log_err()
                .map_or(XdndData::Failed, XdndData::Requested);
        }
        self.xdnd_state = Some(drag);
    }

    fn is_touchscreen(&mut self, device: xinput::DeviceId) -> bool {
        let connection = &self.xcb_connection;
        *self.touch_devices.entry(device).or_insert_with(|| {
            let devices = get_reply(
                || "Failed to query an XInput touch device",
                connection.xinput_xi_query_device(device),
            );
            let infos = devices.log_err().map(|devices| devices.infos);
            infos.is_some_and(|infos| infos.iter().any(|info| has_direct_touch(&info.classes)))
        })
    }

    /// Whether a dialog keeps `window` from getting input.
    fn is_blocked(&self, window: xproto::Window) -> bool {
        let window = self.windows.get(&window);
        window.is_some_and(|window| window.window.is_blocked())
    }

    /// Tells the source whether it can drop. The offered type decides until the data is read.
    fn answer_xdnd_position(&self) {
        let Some(drag) = &self.xdnd_state else {
            return;
        };
        let accepted = match drag.data {
            // Don't wait for the data. GTK and Qt cancel a drop made before the first answer.
            XdndData::Unrequested | XdndData::Requested(_) | XdndData::RetryOnDrop => {
                drag.drag_type == self.atoms.TextUriList
            }
            XdndData::Content | XdndData::Received => true,
            XdndData::Returned | XdndData::Failed => false,
        };
        let accepted = accepted && !self.is_blocked(drag.target);
        xdnd_send_status(
            &self.xcb_connection,
            &self.atoms,
            drag.target,
            drag.source,
            accepted,
        );
    }

    fn request_xdnd_data(
        &mut self,
        target: xproto::Window,
        drag_type: xproto::Atom,
        time: xproto::Timestamp,
        timeout: Duration,
    ) -> anyhow::Result<XdndRequest> {
        let mut window = target;
        if self
            .windows
            .get(&target)
            .is_some_and(|window| window.xdnd_request_abandoned)
        {
            // Старый источник всё ещё может писать в свойство окна. Для нового запроса
            // используем отдельное дочернее окно, чтобы источник нашёл исходную цель XDND.
            window = self.xcb_connection.generate_id()?;
            check_reply(
                || "Failed to create XDnD selection requestor",
                self.xcb_connection.create_window(
                    x11rb::COPY_DEPTH_FROM_PARENT,
                    window,
                    target,
                    0,
                    0,
                    1,
                    1,
                    0,
                    xproto::WindowClass::INPUT_OUTPUT,
                    x11rb::COPY_FROM_PARENT,
                    &xproto::CreateWindowAux::new().event_mask(EventMask::PROPERTY_CHANGE),
                ),
            )?;
        }
        let deadline = Instant::now() + timeout;
        let mut request = XdndRequest {
            window,
            time,
            deadline,
            timer: None,
            incremental: None,
        };
        let result = (|| {
            check_reply(
                || "Failed to convert selection for drag and drop",
                self.xcb_connection.convert_selection(
                    window,
                    self.atoms.XdndSelection,
                    drag_type,
                    self.atoms.XDND_DATA,
                    time,
                ),
            )?;
            let this = self.this.clone();
            request.timer = Some(
                self.loop_handle
                    .insert_source(Timer::from_deadline(deadline), move |_, (), _| {
                        let Some(client) = this.get_client() else {
                            return TimeoutAction::Drop;
                        };
                        let mut state = client.0.borrow_mut();
                        let Some(request) = state
                            .xdnd_state
                            .as_mut()
                            .and_then(|drag| drag.data.request_mut())
                        else {
                            return TimeoutAction::Drop;
                        };
                        if request.deadline > Instant::now() {
                            return TimeoutAction::ToInstant(request.deadline);
                        }
                        request.timer = None;
                        let xcb_connection = state.xcb_connection.clone();
                        drop(state);
                        client.complete_xdnd_request(Err(XdndRequestFailure::TimedOut));
                        client.process_x11_events(&xcb_connection).log_err();
                        TimeoutAction::Drop
                    })
                    .map_err(|err| err.error)?,
            );
            Ok(())
        })();
        if let Err(err) = result {
            self.close_xdnd_request(target, request, true);
            return Err(err);
        }
        Ok(request)
    }

    fn close_xdnd_request(
        &mut self,
        target: xproto::Window,
        request: XdndRequest,
        abandoned: bool,
    ) {
        if let Some(timer) = request.timer {
            self.loop_handle.remove(timer);
        }
        let Some(window) = self.windows.get_mut(&target) else {
            // При закрытии целевого окна его дочернее окно уже уничтожено.
            return;
        };
        if request.window != target {
            check_reply(
                || "Failed to destroy XDnD selection requestor",
                self.xcb_connection.destroy_window(request.window),
            )
            .log_err();
        } else if abandoned {
            window.xdnd_request_abandoned = true;
            self.delete_xdnd_property(target);
        }
    }

    fn delete_xdnd_property(&self, window: xproto::Window) {
        check_reply(
            || "Failed to delete XDND_DATA",
            self.xcb_connection
                .delete_property(window, self.atoms.XDND_DATA),
        )
        .log_err();
    }

    fn reset_compose(&mut self) {
        if let Some(compose_state) = self.compose_state.as_mut() {
            compose_state.reset();
        }
        self.pre_edit_text.take();
        self.compose_field = None;
    }

    fn has_xim(&self) -> bool {
        self.ximc.is_some() && self.xim_handler.is_some()
    }

    /// Returns the windows on the root window that this connection has made.
    fn top_level_windows(&self) -> Option<Vec<xproto::Window>> {
        let setup = self.xcb_connection.setup();
        let reply = get_reply(
            || "Failed to list the X11 windows",
            self.xcb_connection
                .query_tree(setup.roots[self.x_root_index].root),
        );
        let mut windows = reply.log_err()?.children;
        windows.retain(|window| window & !setup.resource_id_mask == setup.resource_id_base);
        Some(windows)
    }

    /// Whether the input method is ready. It answers earlier requests with an error.
    fn has_input_context(&self) -> bool {
        self.ximc.is_some()
            && self
                .xim_handler
                .as_ref()
                .is_some_and(|xim_handler| xim_handler.connected)
    }

    fn take_xim(&mut self) -> Option<(X11rbClient<Rc<XCBConnection>>, XimHandler)> {
        let ximc = self
            .ximc
            .take()
            .ok_or(anyhow!("bug: XIM connection not set"))
            .log_err()?;
        if let Some(xim_handler) = self.xim_handler.take() {
            Some((ximc, xim_handler))
        } else {
            self.ximc = Some(ximc);
            log::error!("bug: XIM handler not set");
            None
        }
    }

    fn restore_xim(&mut self, ximc: X11rbClient<Rc<XCBConnection>>, xim_handler: XimHandler) {
        self.ximc = Some(ximc);
        self.xim_handler = Some(xim_handler);
    }

    pub(super) fn update_refresh_loop(&mut self, x_window: xproto::Window) {
        let Some(window_ref) = self.windows.get_mut(&x_window) else {
            return;
        };
        // Without RandR, no monitor tells its refresh rate.
        if window_ref.refresh_state.is_none()
            && !matches!(
                self.xcb_connection
                    .extension_information(randr::X11_EXTENSION_NAME),
                Ok(Some(_))
            )
        {
            window_ref.refresh_state = Some(RefreshState::Stopped {
                refresh_rate: Duration::from_micros(1_000_000 / 60),
            });
        }
        let is_visible = window_ref.visibility().is_visible();
        match (is_visible, window_ref.refresh_state.take()) {
            (false, refresh_state @ Some(RefreshState::Stopped { .. }))
            | (false, refresh_state @ None)
            | (true, refresh_state @ Some(RefreshState::PeriodicRefresh { .. })) => {
                window_ref.refresh_state = refresh_state;
            }
            (false, refresh_state @ Some(RefreshState::PeriodicRefresh { .. })) => {
                window_ref.refresh_state = refresh_state;
                self.stop_refresh_loop(x_window);
            }
            (true, Some(RefreshState::Stopped { refresh_rate })) => {
                let refresh_rate =
                    refresh_rate_for(window_ref.root_bounds(), &self.monitor_refresh_rates)
                        .unwrap_or(refresh_rate);
                self.run_refresh_loop(x_window, refresh_rate);
            }
            (true, None) => {
                // Without the rates of the monitors, the window refreshes at a common one.
                self.query_monitor_refresh_rates(x_window).log_err();
                let Some(window_ref) = self.windows.get(&x_window) else {
                    return;
                };
                let refresh_rate =
                    refresh_rate_for(window_ref.root_bounds(), &self.monitor_refresh_rates)
                        .unwrap_or_else(|| {
                            log::error!(
                                "Failed to get screen mode info from xrandr, \
                                defaulting to 60hz refresh rate."
                            );
                            Duration::from_micros(1_000_000 / 60)
                        });
                self.run_refresh_loop(x_window, refresh_rate);
            }
        }
    }

    /// Reads the refresh rates of the monitors on the screen of `x_window`.
    fn query_monitor_refresh_rates(&mut self, x_window: xproto::Window) -> anyhow::Result<()> {
        let screen_resources = get_reply(
            || "Failed to get screen resources",
            self.xcb_connection
                .randr_get_screen_resources_current(x_window),
        )?;

        self.monitor_refresh_rates = screen_resources
            .crtcs
            .iter()
            .filter_map(|crtc| {
                let crtc_info = self
                    .xcb_connection
                    .randr_get_crtc_info(*crtc, x11rb::CURRENT_TIME)
                    .ok()?
                    .reply()
                    .ok()?;

                let mode = screen_resources
                    .modes
                    .iter()
                    .find(|m| m.id == crtc_info.mode)?;
                let area = Bounds::new(
                    point(crtc_info.x.into(), crtc_info.y.into()),
                    size(crtc_info.width.into(), crtc_info.height.into()),
                );
                Some((area, mode_refresh_rate(mode)))
            })
            .collect();
        Ok(())
    }

    /// Restarts the refresh loop of a window whose monitor now has another refresh rate.
    fn follow_monitor_refresh_rate(&mut self, x_window: xproto::Window) {
        let Some(window_ref) = self.windows.get(&x_window) else {
            return;
        };
        let Some(RefreshState::PeriodicRefresh {
            refresh_rate,
            event_loop_token,
        }) = window_ref.refresh_state
        else {
            return;
        };
        let Some(new_rate) =
            refresh_rate_for(window_ref.root_bounds(), &self.monitor_refresh_rates)
        else {
            return;
        };
        if new_rate != refresh_rate {
            self.loop_handle.remove(event_loop_token);
            self.run_refresh_loop(x_window, new_rate);
        }
    }

    fn run_refresh_loop(&mut self, x_window: xproto::Window, refresh_rate: Duration) {
        let event_loop_token = self.start_refresh_loop(x_window, refresh_rate);
        if let Some(window_ref) = self.windows.get_mut(&x_window) {
            window_ref.refresh_state = Some(RefreshState::PeriodicRefresh {
                refresh_rate,
                event_loop_token,
            });
        }
    }

    fn stop_refresh_loop(&mut self, x_window: xproto::Window) {
        if let Some(window_ref) = self.windows.get_mut(&x_window)
            && let Some(RefreshState::PeriodicRefresh {
                refresh_rate,
                event_loop_token,
            }) = window_ref.refresh_state
        {
            self.loop_handle.remove(event_loop_token);
            window_ref.refresh_state = Some(RefreshState::Stopped { refresh_rate });
        }
    }

    /// Stops the refresh loop of a window until it has something to draw. Returns false when it
    /// has.
    fn stop_idle_refresh_loop(&mut self, x_window: xproto::Window) -> bool {
        if let Some(window_ref) = self.windows.get(&x_window)
            && window_ref.take_scheduled_frame()
        {
            return false;
        }
        self.stop_refresh_loop(x_window);
        true
    }

    #[must_use]
    fn start_refresh_loop(
        &self,
        x_window: xproto::Window,
        refresh_rate: Duration,
    ) -> RegistrationToken {
        let refresh_rate = if refresh_rate.is_zero() {
            Duration::from_millis(16)
        } else {
            refresh_rate
        };
        self.loop_handle
            .insert_source(calloop::timer::Timer::immediate(), {
                let this = self.this.clone();
                move |mut instant, (), _| {
                    let Some(client) = this.get_client() else {
                        return calloop::timer::TimeoutAction::Drop;
                    };
                    let xcb_connection = {
                        let mut state = client.0.borrow_mut();
                        let xcb_connection = state.xcb_connection.clone();
                        if let Some(window) = state.windows.get_mut(&x_window) {
                            let window = window.window.clone();
                            drop(state);
                            window.refresh(RequestFrameOptions {
                                bypass_inactive_throttling: false,
                                require_presentation: false,
                                force_render: false,
                                signal_at: PlatformFrameSignal::capture(|| instant),
                                signal_source: FrameRequestSource::LocalSchedule,
                            });
                        }
                        xcb_connection
                    };
                    client.process_x11_events(&xcb_connection).log_err();

                    if client.0.borrow_mut().stop_idle_refresh_loop(x_window) {
                        return calloop::timer::TimeoutAction::Drop;
                    }

                    // Take into account that some frames have been skipped
                    let now = Instant::now();
                    while instant < now {
                        instant += refresh_rate;
                    }
                    calloop::timer::TimeoutAction::ToInstant(instant)
                }
            })
            .expect("Failed to initialize window refresh timer")
    }

    fn get_cursor_icon(&mut self, style: CursorStyle) -> Option<xproto::Cursor> {
        if let Some(cursor) = self.cursor_cache.get(&style) {
            return *cursor;
        }

        let result = 'outer: {
            let mut errors = String::new();
            let cursor_icon_names = cursor_style_to_icon_names(style);
            for cursor_icon_name in cursor_icon_names {
                match self
                    .cursor_handle
                    .load_cursor(&self.xcb_connection, cursor_icon_name)
                {
                    Ok(loaded_cursor) => {
                        if loaded_cursor != x11rb::NONE {
                            break 'outer Ok(loaded_cursor);
                        }
                    }
                    Err(err) => {
                        errors.push_str(&err.to_string());
                        errors.push('\n');
                    }
                }
            }
            if !errors.is_empty() {
                Err(anyhow!(
                    "errors while loading cursor icons {:?}:\n{}",
                    cursor_icon_names,
                    errors
                ))
            } else {
                Err(anyhow!("did not find cursor icons {:?}", cursor_icon_names))
            }
        };

        let cursor = match result {
            Ok(cursor) => Some(cursor),
            Err(err) => {
                match self
                    .cursor_handle
                    .load_cursor(&self.xcb_connection, DEFAULT_CURSOR_ICON_NAME)
                {
                    // No theme has cursors.
                    Ok(x11rb::NONE) => {
                        log_cursor_icon_warning(err);
                        create_font_cursor(&self.xcb_connection, style)
                            .context("X11: error creating a cursor from the server's font")
                            .log_err()
                    }
                    Ok(default) => {
                        log_cursor_icon_warning(err.context(format!(
                            "X11: error loading cursor icon, falling back on default icon '{}'",
                            DEFAULT_CURSOR_ICON_NAME
                        )));
                        Some(default)
                    }
                    Err(default_err) => {
                        log_cursor_icon_warning(err.context(default_err).context(format!(
                            "X11: error loading default cursor fallback '{}'",
                            DEFAULT_CURSOR_ICON_NAME
                        )));
                        None
                    }
                }
            }
        };

        self.cursor_cache.insert(style, cursor);
        cursor
    }

    /// Without a size of their own, cursors follow the scale factor.
    fn reload_cursors(&mut self) -> anyhow::Result<()> {
        self.cursor_handle = cursor::Handle::new(
            &self.xcb_connection,
            self.x_root_index,
            &self.resource_database,
        )?
        .reply()?;
        // Each window takes its new cursor with its next style.
        self.cursor_styles.clear();
        for cursor in self.cursor_cache.drain().filter_map(|(_, cursor)| cursor) {
            self.xcb_connection.free_cursor(cursor)?;
        }
        Ok(())
    }

    fn get_or_create_invisible_cursor(&mut self) -> Option<xproto::Cursor> {
        if let Some(cursor) = self.invisible_cursor_cache {
            return Some(cursor);
        }
        let cursor = create_invisible_cursor(&self.xcb_connection)
            .context("X11: error while creating invisible cursor")
            .log_err()?;
        self.invisible_cursor_cache = Some(cursor);
        Some(cursor)
    }

    fn hide_cursor_until_mouse_moves(&mut self) {
        if self.cursor_hidden_window.is_some() {
            return;
        }
        let Some(focused_window) = self.mouse_focused_window else {
            // No window to apply the per-window invisible cursor to.
            return;
        };
        let Some(invisible_cursor) = self.get_or_create_invisible_cursor() else {
            return;
        };
        check_reply(
            || "Failed to hide cursor",
            self.xcb_connection.change_window_attributes(
                focused_window,
                &ChangeWindowAttributesAux {
                    cursor: Some(invisible_cursor),
                    ..Default::default()
                },
            ),
        )
        .log_err();
        self.xcb_connection.flush().log_err();
        self.cursor_hidden_window = Some(focused_window);
    }

    fn restore_cursor_after_hide(&mut self) {
        let Some(hidden_window) = self.cursor_hidden_window.take() else {
            return;
        };
        let style = self
            .cursor_styles
            .get(&hidden_window)
            .copied()
            .unwrap_or(CursorStyle::Arrow);
        let Some(cursor) = self.get_cursor_icon(style) else {
            log::warn!(
                "X11: no cursor icon available to restore {:?} after hide; cursor may stay invisible",
                style
            );
            return;
        };
        check_reply(
            || "Failed to restore cursor style after hide",
            self.xcb_connection.change_window_attributes(
                hidden_window,
                &ChangeWindowAttributesAux {
                    cursor: Some(cursor),
                    ..Default::default()
                },
            ),
        )
        .log_err();
        self.xcb_connection.flush().log_err();
    }
}

// Adapted from:
// https://docs.rs/winit/0.29.11/src/winit/platform_impl/linux/x11/monitor.rs.html#103-111
pub(crate) fn mode_refresh_rate(mode: &randr::ModeInfo) -> Duration {
    if mode.dot_clock == 0 || mode.htotal == 0 || mode.vtotal == 0 {
        return Duration::from_millis(16);
    }

    let mut dots = mode.htotal as u64 * mode.vtotal as u64;
    // Each refresh of an interlaced mode scans half of the lines.
    if mode.mode_flags.contains(randr::ModeFlag::INTERLACE) {
        dots /= 2;
    }
    if mode.mode_flags.contains(randr::ModeFlag::DOUBLE_SCAN) {
        dots *= 2;
    }
    let micros = dots * 1_000_000 / mode.dot_clock as u64;
    if micros == 0 {
        return Duration::from_millis(16);
    }
    log::info!("Refreshing every {}ms", micros / 1_000);
    Duration::from_micros(micros)
}

fn input_turn(event: &Event, atoms: &XcbAtoms) -> Turn {
    let turns_wheel = |detail| {
        matches!(
            button_or_scroll_from_event_detail(detail),
            Some(ButtonOrScroll::Scroll(_))
        )
    };
    match event {
        // Scrolling types nothing and leaves the focus where it is.
        Event::XinputButtonPress(button) | Event::XinputButtonRelease(button)
            if turns_wheel(button.detail) =>
        {
            Turn::Follows
        }
        Event::XinputButtonPress(_)
        | Event::XinputButtonRelease(_)
        | Event::XinputTouchBegin(_)
        | Event::XinputTouchUpdate(_)
        | Event::XinputTouchEnd(_)
        | Event::FocusOut(_) => Turn::Waits,
        Event::ClientMessage(message)
            if message.type_ == atoms.XdndDrop
                || (message.type_ == atoms.WM_PROTOCOLS
                    && message.data.as_data32()[0] == atoms.WM_DELETE_WINDOW) =>
        {
            Turn::Waits
        }
        Event::ClientMessage(message)
            if [atoms.XdndEnter, atoms.XdndPosition, atoms.XdndLeave].contains(&message.type_) =>
        {
            Turn::Follows
        }
        Event::KeyPress(_)
        | Event::KeyRelease(_)
        | Event::XinputMotion(_)
        | Event::XinputEnter(_)
        | Event::XinputLeave(_)
        | Event::XinputGesturePinchBegin(_)
        | Event::XinputGesturePinchUpdate(_)
        | Event::XinputGesturePinchEnd(_)
        | Event::FocusIn(_)
        // Tells which keys are held after `FocusIn`.
        | Event::KeymapNotify(_)
        | Event::XkbStateNotify(_) => Turn::Follows,
        _ => Turn::Passes,
    }
}

/// Whether only the second of two consecutive motions matters. The axes after the first two are
/// those of scrolling, where every motion counts.
fn supersedes_motion(motion: &xinput::MotionEvent, last: &xinput::MotionEvent) -> bool {
    let moves_pointer = |motion: &xinput::MotionEvent| {
        motion
            .valuator_mask
            .first()
            .is_some_and(|axes| axes & 3 != 0)
    };
    let scrolls = |motion: &xinput::MotionEvent| {
        let mut axes = motion.valuator_mask.iter().copied();
        axes.next().is_some_and(|axes| axes & !3 != 0) || axes.any(|axes| axes != 0)
    };
    moves_pointer(motion)
        && !scrolls(last)
        && motion.event == last.event
        && motion.sourceid == last.sourceid
        && motion.button_mask == last.button_mask
        && motion.mods.effective == last.mods.effective
}

/// The refresh interval of the monitor that shows most of the window, or of the first monitor
/// when the window is on none.
fn refresh_rate_for(window: Bounds<i32>, monitors: &[(Bounds<i32>, Duration)]) -> Option<Duration> {
    monitor_showing(window, monitors, |monitor| monitor.0).map(|(_, refresh_rate)| *refresh_rate)
}

/// The monitor that shows most of the window, or the first one when the window is on none.
pub(crate) fn monitor_showing<T>(
    window: Bounds<i32>,
    monitors: impl IntoIterator<Item = T>,
    bounds: impl Fn(&T) -> Bounds<i32>,
) -> Option<T> {
    let visible_area = |monitor: &T| {
        let overlap = bounds(monitor).intersect(&window).size;
        i64::from(overlap.width.max(0)) * i64::from(overlap.height.max(0))
    };
    monitors.into_iter().reduce(|best, monitor| {
        if visible_area(&monitor) > visible_area(&best) {
            monitor
        } else {
            best
        }
    })
}

/// Applies a visibility change to the refresh loop and reports the
/// resulting visibility to the window. Consumes the client borrow because the
/// visibility callback re-enters GPUI.
fn handle_visibility_changed(mut state: RefMut<'_, X11ClientState>, x_window: xproto::Window) {
    state.update_refresh_loop(x_window);
    let Some(window_ref) = state.windows.get(&x_window) else {
        return;
    };
    let is_mapped = window_ref.is_mapped;
    let visibility = window_ref.visibility();
    let window = window_ref.window.clone();
    drop(state);
    window.set_mapped(is_mapped);
    window.set_visibility(visibility);
}

fn pinch_end_phase(flags: xinput::GesturePinchEventFlags) -> gpui::TouchPhase {
    if flags.contains(xinput::GesturePinchEventFlags::GESTURE_PINCH_CANCELLED) {
        gpui::TouchPhase::Cancelled
    } else {
        gpui::TouchPhase::Ended
    }
}

/// XInput reports how far the fingers turned since the last event, in degrees clockwise.
fn pinch_rotation(delta_angle: xinput::Fp1616) -> gpui::Radians {
    gpui::degrees(delta_angle as f32 / 65536.0)
}

fn xinput_event_position(x: xinput::Fp1616, y: xinput::Fp1616, scale_factor: f32) -> Point<Pixels> {
    const FP1616_DIVISOR: f32 = (1_u32 << 16) as f32;
    point(
        px(x as f32 / FP1616_DIVISOR / scale_factor),
        px(y as f32 / FP1616_DIVISOR / scale_factor),
    )
}

/// The server numbers the touches of each device on its own.
fn touch_key(device: xinput::DeviceId, touch: u32) -> u64 {
    u64::from(device) << 32 | u64::from(touch)
}

/// Whether a finger lands on the screen itself, as on a touchscreen, unlike on a touchpad.
fn has_direct_touch(classes: &[xinput::DeviceClass]) -> bool {
    classes.iter().any(|class| {
        matches!(&class.data, xinput::DeviceClassData::Touch(touch)
            if touch.mode == xinput::TouchMode::DIRECT)
    })
}

/// Where a point of the root window is in this window.
fn position_in_window(
    window: &X11WindowStatePtr,
    (root_x, root_y): (xinput::Fp1616, xinput::Fp1616),
    scale_factor: f32,
) -> Point<Pixels> {
    let origin = window.root_bounds().origin.map(|value| value << 16);
    xinput_event_position(
        root_x.wrapping_sub(origin.x),
        root_y.wrapping_sub(origin.y),
        scale_factor,
    )
}

fn button_bit(detail: u32) -> u32 {
    1_u32.checked_shl(detail).unwrap_or(0)
}

fn fp3232_to_raw(value: xinput::Fp3232) -> i64 {
    i64::from(value.integral) << 32 | i64::from(value.frac)
}

fn detect_compositor_gpu(
    xcb_connection: &XCBConnection,
    screen: &xproto::Screen,
) -> Option<CompositorGpuHint> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;

    xcb_connection
        .extension_information(dri3::X11_EXTENSION_NAME)
        .ok()??;

    let reply = dri3::open(xcb_connection, screen.root, 0)
        .ok()?
        .reply()
        .ok()?;
    let fd = reply.device_fd;

    let path = format!("/proc/self/fd/{}", fd.as_raw_fd());
    let metadata = std::fs::metadata(&path).ok()?;

    crate::linux::compositor_gpu_hint_from_dev_t(metadata.rdev())
}

/// Returns the selection that the input method named by `XMODIFIERS` owns while it runs, and asks
/// for an event whenever the owner changes.
fn watch_input_method(xcb_connection: &XCBConnection, screen_index: usize) -> Option<xproto::Atom> {
    let modifiers = std::env::var("XMODIFIERS").ok()?;
    let name = format!("@server={}", modifiers.strip_prefix("@im=")?);
    let reply = get_reply(
        || "Failed to intern the X11 input method's name",
        xcb_connection.intern_atom(false, name.as_bytes()),
    );
    let selection = reply.log_err()?.atom;
    let root = xcb_connection.setup().roots[screen_index].root;
    let events = xfixes::SelectionEventMask::SET_SELECTION_OWNER
        | xfixes::SelectionEventMask::SELECTION_WINDOW_DESTROY
        | xfixes::SelectionEventMask::SELECTION_CLIENT_CLOSE;
    // Without XFixes, the next focus connects to an input method that started later.
    let watch = xfixes::query_version(xcb_connection, 1, 0)
        .and_then(|_| xfixes::select_selection_input(xcb_connection, root, selection, events));
    check_reply(|| "Failed to watch the X11 input method", watch).log_err();
    Some(selection)
}

/// Returns the selection that the desktop's settings manager owns while it runs, and asks for an
/// event whenever another one owns it or the settings change.
fn watch_xsettings(
    xcb_connection: &XCBConnection,
    settings: xproto::Atom,
    screen_index: usize,
) -> Option<xproto::Atom> {
    let name = format!("_XSETTINGS_S{screen_index}");
    let reply = get_reply(
        || "Failed to intern the X11 settings manager's name",
        xcb_connection.intern_atom(false, name.as_bytes()),
    );
    let selection = reply.log_err()?.atom;
    let root = xcb_connection.setup().roots[screen_index].root;
    let events = xfixes::SelectionEventMask::SET_SELECTION_OWNER;
    let watch = xfixes::query_version(xcb_connection, 1, 0)
        .and_then(|_| xfixes::select_selection_input(xcb_connection, root, selection, events));
    check_reply(|| "Failed to watch the X11 settings manager", watch).log_err();
    let reply = get_reply(
        || "Failed to find the X11 settings manager",
        xcb_connection.get_selection_owner(selection),
    );
    watch_xsettings_of(xcb_connection, reply.log_err()?.owner, settings);
    Some(selection)
}

/// Asks for an event whenever the settings of this settings manager change. Returns whether it has
/// any so far.
fn watch_xsettings_of(
    xcb_connection: &XCBConnection,
    owner: xproto::Window,
    settings: xproto::Atom,
) -> bool {
    if owner == x11rb::NONE {
        return false;
    }
    let events = ChangeWindowAttributesAux::new().event_mask(EventMask::PROPERTY_CHANGE);
    let watch = xcb_connection.change_window_attributes(owner, &events);
    check_reply(|| "Failed to watch the X11 settings", watch).log_err();
    get_reply(
        || "Failed to find the X11 settings",
        xcb_connection.get_property(false, owner, settings, AtomEnum::ANY, 0, 0),
    )
    .log_err()
    .is_some_and(|property| property.type_ != x11rb::NONE)
}

/// Returns the selection that EWMH requires a compositing manager to own while it runs, and asks for
/// an event whenever the owner changes.
fn watch_compositor(xcb_connection: &XCBConnection, screen_index: usize) -> Option<xproto::Atom> {
    let name = format!("_NET_WM_CM_S{screen_index}");
    let reply = get_reply(
        || format!("Failed to intern {name}"),
        xcb_connection.intern_atom(false, name.as_bytes()),
    );
    let selection = reply.log_with_level(Level::Debug)?.atom;
    let root = xcb_connection.setup().roots[screen_index].root;
    let events = xfixes::SelectionEventMask::SET_SELECTION_OWNER
        | xfixes::SelectionEventMask::SELECTION_WINDOW_DESTROY
        | xfixes::SelectionEventMask::SELECTION_CLIENT_CLOSE;
    let watch = xfixes::query_version(xcb_connection, 1, 0)
        .and_then(|_| xfixes::select_selection_input(xcb_connection, root, selection, events));
    check_reply(|| "Failed to watch the X11 compositor", watch).log_err();
    Some(selection)
}

fn check_compositor_present(
    xcb_connection: &XCBConnection,
    selection: Option<xproto::Atom>,
) -> bool {
    let Some(selection) = selection else {
        return false;
    };
    get_reply(
        || "Failed to get the owner of the X11 compositor's selection",
        xcb_connection.get_selection_owner(selection),
    )
    .log_with_level(Level::Debug)
    .is_some_and(|reply| reply.owner != x11rb::NONE)
}

fn read_net_supported(
    xcb_connection: &XCBConnection,
    atoms: &XcbAtoms,
    root: xproto::Window,
) -> Vec<u32> {
    let Some(supported_atoms) = get_reply(
        || "Failed to get _NET_SUPPORTED",
        xcb_connection.get_property(
            false,
            root,
            atoms._NET_SUPPORTED,
            xproto::AtomEnum::ATOM,
            0,
            1024,
        ),
    )
    .log_with_level(Level::Debug) else {
        return Vec::new();
    };

    supported_atoms
        .value
        .chunks_exact(4)
        .filter_map(|chunk| chunk.try_into().ok().map(u32::from_ne_bytes))
        .collect()
}

/// The types that a drag offers when it enters a window.
fn xdnd_offered_atoms(
    data: ClientMessageData,
    read_type_list: impl FnOnce(xproto::Window) -> Option<xproto::GetPropertyReply>,
) -> Vec<xproto::Atom> {
    let [source, flags, first, second, third] = data.as_data32();
    if flags & 1 != 0 {
        let reply = read_type_list(source);
        let offered = reply.as_ref().and_then(|reply| reply.value32());
        offered.into_iter().flatten().collect()
    } else {
        vec![first, second, third]
    }
}

fn xdnd_preferred_atom(
    offered: impl IntoIterator<Item = xproto::Atom>,
    uri_list: xproto::Atom,
    supported_text: &[xproto::Atom],
) -> xproto::Atom {
    let mut fallback = None;
    for atom in offered {
        // File drops need URLs; a plain-text offer may contain only bare paths.
        if atom == uri_list {
            return atom;
        }
        if fallback.is_none() && supported_text.contains(&atom) {
            fallback = Some(atom);
        }
    }
    fallback.unwrap_or(x11rb::NONE)
}

fn xdnd_read_property(
    connection: &XCBConnection,
    window: xproto::Window,
    property: xproto::Atom,
    max_words: u32,
) -> Option<xproto::GetPropertyReply> {
    get_reply(
        || "Failed to get XDND_DATA",
        connection.get_property(true, window, property, AtomEnum::ANY, 0, max_words),
    )
    .log_err()
}

fn xdnd_send_finished(
    xcb_connection: &XCBConnection,
    atoms: &XcbAtoms,
    source: xproto::Window,
    target: xproto::Window,
    accepted: bool,
) {
    let action = if accepted {
        atoms.XdndActionCopy
    } else {
        x11rb::NONE
    };
    let message = ClientMessageEvent {
        format: 32,
        window: target,
        type_: atoms.XdndFinished,
        data: ClientMessageData::from([source, u32::from(accepted), action, 0, 0]),
        sequence: 0,
        response_type: xproto::CLIENT_MESSAGE_EVENT,
    };
    check_reply(
        || "Failed to send XDnD finished event",
        xcb_connection.send_event(false, target, EventMask::default(), message),
    )
    .log_err();
    xcb_connection.flush().log_err();
}

fn xdnd_send_status(
    xcb_connection: &XCBConnection,
    atoms: &XcbAtoms,
    source: xproto::Window,
    target: xproto::Window,
    accepted: bool,
) {
    // The window reads the files and leaves them in place, whatever action the source suggests.
    // `XdndFinished` reports the same action.
    let action = if accepted {
        atoms.XdndActionCopy
    } else {
        x11rb::NONE
    };
    let message = ClientMessageEvent {
        format: 32,
        window: target,
        type_: atoms.XdndStatus,
        data: ClientMessageData::from([source, u32::from(accepted), 0, 0, action]),
        sequence: 0,
        response_type: xproto::CLIENT_MESSAGE_EVENT,
    };
    check_reply(
        || "Failed to send XDnD status event",
        xcb_connection.send_event(false, target, EventMask::default(), message),
    )
    .log_err();
    xcb_connection.flush().log_err();
}

/// Recomputes `pointer_device_states` by querying all pointer devices.
/// When a device is present in `scroll_values_to_preserve`, its value for `ScrollAxisState.scroll_value` is used.
fn current_pointer_device_states(
    xcb_connection: &XCBConnection,
    atoms: &XcbAtoms,
    scroll_values_to_preserve: &BTreeMap<xinput::DeviceId, PointerDeviceState>,
) -> Option<BTreeMap<xinput::DeviceId, PointerDeviceState>> {
    let devices_query_result = get_reply(
        || "Failed to query XInput devices",
        xcb_connection.xinput_xi_query_device(XINPUT_ALL_DEVICES),
    )
    .log_err()?;

    let mut pointer_device_states = BTreeMap::new();
    pointer_device_states.extend(
        devices_query_result
            .infos
            .iter()
            .filter(|info| is_pointer_device(info.type_))
            .filter_map(|info| {
                let old_state = scroll_values_to_preserve.get(&info.deviceid);
                let state = pointer_device_state(&info.classes, old_state)?;
                let properties = xcb_connection.xinput_xi_list_properties(info.deviceid);
                Some((info.deviceid, state, properties))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(device, mut state, properties)| {
                state.touchpad = properties
                    .ok()
                    .and_then(|cookie| cookie.reply().ok())
                    .is_some_and(|reply| reply.properties.contains(&atoms.LibinputTappingEnabled));
                (device, state)
            }),
    );
    if pointer_device_states.is_empty() {
        log::error!("Found no xinput mouse pointers.");
    }
    Some(pointer_device_states)
}

/// The scrolling of a pointer device, or `None` if it has no scroll classes. The scroll values of
/// `old_state` are kept for the axes that still exist.
fn pointer_device_state(
    classes: &[xinput::DeviceClass],
    old_state: Option<&PointerDeviceState>,
) -> Option<PointerDeviceState> {
    let scroll_data = classes
        .iter()
        .filter_map(|class| class.data.as_scroll())
        .copied()
        .rev()
        .collect::<Vec<_>>();
    let axis = |scroll_type, old: Option<&ScrollAxisState>| {
        scroll_data
            .iter()
            .find(|data| data.scroll_type == scroll_type)
            .map(|data| scroll_data_to_axis_state(data, old))
    };
    let horizontal = axis(
        xinput::ScrollType::HORIZONTAL,
        old_state.map(|state| &state.horizontal),
    );
    let vertical = axis(
        xinput::ScrollType::VERTICAL,
        old_state.map(|state| &state.vertical),
    );
    if horizontal.is_none() && vertical.is_none() {
        None
    } else {
        Some(PointerDeviceState {
            touchpad: false,
            horizontal: horizontal.unwrap_or_default(),
            vertical: vertical.unwrap_or_default(),
        })
    }
}

/// Returns true if the device is a pointer device. Does not include pointer device groups.
fn is_pointer_device(type_: xinput::DeviceType) -> bool {
    type_ == xinput::DeviceType::SLAVE_POINTER
}

fn scroll_data_to_axis_state(
    data: &xinput::DeviceClassDataScroll,
    old_axis_state_with_valid_scroll_value: Option<&ScrollAxisState>,
) -> ScrollAxisState {
    ScrollAxisState {
        scrolls_by_button: false,
        valuator_number: Some(data.number),
        multiplier: SCROLL_LINES / fp3232_to_raw(data.increment) as f32,
        scroll_value: old_axis_state_with_valid_scroll_value.and_then(|state| state.scroll_value),
    }
}

/// Forgets the last scroll values as the pointer enters. They count the scrolling anywhere, and a
/// grab by another client takes the pointer away without a `NORMAL` leave event. Returns whether
/// the pointer is in the window now. `UNGRAB` says so after a grab, such as the one of a button
/// that was pressed in another app.
fn pointer_entered(
    mode: xinput::NotifyMode,
    pointer_device_states: &mut BTreeMap<xinput::DeviceId, PointerDeviceState>,
) -> bool {
    reset_all_pointer_device_scroll_positions(pointer_device_states);
    mode == xinput::NotifyMode::NORMAL
        || mode == xinput::NotifyMode::UNGRAB
        || mode == xinput::NotifyMode::PASSIVE_UNGRAB
}

fn reset_all_pointer_device_scroll_positions(
    pointer_device_states: &mut BTreeMap<xinput::DeviceId, PointerDeviceState>,
) {
    pointer_device_states
        .iter_mut()
        .for_each(|(_, device_state)| reset_pointer_device_scroll_positions(device_state));
}

fn reset_pointer_device_scroll_positions(pointer: &mut PointerDeviceState) {
    pointer.horizontal.scroll_value = None;
    pointer.vertical.scroll_value = None;
}

/// A device that changes itself can scroll differently afterwards: its scroll classes say how.
fn device_changed(
    event: &xinput::DeviceChangedEvent,
    pointer_device_states: &mut BTreeMap<xinput::DeviceId, PointerDeviceState>,
) {
    if event.reason != xinput::ChangeReason::DEVICE_CHANGE {
        return;
    }
    match pointer_device_state(&event.classes, None) {
        Some(mut pointer) => {
            pointer.touchpad = pointer_device_states
                .get(&event.sourceid)
                .is_some_and(|old| old.touchpad);
            pointer_device_states.insert(event.sourceid, pointer);
        }
        None => {
            pointer_device_states.remove(&event.sourceid);
        }
    }
}

fn scrolls_by_button(pointer: &PointerDeviceState, direction: &ScrollDirection) -> bool {
    match direction {
        ScrollDirection::Up | ScrollDirection::Down => pointer.vertical.scrolls_by_button,
        ScrollDirection::Left | ScrollDirection::Right => pointer.horizontal.scrolls_by_button,
    }
}

/// Returns the scroll delta for a smooth scrolling motion event, or `None` if no scroll data is present.
fn get_scroll_delta_and_update_state(
    pointer: &mut PointerDeviceState,
    event: &xinput::MotionEvent,
) -> Option<Point<f32>> {
    pointer.horizontal.scrolls_by_button = false;
    pointer.vertical.scrolls_by_button = false;
    let delta_x = get_axis_scroll_delta_and_update_state(event, &mut pointer.horizontal);
    let delta_y = get_axis_scroll_delta_and_update_state(event, &mut pointer.vertical);
    if delta_x.is_some() || delta_y.is_some() {
        Some(Point::new(delta_x.unwrap_or(0.0), delta_y.unwrap_or(0.0)))
    } else {
        None
    }
}

fn get_axis_scroll_delta_and_update_state(
    event: &xinput::MotionEvent,
    axis: &mut ScrollAxisState,
) -> Option<f32> {
    let axis_index = get_valuator_axis_index(&event.valuator_mask, axis.valuator_number?)?;
    if let Some(axis_value) = event.axisvalues.get(axis_index) {
        // The value adds up all scrolling so far. Rounding it to `f32` before the subtraction
        // would lose small steps.
        let new_scroll = fp3232_to_raw(*axis_value);
        let delta_scroll = axis
            .scroll_value
            .map(|old_scroll| old_scroll.wrapping_sub(new_scroll) as f32 * axis.multiplier);
        axis.scroll_value = Some(new_scroll);
        axis.scrolls_by_button = delta_scroll.is_none();
        delta_scroll
    } else {
        log::error!("Encountered invalid XInput valuator_mask, scrolling may not work properly.");
        None
    }
}

fn motion_scroll(
    pointer: &mut PointerDeviceState,
    fingers: &mut FingerScroll<xproto::Window>,
    event: &xinput::MotionEvent,
    position: Point<Pixels>,
    modifiers: Modifiers,
) -> Option<gpui::ScrollEvent> {
    let delta = get_scroll_delta_and_update_state(pointer, event)?;
    if !pointer.touchpad {
        return Some(make_scroll_wheel_event(position, delta, modifiers));
    }
    let moved = delta != Point::default();
    // An axis without an earlier value may have moved.
    let stopped =
        !moved && !pointer.horizontal.scrolls_by_button && !pointer.vertical.scrolls_by_button;
    let lines = scroll_direction(delta, modifiers);
    // An increment of the driver is 15 of the units that Wayland reports.
    let pixels = lines.map(|lines| px(lines * (15.0 * PIXELS_PER_UNIT / SCROLL_LINES)));
    fingers.frame(
        event.event,
        moved.then_some(ScrollDelta::Pixels(pixels)),
        stopped,
        position,
        modifiers,
    )
}

fn scroll_direction(scroll_delta: Point<f32>, modifiers: Modifiers) -> Point<f32> {
    // When shift is held down, vertical scrolling turns into horizontal scrolling.
    if modifiers.shift {
        Point {
            x: scroll_delta.x + scroll_delta.y,
            y: 0.0,
        }
    } else {
        scroll_delta
    }
}

fn make_scroll_wheel_event(
    position: Point<Pixels>,
    scroll_delta: Point<f32>,
    modifiers: Modifiers,
) -> gpui::ScrollEvent {
    let delta = scroll_direction(scroll_delta, modifiers);
    gpui::ScrollEvent {
        position,
        delta: ScrollDelta::Lines(delta),
        modifiers,
        touch_phase: TouchPhase::default(),
        source: gpui::ScrollSource::Pointer,
    }
}

fn create_invisible_cursor(
    connection: &XCBConnection,
) -> anyhow::Result<crate::linux::x11::client::xproto::Cursor> {
    let empty_pixmap = connection.generate_id()?;
    let root = connection.setup().roots[0].root;
    connection.create_pixmap(1, empty_pixmap, root, 1, 1)?;

    let cursor = connection.generate_id()?;
    connection.create_cursor(cursor, empty_pixmap, empty_pixmap, 0, 0, 0, 0, 0, 0, 0, 0)?;

    connection.free_pixmap(empty_pixmap)?;

    xcb_flush(connection);
    Ok(cursor)
}

/// Takes a cursor from the font that every X server has.
///
/// `load_cursor` of `x11rb` documents this as its own fallback, but returns no cursor instead.
fn create_font_cursor(
    connection: &XCBConnection,
    style: CursorStyle,
) -> anyhow::Result<xproto::Cursor> {
    // The numbers are those of `X11/cursorfont.h`.
    let shape = match style {
        CursorStyle::Arrow
        | CursorStyle::OperationNotAllowed
        | CursorStyle::DragLink
        | CursorStyle::DragCopy
        | CursorStyle::ContextualMenu => 68, // left_ptr
        CursorStyle::IBeam | CursorStyle::IBeamCursorForVerticalLayout => 152, // xterm
        CursorStyle::Crosshair => 34,                                          // crosshair
        CursorStyle::OpenHand => 58,                                           // hand1
        CursorStyle::ClosedHand | CursorStyle::PointingHand => 60,             // hand2
        CursorStyle::ResizeLeft => 70,                                         // left_side
        CursorStyle::ResizeRight => 96,                                        // right_side
        CursorStyle::ResizeUp => 138,                                          // top_side
        CursorStyle::ResizeDown => 16,                                         // bottom_side
        CursorStyle::ResizeLeftRight | CursorStyle::ResizeColumn => 108,       // sb_h_double_arrow
        CursorStyle::ResizeUpDown | CursorStyle::ResizeRow => 116,             // sb_v_double_arrow
        CursorStyle::ResizeUpLeftDownRight => 14, // bottom_right_corner
        CursorStyle::ResizeUpRightDownLeft => 12, // bottom_left_corner
    };
    let font = connection.generate_id()?;
    connection.open_font(font, b"cursor")?;
    let cursor = connection.generate_id()?;
    // The mask of a shape has the next number. The shape is black, with a white edge.
    connection.create_glyph_cursor(
        cursor,
        font,
        font,
        shape,
        shape + 1,
        0,
        0,
        0,
        u16::MAX,
        u16::MAX,
        u16::MAX,
    )?;
    connection.close_font(font)?;
    Ok(cursor)
}

enum DpiMode {
    Randr,
    Scale(f32),
    NotSet,
}

/// The keys of the event start at keycode 8, the first one that a keyboard can have.
fn is_key_down(event: &xproto::KeymapNotifyEvent, key: xproto::Keycode) -> bool {
    let Some(byte) = usize::from(key / 8).checked_sub(1) else {
        return false;
    };
    event.keys[byte] & (1 << (key % 8)) != 0
}

/// Asks for an event whenever a program copies or selects something.
fn watch_clipboard(connection: &XCBConnection, root: xproto::Window) -> anyhow::Result<()> {
    let clipboard = connection.intern_atom(false, b"CLIPBOARD")?.reply()?.atom;
    // The server has to know the version before any other request.
    xfixes::query_version(connection, 1, 0)?.reply()?;
    let mask = xfixes::SelectionEventMask::SET_SELECTION_OWNER;
    for selection in [clipboard, AtomEnum::PRIMARY.into()] {
        xfixes::select_selection_input(connection, root, selection, mask)?.check()?;
    }
    Ok(())
}

fn get_scale_factor(
    connection: &XCBConnection,
    resource_database: &Database,
    screen_index: usize,
) -> f32 {
    let env_dpi = std::env::var(GPUI_X11_SCALE_FACTOR_ENV)
        .ok()
        .map(|var| {
            if var.to_lowercase() == "randr" {
                DpiMode::Randr
            } else if let Ok(scale) = var.parse::<f32>() {
                if valid_scale_factor(scale) {
                    DpiMode::Scale(scale)
                } else {
                    panic!(
                        "`{}` must be a positive normal number or `randr`. Got `{}`",
                        GPUI_X11_SCALE_FACTOR_ENV, var
                    );
                }
            } else if var.is_empty() {
                DpiMode::NotSet
            } else {
                panic!(
                    "`{}` must be a positive number or `randr`. Got `{}`",
                    GPUI_X11_SCALE_FACTOR_ENV, var
                );
            }
        })
        .unwrap_or(DpiMode::NotSet);

    match env_dpi {
        DpiMode::Scale(scale) => {
            log::info!(
                "Using scale factor from {}: {}",
                GPUI_X11_SCALE_FACTOR_ENV,
                scale
            );
            return scale;
        }
        DpiMode::Randr => {
            if let Some(scale) = get_randr_scale_factor(connection, screen_index) {
                log::info!(
                    "Using RandR scale factor from {}=randr: {}",
                    GPUI_X11_SCALE_FACTOR_ENV,
                    scale
                );
                return scale;
            }
            log::warn!("Failed to calculate RandR scale factor, falling back to default");
            return 1.0;
        }
        DpiMode::NotSet => {}
    }

    // Desktops with a larger text size set Xft.dpi above the window scaling factor, which is a
    // whole number.
    let window_scale = xsettings_scale_factor(connection, screen_index);
    let text_scale = xft_dpi_scale_factor(resource_database);
    if let Some(scale) = window_scale
        && text_scale.is_none_or(|text_scale| text_scale < scale)
    {
        log::info!("Using scale factor from XSettings: {}", scale);
        return scale;
    }
    if let Some(scale) = text_scale {
        log::info!("Using scale factor from Xft.dpi: {}", scale);
        return scale;
    }

    if let Some(scale) = get_randr_scale_factor(connection, screen_index) {
        log::info!("Using RandR scale factor: {}", scale);
        return scale;
    }

    log::info!("Using default scale factor: 1.0");
    1.0
}

/// Whether `Xft.antialias` and `Xft.rgba` ask for text without the colored fringes of subpixel
/// antialiasing. GPUI has no unantialiased mode, so grayscale is the closest. The rasterizer only
/// draws the subpixels of a horizontal panel, so vertical ones get grayscale too.
fn xft_asks_for_grayscale(resource_database: &Database, desktop: &DesktopSettings) -> bool {
    let setting = |name: &str| {
        resource_database
            .get_string(name, "")
            .map(|value| value.trim().to_ascii_lowercase())
    };
    // The settings manager speaks for the programs that follow it, the X resources for the rest.
    let antialias_off = desktop.xft_antialias.map(|on| !on).unwrap_or_else(|| {
        setting("Xft.antialias")
            .is_some_and(|value| matches!(value.as_str(), "0" | "false" | "off" | "no"))
    });
    let order = desktop.xft_rgba.clone().or_else(|| setting("Xft.rgba"));
    antialias_off || order.is_some_and(|value| matches!(value.as_str(), "none" | "vrgb" | "vbgr"))
}

fn xft_dpi_scale_factor(resource_database: &Database) -> Option<f32> {
    let dpi = resource_database
        .get_value::<f32>("Xft.dpi", "Xft.dpi")
        .ok()
        .flatten()?;
    let scale = dpi / 96.0; // base dpi
    if valid_scale_factor(scale) {
        Some(scale)
    } else {
        log::warn!("Ignoring invalid Xft.dpi value {dpi} (scale factor {scale})");
        None
    }
}

fn get_randr_scale_factor(connection: &XCBConnection, screen_index: usize) -> Option<f32> {
    let root = connection.setup().roots.get(screen_index)?.root;

    let version_cookie = connection.randr_query_version(1, 6).ok()?;
    let version_reply = version_cookie.reply().ok()?;
    if version_reply.major_version < 1
        || (version_reply.major_version == 1 && version_reply.minor_version < 5)
    {
        return legacy_get_randr_scale_factor(connection, root); // for randr <1.5
    }

    let monitors_cookie = connection.randr_get_monitors(root, true).ok()?; // true for active only
    let monitors_reply = monitors_cookie.reply().ok()?;

    let mut fallback_scale: Option<f32> = None;
    for monitor in monitors_reply.monitors {
        if monitor.width_in_millimeters == 0 || monitor.height_in_millimeters == 0 {
            continue;
        }
        let scale_factor = get_dpi_factor(
            (monitor.width as u32, monitor.height as u32),
            (
                monitor.width_in_millimeters as u64,
                monitor.height_in_millimeters as u64,
            ),
        );
        if monitor.primary {
            return Some(scale_factor);
        } else if fallback_scale.is_none() {
            fallback_scale = Some(scale_factor);
        }
    }

    fallback_scale
}

fn legacy_get_randr_scale_factor(connection: &XCBConnection, root: u32) -> Option<f32> {
    let primary_cookie = connection.randr_get_output_primary(root).ok()?;
    let primary_reply = primary_cookie.reply().ok()?;
    let primary_output = primary_reply.output;

    let primary_output_cookie = connection
        .randr_get_output_info(primary_output, x11rb::CURRENT_TIME)
        .ok()?;
    let primary_output_info = primary_output_cookie.reply().ok()?;

    // try primary
    if primary_output_info.connection == randr::Connection::CONNECTED
        && primary_output_info.mm_width > 0
        && primary_output_info.mm_height > 0
        && primary_output_info.crtc != 0
    {
        let crtc_cookie = connection
            .randr_get_crtc_info(primary_output_info.crtc, x11rb::CURRENT_TIME)
            .ok()?;
        let crtc_info = crtc_cookie.reply().ok()?;

        if crtc_info.width > 0 && crtc_info.height > 0 {
            let scale_factor = get_dpi_factor(
                (crtc_info.width as u32, crtc_info.height as u32),
                (
                    primary_output_info.mm_width as u64,
                    primary_output_info.mm_height as u64,
                ),
            );
            return Some(scale_factor);
        }
    }

    // fallback: full scan
    let resources_cookie = connection.randr_get_screen_resources_current(root).ok()?;
    let screen_resources = resources_cookie.reply().ok()?;

    let mut crtc_cookies = Vec::with_capacity(screen_resources.crtcs.len());
    for &crtc in &screen_resources.crtcs {
        if let Ok(cookie) = connection.randr_get_crtc_info(crtc, x11rb::CURRENT_TIME) {
            crtc_cookies.push((crtc, cookie));
        }
    }

    let mut crtc_infos: FxHashMap<randr::Crtc, randr::GetCrtcInfoReply> = FxHashMap::default();
    let mut valid_outputs: FxHashSet<randr::Output> = FxHashSet::default();
    for (crtc, cookie) in crtc_cookies {
        if let Ok(reply) = cookie.reply()
            && reply.width > 0
            && reply.height > 0
            && !reply.outputs.is_empty()
        {
            crtc_infos.insert(crtc, reply.clone());
            valid_outputs.extend(&reply.outputs);
        }
    }

    if valid_outputs.is_empty() {
        return None;
    }

    let mut output_cookies = Vec::with_capacity(valid_outputs.len());
    for &output in &valid_outputs {
        if let Ok(cookie) = connection.randr_get_output_info(output, x11rb::CURRENT_TIME) {
            output_cookies.push((output, cookie));
        }
    }
    let mut output_infos: FxHashMap<randr::Output, randr::GetOutputInfoReply> =
        FxHashMap::default();
    for (output, cookie) in output_cookies {
        if let Ok(reply) = cookie.reply() {
            output_infos.insert(output, reply);
        }
    }

    let mut fallback_scale: Option<f32> = None;
    for crtc_info in crtc_infos.values() {
        for &output in &crtc_info.outputs {
            if let Some(output_info) = output_infos.get(&output) {
                if output_info.connection != randr::Connection::CONNECTED {
                    continue;
                }

                if output_info.mm_width == 0 || output_info.mm_height == 0 {
                    continue;
                }

                let scale_factor = get_dpi_factor(
                    (crtc_info.width as u32, crtc_info.height as u32),
                    (output_info.mm_width as u64, output_info.mm_height as u64),
                );

                if output != primary_output && fallback_scale.is_none() {
                    fallback_scale = Some(scale_factor);
                }
            }
        }
    }

    fallback_scale
}

fn get_dpi_factor((width_px, height_px): (u32, u32), (width_mm, height_mm): (u64, u64)) -> f32 {
    // Some TVs and projectors report their aspect ratio instead of their size.
    if matches!((width_mm, height_mm), (160, 90 | 100) | (16, 9 | 10)) {
        return 1.0;
    }

    let ppmm = ((width_px as f64 * height_px as f64) / (width_mm as f64 * height_mm as f64)).sqrt(); // pixels per mm

    const MM_PER_INCH: f64 = 25.4;
    const BASE_DPI: f64 = 96.0;
    const QUANTIZE_STEP: f64 = 12.0; // e.g. 1.25 = 15/12, 1.5 = 18/12, 1.75 = 21/12, 2.0 = 24/12
    const MIN_SCALE: f64 = 1.0;
    const MAX_SCALE: f64 = 20.0;

    let dpi_factor =
        ((ppmm * (QUANTIZE_STEP * MM_PER_INCH / BASE_DPI)).round() / QUANTIZE_STEP).max(MIN_SCALE);

    let validated_factor = if dpi_factor <= MAX_SCALE {
        dpi_factor
    } else {
        MIN_SCALE
    };

    if valid_scale_factor(validated_factor as f32) {
        validated_factor as f32
    } else {
        log::warn!(
            "Calculated DPI factor {} is invalid, using 1.0",
            validated_factor
        );
        1.0
    }
}

fn xsettings_scale_factor(connection: &XCBConnection, screen_index: usize) -> Option<f32> {
    parse_xsettings_scale_factor(&xsettings_data(connection, screen_index)?)
}

/// What the desktop's settings manager says about the things that GPUI follows.
#[derive(Debug, Default, PartialEq)]
struct DesktopSettings {
    double_click_interval: Option<Duration>,
    double_click_distance: Option<Pixels>,
    /// `Xft/RGBA`, in lower case.
    xft_rgba: Option<String>,
    xft_antialias: Option<bool>,
}

fn desktop_settings(connection: &XCBConnection, screen_index: usize) -> DesktopSettings {
    xsettings_data(connection, screen_index)
        .map(|data| parse_desktop_settings(&data))
        .unwrap_or_default()
}

fn parse_desktop_settings(data: &[u8]) -> DesktopSettings {
    let mut settings = DesktopSettings::default();
    for (name, value) in xsettings_entries(data) {
        match (name, value) {
            // In milliseconds. An accessibility setting can be long, but nothing beyond ten
            // seconds is a double click.
            (b"Net/DoubleClickTime", XSettingValue::Integer(milliseconds)) => {
                settings.double_click_interval = (1..=10_000)
                    .contains(&milliseconds)
                    .then(|| Duration::from_millis(milliseconds as u64));
            }
            (b"Net/DoubleClickDistance", XSettingValue::Integer(distance)) => {
                settings.double_click_distance =
                    (1..=1_000).contains(&distance).then(|| px(distance as f32));
            }
            (b"Xft/RGBA", XSettingValue::String(order)) => {
                settings.xft_rgba = Some(String::from_utf8_lossy(order).to_ascii_lowercase());
            }
            (b"Xft/Antialias", XSettingValue::Integer(antialias)) => {
                settings.xft_antialias = Some(antialias != 0);
            }
            _ => {}
        }
    }
    settings
}

/// The data of the settings that the desktop's settings manager owns.
fn xsettings_data(connection: &XCBConnection, screen_index: usize) -> Option<Vec<u8>> {
    let selection_name = format!("_XSETTINGS_S{screen_index}");
    let selection = connection
        .intern_atom(true, selection_name.as_bytes())
        .ok()?
        .reply()
        .ok()?
        .atom;
    if selection == x11rb::NONE {
        return None;
    }
    let owner = connection
        .get_selection_owner(selection)
        .ok()?
        .reply()
        .ok()?
        .owner;
    if owner == x11rb::NONE {
        return None;
    }

    let settings = connection
        .intern_atom(true, b"_XSETTINGS_SETTINGS")
        .ok()?
        .reply()
        .ok()?
        .atom;
    if settings == x11rb::NONE {
        return None;
    }
    let property = connection
        .get_property(false, owner, settings, AtomEnum::ANY, 0, u32::MAX / 4)
        .ok()?
        .reply()
        .ok()?;
    (property.format == 8).then_some(property.value)
}

fn parse_xsettings_scale_factor(data: &[u8]) -> Option<f32> {
    xsettings_entries(data).into_iter().find_map(|entry| {
        let (b"Gdk/WindowScalingFactor", XSettingValue::Integer(value)) = entry else {
            return None;
        };
        let scale = value as f32;
        (scale > 1.0 && valid_scale_factor(scale)).then_some(scale)
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum XSettingValue<'a> {
    Integer(i32),
    String(&'a [u8]),
    Color,
}

/// The settings of a settings manager's data, up to the first one that is cut off.
fn xsettings_entries(data: &[u8]) -> Vec<(&[u8], XSettingValue<'_>)> {
    let mut entries = Vec::new();
    if data.len() < 12 {
        return entries;
    }
    let little_endian = match data[0] {
        0 => true,
        1 => false,
        _ => return entries,
    };
    let read_u16 = |offset: usize| -> Option<u16> {
        let bytes = data.get(offset..offset.checked_add(2)?)?;
        Some(if little_endian {
            u16::from_le_bytes(bytes.try_into().ok()?)
        } else {
            u16::from_be_bytes(bytes.try_into().ok()?)
        })
    };
    let read_u32 = |offset: usize| -> Option<u32> {
        let bytes = data.get(offset..offset.checked_add(4)?)?;
        Some(if little_endian {
            u32::from_le_bytes(bytes.try_into().ok()?)
        } else {
            u32::from_be_bytes(bytes.try_into().ok()?)
        })
    };
    let align = |value: usize| value.checked_add(3).map(|value| value & !3);

    let read_entry = |offset: &mut usize| -> Option<(&[u8], XSettingValue<'_>)> {
        let setting_type = *data.get(*offset)?;
        let name_length = read_u16(offset.checked_add(2)?)? as usize;
        *offset = offset.checked_add(4)?;
        let name_end = offset.checked_add(name_length)?;
        let name = data.get(*offset..name_end)?;
        *offset = align(name_end)?.checked_add(4)?;

        let value = match setting_type {
            0 => {
                let value = read_u32(*offset)? as i32;
                *offset = offset.checked_add(4)?;
                XSettingValue::Integer(value)
            }
            1 => {
                let value_length = read_u32(*offset)? as usize;
                *offset = offset.checked_add(4)?;
                let value_end = offset.checked_add(value_length)?;
                let value = data.get(*offset..value_end)?;
                *offset = align(value_end)?;
                XSettingValue::String(value)
            }
            2 => {
                *offset = offset.checked_add(8)?;
                data.get(offset.checked_sub(8)?..*offset)?;
                XSettingValue::Color
            }
            _ => return None,
        };
        Some((name, value))
    };

    let setting_count = read_u32(8).unwrap_or(0) as usize;
    let mut offset = 12;
    for _ in 0..setting_count {
        let Some(entry) = read_entry(&mut offset) else {
            break;
        };
        entries.push(entry);
    }
    entries
}

#[inline]
fn valid_scale_factor(scale_factor: f32) -> bool {
    scale_factor.is_sign_positive() && scale_factor.is_normal()
}

/// Feeds a key press to the compose state and updates the keystroke with a composed character.
///
/// Returns what the input handler needs before it receives the key press.
fn compose_key_press(
    compose_state: &mut xkbc::compose::State,
    pre_edit_text: &mut Option<String>,
    keystroke: &mut Keystroke,
    keysym: xkbc::Keysym,
) -> SmallVec<[ImeInput; 2]> {
    let mut ime_inputs = SmallVec::new();
    compose_state.feed(keysym);
    match compose_state.status() {
        xkbc::Status::Composed => {
            pre_edit_text.take();
            apply_composed_text(keystroke, compose_state);
        }
        xkbc::Status::Composing => {
            keystroke.key_char = None;
            *pre_edit_text = compose_state
                .utf8()
                .or(keystroke_underlying_dead_key(keysym));
            let pre_edit = pre_edit_text.clone().unwrap_or_default();
            ime_inputs.push(ImeInput::SetMarkedText(pre_edit, None));
        }
        xkbc::Status::Cancelled => {
            if let Some(pre_edit) = pre_edit_text.take() {
                ime_inputs.push(ImeInput::InsertText(pre_edit));
            }
            *pre_edit_text = keystroke_underlying_dead_key(keysym);
            if let Some(current_key) = pre_edit_text.clone() {
                ime_inputs.push(ImeInput::SetMarkedText(current_key, None));
            }
            compose_state.feed(keysym);
        }
        xkbc::Status::Nothing => {}
    }
    ime_inputs
}

/// Reads the keymap and the pressed modifiers from the X server. xkbcommon returns null for a
/// keymap that it cannot read, which its wrappers pass on.
fn read_xkb_state(
    context: &xkbc::Context,
    connection: &XCBConnection,
    device_id: i32,
) -> anyhow::Result<xkbc::State> {
    let keymap = xkbc::x11::keymap_new_from_device(
        context,
        connection,
        device_id,
        xkbc::KEYMAP_COMPILE_NO_FLAGS,
    );
    anyhow::ensure!(
        !keymap.get_raw_ptr().is_null(),
        "X11: Failed to read the keymap"
    );
    let state = xkbc::x11::state_new_from_device(&keymap, connection, device_id);
    anyhow::ensure!(
        !state.get_raw_ptr().is_null(),
        "X11: Failed to read the keyboard state"
    );
    Ok(state)
}

#[inline]
fn xkb_state_for_key_event(xkb: &xkbc::State, event_state: xproto::KeyButMask) -> xkbc::State {
    let keymap = xkb.get_keymap();
    let mut key_event_state = xkbc::State::new(&keymap);

    let active_modifier_mask: xkbc::ModMask = u16::from(
        event_state
            & (xproto::KeyButMask::SHIFT
                | xproto::KeyButMask::LOCK
                | xproto::KeyButMask::CONTROL
                | xproto::KeyButMask::MOD1
                | xproto::KeyButMask::MOD2
                | xproto::KeyButMask::MOD3
                | xproto::KeyButMask::MOD4
                | xproto::KeyButMask::MOD5),
    )
    .into();
    let latched_modifiers = xkb.serialize_mods(xkbc::STATE_MODS_LATCHED) & active_modifier_mask;
    let locked_modifiers = xkb.serialize_mods(xkbc::STATE_MODS_LOCKED) & active_modifier_mask;
    let depressed_modifiers = active_modifier_mask & !(latched_modifiers | locked_modifiers);

    key_event_state.update_mask(
        depressed_modifiers,
        latched_modifiers,
        locked_modifiers,
        xkb.serialize_layout(xkbc::STATE_LAYOUT_DEPRESSED),
        xkb.serialize_layout(xkbc::STATE_LAYOUT_LATCHED),
        xkb.serialize_layout(xkbc::STATE_LAYOUT_LOCKED),
    );

    key_event_state
}

mod file_drag_out;
#[cfg(test)]
mod file_drag_tests;
#[cfg(test)]
mod input_tests;
#[cfg(test)]
mod scale_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux::platform::is_within_click_distance;

    #[test]
    fn the_wheel_and_the_held_keys_wait_only_behind_what_waits() {
        let atoms = XcbAtoms::default();
        let button = |detail| {
            Event::XinputButtonPress(xinput::ButtonPressEvent {
                detail,
                ..Default::default()
            })
        };
        assert!(input_turn(&button(1), &atoms) == Turn::Waits);
        assert!(input_turn(&button(4), &atoms) == Turn::Follows);
        assert!(input_turn(&Event::KeymapNotify(Default::default()), &atoms) == Turn::Follows);
    }

    #[test]
    fn focus_lost_resets_ime_only_for_focused_or_active_xim_window() {
        for (state, expected) in [
            (
                XimFocusLoss {
                    focused_window: true,
                    xim_window: false,
                    composing: false,
                    had_ime_focus: false,
                },
                true,
            ),
            (
                XimFocusLoss {
                    focused_window: false,
                    xim_window: true,
                    composing: true,
                    had_ime_focus: false,
                },
                true,
            ),
            (
                XimFocusLoss {
                    focused_window: false,
                    xim_window: true,
                    composing: false,
                    had_ime_focus: true,
                },
                true,
            ),
            (
                XimFocusLoss {
                    focused_window: false,
                    xim_window: false,
                    composing: true,
                    had_ime_focus: true,
                },
                false,
            ),
            (
                XimFocusLoss {
                    focused_window: false,
                    xim_window: true,
                    composing: false,
                    had_ime_focus: false,
                },
                false,
            ),
        ] {
            assert_eq!(state.should_reset(), expected);
        }
    }

    #[test]
    fn refresh_rate_follows_the_monitor_showing_most_of_the_window() {
        let monitor = |x, hz: u64| {
            let area = Bounds::new(point(x, 0), size(1920, 1080));
            (area, Duration::from_micros(1_000_000 / hz))
        };
        let monitors = [monitor(0, 60), monitor(1920, 144)];
        let rate_at = |x| refresh_rate_for(Bounds::new(point(x, 100), size(800, 600)), &monitors);

        assert_eq!(rate_at(100), Some(monitors[0].1));
        assert_eq!(rate_at(1600), Some(monitors[1].1));
        assert_eq!(rate_at(9000), Some(monitors[0].1));
    }

    #[test]
    fn xinput_event_position_keeps_double_click_at_distance_limit() {
        let first = xinput_event_position(10 << 16, 10 << 16, 1.0);
        let second = xinput_event_position(15 << 16, 10 << 16, 1.0);
        assert!(is_within_click_distance(first, second));
    }

    #[test]
    fn xinput_event_position_decodes_scaled_signed_fractions() {
        let position = xinput_event_position(-(3 << 15), 5 << 15, 2.0);
        assert_eq!(position, point(px(-0.75), px(1.25)));
    }

    #[test]
    fn pinch_end_reports_whether_the_gesture_was_cancelled() {
        let cancelled = xinput::GesturePinchEventFlags::GESTURE_PINCH_CANCELLED;
        assert_eq!(pinch_end_phase(cancelled), gpui::TouchPhase::Cancelled);
        assert_eq!(
            pinch_end_phase(xinput::GesturePinchEventFlags::default()),
            gpui::TouchPhase::Ended
        );
    }

    #[test]
    fn pinch_rotation_decodes_signed_degrees() {
        assert_eq!(pinch_rotation(45 << 16), gpui::degrees(45.0));
        assert_eq!(pinch_rotation(-(3 << 15)), gpui::degrees(-1.5));
    }

    #[test]
    fn small_scroll_steps_are_kept_at_large_scroll_positions() {
        let fp3232 = |value: f64| {
            let integral = value.floor();
            xinput::Fp3232 {
                integral: integral as i32,
                frac: ((value - integral) * 2_f64.powi(32)) as u32,
            }
        };
        for start in [100_000.0, -100_000.0] {
            let scroll_class = xinput::DeviceClassDataScroll {
                number: 3,
                scroll_type: xinput::ScrollType::VERTICAL,
                flags: xinput::ScrollFlags::default(),
                increment: fp3232(1.0),
            };
            let mut pointer = PointerDeviceState {
                touchpad: false,
                horizontal: ScrollAxisState::default(),
                vertical: scroll_data_to_axis_state(&scroll_class, None),
            };
            let mut scroll_to = |step: f64| {
                let event = xinput::MotionEvent {
                    valuator_mask: vec![1 << 3],
                    axisvalues: vec![fp3232(start + step / 256.0)],
                    ..Default::default()
                };
                get_scroll_delta_and_update_state(&mut pointer, &event).map(|delta| delta.y)
            };

            assert_eq!(scroll_to(0.0), None);
            for step in 1..=4 {
                assert_eq!(scroll_to(step.into()), Some(-SCROLL_LINES / 256.0));
            }
            assert_eq!(scroll_to(3.0), Some(SCROLL_LINES / 256.0));
        }
    }

    #[test]
    fn scrolling_during_another_clients_grab_is_not_replayed() {
        let scroll_class = xinput::DeviceClassDataScroll {
            number: 0,
            scroll_type: xinput::ScrollType::VERTICAL,
            flags: xinput::ScrollFlags::default(),
            increment: xinput::Fp3232 {
                integral: 1,
                frac: 0,
            },
        };
        let mut devices = BTreeMap::from([(
            2,
            PointerDeviceState {
                touchpad: false,
                horizontal: ScrollAxisState::default(),
                vertical: scroll_data_to_axis_state(&scroll_class, None),
            },
        )]);
        let scroll_to = |devices: &mut BTreeMap<_, PointerDeviceState>, value| {
            let event = xinput::MotionEvent {
                valuator_mask: vec![1],
                axisvalues: vec![xinput::Fp3232 {
                    integral: value,
                    frac: 0,
                }],
                ..Default::default()
            };
            let device = devices.get_mut(&2).expect("the device is listed");
            get_scroll_delta_and_update_state(device, &event).map(|delta| delta.y)
        };

        // Another client takes the pointer, a grab ends over the window, and a pointer comes back
        // that moved out during a grab.
        for (mode, is_inside) in [
            (xinput::NotifyMode::GRAB, false),
            (xinput::NotifyMode::UNGRAB, true),
            (xinput::NotifyMode::NORMAL, true),
        ] {
            scroll_to(&mut devices, 0);
            assert_eq!(scroll_to(&mut devices, 1), Some(-SCROLL_LINES));

            assert_eq!(pointer_entered(mode, &mut devices), is_inside);
            assert_eq!(scroll_to(&mut devices, 100), None, "{mode:?}");
            assert_eq!(scroll_to(&mut devices, 101), Some(-SCROLL_LINES));
        }
    }

    #[test]
    fn mode_refresh_rate_counts_interlaced_and_doubled_lines() {
        let progressive = randr::ModeInfo {
            dot_clock: 148_500_000,
            htotal: 2200,
            vtotal: 1125,
            ..Default::default()
        };
        let interlaced = randr::ModeInfo {
            dot_clock: 74_250_000,
            mode_flags: randr::ModeFlag::INTERLACE,
            ..progressive
        };
        let double_scan = randr::ModeInfo {
            dot_clock: 297_000_000,
            mode_flags: randr::ModeFlag::DOUBLE_SCAN,
            ..progressive
        };
        for mode in [progressive, interlaced, double_scan] {
            assert_eq!(mode_refresh_rate(&mode).as_micros(), 16_666);
        }
    }

    #[test]
    fn mode_refresh_rate_uses_default_for_a_too_fast_mode() {
        let mode = randr::ModeInfo {
            dot_clock: 2_000_000_000,
            htotal: 100,
            vtotal: 10,
            ..Default::default()
        };
        assert_eq!(mode_refresh_rate(&mode), Duration::from_millis(16));
    }

    #[test]
    fn mode_refresh_rate_uses_default_for_an_empty_interlaced_mode() {
        let mode = randr::ModeInfo {
            dot_clock: 1_000,
            htotal: 1,
            vtotal: 1,
            mode_flags: randr::ModeFlag::INTERLACE,
            ..Default::default()
        };
        assert_eq!(mode_refresh_rate(&mode), Duration::from_millis(16));
    }

    #[test]
    fn mode_refresh_rate_keeps_a_normal_60_hz_mode() {
        let mode = randr::ModeInfo {
            dot_clock: 148_500_000,
            htotal: 2200,
            vtotal: 1125,
            ..Default::default()
        };
        assert_eq!(mode_refresh_rate(&mode), Duration::from_micros(16_666));
    }

    #[test]
    fn mode_refresh_rate_accepts_a_slow_dot_clock() {
        let mode = randr::ModeInfo {
            dot_clock: 1_000,
            htotal: 2200,
            vtotal: 1125,
            ..Default::default()
        };
        assert_eq!(mode_refresh_rate(&mode), Duration::from_secs(2475));
    }

    #[test]
    fn fractional_scroll_at_large_valuator_positions() {
        let mut pointer = PointerDeviceState {
            touchpad: false,
            horizontal: ScrollAxisState::default(),
            vertical: scroll_data_to_axis_state(
                &xinput::DeviceClassDataScroll {
                    number: 3,
                    scroll_type: xinput::ScrollType::VERTICAL,
                    flags: xinput::ScrollFlags::default(),
                    increment: xinput::Fp3232 {
                        integral: 1,
                        frac: 0,
                    },
                },
                None,
            ),
        };
        let mut motion = |step: u32| {
            let mut event = xinput::MotionEvent::default();
            event.valuator_mask = vec![1 << 3];
            event.axisvalues = vec![xinput::Fp3232 {
                integral: (1 << 21) + (step / 8) as i32,
                frac: (step % 8) << 29,
            }];
            get_scroll_delta_and_update_state(&mut pointer, &event).map(|delta| delta.y)
        };
        assert_eq!(motion(0), None);
        for step in 1..=8 {
            assert_eq!(motion(step), Some(-SCROLL_LINES / 8.0));
        }
        assert_eq!(motion(7), Some(SCROLL_LINES / 8.0));
    }

    #[test]
    fn xdnd_enter_prefers_uri_list_for_inline_and_property_offers() {
        let source = 100;
        let destination = 200;
        let enter: xproto::Atom = 300;
        let plain: xproto::Atom = 10;
        let plain_utf8: xproto::Atom = 11;
        let uri_list: xproto::Atom = 12;
        let extra: xproto::Atom = 13;
        let supported_text = [plain_utf8, plain];

        let inline = ClientMessageEvent::new(
            32,
            destination,
            enter,
            [source, 5 << 24, plain, plain_utf8, uri_list],
        );
        let property =
            ClientMessageEvent::new(32, destination, enter, [source, (5 << 24) | 1, 0, 0, 0]);

        let reply = xproto::GetPropertyReply {
            format: 32,
            type_: AtomEnum::ATOM.into(),
            value_len: 4,
            value: [plain, plain_utf8, uri_list, extra]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect(),
            ..Default::default()
        };

        let inline_offer = xdnd_offered_atoms(inline.data, |_| {
            panic!("inline XdndEnter should not read XdndTypeList");
        });
        let property_offer = xdnd_offered_atoms(property.data, |window| {
            assert_eq!(window, source);
            Some(reply)
        });
        for offer in [inline_offer, property_offer] {
            let target = xdnd_preferred_atom(offer, uri_list, &supported_text);
            assert_eq!(target, uri_list);
        }
    }

    #[test]
    fn xdnd_enter_falls_back_to_first_supported_text_or_none() {
        let plain = 10;
        let plain_utf8 = 11;
        let uri_list = 12;
        let unsupported = 20;
        let supported_text = [plain_utf8, plain];
        for ([first, second, third], expected) in [
            ([unsupported, plain, plain_utf8], plain),
            ([unsupported, 0, 0], x11rb::NONE),
        ] {
            let data = ClientMessageData::from([100, 5 << 24, first, second, third]);
            let offer = xdnd_offered_atoms(data, |_| None);
            assert_eq!(
                xdnd_preferred_atom(offer, uri_list, &supported_text),
                expected
            );
        }
    }

    #[test]
    fn cancelled_dead_keys_are_all_inserted() {
        let context = xkbc::Context::new(xkbc::CONTEXT_NO_FLAGS);
        let table = xkbc::compose::Table::new_from_buffer(
            &context,
            "<dead_acute> <e> : \"é\"\n<dead_grave> <e> : \"è\"\n",
            "C",
            xkbc::compose::FORMAT_TEXT_V1,
            xkbc::compose::COMPILE_NO_FLAGS,
        )
        .expect("test compose table should compile");
        let mut compose_state = xkbc::compose::State::new(&table, xkbc::compose::STATE_NO_FLAGS);
        let mut pre_edit_text = None;
        let mut inserted = Vec::new();

        for keysym in [
            xkbc::Keysym::dead_acute,
            xkbc::Keysym::dead_grave,
            xkbc::Keysym::x,
        ] {
            let mut keystroke = Keystroke::default();
            for input in compose_key_press(
                &mut compose_state,
                &mut pre_edit_text,
                &mut keystroke,
                keysym,
            ) {
                if let ImeInput::InsertText(text) = input {
                    inserted.push(text);
                }
            }
        }

        assert_eq!(inserted, ["´", "`"]);
        assert_eq!(pre_edit_text, None);
    }

    #[test]
    fn composed_keystrokes_are_named_after_their_character() {
        let context = xkbc::Context::new(xkbc::CONTEXT_NO_FLAGS);
        let table = xkbc::compose::Table::new_from_buffer(
            &context,
            "<dead_circumflex> <space> : \"^\" asciicircum\n\
             <dead_acute> <e> : \"é\" eacute\n\
             <dead_acute> <E> : \"É\" Eacute\n\
             <dead_acute> <j> : \"j\u{301}\"\n\
             <dead_tilde> <space> : \"\u{a0}\" nobreakspace\n",
            "C",
            xkbc::compose::FORMAT_TEXT_V1,
            xkbc::compose::COMPILE_NO_FLAGS,
        )
        .expect("test compose table should compile");
        let mut compose_state = xkbc::compose::State::new(&table, xkbc::compose::STATE_NO_FLAGS);
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);
        let unshifted = xproto::KeyButMask::default();
        let shifted = xproto::KeyButMask::SHIFT;

        for (dead_key, key_name, held, key, shift, key_char) in [
            // Shift held over from typing the dead key doesn't belong to a symbol.
            (
                xkbc::Keysym::dead_circumflex,
                "SPCE",
                shifted,
                "^",
                false,
                "^",
            ),
            (xkbc::Keysym::dead_acute, "AD03", unshifted, "é", false, "é"),
            (xkbc::Keysym::dead_acute, "AD03", shifted, "é", true, "É"),
            // A blank character doesn't name a key.
            (
                xkbc::Keysym::dead_tilde,
                "SPCE",
                unshifted,
                "nobreakspace",
                false,
                "\u{a0}",
            ),
            // No single character to name the key after.
            (
                xkbc::Keysym::dead_acute,
                "AC07",
                unshifted,
                "j",
                false,
                "j\u{301}",
            ),
        ] {
            let key_event_state = xkb_state_for_key_event(&server_state, held);
            let keycode = keymap
                .key_by_name(key_name)
                .expect("test key should exist in the keymap");
            let mut keystroke =
                keystroke_from_xkb(&key_event_state, modifiers_from_state(held), keycode);

            compose_state.feed(dead_key);
            compose_key_press(
                &mut compose_state,
                &mut None,
                &mut keystroke,
                key_event_state.key_get_one_sym(keycode),
            );

            assert_eq!(
                keystroke,
                Keystroke {
                    modifiers: gpui::Modifiers {
                        shift,
                        ..Default::default()
                    },
                    key: key.into(),
                    key_char: Some(key_char.into()),
                }
            );
        }
    }

    #[test]
    #[ignore = "requires an isolated X11 display with two screens"]
    fn window_stack_starts_on_the_focused_screen() -> anyhow::Result<()> {
        use gpui::{
            DisplayId, Empty, GraphicalEnvironment, WindowBounds, WindowHandle, WindowKind,
        };
        use raw_window_handle::RawWindowHandle;

        let event_loop = calloop::EventLoop::try_new()?;
        let (common, _main, _power) = LinuxCommon::new(event_loop.get_signal());
        let connection = X11Connection::attach(
            event_loop.handle(),
            Rc::new(RefCell::new(common)),
            &GraphicalEnvironment::detect(),
        )?;
        let client: &X11Client = &connection;
        let open = |id: u64, screen: u64| -> anyhow::Result<_> {
            let handle = WindowHandle::<Empty>::new(id.into()).into();
            let window = client.open_window(
                handle,
                WindowParams {
                    window_bounds: WindowBounds::Windowed(Bounds::new(
                        Default::default(),
                        gpui::size(px(100.), px(100.)),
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
                    display_id: Some(DisplayId::new(screen << 32)),
                    app_id: None,
                    window_min_size: None,
                },
            )?;
            let RawWindowHandle::Xcb(raw) = window.window_handle()?.as_raw() else {
                panic!("expected an XCB window");
            };
            Ok((window, handle, raw.window.get()))
        };
        let (_a, a, first) = open(1, 0)?;
        let (_b, b, second) = open(2, 1)?;
        let (_c, c, third) = open(3, 1)?;
        {
            let state = client.0.borrow();
            let xcb = &state.xcb_connection;
            for (screen, ids) in [(0, &[first][..]), (1, &[second, third][..])] {
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    xcb.setup().roots[screen].root,
                    state.atoms._NET_CLIENT_LIST_STACKING,
                    xproto::AtomEnum::WINDOW,
                    ids,
                )?
                .check()?;
            }
        }
        assert_eq!(client.window_stack(), Some(vec![a, c, b]));
        client.0.borrow_mut().keyboard_focused_window = Some(third);
        assert_eq!(client.window_stack(), Some(vec![c, b, a]));
        Ok(())
    }

    fn test_keymap(layouts: &str) -> xkbc::Keymap {
        test_keymap_with_variant(layouts, "")
    }

    fn test_keymap_with_variant(layouts: &str, variant: &str) -> xkbc::Keymap {
        // These fixtures compile layout names from local files, unlike server keymaps.
        let context = xkbc::Context::new(xkbc::CONTEXT_NO_FLAGS);
        assert!(!context.get_raw_ptr().is_null());
        xkbc::Keymap::new_from_names(
            &context,
            "",
            "pc105",
            layouts,
            variant,
            None,
            xkbc::COMPILE_NO_FLAGS,
        )
        .expect("test keymap should compile")
    }

    // Returns a state where the second layout is active via a temporary
    // mechanism (holding a key down or one-shot), not a permanent toggle.
    fn state_with_non_locked_layout(keymap: &xkbc::Keymap) -> xkbc::State {
        let mut depressed_layout_state = xkbc::State::new(keymap);
        depressed_layout_state.update_mask(0, 0, 0, 1, 0, 0);
        if depressed_layout_state.serialize_layout(STATE_LAYOUT_EFFECTIVE) == 1 {
            return depressed_layout_state;
        }

        let mut latched_layout_state = xkbc::State::new(keymap);
        latched_layout_state.update_mask(0, 0, 0, 0, 1, 0);
        if latched_layout_state.serialize_layout(STATE_LAYOUT_EFFECTIVE) == 1 {
            return latched_layout_state;
        }

        panic!("test keymap should support a non-locked secondary layout");
    }

    #[test]
    fn key_event_state_uses_event_modifiers_without_mutating_server_state() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);
        // The "9" key on a US keyboard.
        let keycode = keymap
            .key_by_name("AE09")
            .expect("test key should exist in the keymap");

        // Simulate pressing Shift+9 (which should produce "(").
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::SHIFT);
        let keystroke = keystroke_from_xkb(
            &key_event_state,
            modifiers_from_state(xproto::KeyButMask::SHIFT),
            keycode,
        );

        // Assert Shift+9 produces "(" on US layout.
        assert_eq!(keystroke.key, "(");
        assert_eq!(keystroke.key_char.as_deref(), Some("("));
        // Assert the long-lived server state was not mutated by the key event.
        assert_eq!(server_state.key_get_utf8(keycode), "9");
    }

    #[test]
    fn key_event_state_drops_stale_latched_and_locked_modifiers() {
        let keymap = test_keymap("us");
        let keycode = keymap.key_by_name("AC01").expect("US 'a' key");
        let mut server_state = xkbc::State::new(&keymap);
        let shift = u16::from(xproto::KeyButMask::SHIFT) as xkbc::ModMask;
        let lock = u16::from(xproto::KeyButMask::LOCK) as xkbc::ModMask;

        for (latched, locked, active) in [
            (0, lock, xproto::KeyButMask::LOCK),
            (shift, 0, xproto::KeyButMask::SHIFT),
        ] {
            server_state.update_mask(0, latched, locked, 0, 0, 0);

            let plain = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());
            assert_eq!(plain.key_get_utf8(keycode), "a");
            assert_eq!(plain.serialize_mods(xkbc::STATE_MODS_EFFECTIVE), 0);

            let modified = xkb_state_for_key_event(&server_state, active);
            assert_eq!(modified.key_get_utf8(keycode), "A");
            assert_eq!(modified.serialize_mods(xkbc::STATE_MODS_LATCHED), latched);
            assert_eq!(modified.serialize_mods(xkbc::STATE_MODS_LOCKED), locked);
        }
    }

    #[test]
    fn key_event_state_ignores_pointer_button_bits() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);
        // The "9" key on a US keyboard.
        let keycode = keymap
            .key_by_name("AE09")
            .expect("test key should exist in the keymap");

        // Simulate Shift held down.
        let shifted_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::SHIFT);
        // Simulate Shift held down while also clicking the left mouse button.
        let shifted_with_button_state = xkb_state_for_key_event(
            &server_state,
            xproto::KeyButMask::SHIFT | xproto::KeyButMask::BUTTON1,
        );

        // Assert the mouse button has no effect on modifier state.
        assert_eq!(
            shifted_with_button_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE),
            shifted_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE)
        );
        // Assert both cases produce the same character.
        assert_eq!(
            shifted_with_button_state.key_get_utf8(keycode),
            shifted_state.key_get_utf8(keycode)
        );
    }

    fn scrolling_pointer() -> PointerDeviceState {
        let axis = |number| {
            let scroll_class = xinput::DeviceClassDataScroll {
                number,
                scroll_type: xinput::ScrollType::VERTICAL,
                flags: xinput::ScrollFlags::default(),
                increment: xinput::Fp3232 {
                    integral: 1,
                    frac: 0,
                },
            };
            scroll_data_to_axis_state(&scroll_class, None)
        };
        PointerDeviceState {
            touchpad: false,
            horizontal: axis(2),
            vertical: axis(3),
        }
    }

    fn valuator_motion(axis: u16, value: i32) -> xinput::MotionEvent {
        xinput::MotionEvent {
            valuator_mask: vec![1 << axis],
            axisvalues: vec![xinput::Fp3232 {
                integral: value,
                frac: 0,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn scroll_without_a_base_value_is_left_to_the_emulated_button() {
        let mut pointer = scrolling_pointer();
        for (axis, value, scrolls, by_button) in [
            (3, 7, false, [true, false]),
            (3, 8, true, [false, false]),
            (2, 1, false, [false, true]),
            (0, 1, false, [false, false]),
        ] {
            let motion = valuator_motion(axis, value);
            let delta = get_scroll_delta_and_update_state(&mut pointer, &motion);
            assert_eq!(delta.is_some(), scrolls);
            assert_eq!(
                [ScrollDirection::Down, ScrollDirection::Right]
                    .map(|direction| scrolls_by_button(&pointer, &direction)),
                by_button
            );
        }
    }

    fn device_changed_event(
        reason: xinput::ChangeReason,
        scroll_classes: &[(u16, xinput::ScrollType, i32)],
    ) -> xinput::DeviceChangedEvent {
        let class = |&(number, scroll_type, increment)| xinput::DeviceClass {
            len: 0,
            sourceid: 2,
            data: xinput::DeviceClassData::Scroll(xinput::DeviceClassDataScroll {
                number,
                scroll_type,
                flags: xinput::ScrollFlags::default(),
                increment: xinput::Fp3232 {
                    integral: increment,
                    frac: 0,
                },
            }),
        };
        xinput::DeviceChangedEvent {
            response_type: 0,
            extension: 0,
            sequence: 0,
            length: 0,
            event_type: 0,
            deviceid: 2,
            time: 0,
            sourceid: 2,
            reason,
            classes: scroll_classes.iter().map(class).collect(),
        }
    }

    #[test]
    fn touchpad_scroll_uses_the_wayland_distance_and_ends_once() {
        let mut pointer = scrolling_pointer();
        pointer.touchpad = true;
        let mut devices = BTreeMap::from([(2, pointer)]);
        let classes = [
            (2, xinput::ScrollType::HORIZONTAL, 120),
            (3, xinput::ScrollType::VERTICAL, 120),
        ];
        device_changed(
            &device_changed_event(xinput::ChangeReason::DEVICE_CHANGE, &classes),
            &mut devices,
        );
        let pointer = devices.get_mut(&2).unwrap();
        let mut fingers = FingerScroll::new();
        let mut send = |axis, value, shift| {
            let modifiers = Modifiers {
                shift,
                ..Default::default()
            };
            motion_scroll(
                pointer,
                &mut fingers,
                &valuator_motion(axis, value),
                Point::default(),
                modifiers,
            )
        };
        assert!(send(2, 0, false).is_none());
        assert!(send(2, 0, false).is_none());
        assert!(send(3, 0, false).is_none());
        for (axis, value, shift, expected) in [
            (2, 120, false, point(px(-45.), px(0.))),
            (3, -60, false, point(px(0.), px(22.5))),
            (3, 60, true, point(px(-45.), px(0.))),
        ] {
            let event = send(axis, value, shift).unwrap();
            assert_eq!(event.touch_phase, TouchPhase::Moved);
            let ScrollDelta::Pixels(delta) = event.delta else {
                panic!("expected pixels")
            };
            assert_eq!(delta, expected);
        }
        let lift = send(3, 60, false).unwrap();
        assert_eq!(lift.touch_phase, TouchPhase::Ended);
        assert!(matches!(lift.delta, ScrollDelta::Pixels(delta) if delta == Point::default()));
        assert!(send(3, 60, false).is_none());
    }

    #[test]
    fn touchpad_scroll_cancels_once_and_ignores_a_late_lift() {
        let mut pointer = scrolling_pointer();
        pointer.touchpad = true;
        let mut fingers = FingerScroll::new();
        let position = point(px(10.), px(20.));
        let modifiers = Modifiers::default();
        let send = |pointer: &mut PointerDeviceState, fingers: &mut FingerScroll<_>, value| {
            motion_scroll(
                pointer,
                fingers,
                &valuator_motion(2, value),
                position,
                modifiers,
            )
        };
        assert!(send(&mut pointer, &mut fingers, 0).is_none());
        assert!(send(&mut pointer, &mut fingers, 1).is_some());
        let lift_elsewhere = fingers.frame(1, None, true, position, modifiers);
        assert!(lift_elsewhere.is_none());
        let (target, cancel) = fingers.cancel(position, modifiers).unwrap();
        assert_eq!(target, 0);
        assert_eq!(cancel.touch_phase, TouchPhase::Cancelled);
        assert_eq!(cancel.position, position);
        assert!(fingers.cancel(position, modifiers).is_none());
        assert!(send(&mut pointer, &mut fingers, 1).is_none());
        assert!(send(&mut pointer, &mut fingers, 2).is_some());
    }

    #[test]
    fn touchpad_scroll_goes_on_when_the_other_axis_starts() {
        let mut pointer = scrolling_pointer();
        pointer.touchpad = true;
        let mut fingers = FingerScroll::new();
        let mut phase = |motion: &xinput::MotionEvent| {
            let position = Point::default();
            let modifiers = Modifiers::default();
            motion_scroll(&mut pointer, &mut fingers, motion, position, modifiers)
                .map(|scroll| scroll.touch_phase)
        };
        let both_axes = xinput::MotionEvent {
            valuator_mask: vec![(1 << 2) | (1 << 3)],
            axisvalues: [5, 1]
                .map(|integral| xinput::Fp3232 { integral, frac: 0 })
                .to_vec(),
            ..Default::default()
        };
        assert_eq!(phase(&valuator_motion(3, 0)), None);
        assert_eq!(phase(&valuator_motion(3, 1)), Some(TouchPhase::Moved));
        // The first value of an axis says nothing about its distance.
        assert_eq!(phase(&both_axes), None);
        assert_eq!(phase(&valuator_motion(2, 6)), Some(TouchPhase::Moved));
        assert_eq!(phase(&valuator_motion(2, 6)), Some(TouchPhase::Ended));
    }

    #[test]
    fn wheel_scroll_keeps_lines_and_does_not_end_a_swipe() {
        let mut pointer = scrolling_pointer();
        let mut fingers = FingerScroll::new();
        let mut send = |value| {
            motion_scroll(
                &mut pointer,
                &mut fingers,
                &valuator_motion(3, value),
                Point::default(),
                Modifiers::default(),
            )
        };
        assert!(send(0).is_none());
        let step = send(1).unwrap();
        assert!(
            matches!(step.delta, ScrollDelta::Lines(lines) if lines == point(0., -SCROLL_LINES))
        );
        assert_eq!(send(1).unwrap().touch_phase, TouchPhase::Moved);
    }

    #[test]
    fn switching_between_pointing_devices_keeps_their_scroll_values() {
        let classes = [
            (2, xinput::ScrollType::HORIZONTAL, 1),
            (3, xinput::ScrollType::VERTICAL, 1),
        ];
        for (reason, scrolls) in [
            (xinput::ChangeReason::SLAVE_SWITCH, true),
            (xinput::ChangeReason::DEVICE_CHANGE, false),
        ] {
            let mut devices = BTreeMap::from([(2, scrolling_pointer())]);
            let pointer = devices.get_mut(&2).unwrap();
            get_scroll_delta_and_update_state(pointer, &valuator_motion(3, 7));
            device_changed(&device_changed_event(reason, &classes), &mut devices);
            let pointer = devices.get_mut(&2).unwrap();
            let delta = get_scroll_delta_and_update_state(pointer, &valuator_motion(3, 8));
            assert_eq!(delta.is_some(), scrolls);
        }
    }

    #[test]
    fn a_device_that_changes_its_scroll_classes_scrolls_by_the_new_ones() {
        let mut devices = BTreeMap::from([(2, scrolling_pointer())]);
        let changed = device_changed_event(
            xinput::ChangeReason::DEVICE_CHANGE,
            &[(5, xinput::ScrollType::VERTICAL, 2)],
        );
        device_changed(&changed, &mut devices);

        let pointer = devices.get_mut(&2).unwrap();
        assert_eq!(pointer.vertical.valuator_number, Some(5));
        get_scroll_delta_and_update_state(pointer, &valuator_motion(5, 10));
        let delta = get_scroll_delta_and_update_state(pointer, &valuator_motion(5, 8));
        assert_eq!(delta.map(|delta| delta.y), Some(SCROLL_LINES));

        let unscrollable = device_changed_event(xinput::ChangeReason::DEVICE_CHANGE, &[]);
        device_changed(&unscrollable, &mut devices);
        assert!(devices.is_empty());
    }

    #[test]
    fn key_event_state_preserves_non_locked_layout_components() {
        // US + Russian dual-layout keyboard.
        let keymap = test_keymap("us,ru");
        // Simulate the Russian layout being active via a temporary layout
        // switch (holding a key), not a permanent toggle.
        let server_state = state_with_non_locked_layout(&keymap);
        // The "Q" key position, which produces a Cyrillic character in Russian layout.
        let keycode = keymap
            .key_by_name("AD01")
            .expect("test key should exist in the keymap");

        let expected_text = server_state.key_get_utf8(keycode);
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert the temporary layout switch is preserved.
        assert_eq!(
            key_event_state.serialize_layout(STATE_LAYOUT_EFFECTIVE),
            server_state.serialize_layout(STATE_LAYOUT_EFFECTIVE)
        );
        // Assert the key produces the same character as expected from the
        // Russian layout.
        assert_eq!(key_event_state.key_get_utf8(keycode), expected_text);
    }

    // https://github.com/zed-industries/zed/issues/14282
    #[test]
    fn capslock_toggle_produces_uppercase() {
        let keymap = test_keymap("us");
        let mut server_state = xkbc::State::new(&keymap);
        // The "A" key position on a US keyboard.
        let keycode = keymap
            .key_by_name("AC01")
            .expect("'a' key should exist in the keymap");

        // Simulate the user having toggled CapsLock on (it's now permanently
        // active until pressed again).
        let lock_mod = u16::from(xproto::KeyButMask::LOCK) as xkbc::ModMask;
        server_state.update_mask(0, 0, lock_mod, 0, 0, 0);

        // Simulate pressing the "a" key while CapsLock is on.
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::LOCK);

        // Assert CapsLock is treated as a toggle (locked), not as a held key
        // (depressed). This distinction matters because XKB only applies
        // capitalization when CapsLock is in the "locked" state.
        assert_eq!(
            key_event_state.serialize_mods(xkbc::STATE_MODS_LOCKED) & lock_mod,
            lock_mod,
        );
        // Assert typing "a" with CapsLock on produces "A".
        assert_eq!(key_event_state.key_get_utf8(keycode), "A");
    }

    // https://github.com/zed-industries/zed/issues/14282
    #[test]
    fn neo2_level3_via_capslock_produces_ellipsis() {
        // Neo 2 is a German keyboard layout that repurposes CapsLock as a
        // "level 3" modifier key for accessing additional characters.
        let keymap = test_keymap_with_variant("de", "neo");
        let server_state = xkbc::State::new(&keymap);
        // The key in the "Q" position, which produces "x" on Neo 2 base layer.
        let keycode = keymap
            .key_by_name("AD01")
            .expect("test key should exist in the keymap");

        // Simulate holding CapsLock, which in Neo 2 activates the "level 3"
        // layer (mapped to the Mod5 modifier internally).
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::MOD5);

        // Assert holding CapsLock + pressing the "x" key produces "..."
        // (ellipsis), which is the level 3 character on that key in Neo 2.
        assert_eq!(key_event_state.key_get_utf8(keycode), "\u{2026}");
    }

    // https://github.com/zed-industries/zed/issues/14282
    #[test]
    fn neo2_latched_mod5_preserved() {
        // Neo 2 also supports "latching" the level 3 modifier (via Caps+Tab),
        // which activates it for only the next keypress and then deactivates.
        let keymap = test_keymap_with_variant("de", "neo");
        let mut server_state = xkbc::State::new(&keymap);
        let keycode = keymap
            .key_by_name("AD01")
            .expect("test key should exist in the keymap");

        // Simulate the level 3 modifier being latched (one-shot active).
        let mod5 = u16::from(xproto::KeyButMask::MOD5) as xkbc::ModMask;
        server_state.update_mask(0, mod5, 0, 0, 0, 0);

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::MOD5);

        // Assert the modifier stays classified as "latched" (one-shot) rather
        // than being reclassified as "depressed" (held down). This matters
        // because latched modifiers auto-deactivate after one keypress.
        assert_eq!(
            key_event_state.serialize_mods(xkbc::STATE_MODS_LATCHED) & mod5,
            mod5,
        );
        // Assert the latched level 3 still produces the ellipsis character.
        assert_eq!(key_event_state.key_get_utf8(keycode), "\u{2026}");
    }

    // https://github.com/zed-industries/zed/pull/31193
    #[test]
    fn german_layout_correct_key_resolution() {
        // Standard German keyboard layout.
        let keymap = test_keymap("de");
        let server_state = xkbc::State::new(&keymap);
        // The "7" key on the number row.
        let keycode = keymap
            .key_by_name("AE07")
            .expect("'7' key should exist in the keymap");

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert pressing the "7" key on a German layout produces "7".
        assert_eq!(key_event_state.key_get_utf8(keycode), "7");
    }

    #[test]
    fn only_legacy_repeat_can_suppress_a_key_release() {
        let release = xproto::KeyReleaseEvent {
            detail: 56,
            time: 100,
            ..Default::default()
        };
        let press = xproto::KeyPressEvent {
            detail: release.detail,
            time: 120,
            ..Default::default()
        };
        assert!(X11Client::is_synthetic_repeat_release(
            false, &release, &press
        ));
        assert!(!X11Client::is_synthetic_repeat_release(
            true, &release, &press
        ));
        assert!(!X11Client::is_synthetic_repeat_release(
            false,
            &release,
            &xproto::KeyPressEvent { time: 121, ..press }
        ));
        assert!(!X11Client::is_synthetic_repeat_release(
            false,
            &release,
            &xproto::KeyPressEvent {
                detail: 38,
                ..press
            }
        ));
    }

    // https://github.com/zed-industries/zed/issues/26468
    // https://github.com/zed-industries/zed/issues/16667
    #[test]
    fn space_works_with_cyrillic_layout_active() {
        // US + Russian dual-layout keyboard.
        let keymap = test_keymap("us,ru");
        let mut server_state = xkbc::State::new(&keymap);
        let space = keymap
            .key_by_name("SPCE")
            .expect("space key should exist in the keymap");

        // Simulate the user having switched to the Russian layout
        // (e.g. via a keyboard shortcut like Super+Space).
        server_state.update_mask(0, 0, 0, 0, 0, 1);

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert the Russian layout is still active after constructing the
        // key event state (not accidentally reset to US).
        assert_eq!(key_event_state.serialize_layout(STATE_LAYOUT_EFFECTIVE), 1);
        // Assert pressing space while on the Russian layout still types a space.
        assert_eq!(key_event_state.key_get_utf8(space), " ");
    }

    // https://github.com/zed-industries/zed/issues/40678
    #[test]
    fn macro_shift_bracket_produces_brace() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);
        // The "]" key on a US keyboard.
        let bracket = keymap
            .key_by_name("AD12")
            .expect("']' key should exist in the keymap");

        // Simulate a keyboard macro (e.g. from a ZMK/QMK firmware keyboard)
        // that sends Shift + "]" very rapidly. The modifier state notification
        // for Shift hasn't reached us yet, so the server state has no
        // modifiers. But the key event itself carries the correct Shift state.
        assert_eq!(server_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE), 0);
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::SHIFT);

        // Assert Shift+"]" produces "}" even when the Shift notification
        // arrived late.
        assert_eq!(key_event_state.key_get_utf8(bracket), "}");
    }

    // https://github.com/zed-industries/zed/issues/49329
    #[test]
    fn sequential_key_events_do_not_corrupt_state() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);

        // Simulate typing "a s d" with spaces in between, all without any
        // modifier keys held.
        let keys: &[(&str, &str)] = &[
            ("AC01", "a"),
            ("SPCE", " "),
            ("AC02", "s"),
            ("SPCE", " "),
            ("AC03", "d"),
        ];

        for &(key_name, expected_utf8) in keys {
            let keycode = keymap
                .key_by_name(key_name)
                .expect("test key should exist in the keymap");

            let key_event_state =
                xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

            // Assert each key in the sequence produces the expected character
            // (no dropped or garbled input from state corruption).
            assert_eq!(
                key_event_state.key_get_utf8(keycode),
                expected_utf8,
                "key {key_name} should produce {expected_utf8:?}",
            );
        }

        // Assert the server state is completely untouched after processing
        // all key events.
        assert_eq!(server_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE), 0);
        assert_eq!(server_state.serialize_layout(STATE_LAYOUT_EFFECTIVE), 0);
    }

    pub(super) fn xsettings_test_data(
        little_endian: bool,
        settings: &[(&[u8], XSettingValue)],
    ) -> Vec<u8> {
        let mut data = vec![if little_endian { 0 } else { 1 }, 0, 0, 0, 0, 0, 0, 0];
        let write_u16 = |data: &mut Vec<u8>, value: u16| {
            data.extend(if little_endian {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            });
        };
        let write_u32 = |data: &mut Vec<u8>, value: u32| {
            data.extend(if little_endian {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            });
        };
        let pad = |data: &mut Vec<u8>| {
            while !data.len().is_multiple_of(4) {
                data.push(0);
            }
        };
        write_u32(&mut data, settings.len() as u32);
        for (name, value) in settings {
            let setting_type = match value {
                XSettingValue::Integer(_) => 0,
                XSettingValue::String(_) => 1,
                XSettingValue::Color => 2,
            };
            data.extend([setting_type, 0]);
            write_u16(&mut data, name.len() as u16);
            data.extend(*name);
            pad(&mut data);
            write_u32(&mut data, 0);
            match value {
                XSettingValue::Integer(value) => write_u32(&mut data, *value as u32),
                XSettingValue::String(string) => {
                    write_u32(&mut data, string.len() as u32);
                    data.extend(*string);
                    pad(&mut data);
                }
                XSettingValue::Color => data.extend([0; 8]),
            }
        }
        data
    }

    #[test]
    fn xsettings_scale_factor_reads_little_endian_integer_and_skips_other_types() {
        let data = xsettings_test_data(
            true,
            &[
                (b"Gtk/FontName", XSettingValue::String(b"ignored")),
                (b"Gtk/ForegroundColor", XSettingValue::Color),
                (b"Gdk/WindowScalingFactor", XSettingValue::Integer(2)),
            ],
        );
        assert_eq!(parse_xsettings_scale_factor(&data), Some(2.0));
    }

    #[test]
    fn xsettings_scale_factor_reads_big_endian_integer() {
        let data = xsettings_test_data(
            false,
            &[(b"Gdk/WindowScalingFactor", XSettingValue::Integer(2))],
        );
        assert_eq!(parse_xsettings_scale_factor(&data), Some(2.0));
    }

    #[test]
    fn xsettings_scale_factor_ignores_neutral_and_rejects_truncated_data() {
        let data = xsettings_test_data(
            true,
            &[(b"Gdk/WindowScalingFactor", XSettingValue::Integer(1))],
        );
        assert_eq!(parse_xsettings_scale_factor(&data), None);
        let scaled = xsettings_test_data(
            true,
            &[(b"Gdk/WindowScalingFactor", XSettingValue::Integer(2))],
        );
        assert_eq!(parse_xsettings_scale_factor(&scaled), Some(2.0));
        assert_eq!(
            parse_xsettings_scale_factor(&scaled[..scaled.len() - 1]),
            None
        );
        assert_eq!(parse_xsettings_scale_factor(&[0; 12]), None);
    }

    #[test]
    #[ignore = "requires a private X11 display"]
    fn isolated_display_scales_windows_by_the_desktop_setting() {
        let (connection, screen) = XCBConnection::connect(None).unwrap();
        let root = connection.setup().roots[screen].root;
        let owner = connection.generate_id().unwrap();
        connection
            .create_window(
                0,
                owner,
                root,
                0,
                0,
                1,
                1,
                0,
                xproto::WindowClass::INPUT_ONLY,
                0,
                &Default::default(),
            )
            .unwrap();
        let atom = |name: &str| {
            let cookie = connection.intern_atom(false, name.as_bytes()).unwrap();
            cookie.reply().unwrap().atom
        };
        let scale = |dpi: &str| {
            let database = Database::new_from_data(dpi.as_bytes());
            get_scale_factor(&connection, &database, screen)
        };
        assert_eq!(scale("Xft.dpi: 96"), 1.);

        let data = xsettings_test_data(
            true,
            &[(b"Gdk/WindowScalingFactor", XSettingValue::Integer(2))],
        );
        connection
            .change_property8(
                xproto::PropMode::REPLACE,
                owner,
                atom("_XSETTINGS_SETTINGS"),
                atom("_XSETTINGS_SETTINGS"),
                &data,
            )
            .unwrap();
        connection
            .set_selection_owner(
                owner,
                atom(&format!("_XSETTINGS_S{screen}")),
                x11rb::CURRENT_TIME,
            )
            .unwrap();
        assert_eq!(scale(""), 2.);
        assert_eq!(scale("Xft.dpi: 96"), 2.);
        assert_eq!(scale("Xft.dpi: 192"), 2.);
        assert_eq!(scale("Xft.dpi: 240"), 2.5);
    }

    // https://github.com/zed-industries/zed/issues/26468
    #[test]
    fn space_works_with_czech_layout_active() {
        // US + Czech dual-layout keyboard.
        let keymap = test_keymap("us,cz");
        let mut server_state = xkbc::State::new(&keymap);
        let space = keymap
            .key_by_name("SPCE")
            .expect("space key should exist in the keymap");

        // Simulate the user having switched to the Czech layout.
        server_state.update_mask(0, 0, 0, 0, 0, 1);

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert pressing space while on the Czech layout still types a space.
        assert_eq!(key_event_state.key_get_utf8(space), " ");
    }

    #[test]
    fn xft_settings_without_subpixels_ask_for_grayscale_text() {
        let grayscale = |resources: &str| {
            xft_asks_for_grayscale(
                &Database::new_from_data(resources.as_bytes()),
                &DesktopSettings::default(),
            )
        };
        for resources in [
            "Xft.rgba: none\n",
            "Xft.rgba: VRGB\n",
            "Xft.rgba: vbgr\n",
            "Xft.antialias: 0\n",
            "Xft.antialias: 1\nXft.rgba: none\n",
        ] {
            assert!(grayscale(resources), "{resources:?}");
        }
        for resources in [
            "",
            "Xft.rgba: rgb\n",
            "Xft.rgba: bgr\n",
            "Xft.antialias: 1\nXft.rgba: rgb\n",
            "Xft.dpi: 96\n",
        ] {
            assert!(!grayscale(resources), "{resources:?}");
        }
    }

    #[test]
    fn only_a_device_whose_fingers_land_on_the_screen_is_a_touchscreen() {
        let class = |mode| xinput::DeviceClass {
            len: 0,
            sourceid: 9,
            data: xinput::DeviceClassData::Touch(xinput::DeviceClassDataTouch {
                mode,
                num_touches: 5,
            }),
        };
        assert!(has_direct_touch(&[class(xinput::TouchMode::DIRECT)]));
        assert!(!has_direct_touch(&[class(xinput::TouchMode::DEPENDENT)]));
        assert!(!has_direct_touch(&[]));
    }

    #[test]
    fn desktop_settings_are_read_in_the_units_of_the_settings_manager() {
        use XSettingValue::{Color, Integer, String};
        let read = |settings: &[(&[u8], XSettingValue)]| {
            parse_desktop_settings(&xsettings_test_data(true, settings))
        };
        assert_eq!(
            read(&[
                (b"Gtk/FontName", String(b"Sans 10")),
                (b"Net/DoubleClickTime", Integer(250)),
                (b"Gtk/ForegroundColor", Color),
                (b"Net/DoubleClickDistance", Integer(8)),
                (b"Xft/RGBA", String(b"None")),
                (b"Xft/Antialias", Integer(0)),
            ]),
            DesktopSettings {
                double_click_interval: Some(Duration::from_millis(250)),
                double_click_distance: Some(px(8.)),
                xft_rgba: Some("none".into()),
                xft_antialias: Some(false),
            }
        );
        assert_eq!(read(&[]), DesktopSettings::default());
        for invalid in [0, -400, 10_001] {
            let settings = read(&[(b"Net/DoubleClickTime", Integer(invalid))]);
            assert_eq!(settings.double_click_interval, None, "{invalid}");
        }
        for invalid in [0, -5, 1_001] {
            let settings = read(&[(b"Net/DoubleClickDistance", Integer(invalid))]);
            assert_eq!(settings.double_click_distance, None, "{invalid}");
        }
        let limits = |time, distance| {
            let settings = read(&[
                (b"Net/DoubleClickTime", Integer(time)),
                (b"Net/DoubleClickDistance", Integer(distance)),
            ]);
            (
                settings.double_click_interval,
                settings.double_click_distance,
            )
        };
        assert_eq!(limits(1, 1), (Some(Duration::from_millis(1)), Some(px(1.))));
        assert_eq!(
            limits(10_000, 1_000),
            (Some(Duration::from_millis(10_000)), Some(px(1_000.)))
        );
    }

    #[test]
    fn the_settings_manager_wins_over_the_xft_resources() {
        use XSettingValue::{Integer, String};
        let grayscale = |resources: &str, settings: &[(&[u8], XSettingValue)]| {
            let desktop = parse_desktop_settings(&xsettings_test_data(true, settings));
            xft_asks_for_grayscale(&Database::new_from_data(resources.as_bytes()), &desktop)
        };
        assert!(grayscale("", &[(b"Xft/RGBA", String(b"none"))]));
        assert!(grayscale("", &[(b"Xft/RGBA", String(b"vrgb"))]));
        assert!(grayscale("", &[(b"Xft/Antialias", Integer(0))]));
        assert!(!grayscale(
            "Xft.rgba: none\n",
            &[(b"Xft/RGBA", String(b"rgb"))]
        ));
        assert!(!grayscale(
            "Xft.antialias: 0\n",
            &[(b"Xft/Antialias", Integer(1))]
        ));
        // What the manager leaves out comes from the resources.
        assert!(grayscale(
            "Xft.rgba: none\n",
            &[(b"Xft/Antialias", Integer(1))]
        ));
    }

    #[test]
    fn xft_dpi_scale_factor_accepts_valid_values() {
        for (data, expected) in [
            ("Xft.dpi: 96\n", 1.0),
            ("Xft.dpi: 144\n", 1.5),
            ("Xft.dpi: 72\n", 0.75),
        ] {
            let db = Database::new_from_data(data.as_bytes());
            assert_eq!(xft_dpi_scale_factor(&db), Some(expected), "for {data:?}");
        }
    }

    #[test]
    fn xft_dpi_scale_factor_rejects_invalid_and_missing_values() {
        for data in [
            "",
            "Xcursor.size: 24\n",
            "Xft.dpi: 0\n",
            "Xft.dpi: -0\n",
            "Xft.dpi: -96\n",
            "Xft.dpi: NaN\n",
            "Xft.dpi: inf\n",
            "Xft.dpi: -inf\n",
            "Xft.dpi: 1e-40\n",
            "Xft.dpi: 1e-37\n",
            "Xft.dpi: invalid\n",
        ] {
            let db = Database::new_from_data(data.as_bytes());
            assert_eq!(xft_dpi_scale_factor(&db), None, "for {data:?}");
        }
    }
}
